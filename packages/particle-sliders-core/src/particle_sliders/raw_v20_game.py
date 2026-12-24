"""Zero-special-cases raw ParticleGAN unified_v20 slider game.

This module strips every slider-specific heuristic from the adversarial game:
- No softmax routing and no router MLP (direct sampling ``z, idx = prior.sample(B)``
  from ParticleGAN's native ``ParticlePrior`` or ``MoGParticlePrior``).
- No spectral normalization, no 2-pass antisymmetrization, no soft-min pooling,
  and no score bounding (plain norm-less Conv2d or MLP critic regulated natively
  by ``unified_v20`` Laws 2, 4, and 5).
- No default ``sigma=0.15`` noise-residual wrapper (direct velocity matching
  ``x_real = target_velocity``, ``x_fake = student_velocity``, ``cond = neutral_velocity``;
  optional ``noise_sigma > 0`` is retained strictly for explicit ablations).
- No custom QR/R2 initialization override (stock PyTorch module init + native
  ``recipe.make_prior()``).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from hypergan import backend as training_backend
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors

from ._release import DEFAULT_PRESET, PG_SOURCE_PROFILE
from .engine import ConditionalParticleGAN
from .restoration import native_cleanup

RAW_V20_CHECKPOINT_SCHEMA = "raw-v20-adapter-v1"
RAW_V20_FULL_SCHEMA = "raw-v20-full-v1"
DEFAULT_TARGETS: tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")
SUPPORTED_RAW_PRESETS: tuple[str, ...] = ("unified_v20", "unified_v21", "unified_v22")
_MEDOID_TENSOR_KEY = "__raw_v20_medoid_z__"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prior_means(prior: nn.Module) -> torch.Tensor:
    means_fn = getattr(prior, "means", None)
    if callable(means_fn):
        return means_fn()
    return prior.z


def _prior_sigma_value(prior: nn.Module | None) -> float | None:
    if prior is None:
        return None
    sigma = getattr(prior, "sigma", None)
    if sigma is None:
        return None
    if isinstance(sigma, torch.Tensor):
        return float(sigma.detach().cpu().item())
    return float(sigma)


@dataclass(frozen=True)
class RawV20Config:
    """Configuration for a zero-special-cases raw ParticleGAN unified_v20 slider."""

    prior_kind: str = "particles"
    num_particles: int = 256
    z_dim: int = 4
    sigma_rel: float = 0.0
    standardize: bool = True
    prior_reg: float = 0.02
    rank: int = 16
    alpha: float = 8.0
    mlp_width: int = 384
    critic_kind: str = "conv"
    critic_width: int = 128
    batch_size: int = 2
    total_steps: int = 2048
    lr: float = 0.014
    d_lr_mult: float = 1.5
    prior_lr_mult: float = 2.9
    noise_sigma: float = 0.0
    training_precision: str = "bf16_channels_last"
    seed: int = 0
    targets: tuple[str, ...] = DEFAULT_TARGETS
    preset: str = DEFAULT_PRESET

    def __post_init__(self) -> None:
        if isinstance(self.targets, list):
            object.__setattr__(self, "targets", tuple(self.targets))
        if self.preset not in SUPPORTED_RAW_PRESETS:
            raise ValueError(f"preset must be one of {SUPPORTED_RAW_PRESETS!r}, got {self.preset!r}")
        if self.prior_kind not in ("particles", "mog", "none"):
            raise ValueError(f"prior_kind must be 'particles', 'mog', or 'none', got {self.prior_kind!r}")
        if self.critic_kind not in ("conv", "mlp"):
            raise ValueError(f"critic_kind must be 'conv' or 'mlp', got {self.critic_kind!r}")
        min_prior_dim = 0 if self.prior_kind == "none" else 1
        if type(self.num_particles) is not int or self.num_particles < min_prior_dim:
            raise ValueError("num_particles must be a positive integer (or >= 0 when prior_kind == 'none')")
        if type(self.z_dim) is not int or self.z_dim < min_prior_dim:
            raise ValueError("z_dim must be a positive integer (or >= 0 when prior_kind == 'none')")
        if not math.isfinite(self.sigma_rel) or self.sigma_rel < 0.0:
            raise ValueError("sigma_rel must be finite and nonnegative")
        if self.prior_kind == "mog" and self.sigma_rel <= 0.0:
            raise ValueError("prior_kind='mog' requires positive sigma_rel (e.g. 0.025)")
        if type(self.standardize) is not bool:
            raise ValueError("standardize must be a bool")
        if not math.isfinite(self.prior_reg) or self.prior_reg < 0.0:
            raise ValueError("prior_reg must be finite and nonnegative")
        if type(self.rank) is not int or self.rank < 1:
            raise ValueError("rank must be a positive integer")
        if not math.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError("alpha must be finite and positive")
        if type(self.mlp_width) is not int or self.mlp_width < 1:
            raise ValueError("mlp_width must be a positive integer")
        if type(self.critic_width) is not int or self.critic_width < 2:
            raise ValueError("critic_width must be an integer >= 2")
        if type(self.batch_size) is not int or not 2 <= self.batch_size <= 512:
            raise ValueError("batch_size must be an integer in [2, 512]")
        if type(self.total_steps) is not int or self.total_steps < 1:
            raise ValueError("total_steps must be a positive integer")
        for field_name in ("lr", "d_lr_mult", "prior_lr_mult"):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{field_name} must be finite and positive")
        if isinstance(self.noise_sigma, bool) or not math.isfinite(self.noise_sigma) or self.noise_sigma < 0.0:
            raise ValueError("noise_sigma must be finite and nonnegative")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63 - 1000:
            raise ValueError("seed must be a valid nonnegative integer")
        if not self.targets or any(not isinstance(t, str) or not t for t in self.targets):
            raise ValueError("targets must be a nonempty tuple of module-name suffixes")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["targets"] = list(self.targets)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RawV20Config:
        payload = dict(data)
        if "targets" in payload and isinstance(payload["targets"], list):
            payload["targets"] = tuple(payload["targets"])
        return cls(**payload)

    def recipe_overrides(self) -> dict[str, Any]:
        overrides: dict[str, Any] = {
            "lr": float(self.lr),
            "d_lr_mult": float(self.d_lr_mult),
            "prior_lr_mult": float(self.prior_lr_mult),
            "training_precision": self.training_precision,
        }
        if self.prior_kind != "none":
            overrides.update(
                prior_kind=self.prior_kind,
                sigma_rel=float(self.sigma_rel),
                standardize=bool(self.standardize),
                prior_reg=float(self.prior_reg),
            )
        return overrides


def make_raw_v20_prior(config: RawV20Config, *, device: torch.device | str | None = None) -> nn.Module | None:
    """Instantiate ParticleGAN's native ParticlePrior or MoGParticlePrior from config.preset."""
    if config.prior_kind == "none":
        return None
    recipe = training_backend.recipe(
        config.preset,
        ema_decay=0.0,
        batch_size=config.batch_size,
        total_steps=config.total_steps,
        num_particles=config.num_particles,
        z_dim=config.z_dim,
        **config.recipe_overrides(),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed + 101)
        prior = recipe.make_prior()
    if device is not None:
        prior = prior.to(device=torch.device(device), dtype=torch.float32)
    else:
        prior = prior.to(dtype=torch.float32)
    return prior


class SharedDirectMLP(nn.Module):
    """Shared 3-hidden-layer LeakyReLU mixer over [h, z] (or [h] when prior_kind='none')."""

    def __init__(self, in_dim: int, hidden_width: int, out_dim: int) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_width = int(hidden_width)
        self.out_dim = int(out_dim)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_width),
            nn.LeakyReLU(0.2),
            nn.Linear(self.hidden_width, self.hidden_width),
            nn.LeakyReLU(0.2),
            nn.Linear(self.hidden_width, self.hidden_width),
            nn.LeakyReLU(0.2),
            nn.Linear(self.hidden_width, self.out_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class DirectPriorBranch(nn.Module):
    """Per-site rank-r bottleneck conditioned directly on sampled z (zero router, zero softmax)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int,
        alpha: float,
        shared_mlp: SharedDirectMLP,
        z_dim: int,
    ) -> None:
        super().__init__()
        if not isinstance(shared_mlp, SharedDirectMLP):
            raise ValueError("DirectPriorBranch requires a SharedDirectMLP instance")
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale_factor = float(alpha) / float(rank)
        self.z_dim = int(z_dim)
        # Keep the shared mixer non-registered here so DirectPriorAdapter owns it once.
        object.__setattr__(self, "_shared_mlp", shared_mlp)

    @property
    def shared_mlp(self) -> SharedDirectMLP:
        return self._shared_mlp

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        h = self.down(x.float())
        if self.z_dim > 0:
            if z is None:
                raise RuntimeError(
                    "DirectPriorAdapter requires an active latent z; call set_latent(z) or using_latent(z)"
                )
            z_t = z.to(device=h.device, dtype=h.dtype)
            if z_t.ndim == 1:
                z_t = z_t.unsqueeze(0)
            if z_t.ndim != 2 or z_t.shape[1] != self.z_dim:
                raise ValueError(f"Expected latent shape [B, {self.z_dim}], got {tuple(z.shape)}")
            if z_t.shape[0] == 1 and h.shape[0] != 1:
                z_t = z_t.expand(h.shape[0], -1)
            elif z_t.shape[0] != h.shape[0]:
                raise ValueError(f"Latent batch {z_t.shape[0]} differs from activation batch {h.shape[0]}")
            view_shape = (h.shape[0],) + (1,) * (h.ndim - 2) + (self.z_dim,)
            z_broadcast = z_t.reshape(view_shape).expand(*h.shape[:-1], self.z_dim)
            mixed = self._shared_mlp(torch.cat((h, z_broadcast), dim=-1))
        else:
            mixed = self._shared_mlp(h)
        return self.up(mixed) * self.scale_factor


class _RepeatableLatentScaleContext:
    """Capture both slider scale and active latent z across gradient-checkpoint recomputation."""

    def __init__(self, adapter: DirectPriorAdapter, scale: float, z: torch.Tensor | None) -> None:
        self._adapter = adapter
        self._scale = scale
        self._z = z
        self._stack: list[Any] = []

    def __enter__(self) -> None:
        ctx = self._adapter.using(self._scale, self._z)
        self._stack.append(ctx)
        ctx.__enter__()

    def __exit__(self, *exc: Any) -> Any:
        return self._stack.pop().__exit__(*exc)


def _checkpoint_latent_contexts(adapter: DirectPriorAdapter, scale: float, z: torch.Tensor | None):
    return (
        _RepeatableLatentScaleContext(adapter, scale, z),
        _RepeatableLatentScaleContext(adapter, scale, z),
    )


def _bind_latent_gradient_checkpointing(root: nn.Module, adapter: DirectPriorAdapter) -> None:
    """Bind gradient checkpointing on ``root`` to capture ``(scale, active_z)`` per forward."""
    from torch.utils.checkpoint import checkpoint

    if not getattr(root, "is_gradient_checkpointing", False):
        return

    def checkpoint_fn(function: Any, *args: Any, **kwargs: Any) -> Any:
        scale = adapter.scale
        z = adapter.get_latent()
        return checkpoint(
            function,
            *args,
            use_reentrant=False,
            context_fn=lambda: _checkpoint_latent_contexts(adapter, scale, z),
            **kwargs,
        )

    enable = getattr(root, "enable_gradient_checkpointing", None)
    if callable(enable):
        enable(gradient_checkpointing_func=checkpoint_fn)
        return
    enable = getattr(root, "gradient_checkpointing_enable", None)
    if callable(enable) and "gradient_checkpointing_kwargs" in inspect.signature(enable).parameters:
        enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False,
                "context_fn": lambda: _checkpoint_latent_contexts(adapter, adapter.scale, adapter.get_latent()),
            }
        )
        return
    raise ValueError(
        "Enabled gradient checkpointing on model has no replaceable public hook "
        "(expected enable_gradient_checkpointing or gradient_checkpointing_enable)"
    )


class DirectPriorAdapter(nn.Module):
    """Hook-attached adapter conditioned directly on a native ParticleGAN prior (no softmax/router)."""

    def __init__(
        self,
        model: nn.Module,
        config: RawV20Config,
        *,
        prior: nn.Module | None = None,
        target_names: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(config, RawV20Config):
            raise TypeError(f"Expected RawV20Config, got {type(config).__name__}")
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("Freeze the base model before attaching DirectPriorAdapter")
        if config.prior_kind == "none":
            if prior is not None:
                raise ValueError("prior must be None when config.prior_kind == 'none'")
            effective_z_dim = 0
        else:
            if prior is None or not isinstance(prior, nn.Module) or not isinstance(getattr(prior, "z", None), nn.Parameter):
                raise ValueError("prior must be a native ParticlePrior/MoGParticlePrior when prior_kind != 'none'")
            if tuple(prior.z.shape) != (config.num_particles, config.z_dim):
                raise ValueError(
                    f"prior.z shape {tuple(prior.z.shape)} differs from config "
                    f"({config.num_particles}, {config.z_dim})"
                )
            effective_z_dim = config.z_dim

        modules = dict(model.named_modules())
        if target_names is None:
            resolved_names = tuple(
                name
                for name, mod in model.named_modules()
                if isinstance(mod, nn.Linear) and any(name.endswith(suffix) for suffix in config.targets)
            )
        else:
            resolved_names = tuple(target_names)
            for name in resolved_names:
                if name not in modules or not isinstance(modules[name], nn.Linear):
                    raise ValueError(f"Target module {name!r} is missing or not nn.Linear")
        if not resolved_names:
            raise ValueError(f"No target nn.Linear modules found matching suffixes {config.targets!r}")
        if len(set(resolved_names)) != len(resolved_names):
            raise ValueError("Target module names must be unique")

        self.config = config
        self.names = self.target_names = resolved_names
        self.z_dim = effective_z_dim
        self.prior = prior
        self.shared_mlp = SharedDirectMLP(config.rank + effective_z_dim, config.mlp_width, config.rank)
        self.branches = nn.ModuleList(
            [
                DirectPriorBranch(
                    modules[name].in_features,
                    modules[name].out_features,
                    rank=config.rank,
                    alpha=config.alpha,
                    shared_mlp=self.shared_mlp,
                    z_dim=effective_z_dim,
                )
                for name in resolved_names
            ]
        )

        object.__setattr__(self, "_model", model)
        self._scale: float = 1.0
        self._active_z: torch.Tensor | None = None
        self._handles: list[Any] = []
        self._restore_native = native_cleanup(model)
        self._closed = False
        try:
            for index, name in enumerate(resolved_names):
                self._handles.append(modules[name].register_forward_hook(self._make_hook(index)))
            _bind_latent_gradient_checkpointing(model, self)
        except BaseException:
            self.close()
            raise

    @classmethod
    def from_config(
        cls,
        model: nn.Module,
        config: RawV20Config,
        *,
        target_names: Sequence[str] | None = None,
        device: torch.device | str | None = None,
    ) -> DirectPriorAdapter:
        prior = make_raw_v20_prior(config)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            adapter = cls(model, config, prior=prior, target_names=target_names)
        if device is not None:
            adapter = adapter.to(device=torch.device(device), dtype=torch.float32)
        else:
            adapter = adapter.to(dtype=torch.float32)
        return adapter

    @classmethod
    def from_raw_checkpoint(
        cls,
        model: nn.Module,
        path: str | Path,
        *,
        device: torch.device | str | None = None,
    ) -> tuple[DirectPriorAdapter, dict[str, Any]]:
        ckpt_path = Path(path)
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as handle:
            raw_meta = (handle.metadata() or {}).get("raw_v20")
            if not raw_meta:
                raise ValueError(f"Missing raw_v20 metadata in checkpoint: {ckpt_path}")
            meta = json.loads(raw_meta)
        if meta.get("schema") != RAW_V20_CHECKPOINT_SCHEMA:
            raise ValueError(f"Unexpected raw_v20 checkpoint schema: {meta.get('schema')!r}")
        config = RawV20Config.from_dict(meta["config"])
        target_names = tuple(meta["target_names"])
        adapter = cls.from_config(model, config, target_names=target_names, device=device)
        try:
            loaded = load_safetensors(str(ckpt_path), device="cpu")
            medoid_tensor = loaded.pop(_MEDOID_TENSOR_KEY, None)
            adapter.load_raw_state_dict(loaded)
            if adapter.prior is not None:
                medoid_z = adapter.compute_medoid_z()
                if medoid_tensor is not None and medoid_z is not None:
                    if not torch.allclose(medoid_z.cpu(), medoid_tensor.cpu(), atol=1e-6, rtol=1e-5):
                        raise ValueError("Checkpoint z_medoid disagrees with restored prior table")
                adapter.set_latent(medoid_z)
            return adapter, meta
        except BaseException:
            adapter.close()
            raise

    def _make_hook(self, index: int):
        branch = self.branches[index]

        def adapt(_module: nn.Module, inputs: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
            if self._scale == 0.0:
                return output
            delta = branch(inputs[0], self._active_z)
            return output + (delta * self._scale).to(output.dtype)

        return adapt

    @property
    def scale(self) -> float:
        return self._scale

    def set_scale(self, scale: float) -> None:
        value = float(scale)
        if isinstance(scale, bool) or not math.isfinite(value):
            raise ValueError("Slider scale must be a finite float")
        self._scale = value

    @contextmanager
    def scaled(self, scale: float):
        previous = self._scale
        self.set_scale(scale)
        try:
            yield self
        finally:
            self._scale = previous

    def set_latent(self, z: torch.Tensor | None) -> None:
        if z is None:
            self._active_z = None
            return
        if not isinstance(z, torch.Tensor):
            raise TypeError(f"Expected latent Tensor or None, got {type(z).__name__}")
        if self.z_dim == 0:
            raise ValueError("Cannot bind latent z when config.prior_kind == 'none'")
        if z.ndim == 1:
            z = z.unsqueeze(0)
        if z.ndim != 2 or z.shape[1] != self.z_dim:
            raise ValueError(f"Expected latent shape [B, {self.z_dim}], got {tuple(z.shape)}")
        self._active_z = z

    def get_latent(self) -> torch.Tensor | None:
        return self._active_z

    @contextmanager
    def using_latent(self, z: torch.Tensor | None):
        previous = self._active_z
        self.set_latent(z)
        try:
            yield self
        finally:
            self._active_z = previous

    @contextmanager
    def using(self, scale: float, z: torch.Tensor | None):
        previous_scale = self._scale
        previous_z = self._active_z
        self.set_scale(scale)
        self.set_latent(z)
        try:
            yield self
        finally:
            self._scale = previous_scale
            self._active_z = previous_z

    @torch.no_grad()
    def compute_medoid_index(self) -> int | None:
        if self.prior is None:
            return None
        means = _prior_means(self.prior).detach().float()
        center = means.mean(dim=0, keepdim=True)
        dists = (means - center).square().sum(dim=-1)
        return int(torch.argmin(dists).item())

    @torch.no_grad()
    def compute_medoid_z(self) -> torch.Tensor | None:
        idx = self.compute_medoid_index()
        if idx is None or self.prior is None:
            return None
        means = _prior_means(self.prior).detach()
        return means[idx : idx + 1].clone()

    @torch.no_grad()
    def get_particle_z(self, k: int) -> torch.Tensor | None:
        if self.prior is None:
            return None
        if type(k) is not int or not 0 <= k < len(self.prior.z):
            raise IndexError(f"Particle index {k} out of range [0, {len(self.prior.z)})")
        means = _prior_means(self.prior).detach()
        return means[k : k + 1].clone()

    @staticmethod
    def _is_raw_inference_key(key: str, value: Any) -> bool:
        if not isinstance(value, torch.Tensor):
            return False
        # Exclude training-only buffers attached dynamically by Recipe.apply_prior_policy().
        if key.startswith("prior.moment_tether_"):
            return False
        return True

    def export_raw_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            key: value.detach().cpu().contiguous()
            for key, value in self.state_dict().items()
            if self._is_raw_inference_key(key, value)
        }

    def load_raw_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        expected = {
            key: value
            for key, value in self.state_dict().items()
            if self._is_raw_inference_key(key, value)
        }
        if set(state.keys()) != set(expected.keys()):
            missing = sorted(set(expected) - set(state))
            unexpected = sorted(set(state) - set(expected))
            raise ValueError(f"Adapter raw state_dict key mismatch (missing={missing}, unexpected={unexpected})")
        validated: dict[str, torch.Tensor] = {}
        for key, target in expected.items():
            incoming = state[key]
            if (
                not isinstance(incoming, torch.Tensor)
                or incoming.shape != target.shape
                or incoming.dtype != target.dtype
                or not torch.isfinite(incoming).all()
            ):
                raise ValueError(f"Invalid tensor for key {key!r}")
            validated[key] = incoming.detach().to(device=target.device, dtype=target.dtype, copy=True)
        # Preserve non-tensor _extra_state and any training-only buffers cleanly.
        full_state = self.state_dict()
        full_state.update(validated)
        self.load_state_dict(full_state, strict=True)

    def close(self) -> None:
        if self._closed:
            return
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if self._restore_native is not None:
            self._restore_native()
            self._restore_native = None
        self._closed = True


class PlainNormlessCritic(nn.Module):
    """Plain norm-less conditional critic over (x, neutral) with zero spectral norm or antisymmetry."""

    def __init__(self, channels: int = 16, *, kind: str = "conv", width: int = 128) -> None:
        super().__init__()
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer")
        if kind not in ("conv", "mlp"):
            raise ValueError(f"critic kind must be 'conv' or 'mlp', got {kind!r}")
        if type(width) is not int or width < 2:
            raise ValueError("critic width must be an integer >= 2")
        self.channels = channels
        self.kind = kind
        self.width = width
        self.score_bound = 0
        if kind == "conv":
            c1 = max(16, width // 2)
            self.features = nn.Sequential(
                nn.Conv2d(channels * 2, c1, kernel_size=3, stride=2, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(c1, width, kernel_size=3, stride=2, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1),
                nn.LeakyReLU(0.2),
            )
            self.head = nn.Linear(width, 1)
        else:
            self.net = nn.Sequential(
                nn.Linear(channels * 2, width),
                nn.GELU(),
                nn.Linear(width, width),
                nn.GELU(),
                nn.Linear(width, 1),
            )

    def _align_condition(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"Expected 4D velocity tensor [B, {self.channels}, H, W], got {tuple(x.shape)}")
        if cond.ndim == 4:
            if cond.shape != x.shape:
                raise ValueError(
                    f"Condition tensor shape {tuple(cond.shape)} must match velocity shape {tuple(x.shape)} "
                    "(neutral velocity only; target must never be packed into cond)"
                )
            return cond
        if cond.ndim == 2 and cond.shape[0] == x.shape[0] and cond.shape[1] == x[0].numel():
            return cond.reshape(x.shape)
        raise ValueError(
            f"Invalid condition shape {tuple(cond.shape)} for velocity {tuple(x.shape)} "
            "(expected neutral velocity [B, C, H, W] or flattened [B, C*H*W])"
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c = self._align_condition(x, cond)
        joined = torch.cat((x, c), dim=1)
        if self.kind == "conv":
            h = self.features(joined)
            return self.head(h.mean(dim=(2, 3)))
        sites = joined.movedim(1, -1)
        return self.net(sites).flatten(1).mean(dim=1, keepdim=True)


class _NeutralConditionProvider:
    """Lazy row wrapper exposing strictly ``row.neutral`` as critic conditioning (never ``target``)."""

    def __init__(self, rows: Any) -> None:
        self.rows = rows
        self.response_shape = tuple(rows.response_shape)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Any:
        return self.rows[index]

    def identity(self) -> dict[str, Any]:
        return {"condition": "neutral-only-v1", "source": self.rows.identity()}

    def conditions(self, indices: torch.Tensor) -> torch.Tensor:
        pieces = []
        for idx in indices.tolist():
            row = self.rows[int(idx)]
            if tuple(row.neutral.shape) != self.response_shape:
                raise ValueError("Frozen neutral shape differs from provider response_shape")
            pieces.append(row.neutral.detach())
        return torch.cat(pieces, dim=0)


class RawV20Game:
    """Raw ParticleGAN unified_v20 conditional slider game with zero special-case hacks."""

    def __init__(
        self,
        backend: Any,
        prepared_rows: Any,
        adapter: DirectPriorAdapter,
        config: RawV20Config,
        *,
        critic: PlainNormlessCritic | None = None,
        channels: int | None = None,
        boundary_mode: str | None = None,
        pg_source_profile: str = PG_SOURCE_PROFILE,
        device: torch.device | str | None = None,
    ) -> None:
        if not isinstance(adapter, DirectPriorAdapter):
            raise TypeError(f"Expected DirectPriorAdapter, got {type(adapter).__name__}")
        if not isinstance(config, RawV20Config):
            raise TypeError(f"Expected RawV20Config, got {type(config).__name__}")
        if getattr(backend, "network", None) is not adapter:
            raise ValueError("backend.network must be the supplied DirectPriorAdapter instance")
        if adapter.config != config:
            raise ValueError("adapter.config must match the supplied RawV20Config")

        is_provider = callable(getattr(prepared_rows, "identity", None))
        if is_provider:
            response_shape = tuple(prepared_rows.response_shape)
            rows_arg: Any = _NeutralConditionProvider(prepared_rows)
            cond_arg = None
        else:
            rows_tuple = tuple(prepared_rows)
            if len(rows_tuple) < 2:
                raise ValueError("at least two frozen response rows required")
            response_shape = tuple(rows_tuple[0].target.shape)
            rows_arg = rows_tuple
            cond_arg = torch.cat([row.neutral.detach() for row in rows_tuple], dim=0)

        if len(response_shape) != 4 or response_shape[0] != 1:
            raise ValueError(f"Expected 4D [1, C, H, W] velocity rows, got shape {response_shape}")
        inferred_channels = int(response_shape[1])
        if channels is not None and int(channels) != inferred_channels:
            raise ValueError(f"channels={channels} disagrees with row channel count {inferred_channels}")

        adapter_device = next(adapter.parameters()).device
        resolved_device = torch.device(device) if device is not None else adapter_device
        if resolved_device != adapter_device:
            adapter.to(device=resolved_device, dtype=torch.float32)

        if critic is None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config.seed + 202)
                critic = PlainNormlessCritic(
                    inferred_channels,
                    kind=config.critic_kind,
                    width=config.critic_width,
                )
            critic = critic.to(device=resolved_device, dtype=torch.float32)
        else:
            if not isinstance(critic, PlainNormlessCritic):
                raise TypeError(f"Expected PlainNormlessCritic, got {type(critic).__name__}")
            critic = critic.to(device=resolved_device, dtype=torch.float32)

        resolved_boundary_mode = (
            boundary_mode
            if boundary_mode is not None
            else ("strict" if config.preset == DEFAULT_PRESET else "upstream_settlement")
        )
        self.config = config
        self.adapter = adapter
        self.backend = backend
        self.engine = ConditionalParticleGAN(
            backend,
            rows_arg,
            critic,
            conditions=cond_arg,
            prior=adapter.prior,
            target_mode="direct",
            response_domain="continuous_field",
            response_scale=1.0,
            preset=config.preset,
            batch_size=config.batch_size,
            seed=config.seed,
            total_steps=config.total_steps,
            sigma=config.noise_sigma,
            recipe_overrides=config.recipe_overrides(),
            sampling="balanced",
            optimizer_dense_profile="recipe",
            pg_source_profile=pg_source_profile,
            penalty_input_domain="auto",
            boundary_mode=resolved_boundary_mode,
            ema_decay=None,
        )
        recipe = self.engine.recipe
        expected_optimizer_family = f"{config.preset}_equil"
        if (
            recipe.effective_critic_formulation not in SUPPORTED_RAW_PRESETS
            or recipe.effective_critic_formulation != config.preset
            or recipe.optimizer_family not in ("unified_v20_equil", "unified_v21_equil", "unified_v22_equil")
            or recipe.optimizer_family != expected_optimizer_family
            or recipe.ema_decay != 0.0
        ):
            raise RuntimeError(
                f"Unexpected recipe resolved for RawV20Game: preset={config.preset!r}, "
                f"effective_critic_formulation={recipe.effective_critic_formulation!r}, "
                f"optimizer_family={recipe.optimizer_family!r}, ema_decay={recipe.ema_decay!r}"
            )
        if (
            recipe.lr_floor != 1.0
            or recipe.resolved_network_lr_floor != 1.0
            or recipe.reg_coeff_end is not None
        ):
            raise RuntimeError(f"{config.preset} must keep constant LR and penalty across 0..total_steps")

    @property
    def completed_steps(self) -> int:
        return self.engine.completed_steps

    @property
    def recipe(self) -> Any:
        return self.engine.recipe

    @property
    def prior(self) -> nn.Module | None:
        return self.engine.prior

    @property
    def critic(self) -> PlainNormlessCritic:
        return self.engine.critic

    @property
    def opt_g(self) -> Any:
        return self.engine.opt_g

    @property
    def opt_d(self) -> Any:
        return self.engine.opt_d

    @property
    def loss(self) -> Any:
        return self.engine.loss

    @property
    def penalty(self) -> Any:
        return self.engine.penalty

    @property
    def spread(self) -> Any:
        return self.engine.spread

    @property
    def signature(self) -> dict[str, Any]:
        return self.engine.signature

    def _current_lrs(self) -> tuple[float, float, float | None]:
        prior_id = id(self.prior.z) if self.prior is not None else None
        lr_g: float | None = None
        lr_prior: float | None = None
        for group in self.opt_g.param_groups:
            ids = {id(p) for p in group["params"]}
            if prior_id is not None and ids == {prior_id}:
                lr_prior = float(group["lr"])
            elif lr_g is None:
                lr_g = float(group["lr"])
        lr_d = float(self.opt_d.param_groups[0]["lr"])
        return float(lr_g if lr_g is not None else self.config.lr), lr_d, lr_prior

    def step(self) -> dict[str, Any]:
        metrics = self.engine.step()
        lr_g, lr_d, lr_prior = self._current_lrs()
        metrics["sampled_prior_indices"] = self.engine._last_sampled_prior_indices
        metrics["lr_g"] = lr_g
        metrics["lr_d"] = lr_d
        metrics["lr_prior"] = lr_prior
        return metrics

    def compute_medoid_index(self) -> int | None:
        return self.adapter.compute_medoid_index()

    def compute_medoid_z(self) -> torch.Tensor | None:
        return self.adapter.compute_medoid_z()

    def get_particle_z(self, k: int) -> torch.Tensor | None:
        return self.adapter.get_particle_z(k)

    @torch.no_grad()
    def evaluate(
        self,
        index: int,
        *,
        z: torch.Tensor | None = None,
        scale: float = 1.0,
        seed: int = 0,
    ) -> torch.Tensor:
        resolved_z = z if z is not None else self.compute_medoid_z()
        with self.adapter.using(scale=scale, z=resolved_z):
            return self.engine.evaluate(index, seed=seed)

    def export_raw_checkpoint(
        self,
        path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.engine._failed:
            raise RuntimeError("cannot export an incomplete failed update")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tensors = self.adapter.export_raw_state_dict()
        medoid_idx = self.compute_medoid_index()
        medoid_z = self.compute_medoid_z()
        if medoid_z is not None:
            tensors[_MEDOID_TENSOR_KEY] = medoid_z.detach().cpu().contiguous()
        prior_sigma = _prior_sigma_value(self.prior)
        payload_meta: dict[str, Any] = {
            "schema": RAW_V20_CHECKPOINT_SCHEMA,
            "config": self.config.to_dict(),
            "completed_steps": int(self.completed_steps),
            "target_names": list(self.adapter.target_names),
            "medoid_index": medoid_idx,
            "prior_sigma": prior_sigma,
            "extra_metadata": dict(metadata or {}),
        }
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        save_safetensors(
            tensors,
            str(tmp_path),
            metadata={"raw_v20": json.dumps(payload_meta, sort_keys=True)},
        )
        tmp_path.replace(out_path)
        return {
            "path": str(out_path),
            "sha256": _file_sha256(out_path),
            "step": int(self.completed_steps),
            "medoid_index": medoid_idx,
            "prior_sigma": prior_sigma,
        }

    def load_raw_checkpoint(self, path: str | Path) -> dict[str, Any]:
        ckpt_path = Path(path)
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as handle:
            raw_meta = (handle.metadata() or {}).get("raw_v20")
            if not raw_meta:
                raise ValueError(f"Missing raw_v20 metadata in checkpoint: {ckpt_path}")
            meta = json.loads(raw_meta)
        if meta.get("schema") != RAW_V20_CHECKPOINT_SCHEMA:
            raise ValueError(f"Unexpected raw_v20 checkpoint schema: {meta.get('schema')!r}")
        if meta.get("config") != self.config.to_dict():
            raise ValueError("RAW checkpoint config differs from live RawV20Game config")
        if tuple(meta.get("target_names", ())) != self.adapter.target_names:
            raise ValueError("RAW checkpoint target_names differ from live adapter")
        loaded = load_safetensors(str(ckpt_path), device="cpu")
        medoid_tensor = loaded.pop(_MEDOID_TENSOR_KEY, None)
        self.adapter.load_raw_state_dict(loaded)
        if self.prior is not None:
            medoid_z = self.compute_medoid_z()
            if medoid_tensor is not None and medoid_z is not None:
                if not torch.allclose(medoid_z.cpu(), medoid_tensor.cpu(), atol=1e-6, rtol=1e-5):
                    raise ValueError("RAW checkpoint z_medoid disagrees with restored prior table")
            self.adapter.set_latent(medoid_z)
        return meta

    def save_full_checkpoint(self, path: str | Path) -> dict[str, Any]:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        medoid_idx = self.compute_medoid_index()
        medoid_z = self.compute_medoid_z()
        packet = {
            "schema": RAW_V20_FULL_SCHEMA,
            "config": self.config.to_dict(),
            "completed_steps": int(self.completed_steps),
            "prior_sigma": _prior_sigma_value(self.prior),
            "medoid_index": medoid_idx,
            "z_medoid": None if medoid_z is None else medoid_z.detach().cpu().clone(),
            "engine_state": self.engine.state_dict(),
        }
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        torch.save(packet, str(tmp_path))
        tmp_path.replace(out_path)
        return {
            "path": str(out_path),
            "sha256": _file_sha256(out_path),
            "step": int(self.completed_steps),
        }

    def load_full_checkpoint(self, path: str | Path) -> None:
        ckpt_path = Path(path)
        packet = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if not isinstance(packet, dict) or packet.get("schema") != RAW_V20_FULL_SCHEMA:
            raise ValueError("Invalid raw_v20 full checkpoint schema")
        if packet.get("config") != self.config.to_dict():
            raise ValueError("Full checkpoint config differs from live RawV20Game config")
        self.engine.load_state_dict(packet["engine_state"])
        saved_sigma = packet.get("prior_sigma")
        live_sigma = _prior_sigma_value(self.prior)
        if saved_sigma is not None and live_sigma is not None:
            if not math.isclose(saved_sigma, live_sigma, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(f"Restored prior_sigma {live_sigma} differs from checkpoint {saved_sigma}")


__all__ = [
    "DEFAULT_TARGETS",
    "DirectPriorAdapter",
    "DirectPriorBranch",
    "PlainNormlessCritic",
    "RAW_V20_CHECKPOINT_SCHEMA",
    "RAW_V20_FULL_SCHEMA",
    "RawV20Config",
    "RawV20Game",
    "SUPPORTED_RAW_PRESETS",
    "SharedDirectMLP",
    "make_raw_v20_prior",
]
