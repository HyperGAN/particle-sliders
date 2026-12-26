"""Sampling-invariant, model-independent slider isolation primitives.

Provides two composable mechanisms that operate strictly outside the
adversarial ParticleGAN game and never modify inference sampling:

1. ``targets`` seat (pre-training target cleanup):
   - :func:`anchor_target_residuals`: blind per-position residual deadzone
     anchoring across native 2D/3D/4D/5D response domains.
   - :func:`cross_context_delta`, :func:`cross_context_correction`,
     :func:`symmetric_pair_correction`, :func:`multi_context_adjust`:
     counterfactual cross-context contrast restoration protecting scene,
     subject, and context identity against prompt-cue washout.

2. ``export`` seat (post-training weight-space calibration):
   - :func:`extract_up_sites`, :class:`PairedUpCalibrator`,
     :func:`calibrated_export`, :func:`apply_calibration`:
     non-timed output-Jacobian calibration of adapter output projections
     using grouped cross-validation, orthonormal column-span conditioning,
     per-branch trust bounds, CV null-fallback, and optional nonlinear
     validation damping. Exported weights retain identical tensor shapes,
     zero runtime hooks, constant scalar dial semantics, and exact OFF parity.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn

__all__ = [
    "anchor_target_residuals",
    "CrossContextRule",
    "cross_context_delta",
    "cross_context_correction",
    "symmetric_pair_correction",
    "multi_context_adjust",
    "CalibrationExample",
    "UpSite",
    "CalibrationConfig",
    "CalibrationReport",
    "extract_up_sites",
    "PairedUpCalibrator",
    "calibrated_export",
    "apply_calibration",
]


# ---------------------------------------------------------------------------
# Shared domain helpers
# ---------------------------------------------------------------------------

def _resolve_channel_axis(ndim: int, channel_axis: int) -> int:
    if type(channel_axis) is not int or ndim < 2:
        raise ValueError(
            f"Expected ndim >= 2 and integer channel_axis, got ndim={ndim}, channel_axis={channel_axis!r}"
        )
    if not -ndim <= channel_axis < ndim:
        raise ValueError(f"channel_axis {channel_axis} out of range for ndim={ndim}")
    axis = channel_axis % ndim
    if axis == 0:
        raise ValueError("channel_axis must select a non-batch dimension")
    return axis


def _to_rtc(tensor: Tensor, channel_axis: int) -> tuple[Tensor, tuple[int, ...], int]:
    """Move ``channel_axis`` to last dim and flatten interior positions to [R, T, C]."""
    axis = _resolve_channel_axis(tensor.ndim, channel_axis)
    moved = tensor.movedim(axis, -1)
    moved_shape = tuple(moved.shape)
    if moved.ndim == 2:
        return moved.unsqueeze(1), moved_shape, axis
    return moved.reshape(moved_shape[0], -1, moved_shape[-1]), moved_shape, axis


def _from_rtc(rtc: Tensor, moved_shape: tuple[int, ...], axis: int, dtype: torch.dtype) -> Tensor:
    restored = rtc.reshape(moved_shape)
    return restored.movedim(-1, axis).to(dtype=dtype).contiguous()


def _dot_last(x: Tensor, y: Tensor) -> Tensor:
    return (x * y).sum(dim=-1, keepdim=True)


# ---------------------------------------------------------------------------
# 1. Targets seat: blind per-position residual deadzone anchoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def anchor_target_residuals(
    target: Tensor,
    neutral: Tensor,
    *,
    quantile: float = 0.55,
    scale: float = 0.25,
    channel_axis: int = 1,
    min_norm: float = 1e-8,
) -> Tensor:
    """Pin small per-position target residuals back toward ``neutral``.

    Operates blindly on ``(target, neutral)`` before adversarial training with
    zero knowledge of spatial masks or model architecture. Works across native
    2D ``[B, C]``, 3D ``[B, C, P]`` / ``[B, P, C]``, 4D ``[B, C, H, W]``, and
    5D ``[B, C, F, H, W]`` responses via ``channel_axis``.

    - For 2D ``[B, C]`` responses (a single position) or ``quantile <= 0``,
      returns ``target.clone()`` unchanged.
    - For rows whose lower-bulk quantile norm is at most ``min_norm`` (clean
      teachers where most positions are already invariant), leaves the row
      bit-exact unchanged.
    - Otherwise applies firm deadzone shrinkage with lower cutoff
      ``(1 + scale) * q`` and upper cutoff ``(1 + 3 * scale) * q``: residuals
      below the lower cutoff are pinned to ``neutral`` and residuals above the
      upper cutoff remain completely unattenuated.
    """
    if not isinstance(target, Tensor) or not isinstance(neutral, Tensor):
        raise TypeError("target and neutral must be torch.Tensor instances")
    if target.shape != neutral.shape or target.device != neutral.device:
        raise ValueError(
            f"target and neutral must share shape and device, got {target.shape}/{target.device} "
            f"vs {neutral.shape}/{neutral.device}"
        )
    if not target.is_floating_point() or not neutral.is_floating_point():
        raise ValueError("target and neutral must be floating-point tensors")
    axis = _resolve_channel_axis(target.ndim, channel_axis)
    if not math.isfinite(quantile) or quantile >= 1.0:
        raise ValueError(f"quantile must be finite and < 1.0, got {quantile!r}")
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f"scale must be finite and >= 0.0, got {scale!r}")
    if not math.isfinite(min_norm) or min_norm <= 0.0:
        raise ValueError(f"min_norm must be finite and > 0.0, got {min_norm!r}")

    if target.ndim == 2 or quantile <= 0.0 or target.numel() == 0:
        return target.clone()

    t_rtc, moved_shape, _ = _to_rtc(target, axis)
    n_rtc, _, _ = _to_rtc(neutral, axis)
    if t_rtc.shape[1] <= 1:
        return target.clone()

    delta = t_rtc.float() - n_rtc.float()
    energy = delta.norm(dim=-1)  # [B, P] in FP32
    q_val = torch.quantile(energy, float(quantile), dim=1, keepdim=True)  # [B, 1]

    if scale == 0.0:
        raw_factor = (energy > q_val).to(energy.dtype)
    else:
        lo = (1.0 + float(scale)) * q_val
        hi = (1.0 + 3.0 * float(scale)) * q_val
        span = (hi - lo).clamp_min(float(min_norm))
        raw_factor = ((energy - lo) / span).clamp(0.0, 1.0)

    clean_row = q_val <= float(min_norm)
    factor = torch.where(clean_row, torch.ones_like(raw_factor), raw_factor)
    anchored_rtc = n_rtc.float() + delta * factor.unsqueeze(-1)
    # Preserve exact original bits on rows and positions with factor == 1.
    keep_exact = clean_row | (factor >= 1.0)
    out_rtc = torch.where(keep_exact.unsqueeze(-1), t_rtc, anchored_rtc.to(target.dtype))
    return _from_rtc(out_rtc, moved_shape, axis, target.dtype)


# ---------------------------------------------------------------------------
# 2. Targets seat: counterfactual cross-context contrast restoration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CrossContextRule:
    """Hyperparameters for same-state counterfactual contrast restoration."""

    amount: float = 1.0
    radial: float = 0.75
    interaction: float = 0.0
    local: float = 0.25
    guard: float = 0.25
    cap: float = 0.6875
    min_scale: float = 1e-8

    def __post_init__(self) -> None:
        bounds = {
            "amount": (0.0, 2.0),
            "radial": (0.0, 1.0),
            "interaction": (0.0, 1.0),
            "local": (0.0, 1.0),
            "guard": (0.0, 1.0),
            "cap": (0.0, 2.0),
        }
        for field_name, (lo, hi) in bounds.items():
            value = getattr(self, field_name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{field_name} must be a finite number, got {value!r}")
            if not lo <= float(value) <= hi:
                raise ValueError(f"{field_name} must lie in [{lo}, {hi}], got {value!r}")
        if (
            not isinstance(self.min_scale, (int, float))
            or isinstance(self.min_scale, bool)
            or not math.isfinite(self.min_scale)
            or self.min_scale <= 0.0
        ):
            raise ValueError(f"min_scale must be finite and > 0, got {self.min_scale!r}")


def _validate_quad(
    neutral: Tensor,
    positive: Tensor,
    other_neutral: Tensor,
    other_positive: Tensor,
) -> None:
    tensors = (neutral, positive, other_neutral, other_positive)
    if any(not isinstance(x, Tensor) for x in tensors):
        raise TypeError("All four counterfactual responses must be torch.Tensor instances")
    if neutral.ndim < 2 or neutral.numel() == 0:
        raise ValueError(f"Expected non-empty responses with ndim >= 2, got shape {tuple(neutral.shape)}")
    for x in tensors[1:]:
        if x.shape != neutral.shape or x.device != neutral.device or not x.is_floating_point():
            raise ValueError(
                "All four counterfactual responses must share shape, device, and floating-point dtype"
            )
    if not neutral.is_floating_point():
        raise ValueError("Counterfactual responses must be floating-point tensors")


def _compute_cross_delta_rtc(d: Tensor, a: Tensor, b: Tensor, rule: CrossContextRule) -> Tensor:
    """Core FP32 counterfactual contrast restoration on [R, T, C] tensors."""
    tiny = float(rule.min_scale)

    def pool(v: Tensor) -> Tensor:
        if v.shape[-2] == 1 or rule.local == 1.0:
            return v
        return torch.lerp(v.mean(dim=-2, keepdim=True), v, float(rule.local))

    aa = pool(_dot_last(a, a))
    bb = pool(_dot_last(b, b))
    ab = pool(_dot_last(a, b))

    # Axial dilution recovery vs rotation-safe radial length restoration.
    along_a = ((aa - ab).relu() / (aa + tiny)) * a
    along_b = (((aa + tiny) / (bb + tiny)).sqrt() - 1.0).relu() * b
    loss = torch.lerp(along_a, along_b, float(rule.radial))
    if rule.interaction > 0.0:
        loss = torch.lerp(loss, a - b, float(rule.interaction))

    # Guard against undoing intentional replacement or reversal.
    if rule.guard > 0.0:
        slope = ab.relu() / (aa + tiny)
        s4 = slope.pow(4)
        trust = s4 / (s4 + float(rule.guard) ** 4)
        loss = loss * trust

    loss = float(rule.amount) * loss

    # Cap relative to the row's own requested edit norm (preserves exact null edits).
    size = _dot_last(d, d).sum(dim=-2, keepdim=True)
    change = _dot_last(loss, loss).sum(dim=-2, keepdim=True)
    ratio = (float(rule.cap) * (size / (change + tiny)).sqrt()).clamp_max(1.0)
    return torch.where(size > 0.0, ratio * loss, torch.zeros_like(loss))


@torch.no_grad()
def cross_context_delta(
    neutral: Tensor,
    positive: Tensor,
    other_neutral: Tensor,
    other_positive: Tensor,
    *,
    rule: CrossContextRule = CrossContextRule(),
    channel_axis: int = 1,
) -> Tensor:
    """Return the additive target correction restoring lost inter-context contrast.

    All four tensors must be evaluated at the same frozen generation state
    (same latent/timestep or same autoregressive prefix), differing only in
    conditioning context. Supports 2D, 3D, 4D, and 5D tensors on CPU or CUDA.
    """
    if not isinstance(rule, CrossContextRule):
        raise TypeError("rule must be a CrossContextRule")
    _validate_quad(neutral, positive, other_neutral, other_positive)
    n_rtc, moved_shape, axis = _to_rtc(neutral, channel_axis)
    p_rtc, _, _ = _to_rtc(positive, channel_axis)
    on_rtc, _, _ = _to_rtc(other_neutral, channel_axis)
    op_rtc, _, _ = _to_rtc(other_positive, channel_axis)

    n_f, p_f, on_f, op_f = (t.float() for t in (n_rtc, p_rtc, on_rtc, op_rtc))
    delta_rtc = _compute_cross_delta_rtc(p_f - n_f, 0.5 * (n_f - on_f), 0.5 * (p_f - op_f), rule)
    return _from_rtc(delta_rtc, moved_shape, axis, positive.dtype)


@torch.no_grad()
def cross_context_correction(
    neutral: Tensor,
    positive: Tensor,
    other_neutral: Tensor,
    other_positive: Tensor,
    *,
    rule: CrossContextRule = CrossContextRule(),
    channel_axis: int = 1,
) -> Tensor:
    """Return ``positive`` adjusted with :func:`cross_context_delta`."""
    delta = cross_context_delta(
        neutral,
        positive,
        other_neutral,
        other_positive,
        rule=rule,
        channel_axis=channel_axis,
    )
    return (positive.float() + delta.float()).to(dtype=positive.dtype)


@torch.no_grad()
def symmetric_pair_correction(
    n0: Tensor,
    p0: Tensor,
    n1: Tensor,
    p1: Tensor,
    *,
    rule: CrossContextRule = CrossContextRule(),
    channel_axis: int = 1,
) -> tuple[Tensor, Tensor]:
    """Return equal-and-opposite corrections ``(delta0, delta1)`` with ``delta0 + delta1 == 0``.

    Guarantees zero shift to the pair's mean concept edit while capping
    against the smaller of the two rows' edit norms.
    """
    if not isinstance(rule, CrossContextRule):
        raise TypeError("rule must be a CrossContextRule")
    _validate_quad(n0, p0, n1, p1)
    d0_raw = cross_context_delta(n0, p0, n1, p1, rule=rule, channel_axis=channel_axis).float()
    d1_raw = cross_context_delta(n1, p1, n0, p0, rule=rule, channel_axis=channel_axis).float()
    move = 0.5 * (d0_raw - d1_raw)

    e0 = (p0.float() - n0.float()).flatten(1).square().sum(dim=1)
    e1 = (p1.float() - n1.float()).flatten(1).square().sum(dim=1)
    size = torch.minimum(e0, e1)
    m_sq = move.flatten(1).square().sum(dim=1)
    scale_factor = (float(rule.cap) * (size / (m_sq + float(rule.min_scale))).sqrt()).clamp_max(1.0)
    scale_factor = torch.where(size > 0.0, scale_factor, torch.zeros_like(scale_factor))
    view_shape = (move.shape[0],) + (1,) * (move.ndim - 1)
    delta0 = (move * scale_factor.view(view_shape)).to(dtype=p0.dtype)
    return delta0, -delta0


@torch.no_grad()
def multi_context_adjust(
    neutral: Tensor,
    positive: Tensor,
    other_neutrals: Sequence[Tensor],
    other_positives: Sequence[Tensor],
    *,
    rule: CrossContextRule = CrossContextRule(),
    channel_axis: int = 1,
) -> Tensor:
    """Average counterfactual deltas across ``K >= 1`` partner contexts and adjust ``positive``.

    Averaging over multiple partners suppresses single-partner spatial variance
    that degrades localized edits when ``K == 1``.
    """
    if not isinstance(rule, CrossContextRule):
        raise TypeError("rule must be a CrossContextRule")
    partners_n = tuple(other_neutrals)
    partners_p = tuple(other_positives)
    if not partners_n or len(partners_n) != len(partners_p):
        raise ValueError("other_neutrals and other_positives must be non-empty sequences of equal length")
    deltas = [
        cross_context_delta(
            neutral,
            positive,
            other_n,
            other_p,
            rule=rule,
            channel_axis=channel_axis,
        ).float()
        for other_n, other_p in zip(partners_n, partners_p, strict=True)
    ]
    mean_delta = torch.stack(deltas, dim=0).mean(dim=0)
    return (positive.float() + mean_delta).to(dtype=positive.dtype)


# ---------------------------------------------------------------------------
# 3. Export seat: generalized non-timed output-Jacobian calibration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CalibrationExample:
    """One matched calibration state for post-training output-weight calibration."""

    group: Hashable
    neutral: Tensor
    target: Tensor
    predict: Callable[[], Tensor]
    mask: Tensor | None = None


@dataclass(frozen=True)
class UpSite:
    """One adapter output projection weight eligible for post-training calibration."""

    name: str
    param: nn.Parameter
    rank: int
    out_features: int
    orig_shape: tuple[int, ...]


@dataclass(frozen=True)
class CalibrationConfig:
    """Hyperparameters for non-timed linearized output-projection calibration."""

    objective: str = "paired"
    basis: str = "qr_normalized"
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    ridges: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
    folds: int = 4
    max_branch_op: float = 1.0
    max_rms: float = 0.5
    min_cv_improvement: float = 0.02
    damp_candidates: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    min_gain_ratio: float = 0.95
    min_scale: float = 1e-8

    def __post_init__(self) -> None:
        if self.objective not in ("paired", "paired-push"):
            raise ValueError(f"objective must be 'paired' or 'paired-push', got {self.objective!r}")
        if self.basis not in ("qr_normalized", "right_mul"):
            raise ValueError(f"basis must be 'qr_normalized' or 'right_mul', got {self.basis!r}")
        if not self.alphas or any(not math.isfinite(a) or not 0.0 <= a <= 1.0 for a in self.alphas):
            raise ValueError("alphas must be a non-empty tuple of values in [0, 1]")
        if not self.ridges or any(not math.isfinite(r) or r <= 0.0 for r in self.ridges):
            raise ValueError("ridges must be a non-empty tuple of finite positive values")
        if type(self.folds) is not int or self.folds < 2:
            raise ValueError(f"folds must be an int >= 2, got {self.folds!r}")
        if not math.isfinite(self.max_branch_op) or self.max_branch_op <= 0.0:
            raise ValueError(f"max_branch_op must be > 0, got {self.max_branch_op!r}")
        if not math.isfinite(self.max_rms) or self.max_rms <= 0.0:
            raise ValueError(f"max_rms must be > 0, got {self.max_rms!r}")
        if not math.isfinite(self.min_cv_improvement) or not 0.0 <= self.min_cv_improvement < 1.0:
            raise ValueError(f"min_cv_improvement must lie in [0, 1), got {self.min_cv_improvement!r}")
        if not self.damp_candidates or any(not math.isfinite(d) or d < 0.0 for d in self.damp_candidates):
            raise ValueError("damp_candidates must be a non-empty tuple of finite values >= 0")
        if not math.isfinite(self.min_gain_ratio) or self.min_gain_ratio < 0.0:
            raise ValueError(f"min_gain_ratio must be >= 0, got {self.min_gain_ratio!r}")
        if not math.isfinite(self.min_scale) or self.min_scale <= 0.0:
            raise ValueError(f"min_scale must be > 0, got {self.min_scale!r}")


@dataclass(frozen=True)
class CalibrationReport:
    """Structured diagnostic summary emitted by :class:`PairedUpCalibrator`."""

    objective: str
    basis: str
    num_sites: int
    num_examples: int
    num_groups: int
    alpha: float
    ridge: float
    cv_relative_mse: float | None
    fallback: str | None
    branch_clamped_count: int
    global_trust_multiplier: float
    rms_step: float
    max_branch_op_step: float
    damp_scale: float
    validation_orth_ratio: float | None
    validation_gain_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "basis": self.basis,
            "num_sites": self.num_sites,
            "num_examples": self.num_examples,
            "num_groups": self.num_groups,
            "alpha": self.alpha,
            "ridge": self.ridge,
            "cv_relative_mse": self.cv_relative_mse,
            "fallback": self.fallback,
            "branch_clamped_count": self.branch_clamped_count,
            "global_trust_multiplier": self.global_trust_multiplier,
            "rms_step": self.rms_step,
            "max_branch_op_step": self.max_branch_op_step,
            "damp_scale": self.damp_scale,
            "validation_orth_ratio": self.validation_orth_ratio,
            "validation_gain_ratio": self.validation_gain_ratio,
        }


def _make_site(name: str, param: nn.Parameter) -> UpSite:
    if not isinstance(param, nn.Parameter):
        raise TypeError(f"Expected nn.Parameter for site {name!r}, got {type(param).__name__}")
    if not param.is_floating_point():
        raise ValueError(f"Site {name!r} must be a floating-point parameter, got {param.dtype}")
    if not param.is_contiguous():
        raise ValueError(f"Site {name!r} must be contiguous")
    shape = tuple(int(d) for d in param.shape)
    if len(shape) < 2 or (len(shape) > 2 and any(d != 1 for d in shape[2:])):
        raise ValueError(
            f"Site {name!r} must have 2D [out, rank] or 1x1 conv [out, rank, 1, ...] shape, got {shape}"
        )
    out_features, rank = shape[0], shape[1]
    if out_features < 1 or rank < 1:
        raise ValueError(f"Site {name!r} has non-positive dimensions {shape}")
    return UpSite(name=name, param=param, rank=rank, out_features=out_features, orig_shape=shape)


def _iter_adapter_modules(adapter: Any) -> Iterable[tuple[str, nn.Module]]:
    if isinstance(adapter, nn.Module):
        yield from adapter.named_modules()
        return
    if isinstance(adapter, Mapping):
        for key, item in adapter.items():
            if not isinstance(item, nn.Module):
                raise TypeError(f"Expected nn.Module in adapter mapping at {key!r}")
            for sub_name, mod in item.named_modules():
                full = f"{key}.{sub_name}" if sub_name else str(key)
                yield full, mod
        return
    if isinstance(adapter, (list, tuple)):
        for idx, item in enumerate(adapter):
            if not isinstance(item, nn.Module):
                raise TypeError(f"Expected nn.Module in adapter sequence at index {idx}")
            for sub_name, mod in item.named_modules():
                full = f"{idx}.{sub_name}" if sub_name else str(idx)
                yield full, mod
        return
    raise TypeError(f"Unsupported adapter container {type(adapter).__name__}")


def _peft_active_keys(module: nn.Module, lora_b: Mapping[str, Any]) -> list[str]:
    active = getattr(module, "active_adapters", None)
    if isinstance(active, str):
        keys = [active]
    elif isinstance(active, (list, tuple)):
        keys = list(active)
    else:
        single = getattr(module, "active_adapter", None)
        if isinstance(single, str):
            keys = [single]
        elif isinstance(single, (list, tuple)):
            keys = list(single)
        else:
            keys = list(lora_b.keys())
    return [k for k in keys if k in lora_b]


def _graph_up_parameters(named: Mapping[str, nn.Parameter]) -> Iterable[tuple[str, nn.Parameter]]:
    """Resolve only complete low-rank pairs in HNDL's registered node layout."""
    suffix = "graph.nodes.n_up.weight"
    for name, up in named.items():
        if not (name == suffix or name.endswith("." + suffix)):
            continue
        down = named.get(name.removesuffix(suffix) + "graph.nodes.n_down.weight")
        if down is None or up.ndim != 2 or down.ndim != 2 or up.shape[1] != down.shape[0]:
            raise ValueError(f"Missing or mismatched low-rank graph projection pair at {name!r}")
        if up is down or up.untyped_storage().data_ptr() == down.untyped_storage().data_ptr():
            raise ValueError(f"Aliased graph projection pair at {name!r}")
        yield name, up


def extract_up_sites(
    adapter: Any,
    *,
    params: Mapping[str, nn.Parameter] | Iterable[nn.Parameter] | None = None,
) -> list[UpSite]:
    """Discover output projection weights across supported adapter families.

    Supports ``SharedNetAttentionAdapter`` / ``SharedNetBranch`` /
    ``SharedNetProjection`` (any rank), ``routed_mixer.Branch``,
    ``TinyParticleProjection``, ``LoRANetwork`` / ``LoRAModule`` (``Linear``,
    1x1 ``Conv1d``, 1x1 ``Conv2d``, including heterogeneous ranks), HNDL graph pairs, PEFT
    ``LoraLayer`` (``.lora_B``), or an explicit ``params`` override.
    Rejects aliased storage and non-floating parameters.
    """
    candidates: list[tuple[str, nn.Parameter]] = []
    if params is not None:
        if isinstance(params, Mapping):
            for name, param in params.items():
                candidates.append((str(name), param))
        else:
            for idx, item in enumerate(params):
                if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                    candidates.append((item[0], item[1]))
                else:
                    candidates.append((f"param_{idx}", item))
    else:
        seen_modules: set[int] = set()
        for prefix, mod in _iter_adapter_modules(adapter):
            if id(mod) in seen_modules:
                continue
            seen_modules.add(id(mod))
            # Some graph hosts have no .up or .lora_up property. Others expose
            # both a property and a registered path. Deduplicate by leaf below.
            if prefix == "graph.nodes" or prefix.endswith(".graph.nodes"):
                named = {f"{prefix}.{name}": p for name, p in mod.named_parameters(remove_duplicate=False)}
                candidates.extend(_graph_up_parameters(named))
            up_mod = getattr(mod, "up", None)
            down_mod = getattr(mod, "down", None)
            if isinstance(up_mod, (nn.Linear, nn.Conv1d, nn.Conv2d)) and isinstance(
                down_mod, (nn.Linear, nn.Conv1d, nn.Conv2d)
            ):
                name = f"{prefix}.up.weight" if prefix else "up.weight"
                candidates.append((name, up_mod.weight))
                continue

            lora_up = getattr(mod, "lora_up", None)
            lora_down = getattr(mod, "lora_down", None)
            if isinstance(lora_up, (nn.Linear, nn.Conv1d, nn.Conv2d)) and isinstance(
                lora_down, (nn.Linear, nn.Conv1d, nn.Conv2d)
            ):
                name = f"{prefix}.lora_up.weight" if prefix else "lora_up.weight"
                candidates.append((name, lora_up.weight))
                continue

            lora_b = getattr(mod, "lora_B", None)
            lora_a = getattr(mod, "lora_A", None)
            if isinstance(lora_b, (nn.ModuleDict, Mapping)) and isinstance(
                lora_a, (nn.ModuleDict, Mapping)
            ):
                for key in _peft_active_keys(mod, lora_b):
                    layer = lora_b[key]
                    if isinstance(layer, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                        name = f"{prefix}.lora_B.{key}.weight" if prefix else f"lora_B.{key}.weight"
                        candidates.append((name, layer.weight))

    if not candidates:
        raise ValueError("No eligible adapter output projection sites found")

    sites: list[UpSite] = []
    seen_ids: set[int] = set()
    seen_ptrs: set[int] = set()
    device: torch.device | None = None
    for name, param in candidates:
        if id(param) in seen_ids:
            continue
        site = _make_site(name, param)
        ptr = param.untyped_storage().data_ptr()
        if ptr in seen_ptrs:
            raise ValueError(f"Aliased storage detected across adapter output sites (site {name!r})")
        if device is None:
            device = param.device
        elif param.device != device:
            raise ValueError(f"All adapter output sites must share one device ({device} vs {param.device})")
        seen_ids.add(id(param))
        seen_ptrs.add(ptr)
        sites.append(site)

    if not sites:
        raise ValueError("No eligible adapter output projection sites found")
    return sites


def _apply_mask(tensor: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return tensor
    if mask.device != tensor.device:
        raise ValueError(f"mask device {mask.device} differs from response device {tensor.device}")
    mask_f = mask.to(dtype=tensor.dtype)
    try:
        return tensor * mask_f
    except RuntimeError as exc:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} is not broadcastable to response shape {tuple(tensor.shape)}"
        ) from exc


def _response_components(
    delta: Tensor,
    goal: Tensor,
    *,
    mask: Tensor | None = None,
    min_scale: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Differentiable signed parallel projection and orthogonal norm of ``delta`` vs ``goal``."""
    edit = _apply_mask(delta.float(), mask).reshape(-1)
    wanted = _apply_mask(goal.detach().float(), mask).reshape(-1)
    goal_norm = wanted.norm().clamp_min(min_scale)
    direction = wanted / goal_norm
    parallel = edit.dot(direction)
    residual = edit - parallel * direction
    orth_sq = residual.square().sum()
    if float(orth_sq.detach()) <= min_scale * min_scale:
        other = orth_sq * 0.0
    else:
        other = (orth_sq + min_scale * min_scale).sqrt()
    return parallel, other


def _sym(mat: Tensor) -> Tensor:
    return 0.5 * (mat + mat.mT)


def _normalized_kernel(x: Tensor) -> tuple[Tensor, Tensor]:
    z = x.flatten(1).double()
    raw = _sym(z @ z.T)
    scale = raw.diagonal().mean().clamp_min(1.0e-24)
    return raw / scale, scale


def _build_fold_masks(groups: Sequence[Hashable], max_folds: int, device: torch.device) -> Tensor | None:
    labels = {g: idx for idx, g in enumerate(dict.fromkeys(groups))}
    count = min(max_folds, len(labels))
    if count < 2:
        return None
    fold_ids = torch.tensor([labels[g] % count for g in groups], device=device, dtype=torch.long)
    arange = torch.arange(count, device=device, dtype=torch.long)
    return (fold_ids[None, :] != arange[:, None]).repeat_interleave(2, dim=-1)


def _prepare_site_basis(original_2d: Tensor, basis: str) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(q_basis, r_factor, rms_scale)`` in FP64 for ``qr_normalized`` mode.

    Uses rank-revealing thin SVD so zero or linearly dependent columns never
    leak outside ``col(U)``.
    """
    if basis == "right_mul":
        rank = original_2d.shape[1]
        eye = torch.eye(rank, dtype=torch.float64, device=original_2d.device)
        return original_2d, eye, original_2d.new_tensor(1.0, dtype=torch.float64)

    frob = original_2d.norm()
    rank = original_2d.shape[1]
    k_dim = min(original_2d.shape[0], rank)
    if float(frob) <= 1.0e-24:
        q_zero = torch.zeros((original_2d.shape[0], k_dim), dtype=torch.float64, device=original_2d.device)
        r_zero = torch.zeros((k_dim, rank), dtype=torch.float64, device=original_2d.device)
        return q_zero, r_zero, original_2d.new_tensor(0.0, dtype=torch.float64)

    u_svd, s_svd, vh_svd = torch.linalg.svd(original_2d, full_matrices=False)
    cutoff = s_svd[0] * 1.0e-12
    keep = (s_svd > cutoff).to(torch.float64)
    q_basis = u_svd * keep.unsqueeze(0)
    r_factor = (s_svd * keep).unsqueeze(1) * vh_svd
    rms_scale = frob / math.sqrt(float(rank))
    return q_basis, r_factor, rms_scale


class PairedUpCalibrator:
    """Non-timed linearized output-Jacobian calibrator for adapter output weights.

    Supports any adapter family extracted by :func:`extract_up_sites`, CPU or
    CUDA execution, heterogeneous branch ranks, and arbitrary native response
    shapes (2D/3D/4D/5D). Leaves the host runtime and sampling loop untouched.
    """

    def __init__(
        self,
        adapter: Any,
        *,
        sites: Sequence[UpSite] | None = None,
        config: CalibrationConfig = CalibrationConfig(),
    ) -> None:
        if not isinstance(config, CalibrationConfig):
            raise TypeError("config must be a CalibrationConfig")
        self.adapter = adapter
        self.config = config
        self.sites: tuple[UpSite, ...] = tuple(
            sites if sites is not None else extract_up_sites(adapter)
        )
        if not self.sites:
            raise ValueError("PairedUpCalibrator requires at least one output site")
        self.device = self.sites[0].param.device
        if any(site.param.device != self.device for site in self.sites):
            raise ValueError("All calibration sites must reside on the same device")
        self._originals: tuple[Tensor, ...] = tuple(
            site.param.detach().clone() for site in self.sites
        )
        self._orig_2d: tuple[Tensor, ...] = tuple(
            orig.reshape(site.out_features, site.rank).double()
            for orig, site in zip(self._originals, self.sites, strict=True)
        )
        self._bases: tuple[tuple[Tensor, Tensor, Tensor], ...] = tuple(
            _prepare_site_basis(u2d, config.basis) for u2d in self._orig_2d
        )
        self._deltas: tuple[Tensor, ...] | None = None
        self._report: CalibrationReport | None = None
        self._applied: bool = False

    @property
    def report(self) -> CalibrationReport | None:
        return self._report

    @property
    def applied(self) -> bool:
        return self._applied

    def _project_grads(self, grads: Sequence[Tensor | None]) -> tuple[Tensor, Tensor]:
        """Project parameter gradients into scalar-gain and basis coordinates (FP64)."""
        scalars: list[Tensor] = []
        full_blocks: list[Tensor] = []
        zero_scalar = torch.zeros((), dtype=torch.float64, device=self.device)
        for site, u2d, (q_basis, _r_fac, rms_scale), grad in zip(
            self.sites, self._orig_2d, self._bases, grads, strict=True
        ):
            if grad is None:
                scalars.append(zero_scalar)
                k_dim = q_basis.shape[1]
                full_blocks.append(
                    torch.zeros(k_dim * site.rank, dtype=torch.float64, device=self.device)
                )
                continue
            g2d = grad.detach().reshape(site.out_features, site.rank).double()
            scalars.append((u2d * g2d).sum())
            if self.config.basis == "right_mul":
                block = u2d.T @ g2d
            else:
                block = rms_scale * (q_basis.T @ g2d)
            full_blocks.append(block.reshape(-1))
        return torch.stack(scalars), torch.cat(full_blocks)

    @torch.enable_grad()
    def _probe_examples(
        self,
        examples: Sequence[CalibrationExample],
    ) -> tuple[Tensor, Tensor, Tensor, list[Hashable]]:
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Enable autograd while fitting PairedUpCalibrator")
        if not examples:
            raise ValueError("Expected at least one CalibrationExample")

        params = [site.param for site in self.sites]
        prev_flags = [p.requires_grad for p in params]
        values_list: list[Tensor] = []
        scalar_rows: list[Tensor] = []
        full_rows: list[Tensor] = []
        groups: list[Hashable] = []

        try:
            for p in params:
                p.requires_grad_(True)
            for ex in examples:
                if not isinstance(ex, CalibrationExample) or not callable(ex.predict):
                    raise TypeError("Expected CalibrationExample instances with callable predict")
                n, p_tgt = ex.neutral, ex.target
                if n.device != self.device or p_tgt.device != self.device:
                    raise ValueError(
                        f"Example tensors must reside on adapter device {self.device}, "
                        f"got {n.device} and {p_tgt.device}"
                    )
                if n.shape != p_tgt.shape or n.numel() < 1:
                    raise ValueError("neutral and target must be non-empty tensors with matching shape")
                if not n.is_floating_point() or not p_tgt.is_floating_point():
                    raise ValueError("neutral and target must be floating-point tensors")

                pred = ex.predict()
                if not isinstance(pred, Tensor) or pred.device != self.device or pred.shape != n.shape:
                    raise ValueError("predict() must return a tensor matching neutral/target shape and device")
                if not pred.requires_grad:
                    raise ValueError("predict() must return a differentiable tensor attached to adapter weights")

                goal = p_tgt.detach().float() - n.detach().float()
                delta = pred.float() - n.detach().float()
                parallel, other = _response_components(
                    delta, goal, mask=ex.mask, min_scale=self.config.min_scale
                )
                delta_norm = _apply_mask(delta.detach(), ex.mask).norm()
                goal_norm = _apply_mask(goal.detach(), ex.mask).norm()
                denom = torch.maximum(delta_norm, 0.01 * goal_norm).clamp_min(self.config.min_scale)
                scaled = torch.stack((parallel / denom, other / denom))

                for comp_idx in (0, 1):
                    grads = torch.autograd.grad(
                        scaled[comp_idx],
                        params,
                        retain_graph=(comp_idx == 0),
                        allow_unused=True,
                    )
                    s_row, f_row = self._project_grads(grads)
                    scalar_rows.append(s_row)
                    full_rows.append(f_row)
                values_list.append(scaled.detach().double())
                groups.append(ex.group)
        finally:
            for p, flag in zip(params, prev_flags, strict=True):
                p.requires_grad_(flag)

        values = torch.stack(values_list)  # [N, 2] FP64
        j_scalar = torch.stack(scalar_rows)  # [2N, B] FP64
        j_full = torch.stack(full_rows)  # [2N, sum(k_b * r_b)] FP64
        return values, j_scalar, j_full, groups

    def _objective_vector(self, values: Tensor) -> Tensor:
        a, b = values.unbind(dim=-1)
        if self.config.objective == "paired":
            target = torch.stack((a.relu() - a, -0.75 * b), dim=-1)
        elif self.config.objective == "paired-push":
            target = torch.stack((1.25 * a.relu() - a, -0.75 * b), dim=-1)
        else:
            raise ValueError(f"Unsupported objective {self.config.objective!r}")
        return target.reshape(-1)

    def _select_hyperparams(
        self,
        k0: Tensor,
        k1: Tensor,
        goal: Tensor,
        groups: Sequence[Hashable],
    ) -> tuple[float, float, float | None]:
        mask = _build_fold_masks(groups, self.config.folds, self.device)
        if mask is None:
            a_mid = self.config.alphas[len(self.config.alphas) // 2]
            r_mid = self.config.ridges[len(self.config.ridges) // 2]
            return float(a_mid), float(r_mid), None

        n_rows = goal.numel()
        eye = torch.eye(n_rows, dtype=torch.float64, device=self.device)
        m = mask.to(torch.float64)  # [F, 2N]
        goal_energy = goal.square().sum().clamp_min(1.0e-24)

        best_score = float("inf")
        best_alpha = float(self.config.alphas[0])
        best_ridge = float(self.config.ridges[0])
        for alpha in self.config.alphas:
            k_mat = (1.0 - float(alpha)) * k0 + float(alpha) * k1
            for ridge in self.config.ridges:
                # Solve each fold independently in FP64 (m_f selects train rows).
                fit = torch.zeros_like(goal)
                for fold_idx in range(m.shape[0]):
                    mf = m[fold_idx]
                    gram = k_mat * (mf[:, None] * mf[None, :]) + float(ridge) * eye
                    beta_f = torch.linalg.solve(gram, goal * mf)
                    pred_f = k_mat @ (mf * beta_f)
                    fit = fit + pred_f * (1.0 - mf)
                cv_mse = float((fit - goal).square().sum() / goal_energy)
                if not math.isfinite(cv_mse):
                    raise RuntimeError("Non-finite cross-validation error during calibration")
                if cv_mse < best_score:
                    best_score = cv_mse
                    best_alpha = float(alpha)
                    best_ridge = float(ridge)
        return best_alpha, best_ridge, best_score

    def _reconstruct_steps(
        self,
        dual: Tensor,
        alpha: float,
        j_scalar: Tensor,
        s0: Tensor,
        j_full: Tensor,
        s1: Tensor,
    ) -> tuple[list[Tensor], int, float, float, float]:
        """Recover per-site weight updates with per-branch op clamp then global RMS clamp."""
        g_vec = (dual @ j_scalar) * ((1.0 - alpha) / s0)  # [B]
        w_flat = (dual @ j_full) * (alpha / s1)  # [sum(k_b * r_b)]

        step_mats: list[Tensor] = []
        offset = 0
        branch_clamped = 0
        for b_idx, (site, (q_basis, r_fac, rms_scale)) in enumerate(
            zip(self.sites, self._bases, strict=True)
        ):
            k_dim = q_basis.shape[1]
            size = k_dim * site.rank
            w_b = w_flat[offset : offset + size].reshape(k_dim, site.rank)
            offset += size
            g_b = g_vec[b_idx]

            if self.config.basis == "right_mul":
                s_mat = w_b + g_b * torch.eye(site.rank, dtype=torch.float64, device=self.device)
            else:
                if float(rms_scale) <= 1.0e-24:
                    s_mat = torch.zeros((k_dim, site.rank), dtype=torch.float64, device=self.device)
                else:
                    s_mat = w_b + (g_b / rms_scale) * r_fac

            op_norm = float(torch.linalg.svdvals(s_mat)[0]) if s_mat.numel() > 0 else 0.0
            if op_norm > self.config.max_branch_op:
                s_mat = s_mat * (self.config.max_branch_op / op_norm)
                branch_clamped += 1
            step_mats.append(s_mat)

        # Global RMS bound across sites (normalized per site by sqrt(rank_b)).
        site_sq = [
            (s_mat.square().sum() / float(site.rank))
            for s_mat, site in zip(step_mats, self.sites, strict=True)
        ]
        rms_raw = float(torch.stack(site_sq).mean().sqrt()) if site_sq else 0.0
        trust = 1.0 if rms_raw <= self.config.max_rms or rms_raw <= 1.0e-24 else (self.config.max_rms / rms_raw)

        deltas: list[Tensor] = []
        max_op = 0.0
        for s_mat, site, u2d, (q_basis, _r_fac, rms_scale) in zip(
            step_mats, self.sites, self._orig_2d, self._bases, strict=True
        ):
            scaled = s_mat * trust
            op_val = float(torch.linalg.svdvals(scaled)[0]) if scaled.numel() > 0 else 0.0
            if op_val > max_op:
                max_op = op_val
            if self.config.basis == "right_mul":
                delta_2d = u2d @ scaled
            else:
                delta_2d = rms_scale * (q_basis @ scaled)
            delta = delta_2d.reshape(site.orig_shape).to(dtype=site.param.dtype)
            if not torch.isfinite(delta).all():
                raise FloatingPointError(f"Non-finite calibration update for site {site.name!r}")
            deltas.append(delta)

        return deltas, branch_clamped, trust, rms_raw * trust, max_op

    @torch.no_grad()
    def _write_scaled_deltas(self, deltas: Sequence[Tensor], damp: float) -> None:
        for site, orig, delta in zip(self.sites, self._originals, deltas, strict=True):
            updated = orig + delta * float(damp)
            if not torch.isfinite(updated).all():
                raise FloatingPointError(f"Non-finite updated weight for site {site.name!r}")
            site.param.copy_(updated)

    @torch.no_grad()
    def _eval_validation(self, validation: Sequence[CalibrationExample]) -> tuple[float, float]:
        total_gain = 0.0
        total_orth_sq = 0.0
        for ex in validation:
            pred = ex.predict()
            if pred.shape != ex.neutral.shape or pred.device != self.device:
                raise ValueError("Validation predict() returned mismatched shape or device")
            goal = ex.target.detach().float() - ex.neutral.detach().float()
            delta = pred.detach().float() - ex.neutral.detach().float()
            parallel, other = _response_components(
                delta, goal, mask=ex.mask, min_scale=self.config.min_scale
            )
            total_gain += max(0.0, float(parallel))
            total_orth_sq += float(other) ** 2
        return total_gain, math.sqrt(total_orth_sq)

    @torch.no_grad()
    def _select_validation_damp(
        self,
        deltas: list[Tensor],
        validation: Sequence[CalibrationExample],
    ) -> tuple[float, float, float]:
        self.restore()
        base_gain, base_orth = self._eval_validation(validation)
        candidates = tuple(dict.fromkeys((0.0, *self.config.damp_candidates)))
        best_damp = 0.0
        best_orth_ratio = 1.0
        best_gain_ratio = 1.0
        try:
            for damp in candidates:
                if damp == 0.0:
                    continue
                self._write_scaled_deltas(deltas, damp)
                gain, orth = self._eval_validation(validation)
                gain_ratio = (
                    gain / max(base_gain, self.config.min_scale)
                    if base_gain > self.config.min_scale
                    else 1.0
                )
                orth_ratio = (
                    orth / max(base_orth, self.config.min_scale)
                    if base_orth > self.config.min_scale
                    else (1.0 if orth <= self.config.min_scale else float("inf"))
                )
                if gain_ratio >= self.config.min_gain_ratio and (
                    orth_ratio < best_orth_ratio
                    or (
                        self.config.objective == "paired-push"
                        and orth_ratio <= best_orth_ratio + 1.0e-12
                        and gain_ratio > best_gain_ratio
                    )
                ):
                    best_damp = float(damp)
                    best_orth_ratio = float(orth_ratio)
                    best_gain_ratio = float(gain_ratio)
        finally:
            self.restore()
        return best_damp, best_orth_ratio, best_gain_ratio

    def fit(
        self,
        examples: Sequence[CalibrationExample],
        *,
        validation: Sequence[CalibrationExample] | None = None,
    ) -> CalibrationReport:
        """Calibrate per-site updates from matched ``examples`` without committing them yet."""
        if self._applied:
            raise RuntimeError("Call restore() before re-fitting PairedUpCalibrator")

        values, j_scalar, j_full, groups = self._probe_examples(examples)
        if not bool(j_full.abs().amax() > 0.0) and not bool(j_scalar.abs().amax() > 0.0):
            raise RuntimeError("Adapter has zero sensitivity across all calibration examples")

        with torch.no_grad():
            goal = self._objective_vector(values)
            k0, s0 = _normalized_kernel(j_scalar)
            k1, s1 = _normalized_kernel(j_full)
            num_groups = len(set(groups))
            goal_norm_sq = float(goal.square().sum())

            alpha, ridge, cv_mse = self._select_hyperparams(k0, k1, goal, groups)
            fallback: str | None = None
            if goal_norm_sq <= 1.0e-24 or (
                cv_mse is not None and cv_mse >= 1.0 - self.config.min_cv_improvement
            ):
                fallback = "identity"
                zeros = tuple(torch.zeros_like(orig) for orig in self._originals)
                self._deltas = zeros
                self._report = CalibrationReport(
                    objective=self.config.objective,
                    basis=self.config.basis,
                    num_sites=len(self.sites),
                    num_examples=len(examples),
                    num_groups=num_groups,
                    alpha=alpha,
                    ridge=ridge,
                    cv_relative_mse=cv_mse,
                    fallback=fallback,
                    branch_clamped_count=0,
                    global_trust_multiplier=1.0,
                    rms_step=0.0,
                    max_branch_op_step=0.0,
                    damp_scale=0.0,
                    validation_orth_ratio=1.0 if validation else None,
                    validation_gain_ratio=1.0 if validation else None,
                )
                return self._report

            k_mat = (1.0 - alpha) * k0 + alpha * k1
            eye = torch.eye(goal.numel(), dtype=torch.float64, device=self.device)
            dual = torch.linalg.solve(k_mat + ridge * eye, goal)

            deltas, branch_clamped, trust, rms_step, max_op = self._reconstruct_steps(
                dual, alpha, j_scalar, s0, j_full, s1
            )

            damp_scale = 1.0
            val_orth_ratio: float | None = None
            val_gain_ratio: float | None = None
            if validation:
                damp_scale, val_orth_ratio, val_gain_ratio = self._select_validation_damp(
                    deltas, validation
                )
                if damp_scale == 0.0:
                    fallback = "identity"
                    deltas = [torch.zeros_like(orig) for orig in self._originals]
                    rms_step = 0.0
                    max_op = 0.0
                elif damp_scale != 1.0:
                    deltas = [d * damp_scale for d in deltas]
                    rms_step *= damp_scale
                    max_op *= damp_scale

            # A nonzero solve can round away in the native storage dtype.
            # Never label an unchanged adapter as a corrected teacher.
            if fallback is None and all(
                torch.equal(orig + delta, orig)
                for orig, delta in zip(self._originals, deltas, strict=True)
            ):
                fallback = "identity"
                deltas = [torch.zeros_like(orig) for orig in self._originals]
                damp_scale = rms_step = max_op = 0.0
                if validation:
                    val_orth_ratio = val_gain_ratio = 1.0

            self._deltas = tuple(deltas)
            self._report = CalibrationReport(
                objective=self.config.objective,
                basis=self.config.basis,
                num_sites=len(self.sites),
                num_examples=len(examples),
                num_groups=num_groups,
                alpha=alpha,
                ridge=ridge,
                cv_relative_mse=cv_mse,
                fallback=fallback,
                branch_clamped_count=branch_clamped,
                global_trust_multiplier=trust,
                rms_step=rms_step,
                max_branch_op_step=max_op,
                damp_scale=damp_scale,
                validation_orth_ratio=val_orth_ratio,
                validation_gain_ratio=val_gain_ratio,
            )
            return self._report

    @torch.no_grad()
    def apply(self) -> CalibrationReport:
        """Apply calibrated updates non-cumulatively from immutable originals."""
        if self._deltas is None or self._report is None:
            raise RuntimeError("Call fit() before apply()")
        try:
            self._write_scaled_deltas(self._deltas, 1.0)
            self._applied = True
        except BaseException:
            self.restore()
            raise
        return self._report

    @torch.no_grad()
    def restore(self) -> None:
        """Restore every site to its immutable original weight snapshot."""
        for site, orig in zip(self.sites, self._originals, strict=True):
            site.param.copy_(orig)
        self._applied = False

    def __enter__(self) -> PairedUpCalibrator:
        if self._deltas is not None and not self._applied:
            self.apply()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.restore()


@contextmanager
def calibrated_export(
    adapter: Any,
    examples: Sequence[CalibrationExample],
    *,
    validation: Sequence[CalibrationExample] | None = None,
    config: CalibrationConfig = CalibrationConfig(),
    sites: Sequence[UpSite] | None = None,
):
    """Fit and temporarily apply calibrated output weights, guaranteeing restore on exit."""
    calibrator = PairedUpCalibrator(adapter, sites=sites, config=config)
    try:
        report = calibrator.fit(examples, validation=validation)
        calibrator.apply()
        yield report
    finally:
        calibrator.restore()


def apply_calibration(
    adapter: Any,
    examples: Sequence[CalibrationExample],
    *,
    validation: Sequence[CalibrationExample] | None = None,
    config: CalibrationConfig = CalibrationConfig(),
    sites: Sequence[UpSite] | None = None,
) -> CalibrationReport:
    """Fit and commit calibrated output weights in-place, rolling back cleanly on error."""
    calibrator = PairedUpCalibrator(adapter, sites=sites, config=config)
    try:
        report = calibrator.fit(examples, validation=validation)
        calibrator.apply()
        return report
    except BaseException:
        calibrator.restore()
        raise
