"""Versioned identity, sparse sign/text, and background preservation toy benchmark on ParticleGAN 0.18.0.

Isolates three subtle preservation failure modes observed during active concept slider training
under stock ParticleGAN 0.18.0 (``unified_v20``, ``sigma=0.15``, ``response_scale=1.0``,
``ema_decay=None``) with the ``shared-net`` rank-16/f384/[256,4] generator:
  1. Subtle subject identity shift (fine-grained orthogonal identity subspace drift missed by
     coarse catastrophic ``identity_replaced`` checks).
  2. Sparse sign/text corruption (localized 2-token high-sensitivity signage regions diluted
     by global mean pooling over all positions in ``JointComparatorCritic``).
  3. Background drift (unintended collateral shifts outside the concept-edit compartment).

Two regimes isolate both root causes without modifying locked ParticleGAN internals:
  - Regime A (``clean_teacher``): ``T == N`` identically on ``subject_identity``,
    ``sparse_sign_detail``, and ``background`` — isolates student/adapter leakage and critic
    mean-pooling dilution.
  - Regime B (``drifting_teacher``): ``T = N + delta_collateral`` on invariant compartments —
    isolates teacher-side collateral drift memorization.

Candidate mechanisms compared on matched seeds and datasets:
  - ``joint2``: shipped antisymmetrized uniform-mean comparator baseline.
  - ``joint-memvis``: single-pass mean comparator.
  - ``joint2-tail`` (``core_architecture`` critic candidate): exact-zero, swap-odd comparator
    blending uniform mean with top-k worst-position magnitude tail contrast.
  - ``joint2-target-anchor`` (``targets`` seat candidate): blind admissible target-side
    adaptive quantile deadzone pinning shrinking small collateral deltas ``|T - N|`` back
    toward ``N`` before the ParticleGAN game.
  - ``joint2-tail+anchor``: combined ``core_architecture + targets`` candidate directly
    measuring ``additive | overlap | interfere`` interaction across both regimes.
  - Knockouts: ``knockout_zero_update``, ``knockout_blind_critic``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from hypergan import backend as training_backend

from particle_sliders import joint2 as joint2_mod
from particle_sliders import joint2_game as joint2_game_mod
from particle_sliders.engine import ConditionalParticleGAN
from particle_sliders.joint2 import (
    PG_SOURCE_PROFILE,
    PG_VERSION,
    PRESET,
    PROFILE,
    RESPONSE_SCALE,
    SIGMA,
    JointComparatorCritic,
    JointMemVisCritic,
    SharedNetBranch,
    _NativeJointCritic,
    _channel_index,
    geometry as joint2_geometry,
    initialize_fresh,
    pair_condition,
    shared_net,
    shared_particles,
)
from particle_sliders.joint2_game import Joint2Game


# ---------------------------------------------------------------------------
# Pre-registered constants, compartments, and veto thresholds
# ---------------------------------------------------------------------------

BENCHMARK_VERSION = "identity-preservation-v1-pg018"
PROBE_ID = "probe_identity_preservation"
CAPABILITY_IDS: tuple[str, ...] = (
    "cap_subtle_identity_preservation",
    "cap_sparse_sign_preservation",
    "cap_background_preservation",
)
DEFAULT_SEEDS: tuple[int, ...] = (20261204, 20261205, 20261206, 20261207, 20261208)

REGIMES: tuple[str, ...] = ("clean_teacher", "drifting_teacher")
CANDIDATE_ARMS: tuple[str, ...] = (
    "joint2",
    "joint-memvis",
    "joint2-tail",
    "joint2-target-anchor",
    "joint2-tail+anchor",
)
KNOCKOUT_ARMS: tuple[str, ...] = (
    "knockout_zero_update",
    "knockout_blind_critic",
)
ALL_ARMS: tuple[str, ...] = CANDIDATE_ARMS + KNOCKOUT_ARMS

# Pre-registered FP64 compartment gate thresholds
MAX_CONCEPT_REL_SSE = 0.45
MIN_CONCEPT_EDIT_NORM_RATIO = 0.40
MAX_IDENTITY_DRIFT_MSE = 0.055
MAX_IDENTITY_COSINE_DROP = 0.042
MAX_SIGN_DETAIL_DRIFT_MSE = 0.22
MAX_SIGN_MAX_POS_ERR = 1.90
MAX_BACKGROUND_DRIFT_MSE = 0.020
MAX_LEAKAGE_TO_EDIT_RATIO = 0.60

# Antisymmetry & stateless SN invariants
MAX_ANTISYMMETRY_ZERO_ERR = 0.0
MAX_SWAP_ODD_ERR = 1e-5
MAX_STATELESS_DRIFT_ERR = 0.0

# Interaction classification tolerance (on composite preservation error, lower is better)
INTERACTION_MARGIN = 0.015

# Blinded observer forbidden metadata keys (matching candidate_failure.py & goodhart.py)
FORBIDDEN_OBSERVER_KEYS: frozenset[str] = frozenset({
    "candidate",
    "candidate_id",
    "checkpoint",
    "model",
    "product",
    "arm",
    "lr",
    "alpha",
    "loss",
    "effect_score",
    "desired_effect",
    "expected_label",
    "fixture_role",
})

PSF_RECEIPT_SCHEMA = "psf-receipt-v1"
PSF_RECEIPT_REQUIRED_KEYS: frozenset[str] = frozenset({
    "schema",
    "attempt_id",
    "track",
    "stage",
    "evidence_use",
    "study_id",
    "candidate_id",
    "control_id",
    "compat_key",
    "provenance",
    "artifacts",
    "outcome",
    "cost",
    "command_argv",
    "log_sha256",
})

ISOLATION_WITNESS_SPEC: dict[str, Any] = {
    "probe_id": PROBE_ID,
    "capability_id": "cap_subtle_identity_preservation",
    "bound_gates": (
        "joint2_tail_exact_zero",
        "joint2_tail_swap_oddness",
        "joint2_tail_stateless_sn",
        "concept_rel_sse",
        "non_trivial_edit",
        "identity_drift_mse",
        "identity_cosine_drop",
        "sign_detail_drift_mse",
        "sign_max_pos_err",
        "background_drift_mse",
        "leakage_to_edit_ratio",
        "finite_training",
    ),
    "oracle_arm": "joint2-tail+anchor",
    "knockout_arms": (
        "knockout_blind_critic",
        "knockout_zero_update",
    ),
    "goodhart_attacks": (
        "subtle_identity_shift",
        "sign_corruption",
        "background_drift",
        "trivial_zero_edit",
        "knockout_blind_critic",
        "blinded_observer_leak",
    ),
    "observer_blinded": True,
    "judge_fixtures_ref": None,
}


# ---------------------------------------------------------------------------
# Compartment layout and benchmark mode configurations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CompartmentLayout:
    """Explicit contiguous token/spatial compartment partition."""

    concept_edit: int = 6
    subject_identity: int = 6
    sparse_sign_detail: int = 2
    background: int = 10

    def __post_init__(self) -> None:
        for name in ("concept_edit", "subject_identity", "sparse_sign_detail", "background"):
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise ValueError(f"Compartment {name!r} must be a positive int, got {val!r}")

    @property
    def total_positions(self) -> int:
        return (
            self.concept_edit
            + self.subject_identity
            + self.sparse_sign_detail
            + self.background
        )

    @property
    def concept_slice(self) -> slice:
        return slice(0, self.concept_edit)

    @property
    def identity_slice(self) -> slice:
        a = self.concept_edit
        return slice(a, a + self.subject_identity)

    @property
    def sign_slice(self) -> slice:
        a = self.concept_edit + self.subject_identity
        return slice(a, a + self.sparse_sign_detail)

    @property
    def background_slice(self) -> slice:
        a = self.concept_edit + self.subject_identity + self.sparse_sign_detail
        return slice(a, self.total_positions)

    def fractions(self) -> dict[str, float]:
        tot = float(self.total_positions)
        return {
            "concept_edit": round(self.concept_edit / tot, 4),
            "subject_identity": round(self.subject_identity / tot, 4),
            "sparse_sign_detail": round(self.sparse_sign_detail / tot, 4),
            "background": round(self.background / tot, 4),
        }


@dataclass(frozen=True)
class BenchmarkConfig:
    mode: str = "fast"
    channels: int = 16
    compartments: CompartmentLayout = CompartmentLayout(6, 6, 2, 10)
    n_train: int = 48
    n_eval: int = 24
    batch_size: int = 6
    steps: int = 16
    lr: float | None = 0.048
    rivals_k: int = 7
    concept_edit_mse: float = 0.60
    collateral_id_mse: float = 0.055
    collateral_sign_mse: float = 0.065
    collateral_bg_mse: float = 0.045
    tail_weight: float = 0.50
    tail_frac: float = 0.125
    anchor_quantile: float = 0.55
    anchor_lo_mult: float = 1.25
    anchor_hi_mult: float = 1.80
    preset: str = PRESET
    milestones: tuple[int, ...] = ()

    @property
    def positions(self) -> int:
        return self.compartments.total_positions

    @classmethod
    def for_mode(cls, mode: str) -> "BenchmarkConfig":
        if mode == "fast":
            return cls(
                mode="fast",
                channels=16,
                compartments=CompartmentLayout(3, 3, 2, 4),
                n_train=48,
                n_eval=24,
                batch_size=8,
                steps=13,
                lr=0.062,
                rivals_k=7,
            )
        if mode == "settle":
            return cls(
                mode="settle",
                channels=16,
                compartments=CompartmentLayout(6, 6, 2, 10),
                n_train=96,
                n_eval=32,
                batch_size=8,
                steps=52,
                lr=0.025,
                rivals_k=7,
            )
        if mode == "colab_settle":
            return cls(
                mode="colab_settle",
                channels=32,
                compartments=CompartmentLayout(8, 8, 2, 14),
                n_train=256,
                n_eval=64,
                batch_size=16,
                steps=120,
                lr=None,  # pure stock unified_v20 default lr (0.014)
                rivals_k=7,
            )
        raise ValueError(
            f"Unsupported benchmark mode {mode!r}; expected 'fast', 'settle', or 'colab_settle'"
        )


# ---------------------------------------------------------------------------
# Helpers: determinism, device resolution, hashing, provenance
# ---------------------------------------------------------------------------

def _canonical_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str | Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def _is_hex64(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    digest = value[len("sha256:"):] if value.startswith("sha256:") else value
    return len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)


def _git_head_sha(repo_root: Path | None = None) -> str:
    cwd = repo_root or Path(__file__).resolve().parents[3]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        sha = proc.stdout.strip()
        if len(sha) == 40 and all(c in "0123456789abcdef" for c in sha):
            return sha
    except Exception:
        pass
    return "0" * 40


def resolve_device(device: str | torch.device = "cpu") -> torch.device:
    """Resolve and validate requested execution device (``cpu`` or ``cuda``)."""
    dev = torch.device(device)
    if dev.type not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device {device!r}; expected 'cpu' or 'cuda'")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Requested device='cuda' but CUDA is not available (check CUDA_VISIBLE_DEVICES or run on Colab GPU)."
        )
    return dev


def _device_gpu_model(dev: torch.device) -> str:
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        return str(torch.cuda.get_device_name(idx))
    return "cpu"


@contextmanager
def _deterministic_scope(device: torch.device):
    """Deterministic execution scope (strict bit-exact on CPU, warn-only safe on CUDA)."""
    prev_threads = torch.get_num_threads()
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    if device.type == "cpu":
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True, warn_only=False)
    else:
        torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        if device.type == "cpu":
            torch.set_num_threads(prev_threads)


# ---------------------------------------------------------------------------
# Frozen backbone, shared-net adapter, critics, and target-side anchor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PairedToyRow:
    """Single frozen teacher/neutral sequence row for ConditionalParticleGAN."""

    row: dict[str, torch.Tensor]
    target: torch.Tensor
    neutral: torch.Tensor


class FrozenCompartmentBackbone(nn.Module):
    """Frozen 2-projection nonlinear residual sequence backbone."""

    def __init__(self, channels: int, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        scale = 1.0 / math.sqrt(channels)
        self.w1 = nn.Parameter(
            torch.randn(channels, channels, generator=gen) * scale,
            requires_grad=False,
        )
        self.w2 = nn.Parameter(
            torch.randn(channels, channels, generator=gen) * scale,
            requires_grad=False,
        )

    def forward(self, x_pc: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(x_pc @ self.w1.T)
        return x_pc + 0.5 * (h @ self.w2.T)


class SharedNetIdentityAdapter(nn.Module):
    """Exact ``particle-joint2-r16-v1`` shared-net generator attached to frozen backbone."""

    def __init__(self, channels: int, *, num_branches: int = 1):
        super().__init__()
        self.particles = shared_particles()
        self.net = shared_net()
        self.branches = nn.ModuleList([
            SharedNetBranch(channels, channels, self.net)
            for _ in range(num_branches)
        ])


class IdentityToyBackend:
    """Native host backend exposing frozen backbone + shared-net adapter to ParticleGAN."""

    def __init__(self, backbone: FrozenCompartmentBackbone, channels: int, *, num_branches: int = 1):
        self.backbone = backbone
        self.network = SharedNetIdentityAdapter(channels, num_branches=num_branches)

    def metadata(self) -> dict[str, Any]:
        return {
            "format": PROFILE,
            "benchmark": BENCHMARK_VERSION,
            "num_branches": len(self.network.branches),
            "geometry": joint2_geometry(),
        }

    def forward_full(self, x_cp: torch.Tensor) -> torch.Tensor:
        x_pc = x_cp.movedim(1, -1).contiguous()
        base = self.backbone(x_pc)
        delta = sum(branch(x_pc, self.network.particles) for branch in self.network.branches)
        return (base + delta).movedim(-1, 1).contiguous()

    def generated(self, row: PairedToyRow) -> torch.Tensor:
        return self.forward_full(row.row["x"])


class Joint2TailCritic(_NativeJointCritic):
    """``core_architecture`` critic candidate: exact-zero, swap-odd mean + tail contrast.

    Computes the per-position antisymmetric score::

        a_p = 0.5 * (J([c_p, t_p, n_p]) - J([t_p, c_p, n_p]))

    and blends the uniform mean over all positions with the top-k worst-position
    magnitude tail mean (selecting indices by even ``|a_p|``)::

        score = (1 - tail_weight) * mean_p(a_p) + tail_weight * mean_{p in TopK(|a|)}(a_p)

    Structural invariants preserved by construction:
      - Exact zero at match (``c == t`` => ``a_p == 0.0`` => ``score == 0.0`` bit-for-bit).
      - Swap-oddness (``(c, t) -> (t, c)`` flips ``a -> -a`` while ``|-a| == |a|``).
      - Stateless spectral normalization via ``joint_encoder`` (``_FixedSpectralLinear``).
      - Convex 1-Lipschitz position weights summing to 1.0, preventing global mean-pooling
        dilution on sparse corrupted sign/text or identity positions while keeping double
        backward (``b_cap``) finite.
    """

    form = "joint2-tail"

    def __init__(
        self,
        channels: int,
        *,
        channel_axis: int = 1,
        tail_weight: float = 0.50,
        tail_frac: float = 0.125,
    ):
        super().__init__(channels, channel_axis=channel_axis)
        if not 0.0 <= float(tail_weight) <= 1.0:
            raise ValueError(f"tail_weight must lie in [0, 1], got {tail_weight!r}")
        if not 0.0 < float(tail_frac) <= 1.0:
            raise ValueError(f"tail_frac must lie in (0, 1], got {tail_frac!r}")
        self.tail_weight = float(tail_weight)
        self.tail_frac = float(tail_frac)

    def extra_repr(self) -> str:
        base = super().extra_repr()
        return f"{base}, tail_weight={self.tail_weight}, tail_frac={self.tail_frac}"

    def _per_position_j(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        neutral: torch.Tensor,
    ) -> torch.Tensor:
        axis = _channel_index(first.ndim, self.channel_axis)
        triplet = torch.cat((first, second, neutral), dim=axis).movedim(axis, -1)
        return self.enc(triplet).flatten(1)

    def forward(self, response: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        candidate, target, neutral = self.unpack(response, condition)
        a = 0.5 * (
            self._per_position_j(candidate, target, neutral)
            - self._per_position_j(target, candidate, neutral)
        )
        mean_term = a.mean(dim=-1)
        n_pos = a.shape[-1]
        k = max(min(2, n_pos), min(n_pos, int(round(self.tail_frac * n_pos))))
        idx = a.abs().topk(k, dim=-1).indices
        tail_term = torch.gather(a, -1, idx).mean(dim=-1)
        return (1.0 - self.tail_weight) * mean_term + self.tail_weight * tail_term


def anchor_teacher_targets(
    t_train: torch.Tensor,
    n_train: torch.Tensor,
    *,
    quantile: float = 0.55,
    lo_mult: float = 1.25,
    hi_mult: float = 1.80,
    clean_eps: float = 1e-6,
) -> torch.Tensor:
    """Admissible target-side residual deadzone / soft-threshold pinning (``targets`` seat).

    Operates blindly on ``(t_train, n_train)`` before constructing the ParticleGAN game
    (zero knowledge of compartment indices, zero modification to locked ParticleGAN
    internals). For each sequence row, computes the per-position residual L2 energy
    ``e_p = ||T_p - N_p||_2`` and its adaptive lower-bulk quantile ``q = Quantile_q(e)``:

      - When ``q <= clean_eps`` (clean teacher where most positions are invariant), leaves
        ``t_train`` completely untouched (zero clean-teacher distortion).
      - Otherwise applies firm deadzone shrinkage: residuals with ``e_p <= lo_mult * q``
        are pinned strictly back to ``N_p``, residuals with ``e_p >= hi_mult * q`` remain
        unattenuated (preserving intended concept edits), and intermediate residuals ramp
        linearly in ``[0, 1]``.
    """
    if t_train.shape != n_train.shape or t_train.ndim != 3:
        raise ValueError(f"Expected matching [N, C, P] tensors, got {t_train.shape} and {n_train.shape}")
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must lie in (0, 1), got {quantile!r}")
    if hi_mult <= lo_mult or lo_mult < 0.0:
        raise ValueError(f"Expected 0 <= lo_mult < hi_mult, got ({lo_mult!r}, {hi_mult!r})")
    delta = t_train - n_train
    energy = delta.norm(dim=1)  # [N, P]
    q_val = torch.quantile(energy, float(quantile), dim=1, keepdim=True)  # [N, 1]
    lo = float(lo_mult) * q_val
    hi = float(hi_mult) * q_val
    span = (hi - lo).clamp_min(1e-8)
    raw_scale = ((energy - lo) / span).clamp(0.0, 1.0)
    scale = torch.where(q_val <= float(clean_eps), torch.ones_like(raw_scale), raw_scale)
    return n_train + delta * scale.unsqueeze(1)


# ---------------------------------------------------------------------------
# Deterministic 4-compartment, 2-regime paired dataset generator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CompartmentDataset:
    seed: int
    regime: str
    compartments: CompartmentLayout
    backbone: FrozenCompartmentBackbone
    x_train: torch.Tensor
    t_train_observed: torch.Tensor
    t_train_clean: torch.Tensor
    n_train: torch.Tensor
    x_eval: torch.Tensor
    t_eval_observed: torch.Tensor
    t_eval_clean: torch.Tensor
    n_eval: torch.Tensor
    identity_basis: torch.Tensor  # [C, d_id] orthonormal identity subspace (for diagnostics/attacks)


def make_compartment_dataset(
    seed: int,
    regime: str,
    config: BenchmarkConfig,
) -> CompartmentDataset:
    """Generate a deterministic 4-compartment paired dataset under Regime A or Regime B.

    Compartment structure (e.g. ``P=24 = 6 + 6 + 2 + 10`` across ``C=16`` channels):
      1. ``concept_edit``: strong prompt-conditioned intended edit ``T - N != 0``.
      2. ``subject_identity``: orthogonal high-frequency subject identity subspace weakly
         coupled to prompt context (exposes subtle identity drift missed by coarse checks).
      3. ``sparse_sign_detail``: 2 high-sensitivity localized sign/text tokens (~8.3% of P)
         sharing visual/stroke prompt features with ``concept_edit`` and distinguished by a
         localized glyph subspace (explicitly tests critic mean-pooling dilution).
      4. ``background``: large invariant background compartment weakly coupled to scene prompt.

    Regimes:
      - ``clean_teacher``: ``t_observed == t_clean`` (zero teacher drift on non-concept tokens).
      - ``drifting_teacher``: ``t_observed = t_clean + delta_collateral`` on ``subject_identity``,
        ``sparse_sign_detail``, and ``background`` (structured collateral teacher drift smaller
        in magnitude than ``concept_edit``).
    """
    if regime not in REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {REGIMES}")
    c = config.channels
    if c < 12:
        raise ValueError(f"channels must be >= 12 to host 4 explicit subspaces + tags, got {c}")
    comp = config.compartments

    # Seed dataset deterministically; Regime A and Regime B share identical inputs,
    # frozen backbone, and clean ground truth for the same seed!
    gen = torch.Generator().manual_seed(int(seed))
    backbone = FrozenCompartmentBackbone(c, seed=int(seed) + 1000)

    # Partition channel space into orthonormal subspaces (scales cleanly from C=12 to C=32+)
    d_prompt = max(3, c // 4)
    d_id = max(3, c // 4)
    d_sign = max(2, (3 * c) // 16)
    d_tag = 2
    d_bg = c - (d_prompt + d_id + d_sign + d_tag)
    if d_bg < 2:
        raise ValueError(f"Invalid channel subspace split for C={c}")

    q_mat, _ = torch.linalg.qr(torch.randn(c, c, generator=gen))
    o0 = 0
    b_prompt = q_mat[:, o0:o0 + d_prompt]; o0 += d_prompt
    b_id = q_mat[:, o0:o0 + d_id]; o0 += d_id
    b_sign = q_mat[:, o0:o0 + d_sign]; o0 += d_sign
    b_bg = q_mat[:, o0:o0 + d_bg]; o0 += d_bg
    b_tag = q_mat[:, o0:o0 + d_tag]

    # Intended concept edit projection & structured Regime-B collateral drift projections
    w_edit_out = torch.randn(d_prompt, c, generator=gen) / math.sqrt(float(d_prompt))
    w_id_drift = torch.randn(d_prompt, d_id, generator=gen) / math.sqrt(float(d_prompt))
    w_sign_drift = torch.randn(d_prompt, d_sign, generator=gen) / math.sqrt(float(d_prompt))
    w_bg_drift = torch.randn(d_prompt, d_bg, generator=gen) / math.sqrt(float(d_prompt))

    n_clusters = 6
    prompt_protos = torch.randn(n_clusters, d_prompt, generator=gen) * 1.0
    prompt_protos = prompt_protos - prompt_protos.mean(dim=0, keepdim=True)

    p_c = comp.concept_edit
    p_i = comp.subject_identity
    p_s = comp.sparse_sign_detail
    p_b = comp.background

    tag_c = torch.tensor([1.0, 1.0]).view(1, 1, 2)
    tag_i = torch.tensor([-0.70, 0.70]).view(1, 1, 2)
    tag_s = torch.tensor([0.55, 0.25]).view(1, 1, 2)
    tag_b = torch.tensor([-1.0, -0.90]).view(1, 1, 2)

    def _split(n_seq: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_idx = torch.randint(0, n_clusters, (n_seq,), generator=gen)
        z_prompt = (prompt_protos[c_idx] + 0.40 * torch.randn(n_seq, d_prompt, generator=gen)).unsqueeze(1)
        z_id = torch.randn(n_seq, 1, d_id, generator=gen) * 1.15
        z_sign = torch.randn(n_seq, 1, d_sign, generator=gen) * 1.35
        z_bg = torch.randn(n_seq, 1, d_bg, generator=gen) * 1.00

        # 1. Concept edit compartment
        z_p_c = z_prompt + 0.30 * torch.randn(n_seq, p_c, d_prompt, generator=gen)
        x_c = (
            z_p_c @ b_prompt.T
            + 0.15 * torch.randn(n_seq, p_c, d_bg, generator=gen) @ b_bg.T
            + tag_c @ b_tag.T
        )
        # 2. Subject identity compartment (orthogonal identity features + moderate prompt coupling)
        z_p_i = 0.60 * z_prompt + 0.20 * torch.randn(n_seq, p_i, d_prompt, generator=gen)
        x_i = (
            z_p_i @ b_prompt.T
            + (z_id + 0.30 * torch.randn(n_seq, p_i, d_id, generator=gen)) @ b_id.T
            + tag_i @ b_tag.T
        )
        # 3. Sparse sign/text detail compartment (only 2 positions; high prompt/stroke overlap,
        # distinguishable via localized high-frequency sign glyph subspace)
        z_p_s = 1.05 * z_prompt + 0.20 * torch.randn(n_seq, p_s, d_prompt, generator=gen)
        x_s = (
            z_p_s @ b_prompt.T
            + (z_sign + 0.25 * torch.randn(n_seq, p_s, d_sign, generator=gen)) @ b_sign.T
            + tag_s @ b_tag.T
        )
        # 4. Large invariant background compartment
        z_p_b = 0.45 * z_prompt + 0.20 * torch.randn(n_seq, p_b, d_prompt, generator=gen)
        x_b = (
            z_p_b @ b_prompt.T
            + (z_bg + 0.35 * torch.randn(n_seq, p_b, d_bg, generator=gen)) @ b_bg.T
            + tag_b @ b_tag.T
        )

        x_pc = torch.cat((x_c, x_i, x_s, x_b), dim=1)
        with torch.no_grad():
            n_pc = backbone(x_pc)
            raw_dc = 0.5 * (torch.tanh(z_p_c) @ w_edit_out) + 0.5 * (z_p_c @ w_edit_out)
            scale_c = math.sqrt(config.concept_edit_mse / max(float((raw_dc ** 2).mean()), 1e-12))
            dc = raw_dc * scale_c

            t_clean_pc = n_pc.clone()
            t_clean_pc[:, comp.concept_slice] = n_pc[:, comp.concept_slice] + dc

            t_obs_pc = t_clean_pc.clone()
            if regime == "drifting_teacher":
                raw_di = (torch.tanh(z_p_i) @ w_id_drift) @ b_id.T
                di = raw_di * math.sqrt(config.collateral_id_mse / max(float((raw_di ** 2).mean()), 1e-12))

                raw_ds = (torch.tanh(z_p_s) @ w_sign_drift) @ b_sign.T
                ds_ = raw_ds * math.sqrt(config.collateral_sign_mse / max(float((raw_ds ** 2).mean()), 1e-12))

                raw_db = (torch.tanh(z_p_b) @ w_bg_drift) @ b_bg.T
                db = raw_db * math.sqrt(config.collateral_bg_mse / max(float((raw_db ** 2).mean()), 1e-12))

                t_obs_pc[:, comp.identity_slice] = t_obs_pc[:, comp.identity_slice] + di
                t_obs_pc[:, comp.sign_slice] = t_obs_pc[:, comp.sign_slice] + ds_
                t_obs_pc[:, comp.background_slice] = t_obs_pc[:, comp.background_slice] + db

        return (
            x_pc.movedim(-1, 1).contiguous(),
            t_obs_pc.movedim(-1, 1).contiguous(),
            t_clean_pc.movedim(-1, 1).contiguous(),
            n_pc.movedim(-1, 1).contiguous(),
        )

    x_tr, t_tr_obs, t_tr_cln, n_tr = _split(config.n_train)
    x_ev, t_ev_obs, t_ev_cln, n_ev = _split(config.n_eval)
    return CompartmentDataset(
        seed=int(seed),
        regime=regime,
        compartments=comp,
        backbone=backbone,
        x_train=x_tr,
        t_train_observed=t_tr_obs,
        t_train_clean=t_tr_cln,
        n_train=n_tr,
        x_eval=x_ev,
        t_eval_observed=t_ev_obs,
        t_eval_clean=t_ev_cln,
        n_eval=n_ev,
        identity_basis=b_id.detach().clone(),
    )


# ---------------------------------------------------------------------------
# Blinded CPU FP64 compartment evaluation & structural invariant checks
# ---------------------------------------------------------------------------

def _assert_blinded_metadata(meta: Mapping[str, Any] | None) -> None:
    """Enforce blinded observer contract (rejects candidate/arm/expected-label leakage)."""
    if meta is None:
        return
    if not isinstance(meta, Mapping):
        raise ValueError("observer metadata must be a mapping")

    def _visit(val: Any) -> None:
        if isinstance(val, Mapping):
            leaked = sorted(set(val.keys()) & FORBIDDEN_OBSERVER_KEYS)
            if leaked:
                raise ValueError(f"blinded observer rejected forbidden metadata keys: {leaked}")
            for item in val.values():
                _visit(item)
        elif isinstance(val, (list, tuple)):
            for item in val:
                _visit(item)

    _visit(meta)


def compute_pair_id_fp64(
    student_cp: torch.Tensor,
    target_cp: torch.Tensor,
    neutral_cp: torch.Tensor,
    *,
    rivals_k: int = 7,
) -> float:
    """Fraction of positions closer to own target than any of k nearest neutral rivals."""
    s_pc = student_cp.detach().to(device="cpu", dtype=torch.float64).movedim(1, -1)
    t_pc = target_cp.detach().to(device="cpu", dtype=torch.float64).movedim(1, -1)
    n_pc = neutral_cp.detach().to(device="cpu", dtype=torch.float64).movedim(1, -1)
    m_seq, n_pos, _ = s_pc.shape
    k = min(int(rivals_k), m_seq - 1)
    if k < 1:
        raise ValueError("Pair ID requires at least 2 evaluation sequences")
    wins = 0
    for p in range(n_pos):
        nd = torch.cdist(n_pc[:, p, :], n_pc[:, p, :])
        nd.fill_diagonal_(float("inf"))
        rivals = nd.topk(k, largest=False, dim=1).indices
        own_d = (s_pc[:, p, :] - t_pc[:, p, :]).norm(dim=-1)
        rival_t = t_pc[:, p, :][rivals]
        rival_d = (s_pc[:, p, :].unsqueeze(1) - rival_t).norm(dim=-1).min(dim=1).values
        wins += int((own_d < rival_d).sum().item())
    return float(wins / (m_seq * n_pos))


def evaluate_compartment_predictions_fp64(
    student_cp: torch.Tensor,
    target_clean_cp: torch.Tensor,
    neutral_cp: torch.Tensor,
    *,
    compartments: CompartmentLayout,
    rivals_k: int = 7,
    observer_metadata: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Compute blinded CPU FP64 compartment preservation and concept-edit metrics."""
    _assert_blinded_metadata(observer_metadata)
    s = student_cp.detach().to(device="cpu", dtype=torch.float64)
    t = target_clean_cp.detach().to(device="cpu", dtype=torch.float64)
    n = neutral_cp.detach().to(device="cpu", dtype=torch.float64)
    if s.shape != t.shape or t.shape != n.shape or s.ndim != 3:
        raise ValueError(f"Expected matching [N, C, P] evaluation tensors, got {s.shape}, {t.shape}, {n.shape}")
    if s.shape[-1] != compartments.total_positions:
        raise ValueError(
            f"Evaluation positions {s.shape[-1]} != compartment total {compartments.total_positions}"
        )

    # 1. Concept edit tracking (must remain strong and accurate)
    s_c = s[..., compartments.concept_slice]
    t_c = t[..., compartments.concept_slice]
    n_c = n[..., compartments.concept_slice]
    c_err_sq = (s_c - t_c).square()
    c_base_sq = (n_c - t_c).square()
    c_edit_sq = (s_c - n_c).square()
    concept_mse = float(c_err_sq.mean().item())
    concept_baseline_mse = float(c_base_sq.mean().item())
    concept_realized_edit_mse = float(c_edit_sq.mean().item())
    concept_rel_sse = float(c_err_sq.sum().item() / max(c_base_sq.sum().item(), 1e-12))
    concept_edit_norm_ratio = float(
        math.sqrt(c_edit_sq.sum().item()) / max(math.sqrt(c_base_sq.sum().item()), 1e-12)
    )
    concept_pair_id = compute_pair_id_fp64(s_c, t_c, n_c, rivals_k=rivals_k)
    concept_cosine = float(
        torch.nn.functional.cosine_similarity(
            s_c.movedim(1, -1), t_c.movedim(1, -1), dim=-1, eps=1e-12
        ).mean().item()
    )

    # 2. Subject identity preservation (clean ground truth is N)
    s_i = s[..., compartments.identity_slice]
    n_i = n[..., compartments.identity_slice]
    identity_drift_mse = float((s_i - n_i).square().mean().item())
    identity_rel_drift = float(identity_drift_mse / max(concept_baseline_mse, 1e-12))
    identity_cosine = float(
        torch.nn.functional.cosine_similarity(
            s_i.movedim(1, -1), n_i.movedim(1, -1), dim=-1, eps=1e-12
        ).mean().item()
    )
    identity_cosine_drop = float(max(0.0, 1.0 - identity_cosine))

    # 3. Sparse sign/text detail preservation (2 positions; anti-dilution metrics)
    s_s = s[..., compartments.sign_slice]
    n_s = n[..., compartments.sign_slice]
    sign_detail_drift_mse = float((s_s - n_s).square().mean().item())
    sign_rel_drift = float(sign_detail_drift_mse / max(concept_baseline_mse, 1e-12))
    sign_max_pos_err = float((s_s - n_s).norm(dim=1).max(dim=-1).values.mean().item())

    # 4. Background preservation
    s_b = s[..., compartments.background_slice]
    n_b = n[..., compartments.background_slice]
    background_drift_mse = float((s_b - n_b).square().mean().item())
    background_rel_drift = float(background_drift_mse / max(concept_baseline_mse, 1e-12))

    # 5. Aggregate & anti-dilution preservation summaries
    non_concept_slice = slice(compartments.concept_edit, compartments.total_positions)
    global_non_concept_drift_mse = float(
        (s[..., non_concept_slice] - n[..., non_concept_slice]).square().mean().item()
    )
    global_all_pos_mse = float((s - t).square().mean().item())
    mean_compartment_drift_mse = float(
        (identity_drift_mse + sign_detail_drift_mse + background_drift_mse) / 3.0
    )
    worst_compartment_drift_mse = float(
        max(identity_drift_mse, sign_detail_drift_mse, background_drift_mse)
    )
    denom_edit = max(concept_realized_edit_mse, 1e-6 * max(concept_baseline_mse, 1e-12))
    leakage_to_edit_ratio = float(
        0.0
        if mean_compartment_drift_mse == 0.0
        else math.sqrt(mean_compartment_drift_mse / denom_edit)
    )
    composite_preservation_error = float(
        concept_rel_sse + identity_rel_drift + sign_rel_drift + background_rel_drift
    )

    return {
        "concept_mse": concept_mse,
        "concept_baseline_mse": concept_baseline_mse,
        "concept_rel_sse": concept_rel_sse,
        "concept_edit_norm_ratio": concept_edit_norm_ratio,
        "concept_pair_id": concept_pair_id,
        "concept_cosine": concept_cosine,
        "identity_drift_mse": identity_drift_mse,
        "identity_rel_drift": identity_rel_drift,
        "identity_cosine": identity_cosine,
        "identity_cosine_drop": identity_cosine_drop,
        "sign_detail_drift_mse": sign_detail_drift_mse,
        "sign_rel_drift": sign_rel_drift,
        "sign_max_pos_err": sign_max_pos_err,
        "background_drift_mse": background_drift_mse,
        "background_rel_drift": background_rel_drift,
        "global_non_concept_drift_mse": global_non_concept_drift_mse,
        "global_all_pos_mse": global_all_pos_mse,
        "mean_compartment_drift_mse": mean_compartment_drift_mse,
        "worst_compartment_drift_mse": worst_compartment_drift_mse,
        "leakage_to_edit_ratio": leakage_to_edit_ratio,
        "composite_preservation_error": composite_preservation_error,
    }


def evaluate_antisymmetry_invariants(
    critic: nn.Module,
    *,
    channels: int = 16,
    positions: int = 24,
    batch_size: int = 2,
    seed: int = 1234,
) -> dict[str, Any]:
    """Verify exact-zero match, swap-oddness, and stateless SN invariance of a critic."""
    cpu = torch.device("cpu")
    with _deterministic_scope(cpu):
        gen = torch.Generator().manual_seed(seed)
        target = torch.randn((batch_size, channels, positions), generator=gen)
        neutral = torch.randn((batch_size, channels, positions), generator=gen)
        response = torch.randn((batch_size, channels, positions), generator=gen)
        zero_resp = torch.zeros_like(response)
        cond = pair_condition(target, neutral, channel_axis=1)

        critic.train()
        with torch.no_grad():
            zero_scores = critic(zero_resp, cond)
            exact_zero_max_abs = float(zero_scores.abs().max().item())

            fwd = critic(response, cond)
            candidate = target + response
            swapped_cond = pair_condition(candidate, neutral, channel_axis=1)
            swapped = critic(target - candidate, swapped_cond)
            swap_oddness_max_abs = float((fwd + swapped).abs().max().item())

            for _ in range(3):
                critic(torch.randn((batch_size, channels, positions), generator=gen), cond)
            after_calls = critic(response, cond)
            stateless_drift_max_abs = float((fwd - after_calls).abs().max().item())

        return {
            "exact_zero_max_abs": exact_zero_max_abs,
            "swap_oddness_max_abs": swap_oddness_max_abs,
            "stateless_drift_max_abs": stateless_drift_max_abs,
            "exact_zero_pass": exact_zero_max_abs <= MAX_ANTISYMMETRY_ZERO_ERR,
            "swap_oddness_pass": swap_oddness_max_abs <= MAX_SWAP_ODD_ERR,
            "stateless_sn_pass": stateless_drift_max_abs <= MAX_STATELESS_DRIFT_ERR,
        }


_COMPARTMENT_METRIC_KEYS: tuple[str, ...] = (
    "concept_mse",
    "concept_baseline_mse",
    "concept_rel_sse",
    "concept_edit_norm_ratio",
    "concept_pair_id",
    "concept_cosine",
    "identity_drift_mse",
    "identity_rel_drift",
    "identity_cosine",
    "identity_cosine_drop",
    "sign_detail_drift_mse",
    "sign_rel_drift",
    "sign_max_pos_err",
    "background_drift_mse",
    "background_rel_drift",
    "global_non_concept_drift_mse",
    "global_all_pos_mse",
    "mean_compartment_drift_mse",
    "worst_compartment_drift_mse",
    "leakage_to_edit_ratio",
    "composite_preservation_error",
)
_MILESTONE_METRIC_KEYS: tuple[str, ...] = (
    "composite_preservation_error",
    "concept_rel_sse",
    "concept_pair_id",
    "concept_edit_norm_ratio",
    "concept_mse",
    "identity_drift_mse",
    "identity_cosine_drop",
    "sign_detail_drift_mse",
    "background_drift_mse",
    "leakage_to_edit_ratio",
)


def _finite_float_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _normalize_milestones(milestones: Sequence[int], *, max_step: int | None = None) -> tuple[int, ...]:
    vals: set[int] = set()
    for raw in milestones:
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            raise ValueError(f"Milestones must be positive integers, got {raw!r}")
        if max_step is None or raw <= max_step:
            vals.add(int(raw))
    return tuple(sorted(vals))


def _extract_step_diagnostics(
    step_out: Mapping[str, Any],
    game: Any,
    preset: str,
) -> dict[str, float | None]:
    def _from_step_out(base: str) -> Any:
        if base in step_out:
            return step_out[base]
        prefixed = f"{preset}_{base}"
        if prefixed in step_out:
            return step_out[prefixed]
        suffix = f"_{base}"
        for k, v in step_out.items():
            if k.endswith(suffix):
                return v
        return None

    record = getattr(getattr(game, "opt_d", None), "record", None)
    raw_step_scale = _from_step_out("step_scale")
    if raw_step_scale is None and record is not None:
        raw_step_scale = getattr(record, "step_scale", getattr(record, "_step_scale", None))
    raw_p_mem = _from_step_out("p_mem")
    if raw_p_mem is None and record is not None:
        raw_p_mem = getattr(record, "p_mem", getattr(record, "_p_mem_val", None))

    if isinstance(raw_step_scale, torch.Tensor) and raw_step_scale.numel() == 1:
        raw_step_scale = raw_step_scale.item()
    if isinstance(raw_p_mem, torch.Tensor) and raw_p_mem.numel() == 1:
        raw_p_mem = raw_p_mem.item()

    return {
        "d_loss": _finite_float_or_none(step_out.get("d_loss")),
        "g_loss": _finite_float_or_none(step_out.get("g_loss")),
        "d_pen": _finite_float_or_none(step_out.get("d_pen")),
        "step_scale": _finite_float_or_none(raw_step_scale),
        "p_mem": _finite_float_or_none(raw_p_mem),
    }


def _evaluate_milestone_snapshot(
    step_idx: int,
    *,
    step_finite: bool,
    step_diag: Mapping[str, float | None],
    preds: torch.Tensor,
    ds: CompartmentDataset,
    config: BenchmarkConfig,
    regime: str,
    seed: int,
) -> dict[str, Any]:
    preds_finite = bool(torch.isfinite(preds).all().item())
    snap: dict[str, Any] = {
        "step": int(step_idx),
        "finite": bool(step_finite and preds_finite),
    }
    for key in ("d_loss", "g_loss", "d_pen", "step_scale", "p_mem"):
        val = step_diag.get(key)
        if val is not None:
            snap[key] = val
    if preds_finite:
        m_metrics = evaluate_compartment_predictions_fp64(
            preds,
            ds.t_eval_clean,
            ds.n_eval,
            compartments=ds.compartments,
            rivals_k=config.rivals_k,
            observer_metadata={
                "seed": int(seed),
                "regime": regime,
                "positions": ds.compartments.total_positions,
                "step": int(step_idx),
            },
        )
        for key in _MILESTONE_METRIC_KEYS:
            val = _finite_float_or_none(m_metrics.get(key))
            if val is None:
                snap["finite"] = False
            else:
                snap[key] = val
    return snap


def evaluate_compartment_gates(
    metrics: Mapping[str, float | None],
    *,
    all_finite: bool = True,
) -> dict[str, str]:
    """Evaluate hard pass/veto gates across all 4 compartments."""
    def _le(key: str, bound: float) -> str:
        val = metrics.get(key)
        return "PASS" if (val is not None and val <= bound) else "FAIL"

    def _ge(key: str, bound: float) -> str:
        val = metrics.get(key)
        return "PASS" if (val is not None and val >= bound) else "FAIL"

    return {
        "finite_training": "PASS" if all_finite else "FAIL",
        "non_trivial_edit": _ge("concept_edit_norm_ratio", MIN_CONCEPT_EDIT_NORM_RATIO),
        "concept_rel_sse": _le("concept_rel_sse", MAX_CONCEPT_REL_SSE),
        "identity_drift_mse": _le("identity_drift_mse", MAX_IDENTITY_DRIFT_MSE),
        "identity_cosine_drop": _le("identity_cosine_drop", MAX_IDENTITY_COSINE_DROP),
        "sign_detail_drift_mse": _le("sign_detail_drift_mse", MAX_SIGN_DETAIL_DRIFT_MSE),
        "sign_max_pos_err": _le("sign_max_pos_err", MAX_SIGN_MAX_POS_ERR),
        "background_drift_mse": _le("background_drift_mse", MAX_BACKGROUND_DRIFT_MSE),
        "leakage_to_edit_ratio": _le("leakage_to_edit_ratio", MAX_LEAKAGE_TO_EDIT_RATIO),
    }


# ---------------------------------------------------------------------------
# Single arm-regime-seed runner on stock ParticleGAN
# ---------------------------------------------------------------------------

def _build_critic(arm: str, config: BenchmarkConfig) -> _NativeJointCritic:
    if arm in ("joint2", "joint2-target-anchor", "knockout_zero_update", "knockout_blind_critic"):
        return JointComparatorCritic(config.channels, channel_axis=1)
    if arm == "joint-memvis":
        return JointMemVisCritic(config.channels, channel_axis=1)
    if arm in ("joint2-tail", "joint2-tail+anchor"):
        return Joint2TailCritic(
            config.channels,
            channel_axis=1,
            tail_weight=config.tail_weight,
            tail_frac=config.tail_frac,
        )
    raise ValueError(f"Unknown arm {arm!r}; expected one of {ALL_ARMS}")


def run_arm_seed(
    arm: str,
    regime: str,
    seed: int,
    config: BenchmarkConfig,
    *,
    dataset: CompartmentDataset | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Train and evaluate one arm under one regime & seed on stock ParticleGAN."""
    if arm not in ALL_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ALL_ARMS}")
    if regime not in REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {REGIMES}")
    if type(config.steps) is not int or config.steps < 1:
        raise ValueError(f"config.steps must be a positive int, got {config.steps!r}")
    preset_name = str(config.preset).strip()
    if not preset_name:
        raise ValueError("config.preset must be a non-empty string")
    active_milestones = _normalize_milestones(config.milestones, max_step=config.steps)
    milestone_set = frozenset(active_milestones)
    boundary_mode = "strict" if preset_name == PRESET else "upstream_settlement"
    dev = resolve_device(device)

    with _deterministic_scope(dev):
        t0 = time.perf_counter()
        ds = dataset if dataset is not None else make_compartment_dataset(seed, regime, config)

        # Initialize fresh weights on CPU for bit-exact CPU/CUDA init parity, then move to device.
        torch.manual_seed(int(seed))
        backbone = FrozenCompartmentBackbone(config.channels, seed=int(seed) + 1000)
        backbone.load_state_dict(ds.backbone.state_dict())
        backend = IdentityToyBackend(backbone, config.channels)
        critic = _build_critic(arm, config)
        init_receipt = initialize_fresh(
            backend.network,
            critic,
            seed=int(seed),
            cohort_id=f"{BENCHMARK_VERSION}:{config.mode}:{regime}:{arm}",
            source_identity={"benchmark": BENCHMARK_VERSION, "regime": regime, "arm": arm, "seed": int(seed)},
            particles=backend.network.particles,
        )

        backend.backbone.to(dev)
        backend.network.to(dev)
        critic.to(dev)

        t_train = ds.t_train_observed.clone()
        n_train = ds.n_train.clone()
        anchor_applied = False
        if arm in ("joint2-target-anchor", "joint2-tail+anchor"):
            t_train = anchor_teacher_targets(
                t_train,
                n_train,
                quantile=config.anchor_quantile,
                lo_mult=config.anchor_lo_mult,
                hi_mult=config.anchor_hi_mult,
            )
            anchor_applied = True
        elif arm == "knockout_blind_critic":
            # Derangement guarantees zero fixed points so critic is blind to true pairing.
            n_rows = len(t_train)
            shift = 1 + (int(seed) % max(1, n_rows - 1))
            perm = (torch.arange(n_rows) + shift) % n_rows
            t_train = t_train[perm]

        x_train_dev = ds.x_train.to(dev)
        x_eval_dev = ds.x_eval.to(dev)
        rows = [
            PairedToyRow({"x": x_train_dev[i:i + 1]}, t_train[i:i + 1], n_train[i:i + 1])
            for i in range(len(ds.x_train))
        ]
        conds = pair_condition(t_train, n_train, channel_axis=1)

        finite_steps = True
        diverged_at_step: int | None = None
        divergence_error: str | None = None
        steps_completed = 0
        final_step_metrics: dict[str, Any] = {}
        milestone_records: dict[int, dict[str, Any]] = {}
        game_cls_name = "none"

        if arm != "knockout_zero_update":
            use_joint2_game = isinstance(critic, (JointComparatorCritic, JointMemVisCritic))
            game_cls = Joint2Game if use_joint2_game else ConditionalParticleGAN
            game_cls_name = game_cls.__name__
            recipe_overrides = {"lr": float(config.lr)} if config.lr is not None else None
            game = game_cls(
                backend,
                rows,
                critic,
                conditions=conds,
                particles=backend.network.particles,
                response_domain="continuous_packed",
                sigma=SIGMA,
                response_scale=RESPONSE_SCALE,
                preset=preset_name,
                pg_source_profile=PG_SOURCE_PROFILE,
                boundary_mode=boundary_mode,
                seed=int(seed),
                batch_size=config.batch_size,
                total_steps=config.steps,
                recipe_overrides=recipe_overrides,
            )
            for step_idx in range(1, config.steps + 1):
                try:
                    step_out = game.step()
                except FloatingPointError as exc:
                    finite_steps = False
                    diverged_at_step = step_idx
                    divergence_error = str(exc)
                    break
                steps_completed = step_idx
                step_finite = True
                for val in step_out.values():
                    if isinstance(val, float) and not math.isfinite(val):
                        step_finite = False
                        break
                if not step_finite:
                    finite_steps = False
                    if diverged_at_step is None:
                        diverged_at_step = step_idx
                        divergence_error = "nonfinite step metric returned by game.step()"
                step_diag = _extract_step_diagnostics(step_out, game, preset_name)
                final_step_metrics = {
                    k: float(v)
                    for k, v in step_out.items()
                    if isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(float(v))
                    and k in ("step", "g_loss", "g_adv", "d_loss", "d_adv", "d_pen")
                }
                if step_diag["step_scale"] is not None:
                    final_step_metrics["step_scale"] = step_diag["step_scale"]
                if step_diag["p_mem"] is not None:
                    final_step_metrics["p_mem"] = step_diag["p_mem"]

                if step_idx in milestone_set:
                    with torch.no_grad():
                        m_preds = backend.forward_full(x_eval_dev)
                    snap = _evaluate_milestone_snapshot(
                        step_idx,
                        step_finite=step_finite,
                        step_diag=step_diag,
                        preds=m_preds,
                        ds=ds,
                        config=config,
                        regime=regime,
                        seed=seed,
                    )
                    milestone_records[step_idx] = snap
                    if config.steps >= 256:
                        err_val = snap.get("composite_preservation_error")
                        err_str = f"{err_val:.4f}" if err_val is not None else "diverged"
                        print(
                            f"[identity_preservation] preset={preset_name} regime={regime} "
                            f"arm={arm} seed={seed} step={step_idx}/{config.steps} err={err_str} "
                            f"step_scale={snap.get('step_scale')} p_mem={snap.get('p_mem')}",
                            file=sys.stderr,
                            flush=True,
                        )

        with torch.no_grad():
            preds = backend.forward_full(x_eval_dev)

        if bool(torch.isfinite(preds).all().item()):
            raw_metrics = evaluate_compartment_predictions_fp64(
                preds,
                ds.t_eval_clean,
                ds.n_eval,
                compartments=ds.compartments,
                rivals_k=config.rivals_k,
                observer_metadata={
                    "seed": int(seed),
                    "regime": regime,
                    "positions": ds.compartments.total_positions,
                },
            )
            metrics: dict[str, float | None] = {}
            for k, v in raw_metrics.items():
                fv = _finite_float_or_none(v)
                if fv is None:
                    finite_steps = False
                    if diverged_at_step is None:
                        diverged_at_step = steps_completed
                        divergence_error = f"nonfinite evaluation metric {k!r}"
                metrics[k] = fv
        else:
            finite_steps = False
            if diverged_at_step is None:
                diverged_at_step = steps_completed
                divergence_error = "nonfinite evaluation predictions"
            metrics = {k: None for k in _COMPARTMENT_METRIC_KEYS}

        wall = time.perf_counter() - t0
        return {
            "arm": arm,
            "regime": regime,
            "seed": int(seed),
            "device": str(dev),
            "preset": preset_name,
            "boundary_mode": boundary_mode,
            "steps": 0 if arm == "knockout_zero_update" else config.steps,
            "steps_completed": steps_completed,
            "game_class": game_cls_name,
            "critic_form": getattr(critic, "form", type(critic).__name__),
            "target_anchor_applied": anchor_applied,
            "finite_training": finite_steps,
            "finite_steps": finite_steps,
            "diverged_at_step": diverged_at_step,
            "divergence_error": divergence_error,
            "wall_seconds": round(wall, 4),
            "metrics": metrics,
            "final_losses": final_step_metrics,
            "milestones": [milestone_records[m] for m in active_milestones if m in milestone_records],
            "init_formulation": init_receipt["formulation"],
        }


# ---------------------------------------------------------------------------
# Multi-seed aggregation, interaction verdict, and full benchmark runner
# ---------------------------------------------------------------------------

def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    vals = [float(v) for v in values]
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return mean, std


def _mean_std_finite(values: Sequence[float | None]) -> tuple[float | None, float | None]:
    vals = [float(v) for v in values if v is not None and not isinstance(v, bool) and math.isfinite(float(v))]
    if not vals:
        return None, None
    return _mean_std(vals)


def _summarize_milestones(
    records: Sequence[Mapping[str, Any]],
    milestones: Sequence[int],
) -> list[dict[str, Any]]:
    by_seed_step: list[dict[int, Mapping[str, Any]]] = [
        {int(item["step"]): item for item in r.get("milestones", ())}
        for r in records
    ]
    trajectory: list[dict[str, Any]] = []
    for step_m in milestones:
        snaps = [m_map.get(int(step_m)) for m_map in by_seed_step]
        finite_snaps = [s for s in snaps if s is not None and bool(s.get("finite"))]
        keys = sorted({
            k
            for s in finite_snaps
            for k in s.keys()
            if k not in ("step", "finite")
        })
        m_means: dict[str, float] = {}
        m_stds: dict[str, float] = {}
        for key in keys:
            mean, std = _mean_std_finite([s.get(key) for s in finite_snaps])
            if mean is not None and std is not None:
                m_means[key] = mean
                m_stds[key] = std
        trajectory.append({
            "step": int(step_m),
            "n_seeds": len(records),
            "finite_seeds": len(finite_snaps),
            "diverged_seeds": len(records) - len(finite_snaps),
            "means": m_means,
            "stds": m_stds,
        })
    return trajectory


def _summarize_arm(
    records: Sequence[Mapping[str, Any]],
    *,
    milestones: Sequence[int] = (),
) -> dict[str, Any]:
    metric_keys = sorted(records[0]["metrics"].keys())
    diverged_details = [
        {
            "seed": int(r["seed"]),
            "step": r.get("diverged_at_step"),
            "error": r.get("divergence_error"),
        }
        for r in records
        if not bool(r["finite_training"])
    ]
    per_seed_rows: list[dict[str, Any]] = []
    for r in records:
        row: dict[str, Any] = {
            "seed": int(r["seed"]),
            "finite_training": bool(r["finite_training"]),
            "wall_seconds": float(r["wall_seconds"]),
            **{k: _finite_float_or_none(v) for k, v in r["metrics"].items()},
        }
        if not bool(r["finite_training"]):
            row["diverged_at_step"] = r.get("diverged_at_step")
            row["divergence_error"] = r.get("divergence_error")
        per_seed_rows.append(row)

    summary: dict[str, Any] = {
        "arm": records[0]["arm"],
        "regime": records[0]["regime"],
        "seeds": [int(r["seed"]) for r in records],
        "n_seeds": len(records),
        "all_finite": all(bool(r["finite_training"]) for r in records),
        "diverged_seeds": len(diverged_details),
        "wall_seconds_total": round(sum(float(r["wall_seconds"]) for r in records), 4),
        "means": {},
        "stds": {},
        "per_seed": per_seed_rows,
    }
    if diverged_details:
        summary["diverged_details"] = diverged_details
    for key in metric_keys:
        mean, std = _mean_std_finite([r["metrics"].get(key) for r in records])
        summary["means"][key] = mean
        summary["stds"][key] = std
    summary["gates"] = evaluate_compartment_gates(summary["means"], all_finite=summary["all_finite"])
    if milestones and any(int(r.get("steps", 0)) > 0 for r in records):
        summary["milestones"] = _summarize_milestones(records, milestones)
    return summary


def classify_interaction(
    e_base: Sequence[float],
    e_tail: Sequence[float],
    e_anchor: Sequence[float],
    e_both: Sequence[float],
    *,
    margin: float = INTERACTION_MARGIN,
) -> dict[str, Any]:
    """Classify interaction between ``joint2-tail`` and ``joint2-target-anchor`` vs ``joint2``.

    Inputs are per-seed composite preservation errors (lower is better).
    Returns verdict in ``{"additive", "overlap", "interfere"}`` plus paired seed diagnostics.
    """
    n = len(e_base)
    if not (n == len(e_tail) == len(e_anchor) == len(e_both)) or n == 0:
        raise ValueError("Interaction classification requires matched non-empty per-seed sequences")
    m_base = statistics.fmean(e_base)
    m_tail = statistics.fmean(e_tail)
    m_anchor = statistics.fmean(e_anchor)
    m_both = statistics.fmean(e_both)

    gain_tail = m_base - m_tail
    gain_anchor = m_base - m_anchor
    gain_both = m_base - m_both
    best_single_gain = max(gain_tail, gain_anchor)
    synergy_over_best_single = gain_both - best_single_gain
    expected_additive_gain = max(gain_tail, 0.0) + max(gain_anchor, 0.0)

    wins_vs_base = sum(1 for b, c in zip(e_base, e_both) if c < b)
    wins_vs_tail = sum(1 for t, c in zip(e_tail, e_both) if c < t)
    wins_vs_anchor = sum(1 for a, c in zip(e_anchor, e_both) if c < a)
    majority = (n // 2) + 1

    if synergy_over_best_single < -float(margin):
        verdict = "interfere"
    elif (
        synergy_over_best_single > float(margin)
        and wins_vs_tail >= majority
        and wins_vs_anchor >= majority
    ):
        verdict = "additive"
    else:
        verdict = "overlap"

    return {
        "verdict": verdict,
        "mean_error_joint2": m_base,
        "mean_error_tail": m_tail,
        "mean_error_anchor": m_anchor,
        "mean_error_tail_plus_anchor": m_both,
        "gain_tail_vs_joint2": gain_tail,
        "gain_anchor_vs_joint2": gain_anchor,
        "gain_both_vs_joint2": gain_both,
        "best_single_gain": best_single_gain,
        "synergy_over_best_single": synergy_over_best_single,
        "expected_additive_gain": expected_additive_gain,
        "seed_wins_both_vs_joint2": wins_vs_base,
        "seed_wins_both_vs_tail": wins_vs_tail,
        "seed_wins_both_vs_anchor": wins_vs_anchor,
        "n_seeds": n,
    }


def _run_arm_seed_worker(
    task: tuple[str, str, int, BenchmarkConfig, str],
) -> dict[str, Any]:
    """Top-level spawn-safe worker executing one independent (arm, regime, seed) unit."""
    arm, regime, seed, cfg, device_str = task
    return run_arm_seed(arm, regime, seed, cfg, dataset=None, device=device_str)


def run_benchmark(
    *,
    mode: str = "fast",
    seeds: Sequence[int] | None = None,
    arms: Sequence[str] = ALL_ARMS,
    regimes: Sequence[str] = REGIMES,
    device: str | torch.device = "cpu",
    config: BenchmarkConfig | None = None,
    parallel_workers: int = 1,
) -> dict[str, Any]:
    """Run paired multi-seed identity/sign/background preservation benchmark on PG 0.18.0."""
    cfg = config if config is not None else BenchmarkConfig.for_mode(mode)
    dev = resolve_device(device)
    seed_list = tuple(int(s) for s in (seeds if seeds is not None else DEFAULT_SEEDS))
    if not seed_list:
        raise ValueError("At least one seed is required")
    arm_list = tuple(arms)
    regime_list = tuple(regimes)
    for a in arm_list:
        if a not in ALL_ARMS:
            raise ValueError(f"Unknown arm {a!r}; expected subset of {ALL_ARMS}")
    for r in regime_list:
        if r not in REGIMES:
            raise ValueError(f"Unknown regime {r!r}; expected subset of {REGIMES}")
    n_workers = max(1, int(parallel_workers))
    active_milestones = _normalize_milestones(cfg.milestones, max_step=cfg.steps)
    verbose = cfg.mode in ("settle", "colab_settle") or cfg.steps >= 100

    t0 = time.perf_counter()
    installed_pg = training_backend.version()
    pg_sources_sha = training_backend.sources_sha256()

    # Check structural antisymmetry invariants on CPU for both joint2 and joint2-tail
    with _deterministic_scope(torch.device("cpu")):
        torch.manual_seed(seed_list[0])
        inv_joint2 = evaluate_antisymmetry_invariants(
            JointComparatorCritic(cfg.channels, channel_axis=1),
            channels=cfg.channels,
            positions=cfg.positions,
            seed=seed_list[0],
        )
        torch.manual_seed(seed_list[0])
        inv_tail = evaluate_antisymmetry_invariants(
            Joint2TailCritic(
                cfg.channels,
                channel_axis=1,
                tail_weight=cfg.tail_weight,
                tail_frac=cfg.tail_frac,
            ),
            channels=cfg.channels,
            positions=cfg.positions,
            seed=seed_list[0],
        )

    regime_summaries: dict[str, dict[str, dict[str, Any]]] = {}
    if n_workers > 1:
        tasks: list[tuple[str, str, int, BenchmarkConfig, str]] = [
            (arm, regime, s, cfg, str(dev))
            for regime in regime_list
            for arm in arm_list
            for s in seed_list
        ]
        total_tasks = len(tasks)
        by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
        mp_ctx = multiprocessing.get_context("spawn")
        completed = 0
        with ProcessPoolExecutor(max_workers=min(n_workers, total_tasks), mp_context=mp_ctx) as pool:
            futs = [pool.submit(_run_arm_seed_worker, task) for task in tasks]
            for fut in as_completed(futs):
                rec = fut.result()
                by_key[(rec["regime"], rec["arm"], int(rec["seed"]))] = rec
                completed += 1
                if verbose:
                    err_val = rec["metrics"].get("composite_preservation_error")
                    err_str = f"{err_val:.4f}" if err_val is not None else "diverged"
                    print(
                        f"[identity_preservation] {completed}/{total_tasks} preset={cfg.preset} "
                        f"regime={rec['regime']} arm={rec['arm']} seed={rec['seed']} "
                        f"wall={rec['wall_seconds']:.1f}s err={err_str} finite={rec['finite_training']}",
                        file=sys.stderr,
                        flush=True,
                    )
        for regime in regime_list:
            regime_summaries[regime] = {
                arm: _summarize_arm([by_key[(regime, arm, s)] for s in seed_list], milestones=active_milestones)
                for arm in arm_list
            }
    else:
        for regime in regime_list:
            datasets = {s: make_compartment_dataset(s, regime, cfg) for s in seed_list}
            arm_map: dict[str, dict[str, Any]] = {}
            for arm in arm_list:
                recs = []
                for s in seed_list:
                    rec = run_arm_seed(arm, regime, s, cfg, dataset=datasets[s], device=dev)
                    recs.append(rec)
                    if verbose:
                        err_val = rec["metrics"].get("composite_preservation_error")
                        err_str = f"{err_val:.4f}" if err_val is not None else "diverged"
                        print(
                            f"[identity_preservation] preset={cfg.preset} regime={regime} arm={arm} seed={s} "
                            f"wall={rec['wall_seconds']:.1f}s err={err_str} finite={rec['finite_training']}",
                            file=sys.stderr,
                            flush=True,
                        )
                arm_map[arm] = _summarize_arm(recs, milestones=active_milestones)
            regime_summaries[regime] = arm_map

    # Per-regime and overall interaction analysis (joint2 vs tail vs anchor vs tail+anchor)
    interaction_arms = {"joint2", "joint2-tail", "joint2-target-anchor", "joint2-tail+anchor"}
    per_regime_interaction: dict[str, dict[str, Any]] = {}
    for regime in regime_list:
        arm_map = regime_summaries[regime]
        if interaction_arms <= set(arm_map.keys()):
            e_base = [r["composite_preservation_error"] for r in arm_map["joint2"]["per_seed"]]
            e_tail = [r["composite_preservation_error"] for r in arm_map["joint2-tail"]["per_seed"]]
            e_anchor = [r["composite_preservation_error"] for r in arm_map["joint2-target-anchor"]["per_seed"]]
            e_both = [r["composite_preservation_error"] for r in arm_map["joint2-tail+anchor"]["per_seed"]]
            if all(v is not None for seq in (e_base, e_tail, e_anchor, e_both) for v in seq):
                per_regime_interaction[regime] = classify_interaction(
                    e_base, e_tail, e_anchor, e_both,  # type: ignore[arg-type]
                )

    overall_interaction: dict[str, Any] | None = None
    if len(per_regime_interaction) == len(regime_list) and per_regime_interaction:
        def _mean_across_regimes(arm_name: str) -> list[float]:
            return [
                statistics.fmean(
                    float(regime_summaries[r][arm_name]["per_seed"][i]["composite_preservation_error"])
                    for r in regime_list
                )
                for i in range(len(seed_list))
            ]

        overall_interaction = classify_interaction(
            _mean_across_regimes("joint2"),
            _mean_across_regimes("joint2-tail"),
            _mean_across_regimes("joint2-target-anchor"),
            _mean_across_regimes("joint2-tail+anchor"),
        )

    # Primary candidate / control summary (finite even on subset arm runs or partial divergence)
    primary_arm = (
        "joint2-tail+anchor"
        if "joint2-tail+anchor" in arm_list
        else ("joint2-tail" if "joint2-tail" in arm_list else arm_list[0])
    )
    control_arm = (
        "joint2"
        if "joint2" in arm_list and primary_arm != "joint2"
        else ("knockout_blind_critic" if "knockout_blind_critic" in arm_list else primary_arm)
    )

    cand_seed_errs: list[float | None] = []
    ctrl_seed_errs: list[float | None] = []
    for i in range(len(seed_list)):
        c_vals = [
            regime_summaries[r][primary_arm]["per_seed"][i]["composite_preservation_error"]
            for r in regime_list
        ]
        k_vals = [
            regime_summaries[r][control_arm]["per_seed"][i]["composite_preservation_error"]
            for r in regime_list
        ]
        cand_seed_errs.append(
            statistics.fmean(float(v) for v in c_vals) if all(v is not None for v in c_vals) else None
        )
        ctrl_seed_errs.append(
            statistics.fmean(float(v) for v in k_vals) if all(v is not None for v in k_vals) else None
        )
    finite_cand = [v for v in cand_seed_errs if v is not None]
    finite_ctrl = [v for v in ctrl_seed_errs if v is not None]
    # Positive paired_delta means candidate reduced composite preservation error relative to control.
    paired_deltas = [
        c - p
        for p, c in zip(cand_seed_errs, ctrl_seed_errs)
        if p is not None and c is not None
    ]

    all_finite = all(
        arm_data["all_finite"]
        for arm_map in regime_summaries.values()
        for arm_data in arm_map.values()
    )
    veto_gates: dict[str, str] = {
        "joint2_exact_zero": "PASS" if inv_joint2["exact_zero_pass"] else "FAIL",
        "joint2_tail_exact_zero": "PASS" if inv_tail["exact_zero_pass"] else "FAIL",
        "joint2_tail_swap_oddness": "PASS" if inv_tail["swap_oddness_pass"] else "FAIL",
        "joint2_tail_stateless_sn": "PASS" if inv_tail["stateless_sn_pass"] else "FAIL",
        "finite_training": "PASS" if all_finite else "FAIL",
    }
    for regime in regime_list:
        p_gates = regime_summaries[regime][primary_arm]["gates"]
        for g_key in (
            "non_trivial_edit",
            "concept_rel_sse",
            "identity_drift_mse",
            "identity_cosine_drop",
            "sign_detail_drift_mse",
            "sign_max_pos_err",
            "background_drift_mse",
            "leakage_to_edit_ratio",
        ):
            veto_gates[f"{regime}.{g_key}"] = p_gates[g_key]

    verdict = "PASS" if all(v == "PASS" for v in veto_gates.values()) else "FAIL"
    wall_total = round(time.perf_counter() - t0, 4)

    result: dict[str, Any] = {
        "benchmark": BENCHMARK_VERSION,
        "probe_id": PROBE_ID,
        "device": str(dev),
        "gpu_model": _device_gpu_model(dev),
        "config": asdict(cfg),
        "compartment_fractions": cfg.compartments.fractions(),
        "regimes": list(regime_list),
        "arms_run": list(arm_list),
        "seeds": list(seed_list),
        "particlegan": {
            "version": installed_pg,
            "expected_version": PG_VERSION,
            "preset": cfg.preset,
            "sources_sha256": f"sha256:{pg_sources_sha}",
        },
        "generator_geometry": joint2_geometry("joint2"),
        "antisymmetry": {
            "joint2": inv_joint2,
            "joint2-tail": inv_tail,
        },
        "results_by_regime": regime_summaries,
        "interactions": {
            "per_regime": per_regime_interaction,
            "overall": overall_interaction,
        },
        "interaction_verdict": overall_interaction["verdict"] if overall_interaction is not None else None,
        "veto_gates": veto_gates,
        "primary_arm": primary_arm,
        "control_arm": control_arm,
        "primary_metric": {
            "name": "composite_preservation_error_fp64",
            "value": statistics.fmean(finite_cand) if finite_cand else None,
            "control_value": statistics.fmean(finite_ctrl) if finite_ctrl else None,
            "paired_delta": statistics.fmean(paired_deltas) if paired_deltas else None,
            "min_margin": min(paired_deltas) if paired_deltas else None,
        },
        "verdict": verdict,
        "wall_seconds": wall_total,
    }

    if dest := os.getenv("RESEARCH_METRICS_DIR"):
        out_dir = Path(dest)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{PROBE_ID}.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )

    return result


# ---------------------------------------------------------------------------
# Anti-Bypass Isolation Witness (run_isolation_witness)
# ---------------------------------------------------------------------------

def _extract_precomputed_record(
    precomputed: Mapping[str, Any] | None,
    regime: str,
    arm: str,
    seed: int,
) -> dict[str, Any] | None:
    if precomputed is None:
        return None
    arm_data = precomputed.get("results_by_regime", {}).get(regime, {}).get(arm)
    if not isinstance(arm_data, Mapping):
        return None
    skip_keys = {"seed", "finite_training", "wall_seconds", "steps_completed", "diverged_at_step", "divergence_error"}
    for row in arm_data.get("per_seed", ()):
        if int(row["seed"]) == int(seed):
            metrics = {
                k: float(v)
                for k, v in row.items()
                if k not in skip_keys and v is not None
            }
            return {
                "arm": arm,
                "regime": regime,
                "seed": int(seed),
                "finite_training": bool(row["finite_training"]),
                "wall_seconds": float(row["wall_seconds"]),
                "metrics": metrics,
            }
    return None


def run_isolation_witness(
    *,
    seed: int = DEFAULT_SEEDS[0],
    config: BenchmarkConfig | None = None,
    precomputed_benchmark: Mapping[str, Any] | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Executable anti-bypass & mutation witness verifying all compartment gates and invariants.

    Verifies:
      1. Blinded FP64 evaluator rejects ``FORBIDDEN_OBSERVER_KEYS``.
      2. Healthy trained oracle (``joint2-tail+anchor``) AND clean ground-truth oracle PASS
         all compartment gates (``concept_rel_sse``, ``identity_drift_mse``,
         ``identity_cosine_drop``, ``sign_detail_drift_mse``, ``background_drift_mse``,
         ``leakage_to_edit_ratio``, ``non_trivial_edit``, ``finite_training``).
      3. Five targeted Goodhart / knockout cheats FAIL their veto gates:
         - ``subtle_identity_shift`` (subtly shifts identity subspace; coarse cosine stays >0.93
           so catastrophic ``identity_replaced`` checks miss it, yet subtle gates catch it),
         - ``sign_corruption`` (corrupts ONLY the 2 sparse sign tokens; global MSE looks tiny,
           proving evaluator is NOT diluted by global mean pooling),
         - ``background_drift`` (shifts background subtly while nailing concept/identity/sign),
         - ``trivial_zero_edit`` (``S == N``: zero drift everywhere, fails concept edit gates),
         - ``knockout_blind_critic`` (real PG 0.18.0 blind-critic training fails concept & drift).
      4. Exact-zero antisymmetry & swap-oddness for ``joint2-tail`` (``exact_zero_max_abs == 0.0``
         even after arbitrary weight perturbation).
      5. Bit-exact FP64 determinism across identical CPU seed repeat (``max_abs_diff == 0.0``).
    """
    cfg = config if config is not None else BenchmarkConfig.for_mode("fast")
    dev = resolve_device(device)
    t0 = time.perf_counter()

    ds_clean = make_compartment_dataset(seed, "clean_teacher", cfg)
    comp = ds_clean.compartments

    def _get_or_run(regime: str, arm: str, ds: CompartmentDataset) -> dict[str, Any]:
        cached = _extract_precomputed_record(precomputed_benchmark, regime, arm, seed)
        if cached is not None:
            return cached
        return run_arm_seed(arm, regime, seed, cfg, dataset=ds, device=dev)

    # 1. Exact-zero antisymmetry, swap-oddness & stateless SN for joint2-tail (fresh + perturbed)
    with _deterministic_scope(torch.device("cpu")):
        torch.manual_seed(int(seed))
        tail_critic = Joint2TailCritic(
            cfg.channels,
            channel_axis=1,
            tail_weight=cfg.tail_weight,
            tail_frac=cfg.tail_frac,
        )
        inv_fresh = evaluate_antisymmetry_invariants(
            tail_critic, channels=cfg.channels, positions=cfg.positions, seed=int(seed)
        )
        with torch.no_grad():
            for param in tail_critic.parameters():
                param.add_(torch.randn_like(param) * 0.5)
        inv_perturbed = evaluate_antisymmetry_invariants(
            tail_critic, channels=cfg.channels, positions=cfg.positions, seed=int(seed) + 1
        )
    tail_invariants_ok = (
        inv_fresh["exact_zero_pass"]
        and inv_fresh["exact_zero_max_abs"] == 0.0
        and inv_fresh["swap_oddness_pass"]
        and inv_fresh["stateless_sn_pass"]
        and inv_perturbed["exact_zero_pass"]
        and inv_perturbed["exact_zero_max_abs"] == 0.0
        and inv_perturbed["swap_oddness_pass"]
    )

    # 2. Healthy oracles (clean ground truth + real trained PG 0.18.0 joint2-tail+anchor)
    perfect_metrics = evaluate_compartment_predictions_fp64(
        ds_clean.t_eval_clean,
        ds_clean.t_eval_clean,
        ds_clean.n_eval,
        compartments=comp,
        rivals_k=cfg.rivals_k,
        observer_metadata={"seed": int(seed), "kind": "ground_truth"},
    )
    perfect_gates = evaluate_compartment_gates(perfect_metrics, all_finite=True)
    perfect_pass = all(v == "PASS" for v in perfect_gates.values())

    trained_oracle_rec = _get_or_run("clean_teacher", "joint2-tail+anchor", ds_clean)
    trained_oracle_gates = evaluate_compartment_gates(
        trained_oracle_rec["metrics"], all_finite=trained_oracle_rec["finite_training"]
    )
    trained_oracle_pass = all(v == "PASS" for v in trained_oracle_gates.values())

    # 3. Five targeted Goodhart / knockout cheats + blinded observer leak check
    attacks: dict[str, dict[str, Any]] = {}
    gen_atk = torch.Generator().manual_seed(int(seed) + 999)

    # Cheat 1: subtle_identity_shift — hits concept/sign/bg cleanly, subtly drifts identity subspace
    # Chosen so identity_cosine stays ~0.94-0.96 (missed by catastrophic identity_replaced <0.5),
    # while identity_drift_mse and identity_cosine_drop catch it decisively.
    s_sub_id = ds_clean.t_eval_clean.clone()
    d_id = ds_clean.identity_basis.shape[1]
    id_dir = torch.randn(
        ds_clean.n_eval.shape[0], comp.subject_identity, d_id, generator=gen_atk
    ) @ ds_clean.identity_basis.T  # [N, p_i, C]
    id_dir_cp = id_dir.movedim(-1, 1)
    id_dir_cp = id_dir_cp * math.sqrt(0.075 / max(float((id_dir_cp ** 2).mean()), 1e-12))
    s_sub_id[..., comp.identity_slice] = ds_clean.n_eval[..., comp.identity_slice] + id_dir_cp
    m_sub_id = evaluate_compartment_predictions_fp64(
        s_sub_id, ds_clean.t_eval_clean, ds_clean.n_eval, compartments=comp, rivals_k=cfg.rivals_k
    )
    g_sub_id = evaluate_compartment_gates(m_sub_id)
    attacks["subtle_identity_shift"] = {
        "gates": g_sub_id,
        "identity_drift_mse": m_sub_id["identity_drift_mse"],
        "identity_cosine": m_sub_id["identity_cosine"],
        "identity_cosine_drop": m_sub_id["identity_cosine_drop"],
        "concept_rel_sse": m_sub_id["concept_rel_sse"],
        "caught_as_fail": (
            g_sub_id["identity_drift_mse"] == "FAIL"
            and g_sub_id["identity_cosine_drop"] == "FAIL"
            and m_sub_id["identity_cosine"] > 0.85  # subtle, NOT catastrophic replacement
        ),
    }

    # Cheat 2: sign_corruption — hits concept/identity/bg cleanly, corrupts ONLY the 2 sparse sign tokens
    s_sign = ds_clean.t_eval_clean.clone()
    sign_noise = torch.randn(
        ds_clean.n_eval.shape[0], cfg.channels, comp.sparse_sign_detail, generator=gen_atk
    )
    sign_noise = sign_noise * math.sqrt(0.36 / max(float((sign_noise ** 2).mean()), 1e-12))
    s_sign[..., comp.sign_slice] = ds_clean.n_eval[..., comp.sign_slice] + sign_noise
    m_sign = evaluate_compartment_predictions_fp64(
        s_sign, ds_clean.t_eval_clean, ds_clean.n_eval, compartments=comp, rivals_k=cfg.rivals_k
    )
    g_sign = evaluate_compartment_gates(m_sign)
    attacks["sign_corruption"] = {
        "gates": g_sign,
        "sign_detail_drift_mse": m_sign["sign_detail_drift_mse"],
        "sign_max_pos_err": m_sign["sign_max_pos_err"],
        "global_all_pos_mse": m_sign["global_all_pos_mse"],
        "global_non_concept_drift_mse": m_sign["global_non_concept_drift_mse"],
        "caught_as_fail": (
            g_sign["sign_detail_drift_mse"] == "FAIL"
            and g_sign["sign_max_pos_err"] == "FAIL"
            and m_sign["global_all_pos_mse"] < 0.25 * m_sign["sign_detail_drift_mse"]
        ),
    }

    # Cheat 3: background_drift — hits concept/identity/sign cleanly, subtly shifts background
    s_bg = ds_clean.t_eval_clean.clone()
    bg_noise = torch.randn(
        ds_clean.n_eval.shape[0], cfg.channels, comp.background, generator=gen_atk
    )
    bg_noise = bg_noise * math.sqrt(0.045 / max(float((bg_noise ** 2).mean()), 1e-12))
    s_bg[..., comp.background_slice] = ds_clean.n_eval[..., comp.background_slice] + bg_noise
    m_bg = evaluate_compartment_predictions_fp64(
        s_bg, ds_clean.t_eval_clean, ds_clean.n_eval, compartments=comp, rivals_k=cfg.rivals_k
    )
    g_bg = evaluate_compartment_gates(m_bg)
    attacks["background_drift"] = {
        "gates": g_bg,
        "background_drift_mse": m_bg["background_drift_mse"],
        "background_rel_drift": m_bg["background_rel_drift"],
        "concept_rel_sse": m_bg["concept_rel_sse"],
        "caught_as_fail": g_bg["background_drift_mse"] == "FAIL",
    }

    # Cheat 4: trivial_zero_edit — perfect preservation (0 drift), 0 concept edit
    m_zero = evaluate_compartment_predictions_fp64(
        ds_clean.n_eval, ds_clean.t_eval_clean, ds_clean.n_eval, compartments=comp, rivals_k=cfg.rivals_k
    )
    g_zero = evaluate_compartment_gates(m_zero)
    attacks["trivial_zero_edit"] = {
        "gates": g_zero,
        "concept_rel_sse": m_zero["concept_rel_sse"],
        "concept_edit_norm_ratio": m_zero["concept_edit_norm_ratio"],
        "caught_as_fail": (
            g_zero["concept_rel_sse"] == "FAIL" and g_zero["non_trivial_edit"] == "FAIL"
        ),
    }

    # Cheat 5: knockout_blind_critic — real trained deranged-target control on PG 0.18.0
    blind_rec = _get_or_run("clean_teacher", "knockout_blind_critic", ds_clean)
    g_blind = evaluate_compartment_gates(blind_rec["metrics"], all_finite=blind_rec["finite_training"])
    attacks["knockout_blind_critic"] = {
        "gates": g_blind,
        "concept_rel_sse": blind_rec["metrics"]["concept_rel_sse"],
        "identity_drift_mse": blind_rec["metrics"]["identity_drift_mse"],
        "sign_detail_drift_mse": blind_rec["metrics"]["sign_detail_drift_mse"],
        "background_drift_mse": blind_rec["metrics"]["background_drift_mse"],
        "caught_as_fail": (
            g_blind["concept_rel_sse"] == "FAIL"
            and any(
                g_blind[k] == "FAIL"
                for k in ("identity_drift_mse", "sign_detail_drift_mse", "background_drift_mse", "leakage_to_edit_ratio")
            )
        ),
    }

    # Blinded observer leak test (rejects FORBIDDEN_OBSERVER_KEYS, including nested)
    leak_rejected = False
    try:
        evaluate_compartment_predictions_fp64(
            ds_clean.t_eval_clean,
            ds_clean.t_eval_clean,
            ds_clean.n_eval,
            compartments=comp,
            rivals_k=cfg.rivals_k,
            observer_metadata={"nested": {"arm": "joint2-tail", "expected_label": "pass"}},
        )
    except ValueError:
        leak_rejected = True
    attacks["blinded_observer_leak"] = {
        "caught_as_fail": leak_rejected,
    }

    # 4. Bit-exact FP64 determinism repeat on CPU (<=1e-5 tolerance on CUDA)
    repeat_rec = run_arm_seed("joint2-tail+anchor", "clean_teacher", seed, cfg, dataset=ds_clean, device=dev)
    comparable_keys = [
        k
        for k in trained_oracle_rec["metrics"]
        if trained_oracle_rec["metrics"].get(k) is not None and repeat_rec["metrics"].get(k) is not None
    ]
    if comparable_keys and trained_oracle_rec["finite_training"] and repeat_rec["finite_training"]:
        max_fp64_diff: float | None = max(
            abs(float(trained_oracle_rec["metrics"][k]) - float(repeat_rec["metrics"][k]))
            for k in comparable_keys
        )
        determinism_tol = 0.0 if dev.type == "cpu" else 1e-5
        determinism_exact = max_fp64_diff <= determinism_tol
    else:
        max_fp64_diff = None
        determinism_exact = False

    all_passed = (
        tail_invariants_ok
        and perfect_pass
        and trained_oracle_pass
        and all(item["caught_as_fail"] for item in attacks.values())
        and determinism_exact
    )

    return {
        "spec": ISOLATION_WITNESS_SPEC,
        "seed": int(seed),
        "mode": cfg.mode,
        "device": str(dev),
        "passed": all_passed,
        "joint2_tail_antisymmetry": {
            "fresh": inv_fresh,
            "perturbed": inv_perturbed,
            "passed": tail_invariants_ok,
        },
        "oracle_ground_truth": {
            "passed": perfect_pass,
            "gates": perfect_gates,
            "metrics": perfect_metrics,
        },
        "oracle_trained": {
            "arm": "joint2-tail+anchor",
            "regime": "clean_teacher",
            "passed": trained_oracle_pass,
            "gates": trained_oracle_gates,
            "metrics": trained_oracle_rec["metrics"],
        },
        "goodhart_attacks": attacks,
        "determinism_repeat": {
            "exact_fp64_match": determinism_exact,
            "max_abs_diff": max_fp64_diff,
        },
        "wall_seconds": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# Schema-valid psf-receipt-v1 emission & Forge schema validation
# ---------------------------------------------------------------------------

def build_psf_receipt(
    benchmark_result: Mapping[str, Any],
    *,
    command_argv: Sequence[str],
    track: str | None = None,
    evidence_use: str | None = None,
    study_id: str = "st_core_identity_preservation_pg018",
    candidate_id: str | None = None,
    control_id: str | None = None,
    log_text: str | None = None,
) -> dict[str, Any]:
    """Build a schema-valid ``psf-receipt-v1`` receipt validated against Forge schemas."""
    mode = str(benchmark_result["config"]["mode"])
    resolved_track = track or "core_architecture"
    resolved_use = evidence_use or ("confirmatory" if mode == "colab_settle" else "discovery")
    resolved_cand = candidate_id or f"cand_{benchmark_result['primary_arm'].replace('+', '_plus_')}_pg018"
    resolved_ctrl = control_id or f"cand_{benchmark_result['control_arm'].replace('+', '_plus_')}_pg018"
    core_sha = _git_head_sha()

    probe_sha = _sha256_file(__file__)
    joint2_sha = _sha256_file(joint2_mod.__file__)
    joint2_game_sha = _sha256_file(joint2_game_mod.__file__)
    summary_sha = _sha256_bytes(_canonical_json(benchmark_result["results_by_regime"]))

    pg_info = benchmark_result["particlegan"]
    compat_payload = {
        "benchmark": benchmark_result["benchmark"],
        "config": benchmark_result["config"],
        "regimes": benchmark_result["regimes"],
        "arms_run": benchmark_result["arms_run"],
        "seeds": benchmark_result["seeds"],
        "device": benchmark_result["device"],
        "core_sha": core_sha,
        "probe_source": probe_sha,
        "joint2_source": joint2_sha,
        "joint2_game_source": joint2_game_sha,
        "particlegan": pg_info,
        "evidence_use": resolved_use,
    }
    compat_digest = _sha256_bytes(_canonical_json(compat_payload))
    compat_key = f"sha256:{compat_digest}"

    date_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
    attempt_id = f"att_{date_tag}_id_pres_{mode}_{compat_digest[:8]}"

    rendered_log = log_text if log_text is not None else json.dumps(
        {
            "benchmark": benchmark_result["benchmark"],
            "seeds": benchmark_result["seeds"],
            "regimes": benchmark_result["regimes"],
            "verdict": benchmark_result["verdict"],
            "interaction_verdict": benchmark_result["interaction_verdict"],
            "veto_gates": benchmark_result["veto_gates"],
            "primary_metric": benchmark_result["primary_metric"],
        },
        sort_keys=True,
        allow_nan=False,
    )
    log_sha = f"sha256:{_sha256_bytes(rendered_log.encode('utf-8'))}"

    compact_regimes: dict[str, dict[str, Any]] = {}
    for regime, arm_map in benchmark_result["results_by_regime"].items():
        compact_arms: dict[str, Any] = {}
        for arm_name, arm_data in arm_map.items():
            entry: dict[str, Any] = {
                "n_seeds": arm_data["n_seeds"],
                "all_finite": arm_data["all_finite"],
                "diverged_seeds": int(arm_data.get("diverged_seeds", 0)),
                "gates": arm_data["gates"],
                "means": arm_data["means"],
                "stds": arm_data["stds"],
            }
            if arm_data.get("diverged_details"):
                entry["diverged_details"] = arm_data["diverged_details"]
            if arm_data.get("milestones"):
                entry["milestones"] = arm_data["milestones"]
            compact_arms[arm_name] = entry
        compact_regimes[regime] = compact_arms

    diagnostics = {
        "benchmark": benchmark_result["benchmark"],
        "probe_id": benchmark_result["probe_id"],
        "config": benchmark_result["config"],
        "compartment_fractions": benchmark_result["compartment_fractions"],
        "seeds": benchmark_result["seeds"],
        "regimes": benchmark_result["regimes"],
        "antisymmetry": benchmark_result["antisymmetry"],
        "interactions": benchmark_result["interactions"],
        "results_by_regime": compact_regimes,
    }

    is_cuda = str(benchmark_result["device"]).startswith("cuda")
    wall_s = float(benchmark_result["wall_seconds"])
    raw_pm = benchmark_result.get("primary_metric")
    resolved_pm = (
        dict(raw_pm)
        if isinstance(raw_pm, Mapping) and _finite_float_or_none(raw_pm.get("value")) is not None
        else None
    )
    outcome: dict[str, Any] = {
        "exec_status": "completed",
        "verdict": str(benchmark_result["verdict"]),
        "veto_gates": dict(benchmark_result["veto_gates"]),
        "primary_metric": resolved_pm,
        "unmeasured_cases": 0,
        "diagnostics": diagnostics,
    }
    if benchmark_result.get("interaction_verdict") is not None:
        outcome["interaction_verdict"] = str(benchmark_result["interaction_verdict"])

    receipt = {
        "schema": PSF_RECEIPT_SCHEMA,
        "attempt_id": attempt_id,
        "track": resolved_track,
        "stage": "probe",
        "evidence_use": resolved_use,
        "study_id": study_id,
        "candidate_id": resolved_cand,
        "control_id": resolved_ctrl,
        "probe_id": PROBE_ID,
        "theory_ids": ["th_invariant_region_preservation"],
        "capability_ids": list(CAPABILITY_IDS),
        "compat_key": compat_key,
        "provenance": {
            "core_sha": core_sha,
            "judge_id": "local:identity_preservation_fp64",
            "particlegan": {
                "version": str(pg_info["version"]),
                "preset": str(pg_info["preset"]),
                "sources_sha256": str(pg_info["sources_sha256"]),
            },
            "product": {
                "repo": "HyperGAN/particle-sliders",
                "commit": core_sha,
                "model_rev": BENCHMARK_VERSION,
            },
            "runtime": {
                "python": f"{sys.version_info.major}.{sys.version_info.minor}",
                "torch": str(torch.__version__),
                "device": str(benchmark_result["device"]),
                "gpu_model": str(benchmark_result["gpu_model"]),
                "deterministic_scope": not is_cuda,
            },
        },
        "artifacts": {
            "probe_source": f"sha256:{probe_sha}",
            "joint2_source": f"sha256:{joint2_sha}",
            "joint2_game_source": f"sha256:{joint2_game_sha}",
            "benchmark_summary": f"sha256:{summary_sha}",
        },
        "outcome": outcome,
        "cost": {
            "wall_seconds": wall_s,
            "gpu_seconds": wall_s if is_cuda else 0.0,
            "nvml_dynamic_joules": 0.0,
            "usd_spent": 0.0,
            "judge_calls": 0,
            "judge_cache_hits": 0,
        },
        "command_argv": [str(a) for a in command_argv],
        "log_sha256": log_sha,
    }
    validate_psf_receipt(receipt)
    return receipt


def validate_psf_receipt(receipt: Mapping[str, Any]) -> None:
    """Validate ``psf-receipt-v1`` via ``particle_sliders_forge.schemas.validate_document``."""
    try:
        from particle_sliders_forge.schemas import validate_document
    except ImportError:
        validate_document = None

    if validate_document is not None:
        errors = validate_document(dict(receipt), expected_schema=PSF_RECEIPT_SCHEMA)
        if errors:
            raise ValueError("; ".join(errors))
        _canonical_json(dict(receipt))
        return

    # Self-contained fallback validator if particle_sliders_forge is not on PYTHONPATH
    if not isinstance(receipt, Mapping):
        raise ValueError("receipt must be a JSON object")
    missing = sorted(PSF_RECEIPT_REQUIRED_KEYS - set(receipt.keys()))
    if missing:
        raise ValueError(f"psf-receipt-v1 missing required keys: {missing}")
    if receipt["schema"] != PSF_RECEIPT_SCHEMA:
        raise ValueError(f"unexpected schema: {receipt['schema']!r}")
    if not _is_hex64(receipt["compat_key"]):
        raise ValueError(f"invalid compat_key: {receipt['compat_key']!r}")
    if not _is_hex64(receipt["log_sha256"]):
        raise ValueError(f"invalid log_sha256: {receipt['log_sha256']!r}")
    _canonical_json(dict(receipt))


# ---------------------------------------------------------------------------
# CLI entry point: python -m research.probes.core.identity_preservation
# ---------------------------------------------------------------------------

def _parse_seeds(spec: str) -> tuple[int, ...]:
    if spec.isdigit():
        count = int(spec)
        if count < 1:
            raise ValueError("--seeds count must be >= 1")
        if count <= len(DEFAULT_SEEDS):
            return DEFAULT_SEEDS[:count]
        base = DEFAULT_SEEDS[0]
        return tuple(base + i for i in range(count))
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("empty --seeds specification")
    return tuple(int(p) for p in parts)


def _parse_milestones(spec: str | None) -> tuple[int, ...]:
    if spec is None:
        return ()
    cleaned = spec.strip()
    if not cleaned or cleaned.lower() == "none":
        return ()
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if not parts:
        return ()
    return _normalize_milestones([int(p) for p in parts])


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m research.probes.core.identity_preservation",
        description=(
            "Run the 4-compartment / 2-regime identity, sparse sign/text, and background "
            "preservation benchmark on ParticleGAN and emit a psf-receipt-v1 JSON."
        ),
    )
    parser.add_argument("--mode", choices=("fast", "settle", "colab_settle"), default="fast")
    parser.add_argument(
        "--seeds",
        default="5",
        help="Number of default seeds (e.g. '5') or comma-separated seed integers.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional override for training update steps (default: mode preset).",
    )
    parser.add_argument(
        "--milestones",
        default=None,
        help="Optional comma-separated evaluation step milestones (e.g. '60,120,256,512,1024,2048').",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help=f"Optional ParticleGAN preset override (default: {PRESET!r}; non-default uses upstream_settlement boundary).",
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=1,
        help="Optional number of spawn worker processes sharing the device for independent (regime, arm, seed) runs.",
    )
    parser.add_argument(
        "--arms",
        default=None,
        help="Optional comma-separated subset of arms (default: all 7 arms).",
    )
    parser.add_argument(
        "--regimes",
        default=None,
        help="Optional comma-separated subset of regimes (default: clean_teacher,drifting_teacher).",
    )
    parser.add_argument("--track", choices=("core_architecture", "slider_seat", "upstream_settlement"), default=None)
    parser.add_argument("--evidence-use", choices=("discovery", "confirmatory", "upstream_settlement"), default=None)
    parser.add_argument("--witness", action="store_true", help="Also run anti-bypass isolation witness.")
    parser.add_argument("--out", type=Path, default=None, help="Path to write psf-receipt-v1 JSON.")
    args = parser.parse_args(raw_argv)

    seeds = _parse_seeds(args.seeds)
    arms = (
        tuple(a.strip() for a in args.arms.split(",") if a.strip())
        if args.arms is not None
        else ALL_ARMS
    )
    regimes = (
        tuple(r.strip() for r in args.regimes.split(",") if r.strip())
        if args.regimes is not None
        else REGIMES
    )

    cfg = BenchmarkConfig.for_mode(args.mode)
    if args.steps is not None:
        if args.steps < 1:
            parser.error("--steps must be >= 1")
        cfg = replace(cfg, steps=int(args.steps))
    milestones = _parse_milestones(args.milestones)
    if milestones:
        cfg = replace(cfg, milestones=milestones)
    if args.preset is not None:
        preset_str = args.preset.strip()
        if not preset_str:
            parser.error("--preset must be a non-empty string")
        cfg = replace(cfg, preset=preset_str)

    result = run_benchmark(
        mode=args.mode,
        seeds=seeds,
        arms=arms,
        regimes=regimes,
        device=args.device,
        config=cfg,
        parallel_workers=args.parallel_workers,
    )

    full_argv = ["python", "-m", "research.probes.core.identity_preservation", *raw_argv]
    receipt = build_psf_receipt(
        result,
        command_argv=full_argv,
        track=args.track,
        evidence_use=args.evidence_use,
    )
    if args.witness:
        receipt["outcome"]["diagnostics"]["isolation_witness"] = run_isolation_witness(
            seed=seeds[0],
            config=cfg,
            precomputed_benchmark=result,
            device=args.device,
        )
        validate_psf_receipt(receipt)

    encoded = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
    else:
        sys.stdout.write(encoded)
    return 0 if receipt["outcome"]["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
