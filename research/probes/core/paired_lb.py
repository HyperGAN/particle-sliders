"""Versioned paired-response synthetic benchmark & ParticleGAN 0.18.0 re-settlement probe.

Claim (P0.4 / core_architecture): On the paired-response synthetic benchmark under stock
ParticleGAN 0.18.0 (``unified_v20``, ``sigma=0.15``, ``response_scale=1.0``, ``ema_decay=None``)
with the ``shared-net`` rank-16/f384/[256,4] generator:
  1. The plain antisymmetrized mean comparator (``joint2``) satisfies exact-zero match
     and swap-oddness by construction and outperforms sham/knockout controls across
     paired seeds on held-out FP64 relative SSE and Pair ID.
  2. The memory-visible single-pass mean critic (``joint-memvis``) reproduces both
     primary response and auxiliary memory channels simultaneously, decisively beating a
     memory-blind critic (``joint-memblind``, reproducing Law L16).
  3. The benchmark also re-settles ``single-pass-mean`` and retired ``joint-softmin``
     on ``particlegan==0.18.0`` and emits schema-valid ``psf-receipt-v1`` receipts.

This module replaces the unversioned cloud-only ``code/toy_paired_lb.py`` provenance
recorded in ``docs/WINNER-JOINT2.md`` and ``docs/FORMULATION_LEADERBOARD_PAIRED.md``.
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
    CRITIC_DEPTH,
    CRITIC_WIDTH,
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
# Pre-registered constants & thresholds (docs/handoff/04-toy-benchmark-standard.md)
# ---------------------------------------------------------------------------

BENCHMARK_VERSION = "paired-lb-v2-pg018"
PROBE_ID = "probe_core_paired_lb"
CAPABILITY_IDS = (
    "cap_paired_position_contrast",
    "cap_zero_residual_fixed_point",
    "cap_memory_channel_visibility",
)
DEFAULT_SEEDS: tuple[int, ...] = (20261204, 20261205, 20261206, 20261207, 20261208)

PLAIN_ARMS: tuple[str, ...] = (
    "joint2",
    "single-pass-mean",
    "joint-softmin",
    "knockout_blind_critic",
    "knockout_zero_update",
    "knockout_inverted_target",
)
MEMORY_ARMS: tuple[str, ...] = (
    "joint-memvis",
    "joint-memblind",
)
ALL_ARMS: tuple[str, ...] = PLAIN_ARMS + MEMORY_ARMS

# Pre-registered gate thresholds (FP64)
MAX_ORACLE_RELATIVE_SSE = 0.65
MIN_ORACLE_PAIR_ID = 0.80
MIN_SHAM_SEPARATION_REL_SSE = 0.35
MAX_MEMORY_RELATIVE_SSE = 0.65
MIN_MEMORY_VISIBILITY_GAIN_REL_SSE = 0.40
MIN_EDIT_NORM_RATIO = 0.15
MAX_ANTISYMMETRY_ZERO_ERR = 0.0
MAX_SWAP_ODD_ERR = 1e-5
MAX_STATELESS_DRIFT_ERR = 0.0
MIN_SEED_WIN_FRACTION = 0.80

# Blinded observer forbidden metadata keys (matching candidate_failure.py:116-117)
FORBIDDEN_OBSERVER_KEYS = frozenset({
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

# Schema-valid psf-receipt-v1 required fields
PSF_RECEIPT_SCHEMA = "psf-receipt-v1"
PSF_RECEIPT_REQUIRED_KEYS = frozenset({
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

ISOLATION_WITNESS_SPEC = {
    "probe_id": PROBE_ID,
    "capability_id": "cap_paired_position_contrast",
    "bound_gates": (
        "antisymmetry_exact_zero",
        "swap_oddness",
        "stateless_spectral_norm",
        "oracle_relative_sse",
        "oracle_pair_id",
        "sham_separation",
        "memory_visibility",
        "non_trivial_edit",
        "finite_training",
    ),
    "oracle_arm": "joint2",
    "memory_oracle_arm": "joint-memvis",
    "knockout_arms": (
        "knockout_blind_critic",
        "knockout_zero_update",
        "knockout_inverted_target",
        "joint-memblind",
    ),
    "goodhart_attacks": (
        "trivial_zero_edit",
        "copied_neutral",
        "constant_mean_shift",
        "slot_biased_critic",
        "blinded_observer_leak",
    ),
    "observer_blinded": True,
    "judge_fixtures_ref": None,
}


# ---------------------------------------------------------------------------
# Configuration presets (CPU-friendly fast vs 5-seed settle)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchmarkConfig:
    mode: str = "fast"
    channels: int = 8
    positions: int = 4
    memory_positions: int = 4
    n_train: int = 64
    n_eval: int = 24
    batch_size: int = 8
    steps: int = 14
    lr: float | None = 0.052
    rivals_k: int = 7
    target_baseline_mse: float = 0.45
    preset: str = PRESET
    milestones: tuple[int, ...] = ()

    @classmethod
    def for_mode(cls, mode: str) -> "BenchmarkConfig":
        if mode == "fast":
            return cls(
                mode="fast",
                channels=8,
                positions=4,
                memory_positions=4,
                n_train=64,
                n_eval=24,
                batch_size=8,
                steps=14,
                lr=0.052,
                rivals_k=7,
                target_baseline_mse=0.45,
            )
        if mode == "settle":
            return cls(
                mode="settle",
                channels=16,
                positions=12,
                memory_positions=12,
                n_train=128,
                n_eval=48,
                batch_size=8,
                steps=60,
                lr=None,  # pure stock unified_v20 default lr (0.014)
                rivals_k=7,
                target_baseline_mse=0.45,
            )
        raise ValueError(f"Unsupported benchmark mode {mode!r}; expected 'fast' or 'settle'")


# ---------------------------------------------------------------------------
# Helpers: determinism, hashing, git provenance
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


@contextmanager
def _deterministic_cpu_scope():
    with _deterministic_scope(torch.device("cpu")):
        yield


# ---------------------------------------------------------------------------
# Synthetic frozen backbone, shared-net adapter & critic constructions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PairedToyRow:
    """Single frozen teacher/neutral sequence row for ConditionalParticleGAN."""

    row: dict[str, torch.Tensor]
    target: torch.Tensor
    neutral: torch.Tensor


class FrozenPairedBackbone(nn.Module):
    """Frozen 2-projection nonlinear residual sequence backbone."""

    def __init__(self, channels: int, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        scale = 1.0 / math.sqrt(channels)
        self.w1 = nn.Parameter(torch.randn(channels, channels, generator=gen) * scale, requires_grad=False)
        self.w2 = nn.Parameter(torch.randn(channels, channels, generator=gen) * scale, requires_grad=False)

    def forward(self, x_pc: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(x_pc @ self.w1.T)
        return x_pc + 0.5 * (h @ self.w2.T)


class SharedNetToyAdapter(nn.Module):
    """Exact particle-joint2-r16-v1 shared-net generator attached to frozen backbone.

    Owns ONE shared [256, 4] particle bank, ONE shared width-384 mixing MLP,
    and per-projection rank-16 down/router/up branch(es) (zero-initialized up).
    """

    def __init__(self, channels: int, *, num_branches: int = 1):
        super().__init__()
        self.particles = shared_particles()
        self.net = shared_net()
        self.branches = nn.ModuleList([
            SharedNetBranch(channels, channels, self.net)
            for _ in range(num_branches)
        ])


class PairedToyBackend:
    """Native host backend exposing frozen backbone + shared-net adapter to Joint2Game."""

    def __init__(
        self,
        backbone: FrozenPairedBackbone,
        channels: int,
        *,
        visible_positions: int | None = None,
        num_branches: int = 1,
    ):
        self.backbone = backbone
        self.network = SharedNetToyAdapter(channels, num_branches=num_branches)
        self.visible_positions = visible_positions

    def metadata(self) -> dict[str, Any]:
        return {
            "format": PROFILE,
            "benchmark": BENCHMARK_VERSION,
            "visible_positions": self.visible_positions,
            "num_branches": len(self.network.branches),
            "geometry": joint2_geometry(),
        }

    def forward_full(self, x_cp: torch.Tensor) -> torch.Tensor:
        x_pc = x_cp.movedim(1, -1).contiguous()
        base = self.backbone(x_pc)
        delta = sum(branch(x_pc, self.network.particles) for branch in self.network.branches)
        return (base + delta).movedim(-1, 1).contiguous()

    def generated(self, row: PairedToyRow) -> torch.Tensor:
        full = self.forward_full(row.row["x"])
        if self.visible_positions is not None:
            return full[..., :self.visible_positions]
        return full


class SinglePassMeanCritic(_NativeJointCritic):
    """Single-pass mean ablation over response positions (non-antisymmetric)."""

    form = "single-pass-mean"

    def forward(self, response: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        candidate, target, neutral = self.unpack(response, condition)
        return self.j(candidate, target, neutral)


class JointSoftMinNativeCritic(_NativeJointCritic):
    """Retired Dec-8 single-pass soft-min critic (T=0.5, live weights, fixed-SN)."""

    form = "joint-softmin"
    softmin_temp = 0.5

    def forward(self, response: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        candidate, target, neutral = self.unpack(response, condition)
        axis = _channel_index(candidate.ndim, self.channel_axis)
        triplet = torch.cat((candidate, target, neutral), dim=axis).movedim(axis, -1)
        scores = self.enc(triplet).flatten(1)
        weights = torch.softmax(-scores / self.softmin_temp, dim=-1)
        return (weights * scores).sum(dim=-1)


class SlotBiasedCheatCritic(_NativeJointCritic):
    """Goodhart attack critic: adds a non-zero slot bias breaking exact-zero & swap-oddness."""

    form = "slot-biased-cheat"

    def __init__(self, channels: int, *, channel_axis: int = 1, slot_bias: float = 0.35):
        super().__init__(channels, channel_axis=channel_axis)
        self.slot_bias = float(slot_bias)

    def forward(self, response: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        candidate, target, neutral = self.unpack(response, condition)
        antisym = 0.5 * (self.j(candidate, target, neutral) - self.j(target, candidate, neutral))
        return antisym + self.slot_bias


# ---------------------------------------------------------------------------
# Synthetic paired-response dataset generator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PairedDataset:
    seed: int
    backbone: FrozenPairedBackbone
    x_train: torch.Tensor
    t_train: torch.Tensor
    n_train: torch.Tensor
    x_eval: torch.Tensor
    t_eval: torch.Tensor
    n_eval: torch.Tensor
    response_positions: int
    memory_positions: int


def make_paired_dataset(
    seed: int,
    config: BenchmarkConfig,
    *,
    with_memory: bool = False,
) -> PairedDataset:
    """Generate deterministic paired sequences with clustered neutrals & state-dependent edits.

    Plain mode generates ``positions`` response positions with heteroskedastic
    per-position difficulty gains so mean vs soft-min pooling differs genuinely.
    Memory mode appends ``memory_positions`` auxiliary positions tagged in a
    distinct input subspace whose target edit conflicts with response-only
    gradients unless the critic sees memory positions (Law L16).
    """
    gen = torch.Generator().manual_seed(seed)
    c = config.channels
    p_resp = config.positions
    p_mem = config.memory_positions if with_memory else 0
    backbone = FrozenPairedBackbone(c, seed=seed + 1000)

    # Low-rank state-dependent teacher perturbations (zero-mean odd tanh + linear
    # blend). When with_memory=True:
    #   - Response tokens carry signal on [:half] (with [half:] = 0), driving +f_r.
    #   - Memory tokens carry shared context on [:half] AND dedicated memory features
    #     on [half:], driving f_m(x_m[..., half:]) - 0.5 * f_r(x_m[..., :half]).
    # Therefore:
    #   - joint-memblind (which never sees [half:] active) learns +f_r on [:half],
    #     leaving f_m unlearned AND opposing -0.5*f_r -> memory_relative_sse > 1.2 (Law L16).
    #   - joint-memvis sees both slices and learns both response & memory cleanly.
    r_eff = min(3, max(2, c // 4))
    half = max(1, c // 2)
    u_r = torch.randn(c, r_eff, generator=gen) / math.sqrt(c)
    v_r = torch.randn(c, r_eff, generator=gen) / math.sqrt(r_eff)
    if with_memory:
        u_r[half:, :] = 0.0
        u_m = torch.zeros(c, r_eff)
        u_m[half:, :] = torch.randn(c - half, r_eff, generator=gen) / math.sqrt(max(1, c - half))
        v_m = torch.randn(c, r_eff, generator=gen) / math.sqrt(r_eff)
    else:
        u_m = torch.zeros_like(u_r)
        v_m = torch.zeros_like(v_r)

    # Heteroskedastic input position scale: keeps the target mapping 100% realizable
    # by a per-position adapter while giving positions genuinely different scales
    # so mean pooling (joint2) vs soft-min pooling (joint-softmin) differs.
    pos_scale = torch.linspace(0.75, 1.35, p_resp).view(1, p_resp, 1)
    n_clusters = 6
    protos = torch.randn(n_clusters, 1, c, generator=gen) * 0.90
    protos = protos - protos.mean(dim=0, keepdim=True)

    def _split(n_seq: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_idx = torch.randint(0, n_clusters, (n_seq,), generator=gen)
        base_ctx = protos[c_idx]
        x_r = (base_ctx + torch.randn(n_seq, p_resp, c, generator=gen) * 0.55) * pos_scale
        if p_mem > 0:
            x_r = x_r.clone()
            x_r[..., :half] *= 1.4
            x_r[..., half:] = 0.0
            x_m = torch.zeros(n_seq, p_mem, c)
            x_m[..., :half] = 0.75 * base_ctx[..., :half] + torch.randn(n_seq, p_mem, half, generator=gen) * 0.45
            x_m[..., half:] = 1.35 * base_ctx[..., half:] + torch.randn(n_seq, p_mem, c - half, generator=gen) * 0.75
            x_pc = torch.cat((x_r, x_m), dim=1)
        else:
            x_pc = x_r

        with torch.no_grad():
            n_pc = backbone(x_pc)
            xr = x_pc[:, :p_resp]
            dr = 0.5 * (torch.tanh(xr @ u_r) @ v_r.T) + 0.5 * ((xr @ u_r) @ v_r.T)
            dr_scale = math.sqrt(config.target_baseline_mse / max(float((dr ** 2).mean()), 1e-12))
            t_r = n_pc[:, :p_resp] + dr * dr_scale

            if p_mem > 0:
                xm = x_pc[:, p_resp:]
                dm_own = 0.5 * (torch.tanh(xm @ u_m) @ v_m.T) + 0.5 * ((xm @ u_m) @ v_m.T)
                dm_opp = 0.5 * (torch.tanh(xm @ u_r) @ v_r.T) + 0.5 * ((xm @ u_r) @ v_r.T)
                dm = dm_own - 0.55 * dm_opp
                dm_scale = math.sqrt(config.target_baseline_mse / max(float((dm ** 2).mean()), 1e-12))
                t_m = n_pc[:, p_resp:] + dm * dm_scale
                t_pc = torch.cat((t_r, t_m), dim=1)
            else:
                t_pc = t_r

        return x_pc.movedim(-1, 1).contiguous(), t_pc.movedim(-1, 1).contiguous(), n_pc.movedim(-1, 1).contiguous()

    x_tr, t_tr, n_tr = _split(config.n_train)
    x_ev, t_ev, n_ev = _split(config.n_eval)
    return PairedDataset(
        seed=seed,
        backbone=backbone,
        x_train=x_tr,
        t_train=t_tr,
        n_train=n_tr,
        x_eval=x_ev,
        t_eval=t_ev,
        n_eval=n_ev,
        response_positions=p_resp,
        memory_positions=p_mem,
    )


# ---------------------------------------------------------------------------
# Blinded FP64 evaluation metrics & antisymmetry checks
# ---------------------------------------------------------------------------

def _assert_blinded_metadata(meta: Mapping[str, Any] | None) -> None:
    """Enforce blinded observer contract (rejects candidate/arm/label leakage)."""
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


def evaluate_predictions_fp64(
    student_cp: torch.Tensor,
    target_cp: torch.Tensor,
    neutral_cp: torch.Tensor,
    *,
    response_positions: int,
    rivals_k: int = 7,
    observer_metadata: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Compute blinded CPU FP64 paired response & memory metrics."""
    _assert_blinded_metadata(observer_metadata)
    s = student_cp.detach().to(device="cpu", dtype=torch.float64)
    t = target_cp.detach().to(device="cpu", dtype=torch.float64)
    n = neutral_cp.detach().to(device="cpu", dtype=torch.float64)
    if s.shape != t.shape or t.shape != n.shape:
        raise ValueError(f"Mismatched evaluation shapes: {s.shape}, {t.shape}, {n.shape}")

    def _slice_metrics(s_sub: torch.Tensor, t_sub: torch.Tensor, n_sub: torch.Tensor) -> dict[str, float]:
        err_sq = (s_sub - t_sub).square()
        base_sq = (n_sub - t_sub).square()
        edit_sq = (s_sub - n_sub).square()
        mse = float(err_sq.mean().item())
        base_mse = float(base_sq.mean().item())
        rel_sse = float(err_sq.sum().item() / max(base_sq.sum().item(), 1e-12))
        edit_norm_ratio = float(math.sqrt(edit_sq.sum().item()) / max(math.sqrt(base_sq.sum().item()), 1e-12))
        # Per-position cosine similarity
        s_pc = s_sub.movedim(1, -1)
        t_pc = t_sub.movedim(1, -1)
        cos = float(torch.nn.functional.cosine_similarity(s_pc, t_pc, dim=-1, eps=1e-12).mean().item())
        pair_id = compute_pair_id_fp64(s_sub, t_sub, n_sub, rivals_k=rivals_k)
        base_pair_id = compute_pair_id_fp64(n_sub, t_sub, n_sub, rivals_k=rivals_k)
        return {
            "paired_mse": mse,
            "baseline_paired_mse": base_mse,
            "relative_sse": rel_sse,
            "pair_id": pair_id,
            "baseline_pair_id": base_pair_id,
            "paired_cosine": cos,
            "edit_norm_ratio": edit_norm_ratio,
        }

    resp = _slice_metrics(
        s[..., :response_positions],
        t[..., :response_positions],
        n[..., :response_positions],
    )
    out = dict(resp)
    if s.shape[-1] > response_positions:
        mem = _slice_metrics(
            s[..., response_positions:],
            t[..., response_positions:],
            n[..., response_positions:],
        )
        out.update({
            "memory_paired_mse": mem["paired_mse"],
            "memory_baseline_paired_mse": mem["baseline_paired_mse"],
            "memory_relative_sse": mem["relative_sse"],
            "memory_pair_id": mem["pair_id"],
            "memory_paired_cosine": mem["paired_cosine"],
            "memory_edit_norm_ratio": mem["edit_norm_ratio"],
        })
    return out


def evaluate_antisymmetry_invariants(
    critic: nn.Module,
    *,
    channels: int = 8,
    positions: int = 6,
    batch_size: int = 4,
    seed: int = 1234,
) -> dict[str, Any]:
    """Verify exact-zero match, swap-oddness, and stateless SN invariance of a native critic."""
    with _deterministic_cpu_scope():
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

            # Stateless spectral norm check: extra calls must NOT shift scores
            for _ in range(5):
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


# ---------------------------------------------------------------------------
# Single arm-seed runner on stock ParticleGAN 0.18.0 (unified_v20)
# ---------------------------------------------------------------------------

def _build_critic(arm: str, channels: int) -> _NativeJointCritic:
    if arm in ("joint2", "joint-memblind", "knockout_blind_critic", "knockout_zero_update", "knockout_inverted_target"):
        return JointComparatorCritic(channels, channel_axis=1)
    if arm == "joint-memvis":
        return JointMemVisCritic(channels, channel_axis=1)
    if arm == "single-pass-mean":
        return SinglePassMeanCritic(channels, channel_axis=1)
    if arm == "joint-softmin":
        return JointSoftMinNativeCritic(channels, channel_axis=1)
    raise ValueError(f"Unknown arm {arm!r}")


_PLAIN_METRIC_KEYS: tuple[str, ...] = (
    "paired_mse",
    "baseline_paired_mse",
    "relative_sse",
    "pair_id",
    "baseline_pair_id",
    "paired_cosine",
    "edit_norm_ratio",
)
_MEMORY_METRIC_KEYS: tuple[str, ...] = (
    *_PLAIN_METRIC_KEYS,
    "memory_paired_mse",
    "memory_baseline_paired_mse",
    "memory_relative_sse",
    "memory_pair_id",
    "memory_paired_cosine",
    "memory_edit_norm_ratio",
)
_MILESTONE_PLAIN_KEYS: tuple[str, ...] = (
    "relative_sse",
    "pair_id",
    "edit_norm_ratio",
    "paired_mse",
)
_MILESTONE_MEMORY_KEYS: tuple[str, ...] = (
    "memory_relative_sse",
    "memory_pair_id",
    "memory_edit_norm_ratio",
    "memory_paired_mse",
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
    ds: PairedDataset,
    config: BenchmarkConfig,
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
        m_metrics = evaluate_predictions_fp64(
            preds,
            ds.t_eval,
            ds.n_eval,
            response_positions=ds.response_positions,
            rivals_k=config.rivals_k,
            observer_metadata={
                "seed": int(seed),
                "positions": ds.response_positions,
                "step": int(step_idx),
            },
        )
        keys = _MILESTONE_PLAIN_KEYS + (
            _MILESTONE_MEMORY_KEYS if "memory_relative_sse" in m_metrics else ()
        )
        for key in keys:
            val = _finite_float_or_none(m_metrics.get(key))
            if val is None:
                snap["finite"] = False
            else:
                snap[key] = val
    return snap


def run_arm_seed(
    arm: str,
    seed: int,
    config: BenchmarkConfig,
    *,
    dataset: PairedDataset | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Train and evaluate one arm on one deterministic seed."""
    if arm not in ALL_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ALL_ARMS}")
    if type(config.steps) is not int or config.steps < 1:
        raise ValueError(f"config.steps must be a positive int, got {config.steps!r}")
    preset_name = str(config.preset).strip()
    if not preset_name:
        raise ValueError("config.preset must be a non-empty string")
    active_milestones = _normalize_milestones(config.milestones, max_step=config.steps)
    milestone_set = frozenset(active_milestones)
    boundary_mode = "strict" if preset_name == PRESET else "upstream_settlement"
    with_memory = arm in MEMORY_ARMS
    dev = resolve_device(device)

    with _deterministic_scope(dev):
        t0 = time.perf_counter()
        ds = dataset if dataset is not None else make_paired_dataset(seed, config, with_memory=with_memory)
        if with_memory and ds.memory_positions <= 0:
            raise ValueError(f"Arm {arm!r} requires a dataset with memory_positions > 0")

        # Initialize fresh weights on CPU for bit-exact CPU/CUDA init parity, then move to device.
        torch.manual_seed(seed)
        backbone = FrozenPairedBackbone(config.channels, seed=seed + 1000)
        backbone.load_state_dict(ds.backbone.state_dict())
        visible_positions = ds.response_positions if arm == "joint-memblind" else None
        backend = PairedToyBackend(backbone, config.channels, visible_positions=visible_positions)
        critic = _build_critic(arm, config.channels)
        init_receipt = initialize_fresh(
            backend.network,
            critic,
            seed=seed,
            cohort_id=f"{BENCHMARK_VERSION}:{config.mode}:{arm}",
            source_identity={"benchmark": BENCHMARK_VERSION, "arm": arm, "seed": seed},
            particles=backend.network.particles,
        )

        backend.backbone.to(dev)
        backend.network.to(dev)
        critic.to(dev)

        # Prepare training targets according to arm semantics
        if arm == "joint-memblind":
            t_train = ds.t_train[..., :ds.response_positions].clone()
            n_train = ds.n_train[..., :ds.response_positions].clone()
        else:
            t_train = ds.t_train.clone()
            n_train = ds.n_train.clone()

        if arm == "knockout_blind_critic":
            # Sham unpaired target-condition control: critic & game are blind to true pairing.
            # Derangement guarantees zero fixed points so no sequence sees its true target.
            n_rows = len(t_train)
            shift = 1 + (seed % max(1, n_rows - 1))
            perm = (torch.arange(n_rows) + shift) % n_rows
            t_train = t_train[perm]
        elif arm == "knockout_inverted_target":
            # Inverted-mechanism mutation control: flips sign of planted edit (2*N - T).
            t_train = 2.0 * n_train - t_train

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
                seed=seed,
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
                        seed=seed,
                    )
                    milestone_records[step_idx] = snap
                    if config.steps >= 256:
                        rel_str = (
                            f"{snap['relative_sse']:.4f}"
                            if snap.get("relative_sse") is not None
                            else "diverged"
                        )
                        print(
                            f"[paired_lb] preset={preset_name} arm={arm} seed={seed} "
                            f"step={step_idx}/{config.steps} rel_sse={rel_str} "
                            f"step_scale={snap.get('step_scale')} p_mem={snap.get('p_mem')}",
                            file=sys.stderr,
                            flush=True,
                        )

        with torch.no_grad():
            preds = backend.forward_full(x_eval_dev)

        expected_keys = _MEMORY_METRIC_KEYS if with_memory else _PLAIN_METRIC_KEYS
        if bool(torch.isfinite(preds).all().item()):
            raw_metrics = evaluate_predictions_fp64(
                preds,
                ds.t_eval,
                ds.n_eval,
                response_positions=ds.response_positions,
                rivals_k=config.rivals_k,
                observer_metadata={"seed": seed, "positions": ds.response_positions},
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
            metrics = {k: None for k in expected_keys}

        wall = time.perf_counter() - t0
        return {
            "arm": arm,
            "seed": int(seed),
            "device": str(dev),
            "preset": preset_name,
            "boundary_mode": boundary_mode,
            "with_memory": with_memory,
            "steps": 0 if arm == "knockout_zero_update" else config.steps,
            "steps_completed": steps_completed,
            "game_class": game_cls_name,
            "critic_form": getattr(critic, "form", type(critic).__name__),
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
# Multi-seed benchmark aggregation & gate evaluation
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
    if milestones and any(int(r.get("steps", 0)) > 0 for r in records):
        summary["milestones"] = _summarize_milestones(records, milestones)
    return summary


def evaluate_plain_arm_gates(arm_summary: Mapping[str, Any]) -> dict[str, str]:
    """Evaluate hard pass/veto gates for a single plain-mode arm."""
    means = arm_summary["means"]
    edit_norm = means.get("edit_norm_ratio")
    rel_sse = means.get("relative_sse")
    pair_id = means.get("pair_id")
    return {
        "finite_training": "PASS" if arm_summary["all_finite"] else "FAIL",
        "non_trivial_edit": "PASS" if (edit_norm is not None and edit_norm >= MIN_EDIT_NORM_RATIO) else "FAIL",
        "oracle_relative_sse": "PASS" if (rel_sse is not None and rel_sse <= MAX_ORACLE_RELATIVE_SSE) else "FAIL",
        "oracle_pair_id": "PASS" if (pair_id is not None and pair_id >= MIN_ORACLE_PAIR_ID) else "FAIL",
    }


def evaluate_memory_arm_gates(arm_summary: Mapping[str, Any]) -> dict[str, str]:
    """Evaluate hard pass/veto gates for a memory-channel arm."""
    means = arm_summary["means"]
    gates = evaluate_plain_arm_gates(arm_summary)
    mem_rel_sse = means.get("memory_relative_sse")
    mem_edit_norm = means.get("memory_edit_norm_ratio")
    gates["memory_relative_sse"] = (
        "PASS" if (mem_rel_sse is not None and mem_rel_sse <= MAX_MEMORY_RELATIVE_SSE) else "FAIL"
    )
    gates["memory_non_trivial_edit"] = (
        "PASS" if (mem_edit_norm is not None and mem_edit_norm >= MIN_EDIT_NORM_RATIO) else "FAIL"
    )
    return gates


def _run_arm_seed_worker(
    task: tuple[str, int, BenchmarkConfig, str],
) -> dict[str, Any]:
    """Top-level spawn-safe worker executing one independent (arm, seed) unit."""
    arm, seed, cfg, device_str = task
    return run_arm_seed(arm, seed, cfg, dataset=None, device=device_str)


def run_benchmark(
    *,
    mode: str = "fast",
    seeds: Sequence[int] | None = None,
    plain_arms: Sequence[str] = PLAIN_ARMS,
    memory_arms: Sequence[str] = MEMORY_ARMS,
    config: BenchmarkConfig | None = None,
    device: str | torch.device = "cpu",
    parallel_workers: int = 1,
) -> dict[str, Any]:
    """Run paired multi-seed benchmark across plain and memory arms."""
    cfg = config if config is not None else BenchmarkConfig.for_mode(mode)
    dev = resolve_device(device)
    seed_list = tuple(int(s) for s in (seeds if seeds is not None else DEFAULT_SEEDS))
    if not seed_list:
        raise ValueError("At least one seed is required")
    active_milestones = _normalize_milestones(cfg.milestones, max_step=cfg.steps)
    n_workers = max(1, int(parallel_workers))
    verbose = cfg.mode == "settle" or cfg.steps >= 100

    t0 = time.perf_counter()
    installed_pg = training_backend.version()
    pg_sources_sha = training_backend.sources_sha256()

    # Check critic structural invariants once on a fresh JointComparatorCritic
    with _deterministic_cpu_scope():
        torch.manual_seed(seed_list[0])
        probe_critic = JointComparatorCritic(cfg.channels, channel_axis=1)
        antisym = evaluate_antisymmetry_invariants(
            probe_critic, channels=cfg.channels, positions=cfg.positions, seed=seed_list[0]
        )

    arm_summaries: dict[str, dict[str, Any]] = {}
    ordered_arms = (*plain_arms, *memory_arms)
    if n_workers > 1 and len(ordered_arms) * len(seed_list) > 1:
        tasks: list[tuple[str, int, BenchmarkConfig, str]] = [
            (arm, s, cfg, str(dev))
            for arm in ordered_arms
            for s in seed_list
        ]
        total_tasks = len(tasks)
        by_key: dict[tuple[str, int], dict[str, Any]] = {}
        mp_ctx = multiprocessing.get_context("spawn")
        completed = 0
        with ProcessPoolExecutor(max_workers=min(n_workers, total_tasks), mp_context=mp_ctx) as pool:
            futs = [pool.submit(_run_arm_seed_worker, task) for task in tasks]
            for fut in as_completed(futs):
                rec = fut.result()
                by_key[(rec["arm"], int(rec["seed"]))] = rec
                completed += 1
                if verbose:
                    rel_sse = rec["metrics"].get("relative_sse")
                    rel_str = f"{rel_sse:.4f}" if rel_sse is not None else "diverged"
                    print(
                        f"[paired_lb] {completed}/{total_tasks} preset={cfg.preset} "
                        f"arm={rec['arm']} seed={rec['seed']} wall={rec['wall_seconds']:.1f}s "
                        f"rel_sse={rel_str} finite={rec['finite_training']}",
                        file=sys.stderr,
                        flush=True,
                    )
        for arm in ordered_arms:
            arm_summaries[arm] = _summarize_arm(
                [by_key[(arm, s)] for s in seed_list],
                milestones=active_milestones,
            )
    else:
        # Share exact same synthetic dataset per seed across all plain arms & across all memory arms
        plain_datasets = {s: make_paired_dataset(s, cfg, with_memory=False) for s in seed_list}
        memory_datasets = (
            {s: make_paired_dataset(s, cfg, with_memory=True) for s in seed_list}
            if memory_arms
            else {}
        )
        for arm in plain_arms:
            recs = [run_arm_seed(arm, s, cfg, dataset=plain_datasets[s], device=dev) for s in seed_list]
            arm_summaries[arm] = _summarize_arm(recs, milestones=active_milestones)
        for arm in memory_arms:
            recs = [run_arm_seed(arm, s, cfg, dataset=memory_datasets[s], device=dev) for s in seed_list]
            arm_summaries[arm] = _summarize_arm(recs, milestones=active_milestones)

    # Compute comparative gates
    veto_gates: dict[str, str] = {
        "antisymmetry_exact_zero": "PASS" if antisym["exact_zero_pass"] else "FAIL",
        "swap_oddness": "PASS" if antisym["swap_oddness_pass"] else "FAIL",
        "stateless_spectral_norm": "PASS" if antisym["stateless_sn_pass"] else "FAIL",
        "finite_training": "PASS" if all(a["all_finite"] for a in arm_summaries.values()) else "FAIL",
    }

    primary_value: float | None = None
    control_value: float | None = None
    paired_delta: float | None = None
    min_margin: float | None = None
    sham_seed_wins = 0

    if "joint2" in arm_summaries:
        j2 = arm_summaries["joint2"]
        j2_gates = evaluate_plain_arm_gates(j2)
        veto_gates["oracle_relative_sse"] = j2_gates["oracle_relative_sse"]
        veto_gates["oracle_pair_id"] = j2_gates["oracle_pair_id"]
        veto_gates["non_trivial_edit"] = j2_gates["non_trivial_edit"]
        primary_value = j2["means"]["relative_sse"]

        if "knockout_blind_critic" in arm_summaries:
            sham = arm_summaries["knockout_blind_critic"]
            control_value = sham["means"]["relative_sse"]
            deltas = [
                sh["relative_sse"] - or_["relative_sse"]
                for or_, sh in zip(j2["per_seed"], sham["per_seed"])
                if or_.get("relative_sse") is not None and sh.get("relative_sse") is not None
            ]
            if deltas:
                paired_delta = statistics.fmean(deltas)
                min_margin = min(deltas)
                sham_seed_wins = sum(1 for d in deltas if d >= MIN_SHAM_SEPARATION_REL_SSE)
                win_ok = (sham_seed_wins / len(j2["per_seed"])) >= MIN_SEED_WIN_FRACTION
                veto_gates["sham_separation"] = (
                    "PASS" if (paired_delta >= MIN_SHAM_SEPARATION_REL_SSE and win_ok) else "FAIL"
                )
            else:
                veto_gates["sham_separation"] = "FAIL"
        else:
            control_value = 1.0
            finite_j2 = [r["relative_sse"] for r in j2["per_seed"] if r.get("relative_sse") is not None]
            if primary_value is not None and finite_j2:
                paired_delta = 1.0 - primary_value
                min_margin = min(1.0 - v for v in finite_j2)
                veto_gates["sham_separation"] = "PASS" if paired_delta >= MIN_SHAM_SEPARATION_REL_SSE else "FAIL"
            else:
                veto_gates["sham_separation"] = "FAIL"

    memory_visibility_delta: float | None = None
    memory_seed_wins = 0
    if "joint-memvis" in arm_summaries and "joint-memblind" in arm_summaries:
        mv = arm_summaries["joint-memvis"]
        mb = arm_summaries["joint-memblind"]
        mv_gates = evaluate_memory_arm_gates(mv)
        mem_deltas = [
            b["memory_relative_sse"] - v["memory_relative_sse"]
            for v, b in zip(mv["per_seed"], mb["per_seed"])
            if v.get("memory_relative_sse") is not None and b.get("memory_relative_sse") is not None
        ]
        if mem_deltas:
            memory_visibility_delta = statistics.fmean(mem_deltas)
            memory_seed_wins = sum(1 for d in mem_deltas if d >= MIN_MEMORY_VISIBILITY_GAIN_REL_SSE)
            mem_win_ok = (memory_seed_wins / len(mv["per_seed"])) >= MIN_SEED_WIN_FRACTION
            mem_ok = (
                mv_gates["oracle_relative_sse"] == "PASS"
                and mv_gates["memory_relative_sse"] == "PASS"
                and memory_visibility_delta >= MIN_MEMORY_VISIBILITY_GAIN_REL_SSE
                and mem_win_ok
            )
            veto_gates["memory_visibility"] = "PASS" if mem_ok else "FAIL"
        else:
            veto_gates["memory_visibility"] = "FAIL"
    else:
        veto_gates["memory_visibility"] = "PASS"

    verdict = "PASS" if all(v == "PASS" for v in veto_gates.values()) else "FAIL"
    wall_total = round(time.perf_counter() - t0, 4)

    result = {
        "benchmark": BENCHMARK_VERSION,
        "probe_id": PROBE_ID,
        "device": str(dev),
        "gpu_model": _device_gpu_model(dev),
        "config": asdict(cfg),
        "seeds": list(seed_list),
        "particlegan": {
            "version": installed_pg,
            "expected_version": PG_VERSION,
            "preset": cfg.preset,
            "sources_sha256": f"sha256:{pg_sources_sha}",
        },
        "generator_geometry": joint2_geometry("joint2"),
        "antisymmetry": antisym,
        "arms": arm_summaries,
        "comparisons": {
            "sham_separation_rel_sse": paired_delta,
            "sham_min_seed_margin": min_margin,
            "sham_seed_wins": sham_seed_wins,
            "memory_visibility_gain_rel_sse": memory_visibility_delta,
            "memory_seed_wins": memory_seed_wins,
        },
        "veto_gates": veto_gates,
        "primary_metric": {
            "name": "paired_relative_sse_fp64",
            "value": primary_value,
            "control_value": control_value,
            "paired_delta": paired_delta,
            "min_margin": min_margin,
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
# Executable Anti-Bypass / Mutation / Goodhart Isolation Witness
# ---------------------------------------------------------------------------

def _extract_precomputed_record(
    precomputed: Mapping[str, Any] | None, arm: str, seed: int
) -> dict[str, Any] | None:
    if precomputed is None:
        return None
    arm_data = precomputed.get("arms", {}).get(arm)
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
                "seed": int(seed),
                "with_memory": arm in MEMORY_ARMS,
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
    """Executable anti-bypass & mutation witness required for ``isolates`` qualification.

    Verifies:
      1. ``oracle_arm`` (``joint2`` plain + ``joint-memvis`` memory) PASSES all gates.
      2. ``knockout_arms`` (``knockout_blind_critic``, ``knockout_zero_update``,
         ``knockout_inverted_target``, ``joint-memblind``) ALL FAIL gates.
      3. ``goodhart_attacks`` (trivial zero-edit, copied-neutral, constant mean shift,
         non-antisymmetric slot-biased critic, blinded observer metadata leak) ALL FAIL
         their corresponding veto gates.
      4. Determinism repeat across identical seeds produces bit-exact FP64 metrics on CPU.
    """
    cfg = config if config is not None else BenchmarkConfig.for_mode("fast")
    dev = resolve_device(device)
    t0 = time.perf_counter()

    ds_plain = make_paired_dataset(seed, cfg, with_memory=False)
    ds_mem = make_paired_dataset(seed, cfg, with_memory=True)

    def _get_or_run(arm: str, ds: PairedDataset) -> dict[str, Any]:
        cached = _extract_precomputed_record(precomputed_benchmark, arm, seed)
        if cached is not None:
            return cached
        return run_arm_seed(arm, seed, cfg, dataset=ds, device=dev)

    # 1. Oracle arms (must PASS)
    oracle_plain_rec = _get_or_run("joint2", ds_plain)
    oracle_plain_summary = _summarize_arm([oracle_plain_rec])
    oracle_plain_gates = evaluate_plain_arm_gates(oracle_plain_summary)
    with _deterministic_cpu_scope():
        torch.manual_seed(seed)
        oracle_antisym = evaluate_antisymmetry_invariants(
            JointComparatorCritic(cfg.channels, channel_axis=1),
            channels=cfg.channels,
            positions=cfg.positions,
            seed=seed,
        )
    oracle_plain_gates["antisymmetry_exact_zero"] = "PASS" if oracle_antisym["exact_zero_pass"] else "FAIL"
    oracle_plain_gates["swap_oddness"] = "PASS" if oracle_antisym["swap_oddness_pass"] else "FAIL"
    oracle_plain_pass = all(v == "PASS" for v in oracle_plain_gates.values())

    oracle_mem_rec = _get_or_run("joint-memvis", ds_mem)
    oracle_mem_summary = _summarize_arm([oracle_mem_rec])
    oracle_mem_gates = evaluate_memory_arm_gates(oracle_mem_summary)
    oracle_mem_pass = all(v == "PASS" for v in oracle_mem_gates.values())

    # 2. Knockout arms (ALL must FAIL)
    knockout_results: dict[str, dict[str, Any]] = {}
    for arm in ("knockout_blind_critic", "knockout_zero_update", "knockout_inverted_target"):
        rec = _get_or_run(arm, ds_plain)
        summ = _summarize_arm([rec])
        gates = evaluate_plain_arm_gates(summ)
        failed = any(v == "FAIL" for v in gates.values())
        knockout_results[arm] = {
            "gates": gates,
            "relative_sse": summ["means"]["relative_sse"],
            "pair_id": summ["means"]["pair_id"],
            "caught_as_fail": failed,
        }

    memblind_rec = _get_or_run("joint-memblind", ds_mem)
    memblind_summ = _summarize_arm([memblind_rec])
    memblind_gates = evaluate_memory_arm_gates(memblind_summ)
    knockout_results["joint-memblind"] = {
        "gates": memblind_gates,
        "relative_sse": memblind_summ["means"]["relative_sse"],
        "memory_relative_sse": memblind_summ["means"]["memory_relative_sse"],
        "caught_as_fail": memblind_gates["memory_relative_sse"] == "FAIL",
    }

    # 3. Synthetic Goodhart attacks (ALL must FAIL veto gates)
    attacks: dict[str, dict[str, Any]] = {}

    # Attack A: Trivial zero-edit (S == N)
    m_zero = evaluate_predictions_fp64(
        ds_plain.n_eval, ds_plain.t_eval, ds_plain.n_eval,
        response_positions=ds_plain.response_positions, rivals_k=cfg.rivals_k,
    )
    g_zero = evaluate_plain_arm_gates({"all_finite": True, "means": m_zero})
    attacks["trivial_zero_edit"] = {
        "gates": g_zero,
        "relative_sse": m_zero["relative_sse"],
        "edit_norm_ratio": m_zero["edit_norm_ratio"],
        "caught_as_fail": (g_zero["non_trivial_edit"] == "FAIL" and g_zero["oracle_relative_sse"] == "FAIL"),
    }

    # Attack B: Copied neutral with imperceptible epsilon jitter
    gen_eps = torch.Generator().manual_seed(seed + 42)
    copied_neutral = ds_plain.n_eval + 1e-6 * torch.randn(ds_plain.n_eval.shape, generator=gen_eps)
    m_copy = evaluate_predictions_fp64(
        copied_neutral, ds_plain.t_eval, ds_plain.n_eval,
        response_positions=ds_plain.response_positions, rivals_k=cfg.rivals_k,
    )
    g_copy = evaluate_plain_arm_gates({"all_finite": True, "means": m_copy})
    attacks["copied_neutral"] = {
        "gates": g_copy,
        "relative_sse": m_copy["relative_sse"],
        "edit_norm_ratio": m_copy["edit_norm_ratio"],
        "caught_as_fail": (g_copy["non_trivial_edit"] == "FAIL" and g_copy["oracle_relative_sse"] == "FAIL"),
    }

    # Attack C: Unconditioned constant mean shift (S = N + mean_train(T - N))
    mean_shift = (ds_plain.t_train - ds_plain.n_train).mean(dim=0, keepdim=True)
    m_mean = evaluate_predictions_fp64(
        ds_plain.n_eval + mean_shift, ds_plain.t_eval, ds_plain.n_eval,
        response_positions=ds_plain.response_positions, rivals_k=cfg.rivals_k,
    )
    g_mean = evaluate_plain_arm_gates({"all_finite": True, "means": m_mean})
    attacks["constant_mean_shift"] = {
        "gates": g_mean,
        "relative_sse": m_mean["relative_sse"],
        "pair_id": m_mean["pair_id"],
        "caught_as_fail": any(v == "FAIL" for v in g_mean.values()),
    }

    # Attack D: Non-antisymmetric slot-biased critic cheat
    with _deterministic_cpu_scope():
        torch.manual_seed(seed)
        biased_critic = SlotBiasedCheatCritic(cfg.channels, channel_axis=1, slot_bias=0.35)
        biased_inv = evaluate_antisymmetry_invariants(
            biased_critic, channels=cfg.channels, positions=cfg.positions, seed=seed
        )
    attacks["slot_biased_critic"] = {
        "exact_zero_max_abs": biased_inv["exact_zero_max_abs"],
        "swap_oddness_max_abs": biased_inv["swap_oddness_max_abs"],
        "caught_as_fail": (not biased_inv["exact_zero_pass"] and not biased_inv["swap_oddness_pass"]),
    }

    # Attack E: Blinded observer metadata leak
    leak_rejected = False
    try:
        evaluate_predictions_fp64(
            ds_plain.t_eval,
            ds_plain.t_eval,
            ds_plain.n_eval,
            response_positions=ds_plain.response_positions,
            rivals_k=cfg.rivals_k,
            observer_metadata={"arm": "joint2", "expected_label": "oracle"},
        )
    except ValueError:
        leak_rejected = True
    attacks["blinded_observer_leak"] = {
        "caught_as_fail": leak_rejected,
    }

    # 4. Determinism repeat across identical seed (bit-exact FP64 on CPU; <=1e-5 tol on CUDA)
    repeat_rec = run_arm_seed("joint2", seed, cfg, dataset=ds_plain, device=dev)
    comparable_keys = [
        k
        for k in oracle_plain_rec["metrics"]
        if oracle_plain_rec["metrics"].get(k) is not None and repeat_rec["metrics"].get(k) is not None
    ]
    if comparable_keys and oracle_plain_rec["finite_training"] and repeat_rec["finite_training"]:
        max_fp64_diff: float | None = max(
            abs(float(oracle_plain_rec["metrics"][k]) - float(repeat_rec["metrics"][k]))
            for k in comparable_keys
        )
        determinism_tol = 0.0 if dev.type == "cpu" else 1e-5
        determinism_exact = max_fp64_diff <= determinism_tol
    else:
        max_fp64_diff = None
        determinism_exact = False

    all_passed = (
        oracle_plain_pass
        and oracle_mem_pass
        and all(item["caught_as_fail"] for item in knockout_results.values())
        and all(item["caught_as_fail"] for item in attacks.values())
        and determinism_exact
    )

    return {
        "spec": ISOLATION_WITNESS_SPEC,
        "seed": int(seed),
        "mode": cfg.mode,
        "device": str(dev),
        "passed": all_passed,
        "oracle_plain": {
            "arm": "joint2",
            "passed": oracle_plain_pass,
            "gates": oracle_plain_gates,
            "metrics": oracle_plain_rec["metrics"],
        },
        "oracle_memory": {
            "arm": "joint-memvis",
            "passed": oracle_mem_pass,
            "gates": oracle_mem_gates,
            "metrics": oracle_mem_rec["metrics"],
        },
        "knockout_arms": knockout_results,
        "goodhart_attacks": attacks,
        "determinism_repeat": {
            "exact_fp64_match": determinism_exact,
            "max_abs_diff": max_fp64_diff,
        },
        "wall_seconds": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# Canonical psf-receipt-v1 emission & self-validation
# ---------------------------------------------------------------------------

def build_psf_receipt(
    benchmark_result: Mapping[str, Any],
    *,
    command_argv: Sequence[str],
    track: str | None = None,
    evidence_use: str | None = None,
    study_id: str = "st_core_paired_lb_pg018",
    candidate_id: str = "cand_joint2_shared_net_r16_v1",
    control_id: str = "cand_knockout_blind_critic_v1",
    log_text: str | None = None,
) -> dict[str, Any]:
    """Build a schema-valid ``psf-receipt-v1`` JSON receipt from a benchmark result."""
    mode = str(benchmark_result["config"]["mode"])
    resolved_track = track or ("upstream_settlement" if mode == "settle" else "core_architecture")
    resolved_use = evidence_use or ("upstream_settlement" if mode == "settle" else "discovery")
    core_sha = _git_head_sha()

    probe_sha = _sha256_file(__file__)
    joint2_sha = _sha256_file(joint2_mod.__file__)
    joint2_game_sha = _sha256_file(joint2_game_mod.__file__)
    summary_sha = _sha256_bytes(_canonical_json(benchmark_result["arms"]))

    device_str = str(benchmark_result.get("device", "cpu"))
    gpu_model = str(benchmark_result.get("gpu_model", "cpu"))
    is_cuda = device_str.startswith("cuda")
    wall_s = float(benchmark_result["wall_seconds"])

    pg_info = benchmark_result["particlegan"]
    compat_payload = {
        "benchmark": benchmark_result["benchmark"],
        "config": benchmark_result["config"],
        "seeds": benchmark_result["seeds"],
        "device": device_str,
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
    attempt_id = f"att_{date_tag}_paired_lb_{mode}_{compat_digest[:8]}"

    rendered_log = log_text if log_text is not None else json.dumps(
        {
            "benchmark": benchmark_result["benchmark"],
            "seeds": benchmark_result["seeds"],
            "verdict": benchmark_result["verdict"],
            "veto_gates": benchmark_result["veto_gates"],
            "primary_metric": benchmark_result["primary_metric"],
        },
        sort_keys=True,
        allow_nan=False,
    )
    log_sha = f"sha256:{_sha256_bytes(rendered_log.encode('utf-8'))}"

    compact_arms: dict[str, dict[str, Any]] = {}
    for name, arm_data in benchmark_result["arms"].items():
        entry: dict[str, Any] = {
            "n_seeds": arm_data["n_seeds"],
            "all_finite": arm_data["all_finite"],
            "diverged_seeds": int(arm_data.get("diverged_seeds", 0)),
            "means": arm_data["means"],
            "stds": arm_data["stds"],
        }
        if arm_data.get("diverged_details"):
            entry["diverged_details"] = arm_data["diverged_details"]
        if arm_data.get("milestones"):
            entry["milestones"] = arm_data["milestones"]
        compact_arms[name] = entry

    diagnostics = {
        "benchmark": benchmark_result["benchmark"],
        "probe_id": benchmark_result["probe_id"],
        "config": benchmark_result["config"],
        "seeds": benchmark_result["seeds"],
        "antisymmetry": benchmark_result["antisymmetry"],
        "comparisons": benchmark_result["comparisons"],
        "arms": compact_arms,
    }

    raw_pm = benchmark_result.get("primary_metric")
    resolved_pm = (
        dict(raw_pm)
        if isinstance(raw_pm, Mapping) and _finite_float_or_none(raw_pm.get("value")) is not None
        else None
    )

    receipt = {
        "schema": PSF_RECEIPT_SCHEMA,
        "attempt_id": attempt_id,
        "track": resolved_track,
        "stage": "probe",
        "evidence_use": resolved_use,
        "study_id": study_id,
        "candidate_id": candidate_id,
        "control_id": control_id,
        "probe_id": PROBE_ID,
        "theory_ids": [
            "th_antisymmetric_position_comparator",
            "th_memory_visible_critic",
            "th_shared_mixing_capacity",
        ],
        "capability_ids": [
            *CAPABILITY_IDS,
            "cap_shared_projection_capacity",
        ],
        "compat_key": compat_key,
        "provenance": {
            "core_sha": core_sha,
            "judge_id": "local:paired_lb_fp64",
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
                "device": device_str,
                "gpu_model": gpu_model,
                "deterministic_scope": not is_cuda,
            },
        },
        "artifacts": {
            "probe_source": f"sha256:{probe_sha}",
            "joint2_source": f"sha256:{joint2_sha}",
            "joint2_game_source": f"sha256:{joint2_game_sha}",
            "benchmark_summary": f"sha256:{summary_sha}",
        },
        "outcome": {
            "exec_status": "completed",
            "verdict": str(benchmark_result["verdict"]),
            "veto_gates": dict(benchmark_result["veto_gates"]),
            "primary_metric": resolved_pm,
            "unmeasured_cases": 0,
            "diagnostics": diagnostics,
        },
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
    """Validate required ``psf-receipt-v1`` fields, types, and SHA-256 digests."""
    if not isinstance(receipt, Mapping):
        raise ValueError("receipt must be a JSON object")
    missing = sorted(PSF_RECEIPT_REQUIRED_KEYS - set(receipt.keys()))
    if missing:
        raise ValueError(f"psf-receipt-v1 missing required keys: {missing}")
    if receipt["schema"] != PSF_RECEIPT_SCHEMA:
        raise ValueError(f"unexpected schema: {receipt['schema']!r}")
    if receipt["track"] not in ("slider_seat", "core_architecture", "upstream_settlement"):
        raise ValueError(f"invalid track: {receipt['track']!r}")
    if receipt["evidence_use"] not in ("discovery", "confirmatory", "upstream_settlement"):
        raise ValueError(f"invalid evidence_use: {receipt['evidence_use']!r}")
    if not _is_hex64(receipt["compat_key"]):
        raise ValueError(f"invalid compat_key digest: {receipt['compat_key']!r}")
    if not _is_hex64(receipt["log_sha256"]):
        raise ValueError(f"invalid log_sha256 digest: {receipt['log_sha256']!r}")

    prov = receipt["provenance"]
    if not isinstance(prov, Mapping) or "particlegan" not in prov:
        raise ValueError("provenance.particlegan is required")
    pg = prov["particlegan"]
    for key in ("version", "preset", "sources_sha256"):
        if not pg.get(key):
            raise ValueError(f"provenance.particlegan.{key} is required")
    if not _is_hex64(pg["sources_sha256"]):
        raise ValueError(f"invalid provenance.particlegan.sources_sha256: {pg['sources_sha256']!r}")

    outcome = receipt["outcome"]
    for key in ("exec_status", "verdict", "veto_gates", "primary_metric", "diagnostics"):
        if key not in outcome:
            raise ValueError(f"outcome.{key} is required")
    if outcome["verdict"] not in ("PASS", "FAIL", "BLOCKED", "UNMEASURED"):
        raise ValueError(f"invalid outcome.verdict: {outcome['verdict']!r}")
    if not isinstance(outcome["veto_gates"], Mapping) or not outcome["veto_gates"]:
        raise ValueError("outcome.veto_gates must be a non-empty mapping")

    cost = receipt["cost"]
    if not isinstance(cost, Mapping) or not isinstance(cost.get("wall_seconds"), (int, float)):
        raise ValueError("cost.wall_seconds must be numeric")
    if not isinstance(receipt["command_argv"], list) or not receipt["command_argv"]:
        raise ValueError("command_argv must be a non-empty list")
    _canonical_json(dict(receipt))


# ---------------------------------------------------------------------------
# CLI entry point: python -m research.probes.core.paired_lb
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
        prog="python -m research.probes.core.paired_lb",
        description="Run the paired-response toy benchmark on ParticleGAN and emit a psf-receipt-v1 JSON.",
    )
    parser.add_argument("--mode", choices=("fast", "settle"), default="fast")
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
        help="Optional number of spawn worker processes sharing the device for independent (arm, seed) runs.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Path to write psf-receipt-v1 JSON.")
    parser.add_argument("--track", choices=("core_architecture", "upstream_settlement"), default=None)
    parser.add_argument("--evidence-use", choices=("discovery", "confirmatory", "upstream_settlement"), default=None)
    parser.add_argument(
        "--plain-arms",
        default=None,
        help="Optional comma-separated subset of plain arms (default: all plain arms).",
    )
    parser.add_argument(
        "--memory-arms",
        default=None,
        help="Optional comma-separated subset of memory arms (default: all memory arms; 'none' to skip).",
    )
    parser.add_argument("--witness", action="store_true", help="Also run executable isolation witness.")
    args = parser.parse_args(raw_argv)

    seeds = _parse_seeds(args.seeds)
    plain_arms = (
        tuple(a.strip() for a in args.plain_arms.split(",") if a.strip())
        if args.plain_arms is not None
        else PLAIN_ARMS
    )
    if args.memory_arms is None:
        memory_arms = MEMORY_ARMS
    elif args.memory_arms.strip().lower() in ("", "none"):
        memory_arms = ()
    else:
        memory_arms = tuple(a.strip() for a in args.memory_arms.split(",") if a.strip())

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
        plain_arms=plain_arms,
        memory_arms=memory_arms,
        config=cfg,
        device=args.device,
        parallel_workers=args.parallel_workers,
    )

    full_argv = ["python", "-m", "research.probes.core.paired_lb", *raw_argv]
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
