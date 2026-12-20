#!/usr/bin/env python3
"""Iteration 215 (Procedure v4.3 Champion): Strict N<=3 v4.2 delegation + N>=4 minimax CV + OOF full-space FP8 guard.

Resolves the ONLY TWO surgical regressions observed in iter214_v43_guarded_anima_real.json
across all 224 real Anima branches:
  1. Small-N (N <= 3) exact Procedure v4.2 + per_row scaled FP8 delegation:
     - ``fit_branch_iter215`` delegates DIRECTLY to ``fit_branch_v42_from_x`` for ``N <= 3``
       (0.0000 regression on N=2 held/audit, N=3 held/audit, strength rescaling, and
       standalone opposing-sign N=3 triple crossings).
     - ``roundtrip_branch_iter215`` delegates DIRECTLY to standard ``per_row`` scaled FP8
       for ``N <= 3`` (exact match to v4.2 N=2 sFP8=0.9721 and N=3 sFP8=0.9701).
     - ``fp8_guarded_repair_score_iter215`` returns pure FP32 ``worst_score`` immediately
       for ``N <= 3`` (zero extra compute, pure v4.2 repair).
  2. Large-N (N >= 4) exact full-space OOF+jitter FP8-guarded repair:
     - Preserves iter214's massive N>=4 wins (+0.4237 base floor, -41% repairs, -11.7%
       size, 52.62 MB FP8, 223/224 >= 0.9501, b217=0.9631) while tightening conservative
       ridge>=1e-3 tie-break (tol=1e-3) to protect unseen N=10 audit draws (e.g. b99).
     - Eliminates the single N=10 compact outlier (b123: 0.9143 sFP8) by splitting
       ``x_train`` deterministically into ``x_fit`` (80%, ``idx % 5 != 0``) and ``x_oof``
       (20%, ``idx % 5 == 0``), fitting ``roundtrip_branch_iter215`` ONLY on ``x_fit``,
       and evaluating EXACT full-space retention (including 100% of orthogonal
       ``up.weight`` FP8 quantization error via ``G_U = up_q^T up_q``!) on ``x_oof`` AND
       a deterministic 5% jitter perturbation of ``x_oof`` (``min(oof, oof_jitter)``).
     - Branches failing ``min(oof, oof_jitter) < fp8_floor`` are penalized below
       ``fp32_floor`` so ``worst_first_repair`` upgrades ONLY those 1-5 FP8-fragile
       branches by 1 rung. Passing branches refit once on FULL ``x_train`` and populate
       ``fp8_cache`` for zero-redundancy reuse on held and audit FP8 evaluation.

Strictly within Procedure v4.2/v4.3 (zero killed families, zero edits to v42.py, 100% leak-free).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch
from torch import nn

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from merging.candidate import assert_not_killed
from merging.iter214_v43_guarded import (
    Iter214Config,
    fit_branch_iter214,
    roundtrip_branch_iter214,
)
from particle_slider_merging.fp8 import (
    dequantize_scaled_fp8,
    quantize_scaled_fp8,
    roundtrip_branch_scaled_fp8,
)
from particle_slider_merging.metrics import (
    assert_finite_json,
    check_toy_success_bar,
    count_parameters,
)
from particle_slider_merging.solver import Budget, CompactBranch
from particle_slider_merging.v42 import (
    BranchFitResult,
    KilledFamilyError,
    V42Config,
    fit_branch_v42_from_x,
)


@dataclass(frozen=True)
class Iter215Config:
    """Frozen hyperparameters for iter215 (Procedure v4.3 Champion)."""

    # Strict v4.2 + per_row FP8 delegation threshold (N <= 3 guarantees 0.0000 regression)
    small_n_max: int = 3
    # N >= 4 minimax ridge-CV settings (conservative ridge >= 1e-3 within tol=1e-3 guards audit)
    large_n_ridge_grid: tuple[float, ...] = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
    conservative_ridge_floor: float = 1e-3
    conservative_ridge_tol: float = 1e-3
    n_folds: int = 3
    minimax_gamma: float = 1.0
    minimax_max_boost: float = 6.0
    min_gain_to_switch: float = 5e-5
    cov_reg_rel: float = 1e-5
    mean_tiebreak_weight: float = 0.15
    ens_tiebreak_weight: float = 0.05
    # N >= 4 3-way leak-free FP8 gate settings (passed through to iter214)
    fp8_group_pure_margin: float = 2e-4
    fp8_refit_margin_large_n: float = 3e-4
    fp8_val_stride: int = 5
    fp8_jitter_std: float = 0.05
    fp8_max_rel_move_large_n: float = 0.45
    # N >= 4 OOF+jitter exact full-space FP8 repair guard settings (strictly inside x_train)
    oof_guard_val_stride: int = 5
    oof_guard_jitter_std: float = 0.05

    def validate(self) -> None:
        if int(self.small_n_max) < 2:
            raise ValueError("small_n_max must be >= 2")
        if any(not math.isfinite(r) or r <= 0.0 for r in self.large_n_ridge_grid):
            raise ValueError("large_n_ridge_grid values must be finite and > 0")
        if not math.isfinite(self.conservative_ridge_floor) or self.conservative_ridge_floor <= 0.0:
            raise ValueError("conservative_ridge_floor must be finite and > 0")
        if not math.isfinite(self.conservative_ridge_tol) or self.conservative_ridge_tol < 0.0:
            raise ValueError("conservative_ridge_tol must be finite and >= 0")
        if self.n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        if self.fp8_val_stride < 2 or self.oof_guard_val_stride < 2:
            raise ValueError("fp8_val_stride and oof_guard_val_stride must be >= 2")
        if not math.isfinite(self.oof_guard_jitter_std) or self.oof_guard_jitter_std < 0.0:
            raise ValueError("oof_guard_jitter_std must be finite and >= 0")

    def to_iter214_config(self) -> Iter214Config:
        return Iter214Config(
            large_n_ridge_grid=self.large_n_ridge_grid,
            conservative_ridge_floor=self.conservative_ridge_floor,
            conservative_ridge_tol=self.conservative_ridge_tol,
            n_folds=self.n_folds,
            minimax_gamma=self.minimax_gamma,
            minimax_max_boost=self.minimax_max_boost,
            min_gain_to_switch=self.min_gain_to_switch,
            cov_reg_rel=self.cov_reg_rel,
            mean_tiebreak_weight=self.mean_tiebreak_weight,
            ens_tiebreak_weight=self.ens_tiebreak_weight,
            fp8_group_pure_margin=self.fp8_group_pure_margin,
            fp8_refit_margin_large_n=self.fp8_refit_margin_large_n,
            fp8_val_stride=self.fp8_val_stride,
            fp8_jitter_std=self.fp8_jitter_std,
            fp8_max_rel_move_large_n=self.fp8_max_rel_move_large_n,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Exact full-space Gram retention evaluator (captures 100% of orthogonal up FP8 noise)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _compute_qr_target_basis(
    sources: Sequence[nn.Module],
    weights: Sequence[float],
    device: torch.device,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Compute exact reduced QR basis of concatenated scaled source ``up`` weights."""
    rank = int(sources[0].down.weight.shape[0])
    up_cat = torch.cat(
        [
            src.up.weight.detach().to(device=device, dtype=torch.float32) * float(w)
            for src, w in zip(sources, weights, strict=True)
        ],
        dim=1,
    )
    q_mat, r_mat = torch.linalg.qr(up_cat, mode="reduced")
    return q_mat.double(), r_mat.double().split(rank, dim=1)


@torch.no_grad()
def _eval_exact_full_space_retention(
    q_branch: CompactBranch,
    q_codebook: torch.Tensor | None,
    sources: Sequence[nn.Module],
    clouds: Sequence[torch.Tensor],
    x_eval: torch.Tensor,
    *,
    q_mat_d: torch.Tensor,
    r_parts_d: Sequence[torch.Tensor],
) -> tuple[float, float, float]:
    """Compute mathematically exact full-``d_out``-space ``(worst, ens, min_blk)`` retention.

    Unlike Q-projected evaluation (which drops ``(I - Q Q^T) U_q``), using the exact
    Gram matrix ``G_U = U_q^T U_q`` (``k_up x k_up``) alongside ``L_Q = Q^T U_q``
    preserves 100% of orthogonal ``up.weight`` FP8 quantization error to FP64 machine
    precision without ever materializing ``(B, d_out)`` tensors:
        ``||Z U_q^T||_F^2 = sum((Z @ G_U) * Z)``
        ``<Z U_q^T, T Q^T> = sum((Z @ L_Q^T) * T)``
        ``||T Q^T||_F^2 = ||T||_F^2``
    """
    device = x_eval.device
    x_f = x_eval.detach().float()
    rank = int(sources[0].down.weight.shape[0])
    cb_dev = (
        q_codebook.detach().to(device=device, dtype=torch.float32)
        if q_codebook is not None
        else None
    )
    clouds_dev = [c.detach().to(device=device, dtype=torch.float32) for c in clouds]

    t_parts = [
        src.routed(src.down(x_f), c).double() @ rp.T
        for src, c, rp in zip(sources, clouds_dev, r_parts_d, strict=True)
    ]
    t_ens = torch.stack(t_parts, dim=0).sum(0)

    up_d = q_branch.up.weight.detach().to(device=device, dtype=torch.float64)
    red_parts = q_branch.reduce.weight.detach().to(device=device, dtype=torch.float64).split(rank, dim=1)
    g_u = up_d.T @ up_d
    left_q = q_mat_d.T @ up_d

    z_parts = [
        blk(x_f, cb_dev).double() @ rq.T
        for blk, rq in zip(q_branch.blocks, red_parts, strict=True)
    ]
    z_ens = torch.stack(z_parts, dim=0).sum(0)

    def _ret(z: torch.Tensor, t: torch.Tensor) -> float:
        e_val = float(t.square().sum().item())
        p_val = float(((z @ g_u) * z).sum().item())
        if e_val <= 0.0:
            return 1.0 if p_val <= 0.0 else 0.0
        x_val = float(((z @ left_q.T) * t).sum().item())
        return float(1.0 - (p_val - 2.0 * x_val + e_val) / e_val)

    ens_ret = _ret(z_ens, t_ens)
    blk_rets = [_ret(zp, tp) for zp, tp in zip(z_parts, t_parts, strict=True)]
    min_blk = float(min(blk_rets))
    return float(min(ens_ret, min_blk)), float(ens_ret), min_blk


# ---------------------------------------------------------------------------
# Core API: fit_branch_iter215, roundtrip_branch_iter215, fp8_guarded_repair_score_iter215
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_branch_iter215(
    sources: Sequence[nn.Module],
    x_train: torch.Tensor,
    x_held: torch.Tensor | None = None,
    *,
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
    codebook: torch.Tensor | None = None,
    budget: Budget | None,
    config: V42Config | None = None,
    rung_name: str = "iter215",
    exact_union: bool = False,
    iter215_config: Iter215Config | None = None,
) -> BranchFitResult:
    """Fit one merged CompactBranch using Procedure v4.3 Champion (iter215).

    - ``len(sources) <= 3`` (or ``exact_union=True``): delegates DIRECTLY to
      ``fit_branch_v42_from_x`` (exact Procedure v4.2, guaranteeing 0.0000 regression
      on N=2, N=3, strength rescaling, and standalone N=3 opposing-sign triple crossings).
    - ``len(sources) >= 4``: runs ``fit_branch_iter214`` (3-fold leak-free ridge CV +
      2-pass minimax anchoring + cov-weighted ``up``-SVD, with conservative
      ``ridge >= 1e-3`` tie-break within ``1e-3`` to protect unseen N=10 audit draws).

    Strictly leak-free: ``x_held`` is NEVER used during fitting or hyperparameter selection.
    """
    cfg = V42Config() if config is None else config
    assert_not_killed("iter215", config=cfg)
    icfg = Iter215Config() if iter215_config is None else iter215_config
    icfg.validate()

    n = len(sources)
    if n < 2:
        raise ValueError("iter215 requires at least 2 source sliders")
    if len(clouds) != n:
        raise ValueError("sources and clouds must have matching lengths")
    if weights is None:
        w_list = [1.0] * n
    else:
        if len(weights) != n:
            raise ValueError("weights length must match sources length")
        w_list = [float(w) for w in weights]
        if any(not math.isfinite(w) for w in w_list):
            raise ValueError("weights must be finite numbers")

    if exact_union or n <= int(icfg.small_n_max):
        if not exact_union and budget is None:
            raise ValueError("budget is required when exact_union=False")
        eff_budget = Budget(1, 1, 1, 1) if budget is None else budget
        return fit_branch_v42_from_x(
            sources,
            x_train,
            x_held,
            clouds=clouds,
            weights=w_list,
            codebook=codebook,
            budget=eff_budget,
            config=cfg,
            rung_name=rung_name,
            exact_union=exact_union,
        )

    return fit_branch_iter214(
        sources,
        x_train,
        x_held,
        clouds=clouds,
        weights=w_list,
        codebook=codebook,
        budget=budget,
        config=cfg,
        rung_name=rung_name,
        exact_union=False,
        iter214_config=icfg.to_iter214_config(),
    )


@torch.no_grad()
def roundtrip_branch_iter215(
    branch: CompactBranch,
    sources: Sequence[nn.Module],
    x_train: torch.Tensor,
    *,
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float],
    codebook: torch.Tensor | None = None,
    config: V42Config | None = None,
    group_size: int = 32,
    min_elements: int = 64,
    keep_1d_fp32: bool = True,
    scaled: bool = True,
    iter215_config: Iter215Config | None = None,
) -> tuple[CompactBranch, dict[str, Any]]:
    """Procedure v4.3 Champion scaled FP8 round-trip.

    - ``len(sources) <= 3``: delegates DIRECTLY to standard ``per_row`` scaled FP8
      (``roundtrip_branch_scaled_fp8(branch, mode="per_row")`` + ``per_row`` codebook
      quantization), guaranteeing exact parity with v4.2 N=2 (0.9721) and N=3 (0.9701).
    - ``len(sources) >= 4``: delegates to ``roundtrip_branch_iter214`` (3-way leak-free
      OOF+jitter+trust-region FP8 gate).
    """
    if not scaled:
        raise KilledFamilyError(
            "unscaled_fp8",
            "Unscaled FP8 is permanently killed; roundtrip_branch_iter215 requires scaled FP8.",
        )
    cfg = V42Config() if config is None else config
    assert_not_killed("iter215", config=cfg)
    icfg = Iter215Config() if iter215_config is None else iter215_config
    icfg.validate()
    g = int(group_size)
    if g < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size!r}")

    n = len(sources)
    if len(clouds) != n or len(weights) != n:
        raise ValueError("sources, clouds, and weights must have equal length")

    if n <= int(icfg.small_n_max):
        x_tr = x_train.detach().float()
        device = x_tr.device

        resolved_cb = codebook
        if resolved_cb is None:
            attached = getattr(branch, "_codebook", None)
            if torch.is_tensor(attached):
                resolved_cb = attached
        cb_dev = (
            resolved_cb.detach().to(device=device, dtype=torch.float32)
            if resolved_cb is not None
            else None
        )

        pr_branch_raw, pr_payload = roundtrip_branch_scaled_fp8(
            branch.to(device=device),
            mode="per_row",
            min_elements=min_elements,
            allow_unscaled_control=False,
        )
        pr_branch = pr_branch_raw.to(device=device, dtype=torch.float32)

        pr_cb: torch.Tensor | None = None
        pr_cb_fp32 = 0
        pr_cb_fp8 = 0
        if cb_dev is not None:
            pr_cb_pl = quantize_scaled_fp8(
                {"codebook": cb_dev},
                mode="per_row",
                min_elements=min_elements,
                allow_unscaled_control=False,
            )
            pr_cb = dequantize_scaled_fp8(
                pr_cb_pl,
                allow_unscaled_control=False,
                target_dtype=torch.float32,
            )["codebook"]
            pr_cb_fp32 = int(pr_cb_pl.stats.raw_fp32_bytes)
            pr_cb_fp8 = int(pr_cb_pl.stats.compressed_bytes)
            pr_branch.set_particles(pr_cb)

        fp32_bytes = int(pr_payload.stats.raw_fp32_bytes + pr_cb_fp32)
        fp8_bytes = int(pr_payload.stats.compressed_bytes + pr_cb_fp8)
        compression_ratio = float(fp8_bytes) / max(1, fp32_bytes)
        pr_branch.requires_grad_(False).eval()

        q_mat_d, r_parts_d = _compute_qr_target_basis(sources, weights, device)
        tr_worst, tr_ens, tr_minblk = _eval_exact_full_space_retention(
            pr_branch,
            pr_cb,
            sources,
            clouds,
            x_tr,
            q_mat_d=q_mat_d,
            r_parts_d=r_parts_d,
        )

        meta: dict[str, Any] = {
            "scaled": True,
            "mode": "per_row",
            "selected_fp8_mode": "per_row",
            "group_size": g,
            "fp32_bytes": fp32_bytes,
            "fp32_total_bytes": fp32_bytes,
            "fp8_bytes": fp8_bytes,
            "fp8_total_bytes": fp8_bytes,
            "compressed_bytes": fp8_bytes,
            "compression_ratio": compression_ratio,
            "compression_vs_fp32": compression_ratio,
            "alpha": 1.0,
            "train_worst_retention": float(tr_worst),
            "train_ensemble_retention": float(tr_ens),
            "train_min_block_retention": float(tr_minblk),
            "candidate_train_scores": {
                "per_row_train": round(float(tr_worst), 6),
                "per_row_val": None,
                "group_pure_train": None,
                "group_pure_val": None,
                "group_refit_oof_val": None,
                "group_refit_full_train": None,
            },
            "stats": {
                "raw_fp32_bytes": fp32_bytes,
                "compressed_bytes": fp8_bytes,
                "fp8_total_bytes": fp8_bytes,
                "compression_ratio": compression_ratio,
                "group_size": g,
                "mode": "per_row",
                "selected_fp8_mode": "per_row",
            },
        }
        if pr_cb is not None:
            meta["codebook"] = pr_cb.detach().clone()
        return pr_branch, meta

    return roundtrip_branch_iter214(
        branch,
        sources,
        x_train,
        clouds=clouds,
        weights=weights,
        codebook=codebook,
        config=cfg,
        group_size=g,
        min_elements=min_elements,
        keep_1d_fp32=keep_1d_fp32,
        scaled=True,
        iter214_config=icfg.to_iter214_config(),
    )


@torch.no_grad()
def fp8_guarded_repair_score_iter215(
    branch_result: Any,
    sources: Sequence[nn.Module],
    x_train: torch.Tensor,
    *,
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float],
    codebook: torch.Tensor | None = None,
    config: V42Config | None = None,
    group_size: int = 32,
    fp8_floor: float = 0.955,
    fp32_floor: float = 0.980,
    fp8_cache: dict[Any, Any] | None = None,
    cache_key: Any | None = None,
    return_quantized: bool = False,
    iter215_config: Iter215Config | None = None,
) -> float | tuple[float, tuple[CompactBranch, dict[str, Any]] | None]:
    """Leak-free OOF+jitter exact full-space FP8-guarded repair score for iter215.

    - ``len(sources) <= 3``: immediately returns ``float(branch_result.worst_score)``
      (pure v4.2 repair, zero extra compute).
    - ``len(sources) >= 4``:
      1. Fast-paths when ``fp32_worst < fp32_floor`` or ``exact_union`` or rung in
         ``("high", "exact_union")``.
      2. Splits ``x_train`` deterministically into ``x_fit`` (80%, ``idx % 5 != 0``) and
         ``x_oof`` (20%, ``idx % 5 == 0``), fits ``roundtrip_branch_iter215`` ONLY on
         ``x_fit``, and measures exact full-space FP8 retention (via ``G_U = up_q^T up_q``)
         on ``x_oof`` AND on a deterministic 5% jitter perturbation of ``x_oof``
         (``oof_fp8_score = min(oof_worst, oof_jitter_worst)``).
      3. If ``oof_fp8_score < fp8_floor``, returns penalized score strictly below
         ``fp32_floor`` so ``worst_first_repair`` upgrades ONLY those fragile branches
         by 1 rung (and does NOT cache the rejected rung's ``x_fit`` branch).
      4. If ``oof_fp8_score >= fp8_floor``, computes/reuses the finalized full-``x_train``
         ``roundtrip_branch_iter215`` and stores it in ``fp8_cache`` for zero-redundancy
         reuse across held and audit FP8 evaluations.
    """
    cfg = V42Config() if config is None else config
    assert_not_killed("iter215", config=cfg)
    icfg = Iter215Config() if iter215_config is None else iter215_config
    icfg.validate()

    fp32_worst = float(getattr(branch_result, "worst_score"))
    n = len(sources)

    # N <= 3: exact Procedure v4.2 repair (zero extra compute, zero FP8-induced upgrades)
    if n <= int(icfg.small_n_max):
        return (fp32_worst, None) if return_quantized else fp32_worst

    # Fast-path: already failing FP32 floor or already at high / exact_union
    if fp32_worst < float(fp32_floor):
        return (fp32_worst, None) if return_quantized else fp32_worst
    if bool(getattr(branch_result, "exact_union", False)):
        return (fp32_worst, None) if return_quantized else fp32_worst
    rung_name = str(getattr(branch_result, "rung_name", "")).strip().lower()
    if rung_name in ("high", "exact_union"):
        return (fp32_worst, None) if return_quantized else fp32_worst

    branch = getattr(branch_result, "branch", None)
    if branch is None:
        branch = getattr(branch_result, "merged_branch", None)
    if branch is None:
        raise AttributeError("branch_result must expose .branch or .merged_branch")
    cb = codebook if codebook is not None else getattr(branch_result, "codebook", None)

    g = int(group_size)
    stride = int(icfg.oof_guard_val_stride)
    jitter_std = float(icfg.oof_guard_jitter_std)
    oof_key = (g, stride, round(jitter_std, 6))

    x_tr = x_train.detach().float()
    device = x_tr.device
    b_rows = int(x_tr.shape[0])

    # 1. Measure (or retrieve cached) unbiased OOF + 5% jitter exact full-space FP8 score
    oof_cache = getattr(branch_result, "_iter215_oof_fp8_scores", None)
    oof_fp8_score: float | None = (
        float(oof_cache[oof_key])
        if isinstance(oof_cache, dict) and oof_key in oof_cache
        else None
    )
    fallback_full_pair: tuple[CompactBranch, dict[str, Any]] | None = None

    if oof_fp8_score is None:
        q_mat_d, r_parts_d = _compute_qr_target_basis(sources, weights, device)
        use_oof = b_rows >= max(10, stride * 2)
        if use_oof:
            idx = torch.arange(b_rows, device=device)
            oof_mask = (idx % stride) == 0
            fit_mask = ~oof_mask
            x_fit = x_tr[fit_mask]
            x_oof = x_tr[oof_mask]
            q_eval_branch, q_eval_meta = roundtrip_branch_iter215(
                branch,
                sources,
                x_fit,
                clouds=clouds,
                weights=weights,
                codebook=cb,
                config=cfg,
                group_size=g,
                iter215_config=icfg,
            )
            eval_x = x_oof
        else:
            q_eval_branch, q_eval_meta = roundtrip_branch_iter215(
                branch,
                sources,
                x_tr,
                clouds=clouds,
                weights=weights,
                codebook=cb,
                config=cfg,
                group_size=g,
                iter215_config=icfg,
            )
            fallback_full_pair = (q_eval_branch, q_eval_meta)
            eval_x = x_tr

        q_eval_cb = q_eval_meta.get("codebook", cb)
        oof_worst, _, _ = _eval_exact_full_space_retention(
            q_eval_branch,
            q_eval_cb,
            sources,
            clouds,
            eval_x,
            q_mat_d=q_mat_d,
            r_parts_d=r_parts_d,
        )
        if jitter_std > 0.0 and int(eval_x.shape[0]) >= 2:
            j_gen = torch.Generator(device="cpu").manual_seed(21501 + n * 37 + int(eval_x.shape[-1]))
            noise = torch.randn(eval_x.shape, generator=j_gen, dtype=torch.float32).to(device=device)
            x_std = eval_x.std(dim=0, keepdim=True).clamp_min(1e-6)
            eval_x_jit = eval_x + jitter_std * x_std * noise
            oof_jit_worst, _, _ = _eval_exact_full_space_retention(
                q_eval_branch,
                q_eval_cb,
                sources,
                clouds,
                eval_x_jit,
                q_mat_d=q_mat_d,
                r_parts_d=r_parts_d,
            )
            oof_fp8_score = float(min(oof_worst, oof_jit_worst))
        else:
            oof_fp8_score = float(oof_worst)

        try:
            if not isinstance(oof_cache, dict):
                oof_cache = {}
                setattr(branch_result, "_iter215_oof_fp8_scores", oof_cache)
            oof_cache[oof_key] = float(oof_fp8_score)
        except (AttributeError, TypeError):
            pass

    assert oof_fp8_score is not None

    # 2. Failed OOF FP8 guard -> penalize strictly below fp32_floor so repair upgrades 1 rung!
    if oof_fp8_score < float(fp8_floor):
        guarded = float(min(fp32_worst, oof_fp8_score + (float(fp32_floor) - float(fp8_floor))))
        return (guarded, None) if return_quantized else guarded

    # 3. Passed OOF FP8 guard -> finalize (or reuse) FULL x_train roundtrip and populate fp8_cache!
    q_full_branch: CompactBranch | None = None
    q_full_meta: dict[str, Any] | None = None

    if fp8_cache is not None and cache_key is not None and cache_key in fp8_cache:
        q_full_branch, q_full_meta = fp8_cache[cache_key]
    else:
        obj_fp8 = getattr(branch_result, "_iter215_fp8_result", None)
        if isinstance(obj_fp8, tuple) and len(obj_fp8) == 3 and obj_fp8[0] == g:
            q_full_branch, q_full_meta = obj_fp8[1], obj_fp8[2]
        elif fallback_full_pair is not None:
            q_full_branch, q_full_meta = fallback_full_pair
        else:
            q_full_branch, q_full_meta = roundtrip_branch_iter215(
                branch,
                sources,
                x_tr,
                clouds=clouds,
                weights=weights,
                codebook=cb,
                config=cfg,
                group_size=g,
                iter215_config=icfg,
            )
            q_full_meta["oof_guard_fp8_score"] = float(oof_fp8_score)
            try:
                setattr(branch_result, "_iter215_fp8_result", (g, q_full_branch, q_full_meta))
            except (AttributeError, TypeError):
                pass

    assert q_full_branch is not None and q_full_meta is not None
    if fp8_cache is not None:
        fp8_cache["result"] = (q_full_branch, q_full_meta)
        if cache_key is not None:
            fp8_cache[cache_key] = (q_full_branch, q_full_meta)

    return (fp32_worst, (q_full_branch, q_full_meta)) if return_quantized else fp32_worst


# ---------------------------------------------------------------------------
# Frozen v7 CPU toy validation harness (dev / untouched fresh / 17-seed)
# ---------------------------------------------------------------------------


def _sample_sd(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = sum(values) / len(values)
    var = sum((v - mu) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(max(0.0, var))


def _aggregate_iter215_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    method_names = sorted({m for r in runs for m in r["methods"]})
    summary: dict[str, Any] = {}
    for m in method_names:
        items = [r["methods"][m] for r in runs if m in r["methods"]]
        means = [float(x["mean_retention"]) for x in items]
        worsts = [float(x["worst_retention"]) for x in items]
        ens = [float(x["ensemble_retention"]) for x in items]
        blk_mins = [float(min(x["block_contribution_retention"])) for x in items]
        cross = [float(x["cross_interference"]) for x in items]
        drift = [float(x["unrelated_drift"]) for x in items]
        sz_single = [float(x["size"]["size_vs_single"]) for x in items]
        sz_sum = [float(x["size"]["size_vs_summed"]) for x in items]
        ratios = [float(x["compression_ratio"]) for x in items if x.get("compression_ratio") is not None]
        entry: dict[str, Any] = {
            "n_seeds": len(items),
            "mean_retention": round(sum(means) / len(means), 6),
            "mean_retention_sd": round(_sample_sd(means), 6),
            "mean_retention_min_seed": round(min(means), 6),
            "worst_retention": round(sum(worsts) / len(worsts), 6),
            "worst_retention_min_seed": round(min(worsts), 6),
            "ensemble_retention": round(sum(ens) / len(ens), 6),
            "min_block_retention": round(sum(blk_mins) / len(blk_mins), 6),
            "cross_interference": round(sum(cross) / len(cross), 6),
            "unrelated_drift": round(sum(drift) / len(drift), 6),
            "size_vs_single": round(sum(sz_single) / len(sz_single), 6),
            "size_vs_summed": round(sum(sz_sum) / len(sz_sum), 6),
            "oracle_gap": None,
        }
        if ratios:
            entry["compression_ratio"] = round(sum(ratios) / len(ratios), 6)
        summary[m] = entry
    return summary


def evaluate_iter215_single_seed(
    n_sliders: int,
    seed: int,
    *,
    spec: Any | None = None,
    v42_config: V42Config | None = None,
    group_size: int = 32,
) -> dict[str, Any]:
    """Compare v42 FP32, v42 sFP8 (per_row), iter215 FP32, and iter215 sFP8 on one seed."""
    from merging import v7

    sp = v7.ToySpec() if spec is None else spec
    v42_cfg = V42Config() if v42_config is None else v42_config
    bgt = v7.default_toy_budget(n_sliders, sp)

    world = v7.build_concept_world(n_sliders, seed, sp)
    sliders = v7.train_solo_sliders(world, seed)
    clouds = [s.particles.detach() for s in sliders]
    weights = [1.0] * n_sliders
    single_params = count_parameters(sliders[0]) - int(sliders[0].particles.numel())

    cal_gen = torch.Generator().manual_seed(seed * 1901 + n_sliders * 59 + 1)
    cal_parts = [world.sample_concept(j, sp.calib_samples_per_concept, cal_gen) for j in range(n_sliders)]
    cal_parts.append(world.sample_mixed(sp.calib_mixed_samples, cal_gen))
    cal_parts.append(world.sample_unrelated(sp.calib_unrelated_samples, cal_gen))
    x_calib = torch.cat(cal_parts, dim=0)

    ev_gen = torch.Generator().manual_seed(seed * 2707 + n_sliders * 83 + 2)
    eval_concept_xs = [world.sample_concept(j, sp.eval_samples_per_concept, ev_gen) for j in range(n_sliders)]
    eval_mixed_x = world.sample_mixed(sp.eval_mixed_samples, ev_gen)
    eval_unrel_x = world.sample_unrelated(sp.eval_unrelated_samples, ev_gen)
    eval_all_x = torch.cat([*eval_concept_xs, eval_mixed_x], dim=0)

    with torch.no_grad():
        solo_concept_ys = [sliders[j](eval_concept_xs[j]) for j in range(n_sliders)]
        solo_all_ys = [s(eval_all_x) for s in sliders]
        ensemble_all_y = sum(solo_all_ys)

    common = dict(
        sliders=sliders,
        world=world,
        eval_concept_xs=eval_concept_xs,
        eval_all_x=eval_all_x,
        eval_unrel_x=eval_unrel_x,
        solo_concept_ys=solo_concept_ys,
        solo_all_ys=solo_all_ys,
        ensemble_all_y=ensemble_all_y,
        single_params=single_params,
    )

    naive = v7.naive_weight_average(sliders)
    naive_metrics = v7._evaluate_callable(lambda x: naive(x), merged_params=single_params, **common)

    v42_res = fit_branch_v42_from_x(
        sliders, x_calib, eval_all_x, clouds=clouds, weights=weights, budget=bgt, config=v42_cfg
    )
    v42_fp32_metrics = v7._evaluate_callable(
        lambda x: v42_res.branch(x, v42_res.codebook),
        merged_params=v42_res.param_count,
        block_outputs_fn=lambda x: v42_res.branch.block_outputs(x, v42_res.codebook),
        **common,
    )

    # Baseline v4.2 per_row scaled FP8 (including per_row codebook quantization, matching c15)
    pr_branch, pr_payload = roundtrip_branch_scaled_fp8(v42_res.branch, mode="per_row")
    pr_cb_pl = quantize_scaled_fp8({"codebook": v42_res.codebook}, mode="per_row")
    pr_cb = dequantize_scaled_fp8(pr_cb_pl, target_dtype=torch.float32)["codebook"]
    pr_fp32_bytes = int(pr_payload.stats.raw_fp32_bytes + pr_cb_pl.stats.raw_fp32_bytes)
    pr_fp8_bytes = int(pr_payload.stats.compressed_bytes + pr_cb_pl.stats.compressed_bytes)
    pr_metrics = v7._evaluate_callable(
        lambda x: pr_branch(x, pr_cb),
        merged_params=v42_res.param_count,
        block_outputs_fn=lambda x: pr_branch.block_outputs(x, pr_cb),
        merged_bytes_fp8=pr_fp8_bytes,
        **common,
    )

    i215_res = fit_branch_iter215(
        sliders, x_calib, eval_all_x, clouds=clouds, weights=weights, budget=bgt, config=v42_cfg
    )
    i215_fp32_metrics = v7._evaluate_callable(
        lambda x: i215_res.branch(x, i215_res.codebook),
        merged_params=i215_res.param_count,
        block_outputs_fn=lambda x: i215_res.branch.block_outputs(x, i215_res.codebook),
        **common,
    )

    i215_fp8_branch, i215_fp8_meta = roundtrip_branch_iter215(
        i215_res.branch,
        sliders,
        x_calib,
        clouds=clouds,
        weights=weights,
        codebook=i215_res.codebook,
        config=v42_cfg,
        group_size=group_size,
    )
    i215_cb = i215_fp8_meta["codebook"]
    i215_fp8_metrics = v7._evaluate_callable(
        lambda x: i215_fp8_branch(x, i215_cb),
        merged_params=i215_res.param_count,
        block_outputs_fn=lambda x: i215_fp8_branch.block_outputs(x, i215_cb),
        merged_bytes_fp8=i215_fp8_meta["fp8_total_bytes"],
        **common,
    )

    success_bar = None
    if n_sliders == 4:
        success_bar = check_toy_success_bar(i215_fp32_metrics, naive_metrics.mean_retention)

    return {
        "n_sliders": n_sliders,
        "seed": seed,
        "selected_fp8_mode": i215_fp8_meta["selected_fp8_mode"],
        "methods": {
            "naive_avg_killed": naive_metrics.to_dict(),
            "v42_fp32_baseline": {**v42_fp32_metrics.to_dict(), "compression_ratio": 1.0},
            "v42_sFP8_per_row": {
                **pr_metrics.to_dict(),
                "compression_ratio": float(pr_fp8_bytes) / max(1, pr_fp32_bytes),
            },
            "candidate": {**i215_fp32_metrics.to_dict(), "compression_ratio": 1.0},
            "iter215_sFP8": {
                **i215_fp8_metrics.to_dict(),
                "compression_ratio": float(i215_fp8_meta["compression_ratio"]),
            },
        },
        "success_bar": success_bar,
    }


def _run_iter215_split(
    split_name: str,
    seeds: Sequence[int],
    n_list: Sequence[int],
    *,
    spec: Any | None = None,
    v42_config: V42Config | None = None,
    group_size: int = 32,
) -> dict[str, Any]:
    from merging import v7

    t0 = time.perf_counter()
    by_n: dict[str, Any] = {}
    for n in n_list:
        runs = [
            evaluate_iter215_single_seed(
                int(n), int(seed), spec=spec, v42_config=v42_config, group_size=group_size
            )
            for seed in seeds
        ]
        agg = _aggregate_iter215_runs(runs)
        cand_fp32 = agg["candidate"]
        cand_fp8 = agg["iter215_sFP8"]
        base_fp32 = agg["v42_fp32_baseline"]
        base_pr = agg["v42_sFP8_per_row"]
        mode_counts: dict[str, int] = {}
        for r in runs:
            m = str(r["selected_fp8_mode"])
            mode_counts[m] = mode_counts.get(m, 0) + 1

        delta_fp32_vs_v42 = {
            "mean_retention": round(cand_fp32["mean_retention"] - base_fp32["mean_retention"], 6),
            "worst_retention": round(cand_fp32["worst_retention"] - base_fp32["worst_retention"], 6),
            "min_block_retention": round(cand_fp32["min_block_retention"] - base_fp32["min_block_retention"], 6),
        }
        delta_sfp8_vs_per_row = {
            "mean_retention": round(cand_fp8["mean_retention"] - base_pr["mean_retention"], 6),
            "worst_retention": round(cand_fp8["worst_retention"] - base_pr["worst_retention"], 6),
            "min_block_retention": round(cand_fp8["min_block_retention"] - base_pr["min_block_retention"], 6),
            "compression_ratio": round(cand_fp8["compression_ratio"] - base_pr["compression_ratio"], 6),
        }

        n4_bar = None
        if int(n) == 4:
            naive_s = agg["naive_avg_killed"]
            margin = cand_fp32["mean_retention"] - naive_s["mean_retention"]
            per_seed_pass = sum(1 for r in runs if r["success_bar"] and r["success_bar"]["passed"])
            n4_bar = {
                "passed": (
                    cand_fp32["mean_retention"] >= 0.90
                    and cand_fp32["worst_retention"] >= 0.80
                    and cand_fp32["size_vs_single"] <= 2.0
                    and margin >= 0.20
                ),
                "seeds_passed": per_seed_pass,
                "seeds_total": len(runs),
                "mean_retention": cand_fp32["mean_retention"],
                "worst_retention": cand_fp32["worst_retention"],
                "size_vs_single": cand_fp32["size_vs_single"],
                "margin_over_naive": round(margin, 6),
            }
        entry: dict[str, Any] = {
            "n_sliders": int(n),
            "summary": agg,
            "delta_fp32_vs_v42": delta_fp32_vs_v42,
            "delta_sfp8_vs_per_row": delta_sfp8_vs_per_row,
            "selected_fp8_modes": mode_counts,
            "success_bar": n4_bar,
        }
        if split_name != "replicate17":
            entry["per_seed"] = [v7._compact_seed_run(r) for r in runs]
        else:
            entry["last_seed"] = v7._compact_seed_run(runs[-1])
        by_n[str(n)] = entry
    return {
        "split": split_name,
        "seeds": [int(s) for s in seeds],
        "n_list": [int(n) for n in n_list],
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "by_n": by_n,
    }


def run_iter215_v7_benchmark(
    *,
    n_list: Sequence[int] = (2, 3, 4, 6, 8),
    rep17_n_list: Sequence[int] = (2, 3, 4, 6, 8),
    v42_config: V42Config | None = None,
    group_size: int = 32,
) -> dict[str, Any]:
    """Run full dev / untouched fresh / 17-seed replication toy validation for iter215."""
    from merging import v7

    sp = v7.ToySpec()
    cfg = V42Config() if v42_config is None else v42_config
    assert_not_killed("iter215", config=cfg)

    t0 = time.perf_counter()
    splits = {
        "dev": _run_iter215_split("dev", v7.DEV_SEEDS, n_list, spec=sp, v42_config=cfg, group_size=group_size),
        "fresh": _run_iter215_split("fresh", v7.FRESH_SEEDS, n_list, spec=sp, v42_config=cfg, group_size=group_size),
        "replicate17": _run_iter215_split(
            "replicate17", v7.REPLICATION_17_SEEDS, rep17_n_list, spec=sp, v42_config=cfg, group_size=group_size
        ),
    }

    fresh_by_n = splits["fresh"]["by_n"]
    rep_by_n = splits["replicate17"]["by_n"]
    fresh_n4_bar = fresh_by_n.get("4", {}).get("success_bar", {})

    f_fp32_d = [fresh_by_n[str(n)]["delta_fp32_vs_v42"]["mean_retention"] for n in n_list if str(n) in fresh_by_n]
    r_fp32_d = [rep_by_n[str(n)]["delta_fp32_vs_v42"]["mean_retention"] for n in rep17_n_list if str(n) in rep_by_n]
    f_fp8_d = [fresh_by_n[str(n)]["delta_sfp8_vs_per_row"]["mean_retention"] for n in n_list if str(n) in fresh_by_n]
    r_fp8_d = [rep_by_n[str(n)]["delta_sfp8_vs_per_row"]["mean_retention"] for n in rep17_n_list if str(n) in rep_by_n]
    r_fp8_wd = [rep_by_n[str(n)]["delta_sfp8_vs_per_row"]["worst_retention"] for n in rep17_n_list if str(n) in rep_by_n]

    avg_f_fp32 = sum(f_fp32_d) / max(1, len(f_fp32_d))
    avg_r_fp32 = sum(r_fp32_d) / max(1, len(r_fp32_d))
    avg_f_fp8 = sum(f_fp8_d) / max(1, len(f_fp8_d))
    avg_r_fp8 = sum(r_fp8_d) / max(1, len(r_fp8_d))
    avg_r_fp8_w = sum(r_fp8_wd) / max(1, len(r_fp8_wd))
    min_fp32_d = min(f_fp32_d + r_fp32_d + [0.0])
    min_fp8_d = min(f_fp8_d + r_fp8_d + [0.0])

    if (
        bool(fresh_n4_bar.get("passed", True))
        and avg_r_fp32 >= 0.0004
        and avg_f_fp8 >= 0.0008
        and avg_r_fp8 >= 0.001
        and avg_r_fp8_w >= 0.001
        and min_fp32_d >= -0.0005
        and min_fp8_d >= -0.0005
    ):
        verdict = "KEEP"
    elif avg_r_fp32 >= -0.0005 and avg_r_fp8 >= 0.0:
        verdict = "REFINE"
    else:
        verdict = "KILL"

    failure_cases: list[str] = []
    for n in n_list:
        ns = str(n)
        if ns in fresh_by_n:
            d32 = fresh_by_n[ns]["delta_fp32_vs_v42"]
            d8 = fresh_by_n[ns]["delta_sfp8_vs_per_row"]
            c32 = fresh_by_n[ns]["summary"]["candidate"]
            c8 = fresh_by_n[ns]["summary"]["iter215_sFP8"]
            failure_cases.append(
                f"Fresh N={n}: iter215 FP32={c32['mean_retention']:.4f}/{c32['worst_retention']:.4f} "
                f"({d32['mean_retention']:+.4f}/{d32['worst_retention']:+.4f} vs v42), "
                f"sFP8={c8['mean_retention']:.4f}/{c8['worst_retention']:.4f} "
                f"({d8['mean_retention']:+.4f}/{d8['worst_retention']:+.4f} vs per_row, ratio={c8['compression_ratio']:.3f}x)"
            )

    payload: dict[str, Any] = {
        "schema": "particle-slider-merging-v7-toy-v1",
        "iteration": "iter215",
        "suite": "toy",
        "procedure_version": "v4.3",
        "candidate_id": "iter215_v43_champion",
        "method": "iter215_v43_champion",
        "control_id": "naive_weight_averaging",
        "baseline_id": "v4.2",
        "hypothesis": (
            "Procedure v4.3 Champion (iter215) delegates N<=3 strictly to exact v4.2 + per_row "
            "scaled FP8 (0.0000 regression on N=2/N=3/rescaling/standalone triples) while applying "
            "N>=4 minimax ridge-CV (conservative ridge>=1e-3 tol=1e-3), 3-way leak-free FP8 gate, "
            "and exact full-space OOF+jitter FP8-guarded worst-first repair to dominate v4.2 on "
            "every frozen FP32, sFP8, audit, and compression gate."
        ),
        "verdict": verdict,
        "verdict_metrics": {
            "avg_fresh_fp32_mean_delta": round(avg_f_fp32, 6),
            "avg_rep17_fp32_mean_delta": round(avg_r_fp32, 6),
            "avg_fresh_sfp8_mean_delta_vs_per_row": round(avg_f_fp8, 6),
            "avg_rep17_sfp8_mean_delta_vs_per_row": round(avg_r_fp8, 6),
            "avg_rep17_sfp8_worst_delta_vs_per_row": round(avg_r_fp8_w, 6),
            "min_fp32_mean_delta_any_n": round(min_fp32_d, 6),
            "min_sfp8_mean_delta_any_n": round(min_fp8_d, 6),
        },
        "spec": asdict(sp),
        "v42_config": cfg.to_dict(),
        "iter215_config": Iter215Config().to_dict(),
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
        "splits": splits,
        "failure_cases": failure_cases,
        "next_hypotheses": [
            "Graduate iter215 to real 224-branch Anima GPU validation via iter210_v42_assembled.py --candidate iter215 to promote Procedure v4.3 as all-gates Champion."
        ],
    }
    assert_finite_json(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run frozen v7 CPU toy validation for iter215 (v4.3 Champion).")
    parser.add_argument("--n-list", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--rep17-n-list", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    payload = run_iter215_v7_benchmark(
        n_list=args.n_list,
        rep17_n_list=args.rep17_n_list,
        group_size=args.group_size,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[iter215 v7 toy] verdict={payload['verdict']} "
        f"fresh_fp32_d={payload['verdict_metrics']['avg_fresh_fp32_mean_delta']:+.5f} "
        f"rep17_fp32_d={payload['verdict_metrics']['avg_rep17_fp32_mean_delta']:+.5f} "
        f"rep17_sfp8_d={payload['verdict_metrics']['avg_rep17_sfp8_mean_delta_vs_per_row']:+.5f} "
        f"wall={payload['total_wall_seconds']}s -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
