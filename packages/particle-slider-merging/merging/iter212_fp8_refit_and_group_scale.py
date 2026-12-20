#!/usr/bin/env python3
"""Iteration 212: Post-quantization FP8-aware anchored ridge refit + groupwise scaled FP8.

Targets the #1 non-killed stress drop discovered in ``iter210_v42_anima_real.json``:
  - Scaled FP8 (``per_row``) dropped N=10 ``min_comb`` by ``-0.0582``
    (``0.9800 -> 0.9218``, ``22/224 <0.98``, worst outlier ``b217``
    ``transformer_blocks.27.attn1.to_k``).

Algorithm (strictly scaled FP8 + anchored ridge — zero killed families, strictly leak-free):
  (a) Quantize + dequantize all front-end weights (``down``, ``expand``, ``router``, ``net``,
      ``own_particles``) and shared ``codebook`` using groupwise scaled ``float8_e4m3fn``
      (``group_size=32`` along the last dimension, FP32 scale per group — unscaled FP8 is
      strictly forbidden).
  (b) Recompute exact FP8-quantized block features ``H_j_q`` on ``x_train`` (never touches
      ``x_held``).
  (c) Re-solve the per-branch energy-normalized anchored ridge/TSVD refit for ``reduce``/``up``
      against ``H_j_q`` (with prior = original FP32 merged weights in ``Q`` space and
      activation-covariance-weighted ``up``-SVD), then apply lossless diagonal channel
      equilibration between ``up`` columns and ``reduce`` rows so all ``k_up`` columns of
      ``up`` share uniform dynamic range while ``reduce`` absorbs the scale row-wise into its
      FP32 group scales.
  (d) Groupwise scaled FP8 round-trip of ``reduce`` -> 2-stage anchored ridge compensation of
      ``up`` against quantized ``Z_j_q = H_j_q @ reduce_q^T`` -> groupwise scaled FP8
      round-trip of ``up`` -> strictly scalar ``alpha`` check on ``x_train`` (absorbed
      losslessly into ``up``'s FP32 group scales).
  Exact byte accounting tracks every FP8 weight byte, every FP32 group scale byte, and every
  passthrough FP32 byte (``~0.28-0.32x`` FP32 on real 224-branch Anima geometry).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import torch
from torch import nn

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from merging.candidate import assert_not_killed
from merging.iter211_minimax_ridge_cv import factor_up_projection_cov_weighted
from particle_slider_merging.fp8 import (
    FP8_DTYPE,
    FP8_MAX,
    roundtrip_branch_scaled_fp8,
)
from particle_slider_merging.metrics import (
    assert_finite_json,
    check_toy_success_bar,
    compute_moments,
    count_parameters,
)
from particle_slider_merging.solver import CompactBranch
from particle_slider_merging.v42 import (
    KilledFamilyError,
    V42Config,
    _safe_retention,
    _solve_anchored_ridge_tsvd,
    fit_branch_v42_from_x,
    select_scalar_alpha,
)

DEFAULT_GROUP_SCALE_SUFFIX = ".__fp8_group_scale__"


@dataclass(frozen=True)
class GroupFP8QuantizationStats:
    raw_fp32_bytes: int
    raw_fp16_bytes: int
    fp8_total_bytes: int
    compression_ratio: float
    compression_vs_fp16: float
    max_abs_err: float
    mean_rel_err: float
    rms_rel_err: float
    quantized_tensors: int
    passthrough_tensors: int
    group_size: int
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GroupScaledFP8Payload:
    tensors: dict[str, torch.Tensor]
    scales: dict[str, torch.Tensor]
    original_dtypes: dict[str, str]
    group_size: int
    mode: str
    stats: GroupFP8QuantizationStats
    scale_suffix: str = DEFAULT_GROUP_SCALE_SUFFIX


def quantize_group_scaled_fp8(
    state_dict: Mapping[str, torch.Tensor],
    *,
    group_size: int = 32,
    min_elements: int = 64,
    keep_1d_fp32: bool = True,
    scaled: bool = True,
    mode: str | None = None,
    scale_suffix: str = DEFAULT_GROUP_SCALE_SUFFIX,
) -> GroupScaledFP8Payload:
    """Quantize tensors into groupwise scaled ``float8_e4m3fn`` + FP32 scales along the last dim.

    Strictly forbids unscaled FP8 (raises ``KilledFamilyError('unscaled_fp8', ...)``).
    Stored FP8 tensors retain their exact unpadded shape; FP32 scales have shape
    ``(*leading_dims, ceil(last_dim / group_size))``.
    """
    if not scaled or (mode is not None and str(mode).strip().lower() in ("unscaled", "unscaled_control")):
        raise KilledFamilyError(
            "unscaled_fp8",
            "Unscaled FP8 is a permanently killed family; groupwise scaled FP8 is mandatory.",
        )
    g = int(group_size)
    if g < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size!r}")
    eff_mode = f"group_{g}" if mode is None else str(mode)

    tensors: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}
    original_dtypes: dict[str, str] = {}

    raw_fp32_bytes = 0
    raw_fp16_bytes = 0
    fp8_total_bytes = 0
    quantized_count = 0
    passthrough_count = 0

    max_abs_err = 0.0
    rel_errs: list[float] = []
    total_err_sq = 0.0
    total_ref_sq = 0.0

    with torch.no_grad():
        for key, raw in state_dict.items():
            if not isinstance(raw, torch.Tensor):
                raise TypeError(f"Expected torch.Tensor for state_dict[{key!r}]")
            original_dtypes[key] = str(raw.dtype)
            numel = int(raw.numel())

            if not raw.is_floating_point():
                kept = raw.detach().clone()
                nbytes = numel * kept.element_size()
                tensors[key] = kept
                raw_fp32_bytes += nbytes
                raw_fp16_bytes += nbytes
                fp8_total_bytes += nbytes
                passthrough_count += 1
                continue

            x = raw.detach().float()
            if not torch.isfinite(x).all():
                raise ValueError(f"Non-finite values in tensor {key!r} before group FP8 quantization")

            raw_fp32_bytes += numel * 4
            raw_fp16_bytes += numel * 2

            skip_quant = numel == 0 or numel < int(min_elements) or (keep_1d_fp32 and x.ndim <= 1)
            if skip_quant:
                kept = x.clone()
                tensors[key] = kept
                fp8_total_bytes += numel * kept.element_size()
                passthrough_count += 1
                continue

            last_dim = int(x.shape[-1])
            n_rows = numel // last_dim
            flat = x.reshape(n_rows, last_dim)
            n_groups = (last_dim + g - 1) // g
            pad_l = n_groups * g
            if pad_l != last_dim:
                padded = torch.zeros((n_rows, pad_l), device=x.device, dtype=torch.float32)
                padded[:, :last_dim] = flat
            else:
                padded = flat

            grouped = padded.reshape(n_rows, n_groups, g)
            amax = grouped.abs().amax(dim=-1)  # (n_rows, n_groups)
            scale_2d = torch.where(amax > 0.0, amax / FP8_MAX, torch.ones_like(amax)).float()

            q_grouped = (grouped / scale_2d.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
            q_tensor = q_grouped.reshape(n_rows, pad_l)[:, :last_dim].reshape_as(x).contiguous()
            scale_shape = tuple(x.shape[:-1]) + (n_groups,)
            scale = scale_2d.reshape(scale_shape).contiguous()

            dq_grouped = q_grouped.float() * scale_2d.unsqueeze(-1)
            dq = dq_grouped.reshape(n_rows, pad_l)[:, :last_dim].reshape_as(x)

            tensors[key] = q_tensor
            scales[key] = scale
            fp8_total_bytes += numel * q_tensor.element_size() + int(scale.numel()) * scale.element_size()
            quantized_count += 1

            diff = (x - dq).double()
            max_abs_err = max(max_abs_err, float(diff.abs().max().item()))
            err_sq = float(diff.square().sum().item())
            ref_sq = float(x.double().square().sum().item())
            total_err_sq += err_sq
            total_ref_sq += ref_sq
            if ref_sq > 0.0:
                rel_errs.append(float((err_sq / ref_sq) ** 0.5))

    rms_rel_err = float((total_err_sq / total_ref_sq) ** 0.5) if total_ref_sq > 0.0 else 0.0
    mean_rel_err = float(sum(rel_errs) / len(rel_errs)) if rel_errs else 0.0
    stats = GroupFP8QuantizationStats(
        raw_fp32_bytes=int(raw_fp32_bytes),
        raw_fp16_bytes=int(raw_fp16_bytes),
        fp8_total_bytes=int(fp8_total_bytes),
        compression_ratio=(fp8_total_bytes / raw_fp32_bytes) if raw_fp32_bytes else 1.0,
        compression_vs_fp16=(fp8_total_bytes / raw_fp16_bytes) if raw_fp16_bytes else 1.0,
        max_abs_err=max_abs_err,
        mean_rel_err=mean_rel_err,
        rms_rel_err=rms_rel_err,
        quantized_tensors=quantized_count,
        passthrough_tensors=passthrough_count,
        group_size=g,
        mode=eff_mode,
    )
    return GroupScaledFP8Payload(
        tensors=tensors,
        scales=scales,
        original_dtypes=original_dtypes,
        group_size=g,
        mode=eff_mode,
        stats=stats,
        scale_suffix=scale_suffix,
    )


def dequantize_group_scaled_fp8(
    payload: GroupScaledFP8Payload,
    *,
    target_dtype: torch.dtype | None = torch.float32,
) -> dict[str, torch.Tensor]:
    """Dequantize a ``GroupScaledFP8Payload`` back to floating-point tensors."""
    if not isinstance(payload, GroupScaledFP8Payload):
        raise TypeError(f"Expected GroupScaledFP8Payload, got {type(payload).__name__}")
    g = int(payload.group_size)
    if g < 1:
        raise ValueError(f"Invalid group_size={g}")

    restored: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for key, tensor in payload.tensors.items():
            if tensor.dtype == FP8_DTYPE:
                if key not in payload.scales:
                    raise KilledFamilyError(
                        "unscaled_fp8",
                        f"Missing group FP32 scale factor for FP8 tensor {key!r}",
                    )
                scale = payload.scales[key].to(device=tensor.device, dtype=torch.float32)
                last_dim = int(tensor.shape[-1])
                n_rows = int(tensor.numel()) // last_dim
                n_groups = int(scale.shape[-1])
                scale_expanded = scale.reshape(n_rows, n_groups, 1).expand(n_rows, n_groups, g)
                scale_flat = scale_expanded.reshape(n_rows, n_groups * g)[:, :last_dim]
                value = tensor.float().reshape(n_rows, last_dim) * scale_flat
                value = value.reshape_as(tensor)
            else:
                value = tensor.detach().clone()

            if target_dtype is not None and value.is_floating_point():
                value = value.to(dtype=target_dtype)
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f"Non-finite values after group FP8 dequantization for {key!r}")
            restored[key] = value
    return restored


def _refit_left_given_reduce(
    reduce_d: torch.Tensor,
    f_parts: Sequence[torch.Tensor],
    t_ens: torch.Tensor,
    t_parts: Sequence[torch.Tensor],
    prior_left: torch.Tensor,
    cfg: V42Config,
) -> torch.Tensor:
    """2-stage anchored ridge solve for ``left`` (q, k_up) compensating for ``reduce`` FP8 error."""
    k_up = int(reduce_d.shape[0])
    rank = int(f_parts[0].shape[1])
    red_parts = reduce_d.split(rank, dim=1)
    z_parts = [fj @ rj.T for fj, rj in zip(f_parts, red_parts, strict=True)]
    z_all = sum(z_parts)
    prior_l = prior_left.T  # (k_up, q)

    h_mat = torch.zeros((k_up, k_up), dtype=torch.float64, device=reduce_d.device)
    g_mat = torch.zeros((k_up, t_ens.shape[1]), dtype=torch.float64, device=reduce_d.device)

    e_ens = float(t_ens.square().sum().item())
    if e_ens > 0.0 and cfg.ensemble_weight > 0.0:
        a_ens = float(cfg.ensemble_weight) / (e_ens + float(cfg.energy_eps))
        rhs_ens = (t_ens - z_all @ prior_l) if cfg.prior_shrinkage else t_ens
        h_mat = h_mat + a_ens * (z_all.T @ z_all)
        g_mat = g_mat + a_ens * (z_all.T @ rhs_ens)

    for zj, tj in zip(z_parts, t_parts, strict=True):
        ej = float(tj.square().sum().item())
        if ej <= 0.0:
            continue
        aj = float(cfg.anchor_weight) / (ej + float(cfg.energy_eps))
        rhs_j = (tj - zj @ prior_l) if cfg.prior_shrinkage else tj
        h_mat = h_mat + aj * (zj.T @ zj)
        g_mat = g_mat + aj * (zj.T @ rhs_j)

    h_mat = 0.5 * (h_mat + h_mat.T)
    diag = h_mat.diagonal()
    if float(diag.max().item()) <= 0.0:
        return prior_left

    inv_sqrt = diag.clamp_min(1e-18).rsqrt()
    h_norm = (inv_sqrt[:, None] * h_mat) * inv_sqrt[None, :]
    h_norm = 0.5 * (h_norm + h_norm.T)
    eigvals, eigvecs = torch.linalg.eigh(h_norm)
    max_eig = float(eigvals.max().clamp_min(1e-18).item())
    keep = eigvals >= float(cfg.tsvd_rtol) * max_eig
    if not bool(keep.any()):
        return prior_left

    inv_eigs = torch.where(keep, 1.0 / (eigvals + float(cfg.ridge)).clamp_min(1e-18), torch.zeros_like(eigvals))
    delta = inv_sqrt[:, None] * (eigvecs @ (inv_eigs[:, None] * (eigvecs.T @ (inv_sqrt[:, None] * g_mat))))
    return ((prior_l + delta) if cfg.prior_shrinkage else delta).T


def _equilibrate_up_reduce(
    up_d: torch.Tensor,
    red_d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lossless diagonal scaling equalizing ``up`` column ranges while ``reduce`` absorbs scales row-wise."""
    col_amax = up_d.abs().amax(dim=0)
    col_scale = torch.where(col_amax > 1e-12, col_amax, torch.ones_like(col_amax))
    return up_d / col_scale[None, :], red_d * col_scale[:, None]


def _score_on_train_q(
    hq_parts: Sequence[torch.Tensor],
    t_parts: Sequence[torch.Tensor],
    t_ens: torch.Tensor,
    q_mat_d: torch.Tensor,
    up_w: torch.Tensor,
    red_w: torch.Tensor,
    rank: int,
) -> tuple[float, torch.Tensor, list[torch.Tensor]]:
    left_q = q_mat_d.T @ up_w.double()
    red_parts = red_w.double().split(rank, dim=1)
    pred_parts = [(hq @ rq.T) @ left_q.T for hq, rq in zip(hq_parts, red_parts, strict=True)]
    ens_mom = compute_moments(sum(pred_parts), t_ens)
    blk_moms = [compute_moments(p, t) for p, t in zip(pred_parts, t_parts, strict=True)]
    ens_r = _safe_retention(ens_mom, 1.0)
    blk_rs = [_safe_retention(m, 1.0) for m in blk_moms]
    score = min(ens_r, min(blk_rs)) + 0.1 * (sum(blk_rs) / len(blk_rs))
    return score, ens_mom, blk_moms


@torch.no_grad()
def roundtrip_branch_iter212(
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
    enable_refit: bool = True,
    enable_equilibration: bool = True,
    enable_stage2_up_refit: bool = True,
    scaled: bool = True,
) -> tuple[CompactBranch, dict[str, Any]]:
    """Post-quantization FP8-aware anchored ridge refit + groupwise scaled FP8 round-trip.

    Signature and return format match ``merging/c15.py`` and ``merging/iter210_v42_assembled.py`` 100%.
    Strictly leak-free (uses ONLY ``x_train``) and strictly scaled FP8.
    """
    if not scaled:
        raise KilledFamilyError(
            "unscaled_fp8",
            "Unscaled FP8 is permanently killed; roundtrip_branch_iter212 requires scaled FP8.",
        )
    cfg = V42Config() if config is None else config
    assert_not_killed("iter212", config=cfg)
    g = int(group_size)
    if g < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size!r}")

    n = len(sources)
    if len(clouds) != n or len(weights) != n:
        raise ValueError("sources, clouds, and weights must have equal length")

    x_tr = x_train.detach().float()
    device = x_tr.device
    q_branch = deepcopy(branch).to(device=device, dtype=torch.float32)

    resolved_cb = codebook
    if resolved_cb is None:
        attached = getattr(q_branch, "_codebook", None)
        if torch.is_tensor(attached):
            resolved_cb = attached
    has_cb = resolved_cb is not None
    cb_dev = resolved_cb.detach().to(device=device, dtype=torch.float32) if has_cb else None

    # Step (a): Quantize + dequantize front-end weights & codebook via groupwise scaled FP8
    full_sd = q_branch.state_dict()
    front_sd = {k: v for k, v in full_sd.items() if k not in ("reduce.weight", "up.weight")}
    front_payload = quantize_group_scaled_fp8(
        front_sd,
        group_size=g,
        min_elements=min_elements,
        keep_1d_fp32=keep_1d_fp32,
        scaled=True,
    )
    front_deq = dequantize_group_scaled_fp8(front_payload, target_dtype=torch.float32)

    cb_fp32_bytes = 0
    cb_fp8_bytes = 0
    q_cb: torch.Tensor | None = None
    if has_cb and cb_dev is not None:
        cb_payload = quantize_group_scaled_fp8(
            {"codebook": cb_dev},
            group_size=g,
            min_elements=min_elements,
            keep_1d_fp32=False,
            scaled=True,
        )
        q_cb = dequantize_group_scaled_fp8(cb_payload, target_dtype=torch.float32)["codebook"]
        cb_fp32_bytes = cb_payload.stats.raw_fp32_bytes
        cb_fp8_bytes = cb_payload.stats.fp8_total_bytes
        q_branch.set_particles(q_cb)

    patched_sd = dict(full_sd)
    patched_sd.update(front_deq)
    q_branch.load_state_dict(patched_sd, strict=True)

    # Step (b): Recompute exact FP8-quantized block features H_j_q and targets T_j on x_train
    rank = int(sources[0].down.weight.shape[0])
    k_up = int(q_branch.reduce.out_features)
    clouds_dev = [c.detach().to(device=device, dtype=torch.float32) for c in clouds]
    w_list = [float(w) for w in weights]

    up_cat = torch.cat(
        [
            src.up.weight.detach().to(device=device, dtype=torch.float32) * w
            for src, w in zip(sources, w_list, strict=True)
        ],
        dim=1,
    )
    q_mat, r_mat = torch.linalg.qr(up_cat, mode="reduced")
    q_mat_d = q_mat.double()
    r_parts = r_mat.split(rank, dim=1)

    t_parts = [
        src.routed(src.down(x_tr), c).double() @ rp.double().T
        for src, c, rp in zip(sources, clouds_dev, r_parts, strict=True)
    ]
    t_ens = torch.stack(t_parts, dim=0).sum(0)
    hq_parts = [blk(x_tr, q_cb).double() for blk in q_branch.blocks]
    hq_all = torch.cat(hq_parts, dim=-1)

    # Baseline direct groupwise quantization of existing reduce/up (with optional equilibration)
    orig_up_d = branch.up.weight.detach().to(device=device, dtype=torch.float64)
    orig_red_d = branch.reduce.weight.detach().to(device=device, dtype=torch.float64)
    if enable_equilibration:
        base_up_bal, base_red_bal = _equilibrate_up_reduce(orig_up_d, orig_red_d)
    else:
        base_up_bal, base_red_bal = orig_up_d, orig_red_d

    base_back_payload = quantize_group_scaled_fp8(
        {"reduce.weight": base_red_bal.float(), "up.weight": base_up_bal.float()},
        group_size=g,
        min_elements=min_elements,
        keep_1d_fp32=keep_1d_fp32,
        scaled=True,
    )
    base_back_deq = dequantize_group_scaled_fp8(base_back_payload, target_dtype=torch.float32)
    base_score, base_ens_m, base_blk_m = _score_on_train_q(
        hq_parts, t_parts, t_ens, q_mat_d, base_back_deq["up.weight"], base_back_deq["reduce.weight"], rank
    )
    pre_refit_train_worst = min(
        _safe_retention(base_ens_m, 1.0),
        min(_safe_retention(m, 1.0) for m in base_blk_m),
    )

    chosen_red_q = base_back_deq["reduce.weight"]
    chosen_up_q = base_back_deq["up.weight"]
    chosen_back_fp32 = base_back_payload.stats.raw_fp32_bytes
    chosen_back_fp8 = base_back_payload.stats.fp8_total_bytes
    chosen_back_rms = base_back_payload.stats.rms_rel_err
    chosen_score = base_score
    chosen_ens_m = base_ens_m
    chosen_blk_m = base_blk_m
    refit_accepted = False

    # Step (c) & (d): Anchored ridge refit against H_j_q + equilibration + 2-stage up refit
    if enable_refit:
        orig_w_q = (q_mat_d.T @ orig_up_d) @ orig_red_d  # (q, N*r)
        prior = orig_w_q.T
        fit, _cond, _trunc = _solve_anchored_ridge_tsvd(hq_all, hq_parts, t_ens, t_parts, prior, cfg)
        g_blk = [hp.T @ hp for hp in hq_parts]
        e_blk = [float(tp.square().sum().item()) for tp in t_parts]
        left_d, red_d = factor_up_projection_cov_weighted(
            fit,
            g_blk,
            e_blk,
            k_up,
            rank,
            use_cov=cfg.balance_up_svd,
            energy_eps=cfg.energy_eps,
        )
        up_d = q_mat_d @ left_d
        if enable_equilibration:
            up_bal, red_bal = _equilibrate_up_reduce(up_d, red_d)
        else:
            up_bal, red_bal = up_d, red_d

        red_payload = quantize_group_scaled_fp8(
            {"reduce.weight": red_bal.float()},
            group_size=g,
            min_elements=min_elements,
            keep_1d_fp32=keep_1d_fp32,
            scaled=True,
        )
        red_q = dequantize_group_scaled_fp8(red_payload, target_dtype=torch.float32)["reduce.weight"]

        if enable_stage2_up_refit:
            prior_left = q_mat_d.T @ up_bal
            left_s2 = _refit_left_given_reduce(red_q.double(), hq_parts, t_ens, t_parts, prior_left, cfg)
            up_stage2 = q_mat_d @ left_s2
        else:
            up_stage2 = up_bal

        up_payload = quantize_group_scaled_fp8(
            {"up.weight": up_stage2.float()},
            group_size=g,
            min_elements=min_elements,
            keep_1d_fp32=keep_1d_fp32,
            scaled=True,
        )
        up_q = dequantize_group_scaled_fp8(up_payload, target_dtype=torch.float32)["up.weight"]

        refit_score, refit_ens_m, refit_blk_m = _score_on_train_q(
            hq_parts, t_parts, t_ens, q_mat_d, up_q, red_q, rank
        )
        if refit_score >= base_score - 1e-6:
            chosen_red_q = red_q
            chosen_up_q = up_q
            chosen_back_fp32 = red_payload.stats.raw_fp32_bytes + up_payload.stats.raw_fp32_bytes
            chosen_back_fp8 = red_payload.stats.fp8_total_bytes + up_payload.stats.fp8_total_bytes
            chosen_back_rms = 0.5 * (red_payload.stats.rms_rel_err + up_payload.stats.rms_rel_err)
            chosen_score = refit_score
            chosen_ens_m = refit_ens_m
            chosen_blk_m = refit_blk_m
            refit_accepted = True

    q_branch.reduce.weight.copy_(chosen_red_q)
    q_branch.up.weight.copy_(chosen_up_q)

    # Strictly scalar alpha check on x_train (absorbed losslessly into up's FP32 group scales!)
    if cfg.alpha_check and cfg.alpha_mode == "scalar":
        alpha = select_scalar_alpha(
            chosen_ens_m,
            chosen_blk_m,
            grid=cfg.alpha_grid,
            min_gain=cfg.alpha_min_gain,
            alpha_mode=cfg.alpha_mode,
            objective=cfg.alpha_objective,
        )
    else:
        alpha = 1.0

    if alpha != 1.0:
        q_branch.up.weight.mul_(alpha)

    post_refit_train_worst = min(
        _safe_retention(chosen_ens_m, alpha),
        min(_safe_retention(m, alpha) for m in chosen_blk_m),
    )

    fp32_total_bytes = int(front_payload.stats.raw_fp32_bytes + cb_fp32_bytes + chosen_back_fp32)
    fp8_total_bytes = int(front_payload.stats.fp8_total_bytes + cb_fp8_bytes + chosen_back_fp8)
    compression_ratio = float(fp8_total_bytes) / max(1, fp32_total_bytes)

    q_branch.requires_grad_(False).eval()
    meta: dict[str, Any] = {
        "scaled": True,
        "mode": f"group_{g}_refit" if enable_refit else f"group_{g}",
        "group_size": g,
        "fp32_bytes": fp32_total_bytes,
        "fp32_total_bytes": fp32_total_bytes,
        "fp8_bytes": fp8_total_bytes,
        "fp8_total_bytes": fp8_total_bytes,
        "compressed_bytes": fp8_total_bytes,
        "compression_ratio": compression_ratio,
        "compression_vs_fp32": compression_ratio,
        "alpha": float(alpha),
        "refit_accepted": bool(refit_accepted),
        "pre_refit_train_worst": float(pre_refit_train_worst),
        "post_refit_train_worst": float(post_refit_train_worst),
        "chosen_train_score": float(chosen_score),
        "front_end_rms_rel_err": float(front_payload.stats.rms_rel_err),
        "back_end_rms_rel_err": float(chosen_back_rms),
        "stats": {
            "raw_fp32_bytes": fp32_total_bytes,
            "compressed_bytes": fp8_total_bytes,
            "fp8_total_bytes": fp8_total_bytes,
            "compression_ratio": compression_ratio,
            "group_size": g,
            "mode": f"group_{g}_refit" if enable_refit else f"group_{g}",
        },
    }
    if q_cb is not None:
        meta["codebook"] = q_cb.detach().clone()
    return q_branch, meta


# ---------------------------------------------------------------------------
# Frozen v7 CPU toy validation harness: v42 FP32 vs v42 sFP8 (per_row) vs iter212 sFP8
# ---------------------------------------------------------------------------


def _sample_sd(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = sum(values) / len(values)
    var = sum((v - mu) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(max(0.0, var))


def _aggregate_iter212_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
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


def evaluate_iter212_single_seed(
    n_sliders: int,
    seed: int,
    *,
    spec: Any | None = None,
    v42_config: V42Config | None = None,
    group_size: int = 32,
) -> dict[str, Any]:
    """Compare v42 FP32, v42 sFP8 (per_row), and iter212 sFP8 (group_size=32 + refit) on one seed."""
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

    # Baseline v42 scaled FP8 (per_row, exact v7.py path)
    pr_branch, pr_payload = roundtrip_branch_scaled_fp8(v42_res.branch, mode="per_row")
    pr_metrics = v7._evaluate_callable(
        lambda x: pr_branch(x, v42_res.codebook),
        merged_params=v42_res.param_count,
        block_outputs_fn=lambda x: pr_branch.block_outputs(x, v42_res.codebook),
        merged_bytes_fp8=pr_payload.stats.compressed_bytes,
        **common,
    )

    # iter212: group_size=32 + post-quant anchored ridge refit + equilibration
    i212_branch, i212_meta = roundtrip_branch_iter212(
        v42_res.branch,
        sliders,
        x_calib,
        clouds=clouds,
        weights=weights,
        codebook=v42_res.codebook,
        config=v42_cfg,
        group_size=group_size,
    )
    i212_cb = i212_meta["codebook"]
    i212_metrics = v7._evaluate_callable(
        lambda x: i212_branch(x, i212_cb),
        merged_params=v42_res.param_count,
        block_outputs_fn=lambda x: i212_branch.block_outputs(x, i212_cb),
        merged_bytes_fp8=i212_meta["fp8_total_bytes"],
        **common,
    )

    success_bar = None
    if n_sliders == 4:
        success_bar = check_toy_success_bar(i212_metrics, naive_metrics.mean_retention)

    return {
        "n_sliders": n_sliders,
        "seed": seed,
        "methods": {
            "naive_avg_killed": naive_metrics.to_dict(),
            "v42_fp32_baseline": {**v42_fp32_metrics.to_dict(), "compression_ratio": 1.0},
            "v42_sFP8_per_row": {
                **pr_metrics.to_dict(),
                "compression_ratio": float(pr_payload.stats.compression_vs_fp32),
            },
            "candidate": {
                **i212_metrics.to_dict(),
                "compression_ratio": float(i212_meta["compression_ratio"]),
            },
        },
        "success_bar": success_bar,
    }


def _run_iter212_split(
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
            evaluate_iter212_single_seed(
                int(n),
                int(seed),
                spec=spec,
                v42_config=v42_config,
                group_size=group_size,
            )
            for seed in seeds
        ]
        agg = _aggregate_iter212_runs(runs)
        cand_s = agg["candidate"]
        pr_s = agg["v42_sFP8_per_row"]
        fp32_s = agg["v42_fp32_baseline"]
        delta_vs_per_row = {
            "mean_retention": round(cand_s["mean_retention"] - pr_s["mean_retention"], 6),
            "worst_retention": round(cand_s["worst_retention"] - pr_s["worst_retention"], 6),
            "ensemble_retention": round(cand_s["ensemble_retention"] - pr_s["ensemble_retention"], 6),
            "min_block_retention": round(cand_s["min_block_retention"] - pr_s["min_block_retention"], 6),
            "compression_ratio": round(cand_s["compression_ratio"] - pr_s["compression_ratio"], 6),
        }
        delta_vs_fp32 = {
            "mean_retention": round(cand_s["mean_retention"] - fp32_s["mean_retention"], 6),
            "worst_retention": round(cand_s["worst_retention"] - fp32_s["worst_retention"], 6),
            "ensemble_retention": round(cand_s["ensemble_retention"] - fp32_s["ensemble_retention"], 6),
            "min_block_retention": round(cand_s["min_block_retention"] - fp32_s["min_block_retention"], 6),
        }
        n4_bar = None
        if int(n) == 4:
            naive_s = agg["naive_avg_killed"]
            margin = cand_s["mean_retention"] - naive_s["mean_retention"]
            per_seed_pass = sum(1 for r in runs if r["success_bar"] and r["success_bar"]["passed"])
            n4_bar = {
                "passed": (
                    cand_s["mean_retention"] >= 0.90
                    and cand_s["worst_retention"] >= 0.80
                    and cand_s["size_vs_single"] <= 2.0
                    and margin >= 0.20
                ),
                "seeds_passed": per_seed_pass,
                "seeds_total": len(runs),
                "mean_retention": cand_s["mean_retention"],
                "worst_retention": cand_s["worst_retention"],
                "size_vs_single": cand_s["size_vs_single"],
                "margin_over_naive": round(margin, 6),
            }
        by_n[str(n)] = {
            "n_sliders": int(n),
            "summary": agg,
            "delta_vs_per_row_sFP8": delta_vs_per_row,
            "delta_vs_fp32": delta_vs_fp32,
            "success_bar": n4_bar,
            "per_seed": [v7._compact_seed_run(r) for r in runs],
        }
    return {
        "split": split_name,
        "seeds": [int(s) for s in seeds],
        "n_list": [int(n) for n in n_list],
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "by_n": by_n,
    }


def run_iter212_v7_benchmark(
    *,
    n_list: Sequence[int] = (2, 3, 4, 6, 8),
    rep17_n_list: Sequence[int] = (2, 3, 4, 6, 8),
    v42_config: V42Config | None = None,
    group_size: int = 32,
) -> dict[str, Any]:
    """Run full dev / untouched fresh / 17-seed replication toy validation for iter212."""
    from merging import v7

    sp = v7.ToySpec()
    cfg = V42Config() if v42_config is None else v42_config
    assert_not_killed("iter212", config=cfg)

    t0 = time.perf_counter()
    splits = {
        "dev": _run_iter212_split("dev", v7.DEV_SEEDS, n_list, spec=sp, v42_config=cfg, group_size=group_size),
        "fresh": _run_iter212_split("fresh", v7.FRESH_SEEDS, n_list, spec=sp, v42_config=cfg, group_size=group_size),
        "replicate17": _run_iter212_split(
            "replicate17", v7.REPLICATION_17_SEEDS, rep17_n_list, spec=sp, v42_config=cfg, group_size=group_size
        ),
    }

    fresh_by_n = splits["fresh"]["by_n"]
    rep_by_n = splits["replicate17"]["by_n"]
    fresh_n4_bar = fresh_by_n.get("4", {}).get("success_bar", {})
    fresh_pr_mean = [fresh_by_n[str(n)]["delta_vs_per_row_sFP8"]["mean_retention"] for n in n_list if str(n) in fresh_by_n]
    fresh_pr_worst = [fresh_by_n[str(n)]["delta_vs_per_row_sFP8"]["worst_retention"] for n in n_list if str(n) in fresh_by_n]
    rep_pr_mean = [rep_by_n[str(n)]["delta_vs_per_row_sFP8"]["mean_retention"] for n in rep17_n_list if str(n) in rep_by_n]
    rep_pr_worst = [rep_by_n[str(n)]["delta_vs_per_row_sFP8"]["worst_retention"] for n in rep17_n_list if str(n) in rep_by_n]
    ratios = [fresh_by_n[str(n)]["summary"]["candidate"]["compression_ratio"] for n in n_list if str(n) in fresh_by_n]

    avg_fresh_mean = sum(fresh_pr_mean) / max(1, len(fresh_pr_mean))
    avg_fresh_worst = sum(fresh_pr_worst) / max(1, len(fresh_pr_worst))
    avg_rep_mean = sum(rep_pr_mean) / max(1, len(rep_pr_mean))
    avg_rep_worst = sum(rep_pr_worst) / max(1, len(rep_pr_worst))
    avg_ratio = sum(ratios) / max(1, len(ratios))

    if (
        bool(fresh_n4_bar.get("passed", True))
        and avg_fresh_mean >= 0.001
        and avg_fresh_worst >= 0.001
        and avg_rep_mean >= 0.001
        and avg_rep_worst >= 0.001
        and avg_ratio <= 0.36
    ):
        verdict = "KEEP"
    elif avg_rep_mean > 0.0 and avg_rep_worst > 0.0:
        verdict = "REFINE"
    else:
        verdict = "KILL"

    failure_cases: list[str] = []
    for n in n_list:
        ns = str(n)
        if ns in fresh_by_n:
            d_pr = fresh_by_n[ns]["delta_vs_per_row_sFP8"]
            d_32 = fresh_by_n[ns]["delta_vs_fp32"]
            c = fresh_by_n[ns]["summary"]["candidate"]
            p = fresh_by_n[ns]["summary"]["v42_sFP8_per_row"]
            failure_cases.append(
                f"Fresh N={n}: iter212_sFP8 mean={c['mean_retention']:.4f} ({d_pr['mean_retention']:+.4f} vs per_row {p['mean_retention']:.4f}, "
                f"{d_32['mean_retention']:+.4f} vs FP32), worst={c['worst_retention']:.4f} ({d_pr['worst_retention']:+.4f} vs per_row), "
                f"ratio={c['compression_ratio']:.3f}x"
            )

    payload: dict[str, Any] = {
        "schema": "particle-slider-merging-v7-toy-v1",
        "iteration": "iter212",
        "suite": "toy",
        "procedure_version": "v4.2+iter212",
        "candidate_id": "iter212_fp8_refit_and_group_scale",
        "method": "iter212_fp8_refit_and_group_scale",
        "control_id": "naive_weight_averaging",
        "baseline_id": "v4.2_scaled_fp8_per_row",
        "hypothesis": (
            "Groupwise scaled FP8 (group_size=32 along last dim) + post-quantization anchored ridge "
            "refit on quantized front-end features H_j_q + lossless up/reduce diagonal equilibration "
            "+ 2-stage up compensation closes the scaled-FP8 drop while maintaining ~0.28-0.33x FP32 storage."
        ),
        "verdict": verdict,
        "verdict_metrics": {
            "avg_fresh_mean_delta_vs_per_row": round(avg_fresh_mean, 6),
            "avg_fresh_worst_delta_vs_per_row": round(avg_fresh_worst, 6),
            "avg_rep17_mean_delta_vs_per_row": round(avg_rep_mean, 6),
            "avg_rep17_worst_delta_vs_per_row": round(avg_rep_worst, 6),
            "avg_fresh_compression_ratio": round(avg_ratio, 6),
        },
        "spec": asdict(sp),
        "v42_config": cfg.to_dict(),
        "iter212_config": {
            "group_size": int(group_size),
            "min_elements": 64,
            "keep_1d_fp32": True,
            "enable_refit": True,
            "enable_equilibration": True,
            "enable_stage2_up_refit": True,
        },
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
        "splits": splits,
        "failure_cases": failure_cases,
        "next_hypotheses": [
            "Graduate iter212 to real 224-branch Anima N=10 GPU validation via iter210_v42_assembled.py --candidate iter212 (and --candidate iter213_combined) targeting the b217 -0.0582 scaled-FP8 drop."
        ],
    }
    assert_finite_json(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run frozen v7 CPU toy validation for iter212.")
    parser.add_argument("--n-list", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--rep17-n-list", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    payload = run_iter212_v7_benchmark(
        n_list=args.n_list,
        rep17_n_list=args.rep17_n_list,
        group_size=args.group_size,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(f"Wrote {args.out} ({len(text.encode('utf-8'))} bytes, verdict={payload['verdict']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
