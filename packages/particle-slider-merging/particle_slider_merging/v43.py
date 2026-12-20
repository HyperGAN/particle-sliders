"""Procedure v4.3: Strict N<=3 v4.2 delegation + N>=4 minimax ridge-CV, 3-way FP8 gate, and OOF full-space FP8 guard.

Self-contained production implementation built exclusively on ``particle_slider_merging``
(zero imports from ``merging.*``; keeps ``v42.py`` untouched for backwards compatibility):

- **Small-N (``N <= 3`` or ``exact_union=True``)**:
  - ``fit_branch_v43`` delegates directly to ``fit_branch_v42`` (exact Procedure v4.2).
  - ``roundtrip_branch_v43`` delegates directly to standard ``per_row`` scaled FP8.
  - ``fp8_guarded_repair_score_v43`` returns pure FP32 ``worst_score`` immediately.
- **Large-N (``N >= 4``)**:
  - ``fit_branch_v43`` runs 3-fold leak-free strided-Gram ridge CV (with conservative
    ``ridge >= 1e-3`` tie-breaking within ``tol=1e-3`` to protect unseen audit draws),
    2-pass minimax residual-weighted anchoring, and activation-covariance-weighted
    ``up``-SVD, followed by strictly scalar ``alpha`` verification.
  - ``roundtrip_branch_v43`` runs a 100% leak-free ``x_train``-only 3-way FP8 gate
    comparing ``per_row`` vs ``group_32_pure`` (with lossless ``up``/``reduce``
    equilibration) vs ``group_32_refit`` (gated out-of-fold + 5% jitter + relative-move
    trust region).
  - ``fp8_guarded_repair_score_v43`` splits ``x_train`` 80/20 (``x_fit``/``x_oof``),
    fits ``roundtrip_branch_v43`` only on ``x_fit``, and evaluates exact full-space
    retention (via ``G_U = up_q^T up_q``) on ``x_oof`` and deterministic 5% jitter so
    ``worst_first_repair`` upgrades only FP8-fragile compact branches by 1 rung while
    caching finalized full-``x_train`` FP8 branches for passing rungs.

All permanently killed families (weight averaging, global-only mirage refits, shared
``W_d`` basis, weighted/affine refits, plain unconditioned LS, vector alpha, and unscaled
FP8) are strictly forbidden.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .fp8 import (
    FP8_DTYPE,
    FP8_MAX,
    dequantize_scaled_fp8,
    quantize_scaled_fp8,
    roundtrip_branch_scaled_fp8,
)
from .metrics import compute_moments, count_parameters
from .solver import Budget, CompactBlock, CompactBranch, important_units
from .v42 import (
    BranchFitResult,
    KilledFamilyError,
    V42Config,
    _branch_storage_params,
    _hidden_linear_indices,
    _safe_retention,
    _solve_anchored_ridge_tsvd,
    build_attention_codebook,
    fit_branch_v42,
    select_scalar_alpha,
)

DEFAULT_GROUP_SCALE_SUFFIX = ".__fp8_group_scale__"


@dataclass(frozen=True)
class V43Config:
    """Frozen production configuration for Procedure v4.3."""

    v42: V42Config = field(default_factory=V42Config)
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
    # N >= 4 3-way leak-free FP8 gate settings
    fp8_group_pure_margin: float = 2e-4
    fp8_refit_margin_large_n: float = 3e-4
    fp8_val_stride: int = 5
    fp8_jitter_std: float = 0.05
    fp8_max_rel_move_large_n: float = 0.45
    # N >= 4 OOF+jitter exact full-space FP8 repair guard settings (strictly inside x_train)
    oof_guard_val_stride: int = 5
    oof_guard_jitter_std: float = 0.05

    def validate(self) -> None:
        if self.v42.allow_killed_controls:
            raise KilledFamilyError(
                "killed_control_in_v43",
                "Procedure v4.3 forbids v42.allow_killed_controls=True.",
            )
        self.v42.validate()
        if int(self.small_n_max) < 2:
            raise ValueError("small_n_max must be >= 2")
        if not self.large_n_ridge_grid or any(
            not math.isfinite(r) or r <= 0.0 for r in self.large_n_ridge_grid
        ):
            raise ValueError("large_n_ridge_grid values must be finite and > 0")
        if not math.isfinite(self.conservative_ridge_floor) or self.conservative_ridge_floor <= 0.0:
            raise ValueError("conservative_ridge_floor must be finite and > 0")
        if not math.isfinite(self.conservative_ridge_tol) or self.conservative_ridge_tol < 0.0:
            raise ValueError("conservative_ridge_tol must be finite and >= 0")
        if self.n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        if not math.isfinite(self.minimax_gamma) or self.minimax_gamma < 0.0:
            raise ValueError("minimax_gamma must be finite and >= 0")
        if not math.isfinite(self.minimax_max_boost) or self.minimax_max_boost < 1.0:
            raise ValueError("minimax_max_boost must be finite and >= 1.0")
        if not math.isfinite(self.cov_reg_rel) or self.cov_reg_rel <= 0.0:
            raise ValueError("cov_reg_rel must be finite and > 0")
        if self.fp8_val_stride < 2 or self.oof_guard_val_stride < 2:
            raise ValueError("fp8_val_stride and oof_guard_val_stride must be >= 2")
        if not math.isfinite(self.fp8_jitter_std) or self.fp8_jitter_std < 0.0:
            raise ValueError("fp8_jitter_std must be finite and >= 0")
        if not math.isfinite(self.oof_guard_jitter_std) or self.oof_guard_jitter_std < 0.0:
            raise ValueError("oof_guard_jitter_std must be finite and >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_configs(config: V43Config | V42Config | None) -> tuple[V43Config, V42Config]:
    if config is None:
        v43_cfg = V43Config()
    elif isinstance(config, V43Config):
        v43_cfg = config
    elif isinstance(config, V42Config):
        v43_cfg = V43Config(v42=config)
    else:
        raise TypeError(f"Expected V43Config, V42Config, or None, got {type(config).__name__}")
    v43_cfg.validate()
    return v43_cfg, v43_cfg.v42


# ---------------------------------------------------------------------------
# Groupwise scaled FP8 storage (strictly scaled float8_e4m3fn + FP32 group scales)
# ---------------------------------------------------------------------------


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
    """Quantize tensors into groupwise scaled ``float8_e4m3fn`` + FP32 scales along last dim.

    Strictly forbids unscaled FP8 (raises ``KilledFamilyError('unscaled_fp8', ...)``).
    """
    if not scaled or (
        mode is not None and str(mode).strip().lower() in ("unscaled", "unscaled_control")
    ):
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
            amax = grouped.abs().amax(dim=-1)
            scale_2d = torch.where(amax > 0.0, amax / FP8_MAX, torch.ones_like(amax)).float()

            q_grouped = (grouped / scale_2d.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
            q_tensor = q_grouped.reshape(n_rows, pad_l)[:, :last_dim].reshape_as(x).contiguous()
            scale_shape = tuple(x.shape[:-1]) + (n_groups,)
            scale = scale_2d.reshape(scale_shape).contiguous()

            dq_grouped = q_grouped.float() * scale_2d.unsqueeze(-1)
            dq = dq_grouped.reshape(n_rows, pad_l)[:, :last_dim].reshape_as(x)

            tensors[key] = q_tensor
            scales[key] = scale
            fp8_total_bytes += (
                numel * q_tensor.element_size() + int(scale.numel()) * scale.element_size()
            )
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


# ---------------------------------------------------------------------------
# Sufficient-statistics 3-fold CV, minimax anchored ridge, and cov-weighted up-SVD
# ---------------------------------------------------------------------------

_GramTuple = tuple[
    torch.Tensor,        # G_ens: (Nr, Nr)
    torch.Tensor,        # C_ens: (Nr, q)
    float,               # E_ens
    list[torch.Tensor],  # G_blk[j]: (r, r)
    list[torch.Tensor],  # C_blk[j]: (r, q)
    list[float],         # E_blk[j]
]


def _build_strided_fold_grams(
    f_parts: Sequence[torch.Tensor],
    t_parts: Sequence[torch.Tensor],
    n_folds: int,
) -> tuple[list[_GramTuple], _GramTuple]:
    n = len(f_parts)
    rank = int(f_parts[0].shape[1])
    b_rows = int(f_parts[0].shape[0])
    f_all = torch.cat(list(f_parts), dim=-1)
    t_ens = torch.stack(list(t_parts), dim=0).sum(0)

    eff_folds = min(int(n_folds), b_rows)
    idx = torch.arange(b_rows, device=f_all.device)
    folds: list[_GramTuple] = []
    for k in range(eff_folds):
        mask = (idx % eff_folds) == k
        if not bool(mask.any()):
            continue
        fa = f_all[mask]
        te = t_ens[mask]
        g_ens = fa.T @ fa
        c_ens = fa.T @ te
        e_ens = float(te.square().sum().item())
        g_blk = [g_ens[j * rank : (j + 1) * rank, j * rank : (j + 1) * rank] for j in range(n)]
        c_blk = [f_parts[j][mask].T @ t_parts[j][mask] for j in range(n)]
        e_blk = [float(t_parts[j][mask].square().sum().item()) for j in range(n)]
        folds.append((g_ens, c_ens, e_ens, g_blk, c_blk, e_blk))

    tot_g_ens = sum(f[0] for f in folds)
    tot_c_ens = sum(f[1] for f in folds)
    tot_e_ens = float(sum(f[2] for f in folds))
    tot_g_blk = [sum(f[3][j] for f in folds) for j in range(n)]
    tot_c_blk = [sum(f[4][j] for f in folds) for j in range(n)]
    tot_e_blk = [float(sum(f[5][j] for f in folds)) for j in range(n)]
    total: _GramTuple = (tot_g_ens, tot_c_ens, tot_e_ens, tot_g_blk, tot_c_blk, tot_e_blk)
    return folds, total


def _subtract_grams(total: _GramTuple, fold: _GramTuple) -> _GramTuple:
    return (
        total[0] - fold[0],
        total[1] - fold[1],
        max(0.0, total[2] - fold[2]),
        [t - f for t, f in zip(total[3], fold[3], strict=True)],
        [t - f for t, f in zip(total[4], fold[4], strict=True)],
        [max(0.0, t - f) for t, f in zip(total[5], fold[5], strict=True)],
    )


def _decompose_anchored_normal_eqs(
    grams: _GramTuple,
    prior: torch.Tensor,
    cfg: V42Config,
    anchor_mults: Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    g_ens, c_ens, e_ens, g_blk, c_blk, e_blk = grams
    nr, q_dim = prior.shape
    n = len(g_blk)
    rank = nr // n
    prior_parts = prior.split(rank, dim=0)

    h_mat = torch.zeros((nr, nr), dtype=torch.float64, device=prior.device)
    g_mat = torch.zeros((nr, q_dim), dtype=torch.float64, device=prior.device)

    if e_ens > 0.0 and cfg.ensemble_weight > 0.0:
        a_ens = float(cfg.ensemble_weight) / (e_ens + float(cfg.energy_eps))
        rhs_ens = (c_ens - g_ens @ prior) if cfg.prior_shrinkage else c_ens
        h_mat = h_mat + a_ens * g_ens
        g_mat = g_mat + a_ens * rhs_ens

    for j in range(n):
        ej = e_blk[j]
        if ej <= 0.0:
            continue
        aj = float(cfg.anchor_weight) * float(anchor_mults[j]) / (ej + float(cfg.energy_eps))
        sl = slice(j * rank, (j + 1) * rank)
        rhs_j = (c_blk[j] - g_blk[j] @ prior_parts[j]) if cfg.prior_shrinkage else c_blk[j]
        h_mat[sl, sl] = h_mat[sl, sl] + aj * g_blk[j]
        g_mat[sl, :] = g_mat[sl, :] + aj * rhs_j

    h_mat = 0.5 * (h_mat + h_mat.T)
    diag = h_mat.diagonal()
    if float(diag.max().item()) <= 0.0:
        return None

    inv_sqrt = diag.clamp_min(1e-18).rsqrt()
    h_norm = (inv_sqrt[:, None] * h_mat) * inv_sqrt[None, :]
    h_norm = 0.5 * (h_norm + h_norm.T)
    eigvals, eigvecs = torch.linalg.eigh(h_norm)
    proj_rhs = eigvecs.T @ (inv_sqrt[:, None] * g_mat)
    return eigvals, eigvecs, inv_sqrt, proj_rhs


def _solve_from_eig(
    eig_bundle: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    prior: torch.Tensor,
    ridge: float,
    tsvd_rtol: float,
    *,
    prior_shrinkage: bool = True,
) -> tuple[torch.Tensor, float, int]:
    if eig_bundle is None:
        return prior.clone(), 1.0, int(prior.shape[0])
    eigvals, eigvecs, inv_sqrt, proj_rhs = eig_bundle
    max_eig = float(eigvals.max().clamp_min(1e-18).item())
    keep = eigvals >= float(tsvd_rtol) * max_eig
    truncated = int((~keep).sum().item())
    if not bool(keep.any()):
        return prior.clone(), float("inf"), truncated
    damped = eigvals + float(ridge)
    inv_eigs = torch.where(keep, 1.0 / damped.clamp_min(1e-18), torch.zeros_like(eigvals))
    min_kept = float(eigvals[keep].min().item())
    cond_eff = float((max_eig + ridge) / max(min_kept + ridge, 1e-18))
    sol_norm = eigvecs @ (inv_eigs[:, None] * proj_rhs)
    delta_w = inv_sqrt[:, None] * sol_norm
    fit = (prior + delta_w) if prior_shrinkage else delta_w
    return fit, cond_eff, truncated


def _factor_up_projection_cov_weighted(
    fit: torch.Tensor,
    g_blk: Sequence[torch.Tensor],
    e_blk: Sequence[float],
    up_rank: int,
    rank: int,
    *,
    slider_weights: Sequence[float] | None = None,
    use_cov: bool = True,
    cov_reg_rel: float = 1e-5,
    energy_eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-k factor ``fit.T`` minimizing exact activation-covariance-weighted error."""
    mat = fit.T  # (q, N*r) FP64
    q_dim, nr = mat.shape
    k = min(int(up_rank), q_dim, nr)
    n = len(g_blk)
    sw = [1.0] * n if slider_weights is None else [float(v) for v in slider_weights]

    if k == min(q_dim, nr):
        u, s, vh = torch.linalg.svd(mat, full_matrices=False)
        return u[:, :k] * s[:k], vh[:k]

    if not use_cov:
        scales = []
        for j in range(n):
            f_en = float(torch.trace(g_blk[j]).item())
            t_en = float(e_blk[j])
            c = math.sqrt(sw[j] * (f_en + energy_eps) / (t_en + energy_eps))
            c = max(1e-6, min(1e6, c))
            scales.append(torch.full((rank,), c, dtype=torch.float64, device=mat.device))
        col_scale = torch.cat(scales, dim=0)
        u, s, vh = torch.linalg.svd(mat * col_scale[None, :], full_matrices=False)
        a_hat = u[:, :k] * s[:k]
        b_hat = vh[:k] / col_scale[None, :]
        qb, rb = torch.linalg.qr(b_hat.T, mode="reduced")
        return a_hat @ rb.T, qb.T

    eye_r = torch.eye(rank, dtype=torch.float64, device=mat.device)
    c_invs: list[torch.Tensor] = []
    scaled_blocks: list[torch.Tensor] = []
    for j in range(n):
        gj = g_blk[j] * (sw[j] / (float(e_blk[j]) + energy_eps))
        gj = 0.5 * (gj + gj.T)
        tr = float(torch.trace(gj).item()) / max(1, rank)
        reg = max(float(cov_reg_rel) * tr, 1e-12)
        ev, evec = torch.linalg.eigh(gj + reg * eye_r)
        ev = ev.clamp_min(1e-12)
        cj = (evec * ev.sqrt()) @ evec.T
        cj_inv = (evec * ev.rsqrt()) @ evec.T
        c_invs.append(cj_inv)
        scaled_blocks.append(mat[:, j * rank : (j + 1) * rank] @ cj)

    u, s, vh = torch.linalg.svd(torch.cat(scaled_blocks, dim=1), full_matrices=False)
    a_hat = u[:, :k] * s[:k]
    vh_k = vh[:k]
    b_hat = torch.cat(
        [vh_k[:, j * rank : (j + 1) * rank] @ c_invs[j] for j in range(n)],
        dim=1,
    )
    qb, rb = torch.linalg.qr(b_hat.T, mode="reduced")
    return a_hat @ rb.T, qb.T


def _val_moments_from_grams(
    refit_q: torch.Tensor,
    fold: _GramTuple,
    rank: int,
) -> tuple[tuple[float, float, float], list[tuple[float, float, float]]]:
    g_ens, c_ens, e_ens, g_blk, c_blk, e_blk = fold
    w = refit_q.T
    p_ens = float((w * (g_ens @ w)).sum().item())
    x_ens = float((w * c_ens).sum().item())
    blk_moms: list[tuple[float, float, float]] = []
    for j in range(len(g_blk)):
        wj = w[j * rank : (j + 1) * rank]
        pj = float((wj * (g_blk[j] @ wj)).sum().item())
        xj = float((wj * c_blk[j]).sum().item())
        blk_moms.append((pj, xj, e_blk[j]))
    return (p_ens, x_ens, e_ens), blk_moms


def _eval_fold_cv_option(
    folds: Sequence[_GramTuple],
    tr_folds: Sequence[_GramTuple],
    prior: torch.Tensor,
    cfg: V42Config,
    amults: Sequence[float],
    smults: Sequence[float],
    ridge_grid: Sequence[float],
    k_up: int,
    rank: int,
    *,
    use_cov: bool,
    v43_cfg: V43Config,
) -> tuple[
    list[tuple[float, float, float, float, list[float]]],
    tuple[float, float, float, float, list[float]],
]:
    n = len(amults)
    eigs = [_decompose_anchored_normal_eqs(tf, prior, cfg, amults) for tf in tr_folds]
    items: list[tuple[float, float, float, float, list[float]]] = []
    for rv in ridge_grid:
        tot_pe = tot_xe = tot_ee = 0.0
        tot_blk = [[0.0, 0.0, 0.0] for _ in range(n)]
        for eb, tf, vf in zip(eigs, tr_folds, folds, strict=True):
            ft, _, _ = _solve_from_eig(
                eb, prior, rv, cfg.tsvd_rtol, prior_shrinkage=cfg.prior_shrinkage
            )
            ld, rd = _factor_up_projection_cov_weighted(
                ft,
                tf[3],
                tf[5],
                k_up,
                rank,
                slider_weights=smults,
                use_cov=use_cov and cfg.balance_up_svd,
                cov_reg_rel=v43_cfg.cov_reg_rel,
                energy_eps=cfg.energy_eps,
            )
            em, bms = _val_moments_from_grams(ld @ rd, vf, rank)
            tot_pe += em[0]
            tot_xe += em[1]
            tot_ee += em[2]
            for j, (pj, xj, ej) in enumerate(bms):
                tot_blk[j][0] += pj
                tot_blk[j][1] += xj
                tot_blk[j][2] += ej

        ens_r = 1.0 - (tot_pe - 2.0 * tot_xe + tot_ee) / tot_ee if tot_ee > 0.0 else 1.0
        blks = [1.0 - (p - 2.0 * x + e) / e if e > 0.0 else 1.0 for p, x, e in tot_blk]
        worst_b = min(ens_r, min(blks))
        mean_b = sum(blks) / len(blks)
        score = (
            worst_b
            + float(v43_cfg.mean_tiebreak_weight) * mean_b
            + float(v43_cfg.ens_tiebreak_weight) * ens_r
        )
        items.append((score, worst_b, float(rv), ens_r, blks))

    best_item = max(items, key=lambda x: x[0])
    floor_r = float(v43_cfg.conservative_ridge_floor)
    tol = float(v43_cfg.conservative_ridge_tol)
    if best_item[2] < floor_r - 1e-12:
        cons_candidates = [it for it in items if it[2] >= floor_r - 1e-12]
        if cons_candidates:
            best_cons = max(cons_candidates, key=lambda x: x[0])
            if best_item[0] - best_cons[0] <= tol:
                best_item = best_cons
    return items, best_item


# ---------------------------------------------------------------------------
# Core branch fitting API: fit_branch_v43 & fit_branch_v43_from_x
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_branch_v43(
    sources: Sequence[nn.Module],
    down_inputs: Sequence[torch.Tensor] | torch.Tensor,
    targets: Sequence[torch.Tensor] | None = None,
    *,
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
    codebook: torch.Tensor | None = None,
    budget: Budget | None,
    held_down_inputs: Sequence[torch.Tensor] | torch.Tensor | None = None,
    held_targets: Sequence[torch.Tensor] | None = None,
    config: V43Config | V42Config | None = None,
    rung_name: str = "v43",
    exact_union: bool = False,
) -> BranchFitResult:
    """Fit one merged CompactBranch using Procedure v4.3 directly from ``down_inputs``.

    Supports both ``Sequence[Tensor]`` and stacked 3D ``Tensor(N, rows, rank)`` for
    ``down_inputs`` / ``held_down_inputs`` (100% compatible with ``solver.fit_branch``
    and Anima ``particle_merge.py``).

    - ``len(sources) <= 3`` or ``exact_union=True``: delegates directly to ``fit_branch_v42``.
    - ``len(sources) >= 4``: runs 3-fold leak-free strided-Gram ridge CV (conservative
      ``ridge >= 1e-3`` tie-break within ``1e-3``) + 2-pass minimax residual anchoring
      + activation-covariance-weighted ``up``-SVD + strictly scalar ``alpha`` check.
    """
    v43_cfg, cfg = _resolve_configs(config)

    n = len(sources)
    if n < 2:
        raise ValueError("Procedure v4.3 requires at least 2 source sliders")
    if len(down_inputs) != n or len(clouds) != n:
        raise ValueError("sources, down_inputs, and clouds must have equal length")
    if weights is None:
        w_list = [1.0] * n
    else:
        if len(weights) != n:
            raise ValueError("weights length must match sources length")
        w_list = [float(w) for w in weights]
        if any(not math.isfinite(w) for w in w_list):
            raise ValueError("weights must be finite numbers")

    if exact_union or n <= int(v43_cfg.small_n_max):
        if not exact_union and budget is None:
            raise ValueError("budget is required when exact_union=False")
        eff_budget = Budget(1, 1, 1, 1) if budget is None else budget
        return fit_branch_v42(
            sources,
            down_inputs,
            targets,
            clouds=clouds,
            weights=w_list,
            codebook=codebook,
            budget=eff_budget,
            held_down_inputs=held_down_inputs,
            held_targets=held_targets,
            config=cfg,
            rung_name=rung_name,
            exact_union=exact_union,
        )

    if budget is None:
        raise ValueError("budget is required when exact_union=False")

    device = down_inputs[0].device
    rank, d_in = sources[0].down.weight.shape
    d_out = sources[0].up.weight.shape[0]
    latent = int(clouds[0].shape[1])
    single_params = int(round(sum(count_parameters(s) for s in sources) / n))
    summed_params = sum(count_parameters(s) for s in sources)

    first_linears = _hidden_linear_indices(sources[0].routed.net)
    hidden_layers = len(first_linears) - 1
    native_hidden = int(sources[0].routed.net[first_linears[0]].out_features)
    total_particles = sum(int(c.shape[0]) for c in clouds)

    eff_budget = Budget(
        particles=min(max(1, int(budget.particles)), total_particles),
        hidden=min(max(1, int(budget.hidden)), native_hidden),
        down=min(max(1, int(budget.down)), rank),
        up=min(max(1, int(budget.up)), d_out, n * rank),
    )

    downs_dev = [u.detach().to(device=device, dtype=torch.float32) for u in down_inputs]
    clouds_dev = [c.detach().to(device=device, dtype=torch.float32) for c in clouds]

    if codebook is None:
        book = build_attention_codebook(
            sources,
            clouds_dev,
            downs_dev,
            eff_budget.particles,
            normalize_mass=cfg.normalize_attention_mass,
        )
    else:
        book = codebook.detach().to(device=device, dtype=torch.float32)

    blocks: list[CompactBlock] = []
    bases: list[torch.Tensor] = []
    for source, cloud, u_train in zip(sources, clouds_dev, downs_dev, strict=True):
        s_rank, s_in = source.down.weight.shape
        if s_rank != rank or s_in != d_in:
            raise ValueError("All source branches must share down-projection geometry")
        block = CompactBlock(
            d_in,
            rank,
            latent,
            deepcopy(source.routed.router),
            eff_budget,
            hidden_layers=hidden_layers,
            own_particles=None,
        ).to(device=device, dtype=torch.float32)

        w_d = source.down.weight.detach().to(device=device, dtype=torch.float32)
        if eff_budget.down == rank:
            basis = torch.eye(rank, device=device, dtype=torch.float32)
            block.down.weight.copy_(w_d)
        else:
            u_svd, s_svd, vh_svd = torch.linalg.svd(w_d, full_matrices=False)
            basis = u_svd[:, : eff_budget.down].contiguous()
            block.down.weight.copy_(s_svd[: eff_budget.down, None] * vh_svd[: eff_budget.down])
        block.expand.weight.copy_(basis)

        keep = important_units(
            source,
            u_train,
            cloud,
            eff_budget.hidden,
            probe_cap=cfg.probe_cap,
        )
        src_linears = _hidden_linear_indices(source.routed.net)
        dst_linears = _hidden_linear_indices(block.net)
        previous = torch.arange(rank + latent, device=device)
        out_indices = torch.arange(rank, device=device)
        for src_idx, dst_idx, selected in zip(
            src_linears, dst_linears, [*keep, out_indices], strict=True
        ):
            old_l = source.routed.net[src_idx]
            new_l = block.net[dst_idx]
            new_l.weight.copy_(
                old_l.weight.detach().to(device=device, dtype=torch.float32)[selected][:, previous]
            )
            if old_l.bias is not None and new_l.bias is not None:
                new_l.bias.copy_(
                    old_l.bias.detach().to(device=device, dtype=torch.float32)[selected]
                )
            previous = selected

        blocks.append(block)
        bases.append(basis)

    up_cat = torch.cat(
        [
            src.up.weight.detach().to(device=device, dtype=torch.float32) * w
            for src, w in zip(sources, w_list, strict=True)
        ],
        dim=1,
    )
    q_mat, r_mat = torch.linalg.qr(up_cat, mode="reduced")
    q_dim = int(r_mat.shape[0])
    k_up = min(eff_budget.up, q_dim, int(r_mat.shape[1]))
    branch = CompactBranch(blocks, d_out, rank, k_up, particles=book).to(
        device=device, dtype=torch.float32
    )
    r_parts = r_mat.split(rank, dim=1)

    def _compute_targets_q(
        u_list: Sequence[torch.Tensor],
        explicit_targets: Sequence[torch.Tensor] | None,
    ) -> list[torch.Tensor]:
        if explicit_targets is not None:
            q_d = q_mat.double()
            return [
                t.detach().to(device=device, dtype=torch.float64) @ q_d for t in explicit_targets
            ]
        return [
            src.routed(u, cloud).double() @ rp.double().T
            for src, u, cloud, rp in zip(sources, u_list, clouds_dev, r_parts, strict=True)
        ]

    def _compute_block_features(u_list: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        feats: list[torch.Tensor] = []
        for block, u, basis in zip(branch.blocks, u_list, bases, strict=True):
            u_proj = u if eff_budget.down == rank else (u @ basis) @ basis.T
            feats.append(block.features(u_proj, book).double())
        return feats

    train_t_parts = _compute_targets_q(downs_dev, targets)
    train_t_ens = torch.stack(train_t_parts, dim=0).sum(0)
    train_f_parts = _compute_block_features(downs_dev)
    prior = r_mat.T.double()

    b_rows = int(downs_dev[0].shape[0])
    use_cv = b_rows >= max(6, v43_cfg.n_folds * 2)
    ones = [1.0] * n
    v42_default_ridge = (
        float(cfg.ridge) if cfg.ridge > 0.0 else float(v43_cfg.conservative_ridge_floor)
    )
    best_ridge = v42_default_ridge
    best_mults = ones

    folds, total_grams = _build_strided_fold_grams(
        train_f_parts,
        train_t_parts,
        v43_cfg.n_folds if use_cv else 1,
    )

    if use_cv and len(folds) >= 2:
        tr_folds = [_subtract_grams(total_grams, fld) for fld in folds]
        large_grid = sorted(
            {float(r) for r in v43_cfg.large_n_ridge_grid if r > 0.0}
            | ({v42_default_ridge} if v42_default_ridge > 0.0 else set())
        )
        p1_items, p1_best = _eval_fold_cv_option(
            folds,
            tr_folds,
            prior,
            cfg,
            ones,
            ones,
            large_grid,
            k_up,
            rank,
            use_cov=True,
            v43_cfg=v43_cfg,
        )
        def_items = [it for it in p1_items if abs(it[2] - v42_default_ridge) <= 1e-12]
        if def_items and p1_best[0] < def_items[0][0] + float(v43_cfg.min_gain_to_switch):
            p1_best = def_items[0]

        best_ridge = p1_best[2]
        best_mults = ones

        errs = [max(1e-4, 1.0 - b) for b in p1_best[4]]
        mean_err = sum(errs) / len(errs)
        mults = [
            min(
                float(v43_cfg.minimax_max_boost),
                max(1.0, (e / mean_err) ** float(v43_cfg.minimax_gamma)),
            )
            for e in errs
        ]
        if max(mults) > 1.05:
            _, p2_best = _eval_fold_cv_option(
                folds,
                tr_folds,
                prior,
                cfg,
                mults,
                mults,
                large_grid,
                k_up,
                rank,
                use_cov=True,
                v43_cfg=v43_cfg,
            )
            if p2_best[0] > p1_best[0] + float(v43_cfg.min_gain_to_switch):
                best_ridge = p2_best[2]
                best_mults = mults

    eig_full = _decompose_anchored_normal_eqs(total_grams, prior, cfg, best_mults)
    fit_full, cond_eff, truncated_eigs = _solve_from_eig(
        eig_full, prior, best_ridge, cfg.tsvd_rtol, prior_shrinkage=cfg.prior_shrinkage
    )
    left_d, reduce_d = _factor_up_projection_cov_weighted(
        fit_full,
        total_grams[3],
        total_grams[5],
        k_up,
        rank,
        slider_weights=best_mults,
        use_cov=cfg.balance_up_svd,
        cov_reg_rel=v43_cfg.cov_reg_rel,
        energy_eps=cfg.energy_eps,
    )

    branch.reduce.weight.copy_(reduce_d.float())
    branch.up.weight.copy_((q_mat.double() @ left_d).float())
    refit_q = left_d @ reduce_d

    if not cfg.alpha_check or cfg.alpha_mode == "none":
        alpha = 1.0
    else:
        tr_actual = [
            fj @ wj.T for fj, wj in zip(train_f_parts, refit_q.split(rank, dim=1), strict=True)
        ]
        tr_ens_mom = compute_moments(sum(tr_actual), train_t_ens)
        tr_blk_moms = [
            compute_moments(a, b) for a, b in zip(tr_actual, train_t_parts, strict=True)
        ]
        alpha = select_scalar_alpha(
            tr_ens_mom,
            tr_blk_moms,
            grid=cfg.alpha_grid,
            min_gain=cfg.alpha_min_gain,
            alpha_mode=cfg.alpha_mode,
            objective=cfg.alpha_objective,
        )
    if alpha != 1.0:
        branch.up.weight.mul_(alpha)
        refit_q = refit_q * alpha

    if held_down_inputs is not None:
        eval_downs = [
            u.detach().to(device=device, dtype=torch.float32) for u in held_down_inputs
        ]
        eval_t_parts = _compute_targets_q(eval_downs, held_targets)
        eval_f_parts = _compute_block_features(eval_downs)
    else:
        eval_t_parts = train_t_parts
        eval_f_parts = train_f_parts

    eval_actual = [
        fj @ wj.T for fj, wj in zip(eval_f_parts, refit_q.split(rank, dim=1), strict=True)
    ]
    ens_moments = compute_moments(sum(eval_actual), sum(eval_t_parts))
    blk_moments = [compute_moments(a, b) for a, b in zip(eval_actual, eval_t_parts, strict=True)]

    ens_ret = _safe_retention(ens_moments, 1.0)
    blk_rets = [_safe_retention(m, 1.0) for m in blk_moments]
    min_blk = float(min(blk_rets))
    mean_blk = float(sum(blk_rets) / len(blk_rets))
    worst_score = float(min(ens_ret, min_blk))

    merged_params = _branch_storage_params(branch)
    return BranchFitResult(
        branch=branch,
        codebook=book,
        budget=eff_budget,
        alpha=float(alpha),
        ensemble_moments=ens_moments,
        block_moments=blk_moments,
        ensemble_retention=ens_ret,
        block_retentions=blk_rets,
        min_block_retention=min_blk,
        mean_block_retention=mean_blk,
        worst_score=worst_score,
        param_count=merged_params,
        single_param_count=single_params,
        summed_singles_param_count=summed_params,
        size_vs_single=float(merged_params / max(single_params, 1)),
        size_vs_summed=float(merged_params / max(summed_params, 1)),
        condition_number=float(cond_eff),
        truncated_eigs=int(truncated_eigs),
        rung_name=rung_name,
        exact_union=False,
    )


@torch.no_grad()
def fit_branch_v43_from_x(
    sources: Sequence[nn.Module],
    x_train: torch.Tensor,
    x_held: torch.Tensor | None = None,
    *,
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
    codebook: torch.Tensor | None = None,
    budget: Budget | None,
    config: V43Config | V42Config | None = None,
    rung_name: str = "v43",
    exact_union: bool = False,
) -> BranchFitResult:
    """Project raw activations ``x_train`` / ``x_held`` through ``source.down`` and run ``fit_branch_v43``."""
    x_tr = x_train.detach().float()
    train_downs = [src.down(x_tr) for src in sources]
    held_downs = None
    if x_held is not None:
        x_he = x_held.detach().float()
        held_downs = [src.down(x_he) for src in sources]
    return fit_branch_v43(
        sources,
        train_downs,
        None,
        clouds=clouds,
        weights=weights,
        codebook=codebook,
        budget=budget,
        held_down_inputs=held_downs,
        held_targets=None,
        config=config,
        rung_name=rung_name,
        exact_union=exact_union,
    )


# ---------------------------------------------------------------------------
# Leak-free 3-way scaled FP8 gate & exact full-space OOF+jitter repair guard
# ---------------------------------------------------------------------------


def _equilibrate_up_reduce(
    up_d: torch.Tensor,
    red_d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    col_amax = up_d.abs().amax(dim=0)
    col_scale = torch.where(col_amax > 1e-12, col_amax, torch.ones_like(col_amax))
    return up_d / col_scale[None, :], red_d * col_scale[:, None]


def _refit_left_given_reduce(
    reduce_d: torch.Tensor,
    f_parts: Sequence[torch.Tensor],
    t_ens: torch.Tensor,
    t_parts: Sequence[torch.Tensor],
    prior_left: torch.Tensor,
    cfg: V42Config,
) -> torch.Tensor:
    k_up = int(reduce_d.shape[0])
    rank = int(f_parts[0].shape[1])
    red_parts = reduce_d.split(rank, dim=1)
    z_parts = [fj @ rj.T for fj, rj in zip(f_parts, red_parts, strict=True)]
    z_all = sum(z_parts)
    prior_l = prior_left.T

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

    inv_eigs = torch.where(
        keep, 1.0 / (eigvals + float(cfg.ridge)).clamp_min(1e-18), torch.zeros_like(eigvals)
    )
    delta = inv_sqrt[:, None] * (
        eigvecs @ (inv_eigs[:, None] * (eigvecs.T @ (inv_sqrt[:, None] * g_mat)))
    )
    return ((prior_l + delta) if cfg.prior_shrinkage else delta).T


def _eval_q_predictions(
    h_parts: Sequence[torch.Tensor],
    t_parts: Sequence[torch.Tensor],
    t_ens: torch.Tensor,
    q_mat_d: torch.Tensor,
    up_w: torch.Tensor,
    red_w: torch.Tensor,
    rank: int,
    *,
    mask: torch.Tensor | None = None,
) -> tuple[float, float, float, torch.Tensor, list[torch.Tensor]]:
    left_q = q_mat_d.T @ up_w.double()
    red_parts = red_w.double().split(rank, dim=1)
    if mask is not None:
        pred_parts = [
            (hq[mask] @ rq.T) @ left_q.T for hq, rq in zip(h_parts, red_parts, strict=True)
        ]
        t_p = [tp[mask] for tp in t_parts]
        t_e = t_ens[mask]
    else:
        pred_parts = [(hq @ rq.T) @ left_q.T for hq, rq in zip(h_parts, red_parts, strict=True)]
        t_p = list(t_parts)
        t_e = t_ens
    ens_mom = compute_moments(sum(pred_parts), t_e)
    blk_moms = [compute_moments(p, t) for p, t in zip(pred_parts, t_p, strict=True)]
    ens_r = _safe_retention(ens_mom, 1.0)
    blk_rs = [_safe_retention(m, 1.0) for m in blk_moms]
    min_blk = float(min(blk_rs))
    return float(min(ens_r, min_blk)), float(ens_r), min_blk, ens_mom, blk_moms


def _fit_back_end_fp8(
    hq_parts: Sequence[torch.Tensor],
    t_parts: Sequence[torch.Tensor],
    t_ens: torch.Tensor,
    orig_up_d: torch.Tensor,
    orig_red_d: torch.Tensor,
    q_mat_d: torch.Tensor,
    k_up: int,
    rank: int,
    cfg: V42Config,
    group_size: int,
    min_elements: int,
    keep_1d_fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor, int, int, float]:
    hq_all = torch.cat(list(hq_parts), dim=-1)
    orig_w_q = (q_mat_d.T @ orig_up_d) @ orig_red_d
    prior = orig_w_q.T
    fit, _cond, _trunc = _solve_anchored_ridge_tsvd(hq_all, hq_parts, t_ens, t_parts, prior, cfg)
    g_blk = [hp.T @ hp for hp in hq_parts]
    e_blk = [float(tp.square().sum().item()) for tp in t_parts]
    left_d, red_d = _factor_up_projection_cov_weighted(
        fit,
        g_blk,
        e_blk,
        k_up,
        rank,
        use_cov=cfg.balance_up_svd,
        energy_eps=cfg.energy_eps,
    )
    up_d = q_mat_d @ left_d
    up_bal, red_bal = _equilibrate_up_reduce(up_d, red_d)

    red_payload = quantize_group_scaled_fp8(
        {"reduce.weight": red_bal.float()},
        group_size=group_size,
        min_elements=min_elements,
        keep_1d_fp32=keep_1d_fp32,
        scaled=True,
    )
    red_q = dequantize_group_scaled_fp8(red_payload, target_dtype=torch.float32)["reduce.weight"]

    prior_left = q_mat_d.T @ up_bal
    left_s2 = _refit_left_given_reduce(red_q.double(), hq_parts, t_ens, t_parts, prior_left, cfg)
    up_stage2 = q_mat_d @ left_s2

    up_payload = quantize_group_scaled_fp8(
        {"up.weight": up_stage2.float()},
        group_size=group_size,
        min_elements=min_elements,
        keep_1d_fp32=keep_1d_fp32,
        scaled=True,
    )
    up_q = dequantize_group_scaled_fp8(up_payload, target_dtype=torch.float32)["up.weight"]

    if cfg.alpha_check and cfg.alpha_mode == "scalar":
        _, _, _, ens_m, blk_m = _eval_q_predictions(
            hq_parts, t_parts, t_ens, q_mat_d, up_q, red_q, rank
        )
        alpha = select_scalar_alpha(
            ens_m,
            blk_m,
            grid=cfg.alpha_grid,
            min_gain=cfg.alpha_min_gain,
            alpha_mode=cfg.alpha_mode,
            objective=cfg.alpha_objective,
        )
    else:
        alpha = 1.0
    if alpha != 1.0:
        up_q = up_q * float(alpha)

    back_fp32 = red_payload.stats.raw_fp32_bytes + up_payload.stats.raw_fp32_bytes
    back_fp8 = red_payload.stats.fp8_total_bytes + up_payload.stats.fp8_total_bytes
    return red_q, up_q, int(back_fp32), int(back_fp8), float(alpha)


@torch.no_grad()
def _compute_qr_target_basis(
    sources: Sequence[nn.Module],
    weights: Sequence[float],
    device: torch.device,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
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
    """Exact full-``d_out``-space ``(worst, ens, min_blk)`` retention via ``G_U = up_q^T up_q``."""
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
    red_parts = (
        q_branch.reduce.weight.detach().to(device=device, dtype=torch.float64).split(rank, dim=1)
    )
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


@torch.no_grad()
def roundtrip_branch_v43(
    branch: CompactBranch,
    sources: Sequence[nn.Module],
    x_train: torch.Tensor,
    *,
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float],
    codebook: torch.Tensor | None = None,
    config: V43Config | V42Config | None = None,
    group_size: int = 32,
    min_elements: int = 64,
    keep_1d_fp32: bool = True,
    scaled: bool = True,
) -> tuple[CompactBranch, dict[str, Any]]:
    """Procedure v4.3 scaled FP8 round-trip.

    - ``len(sources) <= 3``: delegates directly to ``per_row`` scaled FP8.
    - ``len(sources) >= 4``: runs 3-way leak-free ``x_train``-only FP8 gate comparing
      ``per_row`` vs ``group_32_pure`` vs OOF+jitter+trust-region-gated ``group_32_refit``.
    """
    if not scaled:
        raise KilledFamilyError(
            "unscaled_fp8",
            "Unscaled FP8 is permanently killed; roundtrip_branch_v43 requires scaled FP8.",
        )
    v43_cfg, cfg = _resolve_configs(config)
    g = int(group_size)
    if g < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size!r}")

    n = len(sources)
    if len(clouds) != n or len(weights) != n:
        raise ValueError("sources, clouds, and weights must have equal length")

    x_tr = x_train.detach().float()
    device = x_tr.device
    b_rows = int(x_tr.shape[0])

    resolved_cb = codebook
    if resolved_cb is None:
        attached = getattr(branch, "_codebook", None)
        if torch.is_tensor(attached):
            resolved_cb = attached
    has_cb = resolved_cb is not None
    cb_dev = resolved_cb.detach().to(device=device, dtype=torch.float32) if has_cb else None

    # Candidate (a): per_row scaled FP8 (used directly for N <= small_n_max)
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
    if has_cb and cb_dev is not None:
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

    pr_fp32_bytes = int(pr_payload.stats.raw_fp32_bytes + pr_cb_fp32)
    pr_fp8_bytes = int(pr_payload.stats.compressed_bytes + pr_cb_fp8)

    if n <= int(v43_cfg.small_n_max):
        compression_ratio = float(pr_fp8_bytes) / max(1, pr_fp32_bytes)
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
            "fp32_bytes": pr_fp32_bytes,
            "fp32_total_bytes": pr_fp32_bytes,
            "fp8_bytes": pr_fp8_bytes,
            "fp8_total_bytes": pr_fp8_bytes,
            "compressed_bytes": pr_fp8_bytes,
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
                "raw_fp32_bytes": pr_fp32_bytes,
                "compressed_bytes": pr_fp8_bytes,
                "fp8_total_bytes": pr_fp8_bytes,
                "compression_ratio": compression_ratio,
                "group_size": g,
                "mode": "per_row",
                "selected_fp8_mode": "per_row",
            },
        }
        if pr_cb is not None:
            meta["codebook"] = pr_cb.detach().clone()
        return pr_branch, meta

    # N >= 4: 3-way leak-free train-set FP8 gate
    rank = int(sources[0].down.weight.shape[0])
    k_up = int(branch.reduce.out_features)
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

    use_oof_gate = b_rows >= max(10, v43_cfg.fp8_val_stride * 2)
    if use_oof_gate:
        val_mask = (torch.arange(b_rows, device=device) % int(v43_cfg.fp8_val_stride)) == 0
        tr_mask = ~val_mask
    else:
        val_mask = None
        tr_mask = None

    pr_h_parts = [blk(x_tr, pr_cb).double() for blk in pr_branch.blocks]
    pr_tr_worst, pr_tr_ens, pr_tr_minblk, _, _ = _eval_q_predictions(
        pr_h_parts, t_parts, t_ens, q_mat_d, pr_branch.up.weight, pr_branch.reduce.weight, rank
    )
    if use_oof_gate:
        pr_va_worst, _, _, _, _ = _eval_q_predictions(
            pr_h_parts,
            t_parts,
            t_ens,
            q_mat_d,
            pr_branch.up.weight,
            pr_branch.reduce.weight,
            rank,
            mask=val_mask,
        )
    else:
        pr_va_worst = pr_tr_worst

    # Shared group-g front-end for Candidate (b) pure & Candidate (c) refit
    grp_branch = deepcopy(branch).to(device=device, dtype=torch.float32)
    full_sd = grp_branch.state_dict()
    front_sd = {k: v for k, v in full_sd.items() if k not in ("reduce.weight", "up.weight")}
    front_payload = quantize_group_scaled_fp8(
        front_sd, group_size=g, min_elements=min_elements, keep_1d_fp32=keep_1d_fp32, scaled=True
    )
    front_deq = dequantize_group_scaled_fp8(front_payload, target_dtype=torch.float32)

    grp_cb: torch.Tensor | None = None
    grp_cb_fp32 = 0
    grp_cb_fp8 = 0
    if has_cb and cb_dev is not None:
        grp_cb_pl = quantize_group_scaled_fp8(
            {"codebook": cb_dev}, group_size=g, min_elements=min_elements, keep_1d_fp32=False, scaled=True
        )
        grp_cb = dequantize_group_scaled_fp8(grp_cb_pl, target_dtype=torch.float32)["codebook"]
        grp_cb_fp32 = grp_cb_pl.stats.raw_fp32_bytes
        grp_cb_fp8 = grp_cb_pl.stats.fp8_total_bytes
        grp_branch.set_particles(grp_cb)

    patched_sd = dict(full_sd)
    patched_sd.update(front_deq)
    grp_branch.load_state_dict(patched_sd, strict=True)
    hq_parts = [blk(x_tr, grp_cb).double() for blk in grp_branch.blocks]

    # Candidate (b): group_g pure + lossless up/reduce equilibration
    orig_up_d = branch.up.weight.detach().to(device=device, dtype=torch.float64)
    orig_red_d = branch.reduce.weight.detach().to(device=device, dtype=torch.float64)
    pure_up_bal, pure_red_bal = _equilibrate_up_reduce(orig_up_d, orig_red_d)
    pure_back_pl = quantize_group_scaled_fp8(
        {"reduce.weight": pure_red_bal.float(), "up.weight": pure_up_bal.float()},
        group_size=g,
        min_elements=min_elements,
        keep_1d_fp32=keep_1d_fp32,
        scaled=True,
    )
    pure_back_deq = dequantize_group_scaled_fp8(pure_back_pl, target_dtype=torch.float32)
    pure_fp32_bytes = int(
        front_payload.stats.raw_fp32_bytes + grp_cb_fp32 + pure_back_pl.stats.raw_fp32_bytes
    )
    pure_fp8_bytes = int(
        front_payload.stats.fp8_total_bytes + grp_cb_fp8 + pure_back_pl.stats.fp8_total_bytes
    )

    pure_tr_worst, pure_tr_ens, pure_tr_minblk, _, _ = _eval_q_predictions(
        hq_parts,
        t_parts,
        t_ens,
        q_mat_d,
        pure_back_deq["up.weight"],
        pure_back_deq["reduce.weight"],
        rank,
    )
    if use_oof_gate:
        pure_va_worst, _, _, _, _ = _eval_q_predictions(
            hq_parts,
            t_parts,
            t_ens,
            q_mat_d,
            pure_back_deq["up.weight"],
            pure_back_deq["reduce.weight"],
            rank,
            mask=val_mask,
        )
    else:
        pure_va_worst = pure_tr_worst

    if pure_tr_worst > pr_tr_worst + float(v43_cfg.fp8_group_pure_margin) and (
        not use_oof_gate or pure_va_worst >= pr_va_worst - 1e-4
    ):
        best_unfitted = "group_pure"
        best_unfitted_tr = pure_tr_worst
        best_unfitted_va = pure_va_worst
    else:
        best_unfitted = "per_row"
        best_unfitted_tr = pr_tr_worst
        best_unfitted_va = pr_va_worst

    # Candidate (c): group_g post-quant anchored ridge refit (gated OOF + jitter + trust region)
    refit_margin = float(v43_cfg.fp8_refit_margin_large_n)
    if use_oof_gate and tr_mask is not None and val_mask is not None:
        hq_in_tr = [hp[tr_mask] for hp in hq_parts]
        t_in_tr = [tp[tr_mask] for tp in t_parts]
        t_ens_in_tr = t_ens[tr_mask]
        red_oof, up_oof, _, _, _ = _fit_back_end_fp8(
            hq_in_tr,
            t_in_tr,
            t_ens_in_tr,
            orig_up_d,
            orig_red_d,
            q_mat_d,
            k_up,
            rank,
            cfg,
            g,
            min_elements,
            keep_1d_fp32,
        )
        refit_oof_worst, _, _, _, _ = _eval_q_predictions(
            hq_parts, t_parts, t_ens, q_mat_d, up_oof, red_oof, rank, mask=val_mask
        )
    else:
        refit_oof_worst = -math.inf

    selected_mode = "per_row"
    chosen_branch = pr_branch
    chosen_cb = pr_cb
    chosen_fp32 = pr_fp32_bytes
    chosen_fp8 = pr_fp8_bytes
    chosen_alpha = 1.0
    chosen_tr_worst = pr_tr_worst
    chosen_tr_ens = pr_tr_ens
    chosen_tr_minblk = pr_tr_minblk
    refit_full_worst: float | None = None

    if best_unfitted == "group_pure":
        grp_branch.reduce.weight.copy_(pure_back_deq["reduce.weight"])
        grp_branch.up.weight.copy_(pure_back_deq["up.weight"])
        selected_mode = f"group_{g}_pure"
        chosen_branch = grp_branch
        chosen_cb = grp_cb
        chosen_fp32 = pure_fp32_bytes
        chosen_fp8 = pure_fp8_bytes
        chosen_tr_worst = pure_tr_worst
        chosen_tr_ens = pure_tr_ens
        chosen_tr_minblk = pure_tr_minblk

    refit_jit_ok = True
    refit_move_ok = True
    max_rel_move = 0.0
    if use_oof_gate and refit_oof_worst > best_unfitted_va + refit_margin and val_mask is not None:
        orig_w_full = orig_up_d @ orig_red_d
        oof_w_full = up_oof.double() @ red_oof.double()
        move_limit = float(v43_cfg.fp8_max_rel_move_large_n)
        for j in range(n):
            sl = slice(j * rank, (j + 1) * rank)
            denom = float(orig_w_full[:, sl].norm().item()) + 1e-12
            rel_m = float((oof_w_full[:, sl] - orig_w_full[:, sl]).norm().item()) / denom
            max_rel_move = max(max_rel_move, rel_m)
        refit_move_ok = max_rel_move <= move_limit

        if refit_move_ok and float(v43_cfg.fp8_jitter_std) > 0.0:
            x_va = x_tr[val_mask]
            j_gen = torch.Generator(device="cpu").manual_seed(21401 + n * 31 + int(x_va.shape[-1]))
            noise = torch.randn(x_va.shape, generator=j_gen, dtype=torch.float32).to(device=device)
            x_std = x_va.std(dim=0, keepdim=True).clamp_min(1e-6)
            x_jit = x_va + float(v43_cfg.fp8_jitter_std) * x_std * noise
            t_jit_parts = [
                src.routed(src.down(x_jit), c).double() @ rp.double().T
                for src, c, rp in zip(sources, clouds_dev, r_parts, strict=True)
            ]
            t_jit_ens = torch.stack(t_jit_parts, dim=0).sum(0)
            hq_jit_parts = [blk(x_jit, grp_cb).double() for blk in grp_branch.blocks]
            refit_jit_worst, _, _, _, _ = _eval_q_predictions(
                hq_jit_parts, t_jit_parts, t_jit_ens, q_mat_d, up_oof, red_oof, rank
            )
            if best_unfitted == "group_pure":
                unfit_jit_worst, _, _, _, _ = _eval_q_predictions(
                    hq_jit_parts,
                    t_jit_parts,
                    t_jit_ens,
                    q_mat_d,
                    pure_back_deq["up.weight"],
                    pure_back_deq["reduce.weight"],
                    rank,
                )
            else:
                pr_jit_parts = [blk(x_jit, pr_cb).double() for blk in pr_branch.blocks]
                unfit_jit_worst, _, _, _, _ = _eval_q_predictions(
                    pr_jit_parts,
                    t_jit_parts,
                    t_jit_ens,
                    q_mat_d,
                    pr_branch.up.weight,
                    pr_branch.reduce.weight,
                    rank,
                )
            refit_jit_ok = refit_jit_worst >= unfit_jit_worst - 1e-4

    accept_refit = (
        use_oof_gate
        and refit_oof_worst > best_unfitted_va + refit_margin
        and refit_move_ok
        and refit_jit_ok
    ) or (not use_oof_gate)
    if accept_refit:
        red_full, up_full, back_fp32, back_fp8, alpha_full = _fit_back_end_fp8(
            hq_parts,
            t_parts,
            t_ens,
            orig_up_d,
            orig_red_d,
            q_mat_d,
            k_up,
            rank,
            cfg,
            g,
            min_elements,
            keep_1d_fp32,
        )
        r_tr_worst, r_tr_ens, r_tr_minblk, _, _ = _eval_q_predictions(
            hq_parts, t_parts, t_ens, q_mat_d, up_full, red_full, rank
        )
        refit_full_worst = r_tr_worst
        if r_tr_worst > best_unfitted_tr + (0.0 if use_oof_gate else refit_margin):
            grp_branch.reduce.weight.copy_(red_full)
            grp_branch.up.weight.copy_(up_full)
            selected_mode = f"group_{g}_refit"
            chosen_branch = grp_branch
            chosen_cb = grp_cb
            chosen_fp32 = int(front_payload.stats.raw_fp32_bytes + grp_cb_fp32 + back_fp32)
            chosen_fp8 = int(front_payload.stats.fp8_total_bytes + grp_cb_fp8 + back_fp8)
            chosen_alpha = alpha_full
            chosen_tr_worst = r_tr_worst
            chosen_tr_ens = r_tr_ens
            chosen_tr_minblk = r_tr_minblk

    compression_ratio = float(chosen_fp8) / max(1, chosen_fp32)
    chosen_branch.requires_grad_(False).eval()

    meta = {
        "scaled": True,
        "mode": selected_mode,
        "selected_fp8_mode": selected_mode,
        "group_size": g,
        "fp32_bytes": int(chosen_fp32),
        "fp32_total_bytes": int(chosen_fp32),
        "fp8_bytes": int(chosen_fp8),
        "fp8_total_bytes": int(chosen_fp8),
        "compressed_bytes": int(chosen_fp8),
        "compression_ratio": compression_ratio,
        "compression_vs_fp32": compression_ratio,
        "alpha": float(chosen_alpha),
        "train_worst_retention": float(chosen_tr_worst),
        "train_ensemble_retention": float(chosen_tr_ens),
        "train_min_block_retention": float(chosen_tr_minblk),
        "candidate_train_scores": {
            "per_row_train": round(float(pr_tr_worst), 6),
            "per_row_val": round(float(pr_va_worst), 6),
            "group_pure_train": round(float(pure_tr_worst), 6),
            "group_pure_val": round(float(pure_va_worst), 6),
            "group_refit_oof_val": (
                round(float(refit_oof_worst), 6) if math.isfinite(refit_oof_worst) else None
            ),
            "group_refit_full_train": (
                round(float(refit_full_worst), 6) if refit_full_worst is not None else None
            ),
        },
        "stats": {
            "raw_fp32_bytes": int(chosen_fp32),
            "compressed_bytes": int(chosen_fp8),
            "fp8_total_bytes": int(chosen_fp8),
            "compression_ratio": compression_ratio,
            "group_size": g,
            "mode": selected_mode,
            "selected_fp8_mode": selected_mode,
        },
    }
    if chosen_cb is not None:
        meta["codebook"] = chosen_cb.detach().clone()
    return chosen_branch, meta


@torch.no_grad()
def fp8_guarded_repair_score_v43(
    branch_result: Any,
    sources: Sequence[nn.Module],
    x_train: torch.Tensor,
    *,
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float],
    codebook: torch.Tensor | None = None,
    config: V43Config | V42Config | None = None,
    group_size: int = 32,
    fp8_floor: float = 0.955,
    fp32_floor: float = 0.980,
    fp8_cache: dict[Any, Any] | None = None,
    cache_key: Any | None = None,
    return_quantized: bool = False,
) -> float | tuple[float, tuple[CompactBranch, dict[str, Any]] | None]:
    """Leak-free OOF+jitter exact full-space ``G_U`` FP8-guarded repair score for Procedure v4.3.

    - ``len(sources) <= 3``: immediately returns ``float(branch_result.worst_score)``.
    - ``len(sources) >= 4``: splits ``x_train`` 80/20 (``x_fit``/``x_oof``), fits
      ``roundtrip_branch_v43`` on ``x_fit`` only, and checks exact full-space retention
      via ``G_U = up_q^T up_q`` on ``x_oof`` + 5% jitter. Failing branches penalize below
      ``fp32_floor`` so ``worst_first_repair`` upgrades them by 1 rung without polluting
      ``fp8_cache``; passing branches finalize full-``x_train`` FP8 and populate ``fp8_cache``.
    """
    v43_cfg, _ = _resolve_configs(config)

    fp32_worst = float(getattr(branch_result, "worst_score"))
    n = len(sources)

    if n <= int(v43_cfg.small_n_max):
        return (fp32_worst, None) if return_quantized else fp32_worst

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
    stride = int(v43_cfg.oof_guard_val_stride)
    jitter_std = float(v43_cfg.oof_guard_jitter_std)
    oof_key = (g, stride, round(jitter_std, 6))

    x_tr = x_train.detach().float()
    device = x_tr.device
    b_rows = int(x_tr.shape[0])

    oof_cache = getattr(branch_result, "_v43_oof_fp8_scores", None)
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
            q_eval_branch, q_eval_meta = roundtrip_branch_v43(
                branch,
                sources,
                x_fit,
                clouds=clouds,
                weights=weights,
                codebook=cb,
                config=v43_cfg,
                group_size=g,
            )
            eval_x = x_oof
        else:
            q_eval_branch, q_eval_meta = roundtrip_branch_v43(
                branch,
                sources,
                x_tr,
                clouds=clouds,
                weights=weights,
                codebook=cb,
                config=v43_cfg,
                group_size=g,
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
            j_gen = torch.Generator(device="cpu").manual_seed(
                21501 + n * 37 + int(eval_x.shape[-1])
            )
            noise = torch.randn(eval_x.shape, generator=j_gen, dtype=torch.float32).to(
                device=device
            )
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
                setattr(branch_result, "_v43_oof_fp8_scores", oof_cache)
            oof_cache[oof_key] = float(oof_fp8_score)
        except (AttributeError, TypeError):
            pass

    assert oof_fp8_score is not None

    if oof_fp8_score < float(fp8_floor):
        guarded = float(min(fp32_worst, oof_fp8_score + (float(fp32_floor) - float(fp8_floor))))
        return (guarded, None) if return_quantized else guarded

    q_full_branch: CompactBranch | None = None
    q_full_meta: dict[str, Any] | None = None

    if fp8_cache is not None and cache_key is not None and cache_key in fp8_cache:
        q_full_branch, q_full_meta = fp8_cache[cache_key]
    else:
        obj_fp8 = getattr(branch_result, "_v43_fp8_result", None)
        if isinstance(obj_fp8, tuple) and len(obj_fp8) == 3 and obj_fp8[0] == g:
            q_full_branch, q_full_meta = obj_fp8[1], obj_fp8[2]
        elif fallback_full_pair is not None:
            q_full_branch, q_full_meta = fallback_full_pair
        else:
            q_full_branch, q_full_meta = roundtrip_branch_v43(
                branch,
                sources,
                x_tr,
                clouds=clouds,
                weights=weights,
                codebook=cb,
                config=v43_cfg,
                group_size=g,
            )
            q_full_meta["oof_guard_fp8_score"] = float(oof_fp8_score)
            try:
                setattr(branch_result, "_v43_fp8_result", (g, q_full_branch, q_full_meta))
            except (AttributeError, TypeError):
                pass

    assert q_full_branch is not None and q_full_meta is not None
    if fp8_cache is not None:
        fp8_cache["result"] = (q_full_branch, q_full_meta)
        if cache_key is not None:
            fp8_cache[cache_key] = (q_full_branch, q_full_meta)

    return (fp32_worst, (q_full_branch, q_full_meta)) if return_quantized else fp32_worst
