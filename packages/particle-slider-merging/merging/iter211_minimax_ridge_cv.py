#!/usr/bin/env python3
"""Iteration 211: 2-pass minimax residual-weighted anchored ridge/SVD + leak-free inner CV.

Targets the exact base compact N=10 failure mode discovered in ``iter210_v42_anima_real.json``:
  - Base compact N=10 dropped to ``min_comb=0.1082`` (``160-191``) / ``0.1524`` (``192-223``),
    forcing ``129/224`` branch repairs (``0.611x`` summed singles).
  - ``6/224`` branches slipped from ``0.980`` held to ``0.973`` on unseen audit draws.

Algorithm (strictly within Procedure v4.2 — zero killed families, strictly leak-free):
  1. Reuse Procedure v4.2 front-end construction once per branch: attention-mass-weighted
     particle codebook, per-source ``W_d`` SVD, and first-order Taylor hidden pruning.
  2. Extract block features ``H_j`` and QR-subspace targets ``T_j`` ONCE on ``x_train``,
     then summarize them into ``K=3`` strided fold Gram/cross sufficient statistics
     ``(G_ens, C_ens, E_ens, G_blk, C_blk, E_blk)`` so every fold/ridge evaluation runs on
     tiny ``(Nr x Nr)`` matrices with zero MLP or clustering recomputation.
  3. Pass 1 (uniform weights): run leave-one-fold-out 3-fold CV across a compact log ridge
     grid (reusing one ``eigh`` per fold across all ridge candidates) paired with exact
     activation-covariance-weighted ``up``-SVD (Eckart-Young in the ``F_j^T F_j / ||T_j||^2``
     metric).
  4. Pass 2 (minimax residual balancing): boost the per-slider anchor weight and ``up``-SVD
     covariance weight of lagging sliders proportionally to their out-of-fold reconstruction
     error ``(err_j / mean_err)^gamma`` (clamped to ``[1.0, max_boost]``) and re-select ridge
     on the same 3-fold CV split. Accept Pass 2 only if it strictly improves OOF score.
  5. Refit ONCE on 100% of ``x_train`` with the winning ``(ridge*, m*)`` and apply the
     standard strictly-scalar ``alpha`` check on ``x_train``. ``x_held`` is never touched
     during fitting or hyperparameter selection.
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
from typing import Any, Sequence

import torch
from torch import nn

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from merging.candidate import assert_not_killed
from particle_slider_merging.metrics import (
    assert_finite_json,
    check_toy_success_bar,
    compute_moments,
    count_parameters,
)
from particle_slider_merging.solver import Budget, CompactBlock, CompactBranch, important_units
from particle_slider_merging.v42 import (
    BranchFitResult,
    V42Config,
    _branch_storage_params,
    _hidden_linear_indices,
    _safe_retention,
    build_attention_codebook,
    fit_branch_v42_from_x,
    select_scalar_alpha,
)


@dataclass(frozen=True)
class Iter211Config:
    """Frozen hyperparameters for iter211 (tuned on DEV_SEEDS only)."""

    ridge_grid: tuple[float, ...] = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
    n_folds: int = 3
    minimax_gamma: float = 1.0
    minimax_max_boost: float = 6.0
    min_gain_to_switch: float = 5e-5
    cov_reg_rel: float = 1e-5
    use_activation_cov_svd: bool = True
    mean_tiebreak_weight: float = 0.15
    ens_tiebreak_weight: float = 0.05

    def validate(self) -> None:
        if not self.ridge_grid or any((not math.isfinite(r) or r <= 0.0) for r in self.ridge_grid):
            raise ValueError("ridge_grid must contain finite strictly positive ridge values")
        if self.n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        if not math.isfinite(self.minimax_gamma) or self.minimax_gamma < 0.0:
            raise ValueError("minimax_gamma must be finite and >= 0")
        if not math.isfinite(self.minimax_max_boost) or self.minimax_max_boost < 1.0:
            raise ValueError("minimax_max_boost must be finite and >= 1.0")
        if not math.isfinite(self.cov_reg_rel) or self.cov_reg_rel <= 0.0:
            raise ValueError("cov_reg_rel must be finite and > 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    """Summarize (F_j, T_j) into K strided fold Gram/cross sufficient statistics."""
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
    """Build Jacobi-preconditioned anchored normal equations and eigendecompose once."""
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
    """Evaluate one ridge candidate in O(Nr^2 * q) by reusing the eigendecomposition."""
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


def factor_up_projection_cov_weighted(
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
    """Rank-k factor ``fit.T`` minimizing exact weighted functional reconstruction error.

    Minimizes ``sum_j w_j * ||F_j (W_j - W_hat_j)^T||_F^2 / ||T_j||_F^2`` via
    activation-covariance whitening ``C_j = (w_j * F_j^T F_j / ||T_j||^2 + reg*I)^{1/2}``,
    followed by lossless QR re-orthonormalization of ``reduce``.
    """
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
    w = refit_q.T  # (Nr, q)
    p_ens = float((w * (g_ens @ w)).sum().item())
    x_ens = float((w * c_ens).sum().item())
    blk_moms: list[tuple[float, float, float]] = []
    for j in range(len(g_blk)):
        wj = w[j * rank : (j + 1) * rank]
        pj = float((wj * (g_blk[j] @ wj)).sum().item())
        xj = float((wj * c_blk[j]).sum().item())
        blk_moms.append((pj, xj, e_blk[j]))
    return (p_ens, x_ens, e_ens), blk_moms


@torch.no_grad()
def fit_branch_iter211(
    sources: Sequence[nn.Module],
    x_train: torch.Tensor,
    x_held: torch.Tensor | None = None,
    *,
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
    codebook: torch.Tensor | None = None,
    budget: Budget | None,
    config: V42Config | None = None,
    rung_name: str = "iter211",
    exact_union: bool = False,
    iter211_config: Iter211Config | None = None,
) -> BranchFitResult:
    """Fit one merged CompactBranch using iter211 (2-pass minimax + cov-SVD + leak-free CV).

    Signature matches ``merging/iter210_v42_assembled.py`` and ``merging/c15.py`` 100%.
    Strictly leak-free: ``x_held`` is ONLY used after the branch and scalar alpha are
    completely finalized, purely to populate evaluation metrics in ``BranchFitResult``.
    """
    cfg = V42Config() if config is None else config
    assert_not_killed("iter211", config=cfg)

    icfg = Iter211Config() if iter211_config is None else iter211_config
    icfg.validate()

    n = len(sources)
    if n < 2:
        raise ValueError("iter211 requires at least 2 source sliders")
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

    if exact_union:
        dummy_budget = Budget(1, 1, 1, 1) if budget is None else budget
        return fit_branch_v42_from_x(
            sources,
            x_train,
            x_held,
            clouds=clouds,
            weights=w_list,
            codebook=codebook,
            budget=dummy_budget,
            config=cfg,
            rung_name=rung_name,
            exact_union=True,
        )

    if budget is None:
        raise ValueError("budget is required when exact_union=False")

    x_tr = x_train.detach().float()
    device = x_tr.device
    train_downs = [src.down(x_tr) for src in sources]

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

    # Step 1-4: identical front-end to Procedure v4.2 (computed ONCE)
    if codebook is None:
        book = build_attention_codebook(
            sources,
            clouds,
            train_downs,
            eff_budget.particles,
            normalize_mass=cfg.normalize_attention_mass,
        )
    else:
        book = codebook.detach().to(device=device, dtype=torch.float32)

    blocks: list[CompactBlock] = []
    bases: list[torch.Tensor] = []
    clouds_dev = [c.detach().to(device=device, dtype=torch.float32) for c in clouds]
    downs_dev = [u.detach().to(device=device, dtype=torch.float32) for u in train_downs]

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
            new_l.weight.copy_(old_l.weight.detach().to(device=device, dtype=torch.float32)[selected][:, previous])
            if old_l.bias is not None and new_l.bias is not None:
                new_l.bias.copy_(old_l.bias.detach().to(device=device, dtype=torch.float32)[selected])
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
    branch = CompactBranch(blocks, d_out, rank, k_up, particles=book).to(device=device, dtype=torch.float32)
    r_parts = r_mat.split(rank, dim=1)

    def _compute_targets_q(u_list: Sequence[torch.Tensor]) -> list[torch.Tensor]:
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

    train_t_parts = _compute_targets_q(downs_dev)
    train_t_ens = torch.stack(train_t_parts, dim=0).sum(0)
    train_f_parts = _compute_block_features(downs_dev)
    prior = r_mat.T.double()

    b_rows = int(x_tr.shape[0])
    use_cv = b_rows >= max(6, icfg.n_folds * 2)
    ones = [1.0] * n
    best_ridge = float(cfg.ridge) if cfg.ridge > 0.0 else float(icfg.ridge_grid[0])
    best_mults = ones

    folds, total_grams = _build_strided_fold_grams(
        train_f_parts,
        train_t_parts,
        icfg.n_folds if use_cv else 1,
    )

    if use_cv and len(folds) >= 2:
        tr_folds = [_subtract_grams(total_grams, fld) for fld in folds]
        ridge_grid = sorted(
            {float(r) for r in icfg.ridge_grid if r > 0.0}
            | ({float(cfg.ridge)} if cfg.ridge > 0.0 else set())
        )

        def _cv_pass(amults: Sequence[float], smults: Sequence[float]) -> tuple[float, float, float, list[float]]:
            eigs = [_decompose_anchored_normal_eqs(tf, prior, cfg, amults) for tf in tr_folds]
            best_item: tuple[float, float, float, list[float]] = (-math.inf, best_ridge, 0.0, [0.0] * n)
            default_item: tuple[float, float, float, list[float]] | None = None
            for rv in ridge_grid:
                tot_pe = tot_xe = tot_ee = 0.0
                tot_blk = [[0.0, 0.0, 0.0] for _ in range(n)]
                for eb, tf, vf in zip(eigs, tr_folds, folds, strict=True):
                    ft, _, _ = _solve_from_eig(
                        eb, prior, rv, cfg.tsvd_rtol, prior_shrinkage=cfg.prior_shrinkage
                    )
                    ld, rd = factor_up_projection_cov_weighted(
                        ft,
                        tf[3],
                        tf[5],
                        k_up,
                        rank,
                        slider_weights=smults,
                        use_cov=icfg.use_activation_cov_svd and cfg.balance_up_svd,
                        cov_reg_rel=icfg.cov_reg_rel,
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
                blks = [
                    1.0 - (p - 2.0 * x + e) / e if e > 0.0 else 1.0
                    for p, x, e in tot_blk
                ]
                worst_b = min(ens_r, min(blks))
                mean_b = sum(blks) / len(blks)
                score = (
                    worst_b
                    + float(icfg.mean_tiebreak_weight) * mean_b
                    + float(icfg.ens_tiebreak_weight) * ens_r
                )
                item = (score, rv, ens_r, blks)
                if cfg.ridge > 0.0 and abs(rv - float(cfg.ridge)) <= 1e-12:
                    default_item = item
                if score > best_item[0]:
                    best_item = item

            if default_item is not None and best_item[0] < default_item[0] + float(icfg.min_gain_to_switch):
                return default_item
            return best_item

        # Pass 1: uniform anchor & SVD weights across ridge grid
        p1_score, p1_ridge, _p1_ens, p1_blks = _cv_pass(ones, ones)
        best_ridge = p1_ridge
        best_mults = ones

        # Pass 2: minimax residual-weighted anchor & up-SVD balancing for lagging sliders
        errs = [max(1e-4, 1.0 - b) for b in p1_blks]
        mean_err = sum(errs) / len(errs)
        mults = [
            min(float(icfg.minimax_max_boost), max(1.0, (e / mean_err) ** float(icfg.minimax_gamma)))
            for e in errs
        ]
        if max(mults) > 1.05:
            p2_score, p2_ridge, _p2_ens, _p2_blks = _cv_pass(mults, mults)
            if p2_score > p1_score + float(icfg.min_gain_to_switch):
                best_ridge = p2_ridge
                best_mults = mults

    # Final refit on 100% of x_train with the selected (best_ridge, best_mults)
    eig_full = _decompose_anchored_normal_eqs(total_grams, prior, cfg, best_mults)
    fit_full, cond_eff, truncated_eigs = _solve_from_eig(
        eig_full, prior, best_ridge, cfg.tsvd_rtol, prior_shrinkage=cfg.prior_shrinkage
    )
    left_d, reduce_d = factor_up_projection_cov_weighted(
        fit_full,
        total_grams[3],
        total_grams[5],
        k_up,
        rank,
        slider_weights=best_mults,
        use_cov=icfg.use_activation_cov_svd and cfg.balance_up_svd,
        cov_reg_rel=icfg.cov_reg_rel,
        energy_eps=cfg.energy_eps,
    )

    branch.reduce.weight.copy_(reduce_d.float())
    branch.up.weight.copy_((q_mat.double() @ left_d).float())
    refit_q = left_d @ reduce_d  # (q, N*r) FP64

    # Strictly scalar alpha check on x_train (never leaks x_held!)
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

    # Evaluation ONLY on held-out split (after all fitting is frozen)
    if x_held is not None:
        x_he = x_held.detach().float()
        eval_downs = [src.down(x_he) for src in sources]
        eval_t_parts = _compute_targets_q(eval_downs)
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


# ---------------------------------------------------------------------------
# Frozen v7 CPU toy validation harness (v42 vs iter211 across dev / fresh / 17-seed)
# ---------------------------------------------------------------------------


def _sample_sd(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = sum(values) / len(values)
    var = sum((v - mu) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(max(0.0, var))


def _aggregate_arm_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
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
        ogaps = [float(x["oracle_gap"]) for x in items if x.get("oracle_gap") is not None]
        summary[m] = {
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
            "oracle_gap": round(sum(ogaps) / len(ogaps), 6) if ogaps else None,
        }
    return summary


def evaluate_iter211_single_seed(
    n_sliders: int,
    seed: int,
    *,
    spec: Any | None = None,
    v42_config: V42Config | None = None,
    iter211_config: Iter211Config | None = None,
) -> dict[str, Any]:
    """Compare v42 baseline vs iter211 on one frozen v7 (N, seed) instance."""
    from merging import v7

    sp = v7.ToySpec() if spec is None else spec
    v42_cfg = V42Config() if v42_config is None else v42_config
    icfg = Iter211Config() if iter211_config is None else iter211_config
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
    v42_metrics = v7._evaluate_callable(
        lambda x: v42_res.branch(x, v42_res.codebook),
        merged_params=v42_res.param_count,
        block_outputs_fn=lambda x: v42_res.branch.block_outputs(x, v42_res.codebook),
        **common,
    )

    cand_res = fit_branch_iter211(
        sliders,
        x_calib,
        eval_all_x,
        clouds=clouds,
        weights=weights,
        budget=bgt,
        config=v42_cfg,
        rung_name="iter211",
        iter211_config=icfg,
    )
    cand_metrics = v7._evaluate_callable(
        lambda x: cand_res.branch(x, cand_res.codebook),
        merged_params=cand_res.param_count,
        block_outputs_fn=lambda x: cand_res.branch.block_outputs(x, cand_res.codebook),
        **common,
    )

    success_bar = None
    if n_sliders == 4:
        success_bar = check_toy_success_bar(cand_metrics, naive_metrics.mean_retention)

    return {
        "n_sliders": n_sliders,
        "seed": seed,
        "methods": {
            "naive_avg_killed": naive_metrics.to_dict(),
            "v42_baseline": v42_metrics.to_dict(),
            "candidate": cand_metrics.to_dict(),
        },
        "success_bar": success_bar,
    }


def _run_iter211_split(
    split_name: str,
    seeds: Sequence[int],
    n_list: Sequence[int],
    *,
    spec: Any | None = None,
    v42_config: V42Config | None = None,
    iter211_config: Iter211Config | None = None,
) -> dict[str, Any]:
    from merging import v7

    t0 = time.perf_counter()
    by_n: dict[str, Any] = {}
    for n in n_list:
        runs = [
            evaluate_iter211_single_seed(
                int(n),
                int(seed),
                spec=spec,
                v42_config=v42_config,
                iter211_config=iter211_config,
            )
            for seed in seeds
        ]
        agg = _aggregate_arm_runs(runs)
        cand_s = agg["candidate"]
        base_s = agg["v42_baseline"]
        delta_vs_v42 = {
            "mean_retention": round(cand_s["mean_retention"] - base_s["mean_retention"], 6),
            "worst_retention": round(cand_s["worst_retention"] - base_s["worst_retention"], 6),
            "ensemble_retention": round(cand_s["ensemble_retention"] - base_s["ensemble_retention"], 6),
            "min_block_retention": round(cand_s["min_block_retention"] - base_s["min_block_retention"], 6),
            "cross_interference": round(cand_s["cross_interference"] - base_s["cross_interference"], 6),
            "unrelated_drift": round(cand_s["unrelated_drift"] - base_s["unrelated_drift"], 6),
            "size_vs_single": round(cand_s["size_vs_single"] - base_s["size_vs_single"], 6),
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
            "delta_vs_v42": delta_vs_v42,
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


def run_iter211_v7_benchmark(
    *,
    n_list: Sequence[int] = (2, 3, 4, 6, 8),
    rep17_n_list: Sequence[int] = (2, 3, 4, 6, 8),
    v42_config: V42Config | None = None,
    iter211_config: Iter211Config | None = None,
) -> dict[str, Any]:
    """Run full dev / untouched fresh / 17-seed replication toy validation for iter211."""
    from merging import v7

    sp = v7.ToySpec()
    cfg = V42Config() if v42_config is None else v42_config
    icfg = Iter211Config() if iter211_config is None else iter211_config
    assert_not_killed("iter211", config=cfg)
    icfg.validate()

    t0 = time.perf_counter()
    splits = {
        "dev": _run_iter211_split("dev", v7.DEV_SEEDS, n_list, spec=sp, v42_config=cfg, iter211_config=icfg),
        "fresh": _run_iter211_split("fresh", v7.FRESH_SEEDS, n_list, spec=sp, v42_config=cfg, iter211_config=icfg),
        "replicate17": _run_iter211_split(
            "replicate17", v7.REPLICATION_17_SEEDS, rep17_n_list, spec=sp, v42_config=cfg, iter211_config=icfg
        ),
    }

    # Honest verdict rule based strictly on untouched fresh + 17-seed replication
    fresh_by_n = splits["fresh"]["by_n"]
    rep_by_n = splits["replicate17"]["by_n"]
    fresh_n4_bar = fresh_by_n.get("4", {}).get("success_bar", {})
    fresh_mean_deltas = [fresh_by_n[str(n)]["delta_vs_v42"]["mean_retention"] for n in n_list if str(n) in fresh_by_n]
    fresh_worst_deltas = [fresh_by_n[str(n)]["delta_vs_v42"]["worst_retention"] for n in n_list if str(n) in fresh_by_n]
    rep_mean_deltas = [rep_by_n[str(n)]["delta_vs_v42"]["mean_retention"] for n in rep17_n_list if str(n) in rep_by_n]
    rep_worst_deltas = [rep_by_n[str(n)]["delta_vs_v42"]["worst_retention"] for n in rep17_n_list if str(n) in rep_by_n]

    avg_fresh_mean_d = sum(fresh_mean_deltas) / max(1, len(fresh_mean_deltas))
    avg_fresh_worst_d = sum(fresh_worst_deltas) / max(1, len(fresh_worst_deltas))
    avg_rep_mean_d = sum(rep_mean_deltas) / max(1, len(rep_mean_deltas))
    avg_rep_worst_d = sum(rep_worst_deltas) / max(1, len(rep_worst_deltas))
    max_regression = min(fresh_mean_deltas + rep_mean_deltas + [0.0])

    if (
        bool(fresh_n4_bar.get("passed", True))
        and avg_fresh_mean_d >= 0.0005
        and avg_rep_mean_d >= 0.0005
        and avg_rep_worst_d >= 0.0005
        and max_regression >= -0.001
    ):
        verdict = "KEEP"
    elif avg_rep_mean_d >= -0.0005 and avg_rep_worst_d >= -0.0005:
        verdict = "REFINE"
    else:
        verdict = "KILL"

    failure_cases: list[str] = []
    for n in n_list:
        ns = str(n)
        if ns in fresh_by_n:
            d = fresh_by_n[ns]["delta_vs_v42"]
            c = fresh_by_n[ns]["summary"]["candidate"]
            b = fresh_by_n[ns]["summary"]["v42_baseline"]
            failure_cases.append(
                f"Fresh N={n}: iter211 mean={c['mean_retention']:.4f} ({d['mean_retention']:+.4f} vs v42 {b['mean_retention']:.4f}), "
                f"worst={c['worst_retention']:.4f} ({d['worst_retention']:+.4f}), "
                f"min_blk={c['min_block_retention']:.4f} ({d['min_block_retention']:+.4f})"
            )

    payload: dict[str, Any] = {
        "schema": "particle-slider-merging-v7-toy-v1",
        "iteration": "iter211",
        "suite": "toy",
        "procedure_version": "v4.2+iter211",
        "candidate_id": "iter211_minimax_ridge_cv",
        "method": "iter211_minimax_ridge_cv",
        "control_id": "naive_weight_averaging",
        "baseline_id": "v4.2",
        "hypothesis": (
            "2-pass minimax residual-weighted per-slider anchoring + activation-covariance-weighted "
            "up-SVD + 3-fold strided leak-free inner-CV ridge selection improves worst-slider retention "
            "and prevents unseen-draw overfitting without extra parameters."
        ),
        "verdict": verdict,
        "verdict_metrics": {
            "avg_fresh_mean_delta": round(avg_fresh_mean_d, 6),
            "avg_fresh_worst_delta": round(avg_fresh_worst_d, 6),
            "avg_rep17_mean_delta": round(avg_rep_mean_d, 6),
            "avg_rep17_worst_delta": round(avg_rep_worst_d, 6),
            "min_mean_delta_any_n": round(max_regression, 6),
        },
        "spec": asdict(sp),
        "v42_config": cfg.to_dict(),
        "iter211_config": icfg.to_dict(),
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
        "splits": splits,
        "failure_cases": failure_cases,
        "next_hypotheses": [
            "Graduate iter211 to real 224-branch Anima N=10 GPU validation via iter210_v42_assembled.py --candidate iter211 to measure base compact floor lift and repair-count reduction."
        ],
    }
    assert_finite_json(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run frozen v7 CPU toy validation for iter211.")
    parser.add_argument("--n-list", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--rep17-n-list", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    payload = run_iter211_v7_benchmark(n_list=args.n_list, rep17_n_list=args.rep17_n_list)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(f"Wrote {args.out} ({len(text.encode('utf-8'))} bytes, verdict={payload['verdict']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
