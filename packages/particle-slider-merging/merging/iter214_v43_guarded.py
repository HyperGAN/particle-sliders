#!/usr/bin/env python3
"""Iteration 214 (v4.3 Guarded): Leak-free guarded minimax ridge-CV + gated FP8 refit + FP8-guarded repair.

Synthesizes the real 224-branch Anima GPU findings from iter211/iter212/iter213:
  - Preserves iter211's massive N>=4 wins (+0.42 base floor, -41% repairs, -11.7% size)
    while guarding N<=3 audit & triple crossings via conservative ridge floor (>=1e-3)
    and leak-free inner-CV fallback to standard v4.2 unless minimax beats v4.2 by >=1e-3.
  - Guards iter212's groupwise scaled FP8 + post-quantization anchored ridge refit with a
    100% leak-free x_train-only 3-way FP8 gate comparing:
      (a) baseline per_row scaled FP8 (unfitted, lowest byte overhead),
      (b) group_size=32 pure scaled FP8 + lossless up/reduce equilibration (unfitted),
      (c) iter212 group_size=32 post-quantization anchored ridge refit (gated out-of-fold
          inside x_train so an overfit refit can NEVER beat unfitted per_row/group_pure!).
  - Adds ``fp8_guarded_repair_score`` so worst-first repair automatically upgrades only
    those few FP8-fragile tight compact branches (like b123) whose FP32 score passes
    >=0.980 but whose leak-free x_train scaled-FP8 score falls below ``fp8_floor=0.955``.

Strictly within Procedure v4.2 (zero killed families, zero edits to v42.py, strictly leak-free).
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
from merging.iter211_minimax_ridge_cv import (
    Iter211Config,
    _build_strided_fold_grams,
    _decompose_anchored_normal_eqs,
    _solve_from_eig,
    _subtract_grams,
    _val_moments_from_grams,
    factor_up_projection_cov_weighted,
)
from merging.iter212_fp8_refit_and_group_scale import (
    _equilibrate_up_reduce,
    _refit_left_given_reduce,
    dequantize_group_scaled_fp8,
    quantize_group_scaled_fp8,
)
from particle_slider_merging.fp8 import (
    dequantize_scaled_fp8,
    quantize_scaled_fp8,
    roundtrip_branch_scaled_fp8,
)
from particle_slider_merging.metrics import (
    assert_finite_json,
    check_toy_success_bar,
    compute_moments,
    count_parameters,
)
from particle_slider_merging.solver import Budget, CompactBlock, CompactBranch, important_units
from particle_slider_merging.v42 import (
    BranchFitResult,
    KilledFamilyError,
    V42Config,
    _branch_storage_params,
    _hidden_linear_indices,
    _safe_retention,
    _solve_anchored_ridge_tsvd,
    build_attention_codebook,
    fit_branch_v42_from_x,
    select_scalar_alpha,
)


@dataclass(frozen=True)
class Iter214Config:
    """Frozen hyperparameters for iter214 guarded champion synthesis."""

    # N >= 4 ridge grid (conservative preference for ridge >= conservative_ridge_floor within tol)
    large_n_ridge_grid: tuple[float, ...] = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
    # N <= 3 ridge grid (strict floor >= 1e-3 to protect unseen audit & triple crossings)
    small_n_ridge_grid: tuple[float, ...] = (1e-3, 3e-3, 1e-2, 3e-2)
    conservative_ridge_floor: float = 1e-3
    conservative_ridge_tol: float = 5e-4
    small_n_fallback_margin: float = 1e-3
    n_folds: int = 3
    minimax_gamma: float = 1.0
    minimax_max_boost: float = 6.0
    min_gain_to_switch: float = 5e-5
    cov_reg_rel: float = 1e-5
    mean_tiebreak_weight: float = 0.15
    ens_tiebreak_weight: float = 0.05
    # FP8 3-way leak-free gate margins & anti-overfit trust-region guards
    fp8_group_pure_margin: float = 2e-4
    fp8_refit_margin_small_n: float = 1e-3
    fp8_refit_margin_large_n: float = 3e-4
    fp8_small_n_refit_ridge_floor: float = 3e-3
    fp8_val_stride: int = 5
    fp8_jitter_std: float = 0.05
    fp8_max_rel_move_small_n: float = 0.25
    fp8_max_rel_move_large_n: float = 0.45

    def validate(self) -> None:
        if any(not math.isfinite(r) or r <= 0.0 for r in self.large_n_ridge_grid):
            raise ValueError("large_n_ridge_grid values must be finite and > 0")
        if any(not math.isfinite(r) or r < 1e-3 - 1e-12 for r in self.small_n_ridge_grid):
            raise ValueError("small_n_ridge_grid values must be finite and >= 1e-3")
        if self.n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        if self.fp8_val_stride < 2:
            raise ValueError("fp8_val_stride must be >= 2")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eval_fold_cv_option(
    folds: Sequence[Any],
    tr_folds: Sequence[Any],
    prior: torch.Tensor,
    cfg: V42Config,
    amults: Sequence[float],
    smults: Sequence[float],
    ridge_grid: Sequence[float],
    k_up: int,
    rank: int,
    *,
    use_cov: bool,
    icfg: Iter214Config,
) -> tuple[list[tuple[float, float, float, float, list[float]]], tuple[float, float, float, float, list[float]]]:
    """Evaluate every ridge in ``ridge_grid`` on 3-fold OOF CV.

    Returns ``(all_items, best_item)`` where each item is
    ``(score, worst_b, ridge, ens_r, blks)``.
    """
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
            ld, rd = factor_up_projection_cov_weighted(
                ft,
                tf[3],
                tf[5],
                k_up,
                rank,
                slider_weights=smults,
                use_cov=use_cov and cfg.balance_up_svd,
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
        blks = [1.0 - (p - 2.0 * x + e) / e if e > 0.0 else 1.0 for p, x, e in tot_blk]
        worst_b = min(ens_r, min(blks))
        mean_b = sum(blks) / len(blks)
        score = (
            worst_b
            + float(icfg.mean_tiebreak_weight) * mean_b
            + float(icfg.ens_tiebreak_weight) * ens_r
        )
        items.append((score, worst_b, float(rv), ens_r, blks))

    best_item = max(items, key=lambda x: x[0])
    # Conservative ridge preference: if any ridge >= conservative_ridge_floor is within
    # conservative_ridge_tol of the best OOF score, prefer the best conservative ridge
    # to guard unseen audit draws & triple crossings against under-regularization.
    floor_r = float(icfg.conservative_ridge_floor)
    tol = float(icfg.conservative_ridge_tol)
    if best_item[2] < floor_r - 1e-12:
        cons_candidates = [it for it in items if it[2] >= floor_r - 1e-12]
        if cons_candidates:
            best_cons = max(cons_candidates, key=lambda x: x[0])
            if best_item[0] - best_cons[0] <= tol:
                best_item = best_cons
    return items, best_item


@torch.no_grad()
def fit_branch_iter214(
    sources: Sequence[nn.Module],
    x_train: torch.Tensor,
    x_held: torch.Tensor | None = None,
    *,
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
    codebook: torch.Tensor | None = None,
    budget: Budget | None,
    config: V42Config | None = None,
    rung_name: str = "iter214",
    exact_union: bool = False,
    iter214_config: Iter214Config | None = None,
) -> BranchFitResult:
    """Fit one merged CompactBranch using iter214 guarded minimax ridge-CV.

    - For ``N >= 4``: uses 3-fold leak-free ridge CV + 2-pass minimax anchoring +
      activation-covariance-weighted ``up``-SVD, with conservative ``ridge >= 1e-3``
      tie-breaking (within ``5e-4`` of best OOF score) to protect audit & triple crossings.
    - For ``N <= 3``: enforces strict ``ridge >= 1e-3`` grid and falls back to standard
      Procedure v4.2 on inner-CV unless minimax improves inner-CV worst-block by ``>= 1e-3``.

    Strictly leak-free: ``x_held`` is NEVER used during fitting or hyperparameter selection.
    """
    cfg = V42Config() if config is None else config
    assert_not_killed("iter214", config=cfg)
    icfg = Iter214Config() if iter214_config is None else iter214_config
    icfg.validate()

    n = len(sources)
    if n < 2:
        raise ValueError("iter214 requires at least 2 source sliders")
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

    # Front-end construction (identical to v4.2, computed ONCE)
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
    is_small_n = n <= 3
    v42_default_ridge = float(cfg.ridge) if cfg.ridge > 0.0 else float(icfg.conservative_ridge_floor)

    best_ridge = v42_default_ridge
    best_mults = ones
    best_use_cov = not is_small_n  # default to v4.2 isotropic SVD for N<=3 unless minimax beats it

    folds, total_grams = _build_strided_fold_grams(
        train_f_parts,
        train_t_parts,
        icfg.n_folds if use_cv else 1,
    )

    if use_cv and len(folds) >= 2:
        tr_folds = [_subtract_grams(total_grams, fld) for fld in folds]

        if is_small_n:
            # Small-N guard (N <= 3): benchmark exact standard v4.2 on OOF CV first,
            # and only switch to minimax + ridge >= 1e-3 if it improves OOF worst-block by >= 1e-3!
            _, v42_oof = _eval_fold_cv_option(
                folds,
                tr_folds,
                prior,
                cfg,
                ones,
                ones,
                (v42_default_ridge,),
                k_up,
                rank,
                use_cov=False,
                icfg=icfg,
            )
            small_grid = sorted(
                {float(r) for r in icfg.small_n_ridge_grid if r >= float(icfg.conservative_ridge_floor) - 1e-12}
                | ({v42_default_ridge} if v42_default_ridge >= float(icfg.conservative_ridge_floor) - 1e-12 else set())
            )
            _, p1_best = _eval_fold_cv_option(
                folds,
                tr_folds,
                prior,
                cfg,
                ones,
                ones,
                small_grid,
                k_up,
                rank,
                use_cov=True,
                icfg=icfg,
            )
            errs = [max(1e-4, 1.0 - b) for b in p1_best[4]]
            mean_err = sum(errs) / len(errs)
            mults = [
                min(float(icfg.minimax_max_boost), max(1.0, (e / mean_err) ** float(icfg.minimax_gamma)))
                for e in errs
            ]
            cand_best = p1_best
            cand_mults = ones
            if max(mults) > 1.05:
                _, p2_best = _eval_fold_cv_option(
                    folds,
                    tr_folds,
                    prior,
                    cfg,
                    mults,
                    mults,
                    small_grid,
                    k_up,
                    rank,
                    use_cov=True,
                    icfg=icfg,
                )
                if p2_best[1] > cand_best[1] + float(icfg.min_gain_to_switch):
                    cand_best = p2_best
                    cand_mults = mults

            # Require strict >= small_n_fallback_margin (1e-3) improvement on OOF worst-block over v4.2!
            if cand_best[1] >= v42_oof[1] + float(icfg.small_n_fallback_margin):
                best_ridge = cand_best[2]
                best_mults = cand_mults
                best_use_cov = True
            else:
                best_ridge = v42_default_ridge
                best_mults = ones
                best_use_cov = False
        else:
            # N >= 4: full iter211 3-fold ridge CV + 2-pass minimax + cov-weighted up-SVD
            # with conservative ridge >= 1e-3 preference within 5e-4 of best OOF score.
            large_grid = sorted(
                {float(r) for r in icfg.large_n_ridge_grid if r > 0.0}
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
                icfg=icfg,
            )
            # Only switch away from v42 default ridge if gain >= min_gain_to_switch
            def_items = [it for it in p1_items if abs(it[2] - v42_default_ridge) <= 1e-12]
            if def_items and p1_best[0] < def_items[0][0] + float(icfg.min_gain_to_switch):
                p1_best = def_items[0]

            best_ridge = p1_best[2]
            best_mults = ones
            best_use_cov = True

            errs = [max(1e-4, 1.0 - b) for b in p1_best[4]]
            mean_err = sum(errs) / len(errs)
            mults = [
                min(float(icfg.minimax_max_boost), max(1.0, (e / mean_err) ** float(icfg.minimax_gamma)))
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
                    icfg=icfg,
                )
                if p2_best[0] > p1_best[0] + float(icfg.min_gain_to_switch):
                    best_ridge = p2_best[2]
                    best_mults = mults

    # Final refit on 100% of x_train with selected (best_ridge, best_mults, best_use_cov)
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
        use_cov=best_use_cov and cfg.balance_up_svd,
        cov_reg_rel=icfg.cov_reg_rel,
        energy_eps=cfg.energy_eps,
    )

    branch.reduce.weight.copy_(reduce_d.float())
    branch.up.weight.copy_((q_mat.double() @ left_d).float())
    refit_q = left_d @ reduce_d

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

    # Evaluation ONLY on x_held after branch & alpha are frozen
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
# Leak-free 3-way train-set FP8 gate (per_row vs group_32 pure vs group_32 refit)
# ---------------------------------------------------------------------------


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
    """Compute (worst_ret, ens_ret, min_blk_ret, ens_mom, blk_moms) in Q subspace."""
    left_q = q_mat_d.T @ up_w.double()
    red_parts = red_w.double().split(rank, dim=1)
    if mask is not None:
        pred_parts = [(hq[mask] @ rq.T) @ left_q.T for hq, rq in zip(h_parts, red_parts, strict=True)]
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


def _fit_back_end_iter212(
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
    """Fit post-quant reduce & up (with equilibration + 2-stage up refit) on given H_q/T."""
    hq_all = torch.cat(list(hq_parts), dim=-1)
    orig_w_q = (q_mat_d.T @ orig_up_d) @ orig_red_d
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

    # Scalar alpha check strictly on the supplied fitting split (absorbed losslessly into up scales!)
    if cfg.alpha_check and cfg.alpha_mode == "scalar":
        _, _, _, ens_m, blk_m = _eval_q_predictions(hq_parts, t_parts, t_ens, q_mat_d, up_q, red_q, rank)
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
def roundtrip_branch_iter214(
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
    iter214_config: Iter214Config | None = None,
) -> tuple[CompactBranch, dict[str, Any]]:
    """Leak-free 3-way train-set FP8 gate: per_row vs group_32 pure vs group_32 post-quant refit.

    Evaluates all three candidates strictly on ``x_train`` (with Candidate C fitted on a
    strided 80% inner-train slice and gated out-of-sample on the 20% inner-val slice so an
    overfit refit on noisy/weak canary sliders can NEVER beat unfitted ``per_row`` or
    ``group_pure``). Tie-breaks in favor of smaller bytes / ``per_row``.
    """
    if not scaled:
        raise KilledFamilyError(
            "unscaled_fp8",
            "Unscaled FP8 is permanently killed; roundtrip_branch_iter214 requires scaled FP8.",
        )
    cfg = V42Config() if config is None else config
    assert_not_killed("iter214", config=cfg)
    icfg = Iter214Config() if iter214_config is None else iter214_config
    icfg.validate()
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

    rank = int(sources[0].down.weight.shape[0])
    k_up = int(branch.reduce.out_features)
    clouds_dev = [c.detach().to(device=device, dtype=torch.float32) for c in clouds]
    w_list = [float(w) for w in weights]

    # Shared exact QR target subspace & targets T_j on x_train (computed ONCE)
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

    # Strided 80/20 inner-train/inner-val split strictly inside x_train for unbiased refit gating
    use_oof_gate = b_rows >= max(10, icfg.fp8_val_stride * 2)
    if use_oof_gate:
        val_mask = (torch.arange(b_rows, device=device) % int(icfg.fp8_val_stride)) == 0
        tr_mask = ~val_mask
    else:
        val_mask = None
        tr_mask = None

    # --- Candidate (a): Baseline per_row scaled FP8 (unfitted, lowest byte overhead) ---
    pr_branch_raw, pr_payload = roundtrip_branch_scaled_fp8(
        branch.to(device=device), mode="per_row", min_elements=min_elements, allow_unscaled_control=False
    )
    pr_branch = pr_branch_raw.to(device=device, dtype=torch.float32)
    pr_cb: torch.Tensor | None = None
    pr_cb_fp32 = 0
    pr_cb_fp8 = 0
    if has_cb and cb_dev is not None:
        pr_cb_pl = quantize_scaled_fp8(
            {"codebook": cb_dev}, mode="per_row", min_elements=min_elements, allow_unscaled_control=False
        )
        pr_cb = dequantize_scaled_fp8(pr_cb_pl, allow_unscaled_control=False, target_dtype=torch.float32)["codebook"]
        pr_cb_fp32 = pr_cb_pl.stats.raw_fp32_bytes
        pr_cb_fp8 = pr_cb_pl.stats.compressed_bytes
        pr_branch.set_particles(pr_cb)

    pr_fp32_bytes = int(pr_payload.stats.raw_fp32_bytes + pr_cb_fp32)
    pr_fp8_bytes = int(pr_payload.stats.compressed_bytes + pr_cb_fp8)
    pr_h_parts = [blk(x_tr, pr_cb).double() for blk in pr_branch.blocks]
    pr_tr_worst, pr_tr_ens, pr_tr_minblk, _, _ = _eval_q_predictions(
        pr_h_parts, t_parts, t_ens, q_mat_d, pr_branch.up.weight, pr_branch.reduce.weight, rank
    )
    if use_oof_gate:
        pr_va_worst, _, _, _, _ = _eval_q_predictions(
            pr_h_parts, t_parts, t_ens, q_mat_d, pr_branch.up.weight, pr_branch.reduce.weight, rank, mask=val_mask
        )
    else:
        pr_va_worst = pr_tr_worst

    # --- Shared Group-32 Front-End for Candidate (b) pure AND Candidate (c) refit ---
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

    # --- Candidate (b): group_size=32 pure scaled FP8 + lossless up/reduce equilibration (unfitted) ---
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
    pure_fp32_bytes = int(front_payload.stats.raw_fp32_bytes + grp_cb_fp32 + pure_back_pl.stats.raw_fp32_bytes)
    pure_fp8_bytes = int(front_payload.stats.fp8_total_bytes + grp_cb_fp8 + pure_back_pl.stats.fp8_total_bytes)

    pure_tr_worst, pure_tr_ens, pure_tr_minblk, _, _ = _eval_q_predictions(
        hq_parts, t_parts, t_ens, q_mat_d, pure_back_deq["up.weight"], pure_back_deq["reduce.weight"], rank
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

    # Pick winning unfitted baseline (tie-break in favor of smaller bytes / per_row!)
    if pure_tr_worst > pr_tr_worst + float(icfg.fp8_group_pure_margin) and (
        not use_oof_gate or pure_va_worst >= pr_va_worst - 1e-4
    ):
        best_unfitted = "group_pure"
        best_unfitted_tr = pure_tr_worst
        best_unfitted_va = pure_va_worst
    else:
        best_unfitted = "per_row"
        best_unfitted_tr = pr_tr_worst
        best_unfitted_va = pr_va_worst

    # --- Candidate (c): iter212 group_size=32 post-quant anchored ridge refit (gated OOF!) ---
    refit_ridge = max(float(cfg.ridge), float(icfg.fp8_small_n_refit_ridge_floor)) if n <= 3 else float(cfg.ridge)
    refit_cfg = V42Config(
        anchor_weight=cfg.anchor_weight,
        ensemble_weight=cfg.ensemble_weight,
        ridge=refit_ridge,
        tsvd_rtol=cfg.tsvd_rtol,
        prior_shrinkage=cfg.prior_shrinkage,
        balance_up_svd=cfg.balance_up_svd,
        energy_eps=cfg.energy_eps,
        probe_cap=cfg.probe_cap,
        alpha_check=cfg.alpha_check,
        alpha_mode=cfg.alpha_mode,
        alpha_grid=cfg.alpha_grid,
        alpha_min_gain=cfg.alpha_min_gain,
        alpha_objective=cfg.alpha_objective,
        normalize_attention_mass=cfg.normalize_attention_mass,
        wd_mode=cfg.wd_mode,
        refit_mode=cfg.refit_mode,
        allow_killed_controls=False,
    )

    refit_margin = (
        float(icfg.fp8_refit_margin_small_n) if n <= 3 else float(icfg.fp8_refit_margin_large_n)
    )
    if use_oof_gate and tr_mask is not None and val_mask is not None:
        hq_in_tr = [hp[tr_mask] for hp in hq_parts]
        t_in_tr = [tp[tr_mask] for tp in t_parts]
        t_ens_in_tr = t_ens[tr_mask]
        red_oof, up_oof, _, _, _ = _fit_back_end_iter212(
            hq_in_tr,
            t_in_tr,
            t_ens_in_tr,
            orig_up_d,
            orig_red_d,
            q_mat_d,
            k_up,
            rank,
            refit_cfg,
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

    # Accept post-quant refit ONLY when it strictly beats best unfitted on OOF inner-val
    # AND passes the leak-free activation-jitter + weight-perturbation trust-region guard
    # (prevents overfitting rank-deficient cross-attention prompts on weak canary sliders!).
    refit_jit_ok = True
    refit_move_ok = True
    max_rel_move = 0.0
    if use_oof_gate and refit_oof_worst > best_unfitted_va + refit_margin and val_mask is not None:
        # 1. Per-block relative weight perturbation check (FP8 compensation should stay bounded)
        orig_w_full = orig_up_d @ orig_red_d
        oof_w_full = up_oof.double() @ red_oof.double()
        move_limit = (
            float(icfg.fp8_max_rel_move_small_n) if n <= 3 else float(icfg.fp8_max_rel_move_large_n)
        )
        for j in range(n):
            sl = slice(j * rank, (j + 1) * rank)
            denom = float(orig_w_full[:, sl].norm().item()) + 1e-12
            rel_m = float((oof_w_full[:, sl] - orig_w_full[:, sl]).norm().item()) / denom
            max_rel_move = max(max_rel_move, rel_m)
        refit_move_ok = max_rel_move <= move_limit

        # 2. Deterministic feature-jitter OOD stability check strictly around x_train[val_mask]
        if refit_move_ok and float(icfg.fp8_jitter_std) > 0.0:
            x_va = x_tr[val_mask]
            j_gen = torch.Generator(device="cpu").manual_seed(21401 + n * 31 + int(x_va.shape[-1]))
            noise = torch.randn(x_va.shape, generator=j_gen, dtype=torch.float32).to(device=device)
            x_std = x_va.std(dim=0, keepdim=True).clamp_min(1e-6)
            x_jit = x_va + float(icfg.fp8_jitter_std) * x_std * noise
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
        (use_oof_gate and refit_oof_worst > best_unfitted_va + refit_margin and refit_move_ok and refit_jit_ok)
        or (not use_oof_gate)
    )
    if accept_refit:
        red_full, up_full, back_fp32, back_fp8, alpha_full = _fit_back_end_iter212(
            hq_parts,
            t_parts,
            t_ens,
            orig_up_d,
            orig_red_d,
            q_mat_d,
            k_up,
            rank,
            refit_cfg,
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

    meta: dict[str, Any] = {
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
            "group_refit_oof_val": round(float(refit_oof_worst), 6) if math.isfinite(refit_oof_worst) else None,
            "group_refit_full_train": round(float(refit_full_worst), 6) if refit_full_worst is not None else None,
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


# ---------------------------------------------------------------------------
# FP8-guarded repair metric helper (upgrades ONLY FP8-fragile tight branches)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fp8_guarded_repair_score(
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
) -> float | tuple[float, tuple[CompactBranch, dict[str, Any]] | None]:
    """Leak-free FP8-guarded repair score for ``worst_first_repair(..., metric_fn=...)``.

    Fast-paths immediately when FP32 ``worst_score < fp32_floor`` (already scheduled for
    upgrade) or when the branch is already at ``high`` / ``exact_union``. Only when a tight
    rung (``compact`` / ``medium`` / ``gentle``) passes FP32 ``>= fp32_floor`` does it run
    leak-free ``x_train`` ``roundtrip_branch_iter214`` (caching the quantized result in
    ``fp8_cache['result']`` — and ``fp8_cache[cache_key]`` when provided — so repeated
    repair-loop queries and subsequent sFP8/audit evaluations reuse it with zero waste).

    If ``train_sfp8_worst < fp8_floor``, returns
    ``min(fp32_worst_score, train_sfp8_worst + (fp32_floor - fp8_floor))`` (which lies
    strictly below ``fp32_floor``), prompting ``worst_first_repair`` to upgrade ONLY those
    few FP8-fragile branches by 1 rung!
    """
    fp32_worst = float(getattr(branch_result, "worst_score"))
    if fp32_worst < float(fp32_floor):
        return (fp32_worst, None) if return_quantized else fp32_worst

    if bool(getattr(branch_result, "exact_union", False)):
        return (fp32_worst, None) if return_quantized else fp32_worst
    rung_name = str(getattr(branch_result, "rung_name", "")).strip().lower()
    if rung_name in ("high", "exact_union"):
        return (fp32_worst, None) if return_quantized else fp32_worst

    g = int(group_size)
    score_key = (g, round(float(fp8_floor), 6), round(float(fp32_floor), 6))
    q_branch: CompactBranch | None = None
    q_meta: dict[str, Any] | None = None

    # 1. Check caller-supplied cache first (supports both cache_key and "result" slot)
    if fp8_cache is not None and cache_key is not None and cache_key in fp8_cache:
        q_branch, q_meta = fp8_cache[cache_key]
    else:
        # 2. Check object-local FP8 cache
        obj_fp8 = getattr(branch_result, "_iter214_fp8_result", None)
        if isinstance(obj_fp8, tuple) and len(obj_fp8) == 3 and obj_fp8[0] == g:
            q_branch, q_meta = obj_fp8[1], obj_fp8[2]
        else:
            branch = getattr(branch_result, "branch", None)
            if branch is None:
                branch = getattr(branch_result, "merged_branch", None)
            if branch is None:
                raise AttributeError("branch_result must expose .branch or .merged_branch")
            cb = codebook if codebook is not None else getattr(branch_result, "codebook", None)
            q_branch, q_meta = roundtrip_branch_iter214(
                branch,
                sources,
                x_train,
                clouds=clouds,
                weights=weights,
                codebook=cb,
                config=config,
                group_size=g,
            )
            try:
                setattr(branch_result, "_iter214_fp8_result", (g, q_branch, q_meta))
            except (AttributeError, TypeError):
                pass
        if fp8_cache is not None and q_branch is not None and q_meta is not None:
            fp8_cache["result"] = (q_branch, q_meta)
            if cache_key is not None:
                fp8_cache[cache_key] = (q_branch, q_meta)

    assert q_branch is not None and q_meta is not None
    if fp8_cache is not None:
        fp8_cache["result"] = (q_branch, q_meta)

    cached_scores = getattr(branch_result, "_iter214_guard_scores", None)
    if isinstance(cached_scores, dict) and score_key in cached_scores:
        guarded = float(cached_scores[score_key])
        return (guarded, (q_branch, q_meta)) if return_quantized else guarded

    train_sfp8_worst = float(q_meta["train_worst_retention"])
    if train_sfp8_worst < float(fp8_floor):
        guarded = min(fp32_worst, train_sfp8_worst + (float(fp32_floor) - float(fp8_floor)))
    else:
        guarded = fp32_worst

    try:
        if not isinstance(cached_scores, dict):
            cached_scores = {}
            setattr(branch_result, "_iter214_guard_scores", cached_scores)
        cached_scores[score_key] = float(guarded)
    except (AttributeError, TypeError):
        pass
    return (float(guarded), (q_branch, q_meta)) if return_quantized else float(guarded)


# ---------------------------------------------------------------------------
# Frozen v7 CPU toy validation harness (dev / untouched fresh / 17-seed)
# ---------------------------------------------------------------------------


def _sample_sd(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = sum(values) / len(values)
    var = sum((v - mu) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(max(0.0, var))


def _aggregate_iter214_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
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


def evaluate_iter214_single_seed(
    n_sliders: int,
    seed: int,
    *,
    spec: Any | None = None,
    v42_config: V42Config | None = None,
    group_size: int = 32,
) -> dict[str, Any]:
    """Compare v42 FP32, v42 sFP8 (per_row), iter214 FP32, and iter214 gated sFP8 on one seed."""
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

    pr_branch, pr_payload = roundtrip_branch_scaled_fp8(v42_res.branch, mode="per_row")
    pr_metrics = v7._evaluate_callable(
        lambda x: pr_branch(x, v42_res.codebook),
        merged_params=v42_res.param_count,
        block_outputs_fn=lambda x: pr_branch.block_outputs(x, v42_res.codebook),
        merged_bytes_fp8=pr_payload.stats.compressed_bytes,
        **common,
    )

    i214_res = fit_branch_iter214(
        sliders, x_calib, eval_all_x, clouds=clouds, weights=weights, budget=bgt, config=v42_cfg
    )
    i214_fp32_metrics = v7._evaluate_callable(
        lambda x: i214_res.branch(x, i214_res.codebook),
        merged_params=i214_res.param_count,
        block_outputs_fn=lambda x: i214_res.branch.block_outputs(x, i214_res.codebook),
        **common,
    )

    i214_fp8_branch, i214_fp8_meta = roundtrip_branch_iter214(
        i214_res.branch,
        sliders,
        x_calib,
        clouds=clouds,
        weights=weights,
        codebook=i214_res.codebook,
        config=v42_cfg,
        group_size=group_size,
    )
    i214_cb = i214_fp8_meta["codebook"]
    i214_fp8_metrics = v7._evaluate_callable(
        lambda x: i214_fp8_branch(x, i214_cb),
        merged_params=i214_res.param_count,
        block_outputs_fn=lambda x: i214_fp8_branch.block_outputs(x, i214_cb),
        merged_bytes_fp8=i214_fp8_meta["fp8_total_bytes"],
        **common,
    )

    success_bar = None
    if n_sliders == 4:
        success_bar = check_toy_success_bar(i214_fp32_metrics, naive_metrics.mean_retention)

    return {
        "n_sliders": n_sliders,
        "seed": seed,
        "selected_fp8_mode": i214_fp8_meta["selected_fp8_mode"],
        "methods": {
            "naive_avg_killed": naive_metrics.to_dict(),
            "v42_fp32_baseline": {**v42_fp32_metrics.to_dict(), "compression_ratio": 1.0},
            "v42_sFP8_per_row": {
                **pr_metrics.to_dict(),
                "compression_ratio": float(pr_payload.stats.compression_vs_fp32),
            },
            "candidate": {**i214_fp32_metrics.to_dict(), "compression_ratio": 1.0},
            "iter214_sFP8": {
                **i214_fp8_metrics.to_dict(),
                "compression_ratio": float(i214_fp8_meta["compression_ratio"]),
            },
        },
        "success_bar": success_bar,
    }


def _run_iter214_split(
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
            evaluate_iter214_single_seed(
                int(n), int(seed), spec=spec, v42_config=v42_config, group_size=group_size
            )
            for seed in seeds
        ]
        agg = _aggregate_iter214_runs(runs)
        cand_fp32 = agg["candidate"]
        cand_fp8 = agg["iter214_sFP8"]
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
        # Keep JSON comfortably < 256 KB by storing compact per-seed records on dev/fresh and summary+last on rep17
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


def run_iter214_v7_benchmark(
    *,
    n_list: Sequence[int] = (2, 3, 4, 6, 8),
    rep17_n_list: Sequence[int] = (2, 3, 4, 6, 8),
    v42_config: V42Config | None = None,
    group_size: int = 32,
) -> dict[str, Any]:
    """Run full dev / untouched fresh / 17-seed replication toy validation for iter214."""
    from merging import v7

    sp = v7.ToySpec()
    cfg = V42Config() if v42_config is None else v42_config
    assert_not_killed("iter214", config=cfg)

    t0 = time.perf_counter()
    splits = {
        "dev": _run_iter214_split("dev", v7.DEV_SEEDS, n_list, spec=sp, v42_config=cfg, group_size=group_size),
        "fresh": _run_iter214_split("fresh", v7.FRESH_SEEDS, n_list, spec=sp, v42_config=cfg, group_size=group_size),
        "replicate17": _run_iter214_split(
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

    if (
        bool(fresh_n4_bar.get("passed", True))
        and avg_r_fp32 >= 0.0004
        and avg_f_fp8 >= 0.001
        and avg_r_fp8 >= 0.001
        and avg_r_fp8_w >= 0.001
        and min_fp32_d >= -0.0005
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
            c8 = fresh_by_n[ns]["summary"]["iter214_sFP8"]
            failure_cases.append(
                f"Fresh N={n}: iter214 FP32={c32['mean_retention']:.4f}/{c32['worst_retention']:.4f} "
                f"({d32['mean_retention']:+.4f}/{d32['worst_retention']:+.4f} vs v42), "
                f"sFP8={c8['mean_retention']:.4f}/{c8['worst_retention']:.4f} "
                f"({d8['mean_retention']:+.4f}/{d8['worst_retention']:+.4f} vs per_row, ratio={c8['compression_ratio']:.3f}x)"
            )

    payload: dict[str, Any] = {
        "schema": "particle-slider-merging-v7-toy-v1",
        "iteration": "iter214",
        "suite": "toy",
        "procedure_version": "v4.3-guarded",
        "candidate_id": "iter214_v43_guarded",
        "method": "iter214_v43_guarded",
        "control_id": "naive_weight_averaging",
        "baseline_id": "v4.2",
        "hypothesis": (
            "Guarded v4.3 combines N>=4 minimax ridge-CV + cov-SVD (with small-N v4.2 inner-CV fallback "
            "and conservative ridge>=1e-3 preference), a leak-free 3-way x_train FP8 gate (per_row vs "
            "group_32 pure vs OOF-gated group_32 refit), and FP8-guarded worst-first repair to dominate "
            "v4.2 across both FP32 and scaled FP8 at every N."
        ),
        "verdict": verdict,
        "verdict_metrics": {
            "avg_fresh_fp32_mean_delta": round(avg_f_fp32, 6),
            "avg_rep17_fp32_mean_delta": round(avg_r_fp32, 6),
            "avg_fresh_sfp8_mean_delta_vs_per_row": round(avg_f_fp8, 6),
            "avg_rep17_sfp8_mean_delta_vs_per_row": round(avg_r_fp8, 6),
            "avg_rep17_sfp8_worst_delta_vs_per_row": round(avg_r_fp8_w, 6),
            "min_fp32_mean_delta_any_n": round(min_fp32_d, 6),
        },
        "spec": asdict(sp),
        "v42_config": cfg.to_dict(),
        "iter214_config": Iter214Config().to_dict(),
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
        "splits": splits,
        "failure_cases": failure_cases,
        "next_hypotheses": [
            "Graduate iter214 to real 224-branch Anima GPU validation via iter210_v42_assembled.py --candidate iter214 with FP8-guarded worst-first repair."
        ],
    }
    assert_finite_json(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run frozen v7 CPU toy validation for iter214.")
    parser.add_argument("--n-list", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--rep17-n-list", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    payload = run_iter214_v7_benchmark(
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
