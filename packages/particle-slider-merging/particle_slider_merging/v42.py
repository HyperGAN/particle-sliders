"""Procedure v4.2: Block-union compression with per-branch anchored ridge/TSVD refit.

Implements the seven-step champion procedure:
1. Block-union (never weight averaging)
2. Attention-mass-weighted particle clustering
3. Gradient-importance hidden pruning
4. Per-source Wd rank factorisation (never shared Wd basis)
5. Per-branch anchored ridge/TSVD refit (anchor weights normalized by target energy)
6. Scalar alpha check (vector alpha is killed)
7. Worst-first repair (repair.py) + optional scaled FP8 storage (fp8.py)
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import torch
from torch import nn

from .metrics import compute_moments, count_parameters
from .solver import (
    Budget,
    CompactBlock,
    CompactBranch,
    attention_mass,
    important_units,
    retention,
    weighted_centers,
)


class KilledFamilyError(ValueError):
    """Raised when a killed merging family is requested outside explicit controls."""

    def __init__(self, family: str, message: str) -> None:
        self.family = family
        super().__init__(f"[KILLED FAMILY: {family}] {message}")


KILLED_FAMILIES: dict[str, str] = {
    "weight_averaging": (
        "Weight averaging (naive, permutation, TIES, DARE, Fisher, RegMean) destroys "
        "unaligned routed particle networks (collapses to 0.354/0.164/0.086/0.043 at N=2/3/4/6)."
    ),
    "global_only_mirage_refit": (
        "Global ensemble-only refits allow cross-block cancellation ('mirage merges') "
        "that hide catastrophic per-slider / Dusk canary loss and break strength rescaling."
    ),
    "shared_wd_basis": (
        "Sharing Wd down-projection bases across sliders loses concept-specific input subspaces."
    ),
    "weighted_refit": (
        "Ad-hoc sample-weighted global refits fail to protect weak sliders and underperform anchored ridge."
    ),
    "extended_affine_refit": (
        "Extended affine refits overfit calibration probes and inflate unrelated drift."
    ),
    "plain_ls_refit": (
        "Unregularized plain least-squares / unconditioned pinv explodes under collinear activations (to -28.6)."
    ),
    "vector_alpha": (
        "Per-branch / per-slider vector alpha overfits calibration splits; scalar alpha only."
    ),
    "unscaled_fp8": (
        "Unscaled FP8 zeroes small adapter weights and overflows large weights; scaled FP8 is mandatory."
    ),
}

_WEIGHT_AVG_ALIASES = frozenset(
    {
        "weight_averaging",
        "weight_avg",
        "naive_avg",
        "naive_averaging",
        "perm_avg",
        "permutation_avg",
        "ties",
        "dare",
        "fisher",
        "regmean",
    }
)


@dataclass(frozen=True)
class V42Config:
    anchor_weight: float = 1.0
    ensemble_weight: float = 1.0
    ridge: float = 5e-4
    tsvd_rtol: float = 1e-4
    prior_shrinkage: bool = True
    balance_up_svd: bool = True
    energy_eps: float = 1e-12
    probe_cap: int = 1024
    alpha_check: bool = True
    alpha_mode: str = "scalar"
    alpha_grid: tuple[float, ...] = (0.75, 0.85, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1, 1.15, 1.25)
    alpha_min_gain: float = 1e-4
    alpha_objective: str = "min_worst"
    normalize_attention_mass: bool = True
    wd_mode: str = "per_source"
    refit_mode: str = "anchored_ridge"
    allow_killed_controls: bool = False

    def validate(self) -> None:
        if self.wd_mode != "per_source":
            raise KilledFamilyError(
                "shared_wd_basis",
                f"wd_mode={self.wd_mode!r} is forbidden; use per-source Wd SVD ('per_source').",
            )
        if self.alpha_mode not in ("scalar", "none"):
            raise KilledFamilyError(
                "vector_alpha",
                f"alpha_mode={self.alpha_mode!r} is forbidden; only scalar alpha ('scalar' or 'none') is permitted.",
            )
        if self.refit_mode in ("weighted", "weighted_refit"):
            raise KilledFamilyError(
                "weighted_refit",
                f"refit_mode={self.refit_mode!r} is a killed family.",
            )
        if self.refit_mode in ("extended_affine", "extended_affine_refit"):
            raise KilledFamilyError(
                "extended_affine_refit",
                f"refit_mode={self.refit_mode!r} is a killed family.",
            )
        if self.refit_mode in _WEIGHT_AVG_ALIASES:
            raise KilledFamilyError(
                "weight_averaging",
                f"refit_mode={self.refit_mode!r} is a killed weight-averaging family.",
            )
        if self.refit_mode in ("plain_ls", "plain_ls_refit"):
            if not self.allow_killed_controls:
                raise KilledFamilyError(
                    "plain_ls_refit",
                    "Plain unconditioned LS refit is killed (explodes to -28.6); "
                    "pass allow_killed_controls=True only for negative-control diagnostics.",
                )
            return
        if self.refit_mode in ("global_only", "global_only_mirage", "global_only_mirage_refit"):
            if not self.allow_killed_controls:
                raise KilledFamilyError(
                    "global_only_mirage_refit",
                    "Global ensemble-only refit is killed ('mirage merge'); "
                    "pass allow_killed_controls=True only for negative-control diagnostics.",
                )
            return
        if self.refit_mode != "anchored_ridge":
            raise ValueError(f"Unknown refit_mode: {self.refit_mode!r}")

        if not math.isfinite(self.anchor_weight) or self.anchor_weight < 0.0:
            raise ValueError("anchor_weight must be a finite non-negative number")
        if self.anchor_weight == 0.0 and not self.allow_killed_controls:
            raise KilledFamilyError(
                "global_only_mirage_refit",
                "anchor_weight == 0 disables per-branch anchoring (killed mirage merge).",
            )
        if not math.isfinite(self.ridge) or self.ridge < 0.0:
            raise ValueError("ridge must be a finite non-negative number")
        if not math.isfinite(self.tsvd_rtol) or self.tsvd_rtol < 0.0:
            raise ValueError("tsvd_rtol must be a finite non-negative number")
        if self.ridge == 0.0 and self.tsvd_rtol == 0.0 and not self.allow_killed_controls:
            raise KilledFamilyError(
                "plain_ls_refit",
                "At least one of ridge > 0 or tsvd_rtol > 0 is mandatory; plain LS is killed.",
            )
        if self.probe_cap < 1:
            raise ValueError("probe_cap must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BranchFitResult:
    branch: CompactBranch
    codebook: torch.Tensor
    budget: Budget
    alpha: float
    ensemble_moments: torch.Tensor
    block_moments: list[torch.Tensor]
    ensemble_retention: float
    block_retentions: list[float]
    min_block_retention: float
    mean_block_retention: float
    worst_score: float
    param_count: int
    single_param_count: int
    summed_singles_param_count: int
    size_vs_single: float
    size_vs_summed: float
    condition_number: float
    truncated_eigs: int
    rung_name: str = "v42"
    exact_union: bool = False


def _safe_retention(moments: torch.Tensor, alpha: float = 1.0) -> float:
    energy = float(moments[2].item())
    if energy <= 0.0:
        pred = float(moments[0].item())
        return 1.0 if pred == 0.0 else 0.0
    return float(retention(moments, float(alpha)).item())


def _branch_storage_params(branch: CompactBranch) -> int:
    total = count_parameters(branch)
    for block in branch.blocks:
        own = getattr(block, "own_particles", None)
        if own is not None:
            total += int(own.numel())
    return total


def _hidden_linear_indices(net: nn.Sequential) -> list[int]:
    return [idx for idx, layer in enumerate(net) if isinstance(layer, nn.Linear)]


@torch.no_grad()
def build_attention_codebook(
    sources: Sequence[nn.Module],
    clouds: Sequence[torch.Tensor],
    down_inputs: Sequence[torch.Tensor],
    count: int,
    *,
    normalize_mass: bool = True,
    sample_stride: int = 1,
) -> torch.Tensor:
    """Cluster concatenated source particle clouds weighted by attention mass."""
    if len(sources) != len(clouds) or len(sources) != len(down_inputs):
        raise ValueError("sources, clouds, and down_inputs must have matching lengths")
    stride = max(1, int(sample_stride))
    device = down_inputs[0].device
    points_list: list[torch.Tensor] = []
    masses_list: list[torch.Tensor] = []
    for source, cloud, u in zip(sources, clouds, down_inputs, strict=True):
        c = cloud.detach().to(device=device, dtype=torch.float32)
        u_sub = u[::stride].detach().to(device=device, dtype=torch.float32)
        m = attention_mass(source, u_sub, c).float()
        if normalize_mass:
            m = m / m.sum().clamp_min(1e-12)
        points_list.append(c)
        masses_list.append(m)
    all_points = torch.cat(points_list, dim=0)
    all_mass = torch.cat(masses_list, dim=0)
    return weighted_centers(all_points, all_mass, int(count)).detach()


@torch.no_grad()
def build_multibranch_codebook(
    branch_sources: Sequence[Sequence[nn.Module]],
    clouds: Sequence[torch.Tensor],
    branch_down_inputs: Sequence[Sequence[torch.Tensor]],
    count: int,
    *,
    normalize_mass: bool = True,
    sample_stride: int = 8,
) -> torch.Tensor:
    """Aggregate attention mass across multiple branches (e.g. 224 Anima branches) and cluster."""
    if not branch_sources or len(branch_sources) != len(branch_down_inputs):
        raise ValueError("branch_sources and branch_down_inputs must be non-empty and equal length")
    n_sliders = len(clouds)
    stride = max(1, int(sample_stride))
    device = clouds[0].device
    cloud_f = [c.detach().to(device=device, dtype=torch.float32) for c in clouds]
    totals = [torch.zeros(c.shape[0], device=device, dtype=torch.float64) for c in cloud_f]
    for sources_b, downs_b in zip(branch_sources, branch_down_inputs, strict=True):
        for j, (src, u) in enumerate(zip(sources_b, downs_b, strict=True)):
            u_sub = u[::stride].detach().to(device=device, dtype=torch.float32)
            totals[j] += attention_mass(src, u_sub, cloud_f[j]).double()
    masses: list[torch.Tensor] = []
    for m in totals:
        mf = m.float()
        if normalize_mass:
            mf = mf / mf.sum().clamp_min(1e-12)
        masses.append(mf)
    return weighted_centers(torch.cat(cloud_f, dim=0), torch.cat(masses, dim=0), int(count)).detach()


def select_scalar_alpha(
    ensemble_moments: torch.Tensor,
    block_moments: Sequence[torch.Tensor],
    *,
    grid: Sequence[float] = (0.75, 0.85, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1, 1.15, 1.25),
    min_gain: float = 1e-4,
    alpha_mode: str = "scalar",
    objective: str = "min_worst",
) -> float:
    """Select one strictly scalar alpha optimizing ensemble and per-branch retention."""
    if alpha_mode == "none":
        return 1.0
    if alpha_mode != "scalar":
        raise KilledFamilyError(
            "vector_alpha",
            f"alpha_mode={alpha_mode!r} is killed; scalar alpha only.",
        )

    candidates = [float(a) for a in grid if math.isfinite(float(a)) and float(a) > 0.0]
    if 1.0 not in candidates:
        candidates.append(1.0)
    # Include closed-form scalar maximizer of ensemble retention clamped to grid bounds.
    p_ens = float(ensemble_moments[0].item())
    c_ens = float(ensemble_moments[1].item())
    if p_ens > 1e-18 and c_ens > 0.0:
        lo, hi = min(candidates), max(candidates)
        a_star = max(lo, min(hi, c_ens / p_ens))
        candidates.append(a_star)

    def _score(alpha: float) -> tuple[float, float]:
        ens = _safe_retention(ensemble_moments, alpha)
        blks = [_safe_retention(m, alpha) for m in block_moments]
        min_blk = min(blks) if blks else ens
        if objective == "balanced":
            primary = 0.5 * ens + 0.5 * min_blk
        else:
            primary = min(ens, min_blk)
        return primary, ens

    base_primary, base_ens = _score(1.0)
    best_alpha = 1.0
    best_primary = base_primary
    best_ens = base_ens
    for a in candidates:
        prim, ens = _score(a)
        if prim > best_primary + 1e-12 or (abs(prim - best_primary) <= 1e-12 and ens > best_ens):
            best_primary = prim
            best_ens = ens
            best_alpha = a

    if best_primary < base_primary + float(min_gain):
        return 1.0
    return float(best_alpha)


def _solve_anchored_ridge_tsvd(
    features: torch.Tensor,
    feature_parts: Sequence[torch.Tensor],
    t_ens: torch.Tensor,
    t_parts: Sequence[torch.Tensor],
    prior: torch.Tensor,
    cfg: V42Config,
) -> tuple[torch.Tensor, float, int]:
    """Solve block-coupled per-branch anchored normal equations with Jacobi+TSVD+ridge."""
    nr, _ = prior.shape
    rank = feature_parts[0].shape[1]
    prior_parts = prior.split(rank, dim=0)

    if cfg.refit_mode in ("plain_ls", "plain_ls_refit"):
        # Explicit negative control: unregularized plain LS (can explode under ill-conditioning).
        r_ens = t_ens - features @ prior
        sol = torch.linalg.pinv(features, rtol=0.0) @ r_ens
        svals = torch.linalg.svdvals(features)
        cond = float((svals[0] / svals[-1].clamp_min(1e-30)).item()) if len(svals) else 1.0
        return prior + sol, cond, 0

    use_anchors = cfg.refit_mode == "anchored_ridge" and cfg.anchor_weight > 0.0
    h_mat = torch.zeros((nr, nr), dtype=torch.float64, device=features.device)
    g_mat = torch.zeros((nr, t_ens.shape[1]), dtype=torch.float64, device=features.device)

    e_ens_raw = float(t_ens.square().sum().item())
    if e_ens_raw > 0.0 and cfg.ensemble_weight > 0.0:
        a_ens = float(cfg.ensemble_weight) / (e_ens_raw + float(cfg.energy_eps))
        rhs_ens = (t_ens - features @ prior) if cfg.prior_shrinkage else t_ens
        h_mat = h_mat + a_ens * (features.T @ features)
        g_mat = g_mat + a_ens * (features.T @ rhs_ens)

    if use_anchors:
        for j, (fj, tj, w0j) in enumerate(zip(feature_parts, t_parts, prior_parts, strict=True)):
            ej_raw = float(tj.square().sum().item())
            if ej_raw <= 0.0:
                continue
            aj = float(cfg.anchor_weight) / (ej_raw + float(cfg.energy_eps))
            sl = slice(j * rank, (j + 1) * rank)
            rhs_j = (tj - fj @ w0j) if cfg.prior_shrinkage else tj
            h_mat[sl, sl] = h_mat[sl, sl] + aj * (fj.T @ fj)
            g_mat[sl, :] = g_mat[sl, :] + aj * (fj.T @ rhs_j)

    h_mat = 0.5 * (h_mat + h_mat.T)
    diag = h_mat.diagonal()
    if float(diag.max().item()) <= 0.0:
        return prior.clone(), 1.0, nr

    # Scale-invariant Jacobi diagonal preconditioning so strong and weak sliders
    # experience identical relative ridge damping and TSVD truncation.
    inv_sqrt = diag.clamp_min(1e-18).rsqrt()
    h_norm = (inv_sqrt[:, None] * h_mat) * inv_sqrt[None, :]
    h_norm = 0.5 * (h_norm + h_norm.T)

    eigvals, eigvecs = torch.linalg.eigh(h_norm)
    max_eig = float(eigvals.max().clamp_min(1e-18).item())
    cutoff = float(cfg.tsvd_rtol) * max_eig
    keep = eigvals >= cutoff
    truncated = int((~keep).sum().item())
    if not bool(keep.any()):
        return prior.clone(), float("inf"), truncated

    damped = eigvals + float(cfg.ridge)
    inv_eigs = torch.where(keep, 1.0 / damped.clamp_min(1e-18), torch.zeros_like(eigvals))
    min_kept = float(eigvals[keep].min().item())
    cond_eff = float((max_eig + cfg.ridge) / max(min_kept + cfg.ridge, 1e-18))

    rhs_norm = inv_sqrt[:, None] * g_mat
    sol_norm = eigvecs @ (inv_eigs[:, None] * (eigvecs.T @ rhs_norm))
    delta_w = inv_sqrt[:, None] * sol_norm
    fit = (prior + delta_w) if cfg.prior_shrinkage else delta_w
    return fit, cond_eff, truncated


def _factor_up_projection(
    fit: torch.Tensor,
    feature_parts: Sequence[torch.Tensor],
    t_parts: Sequence[torch.Tensor],
    up_rank: int,
    *,
    balance_by_energy: bool = True,
    energy_eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Factor fit.T (q, N*r) into left (q, k) and reduce (k, N*r) with orthonormal reduce rows."""
    mat = fit.T  # (q, N*r) FP64
    q_dim, nr = mat.shape
    k = min(int(up_rank), q_dim, nr)
    rank = feature_parts[0].shape[1]

    if k == min(q_dim, nr) or not balance_by_energy:
        u, s, vh = torch.linalg.svd(mat, full_matrices=False)
        left = u[:, :k] * s[:k]
        reduce_w = vh[:k]
        return left, reduce_w

    # Balance block columns by sqrt(||F_j||^2 / ||T_j||^2) so weak sliders (e.g. Dusk)
    # are not dropped during rank-k up-projection truncation.
    scales = []
    for fj, tj in zip(feature_parts, t_parts, strict=True):
        f_en = float(fj.square().sum().item())
        t_en = float(tj.square().sum().item())
        c = math.sqrt((f_en + energy_eps) / (t_en + energy_eps))
        c = max(1e-6, min(1e6, c))
        scales.append(torch.full((rank,), c, dtype=torch.float64, device=mat.device))
    col_scale = torch.cat(scales, dim=0)
    scaled_mat = mat * col_scale[None, :]
    u, s, vh = torch.linalg.svd(scaled_mat, full_matrices=False)
    a_hat = u[:, :k] * s[:k]  # (q, k)
    b_hat = vh[:k] / col_scale[None, :]  # (k, N*r)
    # Re-orthonormalize reduce rows losslessly via QR of b_hat.T.
    qb, rb = torch.linalg.qr(b_hat.T, mode="reduced")  # qb: (N*r, k), rb: (k, k)
    left = a_hat @ rb.T
    reduce_w = qb.T
    return left, reduce_w


@torch.no_grad()
def fit_branch_v42(
    sources: Sequence[nn.Module],
    down_inputs: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor] | None = None,
    *,
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
    codebook: torch.Tensor | None = None,
    budget: Budget,
    held_down_inputs: Sequence[torch.Tensor] | None = None,
    held_targets: Sequence[torch.Tensor] | None = None,
    config: V42Config | None = None,
    rung_name: str = "v42",
    exact_union: bool = False,
) -> BranchFitResult:
    """Fit one merged CompactBranch using Procedure v4.2.

    Args:
        sources: N source branch modules (each with .down, .routed, .up).
        down_inputs: N tensors of training down-projections u_j = down_j(x_train).
        targets: Optional N tensors of training output targets (B, D_out). If None,
            computed exact in QR subspace from sources and clouds.
        clouds: N source particle clouds (M_j, d_p).
        weights: Optional N signed slider scales (defaults to all 1.0).
        codebook: Optional shared particle codebook (K, d_p). Built via attention-mass
            clustering if None.
        budget: Compression budget (clamped safely to native dimensions).
        held_down_inputs: Optional N tensors of held-out down-projections for evaluation
            (strictly never used during fitting or scalar alpha selection).
        held_targets: Optional N tensors of held-out output targets.
        config: V42Config controlling anchoring, ridge/TSVD, pruning, and alpha check.
        rung_name: Label for repair/budget tracking.
        exact_union: If True, builds a lossless exact block-union (no pruning/Wd truncation,
            per-block native clouds) with retention = 1.0.
    """
    cfg = V42Config() if config is None else config
    cfg.validate()

    n = len(sources)
    if n < 2:
        raise ValueError("Procedure v4.2 requires at least 2 source sliders")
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

    if exact_union:
        eff_budget = Budget(
            particles=max(int(c.shape[0]) for c in clouds),
            hidden=native_hidden,
            down=rank,
            up=min(d_out, n * rank),
        )
    else:
        eff_budget = Budget(
            particles=min(max(1, int(budget.particles)), total_particles),
            hidden=min(max(1, int(budget.hidden)), native_hidden),
            down=min(max(1, int(budget.down)), rank),
            up=min(max(1, int(budget.up)), d_out, n * rank),
        )

    # Step 2: Attention-mass-weighted particle clustering (shared codebook)
    if codebook is None:
        book = build_attention_codebook(
            sources,
            clouds,
            down_inputs,
            eff_budget.particles,
            normalize_mass=cfg.normalize_attention_mass,
        )
    else:
        book = codebook.detach().to(device=device, dtype=torch.float32)

    # Steps 1, 3, 4: Independent blocks + per-source Wd SVD + gradient-importance hidden pruning
    blocks: list[CompactBlock] = []
    bases: list[torch.Tensor] = []
    clouds_dev = [c.detach().to(device=device, dtype=torch.float32) for c in clouds]
    downs_dev = [u.detach().to(device=device, dtype=torch.float32) for u in down_inputs]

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
            own_particles=cloud if exact_union else None,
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

    # QR reduction of concatenated up projections preserves Euclidean errors exactly
    up_cat = torch.cat(
        [
            src.up.weight.detach().to(device=device, dtype=torch.float32) * w
            for src, w in zip(sources, w_list, strict=True)
        ],
        dim=1,
    )
    q_mat, r_mat = torch.linalg.qr(up_cat, mode="reduced")
    q_dim = r_mat.shape[0]
    k_up = min(eff_budget.up, q_dim, r_mat.shape[1])
    branch = CompactBranch(blocks, d_out, rank, k_up, particles=book).to(device=device, dtype=torch.float32)
    r_parts = r_mat.split(rank, dim=1)

    def _compute_targets_q(
        u_list: Sequence[torch.Tensor],
        explicit_targets: Sequence[torch.Tensor] | None,
    ) -> list[torch.Tensor]:
        if explicit_targets is not None:
            q_d = q_mat.double()
            return [t.detach().to(device=device, dtype=torch.float64) @ q_d for t in explicit_targets]
        out: list[torch.Tensor] = []
        for src, u, cloud, rp in zip(sources, u_list, clouds_dev, r_parts, strict=True):
            h_src = src.routed(u, cloud).double()
            out.append(h_src @ rp.double().T)
        return out

    def _compute_block_features(u_list: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        feats: list[torch.Tensor] = []
        for block, u, basis in zip(branch.blocks, u_list, bases, strict=True):
            u_proj = u if eff_budget.down == rank else (u @ basis) @ basis.T
            feats.append(block.features(u_proj, book).double())
        return feats

    train_t_parts = _compute_targets_q(downs_dev, targets)
    train_t_ens = torch.stack(train_t_parts, dim=0).sum(0)
    train_f_parts = _compute_block_features(downs_dev)
    train_f_all = torch.cat(train_f_parts, dim=-1)

    # Step 5: Per-branch anchored ridge/TSVD refit (skipped for lossless exact_union)
    prior = r_mat.T.double()
    if exact_union:
        fit = prior
        cond_eff = 1.0
        truncated_eigs = 0
        left_d, reduce_d = _factor_up_projection(
            fit, train_f_parts, train_t_parts, k_up, balance_by_energy=False
        )
    else:
        fit, cond_eff, truncated_eigs = _solve_anchored_ridge_tsvd(
            train_f_all,
            train_f_parts,
            train_t_ens,
            train_t_parts,
            prior,
            cfg,
        )
        left_d, reduce_d = _factor_up_projection(
            fit,
            train_f_parts,
            train_t_parts,
            k_up,
            balance_by_energy=cfg.balance_up_svd,
            energy_eps=cfg.energy_eps,
        )

    branch.reduce.weight.copy_(reduce_d.float())
    branch.up.weight.copy_((q_mat.double() @ left_d).float())
    refit_q = left_d @ reduce_d  # (q, N*r) FP64

    # Step 6: Scalar alpha check strictly on training moments (never leaks held!)
    if exact_union or not cfg.alpha_check or cfg.alpha_mode == "none":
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

    # Evaluate on held-out split if provided (else training split)
    if held_down_inputs is not None:
        eval_downs = [u.detach().to(device=device, dtype=torch.float32) for u in held_down_inputs]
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
        rung_name="exact_union" if exact_union else rung_name,
        exact_union=bool(exact_union),
    )


@torch.no_grad()
def fit_branch_v42_from_x(
    sources: Sequence[nn.Module],
    x_train: torch.Tensor,
    x_held: torch.Tensor | None = None,
    *,
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
    codebook: torch.Tensor | None = None,
    budget: Budget,
    config: V42Config | None = None,
    rung_name: str = "v42",
    exact_union: bool = False,
) -> BranchFitResult:
    """Convenience wrapper that projects raw activations x_train / x_held through each source.down."""
    x_tr = x_train.detach().float()
    train_downs = [src.down(x_tr) for src in sources]
    held_downs = None
    if x_held is not None:
        x_he = x_held.detach().float()
        held_downs = [src.down(x_he) for src in sources]
    return fit_branch_v42(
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
