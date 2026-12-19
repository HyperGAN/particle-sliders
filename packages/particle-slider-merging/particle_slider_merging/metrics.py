"""Frozen metrics for the Sliders Merge Leaderboard (toy & real 224-branch Anima)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .solver import retention as solver_retention


def assert_finite_json(obj: Any, *, path: str = "$") -> None:
    """Recursively assert that no NaN or Inf floats exist in a JSON payload."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_finite_json(v, path=f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_finite_json(item, path=f"{path}[{idx}]")
        return
    raise TypeError(f"Unsupported JSON value type at {path}: {type(obj).__name__}")


def count_parameters(obj: nn.Module | Mapping[str, torch.Tensor]) -> int:
    """Count total scalar elements across parameters (or state_dict tensors)."""
    if isinstance(obj, nn.Module):
        return int(sum(p.numel() for p in obj.parameters()))
    if isinstance(obj, Mapping):
        return int(sum(int(v.numel()) for v in obj.values() if isinstance(v, torch.Tensor)))
    raise TypeError(f"Expected nn.Module or tensor mapping, got {type(obj).__name__}")


def compute_moments(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Return FP64 3-vector [||pred||^2, <pred, truth>, ||truth||^2] on CPU."""
    p = pred.detach().double()
    t = truth.detach().double()
    return torch.stack((p.square().sum(), (p * t).sum(), t.square().sum())).cpu()


def relative_retention(pred: torch.Tensor, truth: torch.Tensor, alpha: float = 1.0) -> float:
    """Compute 1 - ||alpha * pred - truth||^2 / ||truth||^2 in FP64."""
    moments = compute_moments(pred, truth)
    energy = float(moments[2].item())
    if energy <= 0.0:
        err = float((alpha * pred.detach().double() - truth.detach().double()).square().sum().item())
        return 1.0 if err == 0.0 else 0.0
    return float(solver_retention(moments, float(alpha)).item())


@dataclass(frozen=True)
class SizeMetrics:
    merged_params: int
    single_params: int
    summed_singles_params: int
    size_vs_single: float
    size_vs_summed: float
    merged_bytes_fp32: int
    merged_bytes_fp16: int
    merged_bytes_fp8: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_size_metrics(
    merged_params: int,
    single_params: int,
    n_sliders: int,
    *,
    merged_bytes_fp8: int | None = None,
) -> SizeMetrics:
    """Build exact parameter & byte accounting relative to single and summed singles."""
    if single_params <= 0 or n_sliders < 1:
        raise ValueError("single_params and n_sliders must be positive")
    summed = int(single_params) * int(n_sliders)
    merged = int(merged_params)
    return SizeMetrics(
        merged_params=merged,
        single_params=int(single_params),
        summed_singles_params=summed,
        size_vs_single=float(merged / single_params),
        size_vs_summed=float(merged / summed),
        merged_bytes_fp32=merged * 4,
        merged_bytes_fp16=merged * 2,
        merged_bytes_fp8=None if merged_bytes_fp8 is None else int(merged_bytes_fp8),
    )


@dataclass(frozen=True)
class ToyMetrics:
    n_sliders: int
    per_slider_retention: list[float]
    mean_retention: float
    worst_retention: float
    block_contribution_retention: list[float]
    ensemble_retention: float
    cross_interference: float
    unrelated_drift: float
    size: SizeMetrics
    oracle_gap: float | None = None
    oracle_worst_gap: float | None = None
    passes_success_bar: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        assert_finite_json(d)
        return d


def compute_toy_metrics(
    *,
    merged_concept_outputs: Sequence[torch.Tensor],
    solo_concept_outputs: Sequence[torch.Tensor],
    ensemble_all_output: torch.Tensor,
    merged_all_output: torch.Tensor,
    unrelated_output: torch.Tensor,
    size: SizeMetrics,
    block_outputs_all: Sequence[torch.Tensor] | None = None,
    solo_outputs_all: Sequence[torch.Tensor] | None = None,
    concept_subspaces: Sequence[torch.Tensor] | None = None,
    oracle_mean: float | None = None,
    oracle_worst: float | None = None,
) -> ToyMetrics:
    """Compute all frozen toy metrics from evaluated predictions and targets.

    Args:
        merged_concept_outputs: List[N] of merged adapter deltas evaluated on each slider's
            own concept probes X_j.
        solo_concept_outputs: List[N] of ground-truth solo slider j deltas on X_j.
        ensemble_all_output: Ground-truth ensemble sum delta on the union evaluation set.
        merged_all_output: Merged adapter delta on the union evaluation set.
        unrelated_output: Merged adapter delta on unrelated/neutral probes X_unrel.
        size: Parameter & byte size metrics.
        block_outputs_all: Optional List[N] of per-block outputs on the union evaluation set
            (for block-contribution retention, catching mirage merges).
        solo_outputs_all: Optional List[N] of per-slider true deltas on the union evaluation set.
        concept_subspaces: Optional List[N] of orthonormal basis matrices (D_out, d_c) for each
            slider's output concept subspace, used to compute model-agnostic cross-interference.
    """
    n = len(solo_concept_outputs)
    if len(merged_concept_outputs) != n or n < 1:
        raise ValueError("merged_concept_outputs and solo_concept_outputs must have equal length >= 1")

    per_slider = [
        relative_retention(pred, truth)
        for pred, truth in zip(merged_concept_outputs, solo_concept_outputs, strict=True)
    ]
    mean_ret = float(sum(per_slider) / n)
    worst_ret = float(min(per_slider))
    ens_ret = relative_retention(merged_all_output, ensemble_all_output)

    if block_outputs_all is not None and solo_outputs_all is not None:
        block_ret = [
            relative_retention(b_out, s_out)
            for b_out, s_out in zip(block_outputs_all, solo_outputs_all, strict=True)
        ]
    else:
        block_ret = list(per_slider)

    # Cross-interference: unintended output energy leaked onto other sliders' concept
    # directions when querying slider j's probes X_j.
    eps = 1e-12
    cross_terms: list[float] = []
    if concept_subspaces is not None and len(concept_subspaces) == n and n > 1:
        mean_per_sample_energy = [
            float(truth.detach().double().square().sum().item()) / max(1, int(truth.shape[0]))
            for truth in solo_concept_outputs
        ]
        for j in range(n):
            err_j = (
                merged_concept_outputs[j].detach().double()
                - solo_concept_outputs[j].detach().double()
            )
            n_rows = max(1, int(err_j.shape[0]))
            for k in range(n):
                if k == j:
                    continue
                basis_k = concept_subspaces[k].detach().to(device=err_j.device, dtype=torch.float64)
                proj = err_j @ basis_k
                leak_per_row = float(proj.square().sum().item()) / n_rows
                cross_terms.append(leak_per_row / (mean_per_sample_energy[k] + eps))
        cross_interference = float(sum(cross_terms) / len(cross_terms))
    else:
        # Fallback: residual relative error on concept probes.
        for pred, truth in zip(merged_concept_outputs, solo_concept_outputs, strict=True):
            p = pred.detach().double()
            t = truth.detach().double()
            cross_terms.append(float((p - t).square().sum().item() / (t.square().sum().item() + eps)))
        cross_interference = float(sum(cross_terms) / len(cross_terms))

    # Unrelated drift: mean per-sample output energy on unrelated probes divided by
    # mean per-sample concept energy.
    concept_energy_per_row = sum(
        float(t.detach().double().square().sum().item()) / max(1, int(t.shape[0]))
        for t in solo_concept_outputs
    ) / n
    unrel = unrelated_output.detach().double()
    unrel_energy_per_row = float(unrel.square().sum().item()) / max(1, int(unrel.shape[0]))
    unrelated_drift = float(unrel_energy_per_row / (concept_energy_per_row + eps))

    oracle_gap = None if oracle_mean is None else float(oracle_mean - mean_ret)
    oracle_worst_gap = None if oracle_worst is None else float(oracle_worst - worst_ret)

    return ToyMetrics(
        n_sliders=n,
        per_slider_retention=per_slider,
        mean_retention=mean_ret,
        worst_retention=worst_ret,
        block_contribution_retention=block_ret,
        ensemble_retention=ens_ret,
        cross_interference=cross_interference,
        unrelated_drift=unrelated_drift,
        size=size,
        oracle_gap=oracle_gap,
        oracle_worst_gap=oracle_worst_gap,
    )


def check_toy_success_bar(
    metrics: ToyMetrics,
    naive_mean: float,
    *,
    min_mean: float = 0.90,
    min_worst: float = 0.80,
    max_size_vs_single: float = 2.0,
    min_margin_over_naive: float = 0.20,
) -> dict[str, Any]:
    """Evaluate the frozen N=4 toy success bar."""
    margin = float(metrics.mean_retention - naive_mean)
    checks = {
        "mean_ge_bar": metrics.mean_retention >= min_mean,
        "worst_ge_bar": metrics.worst_retention >= min_worst,
        "size_le_bar": metrics.size.size_vs_single <= max_size_vs_single,
        "beats_naive_by_bar": margin >= min_margin_over_naive,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "mean_retention": metrics.mean_retention,
        "worst_retention": metrics.worst_retention,
        "size_vs_single": metrics.size.size_vs_single,
        "margin_over_naive": margin,
        "thresholds": {
            "min_mean": min_mean,
            "min_worst": min_worst,
            "max_size_vs_single": max_size_vs_single,
            "min_margin_over_naive": min_margin_over_naive,
        },
    }


@torch.no_grad()
def evaluate_branch_rescaling(
    branch: nn.Module,
    sources: Sequence[nn.Module],
    clouds: Sequence[torch.Tensor],
    weights: Sequence[float],
    x_eval: torch.Tensor,
    strength_vectors: Sequence[Sequence[float]],
    *,
    codebook: torch.Tensor | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate per-slider strength rescaling (e.g. x0.5 / x1.5) end-to-end on one branch."""
    x_f = x_eval.float()
    base_truths = [
        src.up(src.routed(src.down(x_f), cloud.to(device=x_f.device, dtype=x_f.dtype))) * float(w)
        for src, cloud, w in zip(sources, clouds, weights, strict=True)
    ]
    results: dict[str, dict[str, Any]] = {}
    for vec in strength_vectors:
        scales = [float(s) for s in vec]
        key = ",".join(f"{s:g}" for s in scales)
        pred_total = branch(x_f, codebook, strengths=scales)
        pred_blocks = branch.block_outputs(x_f, codebook, strengths=scales)
        scaled_truths = [t * s for t, s in zip(base_truths, scales, strict=True)]
        truth_total = sum(scaled_truths)
        ens_moments = compute_moments(pred_total, truth_total)
        blk_moments = [compute_moments(pb, tb) for pb, tb in zip(pred_blocks, scaled_truths, strict=True)]
        block_rets = [
            float(solver_retention(m, 1.0).item()) if float(m[2].item()) > 0.0 else 1.0
            for m in blk_moments
        ]
        ens_ret = (
            float(solver_retention(ens_moments, 1.0).item())
            if float(ens_moments[2].item()) > 0.0
            else 1.0
        )
        results[key] = {
            "strengths": scales,
            "ensemble_retention": ens_ret,
            "block_retentions": block_rets,
            "min_block_retention": min(block_rets),
            "ensemble_moments": ens_moments.tolist(),
            "block_moments": [m.tolist() for m in blk_moments],
        }
    return results


@dataclass(frozen=True)
class BranchMetrics:
    branch_index: int
    ensemble_retention: float
    block_retentions: list[float]
    min_block_retention: float
    mean_block_retention: float
    worst_score: float
    rung_name: str
    param_count: int
    single_param_count: int
    summed_param_count: int
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        assert_finite_json(d)
        return d


@dataclass(frozen=True)
class RealWeightMetrics:
    slider_names: list[str]
    n_branches: int
    ensemble_retention_mean: float
    ensemble_retention_min: float
    ensemble_retention_p05: float
    ensemble_retention_global: float
    block_retention_per_slider_global: dict[str, float]
    block_retention_per_slider_min_branch: dict[str, float]
    min_branch_retention: float
    branches_below_098: int
    branches_below_090: int
    canary_slider: str | None
    canary_retention_global: float | None
    canary_min_branch: float | None
    size: SizeMetrics
    per_range: dict[str, dict[str, float]]
    strength_rescaling: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        assert_finite_json(d)
        return d


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def aggregate_real_weight_metrics(
    branch_results: Sequence[Any],
    slider_names: Sequence[str],
    *,
    branch_indices: Sequence[int] | None = None,
    range_size: int = 32,
    canary_name: str | None = "dusk",
    strength_rescaling: dict[str, dict[str, Any]] | None = None,
    merged_bytes_fp8: int | None = None,
) -> RealWeightMetrics:
    """Aggregate per-branch BranchFitResult objects into frozen real-weight metrics."""
    if not branch_results:
        raise ValueError("aggregate_real_weight_metrics requires at least one branch result")
    names = list(slider_names)
    n_sliders = len(names)
    indices = list(range(len(branch_results))) if branch_indices is None else list(branch_indices)
    if len(indices) != len(branch_results):
        raise ValueError("branch_indices length must match branch_results length")

    ens_vals = [float(r.ensemble_retention) for r in branch_results]
    sorted_ens = sorted(ens_vals)
    worst_vals = [float(r.worst_score) for r in branch_results]

    ens_moments_sum = torch.zeros(3, dtype=torch.float64)
    blk_moments_sum = [torch.zeros(3, dtype=torch.float64) for _ in range(n_sliders)]
    per_slider_min = [math.inf] * n_sliders

    total_merged_params = 0
    total_single_params = 0
    per_range_buckets: dict[str, list[Any]] = {}

    for b_idx, res in zip(indices, branch_results, strict=True):
        if len(res.block_retentions) != n_sliders:
            raise ValueError(
                f"Branch {b_idx} has {len(res.block_retentions)} blocks, expected {n_sliders}"
            )
        ens_moments_sum += res.ensemble_moments.detach().double().cpu()
        for j in range(n_sliders):
            blk_moments_sum[j] += res.block_moments[j].detach().double().cpu()
            per_slider_min[j] = min(per_slider_min[j], float(res.block_retentions[j]))
        total_merged_params += int(res.param_count)
        total_single_params += int(res.single_param_count)
        r_start = (b_idx // range_size) * range_size
        r_key = f"{r_start}-{r_start + range_size - 1}"
        per_range_buckets.setdefault(r_key, []).append(res)

    ens_global = (
        float(solver_retention(ens_moments_sum, 1.0).item())
        if float(ens_moments_sum[2].item()) > 0.0
        else 1.0
    )
    blk_global: dict[str, float] = {}
    blk_min_map: dict[str, float] = {}
    for j, name in enumerate(names):
        m = blk_moments_sum[j]
        blk_global[name] = float(solver_retention(m, 1.0).item()) if float(m[2].item()) > 0.0 else 1.0
        blk_min_map[name] = float(per_slider_min[j])

    per_range: dict[str, dict[str, float]] = {}
    for r_key in sorted(per_range_buckets, key=lambda s: int(s.split("-")[0])):
        bucket = per_range_buckets[r_key]
        r_ens = [float(r.ensemble_retention) for r in bucket]
        r_worst = [float(r.worst_score) for r in bucket]
        r_ens_mom = sum((r.ensemble_moments.detach().double().cpu() for r in bucket), torch.zeros(3, dtype=torch.float64))
        per_range[r_key] = {
            "count": float(len(bucket)),
            "ensemble_mean": float(sum(r_ens) / len(r_ens)),
            "ensemble_min": float(min(r_ens)),
            "ensemble_global": (
                float(solver_retention(r_ens_mom, 1.0).item())
                if float(r_ens_mom[2].item()) > 0.0
                else 1.0
            ),
            "min_branch_retention": float(min(r_worst)),
            "below_098": float(sum(1 for w in r_worst if w < 0.98)),
            "below_090": float(sum(1 for w in r_worst if w < 0.90)),
        }

    canary_resolved: str | None = None
    canary_global: float | None = None
    canary_min: float | None = None
    if canary_name is not None:
        for name in names:
            if name.lower() == canary_name.lower():
                canary_resolved = name
                canary_global = blk_global[name]
                canary_min = blk_min_map[name]
                break

    size = compute_size_metrics(
        total_merged_params,
        total_single_params,
        n_sliders,
        merged_bytes_fp8=merged_bytes_fp8,
    )
    return RealWeightMetrics(
        slider_names=names,
        n_branches=len(branch_results),
        ensemble_retention_mean=float(sum(ens_vals) / len(ens_vals)),
        ensemble_retention_min=float(sorted_ens[0]),
        ensemble_retention_p05=float(_quantile(sorted_ens, 0.05)),
        ensemble_retention_global=ens_global,
        block_retention_per_slider_global=blk_global,
        block_retention_per_slider_min_branch=blk_min_map,
        min_branch_retention=float(min(worst_vals)),
        branches_below_098=sum(1 for w in worst_vals if w < 0.98),
        branches_below_090=sum(1 for w in worst_vals if w < 0.90),
        canary_slider=canary_resolved,
        canary_retention_global=canary_global,
        canary_min_branch=canary_min,
        size=size,
        per_range=per_range,
        strength_rescaling=dict(strength_rescaling or {}),
    )
