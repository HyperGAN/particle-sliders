"""th_v42_anchored_ridge_merge: Procedure v4.2 anchored ridge merge preserves worst-slider fidelity, rescaling, repair floor, and scaled FP8 against killed naive, mirage, plain-LS, and unscaled-FP8 controls."""

from __future__ import annotations

import json
import math
import os
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn

from particle_slider_merging import Budget, fit_branch, retention
from particle_slider_merging.fp8 import quantize_scaled_fp8, roundtrip_branch_scaled_fp8
from particle_slider_merging.metrics import evaluate_branch_rescaling, relative_retention
from particle_slider_merging.repair import BudgetLadder, worst_first_repair
from particle_slider_merging.v42 import (
    KILLED_FAMILIES,
    KilledFamilyError,
    V42Config,
    build_attention_codebook,
    fit_branch_v42_from_x,
)

pytestmark = pytest.mark.research

# Pre-registered thresholds (docs/handoff/04-toy-benchmark-standard.md)
SEEDS = (0, 1, 2, 3, 4)
MIN_WINS = 4
SANITY_EXACT_MIN_RETENTION = 0.995
V42_MIN_MEAN_RETENTION = 0.85
V42_MIN_WORST_RETENTION = 0.70
V42_OVER_NAIVE_MIN_MARGIN = 0.20
V42_OVER_MIRAGE_WORST_MARGIN = 0.03
MAX_SIZE_VS_SINGLE = 2.0
RESCALE_MIN_RETENTION = 0.80
SCALED_FP8_MAX_DROP = 0.03
REPAIR_MIN_GAIN = 0.01


def _record(metric_id: str, rows: list[dict]) -> None:
    directory = os.getenv("RESEARCH_METRICS_DIR")
    if directory:
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / f"{metric_id}.json").write_text(
            json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def _make_mlp(widths: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for fan_in, fan_out in zip(widths[:-1], widths[1:], strict=True):
        layers.append(nn.Linear(fan_in, fan_out))
        layers.append(nn.LeakyReLU(0.2))
    return nn.Sequential(*layers[:-1])


class RoutedCore(nn.Module):
    """Exact Anima routed-v1 inner routing module (router + 3-hidden-layer feature MLP)."""

    def __init__(self, rank: int = 8, latent: int = 4, router_width: int = 16, hidden: int = 48):
        super().__init__()
        self.router = _make_mlp((rank, router_width, router_width, router_width, latent))
        self.net = _make_mlp((rank + latent, hidden, hidden, hidden, rank))

    def forward(self, u: torch.Tensor, particles: torch.Tensor) -> torch.Tensor:
        logits = self.router(u) @ particles.T / math.sqrt(particles.shape[-1])
        z = logits.softmax(dim=-1) @ particles
        return self.net(torch.cat((u, z), dim=-1))


class RoutedSliderBranch(nn.Module):
    """Exact rank-8 routed particle slider branch matching anima-turbo-routed-particles-v1."""

    def __init__(self, d_in: int, d_out: int, rank: int = 8, latent: int = 4, hidden: int = 48):
        super().__init__()
        self.down = nn.Linear(d_in, rank, bias=False)
        self.routed = RoutedCore(rank=rank, latent=latent, router_width=16, hidden=hidden)
        self.up = nn.Linear(rank, d_out, bias=False)

    def forward(self, x: torch.Tensor, particles: torch.Tensor) -> torch.Tensor:
        return self.up(self.routed(self.down(x.float()), particles))


def _build_imbalanced_sliders(
    seed: int,
    *,
    n_sliders: int = 4,
    d_in: int = 48,
    d_out: int = 48,
    n_particles: int = 32,
    scales: tuple[float, ...] = (1.0, 0.9, 0.85, 0.22),
    n_train: int = 320,
    n_held: int = 160,
    rank_deficient: bool = False,
    hard_full_rank: bool = False,
) -> tuple[list[RoutedSliderBranch], list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Build N routed sliders with realistic decaying rank spectra (or dense full-rank hard branches), a weak canary slider (scales[-1]), and shared input correlation."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42000 + seed)
        if hard_full_rank:
            decay = torch.tensor([1.0, 0.92, 0.85, 0.78, 0.70, 0.62, 0.50, 0.40])
        else:
            decay = torch.tensor([1.0, 0.65, 0.35, 0.15, 0.06, 0.03, 0.015, 0.005])
        decay = decay / decay.norm()
        shared_dir, _ = torch.linalg.qr(torch.randn(d_in, 8))
        sources: list[RoutedSliderBranch] = []
        clouds: list[torch.Tensor] = []
        for idx in range(n_sliders):
            br = RoutedSliderBranch(d_in, d_out, rank=8, latent=4, hidden=48)
            q_d, _ = torch.linalg.qr(torch.randn(d_in, 8))
            d_mat = 0.35 * shared_dir + 0.65 * q_d
            br.down.weight.data.copy_((d_mat * decay).T)
            q_u, _ = torch.linalg.qr(torch.randn(d_out, 8))
            br.up.weight.data.copy_(q_u * (decay * scales[idx] * 2.0))
            # Concentrate hidden-MLP energy on an active subset unless building a dense hard branch
            if not hard_full_rank:
                for layer_idx in (0, 2, 4):
                    br.routed.net[layer_idx].weight.data[16:] *= 0.12
            center = torch.randn(1, 4) * 2.5
            cloud = center + 0.30 * torch.randn(n_particles, 4)
            sources.append(br.eval().requires_grad_(False))
            clouds.append(cloud)

        if rank_deficient:
            # Rank-deficient + collinear activations (mirrors repeated text tokens in Anima)
            base_rows = torch.randn(20, d_in)
            x_train = base_rows.repeat(n_train // 20, 1) + 1e-4 * torch.randn(n_train, d_in)
            x_held = torch.randn(n_held, d_in)
        else:
            cov = torch.randn(d_in, d_in) / math.sqrt(d_in)
            x_train = torch.randn(n_train, d_in) @ cov.T
            x_held = torch.randn(n_held, d_in) @ cov.T
        return sources, clouds, x_train, x_held


@torch.no_grad()
def _naive_weight_average_retentions(
    sources: list[RoutedSliderBranch],
    clouds: list[torch.Tensor],
    x_held: torch.Tensor,
) -> list[float]:
    """Killed control: average all parameters and particle clouds across N routed sliders."""
    avg_branch = deepcopy(sources[0])
    n = len(sources)
    for name, param in avg_branch.named_parameters():
        stacked = torch.stack([dict(s.named_parameters())[name].detach() for s in sources], dim=0)
        param.copy_(stacked.mean(dim=0))
    avg_cloud = torch.stack(clouds, dim=0).mean(dim=0)
    avg_pred = avg_branch(x_held, avg_cloud)
    # Score naive average against each slider's true contribution (and ensemble)
    rets: list[float] = []
    for src, cloud in zip(sources, clouds, strict=True):
        truth = src(x_held, cloud)
        rets.append(float(relative_retention(avg_pred, truth)))
    return rets


@torch.no_grad()
def test_v42_sanity_and_killed_family_guards() -> None:
    """Sanity arm reproduces exact uncompressed union; killed families are hard-vetoed."""
    sources, clouds, x_train, x_held = _build_imbalanced_sliders(seed=0, n_sliders=4)
    weights = [1.0] * len(sources)
    exact_budget = Budget(particles=32, hidden=48, down=8, up=32)

    # Exact block-union sanity arm
    res = fit_branch_v42_from_x(
        sources,
        x_train,
        x_held,
        clouds=clouds,
        weights=weights,
        budget=exact_budget,
        config=V42Config(anchor_weight=1.0, ridge=1e-4, alpha_check=True),
        exact_union=True,
    )
    assert math.isfinite(res.ensemble_retention)
    assert res.ensemble_retention >= SANITY_EXACT_MIN_RETENTION
    assert res.min_block_retention >= SANITY_EXACT_MIN_RETENTION

    # Verify killed family registry completeness & hard vetoes
    for required_key in (
        "weight_averaging",
        "global_only_mirage_refit",
        "shared_wd_basis",
        "plain_ls_refit",
        "vector_alpha",
        "unscaled_fp8",
    ):
        assert required_key in KILLED_FAMILIES

    compact = Budget.for_count(4, "compact")
    for bad_cfg_kwargs in (
        {"alpha_mode": "vector"},
        {"wd_mode": "shared"},
        {"refit_mode": "global_only"},
        {"refit_mode": "plain_ls"},
    ):
        with pytest.raises((KilledFamilyError, ValueError)):
            cfg = V42Config(**bad_cfg_kwargs)
            fit_branch_v42_from_x(
                sources, x_train, x_held, clouds=clouds, weights=weights, budget=compact, config=cfg
            )

    with pytest.raises((KilledFamilyError, ValueError)):
        quantize_scaled_fp8(res.branch.state_dict(), mode="unscaled", allow_unscaled_control=False)


@torch.no_grad()
def test_v42_anchored_ridge_beats_naive_averaging_and_mirage_merge() -> None:
    """Across 5 seeds, v4.2 beats naive weight averaging, protects the weak canary against mirage merges, and stays stable vs plain LS."""
    rows: list[dict] = []
    compact = Budget(particles=16, hidden=16, down=6, up=18)

    for seed in SEEDS:
        sources, clouds, x_train, x_held = _build_imbalanced_sliders(
            seed=seed, n_sliders=4, d_in=48, d_out=48, scales=(1.0, 0.9, 0.85, 0.22)
        )
        weights = [1.0, 1.0, 1.0, 1.0]
        down_train = [s.down(x_train) for s in sources]
        codebook = build_attention_codebook(sources, clouds, down_train, compact.particles)

        v42_res = fit_branch_v42_from_x(
            sources,
            x_train,
            x_held,
            clouds=clouds,
            weights=weights,
            codebook=codebook,
            budget=compact,
            config=V42Config(anchor_weight=1.5, ridge=1e-3, tsvd_rtol=1e-4, alpha_check=True),
        )

        # Killed control A: naive weight averaging
        naive_rets = _naive_weight_average_retentions(sources, clouds, x_held)
        naive_mean = sum(naive_rets) / len(naive_rets)

        # Killed control B: global-only mirage refit (anchor_weight=0.0, same ridge)
        mirage_res = fit_branch_v42_from_x(
            sources,
            x_train,
            x_held,
            clouds=clouds,
            weights=weights,
            codebook=codebook,
            budget=compact,
            config=V42Config(
                anchor_weight=0.0,
                ridge=1e-3,
                tsvd_rtol=1e-4,
                alpha_check=True,
                allow_killed_controls=True,
            ),
        )

        # Default solver.fit_branch (now upgraded to Procedure v4.3 anchored ridge by default)
        _, default_ens_mom, default_part_moms = fit_branch(
            sources,
            clouds,
            weights,
            codebook,
            down_train,
            [s.down(x_held) for s in sources],
            compact,
        )
        default_rets = [float(retention(m, 1.0)) for m in default_part_moms]
        default_mean = sum(default_rets) / len(default_rets)
        default_worst = min(default_rets)

        # Killed control C: explicit plain unconditioned LS / pinv negative control on rank-deficient probes
        rd_sources, rd_clouds, rd_train, rd_held = _build_imbalanced_sliders(
            seed=seed + 100, n_sliders=4, d_in=48, d_out=48, rank_deficient=True
        )
        rd_v42 = fit_branch_v42_from_x(
            rd_sources,
            rd_train,
            rd_held,
            clouds=rd_clouds,
            weights=weights,
            budget=compact,
            config=V42Config(anchor_weight=1.5, ridge=1e-2, tsvd_rtol=1e-3, alpha_check=True),
        )
        rd_plain_ls = fit_branch_v42_from_x(
            rd_sources,
            rd_train,
            rd_held,
            clouds=rd_clouds,
            weights=weights,
            codebook=rd_v42.codebook,
            budget=compact,
            config=V42Config(
                anchor_weight=0.0,
                ridge=0.0,
                tsvd_rtol=0.0,
                refit_mode="plain_ls",
                balance_up_svd=False,
                allow_killed_controls=True,
            ),
        )
        legacy_worst = float(rd_plain_ls.min_block_retention)
        legacy_ens = float(rd_plain_ls.ensemble_retention)
        _, _, rd_default_part_moms = fit_branch(
            rd_sources,
            rd_clouds,
            weights,
            rd_v42.codebook,
            [s.down(rd_train) for s in rd_sources],
            [s.down(rd_held) for s in rd_sources],
            compact,
        )
        rd_default_worst = min(float(retention(m, 1.0)) for m in rd_default_part_moms)

        rows.append({
            "seed": seed,
            "v42_ensemble": round(float(v42_res.ensemble_retention), 6),
            "v42_mean": round(float(v42_res.mean_block_retention), 6),
            "v42_worst": round(float(v42_res.min_block_retention), 6),
            "v42_size_vs_single": round(float(v42_res.size_vs_single), 6),
            "default_fit_branch_mean": round(float(default_mean), 6),
            "default_fit_branch_worst": round(float(default_worst), 6),
            "naive_mean": round(float(naive_mean), 6),
            "mirage_ensemble": round(float(mirage_res.ensemble_retention), 6),
            "mirage_worst": round(float(mirage_res.min_block_retention), 6),
            "rd_v42_worst": round(float(rd_v42.min_block_retention), 6),
            "rd_default_worst": round(float(rd_default_worst), 6),
            "rd_legacy_pinv_worst": round(float(legacy_worst), 6),
            "rd_legacy_pinv_ens": round(float(legacy_ens), 6),
        })

    _record("v42-anchored-ridge-merge", rows)

    mean_v42 = sum(r["v42_mean"] for r in rows) / len(rows)
    mean_worst = sum(r["v42_worst"] for r in rows) / len(rows)
    mean_naive = sum(r["naive_mean"] for r in rows) / len(rows)
    mean_mirage_worst = sum(r["mirage_worst"] for r in rows) / len(rows)

    assert all(r["v42_size_vs_single"] <= MAX_SIZE_VS_SINGLE for r in rows)
    assert mean_v42 >= V42_MIN_MEAN_RETENTION
    assert mean_worst >= V42_MIN_WORST_RETENTION
    assert (mean_v42 - mean_naive) >= V42_OVER_NAIVE_MIN_MARGIN
    assert sum((r["v42_mean"] - r["naive_mean"]) >= V42_OVER_NAIVE_MIN_MARGIN for r in rows) >= MIN_WINS
    assert (mean_worst - mean_mirage_worst) >= V42_OVER_MIRAGE_WORST_MARGIN
    assert sum(r["v42_worst"] > r["mirage_worst"] for r in rows) >= MIN_WINS
    assert sum(r["rd_v42_worst"] > r["rd_legacy_pinv_worst"] for r in rows) >= MIN_WINS
    # Default solver.fit_branch (now Procedure v4.3 anchored ridge) also defeats naive, mirage, and plain-LS controls.
    assert sum((r["default_fit_branch_mean"] - r["naive_mean"]) >= V42_OVER_NAIVE_MIN_MARGIN for r in rows) >= MIN_WINS
    assert sum(r["default_fit_branch_worst"] > r["mirage_worst"] for r in rows) >= MIN_WINS
    assert sum(r["rd_default_worst"] > r["rd_legacy_pinv_worst"] for r in rows) >= MIN_WINS


@torch.no_grad()
def test_v42_worst_first_repair_and_scaled_fp8() -> None:
    """Worst-first repair closes the multi-branch floor under cap; scaled FP8 preserves retention where unscaled FP8 fails."""
    repair_wins = 0
    fp8_rows: list[dict] = []

    for seed in SEEDS:
        n_sliders = 3
        weights = [1.0, 1.0, 1.0]
        ladder = BudgetLadder.default(count=n_sliders, rank=8, hidden=48, particles=32)
        cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4, alpha_check=True)

        # 6 branches: branches 4-5 are dense full-rank hard branches (mirroring late blocks 192-223)
        branch_fixtures = []
        initial_results = []
        for b_idx in range(6):
            is_hard = b_idx >= 4
            scales = (1.0, 0.9, 0.25) if is_hard else (1.0, 0.95, 0.85)
            sources, clouds, x_train, x_held = _build_imbalanced_sliders(
                seed=seed * 31 + b_idx,
                n_sliders=n_sliders,
                d_in=32,
                d_out=32,
                scales=scales,
                n_train=192,
                n_held=96,
                hard_full_rank=is_hard,
            )
            branch_fixtures.append((sources, clouds, x_train, x_held))
            rung0 = ladder.rungs[0]
            res0 = fit_branch_v42_from_x(
                sources,
                x_train,
                x_held,
                clouds=clouds,
                weights=weights,
                budget=rung0.budget,
                config=cfg,
                rung_name=rung0.name,
                exact_union=rung0.exact_union,
            )
            initial_results.append(res0)

        def _refit(branch_idx: int, rung) -> object:
            sources, clouds, x_train, x_held = branch_fixtures[branch_idx]
            return fit_branch_v42_from_x(
                sources,
                x_train,
                x_held,
                clouds=clouds,
                weights=weights,
                budget=rung.budget if rung.budget is not None else ladder.rungs[-2].budget,
                config=cfg,
                rung_name=rung.name,
                exact_union=rung.exact_union,
            )

        report = worst_first_repair(
            initial_results,
            _refit,
            ladder=ladder,
            floor_target=0.98,
            repair_cap=2,
        )
        assert 1 <= len(report.repaired_branches) <= 2
        if report.final_min_score >= report.initial_min_score + REPAIR_MIN_GAIN:
            repair_wins += 1

        # Scaled FP8 vs unscaled FP8 on a small-magnitude branch (below FP8 e4m3fn normal min 2^-6 = 0.0156)
        sources, clouds, x_train, x_held = branch_fixtures[4]
        small_sources = deepcopy(sources)
        for s in small_sources:
            s.up.weight.data.mul_(2e-3)
        small_res = fit_branch_v42_from_x(
            small_sources,
            x_train,
            x_held,
            clouds=clouds,
            weights=weights,
            budget=ladder.rungs[1].budget,
            config=cfg,
        )
        truth_sum = sum(s(x_held, c) for s, c in zip(small_sources, clouds, strict=True))
        fp32_ret = float(relative_retention(small_res.branch(x_held, small_res.codebook), truth_sum))
        rt_branch, payload = roundtrip_branch_scaled_fp8(small_res.branch, mode="per_row")
        scaled_fp8_ret = float(relative_retention(rt_branch(x_held, small_res.codebook), truth_sum))

        # Unscaled FP8 negative control (raw cast without scale factors)
        unscaled_branch = deepcopy(small_res.branch)
        for name, param in unscaled_branch.named_parameters():
            if param.numel() >= 64:
                param.copy_(param.to(torch.float8_e4m3fn).float())
        unscaled_fp8_ret = float(relative_retention(unscaled_branch(x_held, small_res.codebook), truth_sum))

        assert (fp32_ret - scaled_fp8_ret) <= SCALED_FP8_MAX_DROP
        assert scaled_fp8_ret > unscaled_fp8_ret
        fp8_rows.append({
            "seed": seed,
            "initial_min": round(float(report.initial_min_score), 6),
            "final_min": round(float(report.final_min_score), 6),
            "fp32_ret": round(fp32_ret, 6),
            "scaled_fp8_ret": round(scaled_fp8_ret, 6),
            "unscaled_fp8_ret": round(unscaled_fp8_ret, 6),
        })

    assert repair_wins >= MIN_WINS
    _record("v42-repair-and-scaled-fp8", fp8_rows)


@torch.no_grad()
def test_v42_independent_strength_rescaling_and_crossings() -> None:
    """Procedure v4.2 preserves per-slider linearity under x0.5/x1.5 rescaling and opposing-sign crossings."""
    strength_vectors = (
        (0.5, 1.5, 1.0),
        (1.5, 0.5, 1.0),
        (1.0, -1.0, 0.5),
    )
    budget = Budget(particles=16, hidden=24, down=6, up=18)
    rescale_rows: list[dict] = []

    for seed in SEEDS:
        sources, clouds, x_train, x_held = _build_imbalanced_sliders(
            seed=seed + 500, n_sliders=3, d_in=32, d_out=32, scales=(1.0, 0.9, 0.25), n_train=192, n_held=96
        )
        weights = [1.0, 1.0, 1.0]
        v42_res = fit_branch_v42_from_x(
            sources,
            x_train,
            x_held,
            clouds=clouds,
            weights=weights,
            budget=budget,
            config=V42Config(anchor_weight=1.5, ridge=1e-3, tsvd_rtol=1e-4, alpha_check=True),
        )
        mirage_res = fit_branch_v42_from_x(
            sources,
            x_train,
            x_held,
            clouds=clouds,
            weights=weights,
            codebook=v42_res.codebook,
            budget=budget,
            config=V42Config(
                anchor_weight=0.0,
                ridge=1e-3,
                tsvd_rtol=1e-4,
                alpha_check=True,
                allow_killed_controls=True,
            ),
        )

        # Exercise shipped evaluate_branch_rescaling API as well as direct per-vector retention
        api_summary = evaluate_branch_rescaling(
            v42_res.branch, sources, clouds, weights, x_held, strength_vectors, codebook=v42_res.codebook
        )
        assert isinstance(api_summary, dict) and api_summary

        v42_rets = []
        mirage_rets = []
        for sv in strength_vectors:
            truth = sum(w * sv[j] * s(x_held, c) for j, (w, s, c) in enumerate(zip(weights, sources, clouds, strict=True)))
            v42_pred = v42_res.branch(x_held, v42_res.codebook, strengths=sv)
            mirage_pred = mirage_res.branch(x_held, mirage_res.codebook, strengths=sv)
            v42_rets.append(float(relative_retention(v42_pred, truth)))
            mirage_rets.append(float(relative_retention(mirage_pred, truth)))

        v42_min = min(v42_rets)
        mirage_min = min(mirage_rets)
        assert v42_min >= RESCALE_MIN_RETENTION
        rescale_rows.append({
            "seed": seed,
            "v42_min_rescaled": round(v42_min, 6),
            "mirage_min_rescaled": round(mirage_min, 6),
        })

    assert sum(r["v42_min_rescaled"] > r["mirage_min_rescaled"] for r in rescale_rows) >= MIN_WINS
    _record("v42-strength-rescaling", rescale_rows)
