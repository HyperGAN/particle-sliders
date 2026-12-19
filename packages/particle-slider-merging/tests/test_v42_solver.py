"""Tests for Procedure v4.2, worst-first repair, scaled FP8, frozen metrics, and v7 toy harness."""
from __future__ import annotations

import json
import pytest
import torch
from torch import nn

from particle_slider_merging import (
    Budget,
    BudgetLadder,
    CompactBranch,
    KILLED_FAMILIES,
    KilledFamilyError,
    V42Config,
    aggregate_real_weight_metrics,
    assert_finite_json,
    check_toy_success_bar,
    dequantize_scaled_fp8,
    evaluate_branch_rescaling,
    fit_branch_v42,
    fit_branch_v42_from_x,
    quantize_scaled_fp8,
    retention,
    roundtrip_branch_scaled_fp8,
    select_scalar_alpha,
    worst_first_repair,
)
from merging.candidate import CandidateConfig, V42Candidate, assert_not_killed
from merging.v7 import ToyRoutedBranch, ToySpec, compact_v7_payload, evaluate_single_seed, run_split


def _make_routed_sources(n: int, seed: int, *, d_in: int = 32, d_out: int = 32, rank: int = 8, hidden: int = 24, particles: int = 32):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        sources = []
        clouds = []
        for _ in range(n):
            b = ToyRoutedBranch(
                d_in=d_in,
                d_out=d_out,
                rank=rank,
                particle_dim=4,
                router_width=8,
                hidden=hidden,
                particles=particles,
            ).eval()
            for p in b.parameters():
                p.requires_grad_(False)
            sources.append(b)
            clouds.append(b.particles.detach().clone())
    return sources, clouds


def test_compact_branch_strength_rescaling_and_legacy_state_dict():
    sources, clouds = _make_routed_sources(3, seed=11, d_in=24, d_out=28, rank=8, hidden=16, particles=24)
    gen = torch.Generator().manual_seed(12)
    x_train = torch.randn((192, 24), generator=gen)
    x_held = torch.randn((96, 24), generator=gen)
    weights = [1.0, 0.7, -0.8]

    res = fit_branch_v42_from_x(
        sources,
        x_train,
        x_held,
        clouds=clouds,
        weights=weights,
        budget=Budget(particles=24, hidden=16, down=8, up=24),
        config=V42Config(anchor_weight=1.0, ridge=1e-4, tsvd_rtol=1e-5),
    )
    assert isinstance(res.branch, CompactBranch)
    # Non-persistent codebook must NOT pollute state_dict keys.
    assert "_codebook" not in res.branch.state_dict()
    assert "particles" not in res.branch.state_dict()

    # Forward works both with explicit codebook and attached codebook, and matches sum(block_outputs).
    strengths = [0.5, 1.5, 1.0]
    y_explicit = res.branch(x_held, res.codebook, strengths=strengths)
    y_attached = res.branch(x_held, strengths=strengths)
    y_parts = res.branch.block_outputs(x_held, res.codebook, strengths=strengths)
    torch.testing.assert_close(y_explicit, y_attached, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(y_explicit, sum(y_parts), rtol=1e-5, atol=1e-5)

    rescaled = evaluate_branch_rescaling(
        res.branch,
        sources,
        clouds,
        weights,
        x_held,
        [(0.5, 1.5, 1.0), (1.5, 0.5, 1.0)],
        codebook=res.codebook,
    )
    for rec in rescaled.values():
        assert rec["ensemble_retention"] > 0.99
        assert rec["min_block_retention"] > 0.99


def test_anchored_ridge_defeats_mirage_merge_on_weak_canary_and_rescaling():
    """Heterogeneous-energy sliders (strong + weak Dusk canary) with tight up-rank compression."""
    sources, clouds = _make_routed_sources(2, seed=41, d_in=32, d_out=32, rank=8, hidden=24, particles=32)
    # Make slider 0 strong (Moonlit) and slider 1 weak (Dusk canary, ~15x smaller energy).
    weights = [3.0, 0.2]
    gen = torch.Generator().manual_seed(42)
    # Correlated low-rank activation manifold where global-only refit cancels blocks.
    latent = torch.randn((256, 6), generator=gen)
    proj = torch.randn((6, 32), generator=gen)
    x_train = latent @ proj + 0.05 * torch.randn((256, 32), generator=gen)
    x_held = torch.randn((128, 6), generator=gen) @ proj + 0.05 * torch.randn((128, 32), generator=gen)

    # Tight budget (up=8 < 16) so energy-balanced anchored ridge + up SVD truly matters!
    budget = Budget(particles=12, hidden=12, down=4, up=8)

    v42_res = fit_branch_v42_from_x(
        sources,
        x_train,
        x_held,
        clouds=clouds,
        weights=weights,
        budget=budget,
        config=V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4, balance_up_svd=True),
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
            refit_mode="global_only",
            balance_up_svd=False,
            allow_killed_controls=True,
        ),
    )

    # Weak canary (slider 1) survives under v4.2 anchored ridge, collapses under global-only mirage.
    assert v42_res.block_retentions[1] > mirage_res.block_retentions[1] + 0.15
    assert v42_res.min_block_retention > mirage_res.min_block_retention + 0.15

    # Strength rescaling (0.5, 1.5) stays accurate under v4.2.
    rescale_v42 = evaluate_branch_rescaling(
        v42_res.branch, sources, clouds, weights, x_held, [(0.5, 1.5)], codebook=v42_res.codebook
    )["0.5,1.5"]
    rescale_mirage = evaluate_branch_rescaling(
        mirage_res.branch, sources, clouds, weights, x_held, [(0.5, 1.5)], codebook=mirage_res.codebook
    )["0.5,1.5"]
    assert rescale_v42["min_block_retention"] > rescale_mirage["min_block_retention"] + 0.15


def test_ridge_tsvd_prevents_plain_ls_explosion():
    sources, clouds = _make_routed_sources(3, seed=71, d_in=24, d_out=24, rank=8, hidden=24, particles=24)
    gen = torch.Generator().manual_seed(72)
    # Near-collinear repeated training probes with tiny noise -> ill-conditioned design matrix.
    base = torch.randn((24, 24), generator=gen)
    x_train = torch.cat(
        (base.repeat(4, 1), base + 1e-6 * torch.randn((24, 24), generator=gen)), dim=0
    )
    x_held = torch.randn((96, 24), generator=gen)
    budget = Budget(particles=16, hidden=12, down=6, up=18)

    v42_res = fit_branch_v42_from_x(
        sources,
        x_train,
        x_held,
        clouds=clouds,
        weights=[1.0, 0.8, 0.6],
        budget=budget,
        config=V42Config(anchor_weight=1.0, ridge=1e-2, tsvd_rtol=1e-3),
    )
    plain_res = fit_branch_v42_from_x(
        sources,
        x_train,
        x_held,
        clouds=clouds,
        weights=[1.0, 0.8, 0.6],
        codebook=v42_res.codebook,
        budget=budget,
        config=V42Config(
            anchor_weight=0.0,
            ridge=0.0,
            tsvd_rtol=0.0,
            refit_mode="plain_ls",
            balance_up_svd=False,
            allow_killed_controls=True,
        ),
    )
    assert v42_res.ensemble_retention > 0.70
    assert v42_res.min_block_retention > 0.65
    assert plain_res.ensemble_retention < v42_res.ensemble_retention - 0.50


def test_worst_first_repair_closes_floor_and_respects_caps():
    n_branches = 6
    n_sliders = 3
    branch_sources = []
    clouds = None
    for b in range(n_branches):
        srcs, clds = _make_routed_sources(n_sliders, seed=100 + b, d_in=24, d_out=24, rank=8, hidden=24, particles=24)
        if clouds is None:
            clouds = clds
        branch_sources.append(srcs)
    assert clouds is not None

    gen = torch.Generator().manual_seed(150)
    x_train = torch.randn((192, 24), generator=gen)
    x_held = torch.randn((96, 24), generator=gen)
    weights = [1.0, 0.6, 0.9]
    ladder = BudgetLadder.default(n_sliders, rank=8, hidden=24, particles=24, up_max=24)

    def _fit_one(b_idx: int, rung) -> object:
        return fit_branch_v42_from_x(
            branch_sources[b_idx],
            x_train,
            x_held,
            clouds=clouds,
            weights=weights,
            budget=rung.budget,
            config=V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4),
            rung_name=rung.name,
            exact_union=rung.exact_union,
        )

    initial = [_fit_one(b, ladder.rungs[0]) for b in range(n_branches)]
    assert min(r.worst_score for r in initial) < 0.98

    # Uncapped repair closes all branches to >= 0.98
    full_report = worst_first_repair(
        initial,
        _fit_one,
        ladder=ladder,
        floor_target=0.98,
    )
    assert full_report.final_min_score >= 0.98
    assert full_report.final_below_floor == 0
    assert full_report.repair_steps > 0
    # Verify worst-first ordering: first repair step targets the initially worst branch
    worst_initial_idx = min(range(n_branches), key=lambda i: initial[i].worst_score)
    assert full_report.trace[0].branch_index == worst_initial_idx
    assert_finite_json(full_report.to_dict())

    # Cap repair to at most 2 distinct branches
    capped_report = worst_first_repair(
        initial,
        _fit_one,
        ladder=ladder,
        floor_target=0.98,
        repair_cap=2,
    )
    assert len(capped_report.repaired_branches) <= 2

    # Aggregate real-weight metrics across all repaired branches
    real_metrics = aggregate_real_weight_metrics(
        full_report.results,
        ["moonlit", "dusk", "candlelit"],
        range_size=3,
        canary_name="dusk",
    )
    assert real_metrics.min_branch_retention >= 0.98
    assert real_metrics.canary_slider == "dusk"
    assert real_metrics.canary_retention_global is not None and real_metrics.canary_retention_global >= 0.98
    assert set(real_metrics.per_range.keys()) == {"0-2", "3-5"}
    assert_finite_json(real_metrics.to_dict())


def test_scaled_fp8_roundtrip_and_unscaled_rejection():
    torch.manual_seed(202)
    # Include tiny small-scale weights (~1e-3) where unscaled FP8 catastrophically zeroes out.
    state = {
        "blocks.0.down.weight": torch.randn(8, 128) * 2e-3,
        "up.weight": torch.randn(128, 16) * 5e-4,
        "bias": torch.randn(8) * 1e-2,
    }
    payload = quantize_scaled_fp8(state, mode="per_row", min_elements=64)
    assert payload.stats.compression_vs_fp32 < 0.35
    assert payload.stats.compression_vs_fp16 < 0.70
    assert payload.stats.rms_rel_err < 0.04

    # Round-trip through flat safetensors dict format
    flat = payload.to_safetensors_dict()
    restored = dequantize_scaled_fp8(flat)
    for k in state:
        rel = (state[k] - restored[k]).norm() / state[k].norm()
        assert rel < 0.04

    # Unscaled FP8 MUST be rejected in production paths
    with pytest.raises(KilledFamilyError, match="unscaled_fp8"):
        quantize_scaled_fp8(state, mode="unscaled")

    # Negative-control mode proves unscaled FP8 wipes out small weights
    unscaled_payload = quantize_scaled_fp8(state, mode="unscaled", allow_unscaled_control=True)
    with pytest.raises(KilledFamilyError, match="unscaled_fp8"):
        dequantize_scaled_fp8(unscaled_payload)
    unscaled_restored = dequantize_scaled_fp8(unscaled_payload, allow_unscaled_control=True)
    zero_frac = float((unscaled_restored["up.weight"] == 0).float().mean().item())
    assert zero_frac > 0.90
    assert unscaled_payload.stats.rms_rel_err > payload.stats.rms_rel_err * 10.0

    # Full CompactBranch round-trip preserves retention
    sources, clouds = _make_routed_sources(2, seed=205, d_in=32, d_out=32, rank=8, hidden=24, particles=24)
    x = torch.randn(128, 32)
    res = fit_branch_v42_from_x(
        sources, x, x, clouds=clouds, weights=[1.0, 0.8], budget=Budget(24, 24, 8, 16)
    )
    fp8_branch, fp8_payload = roundtrip_branch_scaled_fp8(res.branch, mode="per_row")
    ref = res.branch(x, res.codebook)
    got = fp8_branch(x, res.codebook)
    assert (1.0 - (got - ref).square().sum() / ref.square().sum()).item() > 0.995
    assert fp8_payload.stats.compression_vs_fp32 < 0.40


def test_killed_family_guardrails_reject_all_killed_methods():
    for name in (
        "naive_avg",
        "perm_avg",
        "ties",
        "dare",
        "fisher",
        "regmean",
        "global_only_mirage_refit",
        "shared_wd_basis",
        "weighted_refit",
        "extended_affine_refit",
        "plain_ls_refit",
        "vector_alpha",
        "unscaled_fp8",
    ):
        with pytest.raises(KilledFamilyError):
            assert_not_killed(name)

    with pytest.raises(KilledFamilyError, match="vector_alpha"):
        select_scalar_alpha(torch.tensor([1.0, 1.0, 1.0]), [], alpha_mode="vector")

    with pytest.raises(KilledFamilyError, match="shared_wd_basis"):
        V42Config(wd_mode="shared").validate()

    with pytest.raises(KilledFamilyError, match="global_only_mirage_refit"):
        V42Config(anchor_weight=0.0).validate()

    with pytest.raises(KilledFamilyError, match="plain_ls_refit"):
        V42Config(ridge=0.0, tsvd_rtol=0.0).validate()

    with pytest.raises(KilledFamilyError, match="unscaled_fp8"):
        V42Candidate(CandidateConfig(enable_fp8=True, fp8_mode="unscaled"))

    with pytest.raises(KilledFamilyError):
        V42Candidate(CandidateConfig(v42=V42Config(allow_killed_controls=True)))

    assert "weight_averaging" in KILLED_FAMILIES
    assert "global_only_mirage_refit" in KILLED_FAMILIES


def test_v7_toy_harness_determinism_and_laws():
    fast_spec = ToySpec(
        d_in=64,
        d_out=64,
        rank=8,
        router_width=8,
        hidden=24,
        particles=32,
        concept_dim=4,
        shared_dim=4,
        solo_steps=120,
        oracle_steps=160,
        concept_samples_train=128,
        calib_samples_per_concept=96,
        calib_mixed_samples=96,
        calib_unrelated_samples=64,
        eval_samples_per_concept=64,
        eval_mixed_samples=64,
        eval_unrelated_samples=64,
    )
    r1 = evaluate_single_seed(4, seed=101, spec=fast_spec, include_oracle=True, include_controls=True)
    r2 = evaluate_single_seed(4, seed=101, spec=fast_spec, include_oracle=True, include_controls=True)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert_finite_json(r1)

    v42_m = r1["methods"]["v42"]
    naive_m = r1["methods"]["naive_avg_killed"]
    ens_m = r1["methods"]["ensemble_sum"]
    assert ens_m["mean_retention"] > 0.90
    assert naive_m["mean_retention"] < 0.30
    assert v42_m["mean_retention"] > naive_m["mean_retention"] + 0.50
    assert v42_m["size"]["size_vs_single"] <= 2.0

    # Compact JSON output keeps per-seed audit metrics well under 256 KB
    split_compact = run_split("smoke", (101,), (4,), spec=fast_spec, include_oracle=False, include_controls=False, compact_per_seed=True)
    raw_bytes = len(json.dumps(split_compact, indent=2, sort_keys=True, allow_nan=False).encode("utf-8"))
    assert raw_bytes < 16_384
    assert "per_seed" in split_compact["by_n"]["4"]
    summary_only = compact_v7_payload({"splits": {"smoke": split_compact}}, summary_only=True)
    assert "per_seed" not in summary_only["splits"]["smoke"]["by_n"]["4"]
    assert "last_seed" in summary_only["splits"]["smoke"]["by_n"]["4"]
