"""CPU-only verification tests for climb iterations iter211, iter212, and iter213_combined."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from merging import c15, iter210_v42_assembled
from merging.iter211_minimax_ridge_cv import Iter211Config, fit_branch_iter211
from merging.iter212_fp8_refit_and_group_scale import (
    GroupScaledFP8Payload,
    dequantize_group_scaled_fp8,
    quantize_group_scaled_fp8,
    roundtrip_branch_iter212,
)
from merging.iter214_v43_guarded import (
    fit_branch_iter214,
    fp8_guarded_repair_score,
    roundtrip_branch_iter214,
)
from merging.iter215_v43_champion import (
    _compute_qr_target_basis,
    _eval_exact_full_space_retention,
    fit_branch_iter215,
    fp8_guarded_repair_score_iter215,
    roundtrip_branch_iter215,
)
from particle_slider_merging.fp8 import (
    FP8_DTYPE,
    dequantize_scaled_fp8,
    quantize_scaled_fp8,
    roundtrip_branch_scaled_fp8,
)
from particle_slider_merging.metrics import assert_finite_json
from particle_slider_merging.repair import BudgetLadder, worst_first_repair
from particle_slider_merging.solver import Budget, CompactBranch
from particle_slider_merging.v42 import (
    BranchFitResult,
    KilledFamilyError,
    V42Config,
    fit_branch_v42_from_x,
)

RESULTS_DIR = _PKG_ROOT / "results"
EXPORT_SCRIPT = _PKG_ROOT / "merging" / "export_leaderboard.py"


def _make_mini_n4_fixture(seed: int = 77):
    records, store = c15.make_synthetic_anima_bundle(
        ("moonlit", "dusk", "candlelit", "bad-intent"),
        num_branches=2,
        d_in_self=32,
        d_in_cross=24,
        d_out=32,
        rank=8,
        branch_width=24,
        router_width=12,
        num_particles=32,
        train_rows=128,
        held_rows=64,
        audit_rows=64,
        seed=seed,
    )
    sources = [r.load_branch(0, device="cpu") for r in records]
    clouds = [r.particles.clone() for r in records]
    weights = [s.source_gain for s in sources]
    x_train = store.get("train", 0, device="cpu", dtype=torch.float32)
    x_held = store.get("held", 0, device="cpu", dtype=torch.float32)
    budget = Budget(particles=16, hidden=12, down=6, up=16)
    return sources, clouds, weights, x_train, x_held, budget


# ---------------------------------------------------------------------------
# Iteration 211: standalone, leak-free, killed-family guards, exact_union
# ---------------------------------------------------------------------------


def test_iter211_standalone_and_exact_union():
    sources, clouds, weights, x_train, x_held, budget = _make_mini_n4_fixture(seed=41)
    cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4)

    res = fit_branch_iter211(
        sources,
        x_train,
        x_held,
        clouds=clouds,
        weights=weights,
        budget=budget,
        config=cfg,
        rung_name="iter211",
        exact_union=False,
    )
    assert isinstance(res, BranchFitResult)
    assert isinstance(res.branch, CompactBranch)
    assert res.rung_name == "iter211"
    assert res.exact_union is False
    assert len(res.block_retentions) == len(sources)
    assert res.ensemble_retention > 0.70
    assert res.min_block_retention > 0.60

    # Exact-union rung must remain lossless (~1.0 retention) and handle budget=None
    exact_res = fit_branch_iter211(
        sources,
        x_train,
        x_held,
        clouds=clouds,
        weights=weights,
        budget=None,
        config=cfg,
        rung_name="exact_union",
        exact_union=True,
    )
    assert exact_res.exact_union is True
    assert exact_res.ensemble_retention > 0.9999
    assert exact_res.min_block_retention > 0.9999


def test_iter211_strictly_leak_free_wrt_x_held():
    """Weights, codebook, and scalar alpha must be bit-for-bit independent of x_held."""
    sources, clouds, weights, x_train, x_held, budget = _make_mini_n4_fixture(seed=42)
    cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4)

    res_none = fit_branch_iter211(
        sources, x_train, None, clouds=clouds, weights=weights, budget=budget, config=cfg
    )
    res_held = fit_branch_iter211(
        sources, x_train, x_held, clouds=clouds, weights=weights, budget=budget, config=cfg
    )
    res_poisoned = fit_branch_iter211(
        sources,
        x_train,
        x_held * 1234.5 + 99.0,
        clouds=clouds,
        weights=weights,
        budget=budget,
        config=cfg,
    )

    assert res_none.alpha == res_held.alpha == res_poisoned.alpha
    assert torch.equal(res_none.codebook, res_held.codebook)
    assert torch.equal(res_none.codebook, res_poisoned.codebook)
    sd0 = res_none.branch.state_dict()
    sd1 = res_held.branch.state_dict()
    sd2 = res_poisoned.branch.state_dict()
    assert sd0.keys() == sd1.keys() == sd2.keys()
    for k in sd0:
        assert torch.equal(sd0[k], sd1[k]), f"Leakage detected in parameter {k} (None vs x_held)"
        assert torch.equal(sd0[k], sd2[k]), f"Leakage detected in parameter {k} (None vs poisoned x_held)"


def test_iter211_killed_family_guards():
    sources, clouds, weights, x_train, x_held, budget = _make_mini_n4_fixture(seed=43)

    bad_configs = [
        V42Config(wd_mode="shared"),
        V42Config(alpha_mode="vector"),
        V42Config(refit_mode="global_only", allow_killed_controls=True),
        V42Config(refit_mode="plain_ls", ridge=0.0, tsvd_rtol=0.0, allow_killed_controls=True),
        V42Config(anchor_weight=0.0, allow_killed_controls=True),
        V42Config(refit_mode="weighted_refit"),
        V42Config(refit_mode="extended_affine_refit"),
        V42Config(refit_mode="naive_avg"),
        V42Config(allow_killed_controls=True),
    ]
    for bad_cfg in bad_configs:
        with pytest.raises(KilledFamilyError):
            fit_branch_iter211(
                sources,
                x_train,
                x_held,
                clouds=clouds,
                weights=weights,
                budget=budget,
                config=bad_cfg,
            )


def test_iter211_improves_tight_n10_synthetic_compact_floor():
    """On tight N=10 compact synthetic Anima branches, iter211 must lift base retention over v42."""
    records, store = c15.make_synthetic_anima_bundle(c15.DEFAULT_N10_SLIDERS, num_branches=4, seed=210)
    ladder = c15.make_budget_ladder(10, rank=8, hidden=24, particles=32, up_max=32)
    compact_bgt = ladder.rungs[0].budget
    cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4)

    v42_scores = []
    i211_scores = []
    for b_idx in range(4):
        sources = [r.load_branch(b_idx) for r in records]
        clouds = [r.particles for r in records]
        weights = [s.source_gain for s in sources]
        x_tr = store.get("train", b_idx)
        x_he = store.get("held", b_idx)
        r_v42 = fit_branch_v42_from_x(
            sources, x_tr, x_he, clouds=clouds, weights=weights, budget=compact_bgt, config=cfg
        )
        r_211 = fit_branch_iter211(
            sources, x_tr, x_he, clouds=clouds, weights=weights, budget=compact_bgt, config=cfg
        )
        v42_scores.append(r_v42.worst_score)
        i211_scores.append(r_211.worst_score)

    assert sum(i211_scores) / len(i211_scores) > sum(v42_scores) / len(v42_scores) + 0.05
    assert min(i211_scores) > min(v42_scores) + 0.02


# ---------------------------------------------------------------------------
# Iteration 212: groupwise scaled FP8, exact byte accounting, post-quant refit
# ---------------------------------------------------------------------------


def test_iter212_group_fp8_exact_byte_accounting_and_roundtrip():
    gen = torch.Generator().manual_seed(123)
    state = {
        "down.weight": torch.randn((8, 2048), generator=gen) * 0.02,
        "up.weight": torch.randn((2048, 40), generator=gen) * 0.05,
        "reduce.weight": torch.randn((40, 80), generator=gen) * 0.1,
        "net.0.weight": torch.randn((48, 12), generator=gen) * 0.2,
        "net.0.bias": torch.randn((48,), generator=gen) * 0.01,
        "small.weight": torch.randn((4, 4), generator=gen) * 0.5,
    }
    payload = quantize_group_scaled_fp8(state, group_size=32, min_elements=64, keep_1d_fp32=True)
    assert isinstance(payload, GroupScaledFP8Payload)

    # Exact byte-level verification
    expected_fp32 = sum(int(t.numel()) * 4 for t in state.values())
    expected_fp8 = 0
    for k, orig in state.items():
        q_t = payload.tensors[k]
        assert q_t.shape == orig.shape
        if orig.numel() < 64 or orig.ndim <= 1:
            assert q_t.dtype == torch.float32
            assert k not in payload.scales
            expected_fp8 += int(orig.numel()) * 4
        else:
            assert q_t.dtype == FP8_DTYPE
            assert k in payload.scales
            n_groups = (int(orig.shape[-1]) + 32 - 1) // 32
            assert payload.scales[k].shape == orig.shape[:-1] + (n_groups,)
            assert payload.scales[k].dtype == torch.float32
            expected_fp8 += int(orig.numel()) * 1 + int(payload.scales[k].numel()) * 4

    assert payload.stats.raw_fp32_bytes == expected_fp32
    assert payload.stats.fp8_total_bytes == expected_fp8
    assert abs(payload.stats.compression_ratio - (expected_fp8 / expected_fp32)) < 1e-12
    # On realistic Anima 2048-dim geometry, group_size=32 must sit cleanly around ~0.28-0.32x FP32
    assert 0.26 <= payload.stats.compression_ratio <= 0.32

    restored = dequantize_group_scaled_fp8(payload, target_dtype=torch.float32)
    assert restored.keys() == state.keys()
    for k, orig in state.items():
        assert restored[k].shape == orig.shape
        assert restored[k].dtype == torch.float32
        assert torch.isfinite(restored[k]).all()
        rel = (orig - restored[k]).norm() / orig.norm().clamp_min(1e-12)
        assert float(rel.item()) < 0.04


def test_iter212_killed_family_and_nonfinite_guards():
    sources, clouds, weights, x_train, _x_held, budget = _make_mini_n4_fixture(seed=44)
    res = fit_branch_v42_from_x(sources, x_train, None, clouds=clouds, weights=weights, budget=budget)

    # Unscaled FP8 must be rejected everywhere
    with pytest.raises(KilledFamilyError):
        quantize_group_scaled_fp8({"w": torch.randn(16, 64)}, scaled=False)
    with pytest.raises(KilledFamilyError):
        quantize_group_scaled_fp8({"w": torch.randn(16, 64)}, mode="unscaled")
    with pytest.raises(KilledFamilyError):
        roundtrip_branch_iter212(
            res.branch, sources, x_train, clouds=clouds, weights=weights, codebook=res.codebook, scaled=False
        )
    with pytest.raises(KilledFamilyError):
        roundtrip_branch_iter212(
            res.branch,
            sources,
            x_train,
            clouds=clouds,
            weights=weights,
            codebook=res.codebook,
            config=V42Config(alpha_mode="vector"),
        )

    # Missing scales on dequantization must raise KilledFamilyError
    pl = quantize_group_scaled_fp8({"w": torch.randn(16, 64)}, group_size=32)
    pl.scales.clear()
    with pytest.raises(KilledFamilyError):
        dequantize_group_scaled_fp8(pl)

    # Non-finite tensors must raise ValueError
    bad_t = torch.randn(16, 64)
    bad_t[0, 0] = float("nan")
    with pytest.raises(ValueError):
        quantize_group_scaled_fp8({"w": bad_t})


def test_iter212_roundtrip_improves_over_per_row_and_supports_rescaling():
    """Post-quant refit + group_size=32 must beat per_row scaled FP8 and preserve strength rescaling."""
    records, store = c15.make_synthetic_anima_bundle(c15.DEFAULT_N10_SLIDERS, num_branches=4, seed=210)
    ladder = c15.make_budget_ladder(10, rank=8, hidden=24, particles=32, up_max=32)
    exact_rung = ladder.rungs[-1]
    cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4)

    per_row_worsts = []
    i212_worsts = []
    for b_idx in range(4):
        sources = [r.load_branch(b_idx) for r in records]
        clouds = [r.particles for r in records]
        eff_w = [s.source_gain for s in sources]
        x_tr = store.get("train", b_idx)
        x_he = store.get("held", b_idx)
        res = fit_branch_v42_from_x(
            sources,
            x_tr,
            x_he,
            clouds=clouds,
            weights=eff_w,
            budget=exact_rung.budget,
            config=cfg,
            exact_union=True,
        )

        br_pr, cb_pr, _ = c15.quantize_dequantize_branch_fp8(
            res.branch, res.codebook, scaled=True, mode="per_row"
        )
        ev_pr = c15.evaluate_merged_branch_on_x(br_pr, cb_pr, sources, clouds, [1.0] * 10, x_he)
        per_row_worsts.append(min(ev_pr["ensemble_retention"], ev_pr["min_block_retention"]))

        br_212, meta_212 = roundtrip_branch_iter212(
            res.branch,
            sources,
            x_tr,
            clouds=clouds,
            weights=eff_w,
            codebook=res.codebook,
            config=cfg,
            group_size=32,
        )
        cb_212 = meta_212["codebook"]
        assert meta_212["scaled"] is True
        assert meta_212["group_size"] == 32
        assert meta_212["fp8_total_bytes"] > 0
        assert meta_212["fp32_total_bytes"] > meta_212["fp8_total_bytes"]
        assert 0.20 < meta_212["compression_ratio"] < 0.50

        ev_212 = c15.evaluate_merged_branch_on_x(br_212, cb_212, sources, clouds, [1.0] * 10, x_he)
        i212_worsts.append(min(ev_212["ensemble_retention"], ev_212["min_block_retention"]))

        # Verify strength rescaling (x0.5 / x1.5) stays accurate after iter212 FP8 round-trip
        rescale_mults = [0.5, 1.5] + [1.0] * 8
        ev_rs = c15.evaluate_merged_branch_on_x(
            br_212, cb_212, sources, clouds, [1.0] * 10, x_he, rescale_multipliers=rescale_mults
        )
        assert ev_rs["ensemble_retention"] > 0.99
        assert ev_rs["min_block_retention"] > 0.99

    assert min(i212_worsts) > min(per_row_worsts)
    assert sum(i212_worsts) / len(i212_worsts) > sum(per_row_worsts) / len(per_row_worsts)


# ---------------------------------------------------------------------------
# Live end-to-end CLI smoke execution through iter210_v42_assembled.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "candidate,expect_fit_hook,expect_fp8_hook",
    [
        ("iter211", "iter211_minimax_ridge_cv:fit_branch_iter211", False),
        ("iter212", "default:fit_branch_v42_from_x", True),
        ("iter213_combined", "iter211_minimax_ridge_cv:fit_branch_iter211", True),
    ],
)
def test_iter210_cli_live_smoke_candidates(
    tmp_path: Path,
    candidate: str,
    expect_fit_hook: str,
    expect_fp8_hook: bool,
):
    """Run live CLI smoke for --candidate iter211, iter212, and iter213_combined on CPU."""
    out_json = tmp_path / f"{candidate}_smoke.json"
    rc = iter210_v42_assembled.main(
        [
            "--mode",
            "smoke",
            "--mini-branches",
            "4",
            "--device",
            "cpu",
            "--require-v42-package",
            "--candidate",
            candidate,
            "--train-rows",
            "96",
            "--held-rows",
            "48",
            "--audit-rows",
            "48",
            "--incremental-steps",
            "3",
            "--repair-caps",
            "0,0.5,1.0",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert_finite_json(data)
    assert data["candidate_id"] == candidate
    assert expect_fit_hook in data["provenance"]["fit_branch_hook"]
    n10_fp8 = data["n10_battery"]["scaled_fp8"]
    assert n10_fp8["storage"]["used_custom_fp8_hook"] is expect_fp8_hook
    assert n10_fp8["fp8_total_bytes"] > 0
    assert 0.20 < n10_fp8["compression_ratio"] < 0.60
    # Unscaled FP8 negative control must NEVER invoke the custom scaled FP8 hook
    assert data["n10_battery"]["unscaled_fp8_control"]["storage"]["used_custom_fp8_hook"] is False


# ---------------------------------------------------------------------------
# Iteration 214 (v4.3 guarded): fit, leak-free 3-way FP8 gate, FP8-guarded repair
# ---------------------------------------------------------------------------


def test_iter214_fit_standalone_leak_free_and_killed_guards():
    sources, clouds, weights, x_train, x_held, budget = _make_mini_n4_fixture(seed=51)
    cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4)

    # N=4 fit + bit-for-bit x_held leak-free guarantee
    res_none = fit_branch_iter214(
        sources, x_train, None, clouds=clouds, weights=weights, budget=budget, config=cfg
    )
    res_held = fit_branch_iter214(
        sources, x_train, x_held, clouds=clouds, weights=weights, budget=budget, config=cfg
    )
    res_poison = fit_branch_iter214(
        sources,
        x_train,
        x_held * 999.0 - 42.0,
        clouds=clouds,
        weights=weights,
        budget=budget,
        config=cfg,
    )
    assert isinstance(res_held, BranchFitResult)
    assert res_held.rung_name == "iter214"
    assert res_none.alpha == res_held.alpha == res_poison.alpha
    assert torch.equal(res_none.codebook, res_held.codebook)
    for k, v0 in res_none.branch.state_dict().items():
        assert torch.equal(v0, res_held.branch.state_dict()[k])
        assert torch.equal(v0, res_poison.branch.state_dict()[k])

    # Small-N (N=2) branch + exact_union
    res_n2 = fit_branch_iter214(
        sources[:2], x_train, x_held, clouds=clouds[:2], weights=weights[:2], budget=budget, config=cfg
    )
    assert res_n2.ensemble_retention > 0.75
    res_exact = fit_branch_iter214(
        sources,
        x_train,
        x_held,
        clouds=clouds,
        weights=weights,
        budget=None,
        config=cfg,
        rung_name="exact_union",
        exact_union=True,
    )
    assert res_exact.exact_union is True
    assert res_exact.min_block_retention > 0.9999

    # Killed-family guards
    with pytest.raises(KilledFamilyError):
        fit_branch_iter214(
            sources,
            x_train,
            x_held,
            clouds=clouds,
            weights=weights,
            budget=budget,
            config=V42Config(alpha_mode="vector"),
        )
    with pytest.raises(KilledFamilyError):
        fit_branch_iter214(
            sources,
            x_train,
            x_held,
            clouds=clouds,
            weights=weights,
            budget=budget,
            config=V42Config(allow_killed_controls=True),
        )


def test_iter214_roundtrip_3way_gate_never_loses_to_per_row_and_recovers_n10():
    cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4)

    # N=2 & N=3: leak-free train-set gate must NEVER lose to per_row on x_train
    for sids in (c15.DEFAULT_N2_SLIDERS, c15.DEFAULT_N3_SLIDERS):
        recs, store = c15.make_synthetic_anima_bundle(sids, num_branches=2, seed=214)
        ladder = c15.make_budget_ladder(len(sids), rank=8, hidden=24, particles=32, up_max=32)
        for b_idx in range(2):
            sources = [r.load_branch(b_idx) for r in recs]
            clouds = [r.particles for r in recs]
            eff_w = [s.source_gain for s in sources]
            x_tr = store.get("train", b_idx)
            x_he = store.get("held", b_idx)
            res = fit_branch_iter214(
                sources, x_tr, x_he, clouds=clouds, weights=eff_w, budget=ladder.rungs[2].budget, config=cfg
            )
            q_br, meta = roundtrip_branch_iter214(
                res.branch, sources, x_tr, clouds=clouds, weights=eff_w, codebook=res.codebook, config=cfg, group_size=32
            )
            assert meta["scaled"] is True
            assert meta["selected_fp8_mode"] in ("per_row", "group_32_pure", "group_32_refit")
            assert meta["fp8_total_bytes"] > 0
            assert meta["fp32_total_bytes"] > meta["fp8_total_bytes"]
            # Must never lose to per_row on x_train!
            pr_tr = meta["candidate_train_scores"]["per_row_train"]
            assert meta["train_worst_retention"] >= pr_tr - 1e-5
            assert isinstance(q_br, CompactBranch)

    # Unscaled FP8 must raise KilledFamilyError
    sources4, clouds4, weights4, x_tr4, _, bgt4 = _make_mini_n4_fixture(seed=52)
    r4 = fit_branch_iter214(sources4, x_tr4, None, clouds=clouds4, weights=weights4, budget=bgt4, config=cfg)
    with pytest.raises(KilledFamilyError):
        roundtrip_branch_iter214(
            r4.branch, sources4, x_tr4, clouds=clouds4, weights=weights4, codebook=r4.codebook, scaled=False
        )

    # N=10: must recover held-out FP8 retention over per_row
    recs10, store10 = c15.make_synthetic_anima_bundle(c15.DEFAULT_N10_SLIDERS, num_branches=4, seed=210)
    ladder10 = c15.make_budget_ladder(10, rank=8, hidden=24, particles=32, up_max=32)
    pr_scores, g214_scores = [], []
    for b_idx in range(4):
        sources = [r.load_branch(b_idx) for r in recs10]
        clouds = [r.particles for r in recs10]
        eff_w = [s.source_gain for s in sources]
        x_tr = store10.get("train", b_idx)
        x_he = store10.get("held", b_idx)
        res = fit_branch_iter214(
            sources,
            x_tr,
            x_he,
            clouds=clouds,
            weights=eff_w,
            budget=ladder10.rungs[-1].budget,
            config=cfg,
            exact_union=True,
        )
        br_pr, cb_pr, _ = c15.quantize_dequantize_branch_fp8(res.branch, res.codebook, scaled=True, mode="per_row")
        ev_pr = c15.evaluate_merged_branch_on_x(br_pr, cb_pr, sources, clouds, [1.0] * 10, x_he)
        pr_scores.append(min(ev_pr["ensemble_retention"], ev_pr["min_block_retention"]))

        br_214, meta_214 = roundtrip_branch_iter214(
            res.branch, sources, x_tr, clouds=clouds, weights=eff_w, codebook=res.codebook, config=cfg, group_size=32
        )
        ev_214 = c15.evaluate_merged_branch_on_x(br_214, meta_214["codebook"], sources, clouds, [1.0] * 10, x_he)
        g214_scores.append(min(ev_214["ensemble_retention"], ev_214["min_block_retention"]))

    assert min(g214_scores) > min(pr_scores)
    assert sum(g214_scores) / len(g214_scores) > sum(pr_scores) / len(pr_scores)


def test_iter214_fp8_guarded_repair_score_and_worst_first_upgrade():
    sources, clouds, weights, x_train, x_held, _ = _make_mini_n4_fixture(seed=53)
    cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4)
    ladder = BudgetLadder.default(len(sources), rank=8, hidden=24, particles=32, up_max=32)

    # Fit compact rung; artificially set worst_score=0.985 to simulate a tight compact branch
    # that barely clears FP32 >= 0.980 while having fragile train FP8 < fp8_floor.
    res_compact = fit_branch_iter214(
        sources, x_train, x_held, clouds=clouds, weights=weights, budget=ladder.rungs[0].budget, config=cfg, rung_name="compact"
    )
    res_compact.worst_score = 0.985

    # 1. Fast-path when fp32 worst < fp32_floor (must NOT populate fp8_cache)
    res_low = fit_branch_iter214(
        sources, x_train, x_held, clouds=clouds, weights=weights, budget=ladder.rungs[0].budget, config=cfg, rung_name="compact"
    )
    res_low.worst_score = 0.910
    cache_low: dict = {}
    sc_low = fp8_guarded_repair_score(
        res_low, sources, x_train, clouds=clouds, weights=weights, fp8_floor=0.955, fp32_floor=0.980, fp8_cache=cache_low
    )
    assert sc_low == pytest.approx(0.910)
    assert "result" not in cache_low

    # 2. Fast-path on high/exact_union rungs
    res_high = fit_branch_iter214(
        sources, x_train, x_held, clouds=clouds, weights=weights, budget=ladder.rungs[3].budget, config=cfg, rung_name="high"
    )
    res_high.worst_score = 0.995
    cache_high: dict = {}
    sc_high = fp8_guarded_repair_score(
        res_high, sources, x_train, clouds=clouds, weights=weights, fp8_floor=0.9999, fp32_floor=0.980, fp8_cache=cache_high
    )
    assert sc_high == pytest.approx(0.995)
    assert "result" not in cache_high

    # 3. Triggered guard on tight compact rung when fp8_floor > train_sfp8_worst + cache reuse
    cache_hit: dict = {}
    sc_trig, q_pair = fp8_guarded_repair_score(
        res_compact,
        sources,
        x_train,
        clouds=clouds,
        weights=weights,
        group_size=32,
        fp8_floor=0.9999,
        fp32_floor=0.980,
        fp8_cache=cache_hit,
        return_quantized=True,
    )
    assert sc_trig < 0.980
    assert "result" in cache_hit
    assert q_pair is not None
    assert q_pair[0] is cache_hit["result"][0] and q_pair[1] is cache_hit["result"][1]
    # Second call reuses exact cached quantized branch without recomputing
    sc_trig2, q_pair2 = fp8_guarded_repair_score(
        res_compact,
        sources,
        x_train,
        clouds=clouds,
        weights=weights,
        group_size=32,
        fp8_floor=0.9999,
        fp32_floor=0.980,
        fp8_cache=cache_hit,
        return_quantized=True,
    )
    assert sc_trig2 == pytest.approx(sc_trig)
    assert q_pair2[0] is q_pair[0]

    # 4. Passing guard when fp8_floor <= train_sfp8_worst returns exact fp32_worst
    sc_pass = fp8_guarded_repair_score(
        res_compact, sources, x_train, clouds=clouds, weights=weights, group_size=32, fp8_floor=0.50, fp32_floor=0.980
    )
    assert sc_pass == pytest.approx(0.985)

    # 5. Integration with worst_first_repair: upgrades the FP8-fragile compact branch!
    def _refit(_idx: int, rung):
        return fit_branch_iter214(
            sources,
            x_train,
            x_held,
            clouds=clouds,
            weights=weights,
            budget=rung.budget,
            config=cfg,
            rung_name=rung.name,
            exact_union=rung.exact_union,
        )

    rep = worst_first_repair(
        [res_compact],
        _refit,
        ladder=ladder,
        floor_target=0.980,
        metric_fn=lambda r: fp8_guarded_repair_score(
            r, sources, x_train, clouds=clouds, weights=weights, group_size=32, fp8_floor=0.9999, fp32_floor=0.980
        ),
    )
    assert rep.repair_steps >= 1
    assert rep.results[0].rung_name != "compact"


# ---------------------------------------------------------------------------
# Iteration 215 (Procedure v4.3 Champion): N<=3 exact v4.2 + N>=4 OOF FP8 guard
# ---------------------------------------------------------------------------


def test_iter215_small_n_exact_v42_and_per_row_delegation():
    """For N<=3, iter215 must be bit-for-bit identical to v4.2 + per_row FP8 + pure FP32 repair."""
    cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4)

    for sids in (c15.DEFAULT_N2_SLIDERS, c15.DEFAULT_N3_SLIDERS):
        recs, store = c15.make_synthetic_anima_bundle(
            sids,
            num_branches=2,
            d_in_self=32,
            d_in_cross=24,
            d_out=32,
            rank=8,
            branch_width=24,
            router_width=12,
            num_particles=32,
            train_rows=128,
            held_rows=64,
            audit_rows=64,
            seed=215,
        )
        ladder = c15.make_budget_ladder(len(sids), rank=8, hidden=24, particles=32, up_max=32)
        bgt = ladder.rungs[0].budget
        sources = [r.load_branch(0) for r in recs]
        clouds = [r.particles.clone() for r in recs]
        eff_w = [s.source_gain for s in sources]
        x_tr = store.get("train", 0)
        x_he = store.get("held", 0)

        r_v42 = fit_branch_v42_from_x(
            sources, x_tr, x_he, clouds=clouds, weights=eff_w, budget=bgt, config=cfg, rung_name="compact"
        )
        r_215 = fit_branch_iter215(
            sources, x_tr, x_he, clouds=clouds, weights=eff_w, budget=bgt, config=cfg, rung_name="compact"
        )
        assert r_215.alpha == r_v42.alpha
        assert r_215.worst_score == r_v42.worst_score
        assert r_215.ensemble_retention == r_v42.ensemble_retention
        assert r_215.block_retentions == r_v42.block_retentions
        assert r_215.param_count == r_v42.param_count
        assert torch.equal(r_215.codebook, r_v42.codebook)
        for k, v0 in r_v42.branch.state_dict().items():
            assert torch.equal(v0, r_215.branch.state_dict()[k]), f"N={len(sids)} mismatch in {k}"

        # Scaled FP8 must delegate strictly to per_row (branch + codebook)
        q_215, meta_215 = roundtrip_branch_iter215(
            r_215.branch, sources, x_tr, clouds=clouds, weights=eff_w, codebook=r_215.codebook, config=cfg, group_size=32
        )
        pr_br, pr_pl = roundtrip_branch_scaled_fp8(r_v42.branch, mode="per_row", allow_unscaled_control=False)
        pr_cb_pl = quantize_scaled_fp8({"codebook": r_v42.codebook}, mode="per_row", allow_unscaled_control=False)
        pr_cb = dequantize_scaled_fp8(pr_cb_pl, allow_unscaled_control=False, target_dtype=torch.float32)["codebook"]

        assert meta_215["scaled"] is True
        assert meta_215["mode"] == "per_row"
        assert meta_215["selected_fp8_mode"] == "per_row"
        assert meta_215["fp32_total_bytes"] == pr_pl.stats.raw_fp32_bytes + pr_cb_pl.stats.raw_fp32_bytes
        assert meta_215["fp8_total_bytes"] == pr_pl.stats.compressed_bytes + pr_cb_pl.stats.compressed_bytes
        assert torch.equal(meta_215["codebook"], pr_cb)
        for k, v0 in pr_br.state_dict().items():
            assert torch.equal(v0, q_215.state_dict()[k]), f"N={len(sids)} FP8 mismatch in {k}"

        # Repair guard at N<=3 must immediately return fp32 worst_score with zero FP8 work/cache writes
        r_215.worst_score = 0.985
        cache_n: dict = {}
        sc, q_pair = fp8_guarded_repair_score_iter215(
            r_215,
            sources,
            x_tr,
            clouds=clouds,
            weights=eff_w,
            codebook=r_215.codebook,
            config=cfg,
            fp8_floor=0.9999,
            fp32_floor=0.980,
            fp8_cache=cache_n,
            return_quantized=True,
        )
        assert sc == pytest.approx(0.985)
        assert q_pair is None
        assert cache_n == {}

    # N=4 leak-free x_held check, exact_union, and killed-family guards
    sources4, clouds4, weights4, x_tr4, x_he4, bgt4 = _make_mini_n4_fixture(seed=61)
    r_none = fit_branch_iter215(sources4, x_tr4, None, clouds=clouds4, weights=weights4, budget=bgt4, config=cfg)
    r_held = fit_branch_iter215(sources4, x_tr4, x_he4, clouds=clouds4, weights=weights4, budget=bgt4, config=cfg)
    r_pois = fit_branch_iter215(
        sources4, x_tr4, x_he4 * 777.0 + 13.0, clouds=clouds4, weights=weights4, budget=bgt4, config=cfg
    )
    assert r_none.alpha == r_held.alpha == r_pois.alpha
    assert torch.equal(r_none.codebook, r_held.codebook)
    for k, v0 in r_none.branch.state_dict().items():
        assert torch.equal(v0, r_held.branch.state_dict()[k])
        assert torch.equal(v0, r_pois.branch.state_dict()[k])

    r_exact = fit_branch_iter215(
        sources4, x_tr4, x_he4, clouds=clouds4, weights=weights4, budget=None, config=cfg, rung_name="exact_union", exact_union=True
    )
    assert r_exact.exact_union is True and r_exact.min_block_retention > 0.9999

    with pytest.raises(KilledFamilyError):
        fit_branch_iter215(
            sources4, x_tr4, x_he4, clouds=clouds4, weights=weights4, budget=bgt4, config=V42Config(alpha_mode="vector")
        )
    with pytest.raises(KilledFamilyError):
        roundtrip_branch_iter215(
            r_held.branch, sources4, x_tr4, clouds=clouds4, weights=weights4, codebook=r_held.codebook, scaled=False
        )


def test_iter215_oof_fp8_guard_catches_in_sample_optimistic_and_upgrades():
    """OOF+jitter exact full-space FP8 guard must catch in-sample-optimistic fragile branches and upgrade them."""
    records, store = c15.make_synthetic_anima_bundle(
        ("moonlit", "dusk", "candlelit", "bad-intent"),
        num_branches=1,
        d_in_self=64,
        d_in_cross=64,
        d_out=256,
        rank=8,
        branch_width=24,
        router_width=12,
        num_particles=32,
        train_rows=160,
        held_rows=64,
        audit_rows=64,
        seed=215,
    )
    sources = [r.load_branch(0) for r in records]
    clouds = [r.particles.clone() for r in records]
    weights = [s.source_gain for s in sources]
    x_tr = store.get("train", 0)
    x_he = store.get("held", 0)
    cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4)
    ladder = BudgetLadder.default(len(sources), rank=8, hidden=24, particles=32, up_max=256)

    res_compact = fit_branch_iter215(
        sources, x_tr, x_he, clouds=clouds, weights=weights, budget=ladder.rungs[0].budget, config=cfg, rung_name="compact"
    )
    # 1. Exact full-space Gram evaluator must match c15 full-space evaluation to <1e-5
    q_full, m_full = roundtrip_branch_iter215(
        res_compact.branch, sources, x_tr, clouds=clouds, weights=weights, codebook=res_compact.codebook, config=cfg, group_size=32
    )
    ev_c15 = c15.evaluate_merged_branch_on_x(q_full, m_full["codebook"], sources, clouds, [1.0] * 4, x_he)
    c15_worst = min(ev_c15["ensemble_retention"], ev_c15["min_block_retention"])
    q_mat_d, r_parts_d = _compute_qr_target_basis(sources, weights, x_he.device)
    gram_worst, _, _ = _eval_exact_full_space_retention(
        q_full, m_full["codebook"], sources, clouds, x_he, q_mat_d=q_mat_d, r_parts_d=r_parts_d
    )
    assert abs(gram_worst - c15_worst) < 1e-5

    # 2. Construct an in-sample-optimistic / OOF-fragile scenario:
    #    Compare iter214's in-sample Q-projected train_worst_retention vs iter215's OOF+jitter exact full-space score.
    in_sample_q = float(m_full["train_worst_retention"])
    res_compact.worst_score = 0.985

    # Trigger OOF measurement on res_compact
    probe_cache: dict = {}
    _ = fp8_guarded_repair_score_iter215(
        res_compact,
        sources,
        x_tr,
        clouds=clouds,
        weights=weights,
        codebook=res_compact.codebook,
        config=cfg,
        group_size=32,
        fp8_floor=0.9999,
        fp32_floor=0.980,
        fp8_cache=probe_cache,
    )
    oof_score = next(iter(res_compact._iter215_oof_fp8_scores.values()))
    # Rejected rung must NOT pollute fp8_cache with an unfinalized x_fit-only branch
    assert "result" not in probe_cache
    # Full-space OOF+jitter score must be strictly less optimistic than in-sample Q-projected train score
    assert oof_score < in_sample_q

    # Choose fp8_floor strictly between oof_score and in_sample_q:
    # iter214 (in-sample Q-projected) MISSES it (>= 0.980), while iter215 (OOF+jitter full-space) CATCHES it (< 0.980)!
    mid_floor = 0.5 * (oof_score + in_sample_q)
    sc_214 = fp8_guarded_repair_score(
        res_compact, sources, x_tr, clouds=clouds, weights=weights, codebook=res_compact.codebook, config=cfg, group_size=32, fp8_floor=mid_floor, fp32_floor=0.980
    )
    sc_215, q_fail = fp8_guarded_repair_score_iter215(
        res_compact,
        sources,
        x_tr,
        clouds=clouds,
        weights=weights,
        codebook=res_compact.codebook,
        config=cfg,
        group_size=32,
        fp8_floor=mid_floor,
        fp32_floor=0.980,
        return_quantized=True,
    )
    assert sc_214 == pytest.approx(0.985)
    assert sc_215 < 0.980
    assert q_fail is None

    # 3. Passing OOF guard refits once on FULL x_train, stores in fp8_cache, and reuses exact object
    pass_cache: dict = {}
    sc_pass, q_pass = fp8_guarded_repair_score_iter215(
        res_compact,
        sources,
        x_tr,
        clouds=clouds,
        weights=weights,
        codebook=res_compact.codebook,
        config=cfg,
        group_size=32,
        fp8_floor=oof_score - 0.05,
        fp32_floor=0.980,
        fp8_cache=pass_cache,
        return_quantized=True,
    )
    assert sc_pass == pytest.approx(0.985)
    assert q_pass is not None and "result" in pass_cache
    assert q_pass[0] is pass_cache["result"][0]
    sc_pass2, q_pass2 = fp8_guarded_repair_score_iter215(
        res_compact,
        sources,
        x_tr,
        clouds=clouds,
        weights=weights,
        codebook=res_compact.codebook,
        config=cfg,
        group_size=32,
        fp8_floor=oof_score - 0.05,
        fp32_floor=0.980,
        fp8_cache=pass_cache,
        return_quantized=True,
    )
    assert sc_pass2 == pytest.approx(0.985)
    assert q_pass2[0] is q_pass[0]

    # 4. Fast-paths (fp32 < fp32_floor and high rung) do not populate fp8_cache
    res_low = fit_branch_iter215(
        sources, x_tr, x_he, clouds=clouds, weights=weights, budget=ladder.rungs[0].budget, config=cfg, rung_name="compact"
    )
    res_low.worst_score = 0.910
    cache_low: dict = {}
    assert (
        fp8_guarded_repair_score_iter215(
            res_low, sources, x_tr, clouds=clouds, weights=weights, fp8_floor=0.955, fp32_floor=0.980, fp8_cache=cache_low
        )
        == pytest.approx(0.910)
    )
    assert cache_low == {}

    res_high = fit_branch_iter215(
        sources, x_tr, x_he, clouds=clouds, weights=weights, budget=ladder.rungs[3].budget, config=cfg, rung_name="high"
    )
    res_high.worst_score = 0.995
    cache_high: dict = {}
    assert (
        fp8_guarded_repair_score_iter215(
            res_high, sources, x_tr, clouds=clouds, weights=weights, fp8_floor=0.9999, fp32_floor=0.980, fp8_cache=cache_high
        )
        == pytest.approx(0.995)
    )
    assert cache_high == {}

    # 5. worst_first_repair upgrades the OOF-fragile compact branch!
    def _refit(_idx: int, rung):
        return fit_branch_iter215(
            sources,
            x_tr,
            x_he,
            clouds=clouds,
            weights=weights,
            budget=rung.budget,
            config=cfg,
            rung_name=rung.name,
            exact_union=rung.exact_union,
        )

    rep = worst_first_repair(
        [res_compact],
        _refit,
        ladder=ladder,
        floor_target=0.980,
        metric_fn=lambda r: fp8_guarded_repair_score_iter215(
            r, sources, x_tr, clouds=clouds, weights=weights, config=cfg, group_size=32, fp8_floor=mid_floor, fp32_floor=0.980
        ),
    )
    assert rep.repair_steps >= 1
    assert rep.results[0].rung_name != "compact"


# ---------------------------------------------------------------------------
# Artifact integrity & export_leaderboard.py compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filename", ["iter211_v7_toy.json", "iter212_v7_toy.json", "iter214_v7_toy.json", "iter215_v7_toy.json"])
def test_toy_result_artifacts_finite_compact_and_exportable(filename: str):
    path = RESULTS_DIR / filename
    if not path.exists():
        pytest.skip(f"{path} not generated yet")
    raw_bytes = path.read_bytes()
    assert len(raw_bytes) < 256 * 1024, f"{filename} exceeds 256 KB ({len(raw_bytes)} bytes)"
    doc = json.loads(raw_bytes.decode("utf-8"))
    assert_finite_json(doc)
    for split in ("dev", "fresh", "replicate17"):
        assert split in doc["splits"]
        for n_str in ("2", "3", "4", "6", "8"):
            assert n_str in doc["splits"][split]["by_n"]

    proc = subprocess.run(
        [
            sys.executable,
            str(EXPORT_SCRIPT),
            "--result-file",
            str(path),
            "--dry-run",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"export_leaderboard failed on {filename}:\n{proc.stderr}\n{proc.stdout}"
    exported = json.loads(proc.stdout)
    assert_finite_json(exported)
