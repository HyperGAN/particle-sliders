"""CPU verification tests for production Procedure v4.3 defaults, solver.fit_branch, candidate, and leaderboard promotion."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import pytest
import torch

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from merging import c15, export_leaderboard, iter210_v42_assembled
from merging.candidate import (
    PROCEDURE_VERSION,
    V42_PROCEDURE_VERSION,
    CandidateConfig,
    DefaultCandidate,
    V42Candidate,
    V43Candidate,
)
from merging.iter215_v43_champion import (
    fit_branch_iter215,
    fp8_guarded_repair_score_iter215,
    roundtrip_branch_iter215,
)
from merging.v7 import ToyRoutedBranch
from particle_slider_merging import (
    DEFAULT_PROCEDURE,
    Budget,
    BudgetLadder,
    CompactBranch,
    KilledFamilyError,
    V42Config,
    V43Config,
    evaluate_branch_rescaling,
    fit_branch,
    fit_branch_v42,
    fit_branch_v42_from_x,
    fit_branch_v43,
    fit_branch_v43_from_x,
    fp8_guarded_repair_score_v43,
    retention,
    roundtrip_branch_scaled_fp8,
    roundtrip_branch_v43,
    worst_first_repair,
)


def _make_routed_sources(
    n: int,
    seed: int,
    *,
    d_in: int = 32,
    d_out: int = 32,
    rank: int = 8,
    hidden: int = 24,
    particles: int = 32,
):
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


def test_v43_and_solver_have_zero_merging_imports():
    """Production package modules under particle_slider_merging/ must never import merging.*."""
    pkg_dir = _PKG_ROOT / "particle_slider_merging"
    for fname in ("v43.py", "solver.py", "__init__.py"):
        tree = ast.parse((pkg_dir / fname).read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (
                        alias.name == "merging" or alias.name.startswith("merging.")
                    ), f"{fname} must not import {alias.name!r}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not (
                    node.module == "merging" or node.module.startswith("merging.")
                ), f"{fname} must not import from {node.module!r}"


def test_default_fit_branch_contract_list_3d_tensor_state_dict_and_v42_switch():
    """Verify exact 7-arg signature, list vs 3D tensor inputs, CPU fp64 moments, state_dict, and method switch."""
    assert DEFAULT_PROCEDURE == "v43"

    sources, clouds = _make_routed_sources(4, seed=301, d_in=28, d_out=32, rank=8, hidden=24, particles=24)
    gen = torch.Generator().manual_seed(302)
    x_train = torch.randn((192, 28), generator=gen)
    x_held = torch.randn((96, 28), generator=gen)
    weights = [1.0, 0.85, -0.7, 0.4]
    budget = Budget.for_count(4, "compact")
    book = torch.cat(clouds, dim=0)[: budget.particles].contiguous()

    train_list = [s.down(x_train) for s in sources]
    held_list = [s.down(x_held) for s in sources]
    train_3d = torch.stack(train_list, dim=0)
    held_3d = torch.stack(held_list, dim=0)

    br_list, ens_list, blk_list = fit_branch(
        sources, clouds, weights, book, train_list, held_list, budget
    )
    br_3d, ens_3d, blk_3d = fit_branch(
        sources, clouds, weights, book, train_3d, held_3d, budget
    )

    assert isinstance(br_list, CompactBranch)
    assert ens_list.device.type == "cpu" and ens_list.dtype == torch.float64 and ens_list.shape == (3,)
    assert isinstance(blk_list, list) and len(blk_list) == 4
    assert all(m.device.type == "cpu" and m.dtype == torch.float64 and m.shape == (3,) for m in blk_list)

    # List and 3D tensor (Anima particle_merge.py contract) produce bit-for-bit identical results
    torch.testing.assert_close(ens_list, ens_3d, atol=0.0, rtol=0.0)
    for m_a, m_b in zip(blk_list, blk_3d, strict=True):
        torch.testing.assert_close(m_a, m_b, atol=0.0, rtol=0.0)
    sd = br_list.state_dict()
    sd_3d = br_3d.state_dict()
    assert set(sd.keys()) == set(sd_3d.keys())
    for k in sd:
        torch.testing.assert_close(sd[k], sd_3d[k], atol=0.0, rtol=0.0)

    # Anima from_state() compatibility: non-persistent codebook never pollutes state_dict, FP16 finite, exact up rank
    assert "_codebook" not in sd and "particles" not in sd
    assert br_list.up.weight.shape == (32, min(budget.up, 32, 8 * 4))
    assert all(v.half().isfinite().all() for v in sd.values())

    # Explicit method="v42" fallback matches fit_branch_v42 exactly
    br_v42, ens_v42, _ = fit_branch(
        sources, clouds, weights, book, train_list, held_list, budget, method="v42"
    )
    ref_v42 = fit_branch_v42(
        sources, train_list, None, clouds=clouds, weights=weights, codebook=book, budget=budget, held_down_inputs=held_list
    )
    torch.testing.assert_close(ens_v42, ref_v42.ensemble_moments, atol=0.0, rtol=0.0)
    torch.testing.assert_close(br_v42.up.weight, ref_v42.branch.up.weight, atol=0.0, rtol=0.0)

    # Killed methods rejected
    for bad in ("plain_ls", "global_only", "weight_averaging", "unscaled_fp8"):
        with pytest.raises(KilledFamilyError):
            fit_branch(sources, clouds, weights, book, train_list, held_list, budget, method=bad)


def test_default_fit_branch_defeats_mirage_and_plain_ls_controls():
    """Default solver.fit_branch protects weak canaries against mirage merges and stays stable on rank-deficient probes."""
    # 1. Weak Dusk canary vs mirage merge (N=2, tight up=8)
    sources, clouds = _make_routed_sources(2, seed=41, d_in=32, d_out=32, rank=8, hidden=24, particles=32)
    weights = [3.0, 0.2]
    gen = torch.Generator().manual_seed(42)
    latent = torch.randn((256, 6), generator=gen)
    proj = torch.randn((6, 32), generator=gen)
    x_train = latent @ proj + 0.05 * torch.randn((256, 32), generator=gen)
    x_held = torch.randn((128, 6), generator=gen) @ proj + 0.05 * torch.randn((128, 32), generator=gen)
    budget = Budget(particles=12, hidden=12, down=4, up=8)
    book = torch.cat(clouds, dim=0)[: budget.particles].contiguous()

    def_br, _, def_parts = fit_branch(
        sources,
        clouds,
        weights,
        book,
        [s.down(x_train) for s in sources],
        [s.down(x_held) for s in sources],
        budget,
    )
    mirage_res = fit_branch_v42_from_x(
        sources,
        x_train,
        x_held,
        clouds=clouds,
        weights=weights,
        codebook=book,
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
    def_canary = float(retention(def_parts[1], 1.0))
    assert def_canary > mirage_res.block_retentions[1] + 0.15
    rescale_def = evaluate_branch_rescaling(
        def_br, sources, clouds, weights, x_held, [(0.5, 1.5)], codebook=book
    )["0.5,1.5"]
    rescale_mirage = evaluate_branch_rescaling(
        mirage_res.branch, sources, clouds, weights, x_held, [(0.5, 1.5)], codebook=book
    )["0.5,1.5"]
    assert rescale_def["min_block_retention"] > rescale_mirage["min_block_retention"] + 0.15

    # 2. Rank-deficient collinear probes vs plain LS (N=4 exercises v4.3 minimax CV!)
    # Use 1e-4 collinear jitter (well above float32 eps so ill-conditioning is BLAS/LAPACK-invariant).
    rd_sources, rd_clouds = _make_routed_sources(4, seed=71, d_in=24, d_out=32, rank=8, hidden=24, particles=24)
    gen2 = torch.Generator().manual_seed(72)
    base = torch.randn((8, 24), generator=gen2)
    rd_train = base.repeat(16, 1) + 1e-4 * torch.randn((128, 24), generator=gen2)
    rd_held = torch.randn((96, 24), generator=gen2)
    rd_w = [1.0, 0.85, 0.7, 0.3]
    rd_bgt = Budget(particles=12, hidden=8, down=4, up=12)
    rd_book = torch.cat(rd_clouds, dim=0)[: rd_bgt.particles].contiguous()

    _, rd_def_ens_m, rd_def_blk_m = fit_branch(
        rd_sources,
        rd_clouds,
        rd_w,
        rd_book,
        [s.down(rd_train) for s in rd_sources],
        [s.down(rd_held) for s in rd_sources],
        rd_bgt,
    )
    rd_plain = fit_branch_v42_from_x(
        rd_sources,
        rd_train,
        rd_held,
        clouds=rd_clouds,
        weights=rd_w,
        codebook=rd_book,
        budget=rd_bgt,
        config=V42Config(
            anchor_weight=0.0,
            ridge=0.0,
            tsvd_rtol=0.0,
            refit_mode="plain_ls",
            balance_up_svd=False,
            allow_killed_controls=True,
        ),
    )
    rd_def_ens = float(retention(rd_def_ens_m, 1.0))
    rd_def_min = min(float(retention(m, 1.0)) for m in rd_def_blk_m)
    assert rd_def_ens > 0.80
    assert rd_def_min > 0.70
    assert rd_plain.condition_number > 1e6
    assert rd_def_ens > rd_plain.ensemble_retention + 0.10
    assert rd_plain.min_block_retention < 0.0
    assert rd_def_min > rd_plain.min_block_retention + 0.50


def test_v43_small_n_exact_v42_parity():
    """For N <= 3, production v43 delegates bit-for-bit to v4.2, per_row FP8, and pure FP32 repair."""
    for n_sliders in (2, 3):
        sources, clouds = _make_routed_sources(
            n_sliders, seed=410 + n_sliders, d_in=24, d_out=24, rank=8, hidden=24, particles=24
        )
        gen = torch.Generator().manual_seed(420 + n_sliders)
        x_train = torch.randn((160, 24), generator=gen)
        x_held = torch.randn((80, 24), generator=gen)
        weights = [1.0 - 0.15 * j for j in range(n_sliders)]
        bgt = Budget(particles=16, hidden=12, down=6, up=n_sliders * 4)
        v42_cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4)

        res_42 = fit_branch_v42_from_x(
            sources, x_train, x_held, clouds=clouds, weights=weights, budget=bgt, config=v42_cfg
        )
        res_43 = fit_branch_v43_from_x(
            sources, x_train, x_held, clouds=clouds, weights=weights, budget=bgt, config=v42_cfg
        )
        assert res_43.ensemble_retention == pytest.approx(res_42.ensemble_retention, abs=0.0)
        assert res_43.worst_score == pytest.approx(res_42.worst_score, abs=0.0)
        for k, v in res_42.branch.state_dict().items():
            torch.testing.assert_close(res_43.branch.state_dict()[k], v, atol=0.0, rtol=0.0)

        q_br, q_meta = roundtrip_branch_v43(
            res_43.branch, sources, x_train, clouds=clouds, weights=weights, codebook=res_43.codebook, config=v42_cfg
        )
        pr_br, _ = roundtrip_branch_scaled_fp8(res_43.branch, mode="per_row")
        assert q_meta["selected_fp8_mode"] == "per_row"
        for k, v in pr_br.state_dict().items():
            torch.testing.assert_close(q_br.state_dict()[k], v, atol=0.0, rtol=0.0)

        fp8_cache: dict = {}
        score = fp8_guarded_repair_score_v43(
            res_43,
            sources,
            x_train,
            clouds=clouds,
            weights=weights,
            codebook=res_43.codebook,
            config=v42_cfg,
            fp8_floor=0.9999,
            fp32_floor=0.50,
            fp8_cache=fp8_cache,
            cache_key=0,
        )
        assert score == pytest.approx(res_43.worst_score, abs=0.0)
        assert fp8_cache == {}


def test_v43_large_n_parity_with_iter215_and_leak_free_and_oof_guard():
    """For N >= 4, production v43 matches iter215 exactly, is strictly leak-free, and runs the OOF G_U FP8 guard."""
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
        seed=515,
    )
    sources = [r.load_branch(0, device="cpu") for r in records]
    clouds = [r.particles.clone() for r in records]
    weights = [s.source_gain for s in sources]
    x_train = store.get("train", 0, device="cpu", dtype=torch.float32)
    x_held = store.get("held", 0, device="cpu", dtype=torch.float32)
    bgt = Budget(particles=16, hidden=12, down=6, up=16)
    v42_cfg = V42Config(anchor_weight=1.0, ridge=1e-3, tsvd_rtol=1e-4)

    res_prod = fit_branch_v43_from_x(
        sources, x_train, x_held, clouds=clouds, weights=weights, budget=bgt, config=v42_cfg
    )
    res_215 = fit_branch_iter215(
        sources, x_train, x_held, clouds=clouds, weights=weights, budget=bgt, config=v42_cfg
    )
    assert res_prod.worst_score == pytest.approx(res_215.worst_score, abs=1e-12)
    assert res_prod.alpha == pytest.approx(res_215.alpha, abs=0.0)
    for k, v in res_215.branch.state_dict().items():
        torch.testing.assert_close(res_prod.branch.state_dict()[k], v, atol=1e-6, rtol=1e-6)

    # Strictly leak-free wrt poisoned x_held
    res_poison = fit_branch_v43_from_x(
        sources, x_train, x_held * 1e6 + 999.0, clouds=clouds, weights=weights, budget=bgt, config=v42_cfg
    )
    for k, v in res_prod.branch.state_dict().items():
        torch.testing.assert_close(res_poison.branch.state_dict()[k], v, atol=0.0, rtol=0.0)

    # Parity on roundtrip_branch_v43 vs roundtrip_branch_iter215
    q_prod, m_prod = roundtrip_branch_v43(
        res_prod.branch, sources, x_train, clouds=clouds, weights=weights, codebook=res_prod.codebook, config=v42_cfg
    )
    q_215, m_215 = roundtrip_branch_iter215(
        res_215.branch, sources, x_train, clouds=clouds, weights=weights, codebook=res_215.codebook, config=v42_cfg
    )
    assert m_prod["selected_fp8_mode"] == m_215["selected_fp8_mode"]
    assert m_prod["fp8_total_bytes"] == m_215["fp8_total_bytes"]
    for k, v in q_215.state_dict().items():
        torch.testing.assert_close(q_prod.state_dict()[k], v, atol=1e-6, rtol=1e-6)

    # Parity on fp8_guarded_repair_score_v43 vs iter215 + cache semantics
    cache_pass: dict = {}
    s_prod = fp8_guarded_repair_score_v43(
        res_prod,
        sources,
        x_train,
        clouds=clouds,
        weights=weights,
        codebook=res_prod.codebook,
        config=v42_cfg,
        fp8_floor=0.50,
        fp32_floor=0.50,
        fp8_cache=cache_pass,
        cache_key="b0",
    )
    s_215 = fp8_guarded_repair_score_iter215(
        res_215,
        sources,
        x_train,
        clouds=clouds,
        weights=weights,
        codebook=res_215.codebook,
        config=v42_cfg,
        fp8_floor=0.50,
        fp32_floor=0.50,
    )
    assert s_prod == pytest.approx(s_215, abs=1e-12)
    assert "b0" in cache_pass

    # Failing OOF FP8 floor triggers penalty strictly below fp32_floor and does NOT pollute cache
    ladder = BudgetLadder.default(4, rank=8, hidden=24, particles=32, up_max=32)
    res_init = fit_branch_v43_from_x(
        sources, x_train, x_held, clouds=clouds, weights=weights, budget=ladder.rungs[0].budget, config=v42_cfg, rung_name="compact"
    )
    cache_fail: dict = {}
    penalized = fp8_guarded_repair_score_v43(
        res_init,
        sources,
        x_train,
        clouds=clouds,
        weights=weights,
        codebook=res_init.codebook,
        config=v42_cfg,
        fp8_floor=0.999999,
        fp32_floor=min(0.50, res_init.worst_score - 0.01),
        fp8_cache=cache_fail,
        cache_key="fragile",
    )
    assert penalized < min(0.50, res_init.worst_score - 0.01)
    assert "fragile" not in cache_fail

    # Killed guards inside v43
    with pytest.raises(KilledFamilyError):
        roundtrip_branch_v43(
            res_prod.branch, sources, x_train, clouds=clouds, weights=weights, scaled=False
        )
    with pytest.raises(KilledFamilyError):
        V43Config(v42=V42Config(allow_killed_controls=True)).validate()


def test_v43_candidate_and_aliases():
    """Verify PROCEDURE_VERSION='v4.3', DefaultCandidate/V43Candidate, V42Candidate compat, and v4.3 alias."""
    assert PROCEDURE_VERSION == "v4.3"
    assert V42_PROCEDURE_VERSION == "v4.2"
    assert DefaultCandidate is V43Candidate
    assert V42Candidate.procedure_version == "v4.2"
    assert V43Candidate.procedure_version == "v4.3"

    sources, clouds = _make_routed_sources(4, seed=601, d_in=24, d_out=24, rank=8, hidden=16, particles=16)
    gen = torch.Generator().manual_seed(602)
    x_train = torch.randn((96, 24), generator=gen)
    x_held = torch.randn((48, 24), generator=gen)
    cand = DefaultCandidate(
        CandidateConfig(
            enable_repair=True,
            floor_target=0.95,
            enable_fp8=True,
            fp8_mode="v43_gated",
            fp8_repair_floor=0.90,
        )
    )
    res = cand.merge_branch_from_x(
        sources, clouds, [1.0, 0.9, 0.8, 0.5], x_train, x_held=x_held
    )
    assert isinstance(res.branch, CompactBranch)
    assert res.worst_score > 0.80

    # Aliases v43 / v4.3 point to iter215 while iter214 remains intact
    for alias in ("v43", "v4.3", "iter215"):
        cfg = iter210_v42_assembled.BatteryConfig(candidate=alias)
        _, _, _, meta = iter210_v42_assembled._resolve_candidate_hooks(cfg)
        assert meta["candidate_key"] == "iter215"
        assert meta["procedure"] == "v4.3"
    _, _, _, meta214 = iter210_v42_assembled._resolve_candidate_hooks(
        iter210_v42_assembled.BatteryConfig(candidate="iter214")
    )
    assert meta214["candidate_key"] == "iter214"


def test_export_leaderboard_dynamic_champion_procedure_and_strict_gates(tmp_path: Path):
    """export_leaderboard dynamically updates Champion procedure heading ONLY for KEEP/PASS clearing Gate 1 + Gate 2."""
    def _make_anima_doc(
        *,
        iteration: str,
        candidate_id: str,
        procedure: str,
        verdict: str,
        n2_sfp8: float,
        n2_audit: float,
        n3_sfp8: float,
        n10_rep: float,
        n10_cnt: int,
        n10_size: float,
        n10_sfp8: float,
        n10_audit: float,
        triple: float,
    ) -> dict:
        return {
            "iteration": iteration,
            "suite": "anima_real",
            "procedure": procedure,
            "candidate_id": candidate_id,
            "verdict": verdict,
            "v42_core": {
                "n2": {
                    "v42": {"ensemble_retention": 0.9974, "dusk_canary": 0.9965, "min_branch_retention": 0.9800},
                    "scaled_fp8": {"overall": {"min_combined_branch_retention": n2_sfp8}},
                    "audit_draws": {"overall": {"min_combined_branch_retention": n2_audit}},
                },
                "n3": {
                    "v42": {"ensemble_retention": 0.9980, "dusk_canary": 0.9960, "min_branch_retention": 0.9801},
                    "scaled_fp8": {"overall": {"min_combined_branch_retention": n3_sfp8}},
                },
            },
            "strength_rescaling": {"min_retention": 0.9750, "mean_retention": 0.9940},
            "n10_battery": {
                "worst_first_repair": {
                    "initial_min_score": 0.5319 if iteration != "iter210" else 0.1082,
                    "min_branch_retention": n10_rep,
                    "ensemble_retention": 0.9999,
                    "repaired_count": n10_cnt,
                    "size_vs_summed_singles": n10_size,
                },
                "scaled_fp8": {
                    "min_branch_retention": n10_sfp8,
                    "storage": {"compression_vs_fp32": 0.275, "total_fp8_bytes": 52_600_000},
                },
                "audit_draws": {
                    "min_branch_retention": n10_audit,
                    "repaired_scaled_fp8": {"overall": {"min_combined_branch_retention": n10_sfp8}},
                },
                "triple_crossings": {"min_retention": triple},
                "incremental_merge_in": {"min_retention": 0.9450},
                "shift_scale": {"min_branch_retention": 0.9800},
            },
        }

    base_path = tmp_path / "iter210_v42_anima_real.json"
    base_path.write_text(
        json.dumps(
            _make_anima_doc(
                iteration="iter210",
                candidate_id="v4.2",
                procedure="v4.2",
                verdict="BASELINE",
                n2_sfp8=0.9721,
                n2_audit=0.9754,
                n3_sfp8=0.9701,
                n10_rep=0.9800,
                n10_cnt=129,
                n10_size=0.6107,
                n10_sfp8=0.9218,
                n10_audit=0.9730,
                triple=0.9750,
            )
        ),
        encoding="utf-8",
    )

    # Case 1: iter214-like REFINE candidate failing Gate 1 stays REFINE and MUST NOT promote
    iter214_path = tmp_path / "iter214_v43_guarded_anima_real.json"
    iter214_path.write_text(
        json.dumps(
            _make_anima_doc(
                iteration="iter214",
                candidate_id="iter214",
                procedure="v4.3-guarded",
                verdict="REFINE",
                n2_sfp8=0.9183,  # regresses > 0.005 vs 0.9721
                n2_audit=0.9681,
                n3_sfp8=0.9519,
                n10_rep=0.9801,
                n10_cnt=76,
                n10_size=0.5392,
                n10_sfp8=0.9143,
                n10_audit=0.9727,
                triple=0.9683,
            )
        ),
        encoding="utf-8",
    )
    parsed_214 = [export_leaderboard.parse_result_file(p, tmp_path) for p in (base_path, iter214_path)]
    champ_214 = export_leaderboard.select_anima_champion(parsed_214)
    assert champ_214["promoted"] is False
    assert champ_214["procedure_label"] == "Procedure v4.2"
    assert champ_214["effective_verdicts"][iter214_path.resolve()] == "REFINE"
    md_214 = export_leaderboard.render_leaderboard_md(parsed_214, tmp_path, "2026-12-20T00:00:00Z")
    assert "## 1. Champion Procedure v4.2 & Current Standing" in md_214

    # Case 2: KILL/FAIL candidate MUST NEVER promote even if numbers pass gates
    cand_path = tmp_path / "iter215_v43_champion_anima_real.json"
    cand_path.write_text(
        json.dumps(
            _make_anima_doc(
                iteration="iter215",
                candidate_id="iter215",
                procedure="v4.3",
                verdict="KILL",
                n2_sfp8=0.9721,
                n2_audit=0.9754,
                n3_sfp8=0.9701,
                n10_rep=0.9801,
                n10_cnt=79,
                n10_size=0.5441,
                n10_sfp8=0.9563,
                n10_audit=0.9727,
                triple=0.9727,
            )
        ),
        encoding="utf-8",
    )
    parsed_kill = [export_leaderboard.parse_result_file(p, tmp_path) for p in (base_path, cand_path)]
    champ_kill = export_leaderboard.select_anima_champion(parsed_kill)
    assert champ_kill["promoted"] is False
    assert champ_kill["effective_verdicts"][cand_path.resolve()] == "KILL"

    # Case 3: KEEP candidate with a Gate 1 N=2 sFP8 regression MUST NOT promote
    cand_path.write_text(
        json.dumps(
            _make_anima_doc(
                iteration="iter215",
                candidate_id="iter215",
                procedure="v4.3",
                verdict="KEEP",
                n2_sfp8=0.9500,  # regresses > 0.005 vs 0.9721
                n2_audit=0.9754,
                n3_sfp8=0.9701,
                n10_rep=0.9801,
                n10_cnt=79,
                n10_size=0.5441,
                n10_sfp8=0.9563,
                n10_audit=0.9727,
                triple=0.9727,
            )
        ),
        encoding="utf-8",
    )
    parsed_reg = [export_leaderboard.parse_result_file(p, tmp_path) for p in (base_path, cand_path)]
    champ_reg = export_leaderboard.select_anima_champion(parsed_reg)
    assert champ_reg["promoted"] is False

    # Case 4: Verbatim iter215 (raw verdict="REFINE" from omitted --verdict) clearing 10/10 Gate 1
    # AND >= 1 Gate 2 objectively derives effective verdict="KEEP" and promotes to Procedure v4.3,
    # while iter214 remains REFINE!
    cand_path.write_text(
        json.dumps(
            _make_anima_doc(
                iteration="iter215",
                candidate_id="iter215",
                procedure="v4.3",
                verdict="REFINE",
                n2_sfp8=0.9721,
                n2_audit=0.9754,
                n3_sfp8=0.9701,
                n10_rep=0.9801,
                n10_cnt=79,
                n10_size=0.5441,
                n10_sfp8=0.9563,
                n10_audit=0.9727,
                triple=0.9727,
            )
        ),
        encoding="utf-8",
    )
    parsed_ok = [
        export_leaderboard.parse_result_file(p, tmp_path)
        for p in (base_path, iter214_path, cand_path)
    ]
    champ_ok = export_leaderboard.select_anima_champion(parsed_ok)
    assert champ_ok["promoted"] is True
    assert champ_ok["champion"].iter_id == "iter215"
    assert champ_ok["procedure_label"] == "Procedure v4.3"
    assert champ_ok["effective_verdicts"][cand_path.resolve()] == "KEEP"
    assert champ_ok["effective_verdicts"][iter214_path.resolve()] == "REFINE"
    md_ok = export_leaderboard.render_leaderboard_md(parsed_ok, tmp_path, "2026-12-20T00:00:00Z")
    assert "(Procedure v4.3)" in md_ok
    assert "## 1. Champion Procedure v4.3 & Current Standing" in md_ok
    assert "| `iter215` | `anima_real` | `iter215` |" in md_ok
    assert "**KEEP** (CHAMPION)" in md_ok
    assert "| `iter214` | `anima_real` | `iter214` |" in md_ok
    # Verify LEDGER.md rendering also reflects KEEP (CHAMPION) for iter215 and REFINE for iter214
    ledger_tmp = tmp_path / "LEDGER.md"
    ledger_tmp.write_text(
        f"{export_leaderboard.LEDGER_START_MARKER}\n{export_leaderboard.LEDGER_END_MARKER}\n",
        encoding="utf-8",
    )
    ledger_md = export_leaderboard.update_ledger_md(ledger_tmp, parsed_ok)
    assert "**KEEP** (CHAMPION)" in ledger_md
    assert "| `iter214` |" in ledger_md and "**REFINE**" in ledger_md
