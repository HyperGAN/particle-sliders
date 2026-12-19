"""CPU-only fast smoke tests (<10s) for the real 224-branch Anima battery harness."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import pytest
import torch
from safetensors.torch import save_file

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from merging import c15, iter210_v42_assembled  # noqa: E402


def test_c15_anima_registry_and_224_branch_geometry():
    assert len(c15.ANIMA_BRANCH_NAMES) == 224
    assert len(set(c15.ANIMA_BRANCH_NAMES)) == 224
    assert c15.ANIMA_BRANCH_NAMES[0] == "transformer_blocks.0.attn1.to_q"
    assert c15.ANIMA_BRANCH_NAMES[192] == "transformer_blocks.24.attn1.to_q"
    assert c15.ANIMA_BRANCH_NAMES[223] == "transformer_blocks.27.attn2.to_out.0"

    # 168 branches take 2048-dim inputs; 56 cross-attn k/v branches take 1024-dim inputs
    d_ins = [c15.branch_input_dim(i) for i in range(224)]
    assert d_ins.count(2048) == 168
    assert d_ins.count(1024) == 56

    # 7 ranges of 32 branches, ending in hardest range 192-223
    ranges = c15.parse_branch_ranges("all")
    labels = [c15.range_label(lo, hi) for lo, hi in ranges]
    assert labels == ["0-31", "32-63", "64-95", "96-127", "128-159", "160-191", "192-223"]
    assert c15.parse_branch_ranges("0-31,192-223") == [(0, 32), (192, 224)]

    # 32 registered public HF Anima routed-v1 sliders (6 primary + 26 final-boss research)
    assert len(c15.PRIMARY_SLIDERS) == 6
    assert len(c15.RESEARCH_SLIDERS) == 26
    assert len(c15.ALL_SLIDERS) == 32
    assert c15.DEFAULT_N2_SLIDERS == ("moonlit", "dusk")
    assert c15.DEFAULT_N3_SLIDERS == ("moonlit", "dusk", "candlelit")
    assert len(c15.DEFAULT_N10_SLIDERS) == 10
    assert len(set(c15.DEFAULT_N10_SLIDERS)) == 10
    assert c15.CANARY_SLIDER == "dusk"
    assert c15.PRIMARY_SLIDERS["moonlit"].filename_for_variant("unit_alpha") == "weights/moonlit-unit-alpha.safetensors"
    assert c15.PRIMARY_SLIDERS["bad-intent"].filename_for_variant("unit_alpha") == "weights/bad-intent-balanced-alpha.safetensors"
    assert c15.PRIMARY_SLIDERS["dusk"].filename_for_variant("raw") == "weights/dusk.safetensors"


def test_c15_safetensors_224_branch_roundtrip_and_unfold_parity(tmp_path: Path):
    """Verify real safetensors 224-branch alpha-v2 loading and exact CompactBranch unfolding."""
    torch.manual_seed(7)
    rank, bw, rw, n_p, p_dim, d_in, d_out = 4, 6, 4, 8, 4, 8, 8
    alpha_val = 12.0

    tensors: dict[str, torch.Tensor] = {"particles": torch.randn(n_p, p_dim)}
    for i in range(c15.ANIMA_NUM_BRANCHES):
        b = c15.AnimaRoutedBranch(
            d_in, d_out, rank=rank, particle_dim=p_dim, branch_width=bw, router_width=rw, alpha=alpha_val
        )
        for k, v in b.state_dict().items():
            tensors[f"branches.{i}.{k}"] = v.detach().cpu().contiguous()
        tensors[f"branches.{i}.alpha"] = torch.tensor(alpha_val, dtype=torch.float64)

    meta = {
        "format": c15.ROUTED_ALPHA_V2_FORMAT,
        "network_alpha": alpha_val,
        "architecture": {
            "rank": rank,
            "branch_width": bw,
            "router_width": rw,
            "particles": n_p,
            "particle_dim": p_dim,
            "targets": ["to_q", "to_k", "to_v", "to_out.0"],
        },
        "targets": list(c15.ANIMA_BRANCH_NAMES),
    }
    ckpt = tmp_path / "mini_224_dusk.safetensors"
    save_file(tensors, str(ckpt), metadata={"anima": json.dumps(meta)})

    rec = c15.load_slider_checkpoint("dusk", local_path=ckpt)
    assert rec.num_branches == 224
    assert rec.network_alpha == alpha_val
    assert rec.single_param_count > 0
    assert len(rec.sha256) == 64

    b0 = rec.load_branch(0)
    b_map = rec.load_branches([0, 192, 223])
    assert set(b_map.keys()) == {0, 192, 223}
    x = torch.randn(16, d_in)
    raw = b0(x, rec.particles)
    cal = b0.calibrated_forward(x, rec.particles, strength=1.5)
    torch.testing.assert_close(cal, raw * (alpha_val / rank) * 1.5, atol=1e-5, rtol=1e-5)

    # Fit a 2-branch v4.2 merge and verify unfold_compact_branch_to_sources is function-exact
    b192 = b_map[192]
    ladder = c15.make_budget_ladder(2, rank=rank, hidden=bw, particles=n_p)
    x_tr = torch.randn(64, d_in)
    x_he = torch.randn(32, d_in)
    fit_out = c15.fit_single_branch_v42(
        [b0, b192],
        [rec.particles, rec.particles],
        [1.0, 1.0],
        x_tr,
        x_he,
        ladder.rungs[0].budget,
        branch_idx=0,
        branch_name=c15.ANIMA_BRANCH_NAMES[0],
        rung_name=ladder.rungs[0].name,
    )
    unfolded, unf_clouds = c15.unfold_compact_branch_to_sources(
        fit_out.merged_branch, fit_out.codebook, branch_width=bw
    )
    assert len(unfolded) == 2
    merged_y, _ = c15._forward_compact_branch_with_strengths(fit_out.merged_branch, x_he, fit_out.codebook)
    unfolded_y = sum(u.calibrated_forward(x_he, c, strength=1.0) for u, c in zip(unfolded, unf_clouds, strict=True))
    torch.testing.assert_close(unfolded_y, merged_y, atol=1e-4, rtol=1e-4)


def test_iter210_full_battery_smoke_cpu_under_10s(tmp_path: Path):
    """End-to-end CPU smoke test covering EVERY battery stage and finite JSON output in <10s."""
    t0 = time.monotonic()
    out_json = tmp_path / "iter210_smoke.json"
    rc = iter210_v42_assembled.main(
        [
            "--mode",
            "smoke",
            "--synthetic-activations",
            "--mini-branches",
            "4",
            "--train-rows",
            "96",
            "--held-rows",
            "48",
            "--audit-rows",
            "48",
            "--device",
            "cpu",
            "--incremental-steps",
            "3",
            "--repair-caps",
            "0,0.5,1.0",
            "--out",
            str(out_json),
        ]
    )
    elapsed = time.monotonic() - t0
    assert rc == 0
    assert elapsed < 10.0, f"Smoke test took {elapsed:.2f}s (budget < 10s)"
    assert out_json.exists()

    raw_text = out_json.read_text(encoding="utf-8")
    # Strict JSON parse rejecting NaN/Infinity
    data = json.loads(raw_text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite {c}")))
    c15.assert_finite_json(data)

    assert data["schema"] == "iter210-v42-anima-real-v1"
    assert data["suite"] == "anima_real"
    assert data["procedure"] == "v4.2"
    assert data["method"] == "v4.2_anchored_ridge"
    assert data["synthetic"] is True
    assert data["provenance"]["num_branches_evaluated"] == 4
    assert len(data["sliders"]) == 10
    assert "dusk" in data["sliders"] and "moonlit" in data["sliders"]
    assert len(data["failure_cases"]) >= 1
    assert len(data["next_hypotheses"]) >= 1

    # 1. v42_core: N=2 (moonlit + dusk + controls), N=3, strength_rescaling
    core = data["v42_core"]
    n2 = core["n2_moonlit_dusk"]
    assert n2["sliders"] == ["moonlit", "dusk"]
    assert "dusk_canary" in n2["v42"]
    assert "naive_avg" in n2["controls"] and "mirage" in n2["controls"]
    assert "dusk_canary" in n2["repaired_v42"]["overall"]
    assert n2["repaired_v42"]["overall"]["min_combined_branch_retention"] >= 0.95
    assert n2["repaired_v42"]["overall"]["ensemble_retention"]["mean"] > (
        n2["negative_controls"]["naive_weight_average"]["overall"]["ensemble_retention"]["mean"] + 0.30
    )
    assert n2["negative_controls"]["naive_weight_average"]["killed_family"] is True
    assert n2["negative_controls"]["global_mirage_refit"]["killed_family"] is True
    assert n2["negative_controls"]["plain_unconditioned_ls"]["killed_family"] is True
    assert n2["unscaled_fp8_control"]["killed_family"] is True
    assert "audit_draws" in n2

    n3 = core["n3_moonlit_dusk_candlelit"]
    assert n3["sliders"] == ["moonlit", "dusk", "candlelit"]
    assert "dusk_canary" in n3["v42"]
    assert n3["repaired_v42"]["overall"]["min_combined_branch_retention"] >= 0.95

    rs = core["strength_rescaling"]
    assert rs["min_retention"] >= 0.85 and rs["mean_retention"] >= 0.90
    assert set(rs["n2"].keys()) == {"0.5_1.5", "1.5_0.5"}
    assert set(rs["n3"].keys()) == {"0.5_1.5_1.0", "1.5_0.5_1.5"}
    for grp in (rs["n2"], rs["n3"]):
        for entry in grp.values():
            assert entry["held"]["overall"]["ensemble_retention"]["mean"] >= 0.90
            assert entry["audit"]["overall"]["ensemble_retention"]["mean"] >= 0.85

    # 2. n10_battery: base vs worst-first repair, scaled FP8 vs unscaled, triple crossings,
    #    incremental merge-in, audit draws, repair-cap sweep, shift/scale stress
    n10 = data["n10_battery"]
    assert len(n10["sliders"]) == 10
    assert "min_branch_retention" in n10["overall"]
    assert "min_branch_retention" in n10["worst_first_repair"]
    assert len(n10["ranges"]) >= 1
    assert "min_branch_retention" in n10["scaled_fp8"] and "roundtrip_delta" in n10["scaled_fp8"]
    assert "min_branch_retention" in n10["unscaled_fp8"]
    assert "min_retention" in n10["triple_crossings"]
    assert "min_retention" in n10["incremental_merge_in"]
    assert "min_branch_retention" in n10["audit_draws"]
    assert "min_branch_retention" in n10["shift_scale"]
    base_min = n10["base_v42"]["overall"]["min_combined_branch_retention"]
    rep_min = n10["repaired_v42"]["overall"]["min_combined_branch_retention"]
    assert rep_min >= base_min - 1e-9
    assert rep_min >= 0.95
    assert "dusk_canary" in n10["repaired_v42"]["overall"]
    assert isinstance(n10["repaired_v42"]["repair_report"]["repaired_branches"], int)
    assert isinstance(n10["repaired_v42"]["repair_report"]["repaired_branch_indices"], list)
    assert len(n10["ranges"]) >= 1
    assert len(n10["per_branch"]) == 4
    assert out_json.stat().st_size < 160 * 1024, f"Compact smoke JSON too large: {out_json.stat().st_size} bytes"

    # Scaled FP8 storage check
    fp8_s = n10["scaled_fp8"]["storage"]
    assert fp8_s["scaled"] is True
    assert 0.1 < fp8_s["compression_vs_fp32"] < 0.6
    assert n10["scaled_fp8"]["overall"]["min_combined_branch_retention"] >= 0.90
    assert n10["unscaled_fp8_control"]["killed_family"] is True

    # Triple crossings (in-adapter + standalone opposing-sign)
    tc = n10["triple_crossings"]
    assert len(tc["in_adapter_subsets"]) == 3
    assert len(tc["standalone_opposing_sign"]) == 2
    for sub in tc["in_adapter_subsets"].values():
        assert sub["held_ensemble_mean"] >= 0.90

    # Incremental merge-in
    inc = n10["incremental_merge_in"]
    assert inc["final_k"] == 3
    assert len(inc["steps"]) == 2
    assert inc["steps"][-1]["incremental_held"]["ensemble_retention"]["mean"] >= 0.90

    # Audit draws
    aud = n10["audit_draws"]
    assert aud["repaired_v42"]["overall"]["ensemble_retention"]["mean"] >= 0.85
    assert aud["repaired_scaled_fp8"]["overall"]["ensemble_retention"]["mean"] >= 0.85

    # Repair-cap sweep
    sweep = n10["repair_cap_sweep"]
    assert [s["cap_fraction"] for s in sweep] == [0.0, 0.5, 1.0]
    assert sweep[-1]["min_combined_branch_retention"] >= sweep[0]["min_combined_branch_retention"] - 1e-9

    # Shift/scale stress
    ss = n10["shift_scale_stress"]
    assert len(ss["activation_perturbations"]) == 4
    assert len(ss["alpha_perturbations"]) == 2
    for pval in ss["activation_perturbations"].values():
        assert math.isfinite(pval["overall"]["ensemble_retention"]["mean"])

    # 3. Failure diagnostics ranking
    diag = data["failure_diagnostics"]
    assert len(diag["hardest_branches_top15"]) == 4
    assert len(diag["worst_slider_interactions"]["sliders_ranked_worst_first"]) == 10
    assert len(diag["worst_stress_deltas"]) >= 6
    assert len(diag["next_climb_targets"]) >= 1


def test_v42_contract_integration_exact_signatures(monkeypatch):
    """Verify c15 calls the exact #11 API signatures on particle_slider_merging.{v42,repair,fp8}.

    Runs against the real modules once merged; in an isolated pre-merge worktree injects
    strict signature-checking stubs matching board contract #11.
    """
    import types
    from dataclasses import dataclass
    import particle_slider_merging as psm_pkg

    records, store = c15.make_synthetic_anima_bundle(
        ["moonlit", "dusk"], num_branches=2, train_rows=48, held_rows=24, audit_rows=24, seed=42
    )
    sources = [r.load_branch(0) for r in records]
    clouds = [r.particles for r in records]
    x_tr = store.get("train", 0)
    x_he = store.get("held", 0)

    if not c15._has_v42_package():
        calls: list[str] = []

        @dataclass
        class _V42Config:
            anchor_weight: float = 1.0
            ensemble_weight: float = 1.0
            ridge: float = 1e-3
            tsvd_rtol: float = 1e-4
            prior_shrinkage: bool = True
            energy_eps: float = 1e-12
            probe_cap: int = 1024
            alpha_check: bool = True
            alpha_mode: str = "scalar"
            alpha_grid: tuple[float, ...] = (0.9, 1.0, 1.1)
            alpha_min_gain: float = 1e-4
            normalize_attention_mass: bool = True
            wd_mode: str = "per_source"
            refit_mode: str = "anchored_ridge"
            allow_killed_controls: bool = False

        @dataclass
        class _BranchFitResult:
            branch: object
            codebook: torch.Tensor
            budget: object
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
            rung_name: str
            exact_union: bool

        def _fit_branch_v42_from_x(
            srcs,
            x_train,
            x_held=None,
            *,
            clouds,
            weights=None,
            codebook=None,
            budget,
            config=None,
            rung_name="v42",
            exact_union=False,
        ):
            calls.append(f"v42:{rung_name}:{config.refit_mode if config else 'default'}")
            cfg = config or _V42Config()
            br, cb, alpha, ens, brets = c15._shim_fit_branch_v42(
                srcs,
                clouds,
                weights,
                x_train,
                x_held if x_held is not None else x_train,
                budget,
                codebook=codebook,
                exact_union=exact_union,
                anchor_weight=cfg.anchor_weight,
                ridge=cfg.ridge,
                tsvd_rtol=cfg.tsvd_rtol,
                allow_plain_ls_control=(cfg.refit_mode == "plain_ls"),
            )
            p_cnt = c15._compact_branch_param_count(br)
            s_cnt = srcs[0].param_count()
            sum_cnt = sum(s.param_count() for s in srcs)
            return _BranchFitResult(
                branch=br,
                codebook=cb,
                budget=budget,
                alpha=alpha,
                ensemble_moments=torch.zeros(3),
                block_moments=[torch.zeros(3) for _ in srcs],
                ensemble_retention=ens,
                block_retentions=brets,
                min_block_retention=min(brets),
                mean_block_retention=sum(brets) / len(brets),
                worst_score=min(ens, min(brets)),
                param_count=p_cnt,
                single_param_count=s_cnt,
                summed_singles_param_count=sum_cnt,
                size_vs_single=p_cnt / s_cnt,
                size_vs_summed=p_cnt / sum_cnt,
                condition_number=1.0,
                truncated_eigs=0,
                rung_name=rung_name,
                exact_union=exact_union,
            )

        v42_mod = types.ModuleType("particle_slider_merging.v42")
        v42_mod.V42Config = _V42Config
        v42_mod.BranchFitResult = _BranchFitResult
        v42_mod.fit_branch_v42_from_x = _fit_branch_v42_from_x

        @dataclass(frozen=True)
        class _BudgetRung:
            name: str
            budget: object
            exact_union: bool = False

        @dataclass(frozen=True)
        class _BudgetLadder:
            rungs: tuple[_BudgetRung, ...]

            @classmethod
            def default(cls, count, *, rank=8, hidden=48, particles=128, up_max=None):
                calls.append(f"ladder:{count}")
                return cls(
                    rungs=(
                        _BudgetRung("compact", c15.Budget(min(16, particles), min(12, hidden), min(6, rank), rank * count)),
                        _BudgetRung("exact_union", None, exact_union=True),
                    )
                )

        @dataclass
        class _RepairReport:
            results: list[object]
            repaired_branches: list[int] = None  # type: ignore[assignment]
            repair_steps: int = 1

            def __post_init__(self):
                if self.repaired_branches is None:
                    self.repaired_branches = [0]

            def to_dict(self):
                return {
                    "repaired_branches": list(self.repaired_branches),
                    "repair_steps": self.repair_steps,
                    "rung_counts": {"exact_union": len(self.results)},
                }

        def _worst_first_repair(
            branch_results,
            refit_fn,
            *,
            ladder,
            floor_target=0.98,
            repair_cap=None,
            max_repair_steps=None,
            max_size_vs_summed=None,
            max_size_vs_single=None,
            initial_rung_index=0,
            metric_fn=None,
        ):
            calls.append("repair")
            upgraded = [refit_fn(0, ladder.rungs[-1]), *branch_results[1:]]
            return _RepairReport(results=upgraded)

        repair_mod = types.ModuleType("particle_slider_merging.repair")
        repair_mod.BudgetRung = _BudgetRung
        repair_mod.BudgetLadder = _BudgetLadder
        repair_mod.worst_first_repair = _worst_first_repair

        @dataclass
        class _FP8Stats:
            compressed_bytes: int

        @dataclass
        class _ScaledFP8Payload:
            tensors: dict[str, torch.Tensor]
            scales: dict[str, torch.Tensor]
            original_dtypes: dict[str, torch.dtype]
            mode: str
            stats: _FP8Stats

        def _quantize_scaled_fp8(state_dict, *, mode="per_row", min_elements=64, keep_1d_fp32=False, allow_unscaled_control=False):
            calls.append(f"fp8_q:{mode}:unscaled={allow_unscaled_control}")
            comp = sum(v.numel() for v in state_dict.values())
            return _ScaledFP8Payload(
                tensors={k: v.detach().clone() for k, v in state_dict.items()},
                scales={},
                original_dtypes={k: v.dtype for k, v in state_dict.items()},
                mode=mode,
                stats=_FP8Stats(compressed_bytes=comp),
            )

        def _dequantize_scaled_fp8(payload, *, allow_unscaled_control=False, target_dtype=torch.float32):
            calls.append(f"fp8_d:unscaled={allow_unscaled_control}")
            return {k: v.to(dtype=target_dtype) for k, v in payload.tensors.items()}

        def _roundtrip_branch_scaled_fp8(branch, *, mode="per_row", min_elements=64, allow_unscaled_control=False):
            calls.append(f"fp8_rt:{mode}:unscaled={allow_unscaled_control}")
            payload = _quantize_scaled_fp8(branch.state_dict(), mode=mode, allow_unscaled_control=allow_unscaled_control)
            return c15._clone_module(branch), payload

        fp8_mod = types.ModuleType("particle_slider_merging.fp8")
        fp8_mod.quantize_scaled_fp8 = _quantize_scaled_fp8
        fp8_mod.dequantize_scaled_fp8 = _dequantize_scaled_fp8
        fp8_mod.roundtrip_branch_scaled_fp8 = _roundtrip_branch_scaled_fp8

        monkeypatch.setitem(sys.modules, "particle_slider_merging.v42", v42_mod)
        monkeypatch.setitem(sys.modules, "particle_slider_merging.repair", repair_mod)
        monkeypatch.setitem(sys.modules, "particle_slider_merging.fp8", fp8_mod)
        monkeypatch.setattr(psm_pkg, "v42", v42_mod, raising=False)
        monkeypatch.setattr(psm_pkg, "repair", repair_mod, raising=False)
        monkeypatch.setattr(psm_pkg, "fp8", fp8_mod, raising=False)

    ladder = c15.make_budget_ladder(2, rank=records[0].rank, hidden=records[0].branch_width, particles=records[0].num_particles)
    out = c15.fit_single_branch_v42(
        sources,
        clouds,
        [1.0, 1.0],
        x_tr,
        x_he,
        ladder.rungs[0].budget,
        branch_idx=0,
        branch_name=c15.ANIMA_BRANCH_NAMES[0],
        rung_name=ladder.rungs[0].name,
        require_v42_package=True,
    )
    assert out.used_v42_package is True
    assert out.raw_result is not None

    repaired, rep_dict = c15.run_worst_first_repair(
        [out],
        lambda pos, rung: c15.fit_single_branch_v42(
            sources,
            clouds,
            [1.0, 1.0],
            x_tr,
            x_he,
            rung.budget,
            branch_idx=0,
            branch_name=c15.ANIMA_BRANCH_NAMES[0],
            rung_name=rung.name,
            exact_union=bool(rung.exact_union),
            require_v42_package=True,
        ),
        ladder=ladder,
        floor_target=0.999999,
    )
    assert len(repaired) == 1
    assert isinstance(rep_dict["repaired_branches"], int)
    assert isinstance(rep_dict["repaired_branch_indices"], list)
    assert rep_dict["repaired_branches"] == len(rep_dict["repaired_branch_indices"])
    assert rep_dict["repair_steps"] >= 0

    rebuilt, cb_out, fp8_meta = c15.quantize_dequantize_branch_fp8(
        repaired[0].merged_branch, repaired[0].codebook, scaled=True, mode="per_row"
    )
    assert fp8_meta["used_v42_package"] is True
    assert fp8_meta["scaled"] is True
    assert fp8_meta["mode"] == "per_row"
    assert cb_out.shape == repaired[0].codebook.shape

    _, cb_unscaled, fp8_unscaled_meta = c15.quantize_dequantize_branch_fp8(
        repaired[0].merged_branch, repaired[0].codebook, scaled=False, mode="per_row"
    )
    assert fp8_unscaled_meta["used_v42_package"] is True
    assert fp8_unscaled_meta["scaled"] is False
    assert fp8_unscaled_meta["mode"] == "unscaled"
    assert cb_unscaled.shape == repaired[0].codebook.shape

    mirage = c15.eval_global_mirage_refit(sources, clouds, [1.0, 1.0], x_tr, x_he, ladder.rungs[0].budget)
    assert mirage["killed_family"] is True
    plain_ls = c15.eval_plain_ls_control(sources, clouds, [1.0, 1.0], x_tr, x_he, ladder.rungs[0].budget)
    assert plain_ls["killed_family"] is True


def test_cuda_memory_helpers_safe_when_uninitialized(monkeypatch):
    """Verify CUDA init/peak-stat helpers initialize allocator before reset and guard uninitialized state."""
    events: list[str] = []
    initialized = [False]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized[0])
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: events.append(f"set_device:{dev}"))

    orig_empty = torch.empty

    def fake_empty(*args, **kwargs):
        if "device" in kwargs and torch.device(kwargs["device"]).type == "cuda":
            initialized[0] = True
            events.append("alloc_init")
            return orig_empty(*args, device="cpu")
        return orig_empty(*args, **kwargs)

    def fake_reset(dev):
        assert initialized[0], "reset_peak_memory_stats called before allocator initialization!"
        events.append(f"reset:{dev}")

    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", fake_reset)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev: 1024 * 1024 * 42)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    dev = torch.device("cuda:0")
    # Before init, _peak_vram_mb and _clear_cuda must be safe no-ops
    assert iter210_v42_assembled._peak_vram_mb(dev) == 0.0
    iter210_v42_assembled._clear_cuda(dev)
    assert events == []

    # _init_cuda_peak_stats initializes allocator first, then calls reset_peak_memory_stats
    iter210_v42_assembled._init_cuda_peak_stats(dev)
    assert events == ["set_device:cuda:0", "alloc_init", "reset:cuda:0"]
    assert iter210_v42_assembled._peak_vram_mb(dev) == 42.0
    iter210_v42_assembled._clear_cuda(dev)
    assert events[-1] == "empty_cache"


