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


def test_pluggable_candidate_hooks_and_cli_smoke(tmp_path: Path, monkeypatch):
    """Verify custom fit_branch_fn, fp8_roundtrip_fn, --candidate, and --skip-killed-controls on CPU."""
    import types

    fit_calls: list[dict[str, object]] = []
    fp8_calls: list[dict[str, object]] = []

    def _custom_fit_branch(
        sources,
        x_train,
        x_held=None,
        *,
        clouds,
        weights=None,
        codebook=None,
        budget,
        config=None,
        rung_name="iter211",
        exact_union=False,
    ):
        fit_calls.append(
            {
                "n_sources": len(sources),
                "train_rows": int(x_train.shape[0]),
                "held_rows": int(x_held.shape[0]) if x_held is not None else 0,
                "rung_name": rung_name,
                "exact_union": bool(exact_union),
            }
        )
        # Delegate to c15's default v4.2 fitter so outputs are genuine valid CompactBranches
        if c15._has_v42_package():
            from particle_slider_merging import v42  # type: ignore[import-not-found]

            return v42.fit_branch_v42_from_x(
                sources,
                x_train,
                x_held,
                clouds=clouds,
                weights=weights,
                codebook=codebook,
                budget=budget,
                config=config,
                rung_name=rung_name,
                exact_union=exact_union,
            )
        br, cb, alpha, ens, brets = c15._shim_fit_branch_v42(
            sources,
            clouds,
            weights,
            x_train,
            x_held if x_held is not None else x_train,
            budget,
            codebook=codebook,
            exact_union=exact_union,
        )
        return types.SimpleNamespace(
            branch=br,
            codebook=cb,
            budget=budget,
            alpha=float(alpha),
            ensemble_retention=float(ens),
            block_retentions=[float(v) for v in brets],
            min_block_retention=float(min(brets)),
            worst_score=float(min(ens, min(brets))),
            param_count=c15._compact_branch_param_count(br),
            rung_name=rung_name,
            exact_union=bool(exact_union),
        )

    def _custom_fp8_roundtrip(
        branch,
        sources,
        x_train,
        *,
        clouds,
        weights,
        codebook=None,
        config=None,
        group_size=32,
    ):
        fp8_calls.append(
            {
                "n_sources": len(sources),
                "train_rows": int(x_train.shape[0]),
                "group_size": int(group_size),
                "has_codebook": codebook is not None,
            }
        )
        rebuilt, cb_out, base_meta = c15.quantize_dequantize_branch_fp8(
            branch, codebook, scaled=True, mode="per_row"
        )
        fp32_b = int(base_meta["fp32_bytes"])
        # Distinct synthetic group-scaled FP8 byte count to verify exact propagation
        fp8_b = max(1, int(round(fp32_b * 0.28125)))
        return rebuilt, {
            "codebook": cb_out,
            "mode": f"group_{group_size}_refit",
            "group_size": int(group_size),
            "fp32_bytes": fp32_b,
            "fp8_total_bytes": fp8_b,
            "compression_ratio": float(fp8_b) / float(fp32_b),
        }

    # 1. Programmatic hook check (with killed controls ENABLED so we prove unscaled_fp8 does NOT call custom hook)
    cfg = iter210_v42_assembled.BatteryConfig(
        mode="smoke",
        candidate="v42",
        iteration_id="iter213_prog",
        hypothesis="Programmatic custom fit + fp8 hook smoke test.",
        synthetic_activations=True,
        mini_branches=2,
        train_rows=64,
        held_rows=32,
        audit_rows=32,
        device="cpu",
        incremental_steps=3,
        repair_cap_fractions=(0.0, 1.0),
        fp8_group_size=16,
        skip_killed_controls=False,
        fit_branch_fn=_custom_fit_branch,
        fp8_roundtrip_fn=_custom_fp8_roundtrip,
    )
    res_prog = iter210_v42_assembled.run_battery(cfg)
    c15.assert_finite_json(res_prog)
    assert res_prog["iteration"] == "iter213_prog"
    assert res_prog["hypothesis"] == "Programmatic custom fit + fp8 hook smoke test."
    assert len(fit_calls) > 0
    assert any(c["n_sources"] == 10 for c in fit_calls)
    assert all(c["train_rows"] == 64 for c in fit_calls)
    # Scaled FP8 hook called once per branch for N=2 (2), N=3 (2), and N=10 (2, cached for audit!) = 6 calls total
    # (NOT called for N=2 unscaled_fp8 or N=10 unscaled_fp8!)
    assert len(fp8_calls) == 6, f"Expected 6 scaled-FP8 hook calls (2+2+2 cached), got {len(fp8_calls)}"
    assert all(c["train_rows"] == 64 and c["group_size"] == 16 and c["has_codebook"] for c in fp8_calls)
    n10_fp8 = res_prog["n10_battery"]["scaled_fp8"]
    assert n10_fp8["fp8_total_bytes"] == n10_fp8["storage"]["fp8_total_bytes"] > 0
    assert abs(n10_fp8["compression_ratio"] - 0.28125) < 0.01
    assert n10_fp8["storage"]["used_custom_fp8_hook"] is True
    assert n10_fp8["storage"]["group_size"] == 16
    assert res_prog["n10_battery"]["unscaled_fp8_control"]["storage"]["used_custom_fp8_hook"] is False

    # 2. Dynamic CLI --candidate iter213_combined + --skip-killed-controls check via stubbed climb modules
    fit_calls.clear()
    fp8_calls.clear()
    mod211 = types.ModuleType("merging.iter211_minimax_ridge_cv")
    mod211.fit_branch_iter211 = _custom_fit_branch
    mod212 = types.ModuleType("merging.iter212_fp8_refit_and_group_scale")
    mod212.roundtrip_branch_iter212 = _custom_fp8_roundtrip
    monkeypatch.setitem(sys.modules, "merging.iter211_minimax_ridge_cv", mod211)
    monkeypatch.setitem(sys.modules, "merging.iter212_fp8_refit_and_group_scale", mod212)

    out_cli = tmp_path / "iter213_combined_smoke.json"
    rc = iter210_v42_assembled.main(
        [
            "--mode",
            "smoke",
            "--candidate",
            "iter213_combined",
            "--iteration-id",
            "iter213",
            "--hypothesis",
            "Combined minimax ridge CV + group-scaled FP8 refit.",
            "--fp8-group-size",
            "32",
            "--skip-killed-controls",
            "--synthetic-activations",
            "--mini-branches",
            "2",
            "--train-rows",
            "64",
            "--held-rows",
            "32",
            "--audit-rows",
            "32",
            "--device",
            "cpu",
            "--incremental-steps",
            "3",
            "--repair-caps",
            "0,1.0",
            "--out",
            str(out_cli),
        ]
    )
    assert rc == 0
    assert out_cli.exists()
    data = json.loads(out_cli.read_text(encoding="utf-8"))
    c15.assert_finite_json(data)
    assert data["iteration"] == "iter213"
    assert data["candidate_id"] == "iter213_combined"
    assert data["method"] == "iter213_combined_minimax_cv_fp8_refit"
    assert data["hypothesis"] == "Combined minimax ridge CV + group-scaled FP8 refit."
    assert data["provenance"]["skip_killed_controls"] is True
    assert data["v42_core"]["n2_moonlit_dusk"]["negative_controls"] == {}
    assert data["v42_core"]["n2_moonlit_dusk"]["unscaled_fp8_control"]["skipped"] is True
    assert data["n10_battery"]["unscaled_fp8"]["skipped"] is True
    assert data["n10_battery"]["unscaled_fp8_control"]["skipped"] is True
    assert len(fit_calls) > 0
    assert len(fp8_calls) == 6
    assert data["n10_battery"]["scaled_fp8"]["storage"]["group_size"] == 32
    assert data["n10_battery"]["scaled_fp8"]["storage"]["used_custom_fp8_hook"] is True


def test_reuse_activations_dir_reuses_shards_without_diffusers(tmp_path: Path):
    """Verify --reuse-activations-dir resolves & reuses cached 21-shard activations without recapturing."""
    cache_root = tmp_path / "anima-merge"
    act_dir = cache_root / "activations_r16_h8_a8_512x512"
    act_dir.mkdir(parents=True)

    for split in ("train", "held", "audit"):
        for lo, hi in c15.ANIMA_BRANCH_RANGES:
            shard_path = c15.activation_shard_path(act_dir, split, lo, hi)
            torch.save({lo: torch.zeros(2, 4, dtype=torch.float16)}, shard_path)

    manifest_in = {
        "schema": "anima-activations-v1",
        "config_fingerprint": "cached_fp_abc123",
        "num_branches": 224,
        "range_size": 32,
        "splits": {"train": {"rows": 16}, "held": {"rows": 8}, "audit": {"rows": 8}},
    }
    c15.atomic_write_json(act_dir / "manifest.json", manifest_in)

    # Both cache root and direct activations subdir must resolve cleanly
    cfg_root = iter210_v42_assembled.BatteryConfig(reuse_activations_dir=cache_root)
    c_dir, a_dir, reuse_flag = iter210_v42_assembled._resolve_reuse_dirs(cfg_root)
    assert reuse_flag is True
    assert c_dir == cache_root.resolve()
    assert a_dir == act_dir.resolve()

    cfg_sub = iter210_v42_assembled.BatteryConfig(reuse_activations_dir=act_dir)
    c_dir2, a_dir2, reuse_flag2 = iter210_v42_assembled._resolve_reuse_dirs(cfg_sub)
    assert reuse_flag2 is True
    assert c_dir2 == cache_root.resolve()
    assert a_dir2 == act_dir.resolve()

    # Calling collect_anima_activations with reuse_existing=True must reuse even with a mismatched config fingerprint
    manifest_out = c15.collect_anima_activations(
        model_dir=tmp_path / "nonexistent_model",
        activation_dir=a_dir,
        config=c15.ActivationCaptureConfig(train_rows=2048, held_rows=1024, audit_rows=1024),
        device="cpu",
        cache_dir=c_dir,
        reuse_existing=True,
    )
    assert manifest_out["reused"] is True
    assert manifest_out["config_fingerprint"] == "cached_fp_abc123"
    assert len(manifest_out["manifest_sha256"]) == 64


def test_iter214_candidate_dispatch_and_fp8_guarded_repair_cache(tmp_path: Path, monkeypatch):
    """Verify --candidate iter214 dispatch, FP8-guarded repair upgrades, and zero-redundant FP8 cache reuse."""
    import types

    fit_calls: list[dict[str, object]] = []
    rt_calls: list[dict[str, object]] = []
    guard_calls: list[dict[str, object]] = []

    def _fit_iter214(
        sources,
        x_train,
        x_held=None,
        *,
        clouds,
        weights=None,
        codebook=None,
        budget,
        config=None,
        rung_name="iter214",
        exact_union=False,
    ):
        fit_calls.append({"n_sources": len(sources), "rung": rung_name, "train_rows": int(x_train.shape[0])})
        if c15._has_v42_package():
            from particle_slider_merging import v42  # type: ignore[import-not-found]

            res = v42.fit_branch_v42_from_x(
                sources,
                x_train,
                x_held,
                clouds=clouds,
                weights=weights,
                codebook=codebook,
                budget=budget,
                config=config,
                rung_name=rung_name,
                exact_union=exact_union,
            )
            # For N=2 and N=10 compact/medium, ensure FP32 passes floor so the FP8 guard triggers
            # and upgrades compact -> medium, then caches the winning medium FP8 branch for held + audit reuse!
            if len(sources) in (2, 10) and rung_name in ("compact", "medium"):
                res.worst_score = max(float(res.worst_score), 0.991)
                res.ensemble_retention = max(float(res.ensemble_retention), 0.992)
                res.min_block_retention = max(float(res.min_block_retention), 0.991)
            return res

        br, cb, alpha, ens, brets = c15._shim_fit_branch_v42(
            sources,
            clouds,
            weights,
            x_train,
            x_held if x_held is not None else x_train,
            budget,
            codebook=codebook,
            exact_union=exact_union,
        )
        worst = float(min(ens, min(brets)))
        if len(sources) in (2, 10) and rung_name in ("compact", "medium"):
            worst = max(worst, 0.991)
            ens = max(float(ens), 0.992)
        return types.SimpleNamespace(
            branch=br,
            codebook=cb,
            budget=budget,
            alpha=float(alpha),
            ensemble_retention=float(ens),
            block_retentions=[float(v) for v in brets],
            min_block_retention=float(min(brets)),
            worst_score=worst,
            param_count=c15._compact_branch_param_count(br),
            rung_name=rung_name,
            exact_union=bool(exact_union),
        )

    def _roundtrip_iter214(
        branch,
        sources,
        x_train,
        *,
        clouds,
        weights,
        codebook=None,
        config=None,
        group_size=32,
    ):
        rt_calls.append({"n_sources": len(sources), "train_rows": int(x_train.shape[0]), "group_size": int(group_size)})
        rebuilt, cb_out, bm = c15.quantize_dequantize_branch_fp8(branch, codebook, scaled=True, mode="per_row")
        fp32_b = int(bm["fp32_bytes"])
        sel_mode = "per_row" if len(sources) <= 3 else f"group_{group_size}_refit"
        fp8_b = max(1, int(round(fp32_b * (0.27 if sel_mode == "per_row" else 0.295))))
        return rebuilt, {
            "codebook": cb_out,
            "mode": sel_mode,
            "selected_fp8_mode": sel_mode,
            "group_size": int(group_size),
            "fp32_bytes": fp32_b,
            "fp8_total_bytes": fp8_b,
            "compression_ratio": float(fp8_b) / float(fp32_b),
        }

    def fp8_guarded_repair_score(
        branch_result,
        sources,
        x_train,
        *,
        clouds,
        weights,
        codebook=None,
        config=None,
        group_size=32,
        fp8_floor=0.955,
        fp32_floor=0.980,
        fp8_cache=None,
    ):
        rung = str(getattr(branch_result, "rung_name", ""))
        fp32_w = float(getattr(branch_result, "worst_score", 0.0))
        guard_calls.append(
            {
                "n_sources": len(sources),
                "rung": rung,
                "fp32_worst": fp32_w,
                "train_rows": int(x_train.shape[0]),
                "fp8_floor": float(fp8_floor),
                "fp32_floor": float(fp32_floor),
            }
        )
        # Must NEVER be called on FP32-failing branches or top exact_union rung
        assert fp32_w >= fp32_floor
        assert not bool(getattr(branch_result, "exact_union", False))
        rebuilt, meta = _roundtrip_iter214(
            branch_result.branch,
            sources,
            x_train,
            clouds=clouds,
            weights=weights,
            codebook=codebook,
            group_size=group_size,
        )
        if fp8_cache is not None:
            fp8_cache["result"] = (rebuilt, meta)
        # Simulate FP8-fragile 'compact' rung (< fp8_floor) so worst_first_repair upgrades compact -> medium!
        if rung == "compact":
            return min(fp32_w, 0.90 + (fp32_floor - fp8_floor))
        return fp32_w

    mod214 = types.ModuleType("merging.iter214_v43_guarded")
    mod214.fit_branch_iter214 = _fit_iter214
    mod214.roundtrip_branch_iter214 = _roundtrip_iter214
    mod214.fp8_guarded_repair_score = fp8_guarded_repair_score
    monkeypatch.setitem(sys.modules, "merging.iter214_v43_guarded", mod214)

    out_json = tmp_path / "iter214_smoke.json"
    rc = iter210_v42_assembled.main(
        [
            "--mode",
            "smoke",
            "--candidate",
            "iter214",
            "--fp8-group-size",
            "32",
            "--fp8-repair-floor",
            "0.955",
            "--skip-killed-controls",
            "--synthetic-activations",
            "--mini-branches",
            "2",
            "--train-rows",
            "64",
            "--held-rows",
            "32",
            "--audit-rows",
            "32",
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
    assert rc == 0
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    c15.assert_finite_json(data)

    assert data["iteration"] == "iter214"
    assert data["candidate_id"] == "iter214"
    assert data["procedure"] == "v4.3-guarded"
    assert data["method"] == "iter214_v43_guarded"
    assert "fp8_guarded_repair_score" in data["provenance"]["repair_metric_hook"]
    assert data["provenance"]["config"]["fp8_repair_floor"] == 0.955
    assert len(fit_calls) > 0
    assert len(guard_calls) > 0
    assert all(c["train_rows"] == 64 for c in guard_calls)
    assert all(c["train_rows"] == 64 for c in rt_calls)

    # N=2 & N=10 compact branches were FP32>=0.991 but FP8-penalized -> MUST have been upgraded compact -> medium
    n2_rungs = data["v42_core"]["n2_moonlit_dusk"]["repaired_v42"]["repair_report"]["rung_counts"]
    assert n2_rungs.get("compact", 0) == 0 and n2_rungs.get("medium", 0) == 2, f"Unexpected N=2 rungs: {n2_rungs}"
    n10_rungs = data["n10_battery"]["repaired_v42"]["repair_report"]["rung_counts"]
    assert n10_rungs.get("compact", 0) == 0 and n10_rungs.get("medium", 0) == 2, f"Unexpected N=10 rungs: {n10_rungs}"
    # Guard-cached N=2 and N=10 branches were reused with ZERO redundant roundtrip calls on held + audit
    n2_fp8_st = data["v42_core"]["n2_moonlit_dusk"]["scaled_fp8"]["storage"]
    assert n2_fp8_st["fp8_cache_hits"] == 2
    assert n2_fp8_st["selected_fp8_mode_counts"].get("per_row") == 2

    # N=10 storage records selected mode counts + 100% cache reuse from FP8-guarded repair!
    n10_fp8_st = data["n10_battery"]["scaled_fp8"]["storage"]
    assert n10_fp8_st["used_custom_fp8_hook"] is True
    assert n10_fp8_st["fp8_total_bytes"] > 0
    assert n10_fp8_st["fp8_cache_hits"] == 2
    assert n10_fp8_st["selected_fp8_mode_counts"].get("group_32_refit") == 2
    # Exact roundtrip call count proof: N=10 ran guard on 2 compact + 2 medium = 4 calls,
    # and ZERO extra roundtrip calls during N=10 held or audit FP8 evaluation!
    n10_rt_calls = [c for c in rt_calls if c["n_sources"] == 10]
    assert len(n10_rt_calls) == 4, f"Expected exactly 4 N=10 roundtrips (2 compact + 2 medium cached), got {len(n10_rt_calls)}"

    # Also verify strict 9-arg plain -> float fp8_guarded_repair_score (no fp8_cache kwarg) works cleanly!
    plain_calls: list[int] = []

    def _plain_9arg_guard(
        branch_result,
        sources,
        x_train,
        *,
        clouds,
        weights,
        codebook=None,
        group_size=32,
        fp8_floor=0.955,
        fp32_floor=0.980,
    ) -> float:
        plain_calls.append(int(x_train.shape[0]))
        return float(branch_result.worst_score)

    recs, store = c15.make_synthetic_anima_bundle(["moonlit", "dusk"], num_branches=1, train_rows=32, held_rows=16, audit_rows=16, seed=9)
    lad = c15.make_budget_ladder(2, rank=recs[0].rank, hidden=recs[0].branch_width, particles=recs[0].num_particles)
    cfg_p = iter210_v42_assembled.BatteryConfig(mode="smoke", device="cpu", floor_target=0.50, fp8_repair_floor=0.955)
    outs_p = iter210_v42_assembled._fit_all_branches_initial(recs, [1.0, 1.0], [0], store, lad, torch.device("cpu"), cfg_p)
    sc_cache: dict[tuple[int, str], float] = {}
    rung_cache: dict[tuple[int, str], tuple[object, torch.Tensor, dict[str, object]]] = {}
    m_fn = iter210_v42_assembled._make_fp8_guarded_metric_fn(
        recs, [1.0, 1.0], store, lad, torch.device("cpu"), cfg_p, _plain_9arg_guard, sc_cache, rung_cache
    )
    s1 = m_fn(outs_p[0])
    s2 = m_fn(outs_p[0])  # second call hits sc_cache!
    assert s1 == s2 and len(plain_calls) == 1 and plain_calls[0] == 32


def test_iter215_live_cpu_smoke_and_aliases(tmp_path: Path):
    """Run live CPU smoke of iter210_v42_assembled.py --candidate iter215 + verify aliases and N<=3 per_row delegation."""
    # Verify candidate aliases resolve identically to iter215
    for alias in ("iter215", "iter215_v43_champion", "v43_champion"):
        fit_fn, fp8_fn, rep_fn, meta = iter210_v42_assembled._resolve_candidate_hooks(
            iter210_v42_assembled.BatteryConfig(candidate=alias)
        )
        assert fit_fn is not None and fp8_fn is not None and rep_fn is not None
        assert meta["candidate_key"] == "iter215"
        assert meta["iteration"] == "iter215"
        assert meta["procedure"] == "v4.3"
        assert meta["method"] == "iter215_v43_champion"
        assert "iter215_v43_champion:fit_branch_iter215" in meta["fit_branch_hook"]
        assert "iter215_v43_champion:roundtrip_branch_iter215" in meta["fp8_roundtrip_hook"]
        assert "iter215_v43_champion:fp8_guarded_repair_score_iter215" in meta["repair_metric_hook"]

    out_json = tmp_path / "iter215_live_smoke.json"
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
            "iter215",
            "--skip-killed-controls",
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
    c15.assert_finite_json(data)

    assert data["iteration"] == "iter215"
    assert data["candidate_id"] == "iter215"
    assert data["procedure"] == "v4.3"
    assert data["method"] == "iter215_v43_champion"
    assert data["used_v42_package"] is True
    assert data["provenance"]["skip_killed_controls"] is True
    assert "iter215_v43_champion:fit_branch_iter215" in data["provenance"]["fit_branch_hook"]
    assert "iter215_v43_champion:roundtrip_branch_iter215" in data["provenance"]["fp8_roundtrip_hook"]
    assert "iter215_v43_champion:fp8_guarded_repair_score_iter215" in data["provenance"]["repair_metric_hook"]

    # N=2 & N=3 must strictly select per_row scaled FP8 on 100% of branches
    n2_st = data["v42_core"]["n2_moonlit_dusk"]["scaled_fp8"]["storage"]
    n3_st = data["v42_core"]["n3_moonlit_dusk_candlelit"]["scaled_fp8"]["storage"]
    assert n2_st["selected_fp8_mode_counts"] == {"per_row": 4}
    assert n3_st["selected_fp8_mode_counts"] == {"per_row": 4}
    assert n2_st["fp8_cache_hits"] == 0  # pure v4.2 repair for N<=3 (no FP8 guard work)
    assert n3_st["fp8_cache_hits"] == 0

    # N=10 must pass repaired floor, run custom scaled FP8 hook, and emit valid storage stats
    n10 = data["n10_battery"]
    assert n10["repaired_v42"]["overall"]["min_combined_branch_retention"] >= 0.95
    assert n10["scaled_fp8"]["storage"]["used_custom_fp8_hook"] is True
    assert n10["scaled_fp8"]["fp8_total_bytes"] > 0
    assert 0.20 < n10["scaled_fp8"]["compression_ratio"] < 0.60
    assert n10["unscaled_fp8_control"]["skipped"] is True





