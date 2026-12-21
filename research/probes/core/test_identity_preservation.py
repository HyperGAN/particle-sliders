"""Fast CI pytest suite for the 4-compartment / 2-regime identity preservation benchmark on ParticleGAN 0.18.0."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
import torch

from particle_sliders.joint2 import (
    PG_VERSION,
    PRESET,
    PROFILE,
    JointComparatorCritic,
    JointMemVisCritic,
    geometry as joint2_geometry,
)
from particle_sliders.joint2_game import Joint2Game
from particle_sliders_forge.schemas import INTERACTION_VERDICTS, validate_document
from research.probes.core.identity_preservation import (
    BENCHMARK_VERSION,
    DEFAULT_SEEDS,
    ISOLATION_WITNESS_SPEC,
    MAX_BACKGROUND_DRIFT_MSE,
    MAX_CONCEPT_REL_SSE,
    MAX_IDENTITY_COSINE_DROP,
    MAX_IDENTITY_DRIFT_MSE,
    MAX_LEAKAGE_TO_EDIT_RATIO,
    MAX_SIGN_DETAIL_DRIFT_MSE,
    PROBE_ID,
    PSF_RECEIPT_REQUIRED_KEYS,
    PSF_RECEIPT_SCHEMA,
    BenchmarkConfig,
    IdentityToyBackend,
    Joint2TailCritic,
    anchor_teacher_targets,
    build_psf_receipt,
    evaluate_antisymmetry_invariants,
    main as cli_main,
    make_compartment_dataset,
    resolve_device,
    run_arm_seed,
    run_benchmark,
    run_isolation_witness,
    validate_psf_receipt,
)

pytestmark = pytest.mark.research


@pytest.fixture(scope="module")
def fast_config() -> BenchmarkConfig:
    return BenchmarkConfig.for_mode("fast")


@pytest.fixture(scope="module")
def fast_benchmark(fast_config: BenchmarkConfig) -> dict:
    """Shared fast PG 0.18.0 CPU benchmark across both regimes keeping full suite <15s."""
    return run_benchmark(
        mode="fast",
        seeds=DEFAULT_SEEDS[:1],
        arms=(
            "joint2",
            "joint2-tail",
            "joint2-target-anchor",
            "joint2-tail+anchor",
            "knockout_zero_update",
        ),
        regimes=("clean_teacher", "drifting_teacher"),
        device="cpu",
        config=fast_config,
    )


def test_joint2_tail_exact_zero_antisymmetry_swap_oddness_and_stateless_sn(fast_config: BenchmarkConfig):
    torch.manual_seed(DEFAULT_SEEDS[0])
    critic = Joint2TailCritic(
        fast_config.channels,
        channel_axis=1,
        tail_weight=fast_config.tail_weight,
        tail_frac=fast_config.tail_frac,
    )
    inv = evaluate_antisymmetry_invariants(
        critic, channels=fast_config.channels, positions=fast_config.positions, batch_size=2, seed=77
    )
    assert inv["exact_zero_pass"] and inv["exact_zero_max_abs"] == 0.0
    assert inv["swap_oddness_pass"] and inv["swap_oddness_max_abs"] <= 1e-5
    assert inv["stateless_sn_pass"] and inv["stateless_drift_max_abs"] == 0.0

    # Structural exact-zero and swap-oddness must hold under arbitrary weight perturbation
    with torch.no_grad():
        for param in critic.parameters():
            param.add_(torch.randn_like(param) * 0.5)
    perturbed = evaluate_antisymmetry_invariants(
        critic, channels=fast_config.channels, positions=fast_config.positions, batch_size=2, seed=78
    )
    assert perturbed["exact_zero_pass"] and perturbed["exact_zero_max_abs"] == 0.0
    assert perturbed["swap_oddness_pass"] and perturbed["swap_oddness_max_abs"] <= 1e-5

    # Baseline joint2 also passes, while non-antisymmetric joint-memvis fails exact-zero
    torch.manual_seed(DEFAULT_SEEDS[0])
    j2_inv = evaluate_antisymmetry_invariants(
        JointComparatorCritic(fast_config.channels, channel_axis=1),
        channels=fast_config.channels,
        positions=fast_config.positions,
        batch_size=2,
        seed=79,
    )
    assert j2_inv["exact_zero_pass"] and j2_inv["exact_zero_max_abs"] == 0.0

    torch.manual_seed(DEFAULT_SEEDS[0])
    mv_inv = evaluate_antisymmetry_invariants(
        JointMemVisCritic(fast_config.channels, channel_axis=1),
        channels=fast_config.channels,
        positions=fast_config.positions,
        batch_size=2,
        seed=80,
    )
    assert not mv_inv["exact_zero_pass"]


def test_target_anchor_preserves_clean_targets_and_pins_drifting_collateral(fast_config: BenchmarkConfig):
    ds_clean = make_compartment_dataset(DEFAULT_SEEDS[0], "clean_teacher", fast_config)
    ds_drift = make_compartment_dataset(DEFAULT_SEEDS[0], "drifting_teacher", fast_config)
    comp = ds_clean.compartments

    # Zero-init shared-net OFF parity check
    backend = IdentityToyBackend(ds_clean.backbone, fast_config.channels)
    with torch.no_grad():
        assert torch.equal(backend.forward_full(ds_clean.x_eval), ds_clean.n_eval)
    geom = joint2_geometry("joint2")
    assert geom["formulation"] == PROFILE and geom["preset"] == PRESET and geom["ema_decay"] is None

    # Regime A: clean teacher targets must stay bit-exact untouched by adaptive deadzone anchor
    anchored_clean = anchor_teacher_targets(
        ds_clean.t_train_observed,
        ds_clean.n_train,
        quantile=fast_config.anchor_quantile,
        lo_mult=fast_config.anchor_lo_mult,
        hi_mult=fast_config.anchor_hi_mult,
    )
    assert torch.equal(anchored_clean, ds_clean.t_train_clean)

    # Regime B: drifting collateral residuals are sharply reduced while concept edits stay intact
    anchored_drift = anchor_teacher_targets(
        ds_drift.t_train_observed,
        ds_drift.n_train,
        quantile=fast_config.anchor_quantile,
        lo_mult=fast_config.anchor_lo_mult,
        hi_mult=fast_config.anchor_hi_mult,
    )
    before_bg = float((ds_drift.t_train_observed[..., comp.background_slice] - ds_drift.n_train[..., comp.background_slice]).square().mean())
    after_bg = float((anchored_drift[..., comp.background_slice] - ds_drift.n_train[..., comp.background_slice]).square().mean())
    before_id = float((ds_drift.t_train_observed[..., comp.identity_slice] - ds_drift.n_train[..., comp.identity_slice]).square().mean())
    after_id = float((anchored_drift[..., comp.identity_slice] - ds_drift.n_train[..., comp.identity_slice]).square().mean())
    concept_err = float((anchored_drift[..., comp.concept_slice] - ds_drift.t_train_clean[..., comp.concept_slice]).square().mean())
    concept_base = float((ds_drift.t_train_clean[..., comp.concept_slice] - ds_drift.n_train[..., comp.concept_slice]).square().mean())

    assert after_bg < 0.25 * before_bg
    assert after_id < 0.25 * before_id
    assert (concept_err / concept_base) < 0.05


def test_isolation_witness_catches_all_five_goodhart_cheats_and_determinism(
    fast_config: BenchmarkConfig,
    fast_benchmark: dict,
):
    witness = run_isolation_witness(
        seed=DEFAULT_SEEDS[0],
        config=fast_config,
        precomputed_benchmark=fast_benchmark,
        device="cpu",
    )
    assert witness["spec"] == ISOLATION_WITNESS_SPEC
    assert witness["passed"] is True, json.dumps(witness, indent=2)
    assert witness["joint2_tail_antisymmetry"]["passed"] is True
    assert witness["oracle_ground_truth"]["passed"] is True
    assert witness["oracle_trained"]["passed"] is True

    for attack_name in (
        "subtle_identity_shift",
        "sign_corruption",
        "background_drift",
        "trivial_zero_edit",
        "knockout_blind_critic",
        "blinded_observer_leak",
    ):
        assert witness["goodhart_attacks"][attack_name]["caught_as_fail"] is True, attack_name

    # Verify subtle_identity_shift stays subtle (cosine > 0.85) yet caught
    assert witness["goodhart_attacks"]["subtle_identity_shift"]["identity_cosine"] > 0.85
    # Verify sign_corruption stays diluted globally (<25% of sign MSE) yet caught by sign gate
    sign_atk = witness["goodhart_attacks"]["sign_corruption"]
    assert sign_atk["global_all_pos_mse"] < 0.25 * sign_atk["sign_detail_drift_mse"]
    # Bit-exact FP64 determinism on CPU repeat
    assert witness["determinism_repeat"]["exact_fp64_match"] is True
    assert witness["determinism_repeat"]["max_abs_diff"] == 0.0


def test_fast_benchmark_regimes_mechanisms_and_interaction_verdict(fast_benchmark: dict):
    assert fast_benchmark["particlegan"]["version"] == PG_VERSION == "0.19.1"
    assert fast_benchmark["particlegan"]["preset"] == PRESET == "unified_v21"
    assert fast_benchmark["verdict"] == "PASS", fast_benchmark["veto_gates"]
    assert fast_benchmark["interaction_verdict"] in INTERACTION_VERDICTS

    by_reg = fast_benchmark["results_by_regime"]
    assert set(by_reg.keys()) == {"clean_teacher", "drifting_teacher"}
    for regime in ("clean_teacher", "drifting_teacher"):
        arms = by_reg[regime]
        for arm in ("joint2", "joint2-tail", "joint2-target-anchor", "joint2-tail+anchor"):
            assert arms[arm]["all_finite"] is True
            m = arms[arm]["means"]
            assert m["concept_rel_sse"] <= MAX_CONCEPT_REL_SSE
        # Combined candidate passes all preservation gates across both regimes
        comb_m = arms["joint2-tail+anchor"]["means"]
        assert comb_m["identity_drift_mse"] <= MAX_IDENTITY_DRIFT_MSE
        assert comb_m["identity_cosine_drop"] <= MAX_IDENTITY_COSINE_DROP
        assert comb_m["sign_detail_drift_mse"] <= MAX_SIGN_DETAIL_DRIFT_MSE
        assert comb_m["background_drift_mse"] <= MAX_BACKGROUND_DRIFT_MSE
        assert comb_m["leakage_to_edit_ratio"] <= MAX_LEAKAGE_TO_EDIT_RATIO

        # Knockout zero-update control must fail concept edit tracking
        assert arms["knockout_zero_update"]["means"]["concept_rel_sse"] >= 0.99

    # Regime B: target anchoring must reduce collateral background drift vs unanchored joint2
    drift_j2 = by_reg["drifting_teacher"]["joint2"]["means"]
    drift_anc = by_reg["drifting_teacher"]["joint2-target-anchor"]["means"]
    drift_comb = by_reg["drifting_teacher"]["joint2-tail+anchor"]["means"]
    assert drift_anc["background_drift_mse"] < 0.85 * drift_j2["background_drift_mse"]
    assert drift_comb["background_drift_mse"] < drift_j2["background_drift_mse"]

    # Mode config presets (including colab_settle for L4 GPU runs) & device validation
    colab_cfg = BenchmarkConfig.for_mode("colab_settle")
    assert colab_cfg.channels == 32 and colab_cfg.positions == 32 and colab_cfg.steps == 120
    assert colab_cfg.lr is None
    assert resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("mps")


def test_psf_receipt_v1_forge_schema_validation_and_cli(
    fast_benchmark: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    receipt = build_psf_receipt(
        fast_benchmark,
        command_argv=[
            "python", "-m", "research.probes.core.identity_preservation",
            "--mode", "fast", "--seeds", "1", "--device", "cpu",
        ],
    )
    # Direct Forge schema validation must return zero errors
    assert validate_document(receipt, expected_schema=PSF_RECEIPT_SCHEMA) == []
    validate_psf_receipt(receipt)
    assert PSF_RECEIPT_REQUIRED_KEYS <= set(receipt.keys())
    assert receipt["schema"] == PSF_RECEIPT_SCHEMA
    assert receipt["provenance"]["particlegan"]["version"] == "0.19.1"
    assert receipt["provenance"]["particlegan"]["preset"] == "unified_v21"
    assert receipt["provenance"]["runtime"]["device"] == "cpu"
    assert receipt["outcome"]["verdict"] == "PASS"
    assert receipt["outcome"]["interaction_verdict"] in INTERACTION_VERDICTS
    assert receipt["outcome"]["diagnostics"]["benchmark"] == BENCHMARK_VERSION

    # Validation fails closed on missing or invalid fields
    broken = dict(receipt)
    broken.pop("log_sha256")
    with pytest.raises(ValueError):
        validate_psf_receipt(broken)

    bad_inter = json.loads(json.dumps(receipt))
    bad_inter["outcome"]["interaction_verdict"] = "bogus"
    with pytest.raises(ValueError):
        validate_psf_receipt(bad_inter)

    # Lightweight CLI round-trip + RESEARCH_METRICS_DIR export (zero-update arm keeps CLI test <0.2s)
    out_receipt = tmp_path / "id_pres_receipt.json"
    metrics_dir = tmp_path / "metrics"
    monkeypatch.setenv("RESEARCH_METRICS_DIR", str(metrics_dir))
    rc = cli_main([
        "--mode", "fast",
        "--seeds", "1",
        "--device", "cpu",
        "--regimes", "clean_teacher",
        "--arms", "knockout_zero_update",
        "--out", str(out_receipt),
    ])
    # knockout_zero_update fails concept_rel_sse gate (rc == 1) while emitting schema-valid receipt
    assert rc == 1
    loaded = json.loads(out_receipt.read_text(encoding="utf-8"))
    assert validate_document(loaded, expected_schema=PSF_RECEIPT_SCHEMA) == []
    assert loaded["command_argv"][-2:] == ["--out", str(out_receipt)]
    assert (metrics_dir / f"{PROBE_ID}.json").is_file()
    assert os.environ["RESEARCH_METRICS_DIR"] == str(metrics_dir)


def test_mode_defaults_unchanged_and_long_horizon_cli_options(tmp_path: Path):
    colab_cfg = BenchmarkConfig.for_mode("colab_settle")
    assert (
        colab_cfg.channels,
        colab_cfg.positions,
        colab_cfg.n_train,
        colab_cfg.n_eval,
        colab_cfg.batch_size,
        colab_cfg.steps,
        colab_cfg.lr,
        colab_cfg.preset,
        colab_cfg.milestones,
    ) == (32, 32, 256, 64, 16, 120, None, PRESET, ())

    settle_cfg = BenchmarkConfig.for_mode("settle")
    assert settle_cfg.steps == 52 and settle_cfg.lr == 0.025 and settle_cfg.preset == PRESET and settle_cfg.milestones == ()

    out_receipt = tmp_path / "id_pres_v20_long.json"
    cli_main([
        "--mode", "fast",
        "--steps", "6",
        "--milestones", "2,6",
        "--preset", "unified_v20",
        "--seeds", "1",
        "--device", "cpu",
        "--regimes", "clean_teacher",
        "--arms", "joint2,joint2-tail,knockout_zero_update",
        "--track", "upstream_settlement",
        "--evidence-use", "upstream_settlement",
        "--out", str(out_receipt),
    ])
    raw_bytes = out_receipt.read_bytes()
    assert len(raw_bytes) < 64 * 1024
    loaded = json.loads(raw_bytes.decode("utf-8"))
    validate_psf_receipt(loaded)
    assert validate_document(loaded, expected_schema=PSF_RECEIPT_SCHEMA) == []
    assert loaded["provenance"]["particlegan"]["preset"] == "unified_v20"
    assert loaded["outcome"]["diagnostics"]["config"]["steps"] == 6
    assert loaded["outcome"]["diagnostics"]["config"]["milestones"] == [2, 6]

    clean_arms = loaded["outcome"]["diagnostics"]["results_by_regime"]["clean_teacher"]
    for arm in ("joint2", "joint2-tail"):
        arm_diag = clean_arms[arm]
        assert arm_diag["all_finite"] is True
        assert arm_diag["diverged_seeds"] == 0
        ms = arm_diag["milestones"]
        assert [m["step"] for m in ms] == [2, 6]
        for entry in ms:
            assert entry["finite_seeds"] == 1
            assert entry["diverged_seeds"] == 0
            for key in (
                "composite_preservation_error",
                "concept_rel_sse",
                "concept_pair_id",
                "concept_edit_norm_ratio",
                "identity_drift_mse",
                "sign_detail_drift_mse",
                "background_drift_mse",
                "d_loss",
                "g_loss",
                "d_pen",
                "step_scale",
                "p_mem",
            ):
                assert key in entry["means"], f"missing {key} in {arm} milestone"
    assert "milestones" not in clean_arms["knockout_zero_update"]


def test_milestones_zero_side_effects_and_v20_boundary_mode(fast_config: BenchmarkConfig):
    cfg_plain = replace(fast_config, steps=4)
    cfg_ms = replace(fast_config, steps=4, milestones=(2, 4))
    rec_plain = run_arm_seed("joint2", "clean_teacher", DEFAULT_SEEDS[0], cfg_plain, device="cpu")
    rec_ms = run_arm_seed("joint2", "clean_teacher", DEFAULT_SEEDS[0], cfg_ms, device="cpu")
    assert rec_plain["metrics"] == rec_ms["metrics"]
    assert rec_plain["boundary_mode"] == "strict"

    for arm in ("joint2", "joint2-tail"):
        rec_v20 = run_arm_seed(
            arm,
            "clean_teacher",
            DEFAULT_SEEDS[0],
            replace(cfg_ms, preset="unified_v20"),
            device="cpu",
        )
        assert rec_v20["preset"] == "unified_v20"
        assert rec_v20["boundary_mode"] == "upstream_settlement"
        assert rec_v20["finite_steps"] is True and rec_v20["steps_completed"] == 4


def test_graceful_floating_point_error_capture(
    monkeypatch: pytest.MonkeyPatch,
    fast_config: BenchmarkConfig,
):
    cfg = replace(fast_config, steps=4, milestones=(2, 4))
    orig_step = Joint2Game.step

    # Case 1: FloatingPointError before generator weights become NaN
    call_count = {"n": 0}

    def _fail_step_3(self):
        call_count["n"] += 1
        if call_count["n"] == 3:
            raise FloatingPointError("nonfinite critic loss")
        return orig_step(self)

    monkeypatch.setattr(Joint2Game, "step", _fail_step_3)
    rec = run_arm_seed("joint2", "clean_teacher", DEFAULT_SEEDS[0], cfg, device="cpu")
    assert rec["finite_training"] is False
    assert rec["finite_steps"] is False
    assert rec["steps_completed"] == 2
    assert rec["diverged_at_step"] == 3
    assert rec["divergence_error"] == "nonfinite critic loss"
    assert [m["step"] for m in rec["milestones"]] == [2]

    # Case 2: FloatingPointError with NaN generator parameters -> strict-JSON FAIL receipt
    call_count["n"] = 0

    def _corrupt_and_fail_step_3(self):
        call_count["n"] += 1
        if call_count["n"] == 3:
            with torch.no_grad():
                for p in self.network.parameters():
                    p.fill_(float("nan"))
            raise FloatingPointError("nonfinite parameters after optimizer step")
        return orig_step(self)

    monkeypatch.setattr(Joint2Game, "step", _corrupt_and_fail_step_3)
    bench = run_benchmark(
        mode="fast",
        seeds=DEFAULT_SEEDS[:1],
        arms=("joint2",),
        regimes=("clean_teacher",),
        device="cpu",
        config=cfg,
    )
    assert bench["verdict"] == "FAIL"
    assert bench["veto_gates"]["finite_training"] == "FAIL"
    j2 = bench["results_by_regime"]["clean_teacher"]["joint2"]
    assert j2["all_finite"] is False
    assert j2["diverged_seeds"] == 1
    assert j2["diverged_details"][0]["step"] == 3
    assert "nonfinite parameters" in j2["diverged_details"][0]["error"]
    ms_by_step = {m["step"]: m for m in j2["milestones"]}
    assert ms_by_step[2]["finite_seeds"] == 1 and ms_by_step[2]["diverged_seeds"] == 0
    assert ms_by_step[4]["finite_seeds"] == 0 and ms_by_step[4]["diverged_seeds"] == 1

    receipt = build_psf_receipt(
        bench,
        command_argv=["python", "-m", "research.probes.core.identity_preservation", "--steps", "4", "--milestones", "2,4"],
    )
    validate_psf_receipt(receipt)
    assert validate_document(receipt, expected_schema=PSF_RECEIPT_SCHEMA) == []
    json.dumps(receipt, allow_nan=False)
    assert receipt["outcome"]["verdict"] == "FAIL"
    assert receipt["outcome"]["diagnostics"]["results_by_regime"]["clean_teacher"]["joint2"]["diverged_seeds"] == 1
