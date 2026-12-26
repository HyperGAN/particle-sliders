"""P0.4 paired-response toy benchmark: joint2 & joint-memvis beat sham/knockout controls deterministically on ParticleGAN 0.18.0."""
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
from particle_sliders_forge.schemas import validate_document
from research.probes.core.paired_lb import (
    BENCHMARK_VERSION,
    DEFAULT_SEEDS,
    ISOLATION_WITNESS_SPEC,
    MAX_MEMORY_RELATIVE_SSE,
    MAX_ORACLE_RELATIVE_SSE,
    MIN_MEMORY_VISIBILITY_GAIN_REL_SSE,
    MIN_ORACLE_PAIR_ID,
    MIN_SHAM_SEPARATION_REL_SSE,
    PROBE_ID,
    PSF_RECEIPT_REQUIRED_KEYS,
    PSF_RECEIPT_SCHEMA,
    BenchmarkConfig,
    JointSoftMinNativeCritic,
    PairedToyBackend,
    SinglePassMeanCritic,
    SlotBiasedCheatCritic,
    build_psf_receipt,
    evaluate_antisymmetry_invariants,
    main as cli_main,
    make_paired_dataset,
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
    """Shared 2-seed fast PG 0.18.0 benchmark run keeping full pytest wall time <15s."""
    return run_benchmark(
        mode="fast",
        seeds=DEFAULT_SEEDS[:2],
        plain_arms=(
            "joint2",
            "knockout_blind_critic",
            "knockout_zero_update",
        ),
        memory_arms=("joint-memvis", "joint-memblind"),
        config=fast_config,
    )


def test_joint2_exact_zero_antisymmetry_swap_oddness_and_stateless_sn(fast_config: BenchmarkConfig):
    torch.manual_seed(DEFAULT_SEEDS[0])
    critic = JointComparatorCritic(fast_config.channels, channel_axis=1)
    inv = evaluate_antisymmetry_invariants(
        critic, channels=fast_config.channels, positions=fast_config.positions, seed=77
    )
    assert inv["exact_zero_pass"] and inv["exact_zero_max_abs"] == 0.0
    assert inv["swap_oddness_pass"] and inv["swap_oddness_max_abs"] <= 1e-5
    assert inv["stateless_sn_pass"] and inv["stateless_drift_max_abs"] == 0.0

    # Must stay exact-zero even after arbitrary weight perturbation (structural, not learned)
    with torch.no_grad():
        for param in critic.parameters():
            param.add_(torch.randn_like(param) * 0.5)
    perturbed = evaluate_antisymmetry_invariants(
        critic, channels=fast_config.channels, positions=fast_config.positions, seed=78
    )
    assert perturbed["exact_zero_pass"] and perturbed["exact_zero_max_abs"] == 0.0
    assert perturbed["swap_oddness_pass"]

    # Non-antisymmetric single-pass and slot-biased critics must fail exact-zero
    for bad_cls in (SinglePassMeanCritic, JointMemVisCritic, JointSoftMinNativeCritic, SlotBiasedCheatCritic):
        torch.manual_seed(DEFAULT_SEEDS[0])
        bad_inv = evaluate_antisymmetry_invariants(
            bad_cls(fast_config.channels, channel_axis=1),
            channels=fast_config.channels,
            positions=fast_config.positions,
            seed=79,
        )
        assert not bad_inv["exact_zero_pass"], f"{bad_cls.__name__} unexpectedly passed exact-zero"


def test_shared_net_generator_exact_off_parity_and_geometry(fast_config: BenchmarkConfig):
    ds = make_paired_dataset(DEFAULT_SEEDS[0], fast_config, with_memory=False)
    backend = PairedToyBackend(ds.backbone, fast_config.channels)
    # Zero-initialized up projections guarantee bit-exact OFF parity at step 0
    with torch.no_grad():
        init_out = backend.forward_full(ds.x_eval)
    assert torch.equal(init_out, ds.n_eval)
    geom = joint2_geometry("joint2")
    assert geom["formulation"] == PROFILE
    assert geom["generator"] == "shared-net"
    assert (geom["rank"], geom["net_width"], geom["particles"], geom["particle_dim"]) == (16, 384, 256, 4)
    assert (geom["preset"], geom["ema_decay"]) == (PRESET, None)


def test_paired_multi_seed_benchmark_beats_sham_and_knockout_controls(fast_benchmark: dict):
    assert fast_benchmark["particlegan"]["version"] == PG_VERSION == "0.20.1"
    assert fast_benchmark["particlegan"]["preset"] == PRESET == "unified_v22"
    assert fast_benchmark["verdict"] == "PASS", fast_benchmark["veto_gates"]

    arms = fast_benchmark["arms"]
    j2 = arms["joint2"]
    sham = arms["knockout_blind_critic"]
    zero = arms["knockout_zero_update"]

    assert j2["all_finite"] and sham["all_finite"]
    assert j2["means"]["relative_sse"] <= MAX_ORACLE_RELATIVE_SSE
    assert j2["means"]["pair_id"] >= MIN_ORACLE_PAIR_ID

    # Paired seed-by-seed ordering against every knockout control
    for r_j2, r_sham, r_zero in zip(j2["per_seed"], sham["per_seed"], zero["per_seed"]):
        assert r_j2["seed"] == r_sham["seed"] == r_zero["seed"]
        assert (r_sham["relative_sse"] - r_j2["relative_sse"]) >= MIN_SHAM_SEPARATION_REL_SSE
        assert r_j2["relative_sse"] < r_zero["relative_sse"]

    assert fast_benchmark["comparisons"]["sham_separation_rel_sse"] >= MIN_SHAM_SEPARATION_REL_SSE


def test_memory_channel_visibility_contrast_memvis_vs_memblind(fast_benchmark: dict):
    mv = fast_benchmark["arms"]["joint-memvis"]
    mb = fast_benchmark["arms"]["joint-memblind"]
    assert mv["all_finite"] and mb["all_finite"]
    assert mv["means"]["relative_sse"] <= MAX_ORACLE_RELATIVE_SSE
    assert mv["means"]["memory_relative_sse"] <= MAX_MEMORY_RELATIVE_SSE

    # Memory-visible critic decisively beats blind-memory critic on every paired seed (Law L16)
    for r_mv, r_mb in zip(mv["per_seed"], mb["per_seed"]):
        assert r_mv["seed"] == r_mb["seed"]
        assert r_mv["memory_relative_sse"] < r_mb["memory_relative_sse"]
        assert r_mb["memory_relative_sse"] > MAX_MEMORY_RELATIVE_SSE
    assert fast_benchmark["comparisons"]["memory_visibility_gain_rel_sse"] >= MIN_MEMORY_VISIBILITY_GAIN_REL_SSE


def test_isolation_witness_and_mutation_anti_bypass(
    fast_config: BenchmarkConfig,
    fast_benchmark: dict,
):
    witness = run_isolation_witness(
        seed=DEFAULT_SEEDS[0],
        config=fast_config,
        precomputed_benchmark=fast_benchmark,
    )
    assert witness["spec"] == ISOLATION_WITNESS_SPEC
    assert witness["passed"] is True, json.dumps(witness, indent=2)
    assert witness["oracle_plain"]["passed"] is True
    assert witness["oracle_memory"]["passed"] is True

    # Every knockout / mutation arm must be caught as FAIL
    for arm in ("knockout_blind_critic", "knockout_zero_update", "knockout_inverted_target", "joint-memblind"):
        assert witness["knockout_arms"][arm]["caught_as_fail"] is True, arm
    assert witness["knockout_arms"]["knockout_inverted_target"]["relative_sse"] > 1.25

    # Every Goodhart attack must be caught by veto gates
    for attack in (
        "trivial_zero_edit",
        "copied_neutral",
        "constant_mean_shift",
        "slot_biased_critic",
        "blinded_observer_leak",
    ):
        assert witness["goodhart_attacks"][attack]["caught_as_fail"] is True, attack

    # Fresh repeat of seed 0 must match bit-for-bit in FP64
    assert witness["determinism_repeat"]["exact_fp64_match"] is True
    assert witness["determinism_repeat"]["max_abs_diff"] == 0.0


def test_psf_receipt_v1_emission_validation_and_cli(
    fast_benchmark: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    receipt = build_psf_receipt(
        fast_benchmark,
        command_argv=["python", "-m", "research.probes.core.paired_lb", "--mode", "fast", "--seeds", "2"],
    )
    validate_psf_receipt(receipt)
    assert PSF_RECEIPT_REQUIRED_KEYS <= set(receipt.keys())
    assert receipt["schema"] == PSF_RECEIPT_SCHEMA
    assert receipt["provenance"]["particlegan"]["version"] == "0.20.1"
    assert receipt["provenance"]["particlegan"]["preset"] == "unified_v22"
    assert receipt["provenance"]["particlegan"]["sources_sha256"].startswith("sha256:")
    assert receipt["provenance"]["runtime"]["device"] == "cpu"
    assert receipt["provenance"]["runtime"]["gpu_model"] == "cpu"
    assert receipt["probe_id"] == PROBE_ID
    assert receipt["outcome"]["verdict"] == "PASS"
    assert receipt["cost"]["wall_seconds"] > 0.0
    assert receipt["cost"]["usd_spent"] == 0.0
    assert receipt["outcome"]["diagnostics"]["benchmark"] == BENCHMARK_VERSION

    # Device resolution validation (CPU succeeds; unknown device & unavailable CUDA fail cleanly)
    assert resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("mps")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            resolve_device("cuda")

    # Validation must fail closed on missing/tampered fields
    broken = dict(receipt)
    broken.pop("log_sha256")
    with pytest.raises(ValueError, match="missing required keys"):
        validate_psf_receipt(broken)

    bad_digest = dict(receipt, compat_key="not-a-sha256")
    with pytest.raises(ValueError, match="compat_key"):
        validate_psf_receipt(bad_digest)

    # End-to-end CLI round-trip + RESEARCH_METRICS_DIR export (lightweight single-seed arm subset)
    out_receipt = tmp_path / "receipt.json"
    metrics_dir = tmp_path / "metrics"
    monkeypatch.setenv("RESEARCH_METRICS_DIR", str(metrics_dir))
    rc = cli_main([
        "--mode", "fast",
        "--seeds", "1",
        "--device", "cpu",
        "--plain-arms", "joint2,knockout_zero_update",
        "--memory-arms", "none",
        "--out", str(out_receipt),
    ])
    assert rc == 0
    loaded = json.loads(out_receipt.read_text(encoding="utf-8"))
    validate_psf_receipt(loaded)
    assert loaded["outcome"]["verdict"] == "PASS"
    assert loaded["command_argv"][-2:] == ["--out", str(out_receipt)]

    metrics_file = metrics_dir / f"{PROBE_ID}.json"
    assert metrics_file.is_file()
    metrics_payload = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert metrics_payload["seeds"] == [DEFAULT_SEEDS[0]]
    assert "joint2" in metrics_payload["arms"]
    assert os.environ["RESEARCH_METRICS_DIR"] == str(metrics_dir)


def test_mode_defaults_unchanged_and_long_horizon_cli_options(tmp_path: Path):
    settle_cfg = BenchmarkConfig.for_mode("settle")
    assert (
        settle_cfg.channels,
        settle_cfg.positions,
        settle_cfg.memory_positions,
        settle_cfg.n_train,
        settle_cfg.n_eval,
        settle_cfg.batch_size,
        settle_cfg.steps,
        settle_cfg.lr,
        settle_cfg.preset,
        settle_cfg.milestones,
    ) == (16, 12, 12, 128, 48, 8, 60, None, PRESET, ())

    fast_cfg = BenchmarkConfig.for_mode("fast")
    assert fast_cfg.steps == 14 and fast_cfg.preset == PRESET and fast_cfg.milestones == ()

    out_receipt = tmp_path / "paired_v20_long.json"
    cli_main([
        "--mode", "fast",
        "--steps", "6",
        "--milestones", "2,6",
        "--preset", "unified_v20",
        "--seeds", "1",
        "--device", "cpu",
        "--plain-arms", "joint2,single-pass-mean,knockout_zero_update",
        "--memory-arms", "none",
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

    for arm in ("joint2", "single-pass-mean"):
        arm_diag = loaded["outcome"]["diagnostics"]["arms"][arm]
        assert arm_diag["all_finite"] is True
        assert arm_diag["diverged_seeds"] == 0
        ms = arm_diag["milestones"]
        assert [m["step"] for m in ms] == [2, 6]
        for entry in ms:
            assert entry["finite_seeds"] == 1
            assert entry["diverged_seeds"] == 0
            for key in ("relative_sse", "pair_id", "edit_norm_ratio", "d_loss", "g_loss", "d_pen", "step_scale", "p_mem"):
                assert key in entry["means"], f"missing {key} in {arm} milestone"
    assert "milestones" not in loaded["outcome"]["diagnostics"]["arms"]["knockout_zero_update"]


def test_milestones_zero_side_effects_and_parallel_workers_parity(fast_config: BenchmarkConfig):
    cfg_plain = replace(fast_config, steps=4)
    cfg_ms = replace(fast_config, steps=4, milestones=(2, 4))
    rec_plain = run_arm_seed("joint2", DEFAULT_SEEDS[0], cfg_plain, device="cpu")
    rec_ms = run_arm_seed("joint2", DEFAULT_SEEDS[0], cfg_ms, device="cpu")
    assert rec_plain["metrics"] == rec_ms["metrics"]
    assert rec_plain["boundary_mode"] == "strict"

    rec_v20 = run_arm_seed("single-pass-mean", DEFAULT_SEEDS[0], replace(cfg_ms, preset="unified_v20"), device="cpu")
    assert rec_v20["preset"] == "unified_v20"
    assert rec_v20["boundary_mode"] == "upstream_settlement"
    assert rec_v20["finite_steps"] is True and rec_v20["steps_completed"] == 4

    seq = run_benchmark(
        mode="fast",
        seeds=DEFAULT_SEEDS[:2],
        plain_arms=("joint2",),
        memory_arms=("joint-memvis",),
        config=cfg_ms,
        device="cpu",
        parallel_workers=1,
    )
    par = run_benchmark(
        mode="fast",
        seeds=DEFAULT_SEEDS[:2],
        plain_arms=("joint2",),
        memory_arms=("joint-memvis",),
        config=cfg_ms,
        device="cpu",
        parallel_workers=2,
    )
    for arm in ("joint2", "joint-memvis"):
        assert seq["arms"][arm]["means"] == par["arms"][arm]["means"]
        assert seq["arms"][arm]["milestones"] == par["arms"][arm]["milestones"]


def test_graceful_floating_point_error_capture(
    monkeypatch: pytest.MonkeyPatch,
    fast_config: BenchmarkConfig,
):
    cfg = replace(fast_config, steps=4, milestones=(2, 4))
    orig_step = Joint2Game.step

    # Case 1: FloatingPointError on step 3 before generator weights become NaN
    call_count = {"n": 0}

    def _fail_step_3(self):
        call_count["n"] += 1
        if call_count["n"] == 3:
            raise FloatingPointError("nonfinite critic loss")
        return orig_step(self)

    monkeypatch.setattr(Joint2Game, "step", _fail_step_3)
    rec = run_arm_seed("joint2", DEFAULT_SEEDS[0], cfg, device="cpu")
    assert rec["finite_training"] is False
    assert rec["finite_steps"] is False
    assert rec["steps_completed"] == 2
    assert rec["diverged_at_step"] == 3
    assert rec["divergence_error"] == "nonfinite critic loss"
    assert [m["step"] for m in rec["milestones"]] == [2]

    # Case 2: FloatingPointError after generator parameters become NaN (tests full NaN-free receipt path)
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
        plain_arms=("joint2",),
        memory_arms=(),
        config=cfg,
        device="cpu",
    )
    assert bench["verdict"] == "FAIL"
    assert bench["veto_gates"]["finite_training"] == "FAIL"
    j2 = bench["arms"]["joint2"]
    assert j2["all_finite"] is False
    assert j2["diverged_seeds"] == 1
    assert j2["diverged_details"][0]["step"] == 3
    assert "nonfinite parameters" in j2["diverged_details"][0]["error"]
    ms_by_step = {m["step"]: m for m in j2["milestones"]}
    assert ms_by_step[2]["finite_seeds"] == 1 and ms_by_step[2]["diverged_seeds"] == 0
    assert ms_by_step[4]["finite_seeds"] == 0 and ms_by_step[4]["diverged_seeds"] == 1

    receipt = build_psf_receipt(
        bench,
        command_argv=["python", "-m", "research.probes.core.paired_lb", "--steps", "4", "--milestones", "2,4"],
    )
    validate_psf_receipt(receipt)
    assert validate_document(receipt, expected_schema=PSF_RECEIPT_SCHEMA) == []
    json.dumps(receipt, allow_nan=False)
    assert receipt["outcome"]["verdict"] == "FAIL"
    assert receipt["outcome"]["diagnostics"]["arms"]["joint2"]["diverged_seeds"] == 1
