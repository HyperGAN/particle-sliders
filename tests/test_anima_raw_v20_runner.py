"""Offline CPU unit tests for research/anima_raw_v20/{configs,colab_launch,train_and_render}.py.

Zero GPU usage, zero network calls, zero Colab VM allocations, and zero writes to `/`.
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from research.anima_raw_v20 import colab_launch, configs, train_and_render


# ---------------------------------------------------------------------------
# 1. Experiment Matrix A-H, LR profiles, preflight, and scale tags
# ---------------------------------------------------------------------------


def test_experiment_matrix_has_all_configs_and_invariants():
    expected_ids = [
        "A_baseline_joint2",
        "B_raw_v20_minimal",
        "C_raw_v20_N2048",
        "D_raw_v20_mog",
        "E_raw_v20_z32",
        "F_raw_v20_mog_z32",
        "G_raw_v20_mog_N2048_z32",
        "H1_raw_v20_noprior",
        "H2_raw_v20_sigma015",
        "E2_raw_v20_z64",
        "E3_raw_v20_z32_B4_d36",
    ]
    assert list(configs.EXPERIMENT_MATRIX.keys()) == expected_ids

    for cid, cfg in configs.EXPERIMENT_MATRIX.items():
        assert cfg.preset == configs.DEFAULT_PRESET == "unified_v22"
        assert cfg.ema_decay == 0.0
        assert cfg.total_steps == 2048
        assert cfg.batch_size == (4 if cid == "E3_raw_v20_z32_B4_d36" else 2)
        assert cfg.milestones == (64, 128, 256, 448, 768, 1024, 1536, 2048)
        assert cfg.resolution == 512
        assert cfg.sampling_steps == 10
        assert cfg.cfg == 1.0
        assert cfg.shift == 3.0
        if cid == "A_baseline_joint2":
            assert cfg.formulation == "baseline_joint2"
            assert cfg.noise_sigma == 0.15
            with pytest.raises(ValueError):
                cfg.to_raw_v20_kwargs()
        else:
            assert cfg.formulation == "raw_v20"
            raw_kw = cfg.to_raw_v20_kwargs()
            assert raw_kw["prior_kind"] in ("particles", "mog", "none")
            assert raw_kw["critic_kind"] in ("conv", "mlp")
            assert raw_kw["total_steps"] == 2048
            assert raw_kw["preset"] == cfg.preset

    # Spot-check exact knobs for B..H2
    b = configs.EXPERIMENT_MATRIX["B_raw_v20_minimal"]
    assert (b.prior_kind, b.num_particles, b.z_dim, b.sigma_rel, b.noise_sigma) == ("particles", 256, 4, 0.0, 0.0)
    c = configs.EXPERIMENT_MATRIX["C_raw_v20_N2048"]
    assert (c.prior_kind, c.num_particles, c.z_dim, c.sigma_rel) == ("particles", 2048, 4, 0.0)
    d = configs.EXPERIMENT_MATRIX["D_raw_v20_mog"]
    assert (d.prior_kind, d.num_particles, d.z_dim, d.sigma_rel) == ("mog", 400, 4, 0.025)
    e = configs.EXPERIMENT_MATRIX["E_raw_v20_z32"]
    assert (e.prior_kind, e.num_particles, e.z_dim, e.sigma_rel) == ("particles", 256, 32, 0.0)
    f = configs.EXPERIMENT_MATRIX["F_raw_v20_mog_z32"]
    assert (f.prior_kind, f.num_particles, f.z_dim, f.sigma_rel) == ("mog", 400, 32, 0.025)
    g = configs.EXPERIMENT_MATRIX["G_raw_v20_mog_N2048_z32"]
    assert (g.prior_kind, g.num_particles, g.z_dim, g.sigma_rel) == ("mog", 2048, 32, 0.025)
    h1 = configs.EXPERIMENT_MATRIX["H1_raw_v20_noprior"]
    assert (h1.prior_kind, h1.noise_sigma, h1.particle_samples) == ("none", 0.0, 0)
    h2 = configs.EXPERIMENT_MATRIX["H2_raw_v20_sigma015"]
    assert (h2.prior_kind, h2.num_particles, h2.z_dim, h2.noise_sigma) == ("particles", 256, 4, 0.15)
    e2 = configs.EXPERIMENT_MATRIX["E2_raw_v20_z64"]
    assert (e2.prior_kind, e2.num_particles, e2.z_dim, e2.sigma_rel, e2.batch_size) == ("particles", 256, 64, 0.0, 2)
    e3 = configs.EXPERIMENT_MATRIX["E3_raw_v20_z32_B4_d36"]
    assert (e3.prior_kind, e3.num_particles, e3.z_dim, e3.sigma_rel, e3.batch_size) == ("particles", 256, 32, 0.0, 4)
    assert e3.lr_profile == "tuned_d36"
    assert e3.rates()["g"] == pytest.approx(0.00075)
    assert e3.rates()["d"] == pytest.approx(0.027)
    assert e3.rates()["particle"] == pytest.approx(0.03)


def test_lr_profiles_aliases_and_preflight_overrides():
    cfg_stock = configs.get_experiment_config("A", lr_profile="stock")
    assert cfg_stock.config_id == "A_baseline_joint2"
    rates_stock = cfg_stock.rates()
    assert rates_stock["g"] == pytest.approx(0.014)
    assert rates_stock["d"] == pytest.approx(0.021)
    assert rates_stock["particle"] == pytest.approx(0.0406)

    cfg_tuned = configs.get_experiment_config("A_baseline_joint2", lr_profile="tuned")
    rates_tuned = cfg_tuned.rates()
    assert rates_tuned["g"] == pytest.approx(0.00075)
    assert rates_tuned["d"] == pytest.approx(0.009)
    assert rates_tuned["particle"] == pytest.approx(0.03)

    cfg_pf = configs.get_experiment_config("B", preflight=True, seed=7)
    assert cfg_pf.total_steps == 128
    assert cfg_pf.milestones == (32, 64, 128)
    assert cfg_pf.seed == 7

    with pytest.raises(ValueError, match="<= total_steps"):
        configs.get_experiment_config("B", max_steps=64, milestones="32,64,128")


def test_scale_tag_and_render_relpaths_match_eval_contract():
    expected = {
        0.0: "s0p00",
        0.25: "s0p25",
        0.5: "s0p50",
        0.75: "s0p75",
        1.0: "s1p00",
        1.5: "s1p50",
        2.0: "s2p00",
        3.0: "s3p00",
        -1.0: "sm1p00",
    }
    for val, tag in expected.items():
        assert configs.scale_tag(val) == tag

    assert configs.render_relpath_off("search", "candlelit-dev-00") == "renders/off/search/candlelit-dev-00.png"
    assert configs.render_relpath_off("heldout", "candlelit-test-04") == "renders/off/heldout/candlelit-test-04.png"
    assert (
        configs.render_relpath_on(448, "heldout", 1.5, "candlelit-test-00")
        == "renders/step_000448/heldout/s1p50/candlelit-test-00.png"
    )
    assert (
        configs.render_relpath_on(2048, "heldout", -1.0, "uncanny-dev-04")
        == "renders/step_002048/heldout/sm1p00/uncanny-dev-04.png"
    )
    assert (
        configs.render_relpath_particle(64, "candlelit-test-00", 2)
        == "renders/step_000064/particles/candlelit-test-00/p02.png"
    )

    candle = configs.get_concept_spec("candlelit")
    assert candle.search_ids == ("candlelit-dev-00", "candlelit-dev-01", "candlelit-dev-02", "candlelit-dev-03")
    assert candle.search_seed == 29001
    assert len(candle.heldout_ids) == 8
    assert candle.heldout_seed == 81013
    assert candle.negative_diag_cases == (
        "candlelit-test-00",
        "candlelit-test-01",
        "candlelit-test-04",
        "candlelit-test-05",
    )

    bad = configs.get_concept_spec("bad_intent")
    assert bad.variation == "uncanny"
    assert bad.search_ids == ("uncanny-dev-00", "uncanny-dev-01", "uncanny-dev-02", "uncanny-dev-03")
    assert bad.search_seed == 29001
    assert bad.heldout_ids == tuple(f"uncanny-dev-{i:02d}" for i in range(4, 12))
    assert bad.heldout_seed == 29027
    assert bad.negative_diag_cases == ("uncanny-dev-04", "uncanny-dev-05", "uncanny-dev-08", "uncanny-dev-09")


# ---------------------------------------------------------------------------
# 2. Storage /nvme guard, secret stripping, overlay filter, safe tar extract
# ---------------------------------------------------------------------------


def test_storage_guard_refuses_cramped_root_and_allows_nvme(tmp_path):
    assert configs.DEFAULT_STUDY_ROOT == Path("/nvme/dev/hypergan/runs/anima-unified-v20-study")

    fake_root_dev = SimpleNamespace(st_dev=100)
    fake_nvme_dev = SimpleNamespace(st_dev=200)
    low_usage = SimpleNamespace(free=int(15.0 * (1024**3)))
    ok_usage = SimpleNamespace(free=int(100.0 * (1024**3)))

    # Same device as "/" with 15 GiB free -> MUST refuse
    with pytest.raises(RuntimeError, match="/nvme"):
        configs.validate_storage_path(
            tmp_path / "root-target",
            stat_fn=lambda _p: fake_root_dev,
            disk_usage_fn=lambda _p: low_usage,
        )

    # Same device as "/" with 100 GiB free -> allowed
    out = configs.validate_storage_path(
        tmp_path / "root-plenty",
        stat_fn=lambda _p: fake_root_dev,
        disk_usage_fn=lambda _p: ok_usage,
    )
    assert out == (tmp_path / "root-plenty").resolve()

    # Different device (e.g., /nvme) -> allowed even if free < 30 GiB threshold for "/"
    def _stat_split(p):
        return fake_root_dev if str(p) == "/" else fake_nvme_dev

    out_nvme = configs.validate_storage_path(
        tmp_path / "nvme-target",
        stat_fn=_stat_split,
        disk_usage_fn=lambda _p: low_usage,
    )
    assert out_nvme == (tmp_path / "nvme-target").resolve()

    # Explicit override allowed
    out_override = configs.validate_storage_path(
        tmp_path / "override",
        allow_low_space=True,
        stat_fn=lambda _p: fake_root_dev,
        disk_usage_fn=lambda _p: low_usage,
    )
    assert out_override == (tmp_path / "override").resolve()


def test_secret_stripping_and_local_gpu_hiding(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_secret")
    monkeypatch.setenv("CUSTOM_API_KEY", "xyz")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("SAFE_FLAG", "ok")

    env = colab_launch.sanitized_subprocess_env({"ANIMA_VERIFY_ENVIRONMENT": "0"})
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["SAFE_FLAG"] == "ok"
    assert env["ANIMA_VERIFY_ENVIRONMENT"] == "0"
    for forbidden in ("OPENAI_API_KEY", "HF_TOKEN", "GITHUB_TOKEN", "CUSTOM_API_KEY"):
        assert forbidden not in env

    with pytest.raises(ValueError, match="forbidden secret"):
        colab_launch.sanitized_subprocess_env({"OPENAI_API_KEY": "nope"})


def test_overlay_allowlist_and_secret_exclusion():
    assert colab_launch.is_safe_overlay_path("research/anima_raw_v20/train_and_render.py")
    assert colab_launch.is_safe_overlay_path("packages/particle-sliders-core/src/particle_sliders/raw_v20_game.py")
    assert not colab_launch.is_safe_overlay_path(".openai-key")
    assert not colab_launch.is_safe_overlay_path("research/anima_raw_v20/.env")
    assert not colab_launch.is_safe_overlay_path("research/anima_raw_v20/RAW000064.safetensors")
    assert not colab_launch.is_safe_overlay_path("research/anima_raw_v20/FULL000064.pt")
    assert not colab_launch.is_safe_overlay_path("research/anima_raw_v20/sample.png")
    assert not colab_launch.is_safe_overlay_path("runs/foo/bar.json")
    assert not colab_launch.is_safe_overlay_path("../escape.py")
    assert not colab_launch.is_safe_overlay_path("/etc/passwd")


def test_safe_extract_tarball_accepts_valid_and_rejects_traversal_and_symlinks(tmp_path):
    good_tar = tmp_path / "good.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tf:
        payload = b'{"ok": true}\n'
        info = tarfile.TarInfo("run_meta.json")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    dest = tmp_path / "extracted"
    files = colab_launch.safe_extract_tarball(good_tar, dest)
    assert files == ["run_meta.json"]
    assert json.loads((dest / "run_meta.json").read_text()) == {"ok": True}

    bad_tar = tmp_path / "traversal.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        payload = b"evil"
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="Path traversal"):
        colab_launch.safe_extract_tarball(bad_tar, tmp_path / "bad1")

    sym_tar = tmp_path / "symlink.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ValueError, match="Unsafe archive member"):
        colab_launch.safe_extract_tarball(sym_tar, tmp_path / "bad2")


# ---------------------------------------------------------------------------
# 3. Colab dry-run planning, lifecycle teardown, status & reap
# ---------------------------------------------------------------------------


def test_colab_dry_run_plan_wave1_and_preflight(tmp_path):
    parser = colab_launch.build_parser()
    args = parser.parse_args([
        "--study-root", str(tmp_path / "study"),
        "--allow-low-space",
        "run",
        "--wave", "1",
        "--concept", "candlelit",
        "--gpu", "A100",
        "--workers", "2",
        "--dry-run",
    ])
    units = colab_launch.build_units_from_args(args)
    assert [u.config.config_id for u in units] == ["A_baseline_joint2", "B_raw_v20_minimal"]

    plan = colab_launch.execute_launch(
        colab_launch.REPO_ROOT,
        units,
        study_root=tmp_path / "study",
        workers=2,
        dry_run=True,
        allow_low_space=True,
    )
    assert plan["dry_run"] is True
    assert plan["schema"] == "anima-raw-v20-colab-plan-v1"
    assert len(plan["workers"]) == 2
    assert plan["workers"][0]["gpu"] == "A100"
    assert plan["workers"][0]["config_path"] != plan["workers"][1]["config_path"]
    assert plan["stagger_seconds"] == 10.0
    assert plan["watchdog"]["max_minutes"] == 110
    assert "A100" in plan["bootstrap_preview"]
    boot = plan["bootstrap_preview"]["A100"]
    assert "particlegan" in boot
    assert "anima-particle-sliders" in boot
    assert colab_launch.DEFAULT_ANIMA_SHA in boot
    assert "diffusers" in boot
    assert "raw_v20_game" in boot

    # Preflight plan check
    pf_args = parser.parse_args([
        "run",
        "--configs", "A_baseline_joint2", "B_raw_v20_minimal",
        "--lr-profile", "tuned",
        "--preflight",
        "--gpu", "A100",
    ])
    pf_units = colab_launch.build_units_from_args(pf_args)
    assert all(u.config.total_steps == 128 for u in pf_units)
    assert all(u.config.milestones == (32, 64, 128) for u in pf_units)
    assert all(u.max_train_seeds == 4 for u in pf_units)
    assert all(u.config.lr_profile == "tuned" for u in pf_units)
    argv_b = pf_units[1].build_remote_argv(
        out_dir="/content/runs/b",
        model_dir="/content/anima",
        cache_root="/content/cache",
    )
    assert "--max-steps" in argv_b and "128" in argv_b
    assert "--milestones" in argv_b and "32,64,128" in argv_b
    assert "--max-train-seeds" in argv_b and "4" in argv_b


def test_colab_worker_mocked_lifecycle_and_guaranteed_stop(tmp_path):
    calls: list[list[str]] = []

    def fake_runner(cmd, *, timeout_seconds, stdin_text=None, env=None, log_file=None, capture=False, **kwargs):
        assert env is not None
        assert env.get("CUDA_VISIBLE_DEVICES") == ""
        assert "OPENAI_API_KEY" not in env
        calls.append(list(cmd))
        # Simulate downloading a valid tarball
        if "download" in cmd:
            local_tar = Path(cmd[-1])
            local_tar.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local_tar, "w:gz") as tf:
                payload = b'{"schema": "anima-raw-v20-run-meta-v1"}\n'
                info = tarfile.TarInfo("run_meta.json")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
        return 0, "ok"

    cfg = configs.get_experiment_config("B_raw_v20_minimal", preflight=True)
    unit = colab_launch.AnimaWorkUnit(run_id="B_test_run", config=cfg, concept="candlelit", gpu="A100")
    registry = colab_launch.ActiveSessionRegistry()

    summary = colab_launch.execute_launch(
        colab_launch.REPO_ROOT,
        [unit],
        study_root=tmp_path / "study",
        workers=1,
        stagger_seconds=0.0,
        max_minutes=25,
        dry_run=False,
        allow_low_space=True,
        runner_fn=fake_runner,
        registry=registry,
    )
    assert summary["units_executed"] == 1
    assert summary["worker_errors"] == []
    assert Path(summary["results"][0]["run_dir"], "run_meta.json").is_file()
    subcommands = [c[3] for c in calls if len(c) > 3 and c[0] == "colab"]
    assert "new" in subcommands
    assert "exec" in subcommands
    assert "ssh" in subcommands
    assert "download" in subcommands
    assert subcommands[-1] == "stop"
    assert registry.sessions == {}


def test_colab_status_and_reap_with_isolated_configs(tmp_path):
    study = tmp_path / "study"
    sess_dir = study / "colab_sessions" / "launch-20261215-010203"
    sess_dir.mkdir(parents=True)
    cfg_file = sess_dir / "anima-a100-w0-010203.colab.json"
    cfg_file.write_text(json.dumps({
        "anima-a100-w0-010203": {"name": "anima-a100-w0-010203", "endpoint": "gpu-a100-ep1"}
    }))

    stopped_cmds: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        if cmd[:2] == ["colab", "sessions"]:
            return 0, "[?] gpu-a100-ep1 | A100 | RUNNING\n"
        if cmd[:2] == ["colab", "usage"]:
            return 0, "Current balance: 6447.59 compute units\nActive assignments: 1\n"
        stopped_cmds.append(list(cmd))
        return 0, "stopped"

    st = colab_launch.collect_status(study_root=study, allow_low_space=True, runner_fn=fake_runner)
    assert st["sessions_rc"] == 0
    assert st["isolated_configs_scanned"] == 1
    assert st["isolated_entries"][0]["endpoint"] == "gpu-a100-ep1"

    reaped = colab_launch.reap_sessions(study_root=study, allow_low_space=True, runner_fn=fake_runner)
    assert len(reaped["stopped_isolated"]) == 1
    assert reaped["unmatched_orphans"] == []
    assert any("--config" in c and "stop" in c for c in stopped_cmds)


# ---------------------------------------------------------------------------
# 4. Pixel J0 overcook, inter-particle spread, velocity metrics & output schema
# ---------------------------------------------------------------------------


def test_pixel_overcook_inter_particle_and_velocity_metrics():
    rng = np.random.default_rng(42)
    base = rng.integers(40, 215, size=(64, 64, 3), dtype=np.uint8)
    off_img = Image.fromarray(base, mode="RGB")

    same = train_and_render.compute_pixel_overcook_metrics(off_img, off_img)
    assert same["delta_clip"] == pytest.approx(0.0)
    assert same["hf_ratio"] == pytest.approx(1.0)

    # Clipped + sharpened image -> positive delta_clip and higher HF energy
    fried = np.clip((base.astype(np.float32) - 128.0) * 3.0 + 128.0, 0, 255).astype(np.uint8)
    fried_img = Image.fromarray(fried, mode="RGB")
    over = train_and_render.compute_pixel_overcook_metrics(off_img, fried_img)
    assert over["delta_clip"] > 0.1
    assert over["hf_ratio"] > 1.2

    # Inter-particle spread
    img0 = Image.fromarray(np.full((16, 16, 3), 100, dtype=np.uint8))
    img1 = Image.fromarray(np.full((16, 16, 3), 151, dtype=np.uint8))
    img2 = Image.fromarray(np.full((16, 16, 3), 202, dtype=np.uint8))
    spread = train_and_render.compute_inter_particle_spread({"c0": [img0, img1, img2]})
    assert spread["cases"]["c0"]["num_samples"] == 3
    # Pairwise diffs: 51/255 = 0.2, 102/255 = 0.4, 51/255 = 0.2 -> mean = 0.266667
    assert spread["mean_l1"] == pytest.approx((0.2 + 0.4 + 0.2) / 3.0, abs=1e-4)
    assert spread["mean_rmse"] == pytest.approx((0.2 + 0.4 + 0.2) / 3.0, abs=1e-4)

    # Velocity metrics
    teacher = torch.randn(8, 16, 8, 8)
    perfect = train_and_render.compute_velocity_metrics_from_tensors(teacher, teacher)
    assert perfect["residual_rms"] == pytest.approx(0.0, abs=1e-6)
    assert perfect["edit_cosine"] == pytest.approx(1.0, abs=1e-5)
    assert perfect["edit_gain"] == pytest.approx(1.0, abs=1e-5)
    assert perfect["orthogonal_rms"] == pytest.approx(0.0, abs=1e-6)

    half = train_and_render.compute_velocity_metrics_from_tensors(0.5 * teacher, teacher)
    assert half["edit_cosine"] == pytest.approx(1.0, abs=1e-5)
    assert half["edit_gain"] == pytest.approx(0.5, abs=1e-5)
    assert half["orthogonal_rms"] == pytest.approx(0.0, abs=1e-6)


def test_render_milestone_pass_produces_valid_eval_schema_and_files(tmp_path):
    class FakeMixer:
        def scales(self, _mapping):
            return nullcontext()

    class FakeRuntime:
        device = torch.device("cpu")
        dtype = torch.float32
        mixer = FakeMixer()

        def __init__(self):
            self.active_scale = 0.0
            self.active_particle = -1

        def predict(self, latent, timestep, emb):
            return latent + 0.25 * self.active_scale

        def render(self, prompt, seed, width=512, height=512, steps=10):
            base_val = int((seed % 80) + 60 + 20 * self.active_scale + max(0, self.active_particle) * 15)
            val = max(0, min(255, base_val))
            arr = np.full((16, 16, 3), val, dtype=np.uint8)
            return Image.fromarray(arr, mode="RGB")

    rt = FakeRuntime()
    concept_spec = configs.get_concept_spec("candlelit")
    search_rows = [
        {"id": cid, "neutral": f"neutral {cid}", "positive": f"pos {cid}", "character": f"orig-{i}", "bare": False}
        for i, cid in enumerate(concept_spec.search_ids)
    ]
    heldout_rows = [
        {"id": cid, "neutral": f"neutral {cid}", "positive": f"pos {cid}", "character": f"orig-{i}", "bare": i >= 4}
        for i, cid in enumerate(concept_spec.heldout_ids)
    ]
    cases, _ = train_and_render.select_cases_from_manifests(
        concept_spec, search_rows=search_rows, heldout_rows=heldout_rows
    )

    out_dir = tmp_path / "run_out"
    off_paths = train_and_render.ensure_off_renders(rt, out_dir, cases, resolution=16, steps=10)
    assert len(off_paths["search"]) == 4
    assert len(off_paths["heldout"]) == 8
    assert (out_dir / "renders/off/search/candlelit-dev-00.png").is_file()
    assert (out_dir / "renders/off/heldout/candlelit-test-07.png").is_file()

    # Fake velocity probes
    lat = torch.zeros(1, 16, 1, 4, 4)
    probes = [
        {
            "case_id": "candlelit-test-00",
            "position": 0,
            "timestep": 500.0,
            "latent": lat,
            "neutral_emb": torch.zeros(1, 4, 8),
            "neutral_vel": lat.clone(),
            "positive_vel": lat + 0.25,
        }
    ]

    class _ScaleCtx:
        def __init__(self, scale, particle=-1):
            self.scale = scale
            self.particle = particle

        def __enter__(self):
            rt.active_scale = self.scale
            rt.active_particle = self.particle

        def __exit__(self, *exc):
            rt.active_scale = 0.0
            rt.active_particle = -1

    m64 = train_and_render._render_milestone_pass(
        runtime=rt,
        out_dir=out_dir,
        step=64,
        cases=cases,
        off_paths=off_paths,
        negative_diag_cases=concept_spec.negative_diag_cases,
        particle_sample_cases=concept_spec.particle_sample_cases,
        render_ctx_fn=lambda s: _ScaleCtx(s),
        particle_ctx_fn=lambda k: _ScaleCtx(1.0, particle=k),
        particle_samples=3,
        velocity_probes=probes,
        resolution=16,
        steps=10,
    )

    # Verify exact render paths expected by eval-dev
    assert (out_dir / "renders/step_000064/search/s0p25/candlelit-dev-00.png").is_file()
    assert (out_dir / "renders/step_000064/search/s3p00/candlelit-dev-03.png").is_file()
    assert (out_dir / "renders/step_000064/heldout/s1p00/candlelit-test-00.png").is_file()
    assert (out_dir / "renders/step_000064/heldout/sm1p00/candlelit-test-00.png").is_file()
    assert not (out_dir / "renders/step_000064/heldout/sm1p00/candlelit-test-02.png").exists()
    assert (out_dir / "renders/step_000064/particles/candlelit-test-00/p00.png").is_file()
    assert (out_dir / "renders/step_000064/particles/candlelit-test-01/p02.png").is_file()

    assert m64["velocity"]["edit_cosine"] == pytest.approx(1.0, abs=1e-5)
    assert m64["inter_particle_spread"]["mean_l1"] > 0.0

    cfg = configs.get_experiment_config("B_raw_v20_minimal", max_steps=64, milestones="64")
    run_meta = train_and_render._build_run_meta(
        run_id="B_raw_v20_minimal__candlelit__seed1",
        cfg=cfg,
        concept_spec=concept_spec,
        cases=cases,
        checkpoints={"64": {"raw_path": "checkpoints/RAW000064.safetensors", "raw_sha256": "0" * 64, "z_medoid_index": 3}},
        provenance={
            "particle_sliders_sha": "173af95a",
            "anima_sha": "5d9dfa2f",
            "particlegan_version": "0.18.1",
            "preset": "unified_v20",
            "model_id": configs.ANIMA_MODEL_ID,
            "sampler": configs.ANIMA_SAMPLER_LABEL,
            "teacher_cache_sha256": "a" * 64,
            "gpu_model": "NVIDIA A100-SXM4-40GB",
            "wall_seconds": 12.3,
            "started_at": "2026-12-15T00:00:00Z",
            "finished_at": "2026-12-15T00:00:12Z",
        },
        skip_negative_diag=False,
    )
    assert configs.validate_run_meta(run_meta) == []

    gpu_metrics = train_and_render._build_gpu_metrics("B_raw_v20_minimal__candlelit__seed1", {"64": m64})
    assert configs.validate_gpu_metrics(gpu_metrics) == []

    # Step progress formatting uses engine.py's d_loss / g_loss keys (with fallback)
    line = train_and_render._format_step_progress(
        "B_raw_v20_minimal", 32, 2048, 1234.0, {"d_loss": 0.42, "g_loss": -0.17, "lr_g": 0.014}
    )
    assert "d_loss=0.42" in line
    assert "g_loss=-0.17" in line
    assert "lr_g=0.014" in line
    assert "None" not in line


def test_colab_per_worker_gpu_list_fallback_and_atomic_teacher_cache(tmp_path):
    # 1. Per-worker --gpu list preserves order and round-robins across units
    parser = colab_launch.build_parser()
    args = parser.parse_args([
        "--study-root", str(tmp_path / "study"),
        "--allow-low-space",
        "run",
        "--wave", "1",
        "--concept", "candlelit",
        "--gpu", "A100,H100",
        "--fallback-gpu", "G4,L4",
        "--workers", "2",
        "--dry-run",
    ])
    units = colab_launch.build_units_from_args(args)
    assert [u.gpu for u in units] == ["A100", "H100"]

    plan = colab_launch.execute_launch(
        colab_launch.REPO_ROOT,
        units,
        study_root=tmp_path / "study",
        workers=2,
        fallback_gpus=colab_launch.parse_gpu_list(args.fallback_gpu, allow_empty=True),
        dry_run=True,
        allow_low_space=True,
    )
    assert [w["gpu"] for w in plan["workers"]] == ["A100", "H100"]
    assert plan["fallback_gpus"] == ["G4", "L4"]
    assert plan["workers"][0]["fallback_gpus"] == ["G4", "L4"]

    # 2. Automatic fallback on 412 allocation refusal + atomic teacher-cache download
    import threading
    claim_lock = threading.Lock()
    a100_claimed = False
    boot_barrier = threading.Barrier(2, timeout=5.0)
    download_targets: list[Path] = []

    def fake_runner(cmd, *, timeout_seconds, stdin_text=None, env=None, log_file=None, capture=False, **kwargs):
        nonlocal a100_claimed
        if len(cmd) >= 4 and cmd[0] == "colab" and cmd[3] == "new":
            gpu_idx = cmd.index("--gpu") + 1
            tier = cmd[gpu_idx]
            if tier == "A100":
                with claim_lock:
                    if not a100_claimed:
                        a100_claimed = True
                        return 0, "READY A100"
                return 1, "[colab] Allocation refused (precondition failed)"
            if tier == "H100":
                return 0, "READY H100"
            return 1, "unexpected tier"
        if len(cmd) >= 4 and cmd[0] == "colab" and cmd[3] == "ssh" and "Bootstrap complete" in cmd[-1]:
            # Wait until both workers (A100 + fallback H100) are warm before pulling work units
            boot_barrier.wait()
        if "download" in cmd:
            local_tar = Path(cmd[-1])
            with claim_lock:
                download_targets.append(local_tar)
            local_tar.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local_tar, "w:gz") as tf:
                payload = b'{"schema": "anima-raw-v20-run-meta-v1"}\n'
                info = tarfile.TarInfo("run_meta.json")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
        return 0, "ok"

    cfg_a = configs.get_experiment_config("A_baseline_joint2", preflight=True)
    cfg_b = configs.get_experiment_config("B_raw_v20_minimal", preflight=True)
    live_units = [
        colab_launch.AnimaWorkUnit(
            run_id="A_fb_run", config=cfg_a, concept="candlelit", gpu="A100",
            max_train_seeds=4, save_teacher_cache_tar=True,
        ),
        colab_launch.AnimaWorkUnit(
            run_id="B_fb_run", config=cfg_b, concept="candlelit", gpu="A100",
            max_train_seeds=None, save_teacher_cache_tar=True,
        ),
    ]
    registry = colab_launch.ActiveSessionRegistry()
    summary = colab_launch.execute_launch(
        colab_launch.REPO_ROOT,
        live_units,
        study_root=tmp_path / "study_live",
        workers=2,
        fallback_gpus=["H100", "G4", "L4"],
        stagger_seconds=0.0,
        boot_retry_sleep=0.0,
        max_minutes=25,
        dry_run=False,
        allow_low_space=True,
        runner_fn=fake_runner,
        registry=registry,
    )
    assert summary["units_executed"] == 2
    assert summary["worker_errors"] == []
    assert registry.sessions == {}

    actual_gpus = sorted(r["gpu"] for r in summary["results"])
    assert actual_gpus == ["A100", "H100"]
    assert all(r["requested_gpu"] == "A100" for r in summary["results"])

    # Verify atomic teacher-cache naming & zero leftover temp files
    cache_dir = (tmp_path / "study_live" / "teacher_caches").resolve()
    assert (cache_dir / "candlelit_seeds4.tar.gz").is_file()
    assert (cache_dir / "candlelit.tar.gz").is_file()
    leftover_tmps = list(cache_dir.glob("*.tmp"))
    assert leftover_tmps == []
    # Verify downloads wrote to worker-unique .tmp paths before atomic os.replace()
    cache_dl_targets = [p for p in download_targets if p.parent == cache_dir]
    assert len(cache_dl_targets) == 2
    assert all(p.name.endswith(".tmp") for p in cache_dl_targets)
    assert len({p.name for p in cache_dl_targets}) == 2


def test_scaled_stock_lr_profiles_inline_spec_and_preflight_full_seeds(tmp_path):
    # 1. stock_01x and stock_02x preserve exact native unified_v20 ratios
    c01 = configs.get_experiment_config("B_raw_v20_minimal", lr_profile="stock_01x")
    assert c01.lr_profile == "stock_01x"
    assert c01.rates()["g"] == pytest.approx(0.0014)
    assert c01.rates()["d"] == pytest.approx(0.0021)
    assert c01.rates()["particle"] == pytest.approx(0.00406)

    c02 = configs.get_experiment_config("B", lr_profile="stock_02x")
    assert c02.lr_profile == "stock_02x"
    assert c02.rates()["g"] == pytest.approx(0.0028)
    assert c02.rates()["d"] == pytest.approx(0.0042)
    assert c02.rates()["particle"] == pytest.approx(0.00812)

    assert configs.parse_config_spec("B_raw_v20_minimal@stock_01x") == ("B_raw_v20_minimal", "stock_01x")
    assert configs.parse_config_spec("B@stock_02x") == ("B_raw_v20_minimal", "stock_02x")
    assert configs.parse_config_spec("A") == ("A_baseline_joint2", None)
    with pytest.raises(ValueError, match="Unknown lr_profile"):
        configs.parse_config_spec("B@bogus")

    # 2. Inline @lr_profile specs produce non-colliding run_ids, forward --lr-profile,
    #    and --max-train-seeds 0 overrides --preflight's 4-seed default to full (None)
    parser = colab_launch.build_parser()
    args = parser.parse_args([
        "--study-root", str(tmp_path / "study"),
        "--allow-low-space",
        "run",
        "--configs", "B_raw_v20_minimal@stock_01x", "B_raw_v20_minimal@stock_02x",
        "--concept", "candlelit",
        "--preflight",
        "--max-train-seeds", "0",
        "--save-teacher-cache-tar",
        "--gpu", "L4,L4",
        "--workers", "2",
        "--max-minutes", "75",
    ])
    units = colab_launch.build_units_from_args(args)
    assert len(units) == 2
    assert units[0].run_id == "B_raw_v20_minimal__candlelit__seed1__lr-stock_01x__preflight"
    assert units[1].run_id == "B_raw_v20_minimal__candlelit__seed1__lr-stock_02x__preflight"
    assert units[0].run_id != units[1].run_id
    assert [u.config.lr_profile for u in units] == ["stock_01x", "stock_02x"]
    assert all(u.max_train_seeds is None for u in units)
    assert all(u.gpu == "L4" for u in units)

    # Verify remote argv forwards exact --lr-profile (not downgraded to stock!) and omits --max-train-seeds
    argv0 = units[0].build_remote_argv(out_dir="/content/runs/u0", model_dir="/content/anima", cache_root="/content/cache")
    argv1 = units[1].build_remote_argv(out_dir="/content/runs/u1", model_dir="/content/anima", cache_root="/content/cache")
    assert argv0[argv0.index("--lr-profile") + 1] == "stock_01x"
    assert argv1[argv1.index("--lr-profile") + 1] == "stock_02x"
    assert "--max-train-seeds" not in argv0
    assert "--max-train-seeds" not in argv1

    # Verify train_and_render.py parser accepts stock_01x and stock_02x directly
    tr_args = train_and_render.build_parser().parse_args(argv0[3:])
    assert tr_args.lr_profile == "stock_01x"
    assert tr_args.max_train_seeds is None

    # Verify teacher_cache_tar_path saves to canonical full candlelit.tar.gz when max_train_seeds is None
    assert colab_launch.teacher_cache_tar_path(tmp_path / "study", "candlelit", units[0].max_train_seeds).name == "candlelit.tar.gz"


def test_large_file_ssh_streaming_upload_boot_retries_and_tar_compat(tmp_path):
    assert colab_launch.DEFAULT_BOOT_TIMEOUT == 240
    assert colab_launch.DEFAULT_BOOT_RETRIES == 3
    assert colab_launch.LARGE_UPLOAD_THRESHOLD_BYTES == 16 * 1024 * 1024

    # 1. Execute the real build_ssh_upload_command locally via run_with_hard_timeout(stdin_file=...)
    #    with arbitrary binary bytes (NULs, CR/LF, high bytes) to prove zero corruption.
    src_bin = tmp_path / "payload.bin"
    raw_bytes = bytes(range(256)) * 1024  # 256 KiB binary stream
    src_bin.write_bytes(raw_bytes)
    expected_sha = colab_launch._file_sha256(src_bin)

    dst_ok = tmp_path / "remote_dir" / "teacher-cache.tar.gz"
    cmd_ok = colab_launch.build_ssh_upload_command(
        str(dst_ok),
        expected_bytes=len(raw_bytes),
        expected_sha256=expected_sha,
    )
    rc_ok, out_ok = colab_launch.run_with_hard_timeout(
        ["bash", "-lc", cmd_ok],
        timeout_seconds=30,
        stdin_file=src_bin,
        capture=True,
    )
    assert rc_ok == 0, out_ok
    assert dst_ok.read_bytes() == raw_bytes
    assert list(dst_ok.parent.glob(".upload.*")) == []

    # 2. Checksum mismatch must fail closed (rc=42) and remove partial temp file
    dst_bad = tmp_path / "remote_dir" / "corrupt.tar"
    cmd_bad = colab_launch.build_ssh_upload_command(
        str(dst_bad),
        expected_bytes=len(raw_bytes),
        expected_sha256="0" * 64,
    )
    rc_bad, out_bad = colab_launch.run_with_hard_timeout(
        ["bash", "-lc", cmd_bad],
        timeout_seconds=30,
        stdin_file=src_bin,
        capture=True,
    )
    assert rc_bad == 42, out_bad
    assert not dst_bad.exists()
    assert list(dst_bad.parent.glob(".upload.*")) == []

    # 3. Verify worker upload routing: <= threshold uses `colab upload`, > threshold uses `colab ssh` + stdin_file
    small_file = tmp_path / "small.bin"
    small_file.write_bytes(b"small")
    large_file = tmp_path / "large.tar.gz"
    large_file.write_bytes(b"x" * 2048)

    recorded: list[tuple[list[str], dict]] = []
    boot_calls = 0

    def fake_runner(cmd, **kwargs):
        nonlocal boot_calls
        recorded.append((list(cmd), dict(kwargs)))
        if len(cmd) >= 4 and cmd[3] == "new":
            boot_calls += 1
            # Fail first 2 boot attempts with timeout rc=124, succeed on 3rd retry
            if boot_calls < 3:
                return 124, "[timeout]"
            return 0, "READY"
        return 0, "ok"

    worker = colab_launch.AnimaColabWorker(
        worker_name="anima-a100-w0-test",
        gpu="A100",
        session_dir=tmp_path / "sess",
        study_root=tmp_path / "study",
        repo_url=colab_launch.DEFAULT_REPO_URL,
        anima_repo_url=colab_launch.DEFAULT_ANIMA_REPO_URL,
        anima_sha=colab_launch.DEFAULT_ANIMA_SHA,
        branch_sync={"sha": "deadbeef" * 5},
        hypergan_pin=colab_launch.DEFAULT_HYPERGAN_PIN,
        boot_retry_sleep=0.0,
        large_upload_threshold_bytes=1024,
        runner_fn=fake_runner,
        registry=colab_launch.ActiveSessionRegistry(),
    )
    worker.start()
    try:
        assert boot_calls == 3

        rc_s, _ = worker._upload_file(small_file, "/content/small.bin", timeout=60, label="Small upload")
        assert rc_s == 0
        small_cmd, small_kw = recorded[-1]
        assert small_cmd[3] == "upload"
        assert "stdin_file" not in small_kw

        rc_l, _ = worker._upload_file(large_file, "/content/teacher-cache.tar.gz", timeout=120, label="Large upload")
        assert rc_l == 0
        large_cmd, large_kw = recorded[-1]
        assert large_cmd[3] == "ssh"
        assert large_kw.get("stdin_file") == large_file.resolve()
        assert large_kw.get("timeout_seconds", 0) >= colab_launch.LARGE_UPLOAD_TIMEOUT_SECONDS
        assert colab_launch._file_sha256(large_file) in large_cmd[-1]
    finally:
        worker.stop()

    # 4. Verify run script uses fast pigz -1 / gzip -1 for packing and `tar -xf` for .tar & .tar.gz extraction,
    #    and never touches /content/anima_job.done prematurely inside the unit script.
    cfg = configs.get_experiment_config("B_raw_v20_minimal", preflight=True)
    unit = colab_launch.AnimaWorkUnit(
        run_id="B_tar_test",
        config=cfg,
        concept="candlelit",
        gpu="L4",
        teacher_cache_tar=str(large_file),
        save_teacher_cache_tar=True,
    )
    script = colab_launch.build_unit_run_script(
        unit,
        tar_remote="/content/out.tar.gz",
        cache_tar_remote_out="/content/teacher-cache-candlelit.tar.gz",
    )
    assert "tar -xf" in script
    assert "pigz -1" in script
    assert "gzip -1" in script
    assert "/content/teacher-cache-candlelit.tar.gz" in script
    assert "touch /content/anima_heartbeat /content/anima_job.done" not in script
    assert "touch /content/anima_job.done" not in script

    # Verify GNU tar -xf extracts both .tar and .tar.gz archives cleanly on Linux
    for mode, suffix in (("w", ".tar"), ("w:gz", ".tar.gz")):
        arch = tmp_path / f"sample{suffix}"
        with tarfile.open(arch, mode) as tf:
            data = b"hello-cache"
            info = tarfile.TarInfo("candlelit-full/index.json")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        dest = tmp_path / f"extract_{suffix.replace('.', '_')}"
        dest.mkdir()
        rc_t, out_t = colab_launch.run_with_hard_timeout(
            ["tar", "-xf", str(arch), "-C", str(dest)],
            timeout_seconds=15,
            capture=True,
        )
        assert rc_t == 0, out_t
        assert (dest / "candlelit-full" / "index.json").read_bytes() == b"hello-cache"


def test_large_file_ssh_streaming_download_verification_and_watchdog_fix(tmp_path):
    # 1. Real binary streaming via run_with_hard_timeout(stdout_file=...) with stderr chatter
    src_bin = tmp_path / "remote_cache.tar.gz"
    raw_bytes = bytes(range(256)) * 1024  # 256 KiB arbitrary binary bytes (NULs, CRLF, high bytes)
    src_bin.write_bytes(raw_bytes)
    expected_sha = colab_launch._file_sha256(src_bin)

    stat_rc, stat_out = colab_launch.run_with_hard_timeout(
        ["bash", "-lc", colab_launch.build_ssh_stat_command(str(src_bin))],
        timeout_seconds=15,
        capture=True,
    )
    assert stat_rc == 0, stat_out
    assert colab_launch.parse_ssh_stat_output(stat_out) == (len(raw_bytes), expected_sha)

    dst_bin = tmp_path / "local_dl" / "cache.tar.gz"
    dl_cmd = f"echo '[colab] stderr notice' >&2; {colab_launch.build_ssh_download_command(str(src_bin))}"
    dl_rc, dl_err = colab_launch.run_with_hard_timeout(
        ["bash", "-lc", dl_cmd],
        timeout_seconds=30,
        stdout_file=dst_bin,
        capture=True,
    )
    assert dl_rc == 0, dl_err
    assert "[colab] stderr notice" in dl_err
    assert dst_bin.read_bytes() == raw_bytes

    # 2. Worker _download_file routing (<= threshold uses colab download, > threshold uses ssh stdout_file)
    #    plus fail-closed mismatch handling and stop() touching /content/anima_job.done only on shutdown
    small_payload = b"small-payload"
    small_sha = hashlib.sha256(small_payload).hexdigest()
    large_payload = bytes(range(256)) * 16  # 4096 B > threshold 1024 B
    large_sha = hashlib.sha256(large_payload).hexdigest()

    recorded: list[tuple[list[str], dict]] = []
    corrupt_mode = False

    def fake_runner(cmd, **kwargs):
        recorded.append((list(cmd), dict(kwargs)))
        if len(cmd) >= 4 and cmd[3] == "ssh":
            remote_cmd = cmd[-1]
            if "STAT_OK" in remote_cmd:
                if "/content/small.bin" in remote_cmd:
                    return 0, f"STAT_OK {len(small_payload)} {small_sha}\n"
                if "/content/large.tar.gz" in remote_cmd:
                    return 0, f"STAT_OK {len(large_payload)} {large_sha}\n"
                if "/content/bad.tar.gz" in remote_cmd:
                    return 0, f"STAT_OK {len(large_payload)} {large_sha}\n"
            if "stdout_file" in kwargs:
                out_p = Path(kwargs["stdout_file"])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(b"corrupted!" if corrupt_mode else large_payload)
                return 0, ""
        if len(cmd) >= 4 and cmd[3] == "download":
            out_p = Path(cmd[-1])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(small_payload)
            return 0, "ok"
        return 0, "ok"

    worker = colab_launch.AnimaColabWorker(
        worker_name="anima-l4-w0-dltest",
        gpu="L4",
        session_dir=tmp_path / "sess",
        study_root=tmp_path / "study",
        repo_url=colab_launch.DEFAULT_REPO_URL,
        anima_repo_url=colab_launch.DEFAULT_ANIMA_REPO_URL,
        anima_sha=colab_launch.DEFAULT_ANIMA_SHA,
        branch_sync={"sha": "deadbeef" * 5},
        hypergan_pin=colab_launch.DEFAULT_HYPERGAN_PIN,
        boot_retry_sleep=0.0,
        transport_retry_backoff=0.0,
        large_upload_threshold_bytes=1024,
        runner_fn=fake_runner,
        registry=colab_launch.ActiveSessionRegistry(),
    )
    worker.start()
    try:
        # Small download -> colab download + SHA-256 verified + atomic replace
        small_dest = tmp_path / "out" / "small.bin"
        rc_s, _ = worker._download_file("/content/small.bin", small_dest, timeout=60, label="Small DL")
        assert rc_s == 0
        assert small_dest.read_bytes() == small_payload
        assert recorded[-1][0][3] == "download"
        assert list(small_dest.parent.glob("*.tmp")) == []

        # Large download -> colab ssh + stdout_file + timeout >= 1800 + SHA-256 verified + atomic replace
        large_dest = tmp_path / "out" / "large.tar.gz"
        rc_l, _ = worker._download_file("/content/large.tar.gz", large_dest, timeout=120, label="Large DL")
        assert rc_l == 0
        assert large_dest.read_bytes() == large_payload
        last_cmd, last_kw = recorded[-1]
        assert last_cmd[3] == "ssh"
        assert "stdout_file" in last_kw
        assert last_kw["timeout_seconds"] >= colab_launch.LARGE_UPLOAD_TIMEOUT_SECONDS
        assert list(large_dest.parent.glob("*.tmp")) == []

        # Checksum mismatch -> fail closed (rc=42), destination absent, zero leftover .tmp files
        corrupt_mode = True
        bad_dest = tmp_path / "out" / "bad.tar.gz"
        rc_b, out_b = worker._download_file("/content/bad.tar.gz", bad_dest, timeout=120, label="Corrupt DL")
        assert rc_b == 42
        assert "verification failed" in out_b
        assert not bad_dest.exists()
        assert list(bad_dest.parent.glob("*.tmp")) == []
    finally:
        worker.stop()

    # Shutdown touched /content/anima_job.done right before `colab stop`
    stop_cmds = [c for c, _ in recorded[-2:]]
    assert stop_cmds[0][3] == "ssh" and "touch /content/anima_job.done" in stop_cmds[0][-1]
    assert stop_cmds[1][3] == "stop"


def test_pg020_unified_v22_preset_forwarding_comma_configs_and_bootstrap(tmp_path):
    # 1. Config preset override & forwarding in to_raw_v20_kwargs()
    cfg_v22 = configs.get_experiment_config("B_raw_v20_minimal", lr_profile="tuned", preset="unified_v22")
    assert cfg_v22.preset == "unified_v22"
    assert cfg_v22.to_raw_v20_kwargs()["preset"] == "unified_v22"

    cfg_v21 = configs.get_experiment_config("B_raw_v20_minimal", lr_profile="tuned", preset="unified_v21")
    assert cfg_v21.preset == "unified_v21"
    assert cfg_v21.to_raw_v20_kwargs()["preset"] == "unified_v21"

    cfg_v20 = configs.get_experiment_config("B_raw_v20_minimal", lr_profile="tuned", preset="unified_v20")
    assert cfg_v20.preset == "unified_v20"
    assert cfg_v20.to_raw_v20_kwargs()["preset"] == "unified_v20"

    with pytest.raises(ValueError, match="Unknown preset"):
        configs.get_experiment_config("B_raw_v20_minimal", preset="unified_v99")

    # 2. Comma-separated --configs + --preset unified_v22 + --suffix v22 in colab_launch
    parser = colab_launch.build_parser()
    args = parser.parse_args([
        "--study-root", str(tmp_path / "study"),
        "--allow-low-space",
        "run",
        "--configs", "B_raw_v20_minimal,A_baseline_joint2",
        "--concept", "candlelit",
        "--lr-profile", "tuned",
        "--preset", "unified_v22",
        "--suffix", "v22",
        "--gpu", "H100,A100",
        "--fallback-gpu", "A100,L4,G4",
        "--workers", "2",
        "--max-minutes", "220",
        "--dry-run",
    ])
    units = colab_launch.build_units_from_args(args)
    assert [u.config.config_id for u in units] == ["B_raw_v20_minimal", "A_baseline_joint2"]
    assert [u.config.preset for u in units] == ["unified_v22", "unified_v22"]
    assert [u.gpu for u in units] == ["H100", "A100"]
    assert units[0].run_id == "B_raw_v20_minimal__candlelit__seed1__lr-tuned__v22"
    assert units[1].run_id == "A_baseline_joint2__candlelit__seed1__lr-tuned__v22"

    for unit in units:
        argv = unit.build_remote_argv(
            out_dir=f"/content/runs/{unit.run_id}",
            model_dir="/content/anima",
            cache_root="/content/cache",
        )
        assert argv[argv.index("--preset") + 1] == "unified_v22"
        parsed = train_and_render.build_parser().parse_args(argv[3:])
        assert parsed.preset == "unified_v22"

    # 3. Bootstrap asserts ParticleGAN 0.20.1 and HyperGAN 2.10.1 pin matches pyproject.toml
    assert "c667a8eb5d4be43484be6c519d378f53c1d8f1ac" in colab_launch.DEFAULT_HYPERGAN_PIN
    assert colab_launch.resolve_hypergan_pin(colab_launch.REPO_ROOT) == colab_launch.DEFAULT_HYPERGAN_PIN
    plan = colab_launch.execute_launch(
        colab_launch.REPO_ROOT,
        units,
        study_root=tmp_path / "study",
        workers=2,
        dry_run=True,
        allow_low_space=True,
    )
    for gpu in ("H100", "A100"):
        boot = plan["bootstrap_preview"][gpu]
        assert "pg_ver == '0.20.1'" in boot
        assert "pg_ver == '0.19.0'" not in boot
        assert "c667a8eb5d4be43484be6c519d378f53c1d8f1ac" in boot


def test_extract_engine_diagnostics_and_fresh_trainer_preset_shim(tmp_path):
    rec = SimpleNamespace(_step_scale=0.875, p_mem=0.12, ema_rt=0.34)
    fake_game = SimpleNamespace(opt_d=SimpleNamespace(record=rec))

    diag_v22 = train_and_render._extract_engine_diagnostics(
        {"unified_v22_step_scale": 0.95, "unified_v22_ell": 0.52},
        fake_game,
    )
    assert diag_v22 == {"step_scale": 0.95, "p_mem": 0.12, "ema_rt": 0.34}

    diag_v21 = train_and_render._extract_engine_diagnostics(
        {"unified_v21_step_scale": 0.91, "unified_v21_ell": 0.5},
        fake_game,
    )
    assert diag_v21 == {"step_scale": 0.91, "p_mem": 0.12, "ema_rt": 0.34}

    diag_v20 = train_and_render._extract_engine_diagnostics(
        {"unified_v20_step_scale": 0.15, "unified_v20_ell": 0.4},
        fake_game,
    )
    assert diag_v20 == {"step_scale": 0.15, "p_mem": 0.12, "ema_rt": 0.34}

    line = train_and_render._format_step_progress(
        "B_raw_v20_minimal", 32, 2048, 120.0, {"d_loss": 0.5, "g_loss": 0.2, "lr_g": 0.00075, **diag_v22}
    )
    assert "step_scale=0.95" in line
    assert "p_mem=0.12" in line

    # Verify _patch_fresh_trainer_preset_guard handles exact 5d9dfa2f FreshTrainer.__init__ guards idempotently
    import importlib.util

    fake_mod_path = tmp_path / "fake_ls_training.py"
    fake_mod_path.write_text(
        """
ARCHITECTURES = ()
JOINT = "joint"
JOINT2 = "joint2"

class Joint2Game:
    def __init__(self, backend, rows, critic, **kwargs):
        self.kwargs = kwargs

class FreshTrainer:
    def __init__(self, preset='unified_v20', architecture='joint2', sigma=0.15, response_scale=1.0):
        fork = None
        joint = architecture == JOINT
        joint2 = architecture == JOINT2
        batch_size = 2
        seed = 1
        total_steps = 8
        learning_rates = {}
        self.backend = None
        rows = None
        critic = None
        self.adapter = type("A", (), {"particles": None})()
        if preset not in ('unified_v20', "empf", "bispf_optimized"):
            raise ValueError("unsupported Anima training preset")
        if architecture is not None:
            if (not (joint or joint2) and architecture not in ARCHITECTURES) or preset != "unified_v20" or fork is not None:
                raise ValueError("Image architecture requires fresh or resumed unified_v20")
            if joint2:
                from particle_sliders.joint2 import PRESET as JOINT2_PRESET, RESPONSE_SCALE, SIGMA
                if (preset, sigma, response_scale) != (JOINT2_PRESET, SIGMA, RESPONSE_SCALE):
                    raise ValueError("particle-joint2-r16-v1 requires unified_v20, sigma 0.15 and response scale 1")
            if joint2:
                self.game = Joint2Game(self.backend, rows, critic,
                    particles=self.adapter.particles, preset=preset, optimizer_dense_profile='recipe',
                    response_domain='continuous_field', batch_size=batch_size, seed=seed,
                    total_steps=total_steps, response_scale=response_scale, sigma=sigma,
                    sampling='balanced', recipe_overrides=learning_rates)
""".lstrip(),
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("fake_ls_training", fake_mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Pre-patch: unified_v22 fails with ValueError
    with pytest.raises(ValueError, match="unsupported Anima training preset"):
        mod.FreshTrainer(preset="unified_v22")

    train_and_render._patch_fresh_trainer_preset_guard(mod)
    train_and_render._patch_fresh_trainer_preset_guard(mod)  # idempotent

    t22 = mod.FreshTrainer(preset="unified_v22")
    assert t22.game.kwargs["preset"] == "unified_v22"
    assert t22.game.kwargs["boundary_mode"] == "strict"

    t21 = mod.FreshTrainer(preset="unified_v21")
    assert t21.game.kwargs["preset"] == "unified_v21"
    assert t21.game.kwargs["boundary_mode"] == "upstream_settlement"

    t20 = mod.FreshTrainer(preset="unified_v20")
    assert t20.game.kwargs["preset"] == "unified_v20"
    assert t20.game.kwargs["boundary_mode"] == "upstream_settlement"
