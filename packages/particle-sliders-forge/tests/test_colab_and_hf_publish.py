"""Mocked unit & integration tests for HF publishing, Static Space deploy, and 2-GPU Colab runner."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import REPO_ROOT, make_minimal_receipt
from particle_sliders_forge.artifacts import ArtifactError, ArtifactStore
from particle_sliders_forge.compiler import compile_repo, validate_repo
from particle_sliders_forge.hf_publish import (
    DEFAULT_DATASET_REPO,
    DEFAULT_SPACE_REPO,
    build_hf_dataset_bundle,
    publish_to_hf,
    validate_static_space_dir,
    verify_http_url,
)
from particle_sliders_forge.schemas import atomic_write_json, require_valid_document


def _load_ops_module(rel_path: str, name: str):
    mod_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeHttpResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None


class _FakeHfApi:
    def __init__(self, dataset_rev: str = "b" * 40, space_rev: str = "c" * 40) -> None:
        self.dataset_rev = dataset_rev
        self.space_rev = space_rev
        self.created_repos: list[dict[str, Any]] = []
        self.commits: list[dict[str, Any]] = []
        self.uploaded_folders: list[dict[str, Any]] = []
        self.remote_files: dict[str, bytes] = {}

    def create_repo(self, **kwargs: Any) -> SimpleNamespace:
        self.created_repos.append(dict(kwargs))
        return SimpleNamespace(repo_id=kwargs["repo_id"])

    def create_commit(self, *, repo_id: str, repo_type: str, operations: list[Any], commit_message: str) -> SimpleNamespace:
        paths: list[str] = []
        for op in operations:
            path_in_repo = op["path_in_repo"] if isinstance(op, dict) else op.path_in_repo
            src = op["path_or_fileobj"] if isinstance(op, dict) else op.path_or_fileobj
            paths.append(path_in_repo)
            self.remote_files[f"https://huggingface.co/datasets/{repo_id}/resolve/{self.dataset_rev}/{path_in_repo}"] = (
                Path(src).read_bytes()
            )
        self.commits.append({
            "repo_id": repo_id,
            "repo_type": repo_type,
            "paths": paths,
            "commit_message": commit_message,
        })
        return SimpleNamespace(oid=self.dataset_rev, commit_url=f"https://huggingface.co/datasets/{repo_id}/commit/{self.dataset_rev}")

    def upload_folder(self, *, folder_path: str, repo_id: str, repo_type: str, commit_message: str, ignore_patterns: list[str]) -> SimpleNamespace:
        self.uploaded_folders.append({
            "folder_path": folder_path,
            "repo_id": repo_id,
            "repo_type": repo_type,
            "commit_message": commit_message,
            "ignore_patterns": ignore_patterns,
        })
        for fpath in Path(folder_path).rglob("*"):
            if fpath.is_file() and fpath.name not in {"deploy.py"} and "__pycache__" not in fpath.parts:
                rel = fpath.relative_to(folder_path).as_posix()
                self.remote_files[f"https://huggingface.co/spaces/{repo_id}/raw/main/{rel}"] = fpath.read_bytes()
        return SimpleNamespace(oid=self.space_rev, commit_url=f"https://huggingface.co/spaces/{repo_id}/commit/{self.space_rev}")


# ---------------------------------------------------------------------------
# HF Dataset & Static Space tests
# ---------------------------------------------------------------------------


def test_hf_bundle_staging_tables_cas_and_stdlib_fallback(temp_forge_repo: Path, tmp_path: Path, monkeypatch) -> None:
    # Seed a receipt referencing a verified CAS blob
    cas_root = tmp_path / "cas"
    store = ArtifactStore(root=cas_root)
    blob_rec = store.put_bytes(b"verified-raw-adapter-payload")
    rec = make_minimal_receipt(attempt_id="att_with_cas_blob")
    rec["artifacts"] = {"adapter_raw": blob_rec.to_dict()}
    atomic_write_json(temp_forge_repo / "research/evidence/receipts/att_with_cas_blob.json", rec)

    stage_default = tmp_path / "stage_default"
    bundle = build_hf_dataset_bundle(temp_forge_repo, stage_default, include_cas=True, cas_root=cas_root)
    assert bundle["dataset_repo"] == DEFAULT_DATASET_REPO
    assert bundle["space_repo"] == DEFAULT_SPACE_REPO
    assert "data/leaderboard.json" in bundle["files"]
    assert "README.md" in bundle["files"]
    assert "data/tables-manifest.json" in bundle["files"]
    cas_key = f"cas/sha256/{blob_rec.sha256[:2]}/{blob_rec.sha256}"
    assert cas_key in bundle["cas_staged"]
    assert (stage_default / cas_key).read_bytes() == b"verified-raw-adapter-payload"

    ext = bundle["tabular_format"]
    assert ext in {"parquet", "jsonl"}
    for table in ("leaderboard", "readouts", "receipts", "capabilities"):
        assert f"data/{table}.{ext}" in bundle["files"]
        assert (stage_default / f"data/{table}.{ext}").is_file()

    # Verify Dataset Card YAML configs match table extension
    card = (stage_default / "README.md").read_text(encoding="utf-8")
    assert "configs:" in card and f"path: data/leaderboard.{ext}" in card
    assert f"path: data/capabilities.{ext}" in card

    # Explicitly test pure stdlib JSONL fallback even when pyarrow is installed
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    stage_stdlib = tmp_path / "stage_stdlib"
    bundle_stdlib = build_hf_dataset_bundle(temp_forge_repo, stage_stdlib, include_cas=False)
    assert bundle_stdlib["tabular_format"] == "jsonl"
    assert bundle_stdlib["pyarrow_available"] is False
    assert (stage_stdlib / "data" / "leaderboard.jsonl").is_file()
    with pytest.raises(RuntimeError, match="pyarrow is required"):
        build_hf_dataset_bundle(temp_forge_repo, tmp_path / "stage_req_pq", require_parquet=True)

    # Corrupt local CAS blob must fail closed
    cas_file = store.cas_path(blob_rec.sha256)
    cas_file.write_bytes(b"corrupted")
    with pytest.raises(ArtifactError, match="CORRUPT"):
        build_hf_dataset_bundle(temp_forge_repo, tmp_path / "stage_corrupt", include_cas=True, cas_root=cas_root)


def test_hf_publish_mocked_live_writes_valid_receipt_and_verifies_http(temp_forge_repo: Path, tmp_path: Path) -> None:
    api = _FakeHfApi()

    def fake_urlopen(req, timeout=20.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        assert url in api.remote_files, f"unexpected URL {url}"
        return _FakeHttpResponse(api.remote_files[url], status=200)

    receipt = publish_to_hf(
        temp_forge_repo,
        dry_run=False,
        include_cas=False,
        deploy_space=True,
        space_dir=REPO_ROOT / "ops" / "hf_space",
        verify_live=True,
        api=api,
        urlopen_fn=fake_urlopen,
    )
    require_valid_document(receipt, expected_schema="psf-publication-v1")
    assert receipt["hf_revision"] == "b" * 40
    assert receipt["verified_urls"]["data/leaderboard.json"]["verified"] is True
    assert receipt["space_deployment"]["commit_oid"] == "c" * 40
    assert len(receipt["space_deployment"]["verified_urls"]) == 4

    # Both dataset and static space repos created idempotently
    repo_types = {(r["repo_id"], r["repo_type"]) for r in api.created_repos}
    assert (DEFAULT_DATASET_REPO, "dataset") in repo_types
    assert (DEFAULT_SPACE_REPO, "space") in repo_types

    # Local receipt committed into research/evidence/publications/inventory-latest.json passes strict validate & bloat-check!
    inv_path = temp_forge_repo / "research" / "evidence" / "publications" / "inventory-latest.json"
    assert inv_path.is_file()
    val = validate_repo(temp_forge_repo, strict=True, bloat_check=True)
    assert val["ok"] is True, val["errors"]
    assert val["counts"]["publications"] == 1
    assert compile_repo(temp_forge_repo, check_only=True, rebuild_recall_index=False)["ok"] is True

    # HTTP verification fails closed on content mismatch
    with pytest.raises(RuntimeError, match="HTTP verification failed"):
        verify_http_url(
            "https://example.invalid/leaderboard.json",
            expected_sha256="0" * 64,
            urlopen_fn=lambda _r, timeout=20.0: _FakeHttpResponse(b"tampered", status=200),
        )


def test_static_space_validation_and_deploy_script(tmp_path: Path) -> None:
    deploy_mod = _load_ops_module("ops/hf_space/deploy.py", "ops_hf_space_deploy")
    fm, files = validate_static_space_dir(REPO_ROOT / "ops" / "hf_space")
    assert fm["sdk"] == "static"
    rel_paths = {f["path"] for f in files}
    assert {"README.md", "index.html", "app.js", "styles.css"}.issubset(rel_paths)
    assert "deploy.py" not in rel_paths

    dry = deploy_mod.deploy_space(dry_run=True)
    assert dry["dry_run"] is True and dry["space_id"] == DEFAULT_SPACE_REPO

    api = _FakeHfApi()
    live = deploy_mod.deploy_space(
        dry_run=False,
        api=api,
        urlopen_fn=lambda req, timeout=20.0: _FakeHttpResponse(api.remote_files[req.full_url]),
    )
    assert live["commit_oid"] == "c" * 40
    assert len(live["verified_urls"]) == 4

    # Reject non-static sdk
    bad_space = tmp_path / "bad_space"
    shutil.copytree(REPO_ROOT / "ops" / "hf_space", bad_space)
    readme = (bad_space / "README.md").read_text(encoding="utf-8").replace("sdk: static", "sdk: gradio")
    (bad_space / "README.md").write_text(readme, encoding="utf-8")
    with pytest.raises(ValueError, match="sdk='static'"):
        validate_static_space_dir(bad_space)


def test_ops_hf_publish_cli_dry_run(temp_forge_repo: Path, tmp_path: Path) -> None:
    shutil.copytree(REPO_ROOT / "ops" / "hf_space", temp_forge_repo / "ops" / "hf_space")
    stage = tmp_path / "cli_stage"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "ops" / "hf_publish.py"),
            "--repo-root", str(temp_forge_repo),
            "--dry-run",
            "--deploy-space",
            "--staging-dir", str(stage),
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    doc = json.loads(proc.stdout)
    assert doc["schema"] == "psf-publication-v1" and doc["dry_run"] is True
    assert doc["space_deployment"]["file_count"] >= 4
    assert doc["space_deployment"]["source_dir"] == "ops/hf_space"
    assert not doc["space_deployment"]["source_dir"].startswith("/")
    assert (stage / "data" / "leaderboard.json").is_file()


# ---------------------------------------------------------------------------
# Production 2-GPU Colab Runner tests (100% mocked, zero live Colab calls)
# ---------------------------------------------------------------------------


def test_colab_hard_timeout_kills_hung_process_group() -> None:
    cr = _load_ops_module("ops/colab_runner.py", "ops_colab_runner")
    rc_ok, out_ok = cr.run_with_hard_timeout([sys.executable, "-c", "print('pong')"], timeout_seconds=5, capture=True)
    assert rc_ok == 0 and "pong" in out_ok

    rc_to, out_to = cr.run_with_hard_timeout(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout_seconds=0.3,
        kill_grace=0.2,
        capture=True,
    )
    assert rc_to == 124 and "Hard-killing hung command" in out_to


def test_colab_secret_stripping_and_overlay_exclusions(tmp_path: Path, monkeypatch) -> None:
    cr = _load_ops_module("ops/colab_runner.py", "ops_colab_runner")
    monkeypatch.setenv("HF_TOKEN", "hf_dummy_never_propagate")
    monkeypatch.setenv("OPENAI_API_KEY", "sk_dummy_never_propagate")
    monkeypatch.setenv("NANOGPT_API_KEY", "ng_dummy_never_propagate")

    clean_env = cr.sanitized_subprocess_env()
    assert "HF_TOKEN" not in clean_env
    assert "OPENAI_API_KEY" not in clean_env
    assert "NANOGPT_API_KEY" not in clean_env
    assert clean_env["CUDA_VISIBLE_DEVICES"] == ""

    # Unit spec with secret env var fails closed
    bad_spec = tmp_path / "bad_units.json"
    bad_spec.write_text(json.dumps([{"unit_id": "u1", "command": ["echo", "hi"], "env": {"HF_TOKEN": "nope"}}]), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden secret env var"):
        cr.load_work_units(bad_spec)

    # Overlay path safety rules
    assert cr.is_safe_overlay_path("packages/particle-sliders-forge/src/particle_sliders_forge/hf_publish.py")
    assert cr.is_safe_overlay_path("ops/colab_runner.py")
    assert not cr.is_safe_overlay_path(".env")
    assert not cr.is_safe_overlay_path("packages/particle-sliders-forge/hf_token.txt")
    assert not cr.is_safe_overlay_path("packages/particle-sliders-core/weights.safetensors")
    assert not cr.is_safe_overlay_path("runs/forge/output.json")
    assert not cr.is_safe_overlay_path("packages/particle-sliders-forge/__pycache__/x.pyc")


def test_colab_prepare_branch_bundle_and_bootstrap_script(tmp_path: Path) -> None:
    cr = _load_ops_module("ops/colab_runner.py", "ops_colab_runner")
    # Build a tiny local git repo with origin/develop + 1 unpushed commit + 1 allowed dirty file + 1 forbidden file
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True)
    git("init", "-b", "develop")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (repo / "ops").mkdir()
    (repo / "ops" / "base.py").write_text("x = 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "base")
    base_sha = git("rev-parse", "HEAD").stdout.strip()
    git("update-ref", "refs/remotes/origin/develop", base_sha)

    # Unpushed branch commit
    (repo / "ops" / "feature.py").write_text("y = 2\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "unpushed feature")

    # Dirty allowed code file + dirty forbidden secret/weight files
    (repo / "ops" / "dirty_ok.py").write_text("z = 3\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / "ops" / "bad.safetensors").write_bytes(b"weights")

    run_dir = tmp_path / "run_dir"
    sync = cr.prepare_branch_bundle(repo, run_dir)
    assert sync["pushed"] is False
    assert sync["bundle_path"] and Path(sync["bundle_path"]).is_file()
    assert sync["overlay_path"] and Path(sync["overlay_path"]).is_file()
    assert sync["dirty_file_count"] == 1
    assert sync["skipped_dirty_count"] == 2
    with tarfile.open(sync["overlay_path"], "r:gz") as tf:
        assert tf.getnames() == ["ops/dirty_ok.py"]

    # Verify bootstrap script contents against actual repo hypergan pin
    pin = cr.resolve_hypergan_pin(REPO_ROOT)
    assert pin == cr.DEFAULT_HYPERGAN_PIN
    script = cr.build_bootstrap_script(repo_url=cr.DEFAULT_REPO_URL, sha=sync["sha"], hypergan_pin=pin, require_cuda=True)
    assert "https://github.com/HyperGAN/particle-sliders.git" in script
    assert "torch>=2.13,<3" in script
    assert "--no-deps --require-hashes -r packages/particle-sliders-core/requirements-engine.txt" in script
    assert "assert pg_ver == '0.19.1'" in script
    assert "packages/particle-slider-merging" in script
    assert "packages/particle-sliders-core" in script
    assert "packages/particle-sliders-vibe" in script
    assert "packages/particle-sliders-forge" in script
    assert "TBE_RUNTIME_ADDR" in cr.WATCHDOG_ARM_PY
    assert "/unassign" in cr.WATCHDOG_ARM_PY


def test_colab_safe_tar_ingest_and_fail_closed_rejections(temp_forge_repo: Path, tmp_path: Path) -> None:
    cr = _load_ops_module("ops/colab_runner.py", "ops_colab_runner")
    cas_root = tmp_path / "cas"
    blob_bytes = b"unit-adapter-bytes-001"
    blob_sha = hashlib.sha256(blob_bytes).hexdigest()
    rec = make_minimal_receipt(attempt_id="att_colab_u0")
    rec["artifacts"] = {"adapter_raw": {"path": "adapter.bin", "bytes": len(blob_bytes), "sha256": blob_sha}}

    good_tar = tmp_path / "good.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tf:
        rec_bytes = json.dumps(rec).encode("utf-8")
        ti = tarfile.TarInfo("receipts/core_architecture/att_colab_u0.json")
        ti.size = len(rec_bytes)
        tf.addfile(ti, io.BytesIO(rec_bytes))

        bi = tarfile.TarInfo("blobs/adapter.bin")
        bi.size = len(blob_bytes)
        tf.addfile(bi, io.BytesIO(blob_bytes))

    ing = cr.ingest_unit_tarball(temp_forge_repo, good_tar, cas_root=cas_root)
    assert len(ing["receipts_ingested"]) == 1
    assert (temp_forge_repo / "research/evidence/receipts/core_architecture/att_colab_u0.json").is_file()
    assert len(ing["blobs_ingested"]) == 1
    assert ArtifactStore(root=cas_root).inspect(blob_sha)["status"] == "PRESENT"

    # Reject path traversal
    trav_tar = tmp_path / "trav.tar.gz"
    with tarfile.open(trav_tar, "w:gz") as tf:
        ti = tarfile.TarInfo("receipts/../../escape.json")
        ti.size = 2
        tf.addfile(ti, io.BytesIO(b"{}"))
    with pytest.raises(ValueError, match="Path traversal"):
        cr.ingest_unit_tarball(temp_forge_repo, trav_tar, cas_root=cas_root)

    # Reject symlink
    sym_tar = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        ti = tarfile.TarInfo("receipts/link.json")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ValueError, match="Unsafe archive member"):
        cr.ingest_unit_tarball(temp_forge_repo, sym_tar, cas_root=cas_root)

    # Reject invalid psf-receipt-v1
    bad_rec_tar = tmp_path / "bad_rec.tar.gz"
    with tarfile.open(bad_rec_tar, "w:gz") as tf:
        raw = b'{"schema":"psf-receipt-v1","attempt_id":"broken"}'
        ti = tarfile.TarInfo("receipts/broken.json")
        ti.size = len(raw)
        tf.addfile(ti, io.BytesIO(raw))
    with pytest.raises(ValueError, match="Invalid psf-receipt-v1"):
        cr.ingest_unit_tarball(temp_forge_repo, bad_rec_tar, cas_root=cas_root)


def test_colab_2gpu_parallel_mocked_dispatch_retry_teardown_and_reap(temp_forge_repo: Path, tmp_path: Path) -> None:
    cr = _load_ops_module("ops/colab_runner.py", "ops_colab_runner")

    units_spec = tmp_path / "units.json"
    units_spec.write_text(
        json.dumps({
            "units": [
                {"unit_id": "seed0", "command": ["python3", "-c", "print(0)"]},
                {"unit_id": "seed1", "command": ["python3", "-c", "print(1)"]},
            ]
        }),
        encoding="utf-8",
    )
    units = cr.load_work_units(units_spec, default_gpu="L4")
    assert len(units) == 2 and all(u.gpu == "L4" for u in units)

    # 1. Dry-run via CLI verifies 2-worker L4 allocation with zero live calls
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "ops" / "colab_runner.py"),
            "--repo-root", str(REPO_ROOT),
            "run",
            "--units", str(units_spec),
            "--workers", "2",
            "--gpu", "L4",
            "--dry-run",
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["dry_run"] is True and len(plan["workers"]) == 2
    assert all(w["gpu"] == "L4" for w in plan["workers"])
    assert plan["watchdog"] == {"max_minutes": 90, "idle_grace_minutes": 10, "stall_minutes": 25}

    # 2. Mocked 2-worker parallel execution with download rc=124 retry & guaranteed stop
    calls: list[list[str]] = []
    dl_attempts: dict[str, int] = {}
    registry = cr.ActiveSessionRegistry()
    run_dir = tmp_path / "colab_run"
    cas_root = tmp_path / "cas"

    def fake_runner(cmd: list[str], **_kwargs: Any) -> tuple[int, str]:
        calls.append(list(cmd))
        if "download" in cmd:
            local_tar = Path(cmd[-1])
            uid = local_tar.name.removeprefix("out-").removesuffix(".tar.gz")
            dl_attempts[uid] = dl_attempts.get(uid, 0) + 1
            if uid == "seed0" and dl_attempts[uid] == 1:
                return 124, "transient timeout"
            rec = make_minimal_receipt(attempt_id=f"att_{uid}")
            with tarfile.open(local_tar, "w:gz") as tf:
                raw = json.dumps(rec).encode("utf-8")
                ti = tarfile.TarInfo(f"receipts/att_{uid}.json")
                ti.size = len(raw)
                tf.addfile(ti, io.BytesIO(raw))
            return 0, "downloaded"
        return 0, "ok"

    # Patch time.sleep inside colab_runner for instant mocked tests
    orig_sleep = cr.time.sleep
    cr.time.sleep = lambda _s: None
    try:
        summary = cr.execute_work_units(
            REPO_ROOT,
            units,
            workers=2,
            stagger_seconds=0.0,
            run_dir=run_dir,
            cas_root=cas_root,
            receipts_dir=temp_forge_repo / "research/evidence/receipts",
            dry_run=False,
            runner_fn=fake_runner,
            registry=registry,
        )
    finally:
        cr.time.sleep = orig_sleep

    assert summary["units_executed"] == 2
    assert len(summary["workers_used"]) == 2
    assert dl_attempts["seed0"] == 2  # Verified 1 retry on rc=124!
    assert len(registry.sessions) == 0  # All workers cleaned up!
    stop_cmds = [c for c in calls if "stop" in c]
    assert len(stop_cmds) == 2
    assert (temp_forge_repo / "research/evidence/receipts/att_seed0.json").is_file()
    assert (temp_forge_repo / "research/evidence/receipts/att_seed1.json").is_file()

    # 3. Reap inspects both default sessions and isolated worker configs
    runs_root = tmp_path / "runs_root"
    iso_dir = runs_root / "run-20261212-120000"
    iso_dir.mkdir(parents=True)
    iso_cfg = iso_dir / "psf-l4-w0.colab.json"
    iso_cfg.write_text(json.dumps({"psf-l4-w0": {"name": "psf-l4-w0", "endpoint": "m-s-iso1"}}), encoding="utf-8")
    stale_cfg = iso_dir / "psf-l4-stale.colab.json"
    stale_cfg.write_text(json.dumps({"psf-l4-stale": {"name": "psf-l4-stale", "endpoint": "m-s-gone"}}), encoding="utf-8")

    reap_cmds: list[list[str]] = []

    def fake_reap_runner(cmd: list[str], **_kwargs: Any) -> tuple[int, str]:
        reap_cmds.append(list(cmd))
        if cmd[:2] == ["colab", "sessions"]:
            return 0, "[def-sess] m-s-def1 | Hardware: L4\n[?] m-s-iso1 | Hardware: L4\n"
        return 0, "Session stopped"

    reap_res = cr.reap_sessions(tmp_path, runs_dir=runs_root, runner_fn=fake_reap_runner, backoff_seconds=0.0)
    assert reap_res["stopped_default"] == ["def-sess"]
    assert len(reap_res["stopped_isolated"]) == 1 and reap_res["stopped_isolated"][0]["session"] == "psf-l4-w0"
    assert reap_res["skipped_stale"] == 1
    assert reap_res["unmatched_orphans"] == []


def test_colab_boot_retries_default_and_412_fail_fast(tmp_path: Path) -> None:
    cr = _load_ops_module("ops/colab_runner.py", "ops_colab_runner")
    assert cr.DEFAULT_BOOT_RETRIES == 1

    # Even if boot_retries=3, HTTP 412 / Allocation refused fails fast on attempt 1 with COLAB_CLI_ASSIGN_RETRIES=0
    new_calls: list[tuple[list[str], str | None]] = []

    def fake_412_runner(cmd: list[str], **kwargs: Any) -> tuple[int, str]:
        env = kwargs.get("env") or {}
        if "new" in cmd:
            new_calls.append((list(cmd), env.get("COLAB_CLI_ASSIGN_RETRIES")))
            return 1, "[colab] Allocation refused (precondition failed). TooManyAssignmentsError"
        return 0, "ok"

    worker = cr.ColabWorker(
        worker_name="psf-g4-w0-test412",
        gpu="G4",
        run_dir=tmp_path / "run_412",
        repo_root=REPO_ROOT,
        repo_url=cr.DEFAULT_REPO_URL,
        branch_sync={"sha": "0" * 40, "pushed": True, "bundle_path": None, "overlay_path": None},
        hypergan_pin=cr.DEFAULT_HYPERGAN_PIN,
        boot_retries=3,
        runner_fn=fake_412_runner,
        registry=cr.ActiveSessionRegistry(),
    )
    orig_sleep = cr.time.sleep
    cr.time.sleep = lambda _s: None
    try:
        with pytest.raises(RuntimeError, match="colab new failed"):
            worker.start()
    finally:
        cr.time.sleep = orig_sleep

    assert len(new_calls) == 1
    assert new_calls[0][1] == "0"
    assert "failing fast with zero inner retries" in worker.log.read_text(encoding="utf-8")
