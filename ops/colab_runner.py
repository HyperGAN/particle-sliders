#!/usr/bin/env python3
"""Production 2-GPU Google Colab runner for particle-sliders Forge workloads.

Ported from ParticleGAN/ops/colab_forge.py's battle-tested transport & safety core:
1. Two-layer teardown: local `ActiveSessionRegistry` + `try/finally` + SIGINT/SIGTERM/atexit
   stops every worker immediately; detached VM-side `/content/watchdog.py` calls
   `POST http://$TBE_RUNTIME_ADDR/unassign` on max-minutes (90m), idle-grace (10m),
   or log-stall (25m) limits if the local host disconnects.
2. Hard OS process-group timeouts (`SIGTERM -> SIGKILL`, rc=124) around every `colab`
   CLI call so hung `google-colab-cli` websocket threads never leak a GPU.
3. Per-worker isolated `--config <run_dir>/<worker>.colab.json` + staggered launches
   (`--workers 2`, `--gpu L4`, `--stagger-seconds 10`, `--boot-timeout 150`).
4. Zero secret egress: strips HF/OpenAI/NanoGPT keys from subprocess env and strictly
   excludes secrets, caches, checkpoints, and runs from branch bundles & overlays.
5. Fail-closed safe-tar ingest verifying `psf-receipt-v1` schemas and storing artifact
   blobs into local `ArtifactStore` CAS.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import queue as stdlib_queue
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
FORGE_SRC = REPO_ROOT / "packages" / "particle-sliders-forge" / "src"
if str(FORGE_SRC) not in sys.path:
    sys.path.insert(0, str(FORGE_SRC))

from particle_sliders_forge.artifacts import ArtifactStore  # noqa: E402
from particle_sliders_forge.schemas import (  # noqa: E402
    atomic_write_json,
    parse_sha256_ref,
    sha256_canonical,
    validate_document,
)

# Conservative CU/hr and VRAM reference estimates for dry-run planning only.
# Live Colab pricing and hardware (e.g. G4 = RTX PRO 6000 Blackwell 96 GB ~7-11 CU/hr,
# H100 ~18 CU/hr, A100 ~5.3-6.8 CU/hr, L4 ~2.73 CU/hr) vary dynamically;
# use `colab usage` (`GET /tun/m/ccu-info`) as the live source of truth (see AGENTS.md).
COLAB_GPU_SPECS: dict[str, dict[str, Any]] = {
    "cpu": {"cuda_model": None, "vram_gb": 0.0, "vram_mb": 0, "cu_per_hr": 0.07, "colab_flag": None},
    "T4": {"cuda_model": "Tesla T4", "vram_gb": 15.6, "vram_mb": 15360, "cu_per_hr": 1.15, "colab_flag": "T4"},
    "L4": {"cuda_model": "NVIDIA L4", "vram_gb": 23.7, "vram_mb": 23034, "cu_per_hr": 1.94, "colab_flag": "L4"},
    "G4": {"cuda_model": "NVIDIA G4", "vram_gb": 24.0, "vram_mb": 24576, "cu_per_hr": 3.00, "colab_flag": "G4"},
    "A100": {"cuda_model": "NVIDIA A100-SXM4-40GB", "vram_gb": 40.0, "vram_mb": 40960, "cu_per_hr": 6.80, "colab_flag": "A100"},
    "H100": {"cuda_model": "NVIDIA H100 80GB HBM3", "vram_gb": 80.0, "vram_mb": 81920, "cu_per_hr": 12.00, "colab_flag": "H100"},
}

DEFAULT_REPO_URL = "https://github.com/HyperGAN/particle-sliders.git"
DEFAULT_HYPERGAN_PIN = (
    "hypergan[components] @ git+https://github.com/HyperGAN/HyperGAN.git"
    "@8eba0e15a5c0865b8d8fdf603ef35edb8756f279"
)
EDITABLE_PACKAGES = (
    "packages/particle-slider-merging",
    "packages/particle-sliders-core",
    "packages/particle-sliders-vibe",
    "packages/particle-sliders-forge",
)

DEFAULT_WORKERS = 2
DEFAULT_GPU = "L4"
DEFAULT_STAGGER_SECONDS = 10.0
DEFAULT_BOOT_TIMEOUT = 150
DEFAULT_BOOT_RETRIES = 1
DEFAULT_MAX_MINUTES = 90
DEFAULT_IDLE_GRACE_MINUTES = 10
DEFAULT_STALL_MINUTES = 25
TRANSIENT_TRANSPORT_RETRY_RCS = frozenset({124})
DEFAULT_TRANSPORT_RETRIES = 1
DEFAULT_TRANSPORT_RETRY_BACKOFF_SECONDS = 3.0
DEFAULT_REAP_MAX_RUNS = 50
DEFAULT_REAP_STOP_TIMEOUT_SECONDS = 30.0

UNIT_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
FORBIDDEN_ENV_EXACT = frozenset({
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "OPENAI_API_KEY",
    "NANOGPT_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
})
FORBIDDEN_ENV_TOKENS = ("TOKEN", "SECRET", "API_KEY", "PASSWORD", "CREDENTIAL", "PRIVATE_KEY")

OVERLAY_ALLOWED_PREFIXES = (
    "packages/",
    "research/registry/",
    "research/probes/",
    "research/selections/",
    "research/toys/",
    "ops/",
    "slider_pipeline/",
    "slider_selection/",
    "eval/",
    "scripts/",
    "pyproject.toml",
    "pytest.ini",
)
OVERLAY_FORBIDDEN_PARTS = frozenset({
    "__pycache__",
    ".cache",
    ".venv",
    ".git",
    "runs",
    "worktrees",
    "models",
    ".pytest_cache",
})
OVERLAY_FORBIDDEN_SUFFIXES = frozenset({
    ".pt", ".pth", ".safetensors", ".ckpt", ".bin", ".sqlite", ".sqlite3", ".db",
    ".pem", ".key", ".env", ".pyc", ".pyo", ".wav", ".mp4", ".png", ".jpg", ".jpeg",
})
OVERLAY_SECRET_SUBSTRINGS = ("token", "secret", "openai-key", ".env", "credential")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def default_runs_root() -> Path:
    env = os.environ.get("SLIDER_FORGE_COLAB_RUNS", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".cache" / "slider-forge" / "colab-runs").resolve()


def normalize_gpu(gpu: str) -> str:
    raw = gpu.strip()
    if raw.lower() == "cpu":
        return "cpu"
    upper = raw.upper()
    if upper not in COLAB_GPU_SPECS:
        raise ValueError(f"Unsupported --gpu {gpu!r}; choose from cpu, T4, L4, G4, A100, H100")
    return upper


def _is_forbidden_env_key(key: str) -> bool:
    upper = key.strip().upper()
    if upper in FORBIDDEN_ENV_EXACT:
        return True
    return any(tok in upper for tok in FORBIDDEN_ENV_TOKENS)


def _is_allocation_refusal(output: str) -> bool:
    """Detect HTTP 412 / TooManyAssignmentsError allocation refusals for immediate fail-fast."""
    low = output.lower()
    return (
        "allocation refused" in low
        or "precondition failed" in low
        or "http 412" in low
        or "412 precondition" in low
        or "toomanyassignments" in low
    )


def sanitized_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of os.environ with all local API/HF secrets stripped and local GPUs hidden."""
    env = {k: v for k, v in os.environ.items() if not _is_forbidden_env_key(k)}
    env["CUDA_VISIBLE_DEVICES"] = ""
    if extra:
        for k, v in extra.items():
            if _is_forbidden_env_key(k):
                raise ValueError(f"Refusing to propagate forbidden secret env var {k!r} to Colab")
            env[k] = str(v)
    return env


def run_with_hard_timeout(
    cmd: list[str],
    *,
    timeout_seconds: float,
    kill_grace: float = 10.0,
    stdin_text: str | None = None,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    log_file: Path | None = None,
    capture: bool = False,
) -> tuple[int, str]:
    """Run a subprocess in its own OS process group with guaranteed SIGTERM -> SIGKILL timeout.

    Prevents hung `google-colab-cli` websocket threads from wedging workers or leaking GPUs.
    """
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    chunks: list[str] = []
    log_handle = log_file.open("a", encoding="utf-8") if log_file else None
    writer_lock = threading.Lock()

    def _kill_group(sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            if capture:
                chunks.append(line)
            if log_handle is not None:
                with writer_lock:
                    log_handle.write(line)
                    log_handle.flush()

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    try:
        if stdin_text is not None and proc.stdin is not None:
            try:
                proc.stdin.write(stdin_text)
                proc.stdin.close()
            except BrokenPipeError:
                pass
        try:
            rc = proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            msg = f"[{utc_stamp()}] [timeout] Hard-killing hung command after {timeout_seconds}s: {' '.join(cmd[:6])}\n"
            if capture:
                chunks.append(msg)
            if log_handle is not None:
                with writer_lock:
                    log_handle.write(msg)
                    log_handle.flush()
            _kill_group(signal.SIGTERM)
            try:
                proc.wait(timeout=kill_grace)
            except subprocess.TimeoutExpired:
                _kill_group(signal.SIGKILL)
                proc.wait(timeout=5)
            rc = 124
    finally:
        reader_thread.join(timeout=2.0)
        if log_handle is not None:
            log_handle.close()
    return rc, "".join(chunks)


# ---------------------------------------------------------------------------
# Branch bundle & worktree overlay (strict secret / cache / run exclusion)
# ---------------------------------------------------------------------------


def _git_head(root: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _git_is_pushed(root: Path, sha: str) -> bool:
    proc = subprocess.run(
        ["git", "branch", "-r", "--contains", sha],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


def is_safe_overlay_path(rel_posix: str) -> bool:
    """Allow only code/config paths and strictly reject secrets, caches, runs, and weights."""
    if not rel_posix or rel_posix.startswith("/") or "\\" in rel_posix:
        return False
    parts = PurePosixPath(rel_posix).parts
    if any(p in {"", ".", ".."} or p in OVERLAY_FORBIDDEN_PARTS for p in parts):
        return False
    lower = rel_posix.lower()
    if any(sub in lower for sub in OVERLAY_SECRET_SUBSTRINGS):
        return False
    suffix = Path(rel_posix).suffix.lower()
    if suffix in OVERLAY_FORBIDDEN_SUFFIXES:
        return False
    return any(rel_posix == p or rel_posix.startswith(p) for p in OVERLAY_ALLOWED_PREFIXES)


def prepare_branch_bundle(root: Path, run_dir: Path) -> dict[str, Any]:
    """Pack `merge-base(origin/develop, HEAD)..HEAD` and safe dirty code/config overlay."""
    root = Path(root).resolve()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    head = _git_head(root)
    pushed = _git_is_pushed(root, head)
    bundle_path: Path | None = None
    overlay_path: Path | None = None

    if not pushed:
        base_proc = subprocess.run(
            ["git", "merge-base", "origin/develop", "HEAD"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
        base_ref = base_proc.stdout.strip() if base_proc.returncode == 0 and base_proc.stdout.strip() else None
        bundle_path = run_dir / "branch.bundle"
        rev_range = f"{base_ref}..HEAD" if base_ref else "HEAD"
        subprocess.run(
            ["git", "bundle", "create", str(bundle_path), rev_range, "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
        )

    status_out = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        text=True,
    )
    dirty_files: list[str] = []
    skipped_files: list[str] = []
    for line in status_out.splitlines():
        if len(line) < 4:
            continue
        rel = line[3:].strip().strip('"')
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip().strip('"')
        full = root / rel
        if not full.is_file() or full.is_symlink():
            continue
        if is_safe_overlay_path(rel):
            dirty_files.append(rel)
        else:
            skipped_files.append(rel)

    if dirty_files:
        overlay_path = run_dir / "worktree-overlay.tar.gz"
        with tarfile.open(overlay_path, "w:gz") as tf:
            for rel in sorted(set(dirty_files)):
                tf.add(root / rel, arcname=rel)

    return {
        "sha": head,
        "pushed": pushed,
        "bundle_path": str(bundle_path) if bundle_path else None,
        "overlay_path": str(overlay_path) if overlay_path else None,
        "dirty_file_count": len(dirty_files),
        "skipped_dirty_count": len(skipped_files),
    }


def resolve_hypergan_pin(repo_root: Path) -> str:
    """Extract the pinned `hypergan[components] @ git+...` requirement from core pyproject.toml."""
    pyproject = Path(repo_root) / "packages" / "particle-sliders-core" / "pyproject.toml"
    if pyproject.is_file():
        text = pyproject.read_text(encoding="utf-8")
        match = re.search(r'"(hypergan\[components\]\s*@\s*[^"]+)"', text)
        if match:
            return match.group(1)
    return DEFAULT_HYPERGAN_PIN


# ---------------------------------------------------------------------------
# Work units specification
# ---------------------------------------------------------------------------


@dataclass
class WorkUnit:
    unit_id: str
    command: list[str]
    gpu: str = DEFAULT_GPU
    timeout_seconds: int = 1800
    receipt_paths: list[str] = field(default_factory=list)
    artifact_paths: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "command": list(self.command),
            "gpu": self.gpu,
            "timeout_seconds": self.timeout_seconds,
            "receipt_paths": list(self.receipt_paths),
            "artifact_paths": list(self.artifact_paths),
            "env": dict(self.env),
            "metadata": dict(self.metadata),
        }


def load_work_units(spec_path: str | Path, *, default_gpu: str = DEFAULT_GPU) -> list[WorkUnit]:
    """Load and validate a JSON units spec file (list of units or `{'units': [...]}`)."""
    path = Path(spec_path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("units") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"Units spec {path} must be a non-empty list or object with 'units' list")

    base_gpu = normalize_gpu(default_gpu)
    units: list[WorkUnit] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise ValueError(f"units[{idx}] must be an object")
        uid = str(entry.get("unit_id") or "").strip()
        if not UNIT_ID_RE.fullmatch(uid):
            raise ValueError(f"units[{idx}].unit_id invalid: {uid!r} (must match {UNIT_ID_RE.pattern})")
        if uid in seen_ids:
            raise ValueError(f"Duplicate unit_id {uid!r}")
        seen_ids.add(uid)

        cmd = entry.get("command") if "command" in entry else entry.get("argv")
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) and x for x in cmd):
            raise ValueError(f"units[{idx}] ({uid}): 'command' must be non-empty list of strings")

        unit_gpu = normalize_gpu(str(entry.get("gpu") or base_gpu))
        timeout_s = int(entry.get("timeout_seconds") or 1800)
        if timeout_s <= 0:
            raise ValueError(f"units[{idx}] ({uid}): timeout_seconds must be > 0")

        raw_env = entry.get("env") or {}
        if not isinstance(raw_env, dict):
            raise ValueError(f"units[{idx}] ({uid}): env must be an object")
        clean_env: dict[str, str] = {}
        for k, v in raw_env.items():
            ks = str(k)
            if _is_forbidden_env_key(ks):
                raise ValueError(f"units[{idx}] ({uid}): forbidden secret env var {ks!r}")
            clean_env[ks] = str(v)

        receipt_paths = [str(p) for p in (entry.get("receipt_paths") or [])]
        artifact_paths = [str(p) for p in (entry.get("artifact_paths") or [])]
        meta = dict(entry.get("metadata") or {}) if isinstance(entry.get("metadata"), dict) else {}

        units.append(
            WorkUnit(
                unit_id=uid,
                command=list(cmd),
                gpu=unit_gpu,
                timeout_seconds=timeout_s,
                receipt_paths=receipt_paths,
                artifact_paths=artifact_paths,
                env=clean_env,
                metadata=meta,
            )
        )
    return units


# ---------------------------------------------------------------------------
# VM-side crash-proof watchdog, ActiveSessionRegistry, and warm Colab worker
# ---------------------------------------------------------------------------


WATCHDOG_ARM_PY = textwrap.dedent(
    """
    import os, subprocess, sys, textwrap
    addr = os.environ.get("TBE_RUNTIME_ADDR")
    if not addr:
        raise RuntimeError("TBE_RUNTIME_ADDR missing in Colab kernel environment")
    max_s = int(os.environ.get("CF_MAX_SECONDS", "5400"))
    grace_s = int(os.environ.get("CF_IDLE_GRACE_SECONDS", "600"))
    stall_s = int(os.environ.get("CF_STALL_SECONDS", "1500"))
    watchdog_code = textwrap.dedent('''
        import os, sys, time, urllib.request
        addr, max_s, grace_s, stall_s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        t0 = time.monotonic()
        logf = "/content/watchdog.log"
        hb_file = "/content/forge_heartbeat"
        done_file = "/content/forge_job.done"
        job_log = "/content/forge_job.log"
        def log(msg):
            with open(logf, "a") as f:
                f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}\\n")
        def unassign(reason):
            log(f"TRIGGERING UNASSIGN: {reason}")
            try:
                req = urllib.request.Request(f"http://{addr}/unassign", method="POST")
                with urllib.request.urlopen(req, timeout=15) as r:
                    log(f"unassign HTTP {r.status}")
            except Exception as e:
                log(f"unassign error: {e!r}")
            sys.exit(0)
        with open(hb_file, "w") as f:
            f.write(str(time.time()))
        log(f"Watchdog armed: addr={addr} max={max_s}s grace={grace_s}s stall={stall_s}s")
        while True:
            time.sleep(15)
            now_mono = time.monotonic()
            now_wall = time.time()
            if now_mono - t0 > max_s:
                unassign(f"max wall-clock {max_s}s exceeded")
            if os.path.exists(done_file):
                age = now_wall - os.path.getmtime(done_file)
                hb_age = now_wall - os.path.getmtime(hb_file) if os.path.exists(hb_file) else age
                if age > grace_s and hb_age > grace_s:
                    unassign(f"post-job idle grace {grace_s}s exceeded (local controller disconnected)")
            if os.path.exists(job_log):
                idle = now_wall - os.path.getmtime(job_log)
                hb_age = now_wall - os.path.getmtime(hb_file) if os.path.exists(hb_file) else idle
                if idle > stall_s and hb_age > stall_s:
                    unassign(f"log stall timeout {stall_s}s exceeded")
    ''').strip()
    with open("/content/watchdog.py", "w") as f:
        f.write(watchdog_code + "\\n")
    subprocess.Popen(
        [sys.executable, "/content/watchdog.py", addr, str(max_s), str(grace_s), str(stall_s)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    print(f"WATCHDOG_OK addr={addr} max={max_s}s grace={grace_s}s stall={stall_s}s")
    """
).strip()


@dataclass
class ActiveSessionRegistry:
    """Thread-safe registry ensuring every provisioned Colab session is stopped on exit/signal."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    sessions: dict[str, Path] = field(default_factory=dict)

    def register(self, session: str, cfg: Path) -> None:
        with self.lock:
            self.sessions[session] = cfg

    def unregister(self, session: str) -> None:
        with self.lock:
            self.sessions.pop(session, None)

    def stop_all(self, *, runner_fn: Callable[..., tuple[int, str]] | None = None) -> list[str]:
        with self.lock:
            items = list(self.sessions.items())
            self.sessions.clear()
        exec_fn = runner_fn or run_with_hard_timeout
        stopped: list[str] = []
        for session, cfg in items:
            try:
                exec_fn(
                    ["colab", "--config", str(cfg), "stop", "-s", session],
                    timeout_seconds=30,
                    env=sanitized_subprocess_env(),
                )
                stopped.append(session)
            except OSError as err:
                print(f"[colab_runner] stop_all failed for {session}: {err}", file=sys.stderr)
        return stopped


_GLOBAL_REGISTRY = ActiveSessionRegistry()
atexit.register(_GLOBAL_REGISTRY.stop_all)


def install_signal_handlers(registry: ActiveSessionRegistry = _GLOBAL_REGISTRY) -> None:
    """Register SIGINT/SIGTERM handlers that immediately tear down active Colab VMs."""
    def _handle(signum: int, _frame: Any) -> None:
        print(f"\n[colab_runner] Caught signal {signum}; releasing active Colab sessions...", file=sys.stderr, flush=True)
        registry.stop_all()
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle)
        except ValueError:
            pass  # Not in main thread


def build_bootstrap_script(
    *,
    repo_url: str,
    sha: str,
    hypergan_pin: str,
    require_cuda: bool = True,
) -> str:
    """Build the warm VM bootstrap shell script for `HyperGAN/particle-sliders`."""
    repo_url_q = shlex.quote(str(repo_url))
    sha_q = shlex.quote(str(sha))
    hypergan_q = shlex.quote(str(hypergan_pin))
    editable_args = " ".join(f"-e {shlex.quote(p)}" for p in EDITABLE_PACKAGES)
    cuda_check = "and torch.cuda.is_available()" if require_cuda else ""

    return textwrap.dedent(
        f"""
        set -euo pipefail
        exec > >(tee -a /content/forge_job.log) 2>&1
        if command -v nvidia-smi >/dev/null 2>&1; then
          nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
        fi
        if ! command -v uv >/dev/null 2>&1; then
          python3 -m pip install -q uv
        fi
        rm -rf /content/particle-sliders
        git clone --depth 1 --branch develop {repo_url_q} /content/particle-sliders
        cd /content/particle-sliders
        ACTUAL=$(git rev-parse HEAD)
        if [ "$ACTUAL" != {sha_q} ]; then
          if [ -f /content/branch.bundle ]; then
            git fetch /content/branch.bundle HEAD:refs/heads/colab-branch || (git fetch --unshallow origin develop && git fetch /content/branch.bundle HEAD:refs/heads/colab-branch)
            git checkout {sha_q}
          else
            git fetch --depth 1 origin {sha_q}
            git checkout {sha_q}
          fi
        fi
        if [ -f /content/worktree-overlay.tar.gz ]; then
          tar -xzf /content/worktree-overlay.tar.gz -C /content/particle-sliders
        fi
        if ! python3 -c "import re, torch; m = re.match(r'^(\\d+)\\.(\\d+)', torch.__version__); v = (int(m.group(1)), int(m.group(2))) if m else (0, 0); ok = (2, 13) <= v < (3, 0) {cuda_check}; print('[vm] preinstalled torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'ok:', ok); raise SystemExit(0 if ok else 1)"; then
          echo "[vm] Upgrading torch to satisfy torch>=2.13,<3 via uv..."
          uv pip install --system 'torch>=2.13,<3'
        fi
        uv pip install --system 'setuptools>=84.2.1' wheel
        uv pip install --system --no-deps --require-hashes -r packages/particle-sliders-core/requirements-engine.txt
        uv pip install --system --no-build-isolation {hypergan_q}
        uv pip install --system --no-deps --require-hashes -r packages/particle-sliders-core/requirements-engine.txt
        uv pip install --system --no-build-isolation --no-deps {editable_args}
        python3 -c "import importlib.metadata, torch, particlegan, hypergan, particle_sliders, particle_sliders_forge; pg_ver = importlib.metadata.version('particlegan'); assert pg_ver == '0.20.0', pg_ver; print('[vm] verified imports:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'pg:', pg_ver)"
        touch /content/forge_heartbeat
        echo "[vm] Bootstrap complete at $(git rev-parse --short HEAD)"
        """
    ).strip()


def build_unit_run_script(unit: WorkUnit, *, gpu: str, tar_remote: str) -> str:
    """Build the remote bash script executing one unit and packing receipts + blobs."""
    uid_q = shlex.quote(unit.unit_id)
    tar_q = shlex.quote(tar_remote)
    cmd_str = " ".join(shlex.quote(arg) for arg in unit.command)
    cuda_vis = "" if gpu == "cpu" else "0"
    env_exports = [
        f"export CUDA_VISIBLE_DEVICES={shlex.quote(cuda_vis)}",
        f"export SLIDER_FORGE_UNIT_ID={uid_q}",
        f"export SLIDER_FORGE_UNIT_OUT={shlex.quote('/content/unit-' + unit.unit_id)}",
    ]
    for k, v in sorted(unit.env.items()):
        env_exports.append(f"export {k}={shlex.quote(v)}")
    env_block = "\n".join(env_exports)

    extra_receipt_lines = "\n".join(
        f"collect_receipts {shlex.quote(p)}" for p in unit.receipt_paths
    )
    extra_blob_lines = "\n".join(
        f"collect_blobs {shlex.quote(p)}" for p in unit.artifact_paths
    )

    return textwrap.dedent(
        f"""
        set -euo pipefail
        rm -f /content/forge_job.done
        touch /content/forge_heartbeat
        exec > >(tee -a /content/forge_job.log) 2>&1
        cd /content/particle-sliders
        UNIT_OUT=/content/unit-{unit.unit_id}
        STAGE=/content/stage-{unit.unit_id}
        rm -rf "$UNIT_OUT" "$STAGE" {tar_q}
        mkdir -p "$UNIT_OUT/receipts" "$UNIT_OUT/blobs" "$STAGE/receipts" "$STAGE/blobs" "$STAGE/logs"
        find research/evidence/receipts -type f -name '*.json' 2>/dev/null | sort > /content/before_receipts_{unit.unit_id}.txt || true
        {env_block}
        set +e
        {cmd_str}
        RUN_RC=$?
        set -e
        touch /content/forge_heartbeat
        find research/evidence/receipts -type f -name '*.json' 2>/dev/null | sort > /content/after_receipts_{unit.unit_id}.txt || true
        comm -13 /content/before_receipts_{unit.unit_id}.txt /content/after_receipts_{unit.unit_id}.txt > /content/new_receipts_{unit.unit_id}.txt || true
        collect_receipts() {{
          local src="$1"
          if [ -f "$src" ]; then
            cp "$src" "$STAGE/receipts/$(basename "$src")"
          elif [ -d "$src" ]; then
            find "$src" -type f -name '*.json' -exec cp {{}} "$STAGE/receipts/" \\;
          fi
        }}
        collect_blobs() {{
          local src="$1"
          if [ -f "$src" ]; then
            cp "$src" "$STAGE/blobs/$(basename "$src")"
          elif [ -d "$src" ]; then
            find "$src" -type f -exec cp {{}} "$STAGE/blobs/" \\;
          fi
        }}
        while IFS= read -r rpath; do
          if [ -n "$rpath" ]; then
            if [[ "$rpath" == research/evidence/receipts/* ]]; then
              rel="${{rpath#research/evidence/receipts/}}"
              mkdir -p "$STAGE/receipts/$(dirname "$rel")"
              cp "$rpath" "$STAGE/receipts/$rel"
            else
              collect_receipts "$rpath"
            fi
          fi
        done < /content/new_receipts_{unit.unit_id}.txt
        collect_receipts "$UNIT_OUT/receipts"
        collect_blobs "$UNIT_OUT/blobs"
        {extra_receipt_lines}
        {extra_blob_lines}
        [ -f /content/watchdog.log ] && cp /content/watchdog.log "$STAGE/logs/watchdog.log"
        tail -n 500 /content/forge_job.log > "$STAGE/logs/unit.log" 2>/dev/null || true
        tar -czf {tar_q} -C "$STAGE" .
        touch /content/forge_heartbeat /content/forge_job.done
        printf '[vm] unit %s finished rc=%s\\n' {uid_q} "$RUN_RC"
        exit $RUN_RC
        """
    ).strip()


class ColabWorker:
    """One warm Colab VM worker with isolated `--config`, VM watchdog, and guaranteed teardown."""

    def __init__(
        self,
        *,
        worker_name: str,
        gpu: str,
        run_dir: Path,
        repo_root: Path,
        repo_url: str,
        branch_sync: dict[str, Any],
        hypergan_pin: str,
        boot_timeout: int = DEFAULT_BOOT_TIMEOUT,
        boot_retries: int = DEFAULT_BOOT_RETRIES,
        max_minutes: int = DEFAULT_MAX_MINUTES,
        idle_grace_minutes: int = DEFAULT_IDLE_GRACE_MINUTES,
        stall_minutes: int = DEFAULT_STALL_MINUTES,
        transport_retries: int = DEFAULT_TRANSPORT_RETRIES,
        transport_retry_backoff: float = DEFAULT_TRANSPORT_RETRY_BACKOFF_SECONDS,
        runner_fn: Callable[..., tuple[int, str]] = run_with_hard_timeout,
        registry: ActiveSessionRegistry = _GLOBAL_REGISTRY,
    ) -> None:
        self.worker_name = worker_name
        self.gpu = normalize_gpu(gpu)
        self.run_dir = Path(run_dir).resolve()
        self.repo_root = Path(repo_root).resolve()
        self.repo_url = repo_url
        self.branch_sync = branch_sync
        self.hypergan_pin = hypergan_pin
        self.boot_timeout = int(boot_timeout)
        self.boot_retries = max(1, int(boot_retries))
        self.max_seconds = int(max_minutes) * 60
        self.idle_grace_seconds = int(idle_grace_minutes) * 60
        self.stall_seconds = int(stall_minutes) * 60
        self.transport_retries = max(0, int(transport_retries))
        self.transport_retry_backoff = max(0.0, float(transport_retry_backoff))
        self.runner_fn = runner_fn
        self.registry = registry
        self.cfg = self.run_dir / f"{worker_name}.colab.json"
        self.log = self.run_dir / f"{worker_name}.log"
        self.alive = False

    def _log(self, msg: str) -> None:
        line = f"[{utc_stamp()}] [{self.worker_name}] {msg}\n"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self.log.open("a", encoding="utf-8") as fh:
            fh.write(line)
        print(line, end="", flush=True)

    def _colab(
        self,
        args: list[str],
        *,
        timeout: float,
        stdin_text: str | None = None,
        capture: bool = False,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[int, str]:
        return self.runner_fn(
            ["colab", "--config", str(self.cfg), *args],
            timeout_seconds=timeout,
            stdin_text=stdin_text,
            env=sanitized_subprocess_env(extra=extra_env),
            log_file=self.log,
            capture=capture,
        )

    def _colab_with_transport_retry(
        self,
        args: list[str],
        *,
        timeout: float,
        label: str,
        retries: int | None = None,
        backoff_seconds: float | None = None,
        stdin_text: str | None = None,
        capture: bool = False,
    ) -> tuple[int, str]:
        """Retry idempotent Colab transport commands ONLY on rc=124 timeouts."""
        max_retries = self.transport_retries if retries is None else max(0, int(retries))
        backoff = self.transport_retry_backoff if backoff_seconds is None else max(0.0, float(backoff_seconds))
        attempts = 1 + max_retries
        rc, out = 0, ""
        for attempt in range(1, attempts + 1):
            rc, out = self._colab(args, timeout=timeout, stdin_text=stdin_text, capture=capture)
            if rc == 0 or rc not in TRANSIENT_TRANSPORT_RETRY_RCS or attempt >= attempts:
                return rc, out
            self._log(f"{label} hit transient timeout (rc={rc}) attempt {attempt}/{attempts}; retrying in {backoff:.1f}s...")
            if backoff > 0:
                time.sleep(backoff)
        return rc, out

    def start(self) -> None:
        spec = COLAB_GPU_SPECS[self.gpu]
        cmd = ["new", "-s", self.worker_name]
        if spec["colab_flag"]:
            cmd += ["--gpu", spec["colab_flag"]]
        self._log(
            f"Provisioning Colab {self.gpu} VM (boot timeout {self.boot_timeout}s, "
            f"boot retries {self.boot_retries})..."
        )
        assign_env = {"COLAB_CLI_ASSIGN_RETRIES": os.environ.get("COLAB_CLI_ASSIGN_RETRIES", "0")}
        rc, out = 1, ""
        for boot_attempt in range(1, self.boot_retries + 1):
            rc, out = self._colab(cmd, timeout=self.boot_timeout, capture=True, extra_env=assign_env)
            if rc == 0:
                break
            if _is_allocation_refusal(out):
                self._log(
                    f"Colab {self.gpu} allocation refused (HTTP 412 / TooManyAssignmentsError) "
                    f"for {self.worker_name}; failing fast with zero inner retries."
                )
                break
            if boot_attempt < self.boot_retries:
                self._log(
                    f"colab new failed for {self.worker_name} (gpu={self.gpu}, "
                    f"attempt={boot_attempt}/{self.boot_retries}, rc={rc}); retrying in 15s..."
                )
                time.sleep(15)
        if rc != 0:
            raise RuntimeError(f"colab new failed for {self.worker_name} (gpu={self.gpu}, rc={rc})")
        self.alive = True
        self.registry.register(self.worker_name, self.cfg)
        time.sleep(5)

        armed = False
        for attempt in range(1, 4):
            rc, _ = self._colab(
                [
                    "exec", "-s", self.worker_name, "--timeout", "30",
                    "--env", f"CF_MAX_SECONDS={self.max_seconds}",
                    "--env", f"CF_IDLE_GRACE_SECONDS={self.idle_grace_seconds}",
                    "--env", f"CF_STALL_SECONDS={self.stall_seconds}",
                ],
                timeout=45,
                stdin_text=WATCHDOG_ARM_PY,
            )
            if rc == 0:
                armed = True
                break
            self._log(f"Watchdog arm attempt {attempt}/3 failed (rc={rc}); retrying in 5s...")
            time.sleep(5)
        if not armed:
            self.stop()
            raise RuntimeError(f"Failed to arm VM watchdog on {self.worker_name}; VM terminated for safety.")

        if self.branch_sync.get("bundle_path"):
            self._log("Uploading unpushed branch git bundle...")
            rc, _ = self._colab_with_transport_retry(
                ["upload", "-s", self.worker_name, self.branch_sync["bundle_path"], "/content/branch.bundle"],
                timeout=120,
                label="Branch bundle upload",
            )
            if rc != 0:
                raise RuntimeError(f"Failed to upload branch.bundle (rc={rc})")

        if self.branch_sync.get("overlay_path"):
            self._log(f"Uploading worktree overlay ({self.branch_sync['dirty_file_count']} file(s))...")
            rc, _ = self._colab_with_transport_retry(
                ["upload", "-s", self.worker_name, self.branch_sync["overlay_path"], "/content/worktree-overlay.tar.gz"],
                timeout=120,
                label="Worktree overlay upload",
            )
            if rc != 0:
                raise RuntimeError(f"Failed to upload worktree-overlay.tar.gz (rc={rc})")

        bootstrap_sh = build_bootstrap_script(
            repo_url=self.repo_url,
            sha=self.branch_sync["sha"],
            hypergan_pin=self.hypergan_pin,
            require_cuda=(self.gpu != "cpu"),
        )
        self._log(f"Bootstrapping particle-sliders at {self.branch_sync['sha'][:12]}...")
        rc, _ = self._colab(["ssh", "-s", self.worker_name, "--", "bash", "-lc", bootstrap_sh], timeout=600)
        if rc != 0:
            raise RuntimeError(f"VM bootstrap failed on {self.worker_name} (rc={rc})")
        self._log("Warm VM ready.")

    def run_unit(self, unit: WorkUnit) -> dict[str, Any]:
        self._log(f"Dispatching unit {unit.unit_id} on {self.gpu} (timeout={unit.timeout_seconds}s)...")
        tar_remote = f"/content/out-{unit.unit_id}.tar.gz"
        tar_local = self.run_dir / f"out-{unit.unit_id}.tar.gz"
        run_sh = build_unit_run_script(unit, gpu=self.gpu, tar_remote=tar_remote)

        t0 = time.monotonic()
        ssh_timeout = max(120, min(self.max_seconds, int(unit.timeout_seconds) + 180))
        run_rc, _ = self._colab(["ssh", "-s", self.worker_name, "--", "bash", "-lc", run_sh], timeout=ssh_timeout)
        elapsed = time.monotonic() - t0

        dl_rc, _ = self._colab_with_transport_retry(
            ["download", "-s", self.worker_name, tar_remote, str(tar_local)],
            timeout=240,
            label=f"Result download ({unit.unit_id})",
        )
        self._log(f"Unit {unit.unit_id} finished in {elapsed:.1f}s (run_rc={run_rc}, dl_rc={dl_rc}, tar_exists={tar_local.exists()})")
        return {
            "unit_id": unit.unit_id,
            "worker": self.worker_name,
            "gpu": self.gpu,
            "run_rc": run_rc,
            "download_rc": dl_rc,
            "tarball": str(tar_local) if tar_local.exists() else None,
            "elapsed_seconds": round(elapsed, 2),
        }

    def stop(self) -> None:
        if not self.alive:
            return
        self.alive = False
        self.registry.unregister(self.worker_name)
        self._log(f"Stopping Colab VM {self.worker_name}...")
        self._colab_with_transport_retry(
            ["stop", "-s", self.worker_name],
            timeout=30,
            label=f"Session stop ({self.worker_name})",
        )
        self._log("Session released.")


# ---------------------------------------------------------------------------
# Fail-closed safe-tar validation & local receipt/CAS ingest
# ---------------------------------------------------------------------------


def _validate_tar_member_relpath(raw_name: str) -> str:
    cleaned = raw_name.lstrip("./") if raw_name.startswith("./") else raw_name
    if cleaned in {"", "."}:
        return ""
    if cleaned.startswith("/") or "\\" in cleaned:
        raise ValueError(f"Unsafe archive member path: {raw_name!r}")
    parts = PurePosixPath(cleaned).parts
    if any(p in {"", ".", ".."} for p in parts):
        raise ValueError(f"Path traversal in archive member: {raw_name!r}")
    return PurePosixPath(*parts).as_posix()


def ingest_unit_tarball(
    repo_root: str | Path,
    tar_path: str | Path,
    *,
    cas_root: str | Path | None = None,
    receipts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Safely validate and ingest `psf-receipt-v1` JSONs and CAS blobs from a unit tarball.

    Fails closed before mutating disk if any archive member uses symlinks/hardlinks,
    path traversal, invalid JSON, invalid `psf-receipt-v1` schema, or conflicting
    canonical hashes against existing receipts.
    """
    root = Path(repo_root).resolve()
    tpath = Path(tar_path).resolve()
    dest_receipts = Path(receipts_dir).resolve() if receipts_dir is not None else (root / "research" / "evidence" / "receipts")

    staged_receipts: list[tuple[str, dict[str, Any]]] = []
    staged_blobs: list[tuple[str, bytes]] = []
    seen_members: set[str] = set()

    with tarfile.open(tpath, mode="r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsafe archive member (link or special node): {member.name!r}")
            rel = _validate_tar_member_relpath(member.name)
            if not rel:
                continue
            if rel in seen_members:
                raise ValueError(f"Duplicate archive member: {rel!r}")
            seen_members.add(rel)
            if not member.isfile():
                continue
            stream = tf.extractfile(member)
            if stream is None:
                continue
            payload = stream.read()

            if rel.startswith("receipts/") and rel.endswith(".json"):
                sub_rel = rel[len("receipts/"):]
                try:
                    doc = json.loads(
                        payload.decode("utf-8"),
                        parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(f"non-finite JSON constant {tok!r}")),
                    )
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(f"Invalid JSON in receipt {rel!r}: {exc}") from exc
                errs = validate_document(doc, expected_schema="psf-receipt-v1")
                if errs:
                    raise ValueError(f"Invalid psf-receipt-v1 {rel!r}: {'; '.join(errs)}")
                staged_receipts.append((sub_rel, doc))
            elif rel.startswith("blobs/"):
                sub_rel = rel[len("blobs/"):]
                staged_blobs.append((sub_rel, payload))

    # Pre-write conflict check against existing receipts on disk
    for sub_rel, doc in staged_receipts:
        target = (dest_receipts / sub_rel).resolve()
        if not target.is_relative_to(dest_receipts):
            raise ValueError(f"Receipt destination escapes receipts root: {sub_rel!r}")
        if target.is_file():
            existing = json.loads(target.read_text(encoding="utf-8"))
            if sha256_canonical(existing) != sha256_canonical(doc):
                raise ValueError(
                    f"Conflicting canonical hash for existing receipt {sub_rel!r}: "
                    f"incoming={sha256_canonical(doc)[:12]} existing={sha256_canonical(existing)[:12]}"
                )

    # Pre-write parity check between staged blobs and receipt FileRecords
    blob_hashes_by_name = {Path(name).name: (hashlib.sha256(data).hexdigest(), len(data)) for name, data in staged_blobs}
    for sub_rel, doc in staged_receipts:
        for role, val in (doc.get("artifacts") or {}).items():
            if isinstance(val, dict) and val.get("path") and val.get("sha256"):
                bname = Path(str(val["path"])).name
                if bname in blob_hashes_by_name:
                    bsha, bsize = blob_hashes_by_name[bname]
                    want_sha = parse_sha256_ref(val["sha256"])
                    want_size = int(val["bytes"])
                    if bsha != want_sha or bsize != want_size:
                        raise ValueError(
                            f"Artifact parity mismatch for receipt {sub_rel!r} role {role!r} ({bname}): "
                            f"blob=({bsha[:12]},{bsize}B) receipt=({want_sha[:12]},{want_size}B)"
                        )

    # All validations passed — ingest blobs into ArtifactStore and write receipts atomically
    store = ArtifactStore(root=cas_root)
    ingested_blobs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="psf-colab-blobs-") as tmpdir:
        for sub_rel, payload in staged_blobs:
            tmp_file = Path(tmpdir) / Path(sub_rel).name
            tmp_file.write_bytes(payload)
            rec = store.put(tmp_file)
            ingested_blobs.append({"source_name": sub_rel, **rec.to_dict()})

    ingested_receipts: list[str] = []
    dest_receipts.mkdir(parents=True, exist_ok=True)
    for sub_rel, doc in staged_receipts:
        target = dest_receipts / sub_rel
        atomic_write_json(target, doc, indent=2)
        ingested_receipts.append(str(target))

    return {
        "tarball": str(tpath),
        "receipts_ingested": sorted(ingested_receipts),
        "blobs_ingested": ingested_blobs,
    }


# ---------------------------------------------------------------------------
# Parallel 2-GPU pool execution
# ---------------------------------------------------------------------------


def plan_worker_pool(units: list[WorkUnit], *, workers: int, run_tag: str) -> list[tuple[str, str]]:
    """Allocate up to `workers` named Colab workers partitioned cleanly by GPU type."""
    counts_by_gpu: dict[str, int] = {}
    for u in units:
        counts_by_gpu[u.gpu] = counts_by_gpu.get(u.gpu, 0) + 1

    worker_plan: list[tuple[str, str]] = []
    total_needed = min(max(1, int(workers)), len(units))
    gpu_keys = sorted(counts_by_gpu)
    idx = 0
    while len(worker_plan) < total_needed:
        added = False
        for gpu in gpu_keys:
            if len(worker_plan) >= total_needed:
                break
            already = sum(1 for _, g in worker_plan if g == gpu)
            if already < counts_by_gpu[gpu]:
                worker_plan.append((f"psf-{gpu.lower()}-w{idx}-{run_tag}", gpu))
                idx += 1
                added = True
        if not added:
            break
    return worker_plan


def execute_work_units(
    repo_root: str | Path,
    units: list[WorkUnit],
    *,
    workers: int = DEFAULT_WORKERS,
    stagger_seconds: float = DEFAULT_STAGGER_SECONDS,
    boot_timeout: int = DEFAULT_BOOT_TIMEOUT,
    boot_retries: int = DEFAULT_BOOT_RETRIES,
    max_minutes: int = DEFAULT_MAX_MINUTES,
    idle_grace_minutes: int = DEFAULT_IDLE_GRACE_MINUTES,
    stall_minutes: int = DEFAULT_STALL_MINUTES,
    repo_url: str = DEFAULT_REPO_URL,
    run_dir: Path | None = None,
    cas_root: Path | None = None,
    receipts_dir: Path | None = None,
    dry_run: bool = False,
    runner_fn: Callable[..., tuple[int, str]] = run_with_hard_timeout,
    registry: ActiveSessionRegistry = _GLOBAL_REGISTRY,
) -> dict[str, Any]:
    """Execute work units in parallel across warm Colab workers (or build dry-run plan)."""
    root = Path(repo_root).resolve()
    if not units:
        return {"status": "no_units", "dry_run": bool(dry_run), "units_executed": 0, "results": []}

    resolved_run_dir = (
        Path(run_dir).resolve()
        if run_dir is not None
        else (default_runs_root() / f"run-{run_id_stamp()}")
    )
    run_tag = resolved_run_dir.name[-6:]
    worker_plan = plan_worker_pool(units, workers=workers, run_tag=run_tag)
    hypergan_pin = resolve_hypergan_pin(root)

    if dry_run:
        head = _git_head(root)
        pushed = _git_is_pushed(root, head)
        gpus = sorted({u.gpu for u in units})
        bootstrap_previews = {
            gpu: build_bootstrap_script(
                repo_url=repo_url, sha=head, hypergan_pin=hypergan_pin, require_cuda=(gpu != "cpu")
            )
            for gpu in gpus
        }
        return {
            "schema": "psf-colab-run-plan-v1",
            "dry_run": True,
            "generated_at": utc_stamp(),
            "repo_root": str(root),
            "repo_url": repo_url,
            "git_head": head,
            "git_head_pushed": pushed,
            "hypergan_pin": hypergan_pin,
            "run_dir": str(resolved_run_dir),
            "workers": [
                {
                    "worker_name": name,
                    "gpu": gpu,
                    "config_path": str(resolved_run_dir / f"{name}.colab.json"),
                    "cu_per_hr": COLAB_GPU_SPECS[gpu]["cu_per_hr"],
                    "vram_mb": COLAB_GPU_SPECS[gpu]["vram_mb"],
                }
                for name, gpu in worker_plan
            ],
            "stagger_seconds": stagger_seconds,
            "boot_timeout": boot_timeout,
            "boot_retries": max(1, int(boot_retries)),
            "watchdog": {
                "max_minutes": max_minutes,
                "idle_grace_minutes": idle_grace_minutes,
                "stall_minutes": stall_minutes,
            },
            "unit_count": len(units),
            "units": [u.to_dict() for u in units],
            "bootstrap_preview": bootstrap_previews,
        }

    resolved_run_dir.mkdir(parents=True, exist_ok=True)
    install_signal_handlers(registry)
    branch_sync = prepare_branch_bundle(root, resolved_run_dir)

    by_gpu: dict[str, stdlib_queue.Queue[WorkUnit]] = {}
    for u in units:
        by_gpu.setdefault(u.gpu, stdlib_queue.Queue()).put(u)

    ingest_lock = threading.Lock()
    results: list[dict[str, Any]] = []
    ingested: list[dict[str, Any]] = []
    worker_errors: list[dict[str, str]] = []

    def _worker_loop(slot_idx: int, worker_name: str, gpu: str) -> None:
        if slot_idx > 0 and stagger_seconds > 0:
            time.sleep(slot_idx * stagger_seconds)
        worker = ColabWorker(
            worker_name=worker_name,
            gpu=gpu,
            run_dir=resolved_run_dir,
            repo_root=root,
            repo_url=repo_url,
            branch_sync=branch_sync,
            hypergan_pin=hypergan_pin,
            boot_timeout=boot_timeout,
            boot_retries=boot_retries,
            max_minutes=max_minutes,
            idle_grace_minutes=idle_grace_minutes,
            stall_minutes=stall_minutes,
            runner_fn=runner_fn,
            registry=registry,
        )
        q = by_gpu[gpu]
        try:
            try:
                worker.start()
            except (RuntimeError, OSError, ValueError) as err:
                with ingest_lock:
                    worker_errors.append({"worker": worker_name, "gpu": gpu, "stage": "start", "error": str(err)})
                worker._log(f"Worker startup failed: {err}")
                return
            while True:
                try:
                    unit = q.get_nowait()
                except stdlib_queue.Empty:
                    break
                try:
                    res = worker.run_unit(unit)
                    with ingest_lock:
                        results.append(res)
                        if res.get("tarball"):
                            ing = ingest_unit_tarball(
                                root,
                                Path(res["tarball"]),
                                cas_root=cas_root,
                                receipts_dir=receipts_dir,
                            )
                            ingested.append(ing)
                except (RuntimeError, OSError, ValueError, tarfile.TarError, json.JSONDecodeError) as err:
                    with ingest_lock:
                        worker_errors.append({"worker": worker_name, "gpu": gpu, "stage": f"unit:{unit.unit_id}", "error": str(err)})
                    worker._log(f"Unit {unit.unit_id} failed: {err}")
                finally:
                    q.task_done()
        finally:
            worker.stop()

    with ThreadPoolExecutor(max_workers=len(worker_plan)) as pool:
        futs = [pool.submit(_worker_loop, i, name, gpu) for i, (name, gpu) in enumerate(worker_plan)]
        for fut in as_completed(futs):
            fut.result()

    if not results and worker_errors:
        raise RuntimeError(f"All Colab workers failed: {worker_errors[:3]}")

    summary = {
        "schema": "psf-colab-run-summary-v1",
        "dry_run": False,
        "completed_at": utc_stamp(),
        "run_dir": str(resolved_run_dir),
        "branch_sync": branch_sync,
        "workers_used": worker_plan,
        "units_executed": len(results),
        "worker_errors": worker_errors,
        "results": results,
        "ingested": ingested,
    }
    atomic_write_json(resolved_run_dir / "summary.json", summary, indent=2)
    return summary


# ---------------------------------------------------------------------------
# Status & Reap (inspecting both default and isolated run configs)
# ---------------------------------------------------------------------------


def _run_colab_with_timeout_retry(
    cmd: list[str],
    *,
    timeout_seconds: float,
    label: str,
    retries: int = DEFAULT_TRANSPORT_RETRIES,
    backoff_seconds: float = DEFAULT_TRANSPORT_RETRY_BACKOFF_SECONDS,
    capture: bool = True,
    runner_fn: Callable[..., tuple[int, str]] = run_with_hard_timeout,
) -> tuple[int, str]:
    attempts = 1 + max(0, int(retries))
    backoff = max(0.0, float(backoff_seconds))
    rc, out = 0, ""
    for attempt in range(1, attempts + 1):
        rc, out = runner_fn(
            cmd,
            timeout_seconds=timeout_seconds,
            env=sanitized_subprocess_env(),
            capture=capture,
        )
        if rc == 0 or rc not in TRANSIENT_TRANSPORT_RETRY_RCS or attempt >= attempts:
            return rc, out
        if backoff > 0:
            time.sleep(backoff)
    return rc, out


def _parse_colab_sessions_output(output: str) -> list[dict[str, str | None]]:
    """Parse active session rows from `colab sessions` stdout."""
    rows: list[dict[str, str | None]] = []
    for raw in output.splitlines():
        token = raw.strip()
        if not token or token.startswith("[colab]") or "|" not in token:
            continue
        head = token.split("|", 1)[0].strip()
        if not head:
            continue
        if head.startswith("[") and "]" in head:
            close = head.index("]")
            raw_name = head[1:close].strip()
            rest = head[close + 1 :].strip().split()
            endpoint = rest[0] if rest else None
            name = None if (not raw_name or raw_name == "?") else raw_name
            if name is None and endpoint is None:
                continue
            rows.append({"name": name, "endpoint": endpoint})
        else:
            parts = head.split()
            if parts:
                rows.append({"name": parts[-1], "endpoint": None})
    return rows


def discover_isolated_config_sessions(
    search_roots: Sequence[Path],
    *,
    max_runs: int = DEFAULT_REAP_MAX_RUNS,
) -> tuple[list[dict[str, Any]], int]:
    """Scan recent `<runs_root>/*/*.colab.json` worker configs for recorded sessions."""
    run_dirs: list[tuple[float, str, Path]] = []
    for base in search_roots:
        if not base.is_dir():
            continue
        for entry in base.iterdir():
            if not entry.is_dir():
                continue
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                continue
            run_dirs.append((mtime, entry.name, entry))
    run_dirs.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if max_runs > 0:
        run_dirs = run_dirs[:max_runs]

    discovered: list[dict[str, Any]] = []
    configs_scanned = 0
    for _, _, rdir in run_dirs:
        cfg_files = sorted(
            (p for p in rdir.glob("*.colab.json") if p.is_file()),
            key=lambda p: (p.stat().st_mtime, p.name),
            reverse=True,
        )
        for cfg in cfg_files:
            configs_scanned += 1
            try:
                doc = json.loads(cfg.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(doc, dict) or not doc:
                continue
            for key, val in doc.items():
                if isinstance(val, dict):
                    name = str(val.get("name") or key).strip()
                    raw_ep = val.get("endpoint")
                    endpoint = str(raw_ep).strip() if isinstance(raw_ep, str) and raw_ep.strip() else None
                else:
                    name = str(key).strip()
                    endpoint = None
                if name:
                    discovered.append({"config": cfg, "name": name, "endpoint": endpoint})
    return discovered, configs_scanned


def reap_sessions(
    repo_root: str | Path,
    *,
    runs_dir: Path | None = None,
    max_runs: int = DEFAULT_REAP_MAX_RUNS,
    session_timeout: float = 30.0,
    stop_timeout: float = DEFAULT_REAP_STOP_TIMEOUT_SECONDS,
    retries: int = DEFAULT_TRANSPORT_RETRIES,
    backoff_seconds: float = DEFAULT_TRANSPORT_RETRY_BACKOFF_SECONDS,
    dry_run: bool = False,
    runner_fn: Callable[..., tuple[int, str]] = run_with_hard_timeout,
) -> dict[str, Any]:
    """Inspect & stop active Colab sessions across default config and isolated worker configs."""
    root = Path(repo_root).resolve()
    search_roots = [runs_dir.resolve()] if runs_dir is not None else [default_runs_root(), root / "runs/forge/colab"]

    sessions_rc, sessions_out = _run_colab_with_timeout_retry(
        ["colab", "sessions"],
        timeout_seconds=session_timeout,
        label="colab sessions",
        retries=retries,
        backoff_seconds=backoff_seconds,
        capture=True,
        runner_fn=runner_fn,
    )
    server_known = sessions_rc == 0
    parsed_rows = _parse_colab_sessions_output(sessions_out) if server_known else []
    active_server_endpoints = {r["endpoint"] for r in parsed_rows if r["endpoint"]}
    unknown_server_endpoints = {r["endpoint"] for r in parsed_rows if r["name"] is None and r["endpoint"]}

    stopped_default: list[str] = []
    stopped_isolated: list[dict[str, str | None]] = []
    planned_stops: list[dict[str, Any]] = []
    not_found: list[dict[str, str | None]] = []
    failed: list[dict[str, Any]] = []
    skipped_stale = 0
    skipped_duplicate = 0
    seen_default: set[str] = set()
    handled_endpoints: set[str] = set()

    def _stop_target(cmd: list[str], *, session: str, endpoint: str | None, cfg: Path | None) -> None:
        if dry_run:
            planned_stops.append({"cmd": cmd, "session": session, "endpoint": endpoint, "config": str(cfg) if cfg else None})
            return
        rc, out = _run_colab_with_timeout_retry(
            cmd,
            timeout_seconds=stop_timeout,
            label=f"stop {session}",
            retries=retries,
            backoff_seconds=backoff_seconds,
            capture=True,
            runner_fn=runner_fn,
        )
        if rc != 0:
            failed.append({"session": session, "endpoint": endpoint, "config": str(cfg) if cfg else None, "rc": rc})
        elif "not found" in out.lower():
            not_found.append({"session": session, "endpoint": endpoint, "config": str(cfg) if cfg else None})
        elif cfg is None:
            stopped_default.append(session)
        else:
            stopped_isolated.append({"session": session, "endpoint": endpoint, "config": str(cfg)})

    for row in parsed_rows:
        sess, ep = row["name"], row["endpoint"]
        if sess is None:
            continue
        if sess in seen_default or (ep and ep in handled_endpoints):
            skipped_duplicate += 1
            continue
        seen_default.add(sess)
        _stop_target(["colab", "stop", "-s", sess], session=sess, endpoint=ep, cfg=None)
        if ep:
            handled_endpoints.add(ep)

    isolated_entries, configs_scanned = discover_isolated_config_sessions(search_roots, max_runs=max_runs)
    seen_isolated: set[tuple[Path, str]] = set()
    for entry in isolated_entries:
        cfg: Path = entry["config"]
        sess = entry["name"]
        ep = entry["endpoint"]
        key = (cfg.resolve(), sess)
        if key in seen_isolated or (ep and ep in handled_endpoints):
            skipped_duplicate += 1
            continue
        seen_isolated.add(key)

        if server_known:
            if not parsed_rows:
                skipped_stale += 1
                continue
            if active_server_endpoints and ep is not None and ep not in active_server_endpoints:
                skipped_stale += 1
                continue
            if active_server_endpoints and ep is None and not unknown_server_endpoints:
                skipped_stale += 1
                continue

        _stop_target(["colab", "--config", str(cfg), "stop", "-s", sess], session=sess, endpoint=ep, cfg=cfg)
        if ep:
            handled_endpoints.add(ep)

    unmatched_orphans = sorted(ep for ep in unknown_server_endpoints if ep not in handled_endpoints)
    return {
        "dry_run": bool(dry_run),
        "sessions_rc": sessions_rc,
        "server_known": server_known,
        "active_server_rows": parsed_rows,
        "stopped_default": stopped_default,
        "stopped_isolated": stopped_isolated,
        "planned_stops": planned_stops,
        "not_found": not_found,
        "failed": failed,
        "skipped_stale": skipped_stale,
        "skipped_duplicate": skipped_duplicate,
        "configs_scanned": configs_scanned,
        "unmatched_orphans": unmatched_orphans,
    }


def collect_status(
    repo_root: str | Path,
    *,
    runs_dir: Path | None = None,
    max_runs: int = DEFAULT_REAP_MAX_RUNS,
    runner_fn: Callable[..., tuple[int, str]] = run_with_hard_timeout,
) -> dict[str, Any]:
    """Query `colab sessions` + `colab usage` and inspect isolated worker configs."""
    root = Path(repo_root).resolve()
    search_roots = [runs_dir.resolve()] if runs_dir is not None else [default_runs_root(), root / "runs/forge/colab"]
    s_rc, s_out = runner_fn(["colab", "sessions"], timeout_seconds=30, env=sanitized_subprocess_env(), capture=True)
    u_rc, u_out = runner_fn(["colab", "usage"], timeout_seconds=30, env=sanitized_subprocess_env(), capture=True)
    isolated, configs_scanned = discover_isolated_config_sessions(search_roots, max_runs=max_runs)
    return {
        "checked_at": utc_stamp(),
        "sessions_rc": s_rc,
        "sessions": _parse_colab_sessions_output(s_out) if s_rc == 0 else [],
        "sessions_raw": s_out.strip(),
        "usage_rc": u_rc,
        "usage_raw": u_out.strip(),
        "isolated_configs_scanned": configs_scanned,
        "isolated_entries": [
            {"name": e["name"], "endpoint": e["endpoint"], "config": str(e["config"])} for e in isolated
        ],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ops/colab_runner.py",
        description="Production 2-GPU Google Colab runner for particle-sliders Forge.",
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root path")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Dispatch parallel work units across Colab workers")
    p_run.add_argument("--units", type=Path, required=True, help="Path to work units spec JSON")
    p_run.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Parallel Colab workers (default: 2)")
    p_run.add_argument("--gpu", default=DEFAULT_GPU, help="Default GPU tier (cpu/T4/L4/G4/A100/H100; default: L4)")
    p_run.add_argument("--stagger-seconds", type=float, default=DEFAULT_STAGGER_SECONDS)
    p_run.add_argument("--boot-timeout", type=int, default=DEFAULT_BOOT_TIMEOUT)
    p_run.add_argument(
        "--boot-retries",
        type=int,
        default=DEFAULT_BOOT_RETRIES,
        help="Max colab new attempts per worker (default: 1; HTTP 412 always fails fast with 0 retries)",
    )
    p_run.add_argument("--max-minutes", type=int, default=DEFAULT_MAX_MINUTES)
    p_run.add_argument("--idle-grace-minutes", type=int, default=DEFAULT_IDLE_GRACE_MINUTES)
    p_run.add_argument("--stall-minutes", type=int, default=DEFAULT_STALL_MINUTES)
    p_run.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    p_run.add_argument("--run-dir", type=Path, default=None, help="Directory for isolated configs/logs/tarballs")
    p_run.add_argument("--cas-root", type=Path, default=None, help="Override local CAS directory")
    p_run.add_argument("--dry-run", action="store_true", help="Plan workers & bootstrap without launching Colab")

    p_st = sub.add_parser("status", help="Show active Colab sessions, usage, and isolated configs")
    p_st.add_argument("--runs-dir", type=Path, default=None)
    p_st.add_argument("--max-runs", type=int, default=DEFAULT_REAP_MAX_RUNS)

    p_reap = sub.add_parser("reap", help="Stop active Colab sessions in default and isolated configs")
    p_reap.add_argument("--runs-dir", type=Path, default=None)
    p_reap.add_argument("--max-runs", type=int, default=DEFAULT_REAP_MAX_RUNS)
    p_reap.add_argument("--dry-run", action="store_true", help="Inspect without stopping sessions")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.command == "run":
        units = load_work_units(args.units, default_gpu=args.gpu)
        res = execute_work_units(
            args.repo_root,
            units,
            workers=args.workers,
            stagger_seconds=args.stagger_seconds,
            boot_timeout=args.boot_timeout,
            boot_retries=args.boot_retries,
            max_minutes=args.max_minutes,
            idle_grace_minutes=args.idle_grace_minutes,
            stall_minutes=args.stall_minutes,
            repo_url=args.repo_url,
            run_dir=args.run_dir,
            cas_root=args.cas_root,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        if res.get("dry_run"):
            return 0
        return 0 if all(r.get("run_rc") == 0 for r in res.get("results", [])) else 1

    if args.command == "status":
        res = collect_status(args.repo_root, runs_dir=args.runs_dir, max_runs=args.max_runs)
        if args.as_json:
            print(json.dumps(res, indent=2, sort_keys=True))
        else:
            print(res["sessions_raw"])
            print(res["usage_raw"])
            print(f"Isolated worker configs scanned: {res['isolated_configs_scanned']} ({len(res['isolated_entries'])} recorded)")
        return 0 if (res["sessions_rc"] == 0 and res["usage_rc"] == 0) else 1

    if args.command == "reap":
        res = reap_sessions(
            args.repo_root,
            runs_dir=args.runs_dir,
            max_runs=args.max_runs,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if (not res["failed"] and not res["unmatched_orphans"]) else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
