#!/usr/bin/env python3
"""2-GPU Google Colab launcher for the Anima raw ParticleGAN unified_v20 study.

Reuses ops/colab_runner.py's battle-tested transport and teardown guarantees:
1. Per-worker isolated `--config <session_dir>/<worker>.colab.json` + 10s launch stagger.
2. Detached VM-side `/content/watchdog.py` calling `POST http://$TBE_RUNTIME_ADDR/unassign`
   on max-minutes, post-job idle-grace, or log-stall timeouts.
3. Hard OS process-group timeouts (`SIGTERM -> SIGKILL`, rc=124) around every `colab` call,
   plus local `ActiveSessionRegistry` + SIGINT/SIGTERM/atexit cleanup.
4. Zero secret egress: strips OPENAI_API_KEY, HF_TOKEN, GH_TOKEN, etc. from subprocess env
   and excludes secrets, checkpoints, caches, and runs from worktree overlays.
5. Storage safety: enforces `/nvme/...` storage root (refuses writing to `/` when <30 GiB free)
   and always sets `CUDA_VISIBLE_DEVICES=""` locally so user RTX A6000 jobs are untouched.
"""

from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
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
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.anima_raw_v20.configs import (  # noqa: E402
    DEFAULT_PRESET,
    DEFAULT_STUDY_ROOT,
    EXPERIMENT_MATRIX,
    LR_PROFILES,
    SUPPORTED_PRESETS,
    ExperimentConfig,
    canonical_config_id,
    get_concept_spec,
    get_experiment_config,
    list_wave_configs,
    make_run_id,
    parse_config_spec,
    resolve_study_root,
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
DEFAULT_ANIMA_REPO_URL = "https://github.com/HyperGAN/anima-particle-sliders.git"
DEFAULT_ANIMA_SHA = "5d9dfa2f3f3c88e11deae3f32a5dde404939fc64"
DEFAULT_DIFFUSERS_PIN = (
    "diffusers @ git+https://github.com/huggingface/diffusers.git"
    "@d5baa4fb548294f47dbca49890abd4b291204c60"
)
DEFAULT_HYPERGAN_PIN = (
    "hypergan[components] @ git+https://github.com/HyperGAN/HyperGAN.git"
    "@c667a8eb5d4be43484be6c519d378f53c1d8f1ac"
)
EDITABLE_PACKAGES = (
    "packages/particle-slider-merging",
    "packages/particle-sliders-core",
    "packages/particle-sliders-vibe",
    "packages/particle-sliders-forge",
)
ANIMA_NATIVE_DEPS = (
    "safetensors>=0.4,<1",
    "packaging>=24",
    "cryptography>=42",
    "accelerate==1.14.0",
    "transformers==5.15.0",
    "huggingface-hub==1.27.0",
    "sentencepiece>=0.2",
    "peft>=0.15",
    "protobuf>=4",
    "scipy>=1.10,<2",
    "pillow>=10",
    "hf-xet",
)

DEFAULT_GPU = "A100"
DEFAULT_WORKERS = 2
DEFAULT_STAGGER_SECONDS = 10.0
DEFAULT_BOOT_TIMEOUT = 240
DEFAULT_BOOT_RETRIES = 3
LARGE_UPLOAD_THRESHOLD_BYTES = 16 * 1024 * 1024
LARGE_UPLOAD_TIMEOUT_SECONDS = 1800
DEFAULT_MAX_MINUTES = 110
PREFLIGHT_MAX_MINUTES = 25
DEFAULT_IDLE_GRACE_MINUTES = 10
DEFAULT_STALL_MINUTES = 25
TRANSIENT_TRANSPORT_RETRY_RCS = frozenset({124})
SSH_STREAM_RETRY_RCS = frozenset({124, 255})
DEFAULT_TRANSPORT_RETRIES = 1
DEFAULT_TRANSPORT_RETRY_BACKOFF_SECONDS = 3.0
DEFAULT_REAP_MAX_RUNS = 50
DEFAULT_REAP_STOP_TIMEOUT_SECONDS = 30.0

FORBIDDEN_ENV_EXACT = frozenset({
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "OPENAI_API_KEY",
    "NANOGPT_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "VASTAI_API_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
})
FORBIDDEN_ENV_TOKENS = ("TOKEN", "SECRET", "API_KEY", "PASSWORD", "CREDENTIAL", "PRIVATE_KEY")

OVERLAY_ALLOWED_PREFIXES = (
    "packages/",
    "research/anima_raw_v20/",
    "ops/",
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
    ".tar", ".gz", ".tgz", ".zip",
})
OVERLAY_SECRET_SUBSTRINGS = ("token", "secret", "openai-key", ".env", "credential")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def normalize_gpu(gpu: str) -> str:
    raw = gpu.strip()
    if raw.lower() == "cpu":
        return "cpu"
    upper = raw.upper()
    if upper not in COLAB_GPU_SPECS:
        raise ValueError(f"Unsupported --gpu {gpu!r}; choose from cpu, T4, L4, G4, A100, H100")
    return upper


def parse_gpu_list(spec: str | Sequence[str] | None, *, allow_empty: bool = False) -> list[str]:
    """Parse a comma-separated GPU spec or sequence into normalized GPU tier names."""
    if spec is None:
        if allow_empty:
            return []
        raise ValueError("GPU specification must not be empty")
    tokens: list[str] = []
    if isinstance(spec, str):
        for part in spec.split(","):
            cleaned = part.strip()
            if cleaned:
                tokens.append(normalize_gpu(cleaned))
    else:
        for item in spec:
            for part in str(item).split(","):
                cleaned = part.strip()
                if cleaned:
                    tokens.append(normalize_gpu(cleaned))
    if not tokens and not allow_empty:
        raise ValueError("GPU specification must include at least one tier")
    return tokens


def teacher_cache_tar_path(study_root: Path, concept: str, max_train_seeds: int | None) -> Path:
    """Return canonical teacher-cache tarball path, isolating partial-seed caches from full caches."""
    if max_train_seeds is None or int(max_train_seeds) <= 0:
        filename = f"{concept}.tar.gz"
    else:
        filename = f"{concept}_seeds{int(max_train_seeds)}.tar.gz"
    return Path(study_root).resolve() / "teacher_caches" / filename


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ssh_upload_command(remote_path: str, *, expected_bytes: int, expected_sha256: str) -> str:
    """Build remote shell command receiving raw binary stdin over `colab ssh -T` with size+sha256 verification."""
    remote = PurePosixPath(remote_path)
    parent_q = shlex.quote(str(remote.parent))
    remote_q = shlex.quote(str(remote))
    tmp_prefix_q = shlex.quote(f"{remote.parent}/.upload.{remote.name}.")
    exp_bytes_q = shlex.quote(str(int(expected_bytes)))
    exp_sha_q = shlex.quote(str(expected_sha256).lower())
    return (
        f"set -euo pipefail; "
        f"mkdir -p {parent_q}; "
        f'tmp={tmp_prefix_q}"$$"; '
        f'rm -f "$tmp"; '
        f'trap \'rm -f "$tmp"\' EXIT; '
        f'cat > "$tmp"; '
        f'actual_bytes=$(wc -c < "$tmp" | tr -d "[:space:]"); '
        f'actual_sha=$(sha256sum "$tmp" | awk \'{{print $1}}\'); '
        f'if [ "$actual_bytes" != {exp_bytes_q} ] || [ "$actual_sha" != {exp_sha_q} ]; then '
        f'echo "[vm] upload verification failed for {remote}: got bytes=$actual_bytes sha=$actual_sha expected bytes={int(expected_bytes)} sha={expected_sha256}" >&2; '
        f'exit 42; '
        f'fi; '
        f'mv -f "$tmp" {remote_q}; '
        f'echo "[vm] verified upload {remote}: bytes=$actual_bytes sha=$actual_sha"'
    )


def build_ssh_stat_command(remote_path: str) -> str:
    """Build remote shell command reporting exact byte size and SHA-256 while refreshing heartbeat."""
    remote_q = shlex.quote(str(PurePosixPath(remote_path)))
    return (
        f"set -euo pipefail; "
        f"touch /content/anima_heartbeat 2>/dev/null || true; "
        f"p={remote_q}; "
        f'[ -f "$p" ]; '
        f'sz=$(wc -c < "$p" | tr -d "[:space:]"); '
        f'sha=$(sha256sum "$p" | awk \'{{print $1}}\'); '
        f'printf "STAT_OK %s %s\\n" "$sz" "$sha"'
    )


def parse_ssh_stat_output(output: str) -> tuple[int, str] | None:
    """Parse ``STAT_OK <bytes> <64-hex-sha256>`` emitted by ``build_ssh_stat_command``."""
    for line in reversed(output.splitlines()):
        match = re.search(r"\bSTAT_OK\s+(\d+)\s+([0-9a-fA-F]{64})\b", line)
        if match:
            return int(match.group(1)), match.group(2).lower()
    return None


def build_ssh_download_command(remote_path: str) -> str:
    """Build remote shell command streaming raw binary bytes to stdout over ``colab ssh -T``."""
    remote_q = shlex.quote(str(PurePosixPath(remote_path)))
    return (
        f"set -euo pipefail; "
        f"touch /content/anima_heartbeat 2>/dev/null || true; "
        f"cat {remote_q}"
    )


def _is_allocation_refusal(output: str) -> bool:
    low = output.lower()
    return (
        "allocation refused" in low
        or "precondition failed" in low
        or "412 precondition" in low
        or "unavailable" in low and "accelerator" in low
    )


def _is_forbidden_env_key(key: str) -> bool:
    upper = key.strip().upper()
    if upper in FORBIDDEN_ENV_EXACT:
        return True
    return any(tok in upper for tok in FORBIDDEN_ENV_TOKENS)


def sanitized_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of os.environ with all API/HF/GH secrets stripped and local GPUs hidden."""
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
    stdin_file: str | Path | None = None,
    stdout_file: str | Path | None = None,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    log_file: Path | None = None,
    capture: bool = False,
) -> tuple[int, str]:
    """Run a subprocess in its own OS process group with guaranteed SIGTERM -> SIGKILL timeout."""
    if stdin_text is not None and stdin_file is not None:
        raise ValueError("Specify at most one of stdin_text or stdin_file")
    stdin_fh = Path(stdin_file).open("rb") if stdin_file is not None else None
    stdout_fh = None
    if stdout_file is not None:
        out_path = Path(stdout_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_fh = out_path.open("wb")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdin=stdin_fh if stdin_fh is not None else (subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL),
            stdout=stdout_fh if stdout_fh is not None else subprocess.PIPE,
            stderr=subprocess.PIPE if stdout_fh is not None else subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    except Exception:
        if stdin_fh is not None:
            stdin_fh.close()
        if stdout_fh is not None:
            stdout_fh.close()
        raise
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

    stream_pipe = proc.stderr if stdout_fh is not None else proc.stdout

    def _reader() -> None:
        assert stream_pipe is not None
        for line in stream_pipe:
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
        if stdin_fh is not None:
            stdin_fh.close()
        if stdout_fh is not None:
            stdout_fh.close()
        if log_handle is not None:
            log_handle.close()
    return rc, "".join(chunks)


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


def prepare_branch_bundle(root: Path, session_dir: Path) -> dict[str, Any]:
    """Pack `merge-base(origin/develop, HEAD)..HEAD` and safe dirty code/config overlay."""
    root = Path(root).resolve()
    session_dir = Path(session_dir).resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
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
        bundle_path = session_dir / "particle-sliders.bundle"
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
        overlay_path = session_dir / "worktree-overlay.tar.gz"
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
    pyproject = Path(repo_root) / "packages" / "particle-sliders-core" / "pyproject.toml"
    if pyproject.is_file():
        text = pyproject.read_text(encoding="utf-8")
        match = re.search(r'"(hypergan\[components\]\s*@\s*[^"]+)"', text)
        if match:
            return match.group(1)
    return DEFAULT_HYPERGAN_PIN


WATCHDOG_ARM_PY = textwrap.dedent(
    """
    import os, subprocess, sys, textwrap
    addr = os.environ.get("TBE_RUNTIME_ADDR")
    if not addr:
        raise RuntimeError("TBE_RUNTIME_ADDR missing in Colab kernel environment")
    max_s = int(os.environ.get("CF_MAX_SECONDS", "6600"))
    grace_s = int(os.environ.get("CF_IDLE_GRACE_SECONDS", "600"))
    stall_s = int(os.environ.get("CF_STALL_SECONDS", "1500"))
    watchdog_code = textwrap.dedent('''
        import os, sys, time, urllib.request
        addr, max_s, grace_s, stall_s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        t0 = time.monotonic()
        logf = "/content/watchdog.log"
        hb_file = "/content/anima_heartbeat"
        done_file = "/content/anima_job.done"
        job_log = "/content/anima_job.log"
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
                    unassign(f"post-job idle grace {grace_s}s exceeded")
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
                print(f"[colab_launch] stop_all failed for {session}: {err}", file=sys.stderr)
        return stopped


_GLOBAL_REGISTRY = ActiveSessionRegistry()
atexit.register(_GLOBAL_REGISTRY.stop_all)


def install_signal_handlers(registry: ActiveSessionRegistry = _GLOBAL_REGISTRY) -> None:
    def _handle(signum: int, _frame: Any) -> None:
        print(
            f"\n[colab_launch] Caught signal {signum}; releasing active Colab sessions...",
            file=sys.stderr,
            flush=True,
        )
        registry.stop_all()
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle)
        except ValueError:
            pass


@dataclass
class AnimaWorkUnit:
    """One Anima training + milestone rendering run scheduled onto a Colab worker."""

    run_id: str
    config: ExperimentConfig
    concept: str
    gpu: str = DEFAULT_GPU
    timeout_seconds: int = DEFAULT_MAX_MINUTES * 60
    max_train_seeds: int | None = None
    skip_negative_diag: bool = False
    skip_particle_samples: bool = False
    keep_all_full: bool = False
    teacher_cache_tar: str | None = None
    resume_full: str | None = None
    save_teacher_cache_tar: bool = False

    def build_remote_argv(self, *, out_dir: str, model_dir: str, cache_root: str) -> list[str]:
        argv = [
            "python3",
            "-u",
            "/content/particle-sliders/research/anima_raw_v20/train_and_render.py",
            "--config-id",
            self.config.config_id,
            "--concept",
            self.concept,
            "--run-id",
            self.run_id,
            "--out-dir",
            out_dir,
            "--model-dir",
            model_dir,
            "--teacher-cache-root",
            cache_root,
            "--seed",
            str(self.config.seed),
            "--preset",
            self.config.preset,
            "--max-steps",
            str(self.config.total_steps),
            "--milestones",
            ",".join(str(m) for m in self.config.milestones),
            "--lr-profile",
            self.config.lr_profile if self.config.lr_profile in LR_PROFILES else "stock",
            "--batch-size",
            str(self.config.batch_size),
            "--device",
            "cpu" if self.gpu == "cpu" else "cuda:0",
        ]
        if self.config.lr_profile == "custom":
            argv.extend([
                "--lr", str(self.config.lr),
                "--d-lr-mult", str(self.config.d_lr_mult),
                "--prior-lr-mult", str(self.config.prior_lr_mult),
            ])
        if self.config.formulation == "raw_v20":
            argv.extend(["--critic-kind", self.config.critic_kind])
        if self.max_train_seeds is not None and self.max_train_seeds > 0:
            argv.extend(["--max-train-seeds", str(self.max_train_seeds)])
        if self.skip_negative_diag:
            argv.append("--skip-negative-diag")
        if self.skip_particle_samples:
            argv.append("--skip-particle-samples")
        if self.keep_all_full:
            argv.append("--keep-all-full")
        if self.resume_full:
            argv.extend(["--resume-full", f"/content/resume-{self.run_id}.pt"])
        return argv

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "config_id": self.config.config_id,
            "concept": self.concept,
            "gpu": self.gpu,
            "timeout_seconds": self.timeout_seconds,
            "max_train_seeds": self.max_train_seeds,
            "skip_negative_diag": self.skip_negative_diag,
            "skip_particle_samples": self.skip_particle_samples,
            "keep_all_full": self.keep_all_full,
            "teacher_cache_tar": self.teacher_cache_tar,
            "resume_full": self.resume_full,
            "save_teacher_cache_tar": self.save_teacher_cache_tar,
            "config": self.config.to_dict(),
        }


def build_bootstrap_script(
    *,
    repo_url: str,
    sha: str,
    anima_repo_url: str,
    anima_sha: str,
    hypergan_pin: str,
    diffusers_pin: str = DEFAULT_DIFFUSERS_PIN,
    require_cuda: bool = True,
) -> str:
    """Build warm VM bootstrap installing particle-sliders + anima-particle-sliders cleanly."""
    repo_url_q = shlex.quote(str(repo_url))
    sha_q = shlex.quote(str(sha))
    anima_url_q = shlex.quote(str(anima_repo_url))
    anima_sha_q = shlex.quote(str(anima_sha))
    hypergan_q = shlex.quote(str(hypergan_pin))
    diffusers_q = shlex.quote(str(diffusers_pin))
    editable_args = " ".join(f"-e {shlex.quote(p)}" for p in EDITABLE_PACKAGES)
    native_dep_args = " ".join(shlex.quote(d) for d in ANIMA_NATIVE_DEPS)
    cuda_check = "and torch.cuda.is_available()" if require_cuda else ""

    return textwrap.dedent(
        f"""
        set -euo pipefail
        exec > >(tee -a /content/anima_job.log) 2>&1
        if command -v nvidia-smi >/dev/null 2>&1; then
          nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
        fi
        df -h /content || true
        if ! command -v uv >/dev/null 2>&1; then
          python3 -m pip install -q uv
        fi

        # 1. Sync particle-sliders at exact local HEAD (plus optional dirty overlay)
        rm -rf /content/particle-sliders
        git clone --depth 1 --branch develop {repo_url_q} /content/particle-sliders
        cd /content/particle-sliders
        ACTUAL=$(git rev-parse HEAD)
        if [ "$ACTUAL" != {sha_q} ]; then
          if [ -f /content/particle-sliders.bundle ]; then
            git fetch /content/particle-sliders.bundle HEAD:refs/heads/colab-branch || (git fetch --unshallow origin develop && git fetch /content/particle-sliders.bundle HEAD:refs/heads/colab-branch)
            git checkout {sha_q}
          else
            git fetch --depth 1 origin {sha_q}
            git checkout {sha_q}
          fi
        fi
        if [ -f /content/worktree-overlay.tar.gz ]; then
          tar -xzf /content/worktree-overlay.tar.gz -C /content/particle-sliders
        fi

        # 2. Sync anima-particle-sliders at pinned origin/develop SHA (unmodified)
        rm -rf /content/anima-particle-sliders
        git clone --depth 1 --branch develop {anima_url_q} /content/anima-particle-sliders
        cd /content/anima-particle-sliders
        ANIMA_ACTUAL=$(git rev-parse HEAD)
        if [ "$ANIMA_ACTUAL" != {anima_sha_q} ]; then
          git fetch --depth 1 origin {anima_sha_q} || git fetch --unshallow origin develop
          git checkout {anima_sha_q}
        fi

        # 3. Verify/install PyTorch + ParticleGAN 0.20.1 + HyperGAN 2.10.1 + particle-sliders + Anima deps
        cd /content/particle-sliders
        if ! python3 -c "import re, torch; m = re.match(r'^(\\d+)\\.(\\d+)', torch.__version__); v = (int(m.group(1)), int(m.group(2))) if m else (0, 0); ok = (2, 13) <= v < (3, 0) {cuda_check}; print('[vm] preinstalled torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'ok:', ok); raise SystemExit(0 if ok else 1)"; then
          echo "[vm] Upgrading torch to satisfy torch>=2.13,<3 via uv..."
          uv pip install --system 'torch>=2.13,<3'
        fi
        uv pip install --system 'setuptools>=84.2.1' wheel
        uv pip install --system --no-deps --require-hashes -r packages/particle-sliders-core/requirements-engine.txt
        uv pip install --system --no-build-isolation {hypergan_q}
        uv pip install --system --no-deps --require-hashes -r packages/particle-sliders-core/requirements-engine.txt
        uv pip install --system --no-build-isolation --no-deps {editable_args}
        uv pip install --system {native_dep_args}
        uv pip install --system --no-deps {diffusers_q}
        uv pip install --system --no-build-isolation --no-deps -e /content/anima-particle-sliders

        python3 -c "import importlib.metadata, torch, particlegan, hypergan, particle_sliders, particle_sliders.raw_v20_game, diffusers, transformers, accelerate, scipy, lumen_studio, lumen_studio_scoped; pg_ver = importlib.metadata.version('particlegan'); hg_ver = importlib.metadata.version('hypergan'); assert pg_ver == '0.20.1', pg_ver; assert (not {str(bool(require_cuda))}) or torch.cuda.is_available(), 'CUDA unavailable after bootstrap'; print('[vm] verified imports:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'pg:', pg_ver, 'hg:', hg_ver)"
        touch /content/anima_heartbeat
        echo "[vm] Bootstrap complete: particle-sliders=$(git -C /content/particle-sliders rev-parse --short HEAD) anima=$(git -C /content/anima-particle-sliders rev-parse --short HEAD)"
        """
    ).strip()


def build_unit_run_script(
    unit: AnimaWorkUnit,
    *,
    tar_remote: str,
    cache_tar_remote_out: str | None = None,
    effective_gpu: str | None = None,
) -> str:
    """Build remote bash script executing train_and_render.py and packing outputs cleanly."""
    run_id_q = shlex.quote(unit.run_id)
    tar_q = shlex.quote(tar_remote)
    out_dir = f"/content/runs/{unit.run_id}"
    out_dir_q = shlex.quote(out_dir)
    model_dir = "/content/anima-turbo-v1.1"
    cache_root = "/content/teacher-caches"
    actual_gpu = normalize_gpu(effective_gpu) if effective_gpu is not None else unit.gpu
    cuda_vis = "" if actual_gpu == "cpu" else "0"
    argv = unit.build_remote_argv(out_dir=out_dir, model_dir=model_dir, cache_root=cache_root)
    cmd_str = " ".join(shlex.quote(a) for a in argv)

    extract_cache_block = ""
    if unit.teacher_cache_tar:
        extract_cache_block = textwrap.dedent(
            f"""
            for _cache_tar in /content/teacher-cache.tar /content/teacher-cache.tar.gz; do
              if [ -f "$_cache_tar" ]; then
                mkdir -p {shlex.quote(cache_root)}
                tar -xf "$_cache_tar" -C {shlex.quote(cache_root)}
                break
              fi
            done
            """
        ).strip()

    pack_cache_block = ""
    if cache_tar_remote_out:
        c_out_q = shlex.quote(cache_tar_remote_out)
        pack_cache_block = textwrap.dedent(
            f"""
            if [ -d {shlex.quote(cache_root)} ]; then
              touch /content/anima_heartbeat
              if command -v pigz >/dev/null 2>&1; then
                tar -cf - -C {shlex.quote(cache_root)} . | pigz -1 > {c_out_q}
              else
                tar -cf - -C {shlex.quote(cache_root)} . | gzip -1 > {c_out_q}
              fi
              touch /content/anima_heartbeat
            fi
            """
        ).strip()

    return textwrap.dedent(
        f"""
        set -euo pipefail
        rm -f /content/anima_job.done
        touch /content/anima_heartbeat
        exec > >(tee -a /content/anima_job.log) 2>&1
        cd /content/particle-sliders
        export CUDA_VISIBLE_DEVICES={shlex.quote(cuda_vis)}
        export ANIMA_VERIFY_ENVIRONMENT=0
        export PYTHONUNBUFFERED=1
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        mkdir -p {out_dir_q} {shlex.quote(cache_root)}
        rm -f {tar_q}
        {extract_cache_block}
        set +e
        {cmd_str}
        RUN_RC=$?
        set -e
        touch /content/anima_heartbeat
        mkdir -p {out_dir_q}/logs
        [ -f /content/watchdog.log ] && cp /content/watchdog.log {out_dir_q}/logs/watchdog.log
        tail -n 2000 /content/anima_job.log > {out_dir_q}/logs/unit.log 2>/dev/null || true
        tar -czf {tar_q} -C {out_dir_q} .
        {pack_cache_block}
        touch /content/anima_heartbeat
        printf '[vm] run %s finished rc=%s\\n' {run_id_q} "$RUN_RC"
        exit $RUN_RC
        """
    ).strip()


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


def safe_extract_tarball(tar_path: str | Path, dest_dir: str | Path) -> list[str]:
    """Fail-closed tarball extraction rejecting symlinks, hardlinks, and path traversal."""
    tpath = Path(tar_path).resolve()
    dest = Path(dest_dir).resolve()
    members_to_extract: list[tuple[tarfile.TarInfo, str]] = []
    seen: set[str] = set()
    with tarfile.open(tpath, mode="r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsafe archive member (link or special node): {member.name!r}")
            rel = _validate_tar_member_relpath(member.name)
            if not rel:
                continue
            if rel in seen:
                raise ValueError(f"Duplicate archive member: {rel!r}")
            seen.add(rel)
            target = (dest / rel).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"Archive member escapes destination: {member.name!r}")
            members_to_extract.append((member, rel))

        dest.mkdir(parents=True, exist_ok=True)
        extracted: list[str] = []
        for member, rel in members_to_extract:
            target = dest / rel
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            stream = tf.extractfile(member)
            if stream is None:
                continue
            tmp = target.with_name(f".{target.name}.tmp")
            with tmp.open("wb") as fh:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
            tmp.replace(target)
            extracted.append(rel)
    return sorted(extracted)


class AnimaColabWorker:
    """One warm Colab VM worker with isolated `--config`, VM watchdog, and guaranteed teardown."""

    def __init__(
        self,
        *,
        worker_name: str,
        gpu: str,
        session_dir: Path,
        study_root: Path,
        repo_url: str,
        anima_repo_url: str,
        anima_sha: str,
        branch_sync: dict[str, Any],
        hypergan_pin: str,
        fallback_gpus: Sequence[str] = (),
        boot_timeout: int = DEFAULT_BOOT_TIMEOUT,
        boot_retries: int = DEFAULT_BOOT_RETRIES,
        boot_retry_sleep: float = 15.0,
        large_upload_threshold_bytes: int = LARGE_UPLOAD_THRESHOLD_BYTES,
        max_minutes: int = DEFAULT_MAX_MINUTES,
        idle_grace_minutes: int = DEFAULT_IDLE_GRACE_MINUTES,
        stall_minutes: int = DEFAULT_STALL_MINUTES,
        transport_retries: int = DEFAULT_TRANSPORT_RETRIES,
        transport_retry_backoff: float = DEFAULT_TRANSPORT_RETRY_BACKOFF_SECONDS,
        runner_fn: Callable[..., tuple[int, str]] = run_with_hard_timeout,
        registry: ActiveSessionRegistry = _GLOBAL_REGISTRY,
    ) -> None:
        self.worker_name = worker_name
        self.requested_gpu = normalize_gpu(gpu)
        self.gpu = self.requested_gpu
        seen_fb: list[str] = []
        for fb in parse_gpu_list(fallback_gpus, allow_empty=True):
            if fb != self.requested_gpu and fb not in seen_fb:
                seen_fb.append(fb)
        self.fallback_gpus: tuple[str, ...] = tuple(seen_fb)
        self.session_dir = Path(session_dir).resolve()
        self.study_root = Path(study_root).resolve()
        self.repo_url = repo_url
        self.anima_repo_url = anima_repo_url
        self.anima_sha = anima_sha
        self.branch_sync = branch_sync
        self.hypergan_pin = hypergan_pin
        self.boot_timeout = int(boot_timeout)
        self.boot_retries = max(1, int(boot_retries))
        self.boot_retry_sleep = max(0.0, float(boot_retry_sleep))
        self.large_upload_threshold_bytes = max(1, int(large_upload_threshold_bytes))
        self.max_seconds = int(max_minutes) * 60
        self.idle_grace_seconds = int(idle_grace_minutes) * 60
        self.stall_seconds = int(stall_minutes) * 60
        self.transport_retries = max(0, int(transport_retries))
        self.transport_retry_backoff = max(0.0, float(transport_retry_backoff))
        self.runner_fn = runner_fn
        self.registry = registry
        self.cfg = self.session_dir / f"{worker_name}.colab.json"
        self.log = self.session_dir / f"{worker_name}.log"
        self.alive = False
        self._uploaded_cache_tar: str | None = None

    def _log(self, msg: str) -> None:
        line = f"[{utc_stamp()}] [{self.worker_name}] {msg}\n"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        with self.log.open("a", encoding="utf-8") as fh:
            fh.write(line)
        print(line, end="", flush=True)

    def _colab(
        self,
        args: list[str],
        *,
        timeout: float,
        stdin_text: str | None = None,
        stdin_file: str | Path | None = None,
        stdout_file: str | Path | None = None,
        capture: bool = False,
    ) -> tuple[int, str]:
        kwargs: dict[str, Any] = {
            "timeout_seconds": timeout,
            "stdin_text": stdin_text,
            "env": sanitized_subprocess_env(),
            "log_file": self.log,
            "capture": capture,
        }
        if stdin_file is not None:
            kwargs["stdin_file"] = Path(stdin_file)
        if stdout_file is not None:
            kwargs["stdout_file"] = Path(stdout_file)
        return self.runner_fn(["colab", "--config", str(self.cfg), *args], **kwargs)

    def _colab_with_transport_retry(
        self,
        args: list[str],
        *,
        timeout: float,
        label: str,
        stdin_file: str | Path | None = None,
        stdout_file: str | Path | None = None,
        capture: bool = False,
        retry_rcs: frozenset[int] = TRANSIENT_TRANSPORT_RETRY_RCS,
        retries: int | None = None,
        backoff_seconds: float | None = None,
    ) -> tuple[int, str]:
        max_retries = self.transport_retries if retries is None else max(0, int(retries))
        backoff = self.transport_retry_backoff if backoff_seconds is None else max(0.0, float(backoff_seconds))
        attempts = 1 + max_retries
        rc, out = 0, ""
        for attempt in range(1, attempts + 1):
            rc, out = self._colab(
                args,
                timeout=timeout,
                stdin_file=stdin_file,
                stdout_file=stdout_file,
                capture=capture,
            )
            if rc == 0 or rc not in retry_rcs or attempt >= attempts:
                return rc, out
            self._log(f"{label} hit transient transport error (rc={rc}) attempt {attempt}/{attempts}; retrying in {backoff:.1f}s...")
            if backoff > 0:
                time.sleep(backoff)
        return rc, out

    def _upload_file(
        self,
        local_path: str | Path,
        remote_path: str,
        *,
        timeout: float,
        label: str,
    ) -> tuple[int, str]:
        """Upload a local file to Colab: small files via `colab upload`, >16 MiB via verified binary `colab ssh -T`."""
        src = Path(local_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"{label}: local file not found: {src}")
        size_bytes = src.stat().st_size
        if size_bytes <= self.large_upload_threshold_bytes:
            return self._colab_with_transport_retry(
                ["upload", "-s", self.worker_name, str(src), remote_path],
                timeout=timeout,
                label=label,
            )
        local_sha = _file_sha256(src)
        stream_timeout = max(float(timeout), float(LARGE_UPLOAD_TIMEOUT_SECONDS))
        self._log(
            f"{label}: streaming {size_bytes / (1024**2):.1f} MiB over SSH "
            f"(sha256={local_sha[:16]}..., timeout={stream_timeout:.0f}s) -> {remote_path}"
        )
        remote_cmd = build_ssh_upload_command(
            remote_path,
            expected_bytes=size_bytes,
            expected_sha256=local_sha,
        )
        return self._colab_with_transport_retry(
            ["ssh", "-s", self.worker_name, "--", remote_cmd],
            timeout=stream_timeout,
            label=label,
            stdin_file=src,
            retry_rcs=SSH_STREAM_RETRY_RCS,
        )

    def _download_file(
        self,
        remote_path: str,
        local_path: str | Path,
        *,
        timeout: float,
        label: str,
    ) -> tuple[int, str]:
        """Download a remote file atomically: <=16 MiB via `colab download`, >16 MiB via verified binary `colab ssh -T`."""
        dest = Path(local_path).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.parent / f".{dest.name}.{self.worker_name}.{os.getpid()}.tmp"

        stat_rc, stat_out = self._colab_with_transport_retry(
            ["ssh", "-s", self.worker_name, "--", build_ssh_stat_command(remote_path)],
            timeout=120,
            label=f"{label} stat",
            capture=True,
            retry_rcs=SSH_STREAM_RETRY_RCS,
        )
        if stat_rc != 0:
            self._log(f"{label}: remote stat failed for {remote_path} (rc={stat_rc})")
            return stat_rc, stat_out

        parsed = parse_ssh_stat_output(stat_out)
        attempts = 1 + self.transport_retries
        backoff = self.transport_retry_backoff
        try:
            if parsed is None:
                # Legacy/mock fallback when SSH stat produced no STAT_OK line
                rc, out = self._colab_with_transport_retry(
                    ["download", "-s", self.worker_name, remote_path, str(tmp_dest)],
                    timeout=timeout,
                    label=label,
                )
                if rc == 0 and tmp_dest.is_file():
                    os.replace(tmp_dest, dest)
                return rc, out

            remote_bytes, remote_sha = parsed
            use_ssh_stream = remote_bytes > self.large_upload_threshold_bytes
            dl_timeout = (
                max(float(timeout), float(LARGE_UPLOAD_TIMEOUT_SECONDS))
                if use_ssh_stream
                else float(timeout)
            )
            if use_ssh_stream:
                self._log(
                    f"{label}: streaming {remote_bytes / (1024**2):.1f} MiB over SSH "
                    f"(sha256={remote_sha[:16]}..., timeout={dl_timeout:.0f}s) <- {remote_path}"
                )

            last_rc, last_out = 1, ""
            for attempt in range(1, attempts + 1):
                if tmp_dest.exists():
                    tmp_dest.unlink()
                if use_ssh_stream:
                    rc, out = self._colab(
                        ["ssh", "-s", self.worker_name, "--", build_ssh_download_command(remote_path)],
                        timeout=dl_timeout,
                        stdout_file=tmp_dest,
                    )
                    retry_rcs = SSH_STREAM_RETRY_RCS
                else:
                    rc, out = self._colab(
                        ["download", "-s", self.worker_name, remote_path, str(tmp_dest)],
                        timeout=dl_timeout,
                    )
                    retry_rcs = TRANSIENT_TRANSPORT_RETRY_RCS

                last_rc, last_out = rc, out
                if rc == 0 and tmp_dest.is_file():
                    actual_bytes = tmp_dest.stat().st_size
                    actual_sha = _file_sha256(tmp_dest)
                    if actual_bytes == remote_bytes and actual_sha == remote_sha:
                        os.replace(tmp_dest, dest)
                        self._log(
                            f"{label}: verified download {dest.name} "
                            f"(bytes={actual_bytes}, sha256={actual_sha[:16]}...)"
                        )
                        return 0, f"verified bytes={actual_bytes} sha={actual_sha}"
                    mismatch = (
                        f"{label}: download verification failed for {remote_path}: "
                        f"got bytes={actual_bytes} sha={actual_sha} expected bytes={remote_bytes} sha={remote_sha}"
                    )
                    self._log(mismatch)
                    tmp_dest.unlink(missing_ok=True)
                    last_rc, last_out = 42, mismatch
                    if attempt < attempts:
                        if backoff > 0:
                            time.sleep(backoff)
                        continue
                    return last_rc, last_out

                tmp_dest.unlink(missing_ok=True)
                if rc not in retry_rcs or attempt >= attempts:
                    return last_rc, last_out
                self._log(
                    f"{label} hit transient transport error (rc={rc}) attempt {attempt}/{attempts}; "
                    f"retrying in {backoff:.1f}s..."
                )
                if backoff > 0:
                    time.sleep(backoff)
            return last_rc, last_out
        finally:
            if tmp_dest.exists():
                try:
                    tmp_dest.unlink()
                except OSError:
                    pass

    def start(self) -> None:
        candidate_gpus = [self.requested_gpu, *self.fallback_gpus]
        allocated_gpu: str | None = None
        last_rc = 1
        attempted: list[str] = []
        for idx, tier in enumerate(candidate_gpus):
            attempted.append(tier)
            spec = COLAB_GPU_SPECS[tier]
            cmd = ["new", "-s", self.worker_name]
            if spec["colab_flag"]:
                cmd += ["--gpu", spec["colab_flag"]]
            self._log(f"Provisioning Colab {tier} VM (boot timeout {self.boot_timeout}s)...")
            has_next_tier = idx + 1 < len(candidate_gpus)
            tier_rc = 1
            for boot_attempt in range(1, self.boot_retries + 1):
                tier_rc, out = self._colab(cmd, timeout=self.boot_timeout, capture=True)
                last_rc = tier_rc
                if tier_rc == 0:
                    allocated_gpu = tier
                    break
                if _is_allocation_refusal(out) and has_next_tier:
                    self._log(
                        f"Colab {tier} allocation refused for {self.worker_name} (rc={tier_rc}); "
                        f"failing over immediately to {candidate_gpus[idx + 1]}..."
                    )
                    break
                if boot_attempt < self.boot_retries:
                    self._log(
                        f"colab new failed for {self.worker_name} (gpu={tier}, "
                        f"attempt={boot_attempt}/{self.boot_retries}, rc={tier_rc}); "
                        f"retrying in {self.boot_retry_sleep:.0f}s..."
                    )
                    if self.boot_retry_sleep > 0:
                        time.sleep(self.boot_retry_sleep)
            if allocated_gpu is not None:
                break
            if has_next_tier:
                self._log(f"Falling back from {tier} to {candidate_gpus[idx + 1]} for {self.worker_name}...")

        if allocated_gpu is None:
            raise RuntimeError(
                f"colab new failed for {self.worker_name} (attempted_gpus={attempted}, rc={last_rc})"
            )
        self.gpu = allocated_gpu
        if self.gpu != self.requested_gpu:
            self._log(f"Provisioned fallback GPU {self.gpu} (requested {self.requested_gpu}).")
        self.alive = True
        self.registry.register(self.worker_name, self.cfg)
        if self.boot_retry_sleep > 0:
            time.sleep(min(5.0, self.boot_retry_sleep))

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
            self._log("Uploading unpushed particle-sliders branch bundle...")
            rc, _ = self._upload_file(
                self.branch_sync["bundle_path"],
                "/content/particle-sliders.bundle",
                timeout=120,
                label="Branch bundle upload",
            )
            if rc != 0:
                raise RuntimeError(f"Failed to upload particle-sliders.bundle (rc={rc})")

        if self.branch_sync.get("overlay_path"):
            self._log(f"Uploading worktree overlay ({self.branch_sync['dirty_file_count']} file(s))...")
            rc, _ = self._upload_file(
                self.branch_sync["overlay_path"],
                "/content/worktree-overlay.tar.gz",
                timeout=120,
                label="Worktree overlay upload",
            )
            if rc != 0:
                raise RuntimeError(f"Failed to upload worktree-overlay.tar.gz (rc={rc})")

        bootstrap_sh = build_bootstrap_script(
            repo_url=self.repo_url,
            sha=self.branch_sync["sha"],
            anima_repo_url=self.anima_repo_url,
            anima_sha=self.anima_sha,
            hypergan_pin=self.hypergan_pin,
            require_cuda=(self.gpu != "cpu"),
        )
        self._log(f"Bootstrapping particle-sliders@{self.branch_sync['sha'][:12]} + anima@{self.anima_sha[:12]}...")
        rc, _ = self._colab(["ssh", "-s", self.worker_name, "--", "bash", "-lc", bootstrap_sh], timeout=900)
        if rc != 0:
            raise RuntimeError(f"VM bootstrap failed on {self.worker_name} (rc={rc})")
        self._log("Warm Anima Colab VM ready.")

    def run_unit(self, unit: AnimaWorkUnit) -> dict[str, Any]:
        self._log(f"Dispatching {unit.run_id} on {self.gpu} (timeout={unit.timeout_seconds}s)...")
        if unit.teacher_cache_tar and self._uploaded_cache_tar != unit.teacher_cache_tar:
            remote_cache_tar = (
                "/content/teacher-cache.tar.gz"
                if str(unit.teacher_cache_tar).endswith(".gz")
                else "/content/teacher-cache.tar"
            )
            self._log(f"Uploading teacher cache tarball {unit.teacher_cache_tar} -> {remote_cache_tar}...")
            up_rc, _ = self._upload_file(
                unit.teacher_cache_tar,
                remote_cache_tar,
                timeout=LARGE_UPLOAD_TIMEOUT_SECONDS,
                label="Teacher cache upload",
            )
            if up_rc != 0:
                raise RuntimeError(f"Teacher cache upload failed (rc={up_rc})")
            self._uploaded_cache_tar = unit.teacher_cache_tar

        if unit.resume_full:
            self._log(f"Uploading resume FULL checkpoint {unit.resume_full}...")
            res_rc, _ = self._upload_file(
                unit.resume_full,
                f"/content/resume-{unit.run_id}.pt",
                timeout=LARGE_UPLOAD_TIMEOUT_SECONDS,
                label="Resume checkpoint upload",
            )
            if res_rc != 0:
                raise RuntimeError(f"Resume checkpoint upload failed (rc={res_rc})")

        tar_remote = f"/content/out-{unit.run_id}.tar.gz"
        tar_local = self.session_dir / f"out-{unit.run_id}.tar.gz"
        cache_tar_remote = f"/content/teacher-cache-{unit.concept}.tar.gz" if unit.save_teacher_cache_tar else None
        run_sh = build_unit_run_script(
            unit,
            tar_remote=tar_remote,
            cache_tar_remote_out=cache_tar_remote,
            effective_gpu=self.gpu,
        )

        t0 = time.monotonic()
        ssh_timeout = max(180, min(self.max_seconds, int(unit.timeout_seconds) + 180))
        run_rc, _ = self._colab(["ssh", "-s", self.worker_name, "--", "bash", "-lc", run_sh], timeout=ssh_timeout)
        elapsed = time.monotonic() - t0

        dl_rc, _ = self._download_file(
            tar_remote,
            tar_local,
            timeout=600,
            label=f"Result download ({unit.run_id})",
        )

        extracted_dir: str | None = None
        extracted_count = 0
        if dl_rc == 0 and tar_local.is_file():
            dest_run_dir = self.study_root / "runs" / unit.run_id
            files = safe_extract_tarball(tar_local, dest_run_dir)
            extracted_dir = str(dest_run_dir)
            extracted_count = len(files)

        saved_cache_tar: str | None = None
        if cache_tar_remote and run_rc == 0:
            cache_dest = teacher_cache_tar_path(self.study_root, unit.concept, unit.max_train_seeds)
            c_rc, _ = self._download_file(
                cache_tar_remote,
                cache_dest,
                timeout=LARGE_UPLOAD_TIMEOUT_SECONDS,
                label=f"Teacher cache download ({unit.concept})",
            )
            if c_rc == 0 and cache_dest.is_file():
                saved_cache_tar = str(cache_dest)

        self._log(
            f"Run {unit.run_id} finished in {elapsed:.1f}s "
            f"(run_rc={run_rc}, dl_rc={dl_rc}, extracted={extracted_count} files -> {extracted_dir})"
        )
        return {
            "run_id": unit.run_id,
            "config_id": unit.config.config_id,
            "concept": unit.concept,
            "worker": self.worker_name,
            "gpu": self.gpu,
            "requested_gpu": self.requested_gpu,
            "run_rc": run_rc,
            "download_rc": dl_rc,
            "tarball": str(tar_local) if tar_local.is_file() else None,
            "run_dir": extracted_dir,
            "extracted_files": extracted_count,
            "saved_teacher_cache_tar": saved_cache_tar,
            "elapsed_seconds": round(elapsed, 2),
        }

    def stop(self) -> None:
        if not self.alive:
            return
        self.alive = False
        self.registry.unregister(self.worker_name)
        self._log(f"Stopping Colab VM {self.worker_name}...")
        # Arm post-job watchdog signal only on worker shutdown (never mid-download / between units).
        try:
            self._colab(
                ["ssh", "-s", self.worker_name, "--", "touch /content/anima_job.done 2>/dev/null || true"],
                timeout=15,
            )
        except Exception:
            pass
        self._colab_with_transport_retry(
            ["stop", "-s", self.worker_name],
            timeout=30,
            label=f"Session stop ({self.worker_name})",
        )
        self._log("Session released.")


def plan_worker_pool(units: list[AnimaWorkUnit], *, workers: int, run_tag: str) -> list[tuple[str, str]]:
    counts_by_gpu: dict[str, int] = {}
    gpu_order: list[str] = []
    for u in units:
        if u.gpu not in counts_by_gpu:
            gpu_order.append(u.gpu)
        counts_by_gpu[u.gpu] = counts_by_gpu.get(u.gpu, 0) + 1
    worker_plan: list[tuple[str, str]] = []
    total_needed = min(max(1, int(workers)), len(units))
    idx = 0
    while len(worker_plan) < total_needed:
        added = False
        for gpu in gpu_order:
            if len(worker_plan) >= total_needed:
                break
            already = sum(1 for _, g in worker_plan if g == gpu)
            if already < counts_by_gpu[gpu]:
                worker_plan.append((f"anima-{gpu.lower()}-w{idx}-{run_tag}", gpu))
                idx += 1
                added = True
        if not added:
            break
    return worker_plan


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def execute_launch(
    repo_root: str | Path,
    units: list[AnimaWorkUnit],
    *,
    study_root: str | Path | None = None,
    workers: int = DEFAULT_WORKERS,
    fallback_gpus: Sequence[str] = (),
    stagger_seconds: float = DEFAULT_STAGGER_SECONDS,
    boot_timeout: int = DEFAULT_BOOT_TIMEOUT,
    boot_retry_sleep: float = 15.0,
    max_minutes: int = DEFAULT_MAX_MINUTES,
    idle_grace_minutes: int = DEFAULT_IDLE_GRACE_MINUTES,
    stall_minutes: int = DEFAULT_STALL_MINUTES,
    repo_url: str = DEFAULT_REPO_URL,
    anima_repo_url: str = DEFAULT_ANIMA_REPO_URL,
    anima_sha: str = DEFAULT_ANIMA_SHA,
    dry_run: bool = False,
    allow_low_space: bool = False,
    runner_fn: Callable[..., tuple[int, str]] = run_with_hard_timeout,
    registry: ActiveSessionRegistry = _GLOBAL_REGISTRY,
) -> dict[str, Any]:
    """Dispatch Anima experiment units across up to 2 parallel Colab GPU workers."""
    root = Path(repo_root).resolve()
    resolved_study_root = resolve_study_root(study_root, allow_low_space=allow_low_space)
    if not units:
        return {"status": "no_units", "dry_run": bool(dry_run), "units_executed": 0, "results": []}

    normalized_fallbacks = parse_gpu_list(fallback_gpus, allow_empty=True)
    launch_stamp = run_id_stamp()
    session_dir = resolved_study_root / "colab_sessions" / f"launch-{launch_stamp}"
    run_tag = launch_stamp[-6:]
    worker_plan = plan_worker_pool(units, workers=workers, run_tag=run_tag)
    hypergan_pin = resolve_hypergan_pin(root)

    if dry_run:
        head = _git_head(root)
        pushed = _git_is_pushed(root, head)
        gpus = sorted({u.gpu for u in units})
        bootstrap_previews = {
            gpu: build_bootstrap_script(
                repo_url=repo_url,
                sha=head,
                anima_repo_url=anima_repo_url,
                anima_sha=anima_sha,
                hypergan_pin=hypergan_pin,
                require_cuda=(gpu != "cpu"),
            )
            for gpu in gpus
        }
        return {
            "schema": "anima-raw-v20-colab-plan-v1",
            "dry_run": True,
            "generated_at": utc_stamp(),
            "repo_root": str(root),
            "study_root": str(resolved_study_root),
            "session_dir": str(session_dir),
            "git_head": head,
            "git_head_pushed": pushed,
            "anima_repo_url": anima_repo_url,
            "anima_sha": anima_sha,
            "hypergan_pin": hypergan_pin,
            "fallback_gpus": normalized_fallbacks,
            "workers": [
                {
                    "worker_name": name,
                    "gpu": gpu,
                    "fallback_gpus": [fb for fb in normalized_fallbacks if fb != gpu],
                    "config_path": str(session_dir / f"{name}.colab.json"),
                    "cu_per_hr": COLAB_GPU_SPECS[gpu]["cu_per_hr"],
                    "vram_mb": COLAB_GPU_SPECS[gpu]["vram_mb"],
                }
                for name, gpu in worker_plan
            ],
            "stagger_seconds": stagger_seconds,
            "boot_timeout": boot_timeout,
            "watchdog": {
                "max_minutes": max_minutes,
                "idle_grace_minutes": idle_grace_minutes,
                "stall_minutes": stall_minutes,
            },
            "units": [
                {
                    **u.to_dict(),
                    "remote_argv": u.build_remote_argv(
                        out_dir=f"/content/runs/{u.run_id}",
                        model_dir="/content/anima-turbo-v1.1",
                        cache_root="/content/teacher-caches",
                    ),
                }
                for u in units
            ],
            "bootstrap_preview": bootstrap_previews,
        }

    session_dir.mkdir(parents=True, exist_ok=True)
    install_signal_handlers(registry)
    branch_sync = prepare_branch_bundle(root, session_dir)

    by_gpu: dict[str, stdlib_queue.Queue[AnimaWorkUnit]] = {}
    gpu_queue_order: list[str] = []
    for u in units:
        if u.gpu not in by_gpu:
            by_gpu[u.gpu] = stdlib_queue.Queue()
            gpu_queue_order.append(u.gpu)
        by_gpu[u.gpu].put(u)

    lock = threading.Lock()
    results: list[dict[str, Any]] = []
    worker_errors: list[dict[str, str]] = []
    actual_workers: list[tuple[str, str]] = []

    def _next_unit(primary_gpu: str, actual_gpu: str) -> tuple[stdlib_queue.Queue[AnimaWorkUnit], AnimaWorkUnit] | None:
        # 1. Prefer units assigned to this worker's requested tier.
        primary_q = by_gpu.get(primary_gpu)
        if primary_q is not None:
            try:
                return primary_q, primary_q.get_nowait()
            except stdlib_queue.Empty:
                pass
        # 2. If running on CUDA, steal remaining non-CPU units from any peer queue so
        #    a surviving worker or heterogeneous pair never leaves units stranded.
        if actual_gpu != "cpu":
            for q_gpu in gpu_queue_order:
                if q_gpu == primary_gpu or q_gpu == "cpu":
                    continue
                peer_q = by_gpu[q_gpu]
                try:
                    return peer_q, peer_q.get_nowait()
                except stdlib_queue.Empty:
                    continue
        return None

    def _worker_loop(slot_idx: int, worker_name: str, gpu: str) -> None:
        if slot_idx > 0 and stagger_seconds > 0:
            time.sleep(slot_idx * stagger_seconds)
        worker = AnimaColabWorker(
            worker_name=worker_name,
            gpu=gpu,
            fallback_gpus=normalized_fallbacks,
            session_dir=session_dir,
            study_root=resolved_study_root,
            repo_url=repo_url,
            anima_repo_url=anima_repo_url,
            anima_sha=anima_sha,
            branch_sync=branch_sync,
            hypergan_pin=hypergan_pin,
            boot_timeout=boot_timeout,
            boot_retry_sleep=boot_retry_sleep,
            max_minutes=max_minutes,
            idle_grace_minutes=idle_grace_minutes,
            stall_minutes=stall_minutes,
            runner_fn=runner_fn,
            registry=registry,
        )
        try:
            try:
                worker.start()
            except (RuntimeError, OSError, ValueError) as err:
                with lock:
                    worker_errors.append({"worker": worker_name, "gpu": gpu, "stage": "start", "error": str(err)})
                worker._log(f"Worker startup failed: {err}")
                return
            with lock:
                actual_workers.append((worker_name, worker.gpu))
            while True:
                item = _next_unit(gpu, worker.gpu)
                if item is None:
                    break
                q, unit = item
                try:
                    res = worker.run_unit(unit)
                    with lock:
                        results.append(res)
                except (RuntimeError, OSError, ValueError, tarfile.TarError, json.JSONDecodeError) as err:
                    with lock:
                        worker_errors.append({
                            "worker": worker_name,
                            "gpu": worker.gpu,
                            "stage": f"unit:{unit.run_id}",
                            "error": str(err),
                        })
                    worker._log(f"Unit {unit.run_id} failed: {err}")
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
        "schema": "anima-raw-v20-colab-summary-v1",
        "dry_run": False,
        "completed_at": utc_stamp(),
        "study_root": str(resolved_study_root),
        "session_dir": str(session_dir),
        "branch_sync": branch_sync,
        "anima_sha": anima_sha,
        "workers_planned": worker_plan,
        "workers_used": actual_workers or worker_plan,
        "fallback_gpus": normalized_fallbacks,
        "units_executed": len(results),
        "worker_errors": worker_errors,
        "results": results,
    }
    _atomic_write_json(session_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Status & Reap (mirrors ops/colab_runner.py)
# ---------------------------------------------------------------------------


def _parse_colab_sessions_output(output: str) -> list[dict[str, str | None]]:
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
    sessions_root: Path,
    *,
    max_runs: int = DEFAULT_REAP_MAX_RUNS,
) -> tuple[list[dict[str, Any]], int]:
    if not sessions_root.is_dir():
        return [], 0
    run_dirs: list[tuple[float, str, Path]] = []
    for entry in sessions_root.iterdir():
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
        for cfg in sorted(rdir.glob("*.colab.json")):
            if not cfg.is_file():
                continue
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


def collect_status(
    *,
    study_root: str | Path | None = None,
    max_runs: int = DEFAULT_REAP_MAX_RUNS,
    allow_low_space: bool = False,
    runner_fn: Callable[..., tuple[int, str]] = run_with_hard_timeout,
) -> dict[str, Any]:
    resolved_root = resolve_study_root(study_root, allow_low_space=allow_low_space)
    s_rc, s_out = runner_fn(["colab", "sessions"], timeout_seconds=30, env=sanitized_subprocess_env(), capture=True)
    u_rc, u_out = runner_fn(["colab", "usage"], timeout_seconds=30, env=sanitized_subprocess_env(), capture=True)
    isolated, scanned = discover_isolated_config_sessions(resolved_root / "colab_sessions", max_runs=max_runs)
    return {
        "checked_at": utc_stamp(),
        "study_root": str(resolved_root),
        "sessions_rc": s_rc,
        "sessions": _parse_colab_sessions_output(s_out) if s_rc == 0 else [],
        "sessions_raw": s_out.strip(),
        "usage_rc": u_rc,
        "usage_raw": u_out.strip(),
        "isolated_configs_scanned": scanned,
        "isolated_entries": [
            {"name": e["name"], "endpoint": e["endpoint"], "config": str(e["config"])} for e in isolated
        ],
    }


def reap_sessions(
    *,
    study_root: str | Path | None = None,
    max_runs: int = DEFAULT_REAP_MAX_RUNS,
    dry_run: bool = False,
    allow_low_space: bool = False,
    runner_fn: Callable[..., tuple[int, str]] = run_with_hard_timeout,
) -> dict[str, Any]:
    resolved_root = resolve_study_root(study_root, allow_low_space=allow_low_space)
    s_rc, s_out = runner_fn(["colab", "sessions"], timeout_seconds=30, env=sanitized_subprocess_env(), capture=True)
    server_known = s_rc == 0
    parsed = _parse_colab_sessions_output(s_out) if server_known else []
    active_eps = {r["endpoint"] for r in parsed if r["endpoint"]}
    unknown_eps = {r["endpoint"] for r in parsed if r["name"] is None and r["endpoint"]}

    stopped_default: list[str] = []
    stopped_isolated: list[dict[str, str | None]] = []
    planned_stops: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    handled_eps: set[str] = set()

    def _stop(cmd: list[str], *, session: str, endpoint: str | None, cfg: Path | None) -> None:
        if dry_run:
            planned_stops.append({"cmd": cmd, "session": session, "endpoint": endpoint, "config": str(cfg) if cfg else None})
            return
        rc, _ = runner_fn(
            cmd,
            timeout_seconds=DEFAULT_REAP_STOP_TIMEOUT_SECONDS,
            env=sanitized_subprocess_env(),
            capture=True,
        )
        if rc != 0:
            failed.append({"session": session, "endpoint": endpoint, "config": str(cfg) if cfg else None, "rc": rc})
        elif cfg is None:
            stopped_default.append(session)
        else:
            stopped_isolated.append({"session": session, "endpoint": endpoint, "config": str(cfg)})

    for row in parsed:
        sess, ep = row["name"], row["endpoint"]
        if sess is None:
            continue
        _stop(["colab", "stop", "-s", sess], session=sess, endpoint=ep, cfg=None)
        if ep:
            handled_eps.add(ep)

    isolated, scanned = discover_isolated_config_sessions(resolved_root / "colab_sessions", max_runs=max_runs)
    for entry in isolated:
        cfg, sess, ep = entry["config"], entry["name"], entry["endpoint"]
        if ep and ep in handled_eps:
            continue
        if server_known:
            if not parsed:
                continue
            if active_eps and ep is not None and ep not in active_eps:
                continue
            if active_eps and ep is None and not unknown_eps:
                continue
        _stop(["colab", "--config", str(cfg), "stop", "-s", sess], session=sess, endpoint=ep, cfg=cfg)
        if ep:
            handled_eps.add(ep)

    return {
        "dry_run": bool(dry_run),
        "study_root": str(resolved_root),
        "sessions_rc": s_rc,
        "active_server_rows": parsed,
        "stopped_default": stopped_default,
        "stopped_isolated": stopped_isolated,
        "planned_stops": planned_stops,
        "failed": failed,
        "configs_scanned": scanned,
        "unmatched_orphans": sorted(ep for ep in unknown_eps if ep not in handled_eps),
    }


def build_units_from_args(args: argparse.Namespace) -> list[AnimaWorkUnit]:
    if args.wave is not None:
        config_specs: list[tuple[str, str | None]] = [(cfg.config_id, None) for cfg in list_wave_configs(args.wave)]
    elif args.configs:
        raw_specs: list[str] = []
        for item in args.configs:
            for part in str(item).split(","):
                cleaned = part.strip()
                if cleaned:
                    raw_specs.append(cleaned)
        if not raw_specs:
            raise ValueError("Specify at least one config in --configs")
        config_specs = [parse_config_spec(c) for c in raw_specs]
    else:
        raise ValueError("Specify --configs <id...> or --wave <1..4>")

    concept_spec = get_concept_spec(args.concept)
    gpu_list = parse_gpu_list(args.gpu)
    max_minutes = args.max_minutes
    if max_minutes is None:
        max_minutes = PREFLIGHT_MAX_MINUTES if args.preflight else DEFAULT_MAX_MINUTES

    if args.resume_full and len(config_specs) != 1:
        raise ValueError("--resume-full can only be used when launching a single config")

    units: list[AnimaWorkUnit] = []
    for idx, (cid, inline_lr_profile) in enumerate(config_specs):
        unit_gpu = gpu_list[idx % len(gpu_list)]
        effective_lr_profile = inline_lr_profile if inline_lr_profile is not None else args.lr_profile
        cfg = get_experiment_config(
            cid,
            lr_profile=effective_lr_profile,
            max_steps=args.max_steps,
            milestones=args.milestones,
            seed=args.seed,
            preflight=args.preflight,
            lr=args.lr,
            d_lr_mult=args.d_lr_mult,
            prior_lr_mult=args.prior_lr_mult,
            critic_kind=args.critic_kind,
            batch_size=args.batch_size,
            preset=args.preset,
        )
        run_id = args.run_id if (args.run_id and len(config_specs) == 1) else make_run_id(
            cfg.config_id,
            concept_spec.concept,
            seed=cfg.seed,
            lr_profile=cfg.lr_profile,
            preflight=args.preflight,
            suffix=args.suffix,
        )
        max_train_seeds = args.max_train_seeds
        if max_train_seeds is None and args.preflight:
            max_train_seeds = 4  # Fast 5-min preflight sanity probe unless overridden with --max-train-seeds 0
        units.append(
            AnimaWorkUnit(
                run_id=run_id,
                config=cfg,
                concept=concept_spec.concept,
                gpu=unit_gpu,
                timeout_seconds=max(300, int(max_minutes) * 60 - 180),
                max_train_seeds=None if (max_train_seeds is not None and max_train_seeds <= 0) else max_train_seeds,
                skip_negative_diag=bool(args.skip_negative_diag),
                skip_particle_samples=bool(args.skip_particle_samples),
                keep_all_full=bool(args.keep_all_full),
                teacher_cache_tar=str(Path(args.teacher_cache_tar).resolve()) if args.teacher_cache_tar else None,
                resume_full=str(Path(args.resume_full).resolve()) if args.resume_full else None,
                save_teacher_cache_tar=bool(args.save_teacher_cache_tar),
            )
        )
    return units


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="research/anima_raw_v20/colab_launch.py",
        description="2-GPU Google Colab launcher for Anima raw ParticleGAN unified_v20 experiments.",
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--study-root", type=Path, default=None, help=f"Study storage root (default: {DEFAULT_STUDY_ROOT})")
    parser.add_argument("--allow-low-space", action="store_true", help="Override root-filesystem <30 GiB guard")
    parser.add_argument("--status", action="store_true", dest="quick_status", help="Shorthand for `status` subcommand")
    parser.add_argument("--reap", action="store_true", dest="quick_reap", help="Shorthand for `reap` subcommand")
    parser.add_argument("--dry-run", action="store_true", dest="top_dry_run")

    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Launch 1-N Anima experiment configs across up to 2 Colab GPUs")
    p_run.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help=f"Config IDs with optional @<lr_profile> suffix (e.g. B_raw_v20_minimal@stock_01x; base IDs: {', '.join(EXPERIMENT_MATRIX)})",
    )
    p_run.add_argument("--wave", type=int, default=None, choices=(1, 2, 3, 4), help="Launch all configs in wave 1..4")
    p_run.add_argument("--concept", default="candlelit", choices=("candlelit", "bad_intent"))
    p_run.add_argument("--seed", type=int, default=1)
    p_run.add_argument(
        "--preset",
        default=None,
        choices=SUPPORTED_PRESETS,
        help=f"ParticleGAN preset (default: {DEFAULT_PRESET})",
    )
    p_run.add_argument("--lr-profile", default=None, choices=tuple(LR_PROFILES))
    p_run.add_argument("--lr", type=float, default=None)
    p_run.add_argument("--d-lr-mult", type=float, default=None)
    p_run.add_argument("--prior-lr-mult", type=float, default=None)
    p_run.add_argument("--critic-kind", default=None, choices=("conv", "mlp"))
    p_run.add_argument("--batch-size", type=int, default=None)
    p_run.add_argument("--preflight", action="store_true", help="Fast 128-step preflight probe (milestones 32,64,128)")
    p_run.add_argument("--max-steps", type=int, default=None)
    p_run.add_argument("--milestones", default=None, help="Comma-separated RAW milestone steps")
    p_run.add_argument("--max-train-seeds", type=int, default=None, help="Limit seeds per train row (0 = all 16)")
    p_run.add_argument("--run-id", default=None, help="Explicit run_id (only when launching 1 config)")
    p_run.add_argument("--suffix", default=None, help="Optional run_id suffix")
    p_run.add_argument("--skip-negative-diag", action="store_true")
    p_run.add_argument("--skip-particle-samples", action="store_true")
    p_run.add_argument("--keep-all-full", action="store_true")
    p_run.add_argument("--teacher-cache-tar", type=Path, default=None)
    p_run.add_argument("--save-teacher-cache-tar", action="store_true")
    p_run.add_argument("--resume-full", type=Path, default=None)
    p_run.add_argument(
        "--gpu",
        default=DEFAULT_GPU,
        help="Colab GPU tier or comma-separated per-worker list (default: A100; e.g. A100,H100 or A100,G4 or L4)",
    )
    p_run.add_argument(
        "--fallback-gpu",
        default="",
        help="Comma-separated fallback GPU tiers if allocation is refused (e.g. H100,G4,L4)",
    )
    p_run.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Parallel Colab workers (default: 2)")
    p_run.add_argument("--stagger-seconds", type=float, default=DEFAULT_STAGGER_SECONDS)
    p_run.add_argument("--boot-timeout", type=int, default=DEFAULT_BOOT_TIMEOUT)
    p_run.add_argument("--max-minutes", type=int, default=None, help="Watchdog max uptime (default: 110; 25 for preflight)")
    p_run.add_argument("--idle-grace-minutes", type=int, default=DEFAULT_IDLE_GRACE_MINUTES)
    p_run.add_argument("--stall-minutes", type=int, default=DEFAULT_STALL_MINUTES)
    p_run.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    p_run.add_argument("--anima-repo-url", default=DEFAULT_ANIMA_REPO_URL)
    p_run.add_argument("--anima-sha", default=DEFAULT_ANIMA_SHA)
    p_run.add_argument("--dry-run", action="store_true")

    sub.add_parser("status", help="Show active Colab sessions, CU balance, and isolated configs")

    p_reap = sub.add_parser("reap", help="Stop active Colab sessions in default and isolated study configs")
    p_reap.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.quick_status or args.command == "status":
        res = collect_status(study_root=args.study_root, allow_low_space=args.allow_low_space)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if (res["sessions_rc"] == 0 and res["usage_rc"] == 0) else 1

    if args.quick_reap or args.command == "reap":
        dry = bool(getattr(args, "dry_run", False) or args.top_dry_run)
        res = reap_sessions(study_root=args.study_root, dry_run=dry, allow_low_space=args.allow_low_space)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if (not res["failed"] and not res["unmatched_orphans"]) else 1

    if args.command == "run":
        units = build_units_from_args(args)
        max_minutes = args.max_minutes
        if max_minutes is None:
            max_minutes = PREFLIGHT_MAX_MINUTES if args.preflight else DEFAULT_MAX_MINUTES
        res = execute_launch(
            args.repo_root,
            units,
            study_root=args.study_root,
            workers=args.workers,
            fallback_gpus=parse_gpu_list(args.fallback_gpu, allow_empty=True),
            stagger_seconds=args.stagger_seconds,
            boot_timeout=args.boot_timeout,
            max_minutes=max_minutes,
            idle_grace_minutes=args.idle_grace_minutes,
            stall_minutes=args.stall_minutes,
            repo_url=args.repo_url,
            anima_repo_url=args.anima_repo_url,
            anima_sha=args.anima_sha,
            dry_run=bool(args.dry_run or args.top_dry_run),
            allow_low_space=args.allow_low_space,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        if res.get("dry_run"):
            return 0
        return 0 if all(r.get("run_rc") == 0 for r in res.get("results", [])) else 1

    build_parser().print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
