"""Crash-proof kernel-FD scheduler, ordered GPU flock leasing, and MEMORY.md admission.

Key invariants:
- Passes an inherited ``SLIDER_FORGE_LEASE_FD`` kernel flock FD across subprocess
  boundaries via ``pass_fds`` with ``start_new_session=True``.
- Verifies live process identity via Linux ``/proc/<pid>/stat`` start-ticks so
  coordinator crashes or PID recycling never spawn duplicate GPU work.
- Acquires GPU locks strictly in ascending order (``gpu0 -> gpu1``) with a
  2-hour (``7200s``) display-safety cap sending ``SIGUSR1`` at ``T - 120s`` for
  clean checkpoint preemption.
- Enforces ``MEMORY.md`` VRAM/RAM admission using ``/proc/meminfo`` + cgroup v1/v2
  and runs child workers at ``nice -n 10`` using isolated ``--runtime-python``.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

DISPLAY_SAFE_MAX_SECONDS = 7200
DEFAULT_PREEMPT_LEAD_SECONDS = 120
DEFAULT_NICE_LEVEL = 10
DEFAULT_COLAB_MAX_WORKERS = 2
LEASE_FD_ENV = "SLIDER_FORGE_LEASE_FD"

# Empirically measured Colab GPU specs mirroring ParticleGAN:ops/colab_forge.py.
COLAB_GPU_SPECS: dict[str, dict[str, Any]] = {
    "cpu": {"cuda_model": None, "vram_gb": 0.0, "vram_mb": 0, "cu_per_hr": 0.07},
    "T4": {"cuda_model": "Tesla T4", "vram_gb": 15.6, "vram_mb": 15360, "cu_per_hr": 1.15},
    "L4": {"cuda_model": "NVIDIA L4", "vram_gb": 23.7, "vram_mb": 23034, "cu_per_hr": 1.94},
    "G4": {"cuda_model": "NVIDIA G4", "vram_gb": 24.0, "vram_mb": 24576, "cu_per_hr": 3.00},
    "A100": {"cuda_model": "NVIDIA A100-SXM4-40GB", "vram_gb": 40.0, "vram_mb": 40960, "cu_per_hr": 6.80},
    "H100": {"cuda_model": "NVIDIA H100 80GB HBM3", "vram_gb": 80.0, "vram_mb": 81920, "cu_per_hr": 12.00},
}

_GIB_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*GiB", re.IGNORECASE)


class LeaseError(RuntimeError):
    """Raised when a kernel lease or GPU lock cannot be acquired."""


class ResourceAdmissionError(RuntimeError):
    """Raised when host RAM or GPU VRAM budgets cannot admit a job."""


def read_proc_start_ticks(pid: int) -> int | None:
    """Read Linux ``/proc/<pid>/stat`` field 22 (process start ticks since boot)."""
    if pid <= 0:
        return None
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_text(encoding="utf-8")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen == -1:
        return None
    rest = raw[rparen + 2 :].split()
    # Field 3 is index 0 in `rest`, so field 22 (starttime) is index 19.
    if len(rest) <= 19:
        return None
    try:
        return int(rest[19])
    except ValueError:
        return None


def detect_host_ram_gib(
    *,
    meminfo_path: Path = Path("/proc/meminfo"),
    cgroup_v2_dir: Path = Path("/sys/fs/cgroup"),
    cgroup_v1_dir: Path = Path("/sys/fs/cgroup/memory"),
) -> dict[str, float]:
    """Read available/total host RAM GiB respecting Linux cgroup v1/v2 limits."""
    mem_total_gib = 0.0
    mem_avail_gib = 0.0
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "MemTotal:":
                mem_total_gib = int(parts[1]) / (1024.0 * 1024.0)
            elif len(parts) >= 2 and parts[0] == "MemAvailable:":
                mem_avail_gib = int(parts[1]) / (1024.0 * 1024.0)
    except OSError:
        pass

    cgroup_avail_gib: float | None = None
    # cgroup v2 check
    v2_max = cgroup_v2_dir / "memory.max"
    v2_cur = cgroup_v2_dir / "memory.current"
    if v2_max.is_file() and v2_cur.is_file():
        try:
            max_txt = v2_max.read_text(encoding="utf-8").strip()
            if max_txt.isdigit():
                limit_bytes = int(max_txt)
                cur_bytes = int(v2_cur.read_text(encoding="utf-8").strip())
                cgroup_avail_gib = max(0.0, (limit_bytes - cur_bytes) / (1024.0 ** 3))
        except (OSError, ValueError):
            pass

    # cgroup v1 fallback
    if cgroup_avail_gib is None:
        v1_max = cgroup_v1_dir / "memory.limit_in_bytes"
        v1_cur = cgroup_v1_dir / "memory.usage_in_bytes"
        if v1_max.is_file() and v1_cur.is_file():
            try:
                limit_bytes = int(v1_max.read_text(encoding="utf-8").strip())
                cur_bytes = int(v1_cur.read_text(encoding="utf-8").strip())
                # Ignore sentinel "unlimited" ~2^63 values.
                if 0 < limit_bytes < (1 << 50):
                    cgroup_avail_gib = max(0.0, (limit_bytes - cur_bytes) / (1024.0 ** 3))
            except (OSError, ValueError):
                pass

    effective_avail = mem_avail_gib
    if cgroup_avail_gib is not None and (effective_avail == 0.0 or cgroup_avail_gib < effective_avail):
        effective_avail = cgroup_avail_gib

    return {
        "mem_total_gib": round(mem_total_gib, 3),
        "mem_available_gib": round(mem_avail_gib, 3),
        "cgroup_available_gib": None if cgroup_avail_gib is None else round(cgroup_avail_gib, 3),
        "effective_available_gib": round(effective_avail, 3),
    }


def parse_memory_md(path: str | Path) -> list[dict[str, Any]]:
    """Parse planning budget rows from a ``MEMORY.md`` Markdown table."""
    rows: list[dict[str, Any]] = []
    text = Path(path).read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or stripped.startswith("| ---") or stripped.startswith("|---"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 4 or cells[0].lower().startswith("operation"):
            continue
        vram_match = _GIB_RE.search(cells[2])
        ram_match = _GIB_RE.search(cells[3])
        gpu_count: int | None = None
        if cells[1].isdigit():
            gpu_count = int(cells[1])
        rows.append({
            "profile": cells[0].replace("**", "").strip(),
            "gpus": gpu_count,
            "vram_gib_per_gpu": float(vram_match.group(1)) if vram_match else None,
            "host_ram_gib": float(ram_match.group(1)) if ram_match else None,
        })
    return rows


@dataclass(frozen=True)
class ResourceRequest:
    gpus: tuple[int, ...] = ()
    vram_gib_per_gpu: float = 0.0
    host_ram_gib: float = 1.0
    allow_cpu: bool = True
    display_safe_max_seconds: int = DISPLAY_SAFE_MAX_SECONDS


@dataclass(frozen=True)
class AdmissionDecision:
    admitted: bool
    reason: str
    effective_ram_gib: float
    required_ram_gib: float
    gpu_indices: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "reason": self.reason,
            "effective_ram_gib": self.effective_ram_gib,
            "required_ram_gib": self.required_ram_gib,
            "gpu_indices": list(self.gpu_indices),
        }


def admit_resources(
    request: ResourceRequest,
    *,
    available_ram_gib: float | None = None,
    available_vram_gib: Mapping[int, float] | None = None,
    active_gpu_leases: int = 0,
    gpu_host_headroom_gib: float = 4.0,
    local_gpus_enabled: bool = False,
) -> AdmissionDecision:
    """Decide whether current host RAM and GPU VRAM can safely admit *request*.

    By default ``local_gpus_enabled=False`` to keep local workstation GPUs
    untouched; GPU work targets the 2-worker ``colab`` pool unless local GPUs
    are explicitly opted in.
    """
    ordered_gpus = tuple(sorted(set(request.gpus)))
    if ordered_gpus and not local_gpus_enabled:
        return AdmissionDecision(
            admitted=False,
            reason=(
                "local GPUs disabled by default compute policy (local_gpus_enabled=False); "
                "route GPU workloads to backend='colab' or pass local_gpus_enabled=True explicitly"
            ),
            effective_ram_gib=round(
                detect_host_ram_gib()["effective_available_gib"] if available_ram_gib is None else available_ram_gib,
                3,
            ),
            required_ram_gib=round(request.host_ram_gib, 3),
            gpu_indices=ordered_gpus,
        )
    if available_ram_gib is None:
        available_ram_gib = detect_host_ram_gib()["effective_available_gib"]
    headroom = gpu_host_headroom_gib if (active_gpu_leases > 0 or len(ordered_gpus) > 0) else 0.5
    required_ram = request.host_ram_gib + headroom
    if available_ram_gib < required_ram:
        return AdmissionDecision(
            admitted=False,
            reason=f"insufficient host RAM: need {required_ram:.2f} GiB (incl. {headroom:.2f} GiB headroom), "
            f"available {available_ram_gib:.2f} GiB",
            effective_ram_gib=round(available_ram_gib, 3),
            required_ram_gib=round(required_ram, 3),
            gpu_indices=ordered_gpus,
        )
    if ordered_gpus and request.vram_gib_per_gpu > 0:
        vram_map = dict(available_vram_gib or {})
        for idx in ordered_gpus:
            free = vram_map.get(idx)
            if free is not None and free < request.vram_gib_per_gpu:
                return AdmissionDecision(
                    admitted=False,
                    reason=f"insufficient VRAM on gpu{idx}: need {request.vram_gib_per_gpu:.2f} GiB, "
                    f"available {free:.2f} GiB",
                    effective_ram_gib=round(available_ram_gib, 3),
                    required_ram_gib=round(required_ram, 3),
                    gpu_indices=ordered_gpus,
                )
    return AdmissionDecision(
        admitted=True,
        reason="admitted",
        effective_ram_gib=round(available_ram_gib, 3),
        required_ram_gib=round(required_ram, 3),
        gpu_indices=ordered_gpus,
    )


def verify_lease_liveness(lock_path: str | Path) -> dict[str, Any]:
    """Check kernel flock ownership and Linux ``/proc/<pid>/stat`` start-tick identity."""
    path = Path(lock_path)
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    metadata: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}

    if not path.exists():
        return {"alive": False, "lock_held": False, "reason": "lock_file_absent", "metadata": metadata}

    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    lock_held = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            lock_held = False
        except BlockingIOError:
            lock_held = True
    finally:
        os.close(fd)

    pid = metadata.get("pid")
    recorded_ticks = metadata.get("start_ticks")
    live_ticks = read_proc_start_ticks(pid) if isinstance(pid, int) else None
    pid_matches = (
        isinstance(pid, int)
        and live_ticks is not None
        and (recorded_ticks is None or live_ticks == recorded_ticks)
    )
    return {
        "alive": lock_held,
        "lock_held": lock_held,
        "pid": pid,
        "recorded_start_ticks": recorded_ticks,
        "live_start_ticks": live_ticks,
        "pid_matches": pid_matches,
        "stale_metadata": (not lock_held) and bool(metadata),
        "metadata": metadata,
    }


def fence_orphan_group(pgid: int, expected_pid: int, expected_start_ticks: int | None) -> bool:
    """Safely SIGTERM a verified orphan process group (never kills reused PIDs)."""
    if pgid <= 1 or expected_pid <= 1 or expected_pid == os.getpid():
        return False
    live_ticks = read_proc_start_ticks(expected_pid)
    if live_ticks is None:
        return False
    if expected_start_ticks is not None and live_ticks != expected_start_ticks:
        return False
    try:
        os.killpg(pgid, signal.SIGTERM)
        return True
    except ProcessLookupError:
        return False


class GpuLeasePool:
    """Ordered display-safe ``gpu0 -> gpu1`` flock leasing with kernel-FD inheritance."""

    def __init__(
        self,
        lock_dir: str | Path | None = None,
        *,
        display_safe_max_seconds: int = DISPLAY_SAFE_MAX_SECONDS,
        preempt_lead_seconds: int = DEFAULT_PREEMPT_LEAD_SECONDS,
    ) -> None:
        self.lock_dir = (
            Path(lock_dir).expanduser().resolve()
            if lock_dir is not None
            else (Path.home() / ".cache" / "slider-forge").resolve()
        )
        self.display_safe_max_seconds = display_safe_max_seconds
        self.preempt_lead_seconds = preempt_lead_seconds

    def gpu_lock_path(self, gpu_index: int) -> Path:
        if gpu_index < 0:
            raise ValueError(f"gpu_index must be >= 0, got {gpu_index}")
        return self.lock_dir / f"gpu{gpu_index}.lock"

    @contextmanager
    def acquire_ordered(self, gpu_indices: Sequence[int], *, nonblocking: bool = True) -> Iterator[list[int]]:
        """Acquire GPU locks strictly in ascending ``gpu0 -> gpu1`` order."""
        ordered = sorted(set(int(i) for i in gpu_indices))
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        fds: list[int] = []
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
        try:
            for idx in ordered:
                path = self.gpu_lock_path(idx)
                fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
                try:
                    fcntl.flock(fd, flags)
                except BlockingIOError as exc:
                    os.close(fd)
                    raise LeaseError(f"gpu{idx} lease busy ({path})") from exc
                fds.append(fd)
            yield fds
        finally:
            for fd in reversed(fds):
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)


def choose_colab_gpu(vram_gib_required: float, *, gpu_policy: str = "auto") -> str:
    """Right-size a Colab GPU target matching ``ParticleGAN:ops/colab_forge.py`` VRAM ceilings."""
    policy = gpu_policy.strip()
    if policy.lower() != "auto":
        key = "cpu" if policy.lower() == "cpu" else policy.upper()
        if key not in COLAB_GPU_SPECS:
            raise ValueError(f"unsupported Colab GPU {gpu_policy!r}; known: {sorted(COLAB_GPU_SPECS)}")
        return key
    if vram_gib_required <= 0.0:
        return "cpu"
    req_mb = int(vram_gib_required * 1024)
    for tier in ("T4", "L4", "A100", "H100"):
        if req_mb <= COLAB_GPU_SPECS[tier]["vram_mb"]:
            return tier
    raise ResourceAdmissionError(
        f"requested {vram_gib_required:.1f} GiB VRAM exceeds max Colab H100 capacity (80 GiB)"
    )


@dataclass(frozen=True)
class ColabPoolConfig:
    backend: str = "colab"
    max_workers: int = DEFAULT_COLAB_MAX_WORKERS
    default_gpu: str = "L4"
    max_minutes: int = 120
    watchdog_unassign_enabled: bool = True

    def __post_init__(self) -> None:
        if self.backend != "colab":
            raise ValueError(f"ColabPoolConfig.backend must be 'colab', got {self.backend!r}")
        if self.max_workers < 1 or self.max_workers > 2:
            raise ValueError(f"Colab pool max_workers must be 1..2, got {self.max_workers}")
        if self.default_gpu not in COLAB_GPU_SPECS:
            raise ValueError(f"unknown default_gpu {self.default_gpu!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "max_workers": self.max_workers,
            "default_gpu": self.default_gpu,
            "max_minutes": self.max_minutes,
            "watchdog_unassign_enabled": self.watchdog_unassign_enabled,
        }


class ColabBackendDispatcher:
    """First-class 2-GPU Colab worker-slot dispatcher (zero local GPU usage)."""

    def __init__(self, lease_dir: str | Path, config: ColabPoolConfig | None = None) -> None:
        self.lease_dir = Path(lease_dir).resolve()
        self.config = config or ColabPoolConfig()

    @contextmanager
    def acquire_worker_slot(self, *, nonblocking: bool = True) -> Iterator[int]:
        """Acquire one of the ``max_workers`` (default 2) Colab worker slot locks."""
        self.lease_dir.mkdir(parents=True, exist_ok=True)
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
        for slot in range(self.config.max_workers):
            lock_path = self.lease_dir / f"colab-worker-{slot}.lock"
            fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, flags)
            except BlockingIOError:
                os.close(fd)
                continue
            try:
                yield slot
                return
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)
        raise LeaseError(f"all {self.config.max_workers} Colab GPU worker slots busy in {self.lease_dir}")

    def build_dispatch_spec(
        self,
        *,
        job_id: str,
        command_argv: Sequence[str],
        vram_gib_required: float = 0.0,
        gpu_policy: str = "auto",
        slot: int = 0,
    ) -> dict[str, Any]:
        gpu = choose_colab_gpu(vram_gib_required, gpu_policy=gpu_policy) if vram_gib_required > 0 or gpu_policy != "auto" else self.config.default_gpu
        spec = COLAB_GPU_SPECS[gpu]
        return {
            "backend": "colab",
            "job_id": job_id,
            "worker_slot": slot,
            "max_workers": self.config.max_workers,
            "gpu": gpu,
            "vram_mb": spec["vram_mb"],
            "cu_per_hr": spec["cu_per_hr"],
            "max_minutes": self.config.max_minutes,
            "watchdog_unassign_enabled": self.config.watchdog_unassign_enabled,
            "local_cuda_visible_devices": "",
            "command_argv": list(command_argv),
        }


class StageSupervisor:
    """Crash-proof subprocess runner holding kernel flock FD across ``pass_fds``.

    Defaults to ``local_gpus_enabled=False`` so local workstation GPUs stay
    strictly untouched (sets ``CUDA_VISIBLE_DEVICES=""`` unless explicitly opted in).
    """

    def __init__(
        self,
        lease_dir: str | Path,
        *,
        display_safe_max_seconds: int = DISPLAY_SAFE_MAX_SECONDS,
        preempt_lead_seconds: int = DEFAULT_PREEMPT_LEAD_SECONDS,
        nice_level: int = DEFAULT_NICE_LEVEL,
        local_gpus_enabled: bool = False,
        colab_config: ColabPoolConfig | None = None,
    ) -> None:
        self.lease_dir = Path(lease_dir).resolve()
        self.local_gpus_enabled = bool(local_gpus_enabled)
        self.colab = ColabBackendDispatcher(self.lease_dir, config=colab_config)
        self.gpu_pool = GpuLeasePool(
            self.lease_dir,
            display_safe_max_seconds=display_safe_max_seconds,
            preempt_lead_seconds=preempt_lead_seconds,
        )
        self.display_safe_max_seconds = display_safe_max_seconds
        self.preempt_lead_seconds = preempt_lead_seconds
        self.nice_level = nice_level

    def run_isolated(
        self,
        *,
        job_id: str,
        runtime_python: str,
        module_or_script_args: Sequence[str],
        cwd: str | Path,
        gpu_indices: Sequence[int] = (),
        extra_env: Mapping[str, str] | None = None,
        max_seconds: float | None = None,
        preempt_lead_seconds: float | None = None,
        use_nice: bool = True,
        backend: str = "local-cpu",
        vram_gib_required: float = 0.0,
        colab_gpu: str = "auto",
    ) -> dict[str, Any]:
        """Dispatch an isolated ``--runtime-python`` worker under a kernel flock FD.

        - ``backend='local-cpu'`` (default): forces ``CUDA_VISIBLE_DEVICES=''`` and
          rejects any local ``gpu_indices`` unless ``local_gpus_enabled=True``.
        - ``backend='colab'``: acquires one of the 2 Colab worker slots and returns
          a validated Colab dispatch plan without touching local GPUs.
        - ``backend='local-gpu'``: requires explicit ``local_gpus_enabled=True``
          and acquires ordered ``gpu0 -> gpu1`` flock leases.
        """
        if backend == "colab":
            with self.colab.acquire_worker_slot(nonblocking=True) as slot:
                spec = self.colab.build_dispatch_spec(
                    job_id=job_id,
                    command_argv=[runtime_python, *module_or_script_args],
                    vram_gib_required=vram_gib_required,
                    gpu_policy=colab_gpu,
                    slot=slot,
                )
                return {
                    "job_id": job_id,
                    "backend": "colab",
                    "exec_status": "planned_colab_dispatch",
                    "exit_code": 0,
                    "preempted": False,
                    "dispatch": spec,
                }

        if (gpu_indices or backend == "local-gpu") and not self.local_gpus_enabled:
            raise LeaseError(
                "local GPUs are disabled by default compute policy (local_gpus_enabled=False); "
                "use backend='colab' or pass local_gpus_enabled=True explicitly"
            )

        self.lease_dir.mkdir(parents=True, exist_ok=True)
        lease_path = self.lease_dir / f"job-{job_id}.lease"
        meta_path = lease_path.with_suffix(lease_path.suffix + ".meta.json")

        lease_fd = os.open(str(lease_path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            try:
                fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise LeaseError(f"job {job_id!r} already holds active kernel lease {lease_path}") from exc

            os.set_inheritable(lease_fd, True)
            with self.gpu_pool.acquire_ordered(gpu_indices, nonblocking=True) as gpu_fds:
                for gfd in gpu_fds:
                    os.set_inheritable(gfd, True)

                argv: list[str] = []
                if use_nice:
                    argv.extend(["nice", "-n", str(self.nice_level)])
                argv.append(runtime_python)
                argv.extend(module_or_script_args)

                env = dict(os.environ)
                env.update(extra_env or {})
                env[LEASE_FD_ENV] = str(lease_fd)
                if gpu_indices and self.local_gpus_enabled:
                    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in sorted(set(gpu_indices)))
                else:
                    env["CUDA_VISIBLE_DEVICES"] = ""

                t0 = time.monotonic()
                proc = subprocess.Popen(
                    argv,
                    cwd=str(cwd),
                    env=env,
                    pass_fds=(lease_fd, *gpu_fds),
                    start_new_session=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                pgid = os.getpgid(proc.pid)
                start_ticks = read_proc_start_ticks(proc.pid)
                meta = {
                    "job_id": job_id,
                    "pid": proc.pid,
                    "pgid": pgid,
                    "start_ticks": start_ticks,
                    "gpu_indices": sorted(set(gpu_indices)),
                    "lease_fd": lease_fd,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                    "command_argv": argv,
                }
                meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

                limit = float(self.display_safe_max_seconds if max_seconds is None else max_seconds)
                lead = float(self.preempt_lead_seconds if preempt_lead_seconds is None else preempt_lead_seconds)
                sigusr1_after = max(0.0, limit - lead)
                preempted = False

                try:
                    stdout, stderr = proc.communicate(timeout=sigusr1_after if limit > 0 else None)
                except subprocess.TimeoutExpired:
                    preempted = True
                    try:
                        os.killpg(pgid, signal.SIGUSR1)
                    except ProcessLookupError:
                        pass
                    grace = max(0.2, min(lead, 30.0))
                    try:
                        stdout, stderr = proc.communicate(timeout=grace)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(pgid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        stdout, stderr = proc.communicate(timeout=5.0)

                wall = round(time.monotonic() - t0, 4)
                rc = proc.returncode
                exec_status = "preempted" if preempted else ("completed" if rc == 0 else "failed")
                return {
                    "job_id": job_id,
                    "backend": backend,
                    "pid": proc.pid,
                    "pgid": pgid,
                    "start_ticks": start_ticks,
                    "exit_code": rc,
                    "exec_status": exec_status,
                    "preempted": preempted,
                    "wall_seconds": wall,
                    "stdout": stdout,
                    "stderr": stderr,
                    "command_argv": argv,
                }
        finally:
            try:
                fcntl.flock(lease_fd, fcntl.LOCK_UN)
            finally:
                os.close(lease_fd)
            meta_path.unlink(missing_ok=True)
