"""Bounded, cancellable CUDA admission shared by local text jobs on the same GPU."""

import fcntl
import gc
import math
import os
import tempfile
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path

from .text_backend import TextGpuLimits, text_backend


GPU_LIMITS = {
    "glimmer": TextGpuLimits(26, 20, 72, 16),
    "tiny-aya": TextGpuLimits(10, 9, 24, 8),
    "inkling-2-mini": TextGpuLimits(20, 13, 40, 8),  # Packed experts with native mmap placement
}


def memory_gib(file, field):
    for line in Path(file).read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError(f"Cannot determine {field} from {file}")


_resource_check = ContextVar("text_gpu_resource_check", default=None)


def check_resources():
    """Cooperate with the GPU admission guard at model and optimizer boundaries."""
    check = _resource_check.get()
    if check is not None:
        check()


@contextmanager
def gpu_slot(model):
    import torch

    limits = GPU_LIMITS.get(model)
    if limits is None:
        backend = text_backend(model)
        if backend is None:
            raise ValueError(f"No text Vibe backend is installed for {model}")
        limits = backend.gpu_limits
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one GPU with CUDA_VISIBLE_DEVICES")
    props = torch.cuda.get_device_properties(0)
    device = str(props.uuid)
    reserve = 5
    host_reserve = float(os.getenv("PARTICLE_TEXT_HOST_RESERVE_GIB", "2"))
    if not math.isfinite(host_reserve) or host_reserve <= 0:
        raise ValueError("PARTICLE_TEXT_HOST_RESERVE_GIB must be finite and positive")
    directory = Path(tempfile.gettempdir()) / f"particle-sliders-text-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    parent = os.getppid()
    with (directory / (device + ".lock")).open("a") as lock:
        # Another admitted text job owns the device until its model is released.
        # Start the memory admission timeout after that job has actually exited.
        fcntl.flock(lock, fcntl.LOCK_EX)
        deadline = time.monotonic() + 90
        while True:
            free = torch.cuda.mem_get_info(0)[0] / 2**30
            host = memory_gib("/proc/meminfo", "MemAvailable")
            if free >= limits.min_gpu_gib + reserve and host >= host_reserve + limits.load_headroom_gib:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"No shared GPU slot for {model} ({free:.1f} GiB GPU and {host:.1f} GiB host available)"
                )
            time.sleep(2)
        cap = min(limits.max_gpu_gib, free - reserve)
        torch.cuda.set_per_process_memory_fraction(cap * 2**30 / props.total_memory, 0)
        next_check = 0.0

        def check():
            nonlocal next_check
            now = time.monotonic()
            if now < next_check:
                return
            next_check = now + 0.5
            if os.getppid() != parent:
                raise RuntimeError("The local text worker's parent exited")
            free_gpu = torch.cuda.mem_get_info(0)[0] / 2**30
            available = memory_gib("/proc/meminfo", "MemAvailable")
            rss = memory_gib("/proc/self/status", "VmRSS")
            if free_gpu < reserve or available < host_reserve or rss > limits.max_rss_gib:
                raise RuntimeError(
                    f"Local text worker reached its resource limit for {model}: "
                    f"{free_gpu:.1f} GiB GPU free, {available:.1f} GiB host free, "
                    f"{rss:.1f} GiB RSS (limits {reserve}, {host_reserve:g}, {limits.max_rss_gib} GiB)"
                )

        token = _resource_check.set(check)
        try:
            yield
        finally:
            _resource_check.reset(token)


class _TextHost:
    """Own both the GPU slot and the model so remote prompt writing can release both."""

    def __init__(self, model, snapshot):
        self.model_name = model
        self.snapshot = snapshot
        self.stack = ExitStack()
        self.host = None

    def __getattr__(self, name):
        return getattr(self.host, name)

    def load(self):
        from .text_model import TextModel

        self.stack.enter_context(gpu_slot(self.model_name))
        self.stack.callback(self.unload)
        self.host = TextModel.load(self.model_name, self.snapshot)
        check_resources()

    def unload(self):
        import torch

        try:
            if self.host is not None:
                self.host.mixer.close()
        finally:
            self.host = None
            gc.collect()
            torch.cuda.empty_cache()

    @contextmanager
    def pause_for_writer(self):
        self.stack.close()
        yield
        self.load()


@contextmanager
def text_host(model, snapshot):
    session = _TextHost(model, snapshot)
    with session.stack:
        session.load()
        yield session
