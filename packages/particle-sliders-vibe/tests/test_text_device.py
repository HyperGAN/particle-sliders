"""Exercise text resource admission and release without allocating a CUDA model."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from particle_sliders_vibe import text_device as device


def test_16gib_host_admits_small_model_and_dynamic_pressure_unwinds(
    monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(device.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(uuid="test-gpu", total_memory=24 * 2**30),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (20 * 2**30, 24 * 2**30))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *_: None)
    available = 12
    monkeypatch.setattr(
        device,
        "memory_gib",
        lambda path, field: available if field == "MemAvailable" else 1,
    )
    with pytest.raises(RuntimeError, match="1.0 GiB host free"):
        with device.gpu_slot("inkling-2-mini"):
            available = 1
            device.check_resources()
    available = 12
    with device.gpu_slot("inkling-2-mini"):
        device.check_resources()


@pytest.mark.parametrize("keep_gpu", [False, True])
def test_writer_pause_follows_the_model_gpu_lifetime(monkeypatch, keep_gpu):
    torch = pytest.importorskip("torch")
    text_model = pytest.importorskip("particle_sliders_vibe.text_model")

    events = []

    @contextmanager
    def slot(name):
        events.append("lock")
        try:
            yield
        finally:
            events.append("unlock")

    def load(name, snapshot):
        events.append("load")
        return SimpleNamespace(
            mixer=SimpleNamespace(close=lambda: events.append("close")),
            keep_gpu_during_prompt_writing=keep_gpu,
        )

    monkeypatch.setattr(device, "gpu_slot", slot)
    monkeypatch.setattr(text_model.TextModel, "load", load)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("clear"))
    with device.text_host("inkling-2-mini", "snapshot") as host:
        loaded = host.host
        with host.pause_for_writer():
            assert host.host is (loaded if keep_gpu else None)
            events.append("write")
    admission = ["lock", "load", "close", "clear", "unlock"]
    if keep_gpu:
        assert events == admission[:2] + ["write"] + admission[2:]
    else:
        assert events == admission + ["write"] + admission

    events.clear()
    with pytest.raises(ValueError, match="writer"):
        with device.text_host("inkling-2-mini", "snapshot") as host:
            with host.pause_for_writer():
                raise ValueError("writer failed")
    assert events == admission


def test_dual_gpu_backend_locks_both_devices_and_releases_on_pressure(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    limits = device.TextGpuLimits(42, 39, 108, 82)
    monkeypatch.setattr(device, "text_backend", lambda _: SimpleNamespace(dual_gpu_limits=limits))
    monkeypatch.setattr(device.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(
        uuid=("gpu-b", "gpu-a")[i], total_memory=48 * 2**30))
    monkeypatch.setattr(device, "memory_gib", lambda *_: 100)
    free = [46, 48]
    caps = []
    locks = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (free[i] * 2**30, 48 * 2**30))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda cap, i: caps.append((i, cap)))
    monkeypatch.setattr(device.fcntl, "flock", lambda lock, _: locks.append(lock))

    with pytest.raises(RuntimeError, match="3.0 GiB GPU free"):
        with device.gpu_slot("qwen4-fixture"):
            assert [device.Path(lock.name).stem for lock in locks] == ["gpu-a", "gpu-b"]
            assert caps == [(0, 41 / 48), (1, 42 / 48)]
            free[1] = 3
            device.check_resources()
    assert all(lock.closed for lock in locks)
