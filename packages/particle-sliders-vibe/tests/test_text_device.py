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


def test_writer_pause_drops_slot_and_model_then_reloads(monkeypatch):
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
            mixer=SimpleNamespace(close=lambda: events.append("close"))
        )

    monkeypatch.setattr(device, "gpu_slot", slot)
    monkeypatch.setattr(text_model.TextModel, "load", load)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("clear"))
    with device.text_host("inkling-2-mini", "snapshot") as host:
        with host.pause_for_writer():
            assert host.host is None
            events.append("write")
    admission = ["lock", "load", "close", "clear", "unlock"]
    assert events == admission + ["write"] + admission

    events.clear()
    with pytest.raises(ValueError, match="writer"):
        with device.text_host("inkling-2-mini", "snapshot") as host:
            with host.pause_for_writer():
                raise ValueError("writer failed")
    assert events == admission
