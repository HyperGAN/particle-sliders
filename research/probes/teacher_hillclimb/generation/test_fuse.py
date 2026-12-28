"""Synthetic CPU checks. No model, image cache or diffusers dependency."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import fuse, render

pytestmark = pytest.mark.research
EDIT = np.array([[0.7, 0.1, -0.4], [-0.25, 0, 0.5], [0, -1, 1], [-0.2, 0.2, 0.1]])


@pytest.mark.parametrize("bias", [True, False])
def test_fold(bias):
    rng = torch.Generator().manual_seed(19)
    x = torch.randn(2, 5, 7, 9, generator=rng, dtype=torch.float64)
    kernel = torch.randn(3, 5, 3, 3, generator=rng, dtype=x.dtype).to(
        memory_format=torch.channels_last
    )
    b = torch.randn(3, generator=rng, dtype=x.dtype) if bias else None

    def rgb(kernel, b):
        y = torch.nn.functional.conv2d(x, kernel, b, padding=1)
        return y.permute(0, 2, 3, 1).numpy() / 2 + 0.5

    u = rgb(kernel, b)
    design = np.concatenate([u, np.ones_like(u[..., :1])], axis=-1)
    for alpha in (0.0, 0.5, 1.0):
        k, offset = fuse.fold(kernel, b, EDIT, alpha)
        assert k.data_ptr() != kernel.data_ptr()
        assert k.stride() == kernel.stride()
        if bias:
            assert offset.data_ptr() != b.data_ptr()
        actual = rgb(k, offset)
        np.testing.assert_allclose(
            actual, u + alpha * (design @ EDIT), rtol=0, atol=1e-12
        )
        if not alpha:
            assert actual.tobytes() == u.tobytes()
    assert rgb(kernel, b).tobytes() == u.tobytes()


@pytest.fixture
def mock_render(monkeypatch):
    layer = torch.nn.Conv2d(5, 3, 3, stride=2, padding=2, dilation=2).to(
        memory_format=torch.channels_last
    )
    pipe = SimpleNamespace(vae=SimpleNamespace(decoder=SimpleNamespace(conv_out=layer)))
    x = (
        torch.linspace(-4, 4, 5 * 13 * 11)
        .reshape(1, 5, 13, 11)
        .to(memory_format=torch.channels_last)
    )
    calls = []

    def one(p, scene, effect, action):
        assert p is pipe
        calls.append((scene, effect, action))
        return layer(x).detach().permute(0, 2, 3, 1).numpy()[0] / 2 + 0.5

    cached = one(pipe, 7, "off", 0)
    calls.clear()
    monkeypatch.setattr(render, "verify_model", lambda model: calls.append(model))
    monkeypatch.setattr(render, "pipeline", lambda model: pipe)
    monkeypatch.setattr(render, "load", lambda cache, scene: cached)
    monkeypatch.setattr(render, "one", one)
    return layer, cached, calls


def test_verify(mock_render):
    layer, cached, calls = mock_render
    params = [p.detach().clone() for p in layer.parameters()]
    report = fuse.verify(Path("model"), Path("cache"), {"a": EDIT, "b": -EDIT}, 7)
    assert calls == [Path("model"), (7, "off", 0)]
    assert not layer._forward_pre_hooks
    assert all(
        torch.equal(a, b) for a, b in zip(params, layer.parameters(), strict=True)
    )
    assert json.loads(json.dumps(report)) == report
    assert report["neutral_sha256"] == hashlib.sha256(cached.tobytes()).hexdigest()
    assert report["scene"] == 7 and report["off_bitwise"]
    assert report["max_abs"] <= 5e-5
    assert set(report["errors_by_weight"]) == {"a", "b"}
    for errors in report["errors_by_weight"].values():
        assert len(errors) == 3 and errors[0] == 0


@pytest.mark.parametrize(
    "failure", ["neutral mismatch", "OFF changed", "decoder fusion mismatch"]
)
def test_rejects_mismatch(mock_render, monkeypatch, failure):
    layer, cached, _ = mock_render
    original = fuse.fold

    def broken(kernel, bias, w, alpha):
        k, b = original(kernel, bias, w, alpha)
        if failure == "OFF changed" or alpha == 0.5:
            b += 0.01
        return k, b

    if failure == "neutral mismatch":
        cached[0, 0] += 1
    monkeypatch.setattr(fuse, "fold", broken)
    with pytest.raises(ValueError, match=failure):
        fuse.verify(Path("model"), Path("cache"), {"a": EDIT}, 7)
    assert not layer._forward_pre_hooks
