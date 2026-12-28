"""Check an in-memory affine edit of the final decoder convolution on CPU."""

from pathlib import Path

import numpy as np

from ..archive import digest, require
from . import render


def fold(kernel, bias, w, alpha):
    """Return independent Conv2d parameters for u + alpha * ([u, 1] @ w)."""
    import torch

    require(kernel.ndim == 4 and kernel.shape[0] == 3, "expected RGB kernel")
    require(bias is None or bias.shape == (3,), "expected RGB bias")
    require(w.shape == (4, 3) and np.isfinite(w).all(), "invalid RGB edit")
    require(np.isfinite(alpha), "invalid strength")
    if alpha == 0:
        return kernel.detach().clone(), None if bias is None else bias.detach().clone()

    # u = (conv + 1) / 2. In conv coordinates, the shift is W_rgb.T @ 1 + 2 W_bias.
    edit = torch.as_tensor(
        np.ascontiguousarray(w), dtype=torch.float64, device=kernel.device
    )
    mix = torch.eye(3, dtype=edit.dtype, device=kernel.device) + alpha * edit[:3].T
    shift = alpha * (edit[:3].sum(dim=0) + 2 * edit[3])
    if bias is not None:
        shift += mix @ bias.detach().double()
    mixed = mix @ kernel.detach().double().reshape(3, -1)
    # Keep the original memory format, including channels-last decoder weights.
    return torch.empty_like(kernel).copy_(mixed.reshape_as(kernel)), shift.to(
        kernel.dtype
    )


def verify(
    model: Path, cache: Path, weights: dict[str, np.ndarray], scene: int
) -> dict:
    """Render once and check each folded convolution at OFF, half and full strength."""
    import torch

    require(bool(weights), "no edits to verify")
    render.verify_model(model)
    cached = render.load(cache, scene)
    pipe = render.pipeline(model)
    layer = pipe.vae.decoder.conv_out
    require(
        layer.groups == 1 and layer.padding_mode == "zeros", "unsupported convolution"
    )
    inputs = []

    def capture(_layer, args):
        inputs.append(args[0].detach())

    hook = layer.register_forward_pre_hook(capture)
    try:
        neutral = render.one(pipe, scene, "off", 0)
    finally:
        hook.remove()
    del pipe
    require(len(inputs) == 1, "expected one decoder convolution")
    raw = neutral.tobytes()
    require(
        neutral.shape == cached.shape and raw == cached.tobytes(), "neutral mismatch"
    )

    errors = {}
    with torch.no_grad():
        for label, w in weights.items():
            errors[label] = []
            for alpha in (0.0, 0.5, 1.0):
                kernel, bias = fold(layer.weight, layer.bias, w, alpha)
                value = torch.nn.functional.conv2d(
                    inputs[0], kernel, bias, layer.stride, layer.padding, layer.dilation
                )
                rgb = value.permute(0, 2, 3, 1).numpy()[0] / 2 + 0.5
                if alpha == 0:
                    require(rgb.tobytes() == raw, "OFF changed")
                direct = neutral + alpha * (neutral @ w[:3] + w[3])
                error = float(np.max(np.abs(rgb - direct)))
                require(error <= 5e-5, "decoder fusion mismatch")
                errors[label].append(error)
    return {
        "scene": scene,
        "neutral_sha256": digest(raw),
        "off_bitwise": True,
        "max_abs": max(map(max, errors.values())),
        "errors_by_weight": errors,
    }
