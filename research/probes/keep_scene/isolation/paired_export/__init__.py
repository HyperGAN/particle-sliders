"""A temporary, export-only weight correction for one ordinary Joint2 adapter."""

from collections.abc import Callable, Hashable
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import Tensor, nn

from .response import Surgery


@dataclass(frozen=True)
class Example:
    group: Hashable
    neutral: Tensor
    target: Tensor
    predict: Callable[[], Tensor]


def _ordered(owner):
    if not isinstance(owner, nn.Module):
        raise TypeError("Pass one native adapter")
    collections = [
        v
        for v in (getattr(owner, "branches", None), getattr(owner, "adapters", None))
        if v is not None
    ]
    if len(collections) != 1:
        raise ValueError("Pass a single adapter, unmerged")
    layers = collections[0]
    if isinstance(layers, nn.ModuleDict):
        layers = layers.values()
    modules = tuple(layers)
    if not modules:
        raise ValueError("No projections")
    shared = getattr(owner, "net", None)
    if shared is None:
        shared = getattr(modules[0], "net", None)
    if not isinstance(shared, nn.Module):
        raise TypeError("Expected a shared Joint2 mixer")
    distinct = set()
    for b in modules:
        if getattr(b, "net", None) is not shared or not all(
            isinstance(getattr(b, h, None), nn.Linear) for h in ("up", "down")
        ):
            raise ValueError("Pass one set of Joint2 projections on the same bank")
        up = b.up.weight
        if (
            up.shape[1] != 16
            or b.down.out_features != 16
            or up.dtype != torch.float32
            or not up.is_cuda
            or not up.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous CUDA float32 Joint2 up matrices of rank 16"
            )
        # Prohibit aliases, including unions exposing another branch's storage.
        key = up.untyped_storage().data_ptr()
        if key in distinct:
            raise ValueError("Shared up storage is unsupported")
        distinct.add(key)
    return modules


@contextmanager
def corrected(adapter, examples, *, method="paired"):
    """Fit, yield the report with revised weights active, then restore originals.

    The caller owns exclusive use of an existing native evaluation session,
    supplies matched states from its training set and writes a new child file.
    """
    if method not in ("paired", "paired-half", "paired-push"):
        raise ValueError("Unknown paired fit")
    if torch.is_inference_mode_enabled():
        raise ValueError("Enable autograd while fitting")
    modules = _ordered(adapter)
    solver = Surgery(SimpleNamespace(branches=modules))
    device = solver.up[0].device
    try:
        for r in examples:
            if not isinstance(r, Example) or not callable(r.predict):
                raise TypeError("Expected paired Examples")
            a, b = r.neutral, r.target
            if (
                a.device != device
                or b.device != device
                or a.shape != b.shape
                or a.numel() < 2
            ):
                raise ValueError("Invalid matched pair")
            if not a.is_floating_point() or not b.is_floating_point():
                raise ValueError("Floating reference states required")
            solver.probe(r.predict, a, b, group=r.group)
        if len({t[2] for t in solver.records}) < 2:
            raise ValueError("Use at least two distinct calibration groups")
        step = solver.solve()[method]
        solver.apply(step)
        if not torch.stack([w.isfinite().all() for w in solver.up]).all():
            raise FloatingPointError("Non-finite corrected weight")
        yield {**solver.report, "method": method}
    finally:
        solver.restore()
