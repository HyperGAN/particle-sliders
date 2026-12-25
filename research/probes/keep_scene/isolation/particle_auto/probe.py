from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import isfinite
from struct import pack

import torch

from .gate import state


@dataclass(frozen=True)
class Discrete:
    weight: torch.Tensor
    bias: torch.Tensor
    gain: torch.Tensor

    def __call__(self, x):
        if not x.is_cuda or x.size(-1) != self.weight.size(0):
            raise ValueError("Wrong state width or device")
        idx = (x.float() @ self.weight + self.bias).argmax(-1, keepdim=True)
        return self.gain[idx]


@dataclass(frozen=True)
class Sparse:
    channels: torch.Tensor
    gate: Discrete

    def __call__(self, x):
        return self.gate(x.index_select(-1, self.channels))


def dial_multiplier(gate, value):
    """Recover a two-decimal table entry before multiplying the host dial.

    The gain table is saved as float32. Its nominal 1.70 rounds up on disk.
    At a dial of 0.9 this can change the final float32 value by one ULP.
    Only canonicalize an exact float32 round trip. Never quantize regression.
    """
    if isinstance(gate, (Discrete, Sparse)):
        nominal = round(value, 2)
        if pack("f", nominal) == pack("f", value):
            return nominal
    return value


@contextmanager
def fast_loader(rt, adapter, gate, *, history=True):
    """Single-item mixer fast path, reading only the first adapted input.

    Gate a single attached slider in a shared additive mixer. One scalar
    crosses to the host at the first projection so the mixer can skip all
    adapter work for a predicted zero. No scheduler access at any point.
    Use branch_loader for batched and causal models.
    """
    (key,) = [k for k, v in rt.mixer.adapters.items() if v is adapter]
    first = rt.transformer.get_submodule(adapter.names[0])
    frames = []
    trace = []

    def begin(*_):
        d = rt.mixer.strengths
        frames.append((d, d.get(key, 0.0), False))

    def observe(_, args):
        d, original, observed = frames[-1]
        if not original:
            return
        if observed or d is not rt.mixer.strengths:
            raise RuntimeError("Expected one first projection per call")
        pred = gate(state(args[0], tokenwise=False))
        if pred.numel() != 1:
            raise ValueError("Expected a single-item batch")
        g = pred.item()
        if not isfinite(g):
            raise ValueError("Nonfinite gain")
        g = dial_multiplier(gate, g)
        frames[-1] = (d, original, True)
        d[key] = original * g
        if history:
            trace.append(g)

    def restore(*_):
        if frames:
            d, original, _ = frames.pop()
            if original:
                d[key] = original

    with ExitStack() as stack:
        stack.callback(rt.transformer.register_forward_pre_hook(begin).remove)
        stack.callback(first.register_forward_pre_hook(observe).remove)
        stack.callback(
            rt.transformer.register_forward_hook(restore, always_call=True).remove
        )
        try:
            yield trace
            if frames:
                raise RuntimeError("Model did not return cleanly")
        finally:
            while frames:
                restore()
