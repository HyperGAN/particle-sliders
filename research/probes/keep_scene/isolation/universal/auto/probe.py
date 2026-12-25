"""Compact activation policies and calibration, including explicit controls.

Only the reference imitation heads need phase labels during calibration.
Deployment evaluates a single affine head on existing activations.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import isfinite
from struct import pack

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from research.probes.keep_scene.isolation.universal.auto.gate import (
    Readout,
    components,
    fit_utility,
    ridge,
    state,
)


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


@torch.no_grad()
def imitate(x, positions, reference):
    """Fit shared-variance nearest centroids. No step counter in the result."""
    if not x.is_cuda or not positions.is_cuda:
        raise ValueError("CUDA calibration required")
    x = x.double()
    labels = positions.reshape(-1, 1) == torch.arange(len(reference), device=x.device)
    if not labels.any(0).all():
        raise ValueError("Unobserved calibration phase")
    p = labels.double()
    means = p.T @ x / p.sum(0)[:, None]
    var = (x - p @ means).square().mean(0)
    inv = 1 / (var + var.mean().clamp_min(1e-14) * 0.05)
    # Center the affine scores by their mean to reduce cancellation.
    weight = 2 * (inv * means).T
    bias = -(means.square() * inv).sum(1)
    weight = weight - weight.mean(1, keepdim=True)
    bias = bias - bias.mean()
    return Discrete(
        weight.float().contiguous(),
        bias.float(),
        torch.tensor(reference, device=x.device, dtype=torch.float32),
    )


@torch.no_grad()
def risk(x, stats, *, gain=1.7, penalty=0.1):
    """Learn when the branch causes above-average off-target energy.

    This ablation keeps the same gain as the simple reference to isolate
    whether paired response errors can *replace* timing supervision.
    No prompt, trajectory grouping, step, or image scorer is used here.
    """
    _, err = components(stats)
    # A matching teacher can leave roundoff-level orthogonal energy. Avoid
    # amplifying this numerical noise into a hard gating decision.
    if err.mean() <= 1e-6 * stats[:, 1].mean():
        return Readout(
            x.new_zeros((x.shape[1], 1), dtype=torch.float32),
            x.new_ones((1,), dtype=torch.float32),
        )
    y = err / err.mean().clamp_min(1e-24)
    w, b = ridge(x, y[:, None], penalty=penalty)
    # Inconclusive fits leave the slider alone.
    if (x.float() @ w).std(unbiased=False) < 1e-3:
        return Readout(torch.zeros_like(w), torch.ones_like(b))
    return Discrete(
        torch.cat((w, torch.zeros_like(w)), -1),
        torch.cat((b, torch.ones_like(b))),
        torch.tensor([0, gain], device=x.device, dtype=torch.float32),
    )


def fit(name, x, stats, positions):
    if name == "utility":
        return fit_utility(x, stats)
    if name == "risk":
        return risk(x, stats)
    if name in ("imitate-h1", "imitate-delay3"):
        # Import only during training. The actual loader receives no profile.
        from research.probes.keep_scene.isolation.timing_rule import (
            SEARCH_WINNER,
            WAIT_THREE,
        )

        ref = SEARCH_WINNER if name == "imitate-h1" else WAIT_THREE
        return imitate(x, positions, ref.weights())
    raise ValueError(name)


def save_or_reload(path, gate, identity):
    """Save a research head with provenance and reload before evaluating."""
    if gate is not None and not path.exists():
        weights = {"weight": gate.weight.contiguous(), "bias": gate.bias.contiguous()}
        if isinstance(gate, Discrete):
            weights["gain"] = gate.gain
        else:
            assert isinstance(gate, Readout) and gate.limit == 2.0
        save_file(weights, path, metadata=identity)
    with safe_open(path, framework="pt") as h:
        if h.metadata() != identity:
            raise ValueError("Readout identity mismatch")
    data = load_file(path, device="cuda:0")
    if not all(v.is_cuda and torch.isfinite(v).all() for v in data.values()):
        raise ValueError("Invalid probe values")
    loaded = Discrete(**data) if "gain" in data else Readout(**data)
    d, k = loaded.weight.shape
    if d == 0 or loaded.bias.shape != (k,):
        raise ValueError("Bad probe shape")
    if isinstance(loaded, Discrete):
        if (
            loaded.gain.shape != (k,)
            or not ((loaded.gain >= 0) & (loaded.gain <= 2)).all()
        ):
            raise ValueError("Bad prototype gains")
    elif k != 1:
        raise ValueError("Readout must be scalar")
    if gate is not None:
        assert type(gate) is type(loaded)
        for key, v in data.items():
            assert torch.equal(v, getattr(gate, key))
    return loaded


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
