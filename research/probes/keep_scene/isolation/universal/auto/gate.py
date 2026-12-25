"""Time-blind CUDA state readout for routed sliders.

The gate is a scalar per item (noncausal) or per token (causal). No scheduler,
unconditional guidance, user-provided feature list, or reference needed at use.
This prototype scopes hooks to one inference session on an idle model.
"""

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch import nn


@torch.no_grad()
def response_stats(off, raw, teacher, *, kind="velocity"):
    """Return [batch, 3] desired energy, actual energy and cross moment.

    For logits use the radius-2 square-root probability sphere. The measures
    are chordal and unaffected by additive logit shifts. All other outputs
    are treated as native vectors. Each input row must be a matched state.
    """
    if not (off.shape == raw.shape == teacher.shape and off.ndim >= 2):
        raise ValueError("Expected three matched [batch, ...] responses")

    def vec(y):
        if not y.is_cuda:
            raise ValueError("CUDA responses required")
        if kind == "logits":
            y = 2 * y.float().softmax(-1).sqrt()
        elif kind != "velocity":
            raise ValueError(kind)
        return y.float().flatten(1)

    ref = vec(off)
    d, u = vec(teacher) - ref, vec(raw) - ref
    return torch.stack((d.square().sum(1), u.square().sum(1), (d * u).sum(1)), 1)


def components(stats):
    if not stats.is_cuda or stats.ndim != 2 or stats.shape[1] != 3:
        raise ValueError("Expected CUDA response_stats [batch, 3]")
    wanted, actual, both = stats.double().unbind(1)
    # Positive extent in the direction of the specified change, in native
    # units. An inverted edit contributes only to the error term.
    extent = both.clamp_min(0) / wanted.clamp_min(1e-24).sqrt()
    error = (actual - extent.square()).clamp_min(0)
    return extent, error


def _solve_gain(extent, error, damping, limit):
    """Minimize cost at the original total extent, with bounded gain."""

    # The KKT solution for cost = err * g^2 + damping * (g - 1)^2.
    def gain(mu):
        return ((damping + mu * extent) / (error + damping)).clamp(0, limit)

    lo = extent.new_zeros(())
    # A multiplier that gives g>=1 wherever extent is nonzero.
    hi = torch.where(extent > 0, error / extent.clamp_min(1e-24), lo).max()
    for _ in range(48):
        mid = (lo + hi) * 0.5
        more = ((gain(mid) - 1) * extent).sum() < 0
        lo, hi = torch.where(more, mid, lo), torch.where(more, hi, mid)
    return gain(hi)


@torch.no_grad()
def utility_targets(stats, *, damping=0.25, limit=2.0):
    """Best per-example linear gain under a paired-response approximation."""
    if not 0 < damping or not 1 <= limit:
        raise ValueError("Positive damping and gain ceiling >= 1 required")
    a, e = components(stats)
    scale = (a.square() + e).mean().clamp_min(1e-24)
    y = _solve_gain(a, e, scale * damping, limit)
    return torch.where(a.sum() > 0, y, torch.ones_like(y))


@dataclass(frozen=True)
class Readout:
    """One tiny affine head (D+1 floats), constrained at the output."""

    weight: torch.Tensor
    bias: torch.Tensor
    limit: float = 2.0

    def __call__(self, x):
        if not x.is_cuda or x.size(-1) != self.weight.size(0):
            raise ValueError("Expected matched CUDA branch input")
        return (x.float() @ self.weight + self.bias).clamp(0, self.limit)


@torch.no_grad()
def ridge(x, y, *, penalty=0.1):
    """Affine ridge fit with a data-scaled regularizer and no host transfer."""
    if not (x.ndim == y.ndim == 2 and len(x) == len(y) and len(x) > 0):
        raise ValueError("Expected paired nonempty design and target matrices")
    if not (x.is_cuda and y.is_cuda and penalty > 0):
        raise ValueError("CUDA inputs and positive ridge required")
    x, y = x.double(), y.double()
    xm, ym = x.mean(0), y.mean(0)
    x, y = x - xm, y - ym
    dual = x.shape[0] <= x.shape[1]
    k = x @ x.T if dual else x.T @ x
    k.diagonal().add_(k.diagonal().mean().clamp_min(1e-24) * penalty)
    sol = torch.linalg.solve(k, y if dual else x.T @ y)
    w = x.T @ sol if dual else sol
    return w.float().contiguous(), (ym - xm @ w).float()


@torch.no_grad()
def fit_utility(x, stats, *, damping=0.25, limit=2.0, penalty=0.1):
    """Calibrate an activation readout with no labels for time or position."""
    target = utility_targets(stats, damping=damping, limit=limit)
    weight, bias = ridge(x, target[:, None], penalty=penalty)
    # Restore the extent balance after regularized regression. Use a single
    # scalar intercept shift, never a conditioning prompt or test statistic.
    a, _ = components(stats)
    pred = (x.float() @ weight + bias)[:, 0].double()
    lo, hi = -pred.max(), limit - pred.min()
    for _ in range(32):
        mid = (lo + hi) * 0.5
        more = (((pred + mid).clamp(0, limit) - 1) * a).sum() < 0
        lo, hi = torch.where(more, mid, lo), torch.where(more, hi, mid)
    bias = bias + torch.where(a.sum() > 0, hi, hi.new_zeros(())).float()
    if not (torch.isfinite(weight).all() and torch.isfinite(bias).all()):
        raise ValueError("Invalid gate calibration")
    return Readout(weight, bias, limit)


def state(x, *, tokenwise):
    """Keep causal positions separate. Only pool genuinely noncausal tokens."""
    if not (x.is_cuda and x.ndim >= 2):
        raise ValueError("Expected CUDA inputs including batch and channels")
    if tokenwise or x.ndim == 2:
        return x.float()
    return x.reshape(len(x), -1, x.size(-1)).mean(1, dtype=torch.float32)


def branches_of(adapter):
    """Resolve common branch containers or an explicit active branch sequence.

    Some products store independent stages in a ModuleDict. Supply the
    active sub-sequence directly when execution order differs from storage.
    """
    if isinstance(adapter, (tuple, list, Mapping, nn.ModuleList, nn.ModuleDict)):
        bank = adapter
    elif hasattr(adapter, "down") and hasattr(adapter, "up"):
        bank = (adapter,)
    else:
        bank = None
        for attr in (
            "branches",
            "projections",
            "adapters",
            "layers",
            "readout",
            "adapter",
        ):
            if hasattr(adapter, attr):
                bank = getattr(adapter, attr)
                break
        if bank is None:
            raise ValueError("Provide the ordered active slider branches")
    if isinstance(bank, (Mapping, nn.ModuleDict)):
        result = tuple(bank.values())
    elif isinstance(bank, (tuple, list, nn.ModuleList)):
        result = tuple(bank)
    else:
        result = (bank,)
    if not result or len(set(map(id, result))) != len(result):
        raise ValueError("Expected distinct active slider branches")
    for b in result:
        if not (
            isinstance(getattr(b, "down", None), nn.Module)
            and isinstance(getattr(b, "up", None), nn.Module)
        ):
            raise TypeError("Expected separate down and up branch modules")
    return result


@contextmanager
def branch_loader(adapter, gate, *, start=0, tokenwise=True, history=True):
    """Scale each up projection only. Works with a separate host additive mixer.

    start must execute first among the remaining branches. Earlier branches
    are untouched and provide context for the readout. Temporal conditioning
    is never read from the sampler. For autoregressive use, require one
    residual position per input token in all gated branches, with no packing
    changes. Keys and values computed in the current forward use the same
    token's gain before being cached. The returned trace is diagnostic only.
    """
    branches = branches_of(adapter)
    if not 0 <= start < len(branches):
        raise ValueError("Invalid readout branch")
    trace, seen = [], set()

    def read(_, args):
        seen.clear()
        gate_value = gate(state(args[0], tokenwise=tokenwise))
        if not gate_value.is_cuda or gate_value.size(-1) != 1:
            raise ValueError("Expected one CUDA gain per active position")
        if not history:
            trace.clear()
        trace.append(gate_value.detach())

    def scale(module, args, out):
        if not trace or id(module) in seen:
            raise RuntimeError("Gate target ran before its source or repeated")
        seen.add(id(module))
        g = trace[-1]
        if tokenwise:
            if g.shape[:-1] != out.shape[:-1]:
                raise ValueError("Causal token layout changed within the model")
        else:
            if len(g) != len(out):
                raise ValueError("Batch shape changed within the model")
            g = g.view(len(out), *([1] * (out.ndim - 1)))
        return out * g.to(out)

    with ExitStack() as stack:
        stack.callback(branches[start].down.register_forward_pre_hook(read).remove)
        for b in branches[start:]:
            stack.callback(b.up.register_forward_hook(scale).remove)
        yield trace
