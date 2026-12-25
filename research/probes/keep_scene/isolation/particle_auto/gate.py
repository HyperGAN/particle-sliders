from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch import nn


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
