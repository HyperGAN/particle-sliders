"""Routed low-rank branches and additive forward hooks for frozen linear layers."""
from contextlib import contextmanager

from torch import nn

from .formulation import winning_formulation


class Branch(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        rank = int(winning_formulation().spec["adapter_rank"])
        self.down = nn.Linear(inputs, rank, bias=False)
        self.routed = winning_formulation().bridge()
        self.up = nn.Linear(rank, outputs, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** .5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x, particles):
        return self.up(self.routed(self.down(x.float()), particles))


class Mixer:
    def __init__(self, transformer):
        self.adapters = {}
        self.strengths = {}
        self.handles = []
        self.transformer = transformer

    def add(self, name, adapter):
        if name in self.adapters:
            raise ValueError(f"Duplicate adapter {name}")
        modules = dict(self.transformer.named_modules())
        if self.adapters and adapter.names != next(iter(self.adapters.values())).names:
            raise ValueError("Adapter targets do not agree")
        self.adapters[name] = adapter
        self.strengths[name] = 0.
        if not self.handles:
            for index, target in enumerate(adapter.names):
                def hook(module, args, output, index=index):
                    active = [(name, self.strengths.get(name, 0.)) for name in sorted(self.adapters)
                              if self.strengths.get(name, 0.) != 0.]
                    if not active:
                        return output  # Exact base, including NaNs and signed zero.
                    delta = None
                    for key, scale in active:
                        a = self.adapters[key]
                        part = a.branches[index](args[0], a.particles) * scale
                        delta = part if delta is None else delta + part
                    return output + delta.to(output.dtype)
                self.handles.append(modules[target].register_forward_hook(hook))

    @contextmanager
    def scales(self, values):
        before = self.strengths.copy()
        self.strengths = values.copy()
        try:
            yield
        finally:
            self.strengths = before

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.adapters.clear()
