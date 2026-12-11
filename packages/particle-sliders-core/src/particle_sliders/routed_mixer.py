"""Routed low-rank branches and additive forward hooks for frozen linear layers."""
from contextlib import ExitStack, contextmanager

from torch import nn

from .formulation import joint_softmin_formulation

# Routed text RAWs (text-vibe-routed-v2) were saved with the rank-8 bridge of
# particle-joint-1600-v1. Pin that geometry so a newer current stamp does not
# change how archived branches load.
_ROUTED_FORMULATION = joint_softmin_formulation


class Branch(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        rank = int(_ROUTED_FORMULATION().spec["adapter_rank"])
        self.down = nn.Linear(inputs, rank, bias=False)
        self.routed = _ROUTED_FORMULATION().bridge()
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
        self._generation = 0

    def add(self, name, adapter):
        if name in self.adapters:
            raise ValueError(f"Duplicate adapter {name}")
        if self.adapters and adapter.names != next(iter(self.adapters.values())).names:
            raise ValueError("Adapter targets do not agree")

        # Every adapter shares the first one's hooks. Publish it only after
        # all targets are attached so a failed first add can be retried.
        if not self.handles:
            modules = dict(self.transformer.named_modules())
            targets = [modules[target] for target in adapter.names]
            with ExitStack() as rollback:
                handles = []
                for index, target in enumerate(targets):
                    handle = target.register_forward_hook(self._hook(index))
                    rollback.callback(handle.remove)
                    handles.append(handle)
                self.handles.extend(handles)
                rollback.pop_all()
        self.adapters[name] = adapter
        self.strengths[name] = 0.

    def _hook(self, index):
        def hook(module, args, output):
            active = [(name, self.strengths.get(name, 0.)) for name in sorted(self.adapters)
                      if self.strengths.get(name, 0.) != 0.]
            if not active:
                return output  # Exact base, including NaNs and signed zero.
            delta = None
            for key, scale in active:
                adapter = self.adapters[key]
                part = adapter.branches[index](args[0], adapter.particles) * scale
                delta = part if delta is None else delta + part
            return output + delta.to(output.dtype)
        return hook

    @contextmanager
    def scales(self, values):
        generation = self._generation
        before = self.strengths.copy()
        self.strengths = values.copy()
        try:
            yield
        finally:
            # close() invalidates scopes from the previous set of adapters.
            if generation == self._generation:
                self.strengths = before

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.adapters.clear()
        self.strengths.clear()
        self._generation += 1
