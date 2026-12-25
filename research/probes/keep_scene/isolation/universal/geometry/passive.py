"""Collect a small, non-serialized sketch during ordinary frozen teacher passes.

This version works even when a host replaces Linear.forward internally. Disable
the slider through that host as usual. Reading branch inputs later avoids any
dependency on the state of a half-trained adapter while observing the backbone.
"""

from contextlib import ExitStack, contextmanager

import torch

from research.probes.keep_scene.isolation.universal.geometry.sample import (
    flatten_tokens,
)
from research.probes.keep_scene.isolation.universal.geometry.tangent import (
    Problem,
    coordinates,
    relation,
)


class Tape:
    """The only host-specific part is the binding of frozen layers to branches."""

    def __init__(self, layers, states, pairs, paired=False, seed=73519):
        self.layers = list(layers)
        self.states = states
        self.pairs = pairs
        self.paired = paired
        if not self.layers or states < 1 or pairs < 2 or (paired and states % 2):
            raise ValueError("Invalid state or pair count")
        self.seed = seed
        self.counts = [0] * len(layers)
        self.indices = {}
        self.storage = [None] * len(layers)
        self.lengths = [[] for _ in layers]
        self.ready = False

    @property
    def nbytes(self):
        return sum(
            x.numel() * x.element_size() for tup in self.storage if tup for x in tup
        )

    def positions(self, n, device):
        key = (n, device)
        if key not in self.indices:
            # Match positions under neutral and positive conditioning whenever
            # they have the same length. Unequal sequences are explicitly
            # excluded from teacher transport, not aligned by token number.
            rng = torch.Generator(device=device).manual_seed(self.seed + n)
            k = self.states // 2 if self.paired else self.states
            shape = (k, self.pairs)
            if n == 1:
                # There is no within-state relation. All rows have zero normal.
                ids = torch.zeros(*shape, 2, dtype=torch.long, device=device)
            else:
                left = torch.randint(n, shape, device=device, generator=rng)
                delta = torch.randint(1, n, shape, device=device, generator=rng)
                ids = torch.stack((left, (left + delta) % n), -1)
            self.indices[key] = ids
        return self.indices[key]

    def hook(self, i):
        @torch.no_grad()
        def read(layer, args, output):
            j = self.counts[i]
            if j >= self.states:
                raise RuntimeError("Unexpected repeated frozen layer invocation")
            x = flatten_tokens(args[0])
            y = flatten_tokens(output)
            assert 0 < len(x) == len(y) and x.device == y.device
            if not j:
                self.storage[i] = tuple(
                    z.new_empty((self.states, self.pairs, 2, z.size(-1)))
                    for z in (x, y)
                )
            row = j // 2 if self.paired else j
            ids = self.positions(len(x), x.device)[row].flatten()
            for z, data in zip((x, y), self.storage[i], strict=True):
                if z.dtype != data.dtype:
                    raise TypeError("Calibration dtype changed across calls")
                data[j].flatten(0, 1).copy_(z.index_select(0, ids))
            self.counts[i] += 1
            self.lengths[i].append(len(x))

        return read

    @contextmanager
    def watch(self):
        if any(self.counts):
            raise RuntimeError("Calibration tape is single use")
        with ExitStack() as stack:
            for j, layer in enumerate(self.layers):
                stack.callback(layer.register_forward_hook(self.hook(j)).remove)
            yield self
        if not all(x == self.states for x in self.counts):
            raise RuntimeError("Calibration did not visit every frozen layer")
        self.ready = True

    def chunks(self, branches, feature, size=8):
        """Yield aligned batches of Y, F, U for ordinary or paired solves.

        feature(branch, x) must return the actual token-local input to up for
        the final weights. The observation itself needs no trained branch.
        """
        if not self.ready or len(branches) != len(self.storage):
            raise RuntimeError("Incomplete layer-to-branch binding")
        groups = {}
        for i, branch in enumerate(branches):
            groups.setdefault(tuple(branch.up.weight.shape), []).append(i)
        for group in groups.values():
            for j in range(0, len(group), size):
                ids = group[j : j + size]
                ys, fs, valid = [], [], []
                for i in ids:
                    x, y = self.storage[i]
                    b = branches[i]
                    f = feature(b, x.flatten(0, 2)).reshape(*x.shape[:-1], -1)
                    assert y.size(-1) == b.up.weight.size(0)
                    assert f.size(-1) == b.up.weight.size(1)
                    ys.append(y.float())
                    fs.append(f.float())
                    if self.paired:
                        n = self.lengths[i]
                        valid.append(
                            [
                                a == b and a > 1
                                for a, b in zip(n[::2], n[1::2], strict=True)
                            ]
                        )
                u = torch.stack([branches[i].up.weight for i in ids]).float()
                mask = (
                    torch.tensor(valid, device=u.device, dtype=torch.bool)
                    if self.paired
                    else None
                )
                yield ids, torch.stack(ys), torch.stack(fs), u, mask


def joint_feature(particles):
    def fn(branch, x):
        h = branch.down(x.float())
        return branch.routed(h, particles)

    return fn


@torch.no_grad()
def paired_projection(y, goal, f, u, aligned, rule):
    """Let the user's positive example license changes of hidden relations.

    Project the old relation derivative onto the nonnegative ray suggested by
    the teacher's finite change, per layer and example. Keep this aligned part.
    Remove the orthogonal remainder via the same dual solve used by project().
    """
    assert y.shape == goal.shape and aligned.shape == y.shape[:2]
    assert goal.is_cuda and aligned.is_cuda
    p = Problem(y, f, u, rule)
    src = relation(coordinates(y, rule.centered), rule.kind)
    dest = relation(coordinates(goal, rule.centered), rule.kind)
    t = ((dest - src) * p.scale).view(*y.shape[:3])
    d = p.b.view_as(t)
    t = torch.where(aligned[:, :, None], t, 0)
    power = t.square().sum(-1, keepdim=True)
    # Uniform unit and arbitrary magnitude of layer activations cancel.
    gain = (d * t).sum(-1, keepdim=True) / power.clamp_min(1e-20)
    permitted = t * gain.clamp(0, 1)
    p.b = (d - permitted).flatten(1)
    result = p.finish(p.correction(rule.ridge), rule)
    if not torch.isfinite(result).all():
        raise ArithmeticError("Non-finite teacher-transport projection")
    return result.to(u.dtype), permitted.square().sum(-1), d.square().sum(-1)
