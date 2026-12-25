"""Sample token pairs from the frozen linear output and input to the up factor.

The host supplies a list of frozen layers and an equally long list of branches
whose additive contribution is computed in a later forward hook. A calibration
pass can mute the contribution to recover the full frozen model's exact path.
After calibration, all hooks are removed. No inference code is changed.
"""

from contextlib import ExitStack

import torch


def flatten_tokens(x):
    assert x.ndim >= 2 and x.is_cuda
    return x.reshape(-1, x.size(-1))


class Pairs:
    def __init__(self, layers, branches, calls, pairs, seed=921):
        if not layers or len(layers) != len(branches):
            raise ValueError("Need one linear output for each branch")
        self.layers, self.branches = layers, branches
        self.calls, self.pairs = calls, pairs
        self.shapes = [(b.up.out_features, b.up.in_features) for b in self.branches]
        self.device = self.branches[0].up.weight.device
        assert self.device.type == "cuda" and calls > 0 and pairs > 0
        assert all(b.up.weight.device == self.device for b in self.branches)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.indices = {}
        self.tokens = {}
        self.slot = 0
        self.count = [[0, 0] for _ in self.branches]
        self.tensors = [
            tuple(
                torch.empty(calls, pairs, 2, d, device=self.device, dtype=dtype)
                for d, dtype in zip(shape, [torch.bfloat16, torch.float32], strict=True)
            )
            for shape in self.shapes
        ]
        self.stack = ExitStack()

    def observe(self, i, k, x):
        if self.slot != self.count[i][k]:
            raise RuntimeError("Unexpected missing or repeated calibrated layer call")
        z = flatten_tokens(x)
        n = len(z)
        if n < 2:
            raise ValueError("At least two token positions required in each row")
        if self.tokens.setdefault((i, self.slot), n) != n:
            raise ValueError("Frozen and residual token dimensions differ")
        if n not in self.indices:
            shape = (self.calls, self.pairs)
            left = torch.randint(n, shape, generator=self.gen, device=self.device)
            # Sample without self-edges. Pairs may repeat across calls.
            shift = torch.randint(1, n, shape, generator=self.gen, device=self.device)
            self.indices[n] = torch.stack((left, (left + shift) % n), -1)
        idx = self.indices[n][self.slot].flatten()
        self.tensors[i][k][self.slot].view(2 * self.pairs, -1).copy_(
            z.index_select(0, idx)
        )
        self.count[i][k] += 1

    def base(self, i):
        def hook(_, inputs, output):
            self.observe(i, 0, output)

        return hook

    def up(self, i):
        def hook(_, inputs):
            self.observe(i, 1, inputs[0])

        return hook

    def attach(self, mute=True):
        def bypass(_, _inputs, output):
            return torch.zeros_like(output)

        stack = self.stack
        try:
            for j, (layer, branch) in enumerate(
                zip(self.layers, self.branches, strict=True)
            ):
                # Run before the host's registered additive mixer.
                stack.callback(
                    layer.register_forward_hook(self.base(j), prepend=True).remove
                )
                stack.callback(branch.up.register_forward_pre_hook(self.up(j)).remove)
                if mute:
                    stack.callback(branch.register_forward_hook(bypass).remove)
            return stack
        except BaseException:
            stack.close()
            raise

    def chunks(self, size=8):
        if not all(a == b == self.calls for a, b in self.count):
            raise RuntimeError("Incomplete activation capture")
        for shape in sorted(set(self.shapes)):
            group = [i for i, s in enumerate(self.shapes) if s == shape]
            for first in range(0, len(group), size):
                ids = group[first : first + size]
                y, f = [
                    torch.stack([self.tensors[j][k] for j in ids]).float()
                    for k in (0, 1)
                ]
                u = torch.stack([self.branches[j].up.weight for j in ids]).float()
                assert torch.isfinite(y).all() and torch.isfinite(f).all()
                yield ids, y, f, u
