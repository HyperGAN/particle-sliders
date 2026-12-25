"""Rotate each up map toward the frozen teacher without changing local edit size.

Given a full or deficient C x r up matrix U = Q R and a stack X of its rank
inputs, the ordinary output is Q (R X). At the same aligned positions we can
also measure the residual V that the frozen teacher would need on the adapted
trunk, e.g. W (x_teacher - x_adapted). Fit an orthonormal Q' by least squares
to V with a prior toward Q. The polar factor of V (R X)^T + lambda Q solves
this problem. Save Q' R in the existing up map. The resulting U'^T U' = U^T U
for *any* inputs, including inputs never seen during calibration. This guarantee
does not extend to the composed network because upstream predictions change.
"""

from collections import defaultdict
from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F


@torch.no_grad()
def rotate(weight, z, target, prior=1.0):
    """Batch of B projections, U [B,C,r], inputs [B,N,r], targets [B,N,C]."""
    if not (
        weight.ndim == z.ndim == target.ndim == 3
        and weight.shape[0] == len(z) == len(target)
        and weight.shape[-1] == z.shape[-1] <= weight.shape[1]
        and target.shape[1:] == (z.shape[1], weight.shape[1])
        and z.shape[1] > 0
        and weight.is_cuda
        and weight.device == z.device == target.device
        and prior > 0
    ):
        raise ValueError(
            "Need matched, nonempty tall CUDA projections and a positive prior"
        )
    # Keep small-rank algebra in FP64. Exported weights retain their original dtype.
    q, r = torch.linalg.qr(weight.double(), mode="reduced")
    x = z.double() @ r.mT
    t = target.double()
    tnorm = t.norm(dim=-1, keepdim=True)
    # A shared history can make the first Q/K/V teacher residual identically zero.
    # Such positions cannot determine a direction. Contribute no rotation there.
    valid = tnorm > 0
    d = torch.where(valid, t / tnorm.clamp_min(1e-24), 0.0)
    u = x.norm(dim=-1, keepdim=True)
    cross = (d * u).mT @ x
    energy = (u.square() * valid).sum(1, keepdim=True)
    anchor = prior * energy / q.size(-1)
    mixed = cross + q * anchor.clamp_min(1e-24)
    left, _, right = torch.linalg.svd(mixed, full_matrices=False)
    trial = (left @ right) @ r
    updated = torch.where(energy > 0, trial.to(weight), weight)
    w, a = weight.double(), updated.double()
    gram = w.mT @ w
    error = (a.mT @ a - gram).flatten(1).norm(dim=1) / gram.flatten(1).norm(
        dim=1
    ).clamp_min(1e-24)
    stats = {
        "relative_gram_change": error,
        "up_cosine": F.cosine_similarity(w.flatten(1), a.flatten(1), dim=1),
        "teacher_signal_fraction": valid.double().mean(dim=(1, 2)),
        "target_cos_before": F.cosine_similarity(x @ q.mT, d, dim=2).mean(1),
        "target_cos_after": F.cosine_similarity(z.double() @ a.mT, d, dim=2).mean(1),
    }
    return updated, stats


class SuffixRotation:
    """Capture aligned suffixes of an autoregressive training pair.

    The input histories must be identical at suffix positions. The question of
    which positions are aligned is answered by the native training data.
    """

    def __init__(self, adapter, count=4):
        self.layers = list(adapter.adapters.values())
        self.w = [layer.up.weight for layer in self.layers]
        self.source = [w.detach().clone() for w in self.w]
        self.z = [[] for _ in self.layers]
        self.targets = [[] for _ in self.layers]
        self.reference = {}
        self.count = count
        self.rows = 0

    def _last(self, x):
        if x.ndim != 3 or x.shape[0] != 1 or x.shape[1] < self.count or not x.is_cuda:
            raise ValueError("Expected one sequence with an aligned CUDA suffix")
        return x[0, -self.count :].detach().contiguous().clone()

    @contextmanager
    def teacher(self):
        """Record native frozen projection inputs during an adapter-off positive pass."""
        if self.reference:
            raise RuntimeError("Match each teacher call to one ordinary call")

        def read(j):
            def capture(_, inputs):
                if j in self.reference:
                    raise RuntimeError("Native projection invoked twice")
                self.reference[j] = self._last(inputs[0])

            return capture

        with ExitStack() as stack:
            for j, layer in enumerate(self.layers):
                module = layer.org_forward.__self__
                stack.callback(module.register_forward_pre_hook(read(j)).remove)
            yield
        if len(self.reference) != len(self.layers):
            raise RuntimeError("Incomplete native capture")

    @contextmanager
    def ordinary(self):
        """Collect the rank-space features and residual implied by the teacher pass."""
        if not self.reference:
            raise RuntimeError("Missing paired teacher")

        def pre(j):
            def capture(_, inputs):
                x = self._last(inputs[0])
                old = self.reference.pop(j)
                layer = self.layers[j]
                w = layer.org_forward.__self__.weight
                if old.shape != x.shape or layer.scale <= 0 or layer.multiplier != 1:
                    raise RuntimeError(
                        "Need aligned inputs and original positive scale"
                    )
                # Use the model's own precision to avoid staging a large FP32 copy of W.
                self.targets[j].append(F.linear((old - x).to(w), w).float())

            return capture

        def feature(j):
            def capture(_, inputs):
                self.z[j].append(self._last(inputs[0]))

            return capture

        with ExitStack() as stack:
            for j, layer in enumerate(self.layers):
                module = layer.org_forward.__self__
                stack.callback(module.register_forward_pre_hook(pre(j)).remove)
                stack.callback(layer.up.register_forward_pre_hook(feature(j)).remove)
            yield
        self.rows += 1
        if self.reference or any(len(v) != self.rows for v in self.z + self.targets):
            raise RuntimeError("Incomplete paired calibration")

    @torch.no_grad()
    def apply(self, prior=1.0):
        if not self.rows:
            raise RuntimeError("Missing calibrated projections")
        groups, metrics = defaultdict(list), defaultdict(list)
        for j, w in enumerate(self.w):
            groups[tuple(w.shape)].append(j)
        for ids in groups.values():
            weight = torch.stack([self.source[j] for j in ids])
            z = torch.stack([torch.cat(self.z[j]) for j in ids])
            target = torch.stack([torch.cat(self.targets[j]) for j in ids])
            change, block = rotate(weight, z, target, prior=prior)
            if not torch.isfinite(change).all():
                raise ValueError("Non-finite rotation")
            for field, values in block.items():
                metrics[field].append(values)
            for j, trial in zip(ids, change, strict=True):
                self.w[j].copy_(trial)
        result = {"prior": prior, "paired_suffix_positions": self.rows * self.count}
        for name, pieces in metrics.items():
            values = torch.cat(pieces)
            result[name] = {
                "mean": values.mean().item(),
                "min": values.min().item(),
                "max": values.max().item(),
            }
        if result["relative_gram_change"]["max"] > 2e-6:
            raise ArithmeticError(
                "Rotation did not preserve per-branch Gram matrices in FP32"
            )
        return result

    @torch.no_grad()
    def restore(self):
        for old, w in zip(self.source, self.w, strict=True):
            w.copy_(old)
