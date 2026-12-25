"""Fit unmodified slider projections by differentiating the result of a whole sequence.

Each stage is a deterministic function of its input and trainable weights. Only
the input states are kept. Reverse replay avoids retaining one model graph per
step, and checks exact equality of the recomputed states. Nothing is added to
the model's inference contract.
"""

from contextlib import contextmanager

import torch


@torch.no_grad()
def states(steps, start):
    assert start.is_cuda
    history = [start.detach()]
    for stage in steps:
        y = stage(history[-1])
        assert y.is_cuda and y.is_floating_point()
        history.append(y)
    return history


def loss(history, target, marks):
    """Use squared distance at each named state. A terminal-only fit uses only the last index."""
    assert target[-1].is_cuda
    return sum(
        w * (history[i].float() - target[i].float()).square().mean()
        for i, w in marks.items()
    )


def reverse(steps, history, target, marks, *, verify=True):
    """Accumulate exact gradients through the current path with one model tape.

    The supplied tensors are reference values with no graph. The input itself
    is not a trainable parameter. Stage numbering matches the state *after*
    applying the stage, so zero is not an admissible landmark.
    """
    assert len(history) == len(target) == len(steps) + 1
    assert all(x.is_cuda and not x.requires_grad for x in [*history, *target])
    assert all(0 < i <= len(steps) and w >= 0.0 for i, w in marks.items())
    assert marks.get(len(steps), 0) > 0.0
    carry = None
    equal = []
    for i in range(len(steps), 0, -1):
        x = history[i - 1].detach().requires_grad_()
        state = steps[i - 1](x)
        assert state.shape == target[i].shape == history[i].shape
        if verify:
            equal.append((state.detach() == history[i]).all())
        if i in marks:
            local = (
                2.0
                * marks[i]
                * (history[i].float() - target[i].float())
                / state.numel()
            )
            local = local.to(state.dtype)
            carry = local if carry is None else carry + local
        torch.autograd.backward(state, carry)
        if i > 1:
            if x.grad is None:
                raise ValueError("Each stage must propagate state gradients")
            carry = x.grad.detach()
        del state, x
    if verify and not torch.stack(equal).all():
        raise RuntimeError("A transition changed during gradient replay")
    return loss(history, target, marks)


class Coefficients:
    """Calibrate a scalar, a diagonal, or a full small matrix in each up projection.

    Gradients are accumulated in the actual unmodified native model and pulled
    back to the chosen coordinates after each trajectory. This permits native
    fused kernels and avoids inserting a layer into the saved model.
    """

    def __init__(self, weights, kind):
        self.weights = list(weights)
        self.base = [w.detach().clone() for w in self.weights]
        self.kind = kind
        rank = self.base[0].shape[1]
        assert all(
            w.is_cuda
            and w.ndim == 2
            and w.shape[1] == rank
            and w.dtype == torch.float32
            for w in self.base
        )
        dims = {"scalar": (1, 1), "diag": (1, rank), "full": (rank, rank)}[kind]
        self.a = torch.nn.Parameter(self.base[0].new_zeros((len(self.base), *dims)))
        self.learning = [w.requires_grad for w in self.weights]
        for w in self.weights:
            w.requires_grad_(True)

    @contextmanager
    def original(self):
        """Temporarily expose the exact frozen source to a teacher."""
        with torch.no_grad():
            for dest, base in zip(self.weights, self.base, strict=True):
                dest.copy_(base)
        try:
            yield
        finally:
            self.commit()

    @torch.no_grad()
    def commit(self):
        for dest, base, a in zip(self.weights, self.base, self.a, strict=True):
            if self.kind == "full":
                dest.copy_(torch.addmm(base, base, a))
            else:
                dest.copy_(base * (1.0 + a))

    @torch.no_grad()
    def pullback(self):
        grad = []
        for w, base in zip(self.weights, self.base, strict=True):
            if w.grad is None:
                raise ValueError("A projection was unreachable")
            if self.kind == "scalar":
                g = (base * w.grad).sum().view(1, 1)
            elif self.kind == "diag":
                g = (base * w.grad).sum(0, keepdim=True)
            else:
                g = base.T @ w.grad
            grad.append(g)
            w.grad = None
        self.a.grad = torch.stack(grad)
        assert torch.isfinite(self.a.grad).all()

    def close(self):
        for w, flag in zip(self.weights, self.learning, strict=True):
            w.grad = None
            w.requires_grad_(flag)
