"""A single FP32 sum over selected post-update states. Never write to the optimizer or live parameters."""

from __future__ import annotations

import torch


def samples():
    """Integer coefficients by lag. Index 0 denotes the very last update."""
    return {
        **{f"mean{n}": (1,) * n for n in (2, 4, 8, 16, 32)},
        "sparse4": tuple(int(j % 5 == 0) for j in range(16)),
        "triangle16": tuple(range(16, 0, -1)),
        # OLS endpoint of a line on the last n equally spaced measurements.
        **{f"line{n}": tuple(4 * n - 2 - 6 * j for j in range(n)) for n in (8, 16, 32)},
    }


def validate(state):
    if not state or any(
        not isinstance(v, torch.Tensor)
        or v.dtype != torch.float32
        or v.layout != torch.strided
        for v in state.values()
    ):
        raise ValueError("Expected the live FP32 slider weights only")


class Tail:
    """Call after each completed update. The horizon and parameter ordering must be fixed."""

    def __init__(self, name, total):
        self.name = name
        self.values = samples()[name]
        if type(total) is not int or total < len(self.values):
            raise ValueError("The fit does not cover the complete averaging window")
        self.total = total
        self.done = 0
        self.acc = {}
        self.sealed = False

    def active(self, step):
        lag = self.total - step
        return 0 <= lag < len(self.values) and self.values[lag] != 0

    @torch.no_grad()
    def observe(self, step, net):
        if (
            self.sealed
            or type(step) is not int
            or step != self.done + 1
            or step > self.total
        ):
            raise ValueError("Missing, duplicated or out-of-order update")
        if self.active(step):
            state = net.state_dict()
            if not self.acc:
                validate(state)
                self.acc = {k: torch.zeros_like(v) for k, v in state.items()}
            if tuple(state) != tuple(self.acc):
                raise ValueError("Parameter names or order changed")
            coef = self.values[self.total - step]
            torch._foreach_add_(
                list(self.acc.values()), list(state.values()), alpha=coef
            )
        self.done = step

    @torch.no_grad()
    def export(self):
        """Finish once, returning a distinct state dict without altering the live module."""
        if self.done != self.total or self.sealed or not self.acc:
            raise ValueError("Weights unavailable or already finalized")
        self.sealed = True
        torch._foreach_div_(list(self.acc.values()), sum(self.values))
        return self.acc

    def state_dict(self):
        if self.sealed:
            raise ValueError("Checkpoint before export")
        return dict(
            rule=self.name,
            coefficients=self.values,
            total=self.total,
            done=self.done,
            acc={k: v.clone() for k, v in self.acc.items()},
        )

    def restore(self, blob, live_net, completed):
        if (
            self.sealed
            or self.done
            or type(completed) is not int
            or not 0 <= completed <= self.total
            or (blob["rule"], tuple(blob["coefficients"]), blob["total"], blob["done"])
            != (self.name, self.values, self.total, completed)
        ):
            raise ValueError("Accumulator and run do not match")
        acc = blob["acc"]
        live = live_net.state_dict()
        if any(self.active(i) for i in range(1, completed + 1)):
            validate(acc)
            validate(live)
            if tuple(acc) != tuple(live) or any(
                v.shape != live[k].shape or not torch.isfinite(v).all()
                for k, v in acc.items()
            ):
                raise ValueError("Bad accumulated weights")
        elif acc:
            raise ValueError("Unexpected nonempty accumulator")
        self.acc = {
            k: v.detach().to(device=live[k].device, copy=True) for k, v in acc.items()
        }
        self.done = completed
