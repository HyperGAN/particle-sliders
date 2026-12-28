"""Train the small linear toy adapter through the released paired game on CPU.

Inputs and target changes are already expressed relative to the frozen base.
Only the selected training pairs enter this function. No evaluation features,
oracle scores, measured output quality or policy identifiers reach the learner.
"""

from dataclasses import dataclass
from operator import index

import numpy as np
import torch
from particle_sliders import engine
from torch import nn

STEPS = 96
SIGMA = 0.15
LR = 0.0125
D_LR_MULT = 3.0


@dataclass(frozen=True)
class _Pair:
    row: torch.Tensor
    target: torch.Tensor
    neutral: torch.Tensor


def _projection(inputs, outputs):
    layer = nn.Linear(inputs, outputs, bias=False, device="cpu", dtype=torch.float32)
    nn.init.zeros_(layer.weight)
    return layer


class _Adapter:
    def __init__(self, inputs, outputs):
        self.network = _projection(inputs, outputs)

    def generated(self, pair):
        return self.network(pair.row)

    def metadata(self):
        return {"protocol": "teacher-hillclimb-linear-residual-v1", "neutral": "zero"}


class _Critic(nn.Module):
    """Observe interactions between scene features and response coordinates."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.projection = _projection(inputs, outputs)

    def forward(self, response, condition):
        return (self.projection(condition) * response).sum(dim=1)


def require_release(release):
    """The historical experiments remain explicitly pinned to their original release."""
    if release not in ("0.20.0", "0.20.1") or (
        engine.PG_VERSION,
        engine.DEFAULT_PRESET,
    ) != (release, "unified_v22"):
        raise RuntimeError(f"This study requires ParticleGAN {release} and Unified v22")


def fit(x, y, *, seed, steps=STEPS, release="0.20.0"):
    """Return raw W from N selected [features, residual] pairs for x_eval @ W.

    Use one full batch for both phases of every update. The engine verifies
    release sources, owns the stochastic streams and supplies both optimizers.
    Run multiple fits in one CPU process to amortize the PyTorch import.
    Keep OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS at one.
    """
    require_release(release)
    x, y = (
        torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device="cpu")
        for a in (x, y)
    )
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not 2 <= len(x) <= 512:
        raise ValueError("Expected 2 to 512 paired rows in two matrices")
    if min(x.shape[1], y.shape[1]) == 0 or not all(
        torch.isfinite(a).all() for a in (x, y)
    ):
        raise ValueError("Expected nonempty finite input and target coordinates")
    rows = [_Pair(u, v, torch.zeros_like(v)) for u, v in zip(x.split(1), y.split(1))]
    with torch.random.fork_rng(devices=[]):
        game = engine.ConditionalParticleGAN(
            _Adapter(x.shape[1], y.shape[1]),
            rows,
            _Critic(x.shape[1], y.shape[1]),
            conditions=x,
            response_domain="continuous_vector",
            penalty_input_domain="continuous",
            batch_size=len(rows),
            seed=index(seed),
            total_steps=steps,
            sigma=SIGMA,
            recipe_overrides={"lr": LR, "d_lr_mult": D_LR_MULT},
            ema_decay=None,
        )
        for _ in range(steps):
            game.step()
        return game.export_state_dict()["network"]["weight"].numpy().T.copy()
