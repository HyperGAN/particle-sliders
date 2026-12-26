"""Stock image game on complete RGB edits. No feature or target from a test scene."""

import numpy as np
import torch
from particle_sliders import engine
from torch import nn

from .pixels import SIDE
from .policy import COUNT
from .stock import D_LR_MULT, LR, STEPS, _Pair, _projection

SCALE = 16.0
SIGMA = 0.05
TAPS = 13


def image(values):
    """Put a complete grid of row-major RGB pixels in NCHW layout."""
    return values.transpose(1, 2).reshape(-1, 3, SIDE, SIDE).contiguous()


class _Adapter:
    def __init__(self, width):
        self.network = _projection(width, 3)

    def generated(self, pair):
        return image(self.network(pair.row)) * SCALE

    def metadata(self):
        return {"protocol": "teacher-hillclimb-rgb-v1", "output": "RGB residual"}


class _Critic(nn.Module):
    """Learn a shared RGB template as a function of the neutral drawing."""

    def __init__(self, width):
        super().__init__()
        self.projection = _projection(width, 3)

    def forward(self, response, condition):
        x = condition.reshape(-1, SIDE * SIDE, self.projection.in_features)
        return (image(self.projection(x)) * response).sum((1, 2, 3))


def fit(
    features,
    changes,
    *,
    seed,
    steps=STEPS,
    lr=LR,
    rotate=False,
    width=TAPS,
    release="0.20.0",
):
    """Only the 16 neutral feature maps and rendered RGB differences enter training."""
    if (
        width not in (4, TAPS)
        or features.shape != (COUNT, SIDE * SIDE, width)
        or changes.shape != (COUNT, SIDE * SIDE, 3)
    ):
        raise ValueError("Need 16 complete matched color fields")
    if not (np.isfinite(features).all() and np.isfinite(changes).all()):
        raise ValueError("Nonfinite field")
    if release not in ("0.20.0", "0.20.1") or (
        engine.PG_VERSION,
        engine.DEFAULT_PRESET,
    ) != (release, "unified_v22"):
        raise RuntimeError(f"This study requires ParticleGAN {release} and Unified v22")
    # Decorrelate using the selected neutrals alone. No targets enter this
    # invertible change of features. Leave the RGB field intact.
    gram = (features.transpose(0, 2, 1) @ features).mean(0)
    basis = np.linalg.inv(np.linalg.cholesky(gram + 1e-8 * np.eye(width)).T)
    if rotate:
        rotation, _ = np.linalg.qr(
            np.random.default_rng(42).normal(size=(width, width))
        )
        basis = basis @ rotation
    x = torch.tensor(features @ basis, dtype=torch.float32, device="cpu")
    y = image(torch.tensor(changes, dtype=torch.float32, device="cpu"))
    rows = [
        _Pair(u, v, torch.zeros_like(v))
        for u, v in zip(x.split(1), y.split(1), strict=True)
    ]
    with torch.random.fork_rng(devices=[]):
        game = engine.ConditionalParticleGAN(
            _Adapter(width),
            rows,
            _Critic(width),
            conditions=x.flatten(1),
            response_domain="continuous_field",
            penalty_input_domain="auto",
            response_scale=SCALE,
            batch_size=COUNT,
            seed=int(seed),
            total_steps=steps,
            sigma=SIGMA,
            recipe_overrides={"lr": lr, "d_lr_mult": D_LR_MULT},
            ema_decay=None,
        )
        for _ in range(steps):
            game.step()
        w = game.export_state_dict()["network"]["weight"].numpy().T.copy()
    return basis @ w * SCALE
