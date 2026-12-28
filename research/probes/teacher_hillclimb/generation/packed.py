"""Try the released game on compact per-scene coordinates. No spatial claim."""

import numpy as np

from ..archive import require
from ..policy import COUNT

WIDTH = 13
LENGTH = WIDTH + 3


def compress(x, y):
    """Retain each scene's X'X, X'Y and Y'Y. Never let Y choose X's basis."""
    x, y = (np.asarray(a, dtype=np.float64) for a in (x, y))
    require(
        x.ndim == y.ndim == 3
        and x.shape[:2] == y.shape[:2]
        and x.shape[1] >= LENGTH
        and 0 < x.shape[2] <= WIDTH
        and y.shape[2] == 3
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "incompatible fields",
    )
    # A separate QR for the target residual avoids a subtraction of
    # nearly equal squared norms. Keep the completion even at deficient rank.
    q, r = np.linalg.qr(x, mode="reduced")
    u = q.transpose(0, 2, 1) @ y
    v = np.linalg.qr(y - q @ u, mode="r")
    n, _, p = x.shape
    a, b = np.zeros((n, LENGTH, p)), np.zeros((n, LENGTH, 3))
    a[:, :p], b[:, :p], b[:, p : p + 3] = r, u, v
    return a, b


def fit(features, changes, *, seed, steps, lr, rotate):
    import torch

    from .. import field

    class PackedAdapter(field._Adapter):
        def generated(self, pair):
            return self.network(pair.row) * field.SCALE

        def metadata(self):
            return {
                "protocol": "teacher-hillclimb-packed-v1",
                "output": "RGB coordinates",
            }

    class PackedCritic(field._Critic):
        def forward(self, response, condition):
            x = condition.reshape(-1, LENGTH, WIDTH)
            return (self.projection(x) * response).sum((1, 2))

    require(
        features.shape == (COUNT, field.SIDE**2, WIDTH)
        and changes.shape == (COUNT, field.SIDE**2, 3)
        and not rotate,
        "use original full-resolution teachers and fixed basis",
    )
    require(
        (field.engine.PG_VERSION, field.engine.DEFAULT_PRESET)
        == ("0.20.0", "unified_v22"),
        "different game",
    )
    gram = (features.transpose(0, 2, 1) @ features).mean(0)
    basis = np.linalg.inv(np.linalg.cholesky(gram + 1e-8 * np.eye(WIDTH)).T)
    a, b = compress(features @ basis, changes)
    x = torch.tensor(a, dtype=torch.float32, device="cpu")
    y = torch.tensor(b, dtype=torch.float32, device="cpu")
    rows = [
        field._Pair(u, v, torch.zeros_like(v))
        for u, v in zip(x.split(1), y.split(1), strict=True)
    ]
    with torch.random.fork_rng(devices=[]):
        game = field.engine.ConditionalParticleGAN(
            PackedAdapter(WIDTH),
            rows,
            PackedCritic(WIDTH),
            conditions=x.flatten(1),
            response_domain="continuous_packed",
            penalty_input_domain="auto",
            response_scale=field.SCALE,
            batch_size=COUNT,
            seed=int(seed),
            total_steps=steps,
            sigma=field.SIGMA,
            recipe_overrides={"lr": lr, "d_lr_mult": field.D_LR_MULT},
            ema_decay=None,
        )
        for _ in range(steps):
            game.step()
        w = game.export_state_dict()["network"]["weight"].numpy().T.copy()
    return basis @ w * field.SCALE


def pilot(exports=None):
    """Refit the original six development controls or rescore their exports."""
    from .. import field_control, pixels
    from ..toy import works

    config = field_control.locked()
    result = []
    for seed in field_control.SEEDS:
        rng = np.random.default_rng(seed)
        x = np.stack(
            [
                pixels.drawing(0, i % 4, k)[1]
                for i, k in enumerate(rng.choice(96, COUNT, replace=False))
            ]
        )
        test = pixels.bank(
            2, np.repeat(np.arange(4), 16), rng.choice(96, 64, replace=False)
        )[0]
        cal = pixels.bank(
            1, np.repeat(np.arange(4), 6), rng.choice(96, 24, replace=False)
        )[0]
        for effect in pixels.EFFECTS:
            goal = pixels.filters(effect)[0]
            w = (
                fit(x, x @ goal, seed=seed, **config)
                if exports is None
                else np.asarray(exports["fits"][len(result)]["weight"], dtype=float)
            )
            require(
                w.shape == (WIDTH, 3) and np.isfinite(w).all(), "invalid compact fit"
            )
            passed = pixels.passing(*pixels.readings(test, w, goal))
            wrong = pixels.score(cal, test, w, field_control.wrong_effect(effect))[0]
            result.append(
                {
                    "effect": effect,
                    "seed": seed,
                    "weight": w.tolist(),
                    "scenes": int(passed.sum()),
                    "working": bool(works(passed)),
                    "wrong": bool(wrong),
                }
            )
    report = {
        "config": config,
        "fits": result,
        "qualified": all(t["working"] and not t["wrong"] for t in result),
    }
    if exports is not None:
        require(report == exports, "different compact pilot")
    return report


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from .. import archive, study

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    result = pilot(
        archive.read(args.replay / "packed-pilot.json") if args.replay else None
    )
    study.dump(args.out / "packed-pilot.json", result)
    print(
        result["qualified"],
        [(r["effect"], r["seed"], r["scenes"], r["wrong"]) for r in result["fits"]],
    )
