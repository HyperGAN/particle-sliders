"""Search on planted local and whole edits. Test on fresh seeds only after locking."""

import argparse
import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import monotonic

import torch

from research.probes.keep_scene.isolation.universal.where.allocation import (
    Rule,
    moments,
    signal,
    solve,
)

DEV = "cuda:0"
FIT = 6
CASES = ("local", "diffuse", "whole", "hidden", "missing", "conflict", "opposite")
SEARCH = CASES[:4]
ARMS = ("raw", "where", "where-gain", "where-shuffle")
COLUMNS = ("clean_projection", "error_rms", "outside_rms", "orthogonal_rms")
DEVELOP = tuple(range(1371, 1377))
TEST = tuple(range(5410, 5426))


def plant(seed):
    """One bottleneck, identical observable data under two conflicting goals."""
    rng = torch.Generator(device=DEV).manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, device=DEV, generator=rng)

    n, p, rank, width = FIT + 9, 96, 16, 24
    active = (draw(n, p, 1) > 0.55 + 0.32 * draw(n, 1, 1)).float()
    hidden = (draw(n, p, 1) > 0.55).float()
    x = torch.cat(
        (
            torch.ones_like(active),
            active,
            active * draw(n, p, 4),
            (1 - active) * draw(n, p, 4),
            draw(n, p, 6) + 0.3 * draw(n, 1, 6),
        ),
        -1,
    )
    # Hide the part-sensitive features in an anisotropic, rotated basis.
    q = torch.linalg.qr(draw(rank, rank)).Q
    axis = torch.linspace(0.18, 1.7, rank, device=DEV)
    f = ((x + 0.05 * draw(*x.shape)) @ q) * axis
    u = draw(width, rank)
    u[:, 0] *= 2
    u[:, 10:] *= 0.4
    up = (u @ q) / axis / rank**0.5
    raw = f @ up.T
    local = raw * active
    diffuse = (0.35 + 0.65 * active) * raw
    blind = hidden * raw
    # The last three never contribute to hyperparameter selection. Missing
    # target evidence should preserve the file. Conflict asks for the whole
    # edit despite observing exactly the teacher of the local case. Opposite
    # is an accurate teacher whose direction the old slider gets backwards.
    goal = torch.stack((local, diffuse, raw, blind, raw, raw, -local), 1)
    teacher = goal + 0.07 * draw(*goal.shape)
    teacher[:, 4].zero_()
    teacher[:, 5].copy_(teacher[:, 0])
    teacher[:, 6].copy_(-teacher[:, 0])
    assert torch.equal(teacher[:, 5], teacher[:, 0])
    return (
        f[:, None].expand(-1, len(CASES), -1, -1),
        up.expand(len(CASES), -1, -1),
        teacher,
        goal,
    )


class Trial:
    def __init__(self, seeds):
        self.seeds = seeds
        f, u, t, goal = zip(*(plant(s) for s in seeds), strict=True)
        self.f = torch.cat(f, 1)
        self.u = torch.cat(u)
        self.target = torch.cat(t, 1)[:FIT]
        self.goal = torch.cat(goal, 1)[FIT:]
        self.raw = self.f @ self.u.mT
        self.stats = {}
        rng = torch.Generator(device=DEV).manual_seed(8204)
        self.order = torch.rand(
            self.target.shape[:-1], device=DEV, generator=rng
        ).argsort(-1)

    def fit(self, rule, shuffle=False):
        key = (rule.contrast, shuffle)
        if key not in self.stats:
            d = signal(self.target, self.raw[:FIT], rule.contrast)
            if shuffle:
                d = d.gather(-1, self.order)
            self.stats[key] = moments(self.f[:FIT], d, self.u.mT @ self.u)
        u, report = solve(self.stats[key], self.u, rule)
        return self.f @ u.mT, report

    def gain(self, candidate):
        # The toy readout is exactly linear, so this scalar matches mean
        # teacher projection on the calibration groups without a grid search.
        t = self.target
        direction = t / t.square().sum((-2, -1), keepdim=True).clamp_min(1e-20)
        a, b = ((direction * y[:FIT]).sum((0, 2, 3)) for y in (candidate, self.raw))
        return torch.where(b.abs() > 1e-6, a / b, 1.0).clamp(0.05, 3.0)

    def loss(self, rule):
        y, _ = self.fit(rule)
        # Undo a single global gain fitted on the calibration prompts. This
        # keeps a plain strength change from winning the development search.
        z = y[FIT:] / self.gain(y)[None, :, None, None]
        err = (z - self.goal).square().sum((0, 2, 3))
        norm = self.goal.square().sum((0, 2, 3)).clamp_min(1e-20)
        return (
            (err / norm).reshape(len(self.seeds), len(CASES))[:, : len(SEARCH)].mean()
        )

    def evaluate(self, rule):
        y, report = self.fit(rule)
        g = self.gain(y)
        z, _ = self.fit(rule, True)
        assert torch.equal(y[:, 4 :: len(CASES)], self.raw[:, 4 :: len(CASES)])
        assert torch.allclose(y[:, 0 :: len(CASES)], y[:, 5 :: len(CASES)], atol=1e-5)
        arms = (self.raw, y, self.raw * g[None, :, None, None], z)
        q = self.goal
        norm = q.square().sum((0, 2, 3)).clamp_min(1e-20)

        def rms(v):
            return (v.square().sum((0, 2, 3)) / norm).sqrt()

        def measure(estimate):
            e = estimate[FIT:]
            gain = (e * q).sum((0, 2, 3)) / norm
            out = e * (q.square().sum(-1, keepdim=True) == 0)
            residual = e - q * gain[None, :, None, None]
            return torch.stack((gain, rms(e - q), rms(out), rms(residual)), -1)

        data = torch.stack([measure(x) for x in arms], 1).reshape(
            len(self.seeds), len(CASES), len(ARMS), len(COLUMNS)
        )
        assert torch.isfinite(data).all() and torch.isfinite(report).all()
        return {
            "seeds": self.seeds,
            "cases": CASES,
            "arms": ARMS,
            "columns": COLUMNS,
            "mean": {
                k: dict(zip(ARMS, row, strict=True))
                for k, row in zip(CASES, data.mean(0).tolist(), strict=True)
            },
            "matched_gain": g.reshape(len(self.seeds), -1).mean(0).tolist(),
            "per_seed": data.tolist(),
        }


def dump(path, data):
    path.write_text(json.dumps(data, indent=1, allow_nan=False))


@torch.no_grad()
def run(out):
    assert __debug__ and torch.cuda.device_count() == 1
    assert torch.are_deterministic_algorithms_enabled()
    assert set(TEST).isdisjoint(DEVELOP)
    start = monotonic()
    out.mkdir(parents=True, exist_ok=False)
    dev, results = Trial(DEVELOP), {}

    def compete(candidates):
        for candidate in candidates:
            if candidate not in results:
                results[candidate] = dev.loss(candidate)
        key = torch.stack(list(results.values()))
        assert torch.isfinite(key).all()
        return list(results)[int(key.argmin())]

    winner = compete(
        Rule(*params)
        for params in product(
            ("allocation", "teacher"), (1e-4, 0.01, 0.3), (0.25, 0.75, 1.5)
        )
    )
    for scale in (2.0, 1.35):
        winner = compete(
            replace(winner, ridge=winner.ridge * r, amount=winner.amount * a)
            for r, a in product((1 / scale, 1, scale), repeat=2)
            if winner.amount * a <= 4
        )
    record = {
        "development": DEVELOP,
        "tuned_cases": SEARCH,
        "rule": asdict(winner),
        "criterion": "Mean held development error power / desired power after undoing fitted global gain",
        "candidates": [
            {"rule": asdict(k), "loss": float(v)} for k, v in results.items()
        ],
    }
    # The search and its immutable decision precede construction of test draws.
    dump(out / "recipe.json", record)
    test = Trial(TEST).evaluate(winner)
    test["seconds"] = monotonic() - start
    dump(out / "test.json", test)
    print("where", record["rule"], "development loss", float(results[winner]))
    print("planted tests", test["columns"], test["mean"])
    return winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    run(args.out)
