"""Repeat the two-bank tests on displayed 8-bit differences at the same raw 1×."""

import argparse
import csv
from functools import cache
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import geometry, quantized, region, render, simulate, stock, units, votes
from . import recovery as r
from . import recovery_game as game
from . import recovery_readout as rr
from . import strength_trial as trial

COLUMNS = [*stock.HEAD, *rr.METRICS, *("map_" + k for k in rr.METRICS)]


def scenes(change, goal):
    """Integer dot products suffice after display. A vanishing reference fails."""

    def dot(a, b):
        return np.einsum("ijk,ijk->i", a, b)

    energy = dot(goal, goal)
    projected = dot(change, goal)
    actual = dot(change, change)
    # Bound gain to [3/4, 5/4]. Relative squared spill is at most 9/400.
    ok = (energy > 0) & (4 * projected >= 3 * energy) & (4 * projected <= 5 * energy)
    diff = 400 * (actual * energy - projected**2) - 9 * energy**2
    accepted = diff <= 0
    # Products can exceed the exact-integer range of float64 at the cutoff.
    for i in np.flatnonzero(ok & (abs(diff) <= 1e-12 * energy**2)):
        a, g, p = int(actual[i]), int(energy[i]), int(projected[i])
        accepted[i] = 400 * (a * g - p**2) <= 9 * g**2
    return ok & accepted


@cache
def image(frame, index):
    return pixels.drawing(2, frame, index)[1]


def drawings(seed, effect):
    if effect in pixels.EFFECTS:
        keys = quantized.indices(seed)
    else:
        rng = np.random.default_rng([seed, 951])
        keys = [
            (f, int(i)) for f in range(4) for i in rng.choice(96, 16, replace=False)
        ]
    return np.stack([image(*x) for x in keys])


class Display:
    def __init__(self, x):
        self.x = x
        self.off = quantized.displayed(x[..., 1:2])
        self.references = {}

    def difference(self, w):
        y = self.x @ w
        y += self.x[..., 1:2]
        np.clip(y, 0, 1, out=y)
        np.rint(y * 255, out=y)
        y -= self.off
        return y

    def check(self, effect, w):
        other = (
            pixels.EFFECTS[1 - pixels.EFFECTS.index(effect)]
            if effect in pixels.EFFECTS
            else region.other(effect)
        )
        change = self.difference(w)
        result = []
        for e in (effect, other):
            if e not in self.references:
                self.references[e] = self.difference(units.goal(e))
            flags = scenes(change, self.references[e])
            result.append(int(simulate.works(flags)))
        return result


def score(boards, effect, w):
    if w is None:
        return [0] * len(rr.METRICS)
    (a, u), (b, v) = (x.check(effect, w) for x in boards)
    return [a, b, a * b, max(u, v)]


def generate(out, source, cache_dir, task, *, scale_from=None):
    tag = r.TAG if task is game else task.TAG
    photos = archive.read(source / rr.FILE)
    require(rr.extract(cache_dir) == photos, "different photographic inputs")
    x = np.stack(
        [geometry.features(render.load(cache_dir, i)) for i in render.FOLDS[rr.FOLD]]
    )
    photo = Display(geometry.readout.grouped(x))
    weights = iter(stock.read_exports(source, False, tag))
    scaled = []
    seed = None
    with (out / (tag + "-display.csv")).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for (job, _, gram), row in zip(task.checked(source), weights, strict=True):
            _, head, _, coef = job
            _, e, s = head[:3]
            require(row[:6] == list(map(str, head)), "different game")
            if s != seed:
                seed = s
                drawing = Display(drawings(s, e))
                z = drawing.x
                require(
                    np.array_equal(gram, z.transpose(0, 2, 1) @ z), "different drawings"
                )
                known = {}
                original = {}

            def inspect(w, drawing=drawing, e=e, known=known):
                key = w.tobytes() if w is not None else None
                if key not in known:
                    known[key] = score((drawing, photo), e, w)
                return known[key]

            if head[4] < COUNT:
                require(coef is None and not any(row[6:]), "missing fit expected")
                fitted = target = None
            else:
                fitted = np.asarray(row[6:], dtype=float).reshape(13, 3)
                require(np.isfinite(fitted).all(), "nonfinite fit")
                target = coef[0]
            writer.writerow([*head, *inspect(fitted), *inspect(target)])
            if scale_from is not None:
                arm = head[3]
                if arm in scale_from:
                    base, amount = scale_from[arm]
                    require(
                        base in original
                        and (original[base] is None) == (fitted is None),
                        "different scaling inputs",
                    )
                    value = None if fitted is None else amount * original[base]
                    scaled.append([*head, *inspect(value)])
                original[arm] = fitted
    print(tag, "displayed at 1×")
    return scaled


def changes(before, after):
    return {
        a: {
            "new_pass": int((after[a][..., 2] > v[..., 2]).sum()),
            "new_failure": int((after[a][..., 2] < v[..., 2]).sum()),
        }
        for a, v in before.items()
    }


def evaluate(out, source, task):
    tag = r.TAG if task is game else task.TAG
    arms = r.ARMS if task is game else {trial.TAG: trial.ARMS}
    plan = source / task.PLAN
    require(archive.digest(plan.read_bytes()) == task.FROZEN, "different plan")
    ledger = {k: {a: [] for a in v} for k, v in arms.items()}
    rows = {k: {a: [] for a in v} for k, v in arms.items()}
    scores = votes.records(source / (tag + "-display.csv"), COLUMNS)
    raw = [
        votes.records(source / (tag + ext), [*stock.HEAD, *rr.METRICS])
        for ext in (".csv", "-estimates.csv")
    ]
    for info, display, y, z in zip(
        votes.records(plan, task.COLUMNS), scores, *raw, strict=True
    ):
        require(info[:6] == display[:6] == y[:6] == z[:6], "unmatched display scores")
        row = dict(zip(task.COLUMNS, info, strict=True))
        k, a = row["panel"], row["arm"]
        v = np.asarray([y[6:], z[6:], display[6:10], display[10:]], dtype=int)
        require(
            np.isin(v, (0, 1)).all()
            and np.array_equal(v[:, 0] * v[:, 1], v[:, 2])
            and (int(row["teachers"]) == COUNT or not v.any()),
            "invalid display indicators",
        )
        ledger[k][a].append(row)
        rows[k][a].append(v)
    panels = {}
    for key, by_arm in rows.items():
        name = key if task is game else r.REGULAR
        shape = len(r.CELLS[name]), r.N[name], len(rr.METRICS)
        raw_game, raw_map, fitted, supplied = [
            {a: np.asarray(v)[:, j].reshape(shape) for a, v in by_arm.items()}
            for j in range(4)
        ]
        panel = {}
        for method, before, after in (
            ("game", raw_game, fitted),
            ("estimate", raw_map, supplied),
        ):
            measures = (
                rr.summarize(key, after, ledger[key])
                if task is game
                else trial.summarize(after, ledger[key], forecasts=False)
            )
            panel[method] = {**measures, "changes": changes(before, after)}
        panel["training"] = rr.training_value(name, fitted, supplied)
        panels[key] = panel
    study.dump(out / (tag + "-display.json"), panels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=(r.TAG, trial.TAG))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    task = game if args.task == r.TAG else trial
    if args.cache is not None:
        generate(args.out, args.source, args.cache, task)
    else:
        evaluate(args.out, args.source, task)
