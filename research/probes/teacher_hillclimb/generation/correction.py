"""Use past game errors to correct a cheap forecast of a change in success rate."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import (
    breadth,
    combined,
    combined_readout,
    consensus_game,
    few_game,
    grade_game,
    mode_game,
    recovery,
    release,
    simulate,
    stock,
    strength_trial,
    votes,
)

ORIGINAL = "balanced", "breadth", "agreement"
ADAPTIVE = {"full": (strength_trial, "full95"), "small": (grade_game, "few")}
HISTORY = "correction-history.csv"
HEADER = ["panel", *stock.HEAD, "fast", "game"]
FORECAST = "correction-forecast.json"
PANELS = {
    "first": (stock.tasks, stock.N, ORIGINAL),
    "second": (consensus_game.tasks, consensus_game.N, ("balanced", "agreement")),
    "adaptive": (strength_trial.tasks, strength_trial.N, tuple(ADAPTIVE)),
}
METHODS = (*ORIGINAL, *ADAPTIVE, "reference")
PAIRS = (
    *combined_readout.PAIRS,
    ("small", "full"),
    ("small", "reference"),
    ("reference", "full"),
)
SOURCES = "small_history", "all_history", "old_game", "fast"
LOCK = "d1ec188bbf7b2fe51a2a9dbca0e74ceb4d6383d1dd07357ec32d676f16f7bfcf"


def locked(source, module, digest):
    path = source / module.PLAN
    require(archive.digest(path.read_bytes()) == digest, "changed acquisition plan")
    return votes.records(path, module.COLUMNS)


def historical_pairs(source, photos):
    """Require the original 96-render purchase and the original fitted weights."""
    saved = stock.read_exports(source, False, release.TAG)
    joined = {tuple(r[:4]): r for r in saved}
    require(len(joined) == len(saved), "duplicate release row")
    for label in ("first", "second"):
        tasks, _, use = PANELS[label]
        for job, _, _ in combined.candidates(tasks()):
            if job[1][3] not in use:
                continue
            key = tuple(map(str, job[1][:4]))
            (result,) = stock.fitted([joined[key]], [job])
            t, head, models = result
            flags = [
                recovery.score((t.test, photos), t.effect, models[k])[2]
                for k in ("fast", "stock")
            ]
            yield [label, *head, *flags]


def adaptive_pairs(source, photos):
    """The old plans already include direct success on the first photo bank."""
    catalog = {}
    for name, (module, arm) in ADAPTIVE.items():
        planned = locked(source, module, module.FROZEN)
        saved = stock.read_exports(source, False, module.TAG)
        items = {}
        for row, weights in zip(planned, saved, strict=True):
            require(row[:6] == weights[:6], "different training inputs")
            if row[3] == arm:
                key = tuple(row[:3])
                require(key not in items, "duplicate adaptive row")
                items[key] = weights, int(row[module.COLUMNS.index("direct")])
        catalog[name] = items
    for c, e, seed in strength_trial.tasks():
        g = simulate.draw(e, c, seed, n=breadth.STREAM).test
        for name, items in catalog.items():
            fit, direct = items.pop((c, e, str(seed)))
            if int(fit[4]) == COUNT:
                w = np.array(fit[6:], float).reshape(13, 3)
                require(np.isfinite(w).all(), "nonfinite parameters")
            else:
                require(not any(fit[6:]) and not direct, "fit without a complete panel")
                w = None
            result = recovery.score((g, photos), e, w)[2]
            yield ["adaptive", c, e, seed, name, *fit[4:6], direct, result]
    require(not any(catalog.values()), "extra adaptive fits")


def prepare(out, source):
    photos = mode_game.first(source)
    with (out / HISTORY).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(historical_pairs(source, photos))
        writer.writerows(adaptive_pairs(source, photos))


def historical(source):
    stream = iter(votes.records(source / HISTORY, HEADER))
    data = {}
    for panel, (tasks, n, arms) in PANELS.items():
        entries = []
        for c, e, seed in tasks():
            flags = []
            for arm in arms:
                row = next(stream)
                require(row[:5] == [panel, c, e, str(seed), arm], "unpaired history")
                x = list(map(int, row[7:]))
                require(
                    0 <= int(row[5]) <= COUNT and (int(row[5]) == COUNT or not any(x)),
                    "short history counted",
                )
                flags.append(x)
            entries.append(flags)
        table = np.array(entries, int).reshape(len(stock.CELLS), n, len(arms), 2)
        require(np.isin(table, [0, 1]).all(), "invalid history")
        data[panel] = {a: table[:, :, j, :] for j, a in enumerate(arms)}
    require(next(stream, None) is None, "extra history")
    return data


def fast_results(source):
    """Only frozen plans from the new sample are available at prediction time."""
    data = {}
    for module, digest, names, field in (
        (combined, combined.DIGEST, ORIGINAL, "fast"),
        (few_game, few_game.FROZEN, (*ADAPTIVE, "reference"), "direct"),
    ):
        col = module.COLUMNS.index(field)
        picked = (r for r in locked(source, module, digest) if r[3] in names)
        lookup = {}
        for row in picked:
            key = tuple(row[:4])
            require(key not in lookup and row[col] in ("0", "1"), "bad fast prediction")
            require(int(row[4]) == COUNT or row[col] == "0", "short success")
            lookup[key] = int(row[col])
        for a in names:
            records = [
                lookup.pop((c, e, str(seed), a)) for c, e, seed in few_game.tasks()
            ]
            data[a] = np.array(records).reshape(len(stock.CELLS), few_game.N)
        require(not lookup, "extra prediction")
    return data


def estimates(a, fast, history):
    """Predict means without rounding or clipping. Use historical paired differences."""
    borrowed = "small" if a == "reference" else a
    panels = [d[borrowed] for d in history.values() if borrowed in d]
    sample = np.concatenate(panels, axis=1)
    early = panels[0][:, :4]

    def summaries(x):
        return {
            "attempts": int(x.shape[0] * x.shape[1]),
            "fast": int(x[..., 0].sum()),
            "game": int(x[..., 1].sum()),
            "added": int((x[..., 1] > x[..., 0]).sum()),
            "lost": int((x[..., 1] < x[..., 0]).sum()),
        }

    def error(x):
        return float((x[..., 1] - x[..., 0]).mean())

    mean = float(fast[a].mean())
    return {
        "past": summaries(sample),
        "early": summaries(early),
        "rates": {
            "fast": mean,
            "old_game": float(sample[..., 1].mean()),
            "small_history": mean + error(early),
            "all_history": mean + error(sample),
        },
    }


def predict(out, source):
    past, future = historical(source), fast_results(source)
    arms = {a: estimates(a, future, past) for a in METHODS}
    pairs = {
        a + "/" + b: {
            m: 100 * (arms[a]["rates"][m] - arms[b]["rates"][m]) for m in SOURCES
        }
        for a, b in PAIRS
    }
    study.dump(
        out / FORECAST,
        {
            "history": archive.digest((source / HISTORY).read_bytes()),
            "plans": [combined.DIGEST, few_game.FROZEN],
            "arms": arms,
            "gain_pp": pairs,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("history", "predict"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (prepare if a.stage == "history" else predict)(a.out, a.source)
