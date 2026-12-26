"""Demonstrate an unchanged estimated filter on purposefully varied gray textures."""

import argparse
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import amplitude, forecast, geometry, release, simulate, stock, textures

TAG = "texture"
ARMS = ("clean", "middle", "upper")
BANKS = ("drawings", "test", "heldout", "both")


def panel(shard=None, *, source=simulate.DATA):
    gram = textures.moments(textures.locked(source))
    for task, head, ids, coef in amplitude.panel(shard, source=source):
        if head[3] in ARMS:
            require(
                len(ids) == head[4] and (len(ids) < COUNT or (coef == coef[0]).all()),
                "one shared target required",
            )
            # The head still identifies the original paid selection. Only
            # the feature maps on which the filter is applied have changed.
            yield replace(task, gram=gram), head, np.arange(len(ids)), coef


def teaching(x, task, scenes, coef):
    require(
        np.array_equal(scenes, np.arange(COUNT))
        and np.array_equal(textures.moments(x), task.gram),
        "different neutral bank",
    )
    return x, x @ coef


def fit(out, source, shard):
    from .. import field

    require(
        all(version(k) == v for k, v in release.STACK.items()), "wrong release stack"
    )
    stock.fit_trials(
        out,
        shard,
        TAG,
        panel(shard, source=source),
        fit=partial(field.fit, release=release.VERSION),
        prepare=partial(teaching, textures.locked(source)),
    )


def measure(data, learner, arm, fold):
    def value(k):
        row = data[*k, arm, learner]
        if fold == "both":
            return min(row["drawings"][1], row["heldout"][1])
        return row[fold][1]

    return np.array([value(k) for k in amplitude.tasks()]).reshape(
        len(stock.CELLS), amplitude.N
    )


def contrast(before, after):
    change = after - before
    estimates = paired(change)
    low = estimates["interval_pp"][0]
    worst = float(change.mean(1).min())
    return {
        "before": int(before.sum()),
        "after": int(after.sum()),
        **estimates,
        "by_effect": {
            e: [int(a[[c == e for _, c in stock.CELLS]].sum()) for a in (before, after)]
            for e in pixels.EFFECTS
        },
        "by_cell": {
            "/".join(k): [int(a[j].sum()) for a in (before, after)]
            for j, k in enumerate(stock.CELLS)
        },
        "worst_cell_pp": round(worst * 100, 3),
        "minimum_after": int(after.sum(1).min()),
        "gain": bool(change.mean() >= 0.05 and low > 0 and worst >= -0.05),
        "preserved": low > -2 and worst >= -0.05,
    }


def report(earlier, new, learner):
    result = {}
    for fold in BANKS:
        result[fold] = {
            a: contrast(*(measure(data, learner, a, fold) for data in (earlier, new)))
            for a in ARMS
        }
    wrong = sum(
        int(v[k][-1])
        for t, v in new.items()
        if t[-1] == learner
        for k in ("drawings", "heldout")
    )
    clean = all(
        result[k]["clean"]["minimum_after"] >= 31 for k in ("drawings", "heldout")
    )
    ok = (
        clean
        and wrong == 0
        and result["drawings"]["upper"]["preserved"]
        and result["heldout"]["upper"]["gain"]
    )
    result.update(
        {
            "clean_passes": clean,
            "wrong": wrong,
            "passes": ok,
            "joint_passes": ok and result["both"]["upper"]["gain"],
        }
    )
    return result


def evaluate(out, source, parts):
    banks = geometry.banks(source)
    stock.replay(
        out,
        parts or source,
        TAG,
        panel(source=source),
        shards=parts is not None,
        raw_wrong=True,
    )
    earlier = geometry.replay(
        source, amplitude.TAG, amplitude.panel(source=source), banks
    )
    new = geometry.replay(out, TAG, panel(source=source), banks)
    require(
        set(new) == {k for k in earlier if k[3] in ARMS}, "unmatched texture replay"
    )
    result = {k: report(earlier, new, k) for k in forecast.LEARNERS}
    study.dump(out / (TAG + ".json"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        if args.shard is None:
            p.error("need --shard")
        fit(args.out, args.source, args.shard)
    else:
        evaluate(args.out, args.source, args.parts)
