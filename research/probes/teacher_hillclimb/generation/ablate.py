"""Isolate agreement without also changing the exponent on image quality."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from ..summarize import paired
from . import agreement as a
from . import breadth
from . import simulate as s


def rows(coarse):
    rule = study.locked()[1]
    plan = breadth.locked()
    scores, full = a.ranks()
    remove = replace(full, direction=0.0)
    for c, e, k in a.tasks(False):
        task = s.draw(e, c, k, n=breadth.STREAM)
        obs = a.prepare(task, plan, rule, coarse=coarse)
        before = a.selections(obs, scores, full, k)
        for arm, ids in {**before, "ablation": obs.pick(remove)}.items():
            yield [c, e, k, arm, *s.evaluate(task, *s.teachers(task, ids))]


def measure(data):
    arms = (*a.ARMS, "ablation")
    require(
        [tuple(row[:4]) for row in data]
        == [(*trial, arm) for trial in a.tasks(False) for arm in arms],
        "missing or duplicate trial",
    )
    result = {}
    for key in ("raw", "calibrated"):
        matrix = np.array([row[4 + s.METRICS.index(key)] for row in data]).reshape(
            -1, s.N, len(arms)
        )
        m = {arm: matrix[:, :, i] for i, arm in enumerate(arms)}
        result[key] = {
            "total": {arm: int(x.sum()) for arm, x in m.items()},
            "paired": {
                f"{x}-{y}": paired(m[x] - m[y])
                for x, y in (
                    ("scores", "original"),
                    ("agreement", "ablation"),
                    ("ablation", "scores"),
                )
            },
        }
    return result


def run(out):
    results = {}
    with (out / "ablation.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["reader", "condition", "effect", "seed", *s.METRICS])
        for which in ("test", "coarse"):
            data = list(rows(which == "coarse"))
            with (s.DATA / f"agreement-{which}.csv").open() as stream:
                previous = list(csv.reader(stream))[1:]
            require(
                previous
                == [list(map(str, row)) for row in data if row[3] != "ablation"],
                "previous trials no longer match",
            )
            writer.writerows(
                [which, *r[:3], *r[4:]] for r in data if r[3] == "ablation"
            )
            results[which] = measure(data)
    study.dump(out / "ablation.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.out)
