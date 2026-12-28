"""Recheck six fixed filters and no change once per new subject and tint."""

import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import (
    chroma_chart,
    color,
    confirm,
    decoder,
    output_votes,
    positive,
    print_agreement,
    readout,
    render,
    simulate,
    standards,
    votes,
)

NAME = "subjects"
FILE = NAME + "-parameters.csv"
SHORT = "positive/suffix"
FULL = "positive/clear"
NEUTRAL = "positive/neutral"
PAIRED = "original/mean"
CHART = "balanced/suffix"
EXACT = "reference/exact"
OFF = "identity/zero"
METHODS = (SHORT, FULL, NEUTRAL, PAIRED, CHART, EXACT, OFF)


def method(c):
    return c.arm + "/" + c.target


def inputs(source):
    """Use only the first saved game fit. Keep a row for each failed fit."""
    goals = standards.standards(source)
    rows = [
        (c, k, seed, w)
        for c, k, seed, w in positive.table(source) + chroma_chart.table(source)
        if method(c) in METHODS[:-2] and (seed is None or seed % 10 == 0)
    ]
    for b, e in confirm.CELLS:
        rows.append(
            (decoder.Case(b, e, "reference", "exact", ()), "direct", None, goals[e])
        )
    expected = {(b, e, m) for b, e in confirm.CELLS for m in METHODS[:-1]}
    keys = [(c.block, c.effect, method(c)) for c, _, _, _ in rows]
    require(
        set(keys) == expected and len(keys) == len(expected),
        "incomplete print comparison",
    )
    return rows


def parameters(rows):
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(decoder.COLUMNS)
    for case, learner, seed, w in rows:
        writer.writerow(
            [*case.head(learner, seed), *([""] * 12 if w is None else w.ravel())]
        )
    return stream.getvalue().encode()


def table(source):
    rows = inputs(source)
    require((source / FILE).read_bytes() == parameters(rows), "different first fits")
    return rows


class Subjects(readout.Panel):
    @property
    def scenes(self):
        return render.FOLDS[self.fold][:16]

    def inspect(self, case, learner, seed):
        return True

    def subjects(self, case):
        i = 16 * confirm.BLOCKS.index(case.block)
        return render.FOLDS[self.fold][i : i + 16]


DESIGN = Subjects(NAME, NAME, confirm.CELLS, table)


def fidelity(rows, checks):
    out = {}
    for e in DESIGN.styles:
        trials = {}
        doses = all(v["working"] == (float(k) == 1) for k, v in checks[e].items())
        for m in METHODS[:-1]:
            values = [
                r
                for r in rows
                if r["effect"] == e and r["arm"] + "/" + r["target"] == m
            ]
            require(len(values) == 4, "wrong number of estimates")
            successes = sum(r["visible"] for r in values)
            wrong = sum(r["other"] for r in values)
            trials[m] = {
                "working": successes,
                "scenes": sum(r["passing"] for r in values),
                "wrong": wrong,
                "reliable": bool(doses and successes >= 3 and wrong == 0),
            }
        out[e] = {"doses": doses, "methods": trials}
    return {"controls": checks, "styles": out}


def numerical(out, source, parts=None):
    result = fidelity(*readout.scored(out, source, parts, DESIGN))
    study.dump(out / "subjects.json", result)
    return result


def flags(source):
    groups = output_votes.groups(source, DESIGN)
    require(
        output_votes.receipt(source, source, DESIGN)
        == archive.read(source / "subjects-votes.json"),
        "different subject votes",
    )
    union = set().union(*groups.values())
    labels = votes.readings(source / "subjects-votes.csv", union)
    result = {e: {m: np.zeros((64, 4), bool) for m in METHODS} for e in DESIGN.styles}
    representatives = {
        e: {m: np.full(64, -1, int) for m in METHODS} for e in DESIGN.styles
    }
    for (b, e, a, t), keys in groups.items():
        case = decoder.Case(b, e, a, t, ())
        require(
            not keys or [q[0] for q in keys] == list(DESIGN.subjects(case)),
            "repeated subject",
        )
        for key in keys:
            j = key[0] - render.FOLDS[NAME].start
            representatives[e][method(case)][j] = key[2]
            v = result[e][method(case)][j]
            v[:3] = [labels[key][r]["useful"] for r in votes.READERS]
            v[3] = v[:3].sum() >= 2
    return result, representatives, len(union)


def verdict(panel, representatives):
    def result(m, t):
        present = representatives[m] >= 0
        require(not t[~present].any(), "credited missing displays")
        return {
            **print_agreement.counts(t[present]),
            **color.summary(t[:, 3]),
            "missing": int((~present).sum()),
            "judged": int(present.sum()),
        }

    counts = {m: result(m, v) for m, v in panel.items()}
    controls = counts[EXACT]["working"] and counts[OFF]["passing"] <= 4
    contrasts = {
        m: print_agreement.compare(panel[SHORT], v)
        for m, v in panel.items()
        if m != SHORT
    }
    for m, comparison in contrasts.items():
        a, b = representatives[SHORT], representatives[m]
        both = (a >= 0) & (b >= 0)
        separate = both & (a != b)
        comparison.update(
            {
                "missing_either": int((~both).sum()),
                "shared_ballot": int((both & (a == b)).sum()),
                "separately_judged": int(separate.sum()),
                "separate_disagreements": (panel[SHORT][separate] != panel[m][separate])
                .sum(0)
                .tolist(),
            }
        )
    lost = contrasts[FULL]["second_only"][3]
    misses = contrasts[CHART]["first_only"][3] + contrasts[CHART]["second_only"][3]
    return {
        "counts": counts,
        "short_against": contrasts,
        "controls": controls,
        "price_qualified": controls
        and counts[SHORT]["working"]
        and lost == 0
        and all(
            counts[SHORT]["passing"] > counts[m]["passing"] for m in (NEUTRAL, PAIRED)
        ),
        "screen_qualified": controls and misses == 0,
        "lost": lost,
        "disagreements": misses,
        "loss_upper95": print_agreement.upper(lost, 64),
        "disagreement_upper95": print_agreement.upper(misses, 64),
    }


def audit(out, source):
    panel, representatives, n = flags(source)
    result = {e: verdict(v, representatives[e]) for e, v in panel.items()}
    summary = {
        "pairs": n,
        "styles": result,
        "passes": all(v["price_qualified"] for v in result.values()),
        "predicts": all(v["screen_qualified"] for v in result.values()),
    }
    study.dump(out / "subjects-audit.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("lock", "measure", "evaluate", "prepare", "audit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--shard", type=int, choices=range(len(confirm.CELLS)))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "lock":
        (args.out / FILE).write_bytes(parameters(inputs(args.source)))
    elif args.stage == "evaluate":
        numerical(args.out, args.source, args.parts)
    elif args.stage == "audit":
        audit(args.out, args.source)
    elif args.cache is None:
        p.error("provide --cache")
    elif args.stage == "prepare":
        output_votes.prepare(args.out, args.source, args.cache, DESIGN)
    elif args.shard is None:
        p.error("measure needs --shard")
    else:
        readout.measure(args.out, args.source, args.cache, args.shard, DESIGN)
