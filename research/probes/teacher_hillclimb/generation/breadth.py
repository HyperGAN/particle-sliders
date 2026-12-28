"""Trade a repeat attempt for a new scene at a fixed total render cost."""

import argparse
from dataclasses import dataclass, fields, replace
from pathlib import Path

from .. import archive, study
from ..archive import require
from . import menu, retry
from . import simulate as s

RENDERS = 96
STREAM = 48
ARMS = ("clean", "balanced", "retry", "two", "placebo", "breadth")


@dataclass(frozen=True)
class Plan(retry.Plan):
    starts: int = 24


def prefix(table, n):
    require(n <= len(table.frame), "stream exhausted")
    return menu.Menu(*(getattr(table, f.name)[:n] for f in fields(menu.Menu)))


def collect(table, plan, rule, seed, *, placebo=False):
    return retry.collect(
        prefix(table, plan.starts), plan, rule, seed, renders=RENDERS, placebo=placebo
    )


def tasks(dev):
    for i, c in enumerate(s.CONDITIONS):
        for j, e in enumerate(s.pixels.EFFECTS):
            start = (660000 if dev else 670000) + 1000 * (2 * i + j)
            for k in range(32 if dev else s.N):
                yield c, e, start + k


def feasible(plan):
    return (1 + plan.start) * plan.starts <= RENDERS <= (1 + plan.cap) * plan.starts


def candidates(plan):
    yield from (p for p in retry.neighbors(plan) if feasible(p))
    for n in range(20, STREAM + 1, 4):
        for first in (1, 2):
            maximum = max(plan.cap, (RENDERS - 1) // n)
            p = replace(plan, starts=n, start=first, cap=maximum)
            if feasible(p):
                yield p


def develop():
    samples = [s.draw(e, c, k, n=STREAM) for c, e, k in tasks(True)]
    return retry.search(samples, Plan(**vars(retry.locked())), candidates, collect)


def locked():
    return Plan(**archive.read(s.DATA / "breadth.json")["plan"])


def selections(t, rule, plan, prior):
    return {
        "clean": None,
        "balanced": menu.collect(prefix(t.menu, 24), "balanced", rule, t.seed)[0],
        "retry": retry.collect(prefix(t.menu, 24), prior, rule, t.seed)[0],
        "two": collect(t.menu, Plan(starts=32, start=2), rule, t.seed)[0],
        "placebo": collect(t.menu, plan, rule, t.seed, placebo=True)[0],
        "breadth": collect(t.menu, plan, rule, t.seed)[0],
    }


def summarize(rows):
    return retry.summarize(rows, arms=ARMS, expected=tasks(False))


def confirm(out):
    plan, prior = locked(), retry.locked()
    retry.record(
        out,
        "breadth",
        tasks(False),
        lambda t, rule: selections(t, rule, plan, prior),
        summarize,
        n=STREAM,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "test"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "dev":
        study.dump(args.out / "breadth.json", develop())
    else:
        confirm(args.out)
