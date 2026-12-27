"""Reconstruct the six frozen lists using Vibe's released paired reviewer."""

import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from ..archive import require
from ..policy import COUNT
from . import palette, print_review, simulate, votes


def select(pool, effect, on, observed):
    from particle_sliders_vibe.teacher_review import Pair, review_pairs

    pairs = [
        Pair(k[0], k[2], str(k[0]), on[k], k in pool.original, {})
        for k in sorted(pool.priority)
    ]
    before = sorted(pool.original)
    checked = []

    def judge(pair, state, questions):
        key = (pair.row, effect, pair.option)
        checked.append(key)
        return int(observed[key]["d"]["useful"])

    with TemporaryDirectory() as work:
        revised = review_pairs(Path(work), vibe=effect, pairs=pairs, judge=judge)
    after = sorted((p.row, effect, p.option) for p in revised)
    require(
        len({k[0] for k in after}) == len(after) == len(before) == COUNT
        and len(set(checked)) == len(checked)
        and set(after + checked) <= pool.priority.keys(),
        "invalid review or selection",
    )
    return {"before": before, "after": after, "checked": checked}


def plan(source=simulate.DATA):
    require(version("particle-sliders-vibe") == "0.5.0", "expected Vibe 0.5.0")
    pools = print_review.panels(source)
    observed = votes.readings(
        source / "review-reader.csv",
        print_review.union(pools, valid=True),
        readers=print_review.READER,
    )
    on = {
        (r["scene"], r["effect"], r["action"]): r["on"]
        for r in palette.read(source / "print-measures.csv")
    }
    menus, jobs = {}, []
    for name, pool in pools.items():
        _, effect, arm = name.split("/")
        if arm != "visual_agreement":
            continue
        menu = select(pool, effect, on, observed)
        menus[name] = menu
        for key in sorted(set(menu["after"] + menu["before"])):
            for job in ((key[0], "off", 0), key):
                if job not in jobs:
                    jobs.append(job)
    development = list(range(64, 68))
    test = list(range(600, 632))
    require(
        len(menus) == len(votes.CELLS)
        and not set(development + test).intersection(k[0] for k in jobs),
        "missing request or overlap with the panels",
    )
    jobs.extend((i, "off", 0) for i in development + test)
    return {"menus": menus, "development": development, "test": test, "jobs": jobs}


if __name__ == "__main__":
    print(json.dumps(plan(), sort_keys=True, indent=2, allow_nan=False))
