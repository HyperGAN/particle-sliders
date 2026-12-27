"""How reproducible is a useful-print majority on exactly the same pixels?"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .. import archive, study
from ..archive import require
from . import (
    chart_readout,
    confirm_readout,
    distill_readout,
    output_votes,
    positive_readout,
    simulate,
    votes,
)

PANELS = (
    confirm_readout.DESIGN,
    chart_readout.DESIGN,
    positive_readout.DESIGN,
    distill_readout.DESIGN,
)


def ballots(source, design):
    # Check the selection, every shared representative and the sealed ballots
    # before counting a repeated photograph as another reading.
    validated = output_votes.groups(source, design)
    require(
        output_votes.receipt(source, source, design)
        == archive.read(source / f"{design.name}-votes.json"),
        "different votes",
    )
    enrolled = {i for items in validated.values() for i in items}
    grades = votes.readings(source / f"{design.name}-votes.csv", enrolled)
    for _, scene, _, e, arm, target, leader, digest in votes.records(
        source / f"{design.name}-inspect.csv", output_votes.HEAD
    ):
        if not leader:
            continue
        triplet = grades[int(scene), e, int(leader)]
        use = sum(r["useful"] for r in triplet.values()) >= 2
        yield (e, int(scene), digest), (arm, target), use


def repeats(panels):
    records = defaultdict(dict)
    identity = set()
    shared = []
    for name, items in panels:
        means = set()
        for k, group, good in items:
            require(
                records[k].setdefault(name, good) == good, "conflicting shared vote"
            )
            if group == ("identity", "zero"):
                identity.add(k)
            if group in (("visual_agreement", "mean"), ("original", "mean")):
                means.add(k)
        shared.append(means)
    require(all(m == shared[0] for m in shared), "different paired mean displays")
    return records, identity, shared[0]


def describe(votes_by_image):
    rows = [list(r.values()) for r in votes_by_image]
    require(all(len(r) >= 2 for r in rows), "a single ballot is not a repeat")
    return {
        "pairs": len(rows),
        "first_only": sum(a and not b for a, b, *_ in rows),
        "second_only": sum(b and not a for a, b, *_ in rows),
        "both": sum(a and b for a, b, *_ in rows),
        "neither": sum(not a and not b for a, b, *_ in rows),
        "any_change": sum(len(set(row)) > 1 for row in rows),
    }


def evaluate(source):
    data, identity, shared = repeats((p.name, ballots(source, p)) for p in PANELS)
    counts = Counter(len(v) for v in data.values())
    require(
        counts == {1: 832, 2: 384, 3: 16, 4: 64}
        and len(identity) == 16
        and len(shared) == 48
        and all(len(data[k]) == 4 for k in identity | shared),
        "changed recurring displays",
    )
    result = {}
    for e in PANELS[0].styles:
        group = {k for k, v in data.items() if k[0] == e and len(v) > 1}
        edited = group - identity
        common = shared & group
        result[e] = {
            "identity": describe(data[k] for k in group & identity),
            "edited": describe(data[k] for k in edited),
            "by_scene": {
                str(i): describe(data[k] for k in edited if k[1] == i)
                for i in PANELS[0].scenes
            },
            "paired_mean": {
                **describe(data[k] for k in common),
                "useful": {
                    p.name: sum(data[k][p.name] for k in common) for p in PANELS
                },
            },
        }
    return {
        "panel_order": [p.name for p in PANELS],
        "unique": len(data),
        "times_seen": {str(k): v for k, v in counts.items()},
        "styles": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(args.out / "repeat-prints.json", evaluate(args.source))
