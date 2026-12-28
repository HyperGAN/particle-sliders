"""Replay ink fallback purchases before joining the held-out ballots.

Useful counts include short caches. Credited counts require a full cache
within the same panel. Both schedules use the original ink selector.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..archive import digest, require
from ..policy import COUNT
from ..study import dump
from . import ink, menu, prints, rescue, retry, simulate, votes

LOCK = "rescue-ink-lock.json"


def lock(source):
    """Use only D to identify hard passes, make purchases and choose teachers."""
    grades = ink.reader(source)
    blocks = {}
    for index, b in enumerate(prints.BLOCKS):
        scenes = prints.indices(b)
        order = retry.schedule(32, 710003 + 1000 * index)
        available = set(ink.jobs(b))
        valid = np.zeros((32, menu.ACTIONS), dtype=bool)
        for item in available:
            i, _, k = item
            valid[scenes.index(i), k] = bool(ink.choose([item], grades))

        blocks[b] = {}
        for arm, scheduled in ink.schedules(b).items():
            # "agreement" names the 32 × 2 schedule, not the ink ranking.
            mask = rescue.purchase(valid, order, "agreement" if arm == "wide" else arm)
            paid = ink.pairs(b, [np.flatnonzero(row).tolist() for row in mask])
            require(
                paid <= available and len(mask) + len(paid) == 96 and mask.any(1).all(),
                "different ink budget or menu",
            )
            baseline = ink.pairs(b, scheduled)
            old = ink.choose(baseline, grades)
            new = ink.choose(paid, grades)
            if len(old) == COUNT:
                require(
                    baseline == paid and old == new, "changed a complete ink request"
                )
            require(len(new) >= len(old), "lost a valid scene")
            blocks[b][arm] = {
                "baseline": {"paid": sorted(baseline), "choices": old},
                "fallback": {"paid": sorted(paid), "choices": new},
            }
    return {
        "reader_sha256": digest((source / "ink-reader.csv").read_bytes()),
        "blocks": blocks,
    }


def evaluate(source, path=None):
    frozen = lock(source)
    path = path or source / LOCK
    expected = json.dumps(frozen, sort_keys=True, indent=2, allow_nan=False) + "\n"
    require(path.read_text() == expected, "ink fallback lock changed")
    required = {k for b in prints.BLOCKS for k in ink.jobs(b)}
    labels = votes.readings(source / "ink-votes.csv", required)
    counts = {
        k: sum(r["useful"] for r in table.values()) for k, table in labels.items()
    }
    good = {k for k, n in counts.items() if n >= 2}

    def compare(blocks, arm):
        report = {}
        useful = {}
        for name in ("baseline", "fallback"):
            rows = [frozen["blocks"][b][arm][name] for b in blocks]
            full = [r for r in rows if len(r["choices"]) == COUNT]
            paid = {k for r in rows for k in r["paid"]}
            starts = {i for i, _, _ in paid}
            chosen = {k for r in rows for k in r["choices"]}
            useful[name] = chosen & good
            report[name] = {
                "starts": len(starts),
                "positives": len(paid),
                "renders": len(starts) + len(paid),
                "slots": COUNT * len(rows),
                "selected": len(chosen),
                "complete": len(full),
                "short": len(rows) - len(full),
                "opportunities": len({i for i, _, _ in paid & good}),
                "useful": len(useful[name]),
                "credited_useful": sum(k in good for r in full for k in r["choices"]),
                "individual": {
                    r: sum(labels[k][r]["useful"] for k in chosen)
                    for r in votes.READERS
                },
                "disagreement": sum(0 < counts[k] < 3 for k in chosen),
                "unknowns": sum(
                    r["unknown"] for k in chosen for r in labels[k].values()
                ),
            }
        old, new = report["baseline"], report["fallback"]
        return {
            **report,
            "rescued": new["complete"] - old["complete"],
            "credited_delta": new["credited_useful"] - old["credited_useful"],
            "delta": new["useful"] - old["useful"],
            "gained": len(useful["fallback"] - useful["baseline"]),
            "lost": len(useful["baseline"] - useful["fallback"]),
        }

    return {
        "blocks": {
            b: {arm: compare([b], arm) for arm in ink.ARMS} for b in prints.BLOCKS
        },
        "overall": {arm: compare(prints.BLOCKS, arm) for arm in ink.ARMS},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument(
        "--lock", type=Path, help="Selection file, default SOURCE/" + LOCK
    )
    args = parser.parse_args(argv)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "select":
        dump(args.out / LOCK, lock(args.source))
    else:
        dump(args.out / "rescue-ink.json", evaluate(args.source, args.lock))


if __name__ == "__main__":
    main()
