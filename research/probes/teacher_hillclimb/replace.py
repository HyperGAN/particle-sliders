"""Post-hoc check. Protect incumbent teachers unless a specific check finds a clear alternative."""

import argparse
from pathlib import Path

from . import archive, transfer
from .policy import COUNT
from .study import dump


def repair(rows, grades):
    """Input consists of one already gated pool. Use only one visual reading."""
    rank = sorted(
        rows,
        key=lambda r: (transfer.clear(grades, transfer.key(r)), r["kept"], r["boss"]),
        reverse=True,
    )
    kept = {}
    for r in rank:
        kept.setdefault(r["scene"], transfer.key(r))
        if len(kept) == COUNT:
            break
    return set(kept.values())


def inspect():
    rows = archive.load()
    labels = {k: transfer.ratings(k, rows) for k in "abc"}
    result = {}
    for gate in ("valid", "eligible"):
        rotations = {}
        for reader, grades in labels.items():
            by_vibe = {}
            for vibe in sorted({r["vibe"] for r in rows}):
                available = [r for r in rows if r["vibe"] == vibe and r[gate]]
                original = {transfer.key(r) for r in available if r["kept"]}
                selected = repair(available, grades)
                archive.require(len(original) == len(selected) == COUNT, "incomplete")
                added, removed = selected - original, original - selected
                archive.require(
                    all(transfer.clear(grades, x) for x in added), "unclear change"
                )
                archive.require(
                    not any(transfer.clear(grades, x) for x in removed),
                    "lost a verified pair",
                )
                ref = {
                    transfer.key(r)
                    for r in available
                    if all(
                        transfer.clear(t, transfer.key(r))
                        for k, t in labels.items()
                        if k != reader
                    )
                }
                by_vibe[vibe] = {
                    "original": len(original & ref),
                    "revised": len(selected & ref),
                    "swaps": len(added),
                    "gained": len(added & ref),
                    "lost": len(removed & ref),
                }
            rotations[reader] = by_vibe
        result[gate] = rotations
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    dump(args.out / "replacement.json", inspect())
