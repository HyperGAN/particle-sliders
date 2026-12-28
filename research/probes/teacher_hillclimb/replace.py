"""Post-hoc check. Protect incumbent teachers unless a specific check finds a clear alternative."""

import argparse
from pathlib import Path

from . import archive, transfer
from .policy import COUNT
from .study import dump


def protect(candidates, original):
    """Use (id, scene, clear, score) rows in input order. Preserve retained slots."""
    if len(original) < COUNT:
        return list(original)
    incumbent = set(original)
    rank = sorted(
        candidates, key=lambda r: (r[2], r[0] in incumbent, r[3]), reverse=True
    )
    kept = {}
    for item, scene, _, _ in rank:
        kept.setdefault(scene, item)
        if len(kept) == COUNT:
            break
    archive.require(len(kept) == COUNT, "incomplete pool")
    revised = set(kept.values())
    new = iter(k for k in kept.values() if k not in incumbent)
    return [k if k in revised else next(new) for k in original]


def repair(rows, grades):
    """Input consists of one already gated pool. Use only one visual reading."""
    original = [transfer.key(r) for r in rows if r["kept"]]
    candidates = [
        (
            transfer.key(r),
            r["scene"],
            transfer.clear(grades, transfer.key(r)),
            r["boss"],
        )
        for r in rows
    ]
    return set(protect(candidates, original))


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
