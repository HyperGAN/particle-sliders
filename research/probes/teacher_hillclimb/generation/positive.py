"""Fit a brightness-preserving two-band print from positive images alone."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import color, confirm, donors, marginal, palette, prints, render, simulate

ARMS = ("clear", "all", "suffix", "neutral")
PRICES = {"clear": 64, "all": 64, "suffix": 32, "neutral": 32}
MEASUREMENTS = "positive-bands.json"
PARAMETERS = "positive-parameters.csv"


def read_one(image, style):
    """Read just one proposed print, with no other image or pairing metadata."""
    rgb = np.asarray(image)
    require(
        style in marginal.TINTS
        and rgb.ndim == 3
        and rgb.shape[-1] == 3
        and min(rgb.shape[:2]) >= 16
        and rgb.dtype.kind == "f"
        and np.isfinite(rgb).all(),
        "use a floating-point RGB field and a supported print",
    )
    grade = palette.reading(palette.describe(palette.display(rgb)), style)[1]
    return {"grade": grade, "bands": color.bands(rgb)}


def by_prompt(options):
    """Each subject can contribute at most one vote per brightness band."""
    result = []
    for j in range(2):
        values = [r["bands"][j] for r in options if r["bands"][j] is not None]
        result.append(np.median(values, axis=0).tolist() if values else None)
    return result


def estimate(groups, *, clear=True, stop_after=None):
    if stop_after is not None:
        require(
            clear and type(stop_after) is int and 3 <= stop_after <= 32,
            "invalid stopping count",
        )
    values, used, counts = [], [], [0, 0]
    for i, options in enumerate(groups):
        accepted = []
        for action, item in options:
            require(item["grade"] in (-1, 0, 1, 2), "invalid grade")
            if not clear or item["grade"] == 2:
                used.append([i, action])
                accepted.append(item)
        current = by_prompt(accepted)
        values.append(current)
        if stop_after is not None:
            for j, entry in enumerate(current):
                counts[j] += int(entry is not None)
            if min(counts) >= stop_after:
                break
    return dict(donors.estimate(values), used=used, prompts=len(values))


@dataclass(frozen=True)
class Print:
    renders: int
    measurements: tuple
    weight: np.ndarray | None

    def apply(self, rgb, alpha=1.0):
        require(self.weight is not None, "insufficient donors")
        return color.edit(rgb, self.weight, alpha)


def collect(style, positive, *, suffix_only=False, stop_after=None):
    """Ask positive(scene, action) for unit-scale RGB. A failed call may return None."""
    require(
        style in marginal.TINTS
        and type(suffix_only) is bool
        and (suffix_only or stop_after is None),
        "expected a print request",
    )
    order = prints.DESCRIPTIONS[:1] if suffix_only else prints.DESCRIPTIONS

    def groups():
        for i in range(32):
            current = []
            for k in order:
                rgb = positive(i, k)
                if rgb is not None:
                    current.append((k, read_one(rgb, style)))
            yield current

    result = estimate(groups(), stop_after=stop_after)
    w = result["weight"]
    return Print(
        result["prompts"] * len(order),
        tuple(result["measurements"]),
        None if w is None else np.array(w),
    )


def cells(dev):
    return marginal.CELLS if dev else confirm.CELLS


def indices(b):
    return prints.indices(b) if b in prints.BLOCKS else confirm.indices(b)


def source_name(dev):
    return "positive-dev-bands.json" if dev else MEASUREMENTS


def jobs(b, e, arm):
    for i in indices(b):
        if arm == "neutral":
            yield i, "off", 0
        else:
            for k in (
                prints.DESCRIPTIONS[:1] if arm == "suffix" else prints.DESCRIPTIONS
            ):
                yield i, e, k


def extract(source, cache, dev):
    manifest = "print-source.json" if dev else "confirm-source.json"
    all_jobs = (
        [j for b in prints.BLOCKS for j in prints.jobs(b)] if dev else confirm.jobs()
    )
    require(
        render.verify_cache(cache, all_jobs) == archive.read(source / manifest),
        "different source bank",
    )
    table = {}
    for b, e in cells(dev):
        table[f"{b}/{e}"] = [
            [i, mode, k, read_one(render.load(cache, i, mode, k), e)]
            for a in ("clear", "neutral")
            for i, mode, k in jobs(b, e, a)
        ]
    return {"manifest": archive.digest((source / manifest).read_bytes()), "rows": table}


def catalog(source, dev):
    data = archive.read(source / source_name(dev))
    manifest = "print-source.json" if dev else "confirm-source.json"
    require(
        data["manifest"] == archive.digest((source / manifest).read_bytes()),
        "different source receipt",
    )
    measured = palette.read(
        source / ("print-measures.csv" if dev else "confirm-measures.csv")
    )
    grades = {(r["scene"], r["effect"], r["action"]): r["on_grade"] for r in measured}
    for b, e in cells(dev):
        rows = data["rows"][f"{b}/{e}"]
        require(
            [tuple(r[:3]) for r in rows]
            == [*jobs(b, e, "clear"), *jobs(b, e, "neutral")],
            "different candidate list",
        )
        lookup = {(i, mode, k): item for i, mode, k, item in rows}
        for key in jobs(b, e, "clear"):
            require(lookup[key]["grade"] == grades[key], "different positive grade")
        yield b, e, lookup


def plan(source, dev=False):
    """Check the full audit trail. Give the estimator only its own purchases."""
    for b, e, lookup in catalog(source, dev):
        for arm in ARMS:
            purchases = list(jobs(b, e, arm))
            require(len(purchases) == PRICES[arm], "wrong price")
            groups = {i: [] for i in indices(b)}
            for key in purchases:
                i, _, k = key
                groups[i].append((k, lookup[key]))
            result = estimate(groups.values(), clear=arm in ("clear", "suffix"))
            yield b, e, arm, result


class Case(confirm.Case):
    @property
    def complete(self):
        return bool(self.choices)

    def attempts(self):
        yield "fast", None


def proposed(source, dev=False):
    for b, e, arm, result in plan(source, dev):
        weight = result["weight"]
        pairs = (
            tuple((indices(b)[i], k) for i, k in result["used"])
            if weight is not None
            else ()
        )
        yield (
            Case(b, e, "positive", arm, pairs),
            "fast",
            None,
            None if weight is None else np.asarray(weight),
        )


def write(out, source):
    import csv

    from . import decoder

    with (out / PARAMETERS).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(decoder.COLUMNS)
        for case, learner, seed, w in proposed(source):
            writer.writerow(
                [*case.head(learner, seed), *([""] * 12 if w is None else w.ravel())]
            )


def verified(source):
    from . import decoder

    estimates = list(proposed(source))
    rows = decoder.validated([source / PARAMETERS], (r[0] for r in estimates))
    for a, b in zip(rows, estimates, strict=True):
        require(np.array_equal(a[3], b[3]), "different print estimate")
    return rows


def table(source):
    rows = verified(source)
    for case, learner, seed, w in confirm.table(source):
        if case.arm == "visual_agreement" and case.target == "mean":
            label = "ridge" if learner == "fast" else "original"
            rows.append((replace(case, arm=label), learner, seed, w))
        elif case.arm == "clean" and learner == "stock" and seed % 10 == 0:
            rows.append((case, learner, seed, w))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("extract", "estimate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "estimate" and not args.dev:
        write(args.out, args.source)
    elif args.stage == "extract" and args.cache:
        study.dump(
            args.out / source_name(args.dev), extract(args.source, args.cache, args.dev)
        )
    else:
        p.error("extract requires --cache. estimate is for the new panel only")
