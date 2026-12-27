"""Replay visible 1× and continuous-response scores on held-out SD-Turbo scenes."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import color, decoder, palette, render, simulate, standards, votes

MOMENTS = ("index", "scene", "inner", "output_energy")
MEASURES = (
    "visible",
    "passing",
    "g0",
    "g1",
    "g2",
    "g3",
    "weak",
    "low",
    "high",
    "excess",
    "continuous",
    "continuous_scenes",
    "calibrated",
    "cal_scenes",
    "alpha",
    "other",
)
OUTCOMES = decoder.HEAD + list(MEASURES)
DOSES = (0.0, 0.5, 1.0, 2.0)


@dataclass(frozen=True)
class Panel:
    name: str
    fold: str
    cells: tuple
    table: Callable
    include_fast: bool = False

    def inspect(self, case, learner, seed):
        return case.inspect and (
            (learner == "stock" and seed % 10 == 0)
            or (learner == "fast" and self.include_fast)
        )

    @property
    def styles(self):
        return tuple(dict.fromkeys(e for _, e in self.cells))

    @property
    def scenes(self):
        return render.FOLDS[self.fold][:8]

    def subjects(self, case):
        """The original panels use the same subjects in every block."""
        return self.scenes


ORIGINAL = Panel("color", "test", tuple(votes.CELLS), decoder.table)


def exports(rows, goals, shard, design=ORIGINAL):
    b, e = design.cells[shard]
    result = {
        str(i): (e, w)
        for i, (case, _, _, w) in enumerate(rows)
        if (case.block, case.effect) == (b, e) and w is not None
    }
    if e not in {effect for _, effect in design.cells[:shard]}:
        for dose in DOSES:
            result[f"{e}-{dose}"] = (e, goals[e] * dose)
    return result


def write(path, items, design=ORIGINAL):
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(MOMENTS)
        for k, measurements in items.items():
            for i, pair in zip(render.FOLDS[design.fold], measurements, strict=True):
                writer.writerow([k, i, *pair])


def receipt(selected, goals, values, panel):
    """Bind the pixel sums to this exact neutral bank, curve and exported filter."""
    h = hashlib.sha256()
    h.update(
        json.dumps(
            {k: v for k, v in panel.items() if k != "receipts"}, sort_keys=True
        ).encode()
    )
    for key, (effect, w) in selected.items():
        h.update(json.dumps([key, effect]).encode())
        h.update(np.asarray(goals[effect], dtype="<f8").tobytes())
        h.update(np.asarray(w, dtype="<f8").tobytes())
        h.update(np.asarray(values[key], dtype="<i8").tobytes())
    return h.hexdigest()


def measure(out, source, cache, shard, design=ORIGINAL):
    goals = standards.standards(source)
    selected = exports(design.table(source), goals, shard, design)
    panel, values = standards.observe(cache, design.fold, goals, selected)
    panel["receipt"] = receipt(selected, goals, values, panel)
    study.dump(out / f"test-{shard}.json", panel)
    write(out / f"visible-{shard}.csv", values, design)


def collect(source, rows, goals, parts=None, *, prefix=None, design=ORIGINAL):
    """Verify every exported filter has all 64 scenes, in order, on one fixed bank."""
    prefix = prefix or design.name
    shards = range(len(design.cells))
    if parts is None:
        panel = archive.read(source / f"{prefix}-test.json")
        paths = [source / f"{prefix}-visible.csv"]
    else:
        panels = [archive.read(parts / f"test-{i}.json") for i in shards]
        stamps = [p.pop("receipt") for p in panels]
        require(all(p == panels[0] for p in panels), "different evaluation panels")
        panel = dict(panels[0], receipts=stamps)
        paths = [parts / f"visible-{i}.csv" for i in shards]
    records = (row for path in paths for row in votes.records(path, MOMENTS))
    expected = (
        (key, i)
        for s in shards
        for key in exports(rows, goals, s, design)
        for i in render.FOLDS[design.fold]
    )
    result = defaultdict(list)
    for (k, i), row in zip(expected, records, strict=True):
        require(row[:2] == [k, str(i)], "different fit or scene")
        result[k].append([int(x) for x in row[2:]])
    for effect in design.styles:
        require(not np.any(result[f"{effect}-0.0"]), "nonzero displayed identity")
    require(
        panel["receipts"]
        == [
            receipt(exports(rows, goals, j, design), goals, result, panel)
            for j in shards
        ],
        "stale display measurements",
    )
    return panel, result


def grouped(gram):
    """The older scorer takes contiguous groups. The image list interleaves them."""
    order = np.arange(len(gram)).reshape(-1, 4).T.ravel()
    return gram[order]


def score(w, e, values, goals, cal, test, panel):
    if w is None:
        return [0] * len(MEASURES)
    v = standards.visible(panel, e, values)
    calibrated, n, alpha, raw, _ = pixels.score(
        grouped(cal), grouped(test), w, goals[e], diagnostics=True
    )
    before = color.summary(pixels.passing(*pixels.readings(test, w, goals[e])))
    require(raw == before["working"], "different grouping")
    return [
        int(v["working"]),
        v["passing"],
        *v["by_group"],
        v["weak"],
        v["dose_low"],
        v["dose_high"],
        v["excess"],
        raw,
        before["passing"],
        calibrated,
        n,
        alpha,
        len(standards.wrong(test, goals, e, w)),
    ]


def totals(rows):
    return {
        "requests": len(rows),
        "unfilled": sum(int(r["teachers"]) < decoder.COUNT for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("visible", "passing", "continuous", "calibrated", "other")
        },
    }


def compare(rows, left, right):
    def key(group):
        return {
            (r["block"], r["effect"], r["seed"]): r
            for r in rows
            if (r["arm"], r["target"]) == group
        }

    a, b = key(left), key(right)
    require(len(a) > 0 and a.keys() == b.keys(), "unpaired decoder trials")
    diff = np.array([a[i]["visible"] - b[i]["visible"] for i in a])
    both = [
        i for i in a if int(a[i]["teachers"]) == int(b[i]["teachers"]) == decoder.COUNT
    ]
    return {
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
        "both_complete": len(both),
        "wins_minus_losses_if_both_complete": sum(
            a[i]["visible"] - b[i]["visible"] for i in both
        ),
    }


def report(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["arm"] + "/" + r["target"]].append(r)
    return {
        "trials": {k: totals(vals) for k, vals in groups.items()},
        "direct_agreement_vs_balanced": compare(
            rows, ("agreement", "direct"), ("balanced", "direct")
        ),
        "palette_agreement_vs_balanced": compare(
            rows, ("agreement", "palette"), ("balanced", "palette")
        ),
        "target_changes": {
            arm: compare(rows, (arm, "palette"), (arm, "direct"))
            for arm in decoder.CONTROLS
        },
    }


def summarize(rows, checks, qualified):
    result = {"controls": checks, "pilot": qualified}
    for learner in ("fast", "stock"):
        selected = [r for r in rows if r["learner"] == learner]
        styles = {}
        for e in palette.PRINTS:
            group = [r for r in selected if r["effect"] == e]
            clean = [r for r in group if r["arm"] == "clean"]
            require(
                len(clean) == (2 if learner == "fast" else 6),
                "missing clean comparisons",
            )
            styles[e] = {
                **report(group),
                "qualified": qualified
                and all(r["visible"] and not r["other"] for r in clean)
                and all(
                    v["working"] == (float(d) == 1.0) for d, v in checks[e].items()
                ),
            }
        result[learner] = {"styles": styles, "all": report(selected)}
    return result


def outcomes(rows, goals, cal, test, panel, values):
    records = []
    for i, (case, learner, seed, w) in enumerate(rows):
        head = case.head(learner, seed)
        metrics = score(w, case.effect, values.get(str(i)), goals, cal, test, panel)
        records.append(dict(zip(OUTCOMES, [*head, *metrics], strict=True)))
    return records


def write_scores(path, records):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTCOMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def same_photographs(panel, source):
    """Match actual image receipts and per-scene reference measurements across tests."""
    earlier = archive.read(source / "confirm-test.json")
    require(
        all(panel[k] == earlier[k] for k in ("source", "rows")),
        "different confirmation photographs or measurements",
    )


def scored(out, source, parts=None, design=ORIGINAL):
    rows = design.table(source)
    goals = standards.standards(source)
    panel, values = collect(source, rows, goals, parts, design=design)
    if design.name in ("charts", "positive", "distill"):
        same_photographs(panel, source)
    cal = standards.bank(archive.read(source / "color-cal.json"), "cal")
    test = standards.bank(panel, design.fold)
    if parts is not None:
        study.dump(out / f"{design.name}-test.json", panel)
        write(out / f"{design.name}-visible.csv", values, design)
    records = outcomes(rows, goals, cal, test, panel, values)
    if out is not None:
        write_scores(out / f"{design.name}.csv", records)
    checks = {
        e: {str(d): standards.visible(panel, e, values[f"{e}-{d}"]) for d in DOSES}
        for e in design.styles
    }
    return records, checks


def evaluate(out, source, parts=None):
    records, checks = scored(out, source, parts)
    result = summarize(records, checks, standards.locked(source)["qualified"])
    study.dump(out / "color.json", result)


def first_weights(source, design):
    """One first-seed filter for each complete condition in the visual audit."""
    weights = {}
    for i, (case, learner, seed, w) in enumerate(design.table(source)):
        if design.inspect(case, learner, seed) and w is not None:
            weights[str(i)] = w
    return weights


def verify(out, source, model, cache, design=ORIGINAL):
    from . import fuse

    weights = first_weights(source, design)
    index = design.scenes[0]
    result = fuse.verify(model, cache, weights, index)
    if design != ORIGINAL:
        result["parameters"] = archive.digest(
            (source / f"{design.name}-parameters.csv").read_bytes()
        )
        result["inputs"] = archive.digest(
            (source / f"{design.name}-test.json").read_bytes()
        )
    study.dump(out / f"{design.name}-fusion.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("measure", "evaluate", "fuse"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--parts", type=Path)
    parser.add_argument("--shard", type=int, choices=range(len(votes.CELLS)))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "evaluate":
        evaluate(args.out, args.source, args.parts)
    elif not args.cache:
        parser.error("provide --cache")
    elif args.stage == "fuse":
        if not args.model:
            parser.error("provide --model")
        verify(args.out, args.source, args.model, args.cache)
    elif args.shard is None:
        parser.error("provide --shard")
    else:
        measure(args.out, args.source, args.cache, args.shard)
