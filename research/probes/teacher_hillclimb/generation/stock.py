"""Fresh full-field trials. Fit on paid pairs, then replay from the saved filters."""

import argparse
import csv
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import field_control, field_study, pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import agreement, breadth, menu, retry
from . import simulate as s

N = 24
ARMS = ("clean", "balanced", "retry", "breadth")
CELLS = [(c, e) for c in s.CONDITIONS for e in pixels.EFFECTS]
SHARDS = 2 * len(CELLS)
HEAD = ["condition", "effect", "seed", "arm", "teachers", "selection_sha256"]
WEIGHTS = [*HEAD, *field_study.COEF]
OUTCOMES = ["learner", *HEAD, *field_study.METRICS, "raw_scenes", "raw_damage"]


def tasks(shard=None):
    for i, (c, e) in enumerate(CELLS):
        for j in range(N):
            if shard is None or i * 2 + j // (N // 2) == shard:
                yield c, e, 680000 + 1000 * i + j


ORDINARY = ("clean", "breadth", "scores", "ablation", "agreement")
COARSE = ("clean", "coarse_original", "coarse_ablation", "coarse_agreement")


def extra(task, mask, plan, rule, ranks):
    scores, full = ranks
    remove = replace(full, direction=0.0)
    pairs = agreement.prepare(task, plan, rule)
    choices = {
        name: (pairs.pick(rank), mask)
        for name, rank in zip(ORDINARY[2:], (scores, remove, full), strict=True)
    }
    if task.seed % 1000 < N // 2:
        pairs = agreement.prepare(task, plan, rule, coarse=True)
        choices.update(
            {
                name: (pairs.pick(rank), mask)
                for name, rank in zip(
                    COARSE[1:], (agreement.Rank(), remove, full), strict=True
                )
            }
        )
    return choices


def selections(task, rule, plan, prior):
    """Reconstruct the original 96-render masks and selected teacher IDs."""
    first = breadth.prefix(task.menu, 24)
    ids, take = menu.collect(first, "balanced", rule, task.seed)
    seen = np.zeros_like(first.valid)
    seen[np.arange(24)[:, None], take] = True
    return {
        "clean": (None, None),
        "balanced": (ids, seen),
        "retry": retry.collect(first, prior, rule, task.seed),
        "breadth": breadth.collect(task.menu, plan, rule, task.seed),
    }


def panel(shard=None, *, supplement=False):
    rule = study.locked()[1]
    plan, prior = breadth.locked(), retry.locked()
    ranks = agreement.ranks() if supplement else None
    for c, e, seed in tasks(shard):
        task = s.draw(e, c, seed, n=breadth.STREAM)
        choices = selections(task, rule, plan, prior)
        if supplement:
            choices = extra(task, choices["breadth"][1], plan, rule, ranks)
        for arm, (ids, seen) in choices.items():
            yield packet(task, c, arm, ids, seen)


def packet(task, c, arm, ids, seen, *, cost=breadth.RENDERS):
    scenes, coef = s.teachers(task, ids)
    h = hashlib.sha256()
    if seen is not None:
        require(
            len(seen) + seen.sum() == cost and seen.ravel()[ids].all(),
            "unpaid teacher",
        )
        h.update(seen.tobytes())
        h.update(ids.astype("<i4").tobytes())
    h.update(task.indices[scenes].astype("<i4").tobytes())
    h.update(task.menu.frame[scenes].astype("<i4").tobytes())
    head = [c, task.effect, task.seed, arm, len(scenes), h.hexdigest()]
    return task, head, scenes, coef


def training(task, scenes, coef):
    """Produce the 16 complete color response fields seen by the fitter."""
    x = np.stack(
        [pixels.drawing(0, task.menu.frame[i], task.indices[i])[1] for i in scenes]
    )
    return x, x @ coef


def fit_shard(out, shard, *, supplement=False):
    tag = "ranking" if supplement else "game"
    fit_trials(out, shard, tag, panel(shard, supplement=supplement))


def fit_trials(out, shard, tag, trials, *, fit=None, prepare=training):
    if fit is None:
        from ..field import fit

    config = field_control.locked()
    with (out / f"{tag}-{shard}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(WEIGHTS)
        for task, head, scenes, coef in trials:
            values = [""] * len(field_study.COEF)
            if len(scenes) == COUNT:
                w = fit(*prepare(task, scenes, coef), seed=task.seed, **config)
                require(np.isfinite(w).all(), "nonfinite export")
                values = w.ravel().tolist()
            writer.writerow([*head, *values])
            f.flush()


def read_exports(folder, shards, tag="game"):
    paths = (
        [folder / f"{tag}-{i}.csv" for i in range(SHARDS)]
        if shards
        else [folder / f"{tag}-weights.csv"]
    )
    table = []
    for p in paths:
        with p.open() as file:
            reader = csv.reader(file)
            require(next(reader) == WEIGHTS, "wrong export columns")
            table.extend(reader)
    return table


def metrics(task, w):
    if w is None:
        return 0, 0, 0.0, 0, 0, 0, 0, 0
    goal = pixels.filters(task.effect)[0]
    g, spill = pixels.readings(task.test, w, goal)
    raw = pixels.passing(g, spill)
    gray, x = pixels.drawing(2, 0, 0)
    off = pixels.render(gray, x, w, 0)
    on = pixels.render(gray, x, w, 1)
    half = pixels.render(gray, x, w, 0.5)
    require(
        off.tobytes() == np.repeat(gray, 3, axis=1).tobytes()
        and np.allclose(2 * (half - off), on - off, rtol=0, atol=1e-12),
        "bad OFF or half strength",
    )
    return (
        *field_study.verdict(task, w, task.effect),
        int(raw.sum()),
        int((spill > pixels.SPILL_LIMIT).sum()),
    )


def report(rows, plans=ARMS, n=N, *, expected=None):
    winner = plans[-1]
    keys = [t for t in (tasks() if expected is None else expected) if t[2] % 1000 < n]
    require(
        len(set(keys)) == len(CELLS) * n
        and [t[:2] for t in keys] == [c for c in CELLS for _ in range(n)],
        "invalid release trial keys",
    )
    rows = [r for r in rows if r["arm"] in plans and r["seed"] % 1000 < n]
    for arm in plans:
        require(
            [(r["condition"], r["effect"], r["seed"]) for r in rows if r["arm"] == arm]
            == keys,
            "missing, duplicate or unordered release trial",
        )
    for r in rows:
        require(
            0 <= r["teachers"] <= COUNT
            and all(r[k] in (0, 1) for k in ("working", "nominal", "wrong")),
            "invalid trial",
        )
        require(
            r["teachers"] == COUNT
            or not any(
                r[k] for k in ("working", "nominal", "scenes", "raw_scenes", "wrong")
            ),
            "incomplete fit passed",
        )
    cells = {}
    for c, e in CELLS:
        arms = {}
        for arm in plans:
            group = [
                r
                for r in rows
                if r["condition"] == c and r["effect"] == e and r["arm"] == arm
            ]
            arms[arm] = {
                "incomplete": sum(r["teachers"] < COUNT for r in group),
                **{
                    k: sum(r[k] for r in group)
                    for k in (
                        "nominal",
                        "working",
                        "wrong",
                        "scenes",
                        "damage",
                        "raw_scenes",
                        "raw_damage",
                    )
                },
            }
        cells[c + "/" + e] = arms

    def values(arm, field):
        return np.array([r[field] for r in rows if r["arm"] == arm]).reshape(
            len(CELLS), n
        )

    def compare(other):
        both = (values(winner, "teachers") == COUNT) & (
            values(other, "teachers") == COUNT
        )
        diff = values(winner, "nominal") - values(other, "nominal")
        split = {}
        for name, mask in (("both_filled", both), ("other", ~both)):
            split[name] = {
                "requests": int(mask.sum()),
                "wins": int((diff[mask] > 0).sum()),
                "losses": int((diff[mask] < 0).sum()),
            }
        return {
            "raw": paired(diff),
            "raw_by_completion": split,
            "calibrated": paired(values(winner, "working") - values(other, "working")),
        }

    clean = values("clean", "nominal").sum(axis=1).min() >= n - 1
    wrong = sum(r["wrong"] for r in rows)
    comparisons = {a: compare(a) for a in plans[1:-1]}
    diff = values(winner, "nominal") - values(plans[1], "nominal")
    gate = (
        clean
        and wrong == 0
        and diff.mean() >= 0.05
        and diff.mean(1).min() >= -0.05
        and comparisons[plans[1]]["raw"]["interval_pp"][0] > 0
    )
    return {
        "cells": cells,
        f"{winner}_against": comparisons,
        "qualified": bool(clean and wrong == 0),
        "gate": bool(gate),
    }


def contrast(group):
    """One paired change on the same 240 requests, including failures to fill."""
    plans = ("clean", "balanced", "agreement")
    result = report(group, plans)
    return result["agreement_against"]["balanced"]


def fidelity(results):
    """How often did the cheap solver get a request's outcome right?"""
    report = {}
    for arm in ARMS + ORDINARY[2:] + COARSE[1:]:

        def rows(key, arm=arm):
            return [r for r in results[key] if r["arm"] == arm]

        fast, stock = rows("fast"), rows("stock")
        require(
            fast
            and [[r[k] for k in HEAD] for r in fast]
            == [[r[k] for k in HEAD] for r in stock],
            "unpaired predictions",
        )
        matrix = np.zeros((2, 2), dtype=int)
        for a, b in zip(fast, stock, strict=True):
            matrix[a["nominal"], b["nominal"]] += 1
        report[arm] = {
            "both_fail": int(matrix[0, 0]),
            "stock_only": int(matrix[0, 1]),
            "fast_only": int(matrix[1, 0]),
            "both_pass": int(matrix[1, 1]),
        }
    return report


def columns(raw_wrong):
    return [*OUTCOMES, "wrong_1x"] if raw_wrong else OUTCOMES


def wrong_at_one(task, w):
    if w is None:
        return 0
    other = field_control.wrong_effect(task.effect)
    return int(s.works(pixels.passing(*pixels.readings(task.test, w, other))))


def fitted(saved, trials):
    """Verify the paid selection, refit the fast model and pair it with the game."""
    for (task, head, scenes, coef), stored in zip(trials, saved, strict=True):
        require(
            len(stored) == len(WEIGHTS) and stored[: len(HEAD)] == list(map(str, head)),
            "mismatched selection or trial",
        )
        coeff = stored[len(HEAD) :]
        if len(scenes) < COUNT:
            require(not any(coeff), "fit on incomplete request")
            weights = {"stock": None, "fast": None}
        else:
            w = np.asarray(coeff, dtype=float).reshape(13, 3)
            require(np.isfinite(w).all(), "nonfinite weights")
            weights = {"stock": w, "fast": pixels.fit(task.gram[scenes], coef)}
        yield task, head, weights


def replay(out, source, tag, trials, *, shards=False, raw_wrong=False):
    saved = read_exports(source, shards, tag)
    results = {"stock": [], "fast": []}
    for task, head, weights in fitted(saved, trials):
        for learner, w in weights.items():
            row = dict(zip(OUTCOMES, [learner, *head, *metrics(task, w)], strict=True))
            if raw_wrong:
                row["wrong_1x"] = wrong_at_one(task, w)
            results[learner].append(row)
    with (out / f"{tag}-weights.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(WEIGHTS)
        writer.writerows(saved)
    with (out / f"{tag}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=columns(raw_wrong), lineterminator="\n"
        )
        writer.writeheader()
        for group in results.values():
            writer.writerows(group)
    return results


def add_controls(results, path, arms, *, raw_wrong=False):
    with path.open() as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames == columns(raw_wrong), "wrong controls")
        for row in reader:
            if row["arm"] in arms:
                for name in (
                    "seed",
                    "teachers",
                    "nominal",
                    "working",
                    "wrong",
                    "scenes",
                    "damage",
                    "raw_scenes",
                    "raw_damage",
                ):
                    row[name] = int(row[name])
                if raw_wrong:
                    row["wrong_1x"] = int(row["wrong_1x"])
                results[row["learner"]].append(row)


def evaluate(out, source, *, shards=False, supplement=False):
    tag = "ranking" if supplement else "game"
    results = replay(out, source, tag, panel(supplement=supplement), shards=shards)
    if supplement:
        add_controls(results, out / "game.csv", ARMS)
        summary = {
            k: {
                "ordinary": report(group, ORDINARY),
                "coarse": report(group, COARSE, N // 2),
                "combined_vs_balanced": contrast(group),
            }
            for k, group in results.items()
        }
        study.dump(out / "fidelity.json", fidelity(results))
    else:
        summary = {key: report(group) for key, group in results.items()}
    study.dump(out / f"{tag}.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    parser.add_argument("--source", type=Path, default=s.DATA)
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--supplement", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "fit":
        if args.shard is None:
            parser.error("Specify --shard")
        fit_shard(args.out, args.shard, supplement=args.supplement)
    else:
        evaluate(args.out, args.source, shards=args.combine)
        if args.supplement:
            evaluate(args.out, args.source, shards=args.combine, supplement=True)
