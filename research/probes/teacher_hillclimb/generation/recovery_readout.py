"""Evaluate the 480 fresh requests, keeping the two panels and all gates separate."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import geometry, simulate, stock
from . import recovery as r
from .stream_readout import loss_bound

FILE = "recovery-photos.json"
FOLD = "subjects"
METRICS = ("drawings", "photos", "joint", "wrong")


def extract(cache):
    # The captions, seeds and files were set by the disjoint print study.
    keys = geometry.render.requests(FOLD, ("off",))
    manifest = geometry.render.verify_cache(cache, keys)
    rows = []
    for i in geometry.render.FOLDS[FOLD]:
        x = geometry.features(geometry.render.load(cache, i))
        rows.append({"scene": i, "gram": (x.T @ x).tolist()})
    return {"source": manifest, "rows": rows}


def contrast(a, b, name):
    delta = a - b
    columns = {}
    for j, k in enumerate(METRICS):
        x = delta[..., j]
        by_cell = x.mean(axis=1)
        worst = float((by_cell.max() if k == "wrong" else by_cell.min()) * 100)
        entry = paired(x)
        columns[k] = {**entry, "worst_cell_pp": round(worst, 4)}
        if k != "wrong":
            columns[k]["loss_upper_pp"] = loss_bound(entry["losses"], x.size)
    banks = [columns[k] for k in METRICS[:3]]
    stable = all(z["worst_cell_pp"] >= -5 for z in banks)
    joint = columns["joint"]
    gain = (
        stable
        and joint["difference_pp"] >= 5
        and joint["interval_pp"][0] > 0
        and columns["wrong"]["difference_pp"] <= 0
    )
    effects = {e for c, e in r.CELLS[name]}
    by_effect = {}
    for e in sorted(effects):
        rows = [k == e for c, k in r.CELLS[name]]
        by_effect[e] = paired(delta[rows, :, 2])
    return {
        "metrics": columns,
        "gain": gain,
        "preserved": stable and all(z["interval_pp"][0] > -2 for z in banks),
        "effects": by_effect,
    }


def prices(meta):
    cost = np.array([int(row["renders"]) for row in meta])
    reviews = np.array([len(row["votes"]) for row in meta])
    targeted = np.array([int(row["targeted_pairs"]) for row in meta])
    return {
        "short": sum(int(row["teachers"]) < COUNT for row in meta),
        "renders": int(cost.sum()),
        "mean": float(cost.mean()),
        "targeted_pairs": int(targeted.sum()),
        "mean_targeted": float(targeted.mean()),
        "location_checks": int(reviews.sum()),
        "mean_location_checks": float(reviews.mean()),
        "max_location_checks": int(reviews.max()),
    }


def passed_clean(a):
    return bool(a[:, :, 2].sum(1).min() >= a.shape[1] - 1 and not a[:, :, 3].any())


def tally(arms, cells, n, data, ledger):
    counts = {}
    for arm in arms:
        a = data[arm]
        require(
            a.shape == (len(cells), n, len(METRICS))
            and np.isin(a, [0, 1]).all()
            and np.array_equal(a[:, :, 2], a[:, :, 0] * a[:, :, 1])
            and len(ledger[arm]) == n * len(cells),
            "invalid recovery answers",
        )
        counts[arm] = {
            **dict(zip(METRICS, map(int, a.sum((0, 1))), strict=True)),
            "wrong_upper_pp": loss_bound(int(a[:, :, 3].sum()), n * len(cells)),
            **prices(ledger[arm]),
            "by_cell": {
                "/".join(key): list(map(int, row.sum(0)))
                for key, row in zip(cells, a, strict=True)
            },
        }
    return counts


def graded_tally(arms, cells, n, data, ledger):
    counts = tally(arms, cells, n, data, ledger)
    for a, table in counts.items():
        # Strip the two mutually exclusive review categories from the earlier test.
        for key in (
            "location_checks",
            "mean_location_checks",
            "max_location_checks",
            "targeted_pairs",
            "mean_targeted",
        ):
            table.pop(key)
        checks = [int(row["targeted_pairs"]) + len(row["votes"]) for row in ledger[a]]
        table.update(
            grades=sum(checks),
            max_grades=max(checks),
            mean_grades=sum(checks) / len(checks),
        )
    return counts


def summarize(name, data, ledger):
    arms, cells, n = r.ARMS[name], r.CELLS[name], r.N[name]
    counts = tally(arms, cells, n, data, ledger)
    tests = {
        arm: contrast(data["paid"], data[arm], name)
        for arm in arms
        if arm not in ("paid", "clean", "fixed_clean")
    }
    fixed = passed_clean(data["fixed_clean"])
    ready = passed_clean(data["clean"])
    paid, full = counts["paid"], counts["full"]
    if name == r.REGULAR:
        ready = ready and not any(
            counts[k]["wrong"] for k in arms if not k.startswith("fixed_")
        )
        saved = paid["mean"] <= 60 and all(
            tests[k]["preserved"] for k in ("full", "full_all")
        )
    else:
        saved = (
            5 * paid["location_checks"] <= full["location_checks"]
            and paid["max_location_checks"] <= 5
            and paid["wrong"] * 100 <= len(cells) * n
            and tests["full"]["preserved"]
        )
    return {
        "counts": counts,
        "paid_vs": tests,
        "old_clean": fixed,
        "new_clean": passed_clean(data["clean"]),
        "gained": ready and tests["fixed_paid"]["gain"],
        "saving": ready and saved,
        "direction": ready and tests["stopped_all"]["gain"]
        if name == r.REGULAR
        else None,
    }


def miss(actual, predicted):
    z = paired(actual - predicted)
    lo, hi = z["interval_pp"]
    return {
        "forecast_pp": float(100 * predicted.mean()),
        "bias_game_minus_forecast_pp": z["difference_pp"],
        "interval_pp": z["interval_pp"],
        "within_five_points": lo > -5 and hi < 5,
    }


def forecast(name, answers, ledger, models=(("direct", 1), ("pilot", 2))):
    truth = {k: v[:, :, 2] for k, v in answers.items()}
    result = {}
    for tag, divisor in models:
        prediction = {
            k: np.array([int(r[tag]) for r in ledger[k]]).reshape(y.shape) / divisor
            for k, y in truth.items()
        }
        require(
            all(np.isin(p, [0, 0.5, 1]).all() for p in prediction.values()),
            "invalid forecast",
        )
        errors = {}
        for other in r.ARMS[name]:
            if other in ("paid", "clean", "fixed_clean"):
                continue
            change = prediction["paid"] - prediction[other]
            errors[other] = miss(truth["paid"] - truth[other], change)
        result[tag] = {
            "probability_mse": float(
                np.mean(
                    [(truth[k] - prediction[k]) ** 2 for k in ("paid", "fixed_paid")]
                )
            ),
            "by_arm": {k: float(v.sum()) for k, v in prediction.items()},
            "paid_vs": errors,
        }
    return result


def training_value(name, trained, estimates):
    """Use the same held-out banks for the two ways to apply each purchased map."""
    result = {}
    for arm, y in trained.items():
        fixed = arm.startswith("fixed_")
        key = "fixed_clean" if fixed else "clean"
        clean = passed_clean(trained[key]) and passed_clean(estimates[key])
        if name == r.REGULAR:
            clean = clean and not any(
                x[..., 3].any()
                for scores in (trained, estimates)
                for a, x in scores.items()
                if a.startswith("fixed_") == fixed
            )
        z = estimates[arm]
        game = contrast(y, z, name)
        direct = contrast(z, y, name)
        wrong = direct["metrics"]["wrong"]["difference_pp"]
        rate_ok = name != r.LOCATION or int(z[..., 3].sum()) * 100 <= z[..., 3].size
        result[arm] = {
            "game_minus_estimate": game,
            "estimate_minus_game": direct,
            "controls": clean,
            "direct_wrong_rate_ok": rate_ok,
            "benefit": clean and game["gain"],
            "can_skip": clean and direct["preserved"] and wrong <= 0 and rate_ok,
        }
    return result


def nominal(boards, row, w):
    return r.score(boards, row["effect"], w)


def replay(out, source, parts, tag, arms, trials, *, score=nominal):
    """Require the exact scheduled order and reconstruct the same two-bank test."""
    panel = archive.read(source / FILE)
    photos = geometry.bank(
        panel, FOLD, archive.read(source / "subjects-test.json")["source"]
    )
    saved = stock.read_exports(parts or source, parts is not None, tag)
    ledger = {k: {a: [] for a in choices} for k, choices in arms.items()}
    full = {k: {a: [] for a in choices} for k, choices in arms.items()}
    estimates = {k: {a: [] for a in choices} for k, choices in arms.items()}
    with (
        (out / f"{tag}.csv").open("w", newline="") as f,
        (out / f"{tag}-estimates.csv").open("w", newline="") as d,
    ):
        writer = csv.writer(f, lineterminator="\n")
        direct = csv.writer(d, lineterminator="\n")
        writer.writerow([*stock.HEAD, *METRICS])
        direct.writerow([*stock.HEAD, *METRICS])
        for (job, row, g), stored in zip(trials, saved, strict=True):
            ((task, head, weights),) = stock.fitted([stored], [job])
            arm, e = head[3], head[1]
            key = row["panel"]
            require(
                task.seed == head[2] and arm in arms[key] and e == row["effect"],
                "incorrect export",
            )
            result = score((g, photos), row, weights["stock"])
            supplied = None if job[3] is None else job[3][0]
            before = score((g, photos), row, supplied)
            writer.writerow([*head, *result])
            direct.writerow([*head, *before])
            ledger[key][arm].append(row)
            full[key][arm].append(result)
            estimates[key][arm].append(before)
    with (out / f"{tag}-weights.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(stock.WEIGHTS)
        writer.writerows(saved)
    return full, ledger, estimates


def evaluate(out, source, parts=None):
    from . import recovery_game as game

    full, ledger, estimates = replay(
        out, source, parts, r.TAG, r.ARMS, game.checked(source)
    )
    result = {}
    for k in r.PANELS:
        shape = len(r.CELLS[k]), r.N[k], len(METRICS)
        data, direct = (
            {a: np.asarray(z).reshape(shape) for a, z in rows.items()}
            for rows in (full[k], estimates[k])
        )
        result[k] = {
            **summarize(k, data, ledger[k]),
            "forecasts": forecast(k, data, ledger[k]),
            "estimates": summarize(k, direct, ledger[k]),
            "training": training_value(k, data, direct),
        }
    study.dump(out / "recovery.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cache is not None:
        study.dump(args.out / FILE, extract(args.cache))
    else:
        evaluate(args.out, args.source, args.parts)
