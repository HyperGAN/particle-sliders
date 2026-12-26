"""Freeze a forecast of raw game success before the new game trials are run."""

import argparse
import csv
from dataclasses import dataclass
from itertools import chain, product
from pathlib import Path

import numpy as np

from .. import archive, field_study, pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import consensus_game as g
from . import middle_game, stock, votes
from . import simulate as s

GRID = tuple(product(("clean", "scatter", "joint"), (0.5, 0.75, 1, 1.25, 1.5)))
NAMES = ("raw", "frequency", "residual")
HEAD = [*stock.HEAD, *NAMES]
FILE = "predictions.csv"
# Recorded at c8f1140d before training the new game fits.
FROZEN = "7055f62843a74504c18a78c629e807b6f3f613e5097fa29822e976f809995c9e"


@dataclass(frozen=True)
class Fit:
    weight: np.ndarray
    transform: np.ndarray
    response: np.ndarray
    scatter: float


def describe(gram, cross, energy):
    """X'X, X'Y and the total squared length of the 16 RGB teaching fields."""
    require(
        gram.shape == (COUNT, 13, 13) and cross.shape == (COUNT, 13, 3),
        "missing observations",
    )
    eye = np.eye(13)
    r = np.linalg.cholesky(gram.mean(0) + 1e-8 * eye).T
    w = np.linalg.solve(gram.sum(0) + 0.001 * eye, cross.sum(0))
    spread = energy + (w * (gram @ w - 2 * cross)).sum()
    require(
        np.isfinite(w).all()
        and np.isfinite(spread)
        and spread >= -1e-8 * max(1, energy),
        "invalid residual",
    )
    return Fit(w, r, r @ w, np.sqrt(max(0.0, spread) / COUNT))


def observe(gram, coef):
    cross = gram @ coef
    return describe(gram, cross, float((cross * coef).sum()))


def history():
    """Keep four possible errors together for each of 24 earlier seeds per effect."""
    table = field_study.load(study.DATA)
    bank = {e: [] for e in pixels.EFFECTS}
    for e, seed in field_study.tasks():
        task = pixels.prepare(e, seed)
        rows = []
        for arm, (ids, _, _) in field_study.selections(task).items():
            row = table[e, seed, arm]
            scenes, coef = field_study.training(task, e, ids)
            require(len(scenes) == int(row["teachers"]) == COUNT, "incomplete history")
            fitted = observe(task.gram[scenes], coef)
            w = np.array([float(row[k]) for k in field_study.COEF]).reshape(13, 3)
            error = fitted.transform @ (w - fitted.weight)
            rows.append((fitted.scatter, fitted.response, error))
        bank[e].append(rows)
    return {
        e: tuple(
            np.asarray([[a[j] for a in group] for group in rows]) for j in range(3)
        )
        for e, rows in bank.items()
    }


def errors(fit, history, mode):
    spread, response, offsets = history
    require(spread.shape == (24, 4), "different historical panel")
    distance = (spread - fit.scatter) ** 2
    if mode == "joint":
        distance += ((response - fit.response) ** 2).sum(axis=(2, 3))
    elif mode == "clean":
        distance = np.zeros_like(distance)
    else:
        require(mode == "scatter", "unknown matching rule")
    return np.linalg.solve(fit.transform, offsets[np.arange(24), distance.argmin(1)])


def probabilities(task, scenes, coef, bank, models):
    if len(scenes) < COUNT:
        return 0, np.zeros(len(models))
    fit = observe(task.gram[scenes], coef)
    residuals = {m: errors(fit, bank[task.effect], m) for m, _ in models}
    w = np.stack([fit.weight + k * residuals[m] for m, k in models])
    goal = pixels.filters(task.effect)[0]
    accepted = pixels.passing(*pixels.readings(task.test, w[:, :, None], goal))
    counts = accepted.reshape(len(models), 24, 4, 16).sum(-1)
    passed = (counts.sum(-1) >= 52) & (counts.min(-1) >= 8)
    raw = int(s.works(pixels.passing(*pixels.readings(task.test, fit.weight, goal))))
    return raw, passed.mean(1)


def develop(source):
    bank = history()
    actual = (
        r for r in votes.records(source / "game.csv", stock.OUTCOMES) if r[0] == "stock"
    )
    calibration = {e: [[1, 2], [1, 2]] for e in pixels.EFFECTS}
    losses = []
    for (task, head, scenes, coef), row in zip(stock.panel(), actual, strict=True):
        require(row[1:7] == list(map(str, head)), "different development fits")
        if head[3] == "clean":
            continue
        ok = int(row[stock.OUTCOMES.index("nominal")])
        raw, predicted = probabilities(task, scenes, coef, bank, GRID)
        losses.append((predicted - ok) ** 2)
        if len(scenes) == COUNT:
            entry = calibration[task.effect][raw]
            entry[0] += ok
            entry[1] += 1
        else:
            require(not ok, "short fit passed")
    require(len(losses) == 720, "missing development draws")
    means = np.mean(losses, axis=0)
    return {
        "attempts": len(losses),
        "frequency": calibration,
        "trace": [
            {"mode": m, "scale": k, "brier": round(float(b), 10)}
            for (m, k), b in zip(GRID, means, strict=True)
        ],
        "winner": int(means.argmin()),
    }


def predict(source, out):
    bank = history()
    lock = archive.read(source / "uncertainty.json")
    item = lock["trace"][lock["winner"]]
    model = (item["mode"], item["scale"])
    require(model == GRID[lock["winner"]], "different forecast")
    count = 0
    with (out / FILE).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEAD)
        for task, head, scenes, coef in chain(g.panel(), middle_game.panel()):
            raw, prob = probabilities(task, scenes, coef, bank, [model])
            num, den = lock["frequency"][task.effect][raw]
            writer.writerow(
                [*head, raw, num / den if len(scenes) == COUNT else 0, prob[0]]
            )
            count += 1
    require(count == 1680, "missing forecast")


def reliability(y, p):
    """Report mean versus observed accuracy in four probability ranges per plan."""
    bins = np.digitize(p, [0.25, 0.5, 0.75])
    return [
        {
            "lower": j / 4,
            "attempts": int(np.sum(bins == j)),
            "forecast": float(p[bins == j].mean()),
            "observed": float(y[bins == j].mean()),
        }
        for j in np.unique(bins)
    ]


def check(y, p, *, plans=("middle", "agreement"), models=NAMES):
    """Axes are plan (candidate, baseline), cell and paired draw."""
    raw, control, candidate = models
    require(
        y.ndim == 3
        and y.shape[0] == 2
        and np.isin(y, (0, 1)).all()
        and set(p) == set(models)
        and all(v.shape == y.shape and ((v >= 0) & (v <= 1)).all() for v in p.values()),
        "bad forecasts",
    )
    actual = y[0] - y[1]
    losses = {k: ((v - y) ** 2).mean(0) for k, v in p.items()}

    def summary(d):
        report = paired(d)
        return {
            "mean_points": report["difference_pp"],
            "interval_points": report["interval_pp"],
        }

    estimates = {}
    for key, value in p.items():
        effect = value[0] - value[1]
        error = summary(actual - effect)
        lo, hi = error["interval_points"]
        estimates[key] = {
            "rates": value.mean((1, 2)).tolist(),
            "by_probability": [
                reliability(a, b) for a, b in zip(y, value, strict=True)
            ],
            "brier": float(losses[key].mean()),
            "estimated_effect_pp": round(float(100 * effect.mean()), 3),
            "game_minus_estimate": error,
            "within_five_points": lo > -5 and hi < 5,
        }
    relative = {k: summary(losses[k] - losses[candidate]) for k in (raw, control)}
    return {
        "plans": list(plans),
        "requests": int(actual.size),
        "game_rates": y.mean((1, 2)).tolist(),
        "game": paired(actual),
        "models": estimates,
        "brier_reduction_times_100": relative,
        "beats_" + raw: relative[raw]["interval_points"][0] > 0,
        "beats_" + control: relative[control]["interval_points"][0] > 0,
    }


def outcomes_by_request(source):
    require(archive.digest((source / FILE).read_bytes()) == FROZEN, "forecasts changed")

    def outcomes(learner):
        for tag in (g.TRIALS, middle_game.TRIALS):
            for row in votes.records(source / f"{tag}.csv", stock.columns(True)):
                if row[0] == learner:
                    yield row[1:7], int(row[stock.OUTCOMES.index("nominal")])

    records = {}
    for row, (header, y), (other, before) in zip(
        votes.records(source / FILE, HEAD),
        outcomes("stock"),
        outcomes("fast"),
        strict=True,
    ):
        key = tuple(row[:4])
        require(
            row[:6] == header == other and key not in records and int(row[6]) == before,
            "forecast or trial changed",
        )
        records[key] = [y, *map(float, row[6:])]
    require(len(records) == 1680, "incomplete prediction table")
    return records


def evaluate(source):
    records = outcomes_by_request(source)
    report = {}
    for label, prefix, n in (("targeted", "", g.N), ("coarse", "coarse_", g.N // 2)):
        matrix = np.array(
            [
                records[c, e, str(seed), prefix + arm]
                for arm in ("middle", "agreement")
                for c, e, seed in g.tasks()
                if seed % 1000 < n
            ]
        ).reshape(2, len(stock.CELLS), n, 4)
        report[label] = check(
            matrix[..., 0].astype(int),
            {name: matrix[..., i + 1] for i, name in enumerate(NAMES)},
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "predict", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=s.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "dev":
        study.dump(args.out / "uncertainty.json", develop(args.source))
    elif args.stage == "predict":
        predict(args.source, args.out)
    else:
        study.dump(args.out / "uncertainty-test.json", evaluate(args.source))
