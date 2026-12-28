"""Forecast on a fixed teaching bank with 40 complete-game calibration fits."""

import argparse
import csv
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import SAMPLES
from . import geometry, release, simulate, stock, texture_game, textures, votes
from . import stream_game as game

K = 4
SIZE = K * len(simulate.CONDITIONS)
ARMS = ("ten_all", "stopped_all", "random", "stopped")
CALIBRATION = "pilot-0.csv"
FILE = "pilot-forecast.csv"
COLUMNS = [*stock.HEAD, "passes", "by_pilot"]
FROZEN = {
    CALIBRATION: "0bb70f9f7519917a9f5f9e4bda55d8eb42b96bb47df000d0ff08ee95ddeaf842",
    FILE: "4fc9f80ba3ace0c2c7c1eef188f87197cacd61556c5723ab7c9375a10c24b40a",
}


def selected(arm, seed):
    return arm == "upper" and int(seed) % 1000 < K


def examples(source):
    for t, head, scenes, coef in texture_game.panel(source=source):
        if selected(head[3], t.seed):
            require(len(scenes) == COUNT, "unfilled pilot")
            yield t, head, scenes, coef


def fit(out, source):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "wrong release")
    stock.fit_trials(
        out,
        0,
        "pilot",
        examples(source),
        fit=partial(field.fit, release=release.VERSION),
        prepare=partial(texture_game.teaching, textures.locked(source)),
    )


def offsets(source):
    """The only required game coefficients are the four pilot rows per cell."""
    rows = votes.records(source / CALIBRATION, stock.WEIGHTS)
    history = {e: [] for e in pixels.EFFECTS}
    for t, _, w in stock.fitted(rows, examples(source)):
        history[t.effect].append(w["stock"] - w["fast"])
    require(all(len(v) == SIZE for v in history.values()), "wrong pilot size")
    return {e: np.array(v) for e, v in history.items()}


def joint(t, ids, coef, photos, errors):
    if len(ids) < COUNT:
        return np.zeros(SIZE, dtype=int)
    weights = pixels.fit(t.gram[ids], coef) + errors
    goal = pixels.filters(t.effect)[0]
    passed = np.ones(SIZE, dtype=bool)
    for bank in (t.test, photos):
        require(((goal * (bank @ goal)).sum((1, 2)) > 1e-12).all(), "zero reference")
        hits = pixels.passing(*pixels.readings(bank, weights[:, None], goal))
        counts = hits.reshape(SIZE, 4, 16).sum(-1)
        passed &= (counts.min(1) >= 8) & (counts.sum(1) >= 52)
    return passed.astype(int)


def predict(out, source):
    first = geometry.bank(
        archive.read(source / geometry.FILE)["test"],
        "test",
        archive.read(source / "color-test.json")["source"],
    )
    bank = offsets(source)
    with (out / FILE).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for t, head, ids, coef in game.panel(source=source):
            if head[3] in ARMS:
                draws = joint(t, ids, coef, first, bank[t.effect])
                writer.writerow([*head, int(draws.sum()), "".join(map(str, draws))])


def bootstrap(error):
    """Request resampling within each cell. Every cell of an edit shares one pilot draw."""
    rng = np.random.default_rng(990000)
    require(
        error.shape == (len(stock.CELLS), game.N, SIZE) and np.isfinite(error).all(),
        "different pilot simulation",
    )

    def counts(size):
        return rng.multinomial(size, np.full(size, 1 / size), size=SAMPLES)

    pilots = {
        e: np.concatenate([counts(K) for _ in simulate.CONDITIONS], 1)
        for e in pixels.EFFECTS
    }
    samples = np.zeros(SAMPLES)
    for (_, e), group in zip(stock.CELLS, error, strict=True):
        requests = counts(game.N)
        samples += ((requests @ group) * pilots[e]).sum(1)
    return np.quantile(samples, (0.025, 0.975)) * 100 / error.size


def fixed_pilot(error):
    """Same within-group draws as summarize.paired. Gate before rounding."""
    rng = np.random.default_rng(20261226)
    totals = error.sum(-1)
    draws = np.zeros(SAMPLES, dtype=np.result_type(totals.dtype, int))
    for group in totals:
        take = rng.integers(len(group), size=(SAMPLES, len(group)))
        draws += group[take].sum(1)
    interval = np.quantile(draws, (0.025, 0.975)) * 100 / error.size
    return {
        "difference_pp": float(error.mean() * 100),
        "interval_pp": interval.tolist(),
    }


def compare(actual, guesses):
    # Axes are method, task group, independent request, then pilot.
    require(
        actual.shape == (2, len(stock.CELLS), game.N)
        and guesses.shape == (*actual.shape, SIZE)
        and np.isin(actual, [0, 1]).all()
        and np.isin(guesses, [0, 1]).all(),
        "unpaired forecast",
    )
    changes = actual[1].astype(int) - actual[0]
    prediction = guesses[1].astype(int) - guesses[0]
    err = changes[..., None] - prediction
    conditional = fixed_pilot(err)
    lo, hi = conditional["interval_pp"]
    a, b = bootstrap(err)
    votes_for = (guesses.sum(-1) > SIZE // 2).astype(int)
    majority = votes_for[1] - votes_for[0]
    by_effect = {}
    for effect in pixels.EFFECTS:
        keep = [e == effect for _, e in stock.CELLS]
        by_effect[effect] = {
            "game_pp": float(100 * changes[keep].mean()),
            "estimate_pp": float(100 * prediction[keep].mean()),
        }
    return {
        "game": actual.sum((1, 2)).tolist(),
        "expected": guesses.mean(-1).sum((1, 2)).tolist(),
        "actual_pp": float(100 * changes.mean()),
        "forecast_pp": float(100 * prediction.mean()),
        "conditional": conditional,
        "interval_pp": [float(a), float(b)],
        "passes": bool(-5 < min(a, lo) and max(b, hi) < 5),
        "changed": int(np.count_nonzero(changes)),
        "right_on_changes": int(
            np.count_nonzero((changes != 0) & (majority == changes))
        ),
        "predicted_changes_on_ties": int(
            np.count_nonzero((changes == 0) & (majority != 0))
        ),
        "by_effect": by_effect,
    }


def verify_pilot(source):
    # A count of successes cannot check which pilot generated each bit.
    # Keep pilot identity aligned across requests and competing policies.
    for name, digest in FROZEN.items():
        require(
            archive.digest((source / name).read_bytes()) == digest,
            f"changed pilot data in {name}",
        )
    expected = [
        r
        for r in stock.read_exports(source, False, texture_game.TAG)
        if selected(r[3], r[2])
    ]
    require(
        len(expected) == len(stock.CELLS) * K
        and expected == list(votes.records(source / CALIBRATION, stock.WEIGHTS)),
        "different pilot weights",
    )


def evaluate(source):
    verify_pilot(source)
    ordered = [
        r[: len(stock.HEAD)]
        for r in votes.records(source / game.PLAN, game.COLUMNS)
        if r[3] in ARMS
    ]
    guesses = {}
    for head, row in zip(ordered, votes.records(source / FILE, COLUMNS), strict=True):
        bits = row[-1]
        require(
            head == row[:-2]
            and len(bits) == SIZE
            and set(bits) <= {"0", "1"}
            and int(row[-2]) == bits.count("1"),
            "missing prediction",
        )
        key = (*head[:2], int(head[2]), head[3])
        require(key not in guesses, "duplicate trial")
        guesses[key] = list(map(int, bits))
    photos = geometry.banks(source)["heldout"]
    data = geometry.replay(
        source, game.TAG, game.panel(source=source), {"heldout": photos}
    )

    def paired_data(arm):
        by_subject = [(*task, arm) for task in game.tasks()]
        shape = (len(stock.CELLS), game.N)

        def success(k):
            result = data[*k, "stock"]
            return min(result["drawings"][1], result["heldout"][1])

        return (
            np.array([success(k) for k in by_subject]).reshape(shape),
            np.array([guesses[k] for k in by_subject]).reshape(*shape, SIZE),
        )

    require(
        len(guesses) == len(ARMS) * len(stock.CELLS) * game.N, "unexpected prediction"
    )
    other, pilot = paired_data("stopped")
    results = {}
    for base in ARMS[:-1]:
        actual, expected = paired_data(base)
        results[base] = compare(np.stack([actual, other]), np.stack([expected, pilot]))
    return {
        "calibration_fits": K * len(stock.CELLS),
        "requests": len(stock.CELLS) * game.N,
        "attempts": len(guesses),
        "complete_fits": sum(int(h[4]) == COUNT for h in ordered),
        "forecast_sha256": archive.digest((source / FILE).read_bytes()),
        "comparisons": results,
        "passes": all(r["passes"] for r in results.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "predict", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "evaluate":
        study.dump(args.out / "pilot.json", evaluate(args.source))
    else:
        (fit if args.stage == "fit" else predict)(args.out, args.source)
