"""Check the teaching gain, price cut and forecast on each panel independently."""

import argparse
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from ..summarize import SAMPLES
from . import minimum_game as game
from . import pilot, simulate
from . import recovery as r
from . import recovery_readout as rr


def summarize(key, data, ledger):
    counts = rr.graded_tally(game.ARMS, r.CELLS[key], r.N[key], data, ledger)
    paid, late = counts["paid"], counts["later"]
    require(
        0 < paid["renders"] <= late["renders"] and paid["short"] == late["short"],
        "inconsistent price comparison",
    )
    controls = rr.passed_clean(data["clean"])
    early_ok, late_ok = (
        a["wrong"] == 0
        if key == r.REGULAR
        else 100 * a["wrong"] <= len(r.CELLS[key]) * r.N[key]
        for a in (paid, late)
    )
    change = rr.contrast(data["paid"], data["fixed_paid"], key)
    price = rr.contrast(data["paid"], data["later"], key)
    return {
        "counts": counts,
        "teaching": change,
        "price": price,
        "adaptive_control": controls,
        "gained": controls and change["gain"],
        "gained_with_price_wrong_cap": controls and early_ok and change["gain"],
        "render_cut_percent": 100 * (1 - paid["renders"] / late["renders"]),
        "saved": controls
        and early_ok
        and late_ok
        and paid["wrong"] <= late["wrong"]
        and paid["renders"] * 10 <= late["renders"] * 9
        and price["preserved"],
    }


def resample(cells, error):
    """Resample each historical request just once per draw for all affected cells."""
    rng = np.random.default_rng(1710730)
    m, n, h = error.shape
    require(
        m == len(cells) and np.isfinite(error).all() and n > 0 and h > 0,
        "invalid calibration errors",
    )

    def counts(k):
        return rng.multinomial(k, np.full(k, 1 / k), size=SAMPLES)

    pilots = {}
    for effect in sorted({e for _, e in cells}):
        shared = [counts(game.K) for _, e in cells if e == effect]
        require(len(shared) * game.K == h, "wrong history size")
        pilots[effect] = np.concatenate(shared, 1)
    draws = np.zeros(SAMPLES)
    for (_, e), group in zip(cells, error, strict=True):
        draws += ((counts(n) @ group) * pilots[e]).sum(1)
    return (np.quantile(draws, (0.025, 0.975)) * 100 / error.size).tolist()


def accuracy(cells, actual, predicted, *, calibrated):
    require(
        predicted.shape[:2] == actual.shape and predicted.ndim == 3,
        "incorrect predictions",
    )
    error = actual[..., None] - predicted
    fixed = pilot.fixed_pilot(error)
    both = resample(cells, error) if calibrated else None

    def inside(bounds):
        return bounds[0] > -5 and bounds[1] < 5

    return {
        "forecast_pp": float(predicted.mean() * 100),
        "game_pp": float(actual.mean() * 100),
        "game_minus_forecast_pp": fixed["difference_pp"],
        "interval_pp": fixed["interval_pp"],
        "including_history_pp": both,
        "within_five_points": inside(fixed["interval_pp"])
        and (both is None or inside(both)),
    }


def forecast(key, data, ledger):
    cells = r.CELLS[key]
    shape = len(cells), r.N[key]
    history = game.K * sum(e == cells[0][1] for _, e in cells)

    def predictions(arm, name):
        rows = ledger[arm]
        if name in ("transported", "historical"):
            bits = [list(row[name]) for row in rows]
            require(
                all(len(v) == history and set(v) <= set("01") for v in bits),
                "invalid prior predictions",
            )
            return np.array(bits, dtype=int).reshape(*shape, history)
        divisor = {"direct": 1, "pilot": 2}[name]
        values = [int(row[name]) for row in rows]
        require(set(values) <= set(range(divisor + 1)), "invalid baseline")
        return np.array(values).reshape(*shape, 1) / divisor

    answer = {}
    for name in ("direct", "pilot", "historical", "transported"):
        forecasts = {a: predictions(a, name) for a in game.ARMS if a != "clean"}
        contrasts = {}
        for target, other in (("teaching", "fixed_paid"), ("price", "later")):
            truth = data["paid"][..., 2] - data[other][..., 2]
            estimates = forecasts["paid"] - forecasts[other]
            contrasts[target] = accuracy(
                cells,
                truth,
                estimates,
                calibrated=name in ("transported", "historical"),
            )
        contrasts["mse_by_arm"] = {
            a: float(np.square(f.mean(2) - data[a][..., 2]).mean())
            for a, f in forecasts.items()
        }
        answer[name] = contrasts
    return answer


def evaluate(out, source, parts=None):
    full, ledger, estimates = rr.replay(
        out,
        source,
        parts,
        game.TAG,
        dict.fromkeys(r.PANELS, game.ARMS),
        game.checked(source),
    )
    result = {}
    for key in r.PANELS:
        shape = len(r.CELLS[key]), r.N[key], len(rr.METRICS)
        data, direct = (
            {a: np.asarray(z).reshape(shape) for a, z in rows[key].items()}
            for rows in (full, estimates)
        )
        require(
            np.array_equal(direct["fixed_paid"], direct["paid"]),
            "different filter before teaching",
        )
        result[key] = {
            **summarize(key, data, ledger[key]),
            "estimates": summarize(key, direct, ledger[key]),
            "forecasts": forecast(key, data, ledger[key]),
        }
    study.dump(out / "minimum.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evaluate(args.out, args.source, args.parts)
