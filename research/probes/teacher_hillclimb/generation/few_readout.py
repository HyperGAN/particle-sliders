"""Measure paired price cuts and verify two more multipliers against retraining."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import breadth, geometry, simulate, stock
from . import few_game as game
from . import minimum_readout as minimum
from . import recovery as r
from . import recovery_readout as rr
from .stream_readout import loss_bound

PAIRS = (("small", "reference"), ("small", "full"), ("reference", "full"))


def summarize(data, ledger, *, arms=game.ARMS[game.TAG], pairs=PAIRS):
    counts = rr.graded_tally(arms, stock.CELLS, game.N, data, ledger)
    for key, stats in counts.items():
        if key == "clean":
            continue
        purchased = [int(row["supplied_pairs"]) for row in ledger[key]]
        sizes = {int(row["eligible_goal"]) for row in ledger[key]}
        require(len(sizes) == 1, "different goals within arm")
        goal = sizes.pop()
        require(
            sum(i < goal for i in purchased) == stats["short"]
            and max(purchased) <= goal,
            "short purchase hidden by a demonstration",
        )
        stats.update(required=goal, measured=sum(purchased))
    clean = rr.passed_clean(data["clean"])
    tests = {}
    for a, b in pairs:
        trial = rr.contrast(data[a], data[b], r.REGULAR)
        price = counts[a]["renders"]
        old = counts[b]["renders"]
        valid = clean and not counts[a]["wrong"] and not counts[b]["wrong"]
        tests[a + "/" + b] = {
            **trial,
            "controls": valid,
            "render_cut_percent": 100 * (1 - price / old),
            "saved": valid
            and trial["preserved"]
            and 5 * price <= 4 * old
            and counts[a]["max_grades"] <= 4,
        }
    return {"counts": counts, "clean": clean, "tests": tests}


def forecasts(data, ledger, *, pairs=PAIRS):
    result = {}
    for name, divisor in (("direct", 1), ("pilot", 2)):
        total = {}
        for a in data:
            values = [int(row[name]) for row in ledger[a]]
            require(set(values) <= set(range(divisor + 1)), "invalid predictions")
            total[a] = np.asarray(values).reshape(data[a].shape[:2]) / divisor
        tests = {}
        for a, b in pairs:
            truth = data[a][..., 2] - data[b][..., 2]
            tests[a + "/" + b] = minimum.accuracy(
                stock.CELLS, truth, (total[a] - total[b])[..., None], calibrated=False
            )
        result[name] = {
            "predicted": {a: float(v.sum()) for a, v in total.items()},
            "tests": tests,
        }
    return result


def scaling(out, source, ledger, results):
    photos = geometry.bank(
        archive.read(source / rr.FILE),
        rr.FOLD,
        archive.read(source / "subjects-test.json")["source"],
    )
    table = {a: [] for a in game.RATIO}
    rows = iter(stock.read_exports(out, False, game.TAG))

    def take(c, e, seed, a):
        row = next(rows)
        require(row[:4] == [c, e, str(seed), a], "different scale check order")
        if not any(row[6:]):
            return None
        return np.array(row[6:], float).reshape(13, 3)

    for c, e, seed in game.tasks():
        weights = {a: take(c, e, seed, a) for a in game.ARMS[game.TAG]}
        if seed % 1000 >= game.CHECK:
            continue
        draw = simulate.draw(e, c, seed, n=breadth.STREAM)
        boards = draw.test, photos
        for arm, factor in game.RATIO.items():
            previous = weights["small"]
            learned = take(c, e, seed, arm)
            j = len(table[arm])
            require(
                (previous is None) == (learned is None)
                and results[arm][j] == r.score(boards, e, learned),
                "wrong coverage or full comparison",
            )
            scaled = None if previous is None else factor * previous
            old = next(
                row for row in ledger[game.TAG]["small"] if int(row["seed"]) == seed
            )
            new = ledger[game.EXTRA][arm][j]
            require(
                old["paid"] == new["paid"]
                and old["selected"] == new["selected"]
                and old["direction"] == new["direction"]
                and int(new["seed"]) == seed,
                "different purchased pairs",
            )
            if scaled is not None:
                delta = np.linalg.norm(scaled - learned)
                table[arm].append(
                    (
                        old["fields"] != new["fields"],
                        float(np.abs(scaled - learned).max()),
                        float(delta / max(1e-12, np.linalg.norm(learned))),
                        r.score(boards, e, scaled),
                        results[arm][j],
                    )
                )
            else:
                table[arm].append(None)
    require(next(rows, None) is None, "extra trial")
    answer = {}
    for arm, values in table.items():
        rows = [x for x in values if x is not None]
        require(
            len(values) == len(stock.CELLS) * game.CHECK and rows,
            "missing scale observations",
        )
        changed, err, ratio, short, long = zip(*rows, strict=True)
        same = np.array(short) == np.array(long)
        hits = int(same.all(1).sum())
        answer[arm] = {
            "multiplier": game.RATIO[arm],
            "requests": len(values),
            "complete": len(rows),
            "fields_changed": sum(changed),
            "largest_error": max(err),
            "relative_error_quantiles": np.quantile(ratio, [0.5, 0.95, 1]).tolist(),
            "scaled": np.sum(short, axis=0).tolist(),
            "refit": np.sum(long, axis=0).tolist(),
            "agreements": same.sum(0).tolist(),
            "all_agree": hits,
            "disagreement_upper_pp": loss_bound(len(rows) - hits, len(rows)),
            "passed": hits == len(rows) == len(values),
        }
    return answer


def evaluate(out, source, parts=None):
    full, ledger, direct = rr.replay(
        out, source, parts, game.TAG, game.ARMS, game.checked(source)
    )
    shape = (len(stock.CELLS), game.N, len(rr.METRICS))
    trained, supplied = (
        {a: np.asarray(x).reshape(shape) for a, x in z[game.TAG].items()}
        for z in (full, direct)
    )
    logs = ledger[game.TAG]
    return {
        "game": summarize(trained, logs),
        "direct": summarize(supplied, logs),
        "forecasts": forecasts(trained, logs),
        "scaling": scaling(out, source, ledger, full[game.EXTRA]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / "few.json", evaluate(args.out, args.source, args.parts))
