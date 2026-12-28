"""Evaluate extra votes on a pair of fixed alternatives per adaptive request."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..summarize import paired
from . import dispute_readout as decision
from . import (
    geometry,
    mode_game,
    reconsider,
    region,
    simulate,
    stock,
    votes,
)
from . import recovery as r
from . import recovery_readout as rr


def originals(source, rows):
    """Check original estimates and fits against their saved two-bank outcomes."""
    panel = archive.read(source / rr.FILE)
    photos = geometry.bank(
        panel, rr.FOLD, archive.read(source / "subjects-test.json")["source"]
    )
    outputs = {}
    for study_name, _, arm, _ in reconsider.SOURCES:
        game = votes.records(source / (study_name + ".csv"), [*stock.HEAD, *rr.METRICS])
        direct = votes.records(
            source / (study_name + "-estimates.csv"), [*stock.HEAD, *rr.METRICS]
        )
        for w, trained, raw in zip(
            stock.read_exports(source, False, study_name), game, direct, strict=True
        ):
            if w[1] in region.EFFECTS and w[3] in ("clean", arm):
                require(w[:6] == trained[:6] == raw[:6], "mismatched old export")
                outputs[int(w[2]), w[3]] = w, trained[6:], raw[6:]
    require(len(outputs) == 2 * len(rows), "missing original controls")
    results = {"clean": [], "game": [], "direct": []}
    for row, (tag, c, e, seed, arm) in zip(rows, reconsider.tasks(), strict=True):
        require(
            (row["study"], row["condition"], row["effect"], int(row["seed"]))
            == (tag, c, e, seed),
            "mismatched alternate fit",
        )
        drawings, items = r.collect(source, r.LOCATION, c, e, seed)
        for name, key, selection in (
            ("clean", "clean", "exact_selection"),
            (arm, "paid", "first_selection"),
        ):
            w, trained, raw = outputs[seed, name]
            require(
                w[:4] == [c, e, str(seed), name] and w[5] == row[selection],
                "different first selection",
            )
            boards = drawings, photos
            actual = r.score(boards, e, decision.weights(w, w[:6]))
            target = r.score(boards, e, items[key].weight)
            require(
                list(map(int, trained)) == actual and list(map(int, raw)) == target,
                "changed original score",
            )
            if name == "clean":
                results["clean"].append(actual)
            else:
                results["game"].append(actual)
                results["direct"].append(target)
    return {k: np.array(v) for k, v in results.items()}


def compare(rows, outcomes):
    """Expected difference of paired changes under the same simulated readers."""
    paths = np.array(
        [decision.average(decision.truth_votes(row), 9, 0.9) for row in rows]
    )
    switch = paths[:, 1, 0] - paths[:, 0, 0]
    game = outcomes["game"][:, :, 0]
    direct = outcomes["direct"][:, :, 0]
    differences = switch * ((game[:, 1] - game[:, 0]) - (direct[:, 1] - direct[:, 0]))
    delta = differences.reshape(len(region.CELLS), mode_game.N)
    stats = paired(delta)
    low, high = stats["interval_pp"]
    return {**stats, "within_five_points": -5 < low <= high < 5}


def summarize(rows, first, second):
    shape = (len(region.CELLS), mode_game.N)
    exact = first["clean"].reshape(*shape, 4)
    controls = exact[:, :, 2].sum(1)
    wrong = int(exact[:, :, 3].sum())
    clean = bool(controls.min() >= 38 and not wrong)
    full = sum(int(row["eligible"]) for row in rows)
    split = np.array([bool(row["order"]) for row in rows])
    switched = np.array([int(row["switched"]) for row in rows], bool)
    for row in rows:
        decision.check_trace(row)
        require(
            row["extended_votes"].startswith(row["first_votes"]),
            "changed initial answers",
        )
    outcomes = {}
    observed = {}
    for key in ("game", "direct"):
        initial = first[key]
        other = np.where(split[:, None], np.asarray(second[key]), initial)
        outcomes[key] = np.stack((initial[:, 2:], other[:, 2:]), axis=1)
        extended = np.where(switched[:, None], other, initial)
        observed[key] = {
            "five": initial.sum(0).tolist(),
            "nine": extended.sum(0).tolist(),
            "change": rr.contrast(
                extended.reshape(*shape, 4), initial.reshape(*shape, 4), r.LOCATION
            ),
        }
    return {
        "observed": observed,
        "exact_joint": controls.tolist(),
        "exact_wrong": wrong,
        "clean": clean,
        "full_reviews": full,
        "five_reviews": sum(len(r["first_votes"]) for r in rows),
        "nine_reviews": sum(len(r["extended_votes"]) for r in rows),
        "switched": int(switched.sum()),
        "forecast": compare(rows, outcomes),
        **decision.policy_test(rows, outcomes, full=full, clean=clean),
    }


def evaluate(out, source, parts=None):
    armed = {r.LOCATION: ("other",)}
    full, ledger, direct = rr.replay(
        out, source, parts, reconsider.TAG, armed, reconsider.checked(source)
    )
    rows = ledger[r.LOCATION]["other"]
    first = originals(source, rows)
    second = {"game": full[r.LOCATION]["other"], "direct": direct[r.LOCATION]["other"]}
    return summarize(rows, first, second)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(
        args.out / "reconsider.json", evaluate(args.out, args.source, args.parts)
    )
