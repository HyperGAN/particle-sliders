"""Price a single blinded two-way choice using both archived game outcomes."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..summarize import paired
from . import mode_game, preview, reconsider, recovery, region, simulate, stock, votes
from . import recovery_readout as rr

SHAPE = (len(region.CELLS), mode_game.N)


def decode(row, answer):
    reader, key, kind, _, _, _, _, left, digest = row
    choice = answer[-1]
    require(
        answer[:-1] == [reader, key, digest] and choice in preview.OPTIONS,
        "changed reader, order, panel or choice",
    )
    if kind == "same":
        return int(choice == "tie")
    if choice in ("unreadable", "tie"):
        return 0 if kind == "exact" else -1
    index = int(left) ^ int(choice == "right")
    return int(index == 0) if kind == "exact" else index


def ballots(source, tasks):
    answers = votes.records(source / preview.ANSWERS, preview.HEADER)
    audit = {k: {"same": 0, "exact": 0} for k in votes.READERS}
    rows = {k: {} for k in votes.READERS}
    for row, answer in zip(preview.index(source), answers, strict=True):
        reader, _, kind, seed, effect = row[:5]
        code = decode(row, answer)
        if kind == "paid":
            k = (effect, int(seed))
            require(k not in rows[reader], "repeated question")
            rows[reader][k] = code
        else:
            audit[reader][kind] += code
    result = {}
    for reader, data in rows.items():
        require(len(data) == len(tasks), "missing answers")
        result[reader] = np.array([data[e, s] for _, _, e, s, _ in tasks])
    return result, audit


def majority(answers):
    x = np.stack(answers)
    require(x.shape[0] == 3 and np.isin(x, [-1, 0, 1]).all(), "invalid votes")
    return np.where((x == 0).sum(0) >= 2, 0, np.where((x == 1).sum(0) >= 2, 1, -1))


def outcomes(source, tasks, plans, suffix):
    """Join every previously verified outcome by selection hash, checking its identity."""
    scores = {}
    for name in [reconsider.TAG, *(x[0] for x in reconsider.SOURCES)]:
        path = source / (name + suffix + ".csv")
        for row in votes.records(path, [*stock.HEAD, *rr.METRICS]):
            key = (*row[:4], row[5])
            require(key not in scores, "repeated fit")
            v = list(map(int, row[6:]))
            require(set(v) <= {0, 1} and v[2] == v[0] * v[1], "invalid scores")
            scores[key] = v
    items = []
    for (_, c, e, seed, arm), p in zip(tasks, plans, strict=True):
        items.append(
            [
                scores[c, e, str(seed), a, p[k]]
                for a, k in ((arm, "first_selection"), ("other", "selection_sha256"))
            ]
        )
    return np.asarray(items)


def score(x, choices):
    require(
        x.shape == (np.prod(SHAPE), 2, 4)
        and choices.shape == (len(x),)
        and np.isin(choices, [-1, 0, 1]).all(),
        "invalid decisions",
    )
    new = np.where((choices >= 0)[:, None], x[np.arange(len(x)), choices], 0)
    old = x[:, 0]
    change = rr.contrast(
        new.reshape(*SHAPE, 4), old.reshape(*SHAPE, 4), recovery.LOCATION
    )
    return {
        "totals": new.sum(0).tolist(),
        "joint_by_cell": new[:, 2].reshape(SHAPE).sum(1).tolist(),
        "change": change,
        "quality": change["preserved"] and not bool(new[:, 3].any()),
    }, (new[:, 2] - old[:, 2]).reshape(SHAPE)


def evaluate(source):
    tasks = list(reconsider.tasks())
    require(
        archive.digest((source / reconsider.PLAN).read_bytes()) == reconsider.FROZEN,
        "changed alternate plan",
    )
    plans = [
        dict(zip(reconsider.COLUMNS, row, strict=True))
        for row in votes.records(source / reconsider.PLAN, reconsider.COLUMNS)
    ]
    results = archive.read(source / "reconsider.json")
    answers, controls = ballots(source, tasks)
    votes3 = np.stack(list(answers.values()))
    answers["majority"] = majority(list(answers.values()))
    base = {
        name: outcomes(source, tasks, plans, suffix)
        for name, suffix in (("game", ""), ("direct", "-estimates"))
    }
    for name, x in base.items():
        require(
            x[:, 0].sum(0).tolist() == results["observed"][name]["five"],
            "different baseline",
        )
    counts = {}
    for reader, choice in answers.items():
        people = [reader] if reader != "majority" else list(votes.READERS)
        inspected = len(choice) * len(people) * 2
        appropriate = all(min(controls[k].values()) >= 15 for k in people)
        price = 5 * inspected <= 3 * results["five_reviews"]
        item = {
            "changed": int((choice == 1).sum()),
            "missing": int((choice < 0).sum()),
            "inspected": inspected,
            "controls": appropriate,
            "saving": price,
        }
        delta = {}
        for name, x in base.items():
            method, delta[name] = score(x, choice)
            method["qualified"] = bool(
                results["clean"] and price and appropriate and method["quality"]
            )
            item[name] = method
        diff = paired(delta["game"] - delta["direct"])
        lo, hi = diff["interval_pp"]
        item["prediction_error"] = {**diff, "within_five_points": -5 < lo <= hi < 5}
        counts[reader] = item
    return {
        "primary": "a",
        "controls": controls,
        "readings": counts,
        "inspected_before": results["five_reviews"],
        "clean": results["clean"],
        "unanimous_decisions": int(
            ((votes3 == votes3[0]).all(0) & (votes3[0] >= 0)).sum()
        ),
        "before": {k: x[:, 0].sum(0).tolist() for k, x in base.items()},
        "ceiling": {k: int(x[:, :, 2].max(1).sum()) for k, x in base.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / "preview.json", evaluate(a.source))
