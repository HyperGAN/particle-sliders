"""Score both instructions together. Use the earlier fits for the ordinary panel."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, field_control, pixels, study
from ..archive import require
from . import (
    accent,
    breadth,
    few_readout,
    geometry,
    recovery,
    simulate,
    sparse_game,
    staged_game,
    staged_readout,
)
from . import accent_game as game
from . import recovery_readout as rr

ARMS = game.ARMS[1:]
PAIRS = (("protected", "eight"), ("protected", "plain"), ("eight", "plain"))


def works(gram, w, goal):
    valid = (goal * (gram @ goal)).sum((-1, -2)) > 1e-12
    hit = np.zeros(len(gram), bool)
    hit[valid] = pixels.passing(*pixels.readings(gram[valid], w, goal))
    return int(simulate.works(hit))


def score(boards, row, w):
    if w is None:
        return [0] * 4
    e = row["effect"]
    if row["arm"] == "ordinary":
        return recovery.score(boards, e, w)
    goal = pixels.filters(e)[0] + accent.tint(e, int(row["seed"]))[0]
    left, right = (works(g, w, goal) for g in boards)
    wrong = field_control.wrong_effect(e)
    return [left, right, left * right, max(works(g, w, wrong) for g in boards)]


def omissions(source):
    """Keep only the exact first or exact second part of the request."""
    photos = geometry.bank(
        archive.read(source / rr.FILE),
        rr.FOLD,
        archive.read(source / "subjects-test.json")["source"],
    )
    counts = {e: {"primary": 0, "tint": 0} for e in pixels.EFFECTS}
    sufficient = []
    for c, e, seed in sparse_game.tasks():
        boards = (simulate.draw(e, c, seed, n=breadth.STREAM).test, photos)
        first = pixels.filters(e)[0]
        extra = accent.tint(e, seed)[0]
        for key, w in (("primary", first), ("tint", extra)):
            hit = all(works(g, w, first + extra) for g in boards)
            counts[e][key] += int(hit)
            if key == "primary":
                sufficient.append(hit)
    return counts, np.asarray(sufficient).reshape(staged_readout.SHAPE)


def split_by_omission(single, data):
    """Diagnostic only. Separate requests where the primary alone passed."""
    rows = {}
    require(single.dtype == bool, "expected a binary omission check")
    for label, mask in (("passes", single), ("fails", ~single)):
        scores = {a: int(data[a][..., 2][mask].sum()) for a in ARMS}
        delta = (data["protected"][..., 2] - data["eight"][..., 2])[mask]
        rows[label] = {
            "requests": int(mask.sum()),
            "joint": scores,
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
        }
    return rows


def panels(source, replay):
    full, log, direct = (v[game.TAG] for v in replay)
    earlier = staged_game.earlier(source)
    rows, estimates = (
        staged_readout.load_fixed(source, earlier, s) for s in ("", "-estimates")
    )
    shape = (*staged_readout.SHAPE, 4)

    def reshape(x):
        return {a: np.array(x[a]).reshape(shape) for a in ARMS}

    yield "tint", reshape(full), reshape(direct), {a: log[a] for a in ARMS}
    original, supplied, ledger = ({a: [] for a in ARMS} for _ in range(3))
    for i, (c, e, seed) in enumerate(sparse_game.tasks()):
        for a in ARMS[:-1]:
            key = seed, a
            record = earlier[key]
            require((record["condition"], record["effect"]) == (c, e), "unmatched task")
            original[a].append(rows[key])
            supplied[a].append(estimates[key])
            ledger[a].append(record)
        item = log["ordinary"][i]
        require(
            item["seed"] == str(seed)
            and all(item[k] == earlier[seed, "eight"][k] for k in game.REVIEW),
            "different original graded purchase",
        )
        original["protected"].append(full["ordinary"][i])
        supplied["protected"].append(direct["ordinary"][i])
        ledger["protected"].append({**item, "arm": "protected"})
    yield "ordinary", reshape(original), reshape(supplied), ledger


def matched(data, records):
    result = few_readout.summarize(data, records, arms=ARMS, pairs=PAIRS)
    for a, b in PAIRS:
        row = result["tests"][a + "/" + b]
        for k in ("render_cut_percent", "saved"):
            del row[k]
        require(
            all(
                all(u[k] == v[k] for k in game.REVIEW)
                for u, v in zip(records[a], records[b], strict=True)
            ),
            "unmatched bill",
        )
        changed = np.array(
            [
                u["targets_sha256"] != v["targets_sha256"]
                for u, v in zip(records[a], records[b], strict=True)
            ]
        )
        require(
            np.array_equal(
                data[a].reshape(-1, 4)[~changed], data[b].reshape(-1, 4)[~changed]
            ),
            "unreproduced identical lesson",
        )
        row["filters_changed"] = int(changed.sum())
        row["improved"] = row["controls"] and row["gain"]
        row["maintained"] = row["controls"] and row["preserved"]
    return result


def evaluate(out, source, parts=None):
    replay = rr.replay(
        out,
        source,
        parts,
        game.TAG,
        {game.TAG: game.ARMS},
        game.checked(source),
        score=score,
    )
    counts, single = omissions(source)
    result = {"omissions": counts}
    for name, full, direct, ledger in panels(source, replay):
        result[name] = {
            "game": matched(full, ledger),
            "direct": matched(direct, ledger),
            "forecasts": few_readout.forecasts(full, ledger, pairs=PAIRS),
        }
        if name == "tint":
            result["primary_alone"] = {
                "game": split_by_omission(single, full),
                "direct": split_by_omission(single, direct),
            }
    for method in ("direct", "game"):
        tint, ordinary = (result[p][method]["tests"] for p in ("tint", "ordinary"))
        ok = (
            tint["protected/eight"]["improved"]
            and ordinary["protected/eight"]["maintained"]
        )
        result[method] = {
            "cleared": ok,
            "also_preserves_plain": ok
            and all(s["protected/plain"]["maintained"] for s in (ordinary, tint)),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / "accent.json", evaluate(a.out, a.source, a.parts))
