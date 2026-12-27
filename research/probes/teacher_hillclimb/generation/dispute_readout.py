"""Average all possible review paths, keeping the two fits per request fixed."""

import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import (
    dispute,
    mode_search,
    region,
    region_readout,
    simulate,
    stock,
)
from . import mode_game as game
from . import region_game as rg

LIMITS = (5, 9)
ACCURACY = (0.8, 0.85, 0.9, 0.95)
READERS = (1, 3, 9)
PRIMARY = "9/90"


def decisions(votes, limit):
    """Vectorized first unassailable majority or three-vote lead."""
    require(
        limit in LIMITS and votes.ndim == 2 and votes.shape[1] == 9,
        "unknown vote schedule",
    )
    require(np.isin(votes, (0, 1)).all(), "nonbinary vote")
    lead = np.cumsum(votes[:, :limit].astype(int) * 2 - 1, axis=1)
    remaining = np.arange(limit - 1, -1, -1)
    done = (abs(lead) >= 3) | (abs(lead) > remaining)
    stop = np.argmax(done, axis=1)
    chosen = (lead[np.arange(len(stop)), stop] > 0).astype(int)
    return np.stack((chosen, stop + 1, stop >= 5), axis=1)


@lru_cache(None)
def average(truth, readers, accuracy):
    """Each distinct reader misreads every answer on this request or none."""
    require(readers in READERS and 0 <= accuracy <= 1, "unknown error model")
    if not truth:
        return np.zeros((2, 3))
    states = np.array(list(product([False, True], repeat=readers)))
    answers = states[:, np.arange(9) % readers] ^ np.array(truth)
    weight = np.where(states, 1 - accuracy, accuracy).prod(1)
    require(np.isclose(weight.sum(), 1), "incomplete review paths")
    return np.array([weight @ decisions(answers, limit) for limit in LIMITS])


def truth_votes(r):
    # A yes supports the example's group. A no supports its rival.
    other, correct = r["other_group"], r["correct"]
    require(
        len(other) == len(correct)
        and len(other) in (0, 9)
        and set(other + correct) <= set("01"),
        "bad question list",
    )
    return tuple(a == b for a, b in zip(other, correct, strict=True))


def check_trace(r):
    flags = r["extended_votes"]
    n = len(flags)
    if not n:
        require(not r["order"] and not int(r["switched"]), "unexpected switch")
        return
    row = np.zeros((1, 9), int)
    row[0, :n] = [a == b for a, b in zip(r["other_group"][:n], flags, strict=True)]
    out = decisions(row, 9)[0]
    require(
        out.tolist() == [int(r["switched"]), n, int(n > 5)]
        and decisions(row, 5)[0, 0] == 0,
        "different survey result",
    )


def report(choices, outcomes, *, compare):
    """Axes are request, policy, statistic. Outcomes index the group instead."""
    require(
        choices.shape == (len(region.CELLS) * game.N, 2, 3)
        and outcomes.shape == choices.shape[:2] + (2,),
        "missing paths",
    )
    switch = choices[:, :, 0, None]
    result = outcomes[:, 0:1] * (1 - switch) + outcomes[:, 1:2] * switch
    out = {}
    for j, k in enumerate(("five", "nine")):
        out[k] = {
            "joint": float(result[:, j, 0].mean()),
            "wrong": float(result[:, j, 1].mean()),
            "reviews": float(choices[:, j, 1].mean()),
            "beyond_five": float(choices[:, j, 2].mean()),
        }
    if compare:
        all_metrics = np.concatenate((result, choices[:, :, 1:]), axis=2)
        changes = (all_metrics[:, 1] - all_metrics[:, 0]).reshape(
            len(region.CELLS), game.N, 4
        )
        for k, delta in zip(
            ("joint", "wrong", "reviews", "beyond_five"),
            changes.transpose(2, 0, 1),
            strict=True,
        ):
            # A larger value is better only for joint success. For costs
            # and wrong-location passes the worst change is an increase.
            worst = min if k == "joint" else max
            stats = paired(delta)
            if k == "reviews":
                out[k + "_change"] = {
                    "difference": float(delta.mean()),
                    "interval": [v / 100 for v in stats["interval_pp"]],
                    "worst_cell": float(worst(delta.mean(1))),
                }
            else:
                out[k + "_change"] = {
                    "difference_pp": stats["difference_pp"],
                    "interval_pp": stats["interval_pp"],
                    "worst_cell_pp": float(100 * worst(delta.mean(1))),
                }
    return out


def sensitivity(rows, outcomes, original):
    result = policy_test(
        rows,
        outcomes,
        full=original["costs"]["full"]["reviews"],
        clean=original["decision"]["clean"],
    )
    observed = result["estimates"]["1/90"]["fast"]["five"]
    require(
        np.allclose(
            [observed["joint"] * len(rows), observed["wrong"] * len(rows)],
            original["correlated"]["minority"]["expected_joint_and_wrong"],
            atol=1e-9,
            rtol=0,
        ),
        "different shared error result",
    )
    return result


def policy_test(rows, outcomes, *, full, clean):
    """Apply identical stopping rules to fixed or adaptive demonstrations."""
    truth = [truth_votes(r) for r in rows]
    result = {}
    for readers, p in product(READERS, ACCURACY):
        key = f"{readers}/{round(p * 100)}"
        x = np.array([average(t, readers, p) for t in truth])
        result[key] = {
            k: report(x, v, compare=key == PRIMARY) for k, v in outcomes.items()
        }
    n = len(rows)

    def passes(r):
        before, after = r["five"], r["nine"]
        return (
            clean
            and r["joint_change"]["interval_pp"][0] > 0
            and r["joint_change"]["worst_cell_pp"] >= -5
            and after["wrong"] < before["wrong"]
            and after["wrong"] <= 0.01
            and 3 * n * after["reviews"] <= full
        )

    return {
        "estimates": result,
        "passes": {k: passes(r) for k, r in result[PRIMARY].items()},
        "neither": {
            k: int((v[:, :, 0].sum(1) == 0).sum()) for k, v in outcomes.items()
        },
        "no_split": sum(not x for x in truth),
        "mixed_votes_without_errors": sum(len(set(x)) > 1 for x in truth),
    }


def weights(row, head):
    require(row[: len(head)] == list(map(str, head)), "different fit")
    if int(head[4]) < COUNT:
        require(not any(row[len(head) :]), "unexpected fit")
        return None
    w = np.asarray(row[len(head) :], float).reshape(13, 3)
    require(np.isfinite(w).all(), "invalid fit")
    return w


def evaluate(out, source, parts=None):
    original = archive.read(source / "modes.json")
    first = [
        r for r in stock.read_exports(source, False, game.TAG) if r[3] == "minority"
    ]
    other = stock.read_exports(parts or source, parts is not None, dispute.TAG)
    selected = (x for x in game.checked(source) if x[0][1][3] == "minority")
    second = dispute.checked(source)
    photos = rg.heldout(source)
    results = {"fast": [], "stock": []}
    details, rows = [], []
    for row, alt, ((task, head, ids, coef), _, drawings), (job, r, _) in zip(
        first, other, selected, second, strict=True
    ):
        _, header, _, target = job
        require(
            header[:3] == head[:3] and r["first_selection"] == head[-1], "unpaired fits"
        )
        check_trace(r)
        boards = (drawings, photos)
        effect = head[1]
        slow = [
            rg.score(boards, effect, weights(row, head)),
            rg.score(boards, effect, weights(alt, header)),
        ]
        cheap = [
            mode_search.fast(boards, effect, task.gram, None if x is None else x[0])
            for x in (coef, target)
        ]
        require(
            cheap[1] == [int(r[k]) for k in rg.METRICS], "different cheap prediction"
        )
        details.append([*header, *slow[1]])
        rows.append(r)
        for k, v in (("stock", slow), ("fast", cheap)):
            results[k].append([v[0][2:4], v[1 if r["order"] else 0][2:4]])
    outcomes = {k: np.asarray(v) for k, v in results.items()}
    for name, k in (("fast", "same_bank"), ("stock", "stock")):
        expected = original[k]["totals"]["minority"]
        actual = outcomes[name][:, 0].reshape(len(region.CELLS), game.N, 2).sum(1)
        require(
            actual.T.tolist() == [expected["joint_by_cell"], expected["wrong_by_cell"]],
            "different original decisions",
        )
    scores = sensitivity(rows, outcomes, original)
    if parts is not None:
        region_readout.write(out / "dispute-weights.csv", stock.WEIGHTS, other)
    region_readout.write(out / "dispute.csv", [*stock.HEAD, *rg.METRICS], details)
    study.dump(out / "dispute.json", scores)
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    evaluate(args.out, args.source, args.parts)
