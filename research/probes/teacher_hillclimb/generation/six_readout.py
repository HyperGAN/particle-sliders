"""Check transfer of the region rule to identical draws of the original edits."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..summarize import paired
from . import geometry, simulate, six, stock, stream_game, stream_readout, texture_game


def compare(old, new, receipts):
    out = {}
    for name in six.ARMS:
        before = old[name]
        after = new[name]
        scores = {
            k: texture_game.contrast(before[k], after[k])
            for k in stream_readout.SCREENS
        }
        out[name] = {
            "scores": scores,
            "wrong": after["wrong"],
            "limited": sum(int(r["limited"]) for r in receipts if r["arm"] == name),
            "preserved": not after["wrong"]
            and all(scores[k]["preserved"] for k in (*stream_readout.BANKS, "joint")),
        }
    return out


def predictions(previous, current, receipts):
    results = {}
    for arm in six.ARMS:
        base = previous["stock"][arm]["joint"]
        truth = current["stock"][arm]["joint"] - base
        estimates = []
        for table, name in ((previous, "original_fast"), (current, "six_fast")):
            estimate = np.array(
                [int(r[name]) for r in receipts if r["arm"] == arm]
            ).reshape(base.shape)
            require(
                np.array_equal(estimate, table["fast"][arm]["joint"]),
                "changed fast prediction",
            )
            estimates.append(estimate)
        delta = estimates[1] - estimates[0]
        bias = paired(delta - truth)
        lo, hi = bias["interval_pp"]
        results[arm] = {
            "bias_pp": bias["difference_pp"],
            "interval_pp": [lo, hi],
            "changes": int(np.count_nonzero(truth)),
            "predicted_changes": int(np.count_nonzero(delta)),
            "correct_changes": int(((truth != 0) & (truth == delta)).sum()),
            "passes": lo >= -5 and hi <= 5,
        }
    return results


def calculate(source, out):
    boards = {"heldout": geometry.banks(source)["heldout"]}
    ledger = []

    def panels(folder, tag, jobs):
        scores = geometry.replay(folder, tag, jobs, boards)
        return {k: stream_readout.panel(scores, k, six.ARMS) for k in ("stock", "fast")}

    old = panels(source, stream_game.TAG, stream_game.panel(source=source))
    new = panels(out, six.TAG, six.panel(source=source, ledger=ledger))
    result = {k: compare(old[k], new[k], ledger) for k in new}
    original = archive.read(source / "stream.json")["stock"]
    location = archive.read(source / "region.json")["stock"]
    for arm in six.ARMS:
        require(
            all(
                original["totals"][arm][k] == int(old["stock"][arm][k].sum())
                for k in stream_readout.SCREENS
            ),
            "changed old outcome",
        )
    return {
        **result,
        "predictions": predictions(old, new, ledger),
        "location_gain": location["passes"] and location["reader_credited"],
        "original_qualified": original["qualified"],
        "passes": location["passes"]
        and location["reader_credited"]
        and original["qualified"]
        and result["stock"]["stopped"]["preserved"],
    }


def evaluate(out, source, parts=None):
    out.mkdir(exist_ok=True, parents=True)
    stock.replay(
        out,
        parts or source,
        six.TAG,
        six.panel(source=source),
        shards=parts is not None,
        raw_wrong=True,
    )
    study.dump(out / "six.json", calculate(source, out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    evaluate(args.out, args.source, args.parts)
