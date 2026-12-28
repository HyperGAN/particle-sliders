"""Replay the drawings' two operators on more complex outlines. No new training."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, field_control, pixels, study
from ..archive import require
from ..summarize import paired
from . import (
    amplitude,
    consensus_game,
    forecast,
    palette,
    prints,
    readout,
    release,
    render,
    simulate,
    stock,
    votes,
)

FOLDS = {"test": "color", "heldout": "confirm"}
LIMITS = (10, 15, 20)
FILE = "geometry-banks.json"


def features(rgb):
    """Mean of displayed colors in each 8 × 8 patch, then luma."""
    gray = palette.luma(prints.area(palette.display(rgb)))
    return pixels.features(gray.reshape(64, 64))


def extract(cache, folds=FOLDS):
    result = {}
    for fold in folds:
        require(fold in FOLDS, "unknown photographic test")
        manifest = render.verify_cache(cache, render.requests(fold, ("off",)))
        rows = []
        for i in render.FOLDS[fold]:
            x = features(render.load(cache, i))
            rows.append({"scene": i, "gram": (x.T @ x).tolist()})
        result[fold] = {"source": manifest, "rows": rows}
    return result


def bank(panel, fold, manifest):
    require(panel["source"] == manifest, "different test images")
    rows = panel["rows"]
    require([r["scene"] for r in rows] == list(render.FOLDS[fold]), "wrong order")
    gram = np.asarray([r["gram"] for r in rows], float)
    require(
        gram.shape == (64, 13, 13)
        and np.isfinite(gram).all()
        and np.array_equal(gram, gram.transpose(0, 2, 1))
        and np.linalg.eigvalsh(gram).min() > -1e-8,
        "invalid feature products",
    )
    return readout.grouped(gram)


def decisions(gram, w, effect):
    """Working at each limit and wrong effect at 15%, including negligible changes."""
    if w is None:
        return np.zeros(4, dtype=int)

    def hits(target, limits):
        valid = (target * (gram @ target)).sum((-1, -2)) > 1e-12
        dose, spill = pixels.readings(gram[valid], w, target)
        result = []
        for percent in limits:
            ok = np.zeros_like(valid)
            ok[valid] = (np.abs(dose - 1) <= 0.25) & (spill <= percent / 100)
            result.append(simulate.works(ok))
        return result

    return np.array(
        hits(pixels.filters(effect)[0], LIMITS)
        + hits(field_control.wrong_effect(effect), [15]),
        dtype=int,
    )


def replay(source, tag, trials, banks):
    """An ordered training receipt and the tabulated drawing test must both agree."""
    saved = stock.read_exports(source, False, tag)
    names = stock.columns(True)
    rows = votes.records(source / (tag + ".csv"), names)
    expected = {}
    for row in rows:
        key = tuple(row[: 1 + len(stock.HEAD)])
        require(key not in expected, "repeated trial")
        expected[key] = [int(row[names.index(k)]) for k in ("nominal", "wrong_1x")]
    observations = {}
    for task, head, fits in stock.fitted(saved, trials):
        for name, w in fits.items():
            key = (*head[:4], name)
            require(key not in observations, "repeated key")
            image = decisions(task.test, w, task.effect)
            require(
                image[[1, 3]].tolist() == expected.pop((name, *map(str, head)), None),
                "different drawing verdict",
            )
            observations[key] = {
                "drawings": image,
                **{k: decisions(g, w, task.effect) for k, g in banks.items()},
            }
    require(not expected, "missing fits")
    return observations


def summary(values, left, right):
    """Rows are the ten condition × effect cells. Return one test per tolerance."""
    output = {}
    wrong = sum(int(v[..., -1].sum()) for v in values.values())
    for j, limit in enumerate(LIMITS):
        counts = {k: a[..., j] for k, a in values.items()}
        delta = counts[left] - counts[right]
        stats = paired(delta)
        worst = delta.mean(1).min()
        clean = float(counts["clean"].mean(1).min())
        output[str(limit)] = {
            "working": {k: int(a.sum()) for k, a in counts.items()},
            "by_effect": {
                e: {
                    k: int(a[[t == e for _, t in stock.CELLS]].sum())
                    for k, a in counts.items()
                }
                for e in pixels.EFFECTS
            },
            **stats,
            "worst_cell_pp": round(100 * float(worst), 3),
            "min_clean_fraction": clean,
        }
        if limit == 15:
            output["passes"] = bool(
                not wrong
                and clean >= 0.95
                and delta.mean() >= 0.05
                and stats["interval_pp"][0] > 0
                and worst >= -0.05
            )
    output["wrong_1x"] = wrong
    return output


def compare(data, tasks, arms, left="agreement", right="balanced"):
    keys = list(tasks)
    outputs = {"contrast": [left, right], "n": len(keys)}
    for learner in forecast.LEARNERS:
        result = {}
        for fold in ("drawings", *FOLDS):
            values = {
                a: np.stack([data[*k, a, learner][fold] for k in keys]).reshape(
                    len(stock.CELLS), -1, 4
                )
                for a in arms
            }
            result[fold] = summary(values, left, right)
        result["transfers"] = (
            result["drawings"]["passes"] and result["heldout"]["passes"]
        )
        outputs[learner] = result
    return outputs


def banks(source):
    stored = archive.read(source / FILE)
    return {
        fold: bank(
            stored[fold], fold, archive.read(source / (tag + "-test.json"))["source"]
        )
        for fold, tag in FOLDS.items()
    }


def evaluate(source):
    images = banks(source)
    development = replay(
        source, consensus_game.TRIALS, consensus_game.panel(), {"test": images["test"]}
    )
    earlier = replay(source, release.TAG, release.panel(), images)
    fresh = replay(source, amplitude.TAG, amplitude.panel(source=source), images)
    return {
        "development": {
            method: {
                e: {
                    fold: sum(
                        int(v[fold][1])
                        for k, v in development.items()
                        if k[1] == e and k[3:] == ("clean", method)
                    )
                    for fold in ("drawings", "test")
                }
                for e in pixels.EFFECTS
            }
            for method in forecast.LEARNERS
        },
        "rank": compare(earlier, stock.tasks(), release.RANKS),
        "prices": compare(earlier, consensus_game.tasks(), release.PRICES),
        "strength": compare(
            fresh, amplitude.tasks(), amplitude.TARGETED, "upper", "middle"
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument(
        "--extract", type=Path, metavar="CACHE", help="Only export the scene products"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.extract is not None:
        study.dump(args.out / FILE, extract(args.extract))
    else:
        study.dump(args.out / "geometry.json", evaluate(args.source))
