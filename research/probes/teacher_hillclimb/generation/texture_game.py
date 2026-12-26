"""Demonstrate an unchanged estimated filter on purposefully varied gray textures."""

import argparse
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import amplitude, forecast, geometry, release, simulate, stock, textures

TAG = "texture"
INITIAL = "unoptimized"
ARMS = ("clean", "middle", "upper")
CONTROL = ("clean", "upper")
BANKS = ("drawings", "test", "heldout", "both")


def panel(shard=None, *, source=simulate.DATA, initial=False):
    gram = textures.moments(textures.locked(source, initial=initial))
    for task, head, ids, coef in amplitude.panel(shard, source=source):
        if head[3] in (CONTROL if initial else ARMS):
            require(
                len(ids) == head[4] and (len(ids) < COUNT or (coef == coef[0]).all()),
                "one shared target required",
            )
            # The head still identifies the original paid selection. Only
            # the feature maps on which the filter is applied have changed.
            yield replace(task, gram=gram), head, np.arange(len(ids)), coef


def teaching(x, task, scenes, coef):
    require(
        np.array_equal(scenes, np.arange(COUNT))
        and np.array_equal(textures.moments(x), task.gram),
        "different neutral bank",
    )
    return x, x @ coef


def fit(out, source, shard, *, initial=False):
    from .. import field

    require(
        all(version(k) == v for k, v in release.STACK.items()), "wrong release stack"
    )
    stock.fit_trials(
        out,
        shard,
        INITIAL if initial else TAG,
        panel(shard, source=source, initial=initial),
        fit=partial(field.fit, release=release.VERSION),
        prepare=partial(teaching, textures.locked(source, initial=initial)),
    )


def measure(data, learner, arm, fold, *, limit=15):
    j = geometry.LIMITS.index(limit)

    def value(k):
        row = data[*k, arm, learner]
        if fold == "both":
            return min(row["drawings"][j], row["heldout"][j])
        return row[fold][j]

    return np.array([value(k) for k in amplitude.tasks()]).reshape(
        len(stock.CELLS), amplitude.N
    )


def contrast(before, after):
    change = after - before
    estimates = paired(change)
    low = estimates["interval_pp"][0]
    worst = float(change.mean(1).min())
    return {
        "before": int(before.sum()),
        "after": int(after.sum()),
        **estimates,
        "by_effect": {
            e: [int(a[[c == e for _, c in stock.CELLS]].sum()) for a in (before, after)]
            for e in pixels.EFFECTS
        },
        "by_cell": {
            "/".join(k): [int(a[j].sum()) for a in (before, after)]
            for j, k in enumerate(stock.CELLS)
        },
        "worst_cell_pp": round(worst * 100, 3),
        "minimum_after": int(after.sum(1).min()),
        "gain": bool(change.mean() >= 0.05 and low > 0 and worst >= -0.05),
        "preserved": low > -2 and worst >= -0.05,
    }


def report(earlier, new, learner, arms=ARMS):
    result = {}
    for fold in BANKS:
        result[fold] = {
            a: contrast(*(measure(data, learner, a, fold) for data in (earlier, new)))
            for a in arms
        }
    wrong = sum(
        int(v[k][-1])
        for t, v in new.items()
        if t[-1] == learner
        for k in ("drawings", "heldout")
    )
    clean = all(
        result[k]["clean"]["minimum_after"] >= 31 for k in ("drawings", "heldout")
    )
    ok = (
        clean
        and wrong == 0
        and result["drawings"]["upper"]["preserved"]
        and result["heldout"]["upper"]["gain"]
    )
    result.update(
        {
            "clean_passes": clean,
            "wrong": wrong,
            "passes": ok,
            "joint_passes": ok and result["both"]["upper"]["gain"],
        }
    )
    return result


def search_result(original, start, final, learner, primary):
    """Separate the value of varying inputs from the 23 subsequent changes."""
    comparisons = {}
    for name, a, b in (("variety", original, start), ("search", start, final)):
        result = report(a, b, learner, CONTROL)
        result["stricter_joint"] = contrast(
            *(measure(t, learner, "upper", "both", limit=10) for t in (a, b))
        )
        comparisons[name] = result
    baseline, search = comparisons.values()
    joint = search["both"]["upper"]
    comparisons["credited"] = (
        primary["joint_passes"]
        and baseline["clean_passes"]
        and not baseline["wrong"]
        and search["clean_passes"]
        and not search["wrong"]
        and joint["difference_pp"] >= 2
        and joint["interval_pp"][0] > 0
        and joint["worst_cell_pp"] >= -5
        and all(search[k]["upper"]["preserved"] for k in ("drawings", "heldout"))
    )
    return comparisons


def illustrate(source):
    """Show the same teaching rule on an original input and two textures."""
    from PIL import Image, ImageDraw, ImageFont

    design = archive.read(source / textures.LOCK)["trace"][-1]["ids"]
    x = textures.locked(source)
    out = Image.new("RGB", (1256, 574), "#edf3f0")
    pen = ImageDraw.Draw(out)
    title = ImageFont.load_default(size=22)
    note = ImageFont.load_default(size=18)
    for j, label in enumerate(
        (
            "Original teaching pair",
            "Texture with 16 px tiles",
            "Texture with 4 px tiles",
        )
    ):
        center = 214 + 414 * j
        pen.text((center, 28), label, fill="#11292b", anchor="mm", font=title)
        for side, text in ((-1, "Neutral"), (1, "Target")):
            pen.text(
                (center + side * 100, 57), text, fill="#355e54", anchor="mm", font=note
            )
    for row, label in enumerate(("Colored outlines", "Cyanotype")):
        task, head, ids, coef = next(
            job
            for job in amplitude.panel(row * 2, source=source)
            if job[1][3] == "upper"
        )
        i = ids[0]
        pairs = [pixels.drawing(0, task.menu.frame[i], task.indices[i])]
        for k, b in ((13, 16), (0, 4)):
            require(textures.POOL[design[k]][0] == b, "different tile size")
            pairs.append((textures.texture(design[k]).reshape(-1, 1), x[k]))
        y = 81 + 249 * row
        for j, (gray, features) in enumerate(pairs):
            for index, strength in enumerate((0.0, 1.0)):
                rgb = pixels.render(gray, features, coef[0], strength)
                codes = (
                    np.rint(rgb.clip(0, 1) * 255).astype(np.uint8).reshape(64, 64, 3)
                )
                tile = Image.fromarray(codes).resize(
                    (192, 192), Image.Resampling.NEAREST
                )
                out.paste(tile, (18 + 414 * j + 200 * index, y))
        pen.text(
            (18, y + 212),
            f"{label}   /   request {head[2]}   /   same estimated change on all three neutrals",
            font=note,
            fill="#29414a",
            anchor="lm",
        )
    return out


def evaluate(out, source, parts, *, initial=False):
    banks = geometry.banks(source)
    tag = INITIAL if initial else TAG
    trials = partial(panel, source=source, initial=initial)
    stock.replay(
        out,
        parts or source,
        tag,
        trials(),
        shards=parts is not None,
        raw_wrong=True,
    )
    earlier = geometry.replay(
        source, amplitude.TAG, amplitude.panel(source=source), banks
    )
    new = geometry.replay(out, tag, trials(), banks)
    arms = CONTROL if initial else ARMS
    require(
        set(new) == {k for k in earlier if k[3] in arms}, "unmatched texture replay"
    )
    if initial:
        final = geometry.replay(source, TAG, panel(source=source), banks)
        primary = {k: report(earlier, final, k) for k in forecast.LEARNERS}
        require(primary == archive.read(source / (TAG + ".json")), "changed primary")
        result = {
            k: search_result(earlier, new, final, k, primary[k])
            for k in forecast.LEARNERS
        }
        study.dump(out / (tag + ".json"), result)
        return
    result = {k: report(earlier, new, k) for k in forecast.LEARNERS}
    study.dump(out / (TAG + ".json"), result)
    illustrate(source).save(out / "texture-pairs.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    p.add_argument("--initial", action="store_true", help="Use the starting bank")
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        if args.shard is None:
            p.error("need --shard")
        fit(args.out, args.source, args.shard, initial=args.initial)
    else:
        evaluate(args.out, args.source, args.parts, initial=args.initial)
