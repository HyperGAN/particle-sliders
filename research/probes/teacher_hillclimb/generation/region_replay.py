"""Replay acquisition with the original neutrals or view four fits on a common input."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import archive, pixels, study
from ..archive import require
from . import (
    collect,
    geometry,
    quantized,
    region,
    render,
    simulate,
    stock,
    stream,
    votes,
)
from . import region_game as game


def purchase(t, frames, mask, record, target):
    arm = record["arm"]
    mode = arm if arm in ("coarse", "shuffle") else "targeted"
    view = region.seen(t, mask, mode)
    history = []
    started = []

    def start(i):
        require(i == len(started) < len(mask), "unexpected start")
        started.append(i)
        return collect.Neutral(view.frame[i], 0.0, 0, frames[i])

    def edit(i, k):
        require(
            i in started and mask[i, k] and (i, k) not in history, "unexpected edit"
        )
        history.append((i, k))
        if not view.valid[i, k]:
            return None
        return collect.Edit(
            view.on[i, k],
            int(2 * view.review[i, k]),
            view.quality[i, k],
            view.matched[i, k],
            frames[i] @ t.coef[i, k],
        )

    def ids(pairs):
        return game.encode(i * mask.shape[1] + k for i, k in pairs)

    run = stream.run(
        start,
        edit,
        seed=t.seed,
        prefer_review=arm != "top",
        scale_on_direction=arm not in ("top", "prefer"),
    )
    require(
        run.renders == int(record["renders"])
        and run.starts == len(started) == int(record["starts"])
        and run.bought == tuple(history)
        and ids(sorted(history)) == record["paid"]
        and ids(run.chosen) == record["selected"]
        and ids(run.direction) == record["direction"]
        and run.limited == bool(int(record["limited"])),
        "different purchases through the public interface",
    )
    if target is None:
        require(run.common is None, "unexpected fit")
        return 0.0
    error = float(np.max(np.abs(run.common - target)))
    require(error < 1.0e-9, "different estimate from full pixels")
    return error


def verify(source, cache):
    bank = region.photos(source)
    require(
        region.extract(cache) == archive.read(source / region.SOURCE),
        "different photographic inputs",
    )
    fields = np.stack(
        [geometry.features(render.load(cache, i)) for i in render.FOLDS["confirmation"]]
    )
    rows = iter(game.checked(source))
    errors = []
    for c, e, seed in game.tasks():
        t = region.draw(bank, c, e, seed)
        mask = stream.purchase(t, t.menu, 24)
        frames = fields[t.indices]
        for arm in region.ARMS:
            (_, head, _, target), record, _ = next(rows)
            require(head[:4] == [c, e, seed, arm], "different request")
            if arm not in ("clean", "all"):
                errors.append(purchase(t, frames, mask, record, target))
    require(next(rows, None) is None and len(errors) == 800, "missing callback check")
    return {"collections": len(errors), "max_abs": max(errors)}


METHODS = ("top", "six", "shuffle")


def examples(source, condition, index):
    """Take the same zero-based draw in each cell. Verify its two-bank scores."""
    scores = votes.records(source / "region.csv", [*stock.HEAD, *game.METRICS])
    weights = stock.read_exports(source, False, game.TAG)
    bank = game.heldout(source)
    desired = [
        (e, seed)
        for c, e, seed in game.tasks()
        if c == condition and seed % 1000 == index
    ]
    selected = {}
    for row, record in zip(weights, scores, strict=True):
        c, e, seed, arm, count, _ = head = row[: len(stock.HEAD)]
        require(head == record[: len(head)], "different request")
        if c != condition or (e, int(seed)) not in desired or arm not in METHODS:
            continue
        require((e, arm) not in selected, "duplicate fit")
        w = None
        if int(count) == 16:
            w = np.asarray(row[len(head) :], dtype=float).reshape(13, 3)
            require(np.isfinite(w).all(), "nonfinite fit")
        else:
            require(not any(row[len(head) :]), "unexpected fit")
        result = game.score((region.drawings(int(seed)), bank), e, w)
        require(list(map(str, result)) == record[len(head) :], "different score")
        selected[e, arm] = (w, result)
    require(
        len(selected) == len(region.EFFECTS) * len(METHODS), "incomplete illustration"
    )
    return [(e, seed, [selected[e, k] for k in METHODS]) for e, seed in desired]


def illustration(rows, condition):
    out = Image.new("RGB", (1120, 1100), "#f5f5ef")
    draw = ImageDraw.Draw(out)
    ink = "#142728"
    green = "#006450"
    red = "#a2381d"
    fonts = {i: ImageFont.load_default(size=i) for i in (17, 18, 20, 22, 29)}

    def text(x, y, s, size=18, *, color=ink, center=False):
        draw.text(
            (x, y), s, font=fonts[size], fill=color, anchor="mm" if center else "lm"
        )

    gray, x = pixels.drawing(2, 1, 0)

    def put(left, top, w):
        rgb = gray + x @ w
        tile = Image.fromarray(
            quantized.displayed(rgb).astype("uint8").reshape(64, 64, 3)
        )
        out.paste(tile.resize((192, 192), Image.Resampling.NEAREST), (left, top))

    text(24, 32, "Where did the color land?", 29)
    ratio = "one third" if condition == "rare" else "two thirds"
    text(
        24,
        70,
        f"On average, {ratio} of the proposals put the color in the requested area.",
        20,
    )
    for i, title in enumerate(
        ["Desired", "Top six", "Reviewed six", "Shuffled reviews"]
    ):
        text(319 + i * 226, 119, title, 22, center=True, color=green if i == 2 else ink)
    for j, (effect, seed, items) in enumerate(rows):
        y = 146 + j * 234
        draw.line((24, y - 8, 1096, y - 8), fill="#c6d2ca", width=2)
        name = ("Interior", "Rim", "Displaced copy", "Background")[j]
        text(24, y + 78, name, 22)
        text(24, y + 111, f"Request {seed}", 17)
        put(223, y, region.goal(effect))
        for i, (w, score) in enumerate(items):
            left = 449 + 226 * i
            if w is None:
                label, color = "Short set", ink
            else:
                put(left, y, w)
                if score[3]:
                    label, color = "Wrong area", red
                elif score[2]:
                    label, color = "Both passed", green
                else:
                    label, color = "Miss", ink
            text(left + 96, y + 208, label, 18, center=True, color=color)
    text(
        24,
        1080,
        "Each image uses the same drawing. Labels use all 64 drawings and 64 photographic inputs.",
        18,
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument(
        "--cache",
        type=Path,
        help="replay purchases from the cached neutrals instead of drawing the comparison",
    )
    p.add_argument("--condition", choices=tuple(region.PROBABILITY), default="rare")
    p.add_argument("--index", type=int, choices=range(region.N), default=0)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.cache is not None:
        study.dump(args.out / "region-callbacks.json", verify(args.source, args.cache))
    else:
        samples = examples(args.source, args.condition, args.index)
        illustration(samples, args.condition).save(args.out / "regions.png")
