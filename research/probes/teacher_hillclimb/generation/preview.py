"""Compare two location estimates on one drawing before learning either one."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import archive, pixels
from ..archive import require
from . import color, modes, reconsider, recovery_game, region, simulate, stream, votes

INDEX = "preview-index.csv"
ANSWERS = "preview-votes.csv"
FROZEN = "ce6e8f981c8090c32da825c22ac22240c611e1d53bfb55c99da6a95f2f8ad0fa"
HEAD = ("reader", "id", "type", "seed", "effect", "frame", "drawing", "left", "rgb")
LABELS = ("id", "request", "choice")
HEADER = ("reader", "id", "rgb", "choice")
OPTIONS = ("left", "right", "tie", "unreadable")
DESCRIPTIONS = {
    "interior": "Amber inside the bright shape, leaving its thin rim alone",
    "rim": "Amber just on the thin rim of the bright shape",
    "displaced": "Green in a shifted copy just outside the bright shape",
    "background": "Green across the dark background except the shifted copy",
}
RANDOM = 2315900


def signature(w):
    return archive.digest(w.astype("<f8").tobytes())


def alternatives(table, paid, gram, products, rule):
    """Return both filters in stable order, without access to a location reviewer."""
    blank = replace(table, review=np.zeros_like(table.review))
    # The survey requires a callback. Discard both its votes and its winner.
    s = modes.survey(
        blank, paid, gram, products, lambda *_: False, protect_minority=True
    )
    require(len(s.answers) > 0, "two distinct groups are required")
    membership, _ = modes.split(s.gram, s.cross)
    maps = tuple(
        replace(s, preferred=np.flatnonzero(membership == i)).estimate(rule)[1]
        for i in (0, 1)
    )
    require(not np.array_equal(*maps), "identical proposals")
    return sorted(maps, key=signature)


def cards(source):
    """Derive each display before checking identities against the existing plans."""
    bank, rule = region.photos(source), modes.locked(source)
    path = source / reconsider.PLAN
    require(archive.digest(path.read_bytes()) == reconsider.FROZEN, "changed plan")
    old = reconsider.first_plans(source)
    target = recovery_game.COLUMNS.index("targets_sha256")
    rng = np.random.default_rng(RANDOM)
    visits = votes.records(path, reconsider.COLUMNS)
    for row, (tag, c, e, seed, arm) in zip(visits, reconsider.tasks(), strict=True):
        t = region.draw(bank, c, e, seed)
        paid = stream.purchase(t, t.menu, 24)
        ii, kk = np.nonzero(paid & t.menu.valid[: len(paid)])
        products = dict(
            zip(zip(ii, kk, strict=True), t.gram[ii] @ t.coef[ii, kk], strict=True)
        )
        pair = alternatives(t.menu, paid, t.gram, products, rule)
        known = dict(zip(reconsider.COLUMNS, row, strict=True))
        expected = (old[seed, arm][target], known["targets_sha256"])
        require(
            known["study"] == tag
            and int(known["seed"]) == seed
            and sorted(expected) == list(map(signature, pair)),
            "different estimates",
        )
        position = expected.index(signature(pair[0]))
        yield "paid", seed, e, drawing(rng), pair, position
    for e in region.EFFECTS:
        for k in range(4):
            x, y = region.goal(e), region.goal(region.other(e))
            yield "exact", k, e, drawing(rng), (x, y), 0
            w = (x, y)[k % 2]
            yield "same", k, e, drawing(rng), (w, w), 0


def drawing(rng):
    return int(rng.integers(4)), int(rng.integers(96))


def display(frame, index, w1, w2):
    """Return the OFF, left and right preview as a single RGB array."""
    off, features = pixels.drawing(0, frame, index)
    outputs = [np.repeat(off, 3, axis=1), off + features @ w1, off + features @ w2]
    panel = np.concatenate([x.reshape(64, 64, 3) for x in outputs], axis=1)
    require(np.isfinite(panel).all(), "invalid image")
    return color.codes(panel).astype(np.uint8).repeat(3, 0).repeat(3, 1)


def layouts(source):
    items = list(cards(source))
    for j, reader in enumerate(votes.READERS):
        rng = np.random.default_rng(RANDOM + j + 1)
        for n, i in enumerate(rng.permutation(len(items)), 1):
            kind, seed, effect, xy, pair, first = items[i]
            flip = int(rng.integers(2))
            rgb = display(*xy, pair[flip], pair[1 - flip])
            digest = archive.digest(rgb.tobytes())
            row = (reader, f"{n:03}", kind, seed, effect, *xy, first ^ flip, digest)
            yield row, rgb


def write(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def prepare(out, source, packs=None):
    """The index can be reproduced using just NumPy and stored statistics."""
    if packs is not None:
        from PIL import Image

        for reader in votes.READERS:
            (packs / reader).mkdir(parents=True, exist_ok=False)
    rows = []
    for row, rgb in layouts(source):
        rows.append(row)
        if packs is not None:
            Image.fromarray(rgb).save(packs / row[0] / (row[1] + ".png"))
    write(out / INDEX, HEAD, rows)
    if packs is not None:
        for reader in votes.READERS:
            labels = [(r[1], DESCRIPTIONS[r[4]], "") for r in rows if r[0] == reader]
            write(packs / reader / "ratings.csv", LABELS, labels)


def index(source):
    path = source / INDEX
    require(archive.digest(path.read_bytes()) == FROZEN, "different panels")
    return list(votes.records(path, HEAD))


def examples(out, source):
    """The first rare proposal set for each request, in reader A's order of sides."""
    from PIL import Image, ImageDraw, ImageFont

    rare = {}
    for _, condition, effect, seed, _ in reconsider.tasks():
        if condition == "rare":
            rare.setdefault(effect, seed)
    image = Image.new("RGB", (644, 1120), "#f4f4ed")
    ink = "#162a2c"
    teal = "#006351"
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default
    draw.text(
        (24, 18),
        "Which version puts the color in the right place?",
        fill=ink,
        font=font(size=26),
    )
    seen = set()
    for (row, rgb), old in zip(layouts(source), index(source), strict=True):
        require(list(map(str, row)) == old, "changed preview")
        reader, _, kind, seed, effect = row[:5]
        if reader != "a" or kind != "paid" or seed != rare[effect]:
            continue
        y = 72 + 262 * region.EFFECTS.index(effect)
        draw.text((24, y), DESCRIPTIONS[effect], fill=teal, font=font(size=20))
        for k, title in enumerate(("Original", "Left option", "Right option")):
            x = 24 + k * 202
            draw.text(
                (x + 96, y + 39), title, anchor="mm", fill=ink, font=font(size=17)
            )
            image.paste(Image.fromarray(rgb[:, k * 192 : (k + 1) * 192]), (x, y + 56))
        seen.add(effect)
    require(seen == set(region.EFFECTS), "incomplete examples")
    image.save(out / "preview.png")


def collect(out, source, packs):
    from PIL import Image

    rows = index(source)
    answers = []
    for reader in votes.READERS:
        directory = packs / reader
        labels = votes.records(directory / "ratings.csv", LABELS)
        selected = [r for r in rows if r[0] == reader]
        for (key, name, choice), row in zip(labels, selected, strict=True):
            require(
                key == row[1] and name == DESCRIPTIONS[row[4]] and choice in OPTIONS,
                "wrong question, order or answer",
            )
            with Image.open(directory / (key + ".png")) as im:
                require(
                    im.size == (576, 192)
                    and im.mode == "RGB"
                    and archive.digest(im.tobytes()) == row[-1],
                    "changed image",
                )
            answers.append((reader, key, row[-1], choice))
    write(out / ANSWERS, HEADER, answers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "collect", "examples"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--packs", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "prepare":
        prepare(a.out, a.source, a.packs)
    elif a.stage == "examples":
        examples(a.out, a.source)
    elif a.packs is None:
        p.error("collect needs --packs")
    else:
        collect(a.out, a.source, a.packs)
