"""Inspect all 16 purchased pairs on a specific early collection and its two game fits."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import pixels
from ..archive import require
from . import breadth, menu, quantized, simulate, stock, votes
from . import stream_game as sg


def example(source, seed=None, effect="prismatic"):
    """Show the first drawing-bank win for the effect or its first request if none."""
    methods = ("stopped_all", "stopped")
    records = votes.records(source / (sg.TAG + ".csv"), stock.columns(True))
    results = {
        (int(r[3]), r[4]): int(r[stock.OUTCOMES.index("nominal")])
        for r in records
        if r[0] == "stock" and r[4] in methods
    }
    if seed is None:
        proposals = [i for _, name, i in sg.tasks() if name == effect]
        require(bool(proposals), "unknown effect")
        seed = next(
            (i for i in proposals if [results[i, k] for k in methods] == [0, 1]),
            proposals[0],
        )
    require((seed, methods[0]) in results, "unknown request")
    shard = next(
        i for i in range(stock.SHARDS) if any(key[2] == seed for key in sg.tasks(i))
    )
    ledger = []
    saved = [r for r in stock.read_exports(source, False, sg.TAG) if int(r[2]) == seed]
    jobs = (r for r in sg.panel(shard, source=source, ledger=ledger) if r[1][2] == seed)
    fits = {}
    for task, h, w in stock.fitted(saved, jobs):
        if h[3] in methods:
            require(w["stock"] is not None, "short collection")
            fits[h[3]] = w["stock"]
    receipts = {r["arm"]: r for r in ledger if int(r["seed"]) == seed}
    require(
        len(fits) == 2
        and receipts[methods[0]]["selection_sha256"]
        == receipts[methods[1]]["selection_sha256"],
        "different purchases",
    )
    ids, selected = (
        [int(i) for i in receipts[k]["direction"].split()] for k in methods
    )
    require(
        len(ids) == 16 and len(set(selected)) == 6 and set(selected) <= set(ids),
        "invalid set",
    )
    eligible = next(r for r in sg.tasks() if r[2] == seed)
    task = simulate.draw(eligible[1], eligible[0], seed, n=breadth.STREAM)
    goal = pixels.filters(task.effect)[0]
    measured = [pixels.readings(task.test, fits[k], goal) for k in methods]
    passing = [pixels.passing(*r) for r in measured]
    require(
        [int(simulate.works(t)) for t in passing]
        == [results[seed, k] for k in methods],
        "different scores",
    )
    j = next(iter(np.flatnonzero(passing[0] != passing[1])), 0)
    return (
        task,
        ids,
        selected,
        [fits[k] for k in methods],
        int(receipts["stopped"]["renders"]),
        measured,
        passing,
        int(j),
    )


def illustration(sample):
    t, ids, selected, weights, cost, measured, passing, j = sample
    out = Image.new("RGB", (1264, 690), "#f5f5ef")
    draw = ImageDraw.Draw(out)
    ink = "#142728"
    green = "#036654"
    fonts = {i: ImageFont.load_default(size=i) for i in (16, 18, 20, 21, 28)}

    def text(x, y, s, size=18, *, center=False, color=ink):
        draw.text(
            (x, y), s, font=fonts[size], fill=color, anchor="mm" if center else "lm"
        )

    def put(rgb, x, y, size):
        codes = quantized.displayed(rgb).astype("uint8").reshape(64, 64, 3)
        tile = Image.fromarray(codes)
        out.paste(tile.resize((size, size), Image.Resampling.NEAREST), (x, y))

    text(23, 30, "Which six pairs defined the edit?", 28)
    text(790, 30, f"Request {t.seed}    /    {cost} renders    /    {t.effect}", 18)
    text(
        23,
        66,
        "Each pair shows OFF and the purchased edit. All 16 set the strength. The six marked pairs also set the direction.",
        20,
    )
    for i, key in enumerate(ids):
        x, y = 23 + 153 * (i % 8), 100 + 108 * (i // 8)
        scene, action = divmod(key, menu.ACTIONS)
        gray, features = pixels.drawing(0, t.menu.frame[scene], t.indices[scene])
        chosen = key in selected
        if chosen:
            draw.rounded_rectangle(
                (x - 6, y - 6, x + 138, y + 91), radius=6, fill=green
            )
        put(np.repeat(gray, 3, axis=1), x, y, 64)
        put(gray + features @ t.coef[scene, action], x + 68, y, 64)
        label = f"{i + 1:02}   Direction" if chosen else f"{i + 1:02}"
        text(x + 66, y + 78, label, 16, center=True, color="white" if chosen else ink)

    draw.line((23, 315, 1238, 315), fill="#bdd0c7", width=2)
    text(23, 343, "One test drawing after training", 21)
    text(
        455,
        343,
        f"Passing drawings at 1x     All 16   {passing[0].sum()}/64      Top six   {passing[1].sum()}/64",
        20,
        color=green,
    )
    gray, x = pixels.drawing(2, *quantized.indices(t.seed)[j])
    require(np.array_equal(x.T @ x, t.test[j]), "different illustration")
    exact = x @ pixels.filters(t.effect)[0]
    a, b = [x @ w for w in weights]
    values = [
        np.repeat(gray, 3, axis=1),
        gray + exact,
        gray + a,
        gray + b,
        4 * abs(a - exact),
        4 * abs(b - exact),
    ]
    notes = [f"Drawing {j + 1} of 64", "For scoring only"]
    for (dose, spill), yes in zip(measured, passing, strict=True):
        notes.append(f"{100 * dose[j]:.0f}% dose   /   {'pass' if yes[j] else 'miss'}")
    notes.extend(f"{100 * spill[j]:.1f}% unwanted" for _, spill in measured)
    labels = ["OFF", "Desired", "All 16", "Top six", "All 16 error", "Top six error"]
    for i, (heading, rgb, note) in enumerate(zip(labels, values, notes, strict=True)):
        left = 18 + i * 207
        text(left + 96, 384, heading, 20, center=True)
        put(rgb, left, 408, 192)
        text(left + 96, 621, note, 18, center=True)
    text(
        23,
        663,
        "Error images show the absolute RGB difference from the desired edit, enlarged fourfold. Unwanted change excludes dose error.",
        18,
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    sample = example(args.source, args.seed)
    illustration(sample).save(args.out / "direction.png")
    print(f"Request {sample[0].seed}, drawing {sample[-1] + 1}")
    if args.seed is None:
        sample = example(args.source, effect="cyanotype")
        illustration(sample).save(args.out / "direction-cyanotype.png")
        print(f"Request {sample[0].seed}, drawing {sample[-1] + 1}")
