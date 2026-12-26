"""Self-contained 1× outcomes and a dial for each matched synthetic drawing."""

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

from .. import pixels
from ..archive import require
from ..policy import COUNT
from . import consensus_game as g
from . import factorial, menu, middle_game, stock
from .simulate import DATA

ARMS = (
    "balanced",
    "agreement",
    "minimum",
    "pooled",
    "common",
    "middle",
    "full_common",
    "clean",
)
BOTH = ("agreement", "common", "middle", "full_common", "minimum")
EXTRA = factorial.ARMS[:-1]
ROOT = Path(__file__).parent


def preview(w):
    """Use single precision only for the display. Report full-precision stored scores."""
    if w is None:
        return None
    small = np.asarray(w, dtype="<f4")
    require(small.shape == (13, 3) and np.isfinite(small).all(), "invalid preview")
    return base64.b64encode(small.tobytes()).decode("ascii")


def settings():
    return {
        "starts": [[pixels.parameters(0, f, j) for j in range(96)] for f in range(4)],
        "params": [[pixels.parameters(2, f, j) for j in range(96)] for f in range(4)],
        "goals": {e: pixels.filters(e)[0].ravel().tolist() for e in pixels.EFFECTS},
    }


def record(t, w, receipt, method, head):
    values = stock.metrics(t, w)
    require(
        receipt["learner"] == method
        and [receipt[k] for k in stock.HEAD] == list(map(str, head))
        and int(receipt["nominal"]) == values[3]
        and int(receipt["raw_scenes"]) == values[6],
        "display score differs from the saved result",
    )
    mask = None
    if w is not None:
        goal = pixels.filters(t.effect)[0]
        hits = pixels.passing(*pixels.readings(t.test, w, goal))
        require(hits.shape == (64,) and hits.sum() == values[6], "wrong scene count")
        # One bit per drawing, in display order. Omit uniform masks.
        if 0 < values[6] < 64:
            mask = base64.b64encode(np.packbits(hits).tobytes()).decode("ascii")
    result = {"ok": values[3], "n": values[6], "w": preview(w)}
    if mask:
        result["mask"] = mask
    return result


SHARED = {"full_common", "common", "middle", "random_median", "pooled"}


def inputs(test, task, head, scenes, coef, choices):
    """Join each constructed target to the observed pair with its selection receipt."""
    _, _, seed, name, count, digest = head
    if name == "clean":
        return {}
    require(len(scenes) == len(coef) == count, "different number of teachers")
    shared = name.removeprefix("coarse_") in SHARED
    if not shared:
        # A raw filter identifies exactly one of the six edits on this scene.
        # Keep only purchased, selected pairs. No held-out images enter selection.
        chosen = []
        for i, w in zip(scenes, coef, strict=True):
            same = np.flatnonzero((task.coef[i] == w).all(axis=(1, 2)))
            require(len(same) == 1 and task.menu.valid[i, same[0]], "unmatched teacher")
            k = int(same[0])
            key = int(i) * menu.ACTIONS + k
            item = {
                "frame": int(task.menu.frame[i]),
                "image": int(task.indices[i]),
                "grade": int(2 * task.menu.review[i, k]),
                "coarse": int(np.digitize(task.menu.on[i, k], [0.23, 0.75])),
                "match": round(float(task.menu.matched[i, k]), 4),
                "w": preview(w),
            }
            require(test["pairs"].setdefault(key, item) == item, "different paid pair")
            chosen.append(key)
        require(
            choices.setdefault((seed, digest), chosen) == chosen, "different choices"
        )
    elif count == COUNT:
        require(np.all(coef == coef[0]), "expected one common teaching filter")
    return {
        "receipt": (seed, digest),
        "starts": scenes.tolist(),
        "target": preview(coef[0]) if shared and count == COUNT else None,
    }


def connect(test, choices):
    """Some shared targets are visited before their corresponding direct arm."""
    for name, arm in test["arms"].items():
        if name != "clean":
            receipt = arm.pop("receipt")
            require(receipt in choices, "missing observed training pairs")
            ids = choices[receipt]
            require(
                arm.pop("starts") == [i // menu.ACTIONS for i in ids],
                "changed teacher order",
            )
            arm["selected"] = ids


def measurements(source):
    # Identify each held-out drawing by its actual saved feature products.
    lookup = {
        pixels.scene(2, f, i)[0].tobytes(): i for f in range(4) for i in range(96)
    }
    require(len(lookup) == 384, "ambiguous drawing")
    tests, choices = {}, {}
    for name, panel in (
        (g.TRIALS, g.panel),
        (middle_game.TRIALS, middle_game.panel),
        (factorial.TAG, factorial.panel),
    ):
        saved = stock.read_exports(source, False, name)
        with (source / f"{name}.csv").open() as file:
            rows = list(csv.DictReader(file))
        cost_file = factorial.PLAN if name == factorial.TAG else f"{name}-cost.csv"
        with (source / cost_file).open() as file:
            fees = [
                r
                for r in csv.DictReader(file)
                if name != factorial.TAG or r["arm"].removeprefix("coarse_") in EXTRA
            ]
        require(len(rows) == len(saved) * 2, "unpaired outcomes")
        pairs = zip(
            panel(),
            saved,
            fees,
            rows[: len(saved)],
            rows[len(saved) :],
            strict=True,
        )
        for (task, head, scenes, coef), exported, fee, game, cheap in pairs:
            c, e, seed, arm, count, _ = head
            if seed not in tests:
                ids = [lookup[gram.tobytes()] for gram in task.test]
                require(
                    all(
                        np.array_equal(pixels.scene(2, i // 16, k)[0], task.test[i])
                        for i, k in enumerate(ids)
                    ),
                    "wrong preview drawing",
                )
                tests[seed] = {
                    "seed": seed,
                    "effect": e,
                    "cell": c,
                    "ids": ids,
                    "arms": {},
                    "pairs": {},
                }
            require(
                exported[: len(head)] == list(map(str, head))
                and [fee[k] for k in g.LEDGER[:4]] == list(map(str, head[:4]))
                and arm not in tests[seed]["arms"],
                "different purchase or fit",
            )
            raw = exported[len(head) :]
            if count < COUNT:
                require(not any(raw), "incomplete preview")
                w = fast = None
            else:
                w = np.array(raw, dtype=float).reshape(13, 3)
                fast = pixels.fit(task.gram[scenes], coef)
            tests[seed]["arms"][arm] = {
                **inputs(tests[seed], task, head, scenes, coef, choices),
                "price": int(fee["renders"]),
                "teachers": count,
                "stock": record(task, w, game, "stock", head),
                "fast": record(task, fast, cheap, "fast", head),
            }
    require(list(tests) == [seed for _, _, seed in g.tasks()], "missing requests")
    for seed, t in tests.items():
        connect(t, choices)
        names = {*ARMS, *EXTRA}
        if seed % 1000 < g.N // 2:
            names.update("coarse_" + k for k in (*BOTH, *EXTRA))
        require(t["arms"].keys() == names, "changed controls")
        for prefix in ("", "coarse_"):
            if prefix + "middle" in names:
                prices = {t["arms"][prefix + arm]["price"] for arm in factorial.ARMS}
                require(len(prices) == 1, "unequal cost in matched comparison")
    return {**settings(), "tests": list(tests.values())}


def chart(data):
    """A static, non-scripted table for the report on GitHub."""
    tests = data["tests"]
    subset = [t for t in tests if "coarse_agreement" in t["arms"]]
    require(len(tests) == 160 and len(subset) == 80, "incomplete price table")
    names = {
        "minimum": "Minimum · direct",
        "common": "Minimum · median",
        "middle": "Ten retries · median",
        "agreement": "Full · direct",
        "full_common": "Full · median",
    }
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="462" viewBox="0 0 1100 462" role="img" aria-labelledby="title desc">',
        '<title id="title">Working sliders by render cost at raw strength</title>',
        '<desc id="desc">Five collection plans evaluated on the same 160 synthetic requests, with a second reading on a subset of 80.</desc>',
        '<rect width="1100" height="462" rx="12" fill="#f6f8f5"/>',
        '<g font-family="system-ui, sans-serif" fill="#142728" style="font-variant-numeric: tabular-nums">',
    ]

    def label(x, y, s, *, size=18, weight=480, align="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}">{s}</text>'
        )

    label(24, 43, "First fits that work at 1×", size=29, weight=700)
    label(
        24, 73, "Each plan starts with 32 neutral scenes and selects up to 16 teachers."
    )
    label(24, 135, "Plan and target", weight=650)
    label(346, 135, "Renders", weight=650, align="end")
    groups = (("", tests), ("coarse_", subset))
    for (prefix, items), x in zip(groups, (535, 894), strict=True):
        label(
            x,
            106,
            ("Coarse" if prefix else "Targeted") + f" review · {len(items)} draws",
            weight=650,
            align="middle",
        )
        label(x - 87, 135, "Game", align="middle")
        label(x + 87, 135, "Fast", align="middle")
    for i, (arm, name) in enumerate(names.items()):
        y = 150 + 50 * i
        parts.append(f'<rect x="14" y="{y}" width="1072" height="48" fill="#ffffff"/>')
        label(24, y + 31, name, weight=600)
        price = np.mean([t["arms"][arm]["price"] for t in tests])
        label(346, y + 31, f"{price:.2f}", align="end")
        for (prefix, items), x in zip(groups, (535, 894), strict=True):
            for method, color, dx in (
                ("stock", "#bce6d6", -87),
                ("fast", "#cde0f9", 87),
            ):
                wins = sum(t["arms"][prefix + arm][method]["ok"] for t in items)
                width = 160 * wins / len(items)
                for w, fill in ((160, "#edf1ef"), (width, color)):
                    parts.append(
                        f'<rect x="{x + dx - 80}" y="{y + 8}" width="{w:g}" height="32" rx="3" fill="{fill}"/>'
                    )
                label(
                    x + dx + 66, y + 31, f"{wins}/{len(items)}", align="end", weight=650
                )
    label(
        24,
        436,
        "Renders average all 160 draws. Coarse review reuses eight draws per condition and edit.",
        size=17,
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


def illustration(data):
    """Show the largest target adjustment on the first collection of each edit."""
    from PIL import Image, ImageDraw, ImageFont

    side = 192
    page = Image.new("RGB", (1266, 534), "#eff4f2")
    draw = ImageDraw.Draw(page)
    heading = ImageFont.load_default(size=23)
    small = ImageFont.load_default(size=18)
    for column, title in enumerate(
        (
            "OFF",
            "Paid edit",
            "Training target",
            "Desired edit",
            "Error before",
            "Error after",
        )
    ):
        draw.text(
            (114 + 207 * column, 28), title, fill="#142728", font=heading, anchor="mm"
        )

    def unpack(value):
        return (
            np.frombuffer(base64.b64decode(value, validate=True), dtype="<f4")
            .reshape(13, 3)
            .astype(float)
        )

    for row, e in enumerate(pixels.EFFECTS):
        t = next(t for t in data["tests"] if t["effect"] == e)
        plan = t["arms"]["middle"]
        require(len(plan["selected"]) == COUNT and plan["target"], "missing example")
        shared = unpack(plan["target"])

        def example(code, t=t, shared=shared):
            pair = t["pairs"][code]
            gray, x = pixels.drawing(0, pair["frame"], pair["image"])
            paid = x @ unpack(pair["w"])
            target = x @ shared
            return np.sum((paid - target) ** 2), gray, x, paid, target

        pos, (_, gray, x, paid, target) = max(
            enumerate(map(example, plan["selected"]), 1), key=lambda v: v[1][0]
        )
        goal = x @ pixels.filters(e)[0]
        a, b = np.abs(paid - goal), np.abs(target - goal)
        values = (gray, gray + paid, gray + target, gray + goal, 4 * a, 4 * b)
        labels = (
            "Outlines" if e == "prismatic" else "Cyanotype",
            f"Example {pos} of 16",
            "Median",
            "For scoring only",
            *(
                f"{100 * np.linalg.norm(err) / np.linalg.norm(goal):.1f}% relative error"
                for err in (a, b)
            ),
        )
        top = 53 + 238 * row
        for j, (rgb, note) in enumerate(zip(values, labels, strict=True)):
            codes = np.rint(
                255 * np.clip(np.broadcast_to(rgb, paid.shape), 0, 1)
            ).astype("uint8")
            image = Image.fromarray(codes.reshape(64, 64, 3))
            left = 18 + 207 * j
            page.paste(
                image.resize((side, side), Image.Resampling.NEAREST), (left, top)
            )
            draw.text(
                (left + side // 2, top + 212),
                note,
                fill="#244844",
                font=small,
                anchor="mm",
            )
    return page


def export(out, data):
    # Reuse the original 64 × 64 renderer so the two visual studies stay aligned.
    old = (ROOT.parent / "viewer.html").read_text()
    functions = old[old.index("function drawing(") : old.index("function score(")]
    template = (ROOT / "budget.html").read_text()
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    require(
        "<" not in payload
        and template.count("__DATA__") == template.count("__DRAW__") == 1,
        "unsafe display data",
    )
    page = template.replace("__DRAW__", functions).replace("__DATA__", payload)
    (out / "budget.html").write_text(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    records = measurements(args.source)
    export(args.out, records)
    illustration(records).save(args.out / "teachers.png")
    (args.out / "budget.svg").write_text(chart(records))
