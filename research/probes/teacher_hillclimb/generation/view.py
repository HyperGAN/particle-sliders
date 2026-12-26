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
from . import factorial, middle_game, stock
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


def measurements(source):
    # Identify each held-out drawing by its actual saved feature products.
    lookup = {
        pixels.scene(2, f, i)[0].tobytes(): i for f in range(4) for i in range(96)
    }
    require(len(lookup) == 384, "ambiguous drawing")
    tests = {}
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
                "price": int(fee["renders"]),
                "teachers": count,
                "stock": record(task, w, game, "stock", head),
                "fast": record(task, fast, cheap, "fast", head),
            }
    require(list(tests) == [seed for _, _, seed in g.tasks()], "missing requests")
    for seed, t in tests.items():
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
    (args.out / "budget.svg").write_text(chart(records))
