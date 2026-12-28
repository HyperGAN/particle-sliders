"""Map the ten matched cells to paired outcomes and pre-training forecasts."""

import argparse
from pathlib import Path

import numpy as np

from ..archive import require
from . import amplitude, simulate, stock, strength_forecast, votes

CONDITIONS = {
    "scarce": "Limited options",
    "unmasked": "No extra mask",
    "weak": "Weak ordering",
    "null": "No ordering",
    "reversal": "Order switches",
}


def results(source):
    strength_forecast.verified(source)
    rows = list(
        votes.records(source / strength_forecast.FILE, strength_forecast.HEADER)
    )
    predictions, _ = strength_forecast.arrange(rows)
    log = {}
    for r in votes.records(source / "amplitude.csv", stock.columns(True)):
        if r[0] != "stock" or r[4] not in strength_forecast.ARMS:
            continue
        key = tuple(r[1:7])
        require(key not in log, "duplicate game score")
        log[key] = int(r[stock.OUTCOMES.index("nominal")])
    games = {tuple(r[:4]): log.pop(tuple(r[:6])) for r in rows}
    require(not log, "extra scores")
    paired = np.array(
        [
            [games[c, e, str(seed), a] for c, e, seed in amplitude.tasks()]
            for a in strength_forecast.ARMS
        ]
    )
    return paired, predictions[..., 2]


def chart(actual, predicted):
    require(
        actual.shape == predicted.shape == (2, 320)
        and np.isin(actual, [0, 1]).all()
        and ((predicted >= 0) & (predicted <= 1)).all(),
        "need two complete readings of the panel",
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="744" viewBox="0 0 1160 744" role="img" aria-labelledby="title desc">',
        '<title id="title">Changing from the median to the upper quartile target strength</title>',
        '<desc id="desc">Each row shows 32 paired requests. A plus is a win for the stronger target. A minus is a loss. Forecasts use matched errors. Gains are in percentage points.</desc>',
        '<rect width="1160" height="744" rx="16" fill="#f6f8f5"/>',
        '<g font-family="system-ui, sans-serif" fill="#142728" style="font-variant-numeric:tabular-nums">',
    ]

    def label(x, y, body, size=19, weight=500, end=False):
        anchor = "end" if end else "start"
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{body}</text>'
        )

    def mark(x, y, before, after):
        if before == after:
            fill = "#91aaa5" if before else "#fff"
            out.append(
                f'<circle cx="{x}" cy="{y}" r="4.6" stroke="#79918d" fill="{fill}"/>'
            )
        else:
            fill = "#006755" if after else "#b84424"
            extra = " M0 -4 V4" if after else ""
            out.append(
                f'<g transform="translate({x} {y})"><rect x="-7" y="-7" width="14" height="14" rx="3" fill="{fill}"/><path d="M-4 0 H4{extra}" stroke="white" stroke-width="2.1"/></g>'
            )

    def stats(y, current, expected, weight=550):
        upper, median = current
        for x, n in ((792, median.sum()), (895, upper.sum())):
            label(x, y, n, 20, weight, True)
        for x, diff in ((1014, expected[0] - expected[1]), (1126, upper - median)):
            label(x, y, f"{100 * diff.mean():+.1f}", 20, weight, True)

    label(32, 49, "What changed with stronger teachers?", 32, 700)
    label(
        32,
        83,
        "Same examples and training seeds  ·  Ten retries  ·  320 targeted requests  ·  ParticleGAN 0.20.1 at 1×",
    )
    for x, before, after, name in (
        (40, 0, 1, "Recovered"),
        (208, 1, 0, "Lost"),
        (322, 1, 1, "Both passed"),
        (507, 0, 0, "Both missed"),
    ):
        mark(x, 121, before, after)
        label(x + 18, 127, name, 18)
    label(715, 122, "First fits that worked", 17, 650)
    label(977, 122, "Gain in points", 17, 650)
    for x, name in (
        (792, "Median"),
        (895, "Upper"),
        (1014, "Forecast"),
        (1126, "Game"),
    ):
        label(x, 153, name, 18, 650, True)
    for j, e in enumerate(("prismatic", "cyanotype")):
        y = 157 + 226 * j
        label(32, y, ("Colored outlines", "Cyanotypes")[j], 21, 700)
        for row, (key, name) in enumerate(CONDITIONS.items()):
            r = y + 36 + 36 * row
            index = stock.CELLS.index((key, e))
            span = slice(32 * index, 32 * (index + 1))
            label(32, r, name)
            for i, (after, before) in enumerate(actual[:, span].T):
                mark(220 + 15 * i, r - 6, before, after)
            stats(r, actual[:, span], predicted[:, span])
    out.append('<rect x="20" y="586" width="1120" height="60" rx="8" fill="#dcece5"/>')
    label(32, 624, "All requests", 22, 700)
    stats(624, actual, predicted, 700)
    label(
        32,
        682,
        "Each mark is one request. A loss means only the fit at median teacher strength worked.",
        18,
    )
    label(
        32,
        712,
        "The forecast uses earlier training errors matched by strength. Every condition has 32 requests.",
        18,
    )
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "strength.svg").write_text(chart(*results(args.source)))
