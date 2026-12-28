"""Teach the two-band positive maps on the same charts, with no photo targets."""

import argparse
from pathlib import Path

from .. import archive
from ..archive import require
from ..policy import COUNT
from . import charts, confirm, decoder, positive, simulate

PARAMETERS = "distill-parameters.csv"
MAPS = "6316395fcf51226ea2e4e4d09c4493c1bbeccd6c689595f8a9d21c180f69b47a"
GRADED = ("clear", "suffix")
PAIRED = (("common", "chart_mean"), ("original", "mean"))
EXACT = ("common", "chart_exact")


def estimates(source):
    require(
        archive.digest((source / positive.PARAMETERS).read_bytes()) == MAPS,
        "changed direct print estimates",
    )
    return positive.verified(source)


def design(source, shard=None):
    for transfer, _, _, w in estimates(source):
        b, e = transfer.block, transfer.effect
        if shard is None or (b, e) == confirm.CELLS[shard]:
            # Each chart contributes once, regardless of the number of donors.
            pairs = (
                tuple((i, charts.SHA256) for i in range(COUNT)) if w is not None else ()
            )
            yield charts.Case(b, e, "distill", transfer.target, pairs), w


def training(source, shard):
    for case, w in design(source, shard):
        x = charts.fields()
        yield case, ((x, x @ w) if w is not None else None)


def cases(source):
    return (c for c, _ in design(source))


def table(source):
    rows = decoder.validated([source / PARAMETERS], cases(source))
    rows.extend(
        r
        for r in charts.table(source)
        if r[1] == "stock" and (r[0].arm, r[0].target) in (*PAIRED, EXACT)
    )
    rows.extend(r for r in estimates(source) if r[0].target in GRADED)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "combine"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(len(confirm.CELLS)))
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "combine":
        paths = [
            (args.parts or args.out) / f"distill-{i}.csv"
            for i in range(len(confirm.CELLS))
        ]
        charts.combine_games(args.out / PARAMETERS, paths, cases(args.source))
    elif args.shard is not None:
        charts.fit_games(
            args.out / f"distill-{args.shard}.csv",
            args.source,
            training(args.source, args.shard),
        )
    else:
        p.error("select a training shard")
