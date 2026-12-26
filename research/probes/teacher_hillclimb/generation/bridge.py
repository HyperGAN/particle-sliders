"""Match the archived full-image game trial by trial on compact coordinates."""

import argparse
from pathlib import Path

from .. import archive
from ..archive import require
from . import forecast, packed, stock
from .simulate import DATA

EXTRA = tuple(
    dict.fromkeys(a for t in forecast.CONTRASTS[:6] for a in t if a not in stock.ARMS)
)
TAGS = ("packed", "packed-extra")


def panel(shard=None, *, extra=False):
    for entry in stock.panel(shard, supplement=extra):
        if not extra or entry[1][3] in EXTRA:
            yield entry


def fit(out, shard, extra=False):
    require(
        packed.pilot(archive.read(DATA / "packed-pilot.json"))["qualified"],
        "unqualified compact game",
    )
    stock.fit_trials(out, shard, TAGS[extra], panel(shard, extra=extra), fit=packed.fit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit",))
    parser.add_argument("out", type=Path)
    parser.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    parser.add_argument("--supplement", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.shard is None:
        parser.error("supply --shard")
    fit(args.out, args.shard, args.supplement)
