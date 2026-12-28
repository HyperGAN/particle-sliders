"""Generate fresh matched estimates before measuring the demonstration change."""

from dataclasses import dataclass
from functools import cache

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import (
    agreement,
    breadth,
    geometry,
    middle,
    mode_game,
    modes,
    region,
    region_game,
    simulate,
    stock,
    stream,
    stream_game,
    units,
)

REGULAR = "drawings"
LOCATION = "location"
PANELS = (REGULAR, LOCATION)
CELLS = {REGULAR: stock.CELLS, LOCATION: region.CELLS}
N = {REGULAR: 32, LOCATION: 20}
FIRST = {REGULAR: 1210000, LOCATION: 1230000}
COMMON = ("fixed_clean", "clean", "fixed_paid", "paid")
ARMS = {
    REGULAR: (*COMMON, "stopped_all", "full_all", "full"),
    LOCATION: (*COMMON, "full"),
}
TAG = "recovery"
SHARD_SIZE = sum(len(CELLS[k]) * N[k] * len(ARMS[k]) for k in PANELS) // stock.SHARDS


def tasks(shard=None):
    """Within each shard take 16 ordinary requests, then eight location requests."""
    for k in range(stock.SHARDS) if shard is None else (shard,):
        require(0 <= k < stock.SHARDS, "unexpected recovery shard")
        for name in PANELS:
            n = N[name]
            length, remainder = divmod(len(CELLS[name]) * n, stock.SHARDS)
            require(not remainder, "partial shard")
            for i in range(k * length, (k + 1) * length):
                j, offset = divmod(i, n)
                c, e = CELLS[name][j]
                yield name, c, e, FIRST[name] + 1000 * j + offset


@dataclass(frozen=True)
class Estimate:
    starts: int
    paid: tuple
    selected: tuple
    direction: tuple
    checks: tuple
    weight: np.ndarray | None
    limited: bool = False
    targeted_pairs: int = 0

    def record(self):
        return [
            self.starts,
            self.starts + len(self.paid),
            region_game.encode(self.paid),
            region_game.encode(self.selected),
            region_game.encode(self.direction),
            region_game.encode(j for j, _ in self.checks),
            "".join(str(int(v)) for _, v in self.checks),
            int(self.limited),
            self.targeted_pairs,
            ""
            if self.weight is None
            else archive.digest(self.weight.astype("<f8").tobytes()),
        ]


def estimate(
    t, paid, ids, direction, w, limited, checks=(), *, targeted=False, required=COUNT
):
    eligible = np.flatnonzero(paid & t.menu.valid[: len(paid)])
    observed = [j for j, _ in checks]
    require(
        set(ids) <= set(eligible)
        and set(direction) <= set(ids)
        and 0 < required <= COUNT
        and len(set(np.asarray(ids, dtype=int) // paid.shape[1]))
        == len(ids)
        <= required
        and len(set(observed)) == len(checks)
        and set(observed) <= set(eligible)
        and (w is not None) == (len(ids) == required),
        "unpaid, repeated or incomplete teaching examples",
    )
    return Estimate(
        len(paid),
        tuple(np.flatnonzero(paid)),
        tuple(ids),
        tuple(direction),
        tuple(checks),
        w,
        limited,
        len(eligible) if targeted else 0,
    )


@cache
def rules():
    return study.locked()[1], agreement.ranks()[1], middle.locked()[0]


def collect(source, name, c, e, seed):
    exact = Estimate(0, (), (), (), (), units.goal(e))
    estimates = {"clean": exact}
    if name == REGULAR:
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        drawings = t.test
        for arm, ids, paid, coef, selected, limited in stream_game.choices(
            t, "targeted", 24, *rules()
        ):
            if arm not in ("stopped", "stopped_all", "full_all", "full"):
                continue
            w = coef[0] if len(ids) == COUNT else None
            require(
                w is None or np.array_equal(coef, np.broadcast_to(w, coef.shape)),
                "multiple targets",
            )
            key = "paid" if arm == "stopped" else arm
            estimates[key] = estimate(t, paid, ids, selected, w, limited, targeted=True)
        for top, all_pairs in (("paid", "stopped_all"), ("full", "full_all")):
            a, b = estimates[top], estimates[all_pairs]
            require(
                a.record()[:4] == b.record()[:4], "different acquisition or selection"
            )
        require(estimates["full"].record()[1] == 96, "wrong full price")
    else:
        require(name == LOCATION, "unknown recovery panel")
        t = region.draw(region.photos(source), c, e, seed)
        drawings = region.drawings(seed)
        paid = stream.purchase(t, t.menu, 24)
        for arm, ids, selected, w, limited, checks in mode_game.choices(
            t, paid, modes.locked(source)
        ):
            if arm not in ("minority", "full"):
                continue
            require(
                len(checks) == int((paid & t.menu.valid[: len(paid)]).sum())
                if arm == "full"
                else len(checks) <= 5 and all(j in ids for j, _ in checks),
                "different review allowance",
            )
            estimates["paid" if arm == "minority" else "full"] = estimate(
                t, paid, ids, selected, w, limited, checks
            )
    estimates["fixed_clean"] = exact
    estimates["fixed_paid"] = estimates["paid"]
    require(set(estimates) == set(ARMS[name]), "missing estimates")
    return drawings, estimates


def score(boards, effect, w):
    """Use only raw, uncalibrated weights at the original nominal setting."""
    if effect in region.EFFECTS:
        return region_game.score(boards, effect, w)[:4]
    a, b = (geometry.decisions(g, w, effect) for g in boards)
    return [int(a[1]), int(b[1]), int(min(a[1], b[1])), int(max(a[3], b[3]))]
