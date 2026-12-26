"""Collect the frozen research recipe one paid image at a time. No test scenes."""

from dataclasses import dataclass, replace

import numpy as np

from .. import policy, study
from ..archive import require
from . import agreement, consensus, menu, middle, retry, saving


@dataclass(frozen=True)
class Neutral:
    frame: int
    score: float
    grade: int
    features: np.ndarray  # pixels by features, derived only from this neutral


@dataclass(frozen=True)
class Edit:
    score: float
    grade: int
    quality: float
    match: float
    change: np.ndarray  # pixels by 3, positive minus neutral


@dataclass(frozen=True)
class Collection:
    bought: tuple[tuple[int, int], ...]
    chosen: tuple[tuple[int, int], ...]
    common: np.ndarray | None

    @property
    def renders(self):
        return 32 + len(self.bought)


def run(start, edit, *, seed, plan="middle", max_renders=96, upper_quartile=False):
    """Use 32 measured neutrals. Return None from edit on any rejection.

    start(scene) returns a Neutral. edit(scene, action) returns an Edit or
    None, and costs one render either way. The caller retains the images.
    For a complete collection, the new teaching difference is X @ common
    on the feature matrix X of each chosen neutral. This recipe assumes
    the same linear transformation can describe every scene.
    max_renders includes all 32 neutrals. It may truncate the search for
    the sixteenth teacher. A partial collection cannot return a filter.
    upper_quartile changes only the estimated target magnitude, using
    the 75th percentile of the 16 response lengths instead of the 50th.
    """
    require(plan in ("minimum", "middle", "full"), "unknown price")
    scoring, rank = study.locked()[1], agreement.ranks()[1]
    budget, rule = middle.locked()[0], consensus.locked()
    require(isinstance(upper_quartile, bool), "expected a boolean strength option")
    if upper_quartile:
        rule = replace(rule, quantile=0.75)
    require(rule.mix == 1, "need a wholly shared filter")
    floor = {"minimum": 64, "middle": 64 + budget.base, "full": 96}[plan]
    require(
        isinstance(max_renders, (int, np.integer)) and floor <= max_renders <= 96,
        f"max_renders must be between {floor} and 96 for {plan}",
    )
    retries = int(max_renders) - 64
    order = retry.schedule(32, seed)
    neutral, x = [], []
    for i in range(32):
        item = start(i)
        features = np.array(item.features, dtype=np.float64, copy=True)
        require(
            features.ndim == 2
            and min(features.shape) > 0
            and (not x or x[0].shape[1] == features.shape[1])
            and np.isfinite(features).all()
            and isinstance(item.frame, (int, np.integer))
            and 0 <= item.score <= 1
            and item.grade in (-1, 0, 1, 2),
            "invalid neutral",
        )
        neutral.append(item)
        x.append(features)
    gram = np.stack([a.T @ a for a in x])
    paid = np.zeros_like(order, dtype=bool)
    table = menu.Menu(
        np.array([item.frame for item in neutral]),
        np.array([item.score for item in neutral]),
        *(np.zeros(order.shape) for _ in range(3)),
        np.zeros_like(paid),
        np.zeros(order.shape),
    )
    cross, bought = {}, []

    def acquire(i, k):
        i, k = int(i), int(k)
        require(32 + len(bought) < max_renders, "render limit reached")
        require(not paid[i, k], "duplicate order")
        paid[i, k] = True
        bought.append((i, k))
        value = edit(i, k)
        if value is None:
            return
        raw = np.asarray(value.change)
        require(raw.dtype.kind in "fi", "use signed RGB differences")
        change = raw.astype(np.float64, copy=False)
        require(
            table.off[i] <= 0.35
            and table.off[i] < value.score <= 1
            and 0.5 <= value.quality <= 1
            and 0.5 <= value.match <= 1
            and change.shape == (len(x[i]), 3)
            and np.isfinite(change).all(),
            "invalid accepted edit",
        )
        table.on[i, k] = value.score
        table.quality[i, k] = value.quality
        table.matched[i, k] = value.match
        table.review[i, k] = policy.evidence(neutral[i].grade, value.grade)
        table.valid[i, k] = True
        cross[i, k] = x[i].T @ change

    def observations():
        products = np.array([cross[key] for key in sorted(cross)])
        return agreement.paid(table, paid, gram, products, scoring)

    for i, k in enumerate(order[:, 0]):
        acquire(i, k)
    for i in np.flatnonzero(~table.valid.any(1))[:retries]:
        if len(cross) >= policy.COUNT:
            break
        acquire(i, order[i, 1])
    require(
        np.array_equal(paid, saving.minimum(table.valid, order, retries=retries)),
        "minimum differs",
    )
    if plan == "middle":
        final = middle.priorities(observations(), order, paid, rank).pay(budget)
    elif plan == "full":
        final = saving.buy(table, order, None)
    else:
        final = paid.copy()
    for i, k in zip(*np.nonzero(final & ~paid), strict=True):
        acquire(i, k)
    require(np.array_equal(paid, final), "wrong purchases")
    chosen = tuple(divmod(int(key), menu.ACTIONS) for key in observations().pick(rank))
    common = None
    if len(chosen) == policy.COUNT:
        common = consensus.estimates(
            gram[[i for i, _ in chosen]], np.stack([cross[k] for k in chosen]), [rule]
        )[0]
    return Collection(tuple(bought), chosen, common)
