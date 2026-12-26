"""Choose three of six prompts per scene using only information paid for so far."""

from dataclasses import dataclass

import numpy as np

from ..archive import require
from ..policy import COUNT, TREATMENTS, Pool, choose

ACTIONS = 6
SUFFIX = (0, 1, 2)
PREFIX = (3, 4, 5)


@dataclass(frozen=True)
class Menu:
    """Rows are scenes. The policy receives only a paid subset of the columns."""

    frame: np.ndarray
    off: np.ndarray
    on: np.ndarray
    quality: np.ndarray
    matched: np.ndarray
    valid: np.ndarray
    review: np.ndarray

    def __post_init__(self):
        shape = (len(self.frame), ACTIONS)
        require(
            self.frame.shape == self.off.shape == shape[:1], "one neutral per scene"
        )
        for item in (self.on, self.quality, self.matched, self.valid, self.review):
            require(item.shape == shape, "six outcomes per scene")


@dataclass(frozen=True)
class Plan:
    reward: str = "gain"
    pilot: int = 4
    bonus: float = 0.25
    decay: float = 1.0
    batch: int = 4


@dataclass(frozen=True)
class Readings:
    on: np.ndarray
    quality: np.ndarray
    matched: np.ndarray
    valid: np.ndarray
    review: np.ndarray

    def reward(self, off, kind):
        baseline = off if self.on.ndim == 1 else off[:, None]
        gain = (self.on - baseline) * self.quality
        if kind == "gain":
            value = gain
        elif kind == "grade":
            value = self.review
        elif kind == "clear":
            value = self.review >= 1
        elif kind == "mixed":
            value = 0.5 * (gain + self.review)
        else:
            raise ValueError(kind)
        return np.where(self.valid, value, 0.0)


class Counter:
    """Reveal a contiguous batch exactly once. Unspent readings stay private."""

    def __init__(self, menu):
        self._menu = menu
        self._seen = []

    def buy(self, indices):
        start = len(self._seen)
        end = start + len(indices)
        require(
            indices.shape == (len(indices), TREATMENTS)
            and np.issubdtype(indices.dtype, np.integer)
            and len(indices) > 0
            and end <= len(self._menu.frame)
            and (indices >= 0).all()
            and (indices < ACTIONS).all()
            and (np.diff(np.sort(indices, axis=1), axis=1) > 0).all(),
            "pay for three distinct prompts once per scene",
        )
        self._seen.extend(indices.copy())
        return self._read(start, indices)

    def _read(self, start, indices):
        m = self._menu
        fields = (m.on, m.quality, m.matched, m.valid, m.review)
        rows = np.arange(start, start + len(indices))[:, None]
        return Readings(*(x[rows, indices] for x in fields))

    def finish(self, rule):
        m = self._menu
        require(len(self._seen) == len(m.frame), "incomplete budget")
        actions = np.stack(self._seen)
        r = self._read(0, actions)
        p = Pool(m.frame, m.off, r.on, r.quality, r.matched, r.valid)
        ids = np.array(choose(p, rule, r.review), dtype=int)
        scenes = ids // TREATMENTS
        choices = scenes * ACTIONS + actions.flat[ids]
        require(len(set(scenes)) == len(ids) <= COUNT, "duplicate teacher")
        return choices, actions


def schedule(n, seed):
    """Every successive pair of pilot scenes tries all six methods once."""
    rng = np.random.default_rng([seed, 704])
    order = rng.random(((n + 1) // 2, ACTIONS)).argsort(axis=1)
    pilot = np.sort(order.reshape(-1, TREATMENTS)[:n], axis=1)
    # Independently randomize only ties. Never use a future observed value.
    ties = rng.random((n, ACTIONS))
    return pilot, ties


def play(buy, off, plan, seed, *, sham=False):
    """Generate actions from pilot outcomes and then previous batches only."""
    n = len(off)
    pilot, ties = schedule(n, seed)
    if isinstance(plan, tuple):
        buy(np.tile(plan, (n, 1)))
        return
    if plan == "balanced":
        buy(pilot)
        return
    require(0 < plan.pilot <= n and plan.pilot % 2 == 0, "bad pilot")
    require(plan.batch > 0 and 0 < plan.decay <= 1 and plan.bonus >= 0, "bad plan")
    rng = np.random.default_rng([seed, 705])
    returns = np.zeros(ACTIONS)
    count = np.zeros(ACTIONS)
    i = 0
    while i < n:
        if i == 0:
            j = plan.pilot
            take = pilot[:j]
        else:
            j = min(n, i + plan.batch)
            # Two pseudo-observations at the pooled rate for each strategy.
            mean = returns.sum() / count.sum()
            value = (returns + mean * 2) / (count + 2)
            value += plan.bonus / np.sqrt(count + 2)
            ranking = np.lexsort((ties[i:j], -np.broadcast_to(value, (j - i, ACTIONS))))
            take = np.sort(ranking[:, :TREATMENTS], axis=1)
        readings = buy(take)
        reward = readings.reward(off[i:j], plan.reward)
        if sham:
            # Misattribute the three observations within each paid scene.
            reward = rng.permuted(reward, axis=1)
        count *= plan.decay
        returns *= plan.decay
        count += np.bincount(take.ravel(), minlength=ACTIONS)
        returns += np.bincount(take.ravel(), weights=reward.ravel(), minlength=ACTIONS)
        i = j


def collect(menu, plan, rule, seed, *, sham=False):
    counter = Counter(menu)
    play(counter.buy, menu.off, plan, seed, sham=sham)
    return counter.finish(rule)
