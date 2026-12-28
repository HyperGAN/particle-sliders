"""Select a fixed-size matched cache using only pre-training observations."""

from dataclasses import dataclass

import numpy as np

COUNT = 16
TREATMENTS = 3


@dataclass(frozen=True)
class Pool:
    """One row per distinct scene. All columns share its OFF and framing."""

    frame: np.ndarray  # [scene], categorical
    off: np.ndarray  # [scene]
    on: np.ndarray  # [scene, treatment]
    quality: np.ndarray
    matched: np.ndarray
    valid: np.ndarray  # product-specific hard gates, including positive gain

    def __post_init__(self):
        shape = (len(self.frame), TREATMENTS)
        if self.frame.shape != shape[:1] or self.off.shape != shape[:1]:
            raise ValueError("One framing and neutral score per scene")
        for a in (self.on, self.matched, self.quality, self.valid):
            if a.shape != shape:
                raise ValueError("Expected three treatments per scene")
        for a in (self.on, self.matched, self.quality, self.off):
            if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
                raise ValueError("Unmeasured or invalid reading")
        if self.valid.dtype != bool or np.any(
            self.valid & (self.on <= self.off[:, None])
        ):
            raise ValueError("Require a boolean mask and positive gain")

    @property
    def case(self):
        return (self.on - self.off[:, None]) * self.quality


@dataclass(frozen=True)
class Rule:
    absolute: float = 0.0
    quality_power: float = 1.0
    match: float = 0.0
    peers: float = 0.0
    coverage: float = 0.0
    review: float = 0.0


CASE = Rule()
STRENGTH = Rule(absolute=1.0, quality_power=0.0)
GRID = {
    "absolute": (0.0, 0.5, 1.0),
    "quality_power": (0.0, 0.5, 1.0, 2.0, 4.0),
    "match": (0.0, 0.25, 0.5, 1.0, 2.0),
    "peers": (-0.5, -0.25, 0.0, 0.25, 0.5, 1.0),
    "coverage": (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0),
    "review": (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0),
}


def evidence(off, on):
    """Ordinal image check on both roles. No credit if either is unreadable."""
    off, on = np.asarray(off), np.asarray(on)
    if not np.isin(off, [-1, 0, 1, 2]).all() or not np.isin(on, [-1, 0, 1, 2]).all():
        raise ValueError("Unknown visual grade")
    # Unsigned reader output can still have a negative change.
    change = np.subtract(on, off, dtype=np.float64)
    return np.where((off < 0) | (on < 0), 0.0, change / 2.0)


def scores(pool, rule, review=None):
    base = pool.on - (1 - rule.absolute) * pool.off[:, None]
    value = base * pool.quality**rule.quality_power + rule.match * pool.matched
    if rule.peers:
        # Test whether success on other versions of this scene corroborates
        # a high score. An invalid sibling contributes zero.
        case = np.where(pool.valid, pool.case, 0.0)
        value += rule.peers * (case.sum(1, keepdims=True) - case) / (TREATMENTS - 1)
    if rule.review:
        if (
            review is None
            or review.shape != value.shape
            or not np.isfinite(review).all()
        ):
            raise ValueError("This policy needs a separate review")
        value += rule.review * review
    return np.where(pool.valid, value, -np.inf)


def choose(pool, rule=CASE, review=None, *, shuffle=None, count=COUNT):
    """Return flat ids. Underfilled requests return a short cache, never duplicates."""
    s = scores(pool, rule, review)
    if shuffle is not None:
        s[pool.valid] = shuffle.permutation(s[pool.valid])
    best = s.argmax(axis=1)
    value = s[np.arange(len(best)), best]
    eligible = np.flatnonzero(np.isfinite(value))
    if rule.coverage:
        # Within a framing, the next highest score gets 1, 1/2, 1/3 ...
        # of the bonus. Sorting marginal gains solves this greedy rule exactly.
        for group in np.unique(pool.frame[eligible]):
            members = eligible[pool.frame[eligible] == group]
            order = members[np.argsort(-value[members], kind="stable")]
            value[order] += rule.coverage / np.arange(1, len(order) + 1)
    chosen = eligible[np.argsort(-value[eligible], kind="stable")[:count]]
    return (chosen * TREATMENTS + best[chosen]).tolist()


def random_valid(pool, rng):
    """Draw valid scenes uniformly, then one valid treatment per scene."""
    order = rng.permutation(np.flatnonzero(pool.valid.any(axis=1)))[:COUNT]
    return [
        int(i * TREATMENTS + rng.choice(np.flatnonzero(pool.valid[i]))) for i in order
    ]
