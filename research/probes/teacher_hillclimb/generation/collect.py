"""Collect the frozen research recipe one paid image at a time. No test scenes."""

from collections.abc import Mapping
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
    admitted: bool = True  # structure and any other checks possible at OFF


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
    eligible: tuple[tuple[int, int], ...]
    starts: int = 32
    direction: tuple[tuple[int, int], ...] = ()
    limited: bool = False
    required: int = policy.COUNT

    @property
    def renders(self):
        return self.starts + len(self.bought)

    def readiness(self, reviews=None):
        """Count distinct scenes before fitting. No visual evidence is inferred.

        Reviews map eligible (scene, action) keys to True for a confirmed
        useful pair, False for a failed check or None for an inconclusive
        check. Leave uninspected pairs out. Repeated edits of the same scene
        can only supply one teacher. Count purchased subjects against this
        policy's requirement, independent of how many demonstrations we train on.
        """
        reviews = {} if reviews is None else reviews
        require(
            isinstance(reviews, Mapping)
            and set(reviews).issubset(self.eligible)
            and all(
                v is None or isinstance(v, (bool, np.bool_)) for v in reviews.values()
            ),
            "expected paired reviews of eligible edits only",
        )
        eligible = {i for i, _ in self.eligible}
        good = {i for (i, _), value in reviews.items() if value}
        missing = {k[0] for k in self.eligible if k not in reviews} - good
        unclear = (
            {i for (i, _), value in reviews.items() if value is None} - good - missing
        )
        possible = good | missing | unclear
        keep = len({k[0] for k in self.chosen if reviews.get(k)})
        if len(possible) < self.required:
            action = "collect"
        elif keep >= self.required:
            action = "confirmed"
        elif len(good) >= self.required:
            action = "reselect"
        else:
            action = "review"
        return {
            "renders": self.renders,
            "eligible_scenes": len(eligible),
            "confirmed_scenes": len(good),
            "unreviewed_scenes": len(missing),
            "inconclusive_scenes": len(unclear),
            "failed_scenes": len(eligible - possible),
            "possible_scenes": len(possible),
            "chosen": len(self.chosen),
            "confirmed_chosen": keep,
            "action": action,
        }


def check_budget(plan, max_renders):
    require(plan in ("minimum", "middle", "full"), "unknown price")
    budget = middle.locked()[0]
    floor = {"minimum": 64, "middle": 64 + budget.base, "full": 96}[plan]
    require(
        isinstance(max_renders, (int, np.integer)) and floor <= max_renders <= 96,
        f"max_renders must be between {floor} and 96 for {plan}",
    )
    return budget


def schedule(order, admitted, acquire, observe, *, plan, max_renders):
    """Use only the OFF bits and the observations from each actual purchase."""
    budget = check_budget(plan, max_renders)
    rank = agreement.ranks()[1]
    require(order.shape == (32, menu.ACTIONS), "invalid action schedule")
    paid = np.zeros_like(order, dtype=bool)
    passed = np.zeros_like(paid)
    first, second = saving.attempts(paid, order)
    require(admitted.shape == (32,) and admitted.dtype == bool, "bad OFF bits")

    def buy(i, k):
        require(
            admitted[i] and not paid[i, k] and 32 + int(paid.sum()) < max_renders,
            "duplicate, rejected or over budget",
        )
        paid[i, k] = True
        response = acquire(int(i), int(k))
        require(isinstance(response, (bool, np.bool_)), "expected edit validity")
        passed[i, k] = response

    for i in np.flatnonzero(admitted):
        buy(i, first[i])
    for i in np.flatnonzero(admitted & ~passed.any(1)):
        if passed.sum() >= policy.COUNT or 32 + paid.sum() == max_renders:
            break
        buy(i, second[i])
    if admitted.all():
        original = saving.minimum(passed, order, retries=int(max_renders) - 64)
        require(np.array_equal(paid, original), "minimum differs")
    if plan == "middle":
        offers = middle.priorities(observe(paid), order, paid, rank)
        final = offers.pay(budget)
    elif plan == "full":
        final = paid.copy()
        final[np.flatnonzero(admitted), second[admitted]] = True
    else:
        final = paid.copy()
    for i, k in zip(*np.nonzero(final & ~paid), strict=True):
        buy(i, k)
    require(np.array_equal(paid, final), "wrong purchases")
    ids = observe(paid).pick(rank)
    require(passed.ravel()[ids].all(), "chose an unobserved or invalid pair")
    return paid, ids


def prompts(seed, actions):
    if actions is None:
        order = retry.schedule(32, seed)
    else:
        require(
            isinstance(actions, tuple)
            and len(actions) == 2
            and all(type(k) is int and 0 <= k < menu.ACTIONS for k in actions)
            and actions[0] != actions[1],
            "need two distinct action IDs",
        )
        other = tuple(k for k in range(menu.ACTIONS) if k not in actions)
        order = np.tile(actions + other, (32, 1))
    return order


class Purchases:
    """Store only the neutral features and edit measurements already bought."""

    def __init__(self, start, edit):
        self.start, self.edit = start, edit
        self.neutral, self.x, self.cross, self.bought = [], [], {}, []
        shape = (32, menu.ACTIONS)
        self.table = menu.Menu(
            np.zeros(32, dtype=int),
            np.zeros(32),
            *(np.zeros(shape) for _ in range(3)),
            np.zeros(shape, dtype=bool),
            np.zeros(shape),
        )

    def open(self, i):
        require(i == len(self.x), "buy starts in order")
        item = self.start(i)
        features = np.array(item.features, dtype=np.float64, copy=True)
        require(
            features.ndim == 2
            and min(features.shape) > 0
            and (not self.x or self.x[0].shape == features.shape)
            and np.isfinite(features).all()
            and isinstance(item.frame, (int, np.integer))
            and 0 <= item.score <= 1
            and item.grade in (-1, 0, 1, 2)
            and isinstance(item.admitted, (bool, np.bool_)),
            "invalid neutral",
        )
        self.neutral.append(item)
        self.x.append(features)
        self.table.frame[i] = item.frame
        self.table.off[i] = item.score
        return item.admitted and item.score <= 0.35

    def acquire(self, i, k):
        self.bought.append((i, k))
        value = self.edit(i, k)
        if value is None:
            return False
        raw = np.asarray(value.change)
        require(raw.dtype.kind in "fi", "use signed RGB differences")
        change = raw.astype(np.float64, copy=False)
        require(
            self.neutral[i].score <= 0.35
            and self.neutral[i].score < value.score <= 1
            and 0.5 <= value.quality <= 1
            and 0.5 <= value.match <= 1
            and change.shape == (len(self.x[i]), 3)
            and np.isfinite(change).all(),
            "invalid accepted edit",
        )
        table = self.table
        table.on[i, k] = value.score
        table.quality[i, k] = value.quality
        table.matched[i, k] = value.match
        table.review[i, k] = policy.evidence(self.neutral[i].grade, value.grade)
        table.valid[i, k] = True
        self.cross[i, k] = self.x[i].T @ change
        return True

    def gram(self):
        return np.stack([a.T @ a for a in self.x])

    def products(self):
        return np.array([self.cross[key] for key in sorted(self.cross)])


def run(
    start,
    edit,
    *,
    seed,
    plan="middle",
    max_renders=96,
    upper_quartile=False,
    actions=None,
):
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
    actions optionally fixes a pair of different prompt IDs for every
    scene. No edits are bought on a rejected start or OFF above 0.35.
    """
    check_budget(plan, max_renders)
    scoring = study.locked()[1]
    rule = consensus.locked()
    require(isinstance(upper_quartile, bool), "expected a boolean strength option")
    if upper_quartile:
        rule = replace(rule, quantile=0.75)
    require(rule.mix == 1, "need a wholly shared filter")
    order = prompts(seed, actions)
    inputs = Purchases(start, edit)
    admitted = np.array([inputs.open(i) for i in range(32)], dtype=bool)
    gram = inputs.gram()

    def observations(paid):
        return agreement.paid(
            inputs.table, paid, gram, inputs.products(), scoring, admitted=admitted
        )

    _, ids = schedule(
        order,
        admitted,
        inputs.acquire,
        observations,
        plan=plan,
        max_renders=max_renders,
    )
    chosen = tuple(divmod(int(key), menu.ACTIONS) for key in ids)
    common = None
    if len(chosen) == policy.COUNT:
        common = consensus.estimates(
            gram[[i for i, _ in chosen]],
            np.stack([inputs.cross[k] for k in chosen]),
            [rule],
        )[0]
    return Collection(tuple(inputs.bought), chosen, common, tuple(inputs.cross))
