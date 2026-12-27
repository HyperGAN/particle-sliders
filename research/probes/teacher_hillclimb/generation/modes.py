"""Choose between two locations with a five-question or extended budget."""

from dataclasses import dataclass, replace
from itertools import product, zip_longest

import numpy as np

from .. import archive, policy, study
from ..archive import require
from ..policy import COUNT
from . import agreement, breadth, collect, consensus, menu, simulate, stream

GRID = tuple(product((2, 4, 6, 16), ("intensity", "central"), (0.5, 0.75)))
LOCK = "modes-dev.json"


def split(gram, cross):
    """Cosines of fitted RGB changes, evaluated over the same paid inputs."""
    n = len(gram)
    w = np.linalg.solve(gram + 0.001 * np.eye(gram.shape[-1]), cross)
    inner = w.reshape(n, -1) @ (gram.mean(0) @ w).reshape(n, -1).T
    length = np.sqrt(np.maximum(np.diag(inner), 0.0))
    norm = np.outer(length, length)
    cos = np.divide(inner, norm, out=np.zeros_like(inner), where=norm > 1e-16)
    # Stable on exact ties, including equivalent pixel and moment inputs.
    cos = np.round(np.clip((cos + cos.T) / 2, -1.0, 1.0), 10)
    np.fill_diagonal(cos, 1.0)
    if cos.min() >= 1.0 - 1e-10 or length.min() <= 1e-8:
        return None
    a, b = np.unravel_index(cos.argmin(), cos.shape)
    distances = cos[:, [a, b]]
    membership = None
    for _ in range(8):
        candidate = np.argmax(distances, axis=1)
        if candidate.min() == candidate.max() or np.array_equal(candidate, membership):
            break
        membership = candidate
        groups = membership[:, None] == np.arange(2)
        weights = groups / groups.sum(0)
        means = cos @ weights
        distances = np.round(
            means / np.sqrt(np.maximum(1e-12, (means * weights).sum(0))), 10
        )
    if membership is None:
        return None
    return membership, distances[np.arange(n), membership]


def questions(membership, centrality):
    queues = []
    for group in (0, 1):
        indices = np.flatnonzero(membership == group)
        queues.append(indices[np.argsort(-centrality[indices], kind="stable")])
    queues.sort(key=len, reverse=True)
    return [int(i) for pair in zip_longest(*queues) for i in pair if i is not None]


def check_limit(limit):
    require(type(limit) is int and limit in (5, 9), "review limit must be 5 or 9")


def choose(membership, centrality, review, *, limit=5):
    """One rejected region supports the other only in this binary setting."""
    check_limit(limit)
    answers = []
    tally = [0, 0]
    for i in questions(membership, centrality)[:limit]:
        correct = review(i)
        require(isinstance(correct, (bool, np.bool_)), "need a binary location verdict")
        answers.append((i, bool(correct)))
        vote = int(membership[i]) ^ int(not correct)
        tally[vote] += 1
        if tally[vote] > limit // 2 or tally[vote] - tally[1 - vote] == 3:
            return vote, tuple(answers)
    raise ValueError("missing location votes")


@dataclass(frozen=True)
class Survey:
    ids: np.ndarray
    gram: np.ndarray
    cross: np.ndarray
    intensity: np.ndarray
    rank: np.ndarray
    fallback: np.ndarray
    preferred: np.ndarray
    centrality: np.ndarray
    answers: tuple

    def estimate(self, rule, *, grouped=True):
        require(rule in GRID, "unknown direction or size")
        if len(self.ids) < COUNT:
            return np.array([], int), None, False
        limit, sort, q = rule
        if not self.answers:
            positions, q = self.fallback, 0.75
        elif not grouped:
            votes = np.zeros(COUNT)
            for i, approved in self.answers:
                votes[i] = 1 if approved else -1
            positions = np.lexsort((-self.rank, -votes))[:6]
            q = 0.75
        else:
            score = self.intensity if sort == "intensity" else self.centrality
            members = self.preferred
            positions = members[np.argsort(-score[members], kind="stable")[:limit]]
        common, clamped = consensus.scaled(
            self.gram,
            self.cross,
            [consensus.Rule(0, q, 1)],
            direction=positions,
            scale_on_direction=True,
        )
        return self.ids[positions], common[0], bool(clamped[0])


def survey(table, paid, gram, products, review, *, protect_minority=False, limit=5):
    """Select with coarse intensities. Only the requested binary checks are exposed."""
    check_limit(limit)
    n = len(paid)
    view = breadth.prefix(table, n)
    grades = np.zeros(paid.shape)
    grades[paid] = np.digitize(view.on[paid], [0.23, 0.75]) / 2
    view = replace(view, review=grades)
    keys = list(zip(*np.nonzero(view.valid & paid), strict=True))
    require(set(products) == set(keys), "need exactly the paid eligible pairs")
    require(type(protect_minority) is bool, "expected a binary ranking switch")
    rank = agreement.ranks()[1]
    if protect_minority:
        rank = replace(rank, direction=0.0)
    pairs = agreement.paid(
        view,
        paid,
        gram[:n],
        np.asarray([products[k] for k in keys]),
        study.locked()[1],
        admitted=paid.any(1),
    )
    ids = pairs.pick(rank)
    empty = np.array([], int)
    if len(ids) < COUNT:
        return Survey(ids, empty, empty, empty, empty, empty, empty, empty, ())
    i, k = np.divmod(ids, menu.ACTIONS)
    g = gram[i]
    cross = np.stack([products[q] for q in zip(i, k, strict=True)])
    fallback = stream.direction(pairs, rank, ids, method="review")
    scores = policy.scores(pairs.pool, rank.selector(), pairs.adjustment(rank))
    lookup = dict(zip(pairs.keys.flat, scores.flat, strict=True))
    values = np.array([lookup[x] for x in ids])
    clusters = split(g, cross)
    if clusters is None:
        return Survey(ids, g, cross, view.on[i, k], values, fallback, empty, empty, ())
    membership, centrality = clusters
    winner, answers = choose(
        membership, centrality, lambda j: review(int(i[j]), int(k[j])), limit=limit
    )
    return Survey(
        ids,
        g,
        cross,
        view.on[i, k],
        values,
        fallback,
        np.flatnonzero(membership == winner),
        centrality,
        answers,
    )


def locked(source=simulate.DATA):
    require(
        archive.digest((source / LOCK).read_bytes())
        == "9b3c4e2d87ea9e6912c5e4d474c09f63f73906c9edb11aa8754efd2b73e0f595",
        "changed development screen",
    )
    record = archive.read(source / LOCK)
    rule = tuple(record["rule"])
    require(rule in GRID and record["advance"], "grouping did not qualify")
    return rule


@dataclass(frozen=True)
class Reviewed:
    collection: collect.Collection
    answers: tuple


def run(
    start,
    edit,
    review,
    *,
    seed,
    actions=None,
    protect_minority=False,
    limit=5,
    floor=24,
):
    """For two alternative locations. Review returns True iff this location is right.

    Use grade=-1 on both Neutral and Edit. No human label is needed at
    render time. Only the review callback buys a location judgment.
    The separate limit=9 option stops on a three-vote lead or five votes
    for one group, whichever comes first.
    """
    check_limit(limit)
    require(type(protect_minority) is bool, "expected a binary ranking switch")
    require(all(map(callable, (start, edit, review))), "need three callbacks")
    rule = locked()
    inputs = collect.Purchases(start, edit)
    paid = stream.buy(
        collect.prompts(seed, actions), inputs.open, inputs.acquire, floor=floor
    )
    selected = survey(
        inputs.table,
        paid,
        inputs.gram(),
        inputs.cross,
        review,
        protect_minority=protect_minority,
        limit=limit,
    )
    ids, w, limited = selected.estimate(rule)

    def key(index):
        return divmod(int(index), menu.ACTIONS)

    pairs = tuple(map(key, selected.ids))
    record = collect.Collection(
        tuple(inputs.bought),
        pairs,
        w,
        tuple(inputs.cross),
        len(paid),
        tuple(map(key, ids)),
        limited,
    )
    return Reviewed(record, tuple((pairs[j], a) for j, a in selected.answers))
