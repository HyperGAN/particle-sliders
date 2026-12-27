"""Buy enough examples of both locations before asking which group to use."""

from dataclasses import dataclass
from functools import cache

import numpy as np

from ..archive import require
from . import collect, consensus, graded, menu, modes, sparse, stream

STAGES = (6, 8, 10, 12, 16)
PRICES = {"earlier": (16,), "sixteen": (16,), "eight": (8,), "both": STAGES}


@dataclass(frozen=True)
class Choice:
    groups: graded.Groups
    count: int
    trace: tuple
    answers: tuple
    direction: tuple
    weight: np.ndarray | None
    limited: bool


def represented(g):
    """Check both the color change and the strength measurement in each group."""
    if g.partition is None:
        return False
    membership, _ = g.partition
    for label in (0, 1):
        values = g.intensity[membership == label]
        if len(values) < 2 or values.max() < 0.85:
            return False
    changes = np.linalg.solve(g.gram + np.eye(g.gram.shape[-1]) * 0.001, g.products)
    n = len(g.ids)
    inner = changes.reshape(n, -1) @ (g.gram.mean(0) @ changes).reshape(n, -1).T
    length = np.sqrt(np.maximum(0, np.diag(inner)))
    if min(length) <= 1e-8:
        return False
    cos = inner / np.outer(length, length)
    return bool(np.round(cos.min(), 10) <= 0.5)


def poll(g, ask, answers):
    """Count each answer once. Reassign its vote if the two groups changed."""
    require(g.partition is not None, "need two groups")
    membership, centrality = g.partition
    by_id = {int(key): int(label) for key, label in zip(g.ids, membership, strict=True)}
    require(
        len(by_id) == len(g.ids) and answers.keys() <= by_id.keys(), "lost response"
    )
    tally = [0, 0]
    for key, answer in answers.items():
        tally[by_id[key] ^ int(not answer)] += 1

    def winner():
        if abs(tally[0] - tally[1]) >= 3 or max(tally) >= 5:
            return int(tally[1] > tally[0])
        return None

    for i in modes.questions(membership, centrality):
        if winner() is not None:
            break
        key = int(g.ids[i])
        if key in answers:
            continue
        require(len(answers) < 9, "too many votes")
        v = ask(*divmod(key, menu.ACTIONS))
        require(isinstance(v, (bool, np.bool_)), "need a binary answer")
        answers[key] = bool(v)
        tally[by_id[key] ^ int(not v)] += 1
    return winner()


def estimate(g, side, earlier=False):
    """The location vote chooses the direction and its reference strength."""
    if side is None:
        selected = g.fallback
    else:
        members = np.flatnonzero(g.partition[0] == side)
        selected = members[np.argsort(-g.intensity[members], kind="stable")[:6]]
    old = earlier or side is None
    maps, limited = consensus.scaled(
        g.gram,
        g.products,
        [consensus.Rule(0, 0.75 if old else 0.875, 1)],
        direction=selected,
        scale_on_direction=side is not None,
        required=len(g.ids),
    )
    w = maps[0] if old else sparse.prune(g.gram.mean(0), maps[0])
    return tuple(g.ids[selected]), w, bool(limited[0])


def decide(buy, ask, plan="both"):
    """buy(n) extends the same purchase to n eligible pairs, retaining all earlier ones."""
    require(plan in PRICES, "unknown purchase")
    answers = {}
    trace = []
    for n in PRICES[plan]:
        g = buy(n)
        trace.append(n)
        if len(g.ids) < n or n == PRICES[plan][-1] or represented(g):
            break
    while True:
        require(len(g.ids) <= n, "too many eligible pairs")
        if len(g.ids) < n:
            return Choice(g, n, tuple(trace), tuple(answers.items()), (), None, False)
        if g.partition is None:
            side = None
            break
        side = poll(g, ask, answers)
        if side is not None:
            break
        require(n in (6, 8) and len(answers) == n, "inconclusive vote")
        n = 10
        g = buy(n)
        trace.append(n)
    return Choice(
        g,
        n,
        tuple(trace),
        tuple(answers.items()),
        *estimate(g, side, plan == "earlier"),
    )


def run(start, edit, ask, *, seed, plan="both", actions=None):
    """Consume one neutral, one proposed edit or one binary location check at a time."""
    inputs = collect.Purchases(start, edit)
    order = collect.prompts(seed, actions)
    open_once, acquire_once = cache(inputs.open), cache(inputs.acquire)

    def buy(n):
        paid = stream.buy(order, open_once, acquire_once, floor=n, required=n)
        require(
            len(paid) == len(inputs.x)
            and paid.sum() == len(inputs.bought)
            and all(paid[key] for key in inputs.bought),
            "inconsistent purchase",
        )
        return graded.prepare(
            inputs.table, paid, inputs.gram(), inputs.cross, False, required=n
        )

    def key(i):
        return divmod(int(i), menu.ACTIONS)

    choice = decide(buy, ask, plan)
    record = collect.Collection(
        tuple(inputs.bought),
        tuple(map(key, choice.groups.ids)),
        choice.weight,
        tuple(inputs.cross),
        len(inputs.x),
        tuple(map(key, choice.direction)),
        choice.limited,
        required=choice.count,
    )
    return modes.Reviewed(record, tuple((key(i), v) for i, v in choice.answers))
