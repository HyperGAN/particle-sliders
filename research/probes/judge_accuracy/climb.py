"""Deterministic local search on development folds only."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .ranking import COMMON, PENALTIES, PROMPT, SCALES, Rule, crossfit, objective


def neighbors(rule):
    blocks = set(rule.blocks)
    for key in [*COMMON, *(PROMPT if rule.prompt else ())]:
        yield replace(rule, blocks=tuple(sorted(blocks ^ {key})))
    for field, levels in [("penalty", PENALTIES), ("prompt", SCALES), ("generator", SCALES)]:
        if getattr(rule, field):
            for level in levels:
                if getattr(rule, field) != level:
                    yield replace(rule, **{field: level})


def search(data, train):
    if np.any(data.folds[train] < 0):
        raise ValueError("cannot optimize on reserved groups")
    observed = {}
    paths = {}
    leaders = {}
    table = []

    def value(rule):
        if rule not in observed:
            observed[rule] = objective(data, train, crossfit(data, train, rule))
            table.append(dict(rule=rule.to_dict(), score=observed[rule]))
        return observed[rule]

    def climb(name, start):
        current = start
        path = []
        while True:
            here = value(current)
            path.append(dict(rule=current.to_dict(), score=here))
            near = sorted(neighbors(current))
            best = max(near, key=value)
            if value(best) <= here:
                break
            current = best
        paths[name] = path
        leaders[name] = current
        return current

    # Build every adaptation from the same fitted shared rule.
    shared = climb("shared", Rule())
    climb("vibe", replace(shared, prompt=0.5))
    if not data.native:
        climb("generator", replace(shared, generator=0.5))
        climb("both", replace(shared, prompt=0.5, generator=0.5))
    selected = max(leaders, key=lambda arm: value(leaders[arm]))
    return leaders, dict(selected=selected, paths=paths, trials=table)
