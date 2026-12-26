"""Paired inference over independent groups, preserving all candidates per source."""

from __future__ import annotations

import numpy as np


def mean(values):
    if not np.isfinite(values).any():
        return None
    return float(np.nanmean(values))


def paired(delta, groups, samples=10000):
    mask = np.isfinite(delta)
    if not mask.any():
        return None
    labels, idx = np.unique(groups[mask], return_inverse=True)
    num = np.bincount(idx, weights=delta[mask])
    den = np.bincount(idx)
    rng = np.random.default_rng(2552026)
    take = rng.integers(len(labels), size=(samples, len(labels)))
    draws = num[take].sum(1) / den[take].sum(1)
    return dict(
        delta=mean(delta),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        groups=len(labels),
        panels=int(mask.sum()),
    )


def summary(data, scores, use):
    """Tie-aware, panel-weighted pair accuracy. Also expose disaggregated errors."""
    inside = use[data.idx]
    if not np.isfinite(scores[inside]).all():
        raise ValueError("missing held-out score")
    hit, top = data.metrics(scores)
    same, _ = data.metrics(scores, same_model=True)
    pairs = use[data.panel] & (data.sign != 0)
    matched = pairs & (data.models[data.a] == data.models[data.b])
    choice = scores[data.a] - scores[data.b]
    ties = np.abs(choice) <= 1e-10
    ok = np.where(ties, 0.5, (np.sign(choice) == data.sign).astype(float))
    informative = use & (data.counts > 0)
    types = data.vibes if data.native else data.kinds
    return dict(
        requests=int(use.sum()),
        informative=int(informative.sum()),
        candidates=int(inside.sum()),
        groups=len(set(data.groups[use])),
        ordered_pairs=int(pairs.sum()),
        reference_ties=int(use[data.panel].sum() - pairs.sum()),
        prediction_ties=int(ties[pairs].sum()),
        agreement=mean(hit[use]),
        top=mean(top[use]),
        top_informative=mean(top[informative]),
        same_generator=dict(pairs=int(matched.sum()), agreement=mean(same[use])),
        by_generator={
            str(k): dict(pairs=int(p.sum()), pair_agreement=mean(ok[p]))
            for k in np.unique(data.models[inside])
            if (p := pairs & ((data.models[data.a] == k) | (data.models[data.b] == k))).any()
        },
        by_request_type={
            str(k): dict(requests=int(sub.sum()), agreement=mean(hit[sub]), top=mean(top[sub]))
            for k in np.unique(types[use])
            if (sub := use & (types == k)).any()
        },
    )


def report(data, predictions, use, baselines=("control", "shared")):
    records = {name: summary(data, scores, use) for name, scores in predictions.items()}
    values = {name: data.metrics(scores) for name, scores in predictions.items()}
    deltas = {}
    for baseline in baselines:
        for name in values:
            if name == baseline:
                continue
            deltas[name + "-" + baseline] = {
                metric: paired((new - old)[use], data.groups[use])
                for metric, new, old in zip(("agreement", "top"), values[name], values[baseline])
            }
    return dict(scores=records, contrasts=deltas)
