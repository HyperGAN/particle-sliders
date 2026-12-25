"""Separate clear-effect decision on the native, single-reader panel."""

from __future__ import annotations

import numpy as np

DEFAULT = 0.75
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
GRID = np.array(sorted(range(101), key=lambda i: abs(i - 75))) / 100


def counts(label, predicted):
    tp = int(np.sum(label & predicted))
    fn = int(np.sum(label & ~predicted))
    fp = int(np.sum(~label & predicted))
    tn = int(np.sum(~label & ~predicted))
    pos, neg = tp + fn, tn + fp
    return dict(
        clear=pos,
        other=neg,
        missed=fn,
        false_accepts=fp,
        accuracy=(tp + tn) / (pos + neg),
        balanced=(tp / pos + tn / neg) / 2 if pos and neg else None,
    )


def cutoff(scores, label, fallback=DEFAULT):
    if not np.any(label) or not np.any(~label):
        return fallback
    # Integer form avoids floating-point differences in exact balanced ties.
    pred = scores[:, None] >= GRID[None, :]
    objective = pred[label].sum(0) * sum(~label) - pred[~label].sum(0) * sum(label)
    return float(GRID[objective.argmax()])


def thresholds(scores, yes, vibes, train):
    shared = cutoff(scores[train], yes[train])
    by_vibe = {}
    for key in np.unique(vibes[train]):
        use = train & (vibes == key)
        by_vibe[str(key)] = cutoff(scores[use], yes[use], shared)
    return shared, by_vibe


def interpolate(vibes, shared, local, fraction):
    return np.array(
        [round((1 - fraction) * shared + fraction * local.get(k, shared), 8) for k in vibes]
    )


def evaluate(data):
    if not data.native:
        raise ValueError("only native Studio outputs have this cutoff")
    scores = np.array([float(r["studio"]) for r in data.rows])
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("invalid Studio reading")
    yes = data.ref == 2
    folds = data.folds[data.idx]
    vibes = data.vibes[data.idx]
    cuts = {k: np.full(len(yes), np.nan) for k in ("studio", "shared", "vibe")}
    cuts["studio"][:] = DEFAULT
    trace = {}
    for outer in np.unique(folds):
        train = folds != outer
        inner = {frac: np.zeros(len(yes), bool) for frac in STRENGTHS}
        for fold in np.unique(folds[train]):
            fit, val = train & (folds != fold), train & (folds == fold)
            shared, local = thresholds(scores, yes, vibes, fit)
            for frac in STRENGTHS:
                t = interpolate(vibes[val], shared, local, frac)
                inner[frac][val] = scores[val] >= t
        metrics = {
            frac: counts(yes[train], pred[train])["balanced"] for frac, pred in inner.items()
        }
        frac = max(STRENGTHS, key=metrics.get)
        shared, local = thresholds(scores, yes, vibes, train)
        cuts["shared"][~train] = shared
        cuts["vibe"][~train] = interpolate(vibes[~train], shared, local, frac)
        trace[str(outer)] = dict(
            shared=shared,
            local=local,
            shrink_to_local=frac,
            inner={str(k): v for k, v in metrics.items()},
        )
    out = {"folds": trace}
    for name, t in cuts.items():
        if not np.isfinite(t).all():
            raise ValueError("a scene has no fitted threshold")
        pred = scores >= t
        out[name] = dict(
            all=counts(yes, pred),
            by_vibe={str(k): counts(yes[vibes == k], pred[vibes == k]) for k in np.unique(vibes)},
        )
    return out, cuts
