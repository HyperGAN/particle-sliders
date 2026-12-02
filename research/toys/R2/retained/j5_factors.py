"""Estimate surface associations and evaluate ranking correction on held-out scenes."""

import numpy as np
from scipy.stats import spearmanr


def audit(outputs, names):
    rows = sorted(outputs.items())
    if len(rows) < 100:
        return {
            "n": len(rows),
            "status": "below 100 verified distinct ON outputs",
            "factors": [],
            "correction": None,
        }
    feature = np.array([r["features"] for _, r in rows])
    y = np.array([r["effect"] for _, r in rows])
    group = np.array([r["group"] for _, r in rows])
    groups = sorted(set(group))
    if len(groups) < 3:
        return {
            "n": len(rows),
            "status": "insufficient independent scene groups",
            "factors": [],
            "correction": None,
        }
    x = np.column_stack([np.ones(len(y)), feature])
    coefficient = np.linalg.lstsq(x, y, rcond=None)[0]
    rng = np.random.default_rng(411)
    estimates = []
    indices = {g: np.flatnonzero(group == g) for g in groups}
    for _ in range(1000):
        sampled = np.concatenate([indices[g] for g in rng.choice(groups, len(groups))])
        if np.linalg.matrix_rank(x[sampled]) == x.shape[1]:
            estimates.append(np.linalg.lstsq(x[sampled], y[sampled], rcond=None)[0])
    if len(estimates) < 950:
        return {
            "n": len(rows),
            "status": "unstable scene bootstrap",
            "factors": [],
            "correction": None,
        }
    bounds = np.quantile(estimates, [0.025, 0.975], axis=0)
    factors = [
        {
            "feature": name,
            "coefficient": coefficient[i],
            "bootstrap95": bounds[:, i].tolist(),
        }
        for i, name in enumerate(names, 1)
        if bounds[0, i] * bounds[1, i] > 0
    ]
    correction = None
    reference = np.array([r.get("reference", np.nan) for _, r in rows], dtype=float)
    if np.isfinite(reference).all():
        adjusted = np.empty(len(y))
        for g in groups:
            train, held = group != g, group == g
            beta = np.linalg.lstsq(x[train], y[train] - reference[train], rcond=None)[0]
            adjusted[held] = y[held] - x[held] @ beta
        raw, corrected = (
            spearmanr(scores, reference).statistic for scores in [y, adjusted]
        )
        if np.isfinite([raw, corrected]).all():
            correction = {
                "reference": "retained per-case product score (includes effect)",
                "validation": "leave-one-scene-out",
                "rho_raw": raw,
                "rho_corrected": corrected,
                "gain": corrected - raw,
            }
    return {
        "n": len(rows),
        "groups": len(groups),
        "status": "measured",
        "factors": factors,
        "correction": correction,
    }
