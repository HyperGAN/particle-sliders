"""Exploratory probability calibration for the native Anima reference only."""

from __future__ import annotations

import numpy as np

from .calibration import DEFAULT, counts
from .metrics import paired

REG = (0.1, 1.0, 10.0, 100.0)
FEATURES = {
    "score": (),
    "literal": ("siglip_gain", "clip_gain"),
    "evidence": ("siglip_target", "clip_target", "siglip_contrast", "clip_contrast"),
}


def probability(logit):
    return np.exp(-np.logaddexp(0, -logit))


def logistic(x, y, penalty):
    """Damped Newton steps. The shared intercept has only a numerical ridge."""
    if not np.any(y) or np.all(y):
        raise ValueError("need both outcomes to calibrate")
    diag = np.full(x.shape[1], float(penalty))
    diag[0] = 1e-8
    beta = np.zeros(x.shape[1])

    def loss(w):
        z = x @ w
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * (diag * w) @ w

    for _ in range(60):
        p = probability(x @ beta)
        gradient = x.T @ (p - y) + diag * beta
        if abs(gradient).max() < 1e-7:
            return beta
        h = x.T @ ((p * (1 - p))[:, None] * x) + np.diag(diag)
        step = np.linalg.solve(h, gradient)
        for halving in range(24):
            nxt = beta - step / 2**halving
            if loss(nxt) <= loss(beta) + 1e-12:
                beta = nxt
                break
        else:
            raise ArithmeticError("logistic step did not improve")
    raise ArithmeticError("logistic fit did not converge")


def calibrated(features, yes, vibes, train, local, reg):
    mean = features[train].mean(0)
    scale = features[train].std(0)
    x = np.column_stack([np.ones(len(yes)), (features - mean) / np.maximum(scale, 1e-7)])
    if local:
        x = np.column_stack([x, *[x * (vibes == key)[:, None] for key in np.unique(vibes[train])]])
    w = logistic(x[train], yes[train], reg)
    return probability(x @ w)


def predictions(x, yes, vibes, folds, local):
    oof = np.full(len(yes), np.nan)
    choices = []
    for outer in np.unique(folds):
        train = folds != outer
        risks = {}
        for reg in REG:
            valid = np.full(len(yes), np.nan)
            for inner in np.unique(folds[train]):
                use = train & (folds != inner)
                val = train & (folds == inner)
                valid[val] = calibrated(x, yes, vibes, use, local, reg)[val]
            risks[reg] = np.mean((yes[train] - valid[train]) ** 2)
        best = min(REG, key=lambda r: (risks[r], -r))
        oof[~train] = calibrated(x, yes, vibes, train, local, best)[~train]
        choices.append(best)
    if not np.isfinite(oof).all():
        raise ValueError("incomplete probabilities")
    return oof, choices


def comparison(data):
    if not data.native:
        raise ValueError("Anima reference only")
    yes = data.ref == 2
    folds = data.folds[data.idx]
    vibes = data.vibes[data.idx]
    seed = data.groups[data.idx]
    studio = np.array([float(row["studio"]) for row in data.rows])
    baseline = studio >= DEFAULT
    result = {"studio": counts(yes, baseline)}
    preds = {}
    for method, keys in FEATURES.items():
        x = np.column_stack([studio, *[data.x[key] for key in keys]])
        for local in (False, True):
            name = method + ("_vibe" if local else "")
            pred, choices = predictions(x, yes, vibes, folds, local)
            above = pred >= 0.5
            delta = (yes == above).astype(float) - (yes == baseline).astype(float)
            result[name] = dict(
                **counts(yes, above),
                brier=float(np.mean((yes - pred) ** 2)),
                penalty=choices,
                accuracy_vs_studio=paired(delta, seed),
                by_vibe={
                    str(k): counts(yes[vibes == k], above[vibes == k]) for k in np.unique(vibes)
                },
            )
            preds[name] = pred
    return result, preds


def supported(yes, groups, mask, minimum=5):
    return all(len(set(groups[mask & (yes == target)])) >= minimum for target in [True, False])


def safeguards(data, local, penalties):
    """Choose whether to use calibration for this request from training folds alone."""
    yes = data.ref == 2
    folds = data.folds[data.idx]
    vibes = data.vibes[data.idx]
    seeds = data.groups[data.idx]
    score = np.array([float(r["studio"]) for r in data.rows])
    original = score >= DEFAULT
    trial = local >= 0.5
    masks = {k: np.zeros(len(yes), bool) for k in ("support", "guarded")}
    audit = []
    for outer, reg in zip(np.unique(folds), penalties, strict=True):
        train = folds != outer
        validation = np.zeros(len(yes), bool)
        for inner in np.unique(folds[train]):
            valid = train & (folds == inner)
            p = calibrated(score[:, None], yes, vibes, train & ~valid, True, reg)
            validation[valid] = p[valid] >= 0.5
        for vibe in np.unique(vibes):
            select = train & (vibes == vibe)
            target = ~train & (vibes == vibe)
            enough = supported(yes, seeds, select)
            base = counts(yes[select], original[select])
            alt = counts(yes[select], validation[select])
            passed = (
                enough
                and alt["accuracy"] > base["accuracy"]
                and alt["balanced"] >= base["balanced"]
            )
            masks["support"][target] = enough
            masks["guarded"][target] = passed
            audit.append(
                dict(
                    fold=int(outer),
                    vibe=str(vibe),
                    supported=bool(enough),
                    use_local=bool(passed),
                    control=base,
                    candidate=alt,
                )
            )
    report = dict(audit=audit)
    decisions = {}
    for name, mask in masks.items():
        action = np.where(mask, trial, original)
        decisions[name] = action.astype(float)
        delta = (yes == action).astype(float) - (yes == original).astype(float)
        report[name] = dict(
            **counts(yes, action),
            applied=int(mask.sum()),
            accuracy_vs_studio=paired(delta, seeds),
            by_vibe={str(k): counts(yes[vibes == k], action[vibes == k]) for k in np.unique(vibes)},
        )
    return report, decisions
