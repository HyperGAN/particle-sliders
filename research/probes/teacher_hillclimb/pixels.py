"""Do the frozen collection policies help when framing does not specify the edit?

Fit a shared RGB filter to pairs of procedural drawings. Accumulate pixel inner
products once per scene and check them against direct pixel-space calculations.
No private images or neural image model are needed.
"""

import argparse
import csv
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .active import DEFAULT, collect, fixed_plans
from .admission import sequential
from .policy import COUNT, Pool, evidence
from .study import N_TEST, dump
from .summarize import paired
from .toy import ALPHAS, CAP, GAIN_TOLERANCE, SPILL_LIMIT, works

EFFECTS = ("prismatic", "cyanotype")
SIDE = 64
# Angular frequencies separate the training, calibration and test shapes.
FOLDS = ((3, 4, 6), (7, 8), (5, 9, 11))


def parameters(split, frame, index):
    """The geometry of one drawing, also used to replay it in the browser."""
    rng = np.random.default_rng([6365, split, frame, index])
    return (
        36 + rng.uniform(-2.0, 2.0),
        31 + rng.uniform(-3.0, 3.0),
        rng.uniform(-0.6, 0.6),
        FOLDS[split][index % len(FOLDS[split])],
        (16, 20, 14, 18)[frame] * rng.uniform(0.9, 1.1),
        rng.uniform(0.12, 0.27),
        rng.uniform(-3, 3),
    )


def drawing(split, frame, index):
    """An ink shape and its surrounding field. Compute features from gray pixels only."""
    cx, cy, rotation, petals, size, bump, phase = parameters(split, frame, index)
    y, x = np.mgrid[:SIDE, :SIDE]
    x, y = x - cx, y - cy
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x) + rotation
    r = radius / (size * (1 + bump * np.cos(petals * angle)))
    form = (r < 1.0) & (r > 0.25)
    light = 0.5 + 0.5 * np.cos(0.16 * x + 0.1 * y + phase)
    gray = np.where(
        form,
        0.64 + 0.29 * light,
        0.065 + 0.12 * light + 0.08 * np.cos(radius * 0.35) ** 8,
    )
    gray[(r < 0.82) & (r > 0.76)] = 0.45
    gray[radius < size * 0.12] = 0.95
    return gray.reshape(-1, 1), features(gray)


def features(gray):
    """The 13 taps of the drawing study on a neutral 64 by 64 luma image."""
    if gray.shape != (SIDE, SIDE) or not np.isfinite(gray).all():
        raise ValueError("Expected a finite grayscale field")
    mask = gray > 0.5
    boundary = mask & ~np.logical_and.reduce(
        [np.roll(mask, i, axis=j) for i in (-1, 1) for j in (0, 1)]
    )
    mid = 4 * gray * (1 - gray)
    # All effects and all fits receive this same small bank of local features.
    taps = [1 - gray, gray, mid, mid * mask, mask * (1 - gray), boundary * (1 - gray)]
    for dx in (2, 4, 6, 8, 10):
        taps.append(np.roll(boundary, -dx, axis=1) * (~mask) * (1 - gray))
    # Split the available light where two outlines overlap.
    overlap = (taps[7] > 0) & (taps[9] > 0)
    taps[7][overlap] *= 0.5
    taps[9][overlap] *= 0.5
    taps += [np.roll(mask, -6, axis=1) * (~mask) * (1 - gray), (1 - mask) * gray]
    return np.stack(taps, axis=-1).reshape(SIDE * SIDE, -1)


def filters(effect):
    """A full response, a plausible substitution and a distracting third change."""
    requested, imitation, leak = np.zeros((3, 13, 3))
    if effect == "prismatic":
        requested[7] = (0.00, 0.79, 0.83)  # cyan trailing outline
        requested[9] = (0.85, 0.03, 0.65)  # magenta trailing outline
        imitation[5] = (0.85, 0.03, 0.65)  # edge tint and filled copy
        imitation[11] = (0.01, 0.43, 0.51)
        leak[10] = (0.37, 0.29, 0.12)
    elif effect == "cyanotype":
        requested[0] = (0.002, 0.038, 0.14)
        requested[1] = (-0.038, -0.017, -0.003)
        requested[2] = (-0.14, 0.035, 0.17)
        imitation[0] = (0.00, 0.069, 0.23)  # a blue cast with the subject left out
        imitation[4] = -imitation[0]
        leak[3] = (0.15, -0.10, -0.08)
    else:
        raise ValueError(effect)
    return requested, imitation, leak


@cache
def scene(split, frame, index):
    g, x = drawing(split, frame, index)
    # Pixel Gram matrices and local RGB means are sufficient statistics for
    # learning, measurement and a crude palette/coverage reader.
    zones = [g[:, 0] < 0.5, g[:, 0] >= 0.5, x[:, 7] > 0, x[:, 9] > 0]
    return x.T @ x, np.stack([x[z].mean(0) for z in zones])


def bank(split, frame, idx):
    gram, zones = zip(
        *(scene(split, int(f), int(i)) for f, i in zip(frame, idx, strict=True)),
        strict=True,
    )
    return np.stack(gram), np.stack(zones)


def proposals(rng, effect, zones):
    target, imitation, leak = filters(effect)
    shape = (len(zones), 3)
    # An authored phrase can miss altogether or favor a cheap substitute.
    # These distributions are independent of frame. Siblings share difficulty.
    difficulty = rng.normal(0, 0.15, (len(zones), 1))
    dose = np.clip(0.88 + difficulty + rng.normal(0, 0.21, shape), 0.12, 1.15)
    substitute = rng.random(shape) < rng.uniform(0.16, 0.56)
    t = dose * np.where(substitute, rng.uniform(0.05, 0.45, shape), 1.0)
    m = np.where(substitute, rng.uniform(0.65, 1.0, shape), rng.uniform(0, 0.08, shape))
    d = np.abs(rng.normal(0.13, 0.15, shape))
    coef = (
        t[..., None, None] * target
        + m[..., None, None] * imitation
        + d[..., None, None] * leak
    )
    # Read the *rendered* change at ordinary regions. Coarse chroma can be
    # strong for a filled shadow or a blue wash. The second check is stricter.
    rgb = np.einsum("nzk,ntkc->ntzc", zones, coef)
    red, green, blue = np.moveaxis(rgb, -1, 0)
    if effect == "cyanotype":
        chroma = blue - red
        rough = 3.2 * chroma[:, :, 0]
        fine = np.minimum(rough, 4.4 * chroma[:, :, 1])
    else:
        cyan = (blue + green) * 0.5 - red
        pink = (red + blue) * 0.5 - green
        rough = 12.0 * blue[:, :, 0]
        fine = 1.68 * np.minimum(cyan[:, :, 2], pink[:, :, 3])
    off = rng.uniform(0, 0.09, len(zones))
    on = np.clip(rough + rng.normal(0, 0.10, shape), 0.0, 1.0)
    matched = np.clip(0.96 - 0.36 * d - 0.11 * m + rng.normal(0, 0.08, shape), 0.0, 1.0)
    quality = np.minimum(matched, 1 - rng.uniform(0, 0.22, shape))
    valid = (quality >= 0.5) & (on > off[:, None])
    grades = np.digitize(fine + rng.normal(0, 0.17, shape), [0.23, 0.75])
    return coef, (off, on, quality, matched, valid), evidence(0, grades)


def fit(gram, coef):
    """Equivalent to fitting all selected RGB pixel differences by least squares."""
    moment = gram.sum(axis=0)
    return np.linalg.solve(
        moment + 0.001 * np.eye(len(moment)), (gram @ coef).sum(axis=0)
    )


def readings(gram, w, goal):
    """Gain and relative orthogonal error, normalized per held-out image."""

    def dot(a, b):
        return np.sum(a * (gram @ b), axis=(-1, -2))

    energy = dot(goal, goal)
    gain = dot(w, goal) / energy
    spill = np.sqrt(np.maximum(0.0, dot(w, w) / energy - gain**2))
    return gain, spill


def passing(gain, spill):
    return (np.abs(gain - 1.0) <= GAIN_TOLERANCE) & (spill <= SPILL_LIMIT)


def score(calibration, test, w, goal, *, diagnostics=False):
    gain, spill = readings(calibration, w, goal)
    g = ALPHAS[:, None] * gain
    s = ALPHAS[:, None] * spill
    mse = ((g - 1.0) ** 2 + s**2).mean(1)
    a = ALPHAS[np.lexsort((ALPHAS, mse, -passing(g, s).sum(1)))[0]]
    gain, spill = readings(test, w, goal)
    ok = passing(a * gain, a * spill)
    metrics = int(works(ok)), int(ok.sum()), float(a)
    if diagnostics:
        return (
            *metrics,
            int(works(passing(gain, spill))),
            int((a * spill > SPILL_LIMIT).sum()),
        )
    return metrics


def render(gray, features, weight, alpha):
    neutral = np.repeat(gray, 3, axis=1)
    if alpha == 0.0:
        return neutral
    return neutral + alpha * (features @ weight)


@dataclass(frozen=True)
class Draw:
    calibration: np.ndarray
    test: np.ndarray
    test_indices: np.ndarray
    indices: np.ndarray
    gram: np.ndarray
    coef: np.ndarray
    pool: Pool
    checks: np.ndarray
    order: np.ndarray

    @property
    def first(self):
        return int(self.test_indices[0])


def prepare(effect, seed):
    rng = np.random.default_rng(seed)

    examples = {}

    def panel(split, n):
        idx = np.hstack([rng.choice(96, n, replace=False) for _ in range(4)])
        examples[split] = idx
        return bank(split, np.repeat(np.arange(4), n), idx)[0]

    cal, test = panel(1, 6), panel(2, 16)
    frame = rng.integers(4, size=CAP)
    # Draw without replacement within a request. Other fits resample this bank.
    indices = rng.choice(96, CAP, replace=False)
    gram, zones = bank(0, frame, indices)
    coef, measured, checks = proposals(rng, effect, zones)
    p = Pool(frame, *measured)
    order = rng.random((CAP, 3)).argsort(1)
    return Draw(cal, test, examples[2], indices, gram, coef, p, checks, order)


def experiment(effect, seed, plans, *, show=None, compare=None):
    draw = prepare(effect, seed)
    cal, test, gram, coef = draw.calibration, draw.test, draw.gram, draw.coef
    p, checks, order = draw.pool, draw.checks, draw.order
    goal = filters(effect)[0]
    clean = fit(gram[:COUNT], np.broadcast_to(goal, (COUNT, *goal.shape)))
    if show is not None:
        gray, x = drawing(2, 0, draw.first)
        show["off"] = render(gray, x, clean, 0)
        show["goal"] = render(gray, x, goal, 1.0)
    result = {"clean": score(cal, test, clean, goal)}

    def train(name, ids):
        if len(ids) < COUNT:
            result[name] = (0, 0, 0.0) if compare is None else (0, 0, 0.0, 0, 0)
            return
        selected = np.asarray(ids)
        w = fit(gram[selected // 3], coef.reshape(-1, *goal.shape)[selected])
        result[name] = score(cal, test, w, goal, diagnostics=compare is not None)
        if show is not None:
            show[name] = render(gray, x, w, result[name][2])

    ids, spent = sequential(np.where(p.valid, p.case, -np.inf)[:24])
    train("sequential", ids)
    if compare is not None:
        for name, chosen in compare(p, ids, spent, checks).items():
            train(name, chosen)
    for name, rule, active in plans:
        for variant, plan in (("fixed", DEFAULT), ("active", active)):
            ids, _ = collect(
                p, order, rule, plan, review=checks if rule.review else None
            )
            train(f"{name}_{variant}", ids)
    return result


def previews(out):
    """Raw numerical contact sheet. No recipe or seed selected by appearance."""
    rows = []
    for i, effect in enumerate(EFFECTS):
        show = {}
        experiment(effect, 400000 + 1000 * i, fixed_plans(), show=show)
        rows.append(show)
    sheet(
        out / "pixels.png",
        rows,
        ("off", "sequential", "free_fixed", "free_active", "review_active", "goal"),
    )


def sheet(path, rows, columns):
    from PIL import Image

    pictures = []
    for show in rows:
        # A blank tile would indicate an underfilled cache.
        panels = [
            show.get(key, np.zeros_like(show["off"])).reshape(SIDE, SIDE, 3)
            for key in columns
        ]
        pictures.append(np.hstack(panels))
    values = np.rint(255 * np.clip(np.vstack(pictures), 0.0, 1.0)).astype(np.uint8)
    sheet = Image.fromarray(values)
    sheet.resize((sheet.width * 4, sheet.height * 4), Image.Resampling.NEAREST).save(
        path
    )


def study(out):
    plans = fixed_plans()
    report = {}
    with (out / "pixels.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["effect", "seed", "arm", "working", "scenes", "alpha"])
        for k, effect in enumerate(EFFECTS):
            rows = []
            for j in range(N_TEST):
                seed = 400000 + 1000 * k + j
                result = experiment(effect, seed, plans)
                rows.append(result)
                for name, row in result.items():
                    writer.writerow([effect, seed, name, *row])
            work = {a: np.array([r[a][0] for r in rows]) for a in rows[0]}
            report[effect] = {
                "working": {a: int(v.sum()) for a, v in work.items()},
                "clean_pass": bool(work["clean"].mean() >= 0.95),
                "active_vs_fixed": {
                    arm: paired((work[arm + "_active"] - work[arm + "_fixed"])[None, :])
                    for arm in ("free", "review")
                },
            }
    dump(out / "pixels.json", report)
    previews(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study(args.out)
