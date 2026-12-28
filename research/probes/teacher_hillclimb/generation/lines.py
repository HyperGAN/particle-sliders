"""Fit RGB changes to native-resolution stroke features using the paid ink examples."""

import numpy as np

from .. import archive, field_control
from ..archive import require
from ..policy import COUNT
from . import color, ink, palette, prints, render, retry, units, votes

KNOTS = np.array([0.0, 0.015, 0.035, 0.06, 0.09, 0.13, 0.19, 0.3, 0.55, 1.0])
TIPS = ("fine", "broad")
CURVES = ("median", "light", "coverage", "strokes")
CANDIDATES = tuple(f"{tip}/{curve}" for curve in CURVES for tip in TIPS)
PRIORS = tuple(f"{tip}/prior" for tip in TIPS)
BINS = 100
IDENTITY = np.zeros((13, 3))
MONO = np.zeros_like(IDENTITY)
MONO[:3] = np.outer(palette.LUMA, np.ones(3)) - np.eye(3)
# A fairly high contrast authored pen on white paper. No positive, neutral
# histogram or selection decisions determine these colors.
PRIOR = np.repeat(
    np.array([0.025, 0.025, 0.04, 0.08, 0.42, 0.91, 0.99, 0.99, 0.99, 0.99])[:, None],
    3,
    axis=1,
)
BLOCKS = {"development": "first", "test": "second"}
BASE_SEED = 2420000


def rgb(cache, i, *args):
    return color.codes(render.load(cache, i, *args)) / 255.0


def choices(source, block):
    """Use the original selector and purchases. No access to evaluation votes."""
    orders, rows = ink.lock(ink.reader(source))
    require(
        orders == archive.read(source / "ink-paid.json")
        and list(votes.records(source / "ink-choices.csv", prints.HEAD))
        == [list(map(str, r)) for r in rows],
        "changed ink purchases or selector",
    )
    selected = {
        a: tuple((i, k) for b, _, arm, _, i, k in rows if b == block and a == arm)
        for a in ink.ARMS
    }
    ids = tuple(i for i, _ in selected["wide"])
    require(
        len(set(ids)) == len(ids) == COUNT
        and ids == tuple(i for i, _ in selected["balanced"]),
        "incomplete or different subjects",
    )
    schedule = retry.schedule(32, 710003 + 1000 * prints.BLOCKS.index(block))
    selected["first"] = tuple(
        (i, int(schedule[prints.indices(block).index(i), 0])) for i in ids
    )
    require(
        {(i, "ink", k) for i, k in selected["first"]}
        <= ink.pairs(block, ink.schedules(block)["wide"]),
        "first attempt not paid for",
    )
    return selected


def verify(cache, source):
    expected = archive.read(source / "ink-source.json")
    neutral = [(i, "off", 0) for b in prints.BLOCKS for i in prints.indices(b)]
    positive = [x for b in prints.BLOCKS for x in ink.jobs(b)]
    require(
        render.verify_cache(cache, [*neutral, *positive]) == expected,
        "unrecognized drawing inputs",
    )


def blur(a, r):
    """Separable reflected box average, radius r, preserving image size."""
    for _ in range(2):
        edge = np.pad(a, ((0, 0), (r, r)), mode="reflect")
        total = np.pad(edge.cumsum(axis=1), ((0, 0), (1, 0)))
        a = ((total[:, 2 * r + 1 :] - total[:, : -2 * r - 1]) / (2 * r + 1)).T
    return a.copy()


def percentile(score):
    """Rank dark strokes first. Give ties the same midrank."""
    values = score.ravel()
    order = np.argsort(values, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1, len(order)]
    mid = (boundaries[1:] + boundaries[:-1]) / (2.0 * len(order))
    result = np.empty(len(order))
    result[order] = np.repeat(mid, np.diff(boundaries))
    return result.reshape(score.shape)


def ranks(base, tip):
    require(
        tip in (*TIPS, "tone")
        and base.ndim == 3
        and base.shape[2] == 3
        and min(base.shape[:2]) >= 16
        and np.isfinite(base).all(),
        "invalid image or line width",
    )
    y = base @ palette.LUMA
    if tip == "tone":
        return percentile(y)
    # Fine looks for narrow dark ridges. Broad compares a small area with
    # a larger neighborhood. No threshold or learned ink colors enter here.
    local = y if tip == "fine" else blur(y, 1)
    nearby = blur(y, 2 if tip == "fine" else 4)
    wide = blur(y, 8 if tip == "fine" else 12)
    score = (local - nearby) / (0.12 + nearby) + 0.4 * (local - wide) / (0.12 + wide)
    # Avoid roundoff ordering two perfectly flat regions differently.
    return percentile(np.round(score, 10))


def fields(base, rank):
    """Three input channels and ten linear interpolation weights summing to one."""
    require(
        base.shape[:-1] == rank.shape
        and base.shape[-1] == 3
        and np.isfinite(base).all()
        and np.all((rank >= 0) & (rank <= 1)),
        "bad rank or color field",
    )
    z = rank.ravel()
    left = np.clip(np.searchsorted(KNOTS, z, side="right") - 1, 0, len(KNOTS) - 2)
    alpha = (z - KNOTS[left]) / (KNOTS[left + 1] - KNOTS[left])
    x = np.zeros((len(z), 13))
    x[:, :3] = base.reshape(-1, 3)
    row = np.arange(len(z))
    x[row, 3 + left] = 1 - alpha
    x[row, 4 + left] = alpha
    return x


def apply(base, x, w, strength=1.0):
    require(
        x.shape == (base.size // 3, 13)
        and w.shape == (13, 3)
        and np.isfinite(w).all()
        and np.isfinite(strength)
        and np.array_equal(x[:, :3], base.reshape(-1, 3)),
        "invalid stroke map",
    )
    return base + strength * (x @ w).reshape(base.shape)


def profile(image):
    """RGB means in 100 equal-mass bins and one local dark-line fraction."""
    a = image.reshape(-1, 3)
    require(
        len(a) >= BINS and np.isfinite(a).all() and np.all((a >= 0) & (a <= 1)),
        "invalid ink colors",
    )
    order = np.argsort(a @ palette.LUMA, kind="stable")
    edges = np.arange(BINS + 1) * len(a) // BINS
    means = np.add.reduceat(a[order], edges[:-1], axis=0) / np.diff(edges)[:, None]
    y = image @ palette.LUMA
    local = blur(y, 4)
    fraction = ((local - y) > 0.3 * (0.12 + local)).mean()
    return np.vstack([means, np.full(3, fraction)])


def curve(profiles, kind):
    """Put a chosen set of positive colors on a common percentile scale."""
    require(
        kind in CURVES
        and profiles.shape == (COUNT, BINS + 1, 3)
        and np.isfinite(profiles).all()
        and np.all(profiles[:, -1, :] == profiles[:, -1, :1])
        and np.all((profiles >= 0) & (profiles <= 1)),
        "invalid tone curve or teaching colors",
    )
    lines = profiles[:, -1, 0]
    profiles = profiles[:, :-1]
    if kind == "light":
        # Favor pale paper while keeping the darkest tones. Break equal
        # brightness scores by profile value so no input position matters.
        def value(v):
            y = v @ palette.LUMA
            return float(y.mean() - y[:3].mean()), v.tobytes()

        profiles = np.stack(sorted(profiles, key=value)[-4:])
    palette_curve = np.median(profiles, axis=0)
    if kind in ("coverage", "strokes"):
        dark = palette_curve[0]
        light = palette_curve[-1]
        cutoff = (0.72 * dark + 0.28 * light) @ palette.LUMA
        coverage = np.clip(((palette_curve @ palette.LUMA) < cutoff).mean(), 0.04, 0.24)
        if kind == "strokes":
            coverage = np.clip(np.median(lines), 0.04, 0.24)
        fraction = np.clip(KNOTS / coverage - 0.5, 0.0, 1.0)
        return dark + fraction[:, None] * (light - dark)
    axis = (np.arange(BINS) + 0.5) / BINS
    return np.column_stack([np.interp(KNOTS, axis, ch) for ch in palette_curve.T])


def weight(colors):
    """Turn a ten-color curve into a residual from the original photograph."""
    require(colors.shape == (len(KNOTS), 3) and np.isfinite(colors).all(), "bad curve")
    return np.vstack([-np.eye(3), colors])


def patch(i, side):
    """Fix one native patch per chosen neutral before defining any targets."""
    rng = np.random.default_rng([BASE_SEED, i])
    u, v = rng.integers(side - 64 + 1, size=2)
    return np.s_[u : u + 64, v : v + 64]


def digest(*items):
    return archive.digest(b"".join(a.astype("<f8").tobytes() for a in items))


def read(cache, source, stage):
    verify(cache, source)
    selected = choices(source, BLOCKS[stage])
    arms = ("wide",) if stage == "development" else ("wide", "balanced", "first")
    curves = {name: [] for name in (*arms, "neutral")}
    features = {k: [] for k in (*TIPS, "tone")}
    paired = []
    for j, (i, _) in enumerate(selected["wide"]):
        base = rgb(cache, i)
        sub = patch(i, len(base))
        curves["neutral"].append(profile(base))
        for tip, entry in features.items():
            entry.append(fields(base[sub], ranks(base, tip)[sub]))
        for arm in arms:
            a, k = selected[arm][j]
            require(a == i, "changed neutral ordering")
            on = rgb(cache, i, "ink", k)
            curves[arm].append(profile(on))
            if arm == "wide":
                paired.append((on[sub] - base[sub]).reshape(-1, 3))
    return (
        {a: np.stack(z) for a, z in features.items()},
        np.stack(paired),
        {a: np.stack(z) for a, z in curves.items()},
    )


def ridge(g, h):
    """The cheap alternative uses the same patches and targets, in original units."""
    return np.linalg.solve(g + 0.001 * np.eye(len(g)), h)


def observations(x, y):
    a = x.reshape(-1, 13)
    b = y.reshape(-1, 3)
    return a.T @ a, a.T @ b


def lesson(x, y):
    a, b, m = units.change_units(x, y, 13)
    return a, b, {"scale": m, "digest": digest(a, b), "config": field_control.locked()}
