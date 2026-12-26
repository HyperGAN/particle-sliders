"""A matched conditional-response task with known effects and imperfect readers.

Each scene belongs to a framing group and has two continuous features unrelated
to the request. A frozen neutral model gives eight response coordinates. Each
treatment may achieve only part of the change, imitate it with an unrelated cue,
or damage something else. Only the selected paired differences train an adapter.
"""

from dataclasses import dataclass

import numpy as np

from .admission import sequential
from .policy import COUNT, TREATMENTS, Pool, evidence

CAP = 64
N_GROUP = 4
ALPHAS = np.arange(13, 37) / 20  # includes the nominal 1.0
GAIN_TOLERANCE = 0.25
SPILL_LIMIT = 0.15
SCENE_FLOOR = 0.80
GROUP_FLOOR = 0.50


@dataclass(frozen=True)
class Family:
    name: str
    # Fraction of attempts producing an imitative cue, cue credit from
    # the primary reader and standard deviation of its measurement error.
    imitation: float
    credit: float
    noise: float
    skew: bool = False
    global_style: bool = False
    review_noise: float = 0.13


DEVELOPMENT = (
    Family("plain", 0.08, 0.15, 0.08),
    Family("lookalike", 0.36, 0.85, 0.09),
    Family("rare-framing", 0.18, 0.45, 0.10, skew=True),
    Family("whole-scene", 0.20, 0.60, 0.10, global_style=True),
)
UNSEEN = (
    Family("noisy", 0.23, 0.50, 0.22, skew=True, review_noise=0.28),
    Family("misleading", 0.35, 1.25, 0.12, global_style=True, review_noise=0.20),
)
FAMILIES = DEVELOPMENT + UNSEEN


@dataclass(frozen=True)
class Panel:
    x: np.ndarray
    goal: np.ndarray
    neutral: np.ndarray


@dataclass(frozen=True)
class Request:
    seed: int
    family: str
    pool: Pool
    review: np.ndarray
    clear: np.ndarray
    sequential: list
    x: np.ndarray
    responses: np.ndarray
    clean: Panel
    calibration: Panel
    test: Panel

    def training(self, ids):
        idx = np.asarray(ids, dtype=int)
        scenes = idx // TREATMENTS
        if (
            len(idx) != COUNT
            or len(set(scenes)) != COUNT
            or (idx < 0).any()
            or not self.pool.valid.ravel()[idx].all()
        ):
            raise ValueError("Need 16 distinct matched teachers")
        return self.x[scenes], self.responses.reshape(-1, 8)[idx]


def _rotation(rng):
    return np.linalg.qr(rng.normal(size=(4, 4)))[0]


def _grades(score):
    return np.digitize(score, [0.25, 0.78])


def make(family, seed, *, full_stream=False):
    """Independent streams for training, clean controls, calibration and final scenes."""
    draws = np.random.SeedSequence(seed).spawn(5)
    rng = np.random.default_rng(draws[0])
    inputs = _rotation(rng)
    # Local changes affect a single requested site. A global style uses a
    # dense orthogonal pattern across sites. Other coordinates are protected.
    targets = _rotation(rng) if family.global_style else np.eye(4)
    targets = np.pad(targets, ((0, 0), (0, 4)))
    base = rng.normal(size=(6, 8))

    def panel(frame, stream):
        r = np.random.default_rng(stream)
        x = np.column_stack((inputs[frame], r.normal(0, 0.25, (len(frame), 2))))
        return Panel(x, targets[frame], x @ base)

    frame = rng.choice(4, CAP, p=[0.50, 0.25, 0.16, 0.09] if family.skew else None)
    train = panel(frame, draws[1])
    shape = (CAP, TREATMENTS)
    # Three paraphrases share scene difficulty and noise in the neutral reading.
    difficulty = rng.normal(0, 0.17, (CAP, 1))
    strength = 0.78 + difficulty + rng.normal(0, 0.20, shape)
    strength += np.array([-0.13, 0.0, 0.12])
    fake = rng.random(shape) < family.imitation
    cue = fake * rng.uniform(0.35, 0.80, shape)
    strength = np.clip(strength - 0.75 * cue, 0.0, 1.25)
    # A lookalike edits a protected channel consistently across scenes.
    # Other changes include ordinary drift and independent drawing defects.
    drift = np.abs(rng.normal(0.07, 0.09, shape))
    defect = rng.exponential(0.038, shape)
    response = strength[..., None] * train.goal[:, None, :]
    response[..., 4] += cue
    response[..., 5] += drift
    response[..., 6] += defect * rng.choice([-1.0, 1.0], shape)
    response += rng.normal(0, 0.013, (*shape, 8))

    # These are noisy, separate measurements. The selector cannot access
    # strength, cue, drift, defect, the requested vector or any test outputs.
    off = np.clip(rng.beta(1.5, 10.0, (CAP, 1)), 0.0, 1.0)
    on = np.clip(
        off
        + (1 - off) * (0.85 * strength + family.credit * cue)
        + rng.normal(0, family.noise, shape),
        0.0,
        1.0,
    )
    broken_off = rng.uniform(0.01, 0.10, (CAP, 1))
    broken = np.clip(broken_off + defect + rng.normal(0, 0.028, shape), 0.0, 1.0)
    # The pair reader is less sensitive to the cue when the whole scene
    # is allowed to change. Some preservation scores are therefore misleading.
    sensitivity = 0.15 if family.global_style else 0.50
    matched = np.clip(
        0.96 - drift - sensitivity * cue + rng.normal(0, 0.085, shape), 0.0, 1.0
    )
    quality = np.minimum(np.minimum(1 - broken_off, 1 - broken), matched)
    quality = np.minimum(quality, np.clip(1 - (broken - broken_off) / 0.30, 0.0, 1.0))
    structural = (rng.random(shape) > 0.05) & (rng.random((CAP, 1)) > 0.05)
    passed = structural & (off <= 0.5) & (quality >= 0.5)
    admitted, spent = sequential(np.where(passed, (on - off) * quality, -np.inf))
    take = slice(0, CAP if full_stream else spent)
    pool = Pool(
        frame[take],
        off[take, 0],
        on[take],
        quality[take],
        matched[take],
        (passed & (on > off))[take],
    )
    # Additional evidence comes from one fallible concept-specific check on
    # the two original roles. A changed reliability is held out from tuning.
    off_grade = _grades(off + rng.normal(0, family.review_noise, off.shape))
    on_grade = _grades(
        off
        + (1 - off) * (strength + 0.1 * cue)
        + rng.normal(0, family.review_noise, shape)
    )
    review = evidence(off_grade, on_grade)
    clean, calibration, test = [
        panel(np.repeat(np.arange(N_GROUP), n), stream)
        for n, stream in zip([4, 6, 16], draws[2:], strict=True)
    ]
    return Request(
        seed,
        family.name,
        pool,
        review[take],
        ((off_grade < 2) & (on_grade == 2))[take],
        admitted,
        train.x[take],
        response[take],
        clean,
        calibration,
        test,
    )


def fit(x, y, *, seed):
    """Cheap non-adversarial learner. This does not implement the ParticleGAN game."""
    return np.linalg.solve(x.T @ x + 0.01 * np.eye(x.shape[1]), x.T @ y)


def render(panel, w, alpha):
    if alpha == 0.0:
        return panel.neutral.copy()
    return panel.neutral + alpha * (panel.x @ w)


def measure(panel, delta):
    gain = (delta * panel.goal).sum(-1)
    spill = np.linalg.norm(delta - gain[..., None] * panel.goal, axis=-1)
    good = (np.abs(gain - 1) <= GAIN_TOLERANCE) & (spill <= SPILL_LIMIT)
    return good, gain, spill


def calibrate(panel, w):
    predictions = ALPHAS[:, None, None] * (panel.x @ w)
    good, gain, spill = measure(panel, predictions)
    error = ((gain - 1) ** 2 + spill**2).mean(-1)
    # Maximize passes, then minimize squared error, then take lower alpha.
    return float(ALPHAS[np.lexsort((ALPHAS, error, -good.sum(-1)))[0]])


@dataclass(frozen=True)
class Outcome:
    working: bool
    scenes: int
    damage: int
    nominal: bool
    alpha: float


def works(good):
    counts = good.reshape(N_GROUP, -1).mean(1)
    return bool(good.mean() >= SCENE_FLOOR and counts.min() >= GROUP_FLOOR)


def evaluate(panel, w, alpha):
    off = render(panel, w, 0.0)
    delta = render(panel, w, alpha) - off
    half = render(panel, w, 0.5 * alpha) - off
    if off.tobytes() != panel.neutral.tobytes() or not np.allclose(
        half * 2, delta, atol=1e-12, rtol=0
    ):
        raise ValueError("OFF or interpolation violation")
    good, _, spill = measure(panel, delta)
    nominal = measure(panel, render(panel, w, 1.0) - off)[0]
    return Outcome(
        works(good),
        int(good.sum()),
        int((spill > SPILL_LIMIT).sum()),
        works(nominal),
        alpha,
    )


def run(task, ids, learner=fit):
    if ids is None:
        x, y = task.clean.x, task.clean.goal
    elif len(ids) < COUNT:
        return Outcome(False, 0, 0, False, 0.0)
    else:
        x, y = task.training(ids)
    w = learner(x, y, seed=task.seed)
    return evaluate(task.test, w, calibrate(task.calibration, w))
