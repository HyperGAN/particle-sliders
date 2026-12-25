"""Panel-aware metrics and cross-fitted ranking. Inputs are scalar evidence only."""

from __future__ import annotations

import csv
import itertools
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

COMMON = {
    "clip": ("clip_gain",),
    "direction": ("siglip_direction", "clip_direction"),
    "fidelity": ("siglip_match", "clip_match", "subject"),
    "patch": ("patch", "low_patch"),
    "pixels": ("change", "edge_change"),
    "detail": ("detail", "contrast", "overshoot"),
    "quality": ("siglip_quality", "clip_quality"),
}
PROMPT = {
    "target": ("siglip_target", "clip_target"),
    "foil": ("siglip_contrast", "clip_contrast"),
    "foil_direction": ("siglip_contrast_direction", "clip_contrast_direction"),
}
PENALTIES = (0.01, 0.1, 1.0, 10.0)
SCALES = (0.25, 0.5, 1.0)
EPS = 1e-10


@dataclass(frozen=True, order=True)
class Rule:
    """Interactions alter slopes only. No free bonus for a particular generator."""

    blocks: tuple[str, ...] = ()
    penalty: float = 1.0
    generator: float = 0.0
    prompt: float = 0.0

    def to_dict(self):
        return {**asdict(self), "blocks": list(self.blocks)}

    @classmethod
    def from_dict(cls, row):
        return cls(**{**row, "blocks": tuple(row["blocks"])})

    def __post_init__(self):
        if (
            self.penalty not in PENALTIES
            or self.generator not in (0.0, *SCALES)
            or self.prompt not in (0.0, *SCALES)
        ):
            raise ValueError("unrecognized tuning settings")
        if not set(self.blocks) <= (COMMON.keys() | PROMPT.keys()) or len(self.blocks) != len(
            set(self.blocks)
        ):
            raise ValueError("unexpected feature family")

    def names(self, native):
        columns = ["siglip_gain"]
        if native:
            columns.append("studio_gain")
        for key in self.blocks:
            columns.extend((COMMON | PROMPT)[key])
        return columns


def read_rows(path: Path, *, include_test=False):
    with path.open(encoding="utf-8", newline="") as stream:
        return [r for r in csv.DictReader(stream) if include_test or int(r["fold"]) >= 0]


class Panels:
    """Keep row, panel and pair weights separate. One informative request is one vote."""

    def __init__(self, rows):
        if not rows:
            raise ValueError("empty input")
        rows = sorted(rows, key=lambda r: (r["panel"], r["item"]))
        self.rows = rows
        self.native = "studio_gain" in rows[0]
        self.ref = np.array([float(r["reference"]) for r in rows])
        self.models = np.array([r["model"] for r in rows])
        self.intents = np.array([r["vibe"] or r["kind"] for r in rows])
        self.x = {
            k: np.array([float(r[k]) for r in rows])
            for k in Rule(tuple(COMMON) + tuple(PROMPT)).names(self.native)
        }
        if not all(np.isfinite(x).all() for x in [*self.x.values(), self.ref]):
            raise ValueError("missing or non-finite evidence")
        self.names, first, self.idx = np.unique(
            [r["panel"] for r in rows], return_index=True, return_inverse=True
        )
        self.n = len(first)
        self.groups = np.array([rows[i]["group"] for i in first])
        self.folds = np.array([int(rows[i]["fold"]) for i in first])
        self.vibes = np.array([rows[i]["vibe"] for i in first])
        self.kinds = np.array([rows[i]["kind"] for i in first])
        if len({(g, f) for g, f in zip(self.groups, self.folds)}) != len(set(self.groups)):
            raise ValueError("group spans multiple folds")
        all_pairs = []
        for start, end in zip(first, [*first[1:], len(rows)]):
            panel = rows[start:end]
            if len(panel) < 2 or len({r["item"] for r in panel}) != len(panel):
                raise ValueError("need at least two distinct items per panel")
            for key in ("vibe", "group", "fold", "kind"):
                if len({r[key] for r in panel}) > 1:
                    raise ValueError(f"{key} changes within a panel")
            all_pairs.extend(itertools.combinations(range(start, end), 2))
        self.a, self.b = np.array(all_pairs).T
        self.panel = self.idx[self.a]
        self.sign = np.sign(self.ref[self.a] - self.ref[self.b])
        self.counts = np.bincount(self.panel, self.sign != 0, minlength=self.n)
        self.weights = np.sqrt((self.sign != 0) / np.maximum(1, self.counts[self.panel]))
        self.gold = self.is_top(self.ref)

    def is_top(self, scores):
        peaks = np.full(self.n, -np.inf)
        np.maximum.at(peaks, self.idx, np.where(np.isfinite(scores), scores, -np.inf))
        return scores >= peaks[self.idx] - EPS

    def metrics(self, scores, *, same_model=False):
        """Return vectors of agreement and top-set credit, one per panel."""
        diff = scores[self.a] - scores[self.b]
        correct = (np.where(np.abs(diff) <= EPS, 0, np.sign(diff)) * self.sign + 1) / 2
        use = (self.sign != 0) & np.isfinite(diff)
        if same_model:
            use &= self.models[self.a] == self.models[self.b]
        sums = np.bincount(self.panel[use], correct[use], minlength=self.n)
        counts = np.bincount(self.panel[use], minlength=self.n)
        hit = np.divide(sums, counts, out=np.full(self.n, np.nan), where=counts > 0)
        best = self.is_top(scores)
        top = np.bincount(self.idx, best & self.gold, minlength=self.n)
        den = np.bincount(self.idx, best, minlength=self.n)
        return hit, np.divide(top, den, out=np.full(self.n, np.nan), where=den > 0)

    def control(self):
        return self.x["studio_gain" if self.native else "siglip_gain"]


@dataclass
class Fitted:
    names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    shared: np.ndarray
    generator: dict[str, np.ndarray]
    prompt: dict[str, np.ndarray]

    def score(self, data: Panels):
        values = np.column_stack([data.x[k] for k in self.names])
        return self.predict(values, data.models, data.intents)

    def predict(self, values, models, intents):
        models, intents = np.asarray(models), np.asarray(intents)
        if len(values) != len(models) or len(values) != len(intents):
            raise ValueError("evidence and context lengths differ")
        if values.ndim != 2 or values.shape[1] != len(self.names):
            raise ValueError("wrong feature count")
        if not np.isfinite(values).all():
            raise ValueError("evidence must be finite")
        x = (values - self.mean) / self.scale
        y = x @ self.shared
        for effects, keys in ((self.generator, models), (self.prompt, intents)):
            for key, delta in effects.items():
                use = keys == key
                y[use] += x[use] @ delta
        return y


def fit(data: Panels, train, rule: Rule):
    """Regress the signed ordering on differences, normalized inside the training split."""
    if np.asarray(train).dtype != np.bool_ or np.shape(train) != (data.n,):
        raise ValueError("expected one training flag per panel")
    if np.any(data.folds[train] < 0):
        raise ValueError("reserved groups cannot be fitted")
    cols = rule.names(data.native)
    x = np.column_stack([data.x[k] for k in cols])
    use = train[data.idx]
    if not np.any(use) or not np.any(data.counts[train]):
        raise ValueError("no ordered training pairs")
    mu, sd = x[use].mean(axis=0), x[use].std(axis=0)
    sd[sd < 1e-7] = 1
    x = (x - mu) / sd
    blocks = [x]
    interactions = []
    for factor, keys in ((rule.generator, data.models), (rule.prompt, data.intents)):
        labels = np.unique(keys[use]).tolist() if factor else []
        interactions.append((factor, labels))
        for key in labels:
            blocks.append(factor * x * (keys == key)[:, None])
    full = np.column_stack(blocks)
    pairs = train[data.panel] & (data.sign != 0)
    weights = data.weights[pairs] / np.sqrt(np.sum(data.counts[train] > 0))
    diff = full[data.a[pairs]] - full[data.b[pairs]]
    a = weights[:, None] * diff
    b = weights * data.sign[pairs]
    w = np.linalg.solve(a.T @ a + rule.penalty * np.eye(a.shape[1]), a.T @ b)
    pieces = iter(w.reshape(len(blocks), len(cols)))
    shared = next(pieces)
    effects = [
        {key: strength * next(pieces) for key in labels} for strength, labels in interactions
    ]
    return Fitted(cols, mu, sd, shared, *effects)


def crossfit(data, train, rule):
    out = np.full(len(data.rows), np.nan)
    for k in np.unique(data.folds[train]):
        val = train & (data.folds == k)
        fitted = fit(data, train & ~val, rule)
        out[val[data.idx]] = fitted.score(data)[val[data.idx]]
    return out


def objective(data, train, scores):
    if not np.isfinite(scores[train[data.idx]]).all():
        raise ValueError("incomplete scoring")
    hit, top = data.metrics(scores)
    return round(float(np.nanmean(hit[train])), 12), round(float(np.mean(top[train])), 12)
