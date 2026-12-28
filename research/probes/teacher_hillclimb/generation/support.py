"""Estimate a common direction and disable only inputs the supplied map never uses."""

import numpy as np

from ..archive import require
from . import accent, collect, few_pairs, simulate, stream, teaching


def components(groups, pos):
    require(len(groups.ids) == 8 and 0 < len(pos) <= 6, "incomplete direction")
    gram = groups.gram.mean(0)
    raw = np.linalg.solve(groups.gram + 0.001 * np.eye(13), groups.products)
    strength = accent.length(gram, raw)
    return gram, raw, strength


def estimate(groups, pos, *, bounded=True):
    """Fit the direction jointly to the selected RGB rows, then choose its length."""
    if len(groups.ids) < 8:
        return np.empty(0, int), None, False
    gram, raw, strength = components(groups, pos)
    size = strength[pos]
    energy = (size**2).sum()
    if energy <= 1e-20:
        return groups.ids[pos], np.zeros((13, 3)), False
    center = (raw[pos] * size[:, None, None]).sum(0) / energy
    big, response, magnitude = accent.contributions(gram, center)
    consistent = accent.evidence(groups, pos) <= 0.25
    keep = (
        big
        | (response >= 0.2 * magnitude)
        | ((response >= 0.1 * magnitude) & consistent)
    )
    w = center * keep[:, None]
    remaining = accent.length(gram, w)
    if remaining <= 1e-10 or magnitude <= 1e-10:
        return groups.ids[pos], np.zeros((13, 3)), False
    desired = np.quantile(strength, 0.875)
    scale = desired / remaining
    restore = magnitude / remaining
    limited = bounded and not 0.8 <= restore <= 1.2
    if limited:
        scale = desired / magnitude * np.clip(restore, 0.8, 1.2)
    return groups.ids[pos], w * (0.95 * scale), limited


def run(start, edit, ask, *, seed, actions=None):
    """Purchase the same eight pairs and keep a complete audit trail."""
    inputs = collect.Purchases(start, edit)
    paid = stream.buy(
        collect.prompts(seed, actions), inputs.open, inputs.acquire, floor=8, required=8
    )
    groups, pos, answers = few_pairs.decide(
        inputs.table, paid, inputs.gram(), inputs.cross, 8, ask, source=simulate.DATA
    )
    return few_pairs.pack(inputs, paid, 8, groups, answers, *estimate(groups, pos))


def active(w):
    require(w.shape == (13, 3) and np.isfinite(w).all(), "invalid map")
    return np.any(w != 0, axis=1)


def restrict(inputs, w):
    """Leave the shape and order untouched. The mask is shared over all examples."""
    require(inputs.ndim == 3 and inputs.shape[-1] == 13, "invalid features")
    x = inputs.copy()
    x[:, :, ~active(w)] = 0
    return x


def demonstrate(w, *, source=simulate.DATA):
    x, y, scale = teaching.demonstrate(w, source=source)
    return restrict(x, w), y, scale
