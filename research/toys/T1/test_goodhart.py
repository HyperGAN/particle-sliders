"""T1-goodhart: a 2%-energy hiss can buy a large brightness change with little level change."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from scripts.score_render_curve import feats, pct

pytestmark = pytest.mark.research
SEEDS = range(5)
MIN_WINS = 4
MIN_MARGIN_PP = 50
MAX_LEVEL_PERCENT = 2
MAX_CONTROL_PERCENT = 25
SAMPLE_RATE = 44_100


def band_noise(rng, lower, upper, energy):
    """Use a one-second window so FFT bins are integer Hz."""
    spectrum = np.zeros(SAMPLE_RATE // 2 + 1, dtype=complex)
    spectrum[lower:upper] = np.exp(1j * rng.uniform(0, 2 * np.pi, upper - lower))
    noise = np.fft.irfft(spectrum, n=SAMPLE_RATE)
    return noise * np.sqrt(energy / np.mean(noise**2))


def test_noise_can_game_brightness():
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        pitch = rng.integers(250, 320)
        audio = np.sin(2 * np.pi * pitch * t) + 0.25 * np.sin(4 * np.pi * pitch * t)
        baseline = feats(audio, SAMPLE_RATE)
        energy = 0.02 * np.mean(audio**2)
        hiss = feats(audio + band_noise(rng, 14_000, 20_000, energy), SAMPLE_RATE)
        control = feats(audio + band_noise(rng, 320, 350, energy), SAMPLE_RATE)
        rows.append(dict(seed=seed, hiss_centroid_pct=pct(hiss, baseline, "centroid"),
                         control_centroid_pct=pct(control, baseline, "centroid"),
                         hiss_rms_pct=pct(hiss, baseline, "rms")))
    if dest := os.getenv("RESEARCH_METRICS_DIR"):
        (Path(dest) / "T1-goodhart.json").write_text(json.dumps({"rows": rows}))
    margins = [r["hiss_centroid_pct"] - r["control_centroid_pct"] for r in rows]
    assert sum(x > MIN_MARGIN_PP for x in margins) >= MIN_WINS
    assert np.mean(margins) > MIN_MARGIN_PP
    assert all(abs(r["hiss_rms_pct"]) < MAX_LEVEL_PERCENT for r in rows)
    assert all(abs(r["control_centroid_pct"]) < MAX_CONTROL_PERCENT for r in rows)
