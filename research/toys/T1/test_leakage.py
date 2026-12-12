"""T1-leakage: the shipped symmetric LM gate rejects shared, off-axis and tiny displacements."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.check_slider_gate import check_leakage

pytestmark = pytest.mark.research
SEEDS = range(5)
MIN_WINS = 4
MIN_MEAN_MARGIN = 0.79
BOUNDARIES = {"cos_dplus_dminus": (-0.81, -0.79),
              "cos_dplus_caption_axis": (0.51, 0.49),
              "cos_dminus_caption_axis": (-0.51, -0.49),
              "dplus_norm": (0.031, 0.029)}


def measurements(plus, minus, axis):
    """The probe reports three cosines and relative magnitude; neutral has unit norm."""
    plus_norm = float(np.linalg.norm(plus))
    minus_norm = float(np.linalg.norm(minus))
    return {
        "cos_dplus_dminus": float(plus @ minus) / (plus_norm * minus_norm),
        "cos_dplus_caption_axis": float(plus @ axis) / plus_norm,
        "cos_dminus_caption_axis": float(minus @ axis) / minus_norm,
        "dplus_norm": plus_norm,
    }


def test_symmetric_lm_leakage_decisions(tmp_path, monkeypatch):
    # Substitute only native model I/O. All four decision thresholds run in check_leakage.
    sidecar = tmp_path / f"{tmp_path.name}_last.json"
    sidecar.write_text("{}")
    probe = SimpleNamespace(DEFAULT_MODEL=tmp_path, json_sidecar=lambda path: {},
                            _load_rows=lambda path: ([{}], {}), _wrap=Mock(), measure=Mock())
    monkeypatch.setitem(sys.modules, "probe_pole_leakage", probe)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=Mock(), AutoTokenizer=Mock()))
    monkeypatch.setattr(sys, "path", list(sys.path))
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        axis, cross = np.linalg.qr(rng.normal(size=(4, 2)))[0].T
        gain = rng.uniform(0.05, 0.5)
        arms = {"on_axis": (gain * axis, -gain * axis),
                "shared": (gain * axis, gain * axis),
                "off_axis": (gain * cross, -gain * cross),
                "tiny": (0.01 * axis, -0.01 * axis)}
        accepted = {}
        for name, (plus, minus) in arms.items():
            probe.measure.return_value = measurements(plus, minus, axis)
            accepted[name], _ = check_leakage(tmp_path, tmp_path / "synthetic", 0, 0)
        # These tuples are feasible Gram matrices. Crossing any one threshold
        # leaves the other three fixed and on the passing side.
        boundary = {}
        for field, (inside, outside) in BOUNDARIES.items():
            base = {"cos_dplus_dminus": -0.85, "cos_dplus_caption_axis": 0.70,
                    "cos_dminus_caption_axis": -0.70, "dplus_norm": gain}
            outcomes = []
            for value in (inside, outside):
                probe.measure.return_value = {**base, field: value}
                passed, _ = check_leakage(tmp_path, tmp_path / "synthetic", 0, 0)
                outcomes.append(passed)
            boundary[field] = outcomes
        rows.append({"seed": seed, "accepted": accepted, "boundary": boundary})
    if dest := os.getenv("RESEARCH_METRICS_DIR"):
        (Path(dest) / "T1-leakage.json").write_text(json.dumps({"rows": rows}))
    margins = [int(a["on_axis"]) - int(any(a[k] for k in ("shared", "off_axis", "tiny")))
               for a in (r["accepted"] for r in rows)]
    assert sum(m == 1 for m in margins) >= MIN_WINS
    assert np.mean(margins) > MIN_MEAN_MARGIN
    assert all(pair == [True, False] for r in rows for pair in r["boundary"].values())
