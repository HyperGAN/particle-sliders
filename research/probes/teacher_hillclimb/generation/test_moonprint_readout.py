"""Exercise the archived display audit on repeated synthetic RGB tiles."""

import csv
from shutil import copyfile

import numpy as np
import pytest

from .. import archive, study
from . import ballot, color, decoder, moonprint, simulate, standards, votes
from . import moonprint_readout as m

pytestmark = pytest.mark.research


def test_receipts_and_shared_visual_pairs(tmp_path, monkeypatch):
    # One small tile repeated across the field. All but two game outputs
    # deliberately coincide with either the clean target or identity.
    root = tmp_path
    for name in (
        "anima-choices.csv",
        moonprint.PLAN,
        "color-reference.json",
        "print-dev.csv",
    ):
        copyfile(simulate.DATA / name, root / name)
    goal = standards.standards(root)["cyan"]
    good = ("exact", "mean", "shared")
    path = root / moonprint.PARAMETERS
    with path.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(decoder.COLUMNS)
        for case in moonprint.design(root):
            for learner, seed in case.attempts():
                w = goal if case.target in good else goal * 0
                writer.writerow([*case.head(learner, seed), *w.ravel()])
    tile = np.random.default_rng(703).uniform(0, 1, (64, 64, 3))
    original = color.full_gram
    monkeypatch.setattr(color, "full_gram", lambda x: 64 * original(x))
    monkeypatch.setattr(
        moonprint, "private", lambda _, s: (moonprint.checked(s), lambda *args: tile)
    )
    m.measure(root, root, None)
    pairs = list(ballot.material(root, None, "moonprint-votes"))
    assert len(pairs) == 128
    with (root / m.VOTES).open("w") as f:
        writer = csv.writer(f)
        writer.writerow(votes.HEAD)
        for key, (off, on) in pairs:
            for reader in votes.READERS:
                writer.writerow(
                    [*key, reader, 0, 2 * int(not np.array_equal(off, on)), 1, 1]
                )
    m.seal(root, root)
    report = m.evaluate(root)
    assert report["decision"]["passes"]
    assert report["visual"]["distinct_pairs"] == 128
    seen = report["visual"]["counts"]
    assert seen["palette"]["mean_wins"] == 64
    assert seen["fast_mean"]["mean_losses"] == 0
    assert seen["identity"]["useful"] == 0
    assert seen["exact"]["by_group"] == [16] * 4
    seen["palette"]["useful"] = 64
    assert not m.decision(report["fits"], seen, report["controls"])["passes"]
    with (root / m.VOTES).open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="votes"):
        m.evaluate(root)
    metadata = archive.read(root / m.MEASURE)
    metadata["moments"]["0"][0][0] += 1
    study.dump(root / m.MEASURE, metadata)
    with pytest.raises(ValueError, match="stale"):
        m.checked(root)


def test_controls_and_required_effect_beating_neutrals():
    measures = {str(k): {"working": k == 1} for k in (0.0, 0.5, 1.0, 2.0)}
    seen = {
        k: {
            "working": k in ("exact", "mean"),
            "useful": 64 * int(k in ("exact", "mean")),
        }
        for k in m.INSPECT
    }
    n = {
        "stock": {
            k: {"working": 3 * int(v["working"]), "other": 0} for k, v in seen.items()
        }
    }
    assert m.decision(n, seen, measures)["passes"]
    n["stock"]["mean_neutral"]["working"] = 3
    assert not m.decision(n, seen, measures)["passes"]
    n["stock"]["mean_neutral"]["working"] = 0
    n["stock"]["mean"]["other"] = 1
    assert not m.decision(n, seen, measures)["passes"]
    n["stock"]["mean"]["other"] = 0
    seen["identity"]["useful"] = 9
    assert not m.decision(n, seen, measures)["passes"]
