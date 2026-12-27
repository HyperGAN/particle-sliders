"""Sampling variation for a small pilot shared across competing collection methods."""

from dataclasses import replace

import numpy as np
import pytest

from . import geometry, pilot, simulate

pytestmark = pytest.mark.research


def panel():
    jobs = np.zeros((2, len(pilot.stock.CELLS), pilot.game.N), int)
    sims = np.zeros((*jobs.shape, pilot.SIZE), int)
    return jobs, sims


def test_reordering_only_one_forecast_retains_its_total_but_breaks_pairing(tmp_path):
    for name, frozen in pilot.FROZEN.items():
        data = (simulate.DATA / name).read_bytes()
        assert pilot.archive.digest(data) == frozen
        (tmp_path / name).write_bytes(data)
    path = tmp_path / pilot.FILE
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines[1:], start=1):
        header, bits = line.rsplit(",", 1)
        if set(bits) == {"0", "1"}:
            lines[i] = header + "," + bits[1:] + bits[:1]
            assert lines[i] != line
            break
    else:
        pytest.fail("expected at least one mixed verdict")
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="changed pilot data in pilot-forecast"):
        pilot.evaluate(tmp_path)


def test_exact_paired_forecast_has_no_sampling_error():
    truth, sims = panel()
    truth[0, :, ::4] = 1
    truth[1, :, 1::4] = 1
    sims[...] = truth[..., None]
    results = pilot.compare(truth, sims)
    assert results["passes"] and results["interval_pp"] == [0, 0]
    assert results["changed"] == results["right_on_changes"] == 160
    assert results["predicted_changes_on_ties"] == 0
    with pytest.raises(ValueError, match="unpaired"):
        pilot.compare(truth, sims[:, :, :-1])


def test_pilots_resampled_once_per_edit_can_reverse_decision():
    truth, sims = panel()
    # Each pilot either predicts the same gain for every new request
    # of its edit or the same loss. Mean error is exactly zero.
    sims[0, ..., ::2] = 1
    sims[1, ..., 1::2] = 1
    observed = pilot.compare(truth, sims)
    assert observed["conditional"]["interval_pp"] == [0, 0]
    assert not observed["passes"]
    lo, hi = observed["interval_pp"]
    assert lo < -20 and hi > 20
    assert not observed["predicted_changes_on_ties"]


def test_resample_four_within_group_and_keep_methods_paired():
    truth, sims = panel()
    # The first pilot group says one thing and the second the opposite.
    # Resampling across pilot groups would create a spurious interval.
    sims[0, ..., : pilot.K] = 1
    sims[1, ..., pilot.K : 2 * pilot.K] = 1
    assert np.allclose(pilot.compare(truth, sims)["interval_pp"], 0)
    sims[1] = sims[0]
    assert pilot.compare(truth, sims)["passes"]
    sims[1] = 1
    assert not pilot.compare(truth, sims)["passes"]


def test_joint_prediction_reuses_a_single_filter_on_both_banks():
    job = simulate.draw("prismatic", "scarce", 930000, n=32)
    ids, coef = simulate.teachers(job, None)
    assert len(ids) == 16
    gram = job.gram[ids]
    fast = pilot.pixels.fit(gram, coef)
    bank = job.test
    errors = np.zeros((pilot.SIZE, 13, 3))
    errors[1::2] = -fast
    t = replace(job, gram=gram)
    outcomes = pilot.joint(t, np.arange(16), coef, bank, errors)
    for j, error in enumerate(errors):
        assert outcomes[j] == geometry.decisions(bank, fast + error, job.effect)[1]
    assert outcomes.sum() == pilot.SIZE // 2
    assert not pilot.joint(t, np.arange(15), coef[:-1], bank, errors).any()
    with pytest.raises(ValueError, match="zero reference"):
        pilot.joint(t, np.arange(16), coef, np.zeros_like(bank), errors)


def test_exactly_five_points_fails_and_intervals_use_unrounded_counts():
    from ..summarize import paired

    truth, sims = panel()
    sims[1, ..., 0] = 1
    screen = pilot.compare(truth, sims)
    # The only win depends on one pilot. Resampling the pilots broadens the interval.
    assert screen["interval_pp"][0] < -5 < screen["interval_pp"][1]
    assert screen["conditional"]["interval_pp"] == [-5, -5]
    assert not screen["passes"]
    err = np.random.default_rng(46).integers(-1, 2, sims.shape[1:])
    stored = paired(err.mean(-1))
    precise = pilot.fixed_pilot(err)
    assert [round(z, 3) for z in precise["interval_pp"]] == stored["interval_pp"]
    assert precise["interval_pp"] != stored["interval_pp"]
