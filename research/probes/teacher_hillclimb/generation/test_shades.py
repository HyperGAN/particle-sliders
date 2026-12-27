import numpy as np
import pytest

from . import render
from . import shade_readout as report
from . import shade_trial as trial

pytestmark = pytest.mark.research


def test_shade_training_precedes_independent_reference_images():
    requests = list(render.requests("shades", render.SHADES))
    assert len(requests) == len(set(requests)) == 256
    assert len(render.shades()) == 32
    for j, subject in enumerate(render.shades()):
        group = requests[8 * j : 8 * (j + 1)]
        assert [e for i, e, k in group] == list(render.SHADES)
        for scene, name, action in group:
            assert scene == 1000 + j
            assert render.side(scene) == 384 and render.seed(scene) == 1940000 + j
            assert action == 0
            assert render.prompt(scene, name, action) == (
                subject + ", monochrome photograph printed in " + render.SHADES[name]
            )
    with pytest.raises(ValueError):
        render.prompt(1000, "sepia", 0)
    with pytest.raises(ValueError):
        render.prompt(1001, "gold", 1)


def fixture(split):
    rows = []
    for i, e, k in trial.jobs(split):
        value = (i % 16 + trial.NAMES.index(e)) * 0.01
        r = {"grade": 2 if i % 16 < 10 else 1, "bands": [[value, 0, 0], [0, value, 0]]}
        rows.append([i, e, k, r])
    return {"rows": rows, "source": {**render.settings(), "renders": len(rows)}}


def test_no_reference_or_rejected_colors_in_specific_training():
    rule = trial.search.Rule(16, "trim25", 1)
    f = fixture(trial.PAID)
    before = list(trial.proposals(f, trial.PAID, rule))
    assert len(before) == 24
    for j, row in enumerate(before):
        active = row["arm"] == "all"
        assert row["seed"] == 1950000 + j // 3
        assert row["measurements"] == [16 if active else 10] * 2
        if row["arm"] == "crossed":
            partner = before[((j // 3) ^ 1) * 3]
            assert row["weight"] == partner["weight"]
            assert row["donor"] == partner["effect"]
    for _, _, _, r in f["rows"]:
        if r["grade"] == 1:
            r["bands"] = [[0.8, 0.1, 0], [0, 0.3, 0.3]]
    after = list(trial.proposals(f, trial.PAID, rule))
    assert all(
        (a == b) == (a["arm"] != "all") for a, b in zip(before, after, strict=True)
    )
    with pytest.raises(ValueError):
        list(trial.proposals(fixture(trial.CONTROL), trial.PAID, rule))


def test_missing_band_emits_a_failure_for_each_game_and_estimate():
    inputs = fixture(trial.PAID)
    for _, e, _, row in inputs["rows"]:
        if e == "rust":
            row["bands"][0] = None
    rows = list(trial.proposals(inputs, trial.PAID, trial.search.Rule(16, "trim25", 1)))
    cases = list(trial.design({"rows": rows, "level": 1}))
    assert [j for j, (c, w) in enumerate(cases) if not c.complete] == [0, 1, 5]
    for i, (case, w) in enumerate(cases):
        assert case.complete == (w is not None)
        if w is not None:
            assert np.isfinite(w).all()
        assert list(case.attempts()) == [("direct", None), ("stock", 1950000 + i // 3)]


def test_gates_include_controls_wrong_tint_each_family_and_both_comparisons():
    outcomes = {
        e: {
            a: {
                k: {"joint": a in ("specific", "exact", "all"), "wrong": {}}
                for k in ("stock", "direct")
            }
            for a in report.measurement.METHODS
        }
        for e in trial.NAMES
    }

    def result(ready=True):
        return report.decision(outcomes, ready)["stock"]

    assert result()["specific"] and not result()["selection"]
    assert not result(False)["specific"]
    outcomes["peach"]["exact"]["stock"]["wrong"] = {"subjects": ["silver"]}
    assert not result()["specific"]
    outcomes["peach"]["exact"]["stock"]["wrong"] = {}
    for name in trial.NAMES[:2]:
        outcomes[name]["specific"]["stock"]["joint"] = False
    assert not result()["specific"]
    outcomes["rust"]["specific"]["stock"]["joint"] = True
    for name in trial.NAMES[:4]:
        outcomes[name]["crossed"]["stock"]["joint"] = True
    assert not result()["specific"]
    assert report.decision(outcomes, True)["direct"]["specific"]


def test_first_bank_forecast_never_needs_a_new_fit(monkeypatch):
    from . import shade_measure as measure

    def planned(source, split):
        return {
            "level": 1,
            "rows": [
                {
                    "effect": e,
                    "arm": arm,
                    "weight": None if e == "gold" else np.eye(4, 3).tolist(),
                    "seed": 1950000 + index,
                }
                for index, e in enumerate(trial.NAMES)
                for arm in (trial.ARMS if split == trial.PAID else ("exact",))
            ],
        }

    def forbid_fit(*args):
        pytest.fail("forecast read new fitted parameters")

    monkeypatch.setattr(trial, "locked", planned)
    monkeypatch.setattr(trial, "fitted", forbid_fit)
    estimates = measure.before(trial.simulate.DATA)
    assert len(estimates) == 8 * 5
    assert all(k == "direct" for _, _, k in estimates)
    for arm in measure.METHODS:
        assert (estimates["gold", arm, "direct"] is None) == (arm != "preset")
        assert estimates["sky", arm, "direct"] is not None


def test_reader_positions_recover_the_preference_with_missing_and_identical(
    tmp_path, monkeypatch
):
    from . import shade_review as review

    weights = {
        (e, arm, "stock"): None if arm == "crossed" and e == "gold" else np.eye(4, 3)
        for e in trial.NAMES
        for arm in ("specific", "preset", "crossed")
    }
    monkeypatch.setattr(trial, "paid", lambda _: weights)
    index = []
    for e, a, i in review.targets():
        other = "a" * 64 if a == "preset" and e == "sky" else "b" * 64
        if weights[e, a, "stock"] is None:
            other = ""
        index.append([e, a, i, "a" * 64, other])
    review.write(tmp_path / review.INSPECT, review.INDEX, index)
    catalog = review.cases(tmp_path / review.INSPECT, weights)
    for reader in review.votes.READERS:
        jobs = review.randomize(catalog, reader)
        assert len(jobs) == 168
        assert sum(k for _, _, k in jobs) == 84
        rows = []
        for j, (e, a, i), pos in jobs:
            winner = pos if a == "preset" else (1 - pos)
            rows.append([j, render.SHADES[e], review.OPTIONS[winner]])
        folder = tmp_path / reader
        folder.mkdir()
        review.write(folder / "ratings.csv", review.FORM, rows)
    review.collect(tmp_path, tmp_path, tmp_path)
    results = review.evaluate(tmp_path)
    assert results["ballots"] == 504
    assert results["preferences"]["preset"]["totals"] == {
        "win": 84,
        "identical": 12,
        "tie": 12,
    }
    assert results["preferences"]["crossed"]["totals"] == {"missing": 12, "loss": 84}
    assert review.result(["specific", "neither", "alternative"]) == "tie"
    file = tmp_path / review.VOTES
    file.write_text("\n".join(file.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError):
        review.evaluate(tmp_path)


def test_two_name_votes_recover_both_swaps_and_count_missing_and_tied_images(
    tmp_path, monkeypatch
):
    from collections import Counter

    from . import shade_names as study

    weights = {
        (e, a, k): None if e == "rust" and k == "stock" else np.eye(4, 3)
        for e in trial.NAMES
        for a, k in study.MAPS.values()
    }
    monkeypatch.setattr(study, "available", lambda _: weights)

    def pixel_stream(cache, maps, key):
        e, view, _ = key
        for name in (e, trial.other(e)):
            if view != "generated" and study.weight(maps, name, view) is None:
                yield None
            else:
                value = trial.NAMES.index(name)
                if e == "cobalt" and view == "reference":
                    value = 0
                yield np.full((4, 4, 3), value, dtype=np.uint8)

    monkeypatch.setattr(study, "frames", pixel_stream)
    monkeypatch.setattr(render, "verify_cache", lambda *args: {})
    monkeypatch.setattr(study.archive, "read", lambda _: {"source": {}})
    study.prepare(tmp_path, tmp_path, tmp_path)
    index = tmp_path / study.INDEX
    catalog = study.cases(index, weights)
    assert Counter(catalog.values()) == {"missing": 12, "identical": 12, "ask": 184}
    from PIL import Image

    for reader in study.votes.READERS:
        folder = tmp_path / reader
        labels = list(study.votes.records(folder / "ratings.csv", study.FORM))
        jobs = list(study.assignments(catalog, reader))
        assert len(labels) == 184
        for e in study.LOOKS:
            combos = Counter((a, b) for _, name, _, _, a, b in jobs if e == name)
            assert len(combos) == 4 and len(set(combos.values())) == 1
        for row, job in zip(labels, jobs, strict=True):
            j, e, view, _, _, _ = job
            codes = np.array(Image.open(folder / (j + ".png")))[0, ::4, 0]
            reference = [render.SHADES[trial.NAMES[i]] for i in codes]
            assert sorted(reference) == sorted(row[1:3])
            choice = reference.index(row[1])
            if view == "direct":
                choice = 1 - choice
            row[3] = study.OPTIONS[choice] if reader != "c" else "tie"
        study.shade_review.write(folder / "ratings.csv", study.FORM, labels)
    study.collect(tmp_path, tmp_path, tmp_path)
    result = study.evaluate(tmp_path)
    assert result["stages"]["generated"]["totals"] == {"correct": 64}
    assert result["stages"]["trained"]["totals"] == {"correct": 36, "missing": 12}
    assert result["stages"]["reference"]["totals"] == {"correct": 36, "tie": 12}
    assert result["stages"]["direct"]["totals"] == {"reversed": 48}
    assert result["paired"]["direct/trained"] == {
        "reversed/missing": 12,
        "reversed/correct": 36,
    }
    assert sum(result["responses"].values()) == 552
    with (tmp_path / study.RAW).open("a") as f:
        f.write("a,001,rust,generated,1001,0,0,left\n")
    with pytest.raises(ValueError, match="extra ballot"):
        study.evaluate(tmp_path)
