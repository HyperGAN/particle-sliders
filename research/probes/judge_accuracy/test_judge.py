"""CPU-only synthetic and replay checks. No external providers or image weights."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from . import calibration, clear
from .climb import search
from .metrics import paired
from .panels import put
from .ranking import COMMON, PROMPT, Fitted, Panels, Rule, fit, read_rows
from .rubrics import family, questions, rubric
from .splits import components, split


def row(panel, item, level, *, fold=0, model="a", signal=0.1):
    r = dict(
        panel=panel,
        item=item,
        reference=level,
        group=panel,
        fold=fold,
        vibe="",
        kind="light",
        model=model,
    )
    for k in Rule(tuple(COMMON) + tuple(PROMPT)).names(False):
        r[k] = 0.0
    r["siglip_gain"] = signal
    return r


def toy():
    return [
        row(str(k), str(i), i, fold=k % 4, model=str(k % 2), signal=i * (k + 1) / 100.0)
        for k in range(12)
        for i in range(3)
    ]


def test_group_transitive_across_source_candidate_and_prompt():
    cases = {
        u: dict(request=t, off=x, edits={"a": {"image": y}})
        for u, t, x, y in [
            ("a", "A", "1", "2"),
            ("b", "B", "2", "3"),
            ("c", " B!", "4", "5"),
            ("d", "D", "6", "5"),
            ("e", "E", "8", "9"),
        ]
    }
    groups = components(cases)
    assert groups == dict(a="a", b="a", c="a", d="a", e="e")
    assert split(cases, "editreward") == split(dict(reversed(list(cases.items()))), "editreward")


def test_actions_are_prompt_specific():
    assert rubric("Stained-glass sunlight")["kind"] == "light"
    assert "projected" in rubric("Stained-glass sunlight")["target"]
    assert "crop" in rubric("Close-up")["allowed"]
    assert "fur" in rubric("Fluffy")["target"]
    assert "blue" in rubric("replace the red shirt with a blue coat")["target"]
    assert "red" in rubric("replace the red shirt with a blue coat")["foil"]
    assert "unreadable" in questions("draw in watercolor", "qwen_edit_seed2025")["answers"]
    assert family("flux_kontext_seed2025_data_gen") == family("flux_kontext_data_gen")
    assert family("bagel_think_data_gen") != family("bagel_data_gen")
    with pytest.raises(ValueError):
        rubric("  ")


def test_reject_modified_bytes(tmp_path):
    key = put(tmp_path, b"first")
    with pytest.raises(ValueError, match="digest"):
        put(tmp_path, b"changed", key)


def test_ties_flat_request_and_request_weight():
    d = Panels(
        [
            row("a", "1", 1),
            row("a", "2", 1),
            row("a", "3", 0),
            row("b", "1", 1),
            row("b", "2", 0),
            row("c", "1", 0),
            row("c", "2", 0),
        ]
    )
    hit, top = d.metrics(np.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]))
    np.testing.assert_allclose(hit, [0.5, 0, np.nan])
    np.testing.assert_allclose(top, [2 / 3, 0, 1])
    assert np.nanmean(hit) == 0.25
    np.testing.assert_allclose(np.bincount(d.panel, d.weights**2), [1.0, 1.0, 0.0])


def test_prevent_mixed_or_missing_inputs():
    with pytest.raises(ValueError, match="duplicate|distinct"):
        Panels([row("a", "a", 1), row("a", "a", 0)])
    with pytest.raises(ValueError, match="fold"):
        Panels([row("a", "1", 0), row("a", "2", 1, fold=1)])
    with pytest.raises(ValueError, match="finite"):
        Panels([row("a", "1", 0, signal=np.nan), row("a", "2", 1)])
    with pytest.raises(ValueError, match="feature"):
        Rule(("reference",))


def test_outer_labels_and_images_cannot_change_fitted_rule():
    rows = toy()
    d = Panels(rows)
    tr = d.folds != 3
    rule = Rule(generator=0.5, prompt=0.5)
    base = fit(d, tr, rule)
    for r in rows:
        if r["fold"] == 3:
            r.update(reference=-r["reference"], siglip_gain=9000)
    mutated = fit(Panels(rows), tr, rule)
    np.testing.assert_array_equal(base.score(d), mutated.score(d))


def test_reserved_group_excluded_even_on_explicit_refit(tmp_path):
    data = tmp_path / "sample.csv"
    data.write_text("panel,fold\na,-1\nb,0\n")
    assert [r["panel"] for r in read_rows(data)] == ["b"]
    rows = toy()
    for r in rows:
        if r["fold"] == 3:
            r["fold"] = -1
    d = Panels(rows)
    with pytest.raises(ValueError, match="reserved"):
        fit(d, np.ones(d.n, bool), Rule())
    with pytest.raises(ValueError, match="reserved"):
        search(d, np.ones(d.n, bool))


def test_unseen_model_and_request_use_shared_rule():
    judge = Fitted(
        ["x"],
        np.array([1.0]),
        np.array([2.0]),
        np.array([2.0]),
        {"known": np.array([1.0])},
        {"local": np.array([3.0])},
    )
    actual = judge.predict(
        np.full((3, 1), 3.0), ["other", "known", "known"], ["unknown", "unknown", "local"]
    )
    np.testing.assert_array_equal(actual, [2, 3, 6])


def test_alternative_order_changes_no_predictions():
    d = Panels(toy())
    model = fit(d, d.folds != 3, Rule(generator=0.5, prompt=0.5))
    feat = np.column_stack([d.x[k] for k in model.names])
    expected = model.score(d)
    for ordering in (np.arange(len(feat))[::-1], np.random.default_rng(42).permutation(len(feat))):
        y = model.predict(feat[ordering], d.models[ordering], d.intents[ordering])
        np.testing.assert_allclose(y, expected[ordering], rtol=0, atol=1e-12)


def test_search_improves_weak_control_on_unseen_folds():
    rows = toy()
    for i, r in enumerate(rows):
        r["clip_gain"] = r["reference"]
        r["siglip_gain"] = (i % 4) / 4
    d = Panels(rows)
    models, trace = search(d, np.ones(d.n, bool))
    assert set(models) == {"shared", "generator", "vibe", "both"}
    path = trace["paths"]["shared"]
    assert path[0]["score"][0] < path[-1]["score"][0] == 1
    assert "clip" in models["shared"].blocks
    assert trace["selected"] == "shared"
    for a, b in itertools.pairwise(path):
        assert a["score"] < b["score"]


def test_constant_cutoff_and_missing_class():
    assert calibration.cutoff(np.array([0.2, 0.9]), np.array([False, True])) == 0.75
    assert calibration.cutoff(np.array([0.3, 0.2]), np.array([False, False]), 0.6) == 0.6
    assert calibration.counts(np.array([False]), np.array([False]))["balanced"] is None
    with pytest.raises(ValueError):
        clear.logistic(np.ones((2, 2)), np.zeros(2, bool), 1.0)


def test_support_counts_scenes_not_candidates():
    yes = np.repeat(np.array([True, False]), 12)
    assert not clear.supported(yes, np.repeat(np.arange(4), 6), np.ones(24, bool))
    assert clear.supported(yes, np.tile(np.arange(6), 4), np.ones(24, bool))


def test_paired_interval_groups_not_rows():
    r = paired(np.array([1.0, 1.0, -1.0, np.nan]), np.array(["a", "a", "b", "c"]))
    assert r["groups"] == 2 and r["panels"] == 3
    assert r["delta"] == pytest.approx(1 / 3)
    assert r["interval"] == [-1.0, 1.0]
