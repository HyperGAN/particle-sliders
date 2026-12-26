"""Tests for the frozen archive comparison and its all-pairs reference."""

import numpy as np
import pytest

from .. import archive, paired, policy, study, transfer
from . import anima, replay, votes
from .simulate import DATA

pytestmark = pytest.mark.research


def test_only_complete_votes_count(tmp_path):
    a = "x", 1, 1
    path = tmp_path / "partial.csv"
    path.write_text(
        "vibe,scene,option,reader,off,on,match,intact\n"
        "x,1,1,d,1,2,1,1\n"
        "x,1,1,e,0,2,0,1\n"
        "x,1,1,f,-1,2,1,1\n"
    )
    held = paired.load({a}, path)
    got = anima.account({"historical": {a}}, held, set(), {a})
    assert got["split"] == got["unknowns"] == 1
    arm = got["arms"]["historical"]
    assert arm["effect"] == arm["match"] == arm["intact"] == arm["preserved"] == 1
    assert arm["useful"] == got["ceiling"] == 0


def test_short_circuit_reproduces_full_replacement_with_ties():
    rows = archive.load()
    rng = np.random.default_rng(772)
    for _, group in anima.pools(rows):
        allowed = [dict(r, boss=1) for r in group if r["valid"]]
        original = {transfer.key(r) for r in allowed if r["kept"]}
        for probability in (0.0, 0.25, 0.5, 0.75, 1.0):
            labels = {
                transfer.key(r): {"useful": rng.random() < probability} for r in allowed
            }
            ids, checked = anima.supported(allowed, labels)
            assert policy.COUNT <= checked <= len(allowed)
            assert len(ids) == len({x[1] for x in ids}) == policy.COUNT
            if probability in (0.0, 1.0):
                assert ids == original
                assert checked == (policy.COUNT if probability else len(allowed))


def test_three_edits_and_different_rejected_start_counts(monkeypatch):
    monkeypatch.setattr(replay, "REPEATS", 2)
    groups, record, zero = anima.select(DATA)
    assert anima.chosen_rows(groups) == list(
        votes.records(DATA / "anima-choices.csv", anima.FIELDS)
    )
    assert (groups["historical"], groups["individual"]) == paired.arms()
    assert all(len(x) == 5 * policy.COUNT for x in groups.values())
    assert all(not any(x.values()) for x in zero.values())
    rows = archive.load()
    frames = archive.read(study.DATA / "frames.json")
    for v, group in anima.pools(rows):
        prefix = record[v]["prefix"]
        assert prefix["starts"] == group[31 * 3]["scene"] <= len(frames[v])
        full = prefix["full"]
        assert full["mean_spent"] == prefix["starts"] + 64
        for name in ("flex", "trim"):
            assert prefix[name]["filled"] == full["filled"]
            assert prefix[name]["mean_teachers"] == full["mean_teachers"]
            assert (
                prefix["starts"] + 32
                <= prefix[name]["mean_spent"]
                <= full["mean_spent"]
            )
    assert any(t["prefix"]["eligible_scenes"] < policy.COUNT for t in record.values())


def test_sibling_cannot_borrow_an_unpurchased_cross_product():
    rows = archive.load()
    a = transfer.ratings("a", rows)
    book = archive.read(DATA / "anima-products.json")
    for v, group in anima.pools(rows):
        table, observe, _ = anima.table(group, a, book[v], study.locked()[1])
        mask = np.zeros_like(table.valid)
        mask[:, 1:3] = True
        expected = observe(mask)
        for item in book[v].values():
            if "1" in item["cross"]:
                item["cross"]["1"] = np.full((4, 3), np.nan)
        _, changed, _ = anima.table(group, a, book[v], study.locked()[1])
        np.testing.assert_array_equal(expected.gaps, changed(mask).gaps)
        mask[:, 4] = True
        with pytest.raises(ValueError, match="invalid archive action"):
            observe(mask)


def test_full_paired_audit_and_hindsight_bounds():
    rows = archive.load()
    universe = {transfer.key(r) for r in rows if r["valid"]}
    group = {arm: set() for arm in anima.ALL}
    for v, arm, i, j in votes.records(DATA / "anima-choices.csv", anima.FIELDS):
        group[arm].add((v, int(i), int(j)))
    held = paired.load(universe, DATA / "anima-votes.csv")
    main = archive.read(DATA / "anima.json")
    both = [transfer.ratings(k, rows) for k in "bc"]
    clear = {x for x in universe if all(transfer.clear(t, x) for t in both)}
    summary = anima.account(group, held, clear, universe)
    assert main["overall"] == summary
    assert all(
        r["useful"] <= summary["ceiling"] <= r["selected"]
        for r in summary["arms"].values()
    )
    assert summary["ceiling"] == sum(c["ceiling"] for c in main["concepts"].values())
    assert (
        main["rotations"]["s"]["total"]["paired"] == summary["arms"]["paired"]["useful"]
    )
    assert summary["arms"]["paired"]["useful"] - summary["arms"]["historical"][
        "useful"
    ] == sum(main["paired_screen"]["by_concept"].values())
