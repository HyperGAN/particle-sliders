"""Cheap stopping cannot expose an unpurchased second edit or lose a valid scene."""

from dataclasses import replace

import numpy as np
import pytest

from .. import study
from . import agreement, breadth, retry, saving
from . import simulate as s

pytestmark = pytest.mark.research


def test_invalid_schedule_and_nonnumeric_bitwise_inversion():
    t = saving.view(s.draw("prismatic", "scarce", 12, 48), "targeted")
    order = retry.schedule(32, 12)
    bad = order.copy()
    bad[0, :2] = -1, 5
    for table, plan in [(t, bad), (replace(t, valid=t.valid.astype(np.uint8)), order)]:
        with pytest.raises(ValueError, match="admissions"):
            saving.minimum(table.valid, plan)
        with pytest.raises(ValueError, match="admissions"):
            saving.buy(table, plan, None)


def test_eligibility_and_different_first_orders():
    for seed in range(10):
        t = s.draw("prismatic", "scarce", seed, 48)
        order = retry.schedule(32, seed)
        m = saving.view(t, "targeted")
        full = saving.buy(m, order, None)
        _, observed = breadth.collect(t.menu, breadth.locked(), study.locked()[1], seed)
        np.testing.assert_array_equal(observed, full)
        assert (order[:, :2] != np.sort(order[:, :2], axis=1)).any()
        for rule in saving.GRID:
            mask = saving.buy(m, order, rule)
            control = saving.buy(m, order, rule, random_seed=seed)
            assert mask.sum() == control.sum()
            for paid in (mask, control):
                assert paid[np.arange(32), order[:, 0]].all()
                assert not (paid & ~full).any()
                assert paid[m.valid[np.arange(32), order[:, 0]] == 0].sum(1).min() == 2
                assert np.array_equal((paid & m.valid).any(1), (full & m.valid).any(1))


def test_skipped_scores_and_rgb_cannot_influence_rank():
    t = s.draw("cyanotype", "unmasked", 45, 48)
    rule = study.locked()[1]
    rank = agreement.ranks()[1]
    for reader in saving.READERS:
        m = saving.view(t, reader)
        order = retry.schedule(32, t.seed)
        full = saving.buy(m, order, None)
        got = saving.choose(t, m, full, rule, rank)
        old = agreement.prepare(t, breadth.locked(), rule, coarse=reader == "coarse")
        np.testing.assert_array_equal(got, old.pick(rank))
        skip = saving.Rule(0.5, 0.80, 0.6)
        mask = saving.buy(m, order, skip)
        assert 32 < mask.sum() < 64
        attrs = {
            k: np.where(mask, getattr(m, k), np.nan)
            for k in ("on", "quality", "matched", "review")
        }
        hidden = replace(m, valid=m.valid | ~mask, **attrs)
        coef = t.coef.copy()
        coef[:32][~mask] = np.nan
        masked = replace(t, coef=coef)
        np.testing.assert_array_equal(saving.buy(hidden, order, skip), mask)
        np.testing.assert_array_equal(
            saving.choose(t, m, mask, rule, rank),
            saving.choose(masked, hidden, mask, rule, rank),
        )


def test_cost_alone_cannot_pass():
    cost = np.full((10, 100), 86)
    raw = np.zeros_like(cost)
    assert saving.compare(cost, raw)["gate"]
    assert not saving.compare(cost + 1, raw)["gate"]
    raw[5, :6] = -1
    assert not saving.compare(cost, raw)["gate"]
    raw[:, :3] = -1
    assert not saving.compare(cost, raw)["gate"]


def test_published_savings_screen():
    import csv

    from ..archive import read

    with (s.DATA / "saving-test.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert saving.summarize(rows) == read(s.DATA / "saving-test.json")
    with pytest.raises(ValueError):
        saving.summarize(rows[:-1])
    plan = saving.locked()
    policies = list(zip(saving.ARMS, (None, saving.Rule(), plan, plan), strict=True))
    for idx in range(0, len(rows), saving.N * 8):
        first = rows[idx]
        task = s.draw(first["effect"], first["condition"], int(first["seed"]), n=48)
        for j, reader in enumerate(saving.READERS):
            actual = list(
                saving.measures(
                    task,
                    reader,
                    policies,
                    study.locked()[1],
                    agreement.ranks()[1],
                    dev=False,
                )
            )
            assert [list(map(str, item)) for item in actual] == [
                [r[k] for k in saving.COLUMNS[4:]]
                for r in rows[idx + 4 * j : idx + 4 * j + 4]
            ]


def test_compulsory_round_hides_optional_scores_and_images():
    from . import trim

    t = s.draw("cyanotype", "scarce", 31, 48)
    order = retry.schedule(32, t.seed)
    table = saving.view(t, "targeted")
    mandatory = saving.buy(table, order, saving.Rule())
    rule = study.locked()[1]
    rank = agreement.ranks()[1]
    first = saving.observations(t, table, mandatory, rule)
    altered = replace(
        table,
        **{
            k: np.where(mandatory, getattr(table, k), np.nan)
            for k in ("on", "quality", "matched", "review")
        },
        valid=table.valid | ~mandatory,
    )
    coef = t.coef.copy()
    coef[:32][~mandatory] = np.nan
    assert np.array_equal(saving.buy(altered, order, saving.Rule()), mandatory)
    hidden = saving.observations(replace(t, coef=coef), altered, mandatory, rule)
    for plan in trim.GRID:
        paid = trim.pay(mandatory, first, order, rank, plan)
        np.testing.assert_array_equal(
            paid, trim.pay(mandatory, hidden, order, rank, plan)
        )
        assert (
            paid.sum()
            == trim.pay(mandatory, first, order, rank, plan, random_seed=41).sum()
        )
        assert not (mandatory & ~paid).any()
        assert (paid & table.valid).any(1).tolist() == (mandatory & table.valid).any(
            1
        ).tolist()
    # A third edited version or a second attempt at an already used cell is impossible.
    assert not (paid & ~saving.buy(table, order, None)).any()


def test_keep_all_when_every_scene_is_invalid_or_only_one_qualifies():
    from . import trim

    t = s.draw("prismatic", "null", 48, 48)
    order = retry.schedule(32, t.seed)
    table = saving.view(t, "coarse")
    for k in (0, 1):
        valid = np.zeros_like(table.valid)
        rows = np.flatnonzero(table.valid[np.arange(32), order[:, 0]])[:k]
        valid[rows, order[rows, 0]] = True
        sparse = replace(table, valid=valid)
        paid = saving.buy(sparse, order, saving.Rule())
        pairs = saving.observations(t, sparse, paid, study.locked()[1])
        final = trim.pay(paid, pairs, order, agreement.ranks()[1], trim.Plan(20, None))
        assert final.sum() == 64 - k and len(pairs.pick(agreement.ranks()[1])) == k


def test_fixed_cut_summary_and_ablation_preserve_budget():
    import csv

    from ..archive import read
    from . import trim

    with (s.DATA / "trim-test.csv").open() as f:
        data = list(csv.DictReader(f))
    assert trim.summarize(data) == read(s.DATA / "trim-test.json")
    with pytest.raises(ValueError):
        trim.summarize([*data[:-1], dict(data[-1], cost=87)])
    with pytest.raises(ValueError):
        trim.summarize(data[:-1])
    for idx in range(0, len(data), saving.N * 10):
        first = data[idx]
        t = s.draw(first["effect"], first["condition"], int(first["seed"]), 48)
        for j, reader in enumerate(saving.READERS):
            actual = list(
                trim.measures(
                    t,
                    reader,
                    trim.strategies(),
                    study.locked()[1],
                    agreement.ranks()[1],
                )
            )
            assert [list(map(str, row)) for row in actual] == [
                [r[k] for k in saving.COLUMNS[4:]]
                for r in data[idx + 5 * j : idx + 5 * j + 5]
            ]


def test_flex_only_uses_firsts():
    from . import flex

    t = s.draw("prismatic", "scarce", 32, 48)
    m = saving.view(t, "targeted")
    ordered = retry.schedule(32, t.seed)
    first = np.zeros_like(m.valid)
    first[np.arange(32), ordered[:, 0]] = True
    changed = replace(
        m,
        valid=m.valid | ~first,
        matched=np.where(first, m.matched, 0.0),
        review=np.where(first, m.review, 1.0),
    )
    for rule in flex.GRID:
        left = saving.buy(m, ordered, rule)
        right = saving.buy(changed, ordered, rule)
        np.testing.assert_array_equal(left, right)
        full = saving.buy(m, ordered, None)
        np.testing.assert_array_equal((left & m.valid).any(1), (full & m.valid).any(1))
    rule = flex.Rule(0.90, 0.50, 0.01)
    valid = np.arange(32) < 22
    grades = np.array([0.0, 0.5, 1.0, 0.5] * 8)
    matched = np.array([0.95, 0.90, 0.5, 0.85] * 8)
    assert rule.omit(valid, grades, matched, None)[:4].tolist() == [
        False,
        True,
        True,
        False,
    ]
    valid[:] = True
    assert rule.omit(valid, grades, matched, None)[:4].tolist() == [
        False,
        True,
        True,
        True,
    ]


def test_targeted_only_confirmation_uses_the_locked_second_search():
    import csv

    from ..archive import read
    from . import flex, trim

    with (s.DATA / "flex-test.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary = flex.summarize(rows)
    assert summary == read(s.DATA / "flex-test.json")
    assert summary["targeted"]["advance"] and not summary["coarse"]["gate"]
    with pytest.raises(ValueError):
        flex.summarize([*rows[:-1], dict(rows[-1], cost=63)])
    for idx in range(0, len(rows), saving.N * 10):
        row = rows[idx]
        task = s.draw(row["effect"], row["condition"], int(row["seed"]), 48)
        for j, reader in enumerate(saving.READERS):
            actual = flex.trial(
                task,
                reader,
                study.locked()[1],
                agreement.ranks()[1],
                trim.locked(),
                flex.locked(),
            )
            assert [list(map(str, item)) for item in actual] == [
                [r[k] for k in saving.COLUMNS[4:]]
                for r in rows[idx + 5 * j : idx + 5 * j + 5]
            ]


def test_mandatory_second_pass_uses_validity_alone():
    t = s.draw("cyanotype", "scarce", 31, 48)
    order = retry.schedule(32, t.seed)
    m = saving.view(t, "targeted")
    first = m.valid[np.arange(32), order[:, 0]]
    assert first.any() and not first.all()
    for grade in (-1.0, -0.5, 0.0, 1.0):
        table = replace(m, review=np.full_like(m.review, grade))
        mask = saving.buy(table, order, saving.MANDATORY)
        np.testing.assert_array_equal(mask.sum(1), 2 - first)
