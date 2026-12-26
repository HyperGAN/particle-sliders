"""Freeze the decision before any reference votes and count rejected pairs separately."""

import csv

import pytest

from .. import study
from . import print_review as r
from . import votes

pytestmark = pytest.mark.research


def panel(n=16):
    original = tuple((i, "cyan", 2) for i in range(n))
    allowed = (*original, (0, "cyan", 5), (1, "cyan", 5))
    paid = frozenset((*allowed, (17, "cyan", 5)))
    return r.Pool(original, paid, {k: (1, -k[0], -k[2]) for k in allowed})


def test_budget_is_a_prefix_and_only_moves_a_confirmed_pair():
    p = panel()

    def answer(k):
        return k[2] == 5 or k[0] == 1

    yes, no = (0, "cyan", 5), (0, "cyan", 2)
    for n in (0, 1):
        seen = []
        result, checks = r.review(
            p, lambda k, seen=seen: seen.append(k) or answer(k), n
        )
        assert result == p.original
        assert checks == tuple(seen) == (yes,)[:n]
    result, checks = r.review(p, answer, 2)
    assert checks == (yes, no)
    assert result == (yes, *p.original[1:])
    full, all_checks = r.review(p, answer, None)
    assert full == result and all_checks[:2] == checks
    assert (17, "cyan", 5) not in all_checks


def test_short_collection_is_unchanged_without_a_query():
    p = panel(15)
    assert r.review(p, lambda k: pytest.fail("unneeded check"), None) == (
        p.original,
        (),
    )


def test_reference_cannot_change_eligible_choices(tmp_path):
    p = panel()
    key = "first/cyan/agreement"
    pools = {key: p}
    path = tmp_path / "review-reader.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(votes.HEAD)
        for k in p.priority:
            w.writerow((*k, "d", 0, 2, int(k[2] == 5), 1))
    frozen = r.lock(pools, tmp_path)
    study.dump(tmp_path / "review-lock.json", frozen)
    assert r.verified(pools, tmp_path) == frozen
    passed = {(0, "cyan", 5), (0, "cyan", 2), (1, "cyan", 2), (17, "cyan", 5)}
    good = r.count(p, frozen[key], passed)["16"]
    assert good["eligible_ceiling"] == 2 and good["paid_ceiling"] == 3
    assert good["gained"] == 1 and good["lost"] == 2 and good["net"] == -1
    path.write_text(
        path.read_text().replace("0,cyan,5,d,0,2,1,1", "0,cyan,5,d,0,2,0,1")
    )
    with pytest.raises(ValueError, match="changed print reviews"):
        r.verified(pools, tmp_path)


def test_original_charge_and_visual_choices():
    panels = r.panels(r.simulate.DATA)
    assert len(panels) == 12
    assert len(r.union(panels, valid=False)) == 643
    assert len(r.union(panels, valid=True)) == 374
    for pool in panels.values():
        assert r.review(pool, lambda k: True, None)[0] == pool.original
        assert r.review(pool, lambda k: False, None)[0] == pool.original


def test_decoder_replay_uses_original_controls_and_fresh_receipts(
    tmp_path, monkeypatch
):
    import numpy as np

    from . import decoder, prints, review_fit, standards
    from .test_decoder import make_experiment

    make_experiment(tmp_path, monkeypatch)
    selections = {
        f"{b}/{e}/{review_fit.BASE}": {
            "16": {"selected": [(i, e, 2) for i in prints.indices(b)[:16]]}
        }
        for b, e in votes.CELLS
    }
    monkeypatch.setattr(r, "panels", lambda source: {})
    monkeypatch.setattr(r, "verified", lambda pools, source: selections)
    goals = standards.standards(tmp_path)
    with (tmp_path / review_fit.FILE).open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(decoder.COLUMNS)
        for case in review_fit.cases(tmp_path):
            for trial in case.attempts():
                w.writerow([*case.head(*trial), *goals[case.effect].ravel()])

    def observe(_cache, _fold, goals, selected):
        rows = r.archive.read(tmp_path / "color-test.json")["rows"]
        m = rows[0]["energy"]["silver"]
        values = {}
        for k, (e, weights) in selected.items():
            a = round(np.linalg.norm(weights) / np.linalg.norm(goals[e]), 3)
            values[k] = [[int(a * m), int(a * a * m)]] * 64
        return {"rows": rows}, values

    monkeypatch.setattr(standards, "observe", observe)
    review_fit.measure(tmp_path, tmp_path, None)
    review_fit.evaluate(tmp_path, tmp_path)
    scored = r.archive.read(tmp_path / "review-fits.json")
    s = scored["stock"]["all"]
    assert s["clean"]["visible"] == s["direct"]["paired"]["wins"] == 18
    assert s["direct"]["paired"]["both_complete"] == 0
    assert scored["fast"]["styles"]["cyan"]["palette"]["after"]["passing"] == 128
    path = tmp_path / "review-visible.csv"
    path.write_text(path.read_text().replace("200000000", "210000000", 1))
    with pytest.raises(ValueError, match="stale display"):
        review_fit.evaluate(tmp_path, tmp_path)
