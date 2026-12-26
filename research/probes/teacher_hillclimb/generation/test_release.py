"""Verify the release comparison design using deterministic synthetic outcomes."""

from collections import Counter

import pytest

from . import release, stock

pytestmark = pytest.mark.research


def test_release_file_keeps_two_disjoint_paired_samples():
    trial = list(release.panel(0))
    assert len(trial) == 104
    expected = Counter({k: 12 for k in release.RANKS}) + Counter(
        {k: 8 for k in release.PRICES}
    )
    assert Counter(t[1][3] for t in trial) == expected
    assert len({(r[1][2], r[1][3]) for r in trial}) == len(trial)


def test_release_receipts_and_absent_weights(monkeypatch):
    head = ["a", "prismatic", "4", "balanced", "16", "selection"]
    present = [*head, *["0"] * 39]
    missing = [*head[:2], "5", "balanced", "15", "other", *([""] * 39)]

    def prior(_):
        return {tuple(r[:6]): r for r in (present, missing)}

    monkeypatch.setattr(release, "previous", prior)
    original, exact = release.match(None, [present, missing])
    assert original == [present, missing]
    assert exact == {("4", "balanced"): True}
    assert release.match(None, [[*present[:-1], "1"]])[1] == {("4", "balanced"): False}
    with pytest.raises(ValueError, match="selection"):
        release.match(None, [present, present])


@pytest.mark.parametrize("price", [True, False])
def test_updated_fit_can_fail_the_controls_while_the_gains_match(price):
    tasks = release.consensus_game.tasks if price else stock.tasks
    arms = release.PRICES if price else release.RANKS
    identical = {}
    ledger = []
    rows = []
    for c, e, seed in tasks():
        for arm in arms:
            win = int(arm != "balanced")
            key = [c, e, seed, arm, 16, "selection"]
            row = ["stock", *key, win, 64, 1.0, win, 0, 0, 64, 0, 0]
            rows.append(dict(zip(stock.columns(True), row, strict=True)))
            identical[str(seed), arm] = True
            ledger.append([*key[:4], 74 if arm == "middle" else 96])
    for r in rows:
        assert r["nominal"] == int(r["arm"] != "balanced")
    data = {"stock": [r.copy() for r in rows], "original": rows, "fast": rows}
    name = "middle_vs_balanced" if price else "agreement_vs_balanced"

    def score():
        return release.summary(data, identical, ledger, prices=price)["comparisons"][
            name
        ]

    assert score()["passes_gain"]
    data["stock"][1]["wrong_1x"] = 1
    report = score()
    assert report["vs_original"]["within_five_points"]
    assert not report["passes_gain"] and not report["passes_cost"]


@pytest.mark.parametrize("price", [True, False])
def test_terminal_version_option_separates_the_two_panels(monkeypatch, price):
    from . import __main__ as quick

    expected = list(release.consensus_game.tasks() if price else stock.tasks())
    keys = [next(stock.tasks()), next(release.consensus_game.tasks())]

    def stored(source, shards, tag):
        assert tag == "release" and not shards
        return [None]

    def trials(saved, panel):
        assert saved == [None]
        for key in keys:
            yield None, [*key, "agreement"], {}

    def compare(data, tasks, plans):
        assert list(tasks) == expected
        assert [tuple(row[1][:3]) for row in data] == expected[:1]
        assert "scores" not in plans and "agreement" in plans
        assert ("middle" in plans) == price
        return None, None

    monkeypatch.setattr(stock, "read_exports", stored)
    monkeypatch.setattr(stock, "fitted", trials)
    monkeypatch.setattr(quick, "compare", compare)
    monkeypatch.setattr(quick, "show", lambda *args: None)
    quick.run(price, release.VERSION)
