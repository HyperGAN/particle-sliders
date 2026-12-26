"""Entirely synthetic frozen controls, paid menus and exported filters."""

import csv
import json

import numpy as np
import pytest

from .. import pixels, study
from . import agreement, menu, rescue, retry, simulate, stock
from . import rescue_game as game

pytestmark = pytest.mark.research


def fixture_trial(seed, arm):
    # All scores tie. The lowest paid action wins, and order follows scene ID.
    order = retry.schedule(32, seed)
    valid = np.zeros((48, 6), dtype=bool)
    valid[:15] = True
    if seed == 1001:  # only 24 x 3 needs rescue
        valid[24] = True
    elif seed == 1002:  # only 32 x 2 needs rescue
        valid[15, order[15, 2]] = True
    elif seed != 1003:  # 1003 stays incomplete under both rules
        valid[15] = True
    one = np.ones_like(valid, dtype=float)
    table = menu.Menu(np.zeros(48, int), np.zeros(48), one, one, one, valid, one)
    gram = np.broadcast_to(np.eye(13), (64, 13, 13))
    coef = np.broadcast_to(pixels.filters("prismatic")[0], (48, 6, 13, 3))
    task = simulate.Task(
        seed, "prismatic", table, gram[:48], np.arange(48), coef, gram[:24], gram
    )
    if arm == "clean":
        return stock.packet(task, "fixture", arm, None, None)
    n, width = (24, 3) if arm == "balanced" else (32, 2)
    paid = np.zeros((n, 6), dtype=bool)
    paid[np.arange(n)[:, None], order[:n, :width]] = True
    eligible = valid[:n] & paid
    rows = np.flatnonzero(eligible.any(1))
    ids = rows * 6 + eligible[rows].argmax(1)
    return stock.packet(task, "fixture", arm, ids, paid)


@pytest.fixture(autouse=True)
def fixtures(monkeypatch):
    def tasks(shard=None):
        for j in range(stock.N):
            if shard is None or j // 12 == shard:
                yield "fixture", "prismatic", 1000 + j

    def originals(shard=None, *, supplement=False):
        for _, _, seed in tasks(shard):
            if not supplement:
                yield fixture_trial(seed, "clean")
            yield fixture_trial(seed, "agreement" if supplement else "balanced")

    rule = agreement.Rank()
    monkeypatch.setattr(stock, "CELLS", [("fixture", "prismatic")])
    monkeypatch.setattr(stock, "SHARDS", 2)
    monkeypatch.setattr(stock, "tasks", tasks)
    monkeypatch.setattr(stock, "panel", originals)
    monkeypatch.setattr(study, "locked", lambda: (None, rule.selector()))
    monkeypatch.setattr(agreement, "ranks", lambda: (rule, rule))


def test_only_new_complete_requests_reach_training(monkeypatch):
    new = list(game.panel(0))
    assert [(t.seed, h[3], len(s)) for t, h, s, _ in new] == [
        (1001, "balanced_rescue", 16),
        (1002, "agreement_rescue", 16),
    ]
    assert not list(game.panel(1))

    select = rescue.select

    def changed(t, arm):
        ids, mask = select(t, arm)
        return ids[::-1], mask

    monkeypatch.setattr(rescue, "select", changed)
    with pytest.raises(ValueError, match="changed complete selection"):
        next(game.panel())


def write_controls(path, supplement):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(stock.OUTCOMES)
        for _, head, scenes, _ in stock.panel(supplement=supplement):
            values = (1, 64, 1.0, 1, 0, 0, 64, 0) if len(scenes) == 16 else (0,) * 8
            for learner in ("stock", "fast"):
                writer.writerow([learner, *head, *values])


def test_replay_shards_and_combined_weights(tmp_path):
    write_controls(tmp_path / "game.csv", False)
    write_controls(tmp_path / "ranking.csv", True)
    for shard in range(2):
        with (tmp_path / f"{game.TAG}-{shard}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(stock.WEIGHTS)
            for t, head, _, _ in game.panel(shard):
                effect = "cyanotype" if t.seed == 1002 else t.effect
                writer.writerow([*head, *pixels.filters(effect)[0].ravel()])

    game.evaluate(tmp_path, tmp_path, shards=True, controls=tmp_path)
    summary = (tmp_path / f"{game.TAG}.json").read_text()
    stock_only = json.loads(summary)["stock"]
    for arm in game.BASELINES:
        rollup = stock_only[arm]
        assert rollup["requests"] == rollup["clean_raw"] == 24
        assert rollup["unchanged_complete"] == rollup["baseline_raw"] == 22
        assert rollup["new_fits"] == rollup["missing"] == 1
        assert rollup["new_raw"] == int(arm == "balanced")
        assert rollup["new_wrong"] == int(arm == "agreement")
        assert rollup["raw"] == 22 + rollup["new_raw"]
        assert rollup["qualified"] == (arm == "balanced")
    assert json.loads(summary)["fast"]["agreement"]["qualified"]
    out = tmp_path / "replay"
    out.mkdir()
    game.evaluate(out, tmp_path, controls=tmp_path)
    assert summary == (out / f"{game.TAG}.json").read_text()
    assert len((out / f"{game.TAG}-all.csv").read_text().splitlines()) == 1 + 2 * 5 * 24

    path = tmp_path / "game.csv"
    path.write_text(
        path.read_text().replace("1000,balanced,16,", "1000,balanced,16,changed")
    )
    with pytest.raises(ValueError, match="changed baseline"):
        game.evaluate(out, tmp_path, controls=tmp_path)
