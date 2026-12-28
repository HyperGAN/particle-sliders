"""Synthetic render inputs and stubbed solvers only."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from .. import archive
from . import color, confirm, marginal, palette, prints, render, standards
from .test_prints import fake_table, tones

pytestmark = pytest.mark.research


@pytest.fixture
def panel(tmp_path, monkeypatch):
    off, y = tones()
    fake = {
        "off": off,
        "sepia": np.clip(y + [0.09, 0.01, -0.1], 0, 1),
        "cyan": np.clip(y + [-0.12, 0.01, 0.12], 0, 1),
    }

    def load(_, i, e, k):
        # One completely empty menu and one partially filled menu.
        if e == "cyan" and (464 <= i < 496 or i >= 501):
            return np.zeros_like(y)
        return fake[e]

    monkeypatch.setattr(render, "load", load)
    monkeypatch.setattr(render, "verify_cache", lambda p, j: {"renders": len(set(j))})
    path = str(tmp_path)
    confirm.main(["extract", path, "--cache", path])
    confirm.main(["select", path, "--source", path])
    return tmp_path


def test_schedule_and_tied_descriptions(panel):
    jobs = list(confirm.jobs())
    assert len(set(jobs)) == len(jobs) == 640
    assert jobs == [job for b in confirm.BLOCKS for job in confirm.jobs(b)]
    assert [j[1:] for j in jobs[:5]] == [
        ("off", 0),
        ("sepia", 2),
        ("sepia", 5),
        ("cyan", 2),
        ("cyan", 5),
    ]
    assert {j[0] for j in jobs} == set(range(400, 528))
    groups = confirm.choices(panel)
    for price in ("full", "capped"):
        assert len(groups["set1", "sepia"][price]) == 16
        assert {a for _, a in groups["set1", "sepia"][price]} == {2}
        assert groups["set3", "cyan"][price] == []
        assert sorted(groups["set4", "cyan"][price]) == [
            (i, 2) for i in range(496, 501)
        ]
    locked = archive.read(panel / "confirm-choices.json")
    assert all(c["renders"] == 96 for c in locked["cells"].values())
    assert locked["discount"] == "middle"
    assert all(
        c["capped"]["renders"] <= 74 and c["pruned"]["pairs"] == c["pairs"]
        for c in locked["cells"].values()
    )
    assert locked["cells"]["set4/cyan"]["valid_pairs"] == 10
    # Even an unused change to an input invalidates the collection lock.
    products = panel / "confirm-products.json"
    products.write_bytes(products.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed confirmation"):
        confirm.choices(panel)


def test_invalid_measurement_gate(panel):
    path = panel / "confirm-measures.csv"
    rows = palette.read(path)
    rows[0]["valid"] = 0
    palette.save(path, rows)
    with pytest.raises(ValueError, match="gate"):
        confirm.decisions(panel)


def test_neutral_transport_and_reference_isolation(monkeypatch):
    choices = tuple((i, 2) for i in range(400, 416))
    off = np.random.default_rng(99).random((16, 13, 3))

    def neutral(_, jobs):
        assert all(e == "off" for _, e, _ in jobs)
        return off

    monkeypatch.setattr(color, "area_fields", neutral)
    for target in confirm.TARGETS[1:]:
        case = confirm.Case("set1", "sepia", "visual_agreement", target, choices)
        with pytest.raises(ValueError, match="reference"):
            confirm.tensors(None, case, np.zeros((4, 3)))
        if target == "mean_neutral":
            x, y = confirm.tensors(None, case)
            np.testing.assert_array_equal(x[:, :, :3], off)
            np.testing.assert_array_equal(y, marginal.average(off, off))


def test_paired_seed_schedule_and_blank_exports(panel, monkeypatch):
    def game(x, y, *, width, seed, steps, lr, release):
        assert (width, steps, lr, release) == (4, 192, 0.005, "0.20.0")
        return np.full((4, 3), seed)

    def stub(cache, case, goal):
        assert case.complete and (goal is None) == (case.target != "exact")
        return None, None

    monkeypatch.setitem(
        sys.modules,
        confirm.__package__.rsplit(".", 1)[0] + ".field",
        SimpleNamespace(fit=game),
    )
    monkeypatch.setattr(color, "linear", lambda x, y: np.zeros((4, 3)))
    monkeypatch.setattr(confirm, "tensors", stub)
    monkeypatch.setattr(
        standards, "locked", lambda s: {"config": {"steps": 192, "lr": 0.005}}
    )
    monkeypatch.setattr(
        standards, "standards", lambda s: dict.fromkeys(marginal.TINTS, 1)
    )
    p = str(panel)
    for shard in range(8):
        confirm.main(["fit", p, "--source", p, "--cache", p, "--shard", str(shard)])
    confirm.main(["combine", p, "--source", p, "--parts", p])
    rows = confirm.table(panel)
    assert len(rows) == 8 * 8 * 4 and sum(w is None for *_, w in rows) == 56
    for j, (b, e) in enumerate(confirm.CELLS):
        local = rows[j * 32 : (j + 1) * 32]
        assert tuple(x[0].target for x in local[:24:4]) == confirm.TARGETS
        assert tuple(x[0].target for x in local[24::4]) == ("mean", "mean_neutral")
        assert len({x[0].selection for x in local[4:24]}) == 1
        assert len({x[0].selection for x in local[24:]}) == 1
        assert [i for i, _ in local[0][0].choices] == list(confirm.indices(b)[:16])
        for case, learner, seed, w in local:
            if learner == "stock":
                assert seed in range(
                    890000 + 1000 * (j // 2) + 10 * (j % 2),
                    890003 + 1000 * (j // 2) + 10 * (j % 2),
                )
                if case.complete:
                    assert np.all(w == seed)
    path = panel / "confirm-parameters.csv"
    path.write_text(path.read_text().replace(",890001,", ",890002,", 1))
    with pytest.raises(ValueError, match="seed"):
        confirm.table(panel)


def test_exact_order_matches_prior_visual_agreement():
    old, new, e = "first", "set1", "sepia"
    lookup = dict(zip(prints.indices(old), confirm.indices(new), strict=True))
    data = fake_table(prints.jobs(old))
    rng = np.random.default_rng(411)
    book = {
        str(i): {
            "gram": np.eye(4),
            "cross": {f"{e}-{k}": rng.normal(size=(4, 3)) for k in range(6)},
        }
        for i in lookup
    }
    lock = {e: {"best": {"actions": [0, 1, 5]}}}
    expected = prints.compare(old, e, data, book, lock)["visual_agreement"][0]
    here = [
        dict(r, scene=lookup[r["scene"]])
        for r in data
        if r["action"] in prints.DESCRIPTIONS
    ]
    products = {str(j): book[str(i)] for i, j in lookup.items()}
    picked = confirm.pick(new, e, here, products)
    assert picked["pairs"] == [[confirm.indices(new)[r // 6], r % 6] for r in expected]
