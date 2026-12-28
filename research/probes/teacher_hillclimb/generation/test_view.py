"""Keep the offline display tied to the actual full precision pass labels."""

import base64
import csv

import numpy as np
import pytest

from .. import pixels
from . import breadth, middle, stock, view
from . import simulate as s

pytestmark = pytest.mark.research


def test_offline_template_and_filter_roundtrip(tmp_path):
    w = pixels.filters("prismatic")[0]
    encoded = base64.b64decode(view.preview(w), validate=True)
    np.testing.assert_allclose(np.frombuffer(encoded, dtype="<f4").reshape(13, 3), w)
    assert view.preview(None) is None
    with pytest.raises(ValueError):
        view.preview(w[:, :2])
    view.export(tmp_path, {"tests": []})
    doc = (tmp_path / "budget.html").read_text()
    assert doc.count("function drawing(") == doc.count("function paint(") == 1
    assert "__DRAW__" not in doc and "__DATA__" not in doc and "https://" not in doc
    with pytest.raises(ValueError, match="unsafe"):
        view.export(tmp_path, {"tests": ["</script>"]})


def test_lookup_uses_the_saved_heldout_field(tmp_path, monkeypatch):
    key = next(middle.tasks(True))
    c, e, seed = key
    task = s.draw(e, c, seed, n=breadth.STREAM)
    monkeypatch.setattr(view.g, "tasks", lambda: [key])
    goal = pixels.filters(e)[0]
    scenes = np.flatnonzero(task.menu.valid.any(axis=1))[:16]
    observed = task.coef[scenes, task.menu.valid[scenes].argmax(axis=1)]
    names = [*view.ARMS, *("coarse_" + n for n in view.BOTH)]
    extras = [*view.EXTRA, *("coarse_" + k for k in view.EXTRA)]
    for module, label, group in (
        (view.g, view.g.TRIALS, names[:9]),
        (view.middle_game, view.middle_game.TRIALS, names[9:]),
        (view.factorial, view.factorial.TAG, extras),
    ):
        parts, weights, price = [], [], []
        cases = {"fast": [], "stock": []}
        for arm in group:
            head = [c, e, seed, arm, 16, "key"]
            coef = (
                np.repeat(goal[None], 16, axis=0)
                if arm.removeprefix("coarse_") in view.SHARED
                else observed
            )
            parts.append((task, head, scenes, coef))
            weights.append([*map(str, head), *map(str, goal.ravel())])
            if module is view.factorial:
                price.append([*head, 96, 1])
            else:
                price.append([*head[:4], 96, "", ""])
            for method, rows in cases.items():
                model = (
                    goal if method == "stock" else pixels.fit(task.gram[scenes], coef)
                )
                rows.append([method, *head, *stock.metrics(task, model), 0])
        monkeypatch.setattr(module, "panel", lambda parts=parts: parts)
        for suffix, header, values in (
            ("", stock.columns(True), [*cases["stock"], *cases["fast"]]),
            ("-plan", view.factorial.COLUMNS, price)
            if module is view.factorial
            else ("-cost", view.g.LEDGER, price),
            ("-weights", stock.WEIGHTS, weights),
        ):
            with (tmp_path / f"{label}{suffix}.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(header)
                writer.writerows(values)
    data = view.measurements(tmp_path)
    (trial,) = data["tests"]
    assert len(trial["ids"]) == 64
    assert len(trial["pairs"]) == 16
    chosen = trial["arms"]["middle"]["selected"]
    assert chosen == trial["arms"]["placed_direct"]["selected"]
    assert trial["pairs"][chosen[2]]["w"] == view.preview(observed[2])
    assert trial["arms"]["placed_direct"]["target"] is None
    assert trial["arms"]["middle"]["target"] == view.preview(goal)
    assert trial["arms"]["middle"]["stock"]["n"] == 64
    assert (
        trial["arms"]["agreement"]["fast"]["ok"]
        == stock.metrics(task, pixels.fit(task.gram[scenes], observed))[3]
    )
    assert (
        trial["arms"]["coarse_placed_direct"]["price"]
        == trial["arms"]["coarse_middle"]["price"]
    )
    ledger = tmp_path / view.factorial.PLAN
    before = ledger.read_text()
    ledger.write_text(before.replace(",96,1", ",89,1", 1))
    with pytest.raises(ValueError, match="unequal cost"):
        view.measurements(tmp_path)
    ledger.write_text(before)
    path = tmp_path / f"{view.middle_game.TRIALS}.csv"
    path.write_text(path.read_text().replace("key", "other", 1))
    with pytest.raises(ValueError, match="display score"):
        view.measurements(tmp_path)


def test_static_table_is_accessible_and_keeps_denominators():
    from xml.etree import ElementTree

    groups = []
    for i in range(160):
        items = {}
        for k in view.BOTH:
            items[k] = {"price": 74, "stock": {"ok": 1}, "fast": {"ok": 0}}
            if i % 16 < 8:
                items["coarse_" + k] = items[k]
        groups.append({"arms": items})
    svg = view.chart({"tests": groups})
    root = ElementTree.fromstring(svg)
    assert root.attrib["role"] == "img"
    assert svg.count(">160/160<") == svg.count(">0/80<") == len(view.BOTH)
    with pytest.raises(ValueError, match="incomplete"):
        view.chart({"tests": groups[1:]})


def test_full_precision_scene_mask_uses_display_order():
    task, head, _, _ = next(stock.panel())
    goal, other, _ = pixels.filters(task.effect)
    _, spill = pixels.readings(task.test, other, goal)
    w = goal + other * (pixels.SPILL_LIMIT / np.median(spill))
    flags = pixels.passing(*pixels.readings(task.test, w, goal))
    assert 0 < flags.sum() < 64

    def receipt(weight):
        return dict(
            zip(
                stock.OUTCOMES,
                ["stock", *map(str, head), *stock.metrics(task, weight)],
                strict=True,
            )
        )

    record = view.record(task, w, receipt(w), "stock", head)
    packed = base64.b64decode(record["mask"], validate=True)
    np.testing.assert_array_equal(
        np.unpackbits(np.frombuffer(packed, dtype=np.uint8)), flags
    )
    assert "mask" not in view.record(task, goal, receipt(goal), "stock", head)
    assert "mask" not in view.record(task, None, receipt(None), "stock", head)


def test_training_panel_keeps_the_observed_pairs_separate_from_shared_targets():
    task, head, selected, observed = next(
        entry
        for entry in stock.panel()
        if entry[1][3] == "balanced" and len(entry[2]) == 16
    )
    item = {"arms": {}, "pairs": {}}
    choices = {}
    base = view.inputs(item, task, head, selected, observed, choices)
    target = [*head[:3], "middle", *head[4:]]
    with pytest.raises(ValueError, match="one common"):
        view.inputs(item, task, target, selected, observed, choices)
    changed = np.broadcast_to(observed[0], observed.shape)
    new = view.inputs(item, task, target, selected[::-1], changed, choices)
    item["arms"] = {"balanced": base, "middle": new}
    with pytest.raises(ValueError, match="teacher order"):
        view.connect(item, choices)
    with pytest.raises(ValueError, match="unmatched"):
        view.inputs(item, task, head, selected, changed, choices)


def test_training_panel_requires_an_identical_purchase():
    item = {"arms": {"middle": {"receipt": (4, "unstored"), "starts": [0]}}}
    with pytest.raises(ValueError, match="missing observed"):
        view.connect(item, {})
