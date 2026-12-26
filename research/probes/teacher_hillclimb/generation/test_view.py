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
            parts.append((task, head, np.arange(16), np.repeat(goal[None], 16, axis=0)))
            weights.append([*map(str, head), *map(str, goal.ravel())])
            if module is view.factorial:
                price.append([*head, 96, 1])
            else:
                price.append([*head[:4], 96, "", ""])
            for method, rows in cases.items():
                rows.append([method, *head, *stock.metrics(task, goal), 0])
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
    assert trial["arms"]["middle"]["stock"]["n"] == 64
    assert trial["arms"]["agreement"]["fast"]["ok"] == 1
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
