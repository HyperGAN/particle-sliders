"""End-to-end replay with planted color changes and missing selections."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from .. import study
from . import color, decoder, palette, prints, readout, render, standards, votes
from .test_votes import fixture

pytestmark = pytest.mark.research


@pytest.mark.parametrize("target", ["neutral", "shared_neutral", "consensus_neutral"])
def test_neutral_control_never_opens_positives(monkeypatch, target):
    rng = np.random.default_rng(503)
    base = rng.normal(0, 0.33, (16, 4096, 3))

    def neutral(cache, jobs):
        assert len(jobs) == 16 and all(e == "off" for _, e, _ in jobs)
        return base

    monkeypatch.setattr(color, "area_fields", neutral)
    case = decoder.Case(
        "first", "silver", "agreement", target, tuple((i, 1) for i in range(16, 32))
    )
    x, y = decoder.tensors(None, case)
    np.testing.assert_array_equal(x[..., :3], base)
    np.testing.assert_array_equal(y, color.targets(base, np.zeros_like(base), target))
    with pytest.raises(ValueError, match="leaked"):
        decoder.tensors(None, case, np.zeros((4, 3)))
    with pytest.raises(ValueError, match="underfilled"):
        decoder.tensors(None, replace(case, choices=case.choices[:-1]))


def make_experiment(root, monkeypatch):
    styles = palette.PRINTS
    goals = {
        e: color.curve([k, k])
        for e, k in zip(
            styles, ([0, 0, 0], [0.2, 0, -0.2], [-0.2, 0, 0.2]), strict=True
        )
    }
    monkeypatch.setattr(standards, "standards", lambda source: goals)
    monkeypatch.setattr(standards, "locked", lambda source: {"qualified": True})
    valid = {
        (b, e, arm): [(i, 0) for i in prints.indices(b)[:16]]
        for b, e in votes.CELLS
        for arm in ("agreement", "balanced")
    }
    valid.pop(("second", "silver", "balanced"))
    fixture(root, valid)
    groups = votes.choices(root)
    for j in range(len(votes.CELLS)):
        with (root / f"decoder-{j}.csv").open("w") as file:
            w = csv.writer(file)
            w.writerow(decoder.COLUMNS)
            for case in decoder.design(groups, j):
                # Only exact and aligned targets pass in this fixture.
                raw = (
                    goals[case.effect]
                    if case.target in ("palette", "exact")
                    else np.zeros((4, 3))
                )
                for key in case.attempts():
                    w.writerow(
                        [
                            *case.head(*key),
                            *(raw.ravel() if case.complete else [""] * 12),
                        ]
                    )
    decoder.combine(root, root, root)
    rows = decoder.table(root)
    assert (
        len(rows)
        == 24
        * (
            1
            + 2 * len(prints.ARMS)
            + 2 * len(decoder.CONTROLS)
            + len(decoder.COMMON) * len(decoder.ESTIMATES)
        )
        and len({c.selection for c, _, _, _ in rows if c.arm == "clean"}) == 6
    )
    assert all((w is None) == (not c.complete) for c, _, _, w in rows)
    magnitude = 200_000_000

    def bank(fold):
        return {
            "rows": [
                {
                    "scene": i,
                    "gram": (np.eye(4) * 512**2).tolist(),
                    "energy": dict.fromkeys(styles, magnitude),
                }
                for i in render.FOLDS[fold]
            ]
        }

    study.dump(root / "color-cal.json", bank("cal"))
    for j in range(len(votes.CELLS)):
        exports = readout.exports(rows, goals, j)
        sums = {}
        for key, (e, w) in exports.items():
            alpha = round(np.linalg.norm(w) / np.linalg.norm(goals[e]), 3)
            sums[key] = [[int(alpha * magnitude), int(alpha**2 * magnitude)]] * 64
        meta = bank("test")
        meta["receipt"] = readout.receipt(exports, goals, sums, meta)
        study.dump(root / f"test-{j}.json", meta)
        readout.write(root / f"visible-{j}.csv", sums)
    readout.evaluate(root, root, parts=root)
    return rows


def test_replay_and_mutations(tmp_path, monkeypatch):
    rows = make_experiment(tmp_path, monkeypatch)
    result = json.loads((tmp_path / "color.json").read_text())
    s = result["stock"]["styles"]["silver"]
    assert s["qualified"]
    assert s["trials"]["agreement/palette"]["visible"] == 6
    assert s["trials"]["balanced/palette"]["unfilled"] == 3
    assert s["palette_agreement_vs_balanced"]["wins"] == 3
    assert s["palette_agreement_vs_balanced"]["wins_minus_losses_if_both_complete"] == 0
    assert s["target_changes"]["agreement"]["wins"] == 6
    assert s["target_changes"]["balanced"]["wins"] == 3
    assert len(rows) == len((tmp_path / "color.csv").read_text().splitlines()) - 1
    before = (tmp_path / "color.csv").read_bytes()
    readout.evaluate(tmp_path, tmp_path)
    assert before == (tmp_path / "color.csv").read_bytes()
    first = rows[0][3]
    first[0, 0] += 1e-8
    with pytest.raises(ValueError, match="stale display"):
        readout.collect(tmp_path, rows, standards.standards(tmp_path))
    display = tmp_path / "color-visible.csv"
    content = display.read_text()
    display.write_text(content.replace("0,88,", "0,89,", 1))
    with pytest.raises(ValueError, match="different fit"):
        readout.evaluate(tmp_path, tmp_path)
    table = tmp_path / "color-parameters.csv"
    table.write_text(table.read_text().replace("720000", "720010", 1))
    with pytest.raises(ValueError, match="wrong case"):
        decoder.table(tmp_path)


def test_blind_first_seed_pair_deduplication_and_short_fits(tmp_path, monkeypatch):
    from . import output_votes as audit

    make_experiment(tmp_path, monkeypatch)
    meta = json.loads((tmp_path / "color-test.json").read_text())
    study.dump(tmp_path / "color-test.json", dict(meta, source="demo"))
    monkeypatch.setattr(render, "verify_cache", lambda cache, jobs: "demo")

    def mock(cache, i, w):
        a = np.zeros((1, 1, 3), dtype=np.uint8)
        return a, a + int(np.any(w))

    monkeypatch.setattr(audit, "display", mock)
    audit.prepare(tmp_path, tmp_path, None)
    selections = audit.groups(tmp_path)
    # All tested styles, including the underfilled entries, keep their identities.
    transforms = ("shared", "shared_neutral", "consensus", "consensus_neutral")
    raw = ("direct", "palette")
    expected = {
        "clean": ("exact",),
        "identity": ("zero",),
        "balanced": raw,
        "visual_agreement": raw,
        "agreement": (*raw, "neutral", "rotate", *transforms),
        "minimum": (*raw, *transforms),
        "middle": (*raw, *transforms),
    }
    assert set(selections) == {
        (b, e, arm, kind)
        for b, e in votes.CELLS
        for arm, kinds in expected.items()
        for kind in kinds
    }
    assert selections["second", "silver", "balanced", "palette"] == []
    union = {k for cells in selections.values() for k in cells}
    assert len(union) == 8 * 3 * 2
    good = {
        k
        for (_, _, arm, target), cases in selections.items()
        if arm == "clean"
        for k in cases
    }
    with (tmp_path / "color-votes.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(votes.HEAD)
        for k in sorted(union):
            for reader in votes.READERS:
                out.writerow([*k, reader, 0, 2 * int(k in good), 1, 1])
    audit.seal(tmp_path, tmp_path)
    result = audit.evaluate(tmp_path)
    assert result["overall"]["clean/exact"]["useful"] == 48
    assert result["overall"]["identity/zero"]["useful"] == 0
    assert result["overall"]["balanced/palette"]["useful"] == 40
    assert result["overall"]["balanced/palette"]["slots"] == 48
    assert result["styles"]["silver"]["balanced/palette"]["judged"] == 8
    assert result["overall"]["agreement/direct"]["useful"] == 0
    assert result["overall"]["agreement/shared"]["judged"] == 48
    assert result["overall"]["minimum/shared_neutral"]["judged"] == 0
    for name, error in [
        ("color-parameters.csv", "stale inspection"),
        ("color-test.json", "stale inspection"),
        ("color-inspect.csv", "stale inspection"),
        ("color-votes.csv", "stale votes"),
    ]:
        p = tmp_path / name
        past = p.read_bytes()
        p.write_bytes(past + b"\n")
        with pytest.raises(ValueError, match=error):
            audit.evaluate(tmp_path)
        p.write_bytes(past)
    # Even a fresh inspection of a different fit cannot inherit the old votes.
    w = tmp_path / "color-parameters.csv"
    rows = list(csv.reader(w.read_text().splitlines()))
    assert rows[2][2:5] == ["clean", "exact", "stock"]
    rows[2][-1] = str(float(rows[2][-1]) + 0.01)
    with w.open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    audit.prepare(tmp_path, tmp_path, None)
    with pytest.raises(ValueError, match="stale votes"):
        audit.evaluate(tmp_path)
