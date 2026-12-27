"""Synthetic selections and blind votes only."""

import csv

import pytest

from ..study import dump
from . import prints, votes

pytestmark = pytest.mark.research
CLEAR = (1, 2, 1, 1)


def fixture(root, groups, exceptions=None):
    groups = groups.copy()
    paid = {}
    for b, e in votes.CELLS:
        for arm in prints.ARMS:
            order = [[0, 1, 2]] * 24 if arm != "prefix" else [[3, 4, 5]] * 24
            if arm in prints.WIDE + prints.DISCOUNTED:
                order = [[0, 1]] * 32
            if arm in prints.VISUAL:
                order = [list(prints.DESCRIPTIONS)] * 32
            if arm == "retry":
                order[:2] = [[0], [0, 1, 2, 3, 4]]
            if arm in prints.FALLBACKS:
                base = prints.FALLBACKS[arm]
                order = paid[f"{b}/{e}/{base}"]
                groups.setdefault((b, e, arm), groups.get((b, e, base), []))
            paid[f"{b}/{e}/{arm}"] = order
    dump(root / "print-paid.json", paid)
    items = set()
    with (root / "print-choices.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(prints.HEAD)
        for (b, e, arm), pairs in groups.items():
            for slot, (i, k) in enumerate(pairs, 1):
                writer.writerow((b, e, arm, slot, i, k))
                items.add((i, e, k))
    with (root / "print-votes.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(votes.HEAD)
        for item in sorted(items):
            ballots = (exceptions or {}).get(item, [CLEAR] * 3)
            for reader, grades in zip("cab", ballots, strict=True):
                writer.writerow((*item, reader, *grades))
    return paid


def test_pair_union_underfill_and_joint_votes(tmp_path):
    fixed = ("first", "silver", "fixed")
    fixture(
        tmp_path,
        {
            fixed: [(23, 0), (21, 0), (22, 0)],
            ("first", "silver", "adaptive"): [(23, 0), (21, 1), (22, 1)],
        },
        {
            # Every check has a majority, yet no complete vote passes.
            (22, "silver", 0): [(0, 2, 0, 1), (2, 2, 1, 1), (0, 2, 1, 0)],
            (23, "silver", 0): [(-1, 2, 1, 1), CLEAR, CLEAR],
        },
    )
    selected = votes.choices(tmp_path)
    assert len(selected) == len(prints.ARMS) * 6
    assert selected[fixed] == [(23, 0), (21, 0), (22, 0)]
    assert selected["first", "silver", "wide"] == []
    result = votes.tally(tmp_path)
    overall = result["overall"]
    assert overall["union"]["selected"] == 5
    assert overall["arms"]["fixed"] == {
        "slots": 96,
        "selected": 3,
        "useful": 2,
        "visible": 3,
        "match": 3,
        "intact": 3,
        "individual": {"a": 2, "b": 2, "c": 1},
        "unanimous": 1,
        "disagreement": 1,
        "unknowns": 1,
    }
    assert overall["comparisons"]["adaptive_vs_fixed"] == {
        "added": 2,
        "removed": 2,
        "gained": 2,
        "lost": 1,
        "delta": 1,
    }
    assert result["blocks"]["second"]["arms"]["adaptive"]["slots"] == 48
    assert result["styles"]["silver"]["arms"]["adaptive"]["slots"] == 32
    assert result["cells"]["first/silver"]["arms"]["adaptive"]["slots"] == 16
    assert not result["screens"]["adaptive_vs_fixed"]["passes"]


def test_screen_boundary_and_combined_style_loss(tmp_path):
    gains = [(i, 0) for i in range(16, 24)]
    fixture(
        tmp_path,
        {
            ("first", "silver", "adaptive"): gains[:7],
            ("first", "silver", "agreement"): gains,
            ("first", "sepia", "fixed"): [(16, 0), (17, 0)],
            ("first", "sepia", "balanced"): [(16, 0), (17, 0)],
            ("second", "sepia", "balanced"): [(40, 0)],
        },
    )
    result = votes.tally(tmp_path)
    feedback = result["screens"]["adaptive_vs_fixed"]
    extra = result["screens"]["agreement_vs_balanced"]
    assert feedback["delta"] == extra["delta"] == 5
    assert feedback["passes"] and not extra["passes"]
    assert extra["by_style"] == {"silver": 8, "sepia": -3, "cyan": 0}
    comparisons = result["overall"]["comparisons"]
    assert comparisons["agreement_vs_ablation"]["delta"] == 8
    assert comparisons["wide_vs_balanced"]["delta"] == -3
    assert comparisons["agreement_vs_wide"]["delta"] == 8


@pytest.mark.parametrize(
    "bad",
    [
        [(16, 0), (16, 1)],
        [(40, 0)],
        [(152, 0)],
        [(16, 3)],
        [(16, -1)],
        [(i, 0) for i in range(16, 33)],
    ],
)
def test_invalid_or_duplicate_choice(tmp_path, bad):
    fixture(tmp_path, {("first", "silver", "fixed"): bad})
    with pytest.raises(ValueError):
        votes.choices(tmp_path)


def test_paid_actions_and_slot_order(tmp_path):
    i = prints.indices("first")[-1]
    paid = fixture(tmp_path, {("first", "silver", "wide"): [(i, 0)]})
    assert votes.choices(tmp_path)["first", "silver", "wide"] == [(i, 0)]
    path = tmp_path / "print-choices.csv"
    path.write_text(path.read_text().replace("wide,1,", "wide,2,"))
    with pytest.raises(ValueError, match="slot"):
        votes.choices(tmp_path)
    paid["first/silver/wide"][-1] = [1, 1]
    dump(tmp_path / "print-paid.json", paid)
    with pytest.raises(ValueError, match="paid actions"):
        votes.choices(tmp_path)


@pytest.mark.parametrize(
    "row",
    [
        "",
        "16,silver,0,c,1,2,1,1",
        "16,silver,0,b,0,3,1,1",
        "16,silver,0,b,0,2,1,2",
        "17,silver,0,b,1,2,1,1",
    ],
)
def test_missing_duplicate_invalid_or_extra_vote(tmp_path, row):
    fixture(tmp_path, {("first", "silver", "fixed"): [(16, 0)]})
    path = tmp_path / "print-votes.csv"
    path.write_text("\n".join([*path.read_text().splitlines()[:-1], row]))
    with pytest.raises(ValueError):
        votes.tally(tmp_path)


def test_ballot_strips_notes_and_rejects_replaced_pixels(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    from . import ballot

    blank = np.zeros((3, 4, 3), dtype=np.uint8)

    def synthetic(*args):
        for n in range(1, 15):
            yield (n, "ink", 1), (blank, blank + n)

    monkeypatch.setattr(ballot, "material", synthetic)
    work = tmp_path / "private"
    saved = []
    save = Image.Image.save

    def record_save(self, path):
        saved.append(path)
        save(self, path)

    monkeypatch.setattr(Image.Image, "save", record_save)
    ballot.run(None, None, work, "ink-votes")
    assert len(saved) == 15  # One neutral and fourteen different positive images.
    copies = list(work.glob("*/*-off.png"))
    assert len(copies) == 42
    assert all(not copies[0].samefile(q) for q in copies[1:])
    assert len({q.read_bytes() for q in copies}) == 1
    mapping = []
    for reader in votes.READERS:
        folder = work / f"ink-{reader}"
        order = []
        with (folder / "ratings.csv").open("w") as f:
            out = csv.writer(f)
            out.writerow(ballot.FORM)
            for q in sorted(folder.glob("*-on.png")):
                with Image.open(q) as im:
                    n = im.getpixel((0, 0))[0]
                order.append(n)
                out.writerow([q.stem[:-3], 0, 2 if n % 2 else 1, 1, 1, "private note"])
        mapping.append(tuple(order))
    assert len(set(mapping)) == 3
    ballot.run(None, None, work, "ink-votes", tmp_path)
    data = tmp_path / "ink-votes.csv"
    assert "private note" not in data.read_text()
    labels = votes.readings(data, [k for k, _ in synthetic()])
    assert len(labels) == 14
    assert all(
        v["useful"] == (k[0] % 2 == 1)
        for k, pair in labels.items()
        for v in pair.values()
    )
    Image.fromarray(blank).save(work / "ink-b" / "case-002-on.png")
    with pytest.raises(ValueError, match="different ballot"):
        ballot.run(None, None, work, "ink-votes", tmp_path)


def test_complete_baseline_cannot_change_during_rescue(tmp_path):
    before = ("first", "silver", "balanced")
    after = (*before[:2], "balanced_rescue")
    pairs = [(i, 0) for i in prints.indices("first")[:16]]
    fixture(tmp_path, {before: pairs, after: pairs[::-1]})
    with pytest.raises(ValueError, match="changed a complete request"):
        votes.choices(tmp_path)
