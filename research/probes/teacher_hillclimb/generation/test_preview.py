"""Checks that no simulated location answers reach the two proposed maps."""

from dataclasses import replace

import numpy as np
import pytest

from . import modes, preview, region, simulate, stream
from . import preview_readout as read

pytestmark = pytest.mark.research


def test_asking_no_location_questions_recovers_the_same_two_estimates():
    source = simulate.DATA
    _, seed, effect, (frame, index), expected, _ = next(preview.cards(source))
    t = region.draw(region.photos(source), "common", effect, seed)
    mask = stream.purchase(t, t.menu, 24)
    i, k = np.nonzero(mask & t.menu.valid[: len(mask)])
    products = dict(zip(zip(i, k, strict=True), t.gram[i] @ t.coef[i, k], strict=True))
    blank = replace(t.menu, review=np.full_like(t.menu.review, np.nan))
    actual = preview.alternatives(blank, mask, t.gram, products, modes.locked(source))
    np.testing.assert_array_equal(actual, expected)
    rgb = preview.display(frame, index, *actual)
    assert rgb.shape == (192, 576, 3) and rgb.dtype == np.uint8
    swapped = preview.display(frame, index, *actual[::-1])
    np.testing.assert_array_equal(
        rgb, np.hstack([swapped[:, :192], swapped[:, 384:], swapped[:, 192:384]])
    )
    np.testing.assert_array_equal(rgb, rgb[::3, ::3].repeat(3, 0).repeat(3, 1))


@pytest.mark.parametrize("first", [0, 1])
def test_swapping_display_order_preserves_the_choice(first):
    def select(kind, choice):
        row = ["b", "023", kind, "4", "rim", "0", "27", str(first), "abc"]
        return read.decode(row, ["b", "023", "abc", choice])

    assert select("paid", "left") == first
    assert select("paid", "right") == 1 - first
    assert select("paid", "tie") == select("paid", "unreadable") == -1
    assert select("exact", "left") == int(first == 0)
    assert select("exact", "tie") == select("exact", "unreadable") == 0
    assert select("same", "tie") == 1
    assert select("same", "left") == 0


@pytest.mark.parametrize("field,value", [(0, "c"), (1, "024"), (2, "bad"), (3, "")])
def test_wrong_answer_sheet_is_rejected(field, value):
    answer = ["b", "023", "abc", "left"]
    answer[field] = value
    with pytest.raises(ValueError, match="changed reader"):
        read.decode(["b", "023", "paid", "4", "rim", "0", "27", "1", "abc"], answer)


def test_majority_requires_two_votes_for_the_same_estimate():
    answers = [[0, -1, 0, 1, 1], [1, -1, 0, 1, -1], [-1, 0, -1, 0, 1]]
    np.testing.assert_array_equal(read.majority(answers), [-1, -1, 0, 1, 1])


def test_ties_cost_a_success_and_wrong_locations_veto_savings():
    n = np.prod(read.SHAPE)
    data = np.zeros((n, 2, 4), int)
    data[:, 0, :3] = 1
    data[:, 1, 3] = 1
    choices = np.zeros(n, int)
    choices[1] = -1
    v, d = read.score(data, choices)
    assert v["quality"] and v["totals"] == [n - 1, n - 1, n - 1, 0]
    assert d.sum() == -1 and d[0, 1] == -1
    choices[2] = 1
    v, d = read.score(data, choices)
    assert v["totals"] == [n - 2, n - 2, n - 2, 1]
    assert not v["quality"] and v["change"]["preserved"]
