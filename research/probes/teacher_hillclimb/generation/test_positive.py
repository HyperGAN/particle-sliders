import numpy as np
import pytest

from . import ballot
from . import positive as p
from . import positive_readout as r

pytestmark = pytest.mark.research


def tinted(sign=1):
    gray = np.broadcast_to(np.linspace(0.02, 0.98, 64)[:, None, None], (64, 64, 1))
    return gray + sign * np.array([-0.07, 0.01, 0.09])


def test_positive_only_api_changes_no_neutral_and_buys_exactly_the_two_actions():
    seen = []
    image = tinted()

    def buy(i, k):
        seen.append((i, k))
        if i >= 3:
            return None
        return image

    for suffix, order in ((False, (2, 5)), (True, (2,))):
        seen.clear()
        estimate = p.collect("cyan", buy, suffix_only=suffix)
        assert seen == [(i, k) for i in range(32) for k in order]
        assert estimate.renders == len(seen)
        assert estimate.measurements == (3, 3)
        assert estimate.apply(image, 0) is image
        test = tinted(-1)
        output = estimate.apply(test)
        assert (output[..., 0] < output[..., 2]).all()
        np.testing.assert_allclose(
            p.palette.luma(output), p.palette.luma(test), atol=1.0e-10
        )


def test_short_bands_count_once_per_prompt():
    image = tinted()
    fit = p.collect("cyan", lambda i, k: image if i < 2 else None)
    assert fit.renders == 64 and fit.weight is None
    assert fit.measurements == (2, 2)
    with pytest.raises(ValueError, match="insufficient"):
        fit.apply(image)
    assert p.collect("sepia", lambda i, k: image).weight is None
    with pytest.raises(ValueError, match="RGB"):
        p.collect("cyan", lambda i, k: image.astype(np.uint8))


def test_labels_can_only_change_the_two_filtered_estimates():
    clear = p.read_one(tinted(), "cyan")
    other = p.read_one(tinted(-1), "cyan")
    assert clear["grade"] == 2 and other["grade"] != 2
    rows = [[(2, clear), (5, other)]] * 6
    all_images = p.estimate(rows, clear=False)
    approved = p.estimate(rows)
    assert len(all_images["used"]) == 12 and len(approved["used"]) == 6
    np.testing.assert_allclose(
        approved["weight"], p.color.curve(clear["bands"]), atol=1e-12
    )
    assert not np.allclose(approved["weight"], all_images["weight"])
    for dev in (True, False):
        for b, e in p.cells(dev):
            for arm, n in p.PRICES.items():
                bought = list(p.jobs(b, e, arm))
                assert len(set(bought)) == len(bought) == n
                assert all(
                    k == ("off" if arm == "neutral" else e) for _, k, _ in bought
                )


def test_positive_pass_does_not_imply_selection_or_half_price():
    keys = (*r.DIRECT, *r.BENCHMARKS, "clean/exact", "identity/zero")

    def scores():
        return {
            k: {"visible": 0 if k == "positive/neutral" else 3, "other": 0}
            for k in keys
        }

    def votes():
        return {
            k: {"useful": 0 if k in ("identity/zero", "positive/neutral") else 24}
            for k in keys
        }

    assert ballot.design_for("positive-votes") == r.DESIGN
    data = {
        "styles": {e: {"first": scores()} for e in r.DESIGN.styles},
        "controls": {
            e: {str(t): {"working": t == 1} for t in r.readout.DOSES}
            for e in r.DESIGN.styles
        },
        "all": {"first": scores()},
    }
    visual = {"styles": {e: votes() for e in r.DESIGN.styles}}
    decision = r.decision(data, visual)
    assert (
        decision["passes"]
        and decision["suffix_passes"]
        and not decision["grade_credited"]
    )
    visual["styles"]["sepia"]["positive/suffix"]["useful"] = 22
    decision = r.decision(data, visual)
    assert decision["passes"] and not decision["suffix_passes"]
    visual["styles"]["cyan"]["positive/neutral"]["useful"] = 24
    assert not r.decision(data, visual)["passes"]


def test_stop_only_after_both_bands_and_never_buy_another():
    called = []

    def next_attempt(i, k):
        called.append((i, k))
        assert i < 5
        if i in (0, 2):
            return None
        return tinted()

    fit = p.collect("cyan", next_attempt, suffix_only=True, stop_after=3)
    assert fit.renders == 5 and called == [(j, 2) for j in range(5)]
    assert fit.measurements == (3, 3)
    with pytest.raises(ValueError, match="stopping"):
        p.collect("cyan", next_attempt, suffix_only=True, stop_after=2)
    good = p.read_one(tinted(), "cyan")
    missing = {"grade": 2, "bands": [good["bands"][0], None]}
    observed = p.estimate(
        ([(2, r)] for r in (missing, good, good, good, good)), stop_after=3
    )
    assert observed["prompts"] == 4 and observed["measurements"] == [4, 3]


def test_stop_requires_both_tints():
    from . import positive_stop as s

    by_request = {
        b + "/" + e: {
            "working": s.DRAWS,
            "scenes": s.DRAWS * 64,
            "wrong": 0,
            "purchases": 24 * s.DRAWS,
        }
        for b, e in p.cells(True)
    }
    reference = s.summarize(by_request)["styles"]
    assert s.summarize(by_request, reference)["accepted"]
    row = by_request["first/cyan"]
    for name in ("wrong", "working", "scenes", "purchases"):
        before = row[name]
        row[name] = before + 1 if name in ("wrong", "purchases") else 0
        assert not s.summarize(by_request, reference)["accepted"]
        row[name] = before


def test_swatches_use_real_code_values_and_preserve_missing_first_fit():
    import xml.etree.ElementTree as et

    from . import print_chart as chart

    zero = np.zeros((4, 3))
    off = chart.swatches(zero)
    assert len(off) == 14 and off[0] == "#0d0d0d" and off[-1] == "#d9d926"
    white = chart.swatches(np.vstack((zero[:3], np.ones(3))))
    assert white == ["#ffffff"] * 14
    data = {
        (key, e, b): (None, 0) if b == "set1" else (white, 1)
        for key in chart.ROWS
        for b, e in chart.confirm.CELLS
    }
    root = et.fromstring(chart.chart(data, dict.fromkeys(chart.marginal.TINTS, zero)))
    labels = list(root.itertext())
    assert labels.count("No filter") == labels.count("3 / 4") == 2 * len(chart.ROWS)
