"""Review priority can change the direction but cannot buy a better collection."""

import numpy as np
import pytest

from . import simulate, six, six_readout, stream_game, stream_readout

pytestmark = pytest.mark.research


def test_purchases_are_fixed_and_callbacks_have_same_targets():
    ledger = []
    source = simulate.DATA
    trials = six.panel(0, source=source, ledger=ledger)
    for i in range(2):
        t, head, _, coefficients = next(trials)
        assert head[3] == six.ARMS[i]
        assert (
            stream_game.checked_purchase(
                t,
                head,
                coefficients,
                ledger[-1],
                24,
                prefer_review=True,
                scale_on_direction=True,
            )
            < 1.0e-9
        )


def test_fail_on_tampering(tmp_path):
    (tmp_path / six.PLAN).write_text("altered")
    with pytest.raises(ValueError, match="six plan"):
        next(six.panel(0, source=tmp_path))


def test_prediction_alignment_and_separate_coarse_comparison(monkeypatch):
    def panel():
        return {
            k: {
                **{s: np.ones((10, n), int) for s in stream_readout.SCREENS},
                "wrong": 0,
            }
            for k, n in zip(six.ARMS, (32, 8), strict=True)
        }

    receipts = [
        {"arm": k, "limited": 0, "original_fast": 1, "six_fast": 1}
        for k, n in zip(six.ARMS, (320, 80), strict=True)
        for _ in range(n)
    ]
    old = {"fast": panel(), "stock": panel()}
    new = {"fast": panel(), "stock": panel()}
    new["stock"]["coarse_stopped"]["joint"][:, 0] = 0
    result = six_readout.predictions(old, new, receipts)
    assert result["stopped"]["passes"] and not result["coarse_stopped"]["passes"]
    assert result["coarse_stopped"]["changes"] == 10
    new["fast"]["stopped"]["joint"][0, 0] = 0
    with pytest.raises(ValueError, match="different|changed"):
        six_readout.predictions(old, new, receipts)
    monkeypatch.setattr(
        six_readout.texture_game,
        "paired",
        lambda d: {"interval_pp": [float(d.mean()) * 100] * 2},
    )
    result = six_readout.compare(old["stock"], new["stock"], receipts)
    assert result["stopped"]["preserved"] and not result["coarse_stopped"]["preserved"]
    new["stock"]["stopped"]["wrong"] = 1
    assert not six_readout.compare(old["stock"], new["stock"], receipts)["stopped"][
        "preserved"
    ]
