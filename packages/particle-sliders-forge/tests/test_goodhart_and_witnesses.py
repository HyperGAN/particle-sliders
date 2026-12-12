"""Tests for goodhart.py synthetic attack selftest and blinded observer guard."""

from __future__ import annotations

import pytest

from particle_sliders_forge.goodhart import (
    AxisSpec,
    BlindedObserverLeakError,
    GoodhartEvaluatorPlugin,
    evaluate_variant,
    paired_summary,
    percentile,
    perm_sign_flip_p,
    selftest,
    sign_test_p,
    spearman,
    validate_blinded_payload,
)


def test_goodhart_selftest_catches_all_synthetic_attacks() -> None:
    report = selftest()
    assert report["ok"] is True
    assert report["attacks_verified"] == 10
    for expected in (
        "healthy_oracle",
        "level_collapse",
        "silence_zero_output",
        "noise_hiss_injection",
        "replacement_unpaired_swap",
        "noop_micro_eq",
        "reversed_pole",
        "dead_minus_pole",
        "missing_null_distribution",
        "blinded_forbidden_key_leak",
    ):
        assert report["checks"][expected] is True


def test_goodhart_plugin_and_small_n_stats() -> None:
    plugin = GoodhartEvaluatorPlugin()
    assert plugin.selftest()["ok"] is True

    # Tie-aware Spearman on constant vector MUST return 0.0 (not 1.0)
    assert spearman([0.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]) == 0.0
    assert abs(spearman([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) - 1.0) < 1e-12
    assert abs(sign_test_p(9, 11) - 2 * 0.03271) < 2e-3
    assert perm_sign_flip_p([1.0, 1.1, 0.9, 1.2, 1.05]) <= 2 / 32 + 1e-9
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0.95) == 4.8
    summary = paired_summary([0.5, 0.4, 0.6])
    assert summary["sign_agree"] == 1.0

    # Deep nested blinded leak rejection
    with pytest.raises(BlindedObserverLeakError):
        validate_blinded_payload({"items": [{"meta": {"lr": 1e-4}}]})

    # Invalid AxisSpec raises loudly
    with pytest.raises(ValueError):
        AxisSpec(intended={"unknown_feat": 1.0})
    with pytest.raises(ValueError):
        evaluate_variant({}, AxisSpec(intended={"centroid": 1.0}), null_e95=0.1)
