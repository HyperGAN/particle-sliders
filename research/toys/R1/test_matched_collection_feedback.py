"""R1-370. Tail coverage, matched labels and gated feedback jointly recover a planted label map.

The historical EMPF recipe guard was removed. Each training example stores
its noise realization; the two consultation channels expose separate
confidence signals. The shipped collector hook tests the retained score data.
"""
import numpy as np
import pytest

from benchmark import SEEDS, check
from collection_rules import admitted

pytestmark = pytest.mark.research
ORACLE_GAP = 0.02
BASELINE_MARGIN = 0.25


def measure(seed):
    rng = np.random.default_rng(seed)
    contexts, cases, classes = 96, 96, 4
    tail = np.arange(contexts) >= contexts // 2
    logits = rng.normal(size=(contexts, 1, classes))
    noise = rng.gumbel(size=(contexts, cases, classes))
    shared = (logits + noise).argmax(axis=2)
    independent = (logits + rng.gumbel(size=noise.shape)).argmax(axis=2)
    # A learner estimates the winning class in each latent bin on collected
    # training draws, then predicts labels on separate draws in the same bins.
    # Bins here are the joint latent winner and context, with no cross-bin
    # generalization. Class ids are permuted so a bin index is not its label.
    mapping = np.stack([rng.permutation(classes) for _ in range(contexts)])
    idx = np.arange(contexts)[:, None]
    truth = mapping[idx, shared]
    fallback = rng.integers(classes, size=(contexts, classes))
    high = rng.uniform(size=(contexts, cases)) > 0.46
    fb_high = rng.uniform(size=(contexts, cases)) > 0.52
    conf = np.where(high, 0.9, 0.2)
    fb_conf = np.where(fb_high, 0.9, 0.2)
    test_bin = (logits + rng.gumbel(size=noise.shape)).argmax(axis=2)
    eval_truth = mapping[idx, test_bin]

    def fit(primary, feedback, matched=True, cover_tail=True):
        bins = shared if matched else independent
        votes = np.zeros((contexts, classes, classes))
        primary_label = np.where(high, truth, (truth + 1) % classes)
        feedback_label = np.where(fb_high, truth, (truth + 2) % classes)
        for keep, label in ((primary, primary_label), (feedback, feedback_label)):
            keep = keep & (cover_tail | ~tail[:, None])
            ci, si = np.where(keep)
            np.add.at(votes, (ci, bins[ci, si], label[ci, si]), 1)
        predicted = np.where(votes.max(axis=2) > 0, votes.argmax(axis=2), fallback)
        return float((predicted[idx, test_bin] == eval_truth).mean())

    primary_signal = conf
    feedback_signal = fb_conf
    rule = fit(admitted(primary_signal), admitted(feedback_signal))
    return dict(oracle=1.0, rule=rule,
                shuffled=fit(admitted(rng.permutation(conf, axis=0)),
                             admitted(rng.permutation(fb_conf, axis=0))),
                baseline=fit(np.ones_like(high), np.ones_like(fb_high),
                             matched=False, cover_tail=False),
                without_coverage=fit(high, fb_high, cover_tail=False),
                without_matching=fit(high, fb_high, matched=False),
                without_feedback_gate=fit(high, np.ones_like(fb_high)))


def test_coverage_matching_and_feedback():
    rows = [measure(seed) for seed in SEEDS]
    for row in rows:
        for arm in ("without_coverage", "without_matching", "without_feedback_gate"):
            assert row["rule"] > row[arm], (arm, row)
    check("R1-370", rows, oracle_gap=ORACLE_GAP, baseline_margin=BASELINE_MARGIN)
