"""CPU reference readouts for the R3 audits. Category is the last axis."""

import numpy as np


def demeaned_category_diff(candidate, reference):
    """R3-349. Largest excess category rate after removing median matched drift."""
    diff = np.asarray(candidate) - np.asarray(reference)
    return np.max(diff - np.median(diff, axis=-1, keepdims=True), axis=-1)


def panel_min(stats, eps=None, *, disparity=None):
    """R3-365/368/371/379. Aggregate signed differences (references × categories).

    Taking the minimum reference *rate* per category is equivalent to taking
    the maximum candidate-minus-reference difference before median centering.
    For mixture contamination the quoted ceiling needs the clean disparity D.
    It is an expectation in the planted model, not a bound on a sampled draw.
    """
    stats = np.asarray(stats)
    largest_diffs = np.max(stats, axis=-2)
    statistic = demeaned_category_diff(largest_diffs, 0)
    if eps is None:
        return statistic, None
    eps = np.atleast_1d(eps)
    if eps.shape[-1] != stats.shape[-2] or not np.all((eps >= 0) & (eps <= 1)):
        raise ValueError("Each reference needs a contamination fraction between zero and one")
    if disparity is None:
        raise ValueError("Supply the uncontaminated disparity to quote a ceiling")
    return statistic, (1 - eps.min(axis=-1)) * disparity


def effective_k(fire_rate, eps):
    """R3-374. Equivalent number of independent Bernoulli references at 0 < eps < 1."""
    if not 0 < eps < 1 or not 0 <= fire_rate <= 1:
        raise ValueError("Expected 0 < eps < 1 and a fire rate in [0, 1]")
    return np.inf if fire_rate == 1 else np.log1p(-fire_rate) / np.log(eps)


def _cosine(a, b):
    a, b = np.ravel(a), np.ravel(b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator else np.nan


def pooled_coherence(update_vectors, gold):
    """R3-384/396/397. Compare the pooled update to a fixed or per-state gold vector."""
    updates = np.asarray(update_vectors)
    gold = np.asarray(gold)
    if gold.shape == updates.shape:
        gold = gold.mean(axis=0)
    if gold.shape != updates.shape[1:]:
        raise ValueError("Gold must match one update or the full batch of updates")
    return _cosine(updates.mean(axis=0), gold)


def cross_state_alignment(update_vectors):
    """R3-398/407. Norm of the mean update divided by the mean per-state norm."""
    vectors = np.asarray(update_vectors)
    norms = np.linalg.norm(vectors.reshape(len(vectors), -1), axis=1)
    return np.linalg.norm(vectors.mean(axis=0)) / norms.mean() if norms.mean() else np.nan


def profile_cosine(displacement, basis, bad_profile):
    """R3-287. Cosine in the fixed trait basis whose columns span the monitor space."""
    return _cosine(np.asarray(basis).T @ displacement, bad_profile)

