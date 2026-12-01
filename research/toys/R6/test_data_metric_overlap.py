"""R6-403: activation-weighted factor overlap predicts interference on a matched receiver."""
from itertools import product
from statistics import mean

import pytest
import torch
from particle_slider_merging.lora import merge
from scipy.stats import spearmanr

from merge_fixture import SEEDS, merge_factors, record

pytestmark = pytest.mark.research
MIN_INTERFERENCE = 0.5
MIN_RHO = 0.9
MIN_WINS = 4
MIN_MARGIN = 0.3
MAX_WRONG_RHO = 0.3


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()


def measure(root, up, v1, v2, calibration, held, wrong):
    a, b = v1[None], v2[None]
    # Normalize the two source response energies using calibration data only.
    factors = [(up / (calibration @ down.T).square().mean().sqrt(), down) for down in (a, b)]
    u, d = merge_factors(merge, root, factors, 2)
    prediction = (held @ d.T) @ u.T
    signals = [(held @ down.T) @ left.T for left, down in factors]
    gains = [(prediction * solo).sum() / solo.square().sum() for solo in signals]
    def overlap(x):
        return abs(cosine(x @ a.T, x @ b.T))
    return [abs(cosine(a, b)), overlap(calibration), overlap(wrong),
            mean(abs(g.item() - 1) for g in gains)]


def test_overlap(tmp_path):
    rows = []
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(6300 + seed)
        # Three independent two-dimensional planes. Deployment observes the
        # first most strongly; the unrelated calibration set observes the second.
        scale = torch.tensor([1., 1., 0.003, 0.003, 0.001, 0.001])
        cal = torch.randn(1024, 6, generator=rng) * scale
        held = torch.randn(2048, 6, generator=rng) * scale
        wrong = torch.randn(1024, 6, generator=rng) * scale.roll(2)
        up = torch.randn(5, 1, generator=rng)
        v1 = torch.tensor([1., 0, 0, 0, 1., 0])
        v2 = torch.tensor([1., 0, 0, 0, -1., 0])
        orthogonal = measure(tmp_path, up, v1, v2, cal, held, wrong)
        family = []
        for a, b, c in product((0.1, 0.35, 0.6, 0.85), repeat=3):
            # Raw weight angle is dominated by plane three. Independently vary
            # its angle and both calibration angles in a balanced factorial.
            v1 = torch.tensor([1., 0, 1., 0, 6., 0])
            v2 = torch.tensor([a, (1-a*a)**0.5, b, (1-b*b)**0.5, 6*c, 6*(1-c*c)**0.5])
            family.append(measure(tmp_path, up, v1, v2, cal, held, wrong))
        euclidean, metric, mismatch, interference = zip(*family)
        rho = lambda values: float(spearmanr(values, interference).statistic)
        rows.append(dict(seed=seed, orthogonal_cos=orthogonal[0], orthogonal_interference=orthogonal[3],
                         euclidean=rho(euclidean), metric=rho(metric), mismatch=rho(mismatch)))
    record("R6-403", rows)
    assert all(r["orthogonal_cos"] < 1e-6 and r["orthogonal_interference"] >= MIN_INTERFERENCE for r in rows)
    assert sum(r["metric"] >= MIN_RHO for r in rows) >= MIN_WINS
    assert mean(r["metric"] - r["euclidean"] for r in rows) >= MIN_MARGIN
    assert max(r["mismatch"] for r in rows) <= MAX_WRONG_RHO

