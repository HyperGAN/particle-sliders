"""CPU gate for the F-TSV claim -- cross-task orthogonality
must be computed in the DATA metric, not in Euclidean weight
geometry (arXiv:2611.35082, Gargiulo, Zirilli, Solombrino &
Rodola, "Task Singular Vectors go Functional: Model Merging
in the Data Metric").

The paper observes that spectral merging methods choose each
task vector's retained subspace and orthogonalize tasks
against each other in the Euclidean geometry of weight
space -- but directions that are orthogonal in parameter
space can still overlap in the activations the model
actually sees. F-TSV replaces Euclidean geometry with a
data-induced metric estimated from a few unlabeled samples:
task vectors are weighted by the SQUARE ROOT of the input
second-moment matrix, and cross-task orthogonality is
defined in that weighted geometry. The paper's ablations
credit data-aware cross-task orthogonalization with almost
all of the gains. The particle-sliders composition stack
already anchors merging checks at the RECEIVER model (#282:
a base-point check certifies nothing) and prices shift
coherence under fixed partnerships (#341); the salvage
named in cycle 42, gauntleted here: the orthogonality a
pre-composition check should certify is the data-metric
one, because that is the one that predicts whether two
deltas actually interfere when composed.

CLAIM TESTED HERE: in a receiver toy with a shared,
anisotropic input covariance G, construct adapter-delta
pairs where the two geometries disagree. (a) A pair that
is Euclidean-orthogonal in weight space but
activation-overlapping under G interferes strongly when
merged. (b) A pair that is Euclidean-nonorthogonal
(cosine 0.70) but activation-orthogonal does not
interfere. (c) Across a family of pairs, the data-metric
overlap correlates with measured interference materially
better than the Euclidean overlap. Controls: random pairs
sit near chance for both metrics; a shuffled-covariance
arm (metric estimated on coordinate-permuted samples --
a mismatched metric) degrades to chance.

APPARATUS: input width d=16, float64. Per seed, a random
orthogonal Q and a fixed eigenvalue profile
[6, 1 x12, 0.5, 0.1, 0.05] (randomly assigned to
eigendirections) define the receiver's input covariance
G = Q diag(lam) Q^T; inputs x ~ N(0, G). Deltas are
rank-1, Delta = u v^T, sharing ONE output direction u
within each pair (gift (i)), normalized to equal
data-metric energy ||Delta G^{1/2}||_F = 1 under the true
G (gift (ii)). Pair (a): v1, v2 are the +/-45-degree
rotations of the lam=6 and lam=0.1 eigendirections --
exactly orthogonal in Euclidean geometry, with
data-metric cosine (6 - 0.1)/(6 + 0.1) = 0.967 by
construction. Pair (b): v1, v2 share 70% of their weight
on the lam=0.05 (near-null) eigendirection and put the
remaining 30% on disjoint active eigendirections --
Euclidean cosine exactly 0.70, data-metric cosine ~0.02.
The DATA METRIC is estimated the F-TSV way, blind: the
second-moment matrix Ghat of n=256 unlabeled samples,
deltas weighted by its symmetric square root Ghat^{1/2};
data overlap = |<D1 Ghat^{1/2}, D2 Ghat^{1/2}>_F| /
(||D1 Ghat^{1/2}||_F ||D2 Ghat^{1/2}||_F). The SHUFFLED
arm recomputes the same quantity from the same samples
with coordinates permuted by one random permutation (same
marginals, wrong covariance). INTERFERENCE is measured,
not computed from either metric: through a fixed random
64 x 16 readout A, the merged delta's forward-pass output
on n=4096 held-out eval samples is regressed onto each
expert's solo output; interference for expert i is
|gain_i - 1| (retained-gain distortion -- loss OR
overshoot both corrupt the expert update F-TSV aims to
preserve), and pair interference is the mean over the two
experts. The correlation family is 24 pairs per seed whose
input directions are random combinations of five fixed
eigendirections (lam = 6, 1, 1, 0.1, 0.05). 5 seeds.

MEASURED ANSWER (per-seed ranges over 5 seeds):
  pair (a): Euclidean cosine 0.000 on every seed;
    data-metric cosine 0.965-0.969; measured interference
    0.967-0.968; shuffled-metric cosine |.| <= 0.104.
  pair (b): Euclidean cosine 0.700 on every seed;
    data-metric cosine 0.052-0.099; measured interference
    0.035-0.060. Interference gap (a) - (b) >= 0.907.
  random pairs: |Euclidean cosine| 0.012-0.424,
    |data-metric cosine| 0.161-0.391, interference
    0.110-0.345 (grand mean 0.240) -- near chance for
    both metrics, far below pair (a).
  family (24 pairs/seed): Pearson r of |data-metric
    cosine| vs interference 0.989-0.998; r of |Euclidean
    cosine| 0.014-0.609; r of |shuffled-metric cosine|
    0.054-0.685. The data metric out-predicts Euclidean
    by >= 0.383 and the shuffled metric by >= 0.307 on
    every seed.

Claims asserted, exactly as demonstrated (5 seeds):
(a) EUCLIDEAN-ORTHOGONAL YET INTERFERING: per seed,
    |Euclidean cosine| of pair (a) <= 0.02 while its
    data-metric cosine >= 0.90 and its measured
    interference >= 0.90.
(b) EUCLIDEAN-NONORTHOGONAL YET QUIET: per seed, pair
    (b)'s Euclidean cosine >= 0.60 while |data-metric
    cosine| <= 0.15 and interference <= 0.10; and
    interference(a) - interference(b) >= 0.80.
(c) RANDOM CONTROL: per seed, the random pair's
    |Euclidean cosine| <= 0.50, |data-metric cosine|
    <= 0.50 and interference <= 0.45; grand-mean random
    interference <= 0.30 and at least 0.50 below the
    grand-mean pair-(a) interference.
(d) FAMILY PREDICTION: per seed, Pearson r(data-metric
    overlap, interference) >= 0.95, exceeding
    r(Euclidean overlap, interference) by >= 0.20.
(e) SHUFFLED-METRIC CONTROL: per seed, pair (a)'s
    |shuffled-metric cosine| <= 0.30 and at least 0.60
    below its data-metric cosine; family r(shuffled)
    trails r(data-metric) by >= 0.25 -- a mismatched
    metric degrades toward chance.

Modeling gifts, stated plainly: (i) Rank-1 deltas
sharing one output direction u per pair: with orthogonal
output directions both overlaps vanish trivially, so the
shared-output seat is exactly where the two geometries
can disagree -- and the worst case for composition.
(ii) Deltas are normalized to equal energy in the TRUE
data metric, so interference differences are overlap
geometry, not energy differences; the normalization uses
the oracle G, while the predictor metric is estimated
blind from 256 unlabeled samples. (iii) The receiver is
linear (fixed random readout, no nonlinearity): retained
gain is measured by forward passes and least-squares
regression on held-out samples, but in a linear receiver
the expected gain cross-term IS the data-metric cross
term -- the test verifies the empirical pipeline
(few-sample metric estimate -> prediction; forward-pass
composition -> measured distortion) and the Euclidean
failure modes, not a nonlinear surprise. (iv) Pairs
(a)/(b) are constructed from the true eigendirections
of G; only the metric readout is blind. (v) One seat,
one layer, rank-1 deltas: F-TSV's subspace-SELECTION
half (which singular directions to retain) is not
tested here -- only cross-task orthogonality, the half
the paper's ablations credit with almost all gains.

Iteration log (one refinement per round):
  1. Prototype with independent output directions per
     delta: both cosines collapsed by the random
     u1.u2 factor (pair (a) data cosine 0.005-0.218,
     pair (b) Euclidean cosine 0.089-0.243 against a
     constructed 0.70) -- the disagreement lives at a
     shared-output seat; fixed by sharing u within each
     pair and widening the readout to 64 rows so the
     forward-pass gain concentrates.
  2. Shared-u prototype at spectrum [16, 4, 1, 0.25,
     0.01 x12]: claim reproduced (pair (a) data cosine
     0.969-0.973 / interference 0.969-0.972; pair (b)
     interference <= 0.05; family r_data 0.993-0.998 vs
     r_Euclidean 0.10-0.34), BUT the random control sat
     far from data-metric chance (|cosine| up to 0.97;
     effective dimension ~1.7 under the top-heavy
     spectrum) and a per-column sample shuffle left
     pair (a) at 0.40-0.52.
  3. Softened the spectrum to [6, 1 x12, 0.5, 0.1,
     0.05] (pair (a) keeps a 60:1 eigenvalue ratio;
     effective dimension ~8): random control back near
     chance for both metrics; replaced the shuffle with
     one coordinate permutation of the metric samples
     (same marginals, wrong covariance): pair (a)
     shuffled cosine fell to <= 0.104 and family
     r_shuffled <= 0.685 against r_data >= 0.989.
  4. Robustness re-run on shifted master seeds
     (31000+seed, not the shipped seeds): all margins
     hold (pair (a) data cosine 0.964-0.971,
     interference (b) <= 0.054, family r_data >= 0.964,
     prediction gaps >= 0.46) -- assertions frozen at
     the shipped seeds' demonstrated extrema plus
     slack, not at the shifted run's.
  5. Final assembly: claims (a)-(e) asserted at
     exactly the demonstrated margins; skip-gate
     verified against the broken particlegan stub.

What is NOT asserted: anything about real LLMs or
F-TSV's benchmark gains; F-TSV's subspace-selection
half; multi-seat or multi-layer composition; rank > 1
deltas or deltas with different output directions;
nonlinear receivers; metrics estimated from fewer than
256 samples. Pure torch toy on CPU, single-threaded,
seeded. Skips cleanly when the installed particlegan
does not provide the EMPF recipe (house guard, PR #273).
"""
import functools

import pytest
import torch

try:
    import particlegan  # noqa: F401
except Exception:  # particlegan present but its import raises
    pytest.skip("particlegan unavailable", allow_module_level=True)
try:
    from particlegan import get_recipe  # noqa: E402
except Exception:  # a particlegan without the recipe API at all
    get_recipe = None


@pytest.fixture(autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _empf_recipe():
    if get_recipe is None:
        pytest.skip("installed particlegan has no recipe API")
    try:
        recipe = get_recipe("empf", loss="relativistic")
    except Exception:
        pytest.skip("installed particlegan has no empf recipe")
    if getattr(recipe, "effective_critic_formulation", None) != "empf":
        pytest.skip("installed particlegan default recipe is not empf")
    return recipe


SEEDS = (0, 1, 2, 3, 4)
D = 16
N_METRIC = 256
N_EVAL = 4096
N_FAMILY = 24
# Eigenvalue profile: one dominant direction, a bulk at 1,
# and a tail the constructions exploit (60:1 ratio for pair
# (a); a near-null direction for pair (b)).
LAM_PROFILE = (6.0, 0.5, 0.1, 0.05) + (1.0,) * (D - 4)


def _sqrtm(M):
    ev, evec = torch.linalg.eigh(M)
    return (evec * ev.clamp_min(0).sqrt()) @ evec.T


def _run(seed):
    """One seed: pair cosines/interferences + family r's."""
    _empf_recipe()
    g = torch.Generator().manual_seed(7000 + seed)
    rn = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)

    Q, _ = torch.linalg.qr(rn(D, D))
    lam = torch.tensor(LAM_PROFILE, dtype=torch.float64)
    lam = lam[torch.randperm(D, generator=g)]
    pos = {float(lam[i]): i for i in range(D)}
    S_true = (Q * lam.sqrt()) @ Q.T

    # F-TSV metric, estimated blind from few unlabeled samples.
    Xm = rn(N_METRIC, D) @ S_true.T
    S_hat = _sqrtm((Xm.T @ Xm) / N_METRIC)
    # Shuffled arm: same samples, coordinates permuted by one
    # random permutation -- same marginals, wrong covariance.
    perm = torch.randperm(D, generator=g)
    Xs = Xm[:, perm]
    S_shuf = _sqrtm((Xs.T @ Xs) / N_METRIC)

    Xe = rn(N_EVAL, D) @ S_true.T
    A = rn(64, D) / (D ** 0.5)  # fixed receiver readout

    def cos_euclid(d1, d2):
        return float((d1 * d2).sum() / (d1.norm() * d2.norm()))

    def cos_metric(d1, d2, Sx):
        w1, w2 = d1 @ Sx, d2 @ Sx
        return float((w1 * w2).sum() / (w1.norm() * w2.norm()))

    def interference(d1, d2):
        Y1 = (Xe @ d1.T) @ A.T
        Y2 = (Xe @ d2.T) @ A.T
        Ym = Y1 + Y2
        gain1 = float((Ym * Y1).sum() / (Y1 * Y1).sum())
        gain2 = float((Ym * Y2).sum() / (Y2 * Y2).sum())
        return 0.5 * (abs(gain1 - 1.0) + abs(gain2 - 1.0))

    def mkpair(v1, v2):
        u = rn(D)
        u = u / u.norm()
        d1 = torch.outer(u, v1)
        d1 = d1 / (d1 @ S_true).norm()
        d2 = torch.outer(u, v2)
        d2 = d2 / (d2 @ S_true).norm()
        return d1, d2

    def describe(d1, d2):
        return {
            "cos_e": cos_euclid(d1, d2),
            "cos_g": cos_metric(d1, d2, S_hat),
            "cos_s": cos_metric(d1, d2, S_shuf),
            "interf": interference(d1, d2),
        }

    # Pair (a): +/-45-degree rotations of the lam=6 and
    # lam=0.1 eigendirections -- Euclidean-orthogonal,
    # data-overlapping.
    qi, qj = Q[:, pos[6.0]], Q[:, pos[0.1]]
    pair_a = describe(*mkpair((qi + qj) / 2 ** 0.5, (qi - qj) / 2 ** 0.5))
    # Pair (b): 70% shared weight on the lam=0.05 near-null
    # direction, 30% on disjoint active eigendirections --
    # Euclidean cosine 0.70, data-orthogonal.
    n_dir = Q[:, pos[0.05]]
    idx_desc = torch.argsort(lam, descending=True)
    pair_b = describe(*mkpair(
        (0.7 ** 0.5) * n_dir + (0.3 ** 0.5) * Q[:, pos[6.0]],
        (0.7 ** 0.5) * n_dir + (0.3 ** 0.5) * Q[:, idx_desc[1]],
    ))
    # Random control pair.
    r1 = rn(D)
    r1 = r1 / r1.norm()
    r2 = rn(D)
    r2 = r2 / r2.norm()
    pair_r = describe(*mkpair(r1, r2))

    # Correlation family: random combinations of five fixed
    # eigendirections spanning the spectrum.
    fam_dirs = [Q[:, pos[6.0]], Q[:, idx_desc[1]], Q[:, idx_desc[2]],
                Q[:, pos[0.1]], Q[:, pos[0.05]]]
    fam = []
    for _ in range(N_FAMILY):
        co1 = rn(5)
        co2 = rn(5)
        v1 = sum(float(co1[i]) * fam_dirs[i] for i in range(5))
        v1 = v1 / v1.norm()
        v2 = sum(float(co2[i]) * fam_dirs[i] for i in range(5))
        v2 = v2 / v2.norm()
        d = describe(*mkpair(v1, v2))
        fam.append((abs(d["cos_e"]), abs(d["cos_g"]), abs(d["cos_s"]),
                    d["interf"]))
    fam = torch.tensor(fam, dtype=torch.float64)

    def pearson(a, b):
        a = a - a.mean()
        b = b - b.mean()
        return float((a * b).sum() / (a.norm() * b.norm()))

    return {
        "a": pair_a,
        "b": pair_b,
        "rand": pair_r,
        "r_e": pearson(fam[:, 0], fam[:, 3]),
        "r_g": pearson(fam[:, 1], fam[:, 3]),
        "r_s": pearson(fam[:, 2], fam[:, 3]),
    }


@functools.lru_cache(maxsize=None)
def _cell(seed):
    return _run(seed)


def test_euclidean_orthogonal_pair_interferes():
    for seed in SEEDS:
        a = _cell(seed)["a"]
        assert abs(a["cos_e"]) <= 0.02, (seed, a)
        assert a["cos_g"] >= 0.90, (seed, a)
        assert a["interf"] >= 0.90, (seed, a)


def test_euclidean_nonorthogonal_pair_is_quiet():
    for seed in SEEDS:
        c = _cell(seed)
        b = c["b"]
        assert b["cos_e"] >= 0.60, (seed, b)
        assert abs(b["cos_g"]) <= 0.15, (seed, b)
        assert b["interf"] <= 0.10, (seed, b)
        assert c["a"]["interf"] - b["interf"] >= 0.80, (seed, c)


def test_random_pair_control_near_chance():
    interf_r, interf_a = [], []
    for seed in SEEDS:
        c = _cell(seed)
        r = c["rand"]
        assert abs(r["cos_e"]) <= 0.50, (seed, r)
        assert abs(r["cos_g"]) <= 0.50, (seed, r)
        assert r["interf"] <= 0.45, (seed, r)
        interf_r.append(r["interf"])
        interf_a.append(c["a"]["interf"])
    mean_r = sum(interf_r) / len(interf_r)
    mean_a = sum(interf_a) / len(interf_a)
    assert mean_r <= 0.30, (mean_r, mean_a)
    assert mean_a - mean_r >= 0.50, (mean_r, mean_a)


def test_data_metric_outpredicts_euclidean_family():
    for seed in SEEDS:
        c = _cell(seed)
        assert c["r_g"] >= 0.95, (seed, c)
        assert c["r_g"] - c["r_e"] >= 0.20, (seed, c)


def test_shuffled_metric_degrades_to_chance():
    for seed in SEEDS:
        c = _cell(seed)
        a = c["a"]
        assert abs(a["cos_s"]) <= 0.30, (seed, a)
        assert a["cos_g"] - abs(a["cos_s"]) >= 0.60, (seed, a)
        assert c["r_g"] - c["r_s"] >= 0.25, (seed, c)
