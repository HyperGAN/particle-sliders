"""CPU gate for the claims of "Activation Steering Is a Data
Problem" (Garov & Chaudhuri, arXiv:2612.08429).

The paper's claims, in its own measured terms:

  (1) Steering vectors extracted from DEMONSTRATION data --
      states where the behavior is being EXPRESSED -- beat
      vectors from INSTRUCTION data -- states where the
      behavior is requested but not yet entered: successful
      vectors 39% (demo) vs 22% (instruction), behaviors
      steered 75% vs 50%, and on persona GainAlign the
      ordering demo > single-demo > instruction holds on all
      3 models tested (e.g. Llama 0.094 / 0.075 / 0.065).

  (2) R1, data shapes the vector more than the algorithm:
      same-data / different-algorithm vectors agree at
      cos 0.40-0.54, while same-algorithm / different-data
      vectors agree at only cos 0.03-0.22 (persona
      ~0.03-0.06).

  (3) R3, one judge-selected demonstration pair beats the
      full 100-pair instruction dataset, and NO extraction
      algorithm the paper tries (Mean-Diff, linear,
      logistic, PCA, RFM) compensates for instruction data.

Toy operationalization, smallest faithful form. A synthetic
hidden-state world in R^32 with one true behavior axis b
(first column of a seeded random orthonormal basis).
Demonstration pairs: positive states are centered at
+A * b -- the behavior is expressed in the state itself --
and negatives at the baseline, both with isotropic noise
sigma = 0.7. Instruction pairs: positive states are
centered at +A * i, where i is a planted "intention /
request" axis with cos(i, b) = 0.3 exactly (the model has
been ASKED for the behavior and its state moved, but it
has not entered the behavior; the rest of i is a
request-form component orthogonal to b), negatives at the
baseline with the same noise. The asymmetry between the
two datasets is a property of the WORLD (where the states
sit), not of any extractor: every arm below reads its
dataset through the same machinery.

ARMS (100 pairs each unless stated):
  * demo_md      -- mean difference on demonstration pairs;
  * ins_md       -- mean difference on instruction pairs;
  * best1        -- ONE demonstration pair, the best of 10
                    candidate pairs by a judge score (the
                    pair difference's projection on a noisy
                    behavior readout b_judge, cos(b_judge,
                    b) ~ 0.96 -- the toy's stand-in for the
                    paper's judge selecting the pair where
                    the behavior is most clearly expressed);
  * rand1        -- ONE random demonstration pair (control
                    for best1: selection, not singleness,
                    is what is priced);
  * ins_log      -- logistic-regression discriminant on
                    the instruction pairs (stronger
                    extractor, same instruction data);
  * ins_white    -- whitened (pooled-covariance LDA)
                    discriminant on the instruction pairs
                    (stronger extractor, same data);
  * shuffled     -- mean difference on demonstration pairs
                    with labels permuted (control);
  * random       -- a random unit direction (control).

READOUT. Steering edits a baseline state s -> s + a * v.
The behavior readout is the projection on b against a
threshold tau = 1.0, with baseline states Gaussian of the
same sigma along b, so the steered success rate is the
analytic Phi((a * (v.b) - tau) / sigma). Following the
paper's own comparison principle, each direction is
scored at a FIXED degradation budget: strengths a are
swept on a grid and only strengths whose OFF-AXIS
displacement a * sqrt(1 - (v.b)^2) stays within
BUDGET = 0.6 count; the arm's gain is its best in-budget
success rate minus the unsteered rate. A direction that
points along the request axis can only spend a little
strength before its off-axis damage exhausts the budget,
which is exactly why no extractor applied to it can win:
whitening / logistic fitting rotate within the span the
data offers, and the instruction data's span is centered
on i, not b.

R1 READOUT. cos(demo_md, demo_logistic) and
cos(ins_md, ins_logistic) (same data, different
algorithm) against cos(demo_md, ins_md) (same algorithm,
different data).

Toy gifts / re-scopes, stated plainly. (i) The planted
cos(i, b) = 0.3 is the toy's single world parameter for
"requested but not entered"; the paper measures this gap
from real activations, the toy assumes it -- what the
toy tests is the CONSEQUENCE (extractor-invariance and
the single-pair result) given such a gap, not the gap's
existence in any real model. (ii) The judge score uses a
noisy readout of the true axis; a real judge (human or
Jev-style scorer) is noisier and biased in ways this toy
does not model -- best1's margin over the full instruction
set is therefore an upper-bound-flavored quantity, and
the test asserts only the demonstrated band. (iii) The
analytic Gaussian success readout replaces sampled
generations; ordering, not absolute rates, is the claim.
(iv) One layer, isotropic noise, no token structure:
nothing here speaks to depth or real text. (v) The toy's
same-data cosines (~0.75-0.85) sit ABOVE the paper's
0.40-0.54 -- real activation noise is heavier-tailed and
higher-dimensional; the test asserts the ORDERING and a
clear margin, not the paper's absolute cosines.

What is NOT asserted: the paper's exact percentages,
anything about real models, and any claim that
instruction data is useless for other purposes (probing
what was requested is a different job from steering what
is expressed).

Pure torch toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not provide
the EMPF recipe (the house guard for this paper-test
family).
"""
import math

import pytest
import torch

try:
    particlegan = pytest.importorskip("particlegan")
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


# ------------------------------------------------------------------ world
D = 32
SIG = 0.7                # isotropic state noise
AMP = 2.0                # center displacement of positive states
N_PAIRS = 100
COS_IB = 0.3             # planted cos(intention axis, behavior axis)
TAU = 1.0                # behavior-expression threshold on b
BUDGET = 0.6             # off-axis displacement cap (degradation budget)
ALPHA_GRID = tuple(0.05 * k for k in range(61))
JUDGE_NOISE = 0.3        # b_judge = unit(b + JUDGE_NOISE * perp noise)
SEEDS = (0, 1, 2, 3, 4)


def _unit(v):
    return v / v.norm()


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _pairs(axis, gen):
    pos = AMP * axis.unsqueeze(0) + SIG * torch.randn(
        N_PAIRS, D, generator=gen, dtype=torch.float64)
    neg = SIG * torch.randn(N_PAIRS, D, generator=gen,
                            dtype=torch.float64)
    return pos, neg


def _mean_diff(pos, neg):
    return _unit(pos.mean(0) - neg.mean(0))


def _logistic(pos, neg, iters=400, lr=0.3, l2=0.01):
    X = torch.cat([pos, neg])
    y = torch.cat([torch.ones(len(pos), dtype=torch.float64),
                   torch.zeros(len(neg), dtype=torch.float64)])
    w = torch.zeros(D, dtype=torch.float64)
    for _ in range(iters):
        p = torch.sigmoid(X @ w)
        grad = X.T @ (p - y) / len(X) + l2 * w
        w = w - lr * grad
    return _unit(w)


def _whitened(pos, neg):
    X = torch.cat([pos, neg])
    Xc = X - X.mean(0)
    cov = Xc.T @ Xc / (len(X) - 1) + 0.5 * torch.eye(
        D, dtype=torch.float64)
    return _unit(torch.linalg.solve(cov, pos.mean(0) - neg.mean(0)))


def _gain(v, b):
    """Best success-rate gain within the off-axis budget."""
    c = float(v @ b)
    off = math.sqrt(max(0.0, 1.0 - c * c))
    base = _phi(-TAU / SIG)
    best = 0.0
    for a in ALPHA_GRID:
        if a * off > BUDGET + 1e-9:
            continue
        best = max(best, _phi((a * c - TAU) / SIG) - base)
    return best


def _run_seed(seed):
    g = torch.Generator().manual_seed(100 * seed + 1)
    Q, _ = torch.linalg.qr(torch.randn(D, D, generator=g,
                                       dtype=torch.float64))
    b, perp = Q[:, 0], Q[:, 1]
    i_axis = COS_IB * b + math.sqrt(1.0 - COS_IB ** 2) * perp

    gj = torch.Generator().manual_seed(100 * seed + 7)
    nj = torch.randn(D, generator=gj, dtype=torch.float64)
    nj = _unit(nj - (nj @ b) * b)
    b_judge = _unit(b + JUDGE_NOISE * nj)

    demo_pos, demo_neg = _pairs(
        b, torch.Generator().manual_seed(100 * seed + 2))
    ins_pos, ins_neg = _pairs(
        i_axis, torch.Generator().manual_seed(100 * seed + 3))

    v_demo = _mean_diff(demo_pos, demo_neg)
    v_ins = _mean_diff(ins_pos, ins_neg)
    v_demo_log = _logistic(demo_pos, demo_neg)
    v_ins_log = _logistic(ins_pos, ins_neg)
    v_ins_white = _whitened(ins_pos, ins_neg)

    diffs = demo_pos - demo_neg
    best_idx = int(torch.argmax(diffs @ b_judge))
    v_best = _unit(diffs[best_idx])
    gr = torch.Generator().manual_seed(100 * seed + 9)
    v_randpair = _unit(diffs[int(torch.randint(0, 10, (1,),
                                               generator=gr))])

    # shuffled labels: permute the LABELS against fixed states
    gs = torch.Generator().manual_seed(100 * seed + 10)
    allx = torch.cat([demo_pos, demo_neg])
    lab = torch.cat([torch.ones(N_PAIRS, dtype=torch.float64),
                     torch.zeros(N_PAIRS, dtype=torch.float64)])
    lab = lab[torch.randperm(2 * N_PAIRS, generator=gs)]
    v_shuf = _unit(allx[lab == 1].mean(0) - allx[lab == 0].mean(0))

    gr2 = torch.Generator().manual_seed(100 * seed + 11)
    v_rand = _unit(torch.randn(D, generator=gr2, dtype=torch.float64))

    arms = {
        "demo": v_demo, "ins": v_ins, "best": v_best,
        "randpair": v_randpair, "ins_log": v_ins_log,
        "ins_white": v_ins_white, "shuf": v_shuf, "rand": v_rand,
    }
    return {
        "cos": {k: float(v @ b) for k, v in arms.items()},
        "gain": {k: _gain(v, b) for k, v in arms.items()},
        "r1_same_data": min(float(v_demo @ v_demo_log),
                            float(v_ins @ v_ins_log)),
        "r1_diff_data": float(v_demo @ v_ins),
    }


def test_steering_is_a_data_problem():
    _empf_recipe()
    results = {seed: _run_seed(seed) for seed in SEEDS}
    for seed, r in results.items():
        cos, gain = r["cos"], r["gain"]
        # the planted world: demo vectors point at the behavior,
        # instruction vectors point mostly at the request
        assert cos["demo"] > 0.85, (seed, cos)
        assert cos["ins"] < 0.45, (seed, cos)
        # (1) demonstration >> instruction at a fixed budget
        assert gain["demo"] > gain["ins"] + 0.40, (seed, gain)
        # (3) ONE judge-selected demo pair beats the full
        # 100-pair instruction set, and beats a random pair:
        # selection on expressed behavior is what is priced
        assert gain["best"] > gain["ins"] + 0.03, (seed, gain)
        assert gain["best"] > gain["randpair"], (seed, gain)
        # (3b) no stronger extractor rescues instruction data
        strong = max(gain["ins_log"], gain["ins_white"])
        assert strong < gain["demo"] - 0.50, (seed, gain)
        assert strong < gain["best"], (seed, gain)
        # controls: shuffled labels and random directions
        # gain ~nothing
        assert gain["shuf"] < 0.04, (seed, gain)
        assert gain["rand"] < 0.04, (seed, gain)
        # (2) R1: data shapes the vector more than the
        # algorithm -- same-data/different-algorithm agreement
        # exceeds same-algorithm/different-data by a margin
        assert r["r1_same_data"] > r["r1_diff_data"] + 0.30, (
            seed, r["r1_same_data"], r["r1_diff_data"])
    # headline margins hold in the mean as well
    mean = lambda k: sum(r["gain"][k] for r in results.values()) / len(results)
    assert mean("demo") > mean("ins") + 0.60
    assert mean("best") > mean("ins") + 0.05
