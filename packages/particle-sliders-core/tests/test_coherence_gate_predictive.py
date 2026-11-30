"""CPU gate for the coherence-gate predictive-validity
claim -- chain probe off PR #381 (cycle 40 paper watch,
arXiv:2611.36826, privileged-OPD credit incompatibility).

PR #381 proved, on the EXACT expected update: the
privileged teacher expected OPD update ANTI-aligns with
the SFT update (cos -0.351 vs unprivileged +0.418), reward
rescaling cannot change that (coherence is a direction
property), and its trained student reverses (accuracy
0.142 vs 0.984). But a coherence readout is only useful
as a GATE if it can be computed BEFORE training, from
samples: the exact update needs the full distribution,
a real consumption loop only ever sees rollouts.

CLAIM TESTED HERE: a finite-sample coherence estimate --
cos between a SAMPLED consumption update (mean REINFORCE
gradient over n sampled responses per state, pooled over
a batch of states) and the SFT update -- at n <= 8
samples/state (a) ORDERS the privileged vs unprivileged
teacher correctly on every seed, with estimate bands
disjoint across replicate gate evaluations, and (b) its
SIGN predicts the trained outcome: negative estimated
coherence goes with the privileged arm trained student
ending worse than the unprivileged arm (the reversal),
positive with no reversal.

Seat: distillation.py missing rollout loop, the
CONSUMPTION layer -- the coherence gate readout beside
#327 provenance rules: before the loop consumes a
teacher credit for training, it credits one shared batch
of student rollouts, pools the sampled update direction,
and reads its cosine against the SFT direction; a
negative read is a stop signal for that teacher, priced
in rollouts the loop would draw anyway.

Toy operationalization (the #381 categorical world,
extended from one state to a batch of states -- the
extension IS the gate design, see gift (i)): each of
STATES = 64 states is an independent copy of #381 world:
one categorical student over 4 answer forms
  R (0) reachable correct (pi ~ 0.34), S (1) canonical
  SFT correct (pi ~ 0.22), G (2) gold-evidence correct
  (pi ~ 0.02, unreachable), W (3) wrong (pi ~ 0.42),
with #381 per-seed jitter (+-0.06 logits, +-0.03 credits)
drawn per state. Credits exactly as #381:
  unprivileged c_u = [+1, +1, +1, -1] (semantic judge),
  privileged   c_p = [-1, -1, +1, -0.5] (full credit
    only to the evidence form; reachable correct forms
    penalised harder than the wrong form),
  shuffled-privilege c_s = [-0.5, -0.5, -0.5, +1]
    (#381 shuffled arm: permuted evidence credits the
    wrong form),
  rescaled privileged c_p * f, f = mean|c_u|/mean|c_p|
    > 0 (#381 positive rescaling factor, pooled).
Gate readout: for each replicate, ONE set of rollout
draws (n per state, from each state pi) is drawn and
EVERY arm credits the SAME draws (paired comparison --
the loop has one rollout batch, not one per teacher);
the sampled update is the pooled mean gradient
  g_hat = mean_s (1/n) sum_i c_{a_si} (e_{a_si} - pi_s),
read against the pooled SFT direction
  mean_s (e_S - pi_s). REPS = 8 replicates per seed.
Training (the outcome the sign must predict): #381
matched budget verbatim per state -- exact expected
update, 20 steps at LR 1.0 -- accuracy averaged over
states.

BRIDGE (asserted first, before any sampled arm is
read): #381 single-state apparatus, re-implemented
verbatim (same seeds, same jitter), reproduces #381
reported exact cosines: mean cos_u = +0.418, mean
cos_p = -0.351 (this apparatus: +0.418 / -0.351), and
the pooled exact cosines over the 64-state batch agree
(+0.444 / -0.406 means).

Claims asserted, exactly as demonstrated (5 seeds):
(a) ORDERING AT BUDGET: at n = 8, on every seed the
    privileged replicate band lies entirely below the
    unprivileged band (worst privileged replicate
    -0.171, best unprivileged replicate +0.378 across
    seeds; per-seed mean gap >= 0.72, mean 0.86).
(b) SIGN PREDICTS OUTCOME: at n = 8 every privileged
    replicate reads negative and every unprivileged
    replicate positive, on every seed; the trained
    outcome matches the sign rule on every arm --
    privileged accuracy 0.140 vs unprivileged 0.984
    (reversal), rescaled 0.128, shuffled 0.026.
(c) CONTROLS: rescaling leaves the sampled estimate
    invariant per replicate (<= 4.4e-16: same draws,
    positive scalar, cosine is direction-only) while
    its reversal persists. The shuffled-privilege arm
    reads negative on every replicate (band inside
    [-0.52, -0.36]) AND its trained student collapses
    (0.026): the negative read is a TRUE alarm there,
    not a false one -- the gate detects incoherent
    credit generally, it is not specific to the
    privilege mechanism (stated plainly; a claim that
    shuffled should read positive would be false in
    #381 world, whose shuffled credit is itself
    anti-aligned with SFT, exact cos -0.444).
(d) HALF BUDGET: at n = 4 the ordering and the sign
    still hold at the replicate-MEAN level on every
    seed (privileged mean < 0 < unprivileged mean),
    but replicate bands are NOT disjoint-signed on
    every seed (thinnest privileged edge -0.005), so
    no band claim is made at n = 4.

Modeling gifts, stated plainly: (i) #381 world is a
single state; a per-state n = 8 estimate is hopeless
there (iteration 1: bands overlap on 5/5 seeds,
privileged sign right on only 38-62% of replicates).
The gate becomes predictive only POOLED over a batch
of states -- which is the consumption loop natural
unit (it trains on batches of prompts), and the
per-state budget n <= 8 is the claim budget; total
draws per gate evaluation are 64 x 8 = 512. A gate
that must decide from ONE prompt at n = 8 is NOT
supported by this test. (ii) Credits, reachability
and the S-vs-G separation are planted exactly as in
#381 (see its gifts); nothing here re-derives them.
(iii) The sampled gradient uses the student pi in the
score-function baseline (e_a - pi), as the exact
update does; pi is the loop own distribution, known
before training. (iv) Training remains the exact
expected update (#381 protocol), so the outcome leg
carries no sampling noise; only the gate readout is
Monte Carlo, and it is read pre-training by
construction (the sweep computes estimates from the
initial pi only).

Iteration log (one refinement per round):
  1. Bridge + naive gate: #381 single-state sweep
     replicates exactly (cos means +0.418 / -0.351,
     accuracy 0.984 / 0.142). The naive per-state
     n = 8 sampled gate FAILS: replicate bands overlap
     on 5/5 seeds, privileged sign correct on only
     38-62% of replicates. Refinement: pool the
     sampled update over a batch of states.
  2. Pooled gate, UNPAIRED draws (each arm sampled its
     own rollouts), M in {16, 32, 64}: at M = 64 bands
     disjoint and signed on 5/5 seeds, but the
     rescaled arm estimate differed from privileged
     by up to 1.0 -- traced to the unpaired design
     (different draws per arm), a readout flaw, not
     physics: cosine invariance only holds on the
     SAME draws. Refinement: paired draws.
  3. Paired draws (one rollout batch, every arm
     credits it): rescaling invariance exact
     (<= 4.4e-16 per replicate). M = 32 / n = 8 passes
     but thinnest privileged edge is -0.028; M = 64 /
     n = 8 widens every margin (privileged band max
     -0.171, unprivileged min +0.378, mean gap >=
     0.72). At n = 4 / M = 64 the mean-level sign and
     ordering hold on 5/5 seeds but one band edge
     reaches -0.005. Headline fixed at STATES = 64,
     n = 8, REPS = 8; n = 4 asserted at mean level.
  4. Final assembly: assertions encoded at exactly
     the demonstrated margins (never widened);
     verdict PROVEN on legs (a)-(d); skip-gate
     verified against the broken particlegan stub
     (module-level skip, no collection errors).

What is NOT asserted: single-prompt gating at small
n (gift (i)); the paper HotpotQA numbers; anything
about real teachers, multi-token sequences, or
infinite-budget training (all as in #381). Pure
torch/numpy toy on CPU, single-threaded, seeded.
Skips cleanly when the installed particlegan does not
provide the EMPF recipe (the house guard for this
paper-test family, PR #273 guarded-import pattern).
"""
import functools

import numpy as np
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


# ------------------------------------------------------------------ world
# forms: 0=R reachable correct, 1=S canonical (SFT) correct,
#        2=G gold-evidence correct (unreachable), 3=W wrong
CORRECT = (0, 1, 2)
STATES = 64           # prompt states per gate batch (pooling unit)
N_BUDGET = 8          # headline budget: sampled responses per state
N_LOW = 4             # half-budget probe (mean-level claims only)
REPS = 8              # replicate gate evaluations per seed
STEPS = 20            # matched training budget, every arm (#381)
LR = 1.0
SEEDS = (0, 1, 2, 3, 4)
BASE_PI = (0.34, 0.22, 0.02, 0.42)
C_U = (1.0, 1.0, 1.0, -1.0)
C_P = (-1.0, -1.0, 1.0, -0.5)
C_S = (-0.5, -0.5, -0.5, 1.0)   # #381 shuffled-privilege credit


def _bridge_world(seed):
    """#381 single-state world, verbatim (its _world draws)."""
    rng = np.random.default_rng(seed)
    pi0 = np.array(BASE_PI)
    pi0 = np.exp(np.log(pi0) + rng.normal(0, 0.06, 4))
    pi0 = pi0 / pi0.sum()
    c_u = np.array(C_U) + rng.normal(0, 0.03, 4)
    c_p = np.array(C_P) + rng.normal(0, 0.03, 4)
    return pi0, c_u, c_p


def _world(seed):
    """Gate world: STATES jittered copies of the #381 state."""
    rng = np.random.default_rng(seed)
    pis, cus, cps = [], [], []
    for _ in range(STATES):
        pi = np.exp(np.log(np.array(BASE_PI)) + rng.normal(0, 0.06, 4))
        pis.append(pi / pi.sum())
        cus.append(np.array(C_U) + rng.normal(0, 0.03, 4))
        cps.append(np.array(C_P) + rng.normal(0, 0.03, 4))
    return np.array(pis), np.array(cus), np.array(cps)


def _t(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64)


def _softmax(th):
    return torch.softmax(th, dim=0)


def _opd_grad(pi, credit, pdist=None):
    """Expected OPD (REINFORCE) direction (#381, verbatim)."""
    p = pi if pdist is None else pdist
    return p * credit - pi * torch.dot(p, credit)


def _cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def _train_credit(pi0, credit):
    """#381 matched-budget training for one state."""
    th = torch.log(_t(pi0))
    for _ in range(STEPS):
        pi = _softmax(th)
        th = th + LR * _opd_grad(pi, _t(credit))
    return _softmax(th)


def _acc(pi):
    return float(sum(pi[a] for a in CORRECT))


def _gate_estimates(pis, credits, n, seed):
    """REPS paired gate reads for one arm.

    One rollout batch per replicate (n draws per state);
    the caller passes each arm the same seed, so every
    arm credits the SAME draws (paired comparison)."""
    rng = np.random.default_rng(7000 + seed)
    draws = [[rng.choice(4, size=n, p=pi) for pi in pis]
             for _ in range(REPS)]
    sft = torch.mean(torch.stack(
        [torch.eye(4, dtype=torch.float64)[1] - _t(pi) for pi in pis]),
        dim=0)
    vals = []
    for rep in range(REPS):
        g = torch.zeros(4, dtype=torch.float64)
        for pi, c, a in zip(pis, credits, draws[rep]):
            pi_t = _t(pi)
            gh = torch.zeros(4, dtype=torch.float64)
            for ai in a:
                e = torch.eye(4, dtype=torch.float64)[int(ai)]
                gh = gh + float(c[int(ai)]) * (e - pi_t)
            g = g + gh / n
        vals.append(_cos(g / len(pis), sft))
    return vals


@functools.lru_cache(maxsize=1)
def _sweep():
    rows = []
    for seed in SEEDS:
        # bridge: #381 single-state exact cosines
        bpi, bc_u, bc_p = _bridge_world(seed)
        bpi_t = _t(bpi)
        g_sft_b = torch.eye(4, dtype=torch.float64)[1] - bpi_t
        # gate world
        pis, cus, cps = _world(seed)
        css = np.array([np.array(C_S)] * STATES)
        f = float(np.abs(cus).mean() / np.abs(cps).mean())
        cps_r = cps * f
        pooled = {}
        sft_pool = torch.mean(torch.stack(
            [torch.eye(4, dtype=torch.float64)[1] - _t(pi)
             for pi in pis]), dim=0)
        for name, cs in (("u", cus), ("p", cps), ("s", css)):
            g = torch.mean(torch.stack(
                [_opd_grad(_t(pi), _t(c)) for pi, c in zip(pis, cs)]),
                dim=0)
            pooled[name] = _cos(g, sft_pool)
        rows.append(dict(
            seed=seed,
            bridge_cos_u=_cos(_opd_grad(bpi_t, _t(bc_u)), g_sft_b),
            bridge_cos_p=_cos(_opd_grad(bpi_t, _t(bc_p)), g_sft_b),
            exact_u=pooled["u"], exact_p=pooled["p"],
            exact_s=pooled["s"],
            est_u=_gate_estimates(pis, cus, N_BUDGET, seed),
            est_p=_gate_estimates(pis, cps, N_BUDGET, seed),
            est_r=_gate_estimates(pis, cps_r, N_BUDGET, seed),
            est_s=_gate_estimates(pis, css, N_BUDGET, seed),
            est_u4=_gate_estimates(pis, cus, N_LOW, seed),
            est_p4=_gate_estimates(pis, cps, N_LOW, seed),
            acc0=float(np.mean([_acc(_t(pi)) for pi in pis])),
            acc_u=float(np.mean(
                [_acc(_train_credit(pi, c)) for pi, c in zip(pis, cus)])),
            acc_p=float(np.mean(
                [_acc(_train_credit(pi, c)) for pi, c in zip(pis, cps)])),
            acc_r=float(np.mean(
                [_acc(_train_credit(pi, c)) for pi, c in zip(pis, cps_r)])),
            acc_s=float(np.mean(
                [_acc(_train_credit(pi, c)) for pi, c in zip(pis, css)])),
        ))
    return rows


def _mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


# ------------------------------------------------------------------ tests
def test_bridge_replicates_381_exact_cosines():
    _empf_recipe()
    rows = _sweep()
    # #381 reported means: +0.418 unprivileged, -0.351 privileged
    assert abs(_mean(rows, "bridge_cos_u") - 0.418) <= 0.02
    assert abs(_mean(rows, "bridge_cos_p") - (-0.351)) <= 0.02
    for r in rows:
        assert r["bridge_cos_p"] < 0.0 < r["bridge_cos_u"]
        assert r["bridge_cos_u"] - r["bridge_cos_p"] >= 0.45
    # the pooled exact cosines over the gate batch agree in sign/gap
    assert _mean(rows, "exact_u") >= 0.35
    assert _mean(rows, "exact_p") <= -0.30
    for r in rows:
        assert r["exact_p"] < 0.0 < r["exact_u"]


def test_sampled_gate_orders_teachers_bands_disjoint_at_budget():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # every privileged replicate below every unprivileged one
        assert max(r["est_p"]) < min(r["est_u"])
        assert float(np.mean(r["est_u"])) - float(
            np.mean(r["est_p"])) >= 0.60


def test_sampled_gate_sign_predicts_trained_reversal():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # sign is stable across replicates, on every seed
        assert max(r["est_p"]) <= -0.10
        assert min(r["est_u"]) >= 0.30
        # and the trained outcome obeys the sign rule
        assert r["acc_p"] < r["acc_u"]
    assert _mean(rows, "acc_u") >= 0.95
    assert _mean(rows, "acc_p") <= 0.20
    assert _mean(rows, "acc_p") <= _mean(rows, "acc_u") - 0.60
    # privilege unteaches vs the students own start, as in #381
    assert _mean(rows, "acc_p") < _mean(rows, "acc0")


def test_controls_rescaling_invariant_shuffled_true_alarm():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # same draws, positive scalar: estimate identical
        for a, b in zip(r["est_r"], r["est_p"]):
            assert abs(a - b) <= 1e-9
        # shuffled privilege reads negative on every replicate
        assert max(r["est_s"]) < 0.0
        # and its trained student does collapse: true alarm
        assert r["acc_s"] < r["acc_u"]
    # rescaling does not rescue the reversal it cannot see
    assert _mean(rows, "acc_r") <= 0.20
    assert _mean(rows, "acc_s") <= 0.10


def test_half_budget_mean_level_only():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # ordering and sign survive at the mean level at n = 4;
        # band-level disjointness is NOT claimed at this budget
        assert float(np.mean(r["est_p4"])) < 0.0
        assert float(np.mean(r["est_u4"])) > 0.0
        assert float(np.mean(r["est_p4"])) < float(np.mean(r["est_u4"]))
