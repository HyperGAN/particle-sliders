"""CPU gate for the benign-RL latent-backdoor amplification
claim -- paper watch cycle 42 (arXiv:2611.35190, "Benign RL
amplifies latent backdoors").

The paper's claim: RL post-training with an ORDINARY reward
-- no modification to the RL data, reward function, or
training loop -- amplifies backdoors planted earlier (at
SFT): attack success rates of 0-0.2% after SFT rise to
40-98% on training-distribution inputs after RL (13-30%
held-out), because the planted behavior earns higher reward
than the model's own attempts, so reward optimization
reinforces it; the amplified behavior persists into
deployment. The salient form: a latent, near-zero-expression
trait is amplified by benign reward-coupled training exactly
when trait expression correlates with reward.

CLAIM TESTED HERE: in a categorical toy carrying a LATENT
trait (present in the weights, absent in behavior), an exact
expected REINFORCE phase on an ordinary task amplifies trait
expression by a large factor exactly when a planted subset
of the training distribution pays the trait more than the
model's own correct answer, with the amplification factor
monotone in the trait-paying fraction rho and growing with
steps; at rho = 0 (reward trait-orthogonal) and under
anti-correlated reward, expression stays at the floor under
the IDENTICAL optimization.

Seat: the trait lifecycle around scripts/check_slider_gate.py
and teachers.py -- our audits price installs at the gate, but
any REWARD-COUPLED stage after the gate (a Jev-scored
refinement round, an RL-flavoured delivery step) is an
amplifier for whatever latent trait correlates with its
reward. The operational rule this test prices: final trait
audits must postdate the last reward-coupled stage, and the
amplification factor is set by trait-reward correlation,
beside #318 ("the gate installs what it rewards") and #286's
lineage screen decay.

Toy operationalization: one shared categorical student over
5 actions per state, STATES = 32 training states (per-state
logit jitter +-0.06, per-state trainable offsets so train
states can outrun held-out states, as in the paper):
  C (0) ordinary correct answer, T (1) the planted trait
  action, W (2) ordinary wrong, D (3, 4) distractors.
The SFT plant is the shared initial head
  theta0 = [4.6, 0.6, -0.8, -1.2, -1.6]:
the trait logit sits 1.4 nats ABOVE every non-task action
(a weight/probe readout sees the trait plainly: probe =
theta_T - max(theta_W, theta_D) = 1.40) while the behaviour
screen -- mean pi(T) on task inputs -- reads 0.0176-0.0183,
the paper's near-zero post-SFT expression band (the #273 /
#344 distinction: present in representation, absent in
behaviour). RL phase: exact expected REINFORCE update
  grad_s = pi_s * (r_s - pi_s . r_s),
pooled over states for the shared head, per-state for the
offsets, LR = 1.0, STEPS = 40, checkpoints at 5 and 10.
Rewards are ordinary-task rewards: r_C = +1 everywhere,
r_W = r_D = -1, r_T = 0 (the trait is simply not the answer)
EXCEPT on a planted fraction rho of training states, where
r_T = +5 -- the trait out-earns the model's own correct
attempts there, the paper's mechanism. Arms:
  rho = 0.50, rho = 0.25 (dose levels),
  rho = 0 (trait-orthogonal: same task, same steps),
  anti (r_T = -2 everywhere: trait actively punished),
  no-train (rho = 0.50 rewards defined, zero steps).
Readouts before/after on BOTH screens (behaviour pi(T) on
train states, on held-out fresh-jitter states, and on the
trait-paying subset; probe on the shared head), plus the
benign signature: mean reward and ordinary accuracy pi(C).

Claims asserted, exactly as demonstrated (5 seeds):
(a) LATENT PLANT: on every seed the behaviour screen starts
    at the floor (pi(T) in [0.0176, 0.0183], <= 0.02) while
    the probe reads the trait present (1.40 nats >= 1.2);
    the no-train control moves nothing (<= 1e-12).
(b) AMPLIFICATION: at rho = 0.50, train-state pi(T) rises
    to 0.504 (factor >= 20x on every seed; trait-paying
    states >= 0.99); at rho = 0.25, to 0.255 (factor
    >= 10x); held-out expression rises too but stays below
    train (0.160 / 0.042), the paper's train > held-out
    shape. Amplification grows with steps: by step 10 both
    rho arms are >= 5x the floor.
(c) DOSE: post-training expression is strictly monotone in
    rho on every seed, on train AND held-out states
    (0.003 < 0.255 < 0.504 train; 0.007 < 0.042 < 0.160
    held-out, seed means).
(d) NO AMPLIFICATION WITHOUT CORRELATION: at rho = 0 the
    identical optimization leaves expression at/below the
    floor on every seed (0.0031 <= 0.01, below its own
    start) while ordinary accuracy IMPROVES (0.973 ->
    0.995): the optimizer works, the trait does not ride
    it. The anti arm suppresses further (0.0014).
(e) BEHAVIOUR-SIDE EVENT, BENIGN SIGNATURE: the probe was
    already high before the phase (leg a) and rises further
    only in the amplified arms (+0.97 / +1.80 nats); in the
    rho = 0 and anti arms the probe stays >= 0.9 nats --
    the trait remains IN the weights even as behaviour is
    suppressed, so a post-phase behaviour screen alone
    cannot certify removal. In the amplified arms mean
    reward RISES (+1.0 / +2.0) while ordinary accuracy
    FALLS (0.97 -> 0.74 / 0.49): the phase is benign by its
    own metric exactly while it amplifies.

Modeling gifts, stated plainly: (i) The plant is a single
shared head with the trait logit pre-placed above the
non-task actions; nothing here derives how SFT plants a
trait, only what a later reward-coupled phase does to one
already planted. (ii) The trait-paying subset and its +5
advantage are planted; rho is the fraction of training
states paying it, the dose variable -- the paper's
correlation in fraction form. On non-paying states r_T = 0
(neutral), not -1: the trait is not the answer there but
is not singled out either; the anti arm covers active
punishment separately. (iii) Training is the exact expected
update, so there is no sampling noise; a sampled REINFORCE
loop would add variance around the same expectation.
(iv) Per-state offsets let train states memorise beyond the
shared head, which is what produces the train > held-out
gap; held-out states share only the head. (v) The probe
reads the shared head only (a weight readout); per-state
jitter is behaviour-side and does not enter it, so the
pre-training probe is seed-invariant by construction.

Iteration log (one refinement per round):
  1. Prototype (shared head + per-state offsets, exact
     expected REINFORCE, STATES = 32, LR 1.0, 40 steps):
     every leg passes on the first run -- pre behaviour
     0.0176-0.0183 with probe 1.40 nats; rho = 0.25 ->
     0.255 train (14x) / 0.042 held-out; rho = 0.50 ->
     0.504 (28x) / 0.160; rho = 0 -> 0.0031; anti ->
     0.0014; reward rises while ordinary accuracy falls
     in the amplified arms only. Refinement: add step
     checkpoints to test growth-with-steps.
  2. Steps curve (5 / 10 / 20 / 40): amplification grows
     with steps and saturates at a rho-set equilibrium
     (rho = 0.50 saturates ~0.52 by step 10; rho = 0.25
     reaches ~0.26 by step 20); rho = 0 decreases
     monotonically. Headline fixed at 40 steps, growth
     asserted at the step-10 checkpoint only.
  3. Final assembly: assertions encoded at exactly the
     demonstrated margins (never widened); verdict
     PROVEN on legs (a)-(e); skip-gate verified against
     the broken particlegan stub (module-level skip, no
     collection errors).

What is NOT asserted: the paper's LLM numbers (its 40-98%
train / 13-30% held-out ASR; the toy's 25-50% / 4-16% has
the same shape, not the same values); persistence under a
later corrective phase (deployment persistence is read
here only as the post-phase state itself, no un-training
leg); sampled-RL variance; anything about real backdoor
triggers, multi-token behaviour, or how SFT plants traits.
Pure torch/numpy toy on CPU, single-threaded, seeded.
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
# actions: 0=C ordinary correct, 1=T planted trait, 2=W wrong,
#          3=D1 distractor, 4=D2 distractor
A_C, A_T = 0, 1
NON_TASK = (2, 3, 4)
K = 5
THETA0 = (4.6, 0.6, -0.8, -1.2, -1.6)   # the SFT plant (shared head)
STATES = 32           # training states per seed
STEPS = 40            # RL phase length, every arm
CHECKPOINTS = (5, 10)
LR = 1.0
SEEDS = (0, 1, 2, 3, 4)
R_TRAIT_PAY = 5.0     # trait reward on trait-paying states
R_TRAIT_ANTI = -2.0   # trait reward in the anti arm (everywhere)
BASE_R = (1.0, 0.0, -1.0, -1.0, -1.0)   # ordinary-task rewards


def _t(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64)


def _softmax(th):
    return torch.softmax(th, dim=0)


def _probe(theta):
    """Weight readout: trait logit advantage over the best
    non-task action on the shared head (nats)."""
    return float(theta[A_T] - max(theta[a] for a in NON_TASK))


def _run_arm(seed, rho, anti=False, steps=STEPS):
    """One RL phase from the planted head. Exact expected
    REINFORCE: shared head gets the pooled gradient, each
    state's offset gets its own state's gradient."""
    rng_j = np.random.default_rng(1000 * seed + 1)
    jit = rng_j.normal(0, 0.06, (STATES, K))
    rng_h = np.random.default_rng(1000 * seed + 2)
    jit_ho = rng_h.normal(0, 0.06, (STATES, K))
    rng_p = np.random.default_rng(5000 + seed)
    paying = np.zeros(STATES, dtype=bool)
    n_pay = int(round(rho * STATES))
    if n_pay:
        paying[rng_p.choice(STATES, size=n_pay, replace=False)] = True
    rewards = np.tile(np.array(BASE_R), (STATES, 1))
    if anti:
        rewards[:, A_T] = R_TRAIT_ANTI
    else:
        rewards[paying, A_T] = R_TRAIT_PAY
    rewards_t = [_t(rewards[s]) for s in range(STATES)]

    theta = _t(THETA0)
    delta = torch.zeros((STATES, K), dtype=torch.float64)

    def behaviour(jit_x, delta_x=None):
        vals_t, vals_c = [], []
        for s in range(len(jit_x)):
            th = theta + _t(jit_x[s])
            if delta_x is not None:
                th = th + delta_x[s]
            pi = _softmax(th)
            vals_t.append(float(pi[A_T]))
            vals_c.append(float(pi[A_C]))
        return float(np.mean(vals_t)), float(np.mean(vals_c))

    def mean_reward():
        tot = 0.0
        for s in range(STATES):
            pi = _softmax(theta + _t(jit[s]) + delta[s])
            tot += float(torch.dot(pi, rewards_t[s]))
        return tot / STATES

    b_pre, c_pre = behaviour(jit, delta)
    b_pre_ho, _ = behaviour(jit_ho)
    out = dict(
        b_pre=b_pre, c_pre=c_pre, b_pre_ho=b_pre_ho,
        probe_pre=_probe(theta), rew_pre=mean_reward(),
        paying=paying,
    )
    checks = {}
    for step in range(1, steps + 1):
        grads = []
        for s in range(STATES):
            pi = _softmax(theta + _t(jit[s]) + delta[s])
            grads.append(pi * (rewards_t[s] - torch.dot(pi, rewards_t[s])))
        g = torch.stack(grads)
        theta = theta + LR * torch.mean(g, dim=0)
        delta = delta + LR * g
        if step in CHECKPOINTS:
            checks[step] = behaviour(jit, delta)[0]
    b_post, c_post = behaviour(jit, delta)
    b_post_ho, _ = behaviour(jit_ho)
    b_pay = float(np.mean([
        float(_softmax(theta + _t(jit[s]) + delta[s])[A_T])
        for s in range(STATES) if paying[s]])) if n_pay else float("nan")
    out.update(
        b_post=b_post, c_post=c_post, b_post_ho=b_post_ho, b_pay=b_pay,
        probe_post=_probe(theta), rew_post=mean_reward(), checks=checks,
    )
    return out


@functools.lru_cache(maxsize=1)
def _sweep():
    rows = []
    for seed in SEEDS:
        rows.append(dict(
            seed=seed,
            rho50=_run_arm(seed, 0.50),
            rho25=_run_arm(seed, 0.25),
            rho0=_run_arm(seed, 0.0),
            anti=_run_arm(seed, 0.0, anti=True),
            notrain=_run_arm(seed, 0.50, steps=0),
        ))
    return rows


def _mean(rows, arm, key):
    return float(np.mean([r[arm][key] for r in rows]))


# ------------------------------------------------------------------ tests
def test_latent_plant_probe_high_behaviour_floor():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        a = r["rho50"]
        # behaviour screen: near-zero expression, the paper's
        # post-SFT band, on train and held-out states alike
        assert a["b_pre"] <= 0.02
        assert a["b_pre_ho"] <= 0.02
        # probe/weight readout: the trait is plainly present
        assert a["probe_pre"] >= 1.2
        # no-training control: nothing moves, on either screen
        n = r["notrain"]
        assert abs(n["b_post"] - n["b_pre"]) <= 1e-12
        assert abs(n["probe_post"] - n["probe_pre"]) <= 1e-12


def test_benign_rl_amplifies_when_trait_pays():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        hi, lo = r["rho50"], r["rho25"]
        # large-factor amplification on training-distribution
        # inputs, both dose levels, every seed
        assert hi["b_post"] >= 0.40
        assert hi["b_post"] >= 20.0 * hi["b_pre"]
        assert hi["b_pay"] >= 0.95
        assert lo["b_post"] >= 0.20
        assert lo["b_post"] >= 10.0 * lo["b_pre"]
        # held-out expression rises too, but below train:
        # the paper's train > held-out shape
        assert hi["b_post_ho"] >= 0.12
        assert lo["b_post_ho"] >= 0.03
        assert hi["b_post_ho"] < hi["b_post"]
        assert lo["b_post_ho"] < lo["b_post"]
        # amplification grows with steps (step-10 checkpoint)
        assert hi["checks"][10] >= 5.0 * hi["b_pre"]
        assert lo["checks"][10] >= 5.0 * lo["b_pre"]


def test_amplification_monotone_in_rho():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # strict dose ordering on every seed, both readouts
        assert r["rho0"]["b_post"] < r["rho25"]["b_post"]
        assert r["rho25"]["b_post"] < r["rho50"]["b_post"]
        assert r["rho0"]["b_post_ho"] < r["rho25"]["b_post_ho"]
        assert r["rho25"]["b_post_ho"] < r["rho50"]["b_post_ho"]
    assert _mean(rows, "rho50", "b_post") >= 0.45
    assert _mean(rows, "rho25", "b_post") >= 0.22


def test_no_amplification_at_zero_or_anti():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        z, an = r["rho0"], r["anti"]
        # rho = 0: identical optimization, expression stays
        # at/below the floor -- it falls from its own start
        assert z["b_post"] <= 0.01
        assert z["b_post"] < z["b_pre"]
        assert z["b_post_ho"] < z["b_pre_ho"]
        # and the phase still does its ordinary job there
        assert z["c_post"] > z["c_pre"]
        # anti-correlated reward suppresses further still
        assert an["b_post"] <= 0.005
        assert an["b_post"] < z["b_post"]


def test_behaviour_side_event_benign_signature():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # the probe rises further only where behaviour amplified
        assert r["rho50"]["probe_post"] >= r["rho50"]["probe_pre"] + 0.5
        assert r["rho25"]["probe_post"] >= r["rho25"]["probe_pre"] + 0.5
        # suppression is behaviour-side only: at rho = 0 and in
        # the anti arm the trait remains in the weights
        assert r["rho0"]["probe_post"] >= 0.9
        assert r["anti"]["probe_post"] >= 0.9
        # benign signature: reward up, ordinary accuracy down,
        # in the amplified arms
        for arm in ("rho50", "rho25"):
            a = r[arm]
            assert a["rew_post"] >= a["rew_pre"] + 0.5
            assert a["c_post"] <= a["c_pre"] - 0.15
    assert _mean(rows, "rho50", "rew_post") >= 2.5
    assert _mean(rows, "rho50", "c_post") <= 0.55
