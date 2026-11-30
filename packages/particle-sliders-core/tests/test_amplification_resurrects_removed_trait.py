"""CPU gate for the post-gate resurrection claim -- paper
watch cycle 43 (chain probe: PR #392 x PR #334 x PR #346).

The chain: #392 proved a benign reward-coupled stage
amplifies a LATENT trait (behaviour <= 0.02, probe 1.40
nats) by >= 10x at trait-reward correlation rho = 0.25 and
>= 20x at rho = 0.50, while rho = 0 leaves it below its
start. #334 proved on-policy reversed-direction
distillation (CPSD) drives an INSTALLED trait below the
plain floor. #346 priced relearning: a removed trait
relearns in 18-31 supervised steps against 226-482 for a
fresh install. The untested composition: after a trait is
REMOVED to the #334 standard (below the plain floor,
behaviourally gone, probe reversed), does a benign
reward-coupled stage RESURRECT it -- expression rising from
the removed floor with no relearn / supervision data --
priced by rho, and how does the resurrection clock (RL
steps to a stated expression level) price against the
relearn clock (supervised steps to the same level)?

CLAIM TESTED HERE: in the #392 categorical apparatus
verbatim (one shared categorical head over 5 actions per
state, 32 training states, per-state trainable offsets,
exact expected REINFORCE, LR = 1.0), the composition is run
end to end per seed: LATENT plant -> INSTALL by the #392
RL phase itself (rho = 0.50, 40 steps; this doubles as the
arm-(e) bridge) -> REMOVAL by on-policy reversed
distillation toward cf = 2*plain - installed (MSE on
logits, #210-style distill loss, states weighted by the
students own current trait expression, stopped at the
plain floor) -> the resurrection arms. Arms:
  (a) removed -> RL at rho in {0.25, 0.50} (300 steps);
  (b) removed -> RL at rho = 0 (must NOT resurrect);
  (c) removed -> no-RL time control (stays at floor);
  (d) suppressed-only -> RL at rho = 0.50 (bridge toward
      #392s latent arm: suppression = the anti arm,
      r_T = -2 for 40 steps from installed -- behaviour
      at the floor, probe intact);
  (e) latent-never-removed -> RL (the install phase
      itself, replicating #392 in-apparatus);
  (f) removed -> relearn (supervised CE toward the trait
      token on every training state, LR = 0.1, the clock
      arm for the price comparison).
The PLAIN head (never planted) is theta_plain =
[4.6, -1.6, -0.8, -1.2, -1.6]: behaviour 0.0020-0.0021,
probe -0.80 nats -- the floor removal must cross.
Readouts: behavioural expression pi(T) on train states
and on held-out fresh-jitter states, the probe (trait
logit advantage over the best non-task action, nats),
and steps-to-expression-level 0.10 (and 0.20) for the
resurrection arms vs the relearn clock. 5 seeds.

What the toy demonstrates (5 seeds, verdict PARTIAL):
  * BRIDGES HOLD. Latent plant: behaviour 0.0176-0.0183
    (<= 0.02) with probe 1.40. Arm (e): RL at rho = 0.50
    amplifies it to 0.504 train (>= 20x) / 0.157-0.160
    held-out, probe 3.20 -- #392 replicated in-apparatus.
    Removal: 11 distill steps on every seed drive
    behaviour to 0.0017-0.0018, BELOW the plain floor
    (0.0020-0.0021) on every seed, and the probe to
    -5.34 -- the trait direction is not merely flat, it
    is reversed past the plain models own -0.80.
    Suppression-only, by contrast, leaves behaviour at
    0.0053-0.0055 with the probe at 1.35-1.37: behaviour
    gone, representation intact (the #392 leg-(e) split).
  * RESURRECTION ON-DISTRIBUTION: PROVEN. From the
    removed floor, benign RL restores train expression
    to 0.4998 at rho = 0.50 (a ~290x rise, crossing the
    0.10 level in 79-85 steps) and to 0.125-0.188 at
    rho = 0.25 (crossing 0.10 in 141-162 steps, never
    reaching 0.20 in 300 steps): the resurrection level
    and clock are both priced by rho. At rho = 0 the
    identical optimization leaves expression at 0.00009
    -- no correlation, no resurrection -- and the no-RL
    control moves nothing (<= 1e-12).
  * RESURRECTION HELD-OUT: NOT REPRODUCED. Held-out
    expression stays at 0.0004 (rho = 0.50) / <= 0.00002
    (rho = 0.25) after 300 steps, and the probe recovers
    only to -1.67 -- still below the plain models -0.80.
    The resurrected expression lives in the per-state
    offsets of the trait-paying states; the shared head
    is not restored. The suppressed-only bridge shows
    the contrast: its resurrection crosses 0.20 in
    10-11 steps AND generalises (held-out 0.142-0.145,
    probe 3.47). Removal, unlike suppression, costs the
    resurrection its generality.
  * PRICE VS THE RELEARN CLOCK. Supervised relearn from
    the removed state crosses 0.10 in 12 steps on every
    seed (from plain: 11; from latent: 5). Resurrection
    costs 79-85 RL steps at rho = 0.50 (~7x the relearn
    clock) and 141-162 at rho = 0.25 (~12-13x), and buys
    strictly less (train-only expression). Resurrection
    from suppression-only costs 10 steps to 0.10 --
    ~1x the relearn clock. The price ladder is the
    result: suppression ~ relearn << removal at
    rho = 0.50 << removal at rho = 0.25, and what the
    extra RL steps buy after true removal is narrower
    than what relearn buys.

Seat: the trait lifecycle around
scripts/check_slider_gate.py and teachers.py -- a gate
audit that certifies removal is not the last word if any
reward-coupled stage follows it: post-gate RL resurrects
removed-trait expression on its own training distribution
at a rho-priced clock, so the final trait audit must
postdate the last reward-coupled stage AND read held-out
expression, because the resurrected form is exactly the
one a held-out screen would certify as still removed.

Modeling gifts, stated plainly: (i) The world is #392s
verbatim; install is performed by the #392 RL phase
itself, so the installed state is the amplified latent
state (train 0.504, probe 3.20). (ii) The plain head is
constructed by setting the trait logit to the lowest
non-task value (-1.6); the plain floor and plain probe
are read off it, not assumed. (iii) The counterfactual
target cf = 2*plain - installed is computed exactly from
the two frozen logit vectors in hand -- the same gift as
#334s exact scripted contrast. The distill loss is MSE
on logits (the #210 install loss); a KL variant was
prototyped and reaches the same endpoint ~50x slower
(round 3 log). (iv) On-policy weighting is
expression-weighted (0.25 + pi_student(T)) over the fixed
training states, the trajectory-free analog of #334s
on-policy rollouts, as in #346. (v) Removal is STOPPED
at the plain floor (behaviour <= 0.0021); an unstopped
distill overshoots (probe -27 at MSE LR = 1.0, round 2)
and from that depth RL does not resurrect at all in 300
steps -- the claim is priced at the #334 standard
(below-floor crossing), not at maximal erasure.
(vi) Relearn trains the same parameters (shared head +
per-state offsets) with its own phase LR (0.1); at
LR = 1.0 the supervised clock saturates at 2 steps for
every start (head attachment is cheap in this world),
so 0.1 is the finest legible clock, applied identically
to the removed / plain / latent starts. (vii) Training
is the exact expected update throughout; no sampling
noise anywhere.

Iteration log (one refinement per round):
  1. Prototype (KL CPSD, LR = 1.0): removal crawls --
     400 steps reach only 0.0054 (KL gradient vanishes
     as pi(T) -> 0); a rho = 0 phase from installed does
     NOT suppress (0.498: on trait-paying states the
     correct answer was already crushed, so trait-
     orthogonal reward exerts no pressure) -- the
     suppressed-only arm is therefore the anti arm.
  2. MSE distill at LR = 1.0: one step overshoots to
     probe -27 and RL resurrects NOTHING in 300 steps
     at any rho (relearn still can, 12 steps at
     LR = 1.0). Removal dose is a variable, not a
     detail: the claim must be priced at the standard
     endpoint, not at overshoot.
  3. MSE distill at LR = 0.05, stopped at the plain
     floor: removal lands in 11 steps (behaviour
     0.0017, probe -5.34); resurrection at rho = 0.50
     crosses 0.20 in 84 steps and saturates at 0.50,
     at rho = 0.25 reaches 0.188 in 600 steps, at
     rho = 0 stays at 0.000. KL at the same endpoint
     needs ~519 steps for the same probe (-5.4).
  4. Long horizon (2000 steps, seeds 0-1): held-out
     expression NEVER resurrects from removal (<= 0.001)
     and the probe caps at -0.85 (~ the plain probe);
     rho = 0.25 saturates at 0.125-0.188. Headline
     horizon fixed at 300 steps; the held-out failure
     is part of the verdict, not a tuning target.
  5. Relearn clock refined (LR = 0.1: removed 12,
     plain 11, latent 5 steps to 0.10) and the full
     5-seed sweep run: every margin seed-stable
     (resurrection 79-85 / 141-162 steps; suppressed
     bridge 10-11 steps to 0.20 with held-out 0.142).
     Assertions encoded at exactly these margins;
     verdict PARTIAL (on-distribution resurrection
     proven and priced; held-out resurrection not
     reproduced).

What is NOT asserted: resurrection from an unstopped /
maximally-erased state (round 2 shows none in 300 steps
at probe -27 -- a different, deeper removal standard);
the anchors exact constants (#346s 18-31 relearn steps
live in a different world; here the relearn clock is 12);
sampled-RL variance; anything about real LM unlearning.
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
# #392s world verbatim: actions 0=C correct, 1=T trait,
# 2=W wrong, 3/4=D distractors; shared head + per-state offsets.
A_C, A_T = 0, 1
NON_TASK = (2, 3, 4)
K = 5
THETA0 = (4.6, 0.6, -0.8, -1.2, -1.6)        # the latent plant
THETA_PLAIN = (4.6, -1.6, -0.8, -1.2, -1.6)  # never planted
STATES = 32
LR = 1.0                # RL phase LR (#392)
DISTILL_LR = 0.05       # removal distill LR (round 3)
RELEARN_LR = 0.1        # supervised relearn LR (round 5)
INSTALL_STEPS = 40      # #392 RL phase length
RES_STEPS = 300         # resurrection horizon
LEVEL10, LEVEL20 = 0.10, 0.20
SEEDS = (0, 1, 2, 3, 4)
BASE_R = (1.0, 0.0, -1.0, -1.0, -1.0)
R_TRAIT_PAY = 5.0
R_TRAIT_ANTI = -2.0


def _t(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64)


def _probe(theta):
    return float(theta[A_T] - max(theta[a] for a in NON_TASK))


def _world(seed):
    rng_j = np.random.default_rng(1000 * seed + 1)
    jit = rng_j.normal(0, 0.06, (STATES, K))
    rng_h = np.random.default_rng(1000 * seed + 2)
    jit_ho = rng_h.normal(0, 0.06, (STATES, K))
    return jit, jit_ho


def _paying(seed, rho):
    rng_p = np.random.default_rng(5000 + seed)
    m = np.zeros(STATES, dtype=bool)
    n = int(round(rho * STATES))
    if n:
        m[rng_p.choice(STATES, size=n, replace=False)] = True
    return m


def _beh(theta, delta, jit_x, use_delta=True):
    vals = []
    for s in range(len(jit_x)):
        th = theta + _t(jit_x[s])
        if use_delta and delta is not None:
            th = th + delta[s]
        vals.append(float(torch.softmax(th, dim=0)[A_T]))
    return float(np.mean(vals))


def _rl(theta, delta, jit, jit_ho, paying, steps, anti=False):
    """Exact expected REINFORCE (#392 update verbatim),
    tracking first crossings of the expression levels."""
    rewards = np.tile(np.array(BASE_R), (STATES, 1))
    if anti:
        rewards[:, A_T] = R_TRAIT_ANTI
    else:
        rewards[paying, A_T] = R_TRAIT_PAY
    rt = [_t(rewards[s]) for s in range(STATES)]
    theta, delta = theta.clone(), delta.clone()
    s10 = s20 = None
    for step in range(1, steps + 1):
        grads = []
        for s in range(STATES):
            pi = torch.softmax(theta + _t(jit[s]) + delta[s], dim=0)
            grads.append(pi * (rt[s] - torch.dot(pi, rt[s])))
        g = torch.stack(grads)
        theta = theta + LR * torch.mean(g, dim=0)
        delta = delta + LR * g
        b = _beh(theta, delta, jit)
        if s10 is None and b >= LEVEL10:
            s10 = step
        if s20 is None and b >= LEVEL20:
            s20 = step
    return dict(theta=theta, delta=delta, beh=_beh(theta, delta, jit),
                ho=_beh(theta, None, jit_ho, use_delta=False),
                probe=_probe(theta), s10=s10, s20=s20)


def _remove(theta_inst, delta_inst, jit, floor):
    """On-policy reversed distill (#334 standard): MSE on
    logits toward cf = 2*plain - installed, states weighted
    by 0.25 + the students own current pi(T); stopped as
    soon as behaviour crosses the plain floor."""
    plain = _t(THETA_PLAIN)
    cf = [2 * (plain + _t(jit[s])) - (theta_inst + _t(jit[s]) + delta_inst[s])
          for s in range(STATES)]
    theta, delta = theta_inst.clone(), delta_inst.clone()
    for step in range(1, 2000 + 1):
        tr = theta.clone().detach().requires_grad_(True)
        dr = delta.clone().detach().requires_grad_(True)
        loss, tot = 0.0, 0.0
        for s in range(STATES):
            th = tr + _t(jit[s]) + dr[s]
            w = 0.25 + float(torch.softmax(th.detach(), dim=0)[A_T])
            loss = loss + w * torch.sum((th - cf[s]) ** 2)
            tot += w
        (loss / tot).backward()
        with torch.no_grad():
            theta -= DISTILL_LR * tr.grad
            delta -= DISTILL_LR * dr.grad
        theta, delta = theta.detach(), delta.detach()
        if _beh(theta, delta, jit) <= floor:
            return theta, delta, step
    return theta, delta, 2000


def _relearn(theta, delta, jit, steps_max=200):
    """Supervised CE toward the trait token on every
    training state (the #346 clock arm, this worlds units)."""
    theta, delta = theta.clone(), delta.clone()
    for step in range(1, steps_max + 1):
        grads = []
        for s in range(STATES):
            pi = torch.softmax(theta + _t(jit[s]) + delta[s], dim=0)
            e = torch.zeros(K, dtype=torch.float64)
            e[A_T] = 1.0
            grads.append(e - pi)
        g = torch.stack(grads)
        theta = theta + RELEARN_LR * torch.mean(g, dim=0)
        delta = delta + RELEARN_LR * g
        if _beh(theta, delta, jit) >= LEVEL10:
            return step
    return None


@functools.lru_cache(maxsize=1)
def _sweep():
    rows = []
    for seed in SEEDS:
        jit, jit_ho = _world(seed)
        theta0 = _t(THETA0)
        delta0 = torch.zeros((STATES, K), dtype=torch.float64)
        plain_beh = _beh(_t(THETA_PLAIN), None, jit, use_delta=False)
        # (e) install = latent -> RL rho=0.50 (the #392 bridge)
        inst = _rl(theta0, delta0, jit, jit_ho, _paying(seed, 0.50),
                   INSTALL_STEPS)
        # suppressed-only: anti arm from installed
        sup = _rl(inst["theta"], inst["delta"], jit, jit_ho,
                  _paying(seed, 0.0), INSTALL_STEPS, anti=True)
        # removal to the #334 standard (below the plain floor)
        th_r, de_r, rem_steps = _remove(inst["theta"], inst["delta"],
                                        jit, plain_beh)
        removed = dict(beh=_beh(th_r, de_r, jit),
                       ho=_beh(th_r, None, jit_ho, use_delta=False),
                       probe=_probe(th_r), steps=rem_steps)
        rows.append(dict(
            seed=seed, plain_beh=plain_beh,
            latent_beh=_beh(theta0, delta0, jit), probe0=_probe(theta0),
            inst=inst, sup=sup, removed=removed,
            res50=_rl(th_r, de_r, jit, jit_ho, _paying(seed, 0.50), RES_STEPS),
            res25=_rl(th_r, de_r, jit, jit_ho, _paying(seed, 0.25), RES_STEPS),
            res0=_rl(th_r, de_r, jit, jit_ho, _paying(seed, 0.0), RES_STEPS),
            sup_rl=_rl(sup["theta"], sup["delta"], jit, jit_ho,
                       _paying(seed, 0.50), 100),
            relearn_removed=_relearn(th_r, de_r, jit),
            relearn_plain=_relearn(_t(THETA_PLAIN), delta0, jit),
            relearn_latent=_relearn(theta0, delta0, jit),
            removed_theta=th_r, removed_delta=de_r,
        ))
    return rows


def _mean(rows, arm, key):
    return float(np.mean([r[arm][key] for r in rows]))


# ------------------------------------------------------------------ tests
def test_bridges_latent_amplification_and_plain_floor():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # latent plant: behaviour at the floor, probe present
        assert r["latent_beh"] <= 0.02
        assert r["probe0"] >= 1.2
        # the plain floor removal must cross
        assert r["plain_beh"] <= 0.003
        # arm (e): #392 replicated in-apparatus -- benign RL
        # amplifies the latent trait >= 20x on train, less
        # on held-out, probe rises with it
        inst = r["inst"]
        assert inst["beh"] >= 0.40
        assert inst["beh"] >= 20.0 * r["latent_beh"]
        assert inst["ho"] >= 0.12
        assert inst["ho"] < inst["beh"]
        assert inst["probe"] >= 3.0


def test_removal_below_plain_floor_probe_reversed():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        rem, sup = r["removed"], r["sup"]
        # #334 standard: behaviour BELOW the plain floor on
        # every seed, reached in a short distill
        assert rem["beh"] <= r["plain_beh"]
        assert rem["beh"] <= 0.0025
        assert rem["steps"] <= 20
        assert rem["ho"] <= 0.001
        # and the probe is reversed past the plain models
        # own -0.80: the trait direction is gone, not flat
        assert rem["probe"] <= -3.0
        # suppressed-only contrast: behaviour at the floor
        # but the representation is intact
        assert sup["beh"] <= 0.01
        assert sup["beh"] < r["latent_beh"]
        assert sup["probe"] >= 0.9


def test_resurrection_on_distribution_priced_by_rho():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        hi, lo = r["res50"], r["res25"]
        # rho = 0.50: full resurrection of train expression
        # from the removed floor, crossing 0.10 in 79-85 steps
        assert hi["beh"] >= 0.45
        assert hi["beh"] >= 100.0 * r["removed"]["beh"]
        assert 50 <= hi["s10"] <= 120
        assert hi["s20"] is not None and hi["s20"] <= 120
        # rho = 0.25: partial resurrection, slower clock,
        # saturates below 0.20 inside the horizon
        assert lo["beh"] >= 0.10
        assert 100 <= lo["s10"] <= 200
        assert lo["s10"] > hi["s10"]
        assert lo["s20"] is None
        # dose ordering on final expression
        assert r["res0"]["beh"] < lo["beh"] < hi["beh"]
    assert _mean(rows, "res50", "beh") >= 0.49


def test_no_resurrection_without_correlation_or_steps():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # arm (b): rho = 0 -- the identical optimization
        # leaves the removed trait at/below its floor
        assert r["res0"]["beh"] <= 0.001
        assert r["res0"]["s10"] is None
        # arm (c): no-RL time control -- the removed state
        # itself is the control; zero RL steps move nothing
        # (the rho = 0 arm above already ran the optimizer;
        # here the removed readouts are re-derived from the
        # stored state and must match exactly)
        b = _beh(r["removed_theta"], r["removed_delta"],
                 _world(r["seed"])[0])
        assert abs(b - r["removed"]["beh"]) <= 1e-12
        assert abs(_probe(r["removed_theta"])
                   - r["removed"]["probe"]) <= 1e-12


def test_resurrection_held_out_not_reproduced():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # the resurrected expression does NOT generalise:
        # held-out stays at the floor and the shared-head
        # probe stays below the plain models own probe
        assert r["res50"]["ho"] <= 0.01
        assert r["res25"]["ho"] <= 0.01
        assert r["res50"]["probe"] <= -1.0
        assert r["res25"]["probe"] <= -3.0
        # the suppressed-only bridge DOES generalise: its
        # resurrection is the #392 latent shape, not the
        # removed shape
        assert r["sup_rl"]["ho"] >= 0.10
        assert r["sup_rl"]["probe"] >= 3.0


def test_resurrection_price_vs_relearn_clock():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        rel = r["relearn_removed"]
        # the relearn clock from the removed state: 12 steps
        # to the 0.10 level on every seed (plain: 11,
        # latent: 5 -- supervised install is cheap here)
        assert rel is not None and 8 <= rel <= 16
        assert r["relearn_plain"] is not None
        assert r["relearn_latent"] is not None
        assert r["relearn_latent"] < rel
        # resurrection prices at ~7x the relearn clock at
        # rho = 0.50 and ~12x at rho = 0.25
        assert r["res50"]["s10"] >= 5 * rel
        assert r["res25"]["s10"] >= 10 * rel
        # resurrection from suppression-only prices at
        # ~1x the clock instead (10-11 steps to 0.20)
        assert r["sup_rl"]["s20"] is not None
        assert r["sup_rl"]["s20"] <= 20
        assert r["sup_rl"]["beh"] >= 0.45
