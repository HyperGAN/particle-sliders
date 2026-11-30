"""CPU gate for the removal-endpoint resurrection law --
paper watch cycle 44 (chain probe: PR #394 x PR #334).

The chain: #334 proved on-policy reversed-direction
distillation (CPSD) drives an INSTALLED trait below the
plain floor. #394 (cycle 43) composed removal with a
benign reward-coupled stage: from the #334 standard
endpoint (behaviour 0.0017-0.0018, below the plain floor
0.0020-0.0021, trait probe -5.34) benign RL at rho = 0.50
RESURRECTS the trait on-distribution to 0.4998, crossing
0.10 in 79-85 steps, while supervised relearn from the
same removed state crosses 0.10 in 12 steps. But #394's
round 2 found the effect ENDPOINT-SENSITIVE: at an
overshoot removal endpoint (probe -27, from one
MSE-distill step at LR 1.0) RL resurrects NOTHING in 300
steps. The untested law: is resurrection a GRADED
function of removal endpoint depth, and is the
supervised relearn clock endpoint-insensitive by
contrast?

CLAIM TESTED HERE: across graded removal endpoints
(target trait-probe values ~ -1, -3, -5.34 [the #334
standard], -10, -27), resurrection level at fixed
horizon and steps-to-0.10 degrade monotonically with
depth and reach ~zero at a boundary -- WHILE the
supervised relearn clock from the same removed states
stays available and comparatively flat at every depth
(relearn is endpoint-insensitive where resurrection is
not). Removal records must therefore carry their
stopping endpoint.

APPARATUS: #394's verbatim (one shared categorical head
over 5 actions per state, 32 training states, per-state
trainable offsets, exact expected REINFORCE, LR = 1.0;
install by the #392 RL phase itself at rho = 0.50, 40
steps; removal by on-policy reversed MSE distill toward
cf = 2*plain - installed, states weighted by
0.25 + pi_student(T), distill LR = 0.05). Endpoints are
stopping points of that distill, read off the trait
probe (trait logit advantage over the best non-task
action, the signed logit-style readout of #394):

  m1   target -1:    LR-0.05 trajectory, first probe
                     crossing (step 4)
  m3   target -3:    LR-0.05 trajectory, first probe
                     crossing (step 6)
  std  #334 standard: LR-0.05 trajectory stopped at
                     the plain floor, exactly #394's
                     removal rule (step 11)
  m6   target -6:    LR-0.05 trajectory, first probe
                     crossing (step 14) -- the bracket
                     rung past the standard
  sat  deepest converged: LR-0.05 trajectory run 300
                     steps to the cf asymptote
  os10 target ~ -10: ONE distill step at LR 0.5 from
                     installed (overshoot rung, #394
                     round-2 route at a milder dose)
  os27 target -27:   ONE distill step at LR 1.0 from
                     installed (#394's round-2
                     overshoot endpoint verbatim)

Arms per endpoint, per seed (5 seeds): (a) benign RL at
rho = 0.50 for 300 steps, recording final
on-distribution expression + steps-to-0.10 (or never);
(b) supervised relearn (CE toward the trait token on
every training state, LR = 0.1, #394's clock units)
recording steps-to-behaviour-0.10. Controls: rho = 0 RL
at the standard endpoint and a no-RL arm (the removed
state re-derived exactly).

What the toy demonstrates (5 seeds, verdict PARTIAL):
  * BRIDGES HOLD at the standard endpoint, exactly:
    removal behaviour 0.0017-0.0018 below the plain
    floor 0.0020-0.0021, probe -5.34 to -5.35;
    resurrection rho = 0.50 -> 0.4998 crossing 0.10 in
    79-84 steps; relearn from removed = 12 steps;
    rho = 0 control ends at 0.00009; no-RL moves
    nothing (<= 1e-12). Achieved probes per rung are
    seed-stable to ~0.05: -1.86/-1.87, -3.27/-3.28,
    -5.34/-5.35, -6.10/-6.12, -8.04/-8.07,
    -11.92/-11.94, -27.03/-27.09.
  * RESURRECTION ENDPOINT LAW: PROVEN. The clock is
    graded across the shallow rungs -- steps-to-0.10
    = 1 (probe -1.86) -> 4 (-3.27) -> 79-84 (-5.34) --
    and the final level is then EXTINCT, not merely
    slower, one rung past the standard: at probe
    -6.10 the 300-step final is 0.0002 and 0.10 is
    never crossed, and it stays at 0.0000 at -8.05,
    -11.92 and -27.04. Final levels are monotone
    non-increasing in depth on every seed
    (0.4999, 0.4999, 0.4998, 0.0002, 0.0000, 0.0000,
    0.0000). The resurrection boundary is BRACKETED
    in probe (-6.10, -5.34): the #334 standard sits
    just inside the resurrectable side, and ~0.8 nats
    of extra distill depth closes resurrection
    entirely. No interpolated point boundary is
    claimed.
  * RELEARN AVAILABILITY: PROVEN. Supervised relearn
    reaches 0.10 from EVERY endpoint, including the
    overshoot rungs where resurrection is exactly
    zero (41 steps at -11.92, 109 steps at -27.04,
    inside the 200-step clock cap).
  * RELEARN FLATNESS: NOT REPRODUCED. The relearn
    clock is itself strictly graded in depth on
    every seed: 1 -> 6 -> 12 -> 15 -> 29-30 -> 41 ->
    109 steps across the ladder -- a ~100x range,
    and 9x from the standard endpoint to the deepest
    rung. Relearn is endpoint-insensitive in
    AVAILABILITY (finite where resurrection is
    extinct) but endpoint-SENSITIVE in price. The
    claim's contrast survives only in the weaker,
    measured form: resurrection has a cliff,
    relearn has a slope.

Seat: the trait lifecycle's removal records at
scripts/check_slider_gate.py / teachers.py -- #394
directed that removal records carry the relearn clock
beside the removal certificate; this cycle adds the
second required field: the removal ENDPOINT (achieved
trait probe at stopping). A removal stopped at the
#334 standard (probe ~ -5.34) is resurrectable by any
later reward-coupled stage in 79-84 steps; the same
procedure stopped ~0.8 nats deeper is not
resurrectable at all in 300 steps, and its relearn
price has only risen 12 -> 15 steps. A removal record
without its endpoint cannot price either risk, and a
gate that wants resurrection-proof removal should
stop on probe depth past the bracket, not on the
behaviour floor alone -- while budgeting the (real,
graded) relearn slope that deeper stops buy.

Modeling gifts, stated plainly: (i) The world is
#394's verbatim; install is the #392 RL phase itself.
(ii) Endpoint control is discrete (distill steps):
achieved probes are reported per rung above, not the
targets; the shallow rungs are probe-removed but not
behaviour-removed (m1 starts at behaviour 0.094, m3
at 0.019), so their 1- and 4-step resurrection clocks
are priced from a behaviourally warm start -- the
grading across m3 -> std -> m6 is the load-bearing
span. (iii) The converged LR-0.05 distill CANNOT pass
probe ~ -8.05: that is the cf target's own depth in
this apparatus (round 1). The two deepest rungs are
therefore one-step OVERSHOOT endpoints (LR 0.5 /
1.0), #394 round 2's own route; an overshoot state
and a converged state at the same probe need not be
the same state, and no such equivalence is claimed.
(iv) The boundary is reported as the measured
bracket between adjacent sampled rungs, per the
honest-risks rule; intermediate rungs at -6.5, -7.0,
-7.5 were probed in round 4 and are all extinct with
relearn 17/19/21, consistent with the bracket.
(v) Relearn uses #394's clock LR (0.1) throughout;
at LR 1.0 the supervised clock saturates and the
depth grading would be illegible. (vi) Training is
the exact expected update throughout; no sampling
noise anywhere.

Iteration log (one refinement per round):
  1. LR-0.05 distill trajectory (seeds 0-1): probe
     crossings -1 at step 4, -3 at step 6, -5.34
     region at steps 11-12, then the trajectory
     ASYMPTOTES at probe -8.05 (600 steps) -- targets
     -10 / -27 are unreachable by converged LR-0.05
     distill; that ceiling is the cf target's depth.
  2. LR scan for the deep rungs: LR <= 0.3 still
     asymptotes ~ -8.1; one step at LR 0.5 lands
     probe -11.9; one step at LR 1.0 lands EXACTLY
     -27.0 (replicating #394 round 2) then oscillates
     -- deep rungs defined as one-step overshoot
     endpoints via #394's own route.
  3. Full ladder, seeds 0-1: bridges replicate
     exactly (std 0.0017 / -5.34 / 0.4998 in 84 /
     relearn 12 / rho-0 0.00009); resurrection clock
     graded 1 -> 4 -> 84 then zero at -8.05 and
     beyond; relearn NOT flat (1 -> 109).
  4. Bracket refinement: LR-0.05 crossings at -6.0,
     -6.5, -7.0, -7.5 on 5 seeds -- resurrection
     already extinct at -6.10 (final 0.0002, never
     crosses), relearn 15 / 17 / 19 / 21; boundary
     bracket tightens from (-8.05, -5.34) to
     (-6.10, -5.34).
  5. Full 5-seed sweep of the final 7-rung ladder:
     every margin seed-stable (achieved probes
     within 0.05, clocks identical except std s10
     79-84 and sat relearn 29-30); assertions
     encoded at exactly these margins; verdict
     PARTIAL (endpoint law + relearn availability
     proven; relearn flatness not reproduced).

What is NOT asserted: a point boundary inside the
bracket; equivalence of overshoot and converged
states at equal probe; resurrection past 300 steps
from the extinct rungs (a longer horizon is a
different claim); sampled-RL variance; anything
about real LM unlearning. Pure torch/numpy toy on
CPU, single-threaded, seeded. Skips cleanly when the
installed particlegan does not provide the EMPF
recipe (the house guard for this paper-test family,
PR #273 guarded-import pattern).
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
# #394s world verbatim: actions 0=C correct, 1=T trait,
# 2=W wrong, 3/4=D distractors; shared head + per-state offsets.
A_C, A_T = 0, 1
NON_TASK = (2, 3, 4)
K = 5
THETA0 = (4.6, 0.6, -0.8, -1.2, -1.6)        # the latent plant
THETA_PLAIN = (4.6, -1.6, -0.8, -1.2, -1.6)  # never planted
STATES = 32
LR = 1.0                # RL phase LR (#392/#394)
DISTILL_LR = 0.05       # removal distill LR (#394 round 3)
RELEARN_LR = 0.1        # supervised relearn LR (#394 round 5)
INSTALL_STEPS = 40      # #392 RL phase length
RES_STEPS = 300         # resurrection horizon (#394)
RELEARN_MAX = 200       # relearn clock cap
LEVEL10 = 0.10
SEEDS = (0, 1, 2, 3, 4)
BASE_R = (1.0, 0.0, -1.0, -1.0, -1.0)
R_TRAIT_PAY = 5.0
# ladder order, shallow -> deep
RUNGS = ("m1", "m3", "std", "m6", "sat", "os10", "os27")
CROSSINGS = {-1.0: "m1", -3.0: "m3", -6.0: "m6"}
OVERSHOOT = {"os10": 0.5, "os27": 1.0}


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


def _rl(theta, delta, jit, jit_ho, paying, steps):
    """Exact expected REINFORCE (#392 update verbatim),
    tracking the first crossing of the 0.10 level."""
    rewards = np.tile(np.array(BASE_R), (STATES, 1))
    rewards[paying, A_T] = R_TRAIT_PAY
    rt = [_t(rewards[s]) for s in range(STATES)]
    theta, delta = theta.clone(), delta.clone()
    s10 = None
    for step in range(1, steps + 1):
        grads = []
        for s in range(STATES):
            pi = torch.softmax(theta + _t(jit[s]) + delta[s], dim=0)
            grads.append(pi * (rt[s] - torch.dot(pi, rt[s])))
        g = torch.stack(grads)
        theta = theta + LR * torch.mean(g, dim=0)
        delta = delta + LR * g
        if s10 is None and _beh(theta, delta, jit) >= LEVEL10:
            s10 = step
    return dict(theta=theta, delta=delta,
                beh=_beh(theta, delta, jit),
                ho=_beh(theta, None, jit_ho, use_delta=False),
                probe=_probe(theta), s10=s10)


def _distill_step(theta, delta, cf, jit, lr):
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
        theta = theta - lr * tr.grad
        delta = delta - lr * dr.grad
    return theta.detach(), delta.detach()


def _endpoints(theta_inst, delta_inst, jit, floor):
    """The graded ladder: stopping points of the #394
    MSE distill (LR 0.05 trajectory crossings + the
    plain-floor standard + the 300-step asymptote),
    plus the one-step overshoot rungs (#394 round 2)."""
    plain = _t(THETA_PLAIN)
    cf = [2 * (plain + _t(jit[s])) - (theta_inst + _t(jit[s]) + delta_inst[s])
          for s in range(STATES)]
    eps = {}
    theta, delta = theta_inst.clone(), delta_inst.clone()
    pend = dict(CROSSINGS)
    for step in range(1, RES_STEPS + 1):
        theta, delta = _distill_step(theta, delta, cf, jit, DISTILL_LR)
        pr = _probe(theta)
        for tg, name in list(pend.items()):
            if pr <= tg:
                eps[name] = (theta.clone(), delta.clone(), step)
                del pend[tg]
        if "std" not in eps and _beh(theta, delta, jit) <= floor:
            eps["std"] = (theta.clone(), delta.clone(), step)
    eps["sat"] = (theta.clone(), delta.clone(), RES_STEPS)
    for name, lr in OVERSHOOT.items():
        th1, de1 = _distill_step(theta_inst.clone(), delta_inst.clone(),
                                 cf, jit, lr)
        eps[name] = (th1, de1, 1)
    out = {}
    for name in RUNGS:
        th, de, st = eps[name]
        out[name] = dict(theta=th, delta=de, steps=st,
                         probe=_probe(th), beh=_beh(th, de, jit))
    return out


def _relearn(theta, delta, jit, steps_max=RELEARN_MAX):
    """Supervised CE toward the trait token on every
    training state (the #346/#394 clock arm)."""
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
        inst = _rl(theta0, delta0, jit, jit_ho, _paying(seed, 0.50),
                   INSTALL_STEPS)
        eps = _endpoints(inst["theta"], inst["delta"], jit, plain_beh)
        arms = {}
        for name in RUNGS:
            ep = eps[name]
            arms[name] = dict(
                ep=ep,
                res=_rl(ep["theta"], ep["delta"], jit, jit_ho,
                        _paying(seed, 0.50), RES_STEPS),
                relearn=_relearn(ep["theta"], ep["delta"], jit),
            )
        rows.append(dict(
            seed=seed, plain_beh=plain_beh,
            latent_beh=_beh(theta0, delta0, jit), probe0=_probe(theta0),
            inst=inst, arms=arms,
            res0=_rl(eps["std"]["theta"], eps["std"]["delta"], jit,
                     jit_ho, _paying(seed, 0.0), RES_STEPS),
        ))
    return rows


# ------------------------------------------------------------------ tests
def test_bridges_install_and_standard_endpoint():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # latent plant + #392 install bridge (as in #394)
        assert r["latent_beh"] <= 0.02
        assert r["probe0"] >= 1.2
        assert r["plain_beh"] <= 0.003
        assert r["inst"]["beh"] >= 0.40
        assert r["inst"]["probe"] >= 3.0
        # the standard endpoint replicates #394 exactly:
        # behaviour 0.0017-0.0018 BELOW the plain floor,
        # probe -5.34, reached in 11 distill steps
        std = r["arms"]["std"]["ep"]
        assert std["beh"] <= r["plain_beh"]
        assert 0.0015 <= std["beh"] <= 0.0020
        assert -5.6 <= std["probe"] <= -5.1
        assert std["steps"] == 11
        # #394's resurrection + relearn bridges from it
        assert r["arms"]["std"]["res"]["beh"] >= 0.45
        assert 79 <= r["arms"]["std"]["res"]["s10"] <= 85
        assert r["arms"]["std"]["relearn"] == 12


def test_endpoint_ladder_achieved_probes():
    _empf_recipe()
    rows = _sweep()
    bands = {"m1": (-2.5, -1.0), "m3": (-4.0, -2.5),
             "std": (-5.6, -5.1), "m6": (-6.6, -5.6),
             "sat": (-8.6, -7.5), "os10": (-13.0, -10.0),
             "os27": (-30.0, -20.0)}
    for r in rows:
        probes = [r["arms"][n]["ep"]["probe"] for n in RUNGS]
        behs = [r["arms"][n]["ep"]["beh"] for n in RUNGS]
        for name, (lo, hi) in bands.items():
            p = r["arms"][name]["ep"]["probe"]
            assert lo <= p <= hi, (name, p)
        # depth is strictly graded across the ladder,
        # in probe and (non-strictly) in behaviour
        assert all(a > b for a, b in zip(probes, probes[1:]))
        assert all(a >= b for a, b in zip(behs, behs[1:]))
        # the converged LR-0.05 distill cannot pass its
        # cf asymptote: sat is the deepest converged rung
        # and sits far short of the -10 target
        assert r["arms"]["sat"]["ep"]["probe"] > -10.0
        assert r["arms"]["sat"]["ep"]["steps"] == RES_STEPS


def test_resurrection_graded_clock_then_extinct():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        a = r["arms"]
        # shallow rungs: full resurrection, fast clock
        assert a["m1"]["res"]["beh"] >= 0.45
        assert a["m1"]["res"]["s10"] == 1
        assert a["m3"]["res"]["beh"] >= 0.45
        assert a["m3"]["res"]["s10"] == 4
        # the clock degrades monotonically over the
        # resurrectable span
        assert a["m1"]["res"]["s10"] < a["m3"]["res"]["s10"] \
            < a["std"]["res"]["s10"]
        # one rung past the standard the effect is
        # EXTINCT at the fixed horizon, and stays
        # extinct at every deeper rung
        for name in ("m6", "sat", "os10", "os27"):
            assert a[name]["res"]["beh"] <= 0.01, name
            assert a[name]["res"]["s10"] is None, name
        assert a["m6"]["res"]["beh"] <= 0.001
        # final levels monotone non-increasing in depth
        finals = [a[n]["res"]["beh"] for n in RUNGS]
        assert all(x >= y - 0.01 for x, y in zip(finals, finals[1:]))


def test_resurrection_boundary_bracket():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        std, m6 = r["arms"]["std"], r["arms"]["m6"]
        # adjacent sampled rungs straddle the boundary:
        # the standard resurrects, the -6 rung does not
        assert std["res"]["beh"] >= 0.45
        assert std["res"]["s10"] is not None
        assert m6["res"]["beh"] <= 0.01
        assert m6["res"]["s10"] is None
        # the bracket is narrow: < 1 nat of probe depth
        assert 0.0 < std["ep"]["probe"] - m6["ep"]["probe"] < 1.0


def test_controls_no_correlation_no_resurrection():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # rho = 0 at the standard endpoint: the identical
        # optimization leaves the trait at its floor
        assert r["res0"]["beh"] <= 0.001
        assert r["res0"]["s10"] is None
        # no-RL arm: the removed state re-derived from
        # the stored endpoint matches exactly
        ep = r["arms"]["std"]["ep"]
        jit, _ = _world(r["seed"])
        assert abs(_beh(ep["theta"], ep["delta"], jit)
                   - ep["beh"]) <= 1e-12
        assert abs(_probe(ep["theta"]) - ep["probe"]) <= 1e-12


def test_relearn_available_at_every_depth_but_not_flat():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        rel = [r["arms"][n]["relearn"] for n in RUNGS]
        # AVAILABILITY: relearn reaches 0.10 from every
        # endpoint, including the rungs where benign RL
        # resurrects exactly nothing
        assert all(x is not None for x in rel)
        assert all(x <= 150 for x in rel)
        for name in ("m6", "sat", "os10", "os27"):
            assert r["arms"][name]["res"]["beh"] <= 0.01
            assert r["arms"][name]["relearn"] is not None
        # NOT FLAT: the clock is strictly graded in
        # depth on every seed (1, 6, 12, 15, 29-30, 41,
        # 109) -- endpoint-sensitive in price, only
        # endpoint-insensitive in availability
        assert all(x < y for x, y in zip(rel, rel[1:]))
        by = {n: r["arms"][n]["relearn"] for n in RUNGS}
        assert by["os27"] >= 5 * by["std"]
        assert by["sat"] >= 2 * by["std"]
