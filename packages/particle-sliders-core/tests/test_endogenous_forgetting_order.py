"""CPU gate for the replay-ORDER claim of Endogenous
Forgetting in RL Post-Training (arXiv:2611.35529,
Shen / Milani / Krishnamurthy / Ash) -- paper watch
cycle 45, chain probe off cycle 42 (replay order noted
as a collection-layer variable, never tested) x #343
(CARE-OPD collection layer: student-seeded collection,
confidence gating, evidence-allocated replay).

The paper isolates endogenous forgetting with a
controlled experiment: collect successful traces from
an RL run, then SFT on those traces IN TEMPORAL ORDER
forgets substantially more (and covers fewer solutions)
than SFT on the SAME traces SHUFFLED; replaying
successful trajectories mitigates. The mechanism is
non-stationarity the learner itself creates: later
successes come from a drifted policy, so temporal
order correlates position with drift.

CLAIM TESTED HERE, in a toy built to carry exactly
that correlation: with the SAME multiset of phase-2
examples, the SAME steps and budget, fine-tuning in
temporal order (trajectory order, drift increasing
with trajectory index) forgets measurably more of a
phase-1 capability than the shuffled order; a replay
arm (temporal order + interleaved phase-1 anchors)
mitigates; and removing the drift correlation while
keeping temporal block structure collapses the
temporal arm onto the shuffled arm -- the drift
correlation, not blockiness or order per se, is the
load-bearing variable.

APPARATUS: a single linear readout w in R^16 trained
by per-example normalized LMS. Phase 1 fits w to a
unit direction a by an exact ridge solve on 256
noiseless examples (held-out MSE <= 2.3e-9: the
forgetting floor is 0 by construction). Phase 2 is
200 successful traces in 20 trajectories of 10: the
target direction of trajectory k is a rotated by
phi(k) = 0.15 -> 1.35 rad toward a fixed orthogonal
direction, so early successes are near phase 1 and
late successes are far from it. Every arm trains on
the identical multiset, one pass, eta = 0.5 NLMS.
Readout: phase-1 held-out MSE increase after phase 2
(forgetting), plus phase-2 held-out MSE at the early
and late drift directions (the tradeoff readout).
Arms: temporal, shuffled (full permutation),
reverse-temporal (trajectory order reversed),
no-drift ablation (trajectory blocks intact, drift
assignment permuted), replay (temporal + one phase-1
anchor step per 3 phase-2 steps, +66 steps, priced),
and the no-phase-2 baseline.

MEASURED ANSWER (5 seeds, means): forgetting --
temporal 1.207, shuffled 0.609, reverse 0.113,
no-drift 0.593, replay 0.911, baseline 0.000.
Per seed, temporal - shuffled >= 0.500 and
temporal - replay >= 0.236. The tradeoff readout
mirrors the forgetting: temporal is the BEST arm on
late-drift phase-2 held-out (<= 0.081 per seed) and
the worst on early-drift; reverse is the mirror.
Temporal order does not fail to learn -- it learns
the drifted end at the price of the start.

Claims asserted, exactly as demonstrated (5 seeds):
(a) FLOOR: phase-1 held-out MSE <= 1e-6 before
    phase 2; the no-phase-2 arm forgets exactly 0.
(b) TEMPORAL FORGETS MORE: per seed, temporal
    forgetting >= 1.00 and temporal - shuffled
    >= 0.40 (min demonstrated 1.120 / 0.500).
(c) REVERSE CONTROL: per seed, reverse forgetting
    <= 0.25 and shuffled - reverse >= 0.30 (max /
    min demonstrated 0.174 / 0.356) -- ending on
    the near-phase-1 successes protects phase 1.
(d) DRIFT CORRELATION IS LOAD-BEARING: the
    no-drift ablation (blocks intact, drift order
    permuted) lands on the shuffled arm -- mean
    |no-drift - shuffled| <= 0.10 (demonstrated
    0.016) -- and per seed temporal - no-drift
    >= 0.20 (min demonstrated 0.262).
(e) REPLAY MITIGATES, AT A PRICE: per seed,
    temporal - replay >= 0.20 (min demonstrated
    0.236), while replay still forgets more than
    shuffled (replay - shuffled >= 0.05, min
    demonstrated 0.103): interleaved anchors buy
    back ~25% of the temporal forgetting for +33%
    steps; shuffling buys back ~50% for free.
(f) TRADEOFF, NOT FAILURE: per seed, temporal
    late-drift phase-2 MSE <= 0.10 and shuffled
    late - temporal late >= 0.15 (min demonstrated
    0.204); reverse early-drift MSE <= 0.10.

Modeling gifts, stated plainly: (i) A linear NLMS
toy, not an LLM or an RL run; policy drift is
PLANTED as a rotation of the phase-2 target
direction across trajectories -- the drift-order
correlation the paper identifies is built in by
construction, and ablation (d) removes exactly it.
(ii) Every phase-2 example is a noiseless success
under its own time policy; there are no failed
traces, no confidence gating, no pass@k coverage
readout -- forgetting is the only paper readout
ported. (iii) Phase-1 targets are noiseless and
the phase-1 fit is exact to ~2e-9, so all measured
forgetting is a pure phase-2 order effect.
(iv) NLMS (per-example step normalized by ||x||^2)
replaces SGD/Adam: round 1 showed raw SGD at
eta*||x||^2 ~ 1.3 is marginally stable and its
instability, not replay, drives the replay arm;
NLMS keeps every step a contraction at eta = 0.5.
(v) The replay arm spends EXTRA steps (66 anchors
on 200, +33%): that spend is the priced cost of
the mitigation, disclosed, not hidden in a shared
budget. The four order arms share the exact same
multiset, steps and budget. (vi) Only the target
direction drifts; inputs stay N(0, I) throughout.
In a real RL run the visited-state distribution
drifts too; target drift alone carries the effect
here. (vii) The shuffled arm breaks trajectory
blocks entirely while the ablation keeps them, so
(d) separates drift correlation from blockiness.

Iteration log (one refinement per round):
  1. Plain SGD (eta 0.08, unnormalized): direction
     correct (means temporal 1.44 vs shuffled 1.02)
     but ragged (min per-seed gap 0.11) and the
     replay arm BACKFIRED (1.62 vs temporal 1.44):
     eta*||x||^2 ~ 1.3 with spikes > 2 makes anchor
     kicks amplify through later drift steps.
  2. Normalized LMS (step / ||x||^2, eta swept
     0.3/0.5/0.7, 0.5 frozen): stability restored --
     temporal 1.21 vs shuffled 0.61 (min per-seed
     gap 0.50), reverse 0.11, no-drift 0.59 ~
     shuffled 0.61; replay at 1-in-5 cadence
     mitigates weakly (1.02).
  3. Replay cadence 5 -> 3 (66 anchor steps):
     mitigation consistent on every seed
     (temporal - replay 0.24-0.40, mean 1.21 ->
     0.91); cadence 2 measured stronger (0.79) at
     +50% steps -- cadence 3 frozen as the priced
     schedule asserted in (e).
  4. Full readout assembly: the phase-2 tradeoff
     mirrors the forgetting (temporal best on
     late-drift held-out <= 0.081, worst on early;
     reverse mirrored) -- claim (f) added; margins
     frozen at demonstrated per-seed extrema.
  5. Final assembly: claims (a)-(f) asserted at
     exactly the demonstrated margins; skip-gate
     verified against the broken particlegan stub.

What is NOT asserted: the papers benchmark numbers
or pass@1 / coverage effects; anything about failed
traces, confidence gating, or multi-epoch SFT;
replay schedules other than the priced cadence-3
anchor interleave; input-distribution drift
(gift vi); optimizers other than NLMS. Pure torch
toy on CPU, single-threaded, seeded. Skips cleanly
when the installed particlegan does not provide
the EMPF recipe (house guard, PR #273).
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


SEEDS = (0, 1, 2, 3, 4)
D = 16
T_TRAJ = 20
L_TRAJ = 10
N = T_TRAJ * L_TRAJ
PHI0, PHI1 = 0.15, 1.35
ETA = 0.5
REPLAY_CADENCE = 3
N_ANCHORS = 32


def _run_seed(seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=D)
    a = a / np.linalg.norm(a)
    v = rng.normal(size=D)
    v = v - v.dot(a) * a
    v = v / np.linalg.norm(v)
    at = torch.tensor(a, dtype=torch.float64)
    # phase 1: exact ridge fit of w to direction a
    g = torch.Generator().manual_seed(1000 + seed)
    x1 = torch.randn(256, D, generator=g, dtype=torch.float64)
    w0 = torch.linalg.solve(
        x1.T @ x1 + 0.01 * torch.eye(D, dtype=torch.float64), x1.T @ (x1 @ at))
    # phase-1 held-out set (the capability readout)
    xh = torch.randn(512, D, generator=torch.Generator().manual_seed(2000 + seed),
                     dtype=torch.float64)
    yh = xh @ at

    def mse(w, x, y):
        return float(((x @ w - y) ** 2).mean())

    base = mse(w0, xh, yh)
    # phase 2: successful traces, drift planted per trajectory
    items = []
    dirs = []
    g2 = torch.Generator().manual_seed(3000 + seed)
    for k in range(T_TRAJ):
        t = k / (T_TRAJ - 1)
        phi = PHI0 + (PHI1 - PHI0) * t
        b = np.cos(phi) * a + np.sin(phi) * v
        dirs.append(b)
        bt = torch.tensor(b, dtype=torch.float64)
        for _ in range(L_TRAJ):
            x = torch.randn(D, generator=g2, dtype=torch.float64)
            items.append((x, float(x @ bt)))
    # phase-2 held-out at the early / late drift directions
    xe = torch.randn(256, D, generator=torch.Generator().manual_seed(6000 + seed),
                     dtype=torch.float64)
    ye_early = xe @ torch.tensor(dirs[0], dtype=torch.float64)
    ye_late = xe @ torch.tensor(dirs[-1], dtype=torch.float64)
    # phase-1 anchor pool for the replay arm
    ga = torch.Generator().manual_seed(4000 + seed)
    xa_pool = torch.randn(N_ANCHORS, D, generator=ga, dtype=torch.float64)
    ya_pool = xa_pool @ at

    def step(w, x, y):
        return w - ETA * (float(w @ x) - y) * x / float(x @ x)

    def train(order, replay=False):
        w = w0.clone()
        ai = 0
        steps = 0
        for idx in order:
            x, y = items[idx]
            w = step(w, x, y)
            steps += 1
            if replay and steps % REPLAY_CADENCE == 0:
                w = step(w, xa_pool[ai % N_ANCHORS],
                         float(ya_pool[ai % N_ANCHORS]))
                ai += 1
        return dict(forget=mse(w, xh, yh) - base,
                    early=mse(w, xe, ye_early), late=mse(w, xe, ye_late))

    rngp = np.random.default_rng(5000 + seed)
    shuffled = list(rngp.permutation(N))
    reverse = [i for k in range(T_TRAJ - 1, -1, -1)
               for i in range(k * L_TRAJ, (k + 1) * L_TRAJ)]
    perm_traj = list(rngp.permutation(T_TRAJ))
    nodrift = [i for k in perm_traj
               for i in range(k * L_TRAJ, (k + 1) * L_TRAJ)]
    return dict(
        base=base,
        baseline=train([]),
        temporal=train(list(range(N))),
        shuffled=train(shuffled),
        reverse=train(reverse),
        nodrift=train(nodrift),
        replay=train(list(range(N)), replay=True))


@functools.lru_cache(maxsize=1)
def _sweep():
    return [_run_seed(s) for s in SEEDS]


def _mean(rows, arm, key="forget"):
    return float(np.mean([r[arm][key] for r in rows]))


# ------------------------------------------------------------------ tests
def test_floor_phase1_fit_exact_and_baseline_zero():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["base"] <= 1e-6
        # no phase 2: forgetting is 0 by construction
        assert r["baseline"]["forget"] == 0.0


def test_temporal_order_forgets_more_than_shuffled():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["temporal"]["forget"] >= 1.00
        assert (r["temporal"]["forget"]
                - r["shuffled"]["forget"]) >= 0.40


def test_reverse_temporal_protects_phase1():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["reverse"]["forget"] <= 0.25
        assert (r["shuffled"]["forget"]
                - r["reverse"]["forget"]) >= 0.30


def test_drift_correlation_is_load_bearing():
    _empf_recipe()
    rows = _sweep()
    # blocks intact but drift assignment permuted: the
    # arm collapses onto shuffled in the mean
    assert abs(_mean(rows, "nodrift") - _mean(rows, "shuffled")) <= 0.10
    for r in rows:
        assert (r["temporal"]["forget"]
                - r["nodrift"]["forget"]) >= 0.20


def test_replay_mitigates_at_a_price():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # interleaved phase-1 anchors buy back part of
        # the temporal forgetting on every seed
        assert (r["temporal"]["forget"]
                - r["replay"]["forget"]) >= 0.20
        # but replay does not reach the shuffled arm:
        # mitigation, not equivalence
        assert (r["replay"]["forget"]
                - r["shuffled"]["forget"]) >= 0.05


def test_temporal_learns_the_drifted_end():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # temporal is the best arm on the late-drift
        # distribution: the forgetting is a tradeoff
        assert r["temporal"]["late"] <= 0.10
        assert (r["shuffled"]["late"]
                - r["temporal"]["late"]) >= 0.15
        # reverse is the mirror: it keeps the early end
        assert r["reverse"]["early"] <= 0.10
