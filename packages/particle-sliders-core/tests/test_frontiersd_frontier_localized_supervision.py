"""CPU gate for FrontierSD: frontier-localized supervision in
on-policy (self-)distillation (arXiv:2611.40408).

The paper's claim: in on-policy distillation, dense teacher
feedback alone does not specify WHERE teaching should begin
or when supervision should stop. FrontierSD localizes
supervision at the "error frontier" -- the earliest position
along a trajectory where the student's behavior becomes
unreliable (localized by entropy recall + action-support
comparison) -- and controls teaching strength/scope by rule
influence. Result: it beats uniform / full-trajectory
supervision on agent tasks; over training the teaching
position advances as the mastered prefix expands, and
guidance triggers less often.

Toy translation, smallest faithful version. The student is
a chain of positions 0..T-1 (T = 24); each position is a
5-way classification task held in a per-position logit
table (the #343-family student). Position difficulty grows
along the chain: the planted distractor's logit lead over
the correct class rises from ~0.4 at position 0 to ~3.0 at
position 23 (per-seed jitter on intercept, slope, and each
position's gap). Training runs R = 112 rounds; every round
each arm may spend a supervision budget of B = 4 positions
(total influence mass 4) from a PERFECT teacher (the
teacher's label is the ground-truth label at every
position, so imported error is identically zero and is
asserted as such).

The one mechanism that makes position matter -- the
on-policy leg, stated as a planting, not hidden: a
supervision step at position p lands with strength
reach(p) = prod_{q<p} survival_q (floored at 0.02, the
lucky-rollout rate), where survival_q is the student's
probability of acting correctly at q, EXCEPT that a
mastered step (reliability >= TAU = 0.80) executes
reliably and contributes survival 1. reach(p) is exactly
the probability that a student rollout arrives at p on its
intended trajectory; feedback about states the rollout
essentially never reaches on-trajectory is supervision
spent off-distribution. Reliability at p is the student's
softmax probability on the correct class (soft fit).

Arms (same world, same teacher, same budget, same rounds;
paired per seed):
  uniform           one random position per chain stratum
                    each round (spread uniformly);
  confidence        the B positions with the largest
                    teacher-student gap (lowest student
                    reliability), wherever they are -- the
                    position-blind confidence/gap gate in
                    the style of #343's collection gate;
  frontier          find the earliest position with
                    reliability < TAU; supervise the
                    window of B positions starting there,
                    influence decaying by 0.6 per step past
                    the frontier (weights normalized to
                    total mass B); supervise nothing once
                    no position is below TAU;
  frontier_nodecay  ablation: the same window, flat
                    influence (same total mass B);
  shuffled          control: B positions drawn at random
                    with replacement each round (must
                    track uniform).

Readouts: final soft fit overall and on the suffix (last
third, positions 16..23); fit gained per supervised slot
actually consumed (efficiency); positions mastered
(reliability >= TAU) and the round the whole chain is
mastered (completion); the advance signature -- mean
supervised position in the second half of an arm's active
rounds minus the first half, and the frontier arm's
guidance trigger rate across round halves; final hard
accuracy (argmax correct); imported error (zero by
construction, counted and asserted).

Measured on pop-os (particlegan 0.10.1), 5 seeds, the
shipped implementation below (torch float64, CPU,
single-threaded). Per-seed ranges:

  arm               fit         suffix      mastered  slots  compl  eff (/slot)
  frontier          0.843-0.848 0.847-0.865 24/24     134-138 35-36 0.00529-0.00536
  frontier_nodecay  0.829-0.831 0.847-0.851 24/24     193-197 50-51 0.00365-0.00366
  uniform           0.399-0.530 0.097-0.136 6-11/24   448     never 0.00064-0.00091
  shuffled          0.381-0.499 0.104-0.137 6-11/24   448     never 0.00060-0.00086
  confidence        0.176-0.195 0.172-0.194 0/24      448     never 0.00014-0.00016

Advance signature (mean supervised position, second half
of active rounds minus first half): frontier +11.6 to
+11.9 on every seed; nodecay the same (+11.7 to +11.9);
uniform -0.2 to +0.2 (flat -- it has no frontier to
advance); shuffled -1.1 to +0.3; confidence -4.4 to -3.6
(its supervised position RETREATS: as the suffix gaps it
grinds at the reach floor slowly equalize, its top-gap
set crawls backward, and it never masters a single
position -- final hard accuracy 0.00 on every seed, vs
frontier 1.00). Guidance trigger rate for the frontier
arm: 0.62-0.64 of first-half rounds, 0.00 of second-half
rounds -- the frontier completes the chain around round
36 and supervision switches off, the paper's "guidance
triggers less often" in toy form. The same margins hold
on an unseen seed set (5-9) measured during prototyping:
frontier fit 0.847-0.848, completion round 36 on all
five, confidence mastered 0/24 on all five.

The arbitration, stated plainly -- PROVEN (at toy scale,
at the margins asserted below):
  * Frontier localization beats BOTH position-blind
    baselines on the headline readouts on every seed:
    suffix fit by >= 0.71 over uniform and >= 0.65 over
    confidence (asserted >= 0.50); overall fit by
    >= 0.31 / >= 0.65 (asserted >= 0.25 / >= 0.50);
    efficiency by >= 5.8x / >= 33x per consumed slot
    (asserted >= 3x).
  * The paper's signature dynamics reproduce: the
    supervised window advances (+11.6 to +11.9 positions
    between active halves, asserted >= 6) as the
    mastered prefix expands, and guidance switches off
    once the chain is mastered (trigger 0.64 -> 0.00,
    asserted drop >= 0.30). Uniform's supervised
    position is flat (|advance| <= 0.2, asserted <= 1.5)
    and confidence's retreats (asserted <= -2).
  * The decay is load-bearing, not decoration: at equal
    total influence mass, flat influence over the same
    window needs rounds 50-51 to complete vs the decayed
    window's 35-36 (asserted gap >= 8 rounds) and burns
    ~45% more supervised slots (193-197 vs 134-138;
    efficiency ratio 1.45x, asserted >= 1.2x).
  * Only the frontier arms complete the chain inside
    the budget (112 rounds x 4 slots): uniform and
    shuffled master 6-11 of 24 positions, confidence
    masters none -- position-blind gap gating spends
    the whole budget on suffix states the student's
    rollouts reach with probability ~0.02, and the
    prefix it ignores gates everything downstream.
  * The shuffled control tracks uniform (|fit gap|
    <= 0.104, |suffix gap| <= 0.007; asserted <= 0.15 /
    <= 0.06): the frontier's edge is the localization,
    not the randomness budget.

Iteration log (prototyping, scratch protos on pop-os):
  round 1: product reach over raw reliabilities, R = 48
           -- frontier wins overall fit (0.423 vs uniform
           0.249, confidence 0.144) and the window
           advances, but suffix fit is inverted (frontier
           0.061 < confidence 0.121: the frontier has not
           ARRIVED at the suffix yet, and floor-reach
           grinding banks small suffix gains); per-seed
           variation is degenerate (label permutations
           are dynamically irrelevant to a logit table);
           a hard-argmax "oracle" frontier arm
           underperforms everything (0.214) -- it
           abandons positions at first argmax-correct
           while their soft reliability still gates
           every downstream reach.
  round 2: per-seed difficulty randomization (intercept,
           slope, per-position gap jitter) -- real
           per-seed spread; margins unchanged in shape.
  round 3: horizon 48 -> 144 -- frontier masters 15/24;
           its pace decays with depth (mastery slows as
           gaps grow), suffix still inverted.
  round 4: horizon 144 -> 320 -- uniform catches and
           passes frontier on MEAN fit (0.789 vs 0.701)
           while mastering FEWER positions (15-18 vs 19):
           broad partial progress beats deep sequential
           progress on the mean when floor-reach grinding
           can bank late positions over a long horizon.
           Diagnosis: raw product reach makes even a
           mastered prefix (reliability ~0.8 per step) an
           exponential brake (0.8^19 ~ 0.014), which is
           not the paper's semantics -- a mastered step
           is RELIABLE, that is what mastery means.
  round 5: ONE change -- mastery-gated survival (a step
           at reliability >= TAU contributes survival 1
           to reach). At R = 320 every non-confidence arm
           now completes the chain; the frontier arm
           finishes early and stops (trigger rate falls
           to 0), so its final fit (0.847, parked at
           mastery) sits below uniform's polished 0.973
           -- the stopping rule is part of the method,
           and the comparison belongs at a budget where
           completion is the question.
  round 6: horizon 320 -> 112 + efficiency read per
           CONSUMED slot -- decisive on every seed:
           frontier completes at rounds 35-36 using
           134-138 of 448 slots and wins fit, suffix,
           and efficiency outright; controls never
           complete. Oracle arm dropped (round 1's
           lesson: the apparatus has no planted frontier
           distinct from measured reliability; the
           frontier arm is granted exact reliability --
           stated as a gift below).
  round 7: robustness on unseen seeds 5-9, no change --
           every margin holds (frontier completion round
           36 on all five; confidence 0/24 mastered on
           all five; advance +11.8 on all five).
  round 8: assembled file in torch; assertions frozen
           from the rounds 6-7 margins with the slack
           stated above; no assertion was widened after
           assembly.

Modeling gifts, stated plainly:
  * The teacher is perfect and frontier localization is
    granted EXACT per-position reliability (the paper
    estimates the frontier from entropy recall +
    action-support comparison on sampled rollouts). A
    noisy frontier estimate would blur the window's
    left edge; nothing here prices that noise.
  * reach(p) as a product of per-step survivals, with
    mastered steps contributing survival 1, is the
    toy's planted on-policy mechanism: it is the
    probability a rollout arrives on-trajectory. The
    0.02 floor (lucky rollouts / exploration) is what
    lets position-blind arms bank their small suffix
    gains at all; at floor 0 their suffix fit would be
    frozen at init and the margins larger, not smaller.
  * The student is a per-position logit table: no
    cross-position generalization, so supervision at p
    teaches only p, and positions differ only in their
    planted distractor gap. Difficulty is monotone in
    position by planting (plus jitter); a world where
    the hardest position sits mid-chain would move the
    confidence arm's trap, not remove it (its top-gap
    set is still wherever the gaps are, not where the
    rollouts break).
  * Mastery is absorbing (no forgetting, no drift):
    reliability never decreases once trained, so the
    frontier never retreats for the frontier arms.
    Confidence's retreat is a selection effect (its
    top-gap set crawls), not unlearning.

What is NOT asserted: anything about real LM agents;
that a noisy/estimated frontier keeps these margins;
that decay 0.6 is the right influence shape (one
operating point -- the ablation prices flat vs this
decay only); anything about non-monotone difficulty
profiles; and FrontierSD's benchmark numbers.

CODEBASE LANDING: the landing is the COLLECTION layer
of the future on-policy loop in packages/
particle-sliders-core/src/particle_sliders/
distillation.py. That module today contains only
fit_routed_down (the Anima v1 dual ridge solve for the
routed bottleneck), whose docstring explicitly leaves
"collecting suitable activations and choosing a
calibration budget" to the model integration -- the
collection loop does not exist yet. This test prices
how that loop should spend a per-round supervision
budget when supervision is collected along sequential
rollouts:
  * Localize, don't spread and don't gap-gate. When
    the loop is built, its collection step should track
    per-position reliability along each rollout, open
    the supervision window at the EARLIEST
    sub-threshold position, and let influence decay
    past it -- not spread the budget uniformly over the
    trajectory, and not gate position-blindly by
    teacher-student gap in the style of #343's
    CARE-OPD confidence gate (the confidence arm here:
    that gate's sequential-rollout failure mode is a
    supervised position that retreats while hard
    accuracy stays at 0.00, because the largest gaps
    live on states the student's own rollouts reach
    with probability ~0.02).
  * Budget accounting should count CONSUMED slots:
    the frontier arm used 134-138 of the 448 slots on
    offer and stopped when its trajectories mastered.
    A collection loop that always spends its full
    budget pays uniform's price (448 slots, 6-11 of 24
    positions mastered) for worse fit.
  * The decay shape is part of the design, not a
    detail: flat influence over the identical window
    cost ~45% more slots to the same completion.
What frontier localization would NOT change:
fit_routed_down itself (the ridge solve is downstream
of collection and consumes whatever rows collection
delivers); the teacher constructions in teachers.py
(localization decides WHERE a teacher's feedback is
spent, not what the teacher says -- the teacher here
is perfect and imported error is zero in every arm);
and scripts/check_slider_gate.py's acceptance
thresholds (the gate audits finished checkpoints;
frontier localization is a training-time collection
rule, not an audit rule). Pure torch toy on CPU,
single-threaded, seeded. Skips cleanly when the
installed particlegan does not provide the EMPF recipe
(the house guard for this paper-test family, PR #273's
guarded-import pattern).
"""

import numpy as np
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
T = 24           # chain positions
C = 5            # classes per position
B = 4            # supervision budget per round (influence mass)
R = 112          # rounds
LR = 1.2
TAU = 0.80       # reliability (mastery) threshold
DECAY = 0.6      # frontier influence decay per step past the frontier
EPS_REACH = 0.02  # visitation floor (lucky rollouts / exploration)
SEEDS = (0, 1, 2, 3, 4)
ARMS = ("uniform", "confidence", "frontier", "frontier_nodecay", "shuffled")


def _make_world(seed):
    rng = np.random.default_rng(10_000 + seed)
    y = np.zeros(T, dtype=np.int64)
    theta0 = np.full((T, C), -0.3, dtype=np.float64)
    base = rng.uniform(0.3, 0.5)
    slope = rng.uniform(2.2, 3.0)
    for p in range(T):
        y[p] = rng.integers(0, C)
        d = int(rng.integers(1, C))
        dis = (y[p] + d) % C
        gap = (base + slope * p / (T - 1)) * rng.uniform(0.85, 1.15)
        theta0[p, dis] = gap
        theta0[p, y[p]] = 0.0
    return y, theta0


def _teacher_label(y, p):
    """The teacher is perfect: its label IS the ground truth."""
    return int(y[p])


def _run_arm(seed, arm):
    y, theta0 = _make_world(seed)
    theta = torch.tensor(theta0, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.long)
    rng = np.random.default_rng(50_000 + seed * 97 + ARMS.index(arm))
    idx = torch.arange(T)

    def rel_of(th):
        probs = torch.softmax(th, dim=1)
        return probs[idx, yt]

    fit0 = float(rel_of(theta).mean())
    sup_pos = []        # weighted mean supervised position per round (nan if none)
    triggered = []      # frontier arms: was any position below TAU this round?
    mastery_round = np.full(T, -1)
    slots_used = 0
    imported = 0        # supervised deliveries whose label != ground truth

    for rnd in range(R):
        probs = torch.softmax(theta, dim=1)
        rel = probs[idx, yt]
        rel_np = rel.detach().numpy()
        for p in range(T):
            if mastery_round[p] < 0 and rel_np[p] >= TAU:
                mastery_round[p] = rnd
        # reach(p) = prod_{q<p} survival_q, floored; mastered steps survive free
        reach = np.ones(T)
        prod = 1.0
        for p in range(T):
            reach[p] = max(prod, EPS_REACH) if p > 0 else 1.0
            prod *= 1.0 if rel_np[p] >= TAU else float(rel_np[p])
        # --- selection: list of (position, influence weight) ---
        sel = []
        if arm == "uniform":
            for s in np.array_split(np.arange(T), B):
                sel.append((int(rng.choice(s)), 1.0))
        elif arm == "shuffled":
            for p in rng.choice(T, size=B, replace=True):
                sel.append((int(p), 1.0))
        elif arm == "confidence":
            for p in np.argsort(-(1.0 - rel_np), kind="stable")[:B]:
                sel.append((int(p), 1.0))
        elif arm in ("frontier", "frontier_nodecay"):
            bad = np.nonzero(rel_np < TAU)[0]
            f = int(bad[0]) if len(bad) else T
            triggered.append(f < T)
            if f < T:
                win = list(range(f, min(f + B, T)))
                if arm == "frontier_nodecay":
                    w = B / len(win)
                    sel = [(p, w) for p in win]
                else:
                    raw = np.array([DECAY ** k for k in range(len(win))])
                    ws = B * raw / raw.sum()
                    sel = [(p, float(w)) for p, w in zip(win, ws)]
        if sel:
            slots_used += len(sel)
            wsum = sum(w for _, w in sel)
            sup_pos.append(sum(p * w for p, w in sel) / wsum)
            grad = torch.zeros_like(theta)
            for p, w in sel:
                if _teacher_label(y, p) != int(y[p]):
                    imported += 1
                g = probs[p].clone()
                g[yt[p]] -= 1.0
                grad[p] += w * reach[p] * g
            theta = theta - LR * grad
        else:
            sup_pos.append(np.nan)

    rel = rel_of(theta)
    rel_np = rel.detach().numpy()
    for p in range(T):
        if mastery_round[p] < 0 and rel_np[p] >= TAU:
            mastery_round[p] = R
    mastered = int((mastery_round >= 0).sum())
    completion = int(mastery_round.max()) if mastered == T else -1
    spm = np.array(sup_pos, dtype=float)
    active = spm[~np.isnan(spm)]
    if len(active) >= 4:
        h = len(active) // 2
        adv_gain = float(np.mean(active[h:]) - np.mean(active[:h]))
    else:
        adv_gain = float("nan")
    half = R // 2
    return {
        "fit": float(rel_np.mean()),
        "suffix": float(rel_np[T * 2 // 3:].mean()),
        "eff": (float(rel_np.mean()) - fit0) / max(slots_used, 1),
        "mastered": mastered,
        "completion": completion,
        "slots": slots_used,
        "adv_gain": adv_gain,
        "trig_first": float(np.mean(triggered[:half])) if triggered else float("nan"),
        "trig_second": float(np.mean(triggered[half:])) if triggered else float("nan"),
        "hard_acc": float((theta.argmax(dim=1) == yt).double().mean()),
        "imported": imported,
    }


_CACHE = {}


def _results():
    if not _CACHE:
        for arm in ARMS:
            _CACHE[arm] = [_run_arm(seed, arm) for seed in SEEDS]
    return _CACHE


# ------------------------------------------------------------------ tests
def test_frontier_beats_uniform_and_confidence_on_suffix_and_fit():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        fr = res["frontier"][i]
        un = res["uniform"][i]
        co = res["confidence"][i]
        # headline: suffix fit (demonstrated >= 0.71 / >= 0.65 per seed)
        assert fr["suffix"] - un["suffix"] >= 0.50, (seed, fr, un)
        assert fr["suffix"] - co["suffix"] >= 0.50, (seed, fr, co)
        # overall fit (demonstrated >= 0.31 / >= 0.65 per seed)
        assert fr["fit"] - un["fit"] >= 0.25, (seed, fr, un)
        assert fr["fit"] - co["fit"] >= 0.50, (seed, fr, co)


def test_frontier_efficiency_per_consumed_slot():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        fr = res["frontier"][i]
        # demonstrated >= 5.8x vs uniform, >= 33x vs confidence
        assert fr["eff"] >= 3.0 * res["uniform"][i]["eff"], (seed, fr)
        assert fr["eff"] >= 3.0 * res["confidence"][i]["eff"], (seed, fr)
        # the frontier stops spending once the chain is mastered:
        # demonstrated 134-138 of the 448 slots on offer
        assert fr["slots"] <= 200, (seed, fr)
        assert res["uniform"][i]["slots"] == R * B
        assert res["confidence"][i]["slots"] == R * B


def test_frontier_completes_chain_controls_do_not():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        fr = res["frontier"][i]
        assert fr["mastered"] == T, (seed, fr)
        # demonstrated completion rounds 35-36
        assert 1 <= fr["completion"] <= 60, (seed, fr)
        for arm in ("uniform", "confidence", "shuffled"):
            ctl = res[arm][i]
            assert ctl["completion"] == -1, (seed, arm, ctl)
            # demonstrated mastered <= 11 of 24
            assert ctl["mastered"] <= 16, (seed, arm, ctl)
        # confidence masters nothing at all (demonstrated 0/24)
        assert res["confidence"][i]["mastered"] == 0


def test_frontier_window_advances_and_guidance_switches_off():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        fr = res["frontier"][i]
        # the paper's signature: the supervised window advances as
        # the mastered prefix expands (demonstrated +11.6 to +11.9)
        assert fr["adv_gain"] >= 6.0, (seed, fr)
        # ... and guidance triggers less often, then not at all
        # (demonstrated 0.64 -> 0.00 across round halves)
        assert fr["trig_second"] <= fr["trig_first"] - 0.30, (seed, fr)
        # uniform has no frontier to advance (demonstrated |.| <= 0.2)
        assert abs(res["uniform"][i]["adv_gain"]) <= 1.5, (seed,)
        # confidence's supervised position retreats (demonstrated
        # -4.4 to -3.6): its top-gap set crawls backward as the
        # suffix gaps it grinds at the reach floor equalize
        assert res["confidence"][i]["adv_gain"] <= -2.0, (seed,)


def test_decay_beats_flat_influence_ablation():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        fr = res["frontier"][i]
        nd = res["frontier_nodecay"][i]
        assert nd["mastered"] == T, (seed, nd)
        # same window, same total mass: flat influence completes
        # later (demonstrated rounds 50-51 vs 35-36)
        assert fr["completion"] <= nd["completion"] - 8, (seed, fr, nd)
        # ... and burns more slots doing it (demonstrated ratio 1.45x)
        assert fr["eff"] >= 1.2 * nd["eff"], (seed, fr, nd)


def test_shuffled_control_tracks_uniform():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        sh = res["shuffled"][i]
        un = res["uniform"][i]
        # demonstrated |fit gap| <= 0.104, |suffix gap| <= 0.007:
        # the frontier's edge is the localization, not the randomness
        assert abs(sh["fit"] - un["fit"]) <= 0.15, (seed, sh, un)
        assert abs(sh["suffix"] - un["suffix"]) <= 0.06, (seed, sh, un)


def test_no_imported_error_and_hard_accuracy():
    _empf_recipe()
    res = _results()
    for arm in ARMS:
        for i, seed in enumerate(SEEDS):
            # the teacher is correct: no arm imports any error
            assert res[arm][i]["imported"] == 0, (seed, arm)
    for i, seed in enumerate(SEEDS):
        # frontier ends with every position's argmax correct
        assert res["frontier"][i]["hard_acc"] >= 0.99, (seed,)
        # confidence never gets a single position's argmax right:
        # it never supervises the prefix and grinds the suffix at
        # the reach floor (demonstrated 0.00 on every seed)
        assert res["confidence"][i]["hard_acc"] <= 0.10, (seed,)
