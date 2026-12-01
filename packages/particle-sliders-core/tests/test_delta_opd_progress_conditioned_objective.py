"""CPU gate for Delta-OPD: progress-aware on-policy distillation
(arXiv:2611.40952).

The paper's claim: standard on-policy distillation (OPD)
applies a uniform objective across student-visited states.
Delta-OPD instead conditions the objective on the student's
realized progress, quantified as the step-wise change in
"answer readiness" -- the student's support for the
reference answer at its current state. Reverse KL is
retained for progressing interactions; forward KL is applied
to low-progress interactions, to strengthen supervision on
teacher-supported alternatives; and for verified-success
trajectories, low-progress continuation losses are masked
when readiness exceeds the trajectory's successful-answer
reference. The paper's own ablation: selecting WHERE to
apply forward KL matters beyond its overall frequency.

Toy translation, smallest faithful version. The student is
a set of S = 24 states, grouped into 6 trajectories of 4
consecutive states; each state is a 6-way classification
task held in a per-state logit table (the #343-family
student). Each state has a teacher distribution (support
0.57-0.63 on the reference answer, 0.27-0.33 on one
teacher-supported alternative, the rest spread thin) and a
planted regime:

  progressing states (12 per seed): the student's support
    for the reference starts at 0.17-0.23, behind a
    distractor at 0.50-0.60 -- wrong, but not confidently
    wrong, so the reverse-KL gradient is healthy (#249's
    divergence arm: at a moderately wrong student both KL
    gradients are ~0.45);
  stuck states (12 per seed): the student is confidently
    wrong -- distractor support 0.9985-0.9995, reference
    support 0.0002-0.0005. This is exactly #249's
    vanishing-gradient regime for reverse KL (gradient norm
    ~0.007 where forward KL's is ~1.07): a uniform
    reverse-KL objective is nearly stationary on the states
    that most need teaching.

Training runs R = 10 sweeps; each sweep visits every state
once, in index order, and applies ONE gradient step
(LR = 1.0, exact torch autograd on the named KL) to that
state's logits -- a fixed per-visit supervision budget, so
the comparison is about objective PLACEMENT under a budget,
not about asymptotes (at a long horizon every arm converges
to the teacher; iteration log, rounds 1-2). The progress
signal is the paper's, verbatim in toy form: a state's
realized progress at a visit is the change in its reference
support since its previous visit. A trajectory is
verified-success once its terminal state's argmax is the
reference answer (checked at sweep end, sticky thereafter);
the successful-answer reference readiness is SUCC = 0.55.

Arms (same world, same teacher, same budget, paired per
seed):
  rkl           uniform reverse KL on every visit -- the
                standard OPD default (#249's token-level
                family is forward-KL; the uniform-objective
                baseline the paper argues against is priced
                in both directions by rkl and fkl);
  fkl           uniform forward KL on every visit;
  delta         the paper's rule: progress >= THR = 0.01
                -> reverse KL; low progress in a
                verified-success trajectory with readiness
                >= SUCC -> MASK (no loss, no slot spent);
                otherwise -> forward KL;
  delta_nomask  ablation: delta without the readiness
                mask (low progress -> forward KL, always);
  shuffled      the paper's decisive ablation, priced
                exactly: forward KL applied to a random
                subset of states at the SAME per-sweep count
                the delta arm applied it (paired per seed
                and per sweep), reverse KL elsewhere, no
                mask -- frequency matched, placement random;
  oracle        reference placement with planted-regime
                knowledge: forward KL on stuck states,
                reverse KL on progressing states, no mask
                and no progress signal.

Readouts: final readiness (mean reference support); final
readiness on the progressing and stuck subsets; resolved
fraction (readiness >= SUCC) and its complement, the
budget-exhaustion analogue -- states never resolved when
the 240-visit budget runs out; readiness AUC (mean
readiness after each sweep, i.e. speed under the budget);
hard accuracy (argmax = reference); teacher fit (mean
forward KL from teacher to student at the end); supervised
slots actually consumed and masked visits; forward-KL
applications (shuffled matches delta's exactly, by
construction).

Measured on pop-os (particlegan 0.10.1), 5 seeds, the
shipped implementation below (torch float64, CPU,
single-threaded). Means (per-seed ranges where tight):

  arm           read              prog   stuck  res   unres acc   auc    slots fitKL
  delta         0.656 (0.653-0.659) 0.627 0.685  1.00  0     1.00  0.449  185   0.105
  delta_nomask  0.625 (0.620-0.631) 0.583 0.667  1.00  0     1.00  0.441  240   0.070
  oracle        0.600 (0.597-0.603) 0.609 0.592  0.99  0.2   1.00  0.456  240   0.074
  fkl           0.580 (0.577-0.582) 0.569 0.592  0.93  1.8   1.00  0.417  240   0.080
  shuffled      0.452 (0.394-0.534) 0.605 0.298  0.66  8.2   0.67  0.337  240   0.884
  rkl           0.305 (0.301-0.309) 0.609 0.0004 0.50  12    0.50  0.295  240   3.290

Per-seed margins for delta (every seed, seeds 0-4):
readiness +0.073 to +0.077 over fkl, +0.344 to +0.356 over
rkl, +0.119 to +0.262 over shuffled, +0.028 to +0.034 over
delta_nomask, +0.051 to +0.060 over oracle. AUC: +0.028 to
+0.035 over fkl, +0.078 to +0.134 over shuffled; oracle
stays ahead of delta on AUC by +0.002 to +0.010 (its
planted placement spends forward KL on stuck states from
visit one, while delta must first measure a low-progress
visit) -- and still loses final readiness by ~0.055,
because type-based placement never switches: delta's
alternation lets forward KL crack a stuck state's peak and
reverse KL then sharpen past the teacher's reference share
(stuck readiness 0.685 vs the teacher's ~0.60 and fkl's
0.592), and the mask freezes that overshoot on verified
trajectories instead of letting forward KL drag it back
toward the teacher's alternative mass. The same margins
hold on an unseen seed set (5-9) measured during
prototyping: delta-fkl readiness +0.063 to +0.088,
delta-shuffled +0.133 to +0.220, delta-nomask +0.026 to
+0.039 (one unseen seed leaves 1 state unresolved under
delta, matching fkl's worst unseen seed).

The honest negative legs, stated plainly: delta does NOT
win teacher fit. Uniform fkl (0.080) and delta_nomask
(0.070) both fit the teacher better than delta (0.105) --
the mask deliberately freezes states away from the teacher
distribution, and the readiness overshoot is by
construction a deviation from the teacher. Readiness and
teacher fit are different objectives; this toy prices the
paper's (readiness / resolution under a budget), and on
that readout the uniform objectives lose.

The arbitration -- PROVEN (at toy scale, at the margins
asserted below):
  * Progress-conditioned switching beats BOTH uniform
    objectives on final readiness on every seed
    (>= +0.073 over fkl, >= +0.344 over rkl; asserted
    >= +0.035 / >= +0.17) and on readiness AUC over fkl
    (>= +0.028; asserted >= +0.014).
  * Placement, not frequency, is the active ingredient --
    the paper's ablation reproduced: at exactly delta's
    per-sweep forward-KL counts, random placement loses
    >= +0.119 of final readiness and >= +0.078 of AUC on
    every seed (asserted >= +0.06 / >= +0.04), and leaves
    5-10 states unresolved where delta leaves none.
  * Uniform reverse KL is a budget-exhaustion failure in
    the vanishing regime: all 12 stuck states unresolved
    on every seed (stuck readiness 0.0004), hard accuracy
    0.50 -- the objective is stationary exactly where the
    student is most wrong.
  * The readiness mask is load-bearing twice over: it
    preserves the progressing states' overshoot
    (progressing readiness 0.627 vs nomask's 0.583;
    overall >= +0.028, asserted >= +0.014) AND it stops
    spending supervision there (53-56 of 240 visits
    masked, 184-187 slots consumed vs 240; asserted
    slots <= 200).
  * Planted-type oracle placement is NOT the ceiling for
    final readiness (delta beats it by >= +0.051,
    asserted >= +0.025): knowing WHERE the regimes are is
    worth less than switching on measured progress,
    because the right objective for a state changes as
    the state moves. Oracle keeps only the AUC edge
    (asserted within 0.02 of delta's AUC).

Iteration log (prototyping, scratch protos on pop-os):
  round 1: exact KL both arms, stuck peak 0.96, R = 40 --
           every arm converges to the teacher (readiness
           ~0.598 each); reverse KL rescues 0.96-peaked
           states, so there is no separation: 0.96 is not
           the vanishing regime.
  round 2: stuck peak -> 0.999, reference 0.0003 -- rkl
           stuck readiness frozen at 0.0006 (the #249
           vanishing regime), fkl rescues everything, and
           delta merely ties fkl at long horizon: the
           separation lives in speed under a fixed budget,
           not in the asymptote.
  round 3: progress-threshold sweep (0.005 / 0.01 / 0.02 /
           0.05) + wider progressing init (0.20 ref / 0.55
           distractor), R = 12 -- THR = 0.01 balances the
           two margins (delta readiness 0.597 vs fkl 0.580,
           shuffled 0.547, rkl 0.299); higher thresholds
           inflate AUC by delaying the switch off forward
           KL but thin the final-readiness margin over
           shuffled.
  round 4: horizon sweep R in {8, 10, 12} + mask and
           oracle arms added -- R = 10 is decisive on every
           seed (delta-fkl +0.058 to +0.060 pre-jitter);
           the mask is worth +0.020 readiness and 45 saved
           slots; oracle wins AUC narrowly and loses final
           readiness, both kept as honest legs.
  round 5: per-seed jitter (teacher shares, init
           strengths, peak depth) -- first run NaN: the
           jitter made the stuck states' residual mass
           negative and log() NaN'd the stuck readouts;
           residual floored at 0.0003 and renormalized.
           Margins widen (delta-fkl +0.073 to +0.077):
           fkl's crossover timing on a cracked peak is
           jitter-sensitive, delta's post-crack reverse-KL
           sharpening is not.
  round 6: robustness on unseen seeds 5-9, no change --
           every headline margin holds (see above).
  round 7: assembled file in torch; assertions frozen at
           roughly half the thinnest demonstrated margins;
           no assertion was widened after assembly.

Modeling gifts, stated plainly:
  * Both KL objectives are exact (torch autograd on the
    per-state categorical), and the ONLY planted structure
    is the world: the two regimes, the teacher's
    alternative mass, and the fixed per-visit budget. The
    stuck regime is planted at the extreme of #249's
    measured vanishing-gradient regime (distractor support
    ~0.999); at a milder peak (0.96, round 1) reverse KL
    recovers and the paper's premise fails in the toy too
    -- the claim priced here is conditional on low-progress
    states sitting where reverse KL is weak, which is the
    paper's motivating regime, not a universal.
  * Progress is measured noise-free between a state's own
    visits (states are independent, so a state's readiness
    changes only when it is visited). A real rollout loop
    estimates readiness from sampled trajectories; noise in
    that estimate would blur the THR = 0.01 switch and the
    mask's SUCC edge. Nothing here prices estimation noise.
  * The mask's successful-answer reference is a single
    constant (SUCC = 0.55) standing in for the paper's
    per-trajectory reference; verification is a terminal-
    state argmax check, sticky once earned. A trajectory
    that verifies and later regresses keeps its mask in
    the toy; the paper's bookkeeping is richer.
  * States do not interact: no cross-state generalization,
    so forward KL spent on a progressing state cannot help
    its neighbours, and a stuck state can only be rescued
    by visits to itself. Shared-representation spillover
    would soften every margin here, in either direction.
  * The shuffled control matches delta's forward-KL count
    per sweep exactly (paired), which is stronger than the
    paper's frequency ablation (an overall rate): placement
    loses even with the per-sweep budget envelope held
    fixed.

What is NOT asserted: anything about real multimodal
agents or LM students; that THR = 0.01 or SUCC = 0.55 are
the right operating points (one point each, priced by the
round-3 sweep only for THR); that progress conditioning
helps when low-progress states are NOT in the
vanishing-gradient regime (round 1 is the counterexample,
kept in the log); that delta wins teacher fit (it loses
it, asserted as a negative leg); and the paper's benchmark
numbers.

CODEBASE LANDING: the landing is the CONSUMPTION layer of
the future on-policy rollout loop in packages/
particle-sliders-core/src/particle_sliders/
distillation.py. That module today contains only
fit_routed_down (the Anima v1 dual ridge solve for the
routed bottleneck), whose docstring explicitly leaves
collecting suitable activations and choosing a calibration
budget to the model integration -- the rollout loop that
would GENERATE the rows fit_routed_down consumes does not
exist yet. This test prices how that loop should choose a
distillation objective per visited state when it is built:
  * Objective choice is per-state, priced by a progress
    signal, not a global default. The loop should track
    each visited state's readiness (student support for
    the reference answer) across visits and switch on its
    step-wise change: retain the #249 token-level
    forward-KL default where progress is being made is
    NOT the rule this result sets -- the rule is the
    converse pairing the paper demonstrates: reverse KL
    where the student is progressing, forward KL where it
    is not. A single global objective, in either direction,
    leaves readiness on the table at equal budget
    (+0.073 / +0.344 demonstrated), and uniform reverse KL
    in particular spends the whole budget stationary on
    confidently-wrong states (12 of 24 never resolved).
  * Placement of the expensive objective is a measured
    decision, not a rate: forward-KL applications should
    be allocated by the progress signal, because the same
    per-sweep count placed at random loses most of the
    gain (+0.119 to +0.262 demonstrated). This extends
    #327's rollout consumption rules (which price WHICH
    rollouts to consume) to WHICH OBJECTIVE each consumed
    state is trained with, and it bounds #290's KL-free
    OPD question: before dropping the KL terms, price
    switching between them per state.
  * Mask ready states on verified trajectories. When a
    trajectory has verified and a state's readiness
    exceeds the successful-answer reference, the loop
    should skip its loss: demonstrated worth is +0.028
    readiness (the mask protects reverse-KL overshoot
    from forward-KL drag-back toward teacher alternatives)
    and ~23% of the supervision budget returned (53-56 of
    240 visits). #322's contrastive OPD arm is where this
    interacts first: a masked state should also leave the
    contrastive denominator, or the budget saving is spent
    back as negative pressure.
  * Teacher fit is the wrong headline for objective
    choice: uniform forward KL fits the teacher best and
    resolves slower; the consumption layer's acceptance
    read should be readiness / unresolved-count under the
    budget, with teacher fit reported as a cost line
    (delta pays 0.105 vs 0.080 nats for its readiness).
What progress conditioning would NOT change:
fit_routed_down itself (the ridge solve consumes whatever
rows the loop delivers, under whichever objectives produced
them); the teacher constructions in teachers.py (the
teacher here is exact and identical in every arm --
conditioning decides HOW a state's teacher signal is
consumed, not what it says); and
scripts/check_slider_gate.py's acceptance thresholds (the
gate audits finished checkpoints; progress conditioning is
a training-time consumption rule, not an audit rule).
Pure torch toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not provide
the EMPF recipe (the house guard for this paper-test
family, PR #273's guarded-import pattern).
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
S = 24           # states
C = 6            # classes per state
L = 4            # states per trajectory (6 trajectories)
R = 10           # sweeps (visits per state); total budget 240 visits
LR = 1.0
THR = 0.01       # progress threshold on step-wise readiness change
SUCC = 0.55      # successful-answer reference readiness (mask + resolved)
SEEDS = (0, 1, 2, 3, 4)
ARMS = ("rkl", "fkl", "delta", "delta_nomask", "oracle", "shuffled")


def _make_world(seed):
    rng = np.random.default_rng(10_000 + seed)
    y = np.zeros(S, dtype=np.int64)
    q0 = np.zeros((S, C))
    p = np.zeros((S, C))
    typ = np.array([0] * 12 + [1] * 12)  # 0 progressing, 1 stuck
    rng.shuffle(typ)
    for s in range(S):
        y[s] = rng.integers(0, C)
        others = [c for c in range(C) if c != y[s]]
        rng.shuffle(others)
        alt, dis = others[0], others[1]
        pr = float(rng.uniform(0.57, 0.63))
        pa = float(rng.uniform(0.27, 0.33))
        p[s, :] = (1 - pr - pa) / (C - 2)
        p[s, y[s]] = pr
        p[s, alt] = pa
        if typ[s] == 0:  # progressing: wrong, not confidently wrong
            qr = float(rng.uniform(0.17, 0.23))
            qd = float(rng.uniform(0.50, 0.60))
            qa = float(rng.uniform(0.06, 0.10))
            q = np.full(C, (1 - qr - qd - qa) / 3)
            q[y[s]] = qr
            q[dis] = qd
            q[alt] = qa
        else:  # stuck: confidently wrong (RKL vanishing regime)
            qd = float(rng.uniform(0.9985, 0.9995))
            qr = float(rng.uniform(0.0002, 0.0005))
            q = np.full(C, max(1 - qd - qr - 0.0005, 0.0003) / 3)
            q[y[s]] = qr
            q[dis] = qd
            q[alt] = 0.0005
        q0[s] = q / q.sum()
    return y, p, q0, typ


def _run_arm(seed, arm, fkl_counts=None):
    y, p, q0, typ = _make_world(seed)
    th = torch.tensor(np.log(q0), dtype=torch.float64, requires_grad=True)
    pt = torch.tensor(p, dtype=torch.float64)
    prev = np.full(S, np.nan)
    rng = np.random.default_rng(9_000 + seed)
    verified = np.zeros(S // L, dtype=bool)
    auc = 0.0
    slots = 0
    nmask = 0
    fkl_apps = 0
    fkl_per_round = []
    for rnd in range(R):
        nfkl = 0
        if arm == "shuffled":
            fkl_set = set(
                rng.choice(S, size=fkl_counts[rnd], replace=False).tolist()
            )
        for s in range(S):
            with torch.no_grad():
                qref = float(torch.softmax(th[s], dim=0)[y[s]])
            d = 0.0 if np.isnan(prev[s]) else qref - prev[s]
            prev[s] = qref
            if arm == "rkl":
                kind = "rkl"
            elif arm == "fkl":
                kind = "fkl"
            elif arm == "delta":
                if d >= THR:
                    kind = "rkl"
                elif verified[s // L] and qref >= SUCC:
                    kind = "mask"
                else:
                    kind = "fkl"
            elif arm == "delta_nomask":
                kind = "rkl" if d >= THR else "fkl"
            elif arm == "oracle":
                kind = "fkl" if typ[s] == 1 else "rkl"
            elif arm == "shuffled":
                kind = "fkl" if s in fkl_set else "rkl"
            if kind == "mask":
                nmask += 1
                continue
            slots += 1
            nfkl += kind == "fkl"
            qq = torch.softmax(th[s], dim=0)
            if kind == "rkl":
                loss = (qq * (qq.log() - pt[s].log())).sum()
            else:
                loss = (pt[s] * (pt[s].log() - qq.log())).sum()
            g = torch.autograd.grad(loss, th)[0]
            with torch.no_grad():
                th[s] -= LR * g[s]
        fkl_per_round.append(nfkl)
        fkl_apps += nfkl
        with torch.no_grad():
            q = torch.softmax(th, dim=1).numpy()
        auc += float(q[np.arange(S), y].mean())
        for t in range(S // L):
            term = t * L + L - 1
            if q[term].argmax() == y[term]:
                verified[t] = True
    q = torch.softmax(th.detach(), dim=1).numpy()
    qr = q[np.arange(S), y]
    return {
        "read": float(qr.mean()),
        "prog": float(qr[typ == 0].mean()),
        "stuck": float(qr[typ == 1].mean()),
        "res": float((qr >= SUCC).mean()),
        "unres": int((qr < SUCC).sum()),
        "acc": float((q.argmax(1) == y).mean()),
        "auc": auc / R,
        "slots": slots,
        "nmask": nmask,
        "fkl_apps": fkl_apps,
        "fitkl": float((p * (np.log(p) - np.log(q))).sum(1).mean()),
    }, fkl_per_round


_CACHE = {}


def _results():
    if not _CACHE:
        for arm in ARMS:
            if arm == "shuffled":
                _CACHE[arm] = [
                    _run_arm(seed, arm, fkl_counts=_CACHE["_delta_counts"][i])[0]
                    for i, seed in enumerate(SEEDS)
                ]
            else:
                rows, counts = [], []
                for seed in SEEDS:
                    row, per_round = _run_arm(seed, arm)
                    rows.append(row)
                    counts.append(per_round)
                _CACHE[arm] = rows
                if arm == "delta":
                    _CACHE["_delta_counts"] = counts
    return _CACHE


# ------------------------------------------------------------------ tests
def test_delta_beats_uniform_objectives_on_readiness():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        de = res["delta"][i]
        # headline: final readiness (demonstrated >= +0.073 over
        # fkl, >= +0.344 over rkl, on every seed)
        assert de["read"] - res["fkl"][i]["read"] >= 0.035, (seed, de)
        assert de["read"] - res["rkl"][i]["read"] >= 0.17, (seed, de)
        # speed under the budget: readiness AUC over fkl
        # (demonstrated >= +0.028 on every seed)
        assert de["auc"] - res["fkl"][i]["auc"] >= 0.014, (seed, de)


def test_placement_not_frequency_shuffled_control():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        de = res["delta"][i]
        sh = res["shuffled"][i]
        # the shuffled control spent forward KL at exactly
        # delta's per-sweep counts -- frequency is matched by
        # construction, only placement differs
        assert sh["fkl_apps"] == de["fkl_apps"], (seed, sh, de)
        # ... and placement is the active ingredient
        # (demonstrated >= +0.119 readiness, >= +0.078 AUC)
        assert de["read"] - sh["read"] >= 0.06, (seed, de, sh)
        assert de["auc"] - sh["auc"] >= 0.04, (seed, de, sh)


def test_uniform_rkl_exhausts_budget_on_stuck_states():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        rk = res["rkl"][i]
        de = res["delta"][i]
        # reverse KL is stationary in the confidently-wrong
        # regime: stuck readiness stays at its init floor
        # (demonstrated 0.0004 on every seed)
        assert rk["stuck"] <= 0.01, (seed, rk)
        # ... so the whole stuck half is never resolved when
        # the 240-visit budget runs out (demonstrated 12/24)
        assert rk["unres"] == 12, (seed, rk)
        assert rk["acc"] <= 0.55, (seed, rk)
        # delta resolves everything (demonstrated 0 unres)
        assert de["unres"] == 0, (seed, de)
        assert de["stuck"] >= 0.60, (seed, de)
        # shuffled placement still strands states
        # (demonstrated 5-10 unresolved)
        assert res["shuffled"][i]["unres"] >= 4, (seed,)


def test_readiness_mask_preserves_overshoot_and_saves_slots():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        de = res["delta"][i]
        nm = res["delta_nomask"][i]
        # without the mask, forward KL drags verified states
        # back toward the teacher's alternative mass
        # (demonstrated overall >= +0.028 for the mask,
        # progressing-subset gap ~+0.043 in the mean)
        assert de["read"] - nm["read"] >= 0.014, (seed, de, nm)
        assert de["prog"] - nm["prog"] >= 0.02, (seed, de, nm)
        # ... and the mask returns supervision budget
        # (demonstrated 53-56 of 240 visits masked)
        assert de["nmask"] >= 40, (seed, de)
        assert de["slots"] <= 200, (seed, de)
        assert nm["slots"] == R * S, (seed, nm)


def test_oracle_placement_is_not_the_ceiling():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        de = res["delta"][i]
        orc = res["oracle"][i]
        # planted-type placement loses final readiness to
        # measured-progress switching (demonstrated
        # >= +0.051 on every seed): the right objective for
        # a state changes as the state moves
        assert de["read"] - orc["read"] >= 0.025, (seed, de, orc)
        # oracle keeps only a narrow AUC edge (demonstrated
        # +0.002 to +0.010 for oracle): it spends forward KL
        # on stuck states from visit one, delta must first
        # measure a low-progress visit
        assert abs(orc["auc"] - de["auc"]) <= 0.02, (seed, de, orc)


def test_teacher_fit_is_the_cost_line_not_the_headline():
    _empf_recipe()
    res = _results()
    for i, seed in enumerate(SEEDS):
        de = res["delta"][i]
        # honest negative leg: delta does NOT win teacher
        # fit -- uniform fkl and delta_nomask both fit the
        # teacher better (demonstrated means 0.080 / 0.070
        # vs delta's 0.105); readiness is bought with fit
        assert res["fkl"][i]["fitkl"] <= de["fitkl"] + 0.01, (seed, de)
        assert res["delta_nomask"][i]["fitkl"] <= de["fitkl"], (seed, de)
        assert de["fitkl"] <= 0.15, (seed, de)
        # uniform rkl fits nothing at all on the stuck half
        # (demonstrated mean fit 3.29 nats)
        assert res["rkl"][i]["fitkl"] >= 3.0, (seed,)
        # hard accuracy follows resolution, not fit: delta
        # and fkl both end fully argmax-correct, rkl does not
        assert de["acc"] >= 0.99, (seed, de)
        assert res["fkl"][i]["acc"] >= 0.99, (seed,)
