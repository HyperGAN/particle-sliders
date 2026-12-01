"""CPU gate for the NON-EXCHANGEABLE dispersion claim --
chain probe off PR #398 (cycle 44, per-state dispersion
readout) x PR #396 (cycle 43, coherence gate under
incorrect privilege) x PR #384 (cycle 41, coherence gate
predictive validity).

#398 PROVED: in an EXCHANGEABLE wrong-answer regime
(each state's wrong answer drawn independently from
the two symmetric wrong answers), scalar per-state
statistics are blind by apparatus symmetry (exact
per-state coherence mean +0.677 shuffled vs +0.677
incorrect, gap <= 0.001; fraction-negative 0.000 in
both arms), while the VECTOR readout (cross-state
sloppy-row alignment) separates (sampled shuffled
<= 0.517 vs >= 0.947 every other arm). #398's stated
scope limit (its gift (viii)): scalar statistics in
NON-exchangeable regimes untested -- in a world with
asymmetric wrong answers the scalar statistics could
separate.

CLAIM TESTED HERE: when the wrongness is given
STRUCTURE -- concentrated in one dominant wrong mode,
split into a few correlated clusters, or correlated
with each state's own geometry -- do scalar per-state
statistics (per-state coherence mean, fraction-
negative, quantiles q10/q50/q90, std) regain
separating power between homogeneously-wrong and
heterogeneously-wrong teachers, or is the blindness a
property of scalar reduction itself rather than an
exchangeability artifact?

APPARATUS: #398's verbatim (#384 gate design on
#389's factorized world, answer head only, gold SFT
reference fixed across arms, paired draws seed
7000+seed shared across arms, 64 states x n=8,
REPS=8). The ONLY change is the wrongness structure.
New arms, all incorrect-privilege:
  block    : 4 contiguous clusters of 16 states;
             clusters alternate wrong answers 1,2,1,2
             (32/32 balanced, block-correlated).
  skew     : one dominant cluster -- 56 states carry
             wrong answer 1, one minority cluster of
             8 carries wrong answer 2 (87.5/12.5).
  skew62   : near-total dominance -- 62 vs 2.
  lean     : each state's wrong answer is the one its
             own student row already leans toward
             (wa = 1 iff pi_a[2,1] >= pi_a[2,2]) --
             wrongness correlated with per-state
             geometry, the strongest symmetry break
             this apparatus offers a scalar statistic.
  leananti : the anti-lean rule (opposite choice) --
             sign control for the lean coupling.

MEASURED ANSWER, stated plainly: PROVEN BLINDNESS.
Scalar reduction is disqualified generally in this
apparatus family; the blindness is NOT an
exchangeability artifact.
(1) Every scalar statistic stays blind on EVERY
    structured arm, per seed: exact per-state
    coherence mean gaps vs homogeneous incorrect are
    <= 0.001 (block), <= 0.002 (skew), <= 0.001
    (skew62); q10/q50/q90 gaps <= 0.02, std gaps
    <= 0.01, exact fraction-negative 0.000 for every
    wrong arm on every seed; sampled per-state means
    agree to <= 0.004 and sampled fraction-negative
    is IDENTICAL across wrong arms per seed. Block
    correlation changes nothing at all: block is
    numerically indistinguishable from the
    exchangeable shuffled arm on every readout.
(2) The one scalar signal that exists is a signed
    coupling residual, measured and bounded: lean
    shifts the exact per-state mean by +0.0054..
    +0.0064 on every seed and leananti by -0.0039..
    -0.0055 -- real, sign-flipping with the coupling,
    and ~20x smaller than the correct-vs-wrong
    per-state gap (~0.12) the gate must resolve.
    Correlating wrongness with state geometry buys a
    scalar statistic half a percent, not a gate.
(3) The VECTOR readout prices the structure the
    scalars cannot see. Exact sloppy-row alignment
    is a dominance meter: homogeneous 0.999,
    skew62 0.953, skew 0.818..0.821, balanced hetero
    (shuffled / block / lean / leananti) 0.487..
    0.555, and the sampled readout keeps the rungs
    apart on every replicate (balanced <= 0.555,
    skew in [0.772, 0.827], skew62 in [0.906, 0.961],
    homogeneous arms >= 0.947). Pooled coherence, by
    contrast, prices only the dominant-mode rung
    partially (skew - incorrect +0.054..+0.064) and
    is itself nearly blind to skew62 (+0.011..
    +0.017).

BRIDGES (asserted first): #384's exact cosines
+0.418 / -0.351; #396's pooled sampled reads correct
+0.799, unprivileged +0.798, incorrect +0.676,
shuffled +0.836 (grand means, |err| <= 0.02); #389's
trained-leg gaps via #396 (OPSD gap <= 0.06, SFT gap
>= 0.70 per seed; opsd_wrong >= 0.75, sft_wrong
<= 0.12).

Claims asserted, exactly as demonstrated (5 seeds):
(a) POOLED READS: per seed, shuffled / block / lean /
    leananti - incorrect >= 0.10 (balanced hetero
    out-reads homogeneous wrong, as in #396/#398);
    |block - shuffled| <= 0.02, |lean - shuffled|
    <= 0.02, |leananti - shuffled| <= 0.02; skew is
    intermediate (skew - incorrect in [0.04, 0.08],
    shuffled - skew >= 0.08); skew62 is pooled-blind
    (skew62 - incorrect in [0.00, 0.03]).
(b) SCALAR BLINDNESS UNDER STRUCTURE (headline):
    per seed, for every structured arm and for
    shuffled: |exact per-state mean gap| <= 0.02,
    |q10 gap| <= 0.02, |q50 gap| <= 0.02, |q90 gap|
    <= 0.02, |std gap| <= 0.01 vs incorrect; exact
    fraction-negative == 0.000 for every wrong arm;
    |sampled per-state mean gap| <= 0.02, |sampled
    fraction-negative gap| <= 0.01, |sampled q10
    gap| <= 0.02.
(c) LEAN RESIDUAL IS SIGNED AND SMALL: per seed the
    lean exact-mean gap lies in [+0.002, +0.02] and
    the leananti gap in [-0.02, -0.002] -- the
    coupling moves the scalar mean, by <= 0.007,
    in the coupling's own direction only.
(d) VECTOR LADDER (exact): sloppy-row alignment
    balanced hetero <= 0.60, skew in [0.79, 0.85],
    skew62 in [0.93, 0.97], correct / incorrect /
    unpriv >= 0.98; full-vector alignment balanced
    <= 0.85, skew in [0.90, 0.94], skew62 in
    [0.96, 0.985], others >= 0.98.
(e) VECTOR LADDER (sampled): every replicate,
    sloppy-row alignment balanced hetero <= 0.60,
    skew in [0.70, 0.88], skew62 in [0.88, 0.98],
    homogeneous arms >= 0.90; full-vector alignment
    balanced <= 0.80, skew >= 0.80, homogeneous
    >= 0.85.
(f) PER-STATE ORDERING PRESERVED: per seed, exact
    per-state mean correct - S >= 0.09 and unpriv -
    S >= 0.09 for every wrong arm S -- the scalars
    still price WHICH privilege (correct vs wrong);
    what they cannot price is the wrongness's
    cross-state organization, structured or not.
(g) TRAINED-LEG SANITY (#389 via #396): OPSD holds
    for the incorrect arm while SFT collapses, so
    the structured-arm results are GATE-side readout
    results, not training artifacts.

Modeling gifts, stated plainly: (i)-(vi) are #396's,
inherited verbatim. (vii) The structured arms'
wrong vectors are the UNjittered symmetric wrong
answers (as #398's shuffled arm plants them); the
homogeneous arm keeps #398's jittered wrong answer
-- the scalar gaps are asserted against that arm as
#398 asserted them. (viii) Block / skew / skew62
assign wrong answers by state INDEX (a planted
cluster structure); lean / leananti assign by the
state's own student row (a planted geometry
coupling). No other property of the states changes.
(ix) The blindness claim is scoped to wrongness
built from THIS apparatus' two symmetric wrong
answers, however organized; a world whose wrong
answers differ in DISTANCE from correct (not merely
in organization) changes the per-state values
themselves and is a different claim -- what is
proven here is that ORGANIZATION of wrongness,
exchangeable or structured, is invisible to any
statistic that first reduces each state to a scalar.

Iteration log (one refinement per round):
  1. Exact+sampled prototype (#398 apparatus +
     block/skew/lean): scalars blind on all three
     (exact mean gaps <= 0.002 block/skew, +0.006
     lean; frac-neg 0.000 everywhere); vector prices
     structure (exact sloppy 0.999 homog / 0.82 skew
     / 0.50 balanced); block == shuffled on every
     readout.
  2. Sign-flip + extreme-skew diagnostic: leananti
     flips the lean residual to -0.004..-0.006
     (signed coupling artifact, bounded +-0.007);
     skew62 scalar gap <= 0.001 with sloppy 0.953 --
     the dominance ladder gains its top rung.
  3. Margin freeze for leananti/skew62 pooled +
     sampled: pooled skew62 - incorrect only
     +0.011..+0.017; sampled sloppy skew62
     [0.906, 0.961] vs skew <= 0.827 -- clean bands
     on every replicate.
  4. Final assembly: bridges + pooled ladder +
     scalar blindness + signed lean residual +
     exact/sampled vector ladder + ordering +
     trained-leg sanity asserted at exactly the
     demonstrated margins; verdict PROVEN
     blindness; skip-gate verified against the
     broken particlegan stub.

What is NOT asserted: anything about wrong answers
that are asymmetric in distance from correct (gift
(ix)); scalar statistics of quantities other than
per-state coherence (e.g. per-state update NORMS --
a different reduction, untested here); dispersion
at budgets below n=8; real teachers. Pure
torch/numpy toy on CPU, single-threaded, seeded.
Skips cleanly when the installed particlegan does
not provide the EMPF recipe (house guard, PR #273).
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


def _t(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64)


def _cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


SEEDS = (0, 1, 2, 3, 4)
ARMS = ("correct", "incorrect", "shuffled", "unpriv")
ARMS48 = ("correct", "incorrect", "shuffled", "unpriv",
          "block", "skew", "skew62", "lean", "leananti")
WRONG = ("incorrect", "shuffled", "block", "skew",
         "skew62", "lean", "leananti")
STRUCTURED = ("block", "skew", "skew62", "lean", "leananti")
BALANCED = ("shuffled", "block", "lean", "leananti")

# ------------------------------------------------- bridge A: #384 world
B384_BASE_PI = (0.34, 0.22, 0.02, 0.42)
B384_C_U = (1.0, 1.0, 1.0, -1.0)
B384_C_P = (-1.0, -1.0, 1.0, -0.5)


def _bridge384_world(seed):
    rng = np.random.default_rng(seed)
    pi0 = np.array(B384_BASE_PI)
    pi0 = np.exp(np.log(pi0) + rng.normal(0, 0.06, 4))
    pi0 = pi0 / pi0.sum()
    c_u = np.array(B384_C_U) + rng.normal(0, 0.03, 4)
    c_p = np.array(B384_C_P) + rng.normal(0, 0.03, 4)
    return pi0, c_u, c_p


def _opd_grad(pi, credit, pdist=None):
    p = pi if pdist is None else pdist
    return p * credit - pi * torch.dot(p, credit)


# --------------------------------------- training legs: #389 world verbatim
VALID = (0, 1)
T_STEPS = 40
T_LR = 1.0


def _jit(rng, base, scale):
    x = np.asarray(base, dtype=float) + rng.normal(0, scale, len(base))
    x = np.clip(x, 0.01, None)
    return x / x.sum()


def _world389(seed):
    rng = np.random.default_rng(seed)
    pi_f0 = np.array([0.35, 0.25, 0.40])
    pi_f0 = np.exp(np.log(pi_f0) + rng.normal(0, 0.06, 3))
    pi_f0 = pi_f0 / pi_f0.sum()
    q_f = _jit(rng, [0.47, 0.45, 0.08], 0.01)
    q_a_c = _jit(rng, [0.85, 0.075, 0.075], 0.01)
    q_a_w = _jit(rng, [0.075, 0.85, 0.075], 0.01)
    return pi_f0, q_f, q_a_c, q_a_w


def _train(pi_f0, q_f, q_a_priv, q_a_cond_valid, mode):
    th_f = torch.log(_t(pi_f0))
    th_a = torch.zeros(3, 3, dtype=torch.float64)
    q_f_t = _t(q_f)
    for _ in range(T_STEPS):
        pi_f = torch.softmax(th_f, dim=0)
        pi_a = torch.softmax(th_a, dim=1)
        th_f = th_f + T_LR * (q_f_t - pi_f)
        for f in range(3):
            if mode == "sft":
                tgt, w = _t(q_a_priv), float(q_f[f])
            else:
                tgt = _t(q_a_cond_valid) if f in VALID else _t(q_a_priv)
                w = float(pi_f[f])
            th_a[f] = th_a[f] + T_LR * w * (tgt - pi_a[f])
    pi_f = torch.softmax(th_f, dim=0)
    pi_a = torch.softmax(th_a, dim=1)
    return float(sum(pi_f[f] * pi_a[f][0] for f in range(3)))


# ------------------------------------------------------- gate world (#396)
STATES = 64
N_BUDGET = 8
REPS = 8


def _gate_world(seed):
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(STATES):
        pi_f = np.array([0.35, 0.25, 0.40])
        pi_f = np.exp(np.log(pi_f) + rng.normal(0, 0.06, 3))
        pi_f = pi_f / pi_f.sum()
        th_a = rng.normal(0, 0.06, (3, 3))
        pi_a = np.exp(th_a) / np.exp(th_a).sum(axis=1, keepdims=True)
        q_f = _jit(rng, [0.47, 0.45, 0.08], 0.01)
        qac = _jit(rng, [0.85, 0.075, 0.075], 0.01)
        qaw = _jit(rng, [0.075, 0.85, 0.075], 0.01)
        wa = int(rng.integers(1, 3))
        qas = np.full(3, 0.075)
        qas[wa] = 0.85
        qas = qas / qas.sum()
        qcu = _jit(rng, [0.50, 0.25, 0.25], 0.01)
        # cycle-48 additions: NO rng consumed below this line,
        # so every #398 arm's numbers are unchanged. w1u/w2u are
        # the unjittered symmetric wrong answers (as qas plants
        # them); lean_wa is read off the state's own student row.
        w1u = np.array([0.075, 0.85, 0.075])
        w2u = np.array([0.075, 0.075, 0.85])
        lean_wa = 1 if pi_a[2][1] >= pi_a[2][2] else 2
        states.append(dict(pi_f=pi_f, pi_a=pi_a, q_f=q_f, qac=qac,
                           qaw=qaw, qas=qas, qcu=qcu, w1u=w1u, w2u=w2u,
                           lean_wa=lean_wa))
    return states


def _stated48(state, idx, arm):
    """The stated (privileged-row) answer vector for one state.
    Original four arms are #398's verbatim; the structured arms
    change ONLY which wrong answer each state carries."""
    if arm == "correct":
        return state["qac"]
    if arm == "incorrect":
        return state["qaw"]
    if arm == "shuffled":
        return state["qas"]
    if arm == "unpriv":
        return state["qcu"]
    if arm == "block":
        return state["w1u"] if (idx // 16) % 2 == 0 else state["w2u"]
    if arm == "skew":
        return state["w1u"] if idx < 56 else state["w2u"]
    if arm == "skew62":
        return state["w1u"] if idx < 62 else state["w2u"]
    if arm == "lean":
        return state["w1u"] if state["lean_wa"] == 1 else state["w2u"]
    if arm == "leananti":
        return state["w2u"] if state["lean_wa"] == 1 else state["w1u"]
    raise ValueError(arm)


def _cond48(state, idx, arm):
    if arm == "unpriv":
        return np.tile(state["qcu"], (3, 1))
    qc = np.tile(state["qac"], (3, 1))
    qc[2] = _stated48(state, idx, arm)
    return qc


def _ref_vec(state):
    v = np.zeros((3, 3))
    for f in range(3):
        v[f] = state["q_f"][f] * (state["qac"] - state["pi_a"][f])
    return v


def _exact_vec(state, idx, arm):
    qc = _cond48(state, idx, arm)
    v = np.zeros((3, 3))
    for f in range(3):
        v[f] = state["pi_f"][f] * (qc[f] - state["pi_a"][f])
    return v


def _cosv(a, b):
    a = a.ravel()
    b = b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _align(vecs):
    """Cross-state directional alignment of per-state vectors:
    |mean_s v_s| / mean_s |v_s| -- 1 iff all states point the
    same way; drops exactly when wrongness is heterogeneous
    across states and pooling would cancel it."""
    norms = np.array([np.linalg.norm(v) for v in vecs])
    return float(np.linalg.norm(np.mean(vecs, axis=0)) / np.mean(norms))


def _sloppy_align(vecs):
    """Alignment restricted to the sloppy-form row (row 2),
    the only row where privilege enters this apparatus."""
    sl = np.array([v[2] / (np.linalg.norm(v[2]) + 1e-12) for v in vecs])
    return float(np.linalg.norm(np.mean(sl, axis=0)))


def _sampled_per_state(states, arm, seed):
    """REPS replicates of the 64 per-state SAMPLED update
    vectors at n = N_BUDGET paired draws (same draw batches
    as #396/#398: rng seed 7000+seed, one batch per
    replicate, shared across arms)."""
    rng = np.random.default_rng(7000 + seed)
    draws = [[rng.choice(3, size=N_BUDGET, p=st["pi_f"]) for st in states]
             for _ in range(REPS)]
    reps = []
    for rep in range(REPS):
        gvecs = []
        for idx, (st, dr) in enumerate(zip(states, draws[rep])):
            qc = _cond48(st, idx, arm)
            gh = np.zeros((3, 3))
            for fi in dr:
                gh[int(fi)] += qc[int(fi)] - st["pi_a"][int(fi)]
            gvecs.append(gh / N_BUDGET)
        reps.append(gvecs)
    return reps


@functools.lru_cache(maxsize=1)
def _sweep():
    rows = []
    for seed in SEEDS:
        bpi, bc_u, bc_p = _bridge384_world(seed)
        bpi_t = _t(bpi)
        g_sft_b = torch.eye(4, dtype=torch.float64)[1] - bpi_t
        pi_f0, q_f, qac, qaw = _world389(seed)
        oc = _train(pi_f0, q_f, qac, qac, "opsd")
        ow = _train(pi_f0, q_f, qaw, qac, "opsd")
        sc = _train(pi_f0, q_f, qac, qac, "sft")
        sw = _train(pi_f0, q_f, qaw, qac, "sft")
        states = _gate_world(seed)
        refs = [_ref_vec(st) for st in states]
        ref_pool = np.mean(refs, axis=0)
        gate = {}
        for arm in ARMS48:
            vecs = [_exact_vec(st, i, arm) for i, st in enumerate(states)]
            pcs_ex = np.array([_cosv(v, r) for v, r in zip(vecs, refs)])
            reps = _sampled_per_state(states, arm, seed)
            pooled, pcs_m, al, sl, sfn, sq10 = [], [], [], [], [], []
            for gvecs in reps:
                pooled.append(_cosv(np.mean(gvecs, axis=0), ref_pool))
                per = np.array([_cosv(v, r) for v, r in zip(gvecs, refs)])
                pcs_m.append(float(per.mean()))
                sfn.append(float((per < 0).mean()))
                sq10.append(float(np.quantile(per, 0.1)))
                al.append(_align(gvecs))
                sl.append(_sloppy_align(gvecs))
            gate[arm] = dict(
                pooled=pooled, pcs_sampled=pcs_m, align=al, sloppy=sl,
                s_fracneg=sfn, s_q10=sq10,
                ex_pcs_mean=float(pcs_ex.mean()),
                ex_pcs_q10=float(np.quantile(pcs_ex, 0.1)),
                ex_pcs_q50=float(np.quantile(pcs_ex, 0.5)),
                ex_pcs_q90=float(np.quantile(pcs_ex, 0.9)),
                ex_pcs_std=float(pcs_ex.std()),
                ex_fracneg=float((pcs_ex < 0).mean()),
                ex_align=_align(vecs), ex_sloppy=_sloppy_align(vecs))
        rows.append(dict(
            seed=seed,
            bridge_cos_u=_cos(_opd_grad(bpi_t, _t(bc_u)), g_sft_b),
            bridge_cos_p=_cos(_opd_grad(bpi_t, _t(bc_p)), g_sft_b),
            opsd_c=oc, opsd_w=ow, sft_c=sc, sft_w=sw, gate=gate))
    return rows


def _grand(rows, arm, key):
    return float(np.mean([v for r in rows for v in r["gate"][arm][key]]))


def _seed_mean(row, arm, key):
    return float(np.mean(row["gate"][arm][key]))


# ------------------------------------------------------------------ tests
def test_bridge384_exact_cosines_reproduce():
    _empf_recipe()
    rows = _sweep()
    assert abs(float(np.mean([r["bridge_cos_u"] for r in rows]))
               - 0.418) <= 0.02
    assert abs(float(np.mean([r["bridge_cos_p"] for r in rows]))
               - (-0.351)) <= 0.02
    for r in rows:
        assert r["bridge_cos_p"] < 0.0 < r["bridge_cos_u"]


def test_bridge396_pooled_reads_replicate():
    _empf_recipe()
    rows = _sweep()
    # #396 grand means: correct +0.799, unpriv +0.798,
    # incorrect +0.676, shuffled +0.836
    for arm, target in (("correct", 0.799), ("unpriv", 0.798),
                        ("incorrect", 0.676), ("shuffled", 0.836)):
        assert abs(_grand(rows, arm, "pooled") - target) <= 0.02


def test_pooled_reads_across_structures():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        for arm in ARMS48:
            assert min(r["gate"][arm]["pooled"]) > 0.0
        # balanced hetero arms out-read homogeneous wrong and
        # are pooled-indistinguishable from shuffled (#396/#398)
        for arm in BALANCED:
            assert (_seed_mean(r, arm, "pooled")
                    - _seed_mean(r, "incorrect", "pooled")) >= 0.10
        for arm in ("block", "lean", "leananti"):
            assert abs(_seed_mean(r, arm, "pooled")
                       - _seed_mean(r, "shuffled", "pooled")) <= 0.02
        assert (_seed_mean(r, "shuffled", "pooled")
                - _seed_mean(r, "correct", "pooled")) >= 0.02
        # skew is the one structure pooled partially prices
        assert 0.04 <= (_seed_mean(r, "skew", "pooled")
                        - _seed_mean(r, "incorrect", "pooled")) <= 0.08
        assert (_seed_mean(r, "shuffled", "pooled")
                - _seed_mean(r, "skew", "pooled")) >= 0.08
        # ...and pooled is itself nearly blind to skew62
        assert 0.00 <= (_seed_mean(r, "skew62", "pooled")
                        - _seed_mean(r, "incorrect", "pooled")) <= 0.03


def test_scalar_statistics_blind_under_nonexchangeable_wrongness():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        gi = r["gate"]["incorrect"]
        assert gi["ex_fracneg"] == 0.0
        for arm in ("shuffled",) + STRUCTURED:
            g = r["gate"][arm]
            # exact per-state coherence VALUES cannot see the
            # wrongness's organization, structured or not
            assert abs(g["ex_pcs_mean"] - gi["ex_pcs_mean"]) <= 0.02
            assert abs(g["ex_pcs_q10"] - gi["ex_pcs_q10"]) <= 0.02
            assert abs(g["ex_pcs_q50"] - gi["ex_pcs_q50"]) <= 0.02
            assert abs(g["ex_pcs_q90"] - gi["ex_pcs_q90"]) <= 0.02
            assert abs(g["ex_pcs_std"] - gi["ex_pcs_std"]) <= 0.01
            assert g["ex_fracneg"] == 0.0
            # sampled per-state statistics agree too
            assert abs(_seed_mean(r, arm, "pcs_sampled")
                       - _seed_mean(r, "incorrect", "pcs_sampled")) <= 0.02
            assert abs(_seed_mean(r, arm, "s_fracneg")
                       - _seed_mean(r, "incorrect", "s_fracneg")) <= 0.01
            assert abs(_seed_mean(r, arm, "s_q10")
                       - _seed_mean(r, "incorrect", "s_q10")) <= 0.02


def test_lean_coupling_residual_is_signed_and_small():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        gi = r["gate"]["incorrect"]["ex_pcs_mean"]
        # correlating wrongness with the state's own geometry
        # moves the scalar mean -- in the coupling's direction,
        # by at most 0.007, ~20x below the gate's working gap
        assert 0.002 <= (r["gate"]["lean"]["ex_pcs_mean"] - gi) <= 0.02
        assert -0.02 <= (r["gate"]["leananti"]["ex_pcs_mean"] - gi) <= -0.002


def test_vector_dispersion_prices_structure_exact():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        for arm in BALANCED:
            assert r["gate"][arm]["ex_sloppy"] <= 0.60
            assert r["gate"][arm]["ex_align"] <= 0.85
        assert 0.79 <= r["gate"]["skew"]["ex_sloppy"] <= 0.85
        assert 0.90 <= r["gate"]["skew"]["ex_align"] <= 0.94
        assert 0.93 <= r["gate"]["skew62"]["ex_sloppy"] <= 0.97
        assert 0.96 <= r["gate"]["skew62"]["ex_align"] <= 0.985
        for arm in ("correct", "incorrect", "unpriv"):
            assert r["gate"][arm]["ex_sloppy"] >= 0.98
            assert r["gate"][arm]["ex_align"] >= 0.98


def test_vector_dispersion_prices_structure_sampled():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        for rep in range(REPS):
            for arm in BALANCED:
                assert r["gate"][arm]["sloppy"][rep] <= 0.60
                assert r["gate"][arm]["align"][rep] <= 0.80
            assert 0.70 <= r["gate"]["skew"]["sloppy"][rep] <= 0.88
            assert r["gate"]["skew"]["align"][rep] >= 0.80
            assert 0.88 <= r["gate"]["skew62"]["sloppy"][rep] <= 0.98
            for arm in ("correct", "incorrect", "unpriv"):
                assert r["gate"][arm]["sloppy"][rep] >= 0.90
                assert r["gate"][arm]["align"][rep] >= 0.85


def test_per_state_ordering_preserved_for_structured_arms():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # scalars still price WHICH privilege; they cannot
        # price the wrongness's cross-state organization
        for arm in WRONG:
            assert (r["gate"]["correct"]["ex_pcs_mean"]
                    - r["gate"][arm]["ex_pcs_mean"]) >= 0.09
            assert (r["gate"]["unpriv"]["ex_pcs_mean"]
                    - r["gate"][arm]["ex_pcs_mean"]) >= 0.09


def test_trained_leg_sanity_opsd_holds_for_incorrect():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # #389 gaps, verbatim margins from #396
        assert r["opsd_c"] - r["opsd_w"] <= 0.06
        assert r["sft_c"] - r["sft_w"] >= 0.70
        assert r["opsd_w"] >= 0.75
        assert r["sft_w"] <= 0.12
