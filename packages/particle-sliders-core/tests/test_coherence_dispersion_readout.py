"""CPU gate for the per-state DISPERSION readout claim --
chain probe off PR #396 (cycle 43, coherence gate under
incorrect privilege) x PR #384 (cycle 41, coherence gate
predictive validity).

#396 measured the pooled gate's blind spot: the
SHUFFLED arm (per-state heterogeneous wrongness: each
state's stated answer is an independent random wrong
answer) reads +0.836 pooled, OUT-reading coherent
wrongness (incorrect-privilege, the same flipped answer
at every state, +0.676) and even the correct arm
(+0.799), because pooling averages the stated answers
across states and heterogeneous wrongness partially
cancels (pooled sloppy-row norm 0.127 shuffled vs 0.254
coherent). Per-state dots for shuffled and flipped are
identical -- the wrongness is the same state by state;
only its cross-state organization differs.

CLAIM TESTED HERE: a per-state DISPERSION readout
computed from the same paired draws (the per-state
coherence objects BEFORE pooling) separates
heterogeneous-wrong from coherent-wrong where the
pooled mean cannot, while preserving the gate's reads
on the correct / unprivileged / incorrect arms.

MEASURED ANSWER, stated plainly (two halves):
(1) The scalar statistics of per-state coherence
    VALUES do NOT separate the arms. Per-state exact
    coherence (cos of the state's exact update vs its
    gold reference) has mean +0.677 shuffled vs +0.677
    incorrect (per-seed |gap| <= 0.001), fraction
    negative 0.000 for BOTH arms on every seed, q10
    within 0.009. This is forced by the apparatus
    geometry: answers 1 and 2 are symmetric wrong
    answers, so a state's coherence value cannot see
    WHICH wrong answer it carries. Fraction-negative
    and low-quantile readouts fail here, measured.
(2) The DIRECTIONAL dispersion of the per-state
    update VECTORS separates the arms by a wide
    margin. Cross-state alignment |mean_s v_s| /
    mean_s |v_s| and its sloppy-row restriction
    (norm of the mean unit sloppy row) read, exact:
    shuffled 0.81 / 0.50 vs incorrect 0.998 / 0.999,
    correct 0.998 / 0.999, unprivileged 0.99 / 0.99.
    From the SAMPLED paired draws at #396's budget
    (64 states x n=8, REPS=8) the separation survives
    Monte Carlo noise on every replicate: sloppy-row
    alignment shuffled <= 0.517 vs >= 0.947 for every
    other arm; full-vector alignment shuffled
    <= 0.774 vs >= 0.867.
A companion per-state readout also lands: the MEAN of
per-state coherences (average the cosines, do not
cosine the average) reprices shuffled from pooled
+0.836 to +0.631 sampled, tied with incorrect (+0.628)
-- the cancellation bonus is exactly the pooling.

APPARATUS: #396's verbatim -- the #384 gate design
transplanted onto #389's factorized world, answer
head only, gold SFT reference fixed across arms,
paired draws (one draw batch per replicate, seed
7000+seed, every arm credits the same draws). New
here: per state and replicate the sampled update
vector g_s is KEPT instead of being pooled away;
dispersion statistics are computed across the 64
per-state vectors of each replicate.

BRIDGES (asserted first): #384's exact cosines
+0.418 / -0.351; #396's pooled sampled reads
correct +0.799, unprivileged +0.798, incorrect
+0.676, shuffled +0.836 (grand means, |err| <= 0.02);
#389's trained-leg gaps in the sanity legs (OPSD
gap <= 0.06, SFT gap >= 0.70 per seed; OPSD holds
for incorrect, opsd_wrong >= 0.75, sft_wrong <= 0.12).

Claims asserted, exactly as demonstrated (5 seeds):
(a) POOLED BLINDNESS REPLICATES: per seed, pooled
    shuffled - incorrect >= 0.10 and shuffled -
    correct >= 0.02; every replicate of every arm
    reads positive.
(b) SCALAR PER-STATE STATISTICS FAIL (measured
    negative): exact per-state coherence mean and
    q10 differ between shuffled and incorrect by
    <= 0.02 per seed; fraction negative is 0.000
    for both arms on every seed; sampled per-state
    coherence means differ by <= 0.02 per seed.
(c) VECTOR DISPERSION SEPARATES (sampled): every
    replicate, sloppy-row alignment shuffled
    <= 0.55 while correct / incorrect / unprivileged
    >= 0.90; full-vector alignment shuffled <= 0.78
    while the others >= 0.85.
(d) VECTOR DISPERSION SEPARATES (exact): sloppy-row
    alignment shuffled <= 0.60 vs >= 0.98 others;
    full-vector alignment shuffled <= 0.85 vs
    >= 0.98 others.
(e) MEAN-OF-PER-STATE REPRICING: per seed the pooled
    gap (shuffled - incorrect >= 0.10) collapses to
    <= 0.02 in the mean of per-state coherences,
    and the per-state ordering is preserved:
    correct - incorrect >= 0.09, correct - shuffled
    >= 0.09, unprivileged - shuffled >= 0.09.
(f) TRAINED-LEG SANITY (#389 via #396): OPSD holds
    for the incorrect arm while SFT collapses, so
    the dispersion flag on shuffled is a GATE-side
    readout result, not a training artifact.

Modeling gifts, stated plainly: (i)-(vi) are #396's,
inherited verbatim (answer-head seat; prefix-
entailment plant from #389; Monte Carlo seat is the
student's prefix draw; gold reference fixed across
arms; jittered gate states; exact expected training,
Monte Carlo gate only). New gifts here: (vii) The
shuffled arm's heterogeneity is PLANTED as an
independent per-state wrong answer (1/2 split ~32/32);
the dispersion readout detects exactly that planted
cross-state directional spread -- it prices
cross-state ORGANIZATION of wrongness, and says
nothing about a teacher whose wrongness is
heterogeneous in magnitude but directionally
coherent, or heterogeneous along rows other than
the sloppy row (the full-vector statistic partially
covers the latter; measured, claim (c)). (viii) The
scalar-statistic failure (b) is a symmetry property
of THIS apparatus (two exchangeable wrong answers);
in a world with asymmetric wrong answers the scalar
statistics could separate -- (b) is asserted only
as measured here, as the reason the readout must
be directional in this family.

Iteration log (one refinement per round):
  1. Exact per-state prototype (apparatus copied
     from #396): pooled bridges replicate; scalar
     per-state coherence statistics identical for
     shuffled vs incorrect (mean gap <= 0.001,
     frac-neg 0.000 both) -- the example statistics
     fail; cross-state vector alignment separates
     (exact 0.81 vs 0.998; sloppy-row 0.50 vs 0.999);
     mean-of-per-state-cos reprices shuffled
     +0.84 -> +0.68, tied with incorrect.
  2. Sampled readout at #396's budget (64 x n=8
     paired draws, REPS=8, 5 seeds): separation
     survives Monte Carlo noise on every replicate
     (sloppy alignment shuffled <= 0.517 vs
     >= 0.947 others; full alignment <= 0.774 vs
     >= 0.867); pooled per-seed gaps replicate
     #396 (shuffled - incorrect >= 0.155).
  3. Diagnostic: correct vs incorrect alignments
     are near-identical -- verified genuine, not a
     bug (their sloppy rows differ pointwise;
     alignment is dominated by the shared paired
     draws and the shared valid-form rows). Margins
     frozen at demonstrated per-rep extrema over
     all 5 seeds; no apparatus change.
  4. Final assembly: bridges + scalar negative +
     sampled/exact dispersion + repricing +
     trained-leg sanity asserted at exactly the
     demonstrated margins; verdict PROVEN for the
     directional dispersion readout, with the
     scalar statistics measured as failing;
     skip-gate verified against the broken
     particlegan stub.

What is NOT asserted: that fraction-negative /
quantile readouts fail in general (only under this
apparatus' symmetry, gift (viii)); dispersion of
per-state SAMPLED vectors at budgets below n=8;
anything about real teachers whose per-state
wrongness is heterogeneous in ways this plant does
not produce; the papers' benchmark numbers. Pure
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
        states.append(dict(pi_f=pi_f, pi_a=pi_a, q_f=q_f, qac=qac,
                           qaw=qaw, qas=qas, qcu=qcu))
    return states


def _stated(state, arm):
    return {"correct": state["qac"], "incorrect": state["qaw"],
            "shuffled": state["qas"], "unpriv": state["qcu"]}[arm]


def _cond(state, arm):
    if arm == "unpriv":
        return np.tile(state["qcu"], (3, 1))
    qc = np.tile(state["qac"], (3, 1))
    qc[2] = _stated(state, arm)
    return qc


def _ref_vec(state):
    v = np.zeros((3, 3))
    for f in range(3):
        v[f] = state["q_f"][f] * (state["qac"] - state["pi_a"][f])
    return v


def _exact_vec(state, arm):
    qc = _cond(state, arm)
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
    as #396's _gate_estimates: rng seed 7000+seed, one batch
    per replicate, shared across arms)."""
    rng = np.random.default_rng(7000 + seed)
    draws = [[rng.choice(3, size=N_BUDGET, p=st["pi_f"]) for st in states]
             for _ in range(REPS)]
    reps = []
    for rep in range(REPS):
        gvecs = []
        for st, dr in zip(states, draws[rep]):
            qc = _cond(st, arm)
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
        for arm in ARMS:
            vecs = [_exact_vec(st, arm) for st in states]
            pcs_ex = np.array([_cosv(v, r) for v, r in zip(vecs, refs)])
            reps = _sampled_per_state(states, arm, seed)
            pooled, pcs_m, al, sl = [], [], [], []
            for gvecs in reps:
                pooled.append(_cosv(np.mean(gvecs, axis=0), ref_pool))
                pcs_m.append(float(np.mean(
                    [_cosv(v, r) for v, r in zip(gvecs, refs)])))
                al.append(_align(gvecs))
                sl.append(_sloppy_align(gvecs))
            gate[arm] = dict(
                pooled=pooled, pcs_sampled=pcs_m, align=al, sloppy=sl,
                ex_pcs_mean=float(pcs_ex.mean()),
                ex_pcs_q10=float(np.quantile(pcs_ex, 0.1)),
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


def test_pooled_blindness_replicates():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        for arm in ARMS:
            assert min(r["gate"][arm]["pooled"]) > 0.0
        # the pooled gate cannot see heterogeneous wrongness:
        # shuffled out-reads coherent-wrong AND correct
        assert (_seed_mean(r, "shuffled", "pooled")
                - _seed_mean(r, "incorrect", "pooled")) >= 0.10
        assert (_seed_mean(r, "shuffled", "pooled")
                - _seed_mean(r, "correct", "pooled")) >= 0.02


def test_scalar_per_state_statistics_do_not_separate():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        gs, gi = r["gate"]["shuffled"], r["gate"]["incorrect"]
        # exact per-state coherence VALUES are arm-blind to
        # which wrong answer a state carries (symmetry)
        assert abs(gs["ex_pcs_mean"] - gi["ex_pcs_mean"]) <= 0.02
        assert abs(gs["ex_pcs_q10"] - gi["ex_pcs_q10"]) <= 0.02
        assert gs["ex_fracneg"] == 0.0
        assert gi["ex_fracneg"] == 0.0
        # sampled per-state coherence means agree too
        assert abs(_seed_mean(r, "shuffled", "pcs_sampled")
                   - _seed_mean(r, "incorrect", "pcs_sampled")) <= 0.02


def test_vector_dispersion_separates_sampled():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        for rep in range(REPS):
            assert r["gate"]["shuffled"]["sloppy"][rep] <= 0.55
            assert r["gate"]["shuffled"]["align"][rep] <= 0.78
            for arm in ("correct", "incorrect", "unpriv"):
                assert r["gate"][arm]["sloppy"][rep] >= 0.90
                assert r["gate"][arm]["align"][rep] >= 0.85


def test_vector_dispersion_separates_exact():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["gate"]["shuffled"]["ex_sloppy"] <= 0.60
        assert r["gate"]["shuffled"]["ex_align"] <= 0.85
        for arm in ("correct", "incorrect", "unpriv"):
            assert r["gate"][arm]["ex_sloppy"] >= 0.98
            assert r["gate"][arm]["ex_align"] >= 0.98


def test_mean_per_state_readout_reprices_shuffled():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # pooled gap >= 0.10 collapses to <= 0.02 unpooled
        assert abs(_seed_mean(r, "shuffled", "pcs_sampled")
                   - _seed_mean(r, "incorrect", "pcs_sampled")) <= 0.02
        # per-state ordering preserved on the arms the
        # pooled gate reads correctly
        assert (_seed_mean(r, "correct", "pcs_sampled")
                - _seed_mean(r, "incorrect", "pcs_sampled")) >= 0.09
        assert (_seed_mean(r, "correct", "pcs_sampled")
                - _seed_mean(r, "shuffled", "pcs_sampled")) >= 0.09
        assert (_seed_mean(r, "unpriv", "pcs_sampled")
                - _seed_mean(r, "shuffled", "pcs_sampled")) >= 0.09


def test_trained_leg_sanity_opsd_holds_for_incorrect():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # #389 gaps, verbatim margins from #396
        assert r["opsd_c"] - r["opsd_w"] <= 0.06
        assert r["sft_c"] - r["sft_w"] >= 0.70
        assert r["opsd_w"] >= 0.75
        assert r["sft_w"] <= 0.12
