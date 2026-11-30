"""CPU gate for the teacher-relative coherence-gate
false-block claim -- chain probe off PR #396 (cycle 43,
coherence gate under incorrect privilege, itself off
#384 and #389).

#396 proved the consumption-layer rule for the
GOLD-referenced pooled coherence gate: it passes an
incorrect-privilege teacher (+0.676 sampled) whose
on-policy (OPSD) leg holds (gap 0.052, opsd_wrong
>= 0.771) while its SFT leg collapses (gap 0.747,
sft_wrong <= 0.108). In its round 3, #396 also
measured -- as an exact pooled contrast only -- the
TEACHER-RELATIVE variant: coherence of the teacher's
on-policy update against the teacher's OWN SFT
direction instead of the gold SFT direction. That
variant read incorrect-privilege at -0.280 and
shuffled at -0.831 (exact pooled cosines).

CLAIM TESTED HERE: the teacher-relative variant
FALSE-BLOCKS usable on-policy teachers. It reads the
incorrect-privilege teacher NEGATIVE (would block)
on the very arms where the gold-referenced gate
reads POSITIVE and the trained OPSD leg holds --
while reading the correct-privilege teacher POSITIVE
(no false block where the teacher's privilege is
right, since its own SFT direction coincides with
the gold direction there). The fork is a property
of the REFERENCE CHOICE, demonstrated by computing
BOTH reads on IDENTICAL paired draws across all
four arms (correct / unprivileged / incorrect-
privilege / shuffled).

HONEST RISK, stated before measurement: if the
teacher-relative read of the CORRECT arm also came
out negative, the variant would be simply broken
rather than forked. Measured: correct reads +0.799
under both variants (the references coincide there,
see claim (b)) -- the fork, not breakage, is what
the apparatus shows. No tuning was done to rescue
either direction; the apparatus is #396's verbatim.

Apparatus: #396's test apparatus verbatim (bridges,
#389 training legs, #384-design gate transplanted
onto #389's factorized world, 64 states x n=8 paired
prefix draws, REPS=8), with ONE change: each
replicate's single pooled sampled update vector is
read against BOTH references -- the pooled gold SFT
direction and the pooled teacher-relative SFT
direction (that arm's own stated answer). The two
variants differ only in the reference vector; draws,
states, and update vectors are identical.

BRIDGES (asserted first, as in #396): #384's exact
cosines reproduce verbatim (+0.418 / -0.351); #389's
gaps reproduce verbatim (OPSD 0.052 / SFT 0.747);
#396's gold-referenced sampled pooled reads
reproduce (correct +0.799, unpriv +0.798, incorrect
+0.676, shuffled +0.836) and its teacher-relative
EXACT pooled reads reproduce (incorrect -0.280,
shuffled -0.831).

Claims asserted, exactly as demonstrated (5 seeds):
(a) THE FALSE BLOCK (incorrect arm): on identical
    draws, teacher-relative reads NEGATIVE on every
    replicate of every seed (sampled mean -0.277,
    per-seed means [-0.284, -0.272, -0.286, -0.270,
    -0.275], worst replicate -0.244) while gold
    reads POSITIVE on every replicate (sampled mean
    +0.677, per-seed means [0.689, 0.664, 0.686,
    0.661, 0.683], thinnest replicate +0.619) AND
    the trained OPSD leg holds (opsd_wrong >= 0.771
    per seed) while SFT collapses (<= 0.108). A
    teacher-relative gate would block a teacher
    whose on-policy consumption demonstrably works.
    Per-seed fork gap (gold mean - relative mean)
    >= 0.93. Sampled tracks exact to <= 0.018 on
    both variants.
(b) NO FALSE BLOCK WHERE PRIVILEGE IS RIGHT
    (correct arm): teacher-relative reads POSITIVE
    on every replicate (mean +0.799, thinnest
    +0.752). Structural note, stated plainly: for
    this arm the teacher's stated answer IS the
    gold answer, so the two references coincide and
    the two reads are identical per replicate --
    the no-false-block direction is guaranteed by
    that coincidence, and the discriminating arms
    are incorrect / shuffled, where the stated
    answer departs from gold.
(c) UNPRIVILEGED ARM (measured, not pre-committed):
    both variants read POSITIVE and agree (gold
    +0.798, relative +0.799, per-seed mean gap
    <= 0.002): the weak target's direction is
    near-parallel to gold, so its own SFT direction
    nearly coincides with the gold direction. The
    fork needs a stated answer that departs from
    gold; mere weakness does not trigger it.
(d) SHUFFLED ARM: the fork is LARGER, not smaller,
    for per-state-heterogeneous wrongness: gold
    +0.836 vs teacher-relative -0.826 sampled
    (exact -0.831), negative on every replicate.
    A teacher-relative gate would block the shuffled
    teacher too -- also correctly-for-OPSD per #389
    (its OPSD leg matches flipped, gap <= 0.001) --
    so the false block extends to heterogeneous
    wrong privilege.
(e) HALF BUDGET: at n=4 the fork holds at the
    replicate-MEAN level on every seed for the
    incorrect arm (gold mean > 0, relative mean
    < 0); no band claim is made at n=4.

Modeling gifts: inherited from #396 verbatim --
(i) gate on the answer head only (#389's form
update is consumption-independent); (ii) the
prefix-entailment plant is #389's (qCond at valid
prefixes is the entailed correct answer under both
privileges); (iii) the Monte Carlo seat is the
student's prefix draw, teacher conditionals exact;
(iv) gate states jitter the #389 student, training
legs use it verbatim; (v) training is the exact
expected update (40 steps, LR 1.0), only the gate
readout is Monte Carlo. New gift here: (vi) the
teacher-relative reference is the pooled SFT
direction toward the arm's OWN stated answer,
teacher-visitation-weighted exactly as the gold
reference is -- the variant a practitioner would
build when no gold answer is at hand, which is
precisely the deployment situation where the false
block would bite.

Iteration log (one refinement per round):
  1. Bridges + dual-reference prototype (scratch):
     both bridges reproduce exactly; BOTH variants
     computed on identical draws for all four arms.
     Fork immediate and replicate-clean: incorrect
     gold +0.677 / relative -0.277, shuffled gold
     +0.836 / relative -0.826, correct and unpriv
     positive under both. Claim PROVEN at
     prototype; no apparatus change needed.
  2. Final assembly: dual-reference readout folded
     into the house test form (sampled rel_est
     beside est, exact rel beside exact); half-
     budget (n=4) fork probed at mean level only;
     assertions encoded at exactly the demonstrated
     margins (never widened); skip-gate verified
     against the broken particlegan stub
     (module-level skip, no collection errors).

What is NOT asserted: anything about real teachers
whose conditional answer at valid prefixes follows
wrong privilege (gift (ii) is load-bearing,
inherited from #389 via #396); single-prompt gating
at small n; the papers' benchmark numbers. Pure
torch/numpy toy on CPU, single-threaded, seeded.
Skips cleanly when the installed particlegan does
not provide the EMPF recipe (the house guard for
this paper-test family, PR #273 guarded-import
pattern).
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
# forms: 0=R reachable correct, 1=S canonical (SFT) correct,
#        2=G gold-evidence correct (unreachable), 3=W wrong
B384_BASE_PI = (0.34, 0.22, 0.02, 0.42)
B384_C_U = (1.0, 1.0, 1.0, -1.0)
B384_C_P = (-1.0, -1.0, 1.0, -0.5)


def _bridge384_world(seed):
    """#384/#381 single-state world, verbatim draws."""
    rng = np.random.default_rng(seed)
    pi0 = np.array(B384_BASE_PI)
    pi0 = np.exp(np.log(pi0) + rng.normal(0, 0.06, 4))
    pi0 = pi0 / pi0.sum()
    c_u = np.array(B384_C_U) + rng.normal(0, 0.03, 4)
    c_p = np.array(B384_C_P) + rng.normal(0, 0.03, 4)
    return pi0, c_u, c_p


def _opd_grad(pi, credit, pdist=None):
    """Expected OPD (REINFORCE) direction (#381, verbatim)."""
    p = pi if pdist is None else pdist
    return p * credit - pi * torch.dot(p, credit)


# --------------------------------------- training legs: #389 world verbatim
# forms: 0, 1 valid reasoning forms; 2 sloppy form
# answers: 0 correct; 1 flipped wrong; 2 other wrong
VALID = (0, 1)
T_STEPS = 40            # matched budget, every arm (#389)
T_LR = 1.0


def _jit(rng, base, scale):
    x = np.asarray(base, dtype=float) + rng.normal(0, scale, len(base))
    x = np.clip(x, 0.01, None)
    return x / x.sum()


def _world389(seed):
    """Per-seed planted teacher targets (#389, verbatim)."""
    rng = np.random.default_rng(seed)
    pi_f0 = np.array([0.35, 0.25, 0.40])
    pi_f0 = np.exp(np.log(pi_f0) + rng.normal(0, 0.06, 3))
    pi_f0 = pi_f0 / pi_f0.sum()
    q_f = _jit(rng, [0.47, 0.45, 0.08], 0.01)
    q_a_c = _jit(rng, [0.85, 0.075, 0.075], 0.01)
    q_a_w = _jit(rng, [0.075, 0.85, 0.075], 0.01)
    wrong_alt = int(rng.integers(1, 3))
    q_a_shuf = np.full(3, 0.075)
    q_a_shuf[wrong_alt] = 0.85
    q_a_shuf = q_a_shuf / q_a_shuf.sum()
    q_f_u = _jit(rng, [0.36, 0.32, 0.32], 0.01)
    q_cond_u = _jit(rng, [0.50, 0.25, 0.25], 0.01)
    q_f_shuf = np.array([0.08, 0.15, 0.77])
    return pi_f0, q_f, q_a_c, q_a_w, q_a_shuf, q_f_u, q_cond_u, q_f_shuf


def _train(pi_f0, q_f, q_a_priv, q_a_cond_valid, mode, cond_all=None):
    """#389 matched-budget training of pi_F(f) * pi_A(a | f), verbatim."""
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
                if cond_all is not None:
                    tgt = _t(cond_all)
                elif f in VALID:
                    tgt = _t(q_a_cond_valid)
                else:
                    tgt = _t(q_a_priv)
                w = float(pi_f[f])
            th_a[f] = th_a[f] + T_LR * w * (tgt - pi_a[f])
    pi_f = torch.softmax(th_f, dim=0)
    pi_a = torch.softmax(th_a, dim=1)
    acc = float(sum(pi_f[f] * pi_a[f][0] for f in range(3)))
    valid = float(pi_f[0] + pi_f[1])
    return acc, valid


# ------------------------------------------------------- gate world (#384
# design at #384's budget, transplanted onto the #389 factorized world)
STATES = 64           # prompt states per gate batch (pooling unit)
N_BUDGET = 8          # headline budget: prefix draws per state
N_LOW = 4             # half-budget probe (mean-level claims only)
REPS = 8              # replicate gate evaluations per seed


def _gate_world(seed):
    """STATES jittered copies of the #389 student + teacher targets."""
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
    """Prefix-conditioned answer target qCond(a | f), per form.

    Valid forms: the prefix-entailed (correct) answer under
    every privilege (#389 plant). Sloppy form: the stated
    answer. Unprivileged: the weak target at every form."""
    if arm == "unpriv":
        return np.tile(state["qcu"], (3, 1))
    qc = np.tile(state["qac"], (3, 1))
    qc[2] = _stated(state, arm)
    return qc


def _ref_vec(state, arm=None):
    """SFT answer-head direction for one state.

    arm=None: the GOLD reference (correct stated answer),
    fixed across arms -- #384's e_S analogue. Otherwise
    the teacher-relative direction (that arm's stated
    answer), for the fork contrast."""
    qa = state["qac"] if arm is None else _stated(state, arm)
    v = np.zeros((3, 3))
    for f in range(3):
        v[f] = state["q_f"][f] * (qa - state["pi_a"][f])
    return v


def _exact_vec(state, arm):
    """Exact expected OPSD answer-head update for one state."""
    qc = _cond(state, arm)
    v = np.zeros((3, 3))
    for f in range(3):
        v[f] = state["pi_f"][f] * (qc[f] - state["pi_a"][f])
    return v


def _cosv(a, b):
    a = a.ravel()
    b = b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _gate_estimates(states, arm, n, seed):
    """REPS paired sampled reads of BOTH gate variants, one draw set.

    One prefix-draw batch per replicate (n draws per state);
    the caller passes each arm the same seed, so every arm
    credits the SAME draws (paired, as in #384), and within a
    replicate the SAME pooled sampled update vector is read
    against both references -- the gold SFT direction and the
    teacher-relative (own stated answer) SFT direction. The
    two variants differ ONLY in the reference vector.
    Returns (gold_vals, rel_vals)."""
    rng = np.random.default_rng(7000 + seed)
    draws = [[rng.choice(3, size=n, p=st["pi_f"]) for st in states]
             for _ in range(REPS)]
    ref = np.mean([_ref_vec(st) for st in states], axis=0)
    refr = np.mean([_ref_vec(st, arm) for st in states], axis=0)
    gold_vals, rel_vals = [], []
    for rep in range(REPS):
        g = np.zeros((3, 3))
        for st, dr in zip(states, draws[rep]):
            qc = _cond(st, arm)
            gh = np.zeros((3, 3))
            for fi in dr:
                gh[int(fi)] += qc[int(fi)] - st["pi_a"][int(fi)]
            g += gh / n
        g = g / len(states)
        gold_vals.append(_cosv(g, ref))
        rel_vals.append(_cosv(g, refr))
    return gold_vals, rel_vals


@functools.lru_cache(maxsize=1)
def _sweep():
    rows = []
    for seed in SEEDS:
        # bridge A: #384 single-state exact cosines
        bpi, bc_u, bc_p = _bridge384_world(seed)
        bpi_t = _t(bpi)
        g_sft_b = torch.eye(4, dtype=torch.float64)[1] - bpi_t
        # training legs: #389 sweep + SFT legs for shuffled/unpriv
        pi_f0, q_f, qac, qaw, qas, qfu, qcu, _qfs = _world389(seed)
        oc, _ = _train(pi_f0, q_f, qac, qac, "opsd")
        ow, _ = _train(pi_f0, q_f, qaw, qac, "opsd")
        sc, _ = _train(pi_f0, q_f, qac, qac, "sft")
        sw, _ = _train(pi_f0, q_f, qaw, qac, "sft")
        ua, _ = _train(pi_f0, qfu, qcu, qcu, "opsd", cond_all=qcu)
        us, _ = _train(pi_f0, qfu, qcu, qcu, "sft")
        sa, _ = _train(pi_f0, q_f, qas, qac, "opsd")
        ss, _ = _train(pi_f0, q_f, qas, qac, "sft")
        # gate legs
        states = _gate_world(seed)
        ref = np.mean([_ref_vec(st) for st in states], axis=0)
        gate = {}
        for arm in ARMS:
            ex = _cosv(np.mean([_exact_vec(st, arm) for st in states],
                               axis=0), ref)
            refr = np.mean([_ref_vec(st, arm) for st in states], axis=0)
            rel = _cosv(np.mean([_exact_vec(st, arm) for st in states],
                                axis=0), refr)
            est, rel_est = _gate_estimates(states, arm, N_BUDGET, seed)
            est4, rel_est4 = _gate_estimates(states, arm, N_LOW, seed)
            gate[arm] = dict(
                exact=ex, rel=rel,
                est=est, rel_est=rel_est,
                est4=est4, rel_est4=rel_est4)
        rows.append(dict(
            seed=seed,
            bridge_cos_u=_cos(_opd_grad(bpi_t, _t(bc_u)), g_sft_b),
            bridge_cos_p=_cos(_opd_grad(bpi_t, _t(bc_p)), g_sft_b),
            opsd_c=oc, opsd_w=ow, sft_c=sc, sft_w=sw,
            unpriv_opsd=ua, unpriv_sft=us, shuf_opsd=sa, shuf_sft=ss,
            gate=gate))
    return rows


def _mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def _gate_mean(rows, arm, key="est"):
    return float(np.mean([v for r in rows for v in r["gate"][arm][key]]))


# ------------------------------------------------------------------ tests
def _rel_mean(rows, arm, key="rel_est"):
    return float(np.mean([v for r in rows for v in r["gate"][arm][key]]))


def test_bridge384_exact_cosines_reproduce():
    _empf_recipe()
    rows = _sweep()
    # #384 reported means: +0.418 unprivileged, -0.351 privileged
    assert abs(_mean(rows, "bridge_cos_u") - 0.418) <= 0.02
    assert abs(_mean(rows, "bridge_cos_p") - (-0.351)) <= 0.02
    for r in rows:
        assert r["bridge_cos_p"] < 0.0 < r["bridge_cos_u"]
        assert r["bridge_cos_u"] - r["bridge_cos_p"] >= 0.45


def test_bridge389_gaps_reproduce_in_training_legs():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # #389 demonstrated: OPSD gap <= 0.057/seed, SFT >= 0.731/seed
        assert r["opsd_c"] - r["opsd_w"] <= 0.06
        assert r["sft_c"] - r["sft_w"] >= 0.70
    assert _mean(rows, "opsd_c") - _mean(rows, "opsd_w") <= 0.06
    assert _mean(rows, "sft_c") - _mean(rows, "sft_w") >= 0.72


def test_bridge396_gold_reads_reproduce():
    _empf_recipe()
    rows = _sweep()
    # #396 gold-referenced sampled pooled means, +-0.03
    for arm, want in (("correct", 0.799), ("unpriv", 0.798),
                      ("incorrect", 0.676), ("shuffled", 0.836)):
        assert abs(_gate_mean(rows, arm) - want) <= 0.03
    # #396 teacher-relative EXACT pooled reads, +-0.03
    rel_ex = {arm: float(np.mean([r["gate"][arm]["rel"] for r in rows]))
              for arm in ARMS}
    assert abs(rel_ex["incorrect"] - (-0.280)) <= 0.03
    assert abs(rel_ex["shuffled"] - (-0.831)) <= 0.03


def test_false_block_incorrect_arm_on_identical_draws():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        gold = r["gate"]["incorrect"]["est"]
        rel = r["gate"]["incorrect"]["rel_est"]
        # gold passes, teacher-relative blocks -- every replicate
        assert min(gold) >= 0.55
        assert max(rel) <= -0.20
        assert float(np.mean(gold)) >= 0.60
        assert float(np.mean(rel)) <= -0.24
        # the fork gap on identical draws
        assert float(np.mean(gold)) - float(np.mean(rel)) >= 0.85
        # sampled tracks exact on BOTH variants
        assert abs(r["gate"]["incorrect"]["exact"]
                   - float(np.mean(gold))) <= 0.03
        assert abs(r["gate"]["incorrect"]["rel"]
                   - float(np.mean(rel))) <= 0.03
    assert _gate_mean(rows, "incorrect") >= 0.60
    assert _rel_mean(rows, "incorrect") <= -0.24


def test_usability_ground_truth_incorrect_arm():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # the blocked teacher is usable on-policy (#389 / #396 legs)
        assert r["opsd_w"] >= 0.75
        assert r["sft_w"] <= 0.12
        assert r["opsd_w"] - r["sft_w"] >= 0.60
    assert _mean(rows, "opsd_w") >= _mean(rows, "sft_w") + 0.60


def test_no_false_block_correct_arm():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        gold = r["gate"]["correct"]["est"]
        rel = r["gate"]["correct"]["rel_est"]
        # positive under the teacher-relative variant, every rep
        assert min(rel) > 0.0
        assert float(np.mean(rel)) >= 0.75
        # references coincide for this arm: reads identical
        for gv, rv in zip(gold, rel):
            assert abs(gv - rv) <= 0.002
    assert _rel_mean(rows, "correct") >= 0.75


def test_unprivileged_variants_agree_positive():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        gold = r["gate"]["unpriv"]["est"]
        rel = r["gate"]["unpriv"]["rel_est"]
        # measured: weakness alone does not trigger the fork
        assert min(gold) > 0.0
        assert min(rel) > 0.0
        assert abs(float(np.mean(gold))
                   - float(np.mean(rel))) <= 0.01
    assert _gate_mean(rows, "unpriv") >= 0.75
    assert _rel_mean(rows, "unpriv") >= 0.75


def test_shuffled_fork_is_larger():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        gold_s = float(np.mean(r["gate"]["shuffled"]["est"]))
        rel_s = float(np.mean(r["gate"]["shuffled"]["rel_est"]))
        gold_i = float(np.mean(r["gate"]["incorrect"]["est"]))
        rel_i = float(np.mean(r["gate"]["incorrect"]["rel_est"]))
        assert max(r["gate"]["shuffled"]["rel_est"]) < 0.0
        assert gold_s >= 0.80
        assert rel_s <= -0.75
        # heterogeneous wrongness forks at least as wide
        assert (gold_s - rel_s) >= (gold_i - rel_i)
    assert _rel_mean(rows, "shuffled") <= -0.75


def test_half_budget_fork_mean_level_only():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        # at n=4 the fork holds at the replicate-MEAN level for
        # the incorrect arm; band claims are NOT made at n=4
        assert float(np.mean(r["gate"]["incorrect"]["est4"])) > 0.0
        assert float(np.mean(r["gate"]["incorrect"]["rel_est4"])) < 0.0
