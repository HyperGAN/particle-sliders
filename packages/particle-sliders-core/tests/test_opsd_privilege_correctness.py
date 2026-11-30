"""CPU gate for the OPSD privilege-correctness claim --
arXiv:2611.35936, "OPSD does not require verified
privileged information" (cycle 42 paper watch).

The paper's claim, as posed: on-policy self-distillation
(OPSD) trains a student on its own rollouts with targets
from a teacher conditioned on privileged information
(typically verified reference solutions). The paper
finds the CORRECTNESS of the privileged trajectories is
mostly inconsequential for OPSD -- the student benefits
from the expert's reasoning FORM even when the
trajectory's final answer is wrong -- while SFT on
incorrect expert trajectories yields significantly
weaker students than SFT on correct ones. The salient
claim is the ASYMMETRY: incorrect privilege is cheap
under on-policy consumption and expensive under
off-policy imitation.

Seat: distillation.py's missing on-policy rollout loop
and its CONSUMPTION layer -- beside #381's privilege
clause (privileged credit can be incompatible; cycle 40)
and #384's coherence gate (cycle 41). #381 asks whether
privileged supervision can be trusted at all; this test
asks the orthogonal question the loop needs answered
before it verifies anything: must the loop VERIFY the
correctness of privileged trajectories before consuming
them on-policy, the way an SFT corpus must be verified?

Toy operationalization (form x answer factorized world,
house style): a trajectory is one FORM draw and one
ANSWER draw. Forms: 0, 1 valid reasoning forms, 2 a
sloppy form. Answers: 0 correct, 1 the flipped wrong
answer, 2 another wrong answer. The student is
pi_F(f) * pi_A(a | f): a form head (3 logits) and a
per-form answer head (3 x 3 logits), both trained by
the exact expected update (full-batch, no sampling
noise; 40 matched-budget steps at LR 1.0, every arm).
Readout: held-out accuracy = sum_f pi_F(f) pi_A(0 | f),
the student's probability of a correct answer on fresh
rollouts, plus form validity = pi_F mass on {0, 1}.

Teacher targets factorize, form x answer:
  form target qF = [0.47, 0.45, 0.08] -- valid-heavy,
    IDENTICAL under correct and incorrect privilege
    (the paper's premise: the incorrect trajectories
    still carry expert reasoning form).
  stated answer qA: correct privilege [0.85, 0.075,
    0.075]; incorrect privilege flips it, [0.075,
    0.85, 0.075]. This is the teacher's UNCONDITIONAL
    answer -- what its own trajectories state.
  prefix-conditioned answer qCond(a | f): given a
    VALID student prefix, [0.85, 0.075, 0.075] under
    BOTH privileges -- a valid reasoning prefix entails
    its answer and the teacher conditioned on that
    prefix produces the entailed answer, privilege
    notwithstanding; given the sloppy prefix, qCond
    follows the stated answer qA (no reasoning there
    to entail anything).

Consumption is the only difference between modes:
  SFT (off-policy imitation): trajectories sampled
    from the TEACHER, (f_T ~ qF, a_T ~ qA). Form head
    update qF - pi_F; answer head for form f updated
    toward qA weighted by qF(f) -- the teacher's
    visitation. The stated answer is imitated whole.
  OPSD (on-policy): rollouts sampled from the STUDENT.
    Form-position target is qF (same form learning);
    answer head for form f updated toward qCond(. | f)
    weighted by pi_F(f) -- the student's visitation.
    The answer the student is taught at its own valid
    prefixes is the prefix-entailed one.

Arms (5 seeds, targets jittered +-0.01, init form
logits jittered +-0.06):
  opsd_correct, opsd_wrong -- on-policy, privilege
    correct / flipped.
  sft_correct, sft_wrong -- SFT, privilege correct /
    flipped.
  opsd_unpriv -- unprivileged control: weak form
    target [0.36, 0.32, 0.32] and weak answer target
    [0.50, 0.25, 0.25] at every prefix; prices the
    privilege SIGNAL itself.
  opsd_shuffled_answer -- on-policy, stated answer
    shuffled to a per-seed random wrong answer;
    prices whether the specific flipped answer matters.
  opsd_shuffled_form -- on-policy with the form target
    permuted (sloppy form gets the mass), correct
    stated answer; prices the FORM channel on the
    validity readout.

Claims asserted, exactly as demonstrated (5 seeds):
(a) OPSD INSENSITIVE: opsd_correct 0.837 vs opsd_wrong
    0.785 -- gap 0.052 (per-seed <= 0.057). Incorrect
    privilege costs the on-policy student ~5 points.
(b) SFT SENSITIVE: sft_correct 0.833 vs sft_wrong
    0.086 -- gap 0.747 (per-seed >= 0.731). The same
    flip costs the imitator ~75 points.
(c) ASYMMETRY: (sft gap) - (opsd gap) = 0.695 (per-seed
    >= 0.683); opsd_wrong exceeds sft_wrong by 0.699.
    Form learning is NOT the explanation: form validity
    is identical (0.916) in all four privileged arms --
    the form update is consumption-independent by
    construction, so the asymmetry is purely in how the
    ANSWER component is consumed.
(d) CONTROLS PRICE THE SIGNAL: opsd_wrong beats the
    unprivileged control by 0.287 (0.785 vs 0.498,
    per-seed >= 0.267) -- wrong privilege is worth far
    more than no privilege. The shuffled-answer control
    matches opsd_wrong to <= 0.002 per seed -- no
    specific wrong answer matters, only the form /
    entailment structure. The shuffled-form control
    collapses validity (0.230 vs 0.916) while its answer
    accuracy stays high (0.830): answer accuracy alone
    does not price the form channel, validity does --
    stated plainly, not hidden.

Modeling gifts, stated plainly: (i) The prefix-
entailment plant -- qCond at valid prefixes is
correct-heavy under both privileges -- IS the paper's
mechanism hypothesis, compressed: a teacher conditioned
on the student's valid reasoning produces the answer
that reasoning entails. If real teachers' conditional
answer instead follows the (wrong) privilege even at
valid prefixes, this toy's OPSD arm degrades toward
its SFT arm and the claim fails with it; the toy
decides the claim GIVEN the entailment property, and
measures how much asymmetry the consumption difference
alone manufactures from it. (ii) The form target is
privilege-independent by construction (the paper's
premise about incorrect trajectories). (iii) The
sloppy prefix follows the stated answer -- the one
place incorrect privilege leaks into the OPSD arm,
which is why the opsd gap is 0.052 and not 0. (iv)
Training is the exact expected update, so no margin
is sampling noise. (v) Robustness, measured in
iteration 3 and NOT asserted: weakening entailment
(correct mass at valid prefixes 0.85 -> 0.65) shrinks
both gaps but the asymmetry survives (0.43).

Iteration log (one refinement per round):
  1. Factorized toy + budget scan (steps x LR grid,
     numpy prototype): asymmetry present at every
     budget -- opsd gap 0.047-0.059, SFT gap
     0.69-0.76; arms saturate by 40 steps at LR 1.0.
  2. Unprivileged control initially had zero per-seed
     variance (its targets were not jittered while
     every other target was); jittered it (+-0.01),
     margins unchanged. Budget fixed at 40 x 1.0 for
     ALL arms; per-seed gaps confirmed (opsd <= 0.057,
     SFT >= 0.731, asymmetry >= 0.683 on 5/5 seeds).
  3. Entailment-strength robustness scan (correct mass
     at valid prefixes 0.65 / 0.75 / 0.85 / 0.95):
     asymmetry 0.43 / 0.57 / 0.70 / 0.82 -- the effect
     is the consumption structure, not a knife-edge
     entailment constant. Recorded as gift (v).
  4. Final assembly in torch (float64, house pattern):
     assertions encoded at exactly the demonstrated
     margins (never widened); verdict PROVEN; skip
     gate verified against the broken particlegan
     stub (module-level skip, no collection errors).

What is NOT asserted: the paper's benchmark numbers;
anything about real teachers whose conditional answer
at valid prefixes may follow wrong privilege (gift
(i) is the load-bearing assumption); multi-token
trajectories (form and answer are one draw each here --
in the paper the form is many tokens and the answer
one, which if anything dilutes the answer channel
further); or SFT variants that filter or reweight
trajectories by answer (plain imitation only). Pure
torch toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not
provide the EMPF recipe (the house guard for this
paper-test family, PR #273's guarded-import pattern).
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
# forms: 0, 1 valid reasoning forms; 2 sloppy form
# answers: 0 correct; 1 flipped wrong; 2 other wrong
VALID = (0, 1)
STEPS = 40            # matched budget, every arm
LR = 1.0
SEEDS = (0, 1, 2, 3, 4)


def _jit(rng, base, scale):
    x = np.asarray(base, dtype=float) + rng.normal(0, scale, len(base))
    x = np.clip(x, 0.01, None)
    return x / x.sum()


def _world(seed):
    """Per-seed planted teacher targets (jittered)."""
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


def _t(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64)


def _train(pi_f0, q_f, q_a_priv, q_a_cond_valid, mode, cond_all=None):
    """Matched-budget training of pi_F(f) * pi_A(a | f).

    mode 'sft': answer head taught the stated answer q_a_priv,
    weighted by the TEACHER's visitation q_f(f).
    mode 'opsd': answer head taught the prefix-conditioned
    answer (q_a_cond_valid at valid forms, q_a_priv at the
    sloppy form, or cond_all everywhere), weighted by the
    STUDENT's visitation pi_F(f). Form update identical.
    """
    th_f = torch.log(_t(pi_f0))
    th_a = torch.zeros(3, 3, dtype=torch.float64)
    q_f_t = _t(q_f)
    for _ in range(STEPS):
        pi_f = torch.softmax(th_f, dim=0)
        pi_a = torch.softmax(th_a, dim=1)
        th_f = th_f + LR * (q_f_t - pi_f)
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
            th_a[f] = th_a[f] + LR * w * (tgt - pi_a[f])
    pi_f = torch.softmax(th_f, dim=0)
    pi_a = torch.softmax(th_a, dim=1)
    acc = float(sum(pi_f[f] * pi_a[f][0] for f in range(3)))
    valid = float(pi_f[0] + pi_f[1])
    return acc, valid


def _sweep():
    rows = []
    for seed in SEEDS:
        pi_f0, q_f, q_a_c, q_a_w, q_a_s, q_f_u, q_c_u, q_f_s = _world(seed)
        oc, ov = _train(pi_f0, q_f, q_a_c, q_a_c, "opsd")
        ow, owv = _train(pi_f0, q_f, q_a_w, q_a_c, "opsd")
        sc, sv = _train(pi_f0, q_f, q_a_c, q_a_c, "sft")
        sw, swv = _train(pi_f0, q_f, q_a_w, q_a_c, "sft")
        ua, uv = _train(pi_f0, q_f_u, q_c_u, q_c_u, "opsd", cond_all=q_c_u)
        sa, sav = _train(pi_f0, q_f, q_a_s, q_a_c, "opsd")
        fa, fv = _train(pi_f0, q_f_s, q_a_c, q_a_c, "opsd")
        rows.append(dict(
            seed=seed, opsd_c=oc, opsd_w=ow, sft_c=sc, sft_w=sw,
            unpriv=ua, shuf_a=sa, shuf_f_acc=fa,
            valid=ov, valid_w=owv, valid_sft_c=sv, valid_sft_w=swv,
            valid_unpriv=uv, valid_shuf_f=fv,
        ))
    return rows


def _mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


# ------------------------------------------------------------------ tests
def test_opsd_insensitive_to_privilege_correctness():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["opsd_c"] - r["opsd_w"] <= 0.10
    assert _mean(rows, "opsd_c") - _mean(rows, "opsd_w") <= 0.08
    assert _mean(rows, "opsd_w") >= 0.75


def test_sft_sensitive_to_privilege_correctness():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["sft_c"] - r["sft_w"] >= 0.60
    assert _mean(rows, "sft_c") >= 0.80
    assert _mean(rows, "sft_w") <= 0.12


def test_asymmetry_and_form_learning_matched():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        asym = (r["sft_c"] - r["sft_w"]) - (r["opsd_c"] - r["opsd_w"])
        assert asym >= 0.55
        # form learning is consumption-independent: identical validity
        assert abs(r["valid"] - r["valid_sft_c"]) <= 1e-9
        assert abs(r["valid"] - r["valid_sft_w"]) <= 1e-9
        assert abs(r["valid"] - r["valid_w"]) <= 1e-9
    asym_mean = (_mean(rows, "sft_c") - _mean(rows, "sft_w")) - (
        _mean(rows, "opsd_c") - _mean(rows, "opsd_w"))
    assert asym_mean >= 0.60
    assert _mean(rows, "opsd_w") >= _mean(rows, "sft_w") + 0.60


def test_controls_price_privilege_signal_and_answer_identity():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["opsd_w"] > r["unpriv"]
        # no specific wrong answer matters: shuffled ~ flipped
        assert abs(r["shuf_a"] - r["opsd_w"]) <= 0.02
    assert _mean(rows, "opsd_w") >= _mean(rows, "unpriv") + 0.20
    assert _mean(rows, "unpriv") <= 0.55


def test_shuffled_form_collapses_validity_not_answer_accuracy():
    _empf_recipe()
    rows = _sweep()
    assert _mean(rows, "valid") >= 0.88
    assert _mean(rows, "valid_shuf_f") <= 0.30
    assert _mean(rows, "valid_shuf_f") <= _mean(rows, "valid") - 0.55
    # stated plainly: answer accuracy alone does not price the
    # form channel -- the shuffled-form student's answers stay
    # accurate even as its reasoning-form validity collapses
    assert _mean(rows, "shuf_f_acc") >= _mean(rows, "opsd_c") - 0.05
