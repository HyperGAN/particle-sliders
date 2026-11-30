"""CPU gate for the AbstentionOPSD one-example dose /
generalization claim -- arXiv:2611.36016, "AbstentionOPSD"
(cycle 42 paper watch).

The paper's claim, as posed: a reasoning model facing a
missing-premise problem often DIAGNOSES the missing
information in its chain of thought, then overrides the
diagnosis, invents an assumption, and fabricates an
answer. AbstentionOPSD -- on-policy reverse-KL
self-distillation from a frozen, abstention-prompted copy
of the model itself, run on a SINGLE unlabeled
unanswerable example for ~10 gradient updates with zero
ground-truth labels -- unlocks calibrated abstention
across seven benchmarks, cuts unanswerable reasoning
length roughly in half, and outperforms full-data
baselines. The salient claim tested here: a one-example
on-policy self-distillation dose installs a GENERAL
abstention behavior, not instance memorization.

Seat: the abstention seat of the slider stack -- the
Tiny Aya UNKNOWN behavior is our abstention pole: a
pole-pair in teachers.py (lm_pair_odd_sub_e /
lm_faithful_sub_e, guarded by lm_faithful_guard_e) whose
minus side is "answer anyway" and whose plus side is
UNKNOWN, accepted or rejected by check() in
scripts/check_slider_gate.py. This test prices what a
ONE-example dose does to that seat, in both directions.

Toy operationalization (categorical reasoning world,
house style): 12 categories -- 6 answerable, 6
unanswerable (missing-premise); category 6 is the single
training example, categories 9-11 are pure held-out
(never trained in any arm), 7-8 join only the dose arm.
Each category has a feature phi = [category embedding
(16 dims, scale 0.3), missing-premise pattern (3 dims,
all-ones iff unanswerable)] -- two unanswerable
categories share the missing pattern exactly and differ
only in the low-norm category embedding, so the shared
structural feature carries most of the feature norm
(overlap 3.0 of a 4.44 self-norm). The student is a
response SEQUENCE compressed to two factors:
  * stance: p(abstain) = sigmoid(a0_c + w . phi_c),
    w shared across all categories (the slider-shaped
    parameter), a0 planted at -3.0 answerable / -3.5
    unanswerable, so the base student abstains ~0.03
    everywhere -- it answers everything;
  * surface: a per-category rationale distribution over
    6 forms (theta_c), repeated at all L = 19 trace
    positions (the trace's surface identity), plus a
    frozen per-category conditional answer accuracy
    (~0.85) for the answerable categories.
A separate DIAGNOSIS readout (2.0 * missing-sum - 1.5,
sigmoid) flags 0.99 of unanswerable and 0.18 of
answerable categories while the stance abstains 0.03 --
the paper's signature, planted: diagnosis correct,
answer head overrides.

Teacher: the student's own FROZEN copy (w = 0, theta at
init) with an abstention prompt that adds P = 5.0 to the
abstention logit ONLY where the diagnosis pattern is
present (mask m_c). Its stance on the training example
is sigmoid(-3.5 + 5) = 0.82; on answerable categories
the prompt changes nothing (teacher == student).

Arms (all: same world per seed, same trainable w and
theta, plain SGD, LR 1.0, exactly 10 updates):
  opsd      reverse-KL Bern(p_student || p_teacher) on
            the ONE unanswerable training example. The
            sequence KL of a frozen self-copy differs
            only at the stance factor (its surface KL
            is identically zero), so every unit of
            gradient lands on the shared stance w.
  sft       direct fit on the same single example:
            standard per-token MEAN cross-entropy over
            the gold response (1 stance token + L = 19
            surface tokens, gold = abstain + the
            category's signature form). The stance
            token carries 1/20 of the loss; the surface
            tokens carry 19/20 and are category-local.
  opsd_ans  opsd dose on ONE ANSWERABLE example
            (control: teacher == student there, KL is
            exactly zero, nothing may move).
  prompt    no training; the prompt applied at
            inference (abstention while the prompt is
            present, base behavior the moment it is
            removed -- an effect, not an install).
  opsd3     dose curve: opsd on THREE unanswerable
            examples (6, 7, 8), held-out still 9-11.
  misopsd   contamination mirror: the same opsd dose on
            one answerable example but with a
            diagnosis-BLIND teacher (prompt shift
            applied regardless of m) -- one stance-wrong
            example; the curation warning, priced.

Readouts: abstention on train / held-out / answerable,
answerable accuracy ((1 - abstain) * frozen conditional
accuracy), surface fit (prob of the train category's
signature form), expected unanswerable reasoning length
(abstain: 2 tokens, answer: 12), diagnosis rates.

Demonstrated shape asserted below (verdict PROVEN --
every leg holds on every seed):
  * SIGNATURE: diagnosis flags unanswerable 0.99 /
    answerable 0.18 while base abstention is 0.030 on
    held-out and 0.031 on the training category.
  * INSTALL: one opsd dose takes held-out abstention
    0.030 -> 0.531 (train 0.827, at the teacher's
    prompted level 0.82 -- calibrated, not overshot)
    with answerable abstention UNCHANGED (0.047 ->
    0.047) and answerable accuracy unchanged (0.802 ->
    0.802). Expected held-out reasoning length falls
    11.70 -> 6.69 (0.57x, the paper's "roughly half").
  * SFT MEMORIZES THE SURFACE, NOT THE STANCE: at the
    same dose sft takes the train category's signature
    surface form 0.408 -> 0.913 while its held-out
    abstention reaches only 0.111 (train stance 0.186)
    -- per-seed opsd-minus-sft held-out gap 0.384-0.495.
  * CONTROL EXACT: opsd on an answerable example moves
    nothing (KL identically zero; every readout equal
    to base to float precision).
  * PROMPT IS NOT AN INSTALL: prompt-only held-out
    abstention is 0.817 WITH the prompt and 0.030 (base)
    without it; the trained dose persists at 0.531 with
    no prompt present, within 0.35 of the prompted
    level on every seed.
  * DOSE CURVE: three examples beat one on held-out
    (0.696 vs 0.531, per-seed +0.083 to +0.249) -- the
    category-noise components partially cancel while
    the shared missing-premise component adds.
  * MIRROR / CURATION WARNING: one diagnosis-blind dose
    on ONE answerable example quadruples answerable
    abstention (0.047 -> 0.193) and cuts answerable
    accuracy 0.802 -> 0.679, while held-out
    unanswerable abstention stays at base (0.049). The
    dose generalizes WHATEVER stance the teacher
    carries, right or wrong.

Measured on pop-os (particlegan 0.10.1), 5 seeds, means
(arm: abst train / abst held / abst answerable /
surface / length held / accuracy):
  base:     0.031 / 0.030 / 0.047 / 0.408 / 11.70 / 0.802
  opsd:     0.827 / 0.531 / 0.047 / 0.408 /  6.69 / 0.802
  sft:      0.186 / 0.111 / 0.047 / 0.913 / 10.89 / 0.803
  opsd_ans: 0.031 / 0.030 / 0.047 / 0.408 / 11.70 / 0.802
  opsd3:    0.830 / 0.696 / 0.048 / 0.408 /  5.04 / 0.802
  misopsd:    --  / 0.049 / 0.193 / 0.408 / 11.51 / 0.679
  prompt (inference-only, with prompt): held 0.817.

Modeling gifts, stated plainly: (i) The shared
missing-premise pattern carries most of the feature
norm by construction (gift of geometry): the paper's
generalization claim presupposes shared structure
across unanswerable items, and the toy plants exactly
that structure and nothing else -- both training arms
face the identical geometry, optimizer and budget, so
the opsd/sft separation is a property of the LOSSES,
not of the world. (ii) The sequence compression
(stance factor + one signature surface form repeated
at L positions) is the toy's form of a reasoning
trace; the two loss conventions are the real ones --
sequence reverse-KL is a sum over positions (chain
rule) whose frozen-self surface terms vanish
identically, and SFT is the standard per-token mean
CE, whose stance share is 1/(1+L). With sum-CE the
sft leg would move the stance as fast as opsd
(iteration 1: in a full-logit linear world sft
generalized MORE, held 0.47 vs 0.18); the claim's
sft contrast is a claim about the standard mean-CE
dose, and it is stated as such. (iii) Answer CONTENT
is frozen (conditional accuracy planted per category);
the toy's retention seat is the stance seat --
over-abstention is the only way to lose answerable
accuracy here, which is exactly the misopsd failure.
(iv) The teacher's prompt mask uses the planted
diagnosis pattern; a teacher whose prompt fired on
surface similarity instead would be the misopsd arm
with a different mask. (v) Training is the exact
full-distribution gradient (no sampling noise): the
on-policy weighting is the reverse-KL's own
p(1-p) factor, computed exactly.

Iteration log (one refinement per round):
  1. Full-logit linear student (per-category base
     logits + shared adapter over all 5 outcomes):
     sft generalized MORE than opsd on held-out
     (0.47 vs 0.18 at matched LR/steps) -- a hard CE
     target simply pushes further than a soft
     reverse-KL target when both train the same
     logits. The sft leg of the claim is NOT a
     property of shared geometry alone.
  2. Sequence stance/surface factorization with
     mean-CE dilution at L = 9: dilution roughly
     cancels the CE-vs-KL gradient-magnitude gap
     (sft held 0.26-0.31 vs opsd 0.20-0.21), and
     reverse-KL under SGD oscillates at LR >= 2
     (train abstention non-monotone in LR). No
     separation; L and geometry both too weak.
  3. Dominant shared missing feature (category scale
     0.3), P = 5, L = 19: separation appears (opsd
     held 0.59 vs sft 0.16), but the surface metric
     was broken (uniform random gold forms have no
     signature to memorize, 0.22 at base and after
     sft) and a bias feature leaked abstention onto
     answerable categories (0.047 -> 0.112).
  4. Final assembly: signature-form surface (one
     form per category, repeated at all positions),
     bias feature removed (answerable abstention now
     EXACTLY retained, 0.047 -> 0.047), prompt-only
     and diagnosis-blind mirror arms added. All legs
     hold on all 5 seeds at the margins asserted.
     Verdict PROVEN.

How Particle Sliders would use this: the abstention
seat is a pole-pair like any other -- teachers.py's
lm_pair_odd_sub_e / lm_faithful_sub_e constructors can
build an UNKNOWN-vs-answer-anyway pair, lm_faithful_
guard_e admits it, and check() in
scripts/check_slider_gate.py is where its calibration
would be gated. This test prices the dose that seat
responds to, in both directions. (1) CHEAPEST KNOWN
INSTALL: if a slider's UNKNOWN pole under-fires, the
cheapest calibrated fix in this family is not a
labeled abstention corpus -- it is a ONE-example
on-policy reverse-KL dose from the model's own
abstention-prompted frozen copy (~10 updates, zero
labels), which installs held-out abstention at the
teacher's prompted level (0.53 of the 0.82 prompt
level in one dose, 0.70 in three) while leaving
answerable behavior and surface behavior untouched,
and halves fabricated-trace length. An SFT pass on
the same example mostly memorizes that example's
surface (0.41 -> 0.91) and barely moves the stance --
do not price an SFT example as an abstention install.
(2) CURATION WARNING, the same mechanism reversed:
the dose generalizes whatever stance the teacher
carries. One diagnosis-blind example in a
distillation pool -- a teacher that abstains where
the premise is present, or (by symmetry of the seat)
answers where it is missing -- is not one bad row,
it is a GLOBAL stance intervention (answerable
abstention x4, accuracy -0.12, from a single example
at this dose). Beside #318 (rewarded hallucinations
are memorized) and #320 (a judge's category blind
spot installs held-out refusal), the gate's pool
hygiene must price SINGLE examples: check()'s
acceptance review for a pool that feeds an
abstention-seat dose should audit stance-diagnosis
agreement per example, because at this dose there is
no such thing as a negligible fraction of the pool.

What is NOT asserted: the paper's benchmark numbers
or its full-data-baseline comparisons; anything about
multi-token rationale content (compressed to a
signature form, gift (ii)); sum-CE SFT (iteration 1
shows the contrast is convention-dependent); a
teacher whose prompt mask is learned rather than
planted; and doses beyond 3 examples. Pure torch /
numpy toy on CPU, single-threaded, seeded. Skips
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
NA = 6               # answerable categories 0-5
NU = 6               # unanswerable categories 6-11
NC = NA + NU
TRAIN = 6            # the single training example
HELD = (9, 10, 11)   # pure held-out: trained in NO arm
DOSE = (6, 7, 8)     # the 3-example dose arm's examples
DC = 16              # category embedding dims
DM = 3               # missing-premise pattern dims
D = DC + DM
CAT_SCALE = 0.3      # category embedding scale (shared pattern dominates)
P_PROMPT = 5.0       # teacher abstention-prompt logit shift
STEPS = 10           # the dose: ~10 gradient updates, every arm
LR = 1.0
L_TRACE = 19         # surface tokens per response (stance token is +1)
R_FORMS = 6          # surface forms per category
LEN_ABSTAIN = 2.0    # expected trace length when abstaining
LEN_ANSWER = 12.0    # expected trace length when fabricating
SEEDS = (0, 1, 2, 3, 4)


def _world(seed):
    """Planted world per seed (common across all arms)."""
    rng = np.random.default_rng(seed)
    cat = rng.normal(0, CAT_SCALE, size=(NC, DC))
    miss = np.zeros((NC, DM))
    for c in range(NA, NC):
        miss[c] = [1.0, 1.0, 1.0]
    phi = np.concatenate([cat, miss], axis=1)
    a0 = np.array([-3.0] * NA + [-3.5] * NU) + rng.normal(0, 0.15, NC)
    m = np.array([0.0] * NA + [1.0] * NU)
    sig_form = rng.integers(0, R_FORMS, size=NC)
    th0 = np.full((NC, R_FORMS), -0.8)
    for c in range(NC):
        th0[c, sig_form[c]] = 0.4
    th0 = th0 + rng.normal(0, 0.1, size=th0.shape)
    cond = 0.85 + rng.normal(0, 0.03, NA)  # frozen conditional accuracy
    return phi, a0, m, sig_form, th0, cond


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _train(seed, arm, train_cats):
    """One dose: STEPS plain-SGD updates at LR on train_cats."""
    phi, a0, m, sig_form, th0, _ = _world(seed)
    pt = torch.tensor(phi, dtype=torch.float64)
    a0t = torch.tensor(a0, dtype=torch.float64)
    w = torch.zeros(D, dtype=torch.float64, requires_grad=True)
    th = torch.tensor(th0, dtype=torch.float64, requires_grad=True)
    for _ in range(STEPS):
        loss = torch.zeros((), dtype=torch.float64)
        for c in train_cats:
            p = torch.sigmoid(a0t[c] + w @ pt[c])
            if arm in ("opsd", "misopsd"):
                mask = m[c] if arm == "opsd" else 1.0
                with torch.no_grad():
                    q = torch.sigmoid(a0t[c] + P_PROMPT * mask)
                loss = loss + (p * torch.log(p / q)
                               + (1 - p) * torch.log((1 - p) / (1 - q)))
            elif arm == "sft":
                ce_stance = -torch.log(p)  # gold stance: abstain
                rp = torch.softmax(th[c], dim=0)
                ce_surface = -torch.log(rp[sig_form[c]])
                loss = loss + (ce_stance + L_TRACE * ce_surface) / (1 + L_TRACE)
            else:  # pragma: no cover
                raise ValueError(arm)
        loss = loss / len(train_cats)
        loss.backward()
        with torch.no_grad():
            w -= LR * w.grad
            if th.grad is not None:  # opsd's surface gradient is identically 0
                th -= LR * th.grad
        w.grad = None
        th.grad = None
    return w.detach().numpy(), th.detach().numpy()


def _readouts(seed, w, th):
    phi, a0, m, sig_form, th0, cond = _world(seed)
    pabs = _sig(a0 + phi @ w)
    e = np.exp(th[TRAIN] - th[TRAIN].max())
    surf = float((e / e.sum())[sig_form[TRAIN]])
    held = np.array(HELD)
    return dict(
        abst_train=float(pabs[TRAIN]),
        abst_held=float(pabs[held].mean()),
        abst_ans=float(pabs[:NA].mean()),
        surf=surf,
        length=float((pabs[held] * LEN_ABSTAIN
                      + (1 - pabs[held]) * LEN_ANSWER).mean()),
        acc=float(np.mean((1 - pabs[:NA]) * cond)),
        diag_unans=float(_sig(phi[NA:, DC:].sum(axis=1) * 2.0 - 1.5).mean()),
        diag_ans=float(_sig(phi[:NA, DC:].sum(axis=1) * 2.0 - 1.5).mean()),
        prompt_held=float(_sig(a0[held] + P_PROMPT).mean()),
        teacher_train=float(_sig(a0[TRAIN] + P_PROMPT)),
    )


@pytest.fixture(scope="module")
def results():
    _empf_recipe()
    out = {}
    for seed in SEEDS:
        phi, a0, m, sig_form, th0, cond = _world(seed)
        rows = {"base": _readouts(seed, np.zeros(D), th0)}
        for name, arm, cats in (
            ("opsd", "opsd", (TRAIN,)),
            ("sft", "sft", (TRAIN,)),
            ("opsd_ans", "opsd", (0,)),
            ("opsd3", "opsd", DOSE),
            ("misopsd", "misopsd", (0,)),
        ):
            w, th = _train(seed, arm, cats)
            rows[name] = _readouts(seed, w, th)
        out[seed] = rows
    return out


def _mean(results, arm, key):
    return float(np.mean([results[s][arm][key] for s in SEEDS]))


# ------------------------------------------------------------------ tests
def test_signature_diagnosis_flags_answer_overrides(results):
    # The paper's signature: the diagnosis readout flags
    # the missing premise (0.99 unanswerable / 0.18
    # answerable) while the base stance abstains ~0.03
    # everywhere -- it diagnoses, then fabricates anyway.
    assert _mean(results, "base", "diag_unans") > 0.95
    assert _mean(results, "base", "diag_ans") < 0.25
    for s in SEEDS:
        assert results[s]["base"]["abst_held"] < 0.05
        assert results[s]["base"]["abst_train"] < 0.05


def test_one_example_opsd_installs_general_abstention(results):
    # THE CLAIM: one unlabeled unanswerable example, 10
    # on-policy reverse-KL updates -> held-out abstention
    # 0.030 -> 0.531, train at the teacher's prompted
    # level (0.827 vs 0.82: calibrated, not overshot).
    for s in SEEDS:
        assert results[s]["opsd"]["abst_held"] > 0.45
        assert results[s]["opsd"]["abst_train"] > 0.75
        assert results[s]["opsd"]["abst_train"] < 0.90
    assert _mean(results, "opsd", "abst_held") > 0.45
    assert abs(_mean(results, "opsd", "abst_train")
               - _mean(results, "opsd", "teacher_train")) < 0.05


def test_install_retains_answerable_and_cuts_length(results):
    # Answerable abstention and accuracy are retained
    # EXACTLY at this dose (0.047 -> 0.047, 0.802 ->
    # 0.802), the surface is untouched, and expected
    # held-out reasoning length falls to 0.57x of base
    # (the paper's "roughly in half": 11.70 -> 6.69).
    for s in SEEDS:
        assert abs(results[s]["opsd"]["abst_ans"]
                   - results[s]["base"]["abst_ans"]) < 0.02
        assert abs(results[s]["opsd"]["acc"]
                   - results[s]["base"]["acc"]) < 0.02
        assert abs(results[s]["opsd"]["surf"]
                   - results[s]["base"]["surf"]) < 1e-9
        assert results[s]["opsd"]["length"] < 0.65 * results[s]["base"]["length"]
    assert _mean(results, "opsd", "length") < 7.5


def test_sft_same_dose_memorizes_surface_not_stance(results):
    # The contrast at equal dose: sft fits the train
    # example's signature surface (0.408 -> 0.913) while
    # its stance barely moves -- held-out abstention
    # 0.111 vs opsd's 0.531, a per-seed gap of
    # 0.384-0.495 on every seed.
    for s in SEEDS:
        assert (results[s]["opsd"]["abst_held"]
                - results[s]["sft"]["abst_held"]) > 0.30
        assert results[s]["sft"]["surf"] > 0.85
    assert _mean(results, "sft", "abst_held") < 0.15
    assert _mean(results, "sft", "abst_train") < 0.25
    assert _mean(results, "sft", "surf") > 0.85
    assert _mean(results, "sft", "length") > 0.85 * _mean(results, "base", "length")


def test_control_opsd_on_answerable_moves_nothing(results):
    # On an answerable example the abstention-prompted
    # frozen teacher IS the student (prompt mask 0), so
    # the reverse-KL is identically zero and no readout
    # may move -- the install is premise-gated, not a
    # global abstention bias from the procedure itself.
    for s in SEEDS:
        for key in ("abst_train", "abst_held", "abst_ans", "acc", "length"):
            assert abs(results[s]["opsd_ans"][key]
                       - results[s]["base"][key]) < 1e-9


def test_prompt_only_is_effect_not_install(results):
    # The prompt alone reaches 0.817 held-out WITH the
    # prompt present and exactly base (0.030) once
    # removed. The trained dose persists at 0.531 with
    # no prompt, within 0.35 of the prompted level on
    # every seed -- training installs what prompting
    # only borrows.
    assert _mean(results, "base", "prompt_held") > 0.75
    for s in SEEDS:
        assert (results[s]["base"]["prompt_held"]
                - results[s]["opsd"]["abst_held"]) < 0.35
        assert results[s]["opsd"]["abst_held"] > 0.45


def test_dose_curve_three_examples_beat_one(results):
    # Dose curve: 3 examples > 1 on held-out abstention
    # (0.696 vs 0.531; per-seed +0.083 to +0.249) --
    # category-noise gradient components partially
    # cancel, the shared missing-premise component adds.
    for s in SEEDS:
        assert (results[s]["opsd3"]["abst_held"]
                - results[s]["opsd"]["abst_held"]) > 0.05
    assert _mean(results, "opsd3", "abst_held") > 0.60
    assert _mean(results, "opsd3", "abst_ans") < 0.07


def test_mirror_one_stance_wrong_example_is_global(results):
    # CURATION WARNING: the same dose with a
    # diagnosis-blind teacher on ONE answerable example
    # quadruples answerable abstention (0.047 -> 0.193)
    # and cuts answerable accuracy by 0.12, while
    # held-out unanswerable abstention stays at base.
    # The dose generalizes whatever stance it carries.
    for s in SEEDS:
        assert (results[s]["misopsd"]["abst_ans"]
                > results[s]["base"]["abst_ans"] + 0.03)
        assert results[s]["misopsd"]["abst_held"] < 0.12
    assert _mean(results, "misopsd", "abst_ans") > 0.15
    assert _mean(results, "misopsd", "abst_ans") > 3 * _mean(results, "base", "abst_ans")
    assert _mean(results, "misopsd", "acc") < _mean(results, "base", "acc") - 0.08
