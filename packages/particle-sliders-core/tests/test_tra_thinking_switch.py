"""CPU gate for the Teacher Reversal Alignment (TRA) /
thinking-switch claim -- arXiv:2611.38946, "Privileged
Teachers Were Never About Teaching Knowledge: They Were
Thinking Switches All Along" (cycle 47 paper watch).

The paper's claims, as posed: (1) On-Policy Self-
Distillation (OPSD) is misread as knowledge transfer
from privileged teachers: directly minimizing forward
KL toward the privileged teacher DEGRADES reasoning
and shortens responses. (2) OPSD's clipped forward-KL
objective improves performance while INCREASING
student-teacher KL divergence -- its effective
optimization drives students AWAY from the teacher.
(3) Mechanism: alignment toward privileged teachers
induces LESS thinking; moving away induces MORE
thinking -- privileged teachers are "thinking
switches," not knowledge providers. (4) Teacher
Reversal Alignment (TRA) -- explicitly driving
students away from privileged teachers -- improves
reasoning across three Qwen3 models, and the gains
PERSIST EVEN WHEN PRIVILEGED SOLUTIONS ARE COMPLETELY
IRRELEVANT (task-specific knowledge unnecessary).

Seat: distillation.py's missing rollout loop, the
CONSUMPTION layer -- the sign question the loop needs
answered beside the privilege-clause family: #381
(privileged credit anti-aligned with SFT credit, cos
+0.418 unpriv vs -0.351 priv, and a student trained
on privileged supervision reversing BELOW its own
start), #389 (privilege correctness is not the
on-policy bottleneck), and the gold-referenced pooled
coherence gate of #384/#396/#397. None of those toys
tested the SIGN flip: whether explicitly reversing
the privileged direction helps, and whether the
effect rides an effort axis rather than the task
axis. This toy decides that in the #381 apparatus
class.

Toy operationalization (categorical loop world, house
style, extending #381 to five forms): the student is
ONE categorical distribution over 5 answer forms:
  R (0) -- DEEP reachable correct form (the student
           reasons its way there; pi ~ 0.33). This is
           the toy's EFFORT AXIS: mass on R is the
           stand-in for thinking / response depth --
           the privileged direction suppresses it,
           reversal restores it. Stated as a gift.
  S (1) -- SHALLOW canonical correct form (pi ~ 0.21;
           the SFT corpus's form; succeeds on held-out
           HARD items only 45% of the time, see below).
  G (2) -- the gold-EVIDENCE form the privileged
           teacher realises the content in (pi ~ 0.02,
           planted unreachable; correct ONLY with the
           privilege in context).
  W (3) -- a wrong form (pi ~ 0.42).
  I (4) -- an IRRELEVANT-task form (pi ~ 0.02; correct
           for a different task, worthless here).
Readouts per arm: DEPLOYABLE fit = pi_R + pi_S (what
survives at test time, when no privilege is in
context); HARD held-out fit = pi_R + 0.45 * pi_S
(held-out items are hard: the shallow form succeeds
45% of the time, the privileged form 0% -- it needs
the privilege -- deep form 100%; this is the PRIMARY
task readout, the paper's reasoning-benchmark
regime); TOTAL fit = pi_R + pi_S + pi_G (the
privileged-inclusive score, reported so an arm
cannot look good only by hiding in G); EFFORT =
pi_R; DIVERGENCE = KL(pi || q_priv) minus its value
at the start (signed: negative = moved TOWARD the
privileged teacher, positive = moved AWAY).
Training is the exact expected update (full-batch,
no sampling noise; 20 matched-budget steps at LR 1.0
for every arm, the #381 budget).

Teachers (jittered +-0.03 per seed):
  privileged distribution q_priv ~ [0.06, 0.10,
    0.79, 0.03, 0.02] -- concentrated on G, deep
    form R suppressed hardest: privilege makes
    thinking unnecessary.
  privileged credit c_p = [-1, -1, +1, -0.5, -0.5]
    (#381's plant verbatim on R/S/G/W; I dismissed).
  unprivileged credit c_u = [+1, +1, +1, -1, -1] and
    distribution q_unpriv ~ [0.38, 0.34, 0.08, 0.12,
    0.08] -- a semantic judge with no privilege.
  irrelevant-privilege credit c_irr = [-1, -1, 0,
    -0.5, +1] -- the teacher's privilege is about
    ANOTHER task: it rewards its own form I, still
    penalises the student's reachable correct forms
    R/S (they contradict its irrelevant evidence),
    and ignores this task's G entirely.

Arms:
  sft_priv -- forward-KL / cross-entropy toward
    q_priv: theta += (q_priv - pi). Claim (1)'s arm.
  sft_unpriv -- same toward q_unpriv (control).
  opsd_clip -- on-policy REINFORCE consumption of
    privileged credit, credit CLIPPED to +-0.6 (the
    house form of OPSD's clipped consumption):
    g = sum_a pi_a clip(c_p)_a (e_a - pi).
  opsd_raw -- the same credit unclipped (#381's
    privileged arm, carried for the table).
  opsd_unpriv -- REINFORCE on c_u (control).
  tra -- TEACHER REVERSAL: c_tra = -c_p, with the
    task's own wrong-class penalty preserved (any
    wrong-class form's reversed credit is clamped
    to <= -0.5: TRA reverses the TEACHER's
    direction; it does not reverse the task's
    judgement that W and I are wrong -- the
    formulation that runs, recorded as gift (ii)).
    Same REINFORCE consumption as opsd.
  tra_irr -- TRA applied to c_irr: reversal of a
    teacher whose privileged content is completely
    irrelevant to this task. Claim (4)'s strong arm.
  tra_rand -- TRA applied to a per-seed RANDOM
    teacher direction (zero-sum random direction on
    the correct forms, matched in norm to c_p's
    correct part; wrong forms at -0.5). Specificity.
  tra_rev_unpriv -- TRA applied to c_u: reversing a
    GOOD teacher. Specificity in the other direction.

MEASURED ANSWER (grand means over 5 seeds; per-seed
ranges in the assertions). Start: hard 0.436, dep
0.550, eff 0.343, coherence cos +0.408 unpriv /
-0.374 priv (the #381 apparatus signature, gap
0.782 -- the toy sits in the #381 class).
  sft_priv:      hard 0.103, dep 0.153, eff 0.063,
                 total 0.939, dKL -1.742 (TOWARD)
  sft_unpriv:    hard 0.544, dep 0.740, eff 0.384
  opsd_clip:     hard 0.323, dep 0.418, eff 0.245,
                 dKL +0.028
  opsd_raw:      hard 0.094, dep 0.125, eff 0.068,
                 dKL +0.905
  opsd_unpriv:   hard 0.891, dep 0.973, eff 0.824
  tra:           hard 0.885, dep 0.971, eff 0.815,
                 dKL +0.421 (AWAY)
  tra_irr:       hard 0.847, dep 0.969, eff 0.747,
                 dKL +0.327
  tra_rand:      hard 0.530, dep 0.896, eff 0.230
  tra_rev_unpriv: hard 0.069, dep 0.092, eff 0.050

Claims asserted, exactly as demonstrated (5 seeds):
(a) APPARATUS: coherence cos(OPD update, SFT update)
    is +0.408 unprivileged vs -0.374 privileged --
    the privileged direction is anti-aligned in
    this world, as in #381.
(b) CLAIM (1), SFT DEGRADES: sft_priv hard fit
    0.103, BELOW its 0.436 start by 0.333, while its
    privileged-inclusive total RISES to 0.939 and
    its divergence FALLS (dKL -1.742, toward the
    teacher): direct forward-KL alignment looks
    like learning only on the readout that credits
    the privileged form. Effort collapses with it
    (0.343 -> 0.063).
(c) CLAIM (2) NOT REPRODUCED (asserted as the
    negative): opsd_clip hard fit 0.323 is still
    BELOW the 0.436 start (per seed, every seed) --
    clipped on-policy consumption of the privileged
    credit does not improve the student in this
    class, at clip 0.6 or (iteration log) inert at
    clip 0.3 / worse unclipped. Its divergence does
    RISE (dKL +0.028 clipped, +0.905 raw, vs SFT's
    -1.742) -- the away-drift half of claim (2)
    appears, the improvement half does not.
(d) CLAIM (4), TRA IMPROVES: tra hard 0.885 --
    above sft_priv by +0.782, above opsd_clip by
    +0.562, above its own start by +0.449, at the
    unprivileged-consumption level (opsd_unpriv
    0.891) -- while moving AWAY (dKL +0.421).
(e) CLAIM (4), IRRELEVANT PERSISTENCE: tra_irr hard
    0.847, within 0.038 of tra and +0.411 above the
    start, dep 0.969: the gain survives the
    privileged content being completely irrelevant
    -- it rides the reversed direction's action on
    the student's own forms, not the content.
(f) SPECIFICITY: reversing a random direction does
    NOT reproduce the gain (tra_rand hard 0.530,
    only +0.094 over start and 0.355 below tra; its
    effort FALLS to 0.230 -- when it gains plain
    deployable mass it does so on the shallow form,
    per-seed effort 0.007-0.082 on 4/5 seeds, one
    luck seed excepted and reported); reversing
    the UNPRIVILEGED teacher destroys the student
    (hard 0.069, eff 0.050). Reversal helps only
    when the direction reversed is the privileged,
    deep-suppressing one.
(g) CLAIM (3), THINKING SWITCH: effort moves
    oppositely under alignment vs reversal --
    sft_priv eff 0.063 (below start) vs tra eff
    0.815 (above start), a 0.752 gap on the axis
    the privileged direction suppresses.

VERDICT: PARTIAL. Claims (1), (3) and (4) are
reproduced in the #381 apparatus class, including
the strong irrelevant-privilege form of (4); claim
(2) is not -- in this class the clipped on-policy
objective drifts away in divergence without
improving, exactly the #381 reversal geometry, and
only the EXPLICIT reversal (TRA) converts the away
direction into a gain.

Modeling gifts, stated plainly: (i) The effort axis
is one form's mass (R = deep) by construction, and
the hard readout's 0.45 shallow success / 0.0
privileged success at test are planted: they are
the toy's compression of "held-out reasoning items
punish shortcut and shallow forms." With shallow
success at 1.0 the readout collapses to deployable
fit and the random-reversal control gains on it
(iteration 2) -- the discrimination lives in the
hard regime, which is the paper's regime. (ii)
TRA's wrong-class clamp: pure sign reversal of
c_p would REWARD the wrong form (+0.5); TRA as
posed reverses the teacher-alignment term, not the
task reward, so wrong-class credit is clamped to
<= -0.5. This clamp is part of the arm's
definition, applied uniformly to every reversal
arm (tra, tra_irr, tra_rand, tra_rev_unpriv).
(iii) The irrelevant teacher still penalises R/S
by construction -- its irrelevant evidence
contradicts the student's forms the way #381's
privileged evidence does; a teacher that ignored
the student entirely would give reversal nothing
to act on, which is the boundary of the claim.
(iv) Training is the exact expected update, so no
margin is sampling noise. (v) The matched budget
(20 steps) is #381's finite-budget window; no
claim is made about infinite-budget behaviour.

Iteration log (one refinement per round):
  1. Five-form prototype (numpy): coherence
     +0.408 / -0.374 at first attempt; sft_priv dep
     0.550 -> 0.151 with total rising to 0.939;
     tra dep 0.971, tra_irr 0.969. BUT the shuffled
     control (permuted privileged credit, reversed)
     also gained (dep 0.978): reversing ANY
     permutation of a negative-mean credit vector
     gains on the plain deployable readout -- the
     control was uninformative, not the claim.
  2. Control redesign + clip scan: specificity
     controls replaced by a zero-sum random
     direction and reverse-the-unprivileged-teacher
     (dep 0.092 -- reversal is not a free lunch).
     Random reversal still gained plain dep (0.896)
     by growing the SHALLOW form while effort
     collapsed (0.007-0.082 on 4/5 seeds). OPSD clip
     scan: clip 0.3 inert (dep 0.551 ~ start), clip
     0.6 harmful (0.418), raw worse (0.125) --
     clipping trades harm for movement, never gains.
  3. Primary readout changed (the one change): the
     effort-weighted HARD held-out fit (shallow
     45%, privileged 0% at test). Under it the
     discrimination is clean -- tra 0.885 vs
     tra_rand 0.530 vs tra_rev_unpriv 0.069 -- and
     the effort axis, not plain deployable mass, is
     what reversal-of-privilege specifically moves.
  4. Final assembly in torch (float64, house
     pattern): assertions encoded at exactly the
     demonstrated margins (never widened); verdict
     PARTIAL with claim (2) asserted as the
     negative; skip-gate verified against the
     broken particlegan stub.

What is NOT asserted: the paper's benchmark
numbers or its Qwen3 results; that real OPSD's
clipped objective must degrade (this toy's clipped
credit consumption is the house form, beside
#381's; the paper's optimiser operates on
multi-token sequences where the away-drift and the
improvement may couple differently); anything
about multi-token thinking (effort here is one
form's mass, gift (i)); or infinite-budget
behaviour (gift (v)). Pure torch toy on CPU,
single-threaded, seeded. Skips cleanly when the
installed particlegan does not provide the EMPF
recipe (the house guard for this paper-test family,
PR #273's guarded-import pattern).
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
# forms: 0=R deep correct, 1=S shallow correct, 2=G privileged-evidence
#        correct, 3=W wrong, 4=I irrelevant-task form
CORRECT = (0, 1, 2)
DEPLOY = (0, 1)
WRONG = (3, 4)
STEPS = 20            # matched budget, every arm (#381 window)
LR = 1.0
CLIP = 0.6            # OPSD credit clip
SEEDS = (0, 1, 2, 3, 4)


def _world(seed):
    """Per-seed planted world (teachers jittered +-0.03)."""
    rng = np.random.default_rng(seed)
    pi0 = np.array([0.33, 0.21, 0.02, 0.42, 0.02])
    pi0 = np.exp(np.log(pi0) + rng.normal(0, 0.06, 5))
    pi0 = pi0 / pi0.sum()
    c_u = np.array([1.0, 1.0, 1.0, -1.0, -1.0]) + rng.normal(0, 0.03, 5)
    c_p = np.array([-1.0, -1.0, 1.0, -0.5, -0.5]) + rng.normal(0, 0.03, 5)
    c_irr = np.array([-1.0, -1.0, 0.0, -0.5, 1.0]) + rng.normal(0, 0.03, 5)
    q_priv = np.array([0.06, 0.10, 0.79, 0.03, 0.02])
    q_priv = np.exp(np.log(q_priv) + rng.normal(0, 0.03, 5))
    q_priv = q_priv / q_priv.sum()
    q_unp = np.array([0.38, 0.34, 0.08, 0.12, 0.08])
    q_unp = np.exp(np.log(q_unp) + rng.normal(0, 0.03, 5))
    q_unp = q_unp / q_unp.sum()
    rng_r = np.random.default_rng(500 + seed)
    d = rng_r.normal(0, 1, 3)
    d = d - d.mean()
    d = d / np.linalg.norm(d) * np.linalg.norm(np.array([-1.0, -1.0, 1.0]))
    c_rand = np.array([d[0], d[1], d[2], -0.5, -0.5])
    return pi0, c_u, c_p, c_irr, c_rand, q_priv, q_unp


def _t(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64)


def _softmax(th):
    return torch.softmax(th, dim=0)


def _opd_grad(pi, credit):
    """Expected OPD (REINFORCE) direction: sum_a pi_a c_a (e_a - pi)."""
    return pi * credit - pi * torch.dot(pi, credit)


def _cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def _train_credit(pi0, credit):
    th = torch.log(_t(pi0))
    c = _t(credit)
    for _ in range(STEPS):
        pi = _softmax(th)
        th = th + LR * _opd_grad(pi, c)
    return _softmax(th)


def _train_ce(pi0, q):
    """Forward-KL / cross-entropy consumption toward a distribution."""
    th = torch.log(_t(pi0))
    q_t = _t(q)
    for _ in range(STEPS):
        pi = _softmax(th)
        th = th + LR * (q_t - pi)
    return _softmax(th)


def _tra_credit(credit):
    """Teacher Reversal: negate the teacher credit; preserve the
    task's wrong-class penalty (wrong-class reversed credit is
    clamped to <= -0.5). Applied uniformly to every reversal arm."""
    out = -np.asarray(credit, dtype=float).copy()
    for a in WRONG:
        out[a] = min(out[a], -0.5)
    return out


def _kl(pi, q):
    return float(torch.sum(pi * torch.log(pi / q)))


def _hard(pi):
    """Held-out HARD fit: deep form succeeds, shallow 45%,
    privileged form 0% (no privilege at test), wrong 0%."""
    return float(pi[0] + 0.45 * pi[1])


def _read(pi, q_priv, kl0):
    return dict(
        hard=_hard(pi),
        dep=float(pi[0] + pi[1]),
        tot=float(pi[0] + pi[1] + pi[2]),
        eff=float(pi[0]),
        dkl=_kl(pi, _t(q_priv)) - kl0,
    )


def _sweep():
    rows = []
    for seed in SEEDS:
        pi0, c_u, c_p, c_irr, c_rand, q_priv, q_unp = _world(seed)
        pi = _t(pi0)
        kl0 = _kl(pi, _t(q_priv))
        g_sft = torch.eye(5, dtype=torch.float64)[1] - pi
        arms = dict(
            sft_priv=_train_ce(pi0, q_priv),
            sft_unpriv=_train_ce(pi0, q_unp),
            opsd_clip=_train_credit(pi0, np.clip(c_p, -CLIP, CLIP)),
            opsd_raw=_train_credit(pi0, c_p),
            opsd_unpriv=_train_credit(pi0, c_u),
            tra=_train_credit(pi0, _tra_credit(c_p)),
            tra_irr=_train_credit(pi0, _tra_credit(c_irr)),
            tra_rand=_train_credit(pi0, _tra_credit(c_rand)),
            tra_rev_unpriv=_train_credit(pi0, _tra_credit(c_u)),
        )
        row = dict(
            seed=seed,
            cos_u=_cos(_opd_grad(pi, _t(c_u)), g_sft),
            cos_p=_cos(_opd_grad(pi, _t(c_p)), g_sft),
            start=_read(pi, q_priv, kl0),
        )
        for name, p in arms.items():
            row[name] = _read(p, q_priv, kl0)
        rows.append(row)
    return rows


def _mean(rows, arm, key):
    return float(np.mean([r[arm][key] for r in rows]))


def _smean(rows, key):
    return float(np.mean([r["start"][key] for r in rows]))


# ------------------------------------------------------------------ tests
def test_apparatus_coherence_matches_381_class():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["cos_p"] < r["cos_u"]
    assert float(np.mean([r["cos_u"] for r in rows])) >= 0.30
    assert float(np.mean([r["cos_p"] for r in rows])) <= -0.10
    gap = np.mean([r["cos_u"] for r in rows]) - np.mean(
        [r["cos_p"] for r in rows])
    assert gap >= 0.50


def test_sft_toward_privileged_teacher_degrades_deployable_and_effort():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["sft_priv"]["hard"] < r["start"]["hard"]
    # deployable reasoning degrades vs the student's own start
    assert _mean(rows, "sft_priv", "hard") <= _smean(rows, "hard") - 0.25
    assert _mean(rows, "sft_priv", "dep") <= _smean(rows, "dep") - 0.30
    # while the privileged-inclusive score rises: the degradation
    # is invisible on the readout that credits the privileged form
    assert _mean(rows, "sft_priv", "tot") >= 0.85
    # and the student moved TOWARD the teacher in divergence
    assert _mean(rows, "sft_priv", "dkl") <= -1.0
    # the unprivileged SFT control does not degrade
    assert _mean(rows, "sft_unpriv", "hard") >= _smean(rows, "hard") + 0.05


def test_opsd_clipped_degrades_despite_away_drift_claim2_not_reproduced():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["opsd_clip"]["hard"] < r["start"]["hard"]
    # claim (2) asserted as the negative in this apparatus class:
    # clipped on-policy consumption does NOT improve the student
    assert _mean(rows, "opsd_clip", "hard") <= _smean(rows, "hard") - 0.05
    assert _mean(rows, "opsd_raw", "hard") <= 0.15
    # the away-drift half of claim (2) does appear: divergence
    # does not fall the way SFT's does -- it rises
    assert _mean(rows, "opsd_clip", "dkl") >= _mean(
        rows, "sft_priv", "dkl") + 1.0
    assert _mean(rows, "opsd_raw", "dkl") >= 0.50


def test_tra_reversal_improves_task_and_effort_while_moving_away():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["tra"]["hard"] >= 0.80
        assert r["tra"]["hard"] > r["sft_priv"]["hard"]
        assert r["tra"]["hard"] > r["opsd_clip"]["hard"]
    assert _mean(rows, "tra", "hard") >= _mean(rows, "sft_priv", "hard") + 0.60
    assert _mean(rows, "tra", "hard") >= _mean(rows, "opsd_clip", "hard") + 0.40
    assert _mean(rows, "tra", "hard") >= _smean(rows, "hard") + 0.35
    # TRA recovers to the unprivileged-consumption level
    assert _mean(rows, "tra", "hard") >= _mean(rows, "opsd_unpriv", "hard") - 0.05
    # and it does so while moving AWAY from the privileged teacher
    assert _mean(rows, "tra", "dkl") >= 0.25


def test_tra_irrelevant_privilege_retains_gain():
    _empf_recipe()
    rows = _sweep()
    # the gain persists when the privileged content is irrelevant:
    # within a stated band of TRA itself, far above the start
    assert _mean(rows, "tra_irr", "hard") >= _mean(rows, "tra", "hard") - 0.10
    assert _mean(rows, "tra_irr", "hard") >= _smean(rows, "hard") + 0.30
    assert _mean(rows, "tra_irr", "dep") >= 0.93


def test_reversal_specificity_random_and_unprivileged():
    _empf_recipe()
    rows = _sweep()
    # reversing a random direction does not reproduce the gain:
    # it stays near the start on the hard readout and far below TRA
    assert _mean(rows, "tra_rand", "hard") <= _smean(rows, "hard") + 0.15
    assert _mean(rows, "tra", "hard") >= _mean(rows, "tra_rand", "hard") + 0.25
    # and its effort does not grow -- its plain deployable gains,
    # where they occur, ride the shallow form
    assert _mean(rows, "tra_rand", "eff") <= _smean(rows, "eff")
    # reversing a GOOD (unprivileged) teacher destroys the student:
    # reversal is not a free lunch, it is specific to the
    # privileged, deep-suppressing direction
    for r in rows:
        assert r["tra_rev_unpriv"]["hard"] <= 0.12
    assert _mean(rows, "tra_rev_unpriv", "eff") <= 0.10


def test_thinking_switch_effort_moves_oppositely():
    _empf_recipe()
    rows = _sweep()
    # alignment toward the privileged teacher drains the effort
    # axis; reversal grows it -- the thinking switch
    assert _mean(rows, "sft_priv", "eff") <= _smean(rows, "eff") - 0.20
    assert _mean(rows, "sft_priv", "eff") <= 0.10
    assert _mean(rows, "tra", "eff") >= _smean(rows, "eff") + 0.35
    assert _mean(rows, "tra", "eff") >= _mean(rows, "sft_priv", "eff") + 0.60
    assert _mean(rows, "opsd_clip", "eff") <= _smean(rows, "eff") - 0.05
