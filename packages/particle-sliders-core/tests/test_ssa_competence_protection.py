"""CPU gate for the SSA claim of "Student Decisions Also Matter
in On-Policy Distillation" (arXiv:2612.01081): plain on-policy
distillation (OPD) degrades competence the student already has --
on cases the student already solves, teacher pressure at tokens
where the teacher assigns LOWER probability than the student
drags the student into errors. Selective Self-Anchoring (SSA)
identifies trajectories where the student is already correct,
localizes tokens where teacher prob < student prob, and applies
resistance proportional to the teacher-student divergence at
those positions, reducing teacher learning pressure there. The
paper reports SSA reduces loss of existing capability while
acquiring more new knowledge than baselines across
teacher-student size pairs on math reasoning (its abstract's
claim; this toy tests the mechanism, not the paper's numbers).

Toy operationalization, smallest faithful form. A per-position
categorical world in the lane's #281/#290 spirit: 80 independent
positions, each with a correct token in V = 6 classes and fixed
student / teacher categorical distributions; the student is a
per-position logit table trained by gradient steps on the
soft-target cross-entropy toward the teacher (gradient
p_student - p_teacher per position), the per-position form of
OPD's KL-toward-teacher pressure.

  * 40 STUDENT-COMPETENT positions: the student's argmax is the
    correct token (prob 0.62-0.82, jittered per position); the
    teacher DISAGREES -- its prob on the correct token is lower
    (0.12-0.28) and it favours a wrong token (0.55-0.72). These
    are exactly the paper's danger positions: student correct,
    teacher prob below student prob on the student's token.
  * 40 STUDENT-DEFICIENT positions: the student is wrong (prob
    0.06-0.16 on the correct token, favouring a wrong token);
    the teacher is right (0.64-0.82 on the correct token).

Arms, at the same step count, lr and initialization:

  (1) PLAIN OPD: weight 1 at every position.
  (2) SSA: at each step, a position is ANCHORED when the
      student's current argmax is the correct token AND the
      teacher's prob on that token is below the student's;
      anchored positions get weight 1 - clip(BETA * TV, 0, 0.95)
      where TV is the teacher-student total-variation distance
      at that position (resistance proportional to divergence,
      the paper's rule). All other positions keep weight 1 --
      in particular deficient positions, whose divergence is
      just as large, get NO resistance: the anchor gate is
      student correctness, not divergence alone.
  (3) UNIFORM-DOWNWEIGHT control: every position gets the mean
      of the SSA arm's step-0 weights -- the same total pressure
      reduction as SSA, spread evenly. If SSA's benefit were
      merely "less training", this arm would match it.
  (4) SHUFFLED-POSITION control: the SSA step-0 weight multiset
      permuted across positions (re-drawn per step from the
      current SSA weights, seeded) -- same weights, wrong
      positions. Prices the position-specificity of the anchor.

Readouts per seed (6 seeds): competent-position hard accuracy
and mean prob on the correct token (preservation), and
deficient-position hard accuracy and mean prob on the correct
token (acquisition).

Demonstrated shape asserted below (verdict PROVEN, stated
exactly): plain OPD destroys the competent positions --
accuracy 1.000 -> 0.000 on every seed, mean correct-token prob
0.720 -> 0.237 -- while acquiring the deficient positions
(prob 0.128 -> 0.661, accuracy 1.000). SSA preserves the
competent positions (accuracy 1.000, prob 0.673, within 0.05 of
the initial 0.720) AND acquires the deficient positions at
exactly plain OPD's rate (prob 0.661, accuracy 1.000 -- the
anchor never fires there, by construction of the gate). The
uniform control, given the same total pressure reduction,
preserves barely more than plain (prob 0.335, accuracy 0.000)
and acquires strictly less than SSA (prob 0.527); the shuffled
control sits between plain and uniform (prob 0.288 / 0.590),
not near SSA.
SSA's benefit is therefore position-specific: it is WHERE the
pressure is removed, not HOW MUCH.

Measured locally and on pop-os (particlegan 0.10.1), 6 seeds
(arm: competent acc / competent prob / deficient acc /
deficient prob; initial competent prob 0.720, deficient 0.128):
  plain:    0.000 / 0.237 / 1.000 / 0.661
  ssa:      1.000 / 0.673 / 1.000 / 0.661
  uniform:  0.000 / 0.335 / 1.000 / 0.527
  shuffled: 0.000 / 0.288 / 1.000 / 0.590

Modeling gifts, stated plainly: (i) positions share no
representation -- training one position teaches nothing about
another, so the anchor's per-position accounting is exact and
SSA's deficient-position acquisition equals plain OPD's by
construction of the gate, not by a measured trade-off; in a
shared-parameter student the two readouts would interact.
(ii) Competence is identified against known ground truth (the
student's argmax vs the correct token); the paper identifies
already-correct trajectories from sampled correctness, which
is noisier. (iii) The teacher is wrong on competent positions
in exactly one planted way and right on every deficient
position; real teachers are messier on both sides. (iv) The
student is a logit table, not a routed adapter; nothing here
speaks to how an anchor term interacts with ParticleGAN
training once positions share parameters.

What is NOT asserted: the paper's exact numbers, anything
about math reasoning, language models, or teacher-student size
pairs, and any claim about noisy real-world competence labels.
Pure torch toy on CPU, single-threaded, seeded. Skips cleanly
when the installed particlegan does not provide the EMPF
recipe (the house guard for this paper-test family, PR #273's
guarded-import pattern).
"""
import random

import pytest
import torch

try:
    particlegan = pytest.importorskip("particlegan")
except Exception:  # particlegan present but its import raises
    # (any exception type: an ImportError from a failed inner
    # import, or a heavier raise -- both must skip, not error)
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
V = 6            # tokens per position
N_COMP = 40      # student-competent positions
N_DEF = 40       # student-deficient positions
N = N_COMP + N_DEF
STEPS = 25       # OPD steps, same budget every arm
LR = 0.25        # step size, same every arm
BETA = 3.0       # SSA resistance sharpness (weight floor 0.05)
SEEDS = (0, 1, 2, 3, 4, 5)


def _build_world(seed):
    """One world: (y, p_student_init, p_teacher) as tensors.

    Correct tokens and the teacher/student favourite wrong
    tokens are drawn per seed and every probability magnitude
    is jittered per position, so the seeds are genuine worlds,
    not re-labelled copies of one world.
    """
    rng = random.Random(seed)
    y = []
    ps_rows = []
    pt_rows = []
    for i in range(N):
        correct = rng.randrange(V)
        y.append(correct)

        def draw_wrong():
            w = rng.randrange(V)
            while w == correct:
                w = rng.randrange(V)
            return w

        s = [0.04] * V
        t = [0.04] * V
        if i < N_COMP:
            w = draw_wrong()
            s[correct] = rng.uniform(0.62, 0.82)
            s[w] = rng.uniform(0.08, 0.16)
            t[correct] = rng.uniform(0.12, 0.28)
            t[w] = rng.uniform(0.55, 0.72)
        else:
            w = draw_wrong()
            s[correct] = rng.uniform(0.06, 0.16)
            s[w] = rng.uniform(0.52, 0.68)
            t[correct] = rng.uniform(0.64, 0.82)
            t[w] = rng.uniform(0.06, 0.16)
        ps_rows.append([v / sum(s) for v in s])
        pt_rows.append([v / sum(t) for v in t])
    return (torch.tensor(y),
            torch.tensor(ps_rows, dtype=torch.float64),
            torch.tensor(pt_rows, dtype=torch.float64))


def _ssa_weights(ps, pt, y):
    """SSA per-position weights from current student probs.

    Anchored = student argmax is the correct token AND teacher
    prob on that token is below the student's. Resistance is
    proportional to the teacher-student TV divergence there.
    """
    idx = torch.arange(N)
    anchored = (ps.argmax(dim=1) == y) & (pt[idx, y] < ps[idx, y])
    tv = 0.5 * (ps - pt).abs().sum(dim=1)
    resist = (BETA * tv).clamp(0.0, 0.95)
    return torch.where(anchored, 1.0 - resist, torch.ones(N, dtype=torch.float64))


def _run_arm(seed, mode):
    y, ps0, pt = _build_world(seed)
    logits = ps0.log()
    shuffle_rng = random.Random(10_000 + seed)
    uniform_w = None
    for _ in range(STEPS):
        ps = torch.softmax(logits, dim=1)
        if mode == "plain":
            w = torch.ones(N, dtype=torch.float64)
        elif mode == "ssa":
            w = _ssa_weights(ps, pt, y)
        elif mode == "uniform":
            if uniform_w is None:
                uniform_w = _ssa_weights(ps, pt, y).mean()
            w = torch.full((N,), float(uniform_w), dtype=torch.float64)
        elif mode == "shuffled":
            w = _ssa_weights(ps, pt, y)
            perm = list(range(N))
            shuffle_rng.shuffle(perm)
            w = w[perm]
        else:  # pragma: no cover
            raise ValueError(mode)
        logits = logits - LR * w.unsqueeze(1) * (ps - pt)
    ps = torch.softmax(logits, dim=1)
    idx = torch.arange(N)
    acc = (ps.argmax(dim=1) == y).to(torch.float64)
    p_correct = ps[idx, y]
    init_p = ps0[idx, y]
    return {
        "comp_acc": float(acc[:N_COMP].mean()),
        "def_acc": float(acc[N_COMP:].mean()),
        "comp_p": float(p_correct[:N_COMP].mean()),
        "def_p": float(p_correct[N_COMP:].mean()),
        "init_comp_p": float(init_p[:N_COMP].mean()),
        "init_def_p": float(init_p[N_COMP:].mean()),
    }


def _all_arms():
    return {mode: [_run_arm(seed, mode) for seed in SEEDS]
            for mode in ("plain", "ssa", "uniform", "shuffled")}


# ------------------------------------------------------------------ tests
def test_ssa_competence_protection():
    _empf_recipe()
    arms = _all_arms()
    for seed_i, seed in enumerate(SEEDS):
        plain = arms["plain"][seed_i]
        ssa = arms["ssa"][seed_i]
        uniform = arms["uniform"][seed_i]
        shuffled = arms["shuffled"][seed_i]

        # The world is as planted: competent positions start
        # correct and confident, deficient positions start wrong.
        assert plain["init_comp_p"] > 0.60
        assert plain["init_def_p"] < 0.20

        # Plain OPD degrades existing competence materially:
        # every competent position flips to the teacher's error
        # and the correct-token prob collapses.
        assert plain["comp_acc"] <= 0.05, (seed, plain)
        assert plain["comp_p"] <= plain["init_comp_p"] - 0.35, (seed, plain)

        # Plain OPD does acquire the deficient positions -- the
        # pressure SSA must keep.
        assert plain["def_acc"] >= 0.95, (seed, plain)
        assert plain["def_p"] >= 0.55, (seed, plain)

        # SSA preserves competent accuracy near its initial
        # value (initial accuracy is 1.000 by construction).
        assert ssa["comp_acc"] >= 0.95, (seed, ssa)
        assert ssa["comp_p"] >= ssa["init_comp_p"] - 0.10, (seed, ssa)

        # SSA still acquires deficient positions at a rate
        # comparable to plain OPD.
        assert ssa["def_acc"] >= 0.95, (seed, ssa)
        assert ssa["def_p"] >= plain["def_p"] - 0.02, (seed, ssa, plain)

        # The benefit is position-specific, not just less
        # training: the uniform control, with the same total
        # pressure reduction, preserves far less AND acquires
        # less than SSA.
        assert ssa["comp_p"] >= uniform["comp_p"] + 0.25, (seed, ssa, uniform)
        assert uniform["comp_acc"] <= 0.05, (seed, uniform)
        assert ssa["def_p"] >= uniform["def_p"] + 0.04, (seed, ssa, uniform)

        # Same weights at the wrong positions (shuffled) fail
        # the same way the uniform control does.
        assert ssa["comp_p"] >= shuffled["comp_p"] + 0.25, (seed, ssa, shuffled)
        assert shuffled["comp_acc"] <= 0.05, (seed, shuffled)
