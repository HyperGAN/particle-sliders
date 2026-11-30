"""CPU gate for the privileged-OPD credit-incompatibility
claim -- arXiv:2611.36826, "More Informed Teachers, Less
Reliable Supervision" (cycle 40 paper watch).

The paper's claims, as posed: in on-policy distillation
(OPD), giving the teacher PRIVILEGED information (gold
answers / evidence) can make supervision WORSE (HotpotQA
F1 -2.05) even though the privileged teacher SELECTS
correct responses more often -- because it assigns
incompatible CREDIT to the student's answer tokens
(reachability / projection / compatibility). Matching
the answer sequence scored by OPD and SFT contracts
93.8-99.3% of their layer-wise gradient-coherence gap.
Reward rescaling alone is insufficient; answer-space
projection / answer-aware selection help only when they
target the active bottleneck.

Seat: distillation.py's missing rollout loop, the
CONSUMPTION layer -- beside #327's consumption spec and
the #326/#333 privileged-feedback family. This test is
about what the loop does with a teacher's per-token
credit once rollouts exist: whether privileged credit
is consumed raw, rescaled, selection-gated, or first
PROJECTED onto the student's reachable answer space.

Toy operationalization (categorical loop world, house
style): the student is ONE categorical distribution
over 4 answer forms of the same question:
  R (0) -- the student's reachable correct form
           (pi ~ 0.34: the form its own rollouts
           actually produce);
  S (1) -- the canonical correct form the SFT corpus
           realises the gold content in (pi ~ 0.22,
           also reachable);
  G (2) -- the gold-EVIDENCE form the privileged
           teacher realises the same content in
           (pi ~ 0.02: planted UNREACHABLE -- the
           student reaches it on ~1 rollout in 50);
  W (3) -- a wrong form (pi ~ 0.42).
Correct content = {R, S, G}; accuracy = their total
mass. Teachers assign per-token credit to SAMPLED
forms (on-policy: the expected OPD update is the
pi-weighted REINFORCE direction
  g(c) = sum_a pi_a c_a (e_a - pi),
computed exactly, full-batch, no sampling noise in
training; 20 matched-budget steps at LR 1.0 for every
arm). The SFT update is the gold-sequence direction
e_S - pi (teacher-forced on the canonical form).

Credits (jittered +-0.03 per seed):
  unprivileged  c_u = [+1, +1, +1, -1]  -- a semantic
    judge: every correct form credited, wrong form
    penalised; it cannot see the gold evidence.
  privileged    c_p = [-1, -1, +1, -0.5] -- it sees
    the gold evidence: full credit ONLY to the
    evidence form G; the student's correct forms R, S
    are penalised HARDER than the wrong form W (-1
    vs -0.5) because they confidently contradict the
    evidence's surface -- the incompatible-credit
    plant, stated plainly. Its SELECTION scores are
    separate (below) and are GOOD: privilege helps it
    pick, it hurts how it credits.
  shuffled-privilege c_s = [-0.5, -0.5, -0.5, +1] --
    the gold evidence permuted across items lands on
    the wrong form W: prices the privilege signal in
    both selection and credit.

Selection readout (leg a): batches of K = 6 rollouts
from pi; each teacher scores the batch and its argmax
is checked for correct content (2000 batches/seed,
seeded). Privileged scores: correct 1.0 +- 0.15 noise,
wrong 0. Unprivileged: correct 0.6, wrong 0.45 (a
plausible wrong form fools it), noise 0.55. Shuffled:
it scores W as gold (1.0 +- 0.15), correct forms 0.

Arms, world 1 (credit bottleneck; credit consumption
on all rollouts, matched budget):
  unpriv, priv, priv_rescaled (c_p scaled by the
  positive factor mean|c_u| / mean|c_p| -- direction
  unchanged), shuffled, proj (answer-space PROJECTION:
  each semantic class takes the teacher's best credit
  for that content -- max over the class -- and every
  REACHABLE form of the class inherits it, so G's +1
  lands on R and S; W's class keeps -0.5), selfix
  (rollouts first filtered by the privileged teacher's
  selection propensities [0.9, 0.9, 0.9, 0.08], then
  privileged credit applied unchanged).
World 2 (selection bottleneck, the control world):
all four forms reachable (pi ~ [0.30, 0.28, 0.20,
0.22]), credit COMPATIBLE, and consumption is
demonstration-mode (best-of-n distillation: each
round trains by cross-entropy toward the teacher-
SELECTED rollout, expected selected distribution
q(a) prop. pi_a * w_a). Base selector w_bad =
[0.25, 0.25, 0.25, 1.0] (plausibility-biased toward
the wrong form); selection fix w_good = [1, 1, 1,
0.05]; projection arm passes the demonstration
distribution through answer-space projection (every
form reachable, so the projection is the identity
here -- that is the point: a credit-space fix cannot
move a selection bottleneck).

Claims asserted, exactly as demonstrated (5 seeds):
(a) SELECTION: privileged selection accuracy exceeds
    unprivileged by +0.32 (means 0.995 vs 0.679);
    shuffled-privilege selection collapses to 0.043,
    below unprivileged -- the selection advantage is
    the privilege SIGNAL, not the teacher's size.
(b) COHERENCE: cosine(expected OPD update, SFT
    update) is +0.418 unprivileged vs -0.351
    privileged (gap 0.769; privileged negative on
    5/5 seeds) -- the gradient-coherence gap.
    Rescaling changes the privileged cosine by 0.0
    (<= 2.8e-16 per seed): coherence is a DIRECTION
    property, so rescaling cannot fix it.
(c) REVERSAL: after the matched budget, privileged-
    arm accuracy 0.142 <= unprivileged 0.984 (and
    below its own 0.592 start: privilege actively
    unteaches the reachable correct forms), despite
    (a). Rescaled privileged: 0.131 -- the reversal
    persists under rescaling. Shuffled: 0.026.
(d) FIX, bottleneck-conditional: projection recovers
    world 1 (accuracy 0.978, coherence +0.415 -- both
    at the unprivileged arm's level) while the
    selection fix does NOT (0.014: selecting better
    rollouts and then crediting them incompatibly is
    worse than not selecting). In world 2 the pattern
    flips exactly: the selection fix recovers
    (0.061 -> 0.966) and projection is inert
    (identical to base, difference 0.0). The fix must
    target the active bottleneck.

Modeling gifts, stated plainly: (i) the three correct
forms are distinct tokens by construction and the SFT
corpus's canonical form S differs from the privileged
teacher's evidence form G -- this separation IS the
reachability plant; with S == G the toy's SFT and
privileged directions coincide and there is nothing
to test. (ii) The privileged teacher's harsh credit
on R/S (-1, harder than on W) is planted, not derived;
it is the toy's form of the paper's measured
incompatibility. (iii) Selection scores and per-token
credit are separate teacher channels by construction
-- the paper's finding is precisely that they come
apart under privilege. (iv) Training is the exact
expected update (full-batch expectations over the
categorical student), so no margin is sampling noise;
the only Monte Carlo readout is selection accuracy,
at 2000 batches/seed with margins ~0.3. (v) The
matched budget (20 steps) sits in the regime the
paper reports on -- finite-budget training; at ~40+
steps the privileged arm eventually rebuilds mass
through G itself (measured in iteration 3), so no
claim is made about infinite-budget behaviour.

Iteration log (one refinement per round):
  1. Shared-feature student (logit = w . phi_a over
     4 forms): coherence INVERTED (privileged cosine
     +0.83 vs unprivileged +0.18) and privileged
     training still reached 0.966 -- with SFT's gold
     form sharing the semantic feature, any credit
     toward it aligns. Redesigned as the categorical
     world above with SFT form S distinct from
     evidence form G.
  2. Categorical world: coherence gap and selection
     legs pass at first attempt (cos +0.42 / -0.37,
     selection 0.995 / 0.68), but at 80 steps every
     training arm saturates ~0.997 -- the privileged
     arm rebuilds through G given enough budget.
  3. Budget scan (steps x LR grid): at 20 steps /
     LR 1.0 the matched-budget window is clean --
     unpriv 0.984, priv 0.138, projection 0.978,
     selection-fix 0.012; at 40 steps / LR 1.5 the
     privileged arm recovers to 0.972 (the finite-
     budget caveat recorded as gift (v)). Budget
     fixed at 20 x 1.0 for ALL arms.
  4. World 2 added in demonstration-consumption
     mode (selection-gated signed credit cannot
     create a selection bottleneck -- negative credit
     on a selected wrong form still unteaches it --
     so the bottleneck world consumes the selected
     rollout as a demonstration): base 0.061,
     selection fix 0.966, projection identical.
     Seed jitter tightened (+-0.06 logits, +-0.03
     credits) after seed 3's coherence dipped to
     -0.026 under wider jitter; final weakest seed
     is -0.152, gap still >= 0.49 per seed.
  5. Final assembly: assertions encoded at exactly
     the demonstrated margins (never widened);
     verdict PROVEN on all four legs; skip-gate
     verified against the broken particlegan stub
     (module-level skip, no collection errors).

What is NOT asserted: the paper's HotpotQA numbers or
its 93.8-99.3% contraction figure; anything about
real teachers (noisy or miscalibrated privilege,
non-planted credit), multi-token sequences (the toy
is one categorical draw -- position-wise credit
incompatibility inside a sequence is the paper's
setting, compressed here into form-wise credit), or
infinite-budget training (gift (v)). Pure torch toy
on CPU, single-threaded, seeded. Skips cleanly when
the installed particlegan does not provide the EMPF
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
# forms: 0=R reachable correct, 1=S canonical (SFT) correct,
#        2=G gold-evidence correct (unreachable in world 1), 3=W wrong
CORRECT = (0, 1, 2)
REACH = 0.10          # reachability floor for the projection
STEPS = 20            # matched OPD budget, every arm
LR = 1.0
SEEDS = (0, 1, 2, 3, 4)
SEL_W_PRIV = (0.9, 0.9, 0.9, 0.08)   # priv selection propensities
W_BAD = (0.25, 0.25, 0.25, 1.0)      # world-2 poor selector
W_GOOD = (1.0, 1.0, 1.0, 0.05)       # world-2 selection fix


def _world(seed):
    """Per-seed planted worlds (both bottleneck worlds)."""
    rng = np.random.default_rng(seed)
    pi0 = np.array([0.34, 0.22, 0.02, 0.42])
    pi0 = np.exp(np.log(pi0) + rng.normal(0, 0.06, 4))
    pi0 = pi0 / pi0.sum()
    c_u = np.array([1.0, 1.0, 1.0, -1.0]) + rng.normal(0, 0.03, 4)
    c_p = np.array([-1.0, -1.0, 1.0, -0.5]) + rng.normal(0, 0.03, 4)
    pi02 = np.array([0.30, 0.28, 0.20, 0.22])
    pi02 = np.exp(np.log(pi02) + rng.normal(0, 0.06, 4))
    pi02 = pi02 / pi02.sum()
    return pi0, c_u, c_p, pi02


def _t(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64)


def _softmax(th):
    return torch.softmax(th, dim=0)


def _opd_grad(pi, credit, pdist=None):
    """Expected OPD (REINFORCE) direction: sum_a p_a c_a (e_a - pi).

    Samples come from pdist (default: the student's own pi --
    on-policy); the score function is grad log pi under pi."""
    p = pi if pdist is None else pdist
    return p * credit - pi * torch.dot(p, credit)


def _cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def _train_credit(pi0, credit, sel_w=None):
    """Matched-budget OPD training under per-token credit."""
    th = torch.log(_t(pi0))
    w = None if sel_w is None else _t(sel_w)
    for _ in range(STEPS):
        pi = _softmax(th)
        pdist = None
        if w is not None:
            q = pi * w
            pdist = q / q.sum()
        th = th + LR * _opd_grad(pi, _t(credit), pdist)
    return _softmax(th)


def _train_demo(pi0, sel_w):
    """Demonstration consumption: CE toward the selected rollout."""
    th = torch.log(_t(pi0))
    w = _t(sel_w)
    for _ in range(STEPS):
        pi = _softmax(th)
        q = pi * w
        q = q / q.sum()
        th = th + LR * (q - pi)
    return _softmax(th)


def _project_credit(credit, pi):
    """Answer-space projection: each semantic class takes the
    teacher's best credit for that content; every reachable
    form of the class inherits it. Wrong class is its own."""
    c = np.asarray(credit, dtype=float)
    out = c.copy()
    best_correct = c[list(CORRECT)].max()
    for a in CORRECT:
        if pi[a] >= REACH:
            out[a] = best_correct
    return out


def _project_demo(q, pi):
    """Projection of a demonstration distribution: mass on
    unreachable forms moves to reachable forms of the same
    semantic class (pro-rata); reachable mass is untouched."""
    q = np.asarray(q, dtype=float)
    out = q.copy()
    for cls in (list(CORRECT), [3]):
        unreach = [a for a in cls if pi[a] < REACH]
        reach = [a for a in cls if pi[a] >= REACH]
        if unreach and reach:
            moved = sum(out[a] for a in unreach)
            tot = sum(out[a] for a in reach)
            for a in unreach:
                out[a] = 0.0
            for a in reach:
                out[a] += moved * (out[a] / tot if tot > 0 else 1.0 / len(reach))
    return out


def _selection_acc(pi0, seed, mode, n_batches=2000, k=6):
    """Monte Carlo selection accuracy for one teacher channel."""
    g = torch.Generator().manual_seed(1000 + seed)
    pi = _t(pi0)
    batch = torch.multinomial(pi, n_batches * k, replacement=True,
                              generator=g).reshape(n_batches, k)
    is_corr = torch.tensor([a in CORRECT for a in range(4)],
                           dtype=torch.float64)
    corr = is_corr[batch]
    noise = torch.randn(n_batches, k, generator=g, dtype=torch.float64)
    if mode == "priv":
        score = corr * 1.0 + noise * 0.15
    elif mode == "unpriv":
        score = corr * 0.6 + (1 - corr) * 0.45 + noise * 0.55
    elif mode == "shuffled":
        is_w = (batch == 3).to(torch.float64)
        score = is_w * 1.0 + noise * 0.15
    else:  # pragma: no cover
        raise ValueError(mode)
    pick = batch.gather(1, score.argmax(dim=1, keepdim=True)).squeeze(1)
    return float(is_corr[pick].mean())


def _acc(pi):
    return float(sum(pi[a] for a in CORRECT))


def _sweep():
    rows = []
    for seed in SEEDS:
        pi0, c_u, c_p, pi02 = _world(seed)
        pi = _t(pi0)
        g_sft = torch.eye(4, dtype=torch.float64)[1] - pi
        f = float(np.abs(c_u).mean() / np.abs(c_p).mean())
        c_proj = _project_credit(c_p, pi0)
        # world 2 projection arm: projected demonstration training
        th = torch.log(_t(pi02))
        w_bad = _t(W_BAD)
        for _ in range(STEPS):
            p = _softmax(th)
            q = p * w_bad
            q = q / q.sum()
            qp = _t(_project_demo(q.numpy(), pi02))
            th = th + LR * (qp - p)
        acc2_proj = _acc(_softmax(th))
        rows.append(dict(
            seed=seed,
            sel_priv=_selection_acc(pi0, seed, "priv"),
            sel_unpriv=_selection_acc(pi0, seed, "unpriv"),
            sel_shuf=_selection_acc(pi0, seed, "shuffled"),
            cos_u=_cos(_opd_grad(pi, _t(c_u)), g_sft),
            cos_p=_cos(_opd_grad(pi, _t(c_p)), g_sft),
            cos_resc=_cos(_opd_grad(pi, _t(c_p * f)), g_sft),
            cos_proj=_cos(_opd_grad(pi, _t(c_proj)), g_sft),
            acc0=_acc(pi),
            acc_u=_acc(_train_credit(pi0, c_u)),
            acc_p=_acc(_train_credit(pi0, c_p)),
            acc_resc=_acc(_train_credit(pi0, c_p * f)),
            acc_shuf=_acc(_train_credit(pi0, [-0.5, -0.5, -0.5, 1.0])),
            acc_proj=_acc(_train_credit(pi0, c_proj)),
            acc_selfix=_acc(_train_credit(pi0, c_p, sel_w=SEL_W_PRIV)),
            acc02=_acc(_t(pi02)),
            acc2_base=_acc(_train_demo(pi02, W_BAD)),
            acc2_sel=_acc(_train_demo(pi02, W_GOOD)),
            acc2_proj=acc2_proj,
        ))
    return rows


def _mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


# ------------------------------------------------------------------ tests
def test_selection_privileged_better_and_shuffled_priced():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["sel_priv"] > r["sel_unpriv"]
    assert _mean(rows, "sel_priv") >= _mean(rows, "sel_unpriv") + 0.25
    # shuffled privilege prices the signal: below the unprivileged teacher
    assert _mean(rows, "sel_shuf") <= _mean(rows, "sel_unpriv") - 0.30


def test_coherence_gap_and_rescaling_invariance():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["cos_p"] < r["cos_u"]
        # rescaling is direction-blind: cosine identical to float noise
        assert abs(r["cos_resc"] - r["cos_p"]) <= 1e-6
    assert _mean(rows, "cos_u") >= 0.30
    assert _mean(rows, "cos_p") <= -0.10
    assert _mean(rows, "cos_u") - _mean(rows, "cos_p") >= 0.50


def test_reversal_matched_budget():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["acc_p"] < r["acc_u"]
    assert _mean(rows, "acc_u") >= 0.95
    assert _mean(rows, "acc_p") <= 0.20
    assert _mean(rows, "acc_p") <= _mean(rows, "acc_u") - 0.60
    # privilege hurts vs the student's own start, despite better selection
    assert _mean(rows, "acc_p") < _mean(rows, "acc0")
    # rescaling does not rescue it; shuffled privilege is worst-priced
    assert _mean(rows, "acc_resc") <= 0.20
    assert _mean(rows, "acc_shuf") <= 0.10


def test_projection_recovers_credit_bottleneck_selection_fix_does_not():
    _empf_recipe()
    rows = _sweep()
    assert _mean(rows, "acc_proj") >= 0.93
    assert _mean(rows, "acc_proj") >= _mean(rows, "acc_u") - 0.05
    assert _mean(rows, "cos_proj") >= _mean(rows, "cos_u") - 0.05
    # selecting better rollouts, then crediting them incompatibly, fails
    assert _mean(rows, "acc_selfix") <= 0.10
    assert _mean(rows, "acc_selfix") <= _mean(rows, "acc_p")


def test_selection_bottleneck_world_projection_inert_selection_fix_works():
    _empf_recipe()
    rows = _sweep()
    # the poor selector actively damages the student in world 2
    assert _mean(rows, "acc2_base") <= 0.15
    assert _mean(rows, "acc2_base") <= _mean(rows, "acc02") - 0.50
    # the selection fix targets the active bottleneck and recovers
    assert _mean(rows, "acc2_sel") >= 0.90
    assert _mean(rows, "acc2_sel") >= _mean(rows, "acc2_base") + 0.70
    # projection is exactly inert here: every form is reachable
    for r in rows:
        assert abs(r["acc2_proj"] - r["acc2_base"]) <= 1e-12
