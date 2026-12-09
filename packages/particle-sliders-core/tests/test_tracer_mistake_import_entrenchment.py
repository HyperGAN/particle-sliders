"""CPU gate for the claims of "Imitation Imports a Teacher's
Mistakes; Selection Entrenches the Student's Own" (Yue et al.,
arXiv:2612.11691).

The paper's claims, in its own measured terms. Teacher mistakes
are used as tracers across three learning routes -- imitation /
distillation of teacher text, selection (fine-tuning on the
student's own samples that reach the teacher's answers;
rejection sampling), and RL rewarded by teacher answers -- and
one quantity organizes everything: p, the probability the
student already assigns to a label.

  (1) IMITATION IMPORTS. Imitation pulls a label with weight
      (1 - p): the pull is hardest exactly where the student
      never gives the label (p = 0), so distillation imports
      alien mistakes the student never made.

  (2) SELECTION ENTRENCHES. Every selection-based learner
      pulls with weight vanishing at p = 0: selection cannot
      import alien mistakes, but it entrenches mistakes the
      student shares with the teacher (mid-p), blocking the
      correction the rest of the data would deliver, while
      accuracy holds or rises.

  (3) AUDIT THE PARTIAL AGREEMENT. Auditing labels the student
      PARTLY agrees with removes 79% of the extra wrong labels
      kept on training problems, vs 21% for auditing labels it
      disagrees with; +5.0 points more on new problems under RL.
      Evidence across GSM8K, MATH, and code.

Toy operationalization, smallest faithful form. The paper's
laws are distributional -- they are statements about how an
update's pull on a label depends on the student's current
probability p of that label -- so the toy keeps exactly that
object: per item, an independent Bernoulli student over
{teacher's wrong label W, everything else} with a single logit
theta, p = sigmoid(theta), float64, CPU, single thread. Items
are planted at p spanning exactly 0 (theta = -25, p = 1.4e-11)
through mid (0.3-0.5) to high (0.95), in three planted
p-profiles (grid / bimodal / low-skew). Three routes act on
the same students:

  * IMITATION: gradient steps on cross-entropy toward the
    teacher's label, computed by autograd. For a softmax /
    sigmoid student the CE gradient on the target logit is
    exactly (p - 1), so one step moves the logit by
    eta * (1 - p) -- the paper's (1 - p) law is the CE
    identity in logit space (gift (i)); the empirical content
    of this leg is the multi-step IMPORT: repeated imitation
    drives the p ~ 0 item's wrong-label probability from
    ~1e-11 to > 0.9.
  * SELECTION: each round, M = 256 samples are drawn from the
    student's own distribution per item; only samples equal to
    W are kept (rejection sampling against the teacher's
    answer), and one CE step is taken on the kept set, scaled
    by the kept fraction of the full batch. The expected pull
    is eta * p * (1 - p): it vanishes at p = 0 (nothing of the
    student's own ever matches an alien label) and peaks at
    mid-p. This leg is genuinely sampled, 5 seeds.
  * CORRECTION: clean data applies CE pressure toward the
    correct (not-W) side, theta -= gamma * p per round.
    Entrenchment is measured as BLOCKED CORRECTION: the extra
    wrong-label mass a selection+correction student keeps over
    a correction-only student on the same items.
  * AUDIT arms rerun selection+correction with one band of
    items excluded from selection (correction still applies):
    the partly-agree band (0.25 <= p <= 0.65), the disagree
    band (p <= 0.05), and a shuffled-p control (equal-size
    random band, mean over 20 seeded draws).

Horizon is R = 4 rounds (eta = 1.0, gamma = 0.4). At longer
horizons selection+correction runs to its fixed point
p* = 1 - gamma / eta = 0.6 and the extra mass spreads over
every item above p* -- measured in iteration 1 of this test's
development (R = 25: extra ~0.44 on ALL items from p = 0.3 to
0.95, mid-audit removal only 46% on the grid profile). The
paper's entrenchment is a statement about which mistakes
selection protects while correction is still acting, so the
toy asserts it in that local regime, and says so (gift (ii)).

Demonstrated shape asserted below (5 sampling seeds, per-seed
assertions unless a mean is named; ranges are the measured
values across all profiles and seeds):

  * Imitation, one autograd step: logit pull = eta * (1 - p)
    to 1e-9 on every item of every profile; pull at p ~ 0 is
    the maximum (= eta). Multi-step (80 steps): the p ~ 0
    item's wrong-label probability reaches 0.98.
  * Selection, one round: pull at p ~ 0 is EXACTLY 0 on every
    seed (no kept samples; M * p ~ 1e-8). Mean pull over
    seeds at p = 0.5 is 0.25, vs 0.048 at p = 0.95 and
    0.03-0.05 at p = 0.05 -- mid-p peak, vanishing at both
    ends, the p * (1 - p) shape.
  * Entrenchment (R = 4): extra kept wrong mass is 0 at
    p ~ 0 (< 1e-6), >= 0.11 on every mid item (0.3-0.6),
    <= 0.04 at p = 0.95; total extra E = 0.74-1.15 per
    profile. Correction-only students lose wrong mass on
    every mid item; selection+correction students keep it.
  * Audit: partly-agree audit removes 59-85% of E (grid
    59-61%, bimodal / low-skew 84-85%); disagree audit
    removes <= 1.4%; shuffled-p equal-size random bands
    remove 29-44% on average -- the partly-agree band beats
    the shuffled control by >= 0.15 on every seed.
  * Teacher-CORRECT control (same machinery, teacher label =
    the correct label): selection toward the correct label
    never raises any item's wrong-label probability, and
    total wrong mass falls -- no pathology when the tracer
    label is right.

Modeling gifts, stated plainly: (i) The (1 - p) imitation law
is exact by construction for a CE-trained sigmoid student --
it is the gradient identity, not a discovery of the toy; the
toy leg's empirical content is the multi-step import and the
CONTRAST with selection under identical machinery. (ii) The
entrenchment / audit numbers are asserted at the short
horizon R = 4 for the reason above; the paper's effects are
measured over full training runs on GSM8K / MATH / code, and
the toy's audit split (59-85% vs <= 1.4%) is WIDER than the
paper's 79% vs 21% -- in the toy the disagree band's pull
p * (1 - p) at p <= 0.05 is nearly zero by the same law that
makes selection safe there, while the paper's disagreeing
labels still carry some entrenched mass through routes the
toy does not model. The toy asserts its own demonstrated
margins, not the paper's numbers. (iii) p = 0 is planted as
theta = -25 (p = 1.4e-11), the float64 sigmoid's stand-in for
"the student never gives this label"; selection's zero pull
there is exact in the sampled toy because M * p << 1.
(iv) One scalar logit per item, binary W-vs-rest: nothing
here speaks to multi-label competition, shared parameters
across items, or real text.

What is NOT asserted: the paper's exact numbers, anything
about real models, and the RL route (the toy covers the
imitation and selection routes the paper shows are governed
by the same p-weighting; RL is not re-run here). Pure torch
toy on CPU, single-threaded, seeded. Skips cleanly when the
installed particlegan does not provide the EMPF recipe (the
house guard for this paper-test family).
"""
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
DT = torch.float64
PROFILES = {
    "grid": (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 0.95),
    "bimodal": (0.0, 0.0, 0.02, 0.05, 0.35, 0.45, 0.5, 0.55, 0.9, 0.95),
    "lowskew": (0.0, 0.01, 0.03, 0.06, 0.1, 0.15, 0.25, 0.35, 0.45, 0.6),
}
SEEDS = (0, 1, 2, 3, 4)
ETA = 1.0        # step size, imitation and selection CE steps
GAMMA = 0.4      # correction (clean-data) step size
M_SAMPLES = 256  # student samples per item per selection round
ROUNDS = 4       # entrenchment / audit horizon (local regime)
MID_LO, MID_HI = 0.25, 0.65
DISAGREE_HI = 0.05


def _theta_of(p_list):
    p = torch.tensor(p_list, dtype=DT)
    pc = torch.clamp(p, 1e-12, 1 - 1e-12)
    theta = torch.log(pc / (1 - pc))
    return torch.where(p == 0.0, torch.tensor(-25.0, dtype=DT), theta)


def _p(theta):
    return torch.sigmoid(theta)


def _imitation_step(theta, eta=ETA):
    """One autograd CE step toward the teacher's (wrong) label."""
    th = theta.clone().requires_grad_(True)
    loss = -torch.log(_p(th)).sum()
    loss.backward()
    with torch.no_grad():
        return th - eta * th.grad


def _run(profile, mode, seed, rounds=ROUNDS, exclude=None):
    """Run a route; mode in {"corr", "selcorr", "selcorr_correct"}.

    Selection draws the student's own samples, keeps those
    matching the teacher's label, and takes one CE step scaled
    by the kept fraction. "selcorr_correct" is the
    teacher-correct control: the kept label is the correct
    (not-W) label, so selection pressure points away from W.
    Correction (clean data toward not-W) applies in all modes.
    """
    g = torch.Generator().manual_seed(seed)
    theta = _theta_of(profile).clone()
    n = len(profile)
    excl = (torch.zeros(n, dtype=torch.bool) if exclude is None
            else exclude)
    for _ in range(rounds):
        if mode in ("selcorr", "selcorr_correct"):
            p = _p(theta)
            samples = torch.rand((M_SAMPLES, n), generator=g, dtype=DT) \
                < p.unsqueeze(0)
            if mode == "selcorr":
                kept = samples.to(DT).mean(0)
                step = ETA * kept * (1 - p)
                theta = theta + torch.where(
                    excl, torch.zeros_like(step), step)
            else:
                kept_correct = 1.0 - samples.to(DT).mean(0)
                step = ETA * kept_correct * p
                theta = theta - torch.where(
                    excl, torch.zeros_like(step), step)
        theta = theta - GAMMA * _p(theta)
    return _p(theta)


def _selection_pull_one_round(profile, seed):
    """Logit pull of one selection round (no correction)."""
    g = torch.Generator().manual_seed(seed)
    theta = _theta_of(profile)
    p = _p(theta)
    samples = torch.rand((M_SAMPLES, len(profile)), generator=g,
                         dtype=DT) < p.unsqueeze(0)
    kept = samples.to(DT).mean(0)
    return ETA * kept * (1 - p)


# ------------------------------------------------------------------ tests
def test_imitation_pulls_with_one_minus_p_and_imports():
    _empf_recipe()
    for profile in PROFILES.values():
        theta0 = _theta_of(profile)
        p0 = _p(theta0)
        stepped = _imitation_step(theta0)
        pull = stepped - theta0
        # The (1 - p) law, exact for a CE sigmoid student.
        assert torch.allclose(pull, ETA * (1 - p0), atol=1e-9)
        # Largest exactly where the student never gives the label.
        assert pull[0].item() == pytest.approx(ETA, abs=1e-9)
        assert bool((pull[1:] <= pull[0] + 1e-12).all())
        assert bool((pull[:-1] >= pull[1:]).all())  # monotone in p
        # Multi-step import: the alien (p ~ 0) mistake is imported.
        theta = theta0.clone()
        for _ in range(80):
            theta = _imitation_step(theta, eta=ETA)
        assert _p(theta)[0].item() > 0.9


def test_selection_cannot_import_and_peaks_at_mid_p():
    _empf_recipe()
    profile = PROFILES["grid"]
    pulls = []
    for seed in SEEDS:
        pull = _selection_pull_one_round(profile, seed)
        pulls.append(pull)
        # No import: at p ~ 0 the student never samples the
        # alien label, so the kept set is empty and pull is 0.
        assert pull[0].item() == 0.0
    mean_pull = torch.stack(pulls).mean(0)
    p = torch.tensor(profile, dtype=DT)
    mid = mean_pull[p == 0.5].item()
    high = mean_pull[p == 0.95].item()
    low = mean_pull[p == 0.05].item()
    assert mid > 0.15
    assert mid >= 3.0 * high   # vanishing at high p
    assert mid >= 3.0 * low    # vanishing at low p
    # Peak sits in the mid band, not at either end.
    peak_p = profile[int(torch.argmax(mean_pull))]
    assert MID_LO <= peak_p <= MID_HI


def test_selection_entrenches_shared_mistakes_against_correction():
    _empf_recipe()
    for profile in PROFILES.values():
        p0 = torch.tensor(profile, dtype=DT)
        mid_mask = (p0 >= 0.3) & (p0 <= 0.6)
        for seed in SEEDS:
            corr = _run(profile, "corr", seed)
            selc = _run(profile, "selcorr", seed)
            extra = torch.clamp(selc - corr, min=0)
            # No import under selection either: alien item
            # keeps no extra wrong mass.
            assert extra[0].item() < 1e-6
            # Entrenchment: every shared (mid-p) mistake keeps
            # substantial extra wrong mass vs correction alone.
            assert bool((extra[mid_mask] >= 0.10).all())
            # And the extra is a mid-p phenomenon: a highest-p
            # item (where planted), whose selection pull
            # p(1-p) is small, keeps far less extra than the
            # mid items.
            if p0.max().item() >= 0.85:
                hi = int(torch.argmax(p0))
                assert extra[hi].item() <= 0.05
                assert extra[hi].item() < extra[mid_mask].min().item()
            assert extra.sum().item() >= 0.7
            # Correction alone does correct the mid items;
            # selection is what blocks it.
            assert bool((corr[mid_mask] < p0[mid_mask]).all())
            assert bool((selc[mid_mask] > corr[mid_mask]).all())


def test_audit_partly_agree_removes_the_entrenchment():
    _empf_recipe()
    for name, profile in PROFILES.items():
        p0 = torch.tensor(profile, dtype=DT)
        mid_mask = (p0 >= MID_LO) & (p0 <= MID_HI)
        dis_mask = p0 <= DISAGREE_HI
        k = int(mid_mask.sum())
        for seed in SEEDS:
            corr = _run(profile, "corr", seed)
            base = _run(profile, "selcorr", seed)
            total_extra = torch.clamp(base - corr, min=0).sum().item()
            assert total_extra > 0
            audited_mid = _run(profile, "selcorr", seed,
                               exclude=mid_mask)
            rem_mid = 1.0 - torch.clamp(
                audited_mid - corr, min=0).sum().item() / total_extra
            audited_dis = _run(profile, "selcorr", seed,
                               exclude=dis_mask)
            rem_dis = 1.0 - torch.clamp(
                audited_dis - corr, min=0).sum().item() / total_extra
            # Shuffled-p control: equal-size random bands, mean
            # removal over 20 seeded draws.
            rems = []
            for s in range(20):
                g = torch.Generator().manual_seed(1000 + 97 * seed + s)
                perm = torch.randperm(len(profile), generator=g)
                band = torch.zeros(len(profile), dtype=torch.bool)
                band[perm[:k]] = True
                audited = _run(profile, "selcorr", seed, exclude=band)
                rems.append(1.0 - torch.clamp(
                    audited - corr, min=0).sum().item() / total_extra)
            rem_shuffled = sum(rems) / len(rems)
            assert rem_mid >= 0.55, (name, seed, rem_mid)
            assert rem_dis <= 0.05, (name, seed, rem_dis)
            assert rem_mid - rem_dis >= 0.50, (name, seed)
            assert rem_mid >= rem_shuffled + 0.15, (
                name, seed, rem_mid, rem_shuffled)


def test_teacher_correct_control_has_no_pathology():
    _empf_recipe()
    for profile in PROFILES.values():
        p0 = torch.tensor(profile, dtype=DT)
        for seed in SEEDS:
            corr = _run(profile, "corr", seed)
            correct_sel = _run(profile, "selcorr_correct", seed)
            # Selecting for the teacher's CORRECT label never
            # raises any item's wrong-label probability, and
            # beats correction alone on total wrong mass.
            assert bool((correct_sel <= p0 + 1e-9).all())
            assert correct_sel.sum().item() < corr.sum().item()
