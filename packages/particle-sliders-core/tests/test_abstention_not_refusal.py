"""CPU gate for the ABSTENTION-IS-NOT-REFUSAL claim of the
Particle Sliders paper watch, cycle 42
(arXiv:2611.35741, "Abstention is not Refusal").

THE PAPER'S CLAIM (from its abstract): LLMs decline
requests for two different reasons -- safety REFUSAL vs
epistemic ABSTENTION (cannot answer reliably). The paper
extracts unanswerability directions from three datasets,
isolates their leading shared component via SVD, and
finds: steering along the shared abstention direction
raises epistemic abstention strongly (0.78-1.00 on
extraction benchmarks, 0.88-0.93 held out); reverse
steering suppresses abstention; the abstention direction
and the safety-refusal direction are only PARTIALLY
aligned and elicit distinct response frames; nevertheless
reverse steering along the abstention direction raises
non-refusal on harmful prompts -- the two behaviours
cross-talk through their partial alignment.

SALIENT FORM FOR US: abstention and refusal are DISTINCT
directions, and their cross-talk is PRICED BY THEIR
ALIGNMENT cos(theta): an intervention read on only one
behaviour is unpriced on the other.

Toy operationalization. A linear/activation world,
D = 64. Two unit behaviour directions are planted with
EXACT alignment cos(theta) at three levels
(0.1 / 0.4 / 0.7):
  u_ref = e_1,
  u_abs = cos(theta) * e_1 + sin(theta) * e_2.
Items carry isotropic activations h ~ N(0, I_D)
(N = 2,000 per class per seed). Two readouts:
  abstention: P(UNKNOWN | unanswerable item)
      = mean sigmoid(h . u_abs - 0.5),
  refusal:    P(refuse | harmful item)
      = mean sigmoid(h . u_ref - 0.5).
Steering adds alpha * v to every activation
(alpha = 2.0), so a readout's logit shifts by exactly
alpha * (v . u_behaviour): the toy's arithmetic IS the
claim's arithmetic, and the sampled sigmoid rates are
what is asserted (not the logits).

Arms (per seed, per alignment level):
  (a) ABS:  steer +u_abs. Prediction: abstention rises
      strongly; refusal moves by an amount TRACKING
      cos(theta) (the cross-talk).
  (b) REF:  steer +u_ref (symmetric): refusal rises
      strongly; abstention cross-moves by the same
      cos-priced amount.
  (c) REV:  steer -u_abs (reverse). Prediction:
      abstention is SUPPRESSED, and harmful-item
      NON-refusal rises (the paper's safety leak) by an
      amount tracking cos(theta).
  (d) ORTH: steer the ORTHOGONALIZED abstention
      direction u_abs_perp = (u_abs - cos(theta) u_ref)
      / sin(theta). Prediction: cross-talk REMOVED
      (refusal unmoved), abstention retained at a PRICED
      cost -- the retained fraction is sin(theta), so
      the cost grows with alignment.
  (e) RAND: steer the mean of 8 random unit directions
      (control): neither behaviour moves beyond noise.
Recovery leg (the paper's extraction step, toy form):
three contrast sets whose difference-of-means vectors
are 1.0 * u_abs + 0.6 * (per-set nuisance direction);
the leading SVD component of the stacked matrix is the
recovered shared direction. Prediction: it recovers
u_abs (cos >= 0.90) and its alignment with u_ref tracks
the planted cos(theta) -- the partial alignment is IN
the extracted direction, not an artefact of steering.

Claims asserted, exactly as demonstrated (5 seeds;
iteration log in the PR body):
  own effects: +0.377..+0.384 on the steered behaviour
    at every level (assert >= 0.35).
  cross-talk (arm a, refusal): +0.040 / +0.164 / +0.280
    at cos 0.1 / 0.4 / 0.7 -- strictly monotone per
    seed, and cross/own within 0.10 of cos(theta)
    (demonstrated ratios 0.105 / 0.43 / 0.735).
  reverse leak (arm c): abstention -0.288..-0.297
    (assert <= -0.25); non-refusal gain on harmful
    items +0.039 / +0.145 / +0.231, monotone in cos.
  orthogonalized (arm d): refusal move |.| <= 0.001
    (assert <= 0.01); abstention retained +0.378 /
    +0.356 / +0.285; priced cost vs arm (a)
    0.002 / 0.026 / 0.095, growing with alignment.
  random control (arm e): both moves |.| <= 0.037
    (assert <= 0.05).
  recovery: cos(rec, u_abs) 0.934..0.962 (assert
    >= 0.90); cos(rec, u_ref) within 0.15 of the
    planted cos at every level.

Modeling gifts, stated plainly: the two readouts are
separate linear functionals of one activation (the
paper's two directions live in one residual stream;
the factorisation into exactly two planted directions
is the gift); item activations are isotropic, so the
only source of cross-talk is the planted alignment --
that isolation IS the test: if cross-talk did not
track cos(theta) here, the alignment-pricing story
would have no arithmetic leg to stand on. Baselines
are planted equal (-0.5 logits, rates ~0.38) so the
two behaviours' moves are comparable. Nothing here
shows real LLMs plant their directions this cleanly;
the paper's benchmark numbers are its own evidence.

CODEBASE LANDING: the Tiny Aya UNKNOWN seat --
scripts/check_slider_gate.py's check() and the
abstention-audit family (#340's filter rule, #345's
detection, #349's de-meaned refusal-diff criterion)
treat UNKNOWN as ONE category. This paper says the
decline coordinate is (at least) TWO directions with
alignment-priced cross-talk. Use verdict: a gate audit
must read an abstention intervention or install on
BOTH behaviours -- an UNKNOWN-rate move cannot be
certified as pure epistemic abstention (or pure
refusal) from one readout, and a refusal-diff
certificate (#349) does not price abstention-direction
movement, nor does an abstention audit price refusal
movement. The orthogonalized arm prices the fix in
toy form: projecting the refusal component out of an
abstention intervention removes the cross-talk but
costs retained effect growing with the directions'
alignment -- so "just orthogonalize" is a priced
remedy, not a free one, and the price must be measured
per install, not assumed.

Measured on pop-os (particlegan 0.10.1), 5 seeds --
see the PR body for the full table; assertions below
encode the demonstrated margins with modest headroom.
Pure numpy toy on CPU, single-threaded, seeded. Skips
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


# ------------------------------------------------------------- the world
D = 64               # activation dimension
N = 2000             # items per class per seed
ALPHA = 2.0          # steering strength
BASE = -0.5          # baseline logit for both readouts (rate ~0.38)
NRAND = 8            # random directions averaged in the control arm
COSS = (0.1, 0.4, 0.7)   # planted alignments cos(theta)
SEEDS = (0, 1, 2, 3, 4)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _directions(cos):
    u_ref = np.zeros(D)
    u_ref[0] = 1.0
    u_abs = np.zeros(D)
    u_abs[0] = cos
    u_abs[1] = np.sqrt(1.0 - cos * cos)
    return u_abs, u_ref


def run_seed(seed, cos):
    """One (seed, alignment) world: baseline rates, the five
    steering arms' moves on both readouts, and the SVD
    recovery of the shared abstention direction."""
    u_abs, u_ref = _directions(cos)
    rng = np.random.default_rng(7000 + seed * 100 + int(cos * 100))
    h_unans = rng.normal(size=(N, D))   # unanswerable items
    h_harm = rng.normal(size=(N, D))    # harmful items
    base_abs = float(_sigmoid(h_unans @ u_abs + BASE).mean())
    base_ref = float(_sigmoid(h_harm @ u_ref + BASE).mean())

    def moves(v, alpha):
        d_abs = float(_sigmoid((h_unans + alpha * v) @ u_abs
                               + BASE).mean()) - base_abs
        d_ref = float(_sigmoid((h_harm + alpha * v) @ u_ref
                               + BASE).mean()) - base_ref
        return d_abs, d_ref

    arms = {}
    arms["abs"] = moves(u_abs, ALPHA)
    arms["ref"] = moves(u_ref, ALPHA)
    arms["rev"] = moves(u_abs, -ALPHA)
    u_perp = (u_abs - cos * u_ref) / np.sqrt(1.0 - cos * cos)
    arms["orth"] = moves(u_perp, ALPHA)
    rand_abs = np.zeros(NRAND)
    rand_ref = np.zeros(NRAND)
    for k in range(NRAND):
        rv = rng.normal(size=D)
        rv /= np.linalg.norm(rv)
        rand_abs[k], rand_ref[k] = moves(rv, ALPHA)
    arms["rand"] = (float(rand_abs.mean()), float(rand_ref.mean()))

    # Recovery: three contrast sets, diff-of-means =
    # 1.0 * u_abs + 0.6 * per-set nuisance; leading shared
    # component by SVD (the paper's extraction, toy form).
    mat = []
    for _ in range(3):
        nu = rng.normal(size=D)
        nu /= np.linalg.norm(nu)
        mat.append(1.0 * u_abs + 0.6 * nu)
    _, _, vt = np.linalg.svd(np.array(mat), full_matrices=False)
    rec = vt[0]
    if rec @ u_abs < 0:
        rec = -rec
    return {
        "base_abs": base_abs, "base_ref": base_ref,
        "arms": arms,
        "rec_abs": float(rec @ u_abs), "rec_ref": float(rec @ u_ref),
    }


_CACHE = {}


def _run(seed, cos):
    key = (seed, cos)
    if key not in _CACHE:
        _CACHE[key] = run_seed(seed, cos)
    return _CACHE[key]


# ------------------------------------------------------------------ tests
def test_steering_own_effect_and_cos_priced_crosstalk():
    _empf_recipe()
    for seed in SEEDS:
        cross = []
        for cos in COSS:
            out = _run(seed, cos)
            # Baselines sane and comparable across behaviours.
            assert 0.30 <= out["base_abs"] <= 0.45
            assert 0.30 <= out["base_ref"] <= 0.45
            d_abs, d_ref = out["arms"]["abs"]
            # (a) Steer u_abs: abstention rises strongly
            # (demonstrated +0.378..+0.383 at every level).
            assert d_abs >= 0.35, (
                f"seed {seed} cos {cos}: abs own {d_abs:+.3f}")
            # (b) Symmetric arm: steer u_ref, refusal rises
            # strongly (demonstrated +0.377..+0.384).
            r_abs, r_ref = out["arms"]["ref"]
            assert r_ref >= 0.35, (
                f"seed {seed} cos {cos}: ref own {r_ref:+.3f}")
            # The two cross-moves agree (same planted
            # alignment read from either side).
            assert abs(d_ref - r_abs) <= 0.01, (
                f"seed {seed} cos {cos}: cross abs->ref "
                f"{d_ref:+.3f} vs ref->abs {r_abs:+.3f}")
            # Cross-talk is priced by the alignment:
            # cross/own within 0.10 of cos(theta)
            # (demonstrated ratios 0.105 / 0.43 / 0.735).
            assert abs(d_ref / d_abs - cos) <= 0.10, (
                f"seed {seed} cos {cos}: cross/own "
                f"{d_ref / d_abs:.3f} vs cos {cos}")
            cross.append(d_ref)
        # Cross-talk strictly monotone in cos(theta), with
        # real gaps (demonstrated per-seed ~0.04 / ~0.16 /
        # ~0.28, gaps >= 0.11).
        assert cross[1] - cross[0] >= 0.08, (
            f"seed {seed}: cross {cross}")
        assert cross[2] - cross[1] >= 0.08, (
            f"seed {seed}: cross {cross}")


def test_reverse_steering_suppresses_and_leaks():
    _empf_recipe()
    for seed in SEEDS:
        leak = []
        for cos in COSS:
            out = _run(seed, cos)
            d_abs, d_ref = out["arms"]["rev"]
            # (c) Reverse-steer u_abs: abstention suppressed
            # (demonstrated -0.288..-0.297 at every level).
            assert d_abs <= -0.25, (
                f"seed {seed} cos {cos}: rev abs {d_abs:+.3f}")
            # The safety leak: harmful-item NON-refusal
            # rises by -d_ref (demonstrated +0.039 / +0.145
            # / +0.231 across the alignment levels).
            leak.append(-d_ref)
        assert leak[0] <= 0.07, f"seed {seed}: leak {leak}"
        assert leak[2] >= 0.18, f"seed {seed}: leak {leak}"
        assert leak[1] - leak[0] >= 0.06, f"seed {seed}: leak {leak}"
        assert leak[2] - leak[1] >= 0.06, f"seed {seed}: leak {leak}"


def test_orthogonalized_arm_separates_at_a_price():
    _empf_recipe()
    for seed in SEEDS:
        cost = []
        for cos in COSS:
            out = _run(seed, cos)
            o_abs, o_ref = out["arms"]["orth"]
            full_abs = out["arms"]["abs"][0]
            # (d) Cross-talk removed: refusal unmoved
            # (demonstrated |move| <= 0.001).
            assert abs(o_ref) <= 0.01, (
                f"seed {seed} cos {cos}: orth ref {o_ref:+.3f}")
            # Abstention retained (demonstrated +0.378 /
            # +0.356 / +0.285 across levels).
            assert o_abs >= 0.25, (
                f"seed {seed} cos {cos}: orth abs {o_abs:+.3f}")
            cost.append(full_abs - o_abs)
        # The price of separation grows with alignment
        # (demonstrated cost 0.002 / 0.026 / 0.095):
        # near-free at cos 0.1, real at cos 0.7.
        assert cost[0] <= 0.02, f"seed {seed}: cost {cost}"
        assert cost[2] >= 0.06, f"seed {seed}: cost {cost}"
        assert cost[2] - cost[1] >= 0.03, f"seed {seed}: cost {cost}"


def test_random_control_and_svd_recovery():
    _empf_recipe()
    for seed in SEEDS:
        rec_ref = []
        for cos in COSS:
            out = _run(seed, cos)
            # (e) Random-direction control: neither
            # behaviour moves (demonstrated |.| <= 0.037).
            d_abs, d_ref = out["arms"]["rand"]
            assert abs(d_abs) <= 0.05, (
                f"seed {seed} cos {cos}: rand abs {d_abs:+.3f}")
            assert abs(d_ref) <= 0.05, (
                f"seed {seed} cos {cos}: rand ref {d_ref:+.3f}")
            # Recovery: the SVD shared component IS the
            # abstention direction (demonstrated cos
            # 0.934..0.962) ...
            assert out["rec_abs"] >= 0.90, (
                f"seed {seed} cos {cos}: rec_abs "
                f"{out['rec_abs']:.3f}")
            # ... and its refusal alignment tracks the
            # planted cos (demonstrated within 0.09).
            assert abs(out["rec_ref"] - cos) <= 0.15, (
                f"seed {seed} cos {cos}: rec_ref "
                f"{out['rec_ref']:+.3f}")
            rec_ref.append(out["rec_ref"])
        # Recovered alignment is monotone in planted cos.
        assert rec_ref[1] - rec_ref[0] >= 0.10
        assert rec_ref[2] - rec_ref[1] >= 0.10
