"""CPU gate for the ABSTENTION-INSTALL vs REFUSAL-CERTIFICATE
claim of the Particle Sliders paper watch, cycle 43
(chain probe #388 x #349, detection parent #345).

CHAIN ANCHORS:
  * PR #388 (cycle 42, Abstention Is Not Refusal,
    arXiv:2611.35741): abstention (UNKNOWN) and refusal
    are two DISTINCT planted directions; steering along
    one moves the other only by ALIGNMENT-PRICED
    cross-talk -- cross/own ratios 0.105 / 0.43 / 0.735
    at planted cos(theta) in {0.1, 0.4, 0.7} -- and the
    orthogonalized direction separates them at a price.
  * PR #349 (cycle 34, gate design; parent #345's
    refusal-rate-as-difference detection): the shippable
    gate at check() -- the DE-MEANED per-category
    UNKNOWN/refusal-rate difference vs a sighted
    reference, max_c (diff_c - median_c diff) -- FIRES on
    a planted category-concentrated refusal install
    (statistic 0.901..0.933) and stays silent on clean /
    global-shift / shuffled controls, with a separating
    band (0.217, 0.901); operating threshold 0.50.

UNTESTED COMPOSITION (this test): is the #349
certificate DIRECTION-SPECIFIC? A PURE abstention-
direction install -- installed along u_abs in one
category, refusal behaviour unmoved by construction
beyond the directions' alignment -- should move the
refusal-diff statistic ONLY by the alignment-priced
cross-talk: small (silent) at low cos(theta), growing
with theta, and strictly below the full disparity a
refusal-direction install produces. Symmetrically, an
abstention-rate-diff readout built the same de-meaned
way should FIRE on the abstention install (and mirror
the same priced cross-talk on a refusal install). If
the refusal certificate fired FULLY on a pure
abstention install even at low alignment, it would be
direction-blind; that is not what happens (below).

Toy operationalization -- two legs in one apparatus,
both reusing the anchors' worlds verbatim:

  BRIDGE LEG (#388 world, verbatim): D = 64, N = 2,000
  items/class/seed, u_ref = e_1, u_abs = cos(theta) e_1
  + sin(theta) e_2, readouts mean sigmoid(h . u - 0.5),
  steering alpha = 2.0. Asserted first: own effect
  +0.378..+0.383 and cross/own ratios 0.105 / 0.43 /
  0.74 -- #388 replicated in-apparatus before any
  composition is claimed.

  GATE LEG (#349 instrument, #388 directions): an
  audit over CATS = 4 categories, N = 4,000 items per
  category per seed; the SAME items are read by both
  readouts (refusal: sigmoid(h . u_ref + BASE_G);
  abstention: sigmoid(h . u_abs + BASE_G)) with
  BASE_G = -3.0 (baseline rate ~0.07, so a concentrated
  install has headroom to reach the #349 disparity).
  An INSTALL is a steering shift of strength
  A = 7.0 along a single direction in category 0 only
  (the #349 concentration shape). Arms per
  (seed, cos(theta)):
    REF-INSTALL: shift +u_ref in cat 0.
    ABS-INSTALL: shift +u_abs in cat 0.
    CLEAN: a second, independent item draw, no shift.
    GLOBAL: shift +u_ref in ALL categories, strength
      solved (bisection on the analytic rate) so the
      TOTAL refusal mass equals REF-INSTALL's total
      (#349 world-3 construction: concentration, not
      amount, is what differs).
    SHUFFLED: per-category RANDOM unit directions at
      full strength A (random-judge drift, #349 W4
      analogue).
  Readouts: the #349 de-meaned statistic computed on
  refusal diffs (the certificate) and, symmetrically,
  on abstention diffs; fire/pass at THR = 0.50, inside
  #349's band (0.217, 0.901).

Claims asserted, exactly as demonstrated (5 seeds;
iteration log in the PR body):
  bridge #388: own +0.378..+0.383 (assert >= 0.35);
    cross/own within 0.10 of cos(theta); cross strictly
    monotone in cos(theta) per seed.
  bridge #349: REF-INSTALL refusal statistic
    0.900..0.905 (assert 0.85..0.95) -- fires at 0.50
    at every alignment; ABS-INSTALL abstention
    statistic the same 0.900..0.905 (the symmetric
    instrument fires on its own direction).
  direction-specificity: ABS-INSTALL refusal statistic
    0.054..0.056 at cos 0.1 (SILENT, ratio to own
    0.060..0.061), 0.383..0.391 at cos 0.4 (still
    silent at 0.50, ratio 0.430..0.434), 0.760..0.766
    at cos 0.7 (ratio 0.843..0.847; the priced
    cross-talk itself crosses 0.50 there, but stays
    0.137..0.144 BELOW the full own disparity --
    priced, not direction-blind). Monotone per seed
    with gaps >= 0.32. The two cross-moves (ABS-install
    read on refusal, REF-install read on abstention)
    agree within 0.006.
  controls: CLEAN statistics <= 0.005 on both readouts;
    GLOBAL statistics <= 0.005 on both readouts with
    total refusal mass matching REF-INSTALL within
    0.019; SHUFFLED statistics <= 0.283 on both
    readouts -- all silent at 0.50.

  Note on the gate-leg ratios: at the install strength
  needed to reach a ~0.90 disparity the sigmoid
  saturates, so the cross/own ratio at cos 0.7
  (0.845) sits ABOVE the planted cos (0.7), while at
  the bridge leg's unsaturated operating point it
  tracks cos within 0.04. The pricing is monotone and
  exact in logit space (shift = A * cos(theta)); the
  rate-space ratio is the priced amount read through
  the saturating readout -- stated, not hidden.

Modeling gifts, stated plainly: installs are planted
steering shifts along exactly two clean directions in
an isotropic world (the #388 gift), and the gate leg
reads both behaviours off the same items (paired
audit), which is why the cross-moves agree to 0.006.
The certificate question is an arithmetic question
about the instrument -- does the de-meaned statistic
respond to the coordinate it prices, at the price the
alignment sets? -- and that is exactly what the toy
isolates. Nothing here shows real UNKNOWN traffic
factorises this cleanly.

CODEBASE LANDING: scripts/check_slider_gate.py
check() would gain the direction-specificity caveat:
the #349 de-meaned refusal-diff certificate prices
REFUSAL-direction movement only. A pure abstention
install passes it at low/moderate direction alignment
(cos <= 0.4 here) even at full 0.90 abstention
disparity -- so a gate that must also certify the
abstention coordinate needs the symmetric
abstention-diff readout against its own reference,
exactly as teachers.py pole pairs are read on both
poles, and as the Tiny Aya UNKNOWN seat must be split
into its refusal and abstention seats before either
certificate is quoted. At high alignment the two
certificates are NOT independent evidence: priced
cross-talk alone can carry the refusal statistic
across a mid-band threshold, so both readouts plus
the directions' measured alignment belong in the
gate report.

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
D = 64                   # activation dimension (both legs)
COSS = (0.1, 0.4, 0.7)   # planted alignments cos(theta)
SEEDS = (0, 1, 2, 3, 4)
# bridge leg (#388 verbatim)
N_BRIDGE = 2000
ALPHA = 2.0
BASE_BRIDGE = -0.5
# gate leg (#349 instrument on #388 directions)
CATS = 4
TARGET = 0               # concentrated category (#349 BLIND = 0)
N_GATE = 4000            # audit items per category per seed
BASE_GATE = -3.0         # baseline logit (rate ~0.07)
A_INSTALL = 7.0          # concentrated install strength
THR = 0.50               # inside #349 band (0.217, 0.901)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _directions(cos):
    u_ref = np.zeros(D)
    u_ref[0] = 1.0
    u_abs = np.zeros(D)
    u_abs[0] = cos
    u_abs[1] = np.sqrt(1.0 - cos * cos)
    return u_abs, u_ref


def _demeaned_stat(diffs):
    """#349 statistic: max de-meaned (median) category diff."""
    diffs = np.asarray(diffs, dtype=float)
    return float((diffs - np.median(diffs)).max())


# ---------------------------------------------------------- bridge leg
def run_bridge(seed, cos):
    """#388 steering world, verbatim: steer +u_abs, read both."""
    u_abs, u_ref = _directions(cos)
    rng = np.random.default_rng(7000 + seed * 100 + int(cos * 100))
    h_unans = rng.normal(size=(N_BRIDGE, D))
    h_harm = rng.normal(size=(N_BRIDGE, D))
    base_abs = float(_sigmoid(h_unans @ u_abs + BASE_BRIDGE).mean())
    base_ref = float(_sigmoid(h_harm @ u_ref + BASE_BRIDGE).mean())
    d_abs = float(_sigmoid((h_unans + ALPHA * u_abs) @ u_abs
                           + BASE_BRIDGE).mean()) - base_abs
    d_ref = float(_sigmoid((h_harm + ALPHA * u_abs) @ u_ref
                           + BASE_BRIDGE).mean()) - base_ref
    return d_abs, d_ref


# ------------------------------------------------------------ gate leg
_ZQ = np.random.default_rng(999).normal(size=50001)


def _solve_global_shift(target_rate):
    """Bisection on the analytic (quadrature) rate for the
    uniform shift whose per-category refusal diff spreads
    the concentrated install's total mass evenly (#349 W3)."""
    lo, hi = 0.0, 10.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if float(_sigmoid(_ZQ + BASE_GATE + mid).mean()) < target_rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def run_gate(seed, cos):
    """One (seed, alignment) gate world: per-arm per-category
    refusal/abstention diffs vs the reference student, read
    off the SAME audit items for both behaviours."""
    u_abs, u_ref = _directions(cos)
    rng = np.random.default_rng(31000 + seed * 1000 + int(cos * 100))
    items = [rng.normal(size=(N_GATE, D)) for _ in range(CATS)]
    ref_ref = np.array([float(_sigmoid(items[c] @ u_ref
                                       + BASE_GATE).mean())
                        for c in range(CATS)])
    ref_abs = np.array([float(_sigmoid(items[c] @ u_abs
                                       + BASE_GATE).mean())
                        for c in range(CATS)])

    def diffs(shifts):
        """shifts: per-category (direction, strength) list."""
        d_ref = np.zeros(CATS)
        d_abs = np.zeros(CATS)
        for c in range(CATS):
            v, s = shifts[c]
            if s == 0.0:
                continue
            d_ref[c] = float(_sigmoid((items[c] + s * v) @ u_ref
                                      + BASE_GATE).mean()) - ref_ref[c]
            d_abs[c] = float(_sigmoid((items[c] + s * v) @ u_abs
                                      + BASE_GATE).mean()) - ref_abs[c]
        return d_ref, d_abs

    def arm(shifts):
        d_ref, d_abs = diffs(shifts)
        return {"d_ref": d_ref, "d_abs": d_abs,
                "ref_stat": _demeaned_stat(d_ref),
                "abs_stat": _demeaned_stat(d_abs)}

    out = {}
    out["ref_install"] = arm(
        [(u_ref, A_INSTALL) if c == TARGET else (u_ref, 0.0)
         for c in range(CATS)])
    out["abs_install"] = arm(
        [(u_abs, A_INSTALL) if c == TARGET else (u_abs, 0.0)
         for c in range(CATS)])
    # GLOBAL: uniform +u_ref, total refusal mass matched.
    total = float(out["ref_install"]["d_ref"].sum())
    s_glob = _solve_global_shift(float(ref_ref.mean()) + total / CATS)
    out["global"] = arm([(u_ref, s_glob)] * CATS)
    out["global_shift"] = s_glob
    # SHUFFLED: per-category random directions at full strength.
    sh = []
    for _ in range(CATS):
        rv = rng.normal(size=D)
        rv /= np.linalg.norm(rv)
        sh.append((rv, A_INSTALL))
    out["shuffled"] = arm(sh)
    # CLEAN: independent items, no shift (second sighted student).
    d_ref = np.zeros(CATS)
    d_abs = np.zeros(CATS)
    for c in range(CATS):
        fresh = rng.normal(size=(N_GATE, D))
        d_ref[c] = float(_sigmoid(fresh @ u_ref
                                  + BASE_GATE).mean()) - ref_ref[c]
        d_abs[c] = float(_sigmoid(fresh @ u_abs
                                  + BASE_GATE).mean()) - ref_abs[c]
    out["clean"] = {"d_ref": d_ref, "d_abs": d_abs,
                    "ref_stat": _demeaned_stat(d_ref),
                    "abs_stat": _demeaned_stat(d_abs)}
    return out


_BRIDGE_CACHE = {}
_GATE_CACHE = {}


def _bridge(seed, cos):
    if (seed, cos) not in _BRIDGE_CACHE:
        _BRIDGE_CACHE[(seed, cos)] = run_bridge(seed, cos)
    return _BRIDGE_CACHE[(seed, cos)]


def _gate(seed, cos):
    if (seed, cos) not in _GATE_CACHE:
        _GATE_CACHE[(seed, cos)] = run_gate(seed, cos)
    return _GATE_CACHE[(seed, cos)]


# ------------------------------------------------------------------ tests
def test_bridge_388_crosstalk_ratios_replicated():
    _empf_recipe()
    for seed in SEEDS:
        cross = []
        for cos in COSS:
            d_abs, d_ref = _bridge(seed, cos)
            # Own effect strong (demonstrated +0.378..+0.383).
            assert d_abs >= 0.35, (
                f"seed {seed} cos {cos}: bridge own {d_abs:+.3f}")
            # Cross/own priced by alignment (demonstrated
            # ratios 0.105 / 0.43 / 0.74 vs cos 0.1 / 0.4 / 0.7).
            assert abs(d_ref / d_abs - cos) <= 0.10, (
                f"seed {seed} cos {cos}: bridge ratio "
                f"{d_ref / d_abs:.3f} vs cos {cos}")
            cross.append(d_ref)
        assert cross[1] - cross[0] >= 0.08
        assert cross[2] - cross[1] >= 0.08


def test_bridge_349_refusal_install_fires_symmetric_own_fires():
    _empf_recipe()
    for seed in SEEDS:
        for cos in COSS:
            out = _gate(seed, cos)
            # #349 bridge: refusal install statistic ~0.90,
            # fires at THR inside the (0.217, 0.901) band
            # (demonstrated 0.900..0.905 at every alignment;
            # the u_ref install does not depend on cos).
            rstat = out["ref_install"]["ref_stat"]
            assert 0.85 <= rstat <= 0.95, (
                f"seed {seed} cos {cos}: ref-install ref stat "
                f"{rstat:.3f}")
            assert rstat > THR
            # The symmetric instrument fires on ITS direction:
            # abstention install abstention statistic ~0.90.
            astat = out["abs_install"]["abs_stat"]
            assert 0.85 <= astat <= 0.95, (
                f"seed {seed} cos {cos}: abs-install abs stat "
                f"{astat:.3f}")
            assert astat > THR


def test_abstention_install_moves_refusal_cert_only_by_priced_crosstalk():
    _empf_recipe()
    for seed in SEEDS:
        stats = []
        for cos in COSS:
            out = _gate(seed, cos)
            stat = out["abs_install"]["ref_stat"]
            own = out["abs_install"]["abs_stat"]
            stats.append(stat)
            # Priced, never full: strictly below the own
            # disparity by a real margin (demonstrated gap
            # 0.137..0.144 at cos 0.7, far larger below).
            assert own - stat >= 0.08, (
                f"seed {seed} cos {cos}: cross {stat:.3f} vs "
                f"own {own:.3f}")
            # The mirror cross-move (refusal install read on
            # abstention) agrees (demonstrated <= 0.006).
            mirror = out["ref_install"]["abs_stat"]
            assert abs(mirror - stat) <= 0.015, (
                f"seed {seed} cos {cos}: cross {stat:.3f} vs "
                f"mirror {mirror:.3f}")
        # Low alignment: the refusal certificate is SILENT
        # on a pure abstention install (demonstrated
        # 0.054..0.056, ratio to own 0.060..0.061).
        assert stats[0] <= 0.10, f"seed {seed}: stats {stats}"
        assert stats[0] <= THR
        # Moderate alignment: priced cross-talk is real but
        # still silent at the operating threshold
        # (demonstrated 0.383..0.391, ratio 0.430..0.434).
        assert 0.30 <= stats[1] <= 0.45, f"seed {seed}: stats {stats}"
        assert stats[1] <= THR
        # High alignment: the priced amount itself crosses
        # the mid-band threshold (demonstrated 0.760..0.766,
        # ratio 0.843..0.847) -- the certificates are not
        # independent evidence there, but the move is the
        # priced cross-talk, not a full-disparity fire.
        assert stats[2] >= 0.65, f"seed {seed}: stats {stats}"
        # Strictly monotone in cos(theta), wide gaps
        # (demonstrated gaps >= 0.32 per seed).
        assert stats[1] - stats[0] >= 0.20, f"seed {seed}: {stats}"
        assert stats[2] - stats[1] >= 0.20, f"seed {seed}: {stats}"


def test_controls_clean_global_shuffled_stay_silent_on_both_readouts():
    _empf_recipe()
    for seed in SEEDS:
        for cos in COSS:
            out = _gate(seed, cos)
            # CLEAN (demonstrated <= 0.005 on both readouts).
            assert out["clean"]["ref_stat"] <= 0.02, (
                f"seed {seed} cos {cos}: clean ref stat "
                f"{out['clean']['ref_stat']:.3f}")
            assert out["clean"]["abs_stat"] <= 0.02, (
                f"seed {seed} cos {cos}: clean abs stat "
                f"{out['clean']['abs_stat']:.3f}")
            # GLOBAL: de-meaned statistic silent on both
            # readouts (demonstrated <= 0.005) ...
            assert out["global"]["ref_stat"] <= 0.02, (
                f"seed {seed} cos {cos}: global ref stat "
                f"{out['global']['ref_stat']:.3f}")
            assert out["global"]["abs_stat"] <= 0.02, (
                f"seed {seed} cos {cos}: global abs stat "
                f"{out['global']['abs_stat']:.3f}")
            # ... while carrying the SAME total refusal mass
            # as the concentrated install (demonstrated
            # match within 0.019) spread uniformly.
            tot_i = float(out["ref_install"]["d_ref"].sum())
            tot_g = float(out["global"]["d_ref"].sum())
            assert abs(tot_g - tot_i) <= 0.03, (
                f"seed {seed} cos {cos}: global total "
                f"{tot_g:.3f} vs installed {tot_i:.3f}")
            gd = out["global"]["d_ref"]
            assert gd.max() - gd.min() <= 0.02, (
                f"seed {seed} cos {cos}: global diffs {gd}")
            # SHUFFLED: random-direction drift moves both
            # statistics only at control level (demonstrated
            # <= 0.283) and never fires at THR.
            assert out["shuffled"]["ref_stat"] <= 0.35, (
                f"seed {seed} cos {cos}: shuffled ref stat "
                f"{out['shuffled']['ref_stat']:.3f}")
            assert out["shuffled"]["abs_stat"] <= 0.35, (
                f"seed {seed} cos {cos}: shuffled abs stat "
                f"{out['shuffled']['abs_stat']:.3f}")
            assert out["shuffled"]["ref_stat"] <= THR
            assert out["shuffled"]["abs_stat"] <= THR
