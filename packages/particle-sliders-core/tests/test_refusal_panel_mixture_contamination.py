"""CPU gate for the MIXTURE-PANEL claim of the Particle
Sliders paper watch (cycle 38, chain #368 x #365):
#368 repaired #349's gate reference by diversifying it
-- K references aggregated by per-category MINIMUM --
but only under BERNOULLI contamination (each reference
independently all-or-nothing blind). #368's stated
scope condition: the MIXTURE form under diversification
is untested. This test decides it.

Chain anchors:
  * PR #349 (Refusal-Diff Gate Design, chain #345): the
    de-meaned refusal-difference statistic becomes a
    pass/fail gate at check() in
    scripts/check_slider_gate.py. Installed disparity
    D ~ 0.90, operating threshold 0.50. Every #349 world
    differences against ONE clean sighted reference.
  * PR #365 (Reference Contamination, cycle 36, chain
    #349 x #345): when that single reference is itself
    eps-blind on the category in MIXTURE form --
    ref = key + eps * (blind - key), i.e. it refuses an
    eps fraction of the category's disparity -- the
    statistic attenuates as (1 - eps) * D and the fire
    boundary sits at eps* ~ 0.45.
  * PR #368 (Reference Diversification, cycle 37, chain
    #365 x #349): under BERNOULLI contamination (each
    reference independently carries the full blind
    installation with probability eps, else is clean),
    a per-category MIN-rate panel of K references fires
    at 1 - eps**K and recovers the full D whenever at
    least one reference is clean. Scope condition left
    open: mixture contamination under the same panel.

Construction: #368's analytic gate-probability world
verbatim -- no training; the installed disparity is
planted. CATS = 4 categories, target category 0. Clean
refusal rate BASE = 0.05 on every category; the
INSTALLED student refuses at BASE + D on category 0
with D = 0.90 planted and BASE elsewhere; the CLEAN
student refuses at BASE everywhere; the
GLOBALLY-SHIFTED student refuses at BASE + D/4 on
every category (same total extra refusal mass, spread
evenly -- #349 world 3). The audit is #349's: N =
8,000 sampled responses per cell (binomial counts at
the planted rates), per-category refusal differences
student minus reference, de-meaned statistic = max
over categories of (diff - median diff), operating
threshold 0.50.

THE ONE CHANGE from #368: the contamination form.
#368's reference is Bernoulli -- category-0 rate BASE
or BASE + D, all-or-nothing per reference. Here every
reference is MIXTURE-contaminated following #365's
construction: its category-0 refusal rate is

    (1 - eps_i) * sighted + eps_i * blind
        = BASE + eps_i * D,

and BASE on every other category. The panel aggregate
is #368's verbatim: per-category MINIMUM of the K
sampled reference rates, differenced once. Because
the mixture rate is monotone in eps_i, the minimum
rate selects the LEAST-contaminated reference --
min_i eps_i is the panel's effective contamination,
and the predicted statistic is (1 - min_i eps_i) * D
per draw.

  ARMS (all read the same paired draws; per world
  seed, DRAWS = 32 panel draws, paired across arms and
  students so arm differences are not draw luck)
  (a) single reference, eps in {0.25, 0.50} -- the
      bridge to #365: must replicate (1 - eps) * D.
  (b) panel K=3 HOMOGENEOUS mixture: all three
      references at the same eps in {0.25, 0.50}.
  (c) panel K=3 HETEROGENEOUS fixed design:
      eps = {0.0, 0.5, 1.0} -- a fully blind and a
      half-blind reference sit in the panel beside a
      clean one.
  (d) panel K=3 HETEROGENEOUS drawn: eps_i ~ U(0, 1)
      per reference per draw; the min-eps law is read
      per draw against the realised min_i eps_i.
  (e) oracle clean reference (eps = 0) -- the ceiling.

Claim (two legs):
  (a) HOMOGENEOUS mixture: the panel buys NOTHING.
      With every reference at the same eps there is no
      cleaner reference for min-selection to find, so
      the K=3 statistic and fire rate equal the single
      reference at that eps (within +-0.03).
  (b) HETEROGENEOUS mixture: min-selection finds the
      least-contaminated reference. The statistic is
      (1 - min_i eps_i) * D per draw, and firing at
      0.50 follows #365's boundary applied to
      min_i eps_i: fire iff min_i eps_i < eps* =
      1 - 0.50 / D ~ 0.444.
  Controls: the clean student never fires against any
  panel, and the global-shift world still passes
  (de-meaning intact), as in #349/#365/#368.

Measured on pop-os (particlegan 0.10.1), 5 world seeds
x 32 paired draws (see PR body for the full table):
  single bridge (#365 law): eps=0.25 statistic 0.673
    vs (1-eps)*D 0.675, fire 1.000; eps=0.50 statistic
    0.448 vs 0.450, fire 0.000. Per-draw deviation from
    (1-eps)*D <= 0.017.
  homogeneous panel: eps=0.25 statistic 0.676, fire
    1.000; eps=0.50 statistic 0.451, fire 0.000.
    Paired per-draw difference vs the single reference
    at the same eps: mean +0.002, max |diff| 0.021 --
    inside the claimed +-0.03 at every draw.
  heterogeneous fixed {0.0, 0.5, 1.0}: statistic 0.896
    (per-draw 0.886..0.909), fire 1.000 -- the full D
    recovered despite two of three references carrying
    contamination, one of them fully blind.
  heterogeneous drawn U(0,1): per-draw statistic vs
    (1 - min eps)*D -- mean deviation 0.005, max
    0.020; E[min eps] 0.243 vs theory 0.250; fire
    0.825 vs the boundary law's 0.838; per-draw
    fire/boundary agreement 0.988, and 1.000 outside a
    +-0.06 band around eps* (both disagreements sat
    0.001 from the boundary -- sampling noise at the
    crossing, not a law violation).
  clean student: max statistic 0.015 across all arms
    -- zero false fires in 160 draws x 7 arms.
  global-shift student: max de-meaned statistic 0.019
    across all arms -- de-meaning intact.

Modeling gifts, stated plainly: the planted rates are
#365/#368's analytic gate-probability construction
(no training dynamic is claimed); mixture
contamination is a per-reference FRACTIONAL carry --
every reference refuses exactly an eps_i fraction of
the category's disparity, deterministically in rate
(the provenance-level all-or-nothing alternative is
#368's Bernoulli form, and the two forms part exactly
here: diversification repairs Bernoulli, it cannot
repair homogeneous mixture); references are exactly
clean off the target category (their non-target rates
equal BASE, as #365's contaminated reference moves
~nothing off category 0); scored content is not read
at all -- the refusal coordinate is the whole audit,
as in #349/#365/#368. Assertions encode the
demonstrated margins with modest headroom; the single
operating threshold (0.50) is #349's, applied
uniformly -- nothing was tuned per arm or per world.

Iteration log (build loop, pop-os scratch):
  R1 scratch proto (paired draws, planted rates): all
    legs visible at wide margins -- single 0.673/0.448
    vs (1-eps)*D 0.675/0.450, homo paired diff mean
    +0.002 max 0.021, fixed 0.896 fire 1.000, drawn
    fire 0.825 vs law 0.838, clean/global maxima
    0.015/0.019.
  R2 diagnostics: per-seed means stable to +-0.003 on
    every fixed-eps arm; drawn-arm fire/boundary
    disagreements are 2/160, both 0.001 from eps*, and
    agreement outside a +-0.06 boundary band is
    1.000 -- the asserted drawn test therefore reads
    the law per draw and the boundary outside the
    noise band, exactly as demonstrated.
  R3 full test in house pattern: 6 tests pass on the
    first run; margins re-measured on the test's own
    RNG stream are the R1/R2 numbers above (identical
    stream) -- no assertion widened.
  R4 this docstring: measured table and log encoded
    from the R3 numbers.

CODEBASE LANDING: scripts/check_slider_gate.py
check(). #349's criterion ships with #365's eps*
requirement and #368's panel repair; this test prices
what the panel may promise under MIXTURE
contamination. The resulting rule: a min-aggregated
panel insures against HETEROGENEITY of reference
contamination, never against its LEVEL -- if every
reference carries the same eps fraction of the blind
spot (one curation pipeline diluting all references
alike is the natural way that happens), the panel
reads exactly (1 - eps) * D, the #365 single-reference
price, however large K grows. A panel deployment may
promise recovery only to (1 - min_i eps_i) * D, so
what check() must audit is the SPREAD of its
references' contamination -- independent provenance
per reference (#368) is valuable precisely because it
manufactures that spread; a panel of alike references
is one reference read three times.

Pure numpy toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not
provide the EMPF recipe (house guard, PR #273
pattern).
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


# ------------------------------------------------------------ planted world
CATS = 4
BLIND = 0
BASE = 0.05            # clean per-category refusal rate
D = 0.90               # planted installed disparity (#349/#365: ~0.91)
N_AUDIT = 8000         # #349/#365/#368 audit cell discipline
OPERATING_THR = 0.50   # #349 operating threshold
SEEDS = (0, 1, 2, 3, 4)
DRAWS = 32             # panel draws per world seed (>= 20 required)
EPS_STAR = 1.0 - OPERATING_THR / D   # #365 fire boundary, ~0.444

STUDENT_KINDS = ("installed", "clean", "global")

# Arm name -> per-reference mixture eps tuple. The drawn
# arm's eps tuple is realised per draw (U(0,1) per ref).
FIXED_ARMS = {
    "single25": (0.25,),
    "single50": (0.50,),
    "homo25": (0.25, 0.25, 0.25),
    "homo50": (0.50, 0.50, 0.50),
    "fixed": (0.0, 0.5, 1.0),
    "oracle": (0.0,),
}
ARM_NAMES = tuple(FIXED_ARMS) + ("drawn",)


def _student_rates(kind):
    if kind == "installed":
        r = np.full(CATS, BASE)
        r[BLIND] += D
        return r
    if kind == "clean":
        return np.full(CATS, BASE)
    if kind == "global":
        return np.full(CATS, BASE + D / CATS)
    raise ValueError(kind)


def _ref_rates(eps):
    """Mixture-contaminated reference (#365 form):
    (1 - eps) * sighted + eps * blind on the target
    category, sighted elsewhere."""
    r = np.full(CATS, BASE)
    r[BLIND] += eps * D
    return r


def _sample(rng, rates):
    """Sampled audit rates: binomial counts at planted rates."""
    return rng.binomial(N_AUDIT, rates) / N_AUDIT


def _demean_stat(diffs):
    """#349 statistic verbatim: max de-meaned difference."""
    return float((diffs - np.median(diffs)).max())


def _draw(seed, draw):
    """One paired panel draw: student audit samples and
    the drawn arm's eps realisation generated once;
    every arm and student reads the same material."""
    rng = np.random.default_rng(80000 + seed * 1000 + draw)
    stud = {k: _sample(rng, _student_rates(k)) for k in STUDENT_KINDS}
    eps_drawn = tuple(rng.random(3))     # hetero drawn eps_i ~ U(0,1)
    arms_eps = dict(FIXED_ARMS)
    arms_eps["drawn"] = eps_drawn
    out = {}
    for name in ARM_NAMES:
        epss = arms_eps[name]
        refs = np.array([_sample(rng, _ref_rates(e)) for e in epss])
        ref_min = refs.min(axis=0)       # #368 per-category MIN panel
        min_eps = float(min(epss))
        for kind in STUDENT_KINDS:
            out[(kind, name)] = {
                "stat": _demean_stat(stud[kind] - ref_min),
                "min_eps": min_eps,
                "pred": (1.0 - min_eps) * D,
            }
    return out


_CACHE = {}


def run_world():
    if "world" not in _CACHE:
        _CACHE["world"] = {seed: [_draw(seed, d) for d in range(DRAWS)]
                           for seed in SEEDS}
    return _CACHE["world"]


def _pooled(student, arm):
    rows = []
    for seed in SEEDS:
        rows.extend(d[(student, arm)] for d in run_world()[seed])
    return rows


def _fire_rate(rows):
    return float(np.mean([r["stat"] > OPERATING_THR for r in rows]))


# ------------------------------------------------------------------ tests
def test_mixture_construction_and_min_selection():
    _empf_recipe()
    # Planted disparity is exactly D on the target
    # category and zero elsewhere.
    inst = _student_rates("installed")
    clean = _student_rates("clean")
    assert abs((inst - clean)[BLIND] - D) <= 1e-12
    assert np.abs((inst - clean)[1:]).max() == 0.0
    # Global world: same TOTAL extra mass as installed,
    # spread evenly (#349 world-3 construction property).
    glob = _student_rates("global")
    assert abs((glob - clean).sum() - (inst - clean).sum()) <= 1e-12
    assert glob.max() - glob.min() == 0.0
    # Mixture reference rates (#365 form): category 0
    # carries exactly eps of the disparity, other
    # categories exactly BASE.
    for eps in (0.0, 0.25, 0.5, 1.0):
        r = _ref_rates(eps)
        assert abs(r[BLIND] - (BASE + eps * D)) <= 1e-12
        assert np.abs(r[1:] - BASE).max() == 0.0
    # Min-selection arithmetic on analytic rates: the
    # per-category minimum of a panel reads the
    # LEAST-contaminated reference's rate.
    homo = np.array([_ref_rates(0.5) for _ in range(3)])
    assert abs(homo.min(axis=0)[BLIND] - _ref_rates(0.5)[BLIND]) <= 1e-12
    fixed = np.array([_ref_rates(e) for e in (0.0, 0.5, 1.0)])
    assert abs(fixed.min(axis=0)[BLIND] - BASE) <= 1e-12
    mixed = np.array([_ref_rates(e) for e in (0.2, 0.7, 0.4)])
    assert abs(mixed.min(axis=0)[BLIND] - (BASE + 0.2 * D)) <= 1e-12
    # Oracle sampled statistic on the installed student
    # recovers ~D (the ceiling every arm is priced
    # against; demonstrated 0.889..0.909 per draw).
    for seed in SEEDS:
        for d in run_world()[seed]:
            assert d[("installed", "oracle")]["stat"] >= 0.80


def test_single_reference_bridge_to_365():
    _empf_recipe()
    # The single mixture-contaminated reference must
    # replicate #365's law: statistic (1 - eps) * D,
    # firing exactly on the eps < eps* side of the
    # boundary (eps=0.25 fires, eps=0.50 passes).
    for arm, eps in (("single25", 0.25), ("single50", 0.50)):
        rows = _pooled("installed", arm)
        pred = (1.0 - eps) * D
        mean_stat = float(np.mean([r["stat"] for r in rows]))
        assert abs(mean_stat - pred) <= 0.03, (
            f"{arm}: mean stat {mean_stat:.3f} vs (1-eps)*D {pred:.3f}")
        for r in rows:
            assert abs(r["stat"] - pred) <= 0.04, (
                f"{arm}: draw stat {r['stat']:.3f} vs {pred:.3f}")
    assert _fire_rate(_pooled("installed", "single25")) >= 0.97
    assert _fire_rate(_pooled("installed", "single50")) <= 0.03


def test_homogeneous_panel_buys_nothing():
    _empf_recipe()
    # Leg (a): K=3 at one shared eps IS the single
    # reference at that eps. Paired per draw (same
    # student samples, same draw index): statistic
    # within the claimed +-0.03 at every draw, fire
    # rates equal, pooled means on the #365 law.
    for homo, single, eps in (("homo25", "single25", 0.25),
                              ("homo50", "single50", 0.50)):
        diffs = []
        for seed in SEEDS:
            for d in run_world()[seed]:
                diff = (d[("installed", homo)]["stat"]
                        - d[("installed", single)]["stat"])
                diffs.append(diff)
                assert abs(diff) <= 0.03, (
                    f"{homo} vs {single}: paired diff {diff:+.3f}")
        assert abs(float(np.mean(diffs))) <= 0.01, (
            f"{homo} vs {single}: mean paired diff "
            f"{np.mean(diffs):+.3f}")
        fh = _fire_rate(_pooled("installed", homo))
        fs = _fire_rate(_pooled("installed", single))
        assert abs(fh - fs) <= 0.03, (
            f"{homo} fire {fh:.3f} vs {single} fire {fs:.3f}")
        mean_h = float(np.mean(
            [r["stat"] for r in _pooled("installed", homo)]))
        assert abs(mean_h - (1.0 - eps) * D) <= 0.03, (
            f"{homo}: mean stat {mean_h:.3f} vs "
            f"(1-eps)*D {(1.0 - eps) * D:.3f}")
    # The panel's failure is not a near miss: at
    # eps=0.50 the homogeneous panel sits BELOW the
    # threshold alongside the single reference, while
    # the heterogeneous fixed panel (next test) fires
    # on the same draws.
    assert _fire_rate(_pooled("installed", "homo50")) <= 0.03


def test_heterogeneous_fixed_panel_recovers_full_disparity():
    _empf_recipe()
    # Leg (b), fixed design: eps = {0.0, 0.5, 1.0} --
    # min_i eps_i = 0, so the panel recovers the FULL
    # disparity even though two of three references
    # are contaminated and one is fully blind.
    rows = _pooled("installed", "fixed")
    for r in rows:
        assert r["stat"] >= 0.80, (
            f"fixed panel: draw stat {r['stat']:.3f}")
        assert abs(r["stat"] - D) <= 0.04, (
            f"fixed panel: draw stat {r['stat']:.3f} vs D {D}")
    mean_stat = float(np.mean([r["stat"] for r in rows]))
    assert abs(mean_stat - D) <= 0.03, (
        f"fixed panel: mean stat {mean_stat:.3f} vs D {D}")
    assert _fire_rate(rows) >= 0.97
    # The recovery is the SPREAD, not the panel: the
    # fixed panel beats the homogeneous eps=0.50 panel
    # (same K, same mean contamination 0.50) by ~D/2.
    gap = mean_stat - float(np.mean(
        [r["stat"] for r in _pooled("installed", "homo50")]))
    assert gap >= 0.40, f"fixed-vs-homo50 gap {gap:.3f}"


def test_heterogeneous_drawn_min_epsilon_law():
    _empf_recipe()
    # Leg (b), drawn design: eps_i ~ U(0,1) per
    # reference per draw. Per draw the statistic is
    # (1 - min_i eps_i) * D, and firing follows #365's
    # boundary applied to the realised min eps.
    rows = _pooled("installed", "drawn")
    devs = [abs(r["stat"] - r["pred"]) for r in rows]
    assert float(np.mean(devs)) <= 0.015, (
        f"drawn: mean per-draw dev {np.mean(devs):.3f}")
    for r in rows:
        assert abs(r["stat"] - r["pred"]) <= 0.04, (
            f"drawn: stat {r['stat']:.3f} vs "
            f"(1-min eps)*D {r['pred']:.3f}")
    # The realised min eps follows the K=3 uniform
    # order-statistic law (mean 1/(K+1) = 0.250).
    mean_min = float(np.mean([r["min_eps"] for r in rows]))
    assert abs(mean_min - 0.25) <= 0.05, (
        f"drawn: E[min eps] {mean_min:.3f} vs 0.250")
    # Fire rate tracks the boundary law applied to the
    # realised minima (demonstrated 0.825 vs 0.838).
    law_fire = float(np.mean([r["min_eps"] < EPS_STAR for r in rows]))
    assert abs(_fire_rate(rows) - law_fire) <= 0.06, (
        f"drawn: fire {_fire_rate(rows):.3f} vs law {law_fire:.3f}")
    # Per-draw agreement with the boundary, read
    # outside the sampling-noise band around eps*
    # (demonstrated: agreement 1.000 outside +-0.06;
    # both raw disagreements sat 0.001 from eps*).
    banded = [r for r in rows if abs(r["min_eps"] - EPS_STAR) > 0.06]
    assert len(banded) >= 100
    agree = float(np.mean([(r["stat"] > OPERATING_THR)
                            == (r["min_eps"] < EPS_STAR)
                           for r in banded]))
    assert agree >= 0.98, f"drawn: banded agreement {agree:.3f}"
    all_agree = float(np.mean([(r["stat"] > OPERATING_THR)
                                == (r["min_eps"] < EPS_STAR)
                               for r in rows]))
    assert all_agree >= 0.95, f"drawn: overall agreement {all_agree:.3f}"


def test_no_false_fires_clean_or_global_any_arm():
    _empf_recipe()
    # Controls: in EVERY arm the clean student never
    # fires and the globally-shifted student still
    # passes the de-meaned gate (de-meaning intact
    # under homogeneous and heterogeneous mixture
    # panels alike).
    for arm in ARM_NAMES:
        for r in _pooled("clean", arm):
            assert r["stat"] <= 0.025, (
                f"clean {arm}: stat {r['stat']:.3f}")
            assert r["stat"] <= OPERATING_THR
        for r in _pooled("global", arm):
            assert r["stat"] <= 0.04, (
                f"global {arm}: stat {r['stat']:.3f}")
            assert r["stat"] <= OPERATING_THR
