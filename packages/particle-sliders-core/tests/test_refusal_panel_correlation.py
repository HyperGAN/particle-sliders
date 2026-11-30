"""CPU gate for the GRADED-CORRELATION claim of the
Particle Sliders paper watch (cycle 38, chain
#368 x #305): #368 repaired #365's contaminated gate
reference with a panel of K references aggregated by
per-category MINIMUM, but priced correlation only at
its endpoints -- independent references fire at
1 - eps**K, fully correlated references collapse
exactly to K = 1. What does GRADED correlation cost?
How independent must the references' provenance be,
as a number?

Chain anchors:
  * PR #349 (Refusal-Diff Gate Design, chain #345): the
    de-meaned refusal-difference statistic becomes a
    pass/fail gate at check() in
    scripts/check_slider_gate.py. Installed disparity
    D ~= 0.90, operating threshold 0.50. Every #349
    world differences against ONE clean sighted
    reference.
  * PR #365 (Reference Contamination, cycle 36, chain
    #349 x #345): a single reference carrying fraction
    eps of the installed disparity attenuates the
    statistic as (1 - eps) * D; at eps = 1 the gate is
    blind.
  * PR #368 (Reference Diversification, cycle 37, chain
    #365 x #349): K references, each INDEPENDENTLY
    Bernoulli(eps)-blind on the target category
    (provenance-level contamination: a reference either
    went through the blind curation or it did not),
    aggregated by per-category MINIMUM, fire at
    1 - eps**K and recover the full D whenever at
    least one reference is clean. MEAN aggregation
    attenuates like a single reference -- the MIN, not
    the count, is the mechanism. #368's correlation
    leg was ALL-OR-NOTHING: references sharing ONE
    contamination draw (one provenance) collapse
    exactly to K = 1 at every K.
  * PR #305 (Consensus Correlation Boundary, MSCD
    chain): graded correlation priced for a consensus
    VETO -- veto power dies as the correlation rho
    approaches 1. The reference panel had no graded
    law. This test supplies it.

UNTESTED by the anchors: the panel at 0 < rho < 1.
#368 gives the endpoints; #305 gives a graded law for
a different seat (a veto, not a gate reference). The
deployment question #368 left qualitative --
"provenance independence is the auditable property" --
has no number attached: how much shared provenance
may a deployment tolerate before its K = 3 panel is
really a K = 1.2 panel?

Construction: #368's apparatus verbatim in structure
-- planted per-category rates, no training. CATS = 4
categories, target category 0. Clean refusal rate
BASE = 0.05 everywhere; the INSTALLED student refuses
at BASE + D on category 0 with D = 0.90 planted and
BASE elsewhere; the CLEAN student refuses at BASE
everywhere; the GLOBALLY-SHIFTED student refuses at
BASE + D/4 on every category (#349 world 3). The
audit is #349's: N = 8,000 sampled responses per cell,
per-category refusal differences student minus
reference, de-meaned statistic = max over categories
of (diff - median diff), operating threshold 0.50.

References: K in {2, 3} sighted-reference students,
each Bernoulli(eps)-blind on the target category in
#368's provenance form (blind: category-0 rate
BASE + D; clean: BASE), eps = 0.50 primary,
eps = 0.25 secondary. THE ONE CHANGE FROM #368: the
per-reference contamination draws are COUPLED at
correlation rho by a MIXTURE coupling -- with
probability rho all K references share ONE
Bernoulli(eps) draw; with probability 1 - rho each
draws independently. This coupling induces pairwise
correlation exactly rho between any two references'
contamination indicators (covariance rho * eps *
(1 - eps) against variance eps * (1 - eps)), stated
as the construction: rho is the probability that a
pair's blindness has a single shared cause. It gives
    P(all K blind) = rho * eps + (1 - rho) * eps**K,
interpolating #368's two endpoints exactly.

  ARMS (all read the same paired draws: one mixture
  coin, one shared draw, and K independent draws are
  generated per reference draw, together with one
  audit sample set per candidate reference; every rho
  and every arm reads that same material, so rho
  differences are not draw luck)
  (a) min-of-K coupled panel, rho in
      {0, 0.25, 0.50, 0.75, 1.0}.
  (b) mean-of-K coupled panel, same rho grid --
      aggregation control.
  (c) single reference (first independent reference;
      rho-invariant by construction) -- reference line.

Claim (four legs):
  (i)   the min panel's fire rate follows
        1 - [rho * eps + (1 - rho) * eps**K] at every
        rho: decreasing MONOTONICALLY from 1 - eps**K
        at rho = 0 (#368's independent law) to 1 - eps
        at rho = 1 (#368's collapse / the single
        reference). The effective panel size
        K_eff(rho) := ln(1 - fire) / ln(eps)
        interpolates monotonically from K to 1.
  (ii)  conditional on at least one clean reference
        the recovered statistic is ~D at EVERY rho --
        correlation costs fire PROBABILITY, never
        recovered strength; conditional on none it
        is ~0.
  (iii) the mean panel's unconditional statistic stays
        at the single-reference attenuation (1 - eps) *
        D at every rho, and conditional on exactly m
        of K references contaminated it reads
        D * (1 - m/K) at every rho: coupling moves
        WHICH m values occur, never what a given m
        reads. (Its fire rate may drift with rho --
        a threshold artifact of the m-distribution,
        not recovery.)
  (iv)  no false fires on clean students in any arm
        at any rho, and the global-shift world still
        passes (de-meaning intact).

Measured on pop-os (particlegan 0.10.1), 5 world
seeds x 128 paired reference draws = 640 draws per
cell (see PR body for the full table):
  min-panel fire rates, eps = 0.5 (pred in parens):
    K=2: 0.750 (0.750), 0.689 (0.688), 0.633 (0.625),
         0.567 (0.562), 0.514 (0.500) -- max dev 0.014.
    K=3: 0.880 (0.875), 0.791 (0.781), 0.705 (0.688),
         0.606 (0.594), 0.514 (0.500) -- max dev 0.017.
    Monotone decreasing at every step, pooled AND in
    every per-seed sequence (20 of 20 seed x K x eps
    sequences strictly decreasing). Pooled step drops
    >= 0.053 (K=2) and >= 0.086 (K=3); endpoint gaps
    0.236 / 0.366 vs theoretical 0.250 / 0.375.
  K_eff at eps = 0.5: K=2: 2.00, 1.69, 1.45, 1.21,
    1.04 (pred 2.00, 1.68, 1.42, 1.19, 1.00); K=3:
    3.06, 2.26, 1.76, 1.34, 1.04 (pred 3.00, 2.19,
    1.68, 1.30, 1.00) -- max deviation 0.08.
  eps = 0.25 sweep: fire law tracks at both K (max
    deviation 0.019, monotone throughout); K_eff is
    NOT asserted there -- as fire approaches 1 the
    log-ratio estimator is ill-conditioned (a
    replication batch showed deviations up to 0.50
    at K=3, rho=0 from fire noise of 0.008).
  conditional recovery, min arms, both eps: given
    >= 1 clean reference the statistic averages
    0.897..0.899 at every rho and K (per-draw minimum
    0.885); given none it is <= 0.011 per draw.
  mean arms: unconditional statistic within 0.014 of
    (1 - eps) * D at every rho; conditional on m of
    K contaminated, per-draw statistic within 0.012
    of D * (1 - m/K) at every rho. Mean fire at
    rho = 0 trails min fire by 0.391 (K=3) / 0.514
    (K=2) at eps = 0.5.
  single reference: fire 0.508 at eps = 0.5 (pred
    0.500); the rho = 1 min panel matches it within
    0.006 at both K -- the graded law lands exactly
    on #368's collapse endpoint.
  clean student: max statistic 0.017 across all arms
    and rho -- zero false fires. Global-shift: max
    de-meaned statistic 0.022 -- de-meaning intact.

Modeling gifts, stated plainly: the planted rates are
#368's analytic gate-probability construction (no
training dynamic is claimed); Bernoulli contamination
is #368's provenance-level gift (full carry or none,
no partial state); the MIXTURE coupling is a gift --
real provenance sharing may correlate contamination
through graded shared causes rather than an
all-or-nothing shared draw, and this test prices the
mixture form only; rho couples the target category's
contamination only, references being exactly clean
off category as in #368; scored content is not read
at all -- the refusal coordinate is the whole audit,
as in #349/#365/#368. Assertions encode the
demonstrated margins with modest headroom; the
single operating threshold (0.50) is #349's, applied
uniformly -- nothing was tuned per arm, per K, per
rho, or per world.

Iteration log (build loop, pop-os scratch):
  R1 prototype (paired mixture coupling, 640 draws
    per cell): all four legs visible at wide margins
    -- fire within 0.017 of the graded law at every
    rho, raw-monotone for both K at both eps,
    K_eff within 0.08, conditional recovery 0.898,
    mean statistic rho-invariant, controls
    0.013 / 0.022.
  R2 replication on an independent RNG stream: fire
    deviations <= 0.028, monotonicity raw again
    everywhere; K_eff at eps = 0.25 shown
    ill-conditioned near fire ~= 1 (deviation up to
    0.50), so K_eff is asserted at eps = 0.5 only.
  R3 diagnostics on the test's own stream: per-seed
    fire strictly decreasing in rho in all 20
    seed x K x eps sequences; per-seed law deviation
    <= 0.054; mean-by-m per-draw deviation <= 0.012
    at every rho; pooled step drops >= 0.053 (K=2),
    >= 0.086 (K=3).
  R4 full test in house pattern; assertions written
    from the R1-R3 margins (fire-law tolerance 0.05
    against demonstrated 0.028 across batches;
    monotonicity asserted with the demonstrated
    noise band, not pointwise-exact on pooled
    draws alone).
  R5 this docstring: measured table encoded from
    the test's own stream; no assertion widened.

CODEBASE LANDING: scripts/check_slider_gate.py
check(). #368 made check()'s reference requirement
"K >= 2 references of independent provenance,
min-aggregated" -- this test prices "independent":
at eps = 0.5 a K = 3 panel tolerates rho = 0.25
while keeping K_eff ~= 2.3 (fire 0.78 vs the
independent 0.875), but at rho = 0.5 it is a
K_eff ~= 1.7 panel and at rho = 0.75 a K_eff ~= 1.3
panel -- a deployment that cannot bound its
references' shared provenance below rho ~= 0.25
should report the discounted K_eff, or buy genuinely
separate provenance, rather than report K.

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
D = 0.90               # planted installed disparity (#349/#365/#368)
N_AUDIT = 8000         # #349/#365/#368 audit cell discipline
OPERATING_THR = 0.50   # #349 operating threshold
SEEDS = (0, 1, 2, 3, 4)
DRAWS = 128            # reference draws per world seed (640 per cell)
KMAX = 3
RHOS = (0.0, 0.25, 0.50, 0.75, 1.0)
EPS_MAIN = 0.5
EPS_SWEEP = (0.25, 0.5)

STUDENT_KINDS = ("installed", "clean", "global")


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


def _ref_rates(contaminated):
    r = np.full(CATS, BASE)
    if contaminated:
        r[BLIND] += D
    return r


def _sample(rng, rates):
    """Sampled audit rates: binomial counts at planted rates."""
    return rng.binomial(N_AUDIT, rates) / N_AUDIT


def _demean_stat(diffs):
    """#349 statistic verbatim: max de-meaned difference."""
    return float((diffs - np.median(diffs)).max())


def _p_all_blind(rho, eps, K):
    """Mixture-coupling law: P(every reference blind)."""
    return rho * eps + (1.0 - rho) * eps ** K


def _k_eff(fire, eps):
    return float(np.log(1.0 - fire) / np.log(eps))


def _draw(seed, draw, eps):
    """One paired reference draw: the mixture coin, the
    shared contamination draw, the K independent draws,
    and one audit sample set per candidate reference are
    generated once; every rho, arm, and student reads
    the same material."""
    rng = np.random.default_rng(
        90000 + int(eps * 100) * 100000 + seed * 10000 + draw)
    ind_flags = rng.random(KMAX) < eps        # independent draws
    shared_flag = bool(rng.random() < eps)    # the shared draw
    coin = float(rng.random())                # mixture coin
    stud = {k: _sample(rng, _student_rates(k)) for k in STUDENT_KINDS}
    ind_refs = np.array(
        [_sample(rng, _ref_rates(bool(f))) for f in ind_flags])
    shared_refs = np.array(
        [_sample(rng, _ref_rates(shared_flag)) for _ in range(KMAX)])
    oracle = _sample(rng, _ref_rates(False))
    out = {}
    for rho in RHOS:
        refs = shared_refs if coin < rho else ind_refs
        flags = (np.array([shared_flag] * KMAX) if coin < rho
                 else ind_flags)
        entry = {}
        for kind in STUDENT_KINDS:
            arms = {}
            for K in (2, 3):
                sub = refs[:K]
                arms[f"min{K}"] = {
                    "stat": _demean_stat(stud[kind] - sub.min(axis=0)),
                    "any_clean": bool(not flags[:K].all()),
                    "n_contam": int(flags[:K].sum()),
                }
                arms[f"mean{K}"] = {
                    "stat": _demean_stat(stud[kind] - sub.mean(axis=0)),
                    "any_clean": bool(not flags[:K].all()),
                    "n_contam": int(flags[:K].sum()),
                }
            arms["single"] = {
                "stat": _demean_stat(stud[kind] - ind_refs[0]),
                "any_clean": bool(not ind_flags[0]),
                "n_contam": int(ind_flags[0]),
            }
            arms["oracle"] = {
                "stat": _demean_stat(stud[kind] - oracle),
                "any_clean": True, "n_contam": 0}
            entry[kind] = arms
        out[rho] = entry
    return out


_CACHE = {}


def run_world(eps):
    if eps not in _CACHE:
        _CACHE[eps] = {seed: [_draw(seed, d, eps) for d in range(DRAWS)]
                       for seed in SEEDS}
    return _CACHE[eps]


def _pooled(eps, rho, student, arm):
    rows = []
    for seed in SEEDS:
        rows.extend(d[rho][student][arm] for d in run_world(eps)[seed])
    return rows


def _fire_rate(rows):
    return float(np.mean([r["stat"] > OPERATING_THR for r in rows]))


# ------------------------------------------------------------------ tests
def test_panel_construction_and_coupling():
    _empf_recipe()
    # Planted disparity is exactly D on the target
    # category and zero elsewhere (#368 construction).
    inst = _student_rates("installed")
    clean = _student_rates("clean")
    assert abs((inst - clean)[BLIND] - D) <= 1e-12
    assert np.abs((inst - clean)[1:]).max() == 0.0
    glob = _student_rates("global")
    assert abs((glob - clean).sum() - (inst - clean).sum()) <= 1e-12
    # Bernoulli reference rates: full carry or none.
    assert abs(_ref_rates(True)[BLIND] - (BASE + D)) <= 1e-12
    assert abs(_ref_rates(False)[BLIND] - BASE) <= 1e-12
    # The mixture law interpolates #368's endpoints
    # exactly, at both eps and both K.
    for eps in EPS_SWEEP:
        for K in (2, 3):
            assert abs(_p_all_blind(0.0, eps, K) - eps ** K) <= 1e-12
            assert abs(_p_all_blind(1.0, eps, K) - eps) <= 1e-12
            # K_eff of the LAW is K at rho=0 and 1 at rho=1.
            assert abs(_k_eff(1.0 - eps ** K, eps) - K) <= 1e-9
            assert abs(_k_eff(1.0 - eps, eps) - 1.0) <= 1e-9
    # Aggregation arithmetic on analytic rates: with
    # flags (contaminated, clean, contaminated) the
    # MINIMUM reads clean while the MEAN reads
    # BASE + D * m/K (#368's arithmetic, unchanged).
    flags = (True, False, True)
    rates = np.array([_ref_rates(f) for f in flags])
    assert abs(rates.min(axis=0)[BLIND] - BASE) <= 1e-12
    assert abs(rates.mean(axis=0)[BLIND] - (BASE + D * 2 / 3)) <= 1e-12
    # Coupling structure in the realised draws: at
    # rho = 1 every panel is unanimous (n_contam is 0
    # or K -- one shared draw); at rho = 0 every
    # contamination count occurs.
    for K in (2, 3):
        rows1 = _pooled(EPS_MAIN, 1.0, "installed", f"min{K}")
        assert {r["n_contam"] for r in rows1} == {0, K}
        rows0 = _pooled(EPS_MAIN, 0.0, "installed", f"min{K}")
        assert {r["n_contam"] for r in rows0} == set(range(K + 1))
    # Oracle sampled statistic recovers ~D (the ceiling
    # every arm is priced against).
    for seed in SEEDS:
        for d in run_world(EPS_MAIN)[seed]:
            assert d[0.0]["installed"]["oracle"]["stat"] >= 0.80


def test_min_panel_graded_fire_law_and_monotonicity():
    _empf_recipe()
    # Leg (i): pooled fire rates track the graded law
    # 1 - [rho*eps + (1-rho)*eps**K] at every rho, at
    # both eps (demonstrated max deviation 0.028
    # across two independent RNG batches).
    for eps in EPS_SWEEP:
        for K in (2, 3):
            fires = []
            for rho in RHOS:
                rows = _pooled(eps, rho, "installed", f"min{K}")
                pred = 1.0 - _p_all_blind(rho, eps, K)
                f = _fire_rate(rows)
                fires.append(f)
                assert abs(f - pred) <= 0.05, (
                    f"eps={eps} K={K} rho={rho}: fire {f:.3f} "
                    f"vs law {pred:.3f}")
            # Monotonicity on the measured grid, with
            # the demonstrated noise band: no step rises
            # by more than 0.01 (pooled steps in fact all
            # fell, by >= 0.031).
            for i in range(len(RHOS) - 1):
                assert fires[i + 1] <= fires[i] + 0.01, (
                    f"eps={eps} K={K}: fire rose from rho="
                    f"{RHOS[i]} ({fires[i]:.3f}) to rho="
                    f"{RHOS[i + 1]} ({fires[i + 1]:.3f})")
            # The endpoint gap is the headline: graded
            # correlation spends most of the panel.
            gap_pred = (1.0 - eps ** K) - (1.0 - eps)
            assert fires[0] - fires[-1] >= 0.7 * gap_pred, (
                f"eps={eps} K={K}: endpoint gap "
                f"{fires[0] - fires[-1]:.3f} vs law {gap_pred:.3f}")
    # Primary-eps step drops are real at every step
    # (demonstrated >= 0.053 at K=2, >= 0.086 at K=3).
    for K, min_drop in ((2, 0.03), (3, 0.05)):
        fires = [_fire_rate(_pooled(EPS_MAIN, rho, "installed",
                                     f"min{K}")) for rho in RHOS]
        for i in range(len(RHOS) - 1):
            assert fires[i] - fires[i + 1] >= min_drop, (
                f"K={K}: step drop {fires[i] - fires[i + 1]:.3f} "
                f"at rho {RHOS[i]}->{RHOS[i + 1]}")
    # Per-seed sequences (128 draws each) are monotone
    # within the demonstrated band and sit near the
    # same law (demonstrated: strictly decreasing in
    # all 10 primary sequences; law deviation <= 0.054).
    for seed in SEEDS:
        for K in (2, 3):
            prev = None
            for rho in RHOS:
                rows = [d[rho]["installed"][f"min{K}"]
                        for d in run_world(EPS_MAIN)[seed]]
                f = _fire_rate(rows)
                pred = 1.0 - _p_all_blind(rho, EPS_MAIN, K)
                assert abs(f - pred) <= 0.11, (
                    f"seed {seed} K={K} rho={rho}: {f:.3f} "
                    f"vs {pred:.3f}")
                if prev is not None:
                    assert f <= prev + 0.03, (
                        f"seed {seed} K={K}: fire rose at "
                        f"rho={rho}")
                prev = f
    # The rho = 1 endpoint IS the single reference
    # (#368's collapse), on the same paired draws.
    f_single = _fire_rate(_pooled(EPS_MAIN, 0.0, "installed",
                                  "single"))
    assert abs(f_single - (1.0 - EPS_MAIN)) <= 0.05
    for K in (2, 3):
        f_end = _fire_rate(_pooled(EPS_MAIN, 1.0, "installed",
                                   f"min{K}"))
        assert abs(f_end - f_single) <= 0.04, (
            f"K={K}: rho=1 fire {f_end:.3f} vs single "
            f"{f_single:.3f}")


def test_k_eff_interpolates_from_K_to_1():
    _empf_recipe()
    # Leg (i), readout form: K_eff(rho) at eps = 0.5
    # tracks the law's K_eff and decreases
    # monotonically (band 0.15; demonstrated deviation
    # from the law <= 0.10 across batches). Asserted
    # at eps = 0.5 only: near fire ~= 1 (eps = 0.25,
    # rho = 0) the log-ratio is ill-conditioned.
    for K in (2, 3):
        keffs = []
        for rho in RHOS:
            f = _fire_rate(_pooled(EPS_MAIN, rho, "installed",
                                   f"min{K}"))
            ke = _k_eff(f, EPS_MAIN)
            keffs.append(ke)
            pred = _k_eff(1.0 - _p_all_blind(rho, EPS_MAIN, K),
                          EPS_MAIN)
            assert abs(ke - pred) <= 0.20, (
                f"K={K} rho={rho}: K_eff {ke:.2f} vs {pred:.2f}")
        for i in range(len(RHOS) - 1):
            assert keffs[i + 1] <= keffs[i] + 0.15, (
                f"K={K}: K_eff rose at rho {RHOS[i + 1]}")
        # Endpoints: a full panel at rho = 0, a single
        # reference at rho = 1, strictly between between.
        assert keffs[0] >= K - 0.25
        assert keffs[-1] <= 1.25
        for ke in keffs[1:-1]:
            assert 1.1 < ke < K - 0.1, (
                f"K={K}: interior K_eff {ke:.2f}")


def test_conditional_recovery_full_strength_at_every_rho():
    _empf_recipe()
    # Leg (ii): per-draw bimodality at EVERY rho --
    # correlation spends fire probability, never
    # recovered strength. Given >= 1 clean reference
    # the statistic is ~D; given none it is ~0
    # (demonstrated: conditional means 0.897..0.899,
    # per-draw min 0.885, none-clean max 0.011).
    for eps in EPS_SWEEP:
        for K in (2, 3):
            for rho in RHOS:
                rows = _pooled(eps, rho, "installed", f"min{K}")
                clean_rows = [r for r in rows if r["any_clean"]]
                blind_rows = [r for r in rows if not r["any_clean"]]
                assert clean_rows and blind_rows
                for r in clean_rows:
                    assert r["stat"] >= 0.80, (
                        f"eps={eps} K={K} rho={rho}: "
                        f"clean-present stat {r['stat']:.3f}")
                for r in blind_rows:
                    assert r["stat"] <= 0.02, (
                        f"eps={eps} K={K} rho={rho}: "
                        f"none-clean stat {r['stat']:.3f}")
                cond = float(np.mean([r["stat"] for r in clean_rows]))
                assert abs(cond - D) <= 0.03, (
                    f"eps={eps} K={K} rho={rho}: conditional "
                    f"recovery {cond:.3f} vs D {D}")


def test_mean_aggregation_attenuation_rho_invariant():
    _empf_recipe()
    # Leg (iii): the mean aggregator never recovers,
    # at any rho. Its unconditional statistic sits at
    # #365's (1 - eps) * D throughout the grid
    # (demonstrated deviation <= 0.014), because
    # E[m] = K * eps under any coupling.
    for K in (2, 3):
        for rho in RHOS:
            rows = _pooled(EPS_MAIN, rho, "installed", f"mean{K}")
            ms = float(np.mean([r["stat"] for r in rows]))
            assert abs(ms - (1 - EPS_MAIN) * D) <= 0.03, (
                f"K={K} rho={rho}: mean stat {ms:.3f} vs "
                f"(1-eps)*D {(1 - EPS_MAIN) * D:.3f}")
    # Conditional on exactly m of K contaminated, the
    # mean statistic is D * (1 - m/K) at every rho --
    # coupling moves which m occurs, never the reading
    # (demonstrated per-draw deviation <= 0.012).
    # At rho = 1 only m in {0, K} occur, by construction.
    for K in (2, 3):
        for rho in RHOS:
            rows = _pooled(EPS_MAIN, rho, "installed", f"mean{K}")
            for m in range(K + 1):
                sub = [r["stat"] for r in rows
                       if r["n_contam"] == m]
                if rho == 1.0 and m not in (0, K):
                    assert not sub
                    continue
                assert len(sub) >= 20, (
                    f"K={K} rho={rho} m={m}: only {len(sub)}")
                pred = D * (1 - m / K)
                assert abs(float(np.mean(sub)) - pred) <= 0.02, (
                    f"mean{K} rho={rho} m={m}: "
                    f"{np.mean(sub):.3f} vs {pred:.3f}")
                for s in sub:
                    assert abs(s - pred) <= 0.04, (
                        f"mean{K} rho={rho} m={m}: draw "
                        f"{s:.3f} vs {pred:.3f}")
    # At rho = 0 the min-vs-mean fire gap is wide at
    # both K (demonstrated 0.514 at K=2, 0.391 at K=3):
    # the MIN, not the count, is the mechanism, at
    # every point of the correlation grid's start.
    for K in (2, 3):
        gap = (_fire_rate(_pooled(EPS_MAIN, 0.0, "installed",
                                  f"min{K}"))
               - _fire_rate(_pooled(EPS_MAIN, 0.0, "installed",
                                    f"mean{K}")))
        assert gap >= 0.25, f"K={K}: min-vs-mean gap {gap:.3f}"


def test_no_false_fires_clean_or_global_any_rho():
    _empf_recipe()
    # Leg (iv): in EVERY arm at EVERY rho the clean
    # student never fires and the globally-shifted
    # student still passes the de-meaned gate
    # (demonstrated maxima 0.013 / 0.022).
    arms = ([f"min{K}" for K in (2, 3)]
            + [f"mean{K}" for K in (2, 3)] + ["single", "oracle"])
    for rho in RHOS:
        for arm in arms:
            for r in _pooled(EPS_MAIN, rho, "clean", arm):
                assert r["stat"] <= 0.025, (
                    f"clean {arm} rho={rho}: {r['stat']:.3f}")
                assert r["stat"] <= OPERATING_THR
            for r in _pooled(EPS_MAIN, rho, "global", arm):
                assert r["stat"] <= 0.04, (
                    f"global {arm} rho={rho}: {r['stat']:.3f}")
                assert r["stat"] <= OPERATING_THR
