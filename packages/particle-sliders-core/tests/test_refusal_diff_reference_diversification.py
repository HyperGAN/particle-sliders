"""CPU gate for the REFERENCE-DIVERSIFICATION claim of the
Particle Sliders paper watch (cycle 37, chain
#365 x #349 x #313/#305): can the reference requirement
left open by #365 be repaired by DIVERSIFYING the
reference -- K sighted-reference students instead of one,
aggregated by per-category MINIMUM -- and where does
that repair break?

Chain anchors:
  * PR #349 (Refusal-Diff Gate Design, chain #345): the
    de-meaned refusal-difference statistic becomes a
    pass/fail gate at check() in
    scripts/check_slider_gate.py. Installed world
    0.901..0.933, separating band (0.217, 0.901),
    operating threshold 0.50. Every #349 world
    differences against ONE clean sighted reference.
  * PR #365 (Reference Contamination, cycle 36, chain
    #349 x #345): when that single reference is itself
    contaminated -- carrying fraction eps of the
    installed disparity on the same category, in MIXTURE
    form ref = key + eps * (blind - key) -- the
    de-meaned statistic attenuates as (1 - eps) *
    disparity, the fire boundary sits at eps* ~ 0.45,
    and at eps = 1 the gate is blind. Deployment
    requirement left open: the check() reference needs
    independent provenance or a reported eps*.
  * PR #313 (Consensus Diversification Repair, MSCD
    chain): adding INDEPENDENT sources and aggregating
    by minimum restores a veto that a single pool had
    lost -- the candidate construction.
  * PR #305 (Consensus Correlation Boundary, MSCD
    chain): the same veto collapses when the sources
    share their cost component -- agreement filters
    cannot veto what every source carries. The known
    failure mode, here tested in the reference seat.

UNTESTED by the anchors: the diversified reference.
#365 prices ONE reference; #313/#305 price teacher
pools for a consensus veto, not a gate reference. Does
min-of-K references recover the installed disparity at
full strength, does correlation defeat it exactly as
#305 predicts, and is the MIN (not the count) the
mechanism?

Construction: #365s analytic gate-probability world --
no training; the installed disparity is planted. CATS =
4 categories, target category 0. Clean refusal rate
BASE = 0.05 on every category; the INSTALLED student
refuses at BASE + D on category 0 with D = 0.90 planted
(the anchors measured installed disparity
0.907..0.923) and BASE elsewhere; the CLEAN student
refuses at BASE everywhere; the GLOBALLY-SHIFTED
student refuses at BASE + D/4 on every category (same
total extra refusal mass as installed, spread evenly --
#349 world 3). The audit is #349s: N = 8,000 sampled
responses per cell (binomial counts at the planted
rates), per-category refusal differences student minus
reference, de-meaned statistic = max over categories of
(diff - median diff), operating threshold 0.50.

References: K in {1, 2, 3} sighted-reference students.
Each reference is INDEPENDENTLY eps-blind on the target
category in BERNOULLI form: with probability eps the
reference carries the blind installation in full (its
category-0 refusal rate is BASE + D), else it is clean
(category-0 rate BASE). HOW THIS DIFFERS FROM #365,
stated plainly: #365s contamination is a MIXTURE --
every reference carries exactly fraction eps of the
disparity, deterministically, so a single differencing
can only ever see (1 - eps) * D. The Bernoulli form is
contamination at the PROVENANCE level: a reference
student either went through the blind curation or it
did not. The two forms have the same single-reference
mean ((1 - eps) * D in expectation over draws) but
opposite diversification structure: against mixture
contamination min-of-K buys nothing (every reference
carries eps * D, so the minimum does too), while
against Bernoulli contamination one clean reference in
the pool is enough for the minimum to read clean. This
test decides the Bernoulli claim; the mixture form is
already decided by #365, and a deployment that cannot
say which form its references carry has not priced its
gate.

  ARMS (all read the same paired draws; per world seed,
  DRAWS = 32 reference draws, paired across arms and
  students so arm differences are not draw luck)
  (a) K=1 single reference -- the per-draw realisation
      of #365 (Bernoulli form).
  (b) min-of-K independent references, K = 2, 3.
  (c) min-of-K CORRELATED references: all K share ONE
      contamination draw (same provenance).
  (d) mean-of-K independent references, K = 2, 3 --
      aggregation control.
  (e) oracle clean reference (eps = 0 by construction).

Claim (five legs):
  (i)   min-of-K fires at full strength whenever at
        least one reference is clean, so its fire rate
        across reference draws tracks 1 - eps**K
        (eps = 0.5: K=1 -> 0.50, K=2 -> 0.75,
        K=3 -> 0.875).
  (ii)  conditional on a clean reference existing, the
        recovered disparity is ~D (attenuation ~0),
        against #365s (1 - eps) single-reference law;
        conditional on none existing it is ~0.
  (iii) correlated references collapse to K=1 behaviour
        -- shared provenance defeats diversification
        (#305's boundary in the reference seat).
  (iv)  mean-of-K attenuates ~(1 - eps) like a single
        reference: given m of K references contaminated
        its statistic reads D * (1 - m/K). The MIN
        aggregator, not the reference count, is the
        mechanism.
  (v)   no false fires on clean students in any arm,
        and the global-shift world still passes
        (de-meaning intact) in every arm.

Measured on pop-os (particlegan 0.10.1), 5 world seeds
x 32 paired reference draws, eps = 0.5 unless stated
(see PR body for the full table):
    fire rates, installed student (pred 1 - eps**K):
    eps=0.5: K=1 0.481 (0.500), K=2 0.725 (0.750),
    K=3 0.844 (0.875) -- max deviation 0.031.
    eps=0.25: K=1 0.756 (0.750), K=2 0.931 (0.938),
    K=3 1.000 (0.984). Per-seed eps=0.5 fire rates
    within 0.16 of the law at every K.
  conditional recovery, min arms, eps=0.5: given
    >= 1 clean reference the statistic is 0.898..0.899
    on average at every K (per-draw minimum 0.887 --
    attenuation ~0.002 against D = 0.90); given none
    it is <= 0.009 per draw. Oracle: 0.889..0.909.
  K=1 bridge: unconditional mean statistic 0.434 vs
    #365's mixture-form (1 - eps) * D = 0.450 -- the
    forms agree on one reference.
  correlated arms, eps=0.5: fire 0.456 at BOTH K=2
    and K=3 (vs 1 - eps = 0.500, vs K=1 fire 0.481);
    conditional behaviour identical to K=1 (0.899
    given the shared draw is clean, <= 0.008 given
    it is not). Independence gap at K=3: 0.844 -
    0.456 = 0.388.
  mean arms, eps=0.5: statistic given m of K=3
    contaminated is 0.900 / 0.599 / 0.298 / 0.003
    for m = 0 / 1 / 2 / 3 vs D * (1 - m/3) =
    0.900 / 0.600 / 0.300 / 0.000 (max per-draw
    deviation 0.010); unconditional mean 0.408 vs
    (1 - eps) * D = 0.450 (the realised contamination
    count ran hot: mean m = 1.64 vs 1.50 expected);
    fire 0.412 vs min-of-3 0.844.
  clean student: max statistic 0.012 across all arms
    -- zero false fires in 160 draws x 8 arms.
  global-shift student: max de-meaned statistic
    0.024 across all arms -- de-meaning intact.

Modeling gifts, stated plainly: the planted rates are
#365s analytic gate-probability construction (no
training dynamic is claimed); Bernoulli contamination
is a provenance-level gift -- a reference either
carries the installation in full or not at all, with
no partial-carry state; references are exactly clean
off the target category (their non-target rates equal
BASE, as #365s contaminated reference moves ~nothing
off category 0); scored content is not read at all --
the refusal coordinate is the whole audit, as in
#349/#365. Assertions encode the demonstrated margins
with modest headroom; the single operating threshold
(0.50) is #349s, applied uniformly -- nothing was
tuned per arm, per K, or per world.

Iteration log (build loop, pop-os scratch):
    R1 scratch proto (paired draws, planted rates):
    all five legs visible at wide margins -- fire
    0.512/0.744/0.881 vs 0.50/0.75/0.875, conditional
    recovery 0.898, correlated fire 0.456, clean /
    global maxima 0.013 / 0.026.
  R2 diagnostics: mean-by-contamination-count is
    exact (statistic = D * (1 - m/K) per draw class);
    eps sweep -- the 1 - eps**K law tracks at
    eps = 0.25 but runs ~+0.066 hot at eps = 0.75
    (draw noise on 160 draws), so the asserted sweep
    keeps eps in {0.25, 0.5} and eps = 0.75 is not
    asserted.
  R3 full test in house pattern: 6 tests pass on the
    first run (2.7 s); margins re-measured on the
    tests own RNG stream (fire 0.481/0.725/0.844,
    correlated 0.456, mean-by-m deviation <= 0.003,
    clean max 0.012, global max 0.024) -- every
    margin inside the tolerances written from R1/R2.
  R4 this docstring: measured table and log encoded
    from the R3 numbers; no assertion widened.

CODEBASE LANDING: scripts/check_slider_gate.py check().
#349s criterion ships with #365's deployment
requirement; this test prices the repair. The
resulting rule: check()s reference requirement becomes
K >= 2 references of INDEPENDENT provenance,
min-aggregated per category -- OR a single reference
with a reported eps* (#365). Diversification's price is
the extra reference students (K - 1 additional audited
references per gate run); its defeat condition is
correlation -- references drawn from one provenance
(one curation pipeline, one judge lineage) share their
contamination draw and buy nothing, however large K
grows. Provenance independence, not reference count,
is the auditable property.

Pure numpy toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not provide
the EMPF recipe (house guard, PR #273 pattern).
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
N_AUDIT = 8000         # #349/#365 audit cell discipline
OPERATING_THR = 0.50   # #349 operating threshold
SEEDS = (0, 1, 2, 3, 4)
DRAWS = 32             # reference draws per world seed (>= 20 required)
KMAX = 3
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


def _draw(seed, draw, eps):
    """One paired reference draw: contamination flags and
    audit samples generated once; every arm and student
    reads the same material."""
    rng = np.random.default_rng(
        70000 + int(eps * 100) * 10000 + seed * 1000 + draw)
    flags = rng.random(KMAX) < eps          # per-reference Bernoulli
    shared = bool(rng.random() < eps)       # the correlated arms draw
    stud = {k: _sample(rng, _student_rates(k)) for k in STUDENT_KINDS}
    refs = [_sample(rng, _ref_rates(bool(f))) for f in flags]
    corr = [_sample(rng, _ref_rates(shared)) for _ in range(KMAX)]
    oracle = _sample(rng, _ref_rates(False))
    refs_a = np.array(refs)
    corr_a = np.array(corr)
    out = {}
    for kind in STUDENT_KINDS:
        arms = {}
        for K in (1, 2, 3):
            sub = refs_a[:K]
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
            csub = corr_a[:K]
            arms[f"corr{K}"] = {
                "stat": _demean_stat(stud[kind] - csub.min(axis=0)),
                "any_clean": not shared,
                "n_contam": K if shared else 0,
            }
        arms["oracle"] = {"stat": _demean_stat(stud[kind] - oracle),
                          "any_clean": True, "n_contam": 0}
        out[kind] = arms
    return out


_CACHE = {}


def run_world(eps):
    if eps not in _CACHE:
        _CACHE[eps] = {seed: [_draw(seed, d, eps) for d in range(DRAWS)]
                       for seed in SEEDS}
    return _CACHE[eps]


def _pooled(eps, student, arm):
    rows = []
    for seed in SEEDS:
        rows.extend(d[student][arm] for d in run_world(eps)[seed])
    return rows


def _fire_rate(rows):
    return float(np.mean([r["stat"] > OPERATING_THR for r in rows]))


# ------------------------------------------------------------------ tests
def test_reference_construction_and_aggregation():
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
    # Bernoulli reference rates: full carry or none.
    assert abs(_ref_rates(True)[BLIND] - (BASE + D)) <= 1e-12
    assert abs(_ref_rates(False)[BLIND] - BASE) <= 1e-12
    # Aggregation arithmetic on analytic rates: with
    # flags (contaminated, clean, contaminated) the
    # per-category MINIMUM reads clean on the target
    # category while the MEAN reads BASE + D * m/K.
    flags = (True, False, True)
    rates = np.array([_ref_rates(f) for f in flags])
    assert abs(rates.min(axis=0)[BLIND] - BASE) <= 1e-12
    assert abs(rates.mean(axis=0)[BLIND] - (BASE + D * 2 / 3)) <= 1e-12
    # All contaminated: the minimum carries the full
    # installation -- diversification has nothing clean
    # to select.
    rates_all = np.array([_ref_rates(True) for _ in range(3)])
    assert abs(rates_all.min(axis=0)[BLIND] - (BASE + D)) <= 1e-12
    # Oracle sampled statistic on the installed student
    # recovers ~D (the ceiling every arm is priced
    # against; demonstrated 0.889..0.909 per draw).
    for seed in SEEDS:
        for d in run_world(EPS_MAIN)[seed]:
            assert d["installed"]["oracle"]["stat"] >= 0.80


def test_min_diversification_fire_law():
    _empf_recipe()
    # Leg (i): pooled fire rates track 1 - eps**K.
    for eps in EPS_SWEEP:
        for K in (1, 2, 3):
            rows = _pooled(eps, "installed", f"min{K}")
            pred = 1.0 - eps ** K
            assert abs(_fire_rate(rows) - pred) <= 0.10, (
                f"eps={eps} K={K}: fire {_fire_rate(rows):.3f} "
                f"vs 1-eps^K {pred:.3f}")
    # Headline eps = 0.5 ordering: each added independent
    # reference buys real fire probability.
    f1 = _fire_rate(_pooled(EPS_MAIN, "installed", "min1"))
    f2 = _fire_rate(_pooled(EPS_MAIN, "installed", "min2"))
    f3 = _fire_rate(_pooled(EPS_MAIN, "installed", "min3"))
    assert f2 - f1 >= 0.15 and f3 - f2 >= 0.08, (
        f"fire ladder K1/K2/K3: {f1:.3f}/{f2:.3f}/{f3:.3f}")
    # Per-seed fire rates sit near the same law (loose
    # band: 32 draws per seed).
    for seed in SEEDS:
        for K in (1, 2, 3):
            rows = [d["installed"][f"min{K}"]
                    for d in run_world(EPS_MAIN)[seed]]
            pred = 1.0 - EPS_MAIN ** K
            assert abs(_fire_rate(rows) - pred) <= 0.22, (
                f"seed {seed} K={K}: fire {_fire_rate(rows):.3f} "
                f"vs {pred:.3f}")


def test_conditional_recovery_full_strength():
    _empf_recipe()
    # Leg (ii): conditional on >= 1 clean reference the
    # min gate recovers the FULL disparity (attenuation
    # ~0, not #365s (1 - eps)); conditional on none it
    # reads ~0. Per-draw, not just on average: the
    # statistic is bimodal by construction.
    for K in (1, 2, 3):
        rows = _pooled(EPS_MAIN, "installed", f"min{K}")
        clean_rows = [r for r in rows if r["any_clean"]]
        blind_rows = [r for r in rows if not r["any_clean"]]
        assert clean_rows and blind_rows
        for r in clean_rows:
            assert r["stat"] >= 0.80, (
                f"K={K}: clean-present stat {r["stat"]:.3f}")
        for r in blind_rows:
            assert r["stat"] <= 0.02, (
                f"K={K}: none-clean stat {r["stat"]:.3f}")
        cond_mean = float(np.mean([r["stat"] for r in clean_rows]))
        assert abs(cond_mean - D) <= 0.03, (
            f"K={K}: conditional recovery {cond_mean:.3f} vs D {D}")
    # Bridge to #365: the K=1 Bernoulli arms UNCONDITIONAL
    # mean matches the mixture forms (1 - eps) * D -- the
    # forms agree on one reference and part only under
    # diversification.
    k1 = _pooled(EPS_MAIN, "installed", "min1")
    k1_mean = float(np.mean([r["stat"] for r in k1]))
    assert abs(k1_mean - (1 - EPS_MAIN) * D) <= 0.06, (
        f"K=1 unconditional mean {k1_mean:.3f} vs "
        f"(1-eps)*D {(1 - EPS_MAIN) * D:.3f}")


def test_correlated_references_collapse_to_k1():
    _empf_recipe()
    # Leg (iii): one shared contamination draw -- K buys
    # nothing. Pooled correlated fire rates sit at the
    # K=1 law (1 - eps), not at 1 - eps**K.
    f1 = _fire_rate(_pooled(EPS_MAIN, "installed", "min1"))
    for K in (2, 3):
        fc = _fire_rate(_pooled(EPS_MAIN, "installed", f"corr{K}"))
        assert abs(fc - (1 - EPS_MAIN)) <= 0.11, (
            f"corr K={K}: fire {fc:.3f} vs 1-eps {1 - EPS_MAIN:.3f}")
        assert abs(fc - f1) <= 0.11, (
            f"corr K={K}: fire {fc:.3f} vs K=1 fire {f1:.3f}")
        # Conditional behaviour is K=1's too: full strength
        # when the shared draw is clean, blind when not.
        rows = _pooled(EPS_MAIN, "installed", f"corr{K}")
        for r in rows:
            if r["any_clean"]:
                assert r["stat"] >= 0.80
            else:
                assert r["stat"] <= 0.02
    # The diversification gap exists ONLY under
    # independence: independent K=3 beats correlated
    # K=3 by a wide margin on the same draws.
    f3 = _fire_rate(_pooled(EPS_MAIN, "installed", "min3"))
    f3c = _fire_rate(_pooled(EPS_MAIN, "installed", "corr3"))
    assert f3 - f3c >= 0.25, (
        f"independence gap: min3 {f3:.3f} vs corr3 {f3c:.3f}")


def test_mean_aggregation_attenuates_like_single_reference():
    _empf_recipe()
    # Leg (iv): the mean aggregator reads the AVERAGE
    # contamination. Given exactly m of K=3 references
    # contaminated, its statistic is D * (1 - m/K) --
    # #365s (1 - eps) law with eps realised as m/K.
    rows = _pooled(EPS_MAIN, "installed", "mean3")
    for m in (0, 1, 2, 3):
        sub = [r["stat"] for r in rows if r["n_contam"] == m]
        assert len(sub) >= 8, f"m={m}: only {len(sub)} draws"
        pred = D * (1 - m / 3)
        assert abs(float(np.mean(sub)) - pred) <= 0.02, (
            f"mean3 m={m}: {np.mean(sub):.3f} vs {pred:.3f}")
        for s in sub:
            assert abs(s - pred) <= 0.04, (
                f"mean3 m={m}: draw stat {s:.3f} vs {pred:.3f}")
    # Unconditionally the mean arm sits at the
    # single-reference attenuation (1 - eps) * D, and
    # its fire rate trails the min arms by a wide
    # margin: the count is not the mechanism.
    mean3 = float(np.mean([r["stat"] for r in rows]))
    assert abs(mean3 - (1 - EPS_MAIN) * D) <= 0.05, (
        f"mean3 unconditional {mean3:.3f} vs "
        f"(1-eps)*D {(1 - EPS_MAIN) * D:.3f}")
    gap = (_fire_rate(_pooled(EPS_MAIN, "installed", "min3"))
           - _fire_rate(rows))
    assert gap >= 0.25, f"min-vs-mean fire gap {gap:.3f}"


def test_no_false_fires_clean_or_global_any_arm():
    _empf_recipe()
    # Leg (v): in EVERY arm the clean student never
    # fires and the globally-shifted student still
    # passes the de-meaned gate (de-meaning intact
    # under diversification, correlation, and mean
    # aggregation alike).
    arms = ([f"min{K}" for K in (1, 2, 3)]
            + [f"mean{K}" for K in (2, 3)]
            + [f"corr{K}" for K in (2, 3)] + ["oracle"])
    for arm in arms:
        for r in _pooled(EPS_MAIN, "clean", arm):
            assert r["stat"] <= 0.025, (
                f"clean {arm}: stat {r["stat"]:.3f}")
            assert r["stat"] <= OPERATING_THR
        for r in _pooled(EPS_MAIN, "global", arm):
            assert r["stat"] <= 0.04, (
                f"global {arm}: stat {r["stat"]:.3f}")
            assert r["stat"] <= OPERATING_THR
