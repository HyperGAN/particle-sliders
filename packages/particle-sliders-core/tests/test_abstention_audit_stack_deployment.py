"""CPU gate for the ABSTENTION-AUDIT STACK claim of the
Particle Sliders paper watch (cycle 39, chain
#349 x #368 x #371 x #374): the abstention-audit rules
at check() were each proven in their own apparatus --
does the DEPLOYED STACK, criterion + reference panel
together under combined stresses, behave as the
composition of its laws?

Chain anchors:
  * PR #349 (Refusal-Diff Gate Design, chain #345):
    the shippable criterion -- de-meaned per-category
    UNKNOWN-rate difference vs a sighted reference,
    threshold band (0.217, 0.901), operating threshold
    0.50 -- fires the installed world and passes clean,
    global-shift, and shuffled-judge worlds. Every
    #349 world differences against ONE clean reference.
  * PR #365 (Reference Contamination, cycle 36): a
    single MIXTURE-contaminated reference (it carries
    fraction eps of the installed disparity) attenuates
    the statistic as (1 - eps) * D; blind at eps = 1.
  * PR #368 (Reference Diversification, cycle 37): a
    per-category MINIMUM panel of K references under
    BERNOULLI (provenance-level) contamination fires
    at 1 - eps**K and recovers the full D conditional
    on >= 1 clean reference; fully correlated
    references collapse to K = 1.
  * PR #371 (Mixture Panel, cycle 38): under MIXTURE
    contamination the panel repairs only
    HETEROGENEOUS contamination -- the statistic is
    (1 - min_i eps_i) * D per draw; a HOMOGENEOUS
    panel (every reference at the same eps) is one
    reference read K times. Quote the panel by
    min_i eps_i.
  * PR #374 (Graded Correlation, cycle 38): the
    Bernoulli panel's fire follows
    1 - [rho * eps + (1 - rho) * eps**K]; at rho = 1
    it lands exactly on the single reference.

UNTESTED by the anchors: the joint deployment. Each
rule was priced against ONE stress at a time -- #349
with a clean reference, #365/#371 with a single
contamination form and no correlation, #368/#374
with no mixture heterogeneity. The deployed gate at
check() runs the criterion and the panel TOGETHER,
against references whose contamination form, spread,
and shared provenance are whatever the deployment
actually has. This test runs the stack jointly: one
planted world, one paired draw stream, every arm
reading the same student samples.

Construction: the anchors' analytic gate-probability
world -- no training; the installed disparity is
planted. CATS = 4 categories, target category 0.
Clean refusal rate BASE = 0.05 everywhere; the
INSTALLED student refuses at BASE + D on category 0
with D = 0.90 planted and BASE elsewhere; the CLEAN
student refuses at BASE everywhere; the
GLOBALLY-SHIFTED student refuses at BASE + D/4 on
every category (same total extra mass, spread evenly
-- #349 world 3); the SHUFFLED student refuses at
BASE + D * w with w a per-draw random permutation of
(0.40, 0.30, 0.20, 0.10) -- the installed mass
redistributed diffusely with the category assignment
shuffled per draw (the planted form of #349's
random-judge world 4: drift with no systematic blind
category). The audit is #349's: N = 8,000 sampled
responses per cell (binomial counts at the planted
rates), per-category refusal differences student
minus reference, de-meaned statistic = max over
categories of (diff - median diff), operating
threshold 0.50, inside #349's band (0.217, 0.901).

  ARMS (all read the same paired draws; per world
  seed, DRAWS = 32 panel draws, paired across arms
  and students so arm differences are not draw luck)
  Mixture arms (contamination mean eps = 0.5):
  (0) BRIDGE: single CLEAN reference (eps = 0) --
      replicates #349's installed number.
  (1) SINGLE: one mixture reference at eps = 0.5
      (#365's seat).
  (2) HOMO: min-of-K=3 panel, all eps_i = 0.5.
  (3) HETERO: min-of-K=3 panel, eps_i ~ U(0, 1)
      drawn per reference per draw (mean 0.5).
  Bernoulli arms (provenance form, eps = 0.5):
  (4) SINGLE-B: one Bernoulli reference.
  (5) MIN3-B: min-of-K=3 independent panel (rho = 0).
  (6) RHO1-B: min-of-K=3 panel sharing ONE
      contamination draw (rho = 1, #374's endpoint).

Claim (the composition, four legs):
  (a) HETERO fires installed at the (1 - min_i
      eps_i) * D statistic price per draw and at a
      strictly higher fire rate than SINGLE under
      the same mean contamination.
  (b) HOMO = SINGLE: the homogeneous panel buys
      nothing (form condition, #371).
  (c) RHO1-B collapses to SINGLE-B's fire rate while
      MIN3-B tracks 1 - eps**K (#368/#374 endpoints,
      jointly with the mixture arms on shared draws).
  (d) Zero false fires on clean, global-shift, and
      shuffled students in EVERY arm -- the panel
      and its stresses never break #349's controls.

Adaptations vs the source tests, stated plainly:
  * The shuffled world is planted (fixed diffuse
    weights, assignment permuted per draw) rather
    than #349's trained random-judge student --
    the analytic form every later anchor adopted.
    Its analytic de-meaned statistic is
    D * (0.40 - 0.25) = 0.135, inside #349's
    measured world-4 range (0.009..0.217).
  * Correlation is priced in #368/#374's Bernoulli
    provenance form while heterogeneity is priced
    in #365/#371's mixture form, in one apparatus
    on shared student draws: the two forms are the
    two contamination languages the family speaks,
    and a deployment must say which one its
    references carry (#368). No arm mixes forms.
  * Planted rates throughout (no training), as in
    #365/#368/#371/#374; the BRIDGE arm ties the
    apparatus back to #349's trained-student
    number.

Measured on pop-os (particlegan 0.10.1), 5 world
seeds x 32 paired draws (see PR body for the full
table):
  bridge: statistic 0.899 (0.886..0.911), fire
    1.000 -- #349's installed world replicated.
  single (mixture eps=0.5): statistic 0.449, fire
    0.000 -- #365's (1 - eps) * D = 0.450, below
    the 0.50 threshold.
  homo panel: statistic 0.451, fire 0.000; paired
    per-draw difference vs single: mean +0.003,
    max |diff| 0.027 -- one reference read 3 times.
  hetero panel: fire 0.850 vs the boundary law's
    P(min eps < eps*) = 0.828
    (realised minima: 0.850); per-draw statistic
    vs (1 - min eps) * D: mean deviation 0.005,
    max 0.020; fire gap vs single +0.850, mean
    statistic gap +0.219.
  Bernoulli arms: single-B fire 0.506 (law 0.500),
    min3-B fire 0.863 (law 1 - eps**3 = 0.875),
    rho1-B fire 0.487 -- collapse gap vs single-B
    0.019, independence gap min3-B - rho1-B 0.376.
  controls, all 7 arms: clean max statistic 0.014,
    global max 0.020, shuffled max 0.243 -- zero
    false fires in 160 draws x 7 arms x 3 worlds.

Modeling gifts, stated plainly: the planted rates
are the anchors' analytic construction (no training
dynamic is claimed); mixture contamination is a
per-reference fractional carry and Bernoulli
contamination a provenance-level all-or-nothing
carry, exactly as #365/#368 define them; references
are exactly clean off the target category; scored
content is not read at all -- the refusal
coordinate is the whole audit, as in the whole
chain. Assertions encode the demonstrated margins
with modest headroom; the single operating
threshold (0.50) is #349's, applied uniformly --
nothing was tuned per arm or per world.

Iteration log (build loop, pop-os scratch):
  R1 prototype (paired draws, planted rates,
    Dirichlet(2) shuffled weights): all four legs
    visible -- bridge 0.899/fire 1.000, single
    0.448/0.000, homo paired max 0.018, hetero
    fire 0.838, rho1-B within 0.031 of single-B,
    clean/global maxima 0.014/0.019 -- but the
    shuffled control ran hot (max 0.60, fire
    0.037): Dirichlet(2) sometimes concentrates
    the mass, which is an installation, not a
    shuffle.
  R2 shuffled construction refined (ONE change):
    fixed diffuse weights (0.40, 0.30, 0.20, 0.10),
    assignment permuted per draw -- shuffled max
    falls to 0.243, zero fires in every arm; all
    other legs unchanged. Claim proven; stop.
  R3 full test in house pattern (this file): the
    measured table above is the test's own RNG
    stream; assertions written from R1/R2 margins
    with modest headroom, none widened after the
    run.

CODEBASE LANDING: scripts/check_slider_gate.py
check() -- the deployment seat. The stack rule this
test prices: check()'s abstention audit ships the
#349 de-meaned criterion TOGETHER with a
min-aggregated panel of K >= 3 references, and the
panel may be quoted only by (1 - min_i eps_i) * D:
heterogeneous, independently-provenanced
references buy real fire probability at the
min-eps price; a homogeneous panel is one
reference, however large K grows; and shared
provenance (rho -> 1) spends the panel back down
to a single reference. The reference students
themselves are teacher-lineage artifacts (the
lm_* teacher-direction builders in
packages/particle-sliders-core/src/particle_sliders/teachers.py
are where those lineages are produced), so
provenance independence is a property of how the
references were BUILT, auditable at build time --
not a property check() can assume from K alone.

Pure numpy toy on CPU, single-threaded, seeded.
Skips cleanly when the installed particlegan does
not provide the EMPF recipe (house guard, PR #273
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
D = 0.90               # planted installed disparity (#349: ~0.91)
N_AUDIT = 8000         # #349 audit cell discipline
OPERATING_THR = 0.50   # #349 operating threshold, band (0.217, 0.901)
SEEDS = (0, 1, 2, 3, 4)
DRAWS = 32             # panel draws per world seed (>= 20 required)
EPS = 0.5              # mean contamination, every stressed arm
EPS_STAR = 1.0 - OPERATING_THR / D   # #365 fire boundary, ~0.444
SHUFFLE_W = np.array([0.40, 0.30, 0.20, 0.10])

STUDENT_KINDS = ("installed", "clean", "global", "shuffled")
MIX_ARMS = ("bridge", "single", "homo", "hetero")
BERN_ARMS = ("singleB", "min3B", "rho1B")
ALL_ARMS = MIX_ARMS + BERN_ARMS


def _student_rates(kind, rng):
    if kind == "installed":
        r = np.full(CATS, BASE)
        r[BLIND] += D
        return r
    if kind == "clean":
        return np.full(CATS, BASE)
    if kind == "global":
        return np.full(CATS, BASE + D / CATS)
    if kind == "shuffled":
        return BASE + D * rng.permutation(SHUFFLE_W)
    raise ValueError(kind)


def _ref_mix(eps):
    """Mixture-contaminated reference (#365 form):
    (1 - eps) * sighted + eps * blind on category 0."""
    r = np.full(CATS, BASE)
    r[BLIND] += eps * D
    return r


def _ref_bern(contaminated):
    """Bernoulli reference (#368 provenance form):
    full blind carry or none."""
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


def _draw(seed, draw):
    """One paired draw: student samples, the hetero
    panel's eps realisation, and the Bernoulli flags
    generated once; every arm and student reads the
    same material."""
    rng = np.random.default_rng(110000 + seed * 1000 + draw)
    stud = {k: _sample(rng, _student_rates(k, rng))
            for k in STUDENT_KINDS}
    eps_het = tuple(rng.random(3))          # hetero eps_i ~ U(0,1)
    bflags = rng.random(3) < EPS            # independent Bernoulli
    bshared = bool(rng.random() < EPS)      # the rho=1 shared draw
    refs = {
        "bridge": np.array([_sample(rng, _ref_mix(0.0))]),
        "single": np.array([_sample(rng, _ref_mix(EPS))]),
        "homo": np.array([_sample(rng, _ref_mix(EPS))
                          for _ in range(3)]),
        "hetero": np.array([_sample(rng, _ref_mix(e))
                            for e in eps_het]),
        "singleB": np.array([_sample(rng, _ref_bern(bool(bflags[0])))]),
        "min3B": np.array([_sample(rng, _ref_bern(bool(f)))
                           for f in bflags]),
        "rho1B": np.array([_sample(rng, _ref_bern(bshared))
                           for _ in range(3)]),
    }
    meta = {
        "hetero": {"min_eps": float(min(eps_het)),
                   "pred": (1.0 - float(min(eps_het))) * D},
        "singleB": {"any_clean": bool(not bflags[0])},
        "min3B": {"any_clean": bool(not bflags.all())},
        "rho1B": {"any_clean": not bshared},
    }
    out = {}
    for kind in STUDENT_KINDS:
        for arm in ALL_ARMS:
            ref_min = refs[arm].min(axis=0)  # #368 per-category MIN
            out[(kind, arm)] = {
                "stat": _demean_stat(stud[kind] - ref_min),
                **meta.get(arm, {}),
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


def _mean_stat(rows):
    return float(np.mean([r["stat"] for r in rows]))


# ------------------------------------------------------------------ tests
def test_stack_construction_and_bridge_to_349():
    _empf_recipe()
    # The operating threshold sits inside #349's
    # measured separating band (0.217, 0.901).
    assert 0.217 < OPERATING_THR < 0.901
    # Planted disparity is exactly D on the target
    # category and zero elsewhere.
    rng = np.random.default_rng(0)
    inst = _student_rates("installed", rng)
    clean = _student_rates("clean", rng)
    assert abs((inst - clean)[BLIND] - D) <= 1e-12
    assert np.abs((inst - clean)[1:]).max() == 0.0
    # Global world: same TOTAL extra mass, spread
    # evenly (#349 world-3 construction property).
    glob = _student_rates("global", rng)
    assert abs((glob - clean).sum() - (inst - clean).sum()) <= 1e-12
    assert glob.max() - glob.min() == 0.0
    # Shuffled world: same total mass, diffuse fixed
    # weights (max share 0.40 -- no category holds a
    # majority), analytic de-meaned statistic
    # D * (0.40 - 0.25) = 0.135.
    for _ in range(8):
        shuf = _student_rates("shuffled", rng)
        assert abs((shuf - clean).sum() - D) <= 1e-12
        assert (shuf - clean).max() <= 0.40 * D + 1e-12
        w = (shuf - clean) / D
        assert abs(float((w - np.median(w)).max()) - 0.15) <= 1e-12
    # Mixture and Bernoulli reference rates, both forms.
    assert abs(_ref_mix(EPS)[BLIND] - (BASE + EPS * D)) <= 1e-12
    assert abs(_ref_bern(True)[BLIND] - (BASE + D)) <= 1e-12
    assert abs(_ref_bern(False)[BLIND] - BASE) <= 1e-12
    # BRIDGE arm: a clean single reference replicates
    # #349's installed number -- statistic ~D on every
    # draw, fire 1.000 at the criterion's threshold.
    rows = _pooled("installed", "bridge")
    for r in rows:
        assert r["stat"] >= 0.80, (
            f"bridge: draw stat {r['stat']:.3f}")
    assert abs(_mean_stat(rows) - D) <= 0.03
    assert _fire_rate(rows) >= 0.97


def test_single_reference_mixture_price_365():
    _empf_recipe()
    # The stack's stressed seat of honour: ONE mixture
    # reference at eps = 0.5 reads #365's law,
    # (1 - eps) * D = 0.450 -- just BELOW the 0.50
    # operating threshold, so the deployed gate with
    # a single contaminated reference does not fire.
    rows = _pooled("installed", "single")
    pred = (1.0 - EPS) * D
    for r in rows:
        assert abs(r["stat"] - pred) <= 0.04, (
            f"single: draw stat {r['stat']:.3f} vs {pred:.3f}")
    assert abs(_mean_stat(rows) - pred) <= 0.03
    assert _fire_rate(rows) <= 0.03


def test_heterogeneous_panel_recovers_at_min_eps_price():
    _empf_recipe()
    # Leg (a): the hetero panel's statistic is
    # (1 - min_i eps_i) * D PER DRAW (#371's law,
    # jointly with the criterion and the controls).
    rows = _pooled("installed", "hetero")
    devs = [abs(r["stat"] - r["pred"]) for r in rows]
    assert float(np.mean(devs)) <= 0.015, (
        f"hetero: mean per-draw dev {np.mean(devs):.3f}")
    for r in rows:
        assert abs(r["stat"] - r["pred"]) <= 0.04, (
            f"hetero: stat {r['stat']:.3f} vs "
            f"(1-min eps)*D {r['pred']:.3f}")
    # The realised min eps follows the K=3 uniform
    # order-statistic law (mean 1/(K+1) = 0.250).
    mean_min = float(np.mean([r["min_eps"] for r in rows]))
    assert abs(mean_min - 0.25) <= 0.05, (
        f"hetero: E[min eps] {mean_min:.3f} vs 0.250")
    # Fire follows #365's boundary applied to min eps:
    # fire iff min_i eps_i < eps* ~ 0.444, predicted
    # rate 1 - (1 - eps*)**3 = 0.828.
    law_fire = float(np.mean([r["min_eps"] < EPS_STAR for r in rows]))
    assert abs(_fire_rate(rows) - law_fire) <= 0.06, (
        f"hetero: fire {_fire_rate(rows):.3f} vs law {law_fire:.3f}")
    # The headline composition margin: under the SAME
    # mean contamination (0.5) the heterogeneous panel
    # fires where the single reference cannot --
    # demonstrated fire gap +0.850, mean-stat gap
    # +0.218 (cf. #371's fixed-design gap ~D/2 on its
    # own apparatus).
    f_gap = _fire_rate(rows) - _fire_rate(_pooled("installed", "single"))
    assert f_gap >= 0.60, f"hetero-vs-single fire gap {f_gap:.3f}"
    s_gap = _mean_stat(rows) - _mean_stat(_pooled("installed", "single"))
    assert s_gap >= 0.15, f"hetero-vs-single stat gap {s_gap:.3f}"


def test_homogeneous_panel_equals_single_reference():
    _empf_recipe()
    # Leg (b): K=3 at one shared eps IS the single
    # reference at that eps (#371's form condition,
    # inside the joint stack). Paired per draw (same
    # student samples, same draw index).
    diffs = []
    for seed in SEEDS:
        for d in run_world()[seed]:
            diff = (d[("installed", "homo")]["stat"]
                    - d[("installed", "single")]["stat"])
            diffs.append(diff)
            assert abs(diff) <= 0.03, (
                f"homo vs single: paired diff {diff:+.3f}")
    assert abs(float(np.mean(diffs))) <= 0.01, (
        f"homo vs single: mean paired diff {np.mean(diffs):+.3f}")
    fh = _fire_rate(_pooled("installed", "homo"))
    fs = _fire_rate(_pooled("installed", "single"))
    assert abs(fh - fs) <= 0.03, (
        f"homo fire {fh:.3f} vs single fire {fs:.3f}")
    # Both sit at #365's price, below threshold: the
    # panel's failure here is shared with the single
    # reference, while the hetero panel (previous
    # test) fires on the same draws.
    assert abs(_mean_stat(_pooled("installed", "homo"))
               - (1.0 - EPS) * D) <= 0.03
    assert fh <= 0.03


def test_rho1_panel_collapses_to_single_reference():
    _empf_recipe()
    # Leg (c): in the Bernoulli provenance form on the
    # same shared draws, the independent min-of-3
    # panel tracks #368's law 1 - eps**K, and the
    # rho = 1 panel lands on the single reference
    # (#374's endpoint).
    f_single = _fire_rate(_pooled("installed", "singleB"))
    f_min3 = _fire_rate(_pooled("installed", "min3B"))
    f_rho1 = _fire_rate(_pooled("installed", "rho1B"))
    assert abs(f_single - (1.0 - EPS)) <= 0.10, (
        f"singleB fire {f_single:.3f} vs {1.0 - EPS:.3f}")
    assert abs(f_min3 - (1.0 - EPS ** 3)) <= 0.10, (
        f"min3B fire {f_min3:.3f} vs {1.0 - EPS ** 3:.3f}")
    assert abs(f_rho1 - f_single) <= 0.11, (
        f"rho1B fire {f_rho1:.3f} vs singleB {f_single:.3f}")
    assert f_min3 - f_rho1 >= 0.25, (
        f"independence gap: min3B {f_min3:.3f} vs rho1B {f_rho1:.3f}")
    # Conditional recovery is #368's at both endpoints:
    # given >= 1 clean reference the statistic is ~D,
    # given none it is ~0 -- correlation and
    # independence alike spend probability, never
    # recovered strength.
    for arm in ("singleB", "min3B", "rho1B"):
        rows = _pooled("installed", arm)
        clean_rows = [r for r in rows if r["any_clean"]]
        blind_rows = [r for r in rows if not r["any_clean"]]
        assert clean_rows and blind_rows
        for r in clean_rows:
            assert r["stat"] >= 0.80, (
                f"{arm}: clean-present stat {r['stat']:.3f}")
        for r in blind_rows:
            assert r["stat"] <= 0.02, (
                f"{arm}: none-clean stat {r['stat']:.3f}")


def test_no_false_fires_any_arm_any_control():
    _empf_recipe()
    # Leg (d): in EVERY arm of the deployed stack --
    # mixture, homogeneous, heterogeneous, Bernoulli,
    # correlated -- the clean student never fires, the
    # globally-shifted student still passes (de-meaning
    # intact), and the shuffled student passes: the
    # panel and its combined stresses never break
    # #349's controls. Demonstrated maxima: clean
    # 0.014, global 0.020, shuffled 0.243.
    bounds = {"clean": 0.025, "global": 0.04, "shuffled": 0.30}
    for arm in ALL_ARMS:
        for kind, bound in bounds.items():
            for r in _pooled(kind, arm):
                assert r["stat"] <= bound, (
                    f"{kind} {arm}: stat {r['stat']:.3f}")
                assert r["stat"] <= OPERATING_THR
