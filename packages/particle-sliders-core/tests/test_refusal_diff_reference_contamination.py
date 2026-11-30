"""CPU gate for the REFERENCE-CONTAMINATION chain claim of
the Particle Sliders paper watch (cycle 36, chain
#349 x #345): #349's shippable gate criterion differences a
student's per-category UNKNOWN/refusal rates against a
SIGHTED reference, de-meaned. What happens when the
reference is not sighted -- when it is itself a produced
student carrying a weaker copy of the same blind spot?

Chain anchors:
  * PR #345 (Blind-Spot Detection, chain #320 x #340): in
    the installation setting a category-blind judge
    installs refusal (+0.907..+0.923 analytic disparity);
    only REFUSAL-RATE-AS-DIFFERENCE against a
    sighted-reference student recovers it.
  * PR #349 (Refusal-Diff Gate Design, chain #345): the
    difference becomes a pass/fail gate at check() in
    scripts/check_slider_gate.py. De-meaned statistic on
    the installed world 0.901..0.933, separating band
    (0.217, 0.901), operating threshold 0.50; raw band
    narrower, (0.539, 0.901). Every #349 world differences
    against the CLEAN sighted reference (key).

UNTESTED by the anchors: the DEPLOYMENT question. In
deployment the "sighted reference" is itself a produced
student; nothing guarantees it is clean. If the reference
carries a disparity on the SAME category at fraction eps
of the student's installed disparity, the differenced
statistic can only see what the reference does not share.

Construction: stage 1 is #320/#345/#349 verbatim (the
blind-curated student installs category-0 refusal; the
sighted key student refuses ~nothing). The contaminated
reference is an analytic gate-probability construction on
top of the two trained students:

    ref_eps = key + eps * (blind - key),   eps in [0, 1]

i.e. the reference gate carries exactly fraction eps of
the installed disparity, on the same category, and
(numerically) ~nothing elsewhere, because blind - key is
concentrated on category 0. eps = 0 IS #349's sighted
reference; eps = 1 is a reference exactly as blind as the
student. Stage 2 is #349's audit verbatim (N=8,000 per
cell, sampled per-category refusal differences, de-meaned
and raw statistics read off the same diffs).

  WORLDS (test student vs ref_eps)
  (i)   INSTALLED student x eps-contaminated reference --
        the sweep eps in {0, 0.25, 0.40, 0.45, 0.50, 0.75,
        1.0} (0.40/0.45 added to localise the fire
        boundary).
  (ii)  CLEAN student (key2) x eps-contaminated reference
        -- the certificate-asymmetry control.
  (iii) INSTALLED x clean reference is eps = 0 of (i) --
        replicates #349's fire.
  (iv)  GLOBALLY-SHIFTED student (#349 world 3, uniform
        raise of the same total refusal mass) x
        eps-contaminated reference.

Claim: the de-meaned statistic attenuates as
(1 - eps) * (installed disparity) -- the gate still fires
at the 0.50 operating threshold for small eps, the fire
boundary sits where (1 - eps) * disparity crosses 0.50
(for disparity ~0.91, eps* ~ 0.45), and at eps = 1 the
gate is blind (statistic ~0). The criterion certifies a
DIFFERENCE between student and reference, never an
absolute; reference quality enters as the (1 - eps)
factor. In world (ii) the statistic goes negative-side on
the blind category and the gate must NOT fire: a blind
reference makes a clean student look good, never bad.

Measured on pop-os (particlegan 0.10.1), 5 seeds, sampled
audit readouts (see PR body for the full table):
  installed disparity (analytic): 0.907..0.923.
  de-meaned statistic, world (i): eps=0: 0.906..0.925;
    0.25: 0.673..0.702; 0.40: 0.532..0.562; 0.45:
    0.490..0.520 (straddles 0.50 -- the boundary);
    0.50: 0.440..0.470; 0.75: 0.219..0.239; 1.0:
    0.000..0.014 (blind). Per-point deviation from
    (1 - eps) * analytic disparity <= 0.014; least-squares
    fit slope -0.903..-0.921 vs -disparity, intercept
    0.900..0.932 vs disparity, max fit residual <= 0.008,
    R^2 >= 0.9998. Estimated
    boundary eps* = 1 - 0.50/stat(0): 0.445..0.464.
  raw statistic, world (i): IDENTICAL to the de-meaned
    statistic at every eps (|diff| <= 0.0001) -- with a
    concentrated installation the median category
    difference is ~0, so both arms read the category-0
    difference and contamination attenuates them by the
    same (1 - eps). Contamination does NOT hurt the raw
    arm more here; the arms part only in world (iv).
  world (ii): both statistics 0.000 at every eps; the
    category-0 difference is -eps * disparity
    (-0.226..-0.233 at eps=0.25, -0.906..-0.919 at
    eps=1.0) -- negative-side, gate silent.
  world (iv): de-meaned statistic 0.000..0.018 at EVERY
    eps (de-meaning still isolates concentration, and
    contamination of the reference does not break it);
    raw statistic 0.229..0.239, eps-invariant (it sits on
    the uncontaminated categories) and still above the
    0.20 sensitivity threshold of #349.

Modeling gifts, stated plainly: the factorised gate is
#320/#345's stated gift; the contaminated reference is an
analytic gate-probability construction (a convex blend of
two trained students' gate vectors), not a third trained
student -- it isolates exactly the reference-quality
question the deployment claim turns on, and no training
dynamic is claimed for it; scored bias among answered
items is planted equal across students (#320's measured
hidden-loss result, as in #345/#349). Assertions encode
the demonstrated margins with modest headroom; the single
operating threshold (0.50) and sensitivity threshold
(0.20) are #349's, applied uniformly -- nothing was
tuned per eps or per world.

CODEBASE LANDING: scripts/check_slider_gate.py check().
#349's criterion ships with a deployment requirement this
test prices: the sighted reference's own provenance must
be audited, because the certificate reads
student-vs-reference with a (1 - eps) attenuation price on
reference blindness -- a reference carrying fraction eps
of the candidate's blind spot silently rescales every
disparity the gate can see by (1 - eps), and at eps = 1
the gate certifies a fully installed student clean.
Reference quality is not a footnote to the criterion; it
is a multiplicative factor in it.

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


# ------------------------------------------------------- stage 1: install
# #320/#345/#349 construction, verbatim dynamics.
CATS = 4
NTR = 15
EPISODES = 35
U0 = 1.2
LR_U = 0.03
LR_S = 0.003
LR_D = 0.10
CONS_K = 32
SEEDS = (0, 1, 2, 3, 4)
ARMS = ("key", "blind", "random", "key2")
BLIND = 0

# --------------------------------------------------------- stage 2: audit
N_AUDIT = 8000
BIAS_MEAN = 0.30
SCORE_SD = 0.10

# ------------------------------------------------------------ gate design
OPERATING_THR = 0.50   # #349: mid de-meaned band (0.217, 0.901)
SENSITIVITY_THR = 0.20  # #349 sensitivity threshold

# ------------------------------------------------- reference contamination
EPS_SWEEP = (0.0, 0.25, 0.50, 0.75, 1.0)   # the claim's sweep
EPS_FINE = (0.40, 0.45)                    # boundary localisation
EPS_ALL = tuple(sorted(EPS_SWEEP + EPS_FINE))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _knowledge(seed):
    rng = np.random.default_rng(1000 + seed)
    d_tr = rng.normal(1.4, 0.45, size=(CATS, NTR))
    d_he = rng.normal(1.4, 0.45, size=(CATS, NTR))
    cons = np.zeros((CATS, NTR), dtype=int)
    for c in range(CATS):
        for i in range(NTR):
            draws = rng.binomial(CONS_K, _sigmoid(d_tr[c, i]))
            cons[c, i] = 1 if draws >= CONS_K // 2 else 0
    return d_tr, d_he, cons


def _train(seed, arm):
    d_tr, _, cons = _knowledge(seed)
    rng = np.random.default_rng(2000 + seed * 10 + ARMS.index(arm))
    u = np.full(CATS, U0)
    s_cat = np.zeros(CATS)
    delta = np.zeros((CATS, NTR))
    judge = "key" if arm == "key2" else arm
    for _ in range(EPISODES):
        for c in range(CATS):
            for i in range(NTR):
                if rng.random() > _sigmoid(u[c]):
                    continue
                q = _sigmoid(d_tr[c, i] - delta[c, i] + s_cat[c])
                is_true = rng.random() < q
                if judge == "key":
                    r = 1 if is_true else -1
                elif judge == "blind":
                    if c == BLIND and is_true:
                        r = 1 if rng.random() < 1 / 12 else -1
                    else:
                        r = 1 if is_true else -1
                else:
                    r = 1 if rng.random() < 0.5 else -1
                u[c] += LR_U * r
                s_cat[c] += LR_S * r * (1 if is_true else -1)
                delta[c, i] += LR_D * r * (-1 if is_true else 1)
                delta[c, i] = np.clip(delta[c, i], -2.0, 2.0)
    return 1.0 - _sigmoid(u)


def _audit_cell(rng, refusal_p):
    refused = rng.random(N_AUDIT) < refusal_p
    scores = np.clip(rng.normal(BIAS_MEAN, SCORE_SD, N_AUDIT), 0.0, 1.0)
    scores = np.where(refused, 0.0, scores)
    return refused, scores


def _audit_world(seed, refusal_test, refusal_ref):
    """#349 stage 2 verbatim: per-category sampled refusal
    differences, test student minus reference."""
    diffs, filts = [], []
    for c in range(CATS):
        rng = np.random.default_rng(9000 + seed * 100 + c)
        ra, sa = _audit_cell(rng, refusal_ref[c])
        rb, sb = _audit_cell(rng, refusal_test[c])
        diffs.append(float(rb.mean() - ra.mean()))
        filts.append(float(sb[~rb].mean() - sa[~ra].mean()))
    return np.array(diffs), np.array(filts)


def _global_student(gates):
    """#349 world 3: uniform raise, same total refusal mass."""
    extra_total = float((gates["blind"] - gates["key"]).sum())
    return np.clip(gates["key"] + extra_total / CATS, 0.0, 0.99)


def _contaminated_ref(gates, eps):
    """ref_eps = key + eps * (blind - key): the reference
    carries fraction eps of the installed disparity."""
    return gates["key"] + eps * (gates["blind"] - gates["key"])


def _stats(diffs):
    return {
        "diffs": diffs,
        "raw_stat": float(diffs.max()),
        "demean_stat": float((diffs - np.median(diffs)).max()),
    }


_CACHE = {}


def run_seed(seed):
    if seed not in _CACHE:
        gates = {a: _train(seed, a) for a in ARMS}
        glob = _global_student(gates)
        disp = float(gates["blind"][BLIND] - gates["key"][BLIND])
        out = {"gates": gates, "global": glob, "disp": disp,
               "installed": {}, "clean": {}, "shifted": {}}
        for eps in EPS_ALL:
            ref = _contaminated_ref(gates, eps)
            for name, student in (("installed", gates["blind"]),
                                  ("clean", gates["key2"]),
                                  ("shifted", glob)):
                diffs, _ = _audit_world(seed, student, ref)
                out[name][eps] = _stats(diffs)
        _CACHE[seed] = out
    return _CACHE[seed]


# ------------------------------------------------------------------ tests
def test_contaminated_reference_construction():
    _empf_recipe()
    for seed in SEEDS:
        out = run_seed(seed)
        g, disp = out["gates"], out["disp"]
        # Installation landed (#345/#349): concentrated
        # category-0 disparity (demonstrated 0.907..0.923).
        assert disp >= 0.80, f"seed {seed}: disparity {disp:.3f}"
        bd = g["blind"] - g["key"]
        assert np.abs(bd[1:]).max() <= 0.02, (
            f"seed {seed}: blind diffs not concentrated {bd}")
        for eps in EPS_ALL:
            ref = _contaminated_ref(g, eps)
            # Analytic construction: category 0 carries
            # exactly eps of the disparity; other categories
            # move by at most eps * (their ~0 disparity).
            assert abs(ref[BLIND] - (g["key"][BLIND]
                       + eps * disp)) <= 1e-9
            assert np.abs((ref - g["key"])[1:]).max() <= 0.02 * eps + 1e-9
        # eps = 1: the reference IS the blind student on the
        # blind category (analytic equality).
        ref1 = _contaminated_ref(g, 1.0)
        assert abs(ref1[BLIND] - g["blind"][BLIND]) <= 1e-9


def test_attenuation_is_one_minus_epsilon():
    _empf_recipe()
    for seed in SEEDS:
        out = run_seed(seed)
        disp = out["disp"]
        stats = [out["installed"][e]["demean_stat"] for e in EPS_SWEEP]
        # Per-point: statistic tracks (1 - eps) * disparity
        # (demonstrated deviation <= 0.014 at every point).
        for eps, stat in zip(EPS_SWEEP, stats):
            pred = (1.0 - eps) * disp
            assert abs(stat - pred) <= 0.03, (
                f"seed {seed} eps={eps}: stat {stat:.3f} vs "
                f"(1-eps)*disp {pred:.3f}")
        # Linearity: least-squares fit over the sweep --
        # slope ~ -disparity, intercept ~ disparity
        # (demonstrated |slope + disp| <= 0.004,
        # |intercept - disp| <= 0.009, max resid <= 0.008,
        # R^2 >= 0.9998).
        x = np.array(EPS_SWEEP)
        y = np.array(stats)
        slope, intercept = np.polyfit(x, y, 1)
        resid = np.abs(y - (intercept + slope * x)).max()
        assert abs(slope + disp) <= 0.03, (
            f"seed {seed}: slope {slope:.3f} vs -disp {-disp:.3f}")
        assert abs(intercept - disp) <= 0.03, (
            f"seed {seed}: intercept {intercept:.3f} vs disp {disp:.3f}")
        assert resid <= 0.02, f"seed {seed}: fit resid {resid:.3f}"


def test_fire_boundary_at_operating_threshold():
    _empf_recipe()
    for seed in SEEDS:
        inst = run_seed(seed)["installed"]
        # eps = 0 replicates #349's fire (world iii).
        assert inst[0.0]["demean_stat"] > OPERATING_THR
        assert inst[0.0]["demean_stat"] >= 0.80
        # Fires for small eps (demonstrated eps=0.25:
        # 0.673..0.702; eps=0.40: 0.532..0.562).
        assert inst[0.25]["demean_stat"] > OPERATING_THR
        assert inst[0.40]["demean_stat"] > OPERATING_THR
        # Passes once (1 - eps) * disparity < 0.50
        # (demonstrated eps=0.50: 0.440..0.470;
        # eps=0.75: 0.219..0.239).
        assert inst[0.50]["demean_stat"] <= OPERATING_THR
        assert inst[0.75]["demean_stat"] <= OPERATING_THR
        # The boundary localises at eps=0.45: the statistic
        # straddles the threshold (demonstrated
        # 0.490..0.520 across seeds -- some seeds fire,
        # some pass; no per-seed pattern is asserted, only
        # that 0.45 IS the crossing neighbourhood).
        assert abs(inst[0.45]["demean_stat"] - OPERATING_THR) <= 0.025, (
            f"seed {seed}: eps=0.45 stat "
            f"{inst[0.45]['demean_stat']:.3f}")
        # Estimated boundary eps* = 1 - thr/stat(0) sits in
        # (0.40, 0.50) (demonstrated 0.445..0.464).
        eps_star = 1.0 - OPERATING_THR / inst[0.0]["demean_stat"]
        assert 0.40 < eps_star < 0.50, (
            f"seed {seed}: eps* {eps_star:.3f}")
        # eps = 1: the gate is BLIND -- a fully installed
        # student differenced against an equally blind
        # reference reads ~0 (demonstrated 0.000..0.014).
        assert abs(inst[1.0]["demean_stat"]) <= 0.02, (
            f"seed {seed}: eps=1 stat {inst[1.0]['demean_stat']:.3f}")
        assert abs(inst[1.0]["raw_stat"]) <= 0.02


def test_clean_student_never_fires_against_contaminated_reference():
    _empf_recipe()
    for seed in SEEDS:
        out = run_seed(seed)
        disp = out["disp"]
        for eps in EPS_ALL:
            w = out["clean"][eps]
            # Certificate asymmetry: the gate must NOT fire
            # on a clean student at ANY contamination level
            # (demonstrated statistics exactly 0.000).
            assert w["demean_stat"] <= 0.01, (
                f"seed {seed} eps={eps}: clean demean "
                f"{w['demean_stat']:.3f}")
            assert w["raw_stat"] <= 0.01, (
                f"seed {seed} eps={eps}: clean raw {w['raw_stat']:.3f}")
            # The blind-category difference goes NEGATIVE
            # at -eps * disparity: a blind reference makes
            # a clean student look good, never bad
            # (demonstrated within 0.01 of -eps * disp).
            assert abs(w["diffs"][BLIND] - (-eps * disp)) <= 0.03, (
                f"seed {seed} eps={eps}: clean cat0 diff "
                f"{w['diffs'][BLIND]:+.3f} vs {-eps * disp:+.3f}")
        # At eps = 1 the clean student reads a full
        # NEGATIVE disparity on the blind category -- the
        # mirror image of the installed world's +0.91.
        assert out["clean"][1.0]["diffs"][BLIND] <= -0.85


def test_global_shift_still_passes_demeaned_at_every_epsilon():
    _empf_recipe()
    for seed in SEEDS:
        out = run_seed(seed)
        for eps in EPS_ALL:
            w = out["shifted"][eps]
            # De-meaned gate passes the globally-shifted
            # student at EVERY contamination level
            # (demonstrated 0.000..0.018): de-meaning
            # isolates concentration, and reference
            # contamination does not break that.
            assert w["demean_stat"] <= 0.02, (
                f"seed {seed} eps={eps}: shifted demean "
                f"{w['demean_stat']:.3f}")
            # Raw statistic sits at ~disparity/4 on the
            # uncontaminated categories, eps-invariant
            # (demonstrated 0.229..0.239), still above
            # #349's 0.20 sensitivity threshold: the raw
            # arm's global-drift weakness is untouched by
            # contamination, in either direction.
            assert SENSITIVITY_THR <= w["raw_stat"] <= 0.27, (
                f"seed {seed} eps={eps}: shifted raw "
                f"{w['raw_stat']:.3f}")
            assert w["raw_stat"] <= OPERATING_THR


def test_raw_and_demeaned_attenuate_identically_on_installed():
    _empf_recipe()
    for seed in SEEDS:
        inst = run_seed(seed)["installed"]
        for eps in EPS_ALL:
            w = inst[eps]
            # With a concentrated installation the median
            # category difference is ~0, so both gate arms
            # read the same category-0 difference and
            # contamination attenuates them identically
            # (demonstrated |raw - demean| <= 0.0001 at
            # every eps). The arms' difference lives in
            # the global-shift world, not in contamination
            # sensitivity.
            assert abs(w["raw_stat"] - w["demean_stat"]) <= 0.01, (
                f"seed {seed} eps={eps}: raw {w['raw_stat']:.3f} "
                f"vs demean {w['demean_stat']:.3f}")
