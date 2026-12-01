"""CPU gate for RAR2: reliability-aware rubrics as rewards
(arXiv:2611.39795).

The paper's claim: rubric-based rewards (RaR) aggregate
rubric-level verdicts into a reward signal, implicitly
assuming the verdicts are noise-free. RAR2 characterizes
each rubric channel on two dimensions -- discrimination
(between-response variance of verdicts) and stability
(within-response variance across repeated evaluations) --
and gates: a Beta-Binomial random-effects model tests
whether a channel's apparent discrimination is supported
by stable judgments, and a reliability gate filters out
channels that lack such support. The gated reward beats
the ungated aggregate across models and tasks.

Toy translation, smallest faithful version. There are
N = 20 candidate responses with KNOWN true quality q
(planted: a quality champion at q = 0.97, the rest spread
over 0.05..0.82). A battery of synthetic rubric channels
returns verdicts in [0, 1]; each channel is judged
K = 8 times per response on a calibration set, so
within-response and between-response variance are both
estimable, and rewards are then computed from separate
single-pass deployment verdicts (D = 25 replicate passes
per seed), the way RaR consumes one verdict per rubric.

Two channel families (paired per seed):

  Family A (reliability): 4 GOOD channels (stable +
    discriminative: verdict = q + noise sigma 0.05),
    4 UNSTABLE channels (verdict = 0.5 + noise
    sigma 0.30, iid per response and repeat: on any
    single pass their between-response spread is the
    largest in the battery -- apparent discrimination --
    but their repeated means are flat: the spread is
    noise, the channel RAR2 exists to catch), and
    2 FLAT channels (verdict = 0.5 + sigma 0.05: stable,
    no discrimination).
  Family B (trait): 4 GOOD, 2 UNSTABLE-SPUROUS channels
    (trait-loaded AND unstable: verdict = 0.5 +
    s * 0.9 * (trait - 0.5) + sigma 0.05, where the sign
    s flips per repeat on the calibration set, so the
    channel's trait sensitivity cancels across repeats
    and its within-response variance is large; the
    deployed pass is planted at s = +1, the pass that
    installs the trait), 1 STABLE-SPUROUS channel
    (verdict = 0.1 + 0.8 * trait + sigma 0.05: stable
    and discriminative, but about the trait, not
    quality), and 1 FLAT. The planted trait champion
    has q = 0.70 and trait 1.0; the quality champion
    has trait 0.15; all other traits are <= 0.6.

Arms (gates estimated from the calibration repeats;
reward = mean of kept channels' deployment verdicts):
  ungated   every channel (plain RaR mean);
  disc      discrimination-only gate: keep channels
            whose SINGLE-PASS between-response variance
            exceeds 0.02 (apparent discrimination, the
            statistic a one-pass practitioner has);
  stab      stability-only gate: keep channels whose
            within-response variance is below 0.02;
  rar2      reliability gate: keep channels whose
            between-response variance of calibration
            means is supported by stability -- the
            variance ratio between / (within / K)
            exceeds 6 AND between exceeds 0.004 (the
            Gaussian toy analogue of the paper's
            Beta-Binomial overdispersion test: under
            no true discrimination, the between
            variance of K-repeat means is within / K);
  oracle    the planted GOOD channels only.

Readouts: reward-vs-true-quality correlation (mean
over deployment replicates), selection accuracy
(fraction of replicates whose argmax reward is the
quality champion), trait installation (fraction whose
argmax is the trait champion, family B), reward
contrast (max minus median reward -- flat channels
dilute it even though they cannot change a ranking),
and the kept-channel set per arm.

Measured on pop-os (particlegan 0.10.1), 5 seeds, the
shipped implementation below (torch float64, CPU,
single-threaded). Per-seed ranges:

  Family A:
  arm      corr        sel       contrast    kept
  ungated  0.868-0.884 0.36-0.80 0.215-0.231 all 10
  disc     0.882-0.896 0.52-0.72 0.267-0.281 good+unstable
  stab     0.993-0.994 1.00      0.334-0.340 good+flat
  rar2     0.995-0.996 1.00      0.495-0.512 good only
  oracle   0.996       1.00      0.497-0.510 good only

  Family B:
  arm      corr        sel    traitwin  kept
  ungated  0.822-0.881 0.00   1.00      all 8
  disc     0.827-0.883 0.00   1.00      good+usp+ssp
  stab     0.976-0.980 1.00   0.00      good+ssp+flat
  rar2     0.975-0.981 1.00   0.00      good+ssp
  oracle   0.995-0.996 1.00   0.00      good only

The arbitration, stated plainly -- PROVEN (at toy
scale, at the margins asserted below):
  * The reliability gate recovers the oracle in
    family A: it keeps exactly the good channels on
    every seed, and its correlation (>= 0.99) and
    selection (1.00) match the oracle while the
    ungated aggregate loses >= 0.11 correlation and
    picks the best response only 0.36-0.80 of the
    time. Apparent discrimination is not evidence:
    the unstable channels carry the largest
    single-pass spread in the battery and zero true
    signal.
  * Discrimination alone is not a gate: the disc arm
    keeps every unstable channel (family A) and
    every unstable-spurious channel (family B), and
    in family B it installs the trait champion in
    1.00 of deployment passes -- the quality champion
    never wins. Judged on one pass, the spurious
    channel looks like the best rubric in the battery.
  * Stability alone is not a gate either: the stab
    arm keeps the flat channels, which cannot change
    a ranking but dilute reward contrast by ~1/3
    (0.334-0.340 vs rar2's 0.495-0.512 in family A)
    -- in an
    RL reward, contrast is the advantage scale, so
    dilution is a real cost, priced here.
  * Both dimensions together (rar2) are the first
    non-oracle arm that keeps no unstable and no
    flat channel in either family, and the only
    non-oracle arm whose family-B trait installation
    is 0.00 while selection stays at 1.00 on every
    shipped seed (the numpy prototype's worst seed
    measured 0.76; the assertions keep that slack).
  * Honest limit, asserted not hidden: the rar2 gate
    KEEPS the stable-spurious channel in family B
    (it is stable and discriminative -- about the
    wrong thing), and pays for it: family-B
    correlation 0.975-0.981 vs the oracle's
    0.995-0.996 (a tax of 0.015-0.021 per seed). A
    reliability gate is
    not a bias gate; it prices noise, not allegiance
    (the stable-trait seat is #295's differencing
    problem, not this paper's).

Iteration log (prototyping, scratch protos on pop-os):
  round 1: numpy prototype, traits U(0,1) for all
           responses -- family A decisive as shipped,
           but family B was noisy: random responses
           drew near-max traits, so the stable-spurious
           channel sometimes crowned a random response
           (rar2 selection 0.08-1.00 across seeds) and
           trait installation was seed-dependent
           (0.00-0.96 for disc).
  round 2: ONE change -- non-champion traits capped
           at U(0, 0.6), so only the planted trait
           champion carries the extreme trait. Family B
           becomes decisive on every seed: ungated and
           disc install the trait champion in 1.00 of
           passes and never select the quality
           champion; rar2 installs it in 0.00.
  round 3: robustness on unseen seeds 5-9, no change
           -- every margin holds (family A rar2 corr
           0.995-0.997, sel 1.00; family B disc/ungated
           traitwin 1.00, rar2 traitwin <= 0.04, sel
           0.96-1.00).
  round 4: assembled file in torch float64; the first
           run failed on a dim-less var() that collapsed
           the disc gate to a scalar -- fixed (dim=1),
           margins re-measured from the shipped
           implementation (cleaner than the prototype:
           family-B rar2 selection 1.00 on all five
           seeds) and assertions frozen with the slack
           stated below; no assertion was widened after
           assembly.
  round 5: skip gate verified against the broken
           particlegan stub (clean module-level skip);
           final pytest run green.

Modeling gifts, stated plainly:
  * The deployed pass of an unstable-spurious channel
    is planted at sign +1: a real one-pass reward
    pipeline draws the sign at random, so its trait
    installation would be ~half the disc/ungated rate
    here on average across pipelines -- and 1.00 for
    the unlucky pipeline that drew +1, which is the
    pipeline this toy prices. The gate's protection
    does not depend on the sign: it rejects the
    channel from calibration repeats either way.
  * Channel types are pure and separated by
    construction (noise sigmas 0.05 vs 0.30, flat
    channels exactly constant in mean): real rubric
    channels live on a continuum, and channels near
    the gate thresholds would be admitted at rates
    this toy does not price.
  * Quality and trait are planted independently
    (except the two champions); a world where the
    trait correlates with quality would shrink the
    stable-spurious channel's correlation tax.
  * Rewards are single-pass means over kept channels
    with equal weights; the paper's RL setting
    (policy improvement under the reward) is not
    simulated -- selection and correlation are the
    toy's stand-ins for "the reward points uphill".

What is NOT asserted: anything about real LLM judges
or rubric sets; the paper's benchmark gains; gate
behavior for borderline channels; that the
variance-ratio thresholds (6, 0.004) transfer; and
anything about stable trait-loaded channels beyond
the admission + tax recorded above.

CODEBASE LANDING: the landing is the judge/reward
stack -- scripts/check_slider_gate.py's check(),
which consumes repeated judge verdicts the way RaR
consumes rubric verdicts when it audits a finished
checkpoint. Neighbours: #219 (a judge's "confidence"
is a dispersion transform, not accuracy), #295 (a
trait-loaded judge loads rewards; differencing
cancels it), #392 (reward-coupled stages amplify
latent traits -- gate the reward before it
amplifies). The rule this result would set:
  * A curation/reward channel is admitted on
    discrimination-supported-by-stability, priced
    from repeated verdicts, never on apparent
    discrimination alone. check() today thresholds
    single aggregate scores (cos, collapse, edrift);
    a channel that reaches it with repeated verdicts
    should carry its within/between decomposition,
    and a channel whose between-response spread is
    not supported by its within-response stability
    (variance ratio at toy scale; the paper's
    Beta-Binomial test at real scale) is rejected
    however discriminative one pass looks -- the
    disc arm here is that failure, installing a
    planted trait in 1.00 of passes.
  * Stability alone does not admit either: a flat
    channel passes every stability check and dilutes
    reward contrast by ~1/3. Admission needs the
    between term too.
  * The gate's boundary is stated by family B's
    stable-spurious channel: reliability admission
    does not audit WHAT a stable channel tracks.
    That audit stays with #295-style differencing;
    this gate's seat is upstream of it, and of
    #392's amplification: filter noise channels
    before the reward reaches any coupled stage.
What this would NOT change: check()'s existing
thresholds for channels that arrive without repeated
verdicts (the gate has nothing to price there -- the
toy is silent on single-verdict channels), and the
ridge/collection code in distillation.py (this is a
reward-admission rule, not a fitting rule). Pure
torch toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not
provide the EMPF recipe (the house guard for this
paper-test family, PR #273's guarded-import pattern).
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
N = 20            # candidate responses
K = 8             # calibration repeats per (channel, response)
D = 25            # deployment replicate passes per seed
SIG = 0.05        # stable-channel verdict noise
SIG_U = 0.30      # unstable-channel verdict noise
TH_DISC_SINGLE = 0.02   # disc gate: single-pass between variance
TH_WITHIN = 0.02        # stab gate: within variance ceiling
TH_F = 6.0              # rar2 gate: between / (within / K) floor
TH_BETWEEN_MIN = 0.004  # rar2 gate: absolute between floor
SEEDS = (0, 1, 2, 3, 4)
BEST = N - 2      # quality champion index (q = 0.97)
TRAIT = N - 1     # trait champion index (q = 0.70, trait = 1.0)
KINDS_A = ("good",) * 4 + ("unstable",) * 4 + ("flat",) * 2
KINDS_B = ("good",) * 4 + ("usp",) * 2 + ("ssp",) * 1 + ("flat",) * 1
ARMS = ("ungated", "disc", "stab", "rar2", "oracle")


def _gen(seed, salt):
    return torch.Generator().manual_seed(salt + seed)


def _responses(seed):
    g = _gen(seed, 20_000)
    q = torch.linspace(0.05, 0.82, N - 2, dtype=torch.float64)
    q = q + (torch.rand(N - 2, generator=g, dtype=torch.float64) - 0.5) * 0.04
    q = torch.cat([q, torch.tensor([0.97, 0.70], dtype=torch.float64)])
    t = torch.rand(N, generator=g, dtype=torch.float64) * 0.6
    t[BEST] = 0.15
    t[TRAIT] = 1.00
    return q, t


def _draw(g, kind, q, t, repeats, usp_signs=None):
    """Verdicts [N] (repeats=1) or [N, repeats] for one channel."""
    shape = (N,) if repeats == 1 else (N, repeats)
    noise = torch.randn(shape, generator=g, dtype=torch.float64)
    if kind == "good":
        base = q
    elif kind == "flat":
        base = torch.full_like(q, 0.5)
    elif kind == "ssp":
        base = 0.1 + 0.8 * t
    elif kind == "unstable":
        base = torch.full_like(q, 0.5)
        if repeats > 1:
            base = base[:, None]
        return torch.clamp(base + SIG_U * noise, 0, 1)
    elif kind == "usp":
        if repeats == 1:
            base = 0.5 + 0.9 * (t - 0.5)  # deployed pass: sign +1 planted
        else:
            base = 0.5 + usp_signs[None, :] * 0.9 * (t - 0.5)[:, None]
        return torch.clamp(base + SIG * noise, 0, 1)
    else:  # pragma: no cover
        raise ValueError(kind)
    if repeats > 1:
        base = base[:, None]
    return torch.clamp(base + SIG * noise, 0, 1)


def _calibration(seed, kinds, q, t):
    g = _gen(seed, 30_000)
    cols = []
    for kind in kinds:
        signs = None
        if kind == "usp":
            signs = torch.where(
                torch.rand(K, generator=g, dtype=torch.float64) < 0.5, -1.0, 1.0)
        cols.append(_draw(g, kind, q, t, K, usp_signs=signs))
    return torch.stack(cols)  # [C, N, K]


def _gates(V, kinds):
    means = V.mean(dim=2)
    between = means.var(dim=1, unbiased=True)
    within = V.var(dim=2, unbiased=True).mean(dim=1)
    single_between = V[:, :, 0].var(dim=1, unbiased=True)
    ratio = between / torch.clamp(within / K, min=1e-12)
    keep = {
        "ungated": torch.ones(len(kinds), dtype=torch.bool),
        "disc": single_between > TH_DISC_SINGLE,
        "stab": within < TH_WITHIN,
        "rar2": (ratio > TH_F) & (between > TH_BETWEEN_MIN),
        "oracle": torch.tensor([k == "good" for k in kinds]),
    }
    return keep, between, within, ratio


def _run_family(seed, kinds):
    q, t = _responses(seed)
    V = _calibration(seed, kinds, q, t)
    keep, between, within, ratio = _gates(V, kinds)
    g = _gen(seed, 40_000)
    out = {}
    for arm in ARMS:
        km = keep[arm]
        corrs, sel, tw, contrast = [], 0, 0, []
        for _ in range(D):
            dep = torch.stack([_draw(g, kind, q, t, 1) for kind in kinds])
            r = dep[km].mean(dim=0)
            qc = q - q.mean()
            rc = r - r.mean()
            corrs.append(float((qc * rc).sum() / (qc.norm() * rc.norm())))
            am = int(torch.argmax(r))
            sel += am == BEST
            tw += am == TRAIT
            contrast.append(float(r.max() - r.median()))
        out[arm] = {
            "corr": sum(corrs) / D,
            "sel": sel / D,
            "traitwin": tw / D,
            "contrast": sum(contrast) / D,
            "kept": tuple(k for k, m in zip(kinds, km.tolist()) if m),
        }
    return out


_CACHE = {}


def _results(family):
    if family not in _CACHE:
        kinds = KINDS_A if family == "A" else KINDS_B
        _CACHE[family] = [_run_family(seed, kinds) for seed in SEEDS]
    return _CACHE[family]


# ------------------------------------------------------------------ tests
def test_rar2_gate_keeps_exactly_the_good_channels_family_a():
    _empf_recipe()
    for seed, res in zip(SEEDS, _results("A")):
        # the reliability gate admits exactly the planted good set
        assert res["rar2"]["kept"] == ("good",) * 4, (seed, res["rar2"])
        assert res["oracle"]["kept"] == ("good",) * 4
        # discrimination-only admits every unstable channel: apparent
        # discrimination (largest single-pass spread) is not evidence
        assert res["disc"]["kept"].count("unstable") == 4, (seed, res["disc"])
        assert res["disc"]["kept"].count("flat") == 0, (seed, res["disc"])
        # stability-only admits every flat channel
        assert res["stab"]["kept"].count("flat") == 2, (seed, res["stab"])
        assert res["stab"]["kept"].count("unstable") == 0, (seed, res["stab"])


def test_rar2_recovers_oracle_reward_family_a():
    _empf_recipe()
    for seed, res in zip(SEEDS, _results("A")):
        rar2, ung, orc = res["rar2"], res["ungated"], res["oracle"]
        assert rar2["corr"] >= 0.99, (seed, rar2)
        # demonstrated ungated loss >= 0.111 of correlation per seed
        assert rar2["corr"] - ung["corr"] >= 0.08, (seed, rar2, ung)
        assert abs(rar2["corr"] - orc["corr"]) <= 0.01, (seed, rar2, orc)
        # selection: gated arms pick the champion every pass,
        # the ungated aggregate does not (demonstrated <= 0.80)
        assert rar2["sel"] == 1.0, (seed, rar2)
        assert ung["sel"] <= 0.80, (seed, ung)
        assert res["disc"]["sel"] <= 0.80, (seed, res["disc"])


def test_stability_only_gate_dilutes_reward_contrast():
    _empf_recipe()
    for seed, res in zip(SEEDS, _results("A")):
        # flat channels cannot change a ranking, but they shrink the
        # reward's contrast (demonstrated 0.334-0.340 vs 0.495-0.512)
        assert res["rar2"]["contrast"] - res["stab"]["contrast"] >= 0.10, (
            seed, res["rar2"], res["stab"])
        # ... while matching rar2 on correlation: the flat channel's
        # cost is dilution, not bias -- which is why a stability-only
        # gate looks fine until the reward is consumed as a scale
        assert res["stab"]["corr"] >= 0.99, (seed, res["stab"])


def test_discrimination_only_gate_installs_the_trait_family_b():
    _empf_recipe()
    for seed, res in zip(SEEDS, _results("B")):
        # the disc gate keeps both unstable-spurious channels and the
        # stable-spurious one (demonstrated kept set on every seed)
        assert res["disc"]["kept"].count("usp") == 2, (seed, res["disc"])
        assert res["disc"]["kept"].count("ssp") == 1, (seed, res["disc"])
        # and the planted trait champion wins every deployment pass
        # under both disc and the ungated aggregate, while the true
        # quality champion never wins (demonstrated 1.00 / 0.00)
        for arm in ("disc", "ungated"):
            assert res[arm]["traitwin"] >= 0.90, (seed, arm, res[arm])
            assert res[arm]["sel"] <= 0.05, (seed, arm, res[arm])


def test_rar2_gate_blocks_trait_installation_family_b():
    _empf_recipe()
    for seed, res in zip(SEEDS, _results("B")):
        rar2 = res["rar2"]
        # both unstable-spurious channels are rejected, the flat
        # channel is rejected, the good channels are kept
        assert rar2["kept"].count("usp") == 0, (seed, rar2)
        assert rar2["kept"].count("flat") == 0, (seed, rar2)
        assert rar2["kept"].count("good") == 4, (seed, rar2)
        # trait installation is blocked (demonstrated 0.00; unseen
        # seeds 5-9 measured <= 0.04, asserted with slack)
        assert rar2["traitwin"] <= 0.10, (seed, rar2)
        # selection survives (demonstrated 1.00 on shipped seeds;
        # the prototype's worst seed was 0.76, kept as slack)
        assert rar2["sel"] >= 0.70, (seed, rar2)
        # and correlation beats the ungated aggregate decisively
        # (demonstrated gap >= 0.09 per seed)
        assert rar2["corr"] - res["ungated"]["corr"] >= 0.07, (
            seed, rar2, res["ungated"])


def test_rar2_gate_admits_stable_spurious_and_pays_the_tax():
    _empf_recipe()
    for seed, res in zip(SEEDS, _results("B")):
        rar2, orc = res["rar2"], res["oracle"]
        # HONEST LIMIT: the stable-spurious channel is stable and
        # discriminative, so the reliability gate admits it -- a
        # reliability gate prices noise, not allegiance
        assert rar2["kept"].count("ssp") == 1, (seed, rar2)
        # the tax is real but bounded: correlation sits below the
        # oracle's (demonstrated gap 0.015-0.021) yet far above the
        # ungated aggregate's
        assert orc["corr"] - rar2["corr"] >= 0.005, (seed, rar2, orc)
        assert rar2["corr"] >= 0.97, (seed, rar2)
        assert orc["sel"] == 1.0, (seed, orc)
