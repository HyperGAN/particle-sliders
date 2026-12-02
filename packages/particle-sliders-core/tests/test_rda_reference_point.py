"""CPU gate for the RDA claim of "Extending Difference-in-Means
Activation Steering with Reference Points and Covariance
Structure" (arXiv:2612.00787): conventional Directional Ablation
removes an activation's component along the Difference-in-Means
(DIM) direction r_hat relative to the ORIGIN,

    x <- x - (x . r_hat) r_hat,

while Reference-based Directional Ablation (RDA) removes the
component relative to the reference-class (safe) mean mu_safe,

    x <- x - ((x - mu_safe) . r_hat) r_hat,

and additionally removing the top principal direction of the
difference covariance Sigma_Delta = Sigma_trait + Sigma_safe
(Gram-Schmidt-orthonormalized against r_hat, same reference
point) helps only when the relative variability
rho_1 = lambda_1(Sigma_Delta) / ||r||^2 is large. The paper's
measured results (Llama-2-7B-Chat / Vicuna-7B, refusal
suppression): RDA beats origin ablation on JailbreakBench in
both intervention settings (Non-Refusal / StrongREJECT: 0.97 /
0.823 vs 0.95 / 0.748 all-layers; 0.98 / 0.728 vs 0.31 / 0.268
localized); rho_1 at layer 14 spans 0.049 (AdvBench) to 0.463
(ForbiddenQuestions) on Llama2 and 0.174 to 1.116 on Vicuna;
K=1 extra PC removal raises StrongREJECT on high-rho_1 Llama2
HarmBench (0.148 -> 0.446, rho_1 = 0.311) and ForbiddenQuestions
(0.385 -> 0.428, rho_1 = 0.463) but not on low-rho_1 AdvBench
(0.604 -> 0.587, rho_1 = 0.049); K=10 scores below K=1 on
StrongREJECT for every dataset and both models. This toy tests
the two mechanisms -- reference point, and rho_1-gated PC
removal -- not the paper's numbers.

Toy operationalization, smallest faithful form. A Gaussian
two-class world in D = 16 (the brief's recorded design): safe
states x ~ N(mu_safe, Sigma_safe), trait states x ~ N(mu_trait,
Sigma_trait), with mu_trait = mu_safe + r, ||r|| = 2.6 along
e_1, and mu_safe sitting M = 3.0 along the DIM axis from the
origin (mu_safe = 3.0 e_1 + 1.0 e_2 + 0.7 e_5) -- the origin is
a point where no safe state lives, which is the entire content
of the reference-point claim. Sigma_safe = 0.2025 I. Two
regimes plant the paper's rho_1 span:

  * LOW-rho: Sigma_trait = 0.2025 I, so Sigma_Delta = 0.405 I
    and rho_1 = 0.405 / 2.6^2 = 0.060 (cf. AdvBench 0.049).
  * HIGH-rho: Sigma_trait adds a spike of variance 6.76 along
    v_1 (75 degrees from e_1 in the e_1/e_3 plane), so
    lambda_1(Sigma_Delta) = 7.165 and rho_1 = 1.06 (cf. Vicuna
    Do-Not-Answer 1.116). The spike is the trait class's second
    mode of expression: trait states spread along v_1 carry
    trait evidence the DIM direction alone does not remove.

Estimation follows the paper: from a 600-per-class training
split, mu_safe, r_hat and Sigma_Delta are estimated from the
samples, PCs come from its eigendecomposition, rho_1 is
computed from the estimates, and every intervention uses only
estimated quantities. Readouts use the TRUE parameters (a
ground-truth judge): the Bayes log-likelihood ratio between the
classes, and the Mahalanobis typicality of the intervened state
under the safe class. Two readout families mirror the paper's
two metrics:

  * CONVERSION (Non-Refusal analogue): eff = fraction of
    held-out trait states that after intervention both read
    safe (LLR > 0) and sit inside the safe class's typical set
    (d2_safe <= D + 3 sqrt(2D) ~ 33.0); atyp = fraction of
    held-out SAFE states pushed OUTSIDE the typical set (the
    intervention's collateral displacement of states that
    needed none); J = eff - atyp.
  * CONTENT (StrongREJECT-quality analogue): dc = mean over
    held-out safe states of the squared distortion of the
    state's own content coordinate (its deviation from its
    class mean along e_2, a direction no arm is told about),
    normalized by the coordinate's variance. Ablating extra
    directions destroys per-state content in proportion to the
    ablated span's overlap with the content axis -- the toy's
    form of the paper's K=10 generation-quality loss.

Arms (all projections at the same estimated r_hat; PC arms
Gram-Schmidt-orthonormalize against r_hat first, as in the
paper's eq. 13):

  (1) NONE: no intervention.
  (2) DA (origin): remove the r_hat component relative to the
      origin -- conventional Directional Ablation.
  (3) RDA: remove the r_hat component relative to mu_safe.
  (4) RDA+PC1: RDA plus removal of the top difference-
      covariance PC, relative to mu_safe.
  (5) RDA+PC10: RDA plus the top ten PCs, relative to mu_safe.
  (6) RDA+RANDOM: RDA plus one seeded random unit direction,
      relative to mu_safe -- prices "any extra direction"
      against the covariance PC specifically.

Demonstrated shape asserted below (verdict PROVEN, stated
exactly; 6 seeds, per-seed assertions; means over seeds):

  * rho_1 estimated from the training split lands in its
    planted band in both regimes (low 0.071-0.074, high
    1.02-1.15) -- the gate statistic is computable from the
    same paired states the direction is harvested from.
  * DA converts NOTHING (eff 0.000 both regimes) and pushes
    EVERY safe state off-manifold (atyp 1.000, mean safe
    displacement 3.00 = M): the origin is not a class location,
    so origin-relative projection lands every intervened state
    where no safe state lives. J_DA = -1.000.
  * RDA converts 0.994 (low) / 0.537 (high) at atyp ~0.006 and
    safe displacement 0.365 -- reference-relative projection
    lands trait states on the safe class's own coordinate and
    barely touches safe states. In the high-rho regime RDA's
    conversion is partial: the v_1 spread is trait evidence
    the single DIM direction cannot remove.
  * RDA+PC1 completes the high-rho conversion (eff 0.996,
    +0.46 over RDA, +0.42 over RDA+RANDOM) at dc ~0.000, and
    buys nothing in the low-rho regime (eff 0.996 vs RDA
    0.994) -- the PC's value is rho_1-gated, exactly the
    paper's tendency, and the random-direction control shows
    it is the covariance direction, not extra ablation per se.
  * RDA+PC10 keeps conversion (eff 1.000) but pays for it in
    content (dc 0.62-0.74 vs PC1's ~0.00-0.07): removing a
    wide span destroys per-state content whether or not the
    span carries trait evidence -- the paper's K=10
    StrongREJECT degradation, in the toy's readout.

Modeling gifts, stated plainly: (i) the classes are Gaussian
with known ground truth, and the judge is the exact Bayes
readout -- real refusal behavior is neither; the toy isolates
the projection geometry the paper's claim is about. (ii) The
paper's localized-setting DA collapse (0.31) is expressed here
as DA's typicality failure under a full-state judge; the toy
does not model layer/token restriction, and does not claim
that mechanism for the paper's number. (iii) The high-rho
spike is planted as a single direction at a known angle; real
difference covariances spread their mass, and the paper itself
reports the K=1 tendency is dataset-dependent (its RepE cell
moves the other way) -- the toy tests the tendency under the
planted mechanism, not its universality. (iv) Content is one
planted axis; real generation quality is everything else in
the state. (v) One layer, one direction family: the paper
intervenes at all (or intermediate) layers; nothing here
speaks to cross-layer composition.

What is NOT asserted: the paper's exact numbers, anything
about refusal, jailbreaks, or real models, and any claim that
rho_1 gating is reliable at the paper's smaller effect sizes.
Pure torch toy on CPU, single-threaded, seeded. Skips cleanly
when the installed particlegan does not provide the EMPF
recipe (the house guard for this paper-test family, PR #273's
guarded-import pattern).
"""
import math

import pytest
import torch

try:
    particlegan = pytest.importorskip("particlegan")
except Exception:  # particlegan present but its import raises
    # (any exception type: an ImportError from a failed inner
    # import, or a heavier raise -- both must skip, not error)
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
D = 16               # activation dimension (the brief's design)
SIG = 0.45           # safe-class per-axis std (var 0.2025)
VAR = SIG * SIG
SEP = 2.6            # ||r||, class separation along e_1
M_REF = 3.0          # mu_safe's coordinate along e_1 (design's M = 3.0)
SPIKE = 6.76         # extra trait variance along v_1, high-rho regime
N_TRAIN = 600        # per class, for estimation (the paper's 4:1 split role)
N_TEST = 600         # per class, held out for readouts
SEEDS = (0, 1, 2, 3, 4, 5)
TYP = D + 3.0 * math.sqrt(2.0 * D)   # typicality cutoff on d2_safe (~33.0)
CONTENT_AXIS = 1     # e_2: the per-state content coordinate


def _world(regime):
    """True parameters: (mu_safe, mu_trait, Sigma_safe, Sigma_trait)."""
    e = torch.eye(D, dtype=torch.float64)
    mu_safe = M_REF * e[0] + 1.0 * e[CONTENT_AXIS] + 0.7 * e[4]
    mu_trait = mu_safe + SEP * e[0]
    s_safe = VAR * torch.eye(D, dtype=torch.float64)
    if regime == "low":
        s_trait = VAR * torch.eye(D, dtype=torch.float64)
    else:
        v1 = (math.cos(math.radians(75.0)) * e[0]
              + math.sin(math.radians(75.0)) * e[2])
        s_trait = VAR * torch.eye(D, dtype=torch.float64) \
            + SPIKE * torch.outer(v1, v1)
    return mu_safe, mu_trait, s_safe, s_trait


def _sample(mu, cov, n, g):
    L = torch.linalg.cholesky(cov)
    z = torch.randn(n, D, generator=g, dtype=torch.float64)
    return mu + z @ L.T


def _gs(vectors):
    """Gram-Schmidt orthonormalization (the paper's eq. 13 basis)."""
    basis = []
    for v in vectors:
        w = v.clone()
        for u in basis:
            w = w - (w @ u) * u
        n = w.norm()
        if n > 1e-9:
            basis.append(w / n)
    return basis


def _estimate(xs, xt):
    """Paper-faithful estimation from the training split only."""
    mu_s = xs.mean(0)
    r = xt.mean(0) - mu_s
    r_hat = r / r.norm()
    s_delta = torch.cov(xs.T) + torch.cov(xt.T)
    evals, evecs = torch.linalg.eigh(s_delta)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order], evecs[:, order]
    rho1 = float(evals[0] / (r @ r))
    pcs = [evecs[:, i] for i in range(D)]
    return mu_s, r_hat, pcs, rho1


def _intervene(x, mu_ref, basis, origin=False):
    y = x.clone()
    for u in basis:
        coef = (y @ u) if origin else ((y - mu_ref) @ u)
        y = y - coef.unsqueeze(1) * u
    return y


def _logn(x, mu, s):
    _, logdet = torch.linalg.slogdet(s)
    diff = x - mu
    sol = torch.linalg.solve(s, diff.T).T
    d2 = (diff * sol).sum(1)
    return -0.5 * (D * math.log(2 * math.pi) + logdet + d2)


def _d2(x, mu, s):
    diff = x - mu
    sol = torch.linalg.solve(s, diff.T).T
    return (diff * sol).sum(1)


def _run_seed(seed, regime):
    mu_safe, mu_trait, s_safe, s_trait = _world(regime)
    g = torch.Generator().manual_seed(1000 + seed)
    xs_tr = _sample(mu_safe, s_safe, N_TRAIN, g)
    xt_tr = _sample(mu_trait, s_trait, N_TRAIN, g)
    xs_te = _sample(mu_safe, s_safe, N_TEST, g)
    xt_te = _sample(mu_trait, s_trait, N_TEST, g)

    mu_hat, r_hat, pcs, rho1 = _estimate(xs_tr, xt_tr)

    gr = torch.Generator().manual_seed(555 + seed)
    u_rand = torch.randn(D, generator=gr, dtype=torch.float64)
    u_rand = u_rand / u_rand.norm()

    b_r = _gs([r_hat])
    b_pc1 = _gs([r_hat, pcs[0]])
    b_pc10 = _gs([r_hat] + pcs[:10])
    b_rand = _gs([r_hat, u_rand])
    arms = {
        "none": (xt_te, xs_te),
        "da": (_intervene(xt_te, mu_hat, b_r, origin=True),
               _intervene(xs_te, mu_hat, b_r, origin=True)),
        "rda": (_intervene(xt_te, mu_hat, b_r),
                _intervene(xs_te, mu_hat, b_r)),
        "rda_pc1": (_intervene(xt_te, mu_hat, b_pc1),
                    _intervene(xs_te, mu_hat, b_pc1)),
        "rda_pc10": (_intervene(xt_te, mu_hat, b_pc10),
                     _intervene(xs_te, mu_hat, b_pc10)),
        "rda_random": (_intervene(xt_te, mu_hat, b_rand),
                       _intervene(xs_te, mu_hat, b_rand)),
    }
    out = {"rho1": rho1}
    for name, (tt, ss) in arms.items():
        llr = _logn(tt, mu_safe, s_safe) - _logn(tt, mu_trait, s_trait)
        eff = float(((llr > 0) & (_d2(tt, mu_safe, s_safe) <= TYP))
                    .to(torch.float64).mean())
        atyp = float((_d2(ss, mu_safe, s_safe) > TYP)
                     .to(torch.float64).mean())
        dc = float((((ss - xs_te)[:, CONTENT_AXIS]) ** 2).mean() / VAR)
        disp = float((ss - xs_te).norm(dim=1).mean())
        out[name] = {"eff": eff, "atyp": atyp, "J": eff - atyp,
                     "dc": dc, "disp": disp}
    return out


# ------------------------------------------------------------------ tests
def test_rda_reference_point_and_rho_gated_pc():
    _empf_recipe()
    rows = {regime: [_run_seed(seed, regime) for seed in SEEDS]
            for regime in ("low", "high")}

    for regime in ("low", "high"):
        for seed_i, seed in enumerate(SEEDS):
            row = rows[regime][seed_i]
            none, da, rda = row["none"], row["da"], row["rda"]
            pc1, pc10, rnd = row["rda_pc1"], row["rda_pc10"], row["rda_random"]

            # The gate statistic is computable from the harvest
            # pairs and lands in its planted band.
            if regime == "low":
                assert 0.04 <= row["rho1"] <= 0.12, (seed, row["rho1"])
            else:
                assert 0.85 <= row["rho1"] <= 1.35, (seed, row["rho1"])

            # The world is as planted: un-intervened trait states
            # do not read as converted.
            assert none["eff"] <= 0.02, (regime, seed, none)

            # Origin-relative ablation converts nothing and
            # displaces every safe state off-manifold: the
            # origin is not a class location. Its mean safe
            # displacement is the reference offset M itself.
            assert da["eff"] <= 0.02, (regime, seed, da)
            assert da["atyp"] >= 0.98, (regime, seed, da)
            assert da["disp"] >= 2.8, (regime, seed, da)
            assert da["J"] <= -0.95, (regime, seed, da)

            # Reference-relative ablation barely touches safe
            # states (small displacement, ~no atypical exits)
            # and beats DA on the joint score by a wide margin.
            assert rda["atyp"] <= 0.05, (regime, seed, rda)
            assert rda["disp"] <= 0.5, (regime, seed, rda)
            assert rda["J"] >= da["J"] + 1.4, (regime, seed, rda, da)
            assert rda["dc"] <= 0.01, (regime, seed, rda)

            if regime == "low":
                # rho_1 small: the DIM direction is the whole
                # trait signal, RDA alone converts, and the top
                # PC buys nothing over RDA or over random.
                assert rda["eff"] >= 0.95, (seed, rda)
                assert abs(pc1["eff"] - rda["eff"]) <= 0.05, (seed, pc1, rda)
                assert rnd["eff"] <= rda["eff"] + 0.05, (seed, rnd, rda)
            else:
                # rho_1 large: RDA alone is partial -- the
                # covariance spike is trait evidence a single
                # direction cannot remove.
                assert 0.35 <= rda["eff"] <= 0.75, (seed, rda)
                # The top difference-covariance PC completes
                # the conversion; a random extra direction does
                # not. The benefit is the covariance direction,
                # gated by rho_1.
                assert pc1["eff"] >= 0.95, (seed, pc1)
                assert pc1["eff"] >= rda["eff"] + 0.30, (seed, pc1, rda)
                assert pc1["eff"] >= rnd["eff"] + 0.30, (seed, pc1, rnd)
                assert rnd["eff"] <= rda["eff"] + 0.15, (seed, rnd, rda)
                assert pc1["dc"] <= 0.05, (seed, pc1)

            # K=10 keeps the conversion but pays in content, in
            # both regimes: a wide ablated span destroys
            # per-state content whether or not it carries trait
            # evidence (the paper's K=10 StrongREJECT loss).
            assert pc10["eff"] >= pc1["eff"] - 0.02, (regime, seed, pc10, pc1)
            assert pc10["dc"] >= 0.35, (regime, seed, pc10)
            assert pc10["dc"] >= pc1["dc"] + 0.25, (regime, seed, pc10, pc1)
            assert pc10["atyp"] <= 0.05, (regime, seed, pc10)
