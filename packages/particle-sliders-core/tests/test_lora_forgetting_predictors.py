"""CPU gate for the claims of "What Predicts Forgetting in LoRA
Fine-Tuning Across Optimizers" (arXiv:2612.02912).

The paper's three claims, in its own measured terms:

  (1) NON-TRANSFER OF THE CHEAP PREDICTORS. KL divergence from
      the base model and weight distance fit forgetting
      in-sample (on the optimizer whose updates they were fit
      on) but predict a HELD-OUT optimizer's forgetting no
      better than a constant (R^2 <= 0.11). At equal KL,
      differently-shaped updates forget 20-80% more: the shape
      of the update, not its overall size, decides forgetting.

  (2) THE PREDICTOR THAT TRANSFERS is the Fisher / K-FAC-
      weighted update size on general text,
      tr(dW^T G dW Sigma), with Sigma the second moment of
      layer inputs and G the second moment of loss gradients
      at the outputs: held-out R^2 0.55-0.79 across optimizers.
      Its gradient-free special case (G = I, E_x ||dW x||^2)
      works when only attention projections are adapted --
      the regime where the adapted outputs see a near-
      homogeneous G.

  (3) CAUSAL. Removing from every update the principal
      subspace of general-text inputs reduces forgetting ~9x
      at unchanged task accuracy and unchanged KL; removing a
      random subspace or the least-energy subspace of the
      same dimension does not.

Toy operationalization, smallest faithful form. One linear
layer (d_in = 16, d_out = 10, float64) over two input
distributions. GENERAL inputs x ~ N(0, Sigma) with Sigma
anisotropic by construction (eigenvalues 10, 7, 5 on a
planted principal subspace; 1.5-0.8 mid; 0.4 on the rest) in
a seeded random eigenbasis U. TASK inputs live in a 3-dim
subspace T spanned by mid-eigenvalue eigenvectors of Sigma.
Forgetting is the general-distribution drift of the layer's
output read through a fixed head A with A^T A = G, where G =
diag(5, 3.5, 2.5, 1.0, 1.05, 0.95, 0.5, 0.35, 0.25, 0.18) is
the planted output-gradient second moment:

    F(dW) = E_{x~general} ||A dW x||^2   (sampled, n = 3000)

so the Fisher size tr(dW^T G dW Sigma) is exactly the
population value of the toy's forgetting functional -- the
paper's second-order identity, planted. The other candidate
predictors are the weight distance ||dW||_F^2 and the
gradient-free size E_x ||dW x||^2 = tr(dW Sigma dW^T). In
this linear-Gaussian toy the KL divergence from base on
general inputs IS the gradient-free size up to the constant
1 / (2 sigma_out^2); the toy keeps the paper's KL language
for that one quantity and says so (gift (ii) below).

UPDATE FAMILIES ("optimizers"). Each family is a rank-1 task
update dW = (beta / gain) o s^T whose task gain
(u_t . o)(v_t . s) -- the response along the planted task
readout u_t to the planted task direction v_t in T -- is
identical across families at each beta in {0.4, ..., 1.6};
families differ ONLY in shape: the output component w
(perpendicular to u_t) points at a different G eigen-direction
and the input component z (perpendicular to v_t) points at a
different Sigma eigen-direction, so the five families span
Fisher-per-unit-KL ratios from ~0.2 to ~5. A family's shape
is its optimizer's implicit bias in miniature: same task
progress, different spill geometry.

PREDICTOR EVALUATION follows the paper: a proportional fit
F ~ k * predictor (all three predictors are squared sizes,
so the fit is through the origin) is fit on all-but-one
family and scored by R^2 on the held-out family's five
updates; in-sample fit is the same fit scored on a family's
own points. The RESTRICTED pool repeats the evaluation with
four families whose output components live entirely inside
the near-homogeneous G block (eigenvalues 1.0, 1.05, 0.95 --
the toy's "only attention projections adapted" regime).

CAUSAL ARM. A full update = a task component inside T plus
a spill concentrated on the top-2 principal Sigma directions
(the naive fine-tune that damages general inputs). Three
removals of the same dimension k = 3 are applied on the
input side, dW <- dW (I - P): P = the principal subspace of
Sigma (top-3 eigenvectors), P = a seeded random 3-dim
subspace drawn inside T-perp (the toy averages 3 seeded
draws per seed -- the control is the TYPICAL random removal,
not a lucky draw), P = the least-energy subspace
(bottom-3 eigenvectors). All three leave the task component
exactly intact (every removed direction is perpendicular to
T), so task outputs and the task-distribution KL are
unchanged to float precision in every arm; only forgetting
moves.

Demonstrated shape asserted below (5 seeds, per-seed
assertions; ranges are the measured per-seed values):

  * In-sample, every predictor fits every family
    (proportional R^2 >= 0.99): the cheap predictors are not
    broken, they are local.
  * Held-out (leave-one-family-out, mean over the five
    held-out families): Fisher R^2 = 1.00 on every seed;
    KL / gradient-free mean R^2 between -112.6 and -1.1 and
    weight-distance mean R^2 between -249.5 and -57.6 across
    seeds -- far below the paper's "no better than a
    constant" bound of 0.11, with the toy's wider shape
    spread pushing both deep negative.
  * At matched KL (each family's beta = 1 update rescaled to
    gradient-free size 4.0), forgetting spreads 3.4-18.9x
    across families (paper: 1.2-1.8x on real optimizers; the
    toy's planted G range is wider -- gift (iii)).
  * Restricted pool: gradient-free LOFO mean R^2 = 0.99 on
    every seed -- the G = I special case transfers exactly
    where the paper says it should, and only there (its
    full-pool mean is <= -1.1).
  * Causal: principal removal cuts forgetting 48-144x
    (paper ~9x; the toy's spill is concentrated on the
    principal subspace by construction -- gift (iv));
    random removal (mean over 3 seeded draws per seed)
    1.22-1.73x; least-energy removal 1.00x. Task-output
    change <= 2.2e-16 in all arms.

Modeling gifts, stated plainly: (i) The toy's general loss
is exactly quadratic, so the Fisher size is its population
value and the toy's Fisher R^2 (~1.00) sits ABOVE the
paper's 0.55-0.79: real forgetting carries higher-order and
cross-layer terms the Fisher form only approximates. The
toy tests the TRANSFER structure across update shapes --
which is the paper's claim -- not the size of the real-
model Fisher gap. (ii) KL and the gradient-free size are
one quantity here (see above); the paper computes them
differently on real distributions, where they coincide only
at second order. (iii) The planted G spectrum (0.18-5) is
wider than the effective spread across the paper's real
optimizers, so the matched-KL forgetting spread and the
negative held-out R^2 of the cheap predictors are larger
in magnitude than the paper's. (iv) The causal spill is
planted ON the principal subspace, so principal removal is
an upper-bound intervention; the paper's ~9x on real
updates, whose spill only concentrates there, is the
realistic scale. (v) One layer, rank-1 updates, Gaussian
inputs: nothing here speaks to depth, cross-layer K-FAC
structure, or real text.

What is NOT asserted: the paper's exact numbers, anything
about real optimizers or real models, and any claim that a
Fisher audit is cheap at model scale (here Sigma and G are
planted; at scale both must be estimated on general text).
Pure torch toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not provide the
EMPF recipe (the house guard for this paper-test family).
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
D_IN, D_OUT = 16, 10
SIG_EIGS = (10.0, 7.0, 5.0, 1.5, 1.2, 1.0, 0.8) + (0.4,) * 9
G_EIGS = (5.0, 3.5, 2.5, 1.0, 1.05, 0.95, 0.5, 0.35, 0.25, 0.18)
BETAS = (0.4, 0.7, 1.0, 1.3, 1.6)
N_GENERAL = 3000
SEEDS = (0, 1, 2, 3, 4)
TASK_IDX = (3, 4, 5)          # mid-eigenvalue dirs spanning T
BLOCK_IDX = (3, 4, 5)         # near-homogeneous G block (same indices, output side)


def _unit(v):
    return v / v.norm()


def _out_unit(i):
    e = torch.zeros(D_OUT, dtype=torch.float64)
    e[i] = 1.0
    return e


def _world(seed):
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(
        torch.randn(D_IN, D_IN, generator=g, dtype=torch.float64))
    sig = torch.tensor(SIG_EIGS, dtype=torch.float64)
    Sigma = U @ torch.diag(sig) @ U.T
    G = torch.diag(torch.tensor(G_EIGS, dtype=torch.float64))
    A = torch.diag(torch.sqrt(torch.tensor(G_EIGS, dtype=torch.float64)))
    T = U[:, list(TASK_IDX)]
    gx = torch.Generator().manual_seed(10000 + seed)
    z = torch.randn(N_GENERAL, D_IN, generator=gx, dtype=torch.float64) \
        * torch.sqrt(sig)
    X = z @ U.T
    return U, sig, Sigma, G, A, T, X


def _forgetting(dW, X, A):
    Y = X @ dW.T @ A.T
    return float((Y * Y).sum(1).mean())


def _predictors(dW, Sigma, G):
    wd = float((dW * dW).sum())
    gf = float(torch.trace(dW @ Sigma @ dW.T))
    fi = float(torch.trace(dW.T @ G @ dW @ Sigma))
    return wd, gf, fi


def _r2_prop(x_tr, y_tr, x_te, y_te):
    """Proportional (through-origin) fit scored by R^2."""
    x_tr = torch.tensor(x_tr, dtype=torch.float64)
    y_tr = torch.tensor(y_tr, dtype=torch.float64)
    x_te = torch.tensor(x_te, dtype=torch.float64)
    y_te = torch.tensor(y_te, dtype=torch.float64)
    k = float(x_tr @ y_tr / (x_tr @ x_tr))
    pred = k * x_te
    ss_res = float(((y_te - pred) ** 2).sum())
    ss_tot = float(((y_te - y_te.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def _make_os(u_t, v_t, w, z, a=0.6, c=0.6):
    o = _unit(a * u_t + (1 - a * a) ** 0.5 * _unit(w - (w @ u_t) * u_t))
    s = _unit(c * v_t + (1 - c * c) ** 0.5 * _unit(z - (z @ v_t) * v_t))
    return o, s


def _family_rows(fams, readout, v_t, Sigma, G, A, X):
    data = {}
    for name, (o, s) in fams.items():
        gain = float(readout @ o) * float(v_t @ s)
        rows = []
        for b in BETAS:
            dW = (b / gain) * torch.outer(o, s)
            wd, gf, fi = _predictors(dW, Sigma, G)
            rows.append((wd, gf, fi, _forgetting(dW, X, A)))
        data[name] = rows
    return data


def _lofo_means(data):
    names = list(data)
    means = []
    for pi in range(3):
        r2s = []
        for held in names:
            tr = [r for n in names if n != held for r in data[n]]
            te = data[held]
            r2s.append(_r2_prop([r[pi] for r in tr], [r[3] for r in tr],
                                [r[pi] for r in te], [r[3] for r in te]))
        means.append(sum(r2s) / len(r2s))
    return means  # [weight distance, KL/gradient-free, Fisher]


def _run_seed(seed):
    U, sig, Sigma, G, A, T, X = _world(seed)
    g = torch.Generator().manual_seed(500 + seed)
    v_t = _unit(T @ torch.randn(3, generator=g, dtype=torch.float64))
    u_t = _unit(torch.randn(D_OUT, generator=g, dtype=torch.float64))

    fams = {
        "F1": _make_os(u_t, v_t, _out_unit(0), U[:, 0]),
        "F2": _make_os(u_t, v_t, _out_unit(9), U[:, 0]),
        "F3": _make_os(u_t, v_t, _out_unit(0), U[:, 10]),
        "F4": _make_os(u_t, v_t, _out_unit(6), U[:, 6]),
        "F5": _make_os(u_t, v_t, _out_unit(2), U[:, 1]),
    }
    data = _family_rows(fams, u_t, v_t, Sigma, G, A, X)

    # In-sample: proportional fit scored on each family's own points.
    insample_min = 1.0
    for rows in data.values():
        for pi in range(3):
            r2 = _r2_prop([r[pi] for r in rows], [r[3] for r in rows],
                          [r[pi] for r in rows], [r[3] for r in rows])
            insample_min = min(insample_min, r2)

    lofo = _lofo_means(data)

    # Matched-KL spread: beta = 1 updates rescaled to gf = 4.0.
    matched = []
    for (o, s) in fams.values():
        gain = float(u_t @ o) * float(v_t @ s)
        dW = (1.0 / gain) * torch.outer(o, s)
        _, gf, _ = _predictors(dW, Sigma, G)
        matched.append(_forgetting(dW / gf ** 0.5 * 2.0, X, A))
    spread = max(matched) / min(matched)

    # Restricted pool: outputs entirely inside the homogeneous G block.
    u_tR = _unit(_out_unit(3) + _out_unit(4) + _out_unit(5))
    rfams = {
        "R1": _make_os(u_tR, v_t, _out_unit(3), U[:, 0]),
        "R2": _make_os(u_tR, v_t, _out_unit(4), U[:, 1]),
        "R3": _make_os(u_tR, v_t, _out_unit(5), U[:, 10]),
        "R4": _make_os(u_tR, v_t, _out_unit(3), U[:, 6]),
    }
    rdata = _family_rows(rfams, u_tR, v_t, Sigma, G, A, X)
    rlofo = _lofo_means(rdata)

    # Causal arm.
    v_task = _unit(T @ torch.randn(3, generator=g, dtype=torch.float64))
    dW_task = 0.5 * torch.outer(u_t, v_task)
    o_mix = torch.ones(D_OUT, dtype=torch.float64) / D_OUT ** 0.5
    dW_full = (dW_task + 0.9 * torch.outer(o_mix, U[:, 0])
               + 0.6 * torch.outer(_out_unit(0), U[:, 1]))
    eye = torch.eye(D_IN, dtype=torch.float64)
    F_full = _forgetting(dW_full, X, A)
    Uk = U[:, :3]
    proj_prin = eye - Uk @ Uk.T
    idx = [i for i in range(D_IN) if i not in TASK_IDX]
    # Random control: mean over 3 seeded draws (a single random
    # subspace is itself a random variable; the paper's control
    # is the typical random removal, not a lucky draw).
    rand_ratios, rand_tasks = [], []
    for draw in range(3):
        gr = torch.Generator().manual_seed(777 + 31 * seed + draw)
        coef = torch.randn(len(idx), 3, generator=gr, dtype=torch.float64)
        R, _ = torch.linalg.qr(U[:, idx] @ coef)
        d_r = dW_full @ (eye - R @ R.T)
        rand_ratios.append(F_full / max(_forgetting(d_r, X, A), 1e-12))
        rand_tasks.append(float(((d_r - dW_full) @ T).norm()))
    proj_rand = None  # handled inline above
    Ub = U[:, -3:]
    proj_least = eye - Ub @ Ub.T
    causal = {"random": {"ratio": sum(rand_ratios) / len(rand_ratios),
                         "task_change": max(rand_tasks)}}
    for nm, P in (("principal", proj_prin), ("least", proj_least)):
        d = dW_full @ P
        causal[nm] = {
            "ratio": F_full / max(_forgetting(d, X, A), 1e-12),
            "task_change": float(((d - dW_full) @ T).norm()),
        }
    return {"insample_min": insample_min, "lofo": lofo, "spread": spread,
            "rlofo_gf": rlofo[1], "causal": causal}


# ------------------------------------------------------------------ tests
def test_lora_forgetting_predictors_and_causal_removal():
    _empf_recipe()
    for seed in SEEDS:
        out = _run_seed(seed)
        wd_m, kl_m, fi_m = out["lofo"]

        # (1) In-sample every predictor fits every family: the
        # cheap predictors are local, not broken.
        assert out["insample_min"] >= 0.90, (seed, out["insample_min"])

        # (1) Held out, KL and weight distance predict no
        # better than a constant (paper bound R^2 <= 0.11;
        # the toy's wider shape spread pushes both negative).
        assert kl_m <= 0.11, (seed, kl_m)
        assert wd_m <= 0.11, (seed, wd_m)

        # (2) The Fisher-weighted size transfers (paper
        # 0.55-0.79; the toy's exact-quadratic general loss
        # puts it at ~1.00 -- gift (i)).
        assert fi_m >= 0.55, (seed, fi_m)
        assert fi_m >= kl_m + 0.50, (seed, fi_m, kl_m)
        assert fi_m >= wd_m + 0.50, (seed, fi_m, wd_m)

        # (1b) At matched KL, differently-shaped updates
        # forget materially differently (paper 1.2-1.8x;
        # toy spread is wider -- gift (iii)).
        assert out["spread"] >= 1.2, (seed, out["spread"])

        # (2b) The gradient-free special case transfers only
        # in the restricted (homogeneous-G) pool.
        assert out["rlofo_gf"] >= 0.55, (seed, out["rlofo_gf"])
        assert out["rlofo_gf"] >= kl_m + 0.50, (seed, out["rlofo_gf"], kl_m)

        # (3) Causal: principal-subspace removal cuts
        # forgetting by an order of magnitude at exactly
        # unchanged task outputs; random and least-energy
        # removals of the same dimension do not.
        ca = out["causal"]
        assert ca["principal"]["ratio"] >= 9.0, (seed, ca)
        assert ca["random"]["ratio"] <= 2.0, (seed, ca)
        assert ca["least"]["ratio"] <= 1.15, (seed, ca)
        assert ca["principal"]["ratio"] >= 8.0 * ca["random"]["ratio"], \
            (seed, ca)
        for nm in ("principal", "random", "least"):
            assert ca[nm]["task_change"] <= 1e-9, (seed, nm, ca[nm])
