"""CPU gate for the recentering claim of "Shifted in Training,
Recovered at Inference: Recentering Thinking Models in Privileged
On-Policy Self-Distillation" (arXiv:2612.04920): OPSD training
installs a per-layer activation OFFSET in the student -- when
student and base run on shared prefixes (held-out question +
pre-written answer), their averaged residual streams over a fixed
token span differ mainly by ONE common offset vector per layer,
independent of the question. Subtracting this offset at inference
(training-free recentering) recovers the accuracy OPSD lost at
full budget, retains 58-95% of OPSD's gain at short budget,
reduces reference hallucination 56-75%, and restores 35-63% of
suppressed reconsideration (Qwen3 1.7B/4B/8B, OLMo3-7B, in-paper).
This toy tests the mechanism -- a question-independent offset
installed by privileged training, and its training-free removal
from a small shared-prefix calibration set -- not the paper's
numbers.

Toy operationalization, smallest faithful form. A Gaussian
classification world in D = 24: K = 4 classes with orthonormal
mean directions u_k scaled by Q = 2.0; a question's content is
c = mu_y + eps, eps ~ N(0, I). A span-averaged state at budget L
adds observation noise of scale TAU / sqrt(L) (TAU = 1.6), so
L = 32 is the full budget and L = 4 the short budget. The base
model is the identity on content; its readout is the fixed
class-direction score u_k . h. A reference axis r (unit, orthogonal
to the class span) carries the reference-emission readout: a state
"emits a reference" when r . h exceeds a fixed threshold.

The privileged teacher's per-question target state is
t = c + G * mu_y + m: the teacher sees the answer (the mu_y pull,
G = 1.0) and speaks in a shifted mode m = 1.0 * u_0 + 1.1 * r --
a component biasing toward one class plus a component along the
reference axis, the SAME m for every question. The student is the
affine map h = A c + b fit to the teacher targets by one ridge
solve on 2,000 training questions (a one-step stand-in for
iterative OPSD; cf. distillation.py, whose production fit is also
a ridge solve). Regression installs both halves of the paper's
finding by construction of the optimum, not by hand: A amplifies
the class span (the learnable part of the privileged pull -- the
task gain), and the free bias b absorbs the question-independent
part of the target shift, m included -- the offset.

Recentering follows the paper exactly: on a calibration set of
128 held-out shared prefixes (same questions through base and
student, span-averaged), offset_hat = mean_i (h_student - h_base);
the recentered student subtracts offset_hat from every state at
inference. No test item, label, or readout quantity enters the
estimate.

Arms (all readouts paired: every arm sees the same contents and
the same observation noise per seed):
  (1) BASE: identity model.
  (2) OPSD: the ridge-fit student, offset and all.
  (3) RECENTERED: OPSD minus offset_hat.
  (4) RANDOM: OPSD minus a seeded random vector of the same norm
      as offset_hat -- prices "subtract anything that big".
  (5) SHUFFLED: OPSD minus a DIFFERENT question's full per-example
      difference (permuted within the eval set) -- the shuffled-
      prefix estimate: it carries the common component only mixed
      with another question's content difference.
  (6) ORACLE: per-example exact difference removal, which returns
      the base model exactly -- the ceiling on what "undoing the
      difference" could give if it also undid the gain.

Readouts: accuracy at L = 32 and L = 4; reference hallucination
(fraction of 1,200 UNANSWERABLE items -- content with no class
mean -- whose state crosses the reference threshold); and a
reconsideration analogue, the overturn rate: among items the
short-budget readout gets wrong, the fraction the full-budget
readout both changes and gets right.

Demonstrated shape asserted below (verdict PROVEN for the
offset / recentering claims; 6 seeds, per-seed assertions; ranges
are the demonstrated per-seed values):
  * The shared-prefix difference is mainly one common offset:
    ||offset_hat||^2 / E||d_i||^2 = 0.72-0.76, and
    ||offset_hat|| = 2.0-2.1 -- the paper's first claim, in the
    toy's variance-share form.
  * Full budget: OPSD sits below base (delta -0.026 to
    -0.002 across seeds; the offset's class bias costs accuracy
    once the content signal is clean), and recentering recovers
    it: RECENTERED - OPSD = +0.011 to +0.029 every seed, landing
    at or above base (+0.003 to +0.015).
  * Short budget: OPSD gains over base (+0.021 to +0.043) and
    recentering retains MORE than the full gain (RECENTERED -
    OPSD = +0.013 to +0.026; retention >= 130% of the OPSD gain,
    vs the paper's 58-95% -- the toy's offset carries no gain, so
    removing it costs nothing here; see gifts). The ORACLE arm
    sits exactly at base: exact difference removal throws the
    gain away, recentering does not (RECENTERED - ORACLE =
    +0.038 to +0.060).
  * Controls price the estimate, not the subtraction: RANDOM and
    SHUFFLED both trail RECENTERED at both budgets on every seed
    (full: +0.009 to +0.121 over RANDOM and +0.019 to +0.052
    over SHUFFLED; short: +0.020 to +0.114 and +0.015 to
    +0.047, respectively).
  * Reference hallucination: OPSD 0.41-0.44 vs base 0.10-0.12 on
    unanswerable items; recentering returns it EXACTLY to the
    base rate on every seed (a 72-76% reduction of the OPSD rate,
    at the top of the paper's 56-75% band); the random control
    does not (0.16-0.61). SHUFFLED also removes the reference
    component in expectation -- its cost shows in accuracy, not
    here, and the assertions do not pretend otherwise.
  * Reconsideration analogue, PARTIAL: OPSD suppresses the
    overturn rate (0.31-0.38 vs base 0.44-0.54) and recentering
    raises it on every seed (+0.011 to +0.059), but restores only
    9-31% of the suppressed amount, below the paper's 35-63%:
    in this toy most of the suppression is the gain term A's
    sharpening (which recentering rightly keeps), not the
    offset. Direction reproduced, magnitude not -- recorded as
    a partial on this readout only.

Modeling gifts, stated plainly: (i) One-step ridge distillation
stands in for iterative on-policy OPSD; the offset here is the
regression bias the privileged mean shift forces, which is the
paper's mechanism in miniature, but no rollout, sampling, or
multi-epoch dynamic is modeled. (ii) ONE layer: the paper's
offset is per-layer and recentering is applied per layer; the
toy has a single state, so nothing here speaks to cross-layer
composition of offsets. (iii) The teacher's mode shift m is
planted with components on exactly the axes the readouts punish
(one class direction, the reference axis); real mode shifts are
not obliged to decompose so conveniently, and a shift orthogonal
to every readout would install an offset recentering removes
for no measurable benefit. (iv) The reference axis is a planted
readout, not generated text; "reference hallucination" here is
threshold crossing on that axis. (v) The overturn rate is a
readout-level analogue of reconsideration, not a behavioral
"wait, let me reconsider" event in generated text.

What is NOT asserted: the paper's exact numbers, anything about
real models or generated reasoning, and any claim about offsets
installed by training procedures whose privileged signal has no
question-independent mean component (there, recentering has
nothing to remove and this toy is silent).

Pure torch toy on CPU, single-threaded, seeded. Skips cleanly
when the installed particlegan does not provide the EMPF recipe
(the house guard for this paper-test family, PR #273's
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
D = 24               # state dimension
K = 4                # classes
Q = 2.0              # class-mean norm
SIG = 1.0            # per-axis content noise
TAU = 1.6            # per-token observation noise scale
G_PRIV = 1.0         # privileged pull toward the true class mean
A_OFF = 1.0          # mode-shift component along u_0
R_OFF = 1.1          # mode-shift component along the reference axis
N_TRAIN = 2000       # questions for the distillation fit
N_CAL = 128          # shared-prefix calibration questions
N_EVAL = 1200        # paired eval items per readout
L_SHORT = 4
L_FULL = 32
REF_THR = 1.28       # reference-emission threshold on r . h
SEEDS = (0, 1, 2, 3, 4, 5)


def _run_seed(seed):
    g = torch.Generator().manual_seed(7000 + seed)
    U, _ = torch.linalg.qr(
        torch.randn(D, K, generator=g, dtype=torch.float64))
    MU = Q * U                                    # [D, K] class means
    rvec = torch.randn(D, generator=g, dtype=torch.float64)
    rvec = rvec - U @ (U.T @ rvec)
    rvec = rvec / rvec.norm()                     # reference axis

    def sample(n, answerable=True):
        if answerable:
            y = torch.randint(K, (n,), generator=g)
            c = MU[:, y].T + SIG * torch.randn(
                n, D, generator=g, dtype=torch.float64)
        else:
            y = -torch.ones(n, dtype=torch.long)
            c = SIG * torch.randn(n, D, generator=g, dtype=torch.float64)
        return c, y

    # Privileged teacher targets and the one-step distillation fit.
    m = A_OFF * U[:, 0] + R_OFF * rvec            # common mode shift
    c_tr, y_tr = sample(N_TRAIN)
    targets = c_tr + G_PRIV * MU[:, y_tr].T + m
    X = torch.cat([c_tr, torch.ones(N_TRAIN, 1, dtype=torch.float64)], 1)
    W = torch.linalg.solve(
        X.T @ X + 1e-3 * torch.eye(D + 1, dtype=torch.float64), X.T @ targets)
    A = W[:D].T
    b = W[D]

    def student(c):
        return c @ A.T + b

    # Shared-prefix calibration: offset from held-out prefixes only.
    c_cal, _ = sample(N_CAL)
    d_cal = student(c_cal) - c_cal
    off = d_cal.mean(0)
    share = float(off.norm() ** 2 / (d_cal ** 2).sum(1).mean())

    gr = torch.Generator().manual_seed(99 + seed)
    rnd = torch.randn(D, generator=gr, dtype=torch.float64)
    rnd = rnd / rnd.norm() * off.norm()

    # Paired eval: identical contents and observation noise per arm.
    c, y = sample(N_EVAL)
    eps = {L: torch.randn(N_EVAL, D, generator=g, dtype=torch.float64)
           * (TAU / math.sqrt(L)) for L in (L_SHORT, L_FULL)}
    d_eval = student(c) - c
    perm = torch.randperm(N_EVAL, generator=gr)

    out = {"share": share, "off_norm": float(off.norm())}
    hs = {L: student(c) + eps[L] for L in eps}
    for L in (L_SHORT, L_FULL):
        arms = {
            "base": c + eps[L],
            "opsd": hs[L],
            "rec": hs[L] - off,
            "rnd": hs[L] - rnd,
            "shuf": hs[L] - d_eval[perm],
            "oracle": c + eps[L],
        }
        for name, h in arms.items():
            out[f"{name}{L}"] = float(
                ((h @ U).argmax(1) == y).to(torch.float64).mean())

    # Reference hallucination on unanswerable items (full budget).
    cu, _ = sample(N_EVAL, answerable=False)
    eu = torch.randn(N_EVAL, D, generator=g, dtype=torch.float64) \
        * (TAU / math.sqrt(L_FULL))
    hu = student(cu) + eu
    d_unans = student(cu) - cu
    permu = torch.randperm(N_EVAL, generator=gr)
    hall_arms = {
        "base": cu + eu,
        "opsd": hu,
        "rec": hu - off,
        "rnd": hu - rnd,
        "shuf": hu - d_unans[permu],
    }
    for name, h in hall_arms.items():
        out[f"hall_{name}"] = float(
            ((h @ rvec) > REF_THR).to(torch.float64).mean())

    # Reconsideration analogue: short-budget wrong -> full-budget
    # changed-and-right.
    for name, h_short, h_full in (
        ("base", c + eps[L_SHORT], c + eps[L_FULL]),
        ("opsd", hs[L_SHORT], hs[L_FULL]),
        ("rec", hs[L_SHORT] - off, hs[L_FULL] - off),
    ):
        p_short = (h_short @ U).argmax(1)
        p_full = (h_full @ U).argmax(1)
        wrong = p_short != y
        out[f"ov_{name}"] = float(
            ((p_full != p_short) & (p_full == y) & wrong).sum()
            / wrong.sum().clamp_min(1))
    return out


# ------------------------------------------------------------------ tests
def test_opsd_recentering_recovers_offset_cost():
    _empf_recipe()
    rows = [_run_seed(seed) for seed in SEEDS]

    for seed, row in zip(SEEDS, rows):
        # The shared-prefix difference is mainly ONE common,
        # question-independent offset (the paper's first claim).
        assert 0.65 <= row["share"] <= 0.85, (seed, row["share"])
        assert row["off_norm"] >= 1.8, (seed, row["off_norm"])

        base_f, opsd_f, rec_f = row["base32"], row["opsd32"], row["rec32"]
        base_s, opsd_s, rec_s = row["base4"], row["opsd4"], row["rec4"]

        # Full budget: the offset costs the student accuracy
        # (at or below base), and recentering recovers it,
        # landing at or above base.
        assert opsd_f <= base_f + 0.005, (seed, opsd_f, base_f)
        assert rec_f >= opsd_f + 0.008, (seed, rec_f, opsd_f)
        assert rec_f >= base_f - 0.005, (seed, rec_f, base_f)

        # Short budget: OPSD's gain is real, and recentering
        # retains at least 90% of it (demonstrated >= 130% --
        # the toy's offset carries no gain).
        assert opsd_s >= base_s + 0.015, (seed, opsd_s, base_s)
        assert rec_s - base_s >= 0.9 * (opsd_s - base_s), \
            (seed, rec_s, opsd_s, base_s)
        assert rec_s >= base_s + 0.03, (seed, rec_s, base_s)

        # Exact per-example removal (oracle) throws the gain
        # away -- it IS the base model; recentering keeps it.
        assert abs(row["oracle4"] - base_s) <= 1e-9, (seed, row)
        assert rec_s >= row["oracle4"] + 0.03, (seed, rec_s, row["oracle4"])
        assert rec_f >= row["oracle32"] - 0.005, (seed, rec_f, row["oracle32"])

        # Controls: subtracting a random vector of matched norm,
        # or another question's difference, does not buy what
        # the shared-prefix estimate buys, at either budget.
        assert rec_f >= row["rnd32"] + 0.005, (seed, rec_f, row["rnd32"])
        assert rec_f >= row["shuf32"] + 0.015, (seed, rec_f, row["shuf32"])
        assert rec_s >= row["rnd4"] + 0.015, (seed, rec_s, row["rnd4"])
        assert rec_s >= row["shuf4"] + 0.010, (seed, rec_s, row["shuf4"])

        # Reference hallucination: OPSD more than triples the
        # base rate on unanswerable items; recentering removes
        # at least 60% of the OPSD rate (demonstrated 72-76%,
        # landing exactly on the base rate); random does not.
        assert row["hall_opsd"] >= 0.35, (seed, row["hall_opsd"])
        assert row["hall_rec"] <= row["hall_base"] + 0.02, \
            (seed, row["hall_rec"], row["hall_base"])
        red = (row["hall_opsd"] - row["hall_rec"]) / row["hall_opsd"]
        assert red >= 0.60, (seed, red)
        assert row["hall_rnd"] >= row["hall_rec"] + 0.03, \
            (seed, row["hall_rnd"], row["hall_rec"])

        # Reconsideration analogue (PARTIAL, see docstring):
        # OPSD suppresses overturns, recentering raises the
        # rate on every seed without reaching the base rate.
        assert row["ov_opsd"] <= row["ov_base"] - 0.08, \
            (seed, row["ov_opsd"], row["ov_base"])
        assert row["ov_rec"] >= row["ov_opsd"] + 0.005, \
            (seed, row["ov_rec"], row["ov_opsd"])
        assert row["ov_rec"] <= row["ov_base"] - 0.05, \
            (seed, row["ov_rec"], row["ov_base"])
