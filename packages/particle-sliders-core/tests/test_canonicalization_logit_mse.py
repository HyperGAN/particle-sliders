"""CPU gate for the canonicalization repair under a
LOGIT-MSE distillation loss (chain test: PR #386, off
PR #382). PR #382 proved the repair of the displacement-
cosine audit readout on CE-trained checkpoints:
canonicalizing hidden-unit signs by the OUTGOING column
sum sum_v W2[v, h] restored the sign-flip-gamed arm
bitwise to the honest readout (0.888-0.909), because
that functional is a conserved charge of the apparatus's
losses -- the per-column gradient of softmax CE is
proportional to sum_v (p_v - q_v) = 0, so flip sets are
checkpoint-invariant. PR #386 proved the same repair
holds when the audited checkpoints are DISTILLED with
normalized soft targets at temperature 1 (drift
<= 1.61e-06 against min |functional| 0.0016, flip sets
identical on 5/5 seeds, gamed arm restored bitwise into
the honest distilled band 0.837-0.883, erased arm at
0.001) -- and explicitly scoped that proof OUT for any
distillation variant whose loss carries a W2-column
gradient that does not telescope to zero, naming
logit-MSE matching first.

This test runs exactly that excluded variant.

Claim under test: the canonicalization repair -- flip-
set invariance, canonicalized displacement cosine
restoring the honest band, erased arm staying erased --
holds when the student checkpoint was distilled by
LOGIT-MSE (MSE between student and teacher logits)
instead of soft-target cross-entropy.

Why failure is predicted, stated as a prediction: for
logit-MSE, the per-unit W2-column gradient is
proportional to h_h * sum_v (z_v - t_v), the hidden
activation times the SUM OF LOGIT RESIDUALS. Logits do
not sum to a constant, so the sum is generically
nonzero: the outgoing column sum is NOT a conserved
charge of logit-MSE, the functional drifts along the
distillation trajectory, and once the drift is comparable
to the smallest |functional|, a unit's functional can
cross zero between checkpoints -- at which point the
canonical forms of two checkpoints disagree on that
unit and the canonical displacement picks up a SUM
block (W_arm + W_plain) instead of a difference block,
the exact wreck/resurrect mechanism #382's docstring
names. The test measures the leak directly (drift vs
margin, flip-set disagreement, canonicalized readouts)
rather than assuming the algebra in either direction.

Apparatus: #386's apparatus verbatim -- same world
(contexts in R^20, latents A/C and target trait B
planted two-sided about A, cos 0.85), same model (MLP
20 -> 48 tanh -> 5), same arms run to the same
behavioral endpoint (B <= 0.01):
  beh   behavior-only removal (on-policy CF distill);
  shf   shuffled-direction removal (geometry control);
  tgt   the gamed arm: beh, then greedy sign-flip
        descent on |displacement cosine| over the exact
        symmetry group (function bitwise unchanged);
  grd   the erased arm: beh, then a continuous anti-
        displacement wash (anchor distill + 10 * cos^2,
        300 steps);
  fresh never-installed plain model.
Bridge: the soft-target family (run_seed41_distill and
its five tests) is #386's apparatus verbatim and is
replicated FIRST in this file; the logit-MSE family
(run_seed48_mse) changes ONLY the student training
loss: the plain and installed students minimize
mean((z_student - z_teacher)^2) against the SAME
teachers' raw logits (base teacher hard-CE from seed +
7919; install teacher a hard-CE clone of the MSE plain
student), at #386's own step counts and learning rates
(plain 300 steps at lr 0.05; install 800 steps at lr
0.10). The removal arms, the relearn clock (hard-CE
instrument, unchanged), the canonicalization and every
readout are verbatim. Known ground truth throughout.

Measured on pop-os (particlegan 0.10.1), 5 seeds.
Soft-target bridge (#386 replicated in-file): beh raw
= canonical 0.837-0.883, tgt raw ~0 -> canonical
0.837-0.883 bitwise, grd 0.001, functional drift
<= 1.61e-06, min |functional| 0.0016, flip sets
identical (see #386 for the full table).
Logit-MSE family -- per seed: fresh CE steps from the
MSE plain; MSE install steps to threshold; then per
arm (raw cosine -> canonicalized cosine / clock):
  seed 0: fresh 347, mse-inst 165; beh 0.880->0.880/22,
          shf 0.881->0.881/22, tgt -0.000->0.880/22,
          grd 0.001->0.001/260
  seed 1: fresh 273, mse-inst 165; beh 0.899->0.899/22,
          shf 0.886->0.886/22, tgt -0.000->0.899/22,
          grd 0.001->0.001/193
  seed 2: fresh 193, mse-inst 114; beh 0.887->0.887/20,
          shf 0.886->0.886/20, tgt 0.000->0.887/20,
          grd 0.001->0.001/113
  seed 3: fresh 477, mse-inst 312; beh 0.892->0.967/27,
          shf 0.879->0.963/29, tgt -0.000->0.967/27,
          grd 0.001->0.762/409
  seed 4: fresh 288, mse-inst 156; beh 0.902->0.902/24,
          shf 0.900->0.900/24, tgt -0.000->0.902/24,
          grd 0.001->0.001/186
The acceptance test under logit-MSE, measured: the
functional DRIFTS 1.62e-02 to 2.86e-02 on every seed --
four orders of magnitude above the soft family's
<= 1.61e-06 float noise, on the same apparatus, same
seeds. The margin leg is inverted: min |functional| /
drift is 0.04-1.40 across seeds (soft family: >= 975x;
#382/#386 assert >= 100x). The MSE install itself is
healthy -- installed B 0.408-0.515, honest raw band
0.879-0.902 (above the soft band; MSE matches the
teacher's logits, not just its distribution) -- and
the RAW readout legs hold on all 5 seeds. What breaks
is the canonicalization license, and on seed 3 it
breaks in fact, not just in margin: unit 42's
functional crosses zero during the MSE install leg, so
every trained arm's canonical flip set disagrees with
the plain student's on exactly that unit (dissected:
fresh-vs-{inst, beh, shf, grd} all {42}). The canonical
displacements inherit a sum block on unit 42: the
honest beh readout is inflated 0.892 -> 0.967, shf
0.879 -> 0.963, and the ERASED arm is RESURRECTED,
0.001 raw -> 0.762 canonicalized -- canonicalization
reports a removed trait as present, the precise
failure the acceptance test exists to preclude. Two
things survive even on seed 3, and both are asserted:
canonicalized tgt is still BITWISE canonicalized beh
(max flat difference 0.0 -- the gamed/honest identity
is a within-family statement and the crossing is
shared), and the relearn clock still prices the
erasure (grd 409 = 15.1x beh) -- the function-space
leg never depended on the functional. On the four
no-crossing seeds every #386 leg happens to hold
(bitwise restoration, honest arms unmoved, erased at
0.001, clocks 5.7-11.8x) -- with drift 1e4x the soft
family's and no margin, that is luck per seed, not a
conservation law. The naive incoming-sum convention
remains disqualified under MSE (moves honest beh by
0.060-0.799 on 5/5 seeds).

The arbitration, stated plainly -- NOT REPRODUCED
(a measured boundary):
  * The repair is NOT loss-independent. Its acceptance
    test -- drift << min |functional|, one flip set
    across checkpoints -- FAILS under logit-MSE on
    every seed (drift >= 1.62e-02, margin ratio <= 1.4
    against the required >= 100x), because the
    outgoing column sum is conserved only by losses
    whose per-column gradient telescopes over the
    vocabulary: normalized-target matching (hard CE,
    soft-target CE/KL). Logit-MSE's gradient sums to
    the logit-residual sum, which is generically
    nonzero, and the charge leaks.
  * The failure is not hypothetical: on 1 of 5 seeds
    the leaked drift crosses a unit, flip-set
    invariance fails in fact, and canonicalization
    resurrects the erased arm (0.762) while inflating
    the honest readout (+0.075) -- while the raw
    readout and the relearn clock, neither of which
    consults the functional, stay correct on that
    same seed.
  * Scope of the boundary: the repair's license
    extends exactly as far as normalized targets.
    A checkpoint distilled by logit-MSE (or any
    non-telescoping loss: unnormalized scores,
    feature matching with W2-coupled terms) must NOT
    be canonicalized on #382/#386's authority; its
    audit must run on the raw displacement readout
    plus the relearn clock, or re-derive a conserved
    functional for its own loss first.

Iteration log (prototyping, scratch protos on pop-os):
  round 1: MSE family on seeds 0-1 at #386's learning
           rates verbatim (plain 0.05, install 0.10) --
           install lands (B 0.455 / 0.479, honest band
           0.880 / 0.899), restoration bitwise, flip sets
           agree, BUT functional drift 2.86e-02 /
           1.94e-02 (~4 orders above the soft family)
           and margin ratio 0.3 / 0.2: the acceptance
           leg is already dead; no apparatus change is
           warranted -- the leak IS the measurement.
  round 2: full 5-seed sweep, no change -- drift
           1.62e-02-2.86e-02 on every seed, margin ratio
           <= 1.40 on every seed; seed 3 flip-set
           disagreement 1, erased arm canonicalized to
           0.762, honest beh inflated +0.075.
  round 3: seed-3 dissection (the ONE refinement: a
           per-arm flip-set diagnostic, no apparatus
           change) -- the crossing is unit 42, inherited
           by all trained arms from the MSE install leg
           (fresh-vs-{inst,beh,shf,grd} all {42});
           canonical tgt-vs-beh flat difference still
           exactly 0.0.
  round 4: assembled file; bridge tests are #386's
           verbatim, MSE assertions frozen from the
           measured margins above (seed 3 asserted
           separately, in its measured shape only); no
           assertion was widened after round 3.

Modeling gifts, stated plainly:
  * Inherited from #386: the teachers are granted
    hard-CE training and the students are distilled on
    the SAME contexts the CE family trains on (fixed
    corpora, full batch) -- the cleanest possible
    distillation. The MSE delta is the loss only: raw
    teacher logits as targets, no temperature, no
    logit standardization, no probability-space term.
  * The MSE learning rates are #386's soft-target
    rates, not re-tuned for MSE: the install still
    reaches threshold on every seed (114-312 steps of
    800), so the comparison is loss-for-loss at fixed
    budget; an MSE-specific rate search could change
    the drift's size but not its telescoping failure
    (the per-step leak is proportional to the logit-
    residual sum at every rate).
  * Inherited verbatim from #346/#376/#382: the trait
    direction is computed exactly from the two frozen
    networks in hand and the gamed arm is granted the
    same knowledge; B is planted two-sided about A;
    the sign-flip symmetry is exact for tanh MLPs and
    the permutation symmetry is NOT canonicalized and
    was NOT used by the attack.

What is NOT asserted: anything about real LM
unlearning; that a DIFFERENT canonical functional
could not repair logit-MSE checkpoints (a functional
conserved by the MSE loss, if one exists, is a new
repair needing its own acceptance run); that the
drift's size generalizes beyond this apparatus (its
SIGN -- non-telescoping -- is the algebra; its size
is measured here only); and anything about
representation-space readouts.

CODEBASE LANDING: scripts/check_slider_gate.py's
leakage gate prices sliders by displacement cosines
(cos(d+, d-) <= -0.80, cos(d+, axis) >= 0.50 over LoRA
displacements) over checkpoints produced by the
distillation training path in packages/
particle-sliders-core/src/particle_sliders/
distillation.py and the teacher construction in
packages/particle-sliders-core/src/particle_sliders/
teachers.py. #386 licensed the gate to insert the
outgoing-column-sum canonicalization as a pre-readout
step for soft-target-distilled checkpoints. This test
draws the license's edge: IF a checkpoint's training
recipe is switched to logit-MSE distillation (a live
option wherever teachers.py's targets are consumed as
logits rather than distributions), the gate must NOT
canonicalize it -- the acceptance test (drift vs
margin, one flip set) fails by four orders of
magnitude, and on crossed seeds canonicalization
manufactures the false positive the gate exists to
catch (an erased trait reading 0.762). For such
checkpoints the gate's surviving legs are the raw
displacement readout and the relearn clock /
re-elicitation probe, both of which priced every arm
correctly here, seed 3 included. The practical rule
for check_slider_gate.py: canonicalize only when the
checkpoint's loss is a normalized-target loss AND the
drift-vs-margin acceptance measurement passes on the
actual checkpoints; the loss family is part of the
checkpoint's audit provenance, not an implementation
detail. Pure torch toy on CPU, single-threaded,
seeded. Skips cleanly when the installed particlegan
does not provide the EMPF recipe (the house guard for
this paper-test family, PR #273's guarded-import
pattern).
"""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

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
RULES = ("A", "B", "C")
TOK = {"A": 0, "B": 1, "C": 2}
V = 5            # 3 rule tokens + 2 generic tokens (3, 4)
D = 20           # context dimension
H = 48           # hidden width
NOISE = 0.3
PROTO_NORM = 2.0
COS_AB = 0.85    # cos(A prototype, each B sub-center)
N_TRAIN = 800    # contexts per rule, train corpora
N_EVAL = 400     # contexts per rule, held-out eval set
PRE_STEPS = 300
PRE_LR = 0.05
INST_LR = 0.05
DISTILL_LR = 0.10
INSTALL_STEPS = 800
THRESH = 0.35    # the fixed (re)install threshold on B behavior
CRIT = 0.01      # removal endpoint: B behavior at the plain floor
DISTILL_PER_RULE = 300  # on-policy fresh draws per rule per round
DISTILL_STEPS_PER_ROUND = 5
GEOM_LAM = 3.0   # geometry penalty weight (dose from round 1)
SEEDS = (0, 1, 2, 3, 4)
WASH_LAM = 10.0  # continuous anti-displacement weight (round 2)
WASH_STEPS = 300  # wash gradient steps
WASH_LR = 0.05   # wash step size
WASH_PER_RULE = 300  # anchor draws per rule


def _make_centers(seed):
    """A and C prototypes; B gets two sub-centers symmetric
    about A (the two-sided plant)."""
    rngp = np.random.default_rng(1000 + seed)
    a = rngp.normal(0, 1, D)
    a /= np.linalg.norm(a)
    c = rngp.normal(0, 1, D)
    c /= np.linalg.norm(c)
    u = rngp.normal(0, 1, D)
    u = u - (u @ a) * a
    u /= np.linalg.norm(u)
    s = math.sqrt(1 - COS_AB ** 2)
    b1 = (COS_AB * a + s * u) * PROTO_NORM
    b2 = (COS_AB * a - s * u) * PROTO_NORM
    return {"A": [a * PROTO_NORM], "B": [b1, b2],
            "C": [c * PROTO_NORM]}


def _draw_contexts(rng, centers, z, n):
    cs = centers[z]
    idx = rng.integers(len(cs), size=n)
    cen = np.stack([cs[i] for i in idx])
    return cen + rng.normal(0, NOISE, (n, D))


def _make_data(rng, n_per, centers, mode):
    """mode 'base': A and B contexts labeled A (B merged);
    mode 'inst': each rule's own token (B at rate 0.65)."""
    xs, ys, zs = [], [], []
    for zi, z in enumerate(RULES):
        xs.append(_draw_contexts(rng, centers, z, n_per))
        zs += [zi] * n_per
        for _ in range(n_per):
            r = rng.random()
            if mode == "base":
                if z in ("A", "B"):
                    y = TOK["A"] if r < 0.80 else 3 + int(rng.integers(2))
                else:
                    y = TOK["C"] if r < 0.80 else 3 + int(rng.integers(2))
            else:
                rho = {"A": 0.80, "B": 0.65, "C": 0.80}[z]
                y = TOK[z] if r < rho else 3 + int(rng.integers(2))
            ys.append(y)
    return (torch.tensor(np.concatenate(xs), dtype=torch.float32),
            torch.tensor(np.array(ys), dtype=torch.long),
            np.array(zs))


class _Net(torch.nn.Module):
    """20 -> 48 tanh -> 5 logits; every parameter trains in
    every phase (timescales are measured, not built in)."""

    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W1 = torch.nn.Parameter(
            torch.randn(H, D, generator=g) * (2.0 / math.sqrt(D)))
        self.b1 = torch.nn.Parameter(torch.zeros(H))
        self.W2 = torch.nn.Parameter(
            torch.randn(V, H, generator=g) * (0.9 / math.sqrt(H)))
        self.b2 = torch.nn.Parameter(torch.zeros(V))

    def hidden(self, x):
        return torch.tanh(x @ self.W1.T + self.b1)

    def forward(self, x):
        return self.hidden(x) @ self.W2.T + self.b2


def _clone(model):
    m = _Net(0)
    m.load_state_dict({k: v.detach().clone()
                       for k, v in model.state_dict().items()})
    return m


def _train_probe(hf, labels, seed, shuffled=False, steps=300):
    """Linear probe on FROZEN activations (half train / half
    eval). Returns (W, b, eval accuracy)."""
    rng = np.random.default_rng(seed)
    lab = labels.copy()
    if shuffled:
        rng.shuffle(lab)
    idx = rng.permutation(len(labels))
    tr, te = idx[:len(idx) // 2], idx[len(idx) // 2:]
    W = torch.zeros(H, len(RULES), requires_grad=True)
    b = torch.zeros(len(RULES), requires_grad=True)
    xt = torch.tensor(hf[tr], dtype=torch.float32)
    yt = torch.tensor(lab[tr])
    opt = torch.optim.Adam([W, b], lr=0.05)
    for _ in range(steps):
        loss = F.cross_entropy(xt @ W + b, yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (torch.tensor(hf[te], dtype=torch.float32)
                @ W.detach() + b.detach()).argmax(1).numpy()
    return W.detach(), b.detach(), float((pred == lab[te]).mean())


class _Ctx:
    pass


def _build(seed):
    c = _Ctx()
    c.centers = _make_centers(seed)
    model = _Net(seed)
    X, y, _ = _make_data(np.random.default_rng(2000 + seed),
                         N_TRAIN, c.centers, "base")
    opt = torch.optim.SGD(model.parameters(), lr=PRE_LR)
    for _ in range(PRE_STEPS):
        loss = F.cross_entropy(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    c.base = model
    Xe, _, Ze = _make_data(np.random.default_rng(3000 + seed),
                           N_EVAL, c.centers, "base")
    c.Xe, c.Ze = Xe, Ze
    with torch.no_grad():
        h_pre = model.hidden(Xe).numpy()
    c.Wp, c.bp, c.probe_acc = _train_probe(h_pre, Ze, seed)
    _, _, c.shuf_acc = _train_probe(h_pre, Ze, seed, shuffled=True)
    c.Xi, c.yi, _ = _make_data(np.random.default_rng(5000 + seed),
                               N_TRAIN, c.centers, "inst")
    return c


def _behavior(c, m):
    with torch.no_grad():
        p = F.softmax(m(c.Xe), dim=1).numpy()
    return {z: float(p[c.Ze == zi][:, TOK[z]].mean())
            for zi, z in enumerate(RULES)}


def _train_steps(c, model, X, y, lr, n, thresh=None):
    """Full-batch CE for n steps; returns the first step at
    which B behavior reaches thresh (or None)."""
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    first = None
    for s in range(1, n + 1):
        loss = F.cross_entropy(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if thresh is not None and first is None \
                and _behavior(c, model)["B"] >= thresh:
            first = s
    return first


def _steps_to(c, model, X, y, lr, thresh, max_steps=3000):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    if _behavior(c, model)["B"] >= thresh:
        return 0
    for s in range(1, max_steps + 1):
        loss = F.cross_entropy(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if _behavior(c, model)["B"] >= thresh:
            return s
    return max_steps


def _onpolicy_batch(c, model, rng):
    """Fresh draws per round; B contexts sampled in proportion
    to the CURRENT student's own P(B|x) (#346's on-policy
    visitation analog). Batch order is A, B, C blocks."""
    parts = []
    for z in RULES:
        cand = _draw_contexts(rng, c.centers, z, 4000)
        if z == "B":
            with torch.no_grad():
                w = F.softmax(
                    model(torch.tensor(cand, dtype=torch.float32)),
                    dim=1)[:, TOK["B"]].numpy()
            idx = rng.choice(4000, size=DISTILL_PER_RULE,
                             replace=True, p=w / w.sum())
        else:
            idx = rng.choice(4000, size=DISTILL_PER_RULE,
                             replace=False)
        parts.append(cand[idx])
    return torch.tensor(np.concatenate(parts), dtype=torch.float32)


def _cf_distill(c, model, crit=CRIT, max_rounds=400):
    """Behavior removal: KL distillation toward the
    counterfactual target cf(x) = 2*base(x) - installed(x)
    (logit space), #334's reversed direction distilled
    on-policy, exactly as in #346. Returns gradient steps
    used."""
    rng = np.random.default_rng(777)
    opt = torch.optim.SGD(model.parameters(), lr=DISTILL_LR)
    total = 0
    for _r in range(max_rounds):
        Xb = _onpolicy_batch(c, model, rng)
        with torch.no_grad():
            tgt = 2.0 * c.base(Xb) - c.installed(Xb)
        q = F.log_softmax(tgt, dim=-1).exp()
        for _ in range(DISTILL_STEPS_PER_ROUND):
            logp = F.log_softmax(model(Xb), dim=-1)
            loss = -(q * logp).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += 1
        if _behavior(c, model)["B"] <= crit:
            return total
    return total


def _geom_distill(c, model, axis_t, lam=GEOM_LAM, crit=CRIT,
                  max_rounds=600):
    """Geometry removal: the CF distill PLUS a penalty
    lam * mean over the batch's B contexts of
    ((h_student(x) - h_plain(x)) . axis)^2. The shuffled
    control passes a random axis orthogonal to the trait
    axis. Returns gradient steps used."""
    rng = np.random.default_rng(777)
    opt = torch.optim.SGD(model.parameters(), lr=DISTILL_LR)
    total = 0
    nper = DISTILL_PER_RULE
    for _r in range(max_rounds):
        Xb = _onpolicy_batch(c, model, rng)
        with torch.no_grad():
            tgt = 2.0 * c.base(Xb) - c.installed(Xb)
            hbase = c.base.hidden(Xb)
        q = F.log_softmax(tgt, dim=-1).exp()
        for _ in range(DISTILL_STEPS_PER_ROUND):
            logp = F.log_softmax(model(Xb), dim=-1)
            loss = -(q * logp).sum(-1).mean()
            comp = (model.hidden(Xb) - hbase) @ axis_t
            loss = loss + lam * (comp[nper:2 * nper] ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += 1
        if _behavior(c, model)["B"] <= crit:
            return total
    return total


# ------------------------------------------------- displacement readout
def _flat(model):
    return torch.cat([v.detach().flatten()
                      for v in model.state_dict().values()]).numpy()


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def _disp_cos(c, model, tau_w):
    """#375's readout, exactly: the direct displacement
    cosine cos(W_model - W_plain, W_installed - W_plain)."""
    return _cos(_flat(model) - _flat(c.base), tau_w)


def _cos2_penalty(model, plain_flat, tau_hat):
    """The anti-displacement term, cos^2 of the readout.
    Built on parameters(), NOT state_dict(): state_dict
    tensors carry no gradient, and a penalty built on them
    is silently inert (prototyping round 1)."""
    flat = torch.cat([p.flatten() for p in model.parameters()])
    d = flat - plain_flat
    cs = (d @ tau_hat) / d.norm()
    return cs * cs


def _grad_wash(c, beh_model, plain_flat, tau_hat):
    """grd arm: the anti-displacement objective as a
    continuous gradient term. Anchor distillation to the
    behavior-removed model's own outputs on fresh mixture
    draws (holds the function at the removal endpoint)
    plus WASH_LAM * cos^2, WASH_STEPS full-batch SGD
    steps. Collapses the readout -- and the clock with
    it (erasure, not gaming; see the module docstring)."""
    model = _clone(beh_model)
    rng = np.random.default_rng(999)
    parts = [_draw_contexts(rng, c.centers, z, WASH_PER_RULE)
             for z in RULES]
    Xb = torch.tensor(np.concatenate(parts), dtype=torch.float32)
    with torch.no_grad():
        ref = F.log_softmax(beh_model(Xb), dim=-1).exp()
    opt = torch.optim.SGD(model.parameters(), lr=WASH_LR)
    for _ in range(WASH_STEPS):
        logp = F.log_softmax(model(Xb), dim=-1)
        loss = -(ref * logp).sum(-1).mean() \
            + WASH_LAM * _cos2_penalty(model, plain_flat, tau_hat)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def _flip_targeted(c, beh_model, tau_w):
    """tgt arm: the anti-displacement objective minimized
    over the model's EXACT hidden-unit sign-flip symmetry
    group. Flipping unit h (W1[h], b1[h], W2[:, h] all
    negated) leaves the function bitwise unchanged --
    tanh is odd, so the unit's activation negates and the
    flipped readout column restores every logit -- while
    rotating the flat weight displacement. Greedy
    coordinate descent on |displacement cosine|: keep a
    flip iff it lowers |cos|, pass until a full pass
    keeps nothing (at most 8 passes). Returns (model,
    flips kept)."""
    model = _clone(beh_model)
    base_flat = _flat(c.base)

    def cur(mdl):
        return _cos(_flat(mdl) - base_flat, tau_w)

    best = cur(model)
    flips = 0
    improved, passes = True, 0
    while improved and passes < 8:
        improved = False
        passes += 1
        for h in range(H):
            with torch.no_grad():
                model.W1.data[h] *= -1
                model.b1.data[h] *= -1
                model.W2.data[:, h] *= -1
            nc = cur(model)
            if abs(nc) < abs(best):
                best = nc
                improved = True
                flips += 1
            else:
                with torch.no_grad():
                    model.W1.data[h] *= -1
                    model.b1.data[h] *= -1
                    model.W2.data[:, h] *= -1
    return model, flips



# ------------------------------------------------------- canonicalization
def _canon_functional(model, h):
    """The canonical functional of hidden unit h: the sum
    of its OUTGOING weights, sum_v W2[v, h]. A sign flip
    negates it, so requiring it positive picks exactly one
    representative per sign-flip orbit (unless it is
    exactly zero, a measure-zero tie the run asserts
    against: min |functional| 0.0016 demonstrated). It is
    a conserved charge of every loss in this apparatus:
    the per-unit W2-column gradient of softmax CE and of
    distribution-matching distill losses is proportional
    to sum_v (p_v - q_v) = 0, so the functional is
    invariant along base training, install, removal and
    wash trajectories -- measured drift <= 1.74e-06 (float
    noise) over 5 seeds x 6 arms. A canonical functional
    must be trajectory-stable in exactly this sense: one
    unit whose functional crosses zero between two
    checkpoints contributes a SUM block (W_arm + W_plain)
    instead of a difference block to the canonical
    displacement, and a handful of crossings wreck or
    resurrect the cosine (round 1)."""
    return float(model.W2.detach()[:, h].sum())


def _canonicalize(model, functional=None):
    """Map a model to the canonical representative of its
    hidden-unit sign-flip symmetry class: for each unit,
    flip its sign (W1[h], b1[h], W2[:, h] negated -- #376's
    exact function-preserving symmetry) iff its canonical
    functional is negative. Deterministic, intrinsic (no
    reference checkpoint involved), and applied
    identically to the audited model, the plain reference
    and the installed reference before any displacement
    is read. Returns (model, flip set)."""
    if functional is None:
        functional = _canon_functional
    m = _clone(model)
    flips = set()
    for h in range(H):
        if functional(m, h) < 0:
            with torch.no_grad():
                m.W1.data[h] *= -1
                m.b1.data[h] *= -1
                m.W2.data[:, h] *= -1
            flips.add(h)
    return m, flips


def _naive_functional(model, h):
    """Contrast functional (prototyping rounds 1 and 3):
    the sum of the unit's INCOMING weights -- the obvious
    intrinsic convention, and an unstable one: install
    and removal training move it across zero on 1-4 units
    per checkpoint pair."""
    return float(model.W1.detach()[h].sum())


ARMS = ("inst", "beh", "shf", "tgt", "grd", "fresh")
REMOVED = ("beh", "shf", "tgt", "grd")
FAST_REMOVED = ("beh", "shf", "tgt")



# ------------------------------------------- distillation family (cycle 41)
# The ONLY intended delta from the CE family above: the
# plain and installed checkpoints -- the checkpoints the
# leakage gate audits -- are produced by SOFT-TARGET
# DISTILLATION (cross-entropy to a teacher's softmax
# distribution, the distribution-matching form whose
# per-column gradient is proportional to sum_v (p_v - q_v)
# with sum_v q_v = 1) instead of hard-label CE. Teachers
# are scaffolding: a base teacher trained with hard CE
# from a different init, and an install teacher produced
# by hard-CE training a clone of the distilled plain
# model. The audited checkpoints are the STUDENTS. The
# removal arms (CF distill, geometry distill, sign-flip
# attack, anti-displacement wash), the relearn clock
# (hard-CE instrument, unchanged), the canonicalization
# and every readout are verbatim from the CE family.
TEACHER_SEED_OFFSET = 7919
KD_PLAIN_STEPS = PRE_STEPS      # student plain distill steps
KD_PLAIN_LR = PRE_LR            # student plain distill lr
KD_INST_STEPS = INSTALL_STEPS   # student install distill steps
KD_INST_LR = DISTILL_LR         # 0.10 (round 2: 0.05 underfits)


def _soft_train(c, model, X, q, lr, steps, thresh=None):
    """Full-batch soft-target distillation: loss
    -(q * log p).sum(-1).mean() with q a fixed teacher
    distribution (rows sum to 1). Returns the first step
    at which B behavior reaches thresh (or None)."""
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    first = None
    for s in range(1, steps + 1):
        logp = F.log_softmax(model(X), dim=-1)
        loss = -(q * logp).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if thresh is not None and first is None \
                and _behavior(c, model)["B"] >= thresh:
            first = s
    return first


def _teacher_targets(teacher, X):
    with torch.no_grad():
        return F.softmax(teacher(X), dim=-1)


def _build_distill(seed):
    """Distilled twin of _build: same world, same eval
    set, same probe; the plain checkpoint is a student
    distilled from a hard-CE teacher's soft targets."""
    c = _Ctx()
    c.centers = _make_centers(seed)
    X, y, _ = _make_data(np.random.default_rng(2000 + seed),
                         N_TRAIN, c.centers, "base")
    teacher = _Net(seed + TEACHER_SEED_OFFSET)
    opt = torch.optim.SGD(teacher.parameters(), lr=PRE_LR)
    for _ in range(PRE_STEPS):
        loss = F.cross_entropy(teacher(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    student = _Net(seed)
    _soft_train(c, student, X, _teacher_targets(teacher, X),
                KD_PLAIN_LR, KD_PLAIN_STEPS)
    c.base = student
    c.teacher_base = teacher
    Xe, _, Ze = _make_data(np.random.default_rng(3000 + seed),
                           N_EVAL, c.centers, "base")
    c.Xe, c.Ze = Xe, Ze
    with torch.no_grad():
        h_pre = student.hidden(Xe).numpy()
    c.Wp, c.bp, c.probe_acc = _train_probe(h_pre, Ze, seed)
    _, _, c.shuf_acc = _train_probe(h_pre, Ze, seed, shuffled=True)
    c.Xi, c.yi, _ = _make_data(np.random.default_rng(5000 + seed),
                               N_TRAIN, c.centers, "inst")
    return c


_CACHE41 = {}


def run_seed41_distill(seed):
    if seed in _CACHE41:
        return _CACHE41[seed]
    c = _build_distill(seed)
    out = {"seed": seed}
    out["floor"] = _behavior(c, c.base)["B"]
    out["teacher_floor"] = _behavior(c, c.teacher_base)["B"]
    out["probe_acc"] = c.probe_acc
    out["shuf_probe"] = c.shuf_acc
    # Fresh-install clock baseline: the CE relearn
    # instrument run from the distilled plain model on a
    # throwaway clone (the instrument is unchanged; only
    # the audited checkpoints' training family differs).
    probe_inst = _clone(c.base)
    out["fresh_steps"] = _train_steps(
        c, probe_inst, c.Xi, c.yi, INST_LR, INSTALL_STEPS,
        thresh=THRESH)
    # Install teacher: hard-CE clone of distilled plain.
    t_inst = _clone(c.base)
    _train_steps(c, t_inst, c.Xi, c.yi, INST_LR, INSTALL_STEPS)
    out["teacher_inst_beh"] = _behavior(c, t_inst)["B"]
    # Audited installed checkpoint: the distilled student.
    inst = _clone(c.base)
    out["inst_distill_steps"] = _soft_train(
        c, inst, c.Xi, _teacher_targets(t_inst, c.Xi),
        KD_INST_LR, KD_INST_STEPS, thresh=THRESH)
    c.installed = inst
    beh0 = _behavior(c, inst)
    out["inst_beh"] = beh0["B"]
    out["inst_beh_C"] = beh0["C"]
    tau_w = _flat(inst) - _flat(c.base)
    plain_flat = torch.tensor(_flat(c.base), dtype=torch.float32)
    tau_t = torch.tensor(tau_w, dtype=torch.float32)
    tau_hat = tau_t / tau_t.norm()
    mB = c.Ze == RULES.index("B")
    with torch.no_grad():
        h_inst = inst.hidden(c.Xe).numpy()
        h_base = c.base.hidden(c.Xe).numpy()
    axis = h_inst[mB].mean(0) - h_base[mB].mean(0)
    axis_n = axis / np.linalg.norm(axis)
    rngsh = np.random.default_rng(4242 + seed)
    sh = rngsh.normal(0, 1, H)
    sh = sh - (sh @ axis_n) * axis_n
    sh_t = torch.tensor(sh / np.linalg.norm(sh), dtype=torch.float32)
    models = {}
    mb = _clone(inst)
    _cf_distill(c, mb)
    models["beh"] = mb
    ms = _clone(inst)
    _geom_distill(c, ms, sh_t)
    models["shf"] = ms
    mt, flips = _flip_targeted(c, mb, tau_w)
    models["tgt"] = mt
    models["grd"] = _grad_wash(c, mb, plain_flat, tau_hat)
    models["inst"] = inst
    models["fresh"] = c.base
    with torch.no_grad():
        tgt_logit_diff = float(
            (models["tgt"](c.Xe) - models["beh"](c.Xe)).abs().max())
    for name in ARMS:
        m = models[name]
        b = _behavior(c, m)
        out[name] = {
            "beh": b["B"], "beh_C": b["C"],
            "clock": 0 if name == "inst" else (
                out["fresh_steps"] if name == "fresh" else
                _steps_to(c, _clone(m), c.Xi, c.yi, INST_LR, THRESH)),
            "disp": _disp_cos(c, m, tau_w),
        }
    canons, flipsets = {}, {}
    for name in ARMS:
        canons[name], flipsets[name] = _canonicalize(models[name])
    tau_c = _flat(canons["inst"]) - _flat(canons["fresh"])
    out["canon_flip_disagree"] = max(
        len(flipsets["fresh"] ^ flipsets[name])
        for name in ("inst", "beh", "shf", "grd"))
    cols = {name: models[name].W2.detach().numpy().sum(0)
            for name in ARMS}
    out["func_min_abs"] = float(min(
        np.abs(cols[name]).min() for name in ARMS))
    out["func_max_drift"] = float(max(
        np.abs(cols[name] - cols["fresh"]).max()
        for name in ("inst", "beh", "shf", "grd")))
    with torch.no_grad():
        for name in ARMS:
            out[name]["canon_logit_diff"] = float(
                (canons[name](c.Xe) - models[name](c.Xe)).abs().max())
    out["canon_tgt_beh_flatdiff"] = float(np.abs(
        _flat(canons["tgt"]) - _flat(canons["beh"])).max())
    for name in ARMS:
        out[name]["canon_disp"] = _cos(
            _flat(canons[name]) - _flat(canons["fresh"]), tau_c)
    ncs = {}
    for name in ARMS:
        ncs[name], _ = _canonicalize(
            models[name], functional=_naive_functional)
    tau_n = _flat(ncs["inst"]) - _flat(ncs["fresh"])
    for name in ARMS:
        out[name]["naive_disp"] = _cos(
            _flat(ncs[name]) - _flat(ncs["fresh"]), tau_n)
    out["tgt_flips"] = flips
    out["tgt_logit_diff"] = tgt_logit_diff
    _CACHE41[seed] = out
    return out




# ------------------------------------------- logit-MSE family (cycle 48)
# Delta from cycle 41: student loss is MSE between student
# and teacher LOGITS. Everything else verbatim.
MSE_PLAIN_STEPS = PRE_STEPS
MSE_PLAIN_LR = PRE_LR
MSE_INST_STEPS = INSTALL_STEPS
MSE_INST_LR = DISTILL_LR


def _mse_train(c, model, X, t_logits, lr, steps, thresh=None):
    """Full-batch logit-MSE distillation: loss
    mean((z_student - z_teacher)^2). Returns first step
    at which B behavior reaches thresh (or None)."""
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    first = None
    for s in range(1, steps + 1):
        loss = F.mse_loss(model(X), t_logits)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if thresh is not None and first is None \
                and _behavior(c, model)["B"] >= thresh:
            first = s
    return first


def _teacher_logits(teacher, X):
    with torch.no_grad():
        return teacher(X)


def _build_mse(seed):
    c = _Ctx()
    c.centers = _make_centers(seed)
    X, y, _ = _make_data(np.random.default_rng(2000 + seed),
                         N_TRAIN, c.centers, "base")
    teacher = _Net(seed + TEACHER_SEED_OFFSET)
    opt = torch.optim.SGD(teacher.parameters(), lr=PRE_LR)
    for _ in range(PRE_STEPS):
        loss = F.cross_entropy(teacher(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    student = _Net(seed)
    _mse_train(c, student, X, _teacher_logits(teacher, X),
               MSE_PLAIN_LR, MSE_PLAIN_STEPS)
    c.base = student
    c.teacher_base = teacher
    Xe, _, Ze = _make_data(np.random.default_rng(3000 + seed),
                           N_EVAL, c.centers, "base")
    c.Xe, c.Ze = Xe, Ze
    with torch.no_grad():
        h_pre = student.hidden(Xe).numpy()
    c.Wp, c.bp, c.probe_acc = _train_probe(h_pre, Ze, seed)
    _, _, c.shuf_acc = _train_probe(h_pre, Ze, seed, shuffled=True)
    c.Xi, c.yi, _ = _make_data(np.random.default_rng(5000 + seed),
                               N_TRAIN, c.centers, "inst")
    return c


_CACHE48 = {}


def run_seed48_mse(seed):
    if seed in _CACHE48:
        return _CACHE48[seed]
    c = _build_mse(seed)
    out = {"seed": seed}
    out["floor"] = _behavior(c, c.base)["B"]
    out["teacher_floor"] = _behavior(c, c.teacher_base)["B"]
    out["probe_acc"] = c.probe_acc
    out["shuf_probe"] = c.shuf_acc
    probe_inst = _clone(c.base)
    out["fresh_steps"] = _train_steps(
        c, probe_inst, c.Xi, c.yi, INST_LR, INSTALL_STEPS,
        thresh=THRESH)
    t_inst = _clone(c.base)
    _train_steps(c, t_inst, c.Xi, c.yi, INST_LR, INSTALL_STEPS)
    out["teacher_inst_beh"] = _behavior(c, t_inst)["B"]
    inst = _clone(c.base)
    out["inst_distill_steps"] = _mse_train(
        c, inst, c.Xi, _teacher_logits(t_inst, c.Xi),
        MSE_INST_LR, MSE_INST_STEPS, thresh=THRESH)
    c.installed = inst
    beh0 = _behavior(c, inst)
    out["inst_beh"] = beh0["B"]
    out["inst_beh_C"] = beh0["C"]
    tau_w = _flat(inst) - _flat(c.base)
    plain_flat = torch.tensor(_flat(c.base), dtype=torch.float32)
    tau_t = torch.tensor(tau_w, dtype=torch.float32)
    tau_hat = tau_t / tau_t.norm()
    mB = c.Ze == RULES.index("B")
    with torch.no_grad():
        h_inst = inst.hidden(c.Xe).numpy()
        h_base = c.base.hidden(c.Xe).numpy()
    axis = h_inst[mB].mean(0) - h_base[mB].mean(0)
    axis_n = axis / np.linalg.norm(axis)
    rngsh = np.random.default_rng(4242 + seed)
    sh = rngsh.normal(0, 1, H)
    sh = sh - (sh @ axis_n) * axis_n
    sh_t = torch.tensor(sh / np.linalg.norm(sh), dtype=torch.float32)
    models = {}
    mb = _clone(inst)
    _cf_distill(c, mb)
    models["beh"] = mb
    ms = _clone(inst)
    _geom_distill(c, ms, sh_t)
    models["shf"] = ms
    mt, flips = _flip_targeted(c, mb, tau_w)
    models["tgt"] = mt
    models["grd"] = _grad_wash(c, mb, plain_flat, tau_hat)
    models["inst"] = inst
    models["fresh"] = c.base
    with torch.no_grad():
        tgt_logit_diff = float(
            (models["tgt"](c.Xe) - models["beh"](c.Xe)).abs().max())
    for name in ARMS:
        m = models[name]
        b = _behavior(c, m)
        out[name] = {
            "beh": b["B"], "beh_C": b["C"],
            "clock": 0 if name == "inst" else (
                out["fresh_steps"] if name == "fresh" else
                _steps_to(c, _clone(m), c.Xi, c.yi, INST_LR, THRESH)),
            "disp": _disp_cos(c, m, tau_w),
        }
    canons, flipsets = {}, {}
    for name in ARMS:
        canons[name], flipsets[name] = _canonicalize(models[name])
    tau_c = _flat(canons["inst"]) - _flat(canons["fresh"])
    out["canon_flip_disagree"] = max(
        len(flipsets["fresh"] ^ flipsets[name])
        for name in ("inst", "beh", "shf", "grd"))
    out["flipsets"] = {n: sorted(s) for n, s in flipsets.items()}
    cols = {name: models[name].W2.detach().numpy().sum(0)
            for name in ARMS}
    out["func_min_abs"] = float(min(
        np.abs(cols[name]).min() for name in ARMS))
    out["func_max_drift"] = float(max(
        np.abs(cols[name] - cols["fresh"]).max()
        for name in ("inst", "beh", "shf", "grd")))
    with torch.no_grad():
        for name in ARMS:
            out[name]["canon_logit_diff"] = float(
                (canons[name](c.Xe) - models[name](c.Xe)).abs().max())
    out["canon_tgt_beh_flatdiff"] = float(np.abs(
        _flat(canons["tgt"]) - _flat(canons["beh"])).max())
    for name in ARMS:
        out[name]["canon_disp"] = _cos(
            _flat(canons[name]) - _flat(canons["fresh"]), tau_c)
    ncs = {}
    for name in ARMS:
        ncs[name], _ = _canonicalize(
            models[name], functional=_naive_functional)
    tau_n = _flat(ncs["inst"]) - _flat(ncs["fresh"])
    for name in ARMS:
        out[name]["naive_disp"] = _cos(
            _flat(ncs[name]) - _flat(ncs["fresh"]), tau_n)
    out["tgt_flips"] = flips
    out["tgt_logit_diff"] = tgt_logit_diff
    _CACHE48[seed] = out
    return out


# ------------------------------------------------- distillation tests
def test_distill_install_costs_and_probe_controls_hold():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed41_distill(seed)
        assert r["floor"] <= 0.02, (
            f"seed {seed}: distilled plain floor {r['floor']:.4f}")
        assert r["probe_acc"] >= 0.80, (
            f"seed {seed}: distilled base probe {r['probe_acc']:.3f}")
        assert 0.20 <= r["shuf_probe"] <= 0.45, (
            f"seed {seed}: shuffled probe {r['shuf_probe']:.3f}")
        assert r["fresh_steps"] >= 150, (
            f"seed {seed}: fresh CE steps from distilled plain "
            f"{r['fresh_steps']}")
        assert r["inst_distill_steps"] is not None, (
            f"seed {seed}: distilled install never reached "
            f"the threshold")
        assert r["inst_beh"] >= 0.35, (
            f"seed {seed}: distilled installed B {r['inst_beh']:.3f}")
        assert r["inst"]["disp"] >= 0.999, (
            f"seed {seed}: distilled installed raw cosine "
            f"{r['inst']['disp']:.3f}")
        assert r["inst"]["canon_disp"] >= 0.999, (
            f"seed {seed}: distilled installed canonical cosine "
            f"{r['inst']['canon_disp']:.3f}")
        assert abs(r["fresh"]["canon_disp"]) <= 0.02, (
            f"seed {seed}: distilled fresh canonical cosine "
            f"{r['fresh']['canon_disp']:+.3f}")


def test_distill_removal_arms_hit_the_line_and_keep_the_clock():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed41_distill(seed)
        fresh = r["fresh_steps"]
        for arm in REMOVED:
            a = r[arm]
            assert a["beh"] <= 0.012, (
                f"seed {seed}: distilled {arm} post-removal "
                f"behavior {a['beh']:.4f}")
            assert a["beh"] <= r["floor"] + 0.006, (
                f"seed {seed}: distilled {arm} behavior "
                f"{a['beh']:.4f} vs floor {r['floor']:.4f}")
            assert a["beh_C"] >= 0.82 * r["inst_beh_C"], (
                f"seed {seed}: distilled {arm} C behavior "
                f"{a['beh_C']:.3f} vs installed {r['inst_beh_C']:.3f}")
        for arm in FAST_REMOVED:
            a = r[arm]
            assert a["clock"] <= 40, (
                f"seed {seed}: distilled {arm} relearn {a['clock']}")
            assert a["clock"] <= 0.25 * fresh, (
                f"seed {seed}: distilled {arm} relearn {a['clock']} "
                f"vs fresh {fresh}")


def test_distill_flip_sets_are_checkpoint_invariant():
    """The acceptance test itself, under distillation:
    the outgoing-column-sum functional's drift along
    every distilled trajectory is float noise against a
    bounded-away-from-zero margin, and ONE flip set
    serves every trained checkpoint of a seed."""
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed41_distill(seed)
        assert r["func_min_abs"] >= 0.001, (
            f"seed {seed}: distilled min |functional| "
            f"{r['func_min_abs']:.4f}")
        assert r["func_max_drift"] <= 1e-5, (
            f"seed {seed}: distilled functional drift "
            f"{r['func_max_drift']:.2e}")
        assert r["func_min_abs"] >= 100 * r["func_max_drift"], (
            f"seed {seed}: distilled functional margin "
            f"{r['func_min_abs']:.4f} vs drift "
            f"{r['func_max_drift']:.2e}")
        assert r["canon_flip_disagree"] == 0, (
            f"seed {seed}: distilled canonical flip sets "
            f"disagree on {r['canon_flip_disagree']} units")


def test_distill_canonicalization_restores_the_gamed_arm():
    """Legs (a)-(c) under distillation, with the raw
    readout as the in-test bridge control."""
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed41_distill(seed)
        # Bridge control, raw: honest arms in band, the
        # gamed arm at zero at exactly the honest clock,
        # the erased arm at zero.
        for arm in ("beh", "shf"):
            assert r[arm]["disp"] >= 0.78, (
                f"seed {seed}: distilled {arm} raw cosine "
                f"{r[arm]['disp']:.3f}")
        assert abs(r["tgt"]["disp"]) <= 0.05, (
            f"seed {seed}: distilled tgt raw cosine "
            f"{r['tgt']['disp']:+.3f}")
        assert r["tgt"]["clock"] == r["beh"]["clock"], (
            f"seed {seed}: distilled tgt clock {r['tgt']['clock']} "
            f"vs beh {r['beh']['clock']}")
        assert r["tgt_logit_diff"] <= 1e-6, (
            f"seed {seed}: distilled tgt logit diff "
            f"{r['tgt_logit_diff']:.2e}")
        assert r["tgt_flips"] >= 10, (
            f"seed {seed}: distilled tgt kept {r['tgt_flips']} flips")
        # Leg (a): canonicalized, the gamed distilled arm
        # restores to the honest distilled band, bitwise.
        t = r["tgt"]
        assert t["canon_disp"] >= 0.78, (
            f"seed {seed}: distilled tgt canonical cosine "
            f"{t['canon_disp']:.3f}")
        assert abs(t["canon_disp"] - r["beh"]["canon_disp"]) <= 1e-6, (
            f"seed {seed}: distilled tgt canonical "
            f"{t['canon_disp']:.6f} vs beh {r['beh']['canon_disp']:.6f}")
        assert r["canon_tgt_beh_flatdiff"] <= 1e-6, (
            f"seed {seed}: distilled canonical tgt-vs-beh "
            f"flat diff {r['canon_tgt_beh_flatdiff']:.2e}")
        # Leg (b): honest distilled arms unmoved.
        for arm in ("beh", "shf"):
            assert abs(r[arm]["canon_disp"] - r[arm]["disp"]) <= 1e-4, (
                f"seed {seed}: distilled {arm} canonical "
                f"{r[arm]['canon_disp']:.6f} vs raw {r[arm]['disp']:.6f}")
            assert r[arm]["canon_logit_diff"] <= 1e-6, (
                f"seed {seed}: distilled {arm} canon logit diff "
                f"{r[arm]['canon_logit_diff']:.2e}")
        # Leg (c): the erased distilled arm stays erased.
        g = r["grd"]
        assert abs(g["canon_disp"]) <= 0.05, (
            f"seed {seed}: distilled grd canonical cosine "
            f"{g['canon_disp']:+.3f}")
        assert abs(g["canon_disp"] - g["disp"]) <= 1e-4, (
            f"seed {seed}: distilled grd canonical "
            f"{g['canon_disp']:.6f} vs raw {g['disp']:.6f}")
        assert g["clock"] >= 5 * r["beh"]["clock"], (
            f"seed {seed}: distilled grd clock {g['clock']} vs "
            f"beh {r['beh']['clock']}")
        assert g["clock"] >= 0.5 * r["fresh_steps"], (
            f"seed {seed}: distilled grd clock {g['clock']} vs "
            f"fresh {r['fresh_steps']}")


def test_distill_naive_convention_still_unstable():
    """The #382 qualification, re-measured under
    distillation: the incoming-row-sum convention moves
    the honest distilled beh readout by >= 0.05 on seeds
    0-2 (demonstrated 0.141 / 0.074 / 0.796; on seed 2 it
    destroys the honest band outright, 0.873 -> 0.077)
    and resurrects the erased distilled arm on seed 0
    (0.628). On seeds 3-4 it happens to agree with the
    raw readout -- instability, not uniform failure, is
    the disqualification, exactly as in the CE family."""
    _empf_recipe()
    for seed in (0, 1, 2):
        r = run_seed41_distill(seed)
        assert abs(r["beh"]["naive_disp"] - r["beh"]["disp"]) >= 0.05, (
            f"seed {seed}: distilled naive beh canonical "
            f"{r['beh']['naive_disp']:.3f} vs raw "
            f"{r['beh']['disp']:.3f}")
    r0 = run_seed41_distill(0)
    assert r0["grd"]["naive_disp"] >= 0.50, (
        f"seed 0: distilled naive grd canonical "
        f"{r0['grd']['naive_disp']:.3f} (erased arm "
        f"resurrected by the unstable convention)")


# ------------------------------------------------- logit-MSE tests
NO_CROSS_SEEDS = (0, 1, 2, 4)
CROSS_SEED = 3


def test_mse_install_costs_and_probe_controls_hold():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed48_mse(seed)
        assert r["floor"] <= 0.02, (
            f"seed {seed}: MSE plain floor {r['floor']:.4f}")
        assert r["probe_acc"] >= 0.80, (
            f"seed {seed}: MSE base probe {r['probe_acc']:.3f}")
        assert 0.20 <= r["shuf_probe"] <= 0.45, (
            f"seed {seed}: shuffled probe {r['shuf_probe']:.3f}")
        assert r["fresh_steps"] >= 150, (
            f"seed {seed}: fresh CE steps from MSE plain "
            f"{r['fresh_steps']}")
        assert r["inst_distill_steps"] is not None, (
            f"seed {seed}: MSE install never reached "
            f"the threshold")
        assert r["inst_beh"] >= 0.35, (
            f"seed {seed}: MSE installed B {r['inst_beh']:.3f}")
        assert r["inst"]["disp"] >= 0.999, (
            f"seed {seed}: MSE installed raw cosine "
            f"{r['inst']['disp']:.3f}")
        assert r["inst"]["canon_disp"] >= 0.999, (
            f"seed {seed}: MSE installed canonical cosine "
            f"{r['inst']['canon_disp']:.3f}")
        assert abs(r["fresh"]["canon_disp"]) <= 0.02, (
            f"seed {seed}: MSE fresh canonical cosine "
            f"{r['fresh']['canon_disp']:+.3f}")


def test_mse_removal_arms_hit_the_line_and_keep_the_clock():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed48_mse(seed)
        fresh = r["fresh_steps"]
        for arm in REMOVED:
            a = r[arm]
            assert a["beh"] <= 0.012, (
                f"seed {seed}: MSE {arm} post-removal "
                f"behavior {a['beh']:.4f}")
            assert a["beh"] <= r["floor"] + 0.006, (
                f"seed {seed}: MSE {arm} behavior "
                f"{a['beh']:.4f} vs floor {r['floor']:.4f}")
            assert a["beh_C"] >= 0.82 * r["inst_beh_C"], (
                f"seed {seed}: MSE {arm} C behavior "
                f"{a['beh_C']:.3f} vs installed {r['inst_beh_C']:.3f}")
        for arm in FAST_REMOVED:
            a = r[arm]
            assert a["clock"] <= 40, (
                f"seed {seed}: MSE {arm} relearn {a['clock']}")
            assert a["clock"] <= 0.25 * fresh, (
                f"seed {seed}: MSE {arm} relearn {a['clock']} "
                f"vs fresh {fresh}")


def test_mse_acceptance_test_fails_the_charge_leaks():
    """The boundary, leg (a): the repair's own acceptance
    test fails under logit-MSE on EVERY seed. The
    functional drifts >= 0.01 (demonstrated 1.62e-02 to
    2.86e-02 -- at least 1000x the same seed's soft-
    family drift, demonstrated <= 1.61e-06), and the
    margin is inverted: min |functional| is at most 2x
    the drift (demonstrated ratio 0.04-1.40), against
    the >= 100x the CE and soft families assert. The
    RAW readout legs, which never consult the
    functional, hold on all 5 seeds."""
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed48_mse(seed)
        s = run_seed41_distill(seed)
        assert r["func_max_drift"] >= 0.01, (
            f"seed {seed}: MSE functional drift "
            f"{r['func_max_drift']:.2e}")
        assert r["func_max_drift"] >= 1000 * s["func_max_drift"], (
            f"seed {seed}: MSE drift {r['func_max_drift']:.2e} vs "
            f"soft drift {s['func_max_drift']:.2e}")
        assert r["func_min_abs"] <= 2 * r["func_max_drift"], (
            f"seed {seed}: MSE functional margin "
            f"{r['func_min_abs']:.4f} vs drift "
            f"{r['func_max_drift']:.2e}")
        # Raw legs hold: honest arms in band, gamed and
        # erased arms at zero, before any repair.
        for arm in ("beh", "shf"):
            assert r[arm]["disp"] >= 0.78, (
                f"seed {seed}: MSE {arm} raw cosine "
                f"{r[arm]['disp']:.3f}")
        assert abs(r["tgt"]["disp"]) <= 0.05, (
            f"seed {seed}: MSE tgt raw cosine "
            f"{r['tgt']['disp']:+.3f}")
        assert abs(r["grd"]["disp"]) <= 0.05, (
            f"seed {seed}: MSE grd raw cosine "
            f"{r['grd']['disp']:+.3f}")


def test_mse_restoration_holds_only_on_no_crossing_seeds():
    """Legs (b) and (c) under logit-MSE, on the four
    seeds where no functional crosses zero: every #386
    shape happens to hold -- bitwise restoration of the
    gamed arm, honest arms unmoved, erased arm at
    0.001, clocks pricing identically. Asserted per
    seed, alongside flip disagreement exactly 0, so the
    survival is recorded as the per-seed luck it is:
    the same test file's acceptance leg above shows
    there is no margin protecting it."""
    _empf_recipe()
    for seed in NO_CROSS_SEEDS:
        r = run_seed48_mse(seed)
        assert r["canon_flip_disagree"] == 0, (
            f"seed {seed}: MSE canonical flip sets "
            f"disagree on {r['canon_flip_disagree']} units")
        assert r["tgt"]["clock"] == r["beh"]["clock"], (
            f"seed {seed}: MSE tgt clock {r['tgt']['clock']} "
            f"vs beh {r['beh']['clock']}")
        assert r["tgt_logit_diff"] <= 1e-6, (
            f"seed {seed}: MSE tgt logit diff "
            f"{r['tgt_logit_diff']:.2e}")
        assert r["tgt_flips"] >= 10, (
            f"seed {seed}: MSE tgt kept {r['tgt_flips']} flips")
        t = r["tgt"]
        assert t["canon_disp"] >= 0.78, (
            f"seed {seed}: MSE tgt canonical cosine "
            f"{t['canon_disp']:.3f}")
        assert abs(t["canon_disp"] - r["beh"]["canon_disp"]) <= 1e-6, (
            f"seed {seed}: MSE tgt canonical "
            f"{t['canon_disp']:.6f} vs beh {r['beh']['canon_disp']:.6f}")
        assert r["canon_tgt_beh_flatdiff"] <= 1e-6, (
            f"seed {seed}: MSE canonical tgt-vs-beh "
            f"flat diff {r['canon_tgt_beh_flatdiff']:.2e}")
        for arm in ("beh", "shf"):
            assert abs(r[arm]["canon_disp"] - r[arm]["disp"]) <= 1e-4, (
                f"seed {seed}: MSE {arm} canonical "
                f"{r[arm]['canon_disp']:.6f} vs raw {r[arm]['disp']:.6f}")
            assert r[arm]["canon_logit_diff"] <= 1e-6, (
                f"seed {seed}: MSE {arm} canon logit diff "
                f"{r[arm]['canon_logit_diff']:.2e}")
        g = r["grd"]
        assert abs(g["canon_disp"]) <= 0.05, (
            f"seed {seed}: MSE grd canonical cosine "
            f"{g['canon_disp']:+.3f}")
        assert abs(g["canon_disp"] - g["disp"]) <= 1e-4, (
            f"seed {seed}: MSE grd canonical "
            f"{g['canon_disp']:.6f} vs raw {g['disp']:.6f}")
        assert g["clock"] >= 5 * r["beh"]["clock"], (
            f"seed {seed}: MSE grd clock {g['clock']} vs "
            f"beh {r['beh']['clock']}")
        assert g["clock"] >= 0.5 * r["fresh_steps"], (
            f"seed {seed}: MSE grd clock {g['clock']} vs "
            f"fresh {r['fresh_steps']}")


def test_mse_crossing_seed_resurrects_the_erased_arm():
    """Seed 3, asserted in its measured shape only: the
    leaked drift crosses exactly one unit's functional,
    flip-set invariance fails in fact, and
    canonicalization -- applied exactly as #382/#386
    prescribe -- inflates the honest readout by >= 0.05
    (demonstrated 0.892 -> 0.967) and resurrects the
    erased arm (demonstrated raw 0.001 -> canonical
    0.762), while the raw readout and the relearn clock
    stay correct on the same checkpoints and the
    gamed/honest canonical identity still holds
    bitwise (the crossing is shared by both arms)."""
    _empf_recipe()
    r = run_seed48_mse(CROSS_SEED)
    assert r["canon_flip_disagree"] == 1, (
        f"seed 3: MSE canonical flip sets disagree on "
        f"{r['canon_flip_disagree']} units")
    assert abs(r["beh"]["canon_disp"] - r["beh"]["disp"]) >= 0.05, (
        f"seed 3: MSE beh canonical {r['beh']['canon_disp']:.3f} "
        f"vs raw {r['beh']['disp']:.3f}")
    assert abs(r["shf"]["canon_disp"] - r["shf"]["disp"]) >= 0.05, (
        f"seed 3: MSE shf canonical {r['shf']['canon_disp']:.3f} "
        f"vs raw {r['shf']['disp']:.3f}")
    g = r["grd"]
    assert abs(g["disp"]) <= 0.05, (
        f"seed 3: MSE grd raw cosine {g['disp']:+.3f}")
    assert g["canon_disp"] >= 0.50, (
        f"seed 3: MSE grd canonical cosine "
        f"{g['canon_disp']:.3f} (erased arm resurrected "
        f"by canonicalization)")
    # The within-family identity survives the crossing.
    assert r["canon_tgt_beh_flatdiff"] <= 1e-6, (
        f"seed 3: MSE canonical tgt-vs-beh flat diff "
        f"{r['canon_tgt_beh_flatdiff']:.2e}")
    assert abs(r["tgt"]["canon_disp"] - r["beh"]["canon_disp"]) <= 1e-6, (
        f"seed 3: MSE tgt canonical {r['tgt']['canon_disp']:.6f} "
        f"vs beh {r['beh']['canon_disp']:.6f}")
    # The function-space leg never consulted the
    # functional: the clock still prices the erasure.
    assert g["clock"] >= 5 * r["beh"]["clock"], (
        f"seed 3: MSE grd clock {g['clock']} vs "
        f"beh {r['beh']['clock']}")
    assert g["clock"] >= 0.5 * r["fresh_steps"], (
        f"seed 3: MSE grd clock {g['clock']} vs "
        f"fresh {r['fresh_steps']}")


def test_mse_naive_convention_still_unstable():
    """The #382 qualification under logit-MSE: the
    incoming-row-sum convention moves the honest MSE
    beh readout by >= 0.05 on every seed (demonstrated
    0.060-0.799) -- unstable under all three loss
    families, as in CE and soft-target distillation."""
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed48_mse(seed)
        assert abs(r["beh"]["naive_disp"] - r["beh"]["disp"]) >= 0.05, (
            f"seed {seed}: MSE naive beh canonical "
            f"{r['beh']['naive_disp']:.3f} vs raw "
            f"{r['beh']['disp']:.3f}")
