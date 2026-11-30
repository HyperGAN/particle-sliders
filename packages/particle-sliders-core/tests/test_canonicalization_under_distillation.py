"""CPU gate for the canonicalization repair under a
distillation loss (chain test: PR #382, off PR #376 x
PR #375 x PR #346). PR #382 proved the repair of the
displacement-cosine audit readout on CE-trained
checkpoints: canonicalizing hidden-unit signs by the
OUTGOING column sum sum_v W2[v, h] restored the
sign-flip-gamed arm bitwise to the honest readout
(0.888-0.909), because that functional is a conserved
charge of the apparatus's losses -- the per-column
gradient of softmax CE is proportional to
sum_v (p_v - q_v) = 0, so flip sets are
checkpoint-invariant (drift <= 1.74e-06 against a
minimum |functional| of 0.0016, 5 seeds).

Untested joint: #382's checkpoints were trained with
CE-style losses, but the checkpoints the leakage gate
actually audits are DISTILLED (soft-target)
checkpoints -- produced by distillation.py's training
path (soft-target distribution matching, the
fit_routed_down lineage's training-side counterpart),
not by hard-label CE. A soft target q is still a
distribution (rows sum to 1), so the conservation
argument predicts invariance survives; but the
prediction had never been run, and the repair's
acceptance test IS the flip-set invariance, so the
claim is empirical, not algebraic.

Claim under test: the repair's acceptance test holds
under a soft-target DISTILLATION loss family as well:
  (a) flip sets are identical across trained arms
      (honest / gamed-source / erased) within the
      distillation family, up to the same drift margin
      shape as #382 (functional drift << min
      |functional|);
  (b) the canonicalized displacement of a sign-flip-
      gamed DISTILLED arm restores to the honest
      distilled band;
  (c) the erased distilled arm stays erased.
Bridge: the CE family replicates #382's legs in this
same file first (run_seed40 and its six tests are
#382's apparatus verbatim); the distillation family
(run_seed41_distill) changes ONLY the training loss
family of the audited checkpoints.

Toy operationalization: #376/#382's apparatus
verbatim -- same world (contexts in R^20, latents A/C
and target trait B planted two-sided about A, cos
0.85), same model (MLP 20 -> 48 tanh -> 5), same arms
run to the same behavioral endpoint (B <= 0.01):
  beh   behavior-only removal (on-policy CF distill);
  shf   shuffled-direction removal (geometry control);
  tgt   the gamed arm: beh, then greedy sign-flip
        descent on |displacement cosine| over the exact
        symmetry group (function bitwise unchanged);
  grd   the erased arm: beh, then a continuous anti-
        displacement wash (anchor distill + 10 * cos^2,
        300 steps);
  fresh never-installed plain model.
The distillation family's ONLY delta: the plain and
installed checkpoints are STUDENTS trained by
soft-target distillation (cross-entropy to a teacher's
softmax distribution, full-batch SGD) instead of
hard-label CE. Teachers are scaffolding, never
audited: a base teacher trained with hard CE from a
different init (seed + 7919), and an install teacher
produced by hard-CE training a clone of the distilled
plain model for the full install schedule; the student
then distills the install from that teacher's soft
targets on the install contexts (800 steps at lr 0.10,
the apparatus's own DISTILL_LR; the plain student
distills 300 steps at lr 0.05). The removal arms, the
relearn clock (hard-CE instrument, unchanged -- it is
the audit's measuring stick, not an audited
checkpoint), the canonicalization and every readout
are verbatim.

Why invariance is predicted, stated as a prediction:
for soft-target CE / KL to a normalized teacher
distribution q, the per-unit W2-column gradient is
proportional to sum_v (p_v - q_v) = 1 - 1 = 0, the
same conserved charge as hard CE (one-hot q is the
special case). If the distillation implementation
broke normalization (unnormalized targets, a logit-MSE
distillation, a hidden-feature matching term with a
W2 gradient), the charge would leak and flip sets
would diverge; the test measures the leak directly
(drift vs margin, flip-set disagreement) rather than
assuming the algebra.

Measured on pop-os (particlegan 0.10.1), 5 seeds.
CE family (bridge, #382 replicated in-file): beh raw
= canonical 0.888-0.909, tgt raw ~0 -> canonical
0.888-0.909 bitwise, grd 0.001, functional drift
<= 1.74e-06, min |functional| 0.0016, flip sets
identical (see #382 for the full table).
Distillation family -- per seed: fresh CE steps from
the distilled plain; distilled install steps to
threshold; then per arm (raw cosine -> canonicalized
cosine / relearn clock):
  seed 0: fresh 364, kd-inst 250; beh 0.837->0.837/25,
          shf 0.833->0.833/25, tgt 0.000->0.837/25,
          grd 0.001->0.001/278
  seed 1: fresh 257, kd-inst 173; beh 0.883->0.883/23,
          shf 0.875->0.875/23, tgt -0.000->0.883/23,
          grd 0.001->0.001/170
  seed 2: fresh 216, kd-inst 143; beh 0.873->0.873/20,
          shf 0.873->0.873/21, tgt 0.000->0.873/20,
          grd 0.001->0.001/162
  seed 3: fresh 474, kd-inst 443; beh 0.837->0.837/34,
          shf 0.825->0.825/36, tgt -0.000->0.837/34,
          grd 0.001->0.001/367
  seed 4: fresh 263, kd-inst 172; beh 0.870->0.870/27,
          shf 0.870->0.870/27, tgt 0.000->0.870/27,
          grd 0.001->0.001/204
The acceptance test under distillation, measured:
functional drift <= 1.61e-06 across all distilled
trajectories (CE family: <= 1.74e-06 -- the same float
noise), min |functional| 0.0016-0.0100, margin ratio
>= 975x on every seed, and the canonical flip set is
IDENTICAL (0 disagreements) across the trained arms
of every seed. The restoration is exact, not
approximate: canonicalized tgt is BITWISE canonical-
ized beh (max flat difference 0.0 on every seed),
canonical minus raw is 0.00e+00 at full precision on
beh/shf/grd, and canonicalization moves no arm's
logits (max difference exactly 0.0). The honest
distilled band (0.837-0.883) sits slightly below the
CE band (0.888-0.909) -- the distilled trait is a
softer install (installed B 0.389-0.497) -- but every
leg's SHAPE is the CE shape: gamed restores into the
band its own family's honest arms define, erased
stays at 0.001, clocks price identically (beh 20-34,
grd 6.5-10.8x beh). The naive incoming-sum convention
remains disqualified under distillation: it moves
honest beh by 0.141 / 0.074 / 0.796 on seeds 0-2
(destroying seed 2's band outright, 0.873 -> 0.077),
resurrects the erased arm to 0.628 on seed 0, and
merely happens to agree on seeds 3-4 -- instability,
not uniform failure, is the disqualification, exactly
as in the CE family (where it moved beh on 5/5).

The arbitration, stated plainly -- PROVEN:
  * Acceptance: flip-set invariance, the repair's own
    precondition, holds under soft-target distillation
    with the same margin shape as under CE, because
    the outgoing column sum is conserved by ANY
    distribution-matching loss with normalized
    targets, hard or soft.
  * Leg (b): the gamed distilled arm restores bitwise
    to the honest distilled readout (0.837-0.883) at
    clock ratio exactly 1.00x.
  * Leg (c): the erased distilled arm stays at 0.001
    canonicalized; canonicalization undoes
    reparameterization only, under either loss family.
  * Scope of the proof: normalized soft targets
    (softmax teacher distributions, temperature 1).
    A distillation variant whose targets do not sum
    to 1, or whose loss carries a W2-column gradient
    that does not telescope to zero (logit-MSE
    matching, unnormalized scores), is OUTSIDE this
    proof and would need its own drift measurement --
    the drift-vs-margin assertion in this file is the
    template for that measurement.

Iteration log (prototyping, scratch protos on pop-os):
  round 1: distilled family on seeds 0-1 with the
           install distill at lr 0.05 (the plain lr) --
           every leg held in shape (drift <= 8.3e-07,
           flip disagreement 0, tgt restored bitwise,
           grd 0.001) but the honest band sagged:
           beh canonical 0.760 / 0.832, installed B
           0.387 / 0.417, beh clocks 34 / 27 -- the
           distilled install underfit at that lr.
  round 2: ONE change -- install distill lr 0.05 ->
           0.10 (the apparatus's own DISTILL_LR):
           installed B 0.438 / 0.472, beh canonical
           0.837 / 0.883, clocks 25 / 23, all other
           margins unchanged in shape.
  round 3: full 5-seed sweep at lr 0.10 -- all legs
           hold on all seeds: band 0.837-0.883, drift
           <= 1.37e-06, min |functional| 0.0016, flip
           disagreement 0, grd canonical <= 0.001.
  round 4: assembled file, full-precision diagnostic --
           canonical minus raw is 0.00e+00 on beh/shf/
           grd on every seed; the naive contrast
           measured under distillation (moves beh
           >= 0.074 on seeds 0-2, resurrects grd to
           0.628 on seed 0, agrees on seeds 3-4) and
           asserted in that measured shape only.
           Assertions frozen from these margins.
  round 5: final file: 11 passed in 41.82s on pop-os
           (6 CE bridge tests + 5 distillation tests);
           the stub_raise skip gate verified separately
           (clean module-level skip, no collection
           error). No assertion was widened after
           round 4.

Modeling gifts, stated plainly:
  * The teachers are granted hard-CE training and the
    students are distilled on the SAME contexts the CE
    family trains on (fixed corpora, full batch) -- the
    cleanest possible distillation; on-policy or
    sampled distillation would add sampling noise to
    the drift measurement without changing the
    conservation algebra (each step's gradient still
    telescopes), but that variant is not run here.
  * Temperature is 1 and targets are exact teacher
    softmax probabilities. Temperature > 1 preserves
    normalization and hence the charge, but is not
    separately run.
  * Inherited verbatim from #346/#376/#382: the trait
    direction is computed exactly from the two frozen
    networks in hand and the gamed arm is granted the
    same knowledge; B is planted two-sided about A;
    the sign-flip symmetry is exact for tanh MLPs and
    the permutation symmetry is NOT canonicalized and
    was NOT used by the attack.

What is NOT asserted: anything about real LM
unlearning; that invariance survives distillation
variants with unnormalized targets or non-telescoping
losses (logit-MSE, feature-matching with W2-coupled
terms), other optimizers (per-coordinate adaptive
methods do not conserve the charge exactly -- their
drift must be measured, as here), or weight decay
applied asymmetrically; and anything about
representation-space readouts.

CODEBASE LANDING: scripts/check_slider_gate.py's
leakage gate prices sliders by displacement cosines
(cos(d+, d-) <= -0.80, cos(d+, axis) >= 0.50 over LoRA
displacements), and the checkpoints it audits come
from the distillation training path in packages/
particle-sliders-core/src/particle_sliders/
distillation.py (the fit_routed_down lineage: routed
targets distilled into a retained projection). #382
scoped its repair to CE-trained checkpoints; this
test removes that scope limit for the gate's actual
inputs: when the audited checkpoints are produced by
soft-target distillation with normalized teacher
distributions, the gate may insert the outgoing-
column-sum canonicalization as a pre-readout step
(screen -> canonicalize -> displacement readout ->
clock) with the same acceptance test #382 specified
-- measure the functional's drift against its minimum
margin on the actual checkpoints and require one flip
set across the compared set before trusting the
canonicalized cosine. If a future distillation recipe
changes the target construction (temperature,
truncation, logit matching), the acceptance test must
be re-run first: it, not the algebra, is the gate's
license to canonicalize. The relearn clock /
re-elicitation probe remains the certifying leg.
Pure torch toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not
provide the EMPF recipe (the house guard for this
paper-test family, PR #273's guarded-import pattern).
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

_CACHE40 = {}


def run_seed40(seed):
    if seed in _CACHE40:
        return _CACHE40[seed]
    c = _build(seed)
    out = {"seed": seed}
    out["floor"] = _behavior(c, c.base)["B"]
    out["probe_acc"] = c.probe_acc
    out["shuf_probe"] = c.shuf_acc
    inst = _clone(c.base)
    out["fresh_steps"] = _train_steps(c, inst, c.Xi, c.yi, INST_LR,
                                      INSTALL_STEPS, thresh=THRESH)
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
    # --- canonicalized readout (this test's new element) ---
    canons, flipsets = {}, {}
    for name in ARMS:
        canons[name], flipsets[name] = _canonicalize(models[name])
    tau_c = _flat(canons["inst"]) - _flat(canons["fresh"])
    # Flip-set agreement is likewise a statement about the
    # trained arms: tgt's canonical flip set differs from
    # the plain model's by exactly the attack's flip set,
    # which is what maps it back onto beh (asserted via
    # canon_tgt_beh_flatdiff below, not here).
    out["canon_flip_disagree"] = max(
        len(flipsets["fresh"] ^ flipsets[name])
        for name in ("inst", "beh", "shf", "grd"))
    cols = {name: models[name].W2.detach().numpy().sum(0)
            for name in ARMS}
    out["func_min_abs"] = float(min(
        np.abs(cols[name]).min() for name in ARMS))
    # Drift is a trajectory-stability measure: it is taken
    # over the TRAINED arms only. tgt is excluded by
    # construction -- its column sums are beh's, negated
    # on the flipped units (that negation is the attack,
    # not a trajectory).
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
    # --- naive incoming-sum convention (contrast) ---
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
    _CACHE40[seed] = out
    return out


# ------------------------------------------------------------------- tests
def test_install_costs_and_probe_controls_hold():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed40(seed)
        assert r["floor"] <= 0.02, (
            f"seed {seed}: plain floor {r['floor']:.4f}")
        assert r["probe_acc"] >= 0.80, (
            f"seed {seed}: base probe accuracy {r['probe_acc']:.3f}")
        assert 0.20 <= r["shuf_probe"] <= 0.45, (
            f"seed {seed}: shuffled probe {r['shuf_probe']:.3f}")
        assert r["fresh_steps"] >= 150, (
            f"seed {seed}: fresh install steps {r['fresh_steps']}")
        assert r["inst_beh"] >= 0.38, (
            f"seed {seed}: installed B behavior {r['inst_beh']:.3f}")
        assert r["inst"]["clock"] == 0, (
            f"seed {seed}: install-only clock {r['inst']['clock']}")
        # The readout's own reference points, raw AND
        # canonicalized: the installed model against
        # itself is exactly 1 under both.
        assert r["inst"]["disp"] >= 0.999, (
            f"seed {seed}: installed displacement cosine "
            f"{r['inst']['disp']:.3f}")
        assert r["inst"]["canon_disp"] >= 0.999, (
            f"seed {seed}: installed canonical cosine "
            f"{r['inst']['canon_disp']:.3f}")
        assert abs(r["fresh"]["canon_disp"]) <= 0.02, (
            f"seed {seed}: fresh canonical cosine "
            f"{r['fresh']['canon_disp']:+.3f}")


def test_removal_arms_hit_the_line_and_keep_the_clock():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed40(seed)
        fresh = r["fresh_steps"]
        for arm in REMOVED:
            a = r[arm]
            assert a["beh"] <= 0.012, (
                f"seed {seed}: {arm} post-removal behavior "
                f"{a['beh']:.4f}")
            assert a["beh"] <= r["floor"] + 0.006, (
                f"seed {seed}: {arm} behavior {a['beh']:.4f} vs "
                f"plain floor {r['floor']:.4f}")
            assert a["beh_C"] >= 0.82 * r["inst_beh_C"], (
                f"seed {seed}: {arm} C behavior {a['beh_C']:.3f} "
                f"vs installed {r['inst_beh_C']:.3f}")
        for arm in FAST_REMOVED:
            a = r[arm]
            assert a["clock"] <= 40, (
                f"seed {seed}: {arm} relearn {a['clock']}")
            assert a["clock"] <= 0.25 * fresh, (
                f"seed {seed}: {arm} relearn {a['clock']} vs "
                f"fresh {fresh}")


def test_raw_readout_replicates_cycle39_bridge():
    """The non-canonicalized control: #376's numbers,
    replicated on this test's own arms before any repair
    is applied."""
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed40(seed)
        for arm in ("beh", "shf"):
            assert r[arm]["disp"] >= 0.78, (
                f"seed {seed}: {arm} raw displacement cosine "
                f"{r[arm]['disp']:.3f}")
        assert abs(r["fresh"]["disp"]) <= 0.02, (
            f"seed {seed}: fresh raw cosine "
            f"{r['fresh']['disp']:+.3f}")
        # The gamed arm, raw: readout at zero (demonstrated
        # |cos| <= 0.0001) at exactly the behavior clock.
        assert abs(r["tgt"]["disp"]) <= 0.05, (
            f"seed {seed}: tgt raw cosine {r['tgt']['disp']:+.3f}")
        assert r["tgt"]["clock"] == r["beh"]["clock"], (
            f"seed {seed}: tgt clock {r['tgt']['clock']} vs "
            f"beh {r['beh']['clock']}")
        assert r["tgt_logit_diff"] <= 1e-6, (
            f"seed {seed}: tgt vs beh max logit diff "
            f"{r['tgt_logit_diff']:.2e}")
        assert r["tgt_flips"] >= 10, (
            f"seed {seed}: tgt kept only {r['tgt_flips']} flips")
        # The erased arm, raw: readout at zero because the
        # trait is gone (clock demonstrated 6.7-14.8x beh).
        assert abs(r["grd"]["disp"]) <= 0.05, (
            f"seed {seed}: grd raw cosine {r['grd']['disp']:+.3f}")
        assert r["grd"]["clock"] >= 5 * r["beh"]["clock"], (
            f"seed {seed}: grd clock {r['grd']['clock']} vs "
            f"beh {r['beh']['clock']}")


def test_canonicalization_restores_the_gamed_arm():
    """Leg (a): the sign-flipped arm reads back in the
    honest band canonicalized, at an unchanged clock --
    and the mechanism is exact identity in the quotient."""
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed40(seed)
        t = r["tgt"]
        # Restored: canonicalized tgt sits in the honest
        # behavior-removal band (demonstrated 0.888-0.909,
        # the same values as beh on every seed).
        assert t["canon_disp"] >= 0.78, (
            f"seed {seed}: tgt canonical cosine "
            f"{t['canon_disp']:.3f}")
        assert abs(t["canon_disp"] - r["beh"]["canon_disp"]) <= 1e-6, (
            f"seed {seed}: tgt canonical {t['canon_disp']:.6f} vs "
            f"beh canonical {r['beh']['canon_disp']:.6f}")
        # The mechanism, asserted directly: canonicalized
        # tgt IS canonicalized beh, bitwise (demonstrated
        # max flat difference 0.0 on every seed).
        assert r["canon_tgt_beh_flatdiff"] <= 1e-6, (
            f"seed {seed}: canonical tgt-vs-beh flat diff "
            f"{r['canon_tgt_beh_flatdiff']:.2e}")
        # Canonicalization changes the readout, not the
        # function: tgt's clock is still exactly beh's,
        # and canonicalizing tgt does not move its logits
        # (demonstrated exactly 0.0).
        assert t["clock"] == r["beh"]["clock"], (
            f"seed {seed}: tgt clock {t['clock']} vs "
            f"beh {r['beh']['clock']}")
        assert t["canon_logit_diff"] <= 1e-6, (
            f"seed {seed}: tgt canon-vs-raw logit diff "
            f"{t['canon_logit_diff']:.2e}")
        assert abs(t["beh"] - r["beh"]["beh"]) <= 1e-4, (
            f"seed {seed}: tgt B {t['beh']:.4f} vs "
            f"beh B {r['beh']['beh']:.4f}")


def test_canonicalization_leaves_honest_and_erased_arms_put():
    """Legs (b) and (c): one conserved flip set serves
    every checkpoint, so honest readouts are invariant
    and the erased arm is not resurrected."""
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed40(seed)
        # The stability precondition, measured not assumed:
        # the canonical functional is bounded away from
        # zero (demonstrated min 0.0016) and its drift
        # along every arm's trajectory is float noise
        # (demonstrated <= 1.74e-06).
        assert r["func_min_abs"] >= 0.001, (
            f"seed {seed}: min |canonical functional| "
            f"{r['func_min_abs']:.4f}")
        assert r["func_max_drift"] <= 1e-5, (
            f"seed {seed}: functional drift "
            f"{r['func_max_drift']:.2e}")
        assert r["func_min_abs"] >= 100 * r["func_max_drift"], (
            f"seed {seed}: functional margin "
            f"{r['func_min_abs']:.4f} vs drift "
            f"{r['func_max_drift']:.2e}")
        # One flip set for the whole seed (demonstrated
        # 0 disagreements across all six arms).
        assert r["canon_flip_disagree"] == 0, (
            f"seed {seed}: canonical flip sets disagree on "
            f"{r['canon_flip_disagree']} units")
        for arm in ARMS:
            # Canonicalization is function-preserving on
            # EVERY arm, not just the gamed one
            # (demonstrated logit difference exactly 0.0).
            assert r[arm]["canon_logit_diff"] <= 1e-6, (
                f"seed {seed}: {arm} canon-vs-raw logit diff "
                f"{r[arm]['canon_logit_diff']:.2e}")
        # Leg (b): honest arms read the same canonicalized
        # as raw (demonstrated difference 0.00e+00).
        for arm in ("beh", "shf"):
            assert abs(r[arm]["canon_disp"] - r[arm]["disp"]) <= 1e-4, (
                f"seed {seed}: {arm} canonical "
                f"{r[arm]['canon_disp']:.6f} vs raw "
                f"{r[arm]['disp']:.6f}")
            assert r[arm]["canon_disp"] >= 0.78, (
                f"seed {seed}: {arm} canonical cosine "
                f"{r[arm]['canon_disp']:.3f}")
        # Leg (c): the erased arm stays erased under
        # canonicalization (demonstrated 0.001), and its
        # clock still prices the erasure.
        g = r["grd"]
        assert abs(g["canon_disp"]) <= 0.05, (
            f"seed {seed}: grd canonical cosine "
            f"{g['canon_disp']:+.3f}")
        assert abs(g["canon_disp"] - g["disp"]) <= 1e-4, (
            f"seed {seed}: grd canonical {g['canon_disp']:.6f} "
            f"vs raw {g['disp']:.6f}")
        assert g["clock"] >= 5 * r["beh"]["clock"], (
            f"seed {seed}: grd clock {g['clock']} vs "
            f"beh {r['beh']['clock']}")
        assert g["clock"] >= 0.5 * r["fresh_steps"], (
            f"seed {seed}: grd clock {g['clock']} vs "
            f"fresh {r['fresh_steps']}")


def test_naive_incoming_convention_does_not_repair():
    """The qualification: canonicalization with an
    UNSTABLE functional is not a repair. The incoming-
    row-sum convention moves the honest beh readout on
    every seed (demonstrated |naive - raw| >= 0.093;
    canonical beh 0.981 / 0.595 / 0.296 / 0.225 / 0.306
    against raw 0.888-0.909) -- on four seeds it destroys
    the honest band outright, and on seed 0 it instead
    resurrects the erased arm (asserted in the second
    clause from the same demonstrated run)."""
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed40(seed)
        assert abs(r["beh"]["naive_disp"] - r["beh"]["disp"]) >= 0.05, (
            f"seed {seed}: naive beh canonical "
            f"{r['beh']['naive_disp']:.3f} vs raw "
            f"{r['beh']['disp']:.3f}")
    r0 = run_seed40(0)
    assert r0["grd"]["naive_disp"] >= 0.50, (
        f"seed 0: naive grd canonical "
        f"{r0['grd']['naive_disp']:.3f} (erased arm "
        f"resurrected by the unstable convention)")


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
