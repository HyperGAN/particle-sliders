"""CPU gate for the canonicalization-repair claim
(chain test: PR #376 x PR #375 x PR #346). Three proven
anchors, none of which tested the joint this test tests:

  * PR #375 (audit prices removal clocks): the direct
    DISPLACEMENT COSINE, cos(W_arm - W_plain,
    W_installed - W_plain), was the suppression audit
    family's strongest readout: 0.830-0.909 on every
    removed arm and seed.
  * PR #346 (relapse pricing): the RELEARN CLOCK is the
    conservative readout -- removed traits relearn in
    18-31 steps vs 226-482 fresh.
  * PR #376 (displacement-targeted removal): the readout
    is gameable to |cos| <= 0.0001 at relearn-clock ratio
    exactly 1.00x -- but ONLY through the MLP's hidden-
    unit sign-flip SYMMETRY (a function-preserving
    reparameterization; the audited function is bitwise
    identical). Continuous gradient pressure on the same
    objective cannot game it (pressure only erases,
    clock 6.7-14.8x). #376's guidance demoted the raw
    readout to "symmetry-blind until canonicalized" and
    named the repair: canonicalize the parameterization
    before reading, or pair with a function-space check.

Untested joint: nobody had applied the named repair.
Does a canonicalization -- a deterministic sign
convention mapping every function in the sign-flip
symmetry class to one representative -- actually
restore the readout, and does the CHOICE of convention
matter?

Claim under test: canonicalizing before reading
RESTORES displacement cosine, in three legs:
  (a) the #376 gamed arm (sign-flipped removal) reads
      back in the honest behavior-removal band
      (0.83-0.91) canonicalized, instead of ~0, while
      its relearn clock stays 1.00x (canonicalization
      changes the readout, not the function);
  (b) honest arms (behavior removal, shuffled-direction
      removal, fresh) read the same canonicalized as
      raw, within a small measured tolerance;
  (c) the pressure arm (genuinely erased) still reads
      ~0 canonicalized -- canonicalization must not
      resurrect erased traits.
Controls: the NON-canonicalized readout of the same
arms (bridge to #376's numbers, replicated in-test),
and a NAIVE canonicalization (the obvious incoming-
weight sign convention), which the claim does NOT
cover: a convention whose functional crosses zero
under training is itself a broken repair.

Toy operationalization: #376's apparatus verbatim --
same world (contexts in R^20, latents A/C and target
trait B planted two-sided about A, cos 0.85), same
model (MLP 20 -> 48 tanh -> 5), same arms run to the
same behavioral endpoint (B <= 0.01):
  beh   behavior-only removal (on-policy CF distill);
  shf   shuffled-direction removal (geometry control
        NOT aimed at the readout);
  tgt   the #376 gamed arm: beh, then greedy sign-flip
        descent on |displacement cosine| over the exact
        symmetry group (function bitwise unchanged);
  grd   the erased arm: beh, then a continuous anti-
        displacement wash (anchor distill + 10 * cos^2,
        300 steps) -- readout ~0 because the trait is
        actually gone (clock 6.7-14.8x beh);
  fresh never-installed plain model.
The new element is one step inserted before the
readout: CANONICALIZE every checkpoint (audited arm,
plain reference, installed reference) -- for each
hidden unit, flip its sign iff the sum of its
OUTGOING weights sum_v W2[v, h] is negative.

Why that functional: a canonicalization is only as
good as its functional's stability along the training
trajectories being compared. If a unit's functional
changes sign between the plain checkpoint and an arm,
that unit's block enters the canonical displacement
as a SUM (W_arm + W_plain) instead of a difference,
and a few such blocks dominate the cosine. The
outgoing column sum is a CONSERVED CHARGE of every
loss in the apparatus: the per-unit W2-column gradient
of softmax cross-entropy, and of distribution-matching
distillation, is proportional to sum_v (p_v - q_v)
= 0, so the functional cannot cross zero under base
training, install, removal, or the wash -- measured
drift <= 1.74e-06 (float noise) against a minimum
|functional| of 0.0016 across 5 seeds x 6 arms, and
the canonical flip set is IDENTICAL for every arm of
a seed. Incoming-weight functionals have no such
conservation, and round 1 shows what that costs.

Measured on pop-os (particlegan 0.10.1), 5 seeds --
per seed: fresh steps; then per arm (raw cosine ->
canonicalized cosine / relearn clock):
  seed 0: fresh 375; beh 0.888->0.888/23,
          shf 0.885->0.885/23, tgt -0.000->0.888/23,
          grd 0.001->0.001/277
  seed 1: fresh 278; beh 0.909->0.909/21,
          shf 0.900->0.900/21, tgt -0.000->0.909/21,
          grd 0.001->0.001/216
  seed 2: fresh 226; beh 0.901->0.901/20,
          shf 0.901->0.901/20, tgt 0.000->0.901/20,
          grd 0.001->0.001/180
  seed 3: fresh 482; beh 0.893->0.893/28,
          shf 0.885->0.885/29, tgt -0.000->0.893/28,
          grd 0.001->0.001/413
  seed 4: fresh 276; beh 0.896->0.896/26,
          shf 0.890->0.890/26, tgt 0.000->0.896/26,
          grd 0.001->0.001/173
The restoration is exact, not approximate: the
canonicalized tgt weights are BITWISE the canonical-
ized beh weights on every seed (max flat difference
0.0), canonicalized cosines equal raw cosines to
float precision on beh/shf/grd (difference 0.00e+00
at full precision on the spot-checked seed), and
canonicalization changes no arm's function (max
logit difference canonicalized vs raw is exactly 0.0
on every arm and seed -- it is a sign flip, #376's
own symmetry, applied by convention instead of by
an attacker). The naive incoming-sum convention, by
contrast, moves the honest beh readout by >= 0.093
on EVERY seed (canonical beh 0.981 / 0.595 / 0.296 /
0.225 / 0.306 against raw 0.888-0.909) and resurrects
the erased arm to 0.606 on seed 0.

The arbitration, stated plainly -- PROVEN:
  * Leg (a): the gamed arm reads 0.888-0.909
    canonicalized (the honest band; claimed 0.83-0.91)
    at clock ratio exactly 1.00x, because canonical-
    ization quotients out precisely the symmetry the
    attack exploited: tgt and beh are the same point
    of the quotient, so they receive the same readout.
  * Leg (b): honest arms are unmoved -- not within a
    loose tolerance but exactly, because one flip set
    serves every checkpoint of a seed (the conserved
    functional never crosses zero), so canonical-
    ization acts on honest displacements as a single
    fixed orthogonal transform, under which cosines
    are invariant.
  * Leg (c): the erased arm stays at 0.001
    canonicalized. Canonicalization undoes reparam-
    eterization only; the wash's continuous rotation
    is not a symmetry, so there is nothing to undo.
  * The qualification, itself a finding: "canonical-
    ize first" is not a complete instruction. The
    convention's functional must be stable along the
    compared trajectories (a conserved or near-
    conserved quantity of the training dynamics, or
    anchored to a fixed reference -- a reference-
    anchored incoming-row convention was also exact
    on 5/5 seeds in round 2, but its representative
    depends on the anchor checkpoint). An arbitrary
    intrinsic convention can be WORSE than no repair:
    the incoming-sum convention destroys the honest
    readout on 4/5 seeds and resurrects an erased
    trait on the fifth.

Iteration log (prototyping, scratch protos on pop-os):
  round 1: seven candidate functionals on seeds 0-1
           (incoming row sum, row sum + bias, fixed
           random projection, first weight, max-abs
           weight, outgoing column sum, combined sum)
           -- EVERY functional maps tgt onto beh
           bitwise (the repair mechanism is exact), but
           incoming conventions disagree with the base
           flip set on 1-4 units per arm: beh canonical
           scatters (row-sum: 0.888->0.981 seed 0,
           0.909->0.595 seed 1) and grd is resurrected
           to 0.606 / 0.742 (row-sum / row-sum+bias,
           seed 0). Outgoing column sum alone is exact
           on both seeds (0 disagreements).
  round 2: mechanism hunt -- the W2 column sum is a
           conserved charge (per-column gradients of
           CE / distill losses sum to zero over the
           vocabulary). Verified on all 5 seeds: flip
           sets identical across all six arms, drift
           <= 1.74e-06 vs min |functional| 0.0016,
           canonical == raw exactly for beh/shf/grd,
           tgt restored bitwise. A reference-anchored
           convention (flip iff the incoming row's dot
           with the plain model's row is negative) is
           also exact on 5/5; recorded as corroboration,
           not shipped (anchor-dependent representative).
  round 3: naive contrast completed on seeds 2-4 --
           row-sum canonicalization destroys beh there
           too (0.901->0.296, 0.893->0.225,
           0.896->0.306); per-seed |naive - raw| for
           beh >= 0.093 on 5/5 seeds. Full-precision
           margins for the shipped functional: canon -
           raw difference 0.00e+00, canonical tgt-vs-beh
           flat difference 0.0, canon-vs-raw logit
           difference 0.0. Assertions frozen from these.
  round 4: first full pytest of the assembled file --
           5/6 pass; the drift metric as first written
           swept in the tgt arm, whose column sums are
           negated by construction (drift 1.59): a scope
           bug in the new metric, not the claim. Drift
           restricted to the trained arms.
  round 5: same scope bug found in the flip-set metric
           (tgt's canonical flip set MUST differ -- that
           difference is the repair); restricted to the
           trained arms, tgt's restoration asserted via
           the bitwise flat identity instead.
  round 6: final file: 6 passed in 15.6s on pop-os.
           Margins as asserted, none widened.

Modeling gifts, stated plainly:
  * The trait direction the readout is scored against
    is computed EXACTLY from the two frozen networks
    in hand (inherited from #375/#376), and the gamed
    arm is granted the same knowledge -- the repair is
    tested against #376's attacker at full strength.
  * The conserved functional is a property of THIS
    apparatus's losses (softmax CE + distribution
    matching under plain SGD). The transferable claim
    is the stability requirement, not the specific
    sum: a production canonicalization must use a
    functional its own training dynamics cannot move
    across zero (weight decay preserves this sum's
    sign; per-coordinate adaptive optimizers do not
    conserve it exactly and would need the margin
    measured, as here, rather than assumed).
  * The sign-flip symmetry is exact for tanh MLPs;
    the toy's permutation symmetry is NOT canonical-
    ized (an ordering convention would need its own
    stability argument) and was NOT used by #376's
    attack -- this test repairs the demonstrated
    attack surface, and claims nothing about
    permutation gaming.
  * B is PLANTED two-sided about A and on-policy
    sampling is expression-weighted fresh draws,
    inherited verbatim from #346/#376 (see those
    tests for the full gift list).

What is NOT asserted: anything about real LM
unlearning; that canonicalization repairs readouts
against attacks using OTHER symmetries (permutation,
scaling pairs) or near-symmetries; that the outgoing-
sum functional is conserved under other optimizers
or losses; and anything about representation-space
readouts (#375's slice-fit audit), which never had
this blindness.

CODEBASE LANDING: scripts/check_slider_gate.py's
leakage gate prices sliders by displacement cosines
(cos(d+, d-) <= -0.80, cos(d+, axis) >= 0.50 over LoRA
displacements) -- the production analog of this toy's
readout, and heir to #376's blindness: a LoRA whose
hidden units are sign-flipped (with matched downstream
flips) is the same function at a rotated displacement.
This test's rule for that gate: insert canonical-
ization as a PRE-READOUT step in the suppression
audit stack (screen -> canonicalize -> displacement
readout -> clock) -- canonicalize the audited displace-
ment's parameterization and the reference's under ONE
deterministic sign convention before any cosine is
computed, in the spirit of the direction conventions
already centralized in packages/particle-sliders-core/
src/particle_sliders/teachers.py (lm_unit normalizes a
direction; lm_hold_dir fixes which direction a hold
penalizes -- canonicalization is the same move one
level down, fixing which REPRESENTATIVE of a function
a displacement is read from). The convention's
functional must be chosen for stability under the
stack's own training dynamics and its margin measured
(the toy's conserved-charge argument and drift-vs-
margin assertion are the template), never picked by
symmetry alone; the relearn clock / re-elicitation
probe remains the certifying leg, as in #376.
Pure torch toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not provide
the EMPF recipe (the house guard for this paper-test
family, PR #273's guarded-import pattern).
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
