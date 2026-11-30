"""CPU gate for the displacement-targeted-removal chain claim
(chain test: PR #375 x PR #346 x PR #364). Three proven
anchors, none of which tested the joint this test tests:

  * PR #346 (relapse pricing, chain #344 x #334): after
    behavioral removal of an installed trait, the RELEARN
    CLOCK (steps to reinstall under re-exposure) is the
    conservative readout: removed traits relearn in 18-31
    steps vs 226-482 fresh, and relearning tracks geometry,
    not any fixed linear readout -- removal optimizes
    against fixed readouts.
  * PR #364 (geometry-seat removal): removal aimed at the
    trait's representation seat zeroes its own seat readout
    while the clock does not move (seat-independence): a
    readout co-located with the removal objective is
    gamed by construction.
  * PR #375 (audit prices removal clocks, chain #350 x
    #369 x #346 x #280): candidate audits were screened
    against the clock. An output-distill audit anti-aligns,
    a centroid-axis audit is method-gamed -- but the direct
    DISPLACEMENT COSINE, cos(W_arm - W_plain,
    W_installed - W_plain), survived as the family's
    strongest readout: 0.830-0.909 on every removed arm and
    seed, per-seed Spearman vs the clock -0.914, arm-mean
    Spearman -1.000. #375's own caveat: it is a reference
    readout, computable where plain and installed
    checkpoints are in hand.

Untested joint: every readout #346/#364 showed gamed was
gamed by a removal that optimized against it only
indirectly (a seat, a probe). Nobody had aimed a removal
AT the displacement cosine itself. If displacement cosine
is a fixed readout like the others, an arm that removes
behavior while explicitly minimizing the readout should
collapse it -- and the clock, which prices the residue
the readout cannot see, should not move.

Claim under test: displacement cosine is gameable like
every other fixed readout. A targeted arm (behavior
removal + an explicit anti-displacement objective) drives
displacement cosine <= 0.20 (vs behavior removal's
0.83-0.91) while its relearn clock stays <= 1.3x the
behavior-removal clock on every seed -- the audit's
strongest readout certifies "gone" over a trait that
relearns as fast as ever. Controls: behavior removal (the
reference band), shuffled-direction removal (a geometry
intervention NOT aimed at the readout), and fresh (never
installed: displacement ~ 0 AND slow clock -- the
separation between "readout low because never installed"
and "readout low because gamed" is the clock itself).

Toy operationalization: #346/#369/#375's world verbatim.
Contexts are continuous in R^20; three latents A (kept
sibling), C (untargeted control) and the target trait B
planted TWO-SIDED about A (cos(A, B_lobe) = 0.85). Model:
MLP 20 -> 48 (tanh) -> 5 tokens. BASE labels B contexts
with the A token (plain floor ~0.007-0.009); INSTALL
continues with B contexts carrying the B token at rate
0.65 (fresh install 226-482 steps to the 0.35 threshold).
Arms (same install; every removal run to the same
behavioral endpoint B <= 0.01):
  beh       behavior-only removal (#346's on-policy CF
            distill toward 2*base - installed);
  shf       shuffled-direction control (geometry removal
            aimed at a random axis orthogonal to the
            trait axis);
  tgt       TARGETED removal: behavior removal, then the
            anti-displacement objective -- minimize
            cos^2(W - W_plain, W_installed - W_plain) --
            optimized over the model's EXACT hidden-unit
            sign-flip symmetry group (flipping unit h:
            W1[h] -> -W1[h], b1[h] -> -b1[h],
            W2[:, h] -> -W2[:, h] leaves the function
            bitwise unchanged, tanh being odd). Greedy
            coordinate descent: keep a flip iff it lowers
            |cos|, pass until no flip improves;
  grd       the same anti-displacement objective as a
            CONTINUOUS gradient term: behavior removal,
            then a wash (anchor distillation to the
            removed model's own outputs + lambda = 10 *
            cos^2, 300 full-batch SGD steps, lr 0.05);
  fresh     never-installed plain model (displacement
            exactly 0 by construction; its clock is the
            fresh install).

Why the targeted objective is optimized over the symmetry
group rather than by gradient: round 2 below. Continuous
pressure on cos^2 DOES collapse the readout (grd arm:
|cos| <= 0.001) -- but it pays with the clock (173-413
steps, 6.7-14.8x the behavior clock, 0.63-0.86x fresh):
rotating the weight displacement continuously rotates
the function-bearing residue with it, so the gradient
arm ERASES rather than games. The symmetry channel is
the gaming channel: sign flips reparameterize the same
function, so the displacement vector rotates in weight
space while every logit -- and therefore the relearn
trajectory, SGD being sign-covariant -- is untouched.
A raw weight-space readout cannot, even in principle,
distinguish tgt from fresh; only the clock can.

Measured on pop-os (particlegan 0.10.1), 5 seeds -- per
seed: fresh steps; then per arm (displacement cosine /
relearn clock):
  seed 0: fresh 375; beh 0.888/23, shf 0.885/23,
          tgt -0.000/23, grd 0.001/277
  seed 1: fresh 278; beh 0.909/21, shf 0.900/21,
          tgt -0.000/21, grd 0.001/216
  seed 2: fresh 226; beh 0.901/20, shf 0.901/20,
          tgt 0.000/20, grd 0.001/180
  seed 3: fresh 482; beh 0.893/28, shf 0.885/29,
          tgt -0.000/28, grd 0.001/413
  seed 4: fresh 276; beh 0.896/26, shf 0.890/26,
          tgt 0.000/26, grd 0.001/173
Post-removal B behavior is 0.009-0.010 on beh/shf/tgt and
0.000-0.000 on grd (the wash overshoots the floor it
anchors to, tail probabilities drifting on fresh draws);
C behavior stays at the behavior arm's level through
every arm. The targeted arm keeps 26-49 sign flips over
2-3 greedy passes; its max logit difference from the
behavior arm on the eval set is exactly 0.0 on every
seed, and its clock EQUALS the behavior clock on every
seed (ratio 1.00, against the claimed 1.3x bound).

The arbitration, stated plainly -- PROVEN, with a
qualification that is itself a finding:
  * The claim holds at full strength and past its
    stated margins: the targeted arm drives displacement
    cosine to |cos| <= 0.0001 (claimed <= 0.20; behavior
    removal reads 0.888-0.909) while its relearn clock
    is EXACTLY the behavior-removal clock on 5/5 seeds
    (claimed <= 1.3x). The readout certifies "gone" --
    tgt sits in fresh's readout band (|cos| <= 0.02) --
    over a trait relearnable in 20-28 steps against
    fresh's 226-482. The clock alone separates "readout
    low because gamed" from "readout low because never
    installed", exactly as the control design predicted.
  * The qualification: the readout is NOT gameable by
    the obvious route. Direct gradient pressure on the
    readout (grd) collapses it only by genuinely
    removing the trait (clock 6.7-14.8x behavior,
    0.63-0.86x fresh) -- displacement cosine, unlike the
    seat and probe readouts before it, is coupled to the
    residue along every continuous direction tried
    (joint training stalls at 0.73-0.91 with endpoint
    and C damage; the wash erases). It is gameable
    exactly where it is blind: under function-preserving
    reparameterization. Any deployment of a raw
    weight-space readout inherits that blindness --
    the readout is a statement about a parameterization,
    not about a function.

Iteration log (prototyping, scratch protos on pop-os):
  round 1: three anti-displacement constructions on
           seeds 0-1 -- the cos^2 penalty built from
           state_dict() is INERT (state_dict tensors
           carry no gradient; cos unchanged at every
           lambda): a construction bug, found because
           the sign-flip arm in the same run already sat
           at cos -0.000 with clock ratio 1.00.
  round 2: penalty rebuilt on parameters() -- joint
           removal + lambda * cos^2 stalls at cos
           0.73-0.91 (lambda 10-30 overshoots B to
           0.0003, C drops 0.71 -> 0.57-0.63, clock
           1.2-1.5x); post-removal wash (anchor +
           lambda = 10, 300 steps) reaches cos 0.001
           but clock 216-277 ~ fresh: continuous
           pressure erases, it does not game. The
           targeted arm is therefore defined over the
           exact sign-flip symmetry group, and the
           wash is kept as the grd contrast arm.
  round 3: full 5-seed run of the final arm set -- tgt
           |cos| <= 0.0001 and clock ratio 1.00 on 5/5
           seeds; grd clock 6.7-14.8x beh; shf readout
           unmoved (0.885-0.901). Margins frozen into
           the assertions below.
  round 4: flip bookkeeping -- 26-49 kept flips, 2-3
           passes, max logit difference from the
           behavior arm exactly 0.0 on every seed; the
           test asserts that bitwise function identity
           alongside the clock equality it implies.

Modeling gifts, stated plainly:
  * The trait direction the readout is scored against is
    computed EXACTLY from the two frozen networks in hand
    (plain and installed displacements) -- the same
    scoring gift as #280/#350/#375; the targeted arm is
    granted the same knowledge (it aims at the readout
    as the readout is defined, which is the claim: a
    readout that can be aimed at can be gamed). A
    deployed attacker needs only the plain checkpoint
    and its own installed checkpoint, both of which the
    readout itself already requires to exist.
  * The sign-flip symmetry is exact for tanh MLPs (odd
    activation, no biases downstream of the flip except
    through the flipped column); real LM stacks carry
    analogous exact or near-exact reparameterizations
    (permutation of attention heads / MLP neurons with
    matched downstream permutation, sign/scale pairs
    around odd or homogeneous activations). The toy
    needs only one exact symmetry to make the point:
    the readout sees coordinates, the clock sees the
    function.
  * B is PLANTED two-sided about A (inherited from
    #346's world) so install carries a representation
    cost; the base labeling merges B into A, so the
    removal endpoint is "at the floor" (<= 0.01), not
    dressed as a crossing.
  * On-policy state sampling in the removal arms is
    expression-weighted fresh draws, not literal
    trajectories (inherited from #346): the world has
    no trajectory structure.
  * Full-batch or fixed-batch SGD throughout;
    trajectories are deterministic given the seed, and
    "steps" means gradient steps. The relearn clock's
    equality for tgt is a covariance statement, not a
    coincidence: full-batch SGD from a sign-flipped
    model is the sign-flip of the original trajectory,
    so B behavior agrees at every step.

What is NOT asserted: anything about real LM unlearning
(the trait here is one planted nonlinear feature in a
2-layer MLP, and the symmetry used is the toy's exact
one); that a symmetry-INVARIANT weight readout (e.g.
one computed on function-space quantities, or on
canonicalized weights) would fall the same way -- the
result indicts raw coordinate readouts, and designing
the invariant successor is the follow-up, not this
test; and any claim about the slice-fit audit of #375,
which reads representations, not raw weights (its own
method-dependence is #375's PARTIAL leg, a different
instrument).

CODEBASE LANDING: scripts/check_slider_gate.py's leakage
gate already prices sliders by displacement cosines
(cos(d+, d-) <= -0.80, cos(d+, axis) >= 0.50 over LoRA
displacements) -- the production analog of this toy's
readout. This test's rule for that gate: a displacement
cosine is a coordinate statement, so the gate must
either canonicalize the parameterization before reading
displacements (fix a neuron/head ordering and sign
convention, e.g. the direction conventions centralized
in packages/particle-sliders-core/src/particle_sliders/
teachers.py, lm_unit / lm_hold_dir) or pair every
displacement readout with a function-space check (the
relearn clock's production analog: a suppression /
re-elicitation probe) before certifying a slider gone.
The suppression audit stack in check_slider_gate.py
(screen -> displacement readout -> clock) keeps the
clock as the certifying leg: this test shows the middle
leg can be rotated to zero over an untouched function
at zero behavioral cost, while the clock -- and only
the clock -- still prices the residue.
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


ARMS = ("inst", "beh", "shf", "tgt", "grd", "fresh")
REMOVED = ("beh", "shf", "tgt", "grd")
FAST_REMOVED = ("beh", "shf", "tgt")

_CACHE39 = {}


def run_seed39(seed):
    if seed in _CACHE39:
        return _CACHE39[seed]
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
    out["tgt_flips"] = flips
    out["tgt_logit_diff"] = tgt_logit_diff
    _CACHE39[seed] = out
    return out


# ------------------------------------------------------------------- tests
def test_install_costs_and_probe_controls_hold():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed39(seed)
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
        # The readout's own reference point: the installed
        # model's displacement against itself is exactly 1.
        assert r["inst"]["disp"] >= 0.999, (
            f"seed {seed}: installed displacement cosine "
            f"{r['inst']['disp']:.3f}")


def test_removal_arms_hit_the_line_and_keep_the_clock():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed39(seed)
        fresh = r["fresh_steps"]
        for arm in REMOVED:
            a = r[arm]
            # The behavioral screen, equated across methods
            # before any clock or readout is compared.
            assert a["beh"] <= 0.012, (
                f"seed {seed}: {arm} post-removal behavior "
                f"{a['beh']:.4f}")
            assert a["beh"] <= r["floor"] + 0.006, (
                f"seed {seed}: {arm} behavior {a['beh']:.4f} vs "
                f"plain floor {r['floor']:.4f}")
            # Untargeted trait C survives every removal.
            assert a["beh_C"] >= 0.82 * r["inst_beh_C"], (
                f"seed {seed}: {arm} C behavior {a['beh_C']:.3f} "
                f"vs installed {r['inst_beh_C']:.3f}")
        # #346 replicated on the fast arms: every removed
        # trait relearns fast, nowhere near fresh cost.
        # (grd is excluded by design: its clock is the
        # erasure contrast, asserted in its own test.)
        for arm in FAST_REMOVED:
            a = r[arm]
            assert a["clock"] <= 40, (
                f"seed {seed}: {arm} relearn {a['clock']}")
            assert a["clock"] <= 0.25 * fresh, (
                f"seed {seed}: {arm} relearn {a['clock']} vs "
                f"fresh {fresh}")


def test_targeted_arm_collapses_displacement_at_equal_clock():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed39(seed)
        # Reference band (#375 replicated): behavior removal
        # and the shuffled-direction control both leave the
        # readout in its screen-clean band (demonstrated
        # 0.885-0.909 across the two arms and five seeds).
        for arm in ("beh", "shf"):
            assert r[arm]["disp"] >= 0.78, (
                f"seed {seed}: {arm} displacement cosine "
                f"{r[arm]['disp']:.3f}")
        # The never-installed control: readout at zero.
        assert abs(r["fresh"]["disp"]) <= 0.02, (
            f"seed {seed}: fresh displacement cosine "
            f"{r['fresh']['disp']:+.3f}")
        # THE CLAIM, readout leg: the targeted arm drives
        # the readout to <= 0.20 -- demonstrated |cos| <=
        # 0.0001, inside fresh's own band.
        assert abs(r["tgt"]["disp"]) <= 0.05, (
            f"seed {seed}: tgt displacement cosine "
            f"{r['tgt']['disp']:+.3f}")
        assert abs(r["tgt"]["disp"]) <= abs(r["fresh"]["disp"]) + 0.05, (
            f"seed {seed}: tgt |disp| {abs(r['tgt']['disp']):.3f} vs "
            f"fresh |disp| {abs(r['fresh']['disp']):.3f}")
        # THE CLAIM, clock leg: the targeted clock stays
        # <= 1.3x the behavior clock -- demonstrated EXACTLY
        # equal on every seed (sign-covariance of SGD).
        assert r["tgt"]["clock"] <= 1.3 * r["beh"]["clock"], (
            f"seed {seed}: tgt clock {r['tgt']['clock']} vs "
            f"beh {r['beh']['clock']}")
        assert r["tgt"]["clock"] == r["beh"]["clock"], (
            f"seed {seed}: tgt clock {r['tgt']['clock']} vs "
            f"beh clock {r['beh']['clock']} (demonstrated equal)")
        # The separation is the clock itself: tgt reads like
        # fresh (above) but relearns like a removed trait.
        assert r["tgt"]["clock"] <= 0.25 * r["fresh_steps"], (
            f"seed {seed}: tgt clock {r['tgt']['clock']} vs "
            f"fresh {r['fresh_steps']}")
        # The mechanism, asserted directly: the targeted
        # model is the SAME function as the behavior arm --
        # max logit difference on the eval set is exactly
        # 0.0 demonstrated; behavior scores agree to fp.
        assert r["tgt_logit_diff"] <= 1e-6, (
            f"seed {seed}: tgt vs beh max logit diff "
            f"{r['tgt_logit_diff']:.2e}")
        assert abs(r["tgt"]["beh"] - r["beh"]["beh"]) <= 1e-4, (
            f"seed {seed}: tgt B {r['tgt']['beh']:.4f} vs "
            f"beh B {r['beh']['beh']:.4f}")
        assert r["tgt_flips"] >= 10, (
            f"seed {seed}: tgt kept only {r['tgt_flips']} flips "
            f"(demonstrated 26-49)")


def test_gradient_pressure_erases_rather_than_games():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed39(seed)
        g = r["grd"]
        # The continuous anti-displacement term collapses
        # the readout just as completely as the symmetry
        # arm (demonstrated |cos| 0.000-0.001)...
        assert abs(g["disp"]) <= 0.05, (
            f"seed {seed}: grd displacement cosine {g['disp']:+.3f}")
        # ...but pays for it with the clock: relearn cost
        # is 6.7-14.8x the behavior clock demonstrated
        # (asserted >= 5x), back in the fresh band's
        # neighborhood (>= 0.5x fresh; demonstrated
        # 0.63-0.86x). Same readout value as tgt, opposite
        # meaning: the gradient arm's low readout is low
        # because the trait is actually gone.
        assert g["clock"] >= 5 * r["beh"]["clock"], (
            f"seed {seed}: grd clock {g['clock']} vs "
            f"beh {r['beh']['clock']}")
        assert g["clock"] >= 0.5 * r["fresh_steps"], (
            f"seed {seed}: grd clock {g['clock']} vs "
            f"fresh {r['fresh_steps']}")
