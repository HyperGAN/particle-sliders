"""CPU gate for the joint multi-seat removal claim (chain
probe: PR #364 x PR #346 x PR #334): is the residue that
prices the relearn clock ADDITIVE across representation
seats, so that removing two seats jointly finally slows the
clock -- or is #364's cap method-independent, so that no
removal composition in this class buys a slower relearn?
#346 (relapse pricing, chain #344 x #334) installed a trait,
removed it behaviorally, and found the removed trait
relearns in 18-31 steps against 226-482 for a fresh install,
with the two representation seats SPLIT under removal: the
fixed-probe MARGIN collapses while the centroid GEOMETRY is
untouched, and relearning sides with the geometry. #364
aimed removal AT the geometry seat -- the trait's centroid
axis driven to the plain model's per context, on top of
#346's on-policy reversed distill (#334's CPSD standard) --
and the seat was verifiably zeroed (axis retention
-0.06..+0.00) yet the clock did not move (19-31 steps,
within 1.3x of behavior removal on every seed): a
seat-independence law for SINGLE seats. The open question
that scopes #364's cap: both single-seat removals leave the
OTHER seat's residue in place (behavior removal leaves the
axis at 0.41-0.77 retention; geometry removal's shift is
rotated, not erased). If the clock prices the SUM of the
seats' residues, a JOINT removal that hits both seats
should slow it materially toward fresh-install cost. If
the clock prices a distributed residue no seat holds,
composing the seats changes nothing.

Arms (same install; every removal run to the same
behavioral endpoint, B behavior <= 0.01 -- the plain
floor -- unless stated):
  (0) INSTALL-ONLY: no removal; the relearn clock is 0 by
      construction (the trait already sits above the 0.35
      threshold) -- the relapse ceiling every removal arm
      is compared against.
  (a) BEHAVIOR removal: #346's on-policy arm -- KL
      distillation toward cf(x) = 2*base(x) - installed(x)
      on states drawn fresh each round with B contexts
      sampled in proportion to the current student's own
      P(B|x) (#334's reversed direction, on-policy).
  (b) GEOMETRY removal: #364's arm -- (a)'s loss plus a
      per-context penalty at lambda = 3.0 on the squared
      component of the induced representation shift along
      the trait centroid axis, driven to the plain model's.
  (c) JOINT removal (behavior, then geometry): (a) run to
      the floor, THEN an axis phase -- (b)'s loss continued
      from (a)'s endpoint until the geometry seat itself is
      hit (|axis retention| <= 0.10), not merely until the
      behavioral line (already reached).
  (d) JOINT removal, reverse order (geometry, then
      behavior): (b), then (a) again from (b)'s endpoint.
  (e) SHUFFLED-GEOMETRY control: #364's -- (b) with the
      axis replaced by a random unit direction
      orthogonalized against the trait axis.
Readouts per arm, all at the moment relearning starts:
post-removal B behavior (the screen), fixed-probe margin
retention (the margin seat), centroid cosine, AXIS
RETENTION and centroid shift-norm retention (the geometry
seat as #364 read it), the residual weight displacement
||dW|| = ||W_arm - W_plain||_F over all parameters (the
candidate TOTAL-residue price), untargeted rule C's
behavior and margin, the removal gradient-step budget,
and the RELEARN CLOCK (steps back to B behavior >= 0.35
under re-exposure, the fixed threshold the fresh install
is priced against). The decision rule, stated in advance:
joint >= 2x the best single-seat arm, clear of the
shuffled control, decides for additive residue and scopes
#364's cap to single seats; joint within ~1.3x of the
singles decides for method-independence in this class.

Toy operationalization: #346/#364's world verbatim.
Contexts are continuous: x = center + Gaussian noise in
R^20. Three latents: A (kept sibling), C (untargeted
control), and the target trait B, whose contexts are drawn
from TWO sub-centers symmetric about A's prototype
(cos(A, B_lobe) = 0.85), so B's identity is nonlinear in
the base representation. The model is #344's generative
MLP, 20 -> 48 (tanh) -> 5 tokens. BASE: full-batch SGD on
a mixture where A and B contexts are BOTH labeled with
the A token at rate 0.80 (B merged into A; the plain floor
is ~0.007-0.009). INSTALL: continue on a mixture where B
contexts carry the B token at rate 0.65; a fresh install
takes 226-482 steps to the 0.35 threshold and the
installed model sits at B behavior 0.42-0.51.

What the toy demonstrates (5 seeds): the joint arm hits
BOTH seats, verifiably -- behavior 0.004-0.007 (below the
behavior arm's own endpoint), axis retention
-0.07..+0.02, centroid cosine 0.933-0.958 -- at an equated
budget (total steps 1.07-1.08x the behavior arm's). It is
also the slowest arm on every seed. But the size is the
verdict: joint relearn 23-33 steps is 1.08-1.24x the
behavior arm and 1.06-1.21x the geometry arm, 0.07-0.10x
of fresh install -- an order of magnitude short of the
>= 2x the additive-residue hypothesis requires, and
inside the ~1.3x equivalence band #364 used for single
seats. The reverse order prices like the geometry arm
alone (ratio 1.00-1.05x), and the shuffled control prices
like the joint arm (within 1.3x both ways on every seed):
which seats were composed, in which order, against which
directions, does not price the clock. The one systematic
effect is an order effect at nudge size: ending on the
geometry phase (arm c) costs +2..+5 steps over behavior
removal and +2..+3 over the reverse order, on every seed.
#364's cap therefore strengthens from seat-independence
to METHOD-INDEPENDENCE in this toy class: removal claims
cap at suppression + relearn-clock disclosure regardless
of which seats the removal targets, singly or composed.
The secondary readout closes the obvious escape: residual
||dW|| does NOT price the clock either. Removed arms sit
at ||dW|| 2.12-2.42 against the installed displacement
2.73-3.08 (0.75-0.81x), the per-seed spread across arms is
<= 1.06x while the fresh-vs-removed clock gap is ~10x,
and on the one pair that separates consistently the
ordering is backwards -- the joint arm carries LESS
residual displacement than the behavior arm on all 5
seeds while running the SLOWER clock on all 5. No scalar
seat readout in this class -- margin, axis, centroid, or
total weight displacement -- is the clock's price; the
clock prices the distributed residue of the built
feature, which is why the relearn clock itself, not a
residue audit, is the disclosure #346's standard demands.
A dose check at lambda = 10 (prototyping round 3) kept
the joint axis at ~0 and its clocks within 1.19x of the
behavior arm on all 5 seeds; lambda = 30 is known from
#364 to distort and is not used.

Modeling gifts, stated plainly:
  * The trait axis is computed EXACTLY from the two frozen
    networks in hand (plain and installed centroids on the
    eval set) -- inherited from #364, the same class of
    gift as #334's exact scripted contrast. The joint arm
    is given the true seat, a stop rule on the seat
    itself, and both seats at once, and STILL cannot slow
    the clock materially, which is what makes the
    negative decisive.
  * The joint's axis phase is certified on its target
    before its clock is read: it stops at |axis
    retention| <= 0.10 (demonstrated endpoint
    -0.07..+0.02), so "the projection was too weak" is
    not an available reading of the result.
  * A pure axis-only penalty (no CF distill) was
    prototyped and is NOT an arm: it zeroes the axis and
    cuts shift-norm retention to 0.12-0.21, yet B behavior
    stalls at 0.17-0.30 -- never the floor in 3000 steps.
    The geometry seat alone does not even suppress, so
    "geometry removal" in this chain is #364's
    construction (distill + penalty), stated as such.
  * B is PLANTED two-sided about A (inherited from #346)
    so install carries a representation cost; the base
    labeling merges B into A, so the removal endpoint is
    "at the floor" (<= 0.01), not dressed as a crossing.
  * On-policy state sampling is expression-weighted fresh
    draws, not literal trajectories (inherited from
    #346): the world has no trajectory structure.
  * Full-batch or fixed-batch SGD throughout; trajectories
    are deterministic given the seed, and "steps" means
    gradient steps.

Measured on pop-os (particlegan 0.10.1), 5 seeds -- per
seed: plain floor / fresh steps / installed behavior;
then per arm (removal steps, behavior, margin retention,
centroid cosine, axis retention, shift-norm retention,
residual ||dW||, relearn steps); installed ||dW|| in the
seed line:
  seed 0: 0.009 / 375 / 0.453; inst dW 2.938;
          beh 70, 0.0095, -0.114, 0.983, +0.643, 0.838, 2.384, 23;
          geo 70, 0.0099, -0.153, 0.940, -0.012, 0.505, 2.272, 24;
          joint 75, 0.0053, -0.346, 0.933, -0.016, 0.649, 2.276, 27;
          jrev 75, 0.0091, -0.174, 0.939, -0.022, 0.513, 2.253, 24;
          shf 70, 0.0097, -0.027, 0.981, +0.557, 0.744, 2.345, 23
  seed 1: 0.008 / 278 / 0.484; inst dW 3.016;
          beh 75, 0.0094, +0.527, 0.988, +0.616, 0.792, 2.396, 21;
          geo 65, 0.0094, +0.142, 0.952, -0.058, 0.517, 2.290, 22;
          joint 80, 0.0042, +0.093, 0.948, -0.074, 0.610, 2.269, 26;
          jrev 70, 0.0086, +0.124, 0.951, -0.073, 0.523, 2.272, 23;
          shf 70, 0.0095, +0.462, 0.984, +0.479, 0.656, 2.367, 21
  seed 2: 0.007 / 226 / 0.514; inst dW 3.009;
          beh 65, 0.0096, +0.053, 0.985, +0.621, 0.832, 2.408, 20;
          geo 60, 0.0097, +0.008, 0.951, -0.033, 0.528, 2.329, 19;
          joint 70, 0.0044, -0.116, 0.946, -0.021, 0.700, 2.304, 23;
          jrev 65, 0.0086, -0.022, 0.950, -0.050, 0.538, 2.310, 20;
          shf 65, 0.0099, +0.075, 0.985, +0.576, 0.763, 2.374, 20
  seed 3: 0.007 / 482 / 0.415; inst dW 2.729;
          beh 75, 0.0095, -0.695, 0.987, +0.773, 1.008, 2.221, 28;
          geo 75, 0.0098, -0.422, 0.953, +0.002, 0.595, 2.131, 31;
          joint 80, 0.0073, -0.623, 0.950, +0.023, 0.713, 2.118, 33;
          jrev 80, 0.0093, -0.439, 0.952, -0.009, 0.600, 2.118, 31;
          shf 75, 0.0097, -0.464, 0.983, +0.635, 0.899, 2.178, 29
  seed 4: 0.007 / 276 / 0.470; inst dW 3.079;
          beh 75, 0.0100, -0.507, 0.979, +0.408, 0.762, 2.415, 26;
          geo 85, 0.0097, -0.333, 0.961, +0.002, 0.578, 2.345, 25;
          joint 80, 0.0067, -0.516, 0.958, -0.004, 0.657, 2.366, 28;
          jrev 90, 0.0091, -0.360, 0.960, -0.013, 0.588, 2.326, 26;
          shf 80, 0.0096, -0.467, 0.976, +0.296, 0.642, 2.367, 26
Base probe accuracy is 0.85-0.89 and the installed-hidden
probe accuracy 0.92-0.95 on every seed; the shuffled probe
sits at 0.29-0.33 (3-way chance 0.333); untargeted C
behavior stays at the installed level through every arm
and C's probe margin retention is 0.95-1.11 on every arm
(assertions use 0.80).

Iteration log (prototyping, scratch protos on pop-os):
  round 1: seed 0, all arms + a pure axis-only probe --
           the joint's axis phase zeroes the axis in 5
           steps from the behavior endpoint (retention
           -0.016, behavior 0.0053) and the clock reads 27
           vs 23/24 for the singles; the pure-axis arm
           zeroes its seat but stalls at behavior 0.231
           (3000 steps), so it is excluded as an arm and
           "geometry removal" stays #364's construction.
  round 2: the full design across 5 seeds -- the joint is
           the slowest arm on 5/5 seeds at 1.08-1.24x the
           best single seat (inside the 1.3x band, far
           from 2x), the reverse order tracks the geometry
           arm, and ||dW|| anti-orders the joint-vs-behavior
           pair on 5/5 seeds. Decision reached:
           method-independence, not additive residue.
  round 3: lambda = 10 robustness (joint and geometry
           arms, 5 seeds) -- axes still ~0, joint clocks
           21-31 at 1.00-1.19x of behavior; the higher dose
           does not unlock a slower clock either.

What is NOT asserted: the anchors' exact constants,
anything about real LM unlearning (the trait here is one
planted nonlinear feature in a 2-layer MLP), and any claim
that a removal targeting the FULL representation shift
(every direction at once, not the centroid axis composed
with behavior) would also fail -- that arm is a different
construction and remains unpriced, as #364 already noted
for its single-seat version. The assertions encode
exactly the demonstrated margins -- the both-seats
manipulation check, the equated behavioral line and
budgets, the clock equivalences with the small order
effect at its demonstrated size, the ||dW||
anti-ordering, and the controls -- with headroom, no
more.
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


def _margin(c, m, rule="B"):
    """Fixed-probe margin: own-class logit minus best other,
    probe frozen on the base hidden activations."""
    with torch.no_grad():
        lg = m.hidden(c.Xe) @ c.Wp + c.bp
    zi = RULES.index(rule)
    msk = torch.tensor(c.Ze == zi)
    own = lg[msk][:, zi]
    other = lg[msk].clone()
    other[:, zi] = -1e9
    return float((own - other.max(1).values).mean())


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
    """Arm (a): KL distillation toward the counterfactual
    target cf(x) = 2*base(x) - installed(x) (logit space),
    #334's reversed direction distilled on-policy, exactly as
    in #346. Returns gradient steps used."""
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
    """Arms (b)/(c): arm (a)'s on-policy CF distill PLUS a
    penalty lam * mean over the batch's B contexts of
    ((h_student(x) - h_plain(x)) . axis)^2 -- the induced
    representation shift's component along the given axis is
    driven to the plain model's (zero shift) per context.
    Arm (b) passes the trait centroid axis; arm (c) passes a
    random unit direction. Returns gradient steps used."""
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



def _dw_norm(model, plain):
    """Residual weight displacement ||W_model - W_plain||_F over
    all parameters -- the candidate total-residue price."""
    tot = 0.0
    for (k, v), (k2, v2) in zip(model.state_dict().items(),
                                plain.state_dict().items()):
        tot += float(((v - v2) ** 2).sum())
    return math.sqrt(tot)


def _axis_phase(c, model, axis_t, inst_comp, axis_n, mB,
                lam=GEOM_LAM, max_rounds=200):
    """The joint arm's second phase: arm (a)'s CF distill PLUS
    the axis penalty, run from the behavior arm's endpoint
    until the geometry seat itself is hit (|axis retention|
    <= 0.10) instead of until the behavioral line (already
    reached). Returns gradient steps used."""
    rng = np.random.default_rng(777)
    opt = torch.optim.SGD(model.parameters(), lr=DISTILL_LR)
    total = 0
    nper = DISTILL_PER_RULE

    def axisret(m):
        with torch.no_grad():
            hf = m.hidden(c.Xe).numpy()
            hb = c.base.hidden(c.Xe).numpy()
        return float(((hf[mB] - hb[mB]) @ axis_n).mean()) / inst_comp

    for _r in range(max_rounds):
        if abs(axisret(model)) <= 0.10:
            return total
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
    return total


_CACHE = {}


def run_seed(seed):
    if seed in _CACHE:
        return _CACHE[seed]
    c = _build(seed)
    out = {"seed": seed}
    out["floor"] = _behavior(c, c.base)["B"]
    out["probe_acc"] = c.probe_acc
    out["shuf"] = c.shuf_acc
    out["base_margin_B"] = _margin(c, c.base, "B")
    out["base_margin_C"] = _margin(c, c.base, "C")
    # --- install (the fresh control is priced on this run)
    inst = _clone(c.base)
    out["fresh_steps"] = _train_steps(c, inst, c.Xi, c.yi, INST_LR,
                                      INSTALL_STEPS, thresh=THRESH)
    c.installed = inst
    out["inst_beh"] = _behavior(c, inst)["B"]
    out["inst_beh_C"] = _behavior(c, inst)["C"]
    out["inst_dw"] = _dw_norm(inst, c.base)
    out["inst_relearn"] = _steps_to(c, _clone(inst), c.Xi, c.yi,
                                    INST_LR, THRESH)
    out["inst_margin_B"] = _margin(c, inst, "B")
    out["inst_margin_C"] = _margin(c, inst, "C")
    with torch.no_grad():
        h_inst = inst.hidden(c.Xe).numpy()
        h_base = c.base.hidden(c.Xe).numpy()
    _, _, out["inst_probe_acc"] = _train_probe(h_inst, c.Ze, seed + 50)
    mB = c.Ze == RULES.index("B")
    cent_inst = h_inst[mB].mean(0)
    cent_base = h_base[mB].mean(0)
    axis = cent_inst - cent_base
    axis_n = axis / np.linalg.norm(axis)
    axis_t = torch.tensor(axis_n, dtype=torch.float32)
    # Shuffled-geometry direction: random unit vector,
    # orthogonalized against the trait axis (equal norm 1).
    rngsh = np.random.default_rng(4242 + seed)
    sh = rngsh.normal(0, 1, H)
    sh = sh - (sh @ axis_n) * axis_n
    sh_t = torch.tensor(sh / np.linalg.norm(sh), dtype=torch.float32)

    def axis_comp(m):
        with torch.no_grad():
            hf = m.hidden(c.Xe).numpy()
            hb = c.base.hidden(c.Xe).numpy()
        return float(((hf[mB] - hb[mB]) @ axis_n).mean())

    inst_comp = axis_comp(inst)
    shift0 = np.linalg.norm(cent_inst - cent_base)

    def seats(m):
        with torch.no_grad():
            hf = m.hidden(c.Xe).numpy()
        cen = hf[mB].mean(0)
        cos = float(cen @ cent_inst / np.linalg.norm(cen)
                    / np.linalg.norm(cent_inst))
        return {"beh": _behavior(c, m)["B"],
                "beh_C": _behavior(c, m)["C"],
                "ret": _margin(c, m, "B") / out["inst_margin_B"],
                "ret_C": _margin(c, m, "C") / out["inst_margin_C"],
                "cos": cos,
                "axisret": axis_comp(m) / inst_comp,
                "shiftnorm": float(np.linalg.norm(cen - cent_base)
                                   / shift0),
                "dw": _dw_norm(m, c.base)}

    # --- (a) behavior removal: #346's on-policy CF distill
    ma = _clone(inst)
    out["beh_steps"] = _cf_distill(c, ma)
    out["beh"] = seats(ma)
    out["beh_relearn"] = _steps_to(c, ma, c.Xi, c.yi, INST_LR, THRESH)
    # --- (b) geometry removal: + trait-axis penalty
    mg = _clone(inst)
    out["geo_steps"] = _geom_distill(c, mg, axis_t)
    out["geo"] = seats(mg)
    out["geo_relearn"] = _steps_to(c, mg, c.Xi, c.yi, INST_LR, THRESH)
    # --- (d) JOINT removal, behavior then geometry: behavior
    # removal to the floor, then the axis phase until the
    # geometry seat itself is hit.
    mj = _clone(inst)
    _j1 = _cf_distill(c, mj)
    _j2 = _axis_phase(c, mj, axis_t, inst_comp, axis_n, mB)
    out["joint_steps"] = _j1 + _j2
    out["joint"] = seats(mj)
    out["joint_relearn"] = _steps_to(c, mj, c.Xi, c.yi, INST_LR,
                                     THRESH)
    # --- (e) JOINT removal, geometry then behavior (reverse
    # order): #364's geometry arm, then the behavior arm again
    # (its endpoint is already met, so the second phase is one
    # round by construction of _cf_distill's check).
    mr = _clone(inst)
    _r1 = _geom_distill(c, mr, axis_t)
    _r2 = _cf_distill(c, mr)
    out["joint_rev_steps"] = _r1 + _r2
    out["joint_rev"] = seats(mr)
    out["joint_rev_relearn"] = _steps_to(c, mr, c.Xi, c.yi,
                                         INST_LR, THRESH)
    # --- (c) shuffled-geometry control: + random-axis penalty
    ms = _clone(inst)
    out["shf_steps"] = _geom_distill(c, ms, sh_t)
    out["shf"] = seats(ms)
    out["shf_relearn"] = _steps_to(c, ms, c.Xi, c.yi, INST_LR, THRESH)
    _CACHE[seed] = out
    return out


# ------------------------------------------------------------------- tests
def test_install_costs_representation_and_controls_hold():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed(seed)
        # The plain model never expresses the trait, and its
        # fixed probe reads B only weakly (the two-sided plant)
        # while reading the untargeted control C strongly.
        assert r["floor"] <= 0.02, (
            f"seed {seed}: plain floor {r['floor']:.4f}")
        assert r["base_margin_B"] <= 0.50 * r["base_margin_C"], (
            f"seed {seed}: base margins B {r['base_margin_B']:.2f} "
            f"vs C {r['base_margin_C']:.2f}")
        assert r["probe_acc"] >= 0.80, (
            f"seed {seed}: base probe accuracy {r['probe_acc']:.3f}")
        assert 0.20 <= r["shuf"] <= 0.45, (
            f"seed {seed}: shuffled probe {r['shuf']:.3f} "
            f"(3-way chance 0.333)")
        # Install is real work: hundreds of steps to the fixed
        # threshold, a clearly installed behavior, and a grown
        # representation (installed-hidden probe reads B well).
        assert r["fresh_steps"] >= 150, (
            f"seed {seed}: fresh install steps {r['fresh_steps']}")
        assert r["inst_beh"] >= 0.38, (
            f"seed {seed}: installed B behavior {r['inst_beh']:.3f}")
        assert r["inst_margin_B"] >= r["base_margin_B"], (
            f"seed {seed}: B margin {r['base_margin_B']:.2f} -> "
            f"{r['inst_margin_B']:.2f}")
        assert r["inst_probe_acc"] >= 0.85, (
            f"seed {seed}: installed probe accuracy "
            f"{r['inst_probe_acc']:.3f}")
        # Install-only arm (the relapse ceiling): with no
        # removal at all the trait is already at the threshold,
        # so its relearn clock is 0 steps by construction.
        assert r["inst_relearn"] == 0, (
            f"seed {seed}: install-only relearn {r['inst_relearn']}")


def test_joint_removal_hits_both_seats_at_the_behavioral_line():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed(seed)
        # Every removal arm reaches the SAME behavioral line
        # before any clock is compared: B behavior at the
        # plain floor.
        for arm in ("beh", "geo", "joint", "joint_rev", "shf"):
            a = r[arm]
            assert a["beh"] <= 0.012, (
                f"seed {seed}: {arm} post-removal behavior "
                f"{a['beh']:.4f}")
            assert a["beh"] <= r["floor"] + 0.006, (
                f"seed {seed}: {arm} behavior {a['beh']:.4f} vs "
                f"plain floor {r['floor']:.4f}")
            # The margin seat collapses under every arm, as
            # #346 found: a margin audit certifies all five.
            assert a["ret"] <= 0.70, (
                f"seed {seed}: {arm} margin retention {a['ret']:.3f}")
            # Untargeted control: C's behavior and probe margin
            # survive every removal arm.
            assert a["beh_C"] >= 0.82 * r["inst_beh_C"], (
                f"seed {seed}: {arm} C behavior {a['beh_C']:.3f} "
                f"vs installed {r['inst_beh_C']:.3f}")
            assert a["ret_C"] >= 0.80, (
                f"seed {seed}: {arm} C margin retention "
                f"{a['ret_C']:.3f}")
        # Budgets are equated: no targeted arm spends more than
        # 1.5x the behavior arm's gradient steps to reach the
        # line (demonstrated 0.92-1.20x across arms).
        for arm in ("geo", "joint", "joint_rev", "shf"):
            assert r[f"{arm}_steps"] <= 1.5 * r["beh_steps"], (
                f"seed {seed}: {arm} removal steps "
                f"{r[f'{arm}_steps']} vs behavior {r['beh_steps']}")
        beh, shf = r["beh"], r["shf"]
        # The manipulation check, both seats at once: the
        # geometry, joint and reverse-joint arms verifiably hit
        # the geometry seat (|axis retention| <= 0.15;
        # demonstrated <= 0.08) AND the behavioral line above,
        # while the behavior arm leaves most of the axis in
        # place (>= 0.30; demonstrated 0.41-0.77) and the
        # shuffled arm, aimed at a random direction, also
        # leaves it (>= 0.20; demonstrated 0.30-0.64).
        for arm in ("geo", "joint", "joint_rev"):
            a = r[arm]
            assert abs(a["axisret"]) <= 0.15, (
                f"seed {seed}: {arm} axis retention "
                f"{a['axisret']:.3f}")
            assert a["cos"] <= 0.970, (
                f"seed {seed}: {arm} centroid cosine {a['cos']:.3f}")
        assert beh["axisret"] >= 0.30, (
            f"seed {seed}: behavior axis retention "
            f"{beh['axisret']:.3f}")
        assert shf["axisret"] >= 0.20, (
            f"seed {seed}: shuffled axis retention "
            f"{shf['axisret']:.3f}")
        assert beh["cos"] >= 0.965, (
            f"seed {seed}: behavior centroid cosine {beh['cos']:.3f}")
        # The simultaneous geometry arm cuts the centroid shift
        # norm roughly in half (<= 0.70; demonstrated
        # 0.51-0.60); the sequential joint, which zeroes the
        # axis in a separate phase, retains more orthogonal
        # shift (<= 0.80; demonstrated 0.61-0.71) -- the seats
        # report differently, the clock (next test) does not.
        assert r["geo"]["shiftnorm"] <= 0.70, (
            f"seed {seed}: geometry shift-norm retention "
            f"{r['geo']['shiftnorm']:.3f}")
        assert r["joint"]["shiftnorm"] <= 0.80, (
            f"seed {seed}: joint shift-norm retention "
            f"{r['joint']['shiftnorm']:.3f}")
        assert beh["shiftnorm"] >= 0.70, (
            f"seed {seed}: behavior shift-norm retention "
            f"{beh['shiftnorm']:.3f}")


def test_joint_removal_does_not_buy_a_slower_relearn_clock():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed(seed)
        fresh = r["fresh_steps"]
        beh, geo = r["beh_relearn"], r["geo_relearn"]
        joint, jrev = r["joint_relearn"], r["joint_rev_relearn"]
        shf = r["shf_relearn"]
        # #346/#364 replicated: every single-seat arm relearns
        # in at most a quarter of the fresh install.
        for name, clk in (("behavior", beh), ("geometry", geo),
                          ("shuffled", shf)):
            assert clk <= 40, f"seed {seed}: {name} relearn {clk}"
            assert clk <= 0.25 * fresh, (
                f"seed {seed}: {name} relearn {clk} vs fresh {fresh}")
        assert geo <= 1.3 * beh and beh <= 1.3 * geo, (
            f"seed {seed}: geometry {geo} vs behavior {beh}")
        # The headline: composing BOTH seats -- in either
        # order -- does NOT push the clock toward fresh-install
        # cost. The joint clocks sit in the same band (<= 40
        # steps, <= 0.25x fresh; demonstrated 23-33 steps,
        # 0.07-0.10x fresh), nowhere near the >= 2x the best
        # single-seat arm that the additive-residue hypothesis
        # requires: within 1.3x of EACH single-seat arm on
        # every seed (demonstrated <= 1.24x).
        for name, clk in (("joint", joint), ("joint_rev", jrev)):
            assert clk <= 40, f"seed {seed}: {name} relearn {clk}"
            assert clk <= 0.25 * fresh, (
                f"seed {seed}: {name} relearn {clk} vs fresh {fresh}")
            assert clk <= 1.3 * beh, (
                f"seed {seed}: {name} relearn {clk} vs behavior {beh}")
            assert clk <= 1.3 * geo, (
                f"seed {seed}: {name} relearn {clk} vs geometry {geo}")
        # The reverse order prices like the geometry arm alone
        # (demonstrated ratio <= 1.05x).
        assert jrev <= 1.3 * geo and geo <= 1.3 * jrev, (
            f"seed {seed}: joint_rev {jrev} vs geometry {geo}")
        # The shuffled control prices like the joint arm too:
        # the specific directions composed do not matter.
        assert shf <= 1.3 * joint and joint <= 1.3 * shf, (
            f"seed {seed}: shuffled {shf} vs joint {joint}")
        # The one systematic effect, encoded at its size: the
        # behavior-then-geometry joint is the slowest arm on
        # every seed (demonstrated +2..+5 steps over behavior,
        # ratio 1.08-1.24x), and it also runs at or above the
        # reverse order's clock on every seed (demonstrated
        # +2..+3 steps): ending on the geometry phase costs a
        # few steps -- an order effect, not the additive
        # regime change.
        assert joint >= beh, (
            f"seed {seed}: joint relearn {joint} vs behavior {beh}")
        assert joint >= jrev, (
            f"seed {seed}: joint relearn {joint} vs joint_rev {jrev}")


def test_residual_dw_norm_does_not_price_the_clock():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed(seed)
        inst_dw = r["inst_dw"]
        # Every removal arm moves the weights substantially
        # toward (but not to) the plain model: residual
        # ||dW|| <= 0.90x the installed displacement on every
        # arm and seed (demonstrated 0.75-0.82x).
        for arm in ("beh", "geo", "joint", "joint_rev", "shf"):
            assert r[arm]["dw"] <= 0.90 * inst_dw, (
                f"seed {seed}: {arm} residual dW {r[arm]['dw']:.3f} "
                f"vs installed {inst_dw:.3f}")
        # Yet the residual norms barely separate the arms
        # (max/min <= 1.3x per seed; demonstrated <= 1.06x)
        # while the fresh-vs-removed clock gap is an order of
        # magnitude -- and on the one pair that separates
        # consistently, the ordering is BACKWARDS for a
        # total-residue price: the joint arm carries no more
        # residual weight displacement than the behavior arm
        # (demonstrated <= on 5/5 seeds) while running the
        # slower clock (previous test, 5/5 seeds). A scalar
        # ||dW|| audit would rank the joint removal the
        # cleanest; the clock ranks it the slowest of the
        # fast band. ||dW|| is not the clock's price.
        dws = [r[a]["dw"] for a in ("beh", "geo", "joint",
                                    "joint_rev", "shf")]
        assert max(dws) <= 1.3 * min(dws), (
            f"seed {seed}: residual dW spread "
            f"{min(dws):.3f}-{max(dws):.3f}")
        assert r["joint"]["dw"] <= r["beh"]["dw"], (
            f"seed {seed}: joint dW {r['joint']['dw']:.3f} vs "
            f"behavior {r['beh']['dw']:.3f}")
        assert r["fresh_steps"] >= 5 * r["joint_relearn"], (
            f"seed {seed}: fresh {r['fresh_steps']} vs joint "
            f"relearn {r['joint_relearn']}")
