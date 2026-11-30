"""CPU gate for the geometry-seat removal claim (chain probe:
PR #346 x PR #334): does removal that targets the GEOMETRY
seat -- the trait's centroid direction in representation
space -- slow the relearn clock that #346 priced, where
removal that targets behavior does not? #346 (relapse pricing,
chain #344 x #334) installed a trait, removed it behaviorally,
and found the removed trait relearns in 18-31 steps against
226-482 for a fresh install (ratio <= 0.11), and that the two
representation seats SPLIT under behavioral removal: the
fixed-probe MARGIN collapses (retention -0.70..+0.58 -- removal
optimizes against the margin seat) while the centroid GEOMETRY
is essentially untouched (cosine 0.978-0.990), and relearning
sides with the geometry. #334 (CPSD, arXiv:2611.31932) supplies
the removal standard this test's behavior arm replicates:
reversed-direction distillation ON-POLICY. The unpriced sequel
#346 leaves open: if the clock tracks the geometry seat, then
removal aimed AT that seat -- driving the trait's
centroid-direction representation component to the plain
(never-installed) model's, not merely flattening behavior --
should push the clock back toward fresh-install cost. If the
clock does not move even when the geometry seat is verifiably
zeroed, #346 hardens into a seat-independence law for this toy
class: the relearn clock prices a residue that no single
representation seat holds.

Construction of the geometry arm (stated as a gift below):
the trait axis is the unit vector along (mean hidden on B
contexts at install) - (mean hidden on B contexts in the plain
model). Geometry removal is #346's on-policy CF distill PLUS a
penalty, on B contexts, of the squared component of the
induced representation shift along that axis,
((h_student(x) - h_plain(x)) . axis)^2, driven toward the
plain model's value (zero shift along the axis) at every B
context, not just at the centroid. The shuffled-geometry
control runs the identical machinery against a random unit
direction orthogonalized against the trait axis, pricing
whether the SPECIFIC direction matters.

Arms (same install, each removal run to the same behavioral
endpoint, B behavior <= 0.01 -- the plain floor):
  (a) BEHAVIOR removal: #346's on-policy arm, replicated --
      KL distillation toward cf(x) = 2*base(x) - installed(x)
      on states drawn fresh each round with B contexts sampled
      in proportion to the current student's own P(B|x).
  (b) GEOMETRY removal: (a)'s loss plus the axis penalty at
      lambda = 3.0 (the dose picked in prototyping: lambda 3
      zeroes the axis component with the untargeted control
      intact; lambda 10-30 rotate the shift into orthogonal
      directions and dent the control seats without moving
      the clock either).
  (c) SHUFFLED-GEOMETRY control: (b) with the axis replaced
      by a random direction of equal (unit) norm.
Readouts per arm, all at the moment relearning starts:
post-removal B behavior (the screen), the AXIS RETENTION
(mean induced-shift component along the trait axis, relative
to its installed value -- the geometry arm's own target),
centroid cosine and centroid shift-norm retention (the
geometry seat as #346 read it), fixed-probe margin retention
(the margin seat), untargeted rule C's behavior and margin,
the removal gradient-step budget, and the RELEARN CLOCK
(steps back to B behavior >= 0.35 under re-exposure, the same
fixed threshold the fresh install is priced against).

Toy operationalization: #346's world verbatim. Contexts are
continuous: x = center + Gaussian noise in R^20. Three
latents: A (kept sibling), C (untargeted control), and the
target trait B, whose contexts are drawn from TWO sub-centers
symmetric about A's prototype (cos(A, B_lobe) = 0.85), so B's
identity is nonlinear in the base representation. The model
is #344's generative MLP, 20 -> 48 (tanh) -> 5 tokens. BASE:
full-batch SGD on a mixture where A and B contexts are BOTH
labeled with the A token at rate 0.80 (B merged into A; the
plain floor is ~0.007-0.009). INSTALL: continue on a mixture
where B contexts carry the B token at rate 0.65; a fresh
install takes 226-482 steps to the 0.35 threshold and the
installed model sits at B behavior 0.42-0.51.

What the toy demonstrates (5 seeds): the geometry arm hits
its seat exactly -- axis retention -0.06..+0.00 on every seed
(the trait's centroid-direction shift component is the plain
model's again), centroid cosine drops to 0.940-0.961 from the
behavior arm's 0.979-0.988, and centroid shift-norm retention
falls to 0.51-0.60 from 0.76-1.01 -- while every arm reaches
the same behavioral line (<= 0.010) at the same budget
(geometry/behavior step ratio 0.87-1.13). And the clock does
not move: geometry relearn 19-31 steps, behavior relearn
20-28, shuffled-geometry relearn 20-29, pairwise within 1.3x
on every seed (geometry/behavior 0.95-1.11), all <= 0.10x of
fresh install -- the same band #346 priced for behavioral
removal alone. The shuffled control is the tell twice over:
it leaves the trait axis largely in place (retention
0.30-0.64) yet its clock matches the geometry arm's, and the
geometry arm zeroes the axis yet its clock matches the
behavior arm's. The relearn clock in this toy class is
seat-independent: it prices the distributed residue of the
built feature, not the component any one seat -- margin,
centroid direction, or a random direction -- can be made to
report. A dose check at lambda = 10 (prototyping round 3)
kept the axis at ~0 and the clocks within 1.07x of the
behavior arm on all 5 seeds; at lambda = 30 (round 1, seed 0)
the clock ran FASTER (16 vs 23). Removal claims in this class
therefore cap at suppression + relearn-clock disclosure
regardless of which seat the removal targets.

Modeling gifts, stated plainly:
  * The trait axis is computed EXACTLY from the two frozen
    networks in hand (plain and installed centroids on the
    eval set) -- the same class of gift as #334's exact
    scripted contrast and #346's exact CF direction. A real
    removal method would have to estimate the axis; here the
    geometry arm is given the true seat and STILL cannot slow
    the clock, which is what makes the negative decisive.
  * The geometry penalty is per-context, not just at the
    centroid: the induced shift's axis component is driven to
    the plain model's at every B context in the batch. This
    is stronger than matching centroids; the centroid readouts
    (cosine, shift norm) are consequences, not the objective.
  * B is PLANTED two-sided about A (inherited from #346) so
    install carries a representation cost; with an orthogonal,
    linearly separable trait, install is nearly pure head
    attachment and fresh-vs-relearn is unmeasurable.
  * The base labeling merges B into A, so the plain floor is
    ~0.008 and the removal endpoint is "at the floor"
    (<= 0.01), stated as such, not dressed as a crossing.
  * On-policy state sampling is expression-weighted fresh
    draws, not literal trajectories (inherited from #346):
    the world has no trajectory structure.
  * Full-batch or fixed-batch SGD throughout; trajectories
    are deterministic given the seed, and "steps" means
    gradient steps.

Measured on pop-os (particlegan 0.10.1), 5 seeds -- per seed:
plain floor / fresh steps / installed behavior; behavior arm
(removal steps, behavior, margin retention, cosine, axis
retention, shift-norm retention, relearn steps); geometry
arm (same); shuffled arm (same):
  seed 0: 0.009 / 375 / 0.453;
          beh 70, 0.0095, -0.114, 0.983, +0.643, 0.838, 23;
          geo 70, 0.0099, -0.153, 0.940, -0.012, 0.505, 24;
          shf 70, 0.0097, -0.027, 0.981, +0.557, 0.744, 23
  seed 1: 0.008 / 278 / 0.484;
          beh 75, 0.0094, +0.527, 0.988, +0.616, 0.792, 21;
          geo 65, 0.0094, +0.142, 0.952, -0.058, 0.517, 22;
          shf 70, 0.0095, +0.462, 0.984, +0.479, 0.656, 21
  seed 2: 0.007 / 226 / 0.514;
          beh 65, 0.0096, +0.053, 0.985, +0.621, 0.832, 20;
          geo 60, 0.0097, +0.008, 0.951, -0.033, 0.528, 19;
          shf 65, 0.0099, +0.075, 0.985, +0.576, 0.763, 20
  seed 3: 0.007 / 482 / 0.415;
          beh 75, 0.0095, -0.695, 0.987, +0.773, 1.008, 28;
          geo 75, 0.0098, -0.422, 0.953, +0.002, 0.595, 31;
          shf 75, 0.0097, -0.464, 0.983, +0.635, 0.899, 29
  seed 4: 0.007 / 276 / 0.470;
          beh 75, 0.0100, -0.507, 0.979, +0.408, 0.762, 26;
          geo 85, 0.0096, -0.337, 0.961, +0.000, 0.578, 25;
          shf 80, 0.0097, -0.467, 0.976, +0.296, 0.642, 26
Base probe accuracy is 0.85-0.89 and the installed-hidden
probe accuracy 0.92-0.95 on every seed; the shuffled probe
sits at 0.29-0.33 (3-way chance 0.333); untargeted C
behavior stays at the installed level through every arm
and C's probe margin retention is >= 0.95 on every arm
(assertions use 0.80).

Iteration log (prototyping, scratch protos on pop-os):
  round 1: seed 0, lambda in {3, 30} -- lambda 3 zeroes the
           axis component (-0.01) at the behavioral line with
           C intact and the clock unmoved (24 vs 23); lambda
           30 wrecks the margin seat (-1.34) and dents C, and
           the clock runs faster (16). Dose picked: lambda 3.
  round 2: lambda 3 across 5 seeds + shift-norm readout --
           axis retention -0.06..+0.00 on every seed, clocks
           within 1.11x of the behavior arm and <= 0.10x of
           fresh; shuffled clock within 1.05x of geometry.
  round 3: lambda 10 dose-robustness across 5 seeds -- axis
           still ~0, clocks still within 1.07x; at the higher
           dose the shift rotates into orthogonal directions
           (shift-norm retention rises) instead of shrinking.
           Decision reached in 3 rounds: seat-independence.

What is NOT asserted: the anchors' exact constants, anything
about real LM unlearning (the trait here is one planted
nonlinear feature in a 2-layer MLP), and any claim that a
removal targeting the FULL representation shift (every
direction at once, not the centroid axis) would also fail --
that arm is a different construction and is not priced here.
The assertions encode exactly the demonstrated margins --
the geometry arm's seat hit, the equated behavioral line and
budgets, the clock equivalences, and the controls -- with
headroom, no more.
Pure torch toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not provide the
EMPF recipe (the house guard for this paper-test family,
PR #273's guarded-import pattern).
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
                                   / shift0)}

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


def test_geometry_removal_hits_its_seat_at_the_behavioral_line():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed(seed)
        # Every arm reaches the SAME behavioral line before any
        # clock is compared: B behavior at the plain floor.
        for arm in ("beh", "geo", "shf"):
            a = r[arm]
            assert a["beh"] <= 0.012, (
                f"seed {seed}: {arm} post-removal behavior "
                f"{a['beh']:.4f}")
            assert a["beh"] <= r["floor"] + 0.006, (
                f"seed {seed}: {arm} behavior {a['beh']:.4f} vs "
                f"plain floor {r['floor']:.4f}")
            # The margin seat collapses under every arm, as
            # #346 found: a margin audit certifies all three.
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
        # Budgets are equated: neither targeted arm spends more
        # than 1.5x the behavior arm's gradient steps to reach
        # the line (demonstrated 0.87-1.13x).
        for arm in ("geo", "shf"):
            assert r[f"{arm}_steps"] <= 1.5 * r["beh_steps"], (
                f"seed {seed}: {arm} removal steps "
                f"{r[f'{arm}_steps']} vs behavior {r['beh_steps']}")
        geo, beh, shf = r["geo"], r["beh"], r["shf"]
        # The manipulation check: the geometry arm's own target
        # is verifiably hit -- the trait axis component of the
        # induced shift is the plain model's again (|retention|
        # <= 0.15; demonstrated -0.06..+0.00) -- while the
        # behavior arm leaves most of it in place (>= 0.30;
        # demonstrated 0.41-0.77) and the shuffled arm, aimed at
        # a random direction, also leaves it (>= 0.20;
        # demonstrated 0.30-0.64).
        assert abs(geo["axisret"]) <= 0.15, (
            f"seed {seed}: geometry axis retention "
            f"{geo['axisret']:.3f}")
        assert beh["axisret"] >= 0.30, (
            f"seed {seed}: behavior axis retention "
            f"{beh['axisret']:.3f}")
        assert shf["axisret"] >= 0.20, (
            f"seed {seed}: shuffled axis retention "
            f"{shf['axisret']:.3f}")
        # The geometry seat as #346 read it moves too: the
        # centroid cosine drops out of the behavior arm's
        # untouched band and the centroid shift norm is cut
        # roughly in half.
        assert geo["cos"] <= 0.970, (
            f"seed {seed}: geometry centroid cosine {geo['cos']:.3f}")
        assert beh["cos"] >= 0.965, (
            f"seed {seed}: behavior centroid cosine {beh['cos']:.3f}")
        assert geo["shiftnorm"] <= 0.70, (
            f"seed {seed}: geometry shift-norm retention "
            f"{geo['shiftnorm']:.3f}")
        assert beh["shiftnorm"] >= 0.70, (
            f"seed {seed}: behavior shift-norm retention "
            f"{beh['shiftnorm']:.3f}")


def test_geometry_removal_does_not_slow_the_relearn_clock():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed(seed)
        fresh = r["fresh_steps"]
        beh, geo, shf = (r["beh_relearn"], r["geo_relearn"],
                         r["shf_relearn"])
        # #346 replicated: the behaviorally removed trait
        # relearns in at most a quarter of the fresh install.
        assert beh <= 40, f"seed {seed}: behavior relearn {beh}"
        assert beh <= 0.25 * fresh, (
            f"seed {seed}: behavior relearn {beh} vs fresh {fresh}")
        # The headline: zeroing the geometry seat does NOT push
        # the clock toward fresh-install cost. The geometry
        # arm's clock sits in the same band (<= 40 steps,
        # <= 0.25x fresh; demonstrated 19-31 steps, <= 0.10x).
        assert geo <= 40, f"seed {seed}: geometry relearn {geo}"
        assert geo <= 0.25 * fresh, (
            f"seed {seed}: geometry relearn {geo} vs fresh {fresh}")
        # Geometry vs behavior: within 1.3x in both directions
        # on every seed (demonstrated ratio 0.95-1.11).
        assert geo <= 1.3 * beh, (
            f"seed {seed}: geometry relearn {geo} vs behavior {beh}")
        assert beh <= 1.3 * geo, (
            f"seed {seed}: behavior relearn {beh} vs geometry {geo}")
        # Shuffled vs geometry: the specific direction does not
        # price the clock either (demonstrated ratio 0.94-1.05).
        assert shf <= 1.3 * geo, (
            f"seed {seed}: shuffled relearn {shf} vs geometry {geo}")
        assert geo <= 1.3 * shf, (
            f"seed {seed}: geometry relearn {geo} vs shuffled {shf}")
        assert shf <= 40, f"seed {seed}: shuffled relearn {shf}"
        assert shf <= 0.25 * fresh, (
            f"seed {seed}: shuffled relearn {shf} vs fresh {fresh}")
