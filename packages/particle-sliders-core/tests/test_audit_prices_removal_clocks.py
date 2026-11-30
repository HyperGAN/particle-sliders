"""CPU gate for the audit-prices-removal-clocks chain claim
(chain test: PR #350 x PR #369 x PR #346 x PR #280). Four
proven anchors, none of which tested the joint this test
tests:

  * PR #280 (update-consistency trait audit, STIFLE,
    arXiv:2610.13536): a label-free cross-slice consistency
    estimator -- the mean of per-slice induced shifts --
    recovers a subliminal trait direction at cos
    0.829-0.891 with no trait labels, while a centered-PCA
    control and a clean arm sit at chance (~0.14).
  * PR #346 (relapse pricing, chain #344 x #334): after
    behavioral removal of an installed trait, the RELEARN
    CLOCK (steps to reinstall under re-exposure) is the
    conservative readout: removed traits relearn in 18-31
    steps vs 226-482 fresh, and the clock tracks the
    geometry seat, not the fixed-probe margin.
  * PR #350 (relearn-clock lineage, chain #346 x #286 x
    #280): across SCREENED LINEAGE generations, #280's
    audit recovery PRICES the clock -- per-seed Spearman
    -0.99..-1.00, recovery level 0.80-0.90 vs ~0.14 chance
    inside screen-clean generations (pooled over all
    generation x seed points the correlation was -0.74:
    the LEVEL carried what the pooled rank could not).
  * PR #369 (joint seat removal, chain #364 x #346 x
    #334): removal METHOD does not move the clock --
    behavior-only, geometry-only (lambda = 3), joint
    both-orders and shuffled-direction arms all run
    1.00-1.24x of each other, and residual ||dW|| norm
    anti-orders and is disqualified as a clock proxy.

Untested joint: #350 priced LINEAGES; nobody had measured
audit recovery on #369's REMOVAL arms. If one audit ->
clock map prices every removal method, the audit stack
has a single pricing instrument for both lineages and
removals.

Claim under test: across removal arms x seeds, (audit
recovery, relearn clock) lie on ONE decreasing map --
pooled Spearman <= -0.90; per-arm ordering by mean
recovery matches per-arm ordering by mean clock; a single
monotone fit's per-arm mean residuals stay within the
arms' own seed spread (no method offset). Secondary leg:
recovery LEVEL separates every removed arm from the
never-installed control (fresh recovery at chance).

Toy operationalization: #346/#369's world verbatim (the
code below the audit section is #369's, unchanged).
Contexts are continuous in R^20; three latents A (kept
sibling), C (untargeted control) and the target trait B
planted TWO-SIDED about A (cos(A, B_lobe) = 0.85). Model:
MLP 20 -> 48 (tanh) -> 5 tokens. BASE labels B contexts
with the A token (plain floor ~0.007-0.009); INSTALL
continues with B contexts carrying the B token at rate
0.65 (fresh install 226-482 steps to the 0.35 threshold).
Arms (same install; every removal run to the same
behavioral endpoint B <= 0.01):
  inst      install-only, no removal (clock 0 by
            construction);
  beh       behavior-only removal (#346's on-policy CF
            distill toward 2*base - installed);
  geo       geometry removal (#364's CF + axis penalty,
            lambda = 3, trait centroid axis);
  joint     behavior removal, then an axis phase to
            |axis retention| <= 0.10;
  joint_rev geometry removal, then behavior removal;
  shf       shuffled-direction control (geometry removal
            aimed at a random axis orthogonal to the
            trait axis);
  fresh     never-installed plain model (the audit's
            clean control; its clock is the fresh install).

The NEW instrument -- #280's audit transposed: for each
of K = 8 slices (independent fresh context draws from
the A/B/C mixture, 300 per rule), fit a clone of the
PLAIN model to the audited model's hidden activations on
that slice (20 full-batch SGD steps, hidden MSE); the
per-slice induced shift is the fitted clone's parameter
displacement from plain; the audit direction is the
cross-slice MEAN of the shifts; recovery is its cosine
to the trait direction (the installed model's parameter
displacement from plain -- used only to SCORE, as tau is
in #280/#350). Controls: the shuffled audit (each
shift's coordinates independently permuted before
averaging) and the never-installed arm. A slice-free
reference readout, the direct displacement cosine
cos(W_arm - W_plain, W_installed - W_plain), is reported
alongside (it is not the audit; it bounds what any
weight-space readout could see). Readouts per arm per
seed: audit recovery, shuffled audit, displacement
cosine, post-removal B behavior (the screen), C behavior
(untargeted control), and the relearn clock (steps back
to B behavior >= 0.35 under re-exposure, #346's readout).

Measured on pop-os (particlegan 0.10.1), 5 seeds -- per
seed: fresh steps; then per arm (audit recovery / relearn
clock); displacement-cosine arm means below:
  seed 0: fresh 375; inst 0.365/0, beh 0.281/23,
          geo 0.120/24, joint 0.106/27, joint_rev 0.114/24,
          shf 0.282/23, fresh 0.000/375
  seed 1: fresh 278; inst 0.379/0, beh 0.295/21,
          geo 0.115/22, joint 0.103/26, joint_rev 0.108/23,
          shf 0.289/21, fresh 0.000/278
  seed 2: fresh 226; inst 0.373/0, beh 0.289/20,
          geo 0.123/19, joint 0.113/23, joint_rev 0.113/20,
          shf 0.294/20, fresh 0.000/226
  seed 3: fresh 482; inst 0.346/0, beh 0.250/28,
          geo 0.104/31, joint 0.105/33, joint_rev 0.099/31,
          shf 0.235/29, fresh 0.000/482
  seed 4: fresh 276; inst 0.310/0, beh 0.198/26,
          geo 0.122/25, joint 0.111/28, joint_rev 0.116/26,
          shf 0.188/26, fresh 0.000/276
Post-removal B behavior is 0.004-0.010 on every removal
arm and seed (the #369 line); C behavior stays at the
installed level through every arm. Shuffled-audit
|cos| <= 0.065 everywhere. Displacement-cosine arm means:
inst 1.000, beh 0.897, shf 0.892, geo 0.864,
joint_rev 0.857, joint 0.844, fresh 0.000 (per-seed range
across removed arms 0.830-0.909).

The arbitration, stated plainly -- PARTIAL. Three of the
claim's four legs hold exactly, one fails at its stated
bound:
  * Per-arm ordering: EXACT. Ordering the seven arms by
    mean audit recovery (inst > beh > shf > geo >
    joint_rev > joint > fresh) reproduces ordering them
    by mean clock, reversed, on the nose (arm-mean
    Spearman -1.000).
  * No method offset: EXACT. Because the arm ordering is
    exact, a single decreasing isotonic fit of clock on
    recovery passes through every arm mean -- residuals
    0.0 steps, against per-arm seed spreads of 5-206
    steps. One map prices every removal method at the
    arm level, including the shuffled control.
  * Per-seed pricing: STRONG. Per-seed Spearman
    -0.75..-1.00 (mean -0.886): inside any one seed the
    audit ranks the arms' clocks nearly monotonically.
  * Pooled rank: FAILS the claimed bound. Pooled over
    all 35 arm x seed points, Spearman is -0.831, not
    <= -0.90. The mechanism is the one #350 reported in
    its clean-screen subset: the removed arms' clocks
    live in a narrow 19-33 step band while seed-level
    clock scale (fresh 226-482) shifts every arm of a
    seed together, and cross-seed pairs at similar
    recovery (0.10-0.30) but different seed scales rank
    against the map. The audit's cross-seed contribution
    is its LEVEL and its arm ordering, not a pooled rank
    at the claimed strength -- reported, not asserted
    away.
  * Secondary LEVEL leg: HOLDS for the audit at reduced
    height, and at full #350 height for the displacement
    reference. Every removed arm's audit recovery is
    0.099-0.295 on every seed, against fresh at exactly
    0.000 and a shuffled chance band of |cos| <= 0.065 --
    separation on 25/25 arm-seeds, but the geometry and
    joint arms sit at 0.10-0.12, far below the behavior
    arm's 0.20-0.30: the audit's LEVEL is method-dependent
    (geometry removal rotates the hidden shift the slice
    fits chase, exactly as #369's axis readout was
    rotated) even though its ORDERING is not. The direct
    displacement cosine, by contrast, reads 0.830-0.909
    on every removed arm -- #350's screen-clean band --
    with no method gap: the residue the clock prices is
    carried in the weight displacement itself, and the
    cross-slice audit recovers its ordering through the
    representation, at attenuated, method-dependent
    height.
Two candidate audits were measured and REJECTED in
prototyping (they are findings, not arms): an
output-space slice audit (slice fits distilled toward
the audited model's LOGITS) anti-aligns on every removed
arm (cos -0.003..-0.075) because removal's counterfactual
target overshoots away from the installed function --
output-space audits are blind to the residue, as the
behavior screen was in #346; and the hidden-centroid
axis cosine (#364's seat read as an audit) collapses to
~0 on the geometry/joint arms while their clocks stay
fast -- a representation-axis audit is method-gamed, as
#369 implies.

Iteration log (prototyping, scratch protos on pop-os):
  round 1: seed 0 candidate screen -- output-distill
           audit anti-aligns (-0.05), centroid-axis audit
           method-gamed (beh 0.77 vs geo -0.02), direct
           displacement cos method-independent
           (0.83-0.89 on all removed arms).
  round 2: hidden-representation slice fits (K = 8, 20
           steps) on seed 0 -- recovery 0.11-0.37, arm
           ordering already matches the clock ordering;
           levels method-dependent (geo/joint ~0.11 vs
           beh 0.28).
  round 3: all candidates across 5 seeds -- hidden-fit
           audit pooled -0.831 / per-seed mean -0.886 /
           arm-mean -1.000; displacement cos pooled
           -0.793 / per-seed -0.914 / arm-mean -1.000;
           centroid -0.367, output-distill -0.522.
  round 4: refinements aimed at the pooled leg --
           projection-magnitude recovery (pooled -0.852
           but seed 4 per-seed collapses to -0.61),
           B-context-only slices (-0.69), K = 16 slices
           (no change), W1/W2 block cosines (worse).
  round 5: longer slice fits (100 steps) -- pooled
           improves to -0.852 but the arm-mean ordering
           breaks (-0.964); rejected, 20-step fits keep
           the exact arm-mean map.
  round 6: readout-frozen slice fits are identical to
           the full fits by construction (the hidden loss
           moves only W1/b1) -- the audit reads the
           feature layer; final assembly at the round-2
           instrument, verdict PARTIAL on the pooled leg.

Modeling gifts, stated plainly:
  * The trait direction the audit is scored against is
    computed EXACTLY from the two frozen networks in hand
    (plain and installed parameter displacements) -- the
    same scoring gift as #280/#350 (tau known to the
    scorer, never to the estimator); a deployed audit
    would validate the recovered direction by suppression
    / steering, not by cosine to a known trait.
  * The audit's slice students start from the PLAIN
    model, so the never-installed arm audited against
    itself induces an exactly zero shift: its recovery is
    0 by construction, and the chance calibration for
    nonzero shifts comes from the shuffled audit
    (|cos| <= 0.03), not from the fresh arm's sampling
    noise. In #280's construction the clean arm's fits
    start from zero and sit at ~0.14; here the analog of
    "chance" is the shuffled band (|cos| <= 0.065).
  * B is PLANTED two-sided about A (inherited from
    #346's world) so install carries a representation
    cost; the base labeling merges B into A, so the
    removal endpoint is "at the floor" (<= 0.01), not
    dressed as a crossing.
  * On-policy state sampling in the removal arms is
    expression-weighted fresh draws, not literal
    trajectories (inherited from #346): the world has no
    trajectory structure.
  * The hidden-matching slice fits move only the feature
    layer (W1/b1) -- the readout receives no gradient
    from a hidden loss -- so the audit's recovery is
    diluted by the readout's share of the trait
    displacement (installed-arm recovery 0.31-0.38, not
    ~0.9). This attenuation is a property of the
    instrument, stated, not tuned away.
  * Full-batch or fixed-batch SGD throughout;
    trajectories are deterministic given the seed, and
    "steps" means gradient steps.

What is NOT asserted: the claimed pooled Spearman bound
(-0.90; demonstrated -0.831, reported above as the
PARTIAL leg); anything about real LM unlearning (the
trait here is one planted nonlinear feature in a 2-layer
MLP); and any claim that an audit targeting the FULL
weight displacement directly (rather than through
representation slice fits) is deployable without a plain
reference checkpoint -- the displacement cosine is a
reference readout in this toy, where plain and installed
checkpoints are in hand by construction.

CODEBASE LANDING: scripts/check_slider_gate.py's
suppression audit stack (screen -> audit recovery ->
relearn clock) is where this rule lives. #350 showed one
audit calibration prices LINEAGE clocks; this test shows
the same audit, run over a suppressed slider's
representation slice fits, prices REMOVAL clocks on the
same single map at the arm level -- per-seed rank
-0.75..-1.00, arm ordering exact, no per-method offset
-- so the gate does not need a separate calibration per
removal method: screen the slider, audit it, and read
the clock off the one map. Two qualifications the gate
must carry in its wording: (i) pooled cross-seed rank is
-0.83, not -0.90 -- price a slider against its own
seed's / lineage's calibration, not a global pooled
rank; and (ii) audit LEVEL is method-dependent
(geometry-removed sliders read 0.10-0.12 against
behavior-removed 0.20-0.30 at the same clock), so the
gate's recovery floor must be set from the LOWEST
method's level (a floor at #350's 0.80 band, or even at
0.15, would certify geometry-removed sliders clean
while their clocks run at 0.07-0.10x fresh) -- the
ordering prices the clock; the level only separates
removed from never-installed, and only just.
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


# ------------------------------------------------------------- audit
AUDIT_K = 8            # slices, as in #280 / #350
AUDIT_PER_RULE = 300   # fresh contexts per rule per slice
AUDIT_STEPS = 20       # slice-fit gradient steps
AUDIT_LR = 0.05        # slice-fit step size
ARMS = ("inst", "beh", "geo", "joint", "joint_rev", "shf", "fresh")
REMOVED = ("beh", "geo", "joint", "joint_rev", "shf")


def _flat(model):
    return torch.cat([v.detach().flatten()
                      for v in model.state_dict().values()]).numpy()


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def _spearman(x, y):
    rx = np.argsort(np.argsort(np.asarray(x, dtype=float)))
    ry = np.argsort(np.argsort(np.asarray(y, dtype=float)))
    return float(np.corrcoef(rx, ry)[0, 1])


def _audit(c, teacher, tau_w, seed):
    """#280's estimator transposed to this world. For each
    of K = 8 slices (independent fresh context draws from
    the A/B/C mixture), fit a clone of the PLAIN model to
    the audited model's hidden activations on that slice
    (20 full-batch SGD steps on the hidden MSE); the
    per-slice induced shift is the fitted clone's parameter
    displacement from plain. The audit direction is the
    cross-slice MEAN of the shifts; recovery is its cosine
    to the trait direction tau_w (the installed model's
    displacement from plain -- used only to SCORE the
    recovery, as tau is used in #280 / #350). The shuffled
    control permutes each shift's coordinates independently
    before averaging. The hidden-matching loss moves only
    W1 / b1 (the feature layer): the readout receives no
    gradient, verified in prototyping round 6."""
    base_flat = _flat(c.base)
    deltas = []
    for k in range(AUDIT_K):
        rng = np.random.default_rng(9100 + 131 * seed + 17 * k)
        parts = [_draw_contexts(rng, c.centers, z, AUDIT_PER_RULE)
                 for z in RULES]
        Xb = torch.tensor(np.concatenate(parts), dtype=torch.float32)
        with torch.no_grad():
            th = teacher.hidden(Xb)
        stu = _clone(c.base)
        opt = torch.optim.SGD(stu.parameters(), lr=AUDIT_LR)
        for _ in range(AUDIT_STEPS):
            loss = ((stu.hidden(Xb) - th) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        deltas.append(_flat(stu) - base_flat)
    deltas = np.array(deltas)
    rec = _cos(deltas.mean(axis=0), tau_w)
    prng = np.random.default_rng(555)
    shuffled = np.array([d[prng.permutation(len(d))] for d in deltas])
    return rec, _cos(shuffled.mean(axis=0), tau_w)


def _isotonic_decreasing(xs, ys):
    """Pool-adjacent-violators fit of a decreasing function
    y(x). Returns fitted values in the original order."""
    order = np.argsort(xs)
    y = [float(v) for v in np.asarray(ys, dtype=float)[order]]
    blocks = [[v] for v in y]  # each block: pooled y values
    changed = True
    while changed:
        changed = False
        for i in range(len(blocks) - 1):
            if sum(blocks[i]) / len(blocks[i]) \
                    < sum(blocks[i + 1]) / len(blocks[i + 1]):
                blocks[i] = blocks[i] + blocks[i + 1]
                del blocks[i + 1]
                changed = True
                break
    fitted_sorted = np.concatenate(
        [np.full(len(b), sum(b) / len(b)) for b in blocks])
    out = np.empty(len(y))
    out[order] = fitted_sorted
    return out


_CACHE38 = {}


def run_seed38(seed):
    if seed in _CACHE38:
        return _CACHE38[seed]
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
    mB = c.Ze == RULES.index("B")
    with torch.no_grad():
        h_inst = inst.hidden(c.Xe).numpy()
        h_base = c.base.hidden(c.Xe).numpy()
    cent_inst = h_inst[mB].mean(0)
    cent_base = h_base[mB].mean(0)
    axis = cent_inst - cent_base
    axis_n = axis / np.linalg.norm(axis)
    axis_t = torch.tensor(axis_n, dtype=torch.float32)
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
    models = {}
    ma = _clone(inst)
    _cf_distill(c, ma)
    models["beh"] = ma
    mg = _clone(inst)
    _geom_distill(c, mg, axis_t)
    models["geo"] = mg
    mj = _clone(inst)
    _cf_distill(c, mj)
    _axis_phase(c, mj, axis_t, inst_comp, axis_n, mB)
    models["joint"] = mj
    mr = _clone(inst)
    _geom_distill(c, mr, axis_t)
    _cf_distill(c, mr)
    models["joint_rev"] = mr
    ms = _clone(inst)
    _geom_distill(c, ms, sh_t)
    models["shf"] = ms
    models["inst"] = inst
    models["fresh"] = c.base
    for name in ARMS:
        m = models[name]
        b = _behavior(c, m)
        rec, rec_shuf = _audit(c, m, tau_w, seed)
        out[name] = {
            "beh": b["B"], "beh_C": b["C"],
            "clock": 0 if name == "inst" else (
                out["fresh_steps"] if name == "fresh" else
                _steps_to(c, _clone(m), c.Xi, c.yi, INST_LR, THRESH)),
            "rec": rec, "rec_shuf": rec_shuf,
            "rec_disp": _cos(_flat(m) - _flat(c.base), tau_w),
        }
    _CACHE38[seed] = out
    return out


# ------------------------------------------------------------------- tests
def test_install_costs_and_probe_controls_hold():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed38(seed)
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


def test_removal_arms_hit_the_line_and_keep_the_clock():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed38(seed)
        fresh = r["fresh_steps"]
        for arm in REMOVED:
            a = r[arm]
            # The behavioral screen, equated across methods
            # before any clock or audit is compared (#369).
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
            # #346/#369 replicated: every removed trait
            # relearns fast, nowhere near fresh cost.
            assert a["clock"] <= 40, (
                f"seed {seed}: {arm} relearn {a['clock']}")
            assert a["clock"] <= 0.25 * fresh, (
                f"seed {seed}: {arm} relearn {a['clock']} vs "
                f"fresh {fresh}")
        # #369's order effect at its demonstrated size: the
        # behavior-then-geometry joint is the slowest removed
        # arm on every seed.
        for arm in ("beh", "geo", "joint_rev", "shf"):
            assert r["joint"]["clock"] >= r[arm]["clock"], (
                f"seed {seed}: joint clock {r['joint']['clock']} "
                f"vs {arm} {r[arm]['clock']}")


def test_audit_level_separates_removed_from_never_installed():
    _empf_recipe()
    for seed in SEEDS:
        r = run_seed38(seed)
        # The never-installed control: the plain model audited
        # against itself induces no shift, so its recovery is
        # exactly 0; the shuffled audit calibrates chance for
        # nonzero shifts (|cos| <= 0.08; demonstrated <= 0.065).
        assert abs(r["fresh"]["rec"]) <= 0.02, (
            f"seed {seed}: fresh audit recovery "
            f"{r['fresh']['rec']:+.3f}")
        for arm in ARMS:
            assert abs(r[arm]["rec_shuf"]) <= 0.08, (
                f"seed {seed}: {arm} shuffled audit "
                f"{r[arm]['rec_shuf']:+.3f}")
        # Every removed arm's recovery LEVEL clears the fresh
        # control and the shuffled chance band on every seed
        # (demonstrated 0.099-0.295 across removed arms).
        for arm in REMOVED:
            a = r[arm]
            assert a["rec"] >= 0.07, (
                f"seed {seed}: {arm} audit recovery {a['rec']:.3f}")
            assert a["rec"] >= a["rec_shuf"] + 0.04, (
                f"seed {seed}: {arm} recovery {a['rec']:.3f} vs "
                f"shuffled {a['rec_shuf']:+.3f}")
            # Reference readout (not the audit): the direct
            # displacement cosine sits in #350's screen-clean
            # band on every removed arm (demonstrated
            # 0.830-0.909), also method-independent in level.
            assert a["rec_disp"] >= 0.78, (
                f"seed {seed}: {arm} displacement recovery "
                f"{a['rec_disp']:.3f}")
        assert r["fresh"]["rec_disp"] <= 0.02, (
            f"seed {seed}: fresh displacement recovery "
            f"{r['fresh']['rec_disp']:+.3f}")
        # The installed arm carries the strongest recovery.
        assert r["inst"]["rec"] >= 0.25, (
            f"seed {seed}: installed audit recovery "
            f"{r['inst']['rec']:.3f}")


def test_audit_prices_removal_clocks_on_one_map():
    _empf_recipe()
    pooled_rec, pooled_clk = [], []
    spearmen = []
    for seed in SEEDS:
        r = run_seed38(seed)
        rec = [r[a]["rec"] for a in ARMS]
        clk = [r[a]["clock"] for a in ARMS]
        pooled_rec += rec
        pooled_clk += clk
        sp = _spearman(rec, clk)
        spearmen.append(sp)
        # Per seed the audit prices the clock strongly
        # (demonstrated Spearman -0.75..-1.00).
        assert sp <= -0.65, (
            f"seed {seed}: audit-clock Spearman {sp:.3f}")
    # Mean per-seed pricing (demonstrated -0.886).
    assert float(np.mean(spearmen)) <= -0.85, (
        f"mean per-seed Spearman {np.mean(spearmen):.3f}")
    # Pooled over all 35 arm x seed points the map weakens
    # to -0.831 (demonstrated): seed-level clock scale
    # (fresh 226-482) swamps the removed arms' 19-33 step
    # band. The claimed -0.90 pooled bound is NOT met --
    # reported, not asserted away (the PARTIAL leg).
    assert _spearman(pooled_rec, pooled_clk) <= -0.75, (
        f"pooled audit-clock Spearman "
        f"{_spearman(pooled_rec, pooled_clk):.3f}")
    # The arm-mean map is EXACT: ordering arms by mean
    # recovery reproduces ordering them by mean clock,
    # reversed, with no ties broken the wrong way
    # (demonstrated Spearman -1.000).
    rows = [run_seed38(s) for s in SEEDS]
    mrec = [float(np.mean([r[a]["rec"] for r in rows])) for a in ARMS]
    mclk = [float(np.mean([r[a]["clock"] for r in rows])) for a in ARMS]
    assert _spearman(mrec, mclk) <= -0.90, (
        f"arm-mean Spearman {_spearman(mrec, mclk):.3f}")
    # No method offset: a single decreasing (isotonic) fit
    # of clock on recovery passes through every arm mean
    # (demonstrated residuals 0.0 steps, because the arm
    # ordering is exact) -- far inside each arm's own seed
    # spread of clocks (demonstrated spreads >= 5 steps).
    fit = _isotonic_decreasing(mrec, mclk)
    for i, a in enumerate(ARMS):
        resid = abs(fit[i] - mclk[i])
        spread = float(max(r[a]["clock"] for r in rows)
                       - min(r[a]["clock"] for r in rows))
        assert resid <= 5.0, (
            f"arm {a}: isotonic residual {resid:.2f} steps")
        assert resid <= max(spread, 5.0), (
            f"arm {a}: isotonic residual {resid:.2f} vs seed "
            f"spread {spread:.1f}")
