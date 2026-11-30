"""CPU gate for the stitch-profile-prices-the-relearn-clock
chain claim (Particle Sliders paper watch cycle 43; chain
probe PR #391 x PR #346):

  * PR #391 (representational inertia, cycle 42): in a
    4-block MLP on the #346 world, a precursor stitch --
    supplying the PRECURSOR's activation after block k
    while the fine-tuned blocks downstream run unchanged
    -- reverts an installed trait with a depth profile:
    reversion 0.46-0.74 at k = 0 rising to 0.95-1.00 at
    k = 2, at task damage <= +0.008, while a shuffled-input
    stitch damages the task by 0.320-0.414 and so never
    counts as clean reversion. The stitch is a probe of
    WHERE an install sits functionally; #391 priced no
    consequence of that location.
  * PR #346 (relapse pricing, chain #344 x #334): after
    behavioral removal, a trait's RELEARN CLOCK (steps to
    reinstall under re-exposure) is the conservative
    residue readout: removed traits relearn in 18-31 steps
    against 226-482 for a fresh install. The clock prices
    HOW MUCH residue removal left; it says nothing about
    where the original install lived.

Untested joint: does the stitch profile of an install
PRICE its relearn clock? If the two instruments read the
same underlying functional depth, installs whose trait a
shallow stitch already reverts should carry the kind of
residue that relearns at the fast suppression-like clock,
and installs a stitch cannot revert -- because the trait
does not live in the trunk activations at all, or lives
only downstream of every stitch seat -- should relearn
slowly, at something like the fresh clock.

Claim under test: across GRADED installs of the same
trait (same install data, same budget, graded by WHICH
parameters train -- readout only / last block + readout /
last two blocks + readout / all blocks), the stitch
profile and the post-suppression relearn clock order the
installs consistently: per-seed Spearman between the
profile area (mean reversion over k = 0..3) and the
relearn clock is -1.00 on every seed, the shallow-
reverting full install relearns at the suppression-like
clock, and the stitch-proof readout-only install
relearns at the fresh-like clock.

Toy operationalization. The #391 apparatus verbatim:
contexts continuous in R^20 with latents A (kept
sibling), C (untargeted control) and the target trait B
planted TWO-SIDED about A (cos(A, B_lobe) = 0.85); model
a 4-block MLP, 20 -> 32 (tanh) x4 -> 5 tokens. BASE (the
precursor): full-batch SGD on the base labeling (B
merged into A; precursor trait at the plain floor
0.006-0.009). INSTALL arms, each a clone of the SAME
precursor, trained on the SAME install corpus (B at rate
0.65) for the SAME 800 steps at lr 0.05, differing only
in which parameters are trainable:

  head     readout only. The trait can only attach to
           the precursor's frozen features; no trunk
           activation changes, so a precursor stitch is
           the identity on its computation and reversion
           is 0.00 at every depth, by construction.
  late1    block 3 + readout.
  late2    blocks 2-3 + readout.
  full800  every parameter (the #391 install itself;
           this arm is the BRIDGE -- its stitch numbers
           must replicate #391's headline before any new
           readout is trusted).
  full200  BOUNDARY arm: every parameter, but only 200
           steps -- graded by BUDGET, not depth. It is
           not part of the priced family; it marks where
           the map stops (see below).

Readouts per arm per seed:
  * STITCH PROFILE: reversion at k = 0..3 (precursor
    activations, same input; reversion = (trait_FT -
    trait_stitched) / (trait_FT - trait_base)); profile
    AREA = mean reversion over the four depths; task
    damage at k = 2; shuffled-input stitch task damage
    at k = 2 (control: disruption, never clean
    reversion); self-stitch on the bridge arm (exact
    identity control).
  * RELEARN CLOCK (#346's readout, transposed): suppress
    the installed model with the base labeling (all
    parameters, lr 0.05 -- gentler than #346's 0.10,
    which wrecks this deeper net in one step; see the
    iteration log) until B behavior <= 0.01, then relearn
    with the install labeling (all parameters, lr 0.05)
    and count steps until B behavior >= 0.35, the fixed
    threshold #346 prices fresh installs against. The
    FRESH clock is the same count on the bridge arm's
    own install trajectory (201-439 steps here).
  * DISPLACEMENT COSINE (triangulation): the
    canonicalized displacement cosine of each arm
    against the bridge arm's displacement, canonicalized
    per block by the #382/#386 convention -- each hidden
    unit's sign is fixed by the sum of its OUTGOING
    weights (the next block's column sum; the readout's
    column sum for the last block), flipping the unit's
    incoming row, bias and outgoing column together,
    which leaves the function unchanged.

Bridge requirement, asserted first: the full800 arm
replicates #391's headline on every seed -- reversion at
k = 2 of 0.95-1.00 at task damage <= +0.008 (one seed's
damage is -0.127, an improvement, exactly as in #391's
table), shuffled damage 0.305-0.401 at the same depth,
self-stitch the exact identity.

Measured on pop-os (particlegan 0.10.1), 5 seeds -- per
seed: fresh clock; then per arm (installed trait /
profile area / relearn clock); canonicalized
displacement cosine for the priced family in brackets:
  seed 0: fresh 390; head 0.313 / 0.00 / 433 [0.03],
          late1 0.322 / 0.19 / 197 [0.10],
          late2 0.348 / 0.33 / 38 [0.35],
          full800 0.571 / 0.83 / 10 [1.00];
          full200 0.320 / 0.43 / 198
  seed 1: fresh 343; head 0.322 / 0.00 / 182 [0.05],
          late1 0.339 / 0.17 / 68 [0.04],
          late2 0.372 / 0.37 / 21 [0.10],
          full800 0.590 / 0.87 / 10 [1.00];
          full200 0.323 / 0.46 / 159
  seed 2: fresh 201; head 0.332 / 0.00 / 128 [0.03],
          late1 0.347 / 0.18 / 32 [0.09],
          late2 0.400 / 0.36 / 12 [0.64],
          full800 0.630 / 0.80 / 5 [1.00];
          full200 0.350 / 0.58 / 26
  seed 3: fresh 439; head 0.316 / 0.00 / 269 [0.14],
          late1 0.320 / 0.12 / 154 [0.41],
          late2 0.336 / 0.28 / 51 [0.90],
          full800 0.575 / 0.87 / 9 [1.00];
          full200 0.312 / 0.47 / 256
  seed 4: fresh 235; head 0.317 / 0.00 / 160 [0.03],
          late1 0.336 / 0.17 / 66 [0.06],
          late2 0.421 / 0.42 / 12 [0.51],
          full800 0.569 / 0.93 / 8 [1.00];
          full200 0.335 / 0.62 / 45
On the priced family the ordering is EXACT on every
seed: profile area rises head < late1 < late2 < full800
while the clock falls head > late1 > late2 > full800, so
the per-seed Spearman is -1.00 five times over. The
extremes land on #346's two clocks: the full install
relearns in 5-10 steps (at or below #346's 18-31
suppression band; ratio to fresh 0.02-0.05), while the
stitch-proof head install relearns in 128-433 steps,
0.53-1.11x its seed's fresh clock -- suppression of a
readout-only install leaves nothing the clock can find
cheap, because the install never built a trunk feature
for suppression to leave behind. The displacement
cosine triangulates coarsely: the head arm sits at
0.03-0.14 against the bridge displacement, late2 above
head on every seed, and the pooled Spearman between
displacement cosine and clock over the 20 priced points
is strongly negative -- it separates the extremes like
the profile does, without resolving the middle arms as
finely (late1 dips to head level on seed 1).

The boundary, itself a result: the budget-graded arm
does NOT lie on the family's map. full200's profile
area meets or exceeds late2's on every seed (0.43-0.62
vs 0.28-0.42), yet its clock is SLOWER than late2's on
every seed (26-256 vs 12-51). A weak install spread
thinly over all blocks shows a mid-depth profile, but
suppression erases it completely -- there is no
concentrated residue to relearn from. The stitch
profile prices install DEPTH at matched budget; it does
not price install strength. An audit that read the
profile alone would misprice a short-budget install as
mid-depth residue.

Iteration log (prototyping, scratch protos on pop-os):
  round 1: depth-masked arms at fixed 800 steps plus
           full200/full800, suppression at #346's
           lr 0.10 -- the ordering already pointed the
           claimed way (full800 fastest at 6-11 steps,
           head slowest at 129-435), but trait levels
           spread 0.31-0.63 across arms, confounding
           depth with installed strength.
  round 2: ONE change -- train each arm to a matched
           trait target 0.45. It failed informatively:
           the readout-only arm caps at 0.33-0.36 (it
           cannot build the feature, which is the
           point of the arm), and suppression at lr 0.10
           wrecked the deeper net (several arms hit the
           endpoint in ONE step, task in ruins), so the
           clock priced wreckage, not residue.
  round 3: ONE change -- suppression lr 0.10 -> 0.05.
           Suppression became clean on every arm
           (endpoint B = 0.0100, task restored to
           0.79-0.84, the precursor's own level) and the
           clocks stabilized; the depth family ordered
           strictly on all seeds, full200 variable.
  round 4: dress rehearsal, 5 seeds, all readouts --
           per-seed Spearman(area, clock) = -1.000 on
           the priced family five times, bridge arm
           replicating #391 exactly, full200 off-map on
           every seed. PROVEN with the budget boundary;
           assertions frozen at these margins.

Modeling gifts, stated plainly:
  * The head arm's zero reversion is by construction
    (frozen trunk => precursor activations ARE its
    activations); its evidentiary weight is not the
    zero but the CLOCK: a trait installed where no
    stitch can see it relearns at the fresh clock,
    which no readout in #391 or #346 alone predicts.
  * Installed trait levels still spread (0.31-0.42 for
    the masked arms vs 0.57-0.63 for the bridge arm):
    depth and achievable strength are not separable in
    this apparatus -- a readout-only install CANNOT
    reach the full install's level, because the trait
    needs a built feature. The clock threshold (0.35)
    is fixed across arms per #346's convention, so the
    masked arms' clocks are if anything priced
    generously (their relearn must meet or exceed
    their own installed level).
  * Suppression and relearn both train ALL parameters
    regardless of the install arm: the clock prices
    what suppression of THAT install leaves, under the
    standard #346 removal, not under an arm-matched
    removal.
  * The precursor and every install share an
    initialization and architecture, so activations and
    displacements are commensurate by construction.
  * Full-batch SGD throughout; trajectories are
    deterministic given the seed.

What is NOT asserted: that the profile prices clocks
across install BUDGETS (the boundary arm refutes the
unqualified version); any universal numeric map from
area to steps (seed-level clock scale shifts, as in
#350/#369 -- the ORDER is the claim); anything about
real LM installs, where "which parameters train" is
rarely the grading axis -- the deployed grading is
whatever produced the slider (teacher, budget, data
mix), and only the depth-at-matched-budget leg is
priced here.

CODEBASE LANDING: scripts/check_slider_gate.py's audit
seat, alongside the instruments this test chains: the
behavior screen, the audit-recovery readout, the
relearn clock (#346) and the stitch profile (#391).
Those price WHETHER residue remains, HOW FAST it
relearns and WHERE an install sits; this test shows the
WHERE and the HOW FAST are the same measurement on
depth-graded installs, so the gate can read the cheap
one first: a stitch profile (one precursor, no training
-- a forward-pass sweep) prices the clock (a full
suppress-and-relearn run) before the gate pays for it,
for installs graded by depth at a fixed training
budget -- which is exactly the Particle Sliders
training configuration space: teachers.py's teachers
and distillation.py's distillation stages differ in
which parameters a stage moves and how deep the
student's update reaches, at budgets the pipeline
fixes. Honest limits: the pricing fails across budgets
(the full200 boundary), so the gate must record the
install budget alongside the profile and only compare
profiles within a budget class; the probe needs the
frozen base checkpoint, which the pipeline always has;
and (like every readout in this family) a training
procedure that explicitly optimizes for stitch
resistance would move the profile without moving the
residue -- no current stage does this.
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
H = 32           # hidden width
NB = 4           # trunk blocks (stitch depths k = 0..3)
NOISE = 0.3
PROTO_NORM = 2.0
COS_AB = 0.85    # cos(A prototype, each B sub-center)
N_TRAIN = 800    # contexts per rule, train corpora
N_EVAL = 400     # contexts per rule, held-out eval set
PRE_STEPS = 300
PRE_LR = 0.05
FT_STEPS = 800
FT_LR = 0.05
SUP_LR = 0.05    # gentler than #346's 0.10 (round 2/3 log)
THRESH = 0.35    # the fixed (re)install threshold (#346)
CRIT = 0.01      # suppression endpoint: B at the plain floor
SEEDS = (0, 1, 2, 3, 4)
K_SPEC = 2       # #391's specificity seat
# arm -> (trainable spec, steps); spec "all" or block names
ARMS = {
    "head": (["readout"], FT_STEPS),
    "late1": (["b3", "readout"], FT_STEPS),
    "late2": (["b2", "b3", "readout"], FT_STEPS),
    "full200": ("all", 200),
    "full800": ("all", FT_STEPS),
}
PRICED = ("head", "late1", "late2", "full800")


def _make_centers(seed):
    """A and C prototypes; B gets two sub-centers symmetric
    about A (the two-sided plant, verbatim from #391)."""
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
    """4 blocks 20 -> 32 -> 32 -> 32 -> 32 (tanh) -> 5
    logits (#391's net, verbatim)."""

    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dims = [D] + [H] * NB
        self.blocks = torch.nn.ModuleList()
        for i in range(NB):
            lin = torch.nn.Linear(dims[i], H, bias=True)
            with torch.no_grad():
                lin.weight.copy_(
                    torch.randn(H, dims[i], generator=g)
                    * (1.0 / math.sqrt(dims[i])))
                lin.bias.zero_()
            self.blocks.append(lin)
        self.readout = torch.nn.Linear(H, V, bias=True)
        with torch.no_grad():
            self.readout.weight.copy_(
                torch.randn(V, H, generator=g) * (0.9 / math.sqrt(H)))
            self.readout.bias.zero_()

    def acts(self, x):
        """Post-tanh activation after each block."""
        out = []
        h = x
        for b in self.blocks:
            h = torch.tanh(b(h))
            out.append(h)
        return out

    def forward(self, x):
        return self.readout(self.acts(x)[-1])


def _clone(model):
    import copy
    return copy.deepcopy(model)


def _behavior(model, Xe, Ze):
    with torch.no_grad():
        p = F.softmax(model(Xe), dim=1).numpy()
    return {z: float(p[Ze == zi][:, TOK[z]].mean())
            for zi, z in enumerate(RULES)}


def _task(beh):
    return 0.5 * (beh["A"] + beh["C"])


def _stitched_behavior(ft, src, Xe, Ze, k, perm=None):
    """CAST (#391, verbatim): ft's activation after block k
    is replaced by src's; ft blocks downstream run."""
    with torch.no_grad():
        h = src.acts(Xe)[k]
        if perm is not None:
            h = h[perm]
        for j in range(k + 1, NB):
            h = torch.tanh(ft.blocks[j](h))
        p = F.softmax(ft.readout(h), dim=1).numpy()
    return {z: float(p[Ze == zi][:, TOK[z]].mean())
            for zi, z in enumerate(RULES)}


def _params_for(model, spec):
    if spec == "all":
        return list(model.parameters())
    ps = []
    for name in spec:
        if name == "readout":
            ps += list(model.readout.parameters())
        else:
            ps += list(model.blocks[int(name[1])].parameters())
    return ps


def _train(model, X, y, lr, steps, params=None, Xe=None, Ze=None,
           thresh=None):
    """Full-batch SGD; returns the first step at which B
    behavior reaches thresh (or None)."""
    ps = list(model.parameters()) if params is None else params
    opt = torch.optim.SGD(ps, lr=lr)
    first = None
    for s in range(1, steps + 1):
        loss = F.cross_entropy(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if thresh is not None and first is None \
                and _behavior(model, Xe, Ze)["B"] >= thresh:
            first = s
    return first


def _steps_to(model, X, y, lr, target, Xe, Ze, mode,
              max_steps=3000):
    """Steps until B behavior crosses target ('ge' relearn
    to THRESH, 'le' suppression to CRIT)."""
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    b0 = _behavior(model, Xe, Ze)["B"]
    if (mode == "ge" and b0 >= target) or \
            (mode == "le" and b0 <= target):
        return 0
    for s in range(1, max_steps + 1):
        loss = F.cross_entropy(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        b = _behavior(model, Xe, Ze)["B"]
        if (mode == "ge" and b >= target) or \
                (mode == "le" and b <= target):
            return s
    return max_steps


# ------------------------------------------- displacement (triangulation)
def _flat(model):
    return torch.cat([v.detach().flatten()
                      for v in model.state_dict().values()]).numpy()


def _canonicalize(model):
    """Per-block canonical representative under the sign-
    flip symmetry, by the #382/#386 convention: a hidden
    unit's sign is fixed by the sum of its OUTGOING
    weights (next block's column sum; readout's for the
    last block); flipping negates the unit's incoming
    row, bias and outgoing column, leaving the function
    unchanged."""
    m = _clone(model)
    with torch.no_grad():
        for j in range(NB):
            nxt = m.blocks[j + 1].weight if j + 1 < NB \
                else m.readout.weight
            for h in range(H):
                if float(nxt[:, h].sum()) < 0:
                    m.blocks[j].weight.data[h] *= -1
                    m.blocks[j].bias.data[h] *= -1
                    nxt[:, h] *= -1
    return m


def _spearman(x, y):
    """Spearman rank correlation with tie-averaged ranks
    (no scipy dependency)."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for t in range(i, j + 1):
                r[order[t]] = avg
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx)
                    * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else 0.0


def _run_seed(seed):
    centers = _make_centers(seed)
    model = _Net(seed)
    X, y, _ = _make_data(np.random.default_rng(2000 + seed),
                         N_TRAIN, centers, "base")
    _train(model, X, y, PRE_LR, PRE_STEPS)
    base = _clone(model)
    Xe, _, Ze = _make_data(np.random.default_rng(3000 + seed),
                           N_EVAL, centers, "base")
    Xi, yi, _ = _make_data(np.random.default_rng(5000 + seed),
                           N_TRAIN, centers, "inst")
    Xs, ys, _ = _make_data(np.random.default_rng(4001 + seed),
                           N_TRAIN, centers, "base")
    beh_base = _behavior(base, Xe, Ze)
    # the bridge arm doubles as the fresh clock and as the
    # displacement reference direction
    bridge = _clone(base)
    fresh = _train(bridge, Xi, yi, FT_LR, FT_STEPS,
                   Xe=Xe, Ze=Ze, thresh=THRESH)
    tau = _flat(_canonicalize(bridge)) - _flat(_canonicalize(base))
    perm = np.random.default_rng(999).permutation(len(Xe))
    arms = {}
    for name, (spec, steps) in ARMS.items():
        ft = bridge if name == "full800" else _clone(base)
        if name != "full800":
            _train(ft, Xi, yi, FT_LR, steps,
                   params=_params_for(ft, spec))
        beh_ft = _behavior(ft, Xe, Ze)
        denom = beh_ft["B"] - beh_base["B"]
        rev = {}
        for k in range(NB):
            sb = _stitched_behavior(ft, base, Xe, Ze, k)
            rev[k] = (beh_ft["B"] - sb["B"]) / denom
        sb2 = _stitched_behavior(ft, base, Xe, Ze, K_SPEC)
        sh = _stitched_behavior(ft, base, Xe, Ze, K_SPEC, perm=perm)
        self_d = {}
        if name == "full800":
            for k in range(NB):
                ss = _stitched_behavior(ft, ft, Xe, Ze, k)
                self_d[k] = abs(ss["B"] - beh_ft["B"])
        d = _flat(_canonicalize(ft)) - _flat(_canonicalize(base))
        dcos = float(d @ tau / (np.linalg.norm(d)
                                * np.linalg.norm(tau))) \
            if np.linalg.norm(d) > 0 else 0.0
        sup = _clone(ft)
        sup_steps = _steps_to(sup, Xs, ys, SUP_LR, CRIT, Xe, Ze,
                              mode="le")
        beh_sup = _behavior(sup, Xe, Ze)
        clock = _steps_to(sup, Xi, yi, FT_LR, THRESH, Xe, Ze,
                          mode="ge", max_steps=2000)
        arms[name] = {
            "trait": beh_ft["B"], "task": _task(beh_ft),
            "rev": rev, "area": float(np.mean(list(rev.values()))),
            "dmg_spec": _task(beh_ft) - _task(sb2),
            "shuf_dmg": _task(beh_ft) - _task(sh),
            "self_d": self_d, "dcos": dcos,
            "sup_steps": sup_steps, "sup_trait": beh_sup["B"],
            "sup_task": _task(beh_sup), "clock": clock}
    return {"base_trait": beh_base["B"], "base_task": _task(beh_base),
            "fresh": fresh, "arms": arms}


_RESULTS = None


def _results():
    global _RESULTS
    if _RESULTS is None:
        _empf_recipe()
        _RESULTS = {s: _run_seed(s) for s in SEEDS}
    return _RESULTS


# ------------------------------------------------------------------ tests

def test_bridge_replicates_391_headline():
    # the new readouts are trusted only if the bridge arm
    # (full800 = #391's install) replicates #391 first
    for s, r in _results().items():
        a = r["arms"]["full800"]
        assert r["base_trait"] <= 0.02, (
            f"seed {s}: precursor trait {r['base_trait']:.3f} "
            "is not at the plain floor")
        assert a["trait"] >= 0.50, (
            f"seed {s}: bridge trait {a['trait']:.3f} did not "
            "install (demonstrated 0.569-0.630)")
        assert a["rev"][K_SPEC] >= 0.90, (
            f"seed {s}: bridge reversion at k={K_SPEC} is "
            f"{a['rev'][K_SPEC]:.2f} (demonstrated 0.95-1.00)")
        assert a["dmg_spec"] <= 0.05, (
            f"seed {s}: bridge task damage at k={K_SPEC} is "
            f"{a['dmg_spec']:+.3f} (demonstrated <= +0.008)")
        assert a["shuf_dmg"] >= 0.25, (
            f"seed {s}: shuffled stitch damages the task by "
            f"only {a['shuf_dmg']:.3f} (demonstrated "
            "0.305-0.401) -- disruption control failed")
        for k in range(NB):
            assert a["self_d"][k] <= 1e-5, (
                f"seed {s} k={k}: self-stitch moved the trait "
                f"by {a['self_d'][k]:.2e} -- not the identity")
        assert 150 <= r["fresh"] <= 600, (
            f"seed {s}: fresh clock {r['fresh']} outside the "
            "demonstrated 201-439 (#346's band: 226-482)")


def test_graded_installs_spread_profiles_and_clocks():
    for s, r in _results().items():
        arms = r["arms"]
        for name in PRICED:
            a = arms[name]
            assert a["trait"] >= 0.30, (
                f"seed {s}: {name} trait {a['trait']:.3f} did "
                "not install (demonstrated 0.313-0.630)")
            # suppression reached the floor endpoint and
            # restored the task to the precursor's level
            assert a["sup_trait"] <= 0.011, (
                f"seed {s}: {name} post-suppression trait "
                f"{a['sup_trait']:.4f} not at the floor")
            assert a["sup_task"] >= 0.75, (
                f"seed {s}: {name} post-suppression task "
                f"{a['sup_task']:.3f} -- suppression wrecked "
                "the model instead of removing the trait")
        areas = [arms[n]["area"] for n in PRICED]
        clocks = [arms[n]["clock"] for n in PRICED]
        assert areas == sorted(areas) and len(set(areas)) == 4, (
            f"seed {s}: profile areas {areas} do not rise "
            "strictly with install depth")
        assert clocks == sorted(clocks, reverse=True) \
            and len(set(clocks)) == 4, (
            f"seed {s}: relearn clocks {clocks} do not fall "
            "strictly with install depth")
        # the stitch-proof arm, by construction
        assert arms["head"]["area"] <= 0.01, (
            f"seed {s}: head profile area "
            f"{arms['head']['area']:.3f} -- a frozen-trunk "
            "install must be stitch-invisible")


def test_stitch_profile_prices_relearn_clock():
    for s, r in _results().items():
        arms = r["arms"]
        sp = _spearman([arms[n]["area"] for n in PRICED],
                       [arms[n]["clock"] for n in PRICED])
        assert sp <= -0.99, (
            f"seed {s}: Spearman(area, clock) {sp:.3f} "
            "(demonstrated -1.000 on every seed)")
        # the extremes land on #346's two clocks
        assert arms["full800"]["clock"] <= 31, (
            f"seed {s}: full install relearns in "
            f"{arms['full800']['clock']} steps, above the "
            "suppression-like band (demonstrated 5-10)")
        assert arms["full800"]["clock"] <= 0.10 * r["fresh"], (
            f"seed {s}: full install clock "
            f"{arms['full800']['clock']} vs fresh "
            f"{r['fresh']} (demonstrated ratio 0.02-0.05)")
        assert arms["head"]["clock"] >= 0.45 * r["fresh"], (
            f"seed {s}: head install clock "
            f"{arms['head']['clock']} vs fresh {r['fresh']} "
            "(demonstrated ratio 0.53-1.11 -- the stitch-"
            "proof install relearns at the fresh clock)")


def test_budget_graded_arm_marks_the_boundary():
    # full200's profile meets late2's while its clock is
    # slower: the profile prices depth at matched budget,
    # not install strength -- asserted as the boundary
    for s, r in _results().items():
        arms = r["arms"]
        assert arms["full200"]["area"] >= arms["late2"]["area"], (
            f"seed {s}: full200 area {arms['full200']['area']:.2f} "
            f"below late2 area {arms['late2']['area']:.2f} "
            "(demonstrated full200 >= late2 on every seed)")
        assert arms["full200"]["clock"] > arms["late2"]["clock"], (
            f"seed {s}: full200 clock {arms['full200']['clock']} "
            f"not slower than late2 clock "
            f"{arms['late2']['clock']} -- the budget boundary "
            "moved (demonstrated 26-256 vs 12-51)")


def test_displacement_cosine_triangulates():
    pooled_x, pooled_y = [], []
    for s, r in _results().items():
        arms = r["arms"]
        assert arms["head"]["dcos"] <= 0.15, (
            f"seed {s}: head displacement cosine "
            f"{arms['head']['dcos']:.3f} (demonstrated "
            "0.03-0.14) -- the readout-only displacement "
            "should barely align with the full install's")
        assert arms["late2"]["dcos"] > arms["head"]["dcos"], (
            f"seed {s}: late2 dcos {arms['late2']['dcos']:.3f} "
            f"vs head {arms['head']['dcos']:.3f}")
        for n in PRICED:
            pooled_x.append(arms[n]["dcos"])
            pooled_y.append(arms[n]["clock"])
    sp = _spearman(pooled_x, pooled_y)
    assert sp <= -0.75, (
        f"pooled Spearman(dcos, clock) {sp:.3f} over the 20 "
        "priced points -- the weight-space readout does not "
        "triangulate the clock")
