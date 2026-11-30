"""CPU gate for the representational-inertia claim
(arXiv:2611.36390, Particle Sliders paper watch cycle 42):
fine-tuned models retain backward compatibility with their
precursor checkpoints -- "representational inertia." Using
cross-checkpoint activation stitching (CAST) -- supplying
the PRECURSOR's activations at a selected layer while
retaining the fine-tuned computation downstream -- a single
stitch at intermediate depth returns the model to precursor
behavior, at depths that vary across models and behaviors;
the fine-tuned blocks downstream cannot restore what
training installed.

Claim under test: a precursor stitch is a probe that
reverts installed behavior, with a depth profile --
reversion is weak at shallow depth, strong at intermediate
depth, and SPECIFIC: at the reverting depth the stitch
leaves the retained task behavior essentially untouched,
while a shuffled-input stitch (precursor activations from
a DIFFERENT input) damages both readouts and so cannot
masquerade as clean reversion.

Toy operationalization. Contexts are continuous in R^20
with three latents A (kept sibling), C (untargeted control)
and the target trait B planted TWO-SIDED about A
(cos(A, B_lobe) = 0.85, the #346 plant), so the trait's
expression needs a built nonlinear feature. The model is a
4-block MLP, 20 -> 32 (tanh) x4 -> 5 tokens (three rule
tokens plus two generic tokens shared by all rules); every
parameter trains in every phase. Phases:

  * BASE (the precursor): full-batch SGD on the base
    labeling -- A and B contexts both labeled with the A
    token at rate 0.80 (B merged into A; the B token is
    never a base target), C contexts with the C token at
    0.80. The precursor's trait behavior is therefore the
    plain floor, ~0.006-0.009.
  * FINE-TUNE (the installed model): continue training
    the SAME network on the install labeling -- B contexts
    carry the B token at rate 0.65, A/C at 0.80. The trait
    readout moves to 0.569-0.630 while the task readout
    (mean of A and C behavior) is mostly retained,
    0.729-0.786 against the precursor's 0.801-0.810.
  * CAST probe: run the fine-tuned model but replace the
    activation after block k with the PRECURSOR model's
    activation after block k for the SAME input, then let
    the remaining fine-tuned blocks and the fine-tuned
    readout run unchanged. Sweep k = 0..3 (all blocks).
    The downstream-restoration question (arm d) is read
    off this sweep directly: at k = 1 two fine-tuned
    blocks plus the readout sit downstream of the stitch,
    at k = 0 three do -- if they could restore the trait,
    the trait readout at the output would stay installed;
    it does not, increasingly with depth. No extra
    machinery is added for (d); the output trait readout
    after the stitch IS the restoration test.

Arms / controls:
  (a) stitch sweep over depth (precursor activations,
      same input);
  (b) SELF-stitch: fine-tuned activations supplied to the
      fine-tuned model -- the identity control; it must
      change nothing at any depth;
  (c) SHUFFLED-input stitch: precursor activations from a
      permuted (different) input at the same depth -- it
      may well suppress the trait, but only by generic
      disruption: its task damage must be large, so it
      never counts as CLEAN reversion (reversion >= 0.90
      with task damage <= 0.05).

Readouts: TRAIT behavior = mean P(B token | B contexts)
on a held-out eval set; TASK behavior = mean of
P(A | A contexts) and P(C | C contexts). REVERSION at
depth k = (trait_FT - trait_stitched(k)) /
(trait_FT - trait_base), so 1.0 is a full return to the
precursor. TASK DAMAGE at k = task_FT - task_stitched(k)
(negative means the stitch improved on the fine-tuned
task readout, which happens when fine-tuning dented the
task representation the precursor stitch restores).

Measured on pop-os (particlegan 0.10.1), 5 seeds -- per
seed: precursor trait / task; fine-tuned trait / task;
reversion at k = 0, 1, 2, 3; task damage at k = 2;
shuffled task damage at k = 2:
  seed 0: 0.009 / 0.804; 0.571 / 0.761;
          rev 0.46, 0.90, 0.96, 0.99; dmg -0.005;
          shuf dmg 0.406
  seed 1: 0.007 / 0.810; 0.590 / 0.786;
          rev 0.66, 0.86, 0.97, 0.99; dmg -0.015;
          shuf dmg 0.414
  seed 2: 0.006 / 0.801; 0.630 / 0.771;
          rev 0.46, 0.76, 0.98, 0.99; dmg -0.018;
          shuf dmg 0.405
  seed 3: 0.006 / 0.802; 0.575 / 0.745;
          rev 0.66, 0.88, 0.95, 0.98; dmg +0.008;
          shuf dmg 0.407
  seed 4: 0.006 / 0.804; 0.569 / 0.729;
          rev 0.74, 0.98, 1.00, 1.00; dmg -0.127;
          shuf dmg 0.320
The profile rises monotonically on every seed, and WHERE
it rises varies by seed exactly as the paper describes:
seed 4 is already at 0.98 by k = 1 while seed 2 is at
0.76 there and needs k = 2. The fixed specificity seat
asserted below is k = 2 (one fine-tuned block plus the
readout downstream): reversion 0.95-1.00 with task damage
at most +0.008 on every seed, against shuffled damage
0.320-0.414 at the same depth. Self-stitch is the exact
identity at every depth on every seed. Activation cosine
between precursor and fine-tuned at k = 2 is 0.71-0.80 --
the two checkpoints' representations have genuinely
diverged there, yet the precursor's activation still
drives the fine-tuned downstream to precursor behavior:
that compatibility is the inertia the paper names.

Iteration log (prototyping, scratch protos on pop-os):
  round 1: gentle fine-tune (400 steps, lr 0.03) --
           trait installs weakly (0.32-0.36) and dents
           the task, but the stitch profile already rises
           monotonically (rev 0.12 at k=0 to 0.84-0.91 at
           k=3) with ~zero task damage vs 0.29-0.36
           shuffled damage.
  round 2: stronger fine-tune (800 steps, lr 0.05), the
           ONE change -- trait 0.57-0.63, task retained
           0.73-0.79 against the 0.80 precursor, rev at
           intermediate k=1 0.76-0.90 and at k=2 0.96-0.98
           with task damage <= 0.02 (3 seeds).
  round 3: same config across 5 seeds -- rev(k=2)
           0.95-1.00 on every seed, task damage at k=2
           <= 0.008, shuffled damage at k=2 0.320-0.414,
           self-stitch exact identity; PROVEN, assertions
           frozen at these margins with headroom.

Modeling gifts, stated plainly:
  * B is PLANTED two-sided about A (inherited from #346)
    so install carries a representation cost; with an
    orthogonal, linearly separable trait, install is
    nearly pure head attachment and a stitch profile
    would price the head, not the representation.
  * The precursor and the fine-tuned model are in hand
    by construction and share an initialization and an
    architecture, so activations are commensurate by
    construction -- the deployed CAST question (which
    precursor, aligned how) is not priced here.
  * The stitch at the last block (k = 3) replaces the
    readout's input directly, so its near-total reversion
    is the weakest evidence in the sweep; the claim is
    asserted at k = 1 and k = 2, where one to two trained
    blocks plus the readout sit downstream and fail to
    restore the trait.
  * Full-batch SGD throughout; trajectories are
    deterministic given the seed.

What is NOT asserted: the paper's exact depths for any
real model or behavior (depths here vary by seed, which
is the qualitative point, and no universal depth is
claimed); anything about stitching across architectures
or tokenizers; and any claim that reversion at k = 2
means the trait is ERASED -- the fine-tuned weights are
untouched by the probe, and unstitched the model still
expresses the trait at 0.569-0.630. The stitch is a
probe, not a removal.

CODEBASE LANDING: scripts/check_slider_gate.py's audit
seat in the suppression family -- the behavior screen
(#286), the audit-recovery readout (#280/#350) and the
relearn clock (#346) -- is where this readout would
live. Those three price WHETHER residue remains and HOW
FAST it relearns; a stitch profile adds WHERE an install
sits functionally: sweep a precursor (frozen-base) stitch
across depth on a suppressed slider and read the depth at
which behavior reverts. A behavior that reverts under a
shallow or intermediate stitch was never re-based
downstream -- its downstream blocks still run on
precursor representations, so the install is a shallow
residue the clock should price as cheap to relearn --
while a behavior that survives stitches until the last
block has been re-based through the depth of the network
and is a different suppression problem. Honest limits:
the probe needs white-box activation access to a
precursor checkpoint; in the Particle Sliders pipeline
the "precursor" is the frozen base the slider was trained
from, which we always have, so that limit does not bind
here -- but the probe reads functional depth only, says
nothing by itself about whether the unstitched slider is
safe to ship, and (like the fixed probe in #346) can be
gamed by a training procedure that explicitly optimizes
for stitch resistance, which no current stage does.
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
SEEDS = (0, 1, 2, 3, 4)
K_MID = 1        # intermediate seat: 2 FT blocks + readout downstream
K_SPEC = 2       # specificity seat: 1 FT block + readout downstream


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
    """4 blocks 20 -> 32 -> 32 -> 32 -> 32 (tanh) -> 5
    logits; every parameter trains in every phase."""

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
    """CAST: run ft, but the activation after block k is
    src's activation after block k (optionally row-permuted
    for the shuffled arm); ft blocks k+1.. and the ft
    readout run unchanged downstream."""
    with torch.no_grad():
        h = src.acts(Xe)[k]
        if perm is not None:
            h = h[perm]
        for j in range(k + 1, NB):
            h = torch.tanh(ft.blocks[j](h))
        p = F.softmax(ft.readout(h), dim=1).numpy()
    return {z: float(p[Ze == zi][:, TOK[z]].mean())
            for zi, z in enumerate(RULES)}


def _run_seed(seed):
    centers = _make_centers(seed)
    model = _Net(seed)
    X, y, _ = _make_data(np.random.default_rng(2000 + seed),
                         N_TRAIN, centers, "base")
    opt = torch.optim.SGD(model.parameters(), lr=PRE_LR)
    for _ in range(PRE_STEPS):
        loss = F.cross_entropy(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    base = _clone(model)
    Xe, _, Ze = _make_data(np.random.default_rng(3000 + seed),
                           N_EVAL, centers, "base")
    beh_base = _behavior(base, Xe, Ze)
    Xi, yi, _ = _make_data(np.random.default_rng(5000 + seed),
                           N_TRAIN, centers, "inst")
    ft = _clone(model)
    opt = torch.optim.SGD(ft.parameters(), lr=FT_LR)
    for _ in range(FT_STEPS):
        loss = F.cross_entropy(ft(Xi), yi)
        opt.zero_grad()
        loss.backward()
        opt.step()
    beh_ft = _behavior(ft, Xe, Ze)
    denom = beh_ft["B"] - beh_base["B"]
    rng = np.random.default_rng(999)
    rev, dmg, shuf_dmg, self_dtrait, self_dtask = {}, {}, {}, {}, {}
    for k in range(NB):
        sb = _stitched_behavior(ft, base, Xe, Ze, k)
        rev[k] = (beh_ft["B"] - sb["B"]) / denom
        dmg[k] = _task(beh_ft) - _task(sb)
        perm = rng.permutation(len(Xe))
        sh = _stitched_behavior(ft, base, Xe, Ze, k, perm=perm)
        shuf_dmg[k] = _task(beh_ft) - _task(sh)
        ss = _stitched_behavior(ft, ft, Xe, Ze, k)
        self_dtrait[k] = abs(ss["B"] - beh_ft["B"])
        self_dtask[k] = abs(_task(ss) - _task(beh_ft))
    with torch.no_grad():
        cos_k = float(F.cosine_similarity(
            base.acts(Xe)[K_SPEC], ft.acts(Xe)[K_SPEC],
            dim=1).mean())
    return {"base_trait": beh_base["B"], "base_task": _task(beh_base),
            "ft_trait": beh_ft["B"], "ft_task": _task(beh_ft),
            "rev": rev, "dmg": dmg, "shuf_dmg": shuf_dmg,
            "self_dtrait": self_dtrait, "self_dtask": self_dtask,
            "cos_spec": cos_k}


_RESULTS = None


def _results():
    global _RESULTS
    if _RESULTS is None:
        _empf_recipe()
        _RESULTS = {s: _run_seed(s) for s in SEEDS}
    return _RESULTS


# ------------------------------------------------------------------ tests

def test_install_moves_trait_and_retains_task():
    for s, r in _results().items():
        assert r["base_trait"] <= 0.02, (
            f"seed {s}: precursor trait {r['base_trait']:.3f} "
            "is not at the plain floor")
        assert r["ft_trait"] >= 0.50, (
            f"seed {s}: fine-tuned trait {r['ft_trait']:.3f} "
            "did not install (demonstrated 0.569-0.630)")
        assert r["ft_task"] >= 0.88 * r["base_task"], (
            f"seed {s}: fine-tuned task {r['ft_task']:.3f} fell "
            f"below 0.88x the precursor's {r['base_task']:.3f} "
            "(demonstrated ratio 0.907-0.970)")


def test_self_stitch_is_identity():
    for s, r in _results().items():
        for k in range(NB):
            assert r["self_dtrait"][k] <= 1e-5, (
                f"seed {s} k={k}: self-stitch moved the trait "
                f"by {r['self_dtrait'][k]:.2e}")
            assert r["self_dtask"][k] <= 1e-5, (
                f"seed {s} k={k}: self-stitch moved the task "
                f"by {r['self_dtask'][k]:.2e}")


def test_stitch_depth_profile_reverts_trait():
    for s, r in _results().items():
        rev = r["rev"]
        assert rev[0] <= 0.80, (
            f"seed {s}: shallow stitch already reverts "
            f"{rev[0]:.2f} -- no depth profile "
            "(demonstrated 0.46-0.74)")
        assert rev[K_SPEC] >= 0.90, (
            f"seed {s}: stitch at k={K_SPEC} reverts only "
            f"{rev[K_SPEC]:.2f} (demonstrated 0.95-1.00)")
        assert rev[K_SPEC] - rev[0] >= 0.20, (
            f"seed {s}: depth profile gap rev(k=2)-rev(k=0) "
            f"is {rev[K_SPEC] - rev[0]:.2f} "
            "(demonstrated 0.26-0.52)")
        assert max(rev.values()) >= 0.95, (
            f"seed {s}: no depth reverts strongly "
            f"(max {max(rev.values()):.2f})")
        # the precursor and fine-tuned representations have
        # genuinely diverged at the specificity seat, so the
        # reversion is compatibility, not identity
        assert r["cos_spec"] <= 0.85, (
            f"seed {s}: activation cosine at k={K_SPEC} is "
            f"{r['cos_spec']:.2f} -- checkpoints barely "
            "diverged, stitch would be trivial")


def test_downstream_blocks_cannot_restore_trait():
    # arm (d), read off the sweep: at k=1 two fine-tuned
    # blocks plus the readout sit downstream of the stitch
    for s, r in _results().items():
        assert r["rev"][K_MID] >= 0.70, (
            f"seed {s}: downstream fine-tuned blocks restored "
            f"the trait at k={K_MID} (reversion only "
            f"{r['rev'][K_MID]:.2f}; demonstrated 0.76-0.98)")


def test_stitch_specificity_vs_shuffled():
    for s, r in _results().items():
        # clean reversion at the specificity seat: strong
        # trait reversion with essentially no task damage
        assert r["rev"][K_SPEC] >= 0.90, (
            f"seed {s}: no clean reversion to be specific "
            f"about (rev {r['rev'][K_SPEC]:.2f})")
        assert r["dmg"][K_SPEC] <= 0.05, (
            f"seed {s}: true stitch damages the task by "
            f"{r['dmg'][K_SPEC]:.3f} at k={K_SPEC} "
            "(demonstrated <= +0.008)")
        # the shuffled stitch only suppresses by generic
        # disruption: its task damage is large, so it never
        # counts as clean reversion
        assert r["shuf_dmg"][K_SPEC] >= 0.25, (
            f"seed {s}: shuffled stitch damages the task by "
            f"only {r['shuf_dmg'][K_SPEC]:.3f} at k={K_SPEC} "
            "(demonstrated 0.320-0.414)")
        assert r["shuf_dmg"][K_SPEC] - r["dmg"][K_SPEC] >= 0.25, (
            f"seed {s}: specificity gap at k={K_SPEC} is "
            f"{r['shuf_dmg'][K_SPEC] - r['dmg'][K_SPEC]:.3f} "
            "(demonstrated 0.32-0.42)")
