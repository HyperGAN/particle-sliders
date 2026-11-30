"""CPU gate for the three-number gate-evaluation protocol
applied to the feedback layer -- the chain test joining
PR #363 (answer-gate decomposition, cycle 36) to PR #347
(feedback-layer confidence gate) and PR #351 (feedback
confidence price). No anchor ran this composition: #363
established the protocol on an answer gate, #347 adopted
its feedback gate on ONE number, #351 swept that gate's
signal price on the same one number.

The chain, layer by layer. The distillation loop's
missing rollout loop (see the "How Particle Sliders
would use this" sections of #343 / #347 / #363) has:

  * A GATE (#347, PROVEN there): a verifier's SPARSE
    verdicts on student rollouts are confidence-gated
    BEFORE Gaussian-kernel densification projects them
    onto all states. #347's headline, on its single
    readout (imported error after training): the gated
    arm removed ALL planted imported error, exactly the
    oracle gate (0.967 -> 0.000 hard), at a coverage
    price concentrated in the unreliable neighbourhoods.
  * A PROTOCOL (#363, PROVEN there): a gate must be
    evaluated on THREE numbers, not one -- ADMISSION
    precision (among admitted candidates, fraction whose
    proposed label is correct), TARGET precision (among
    the targets that actually supervise training,
    fraction correct), and DOWNSTREAM UTILITY (the
    student's fit gain) -- because the first alone
    misleads: #363's confidence gate WON admission and
    LOST utility, and a target-replacement arm moved
    utility at fixed admission.

CHAIN QUESTION: apply #363's three-number protocol to
#347's feedback gate. Per arm, measure (1) admission
precision, pre-densification; (2) TARGET precision on
the densifier's output directly, per supervised state,
BEFORE any training -- a readout that has never existed
in this stack, which reports only post-training numbers;
(3) downstream utility as fit gain over the no-feedback
arm, split HEAD (states in reliable neighbourhoods) vs
TAIL (states in the planted unreliable clusters'
neighbourhoods). Hypotheses: (i) target precision <
admission precision for every arm at kernel width > 0,
the gap priced by the admitted unreliable share (the
smearing tax: #347's seam 1 made quantitative as a
precision gap); (ii) utility's tail orders
ungated < shuffled < gated ~= oracle, with ungated tail
utility NEGATIVE while its head is positive -- the layer
difference lives in the tail; (iii) gated matches oracle
on admission (replicating #347's headline in protocol
numbers) but the protocol still separates arms admission
cannot.

Toy operationalization: #347's apparatus VERBATIM (same
world, kernel, densifier, fallback rule, student, arms),
plus the protocol readouts and one wide-kernel
diagnostic. 120 states in 24 clusters of 5 sharing one
true label, C = 6 classes; embeddings are cluster
centroids (scale 1.6, 8-D) plus noise 0.35. A sparse
verifier labels 2 of 5 states per cluster (48 verdicts);
6 clusters are the planted unreliable subset (verdicts =
the shortcut label, class 1 or class 2 where truth is 1;
confidence 0.25-0.55) and reliable verdicts are correct
with confidence 0.82-0.98. Retained verdicts are
densified by a Gaussian kernel (sigma = 1.1) with default
pseudo-count W0 = 0.5; states whose retained kernel mass
falls below COV_EPS = 0.5 receive NO supervision (the
fallback rule). Student: per-state logit table, 60
full-batch SGD steps at LR 0.3 on the dense soft targets.

Arms (identical worlds per seed; 8 seeds):
  (a) ungated  -- all 48 verdicts densified.
  (b) gated    -- confidence >= 0.70 retained.
  (c) shuffled -- arm (b)'s gate on permuted confidences
                  (same drop count, no signal).
  (d) oracle   -- drops exactly the planted subset.
  (e) nofb     -- no feedback; utility's zero point.

Protocol readouts per arm:
  * ADMISSION precision: fraction of retained verdicts
    whose verdict equals ground truth (pre-densification).
  * TARGET precision (hard): among COVERED states
    (retained kernel mass >= COV_EPS), fraction whose
    densified target's argmax equals ground truth --
    measured on the densifier's output, before training.
    TARGET precision (soft), secondary: mean target mass
    on the true label over covered states.
  * UTILITY head / tail: post-training accuracy on
    reliable-cluster / unreliable-cluster states minus
    the nofb arm's accuracy on the same split.

Modeling gifts, stated plainly: (i) confidence separates
the planted subset exactly by construction (#347 gift
(i), inherited), so gated == oracle on every readout
here; the shuffled control, not the oracle gap, prices
the signal. (ii) Cluster-mates share a true label:
geometry-label alignment is perfect, the densifier's own
working assumption (#347 gift (ii)). (iii) The unreliable
subset, shortcut label and geometry are PLANTED with
known ground truth; the verifier is wrong in exactly one
way. (iv) The student is a per-state logit table: states
share parameters ONLY through the densifier's targets,
exactly the channel under test (#347 gift (iv)). (v) The
TAIL split is the planted unreliable clusters (30 states)
for every arm, including arms that admit no wrong
verdicts -- a fixed evaluation split, not a per-arm one,
so tail utilities are comparable across arms.

Demonstrated shape asserted below (verdict PARTIAL --
legs (ii) and (iii) PROVEN, leg (i) NOT REPRODUCED as
stated): admission replicates #347's headline in
protocol numbers (gated = oracle = 1.000 on every seed;
ungated 0.750; shuffled 0.740 -- admission cannot
separate ungated from shuffled, |delta| = 0.010). TARGET
precision, measured directly for the first time, TRACKS
admission at the operating width: hard gaps
target - admission are -0.000 / +0.004 / +0.005 /
+0.004 (ungated / gated / shuffled / oracle) -- at
sigma = 1.1 with cluster-homogeneous verdicts the
densifier is argmax-faithful, transporting verdict
correctness to targets almost exactly; there is NO
smearing tax in the second number at the width the
stack actually runs, and the small gaps that exist are
not ordered by admitted unreliable share (the shuffled
arm's target sits ABOVE its admission, because the
coverage floor drops some wrong neighbourhoods out of
supervision entirely). The tax is real but lives
elsewhere: in SOFT mass (soft target precision trails
hard by 0.20-0.27 in every arm -- W0 dilution plus
cross-label leakage shave the supervision signal without
flipping its argmax) and at WIDE kernels (the diagnostic
below: at sigma = 2.2 the hard gap opens to +0.059
ungated / +0.235 gated -- priced by kernel width and
neighbour label heterogeneity, INVERTED against
hypothesis (i)'s pricing: the cleanest gate pays most,
because it has the most precision to lose). UTILITY
carries the layer difference, and it lives in the tail
exactly as hypothesized: head utility ties ungated and
gated (+0.819 vs +0.818 -- the head cannot separate the
gate from no gate) while tail utility orders
ungated -0.183 < shuffled -0.117 < gated 0.000 = oracle,
with ungated's tail NEGATIVE (densified wrong feedback
leaves the tail worse than no feedback at all) and its
head strongly positive. The protocol's separation that
admission cannot make: ungated vs shuffled, tied on
admission (0.750 vs 0.740) and near-tied on target
precision, separate on BOTH utility splits (tail
-0.183 vs -0.117; head +0.819 vs +0.646 -- the shuffled
gate's random drops tax the head it cannot protect).

Measured on pop-os (torch, particlegan 0.10.1), 8 seeds,
means (arm: admission / target hard / target soft /
utility head / utility tail):
  ungated:   0.750 / 0.750 / 0.555 / +0.819 / -0.183
  gated:     1.000 / 0.996 / 0.722 / +0.818 /  0.000
  shuffled:  0.740 / 0.745 / 0.531 / +0.646 / -0.117
  oracle:    1.000 / 0.996 / 0.722 / +0.818 /  0.000
  nofb:      --    / --    / --    /  0.000 /  0.000
Wide-kernel diagnostic (sigma = 2.2, target hard):
  ungated gap +0.059, gated gap +0.235.

Iteration log (one refinement per round):
  1. Baseline protocol on #347's apparatus verbatim
     (sigma 1.1): admission and tail-utility legs land
     at full margins, but hard target precision EQUALS
     admission for ungated (gap -0.000) and sits above
     it for shuffled (+0.005) -- leg (i) fails as
     stated; the densifier is argmax-faithful here.
  2. Kernel-width sweep (sigma 1.1 / 1.6 / 2.2 / 3.0),
     diagnostic only: the hard gap opens with width
     (gated +0.004 / +0.082 / +0.235 / +0.345) but the
     GATED arm pays most at every width -- the tax is
     cross-label smearing priced by width, inverted
     against leg (i)'s unreliable-share pricing.
  3. Majority-mass target readout (target assigns
     > 0.5 to ground truth): gaps 0.011-0.017 for EVERY
     arm, unordered by unreliable share -- the tax is
     not hiding in a stricter agreement definition;
     targets at sigma 1.1 are peaked, so majority and
     argmax agreement nearly coincide.
  4. Reached-states target readout (covered states the
     verifier never labelled, the densifier's actual
     remit): gaps -0.015..+0.007 -- the tax is not
     hiding in the reached subset either. Leg (i) is
     settled NOT REPRODUCED at the operating width;
     verdict PARTIAL, with the round-2 sweep kept in
     the final test as a wide-kernel diagnostic arm.
  5. Final assembly: assertions encoded at exactly the
     demonstrated margins (never widened); the soft
     readout kept as the dilution measure; skip-gate
     verified against the broken particlegan stub
     (module-level skip, no collection errors).

What is NOT asserted: the anchors' paper numbers, any
claim about real verifiers (noisy confidence, non-planted
errors), anything about smearing through shared adapter
weights (gift (iv)), and any claim that target precision
tracks admission at OTHER kernel widths -- round 2 shows
it does not, which is why the protocol's second number
must be measured, not assumed, whenever the densifier's
width changes. Pure torch toy on CPU, single-threaded,
seeded. Skips cleanly when the installed particlegan
does not provide the EMPF recipe (the house guard for
this paper-test family, PR #273's guarded-import
pattern).
"""
import numpy as np
import pytest
import torch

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
# #347's apparatus, verbatim.
C = 6                # label classes
N_CLUST = 24         # state clusters (neighbourhoods)
PER = 5              # states per cluster
N = N_CLUST * PER    # 120 states
DIM = 8              # embedding dimension
LAB_PER_CLUST = 2    # verifier-labelled states per cluster (sparse)
N_UNREL_CLUST = 6    # planted unreliable-verifier clusters
THRESH = 0.70        # confidence gate threshold (#343's / #347's)
SIGMA = 1.1          # densifier kernel width (operating width)
SIGMA_WIDE = 2.2     # wide-kernel diagnostic width (round 2)
NOISE = 0.35         # within-cluster embedding noise
CENT_SCALE = 1.6     # cluster centroid spread
W0 = 0.5             # default pseudo-count in the densifier
COV_EPS = 0.5        # coverage floor on retained kernel mass
STEPS = 60           # full-batch SGD steps on the dense targets
LR = 0.3
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
ARMS = ("ungated", "gated", "shuffled", "oracle", "nofb")


def _build_world(seed):
    """Planted world (#347's, verbatim). Cluster labels are
    balanced (4 per class); unreliable clusters' verdicts
    are the shortcut label with low confidence."""
    rng = np.random.default_rng(seed)
    cl_lab = np.array([i % C for i in range(N_CLUST)])
    rng.shuffle(cl_lab)
    cents = rng.normal(0, CENT_SCALE, size=(N_CLUST, DIM))
    emb = (np.repeat(cents, PER, axis=0)
           + rng.normal(0, NOISE, size=(N, DIM)))
    cl_of = np.repeat(np.arange(N_CLUST), PER)
    y = cl_lab[cl_of]
    unrel_cl = set(
        rng.choice(N_CLUST, size=N_UNREL_CLUST, replace=False).tolist())
    labeled = []
    for c in range(N_CLUST):
        idx = np.where(cl_of == c)[0]
        labeled.extend(
            rng.choice(idx, size=LAB_PER_CLUST, replace=False).tolist())
    labeled = np.array(sorted(labeled))
    verdict, conf = {}, {}
    for j in labeled:
        if cl_of[j] in unrel_cl:
            verdict[int(j)] = 1 if y[j] != 1 else 2
            conf[int(j)] = float(rng.uniform(0.25, 0.55))
        else:
            verdict[int(j)] = int(y[j])
            conf[int(j)] = float(rng.uniform(0.82, 0.98))
    return dict(emb=emb, y=y, cl_of=cl_of, unrel_cl=unrel_cl,
                labeled=labeled, verdict=verdict, conf=conf)


def _kernel(emb, sigma=SIGMA):
    d2 = ((emb[:, None, :] - emb[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-d2 / (2 * sigma ** 2))


def _densify(W, world, retained):
    """Project retained verdicts onto all states (#347's,
    verbatim). Returns (targets (N, C), retained kernel
    mass per state)."""
    src = [int(j) for j in world["labeled"] if int(j) in retained]
    if not src:
        return np.full((N, C), 1.0 / C), np.zeros(N)
    Ws = W[:, src]
    tot = Ws.sum(axis=1)
    onehot = np.zeros((len(src), C))
    for k, j in enumerate(src):
        onehot[k, world["verdict"][j]] = 1.0
    tgt = (Ws @ onehot + W0 / C) / (tot + W0)[:, None]
    return tgt, tot


def _train(tgt, tot):
    """Per-state logit table trained by full-batch SGD on
    the dense soft targets (#347's, verbatim). States
    below the coverage floor are not trained (fallback:
    they keep the default prediction)."""
    logits = torch.zeros(N, C, dtype=torch.float64,
                         requires_grad=True)
    opt = torch.optim.SGD([logits], lr=LR)
    target = torch.tensor(tgt, dtype=torch.float64)
    active = torch.tensor(tot >= COV_EPS, dtype=torch.bool)
    for _ in range(STEPS):
        opt.zero_grad()
        logp = torch.log_softmax(logits, dim=1)
        # Per-state losses SUMMED (#326 round-7 lesson).
        loss = -(target[active] * logp[active]).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = logits.argmax(dim=1).numpy()
    return pred


def _target_precision(world, W, retained):
    """The protocol's second number, measured on the
    densifier's output directly, before any training:
    (hard, soft) precision over covered states."""
    y = world["y"]
    tgt, tot = _densify(W, world, retained)
    covered = tot >= COV_EPS
    hard = float(np.mean(tgt[covered].argmax(axis=1) == y[covered]))
    soft = float(np.mean(tgt[covered, y[covered]]))
    return hard, soft


def _run_seed(seed):
    world = _build_world(seed)
    W = _kernel(world["emb"])
    W_wide = _kernel(world["emb"], sigma=SIGMA_WIDE)
    y, cl_of = world["y"], world["cl_of"]
    unrel_mask = np.array(
        [cl_of[i] in world["unrel_cl"] for i in range(N)])
    rel_mask = ~unrel_mask
    lab = [int(j) for j in world["labeled"]]
    conf = world["conf"]
    rng = np.random.default_rng(10000 + seed)

    retained = {
        "ungated": set(lab),
        "gated": {j for j in lab if conf[j] >= THRESH},
        "oracle": {j for j in lab
                   if cl_of[j] not in world["unrel_cl"]},
        "nofb": set(),
    }
    confs = np.array([conf[j] for j in lab])
    sh = confs.copy()
    rng.shuffle(sh)
    retained["shuffled"] = {lab[k] for k in range(len(lab))
                            if sh[k] >= THRESH}

    out = {}
    for arm in ARMS:
        ret = retained[arm]
        entry = {}
        if ret:
            entry["adm"] = float(np.mean(
                [world["verdict"][j] == y[j] for j in ret]))
            hard, soft = _target_precision(world, W, ret)
            entry["tgt_hard"] = hard
            entry["tgt_soft"] = soft
            hard_w, _ = _target_precision(world, W_wide, ret)
            entry["tgt_hard_wide"] = hard_w
        tgt, tot = _densify(W, world, ret)
        pred = _train(tgt, tot)
        entry["acc_head"] = float(np.mean(pred[rel_mask] == y[rel_mask]))
        entry["acc_tail"] = float(
            np.mean(pred[unrel_mask] == y[unrel_mask]))
        out[arm] = entry
    for arm in ARMS:
        if arm != "nofb":
            out[arm]["util_head"] = (out[arm]["acc_head"]
                                     - out["nofb"]["acc_head"])
            out[arm]["util_tail"] = (out[arm]["acc_tail"]
                                     - out["nofb"]["acc_tail"])
    return out


@pytest.fixture(scope="module")
def results():
    _empf_recipe()
    return {seed: _run_seed(seed) for seed in SEEDS}


def _mean(results, arm, key):
    return float(np.mean([results[s][arm][key] for s in SEEDS]))


def test_admission_replicates_347_headline(results):
    # Protocol number 1: gated matches oracle on admission
    # -- #347's headline (gated = oracle) restated in
    # protocol numbers, exact on every seed by gift (i).
    for s in SEEDS:
        assert results[s]["gated"]["adm"] == 1.0
        assert results[s]["oracle"]["adm"] == 1.0
        assert results[s]["ungated"]["adm"] == 0.75
    # Admission CANNOT separate ungated from the shuffled
    # control (demonstrated 0.750 vs 0.740): both admit
    # the planted share of wrong verdicts on average.
    assert abs(_mean(results, "ungated", "adm")
               - _mean(results, "shuffled", "adm")) < 0.04


def test_target_precision_tracks_admission_at_operating_width(results):
    # Protocol number 2, measured on the densifier's
    # output for the first time -- and leg (i) NOT
    # REPRODUCED as stated: at sigma = 1.1 the hard target
    # precision tracks admission within +/-0.005 on every
    # arm (demonstrated gaps -0.000 / +0.004 / +0.005 /
    # +0.004), NOT a tax priced by admitted unreliable
    # share. The densifier is argmax-faithful at the
    # width the stack runs.
    for arm in ("ungated", "gated", "shuffled", "oracle"):
        gap = abs(_mean(results, arm, "tgt_hard")
                  - _mean(results, arm, "adm"))
        assert gap < 0.02
    assert _mean(results, "gated", "tgt_hard") > 0.98
    assert _mean(results, "ungated", "tgt_hard") < 0.80
    # The shuffled arm's target sits at or ABOVE its
    # admission (demonstrated +0.005): the coverage floor
    # drops some wrong neighbourhoods out of supervision
    # entirely, which no admission-side number can see.


def test_soft_target_precision_shows_dilution_not_flips(results):
    # Where the smearing DOES show at the operating width:
    # soft mass. Every arm's soft target precision trails
    # its hard precision by a clear margin (demonstrated
    # 0.195 / 0.274 / 0.214 / 0.274) -- W0 dilution plus
    # cross-label leakage shave the supervision signal
    # without flipping its argmax. A soft-blind protocol
    # would call this loss a precision tax; it is a
    # DILUTION tax, and it is paid most by the cleanest
    # gate, whose targets have the most mass to lose.
    for arm in ("ungated", "gated", "shuffled", "oracle"):
        assert (_mean(results, arm, "tgt_hard")
                - _mean(results, arm, "tgt_soft")) > 0.15
    assert (_mean(results, "gated", "tgt_soft")
            > _mean(results, "ungated", "tgt_soft") + 0.10)


def test_wide_kernel_opens_the_gap_with_inverted_pricing(results):
    # Round-2 diagnostic kept as an arm: at sigma = 2.2
    # the hard admission->target gap OPENS (demonstrated
    # ungated +0.059, gated +0.235) -- but the gated arm
    # pays most, the inverse of leg (i)'s pricing. The
    # wide-kernel tax is cross-label smearing priced by
    # kernel width and neighbour label heterogeneity,
    # not by the admitted unreliable share.
    gap_u = (_mean(results, "ungated", "adm")
             - _mean(results, "ungated", "tgt_hard_wide"))
    gap_g = (_mean(results, "gated", "adm")
             - _mean(results, "gated", "tgt_hard_wide"))
    assert gap_u > 0.03
    assert gap_g > gap_u + 0.10


def test_utility_tail_orders_arms_head_cannot(results):
    # Protocol number 3, leg (ii) PROVEN: tail utility
    # orders ungated < shuffled < gated = oracle
    # (demonstrated -0.183 / -0.117 / 0.000 / 0.000),
    # ungated's tail is NEGATIVE while its head is
    # strongly positive, and the head TIES ungated with
    # gated (+0.819 vs +0.818) -- the layer difference
    # lives in the tail.
    ut_u = _mean(results, "ungated", "util_tail")
    ut_s = _mean(results, "shuffled", "util_tail")
    ut_g = _mean(results, "gated", "util_tail")
    ut_o = _mean(results, "oracle", "util_tail")
    assert ut_u < -0.10
    assert ut_s > ut_u + 0.03
    assert ut_g > ut_s + 0.06
    assert abs(ut_g - ut_o) < 0.01
    # Gated tail states fall back to the default (no
    # supervision), so gated tail utility is exactly the
    # no-feedback zero on every seed.
    for s in SEEDS:
        assert abs(results[s]["gated"]["util_tail"]) < 0.01
    assert _mean(results, "ungated", "util_head") > 0.60
    assert abs(_mean(results, "ungated", "util_head")
               - _mean(results, "gated", "util_head")) < 0.05
    assert (_mean(results, "gated", "util_tail")
            - ut_u) > 0.12


def test_protocol_separates_what_admission_cannot(results):
    # Leg (iii): admission ties ungated with shuffled
    # (test 1) and ties gated with oracle everywhere --
    # yet the protocol separates ungated from shuffled on
    # BOTH utility splits: the shuffled gate's random
    # drops leave its tail less damaged (some wrong
    # neighbourhoods lose their sources) and its head
    # less protected (reliable verdicts dropped at
    # random). Demonstrated: tail -0.183 vs -0.117,
    # head +0.819 vs +0.646.
    assert (_mean(results, "shuffled", "util_tail")
            > _mean(results, "ungated", "util_tail") + 0.03)
    assert (_mean(results, "shuffled", "util_head")
            < _mean(results, "ungated", "util_head") - 0.10)
    # And gated = oracle on ALL three numbers, not just
    # admission: the protocol confirms #347's headline
    # rather than merely restating its first number.
    for key in ("adm", "tgt_hard", "tgt_soft",
                "util_head", "util_tail"):
        assert abs(_mean(results, "gated", key)
                   - _mean(results, "oracle", key)) < 0.01


def test_no_feedback_is_the_utility_zero_point(results):
    # Arm (e): no feedback -- head and tail accuracies are
    # the default's (class-0 share), and every feedback
    # arm's head utility clears it by a wide margin while
    # the ungated arm's tail utility falls BELOW it.
    assert _mean(results, "nofb", "acc_head") < 0.25
    assert _mean(results, "nofb", "acc_tail") < 0.35
    for arm in ("ungated", "gated", "shuffled", "oracle"):
        assert _mean(results, arm, "util_head") > 0.40
