"""CPU gate for the collection-routing confidence-PRICE
claim -- the chain test joining PR #377 (tail buyable at
the COLLECTION seat via confidence-gated routing, cycle
39) to PR #351 (confidence-degradation price curve at the
feedback seat, cycles 38/36) and PR #343 (CARE-OPD
collection-layer gating).

The chain so far. #377 (PROVEN there) worked in
#347/#372's world, where the feedback seat provably
cannot buy the coverage-bound tail: routing the
gated-out tail states through COLLECTION (student-seeded,
confidence-gated, first-class one-hot teacher targets)
bought tail utility +0.562 over the gated feedback
baseline at imported error exactly 0.000 -- at PERFECT
confidence informativeness, a stated gift (its gift
(v): the teacher's confidence separates its planted
unreliable subset exactly). Its controls priced the
endpoints: ungated collection imports exactly the
planted teacher error (0.300) while still gaining
+0.512, and a SHUFFLED-confidence collection gate
imports 0.204 and gains only +0.362 -- the gate is the
signal. #351 (PROVEN there) swept the variable #377
held at its gift endpoint, but at the FEEDBACK seat:
degrading confidence quality along a pooled-marginal
mixture knob (below), feedback imported error rose
monotonically (0.000 / 0.225 / 0.425 / 0.650 / 0.796 at
p = 1.00 / 0.75 / 0.50 / 0.25 / 0.00) and degraded
STRICTLY FASTER than #351's collection-layer curve at
every degraded level -- densification amplifies
whatever the gate lets through.

CHAIN QUESTION: does the collection ROUTE of #377
inherit a confidence price curve of the same family?
As the collection gate's confidence quality degrades
from #377's perfect endpoint toward zero signal:
(a) the routed arm's imported error rises monotonically
from 0.000 toward the zero-signal (shuffled) level;
(b) its tail-utility gain falls monotonically from
+0.562; (c) the routing advantage -- tail gain at
imported error <= 0.01 -- survives down to a named
confidence-quality level and is gone at zero signal
(price the boundary); (d) BRIDGE: at perfect confidence
the apparatus replicates #377's routed arm (+0.562 /
0.000) and at zero signal it replicates #377's shuffled
arm (~0.204 imported). If the collection curve is
flatter or steeper than #351's feedback curve at
matched degradation, that comparison is a finding
either way.

Toy operationalization: #377's world and arms VERBATIM
(same planted world, kernel densifier, fallback rule,
student, teacher plant: 120 states in 24 clusters of 5,
C = 6; sparse verifier labels 2 of 5 per cluster; 6
clusters planted verifier-unreliable; the 30 tail
states collected, 9 of 30 teacher-unreliable at #343's
~30% rate, shortcut label at confidence 0.25-0.55,
reliable correct at 0.82-0.98; per-state logit table,
60 full-batch SGD steps at LR 0.3, feedback soft
targets and accepted collection one-hot targets in a
single summed loss; feedback held at #347's gated
setting throughout, so the collection seat is the only
thing that varies). ONE new variable, #351's knob
applied to the COLLECTION seat's confidences: each
collected state's confidence is drawn from its own
reliability group's range with probability p, and from
the POOLED marginal (the two ranges mixed at the
tail's reliable share 21/30, drawn blind to
reliability) with probability 1 - p. The pooled
distribution of confidences -- and the gate's expected
drop count -- is identical at every level; only the
correlation between confidence and teacher reliability
varies. Levels: perfect p = 1.00, vhigh p = 0.90,
high p = 0.75, medium p = 0.50, low p = 0.25,
noise p = 0.00 (the #351 landmarks plus one near-top
level to price the boundary in (c)). 8 seeds, identical
worlds (#377's seed set).

Arms (per seed): gated (feedback baseline, no
collection), nofb (utility zero point), coll_gated /
coll_ungated / coll_shuffled (#377's three collection
arms, verbatim -- the bridge), and lvl_<name> for each
knob level (gated feedback + collection route gated by
the degraded confidences). Readouts (#377's): imported
error (hard: fraction of tail states predicted as the
planted wrong label), utility HEAD and TAIL (accuracy
minus nofb), tail soft fit, collection coverage and
collection admission precision.

Modeling gifts, stated plainly: (i)-(vii) inherited
from #377 verbatim -- confidence separates the planted
subsets exactly at the perfect endpoint (so lvl_perfect
must equal coll_gated, and does, readout-for-readout);
cluster-mates share a true label; both plants are
planted with known ground truth and are independent of
each other; the student is a per-state logit table, so
the seats share parameters only through the densifier's
targets and cannot interfere (head utility is 0.818 at
every level, verified below). (viii) NEW, the knob
gift (#351's gift (i), restated for this seat):
confidence quality is a CONSTRUCTION knob -- a planted
correlation between the confidence draw and teacher
reliability via the mixture above. Real teacher
confidence is not a mixture of two known ranges; the
levels are ordered landmarks, not measurements of any
real signal, and where a real signal lands on this
curve is exactly what a planted knob cannot measure.
(ix) The cross-curve comparison with #351's feedback
curve compares 8-seed MEAN curves across DIFFERENT
worlds (#351's gift (ii)): #351's feedback imported
error is a fraction of its 30 unreliable-cluster
states (ungated 0.967), this test's is a fraction of
the 30 tail states of which only 9 can import (ungated
collection 0.300). The comparison is therefore made on
both the raw axis and the normalized axis (each
level's imported error divided by its own seat's
ungated imported error); per-seed cross-test gaps are
not meaningful and are not asserted.

Demonstrated shape asserted below (verdict PROVEN,
all four legs): (d) the bridge is exact -- coll_gated
replicates #377 cell-for-cell (tail +0.562 at imported
0.000 on every seed, per-seed utilities identical),
coll_shuffled imports 0.204, coll_ungated exactly
0.300, and lvl_perfect equals coll_gated on every
readout. (a) Imported error rises monotonically along
the #351 landmarks: 0.000 / 0.033 / 0.096 / 0.150 /
0.217 (perfect / high / medium / low / noise), ending
at the shuffled arm's price (0.204; |diff| 0.013) --
the knob's zero-signal endpoint IS #377's shuffled
control, cross-checking the knob at this seat. The
near-top vhigh level imports 0.038, within noise of
high's 0.033 (a 0.005 gap = ~1 state in 240; the two
top degraded levels are not separated and monotonicity
is asserted on the landmarks, not smoothed over).
(b) Tail-utility gain falls monotonically at EVERY
level, vhigh included: +0.562 / +0.533 / +0.508 /
+0.454 / +0.400 / +0.362, ending exactly at the
shuffled arm's +0.362. NOTE, against the claim as
posed: the gain does not stop at the ungated arm's
+0.512 -- it falls PAST it (crossed by p = 0.75),
because a degraded gate drops reliable labels at
random as well as leaking unreliable ones, and dropped
reliable coverage costs more utility than the leaked
error alone would suggest; the ungated arm, which
keeps all reliable coverage, is not the floor of this
curve -- the zero-signal gate is. (c) The boundary is
at the top: the imported <= 0.01 budget is met ONLY at
perfect informativeness. At vhigh (p = 0.90, a 10%
signal loss) imported error is already 0.038, and
every degraded level sits above 0.03 -- in this toy
the collection route's error budget demands
essentially the gift itself. The GAIN, by contrast,
degrades gracefully: at medium (p = 0.50) the route
still buys +0.454 of tail utility, it just pays 0.096
imported error for it. Budget fragile, gain robust --
that asymmetry is the price this test names.
Comparison with #351's feedback curve at matched
degradation (finding, as measured): the collection
curve is FAR FLATTER on the raw axis (high / medium /
low / noise: 0.033 / 0.096 / 0.150 / 0.217 vs feedback's
0.225 / 0.425 / 0.650 / 0.796) and flatter on the
normalized axis too (share of own ungated imported:
0.11 / 0.32 / 0.50 / 0.72 vs feedback's 0.23 / 0.44 /
0.67 / 0.82) -- the same ordering #351 found between
its two layers, reproduced at the routing seat: at
collection a leaked wrong label fits exactly ONE
state, at feedback it is smeared across its cluster,
so the same per-label gate leakage buys less imported
error here at every degraded level. On the normalized
axis this curve is of #351's collection family
(0.148 / 0.312 / 0.528 / 0.631 there; 0.11 / 0.32 /
0.50 / 0.72 here).

Measured on pop-os (torch, particlegan 0.10.1), 8
seeds, means (arm: imported / utility tail /
utility head / tail soft fit / collection coverage /
collection admission):
  gated:          0.000 / +0.000 / +0.818 / 0.167 / --    / --
  coll_gated:     0.000 / +0.562 / +0.818 / 0.713 / 0.700 / 1.000
  lvl_perfect:    0.000 / +0.562 / +0.818 / 0.713 / 0.700 / 1.000
  lvl_vhigh:      0.038 / +0.533 / +0.818 / 0.674 / 0.696 / 0.947
  lvl_high:       0.033 / +0.508 / +0.818 / 0.665 / 0.679 / 0.951
  lvl_medium:     0.096 / +0.454 / +0.818 / 0.604 / 0.675 / 0.863
  lvl_low:        0.150 / +0.400 / +0.818 / 0.566 / 0.692 / 0.786
  lvl_noise:      0.217 / +0.362 / +0.818 / 0.520 / 0.713 / 0.697
  coll_shuffled:  0.204 / +0.362 / +0.818 / 0.522 / 0.700 / 0.708
  coll_ungated:   0.300 / +0.512 / +0.818 / 0.666 / 1.000 / 0.700

Iteration log (one refinement per round):
  1. Baseline construction (#377 apparatus verbatim +
     #351 pooled-marginal knob on the collection seat,
     6 levels incl. vhigh p = 0.90): bridge EXACT
     (coll_gated +0.562 @ 0.000, shuffled 0.204,
     ungated 0.300, lvl_perfect == coll_gated); tail
     gain monotone at every level; imported monotone
     on the #351 landmarks; ONE flaw: vhigh imported
     0.038 vs high 0.033 -- a 0.005 inversion at the
     top, within noise.
  2. Boundary read (no code change): the imported
     <= 0.01 budget is met only at perfect -- vhigh's
     0.038 means a 10% signal loss already breaks it;
     the boundary sits between p = 1.00 and p = 0.90,
     nearer the gift than the claim hoped. Gain at
     medium still +0.454: budget fragile, gain robust.
  3. Stream robustness (diagnostic ONLY, knob rng
     streams shifted 30000 -> 40000): landmark
     monotonicity and the boundary reproduce (imp
     0.000 / 0.062 / 0.138 / 0.163 / 0.229; vhigh 0.021
     > 0.01; noise 0.229 vs shuffled 0.204; gain
     0.562 -> 0.396). No stream was selected for the
     final test; round-1 streams ship.
  4. Assertion encoding (the round-1 refinement):
     strict imported-error monotonicity asserted on
     the #351 landmark levels only; vhigh asserted as
     the boundary probe (imported > 0.02, below
     medium's) instead of being forced into the
     monotone chain -- the inversion is stated, not
     smoothed. Margins encoded at exactly the
     demonstrated values, never widened.
  5. Final assembly: assertions as demonstrated;
     verdict PROVEN on all four legs with the (b)
     correction noted (gain falls past the ungated
     arm's gain to the zero-signal level); skip-gate
     verified against the broken particlegan stub
     (module-level skip, no collection errors).

What is NOT asserted: the anchors' paper numbers, any
real teacher's position on this curve (gift (viii)),
any claim about a teacher whose errors are CORRELATED
with the verifier's (the plants are independent by
construction, as in #377), anything about interference
through shared adapter weights (gift (vii)), collection
costs (not modelled, as in #377), and the vhigh/high
separation (within noise, round 1). Pure torch toy on
CPU, single-threaded, seeded. Skips cleanly when the
installed particlegan does not provide the EMPF recipe
(the house guard for this paper-test family, PR #273's
guarded-import pattern).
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
# #377's apparatus, verbatim, plus #351's confidence knob
# applied to the collection seat.
C = 6                # label classes
N_CLUST = 24         # state clusters (neighbourhoods)
PER = 5              # states per cluster
N = N_CLUST * PER    # 120 states
DIM = 8              # embedding dimension
LAB_PER_CLUST = 2    # verifier-labelled states per cluster (sparse)
N_UNREL_CLUST = 6    # planted unreliable-verifier clusters
THRESH = 0.70        # confidence gate threshold (both seats)
SIGMA = 1.1          # densifier kernel width (operating width)
NOISE = 0.35         # within-cluster embedding noise
CENT_SCALE = 1.6     # cluster centroid spread
W0 = 0.5             # default pseudo-count in the densifier
COV_EPS = 0.5        # coverage floor on retained kernel mass
STEPS = 60           # full-batch SGD steps on the targets
LR = 0.3
N_TAIL = N_UNREL_CLUST * PER  # 30 collected (tail) states
K_TEACH_UNREL = 9    # teacher-unreliable collected states (#343's ~30%)
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
LEVELS = (("perfect", 1.00), ("vhigh", 0.90), ("high", 0.75),
          ("medium", 0.50), ("low", 0.25), ("noise", 0.00))
LANDMARKS = ("perfect", "high", "medium", "low", "noise")
# #351's feedback curve (8-seed means, its docstring table):
# the matched-degradation comparison constants.
FB351 = {"high": 0.225, "medium": 0.425, "low": 0.650, "noise": 0.796}
FB351_UNGATED = 0.967


def _build_world(seed):
    """Planted world (#377's, verbatim)."""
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
    wrong = np.array([1 if t != 1 else 2 for t in y])
    return dict(emb=emb, y=y, cl_of=cl_of, unrel_cl=unrel_cl,
                labeled=labeled, verdict=verdict, conf=conf, wrong=wrong)


def _build_teacher(world, seed):
    """The collection layer's plant (#377's, verbatim): a
    teacher who labels the student-seeded tail states
    directly; K_TEACH_UNREL of them planted unreliable
    (shortcut label, low confidence), the rest correct at
    high confidence. Separate rng stream, so the world
    above is bit-identical to #377's."""
    rng = np.random.default_rng(20000 + seed)
    y, cl_of = world["y"], world["cl_of"]
    tail = np.array([i for i in range(N) if cl_of[i] in world["unrel_cl"]])
    unrel = set(
        rng.choice(tail, size=K_TEACH_UNREL, replace=False).tolist())
    tlab, tconf = {}, {}
    for i in tail:
        i = int(i)
        if i in unrel:
            tlab[i] = 1 if y[i] != 1 else 2
            tconf[i] = float(rng.uniform(0.25, 0.55))
        else:
            tlab[i] = int(y[i])
            tconf[i] = float(rng.uniform(0.82, 0.98))
    return [int(i) for i in tail], tlab, tconf


def _kernel(emb):
    d2 = ((emb[:, None, :] - emb[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-d2 / (2 * SIGMA ** 2))


def _densify(W, world, retained):
    """Project retained verdicts onto all states (#377's,
    verbatim). Returns (targets, retained kernel mass)."""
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


def _train(tgt, tot, coll=None, train_below_floor=False):
    """Per-state logit table trained by full-batch SGD
    (#377's, verbatim): feedback soft targets of covered
    states plus accepted collection states' one-hot
    teacher targets as FIRST-CLASS targets in the same
    summed loss."""
    logits = torch.zeros(N, C, dtype=torch.float64,
                         requires_grad=True)
    opt = torch.optim.SGD([logits], lr=LR)
    target = torch.tensor(tgt, dtype=torch.float64)
    active = torch.tensor(
        (tot >= COV_EPS) | train_below_floor, dtype=torch.bool)
    coll_idx = sorted(coll) if coll else []
    if coll_idx:
        coll_pos = torch.tensor(coll_idx, dtype=torch.long)
        coll_tgt = torch.zeros(len(coll_idx), C, dtype=torch.float64)
        for k, i in enumerate(coll_idx):
            coll_tgt[k, coll[i]] = 1.0
    for _ in range(STEPS):
        opt.zero_grad()
        logp = torch.log_softmax(logits, dim=1)
        loss = -(target[active] * logp[active]).sum()
        if coll_idx:
            loss = loss - (coll_tgt * logp[coll_pos]).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        probs = torch.softmax(logits, dim=1).numpy()
        pred = logits.argmax(dim=1).numpy()
    return pred, probs


def _informative(rng, hi):
    return rng.uniform(0.82, 0.98) if hi else rng.uniform(0.25, 0.55)


def _draw_conf(rng, rel, p, hi_share):
    """#351's confidence-quality knob, applied to the
    collection seat: with probability p the confidence is
    drawn from the state's own reliability range; with
    probability 1 - p from the pooled marginal
    (reliability-blind). The pooled marginal -- and so
    the gate's expected drop count -- is identical at
    every level; only the correlation with teacher
    reliability varies."""
    if rng.random() < p:
        return _informative(rng, rel)
    return _informative(rng, rng.random() < hi_share)


def _run_seed(seed):
    world = _build_world(seed)
    W = _kernel(world["emb"])
    y, wrong = world["y"], world["wrong"]
    cl_of = world["cl_of"]
    unrel_mask = np.array([cl_of[i] in world["unrel_cl"] for i in range(N)])
    rel_mask = ~unrel_mask
    lab = [int(j) for j in world["labeled"]]
    conf = world["conf"]
    tail, tlab, tconf = _build_teacher(world, seed)

    gated_ret = {j for j in lab if conf[j] >= THRESH}
    tgt, tot = _densify(W, world, gated_ret)
    covered = tot >= COV_EPS

    rng = np.random.default_rng(10000 + seed)
    tc = np.array([tconf[i] for i in tail])
    sh = tc.copy()
    rng.shuffle(sh)
    sh_conf = {tail[k]: float(sh[k]) for k in range(len(tail))}

    colls = {
        "coll_gated": {i: tlab[i] for i in tail if tconf[i] >= THRESH},
        "coll_ungated": {i: tlab[i] for i in tail},
        "coll_shuffled": {i: tlab[i] for i in tail
                          if sh_conf[i] >= THRESH},
    }
    rel_of = {i: tlab[i] == y[i] for i in tail}
    hi_share = float(np.mean([rel_of[i] for i in tail]))
    for li, (name, p) in enumerate(LEVELS):
        krng = np.random.default_rng(30000 + seed * 131 + li)
        dconf = {i: float(_draw_conf(krng, rel_of[i], p, hi_share))
                 for i in tail}
        colls[f"lvl_{name}"] = {i: tlab[i] for i in tail
                                if dconf[i] >= THRESH}

    out = {}
    arms = ["gated", "nofb"] + sorted(colls)
    for arm in arms:
        entry = {}
        if arm == "gated":
            entry["adm"] = float(np.mean(
                [world["verdict"][j] == y[j] for j in gated_ret]))
            entry["tgt_hard"] = float(np.mean(
                tgt[covered].argmax(axis=1) == y[covered]))
            entry["tgt_soft"] = float(np.mean(tgt[covered, y[covered]]))
            entry["cov_tail"] = float(np.mean(covered[unrel_mask]))
            pred, probs = _train(tgt, tot, coll=None)
        elif arm == "nofb":
            t2, tot2 = _densify(W, world, set())
            pred, probs = _train(t2, tot2, coll=None)
        else:
            coll = colls[arm]
            entry["coll_cov"] = len(coll) / N_TAIL
            entry["coll_adm"] = float(np.mean(
                [tlab[i] == y[i] for i in coll]))
            pred, probs = _train(tgt, tot, coll=coll)
        entry["acc_head"] = float(np.mean(pred[rel_mask] == y[rel_mask]))
        entry["acc_tail"] = float(
            np.mean(pred[unrel_mask] == y[unrel_mask]))
        entry["imp_hard"] = float(np.mean(
            pred[unrel_mask] == wrong[unrel_mask]))
        entry["soft_tail"] = float(np.mean(
            probs[unrel_mask, y[unrel_mask]]))
        out[arm] = entry
    for arm in arms:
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


def test_bridge_replicates_377(results):
    # LEG (d), first half: the apparatus must land on
    # #377's numbers before any price is read. Gated
    # baseline: admission 1.000, soft ~ 0.722, imported
    # 0.000, tail coverage 0.000. Routed arm: tail
    # +0.562 (every seed's utility identical to #377's
    # run) at imported exactly 0.000 on every seed.
    # Controls: ungated collection imports exactly the
    # planted 0.300 on every seed; shuffled imports
    # 0.204 (every seed 0.167-0.267).
    for s in SEEDS:
        assert results[s]["gated"]["adm"] == 1.0
        assert results[s]["gated"]["imp_hard"] < 0.05
        assert results[s]["gated"]["cov_tail"] == 0.0
        assert results[s]["coll_gated"]["imp_hard"] < 0.01
        assert abs(results[s]["coll_ungated"]["imp_hard"] - 0.30) < 0.01
    assert 0.70 < _mean(results, "gated", "tgt_soft") < 0.74
    gain = (_mean(results, "coll_gated", "util_tail")
            - _mean(results, "gated", "util_tail"))
    assert 0.53 < gain < 0.59
    assert abs(_mean(results, "coll_shuffled", "imp_hard") - 0.204) < 0.03
    assert abs(_mean(results, "coll_shuffled", "util_tail") - 0.362) < 0.03
    assert abs(_mean(results, "coll_ungated", "util_tail") - 0.512) < 0.03


def test_perfect_level_replicates_routed_arm(results):
    # LEG (d), second half: the knob at p = 1.00 draws
    # only from each state's own reliability range, so
    # its gate accepts exactly #377's routed set -- the
    # sweep's top endpoint IS the bridge arm, readout
    # for readout (gift (i) at this seat).
    for s in SEEDS:
        assert (results[s]["lvl_perfect"]["imp_hard"]
                == results[s]["coll_gated"]["imp_hard"])
        assert abs(results[s]["lvl_perfect"]["util_tail"]
                   - results[s]["coll_gated"]["util_tail"]) < 0.01
    assert _mean(results, "lvl_perfect", "coll_adm") == 1.0
    assert _mean(results, "lvl_perfect", "coll_cov") == 0.70


def test_imported_error_rises_monotonically(results):
    # LEG (a): along the #351 landmarks, imported error
    # rises strictly level by level (demonstrated
    # 0.000 / 0.033 / 0.096 / 0.150 / 0.217; smallest
    # step 0.033), from the gated arm's 0.000 toward the
    # zero-signal level. The vhigh probe (0.038) sits
    # above perfect and below medium; its 0.005 gap to
    # high is within noise and is NOT asserted as a
    # separation (round 1 of the iteration log).
    curve = [_mean(results, f"lvl_{n}", "imp_hard") for n in LANDMARKS]
    for a, b in zip(curve, curve[1:]):
        assert b > a + 0.02
    vh = _mean(results, "lvl_vhigh", "imp_hard")
    assert vh > 0.02
    assert vh < _mean(results, "lvl_medium", "imp_hard") - 0.03


def test_tail_gain_falls_monotonically(results):
    # LEG (b): tail-utility gain falls at EVERY level,
    # vhigh included (demonstrated +0.562 / +0.533 /
    # +0.508 / +0.454 / +0.400 / +0.362; smallest step
    # 0.025), ending at the shuffled arm's gain -- PAST
    # the ungated arm's +0.512, which the curve crosses
    # by p = 0.75 (round-1 correction to the claim as
    # posed: the zero-signal gate, not the ungated arm,
    # is this curve's floor).
    names = [n for n, _ in LEVELS]
    curve = [_mean(results, f"lvl_{n}", "util_tail") for n in names]
    for a, b in zip(curve, curve[1:]):
        assert a > b + 0.01
    assert curve[0] - curve[-1] > 0.15
    assert (_mean(results, "lvl_high", "util_tail")
            < _mean(results, "coll_ungated", "util_tail"))
    assert abs(curve[-1]
               - _mean(results, "coll_shuffled", "util_tail")) < 0.05


def test_zero_signal_matches_shuffled_control(results):
    # The knob's zero-signal endpoint replicates #377's
    # shuffled arm (leg (d) at the bottom of the curve):
    # imported 0.217 vs 0.204, tail gain +0.362 vs
    # +0.362 -- and both sit strictly below the ungated
    # arm's imported 0.300 (a zero-signal gate still
    # drops ~30% at random; it filters nothing but it
    # does drop).
    imp_n = _mean(results, "lvl_noise", "imp_hard")
    imp_s = _mean(results, "coll_shuffled", "imp_hard")
    assert abs(imp_n - imp_s) < 0.05
    assert imp_n < _mean(results, "coll_ungated", "imp_hard") - 0.05
    assert (_mean(results, "lvl_noise", "coll_adm")
            < _mean(results, "lvl_perfect", "coll_adm") - 0.25)


def test_error_budget_boundary_at_the_top(results):
    # LEG (c), the priced boundary: the routing
    # advantage -- tail gain at imported <= 0.01 -- is
    # met ONLY at perfect informativeness (gain +0.562
    # at imported 0.000). At vhigh (p = 0.90) imported
    # error is already 0.038 and every degraded level
    # exceeds 0.02: the budget boundary sits between
    # p = 1.00 and p = 0.90. The gain degrades
    # gracefully where the budget does not: at medium
    # the route still buys +0.454 while paying 0.096.
    assert _mean(results, "lvl_perfect", "imp_hard") <= 0.01
    assert (_mean(results, "lvl_perfect", "util_tail")
            - _mean(results, "gated", "util_tail")) > 0.50
    for name, _ in LEVELS[1:]:
        assert _mean(results, f"lvl_{name}", "imp_hard") > 0.02
    assert _mean(results, "lvl_medium", "util_tail") > 0.40
    assert _mean(results, "lvl_medium", "imp_hard") > 0.05


def test_collection_curve_flatter_than_feedback_351(results):
    # The cross-curve finding, as measured: at matched
    # degradation the collection-routing curve sits far
    # below #351's feedback curve on the raw axis
    # (demonstrated gaps 0.192 / 0.329 / 0.500 / 0.579)
    # AND on the normalized axis -- each level's
    # imported error as a share of its own seat's
    # ungated imported error (collection demonstrated
    # 0.11 / 0.32 / 0.50 / 0.72 vs feedback's 0.23 /
    # 0.44 / 0.67 / 0.82). Different worlds (gift (ix)):
    # mean curves compared, never per-seed gaps.
    ung = _mean(results, "coll_ungated", "imp_hard")
    for name in ("high", "medium", "low", "noise"):
        coll = _mean(results, f"lvl_{name}", "imp_hard")
        assert FB351[name] - coll > 0.15
        assert (FB351[name] / FB351_UNGATED
                - coll / ung) > 0.05


def test_head_utility_untouched_at_all_levels(results):
    # The composition stays clean down the whole curve:
    # degrading the COLLECTION gate never perturbs head
    # utility (the seats do not interfere, gift (vii)) --
    # demonstrated identical (+0.818) at every level.
    for name, _ in LEVELS:
        assert abs(_mean(results, f"lvl_{name}", "util_head")
                   - _mean(results, "gated", "util_head")) < 0.02
