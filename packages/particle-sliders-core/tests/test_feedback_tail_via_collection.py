"""CPU gate for the tail-via-collection claim -- the
chain test joining PR #372 (soft-mass correction at the
feedback seat, cycle 38) to PR #347 (feedback-layer
confidence gate) and PR #343 (CARE-OPD collection-layer
gating). #372 closed the feedback seat's last channel:
post-densification correction recovers soft target mass
but tail utility does not move (delta exactly 0.000 on
every seed), because under #347's gate the tail's
coverage is 0.000 -- the tail is COVERAGE-bound, not
mass-bound, and the only feedback-seat channel that
reaches it (training dropped states on densifier
residue) re-imports 0.250 and drives tail utility to
-0.133. This test decides whether the tail can be
bought at the OTHER seat: collection.

The chain, layer by layer. The distillation loop's
missing rollout loop (see #343 / #347 / #367 / #372)
has a FEEDBACK layer (#347, PROVEN there): a verifier's
sparse verdicts are confidence-GATED before Gaussian-
kernel densification (sigma = 1.1) projects them onto
all states; the gate removed ALL planted imported
error (0.000 hard, exactly the oracle gate), and
states whose retained kernel mass falls below
COV_EPS = 0.5 receive NO supervision (the fallback
rule -- #347's seam 2: training them on densifier
leakage re-imports 0.250). It also has a COLLECTION
layer (#343, PROVEN there): student-seeded collection
reaches states teacher-only collection misses (tail
accuracy 0.167 -> 0.731 gated), because the student's
own rollouts visit them; teacher labels on collected
states are confidence-GATED before they supervise,
which removed ALL imported error there too (1.000 ->
0.000, exactly the oracle), with a shuffled-confidence
control pricing the gate's signal (0.682 imported).

CHAIN QUESTION: in #347/#372's world -- where the
feedback seat provably cannot buy the tail at any
acceptable price -- does a COLLECTION route for the
dropped (planted-unreliable) neighbourhoods buy it?
Claim as posed, four legs: (a) the collection-routed
arm gains tail utility >= +0.10 over the gated
feedback baseline at imported error <= 0.01 above the
gated arm's 0.000; (b) the feedback-routed (fallback-
breaking) arm reproduces #372's price (imported
~ 0.250, tail ~ -0.133) as a bridge; (c) the
collection route WITHOUT its confidence gate imports
error (the gate is priced at the collection seat in
this world too); (d) a shuffled-confidence collection
gate prices the signal (imported error between the
gated and ungated collection arms).

Toy operationalization: #347/#372's apparatus VERBATIM
(same world, kernel, densifier, fallback rule,
student, gate), plus ONE new instrument: a collection
route over the 30 tail states (the 6 planted-
unreliable clusters x 5 states -- exactly the states
the feedback gate routes to no supervision). The
student is seeded on those states (its rollouts reach
them; that is what student-seeded means here), a
TEACHER labels each collected state directly (no
densification -- collection targets are first-class,
NOT densifier residue), and the label supervises only
if it passes the collection seat's gate. 120 states in
24 clusters of 5 sharing one true label, C = 6; sparse
verifier labels 2 of 5 per cluster (48 verdicts); 6
clusters planted verifier-unreliable (shortcut label,
confidence 0.25-0.55); reliable verdicts correct,
confidence 0.82-0.98. Student: per-state logit table,
60 full-batch SGD steps at LR 0.3, losses summed over
feedback-covered states (soft densified targets) and
accepted collection states (one-hot teacher targets)
in a single loss. 8 seeds, identical worlds.

The teacher's plant (the adaptation, stated plainly):
the teacher is a DIFFERENT seat from the verifier, so
its unreliability is planted per-state on the
collected pool, #343-style, not inherited from the
verifier's per-cluster plant: 9 of the 30 collected
states (30%, #343's planted rate 22/72) are teacher-
unreliable -- the same shortcut label (class 1, or
class 2 where the truth is 1) at low confidence
(0.25-0.55); the other 21 are labelled correctly at
high confidence (0.82-0.98). The verifier's plant
decides which states feedback cannot reach; the
teacher's plant decides what collection must gate.
Neither plant leaks into the other: the world, the
verdicts and the feedback arms are bit-identical to
#372's (the baseline test below replicates its table).

Arms (feedback held at #347's gated setting wherever
a collection route is present, so the collection seat
is the only thing that varies):
  (a) gated        -- confidence >= 0.70 retained,
                      densified, fallback rule on
                      (baseline; must replicate
                      #347/#372: imported 0.000, soft
                      ~ 0.722, tail utility 0.000).
  (b) leak         -- gated feedback + below-floor
                      states trained on densifier
                      residue (the fallback-breaking
                      bridge; must replicate #372's
                      price: imported ~ 0.250, tail
                      utility ~ -0.133).
  (c) coll_gated   -- (a) + collection route, teacher
                      labels with confidence >= 0.70
                      accepted as first-class targets.
  (d) coll_ungated -- (a) + collection route, all 30
                      teacher labels accepted.
  (e) coll_shuffled-- (a) + collection route, gate
                      applied to a per-seed permutation
                      of the collection confidences
                      (same number dropped, no signal).
  (f) ungated      -- all 48 verdicts densified
                      (feedback control, as in #372).
  (g) oracle       -- drops exactly the planted
                      verifier subset (reference;
                      equals (a) by gift (i)).
  (h) nofb         -- no feedback, no collection;
                      utility's zero point.

Readouts (#367's amended protocol, extended to the
collection channel): admission precision (feedback)
and collection admission precision (accepted teacher
labels correct); SOFT target mass vs ground truth on
feedback-covered states, plus tail soft fit (mean
post-training probability of the true label over tail
states); HARD target precision; utility HEAD and TAIL
separately (post-training accuracy minus nofb, split
by reliable / planted-unreliable clusters); IMPORTED
ERROR (hard, #347's definition: fraction of
unreliable-cluster states predicted as the planted
wrong label); feedback tail coverage and collection
tail coverage.

Modeling gifts, stated plainly: (i)-(iv) inherited
from #347/#372 verbatim: confidence separates the
planted verifier subset exactly by construction, so
gated == oracle on every feedback readout; cluster-
mates share a true label; the unreliable subset,
shortcut label and geometry are PLANTED with known
ground truth; the student is a per-state logit table,
so states share parameters ONLY through the
densifier's targets. (v) NEW, the teacher gift: the
collection teacher's confidence also separates its
planted subset exactly (same non-overlapping ranges),
so the collection gate coincides with its oracle too;
the honest price of each seat's signal is its
shuffled control, not an oracle gap (zero by
construction at both seats). (vi) The student-seeded
pool is operationalized as exactly the dropped
neighbourhoods' 30 states: in #343 the pool was all
student-induced states; here student-induced-only is
the tail by the fallback rule's construction (tail
coverage under the gate is 0.000, head coverage is
near-total), so the pools coincide up to the ~2
uncovered head states, which this toy does not
collect. (vii) Collection targets are one-hot teacher
labels (#343's form) trained in the same summed
full-batch loss as the densified soft targets; the
logit table's rows are independent, so the two seats
cannot interfere here -- with a shared adapter they
could, and that interaction is untested.

Demonstrated shape asserted below (verdict PROVEN,
all four legs): (a) collection-routed tail utility
+0.562 over the gated baseline's +0.000 (every seed
>= +0.433), at imported error exactly 0.000 on every
seed -- the claim's +0.10 bar cleared fivefold at
zero error cost, with head utility unchanged (+0.818,
the seats do not interfere, gift (vii)) and tail
soft fit lifted 0.167 -> 0.713: the tail was never
mass-bound or gate-bound, it was ROUTE-bound, and
the collection route is the route. (b) The bridge
replicates #372's price on the nose: leak imported
error 0.250, tail utility -0.133 (means) -- the
feedback seat's only tail channel still costs
exactly what #372 measured. (c) Ungated collection
imports exactly the planted teacher error: 0.300 on
every seed (= 9/30, the planted subset fitted to its
wrong label), while still gaining tail utility
(+0.512) -- coverage without the gate buys the tail
AND the error; the gate is what separates them, and
the gated arm's tail utility is at or above the
ungated arm's on every seed (dropped unreliable
states fall back to the default, right on the
class-0 share, instead of being fitted wrong -- the
#343 shape, reproduced at this seat). (d) The
shuffled collection gate imports 0.204 (every seed
0.167-0.267, strictly between the gated 0.000 and
the ungated 0.300) and its tail utility (+0.362)
falls below both real-gate arms: the collection
gate, like the feedback gate, is the SIGNAL.

Measured on pop-os (torch, particlegan 0.10.1), 8
seeds, means (arm: admission / target hard / target
soft / utility head / utility tail / imported hard):
  ungated:       0.750 / 0.750 / 0.555 / +0.819 / -0.183 / 0.967
  gated:         1.000 / 0.996 / 0.722 / +0.818 /  0.000 / 0.000
  leak:          1.000 / 0.996 / 0.722 / +0.836 / -0.133 / 0.250
  oracle:        1.000 / 0.996 / 0.722 / +0.818 /  0.000 / 0.000
  nofb:          --    / --    / --    /  0.000 /  0.000 / 0.000
Collection readouts (arm: collection coverage /
collection admission / tail soft fit):
  coll_gated:    0.700 / 1.000 / 0.713   tail +0.562, imp 0.000
  coll_ungated:  1.000 / 0.700 / 0.666   tail +0.512, imp 0.300
  coll_shuffled: 0.700 / 0.708 / 0.522   tail +0.362, imp 0.204
Tail coverage under the feedback gate: 0.000 on
every seed (the hole collection fills).

Iteration log (one refinement per round):
  1. Baseline construction (teacher plant 9/30 at
     #343's ~30% rate, one-hot collection targets in
     the summed loss): ALL FOUR legs pass at first
     attempt -- coll_gated tail +0.562 at imported
     0.000, bridge exact (0.250 / -0.133), ungated
     collection imported exactly 0.300, shuffled
     0.204 between. Baseline and bridge replicate
     #372's table cell-for-cell.
  2. Convergence check ONLY (STEPS 60 -> 120): every
     readout identical to 3 decimals in every arm --
     60 steps is at equilibrium; no margin is a
     training-length artifact.
  3. Teacher-unreliability sensitivity (diagnostic
     ONLY, plant 5/30 then 15/30): gated collection
     tail +0.683 / +0.412 at imported 0.000 in both;
     ungated imported exactly 5/30 / 15/30; shuffled
     between in both. The claim is not tuned to the
     planted rate; 9/30 kept (it is #343's rate and
     the mid-range case).
  4. Stream robustness (diagnostic ONLY, teacher
     plant and shuffle moved to fresh rng streams):
     coll_gated +0.571 at imported 0.000, ungated
     exactly 0.300, shuffled 0.225 between. No
     stream was selected for the final test.
  5. Final assembly: assertions encoded at exactly
     the demonstrated margins (never widened); the
     claim asserted as PROVEN on all four legs;
     skip-gate verified against the broken
     particlegan stub (module-level skip, no
     collection errors).

What is NOT asserted: the anchors' paper numbers,
any claim about real teachers or verifiers (noisy
or miscalibrated confidence at either seat -- gifts
(i) and (v) -- , non-planted errors), any claim that
collection helps where the teacher's errors are
CORRELATED with the verifier's (the two plants here
are independent by construction; a teacher who
shares the verifier's shortcut on the same states
would shrink the gated gain toward the shuffled
arm's), anything about smearing or interference
through shared adapter weights (gift (vii)), and
any claim about collection costs (rollout and
teacher-labelling budgets are not modelled here --
#343 priced coverage in states reached, not in
dollars). Pure torch toy on CPU, single-threaded,
seeded. Skips cleanly when the installed particlegan
does not provide the EMPF recipe (the house guard
for this paper-test family, PR #273's guarded-import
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
# #347/#372's apparatus, verbatim, plus the collection plant.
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
ARMS = ("ungated", "gated", "leak", "coll_gated", "coll_ungated",
        "coll_shuffled", "oracle", "nofb")


def _build_world(seed):
    """Planted world (#347's, verbatim)."""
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
    """The collection layer's plant (NEW): a teacher who
    labels the student-seeded tail states directly. Its
    unreliability is planted per-state (#343-style) on
    K_TEACH_UNREL of the N_TAIL collected states -- the
    same shortcut label at low confidence; the rest are
    correct at high confidence. A separate rng stream,
    so the #347 world above is bit-identical to #372's.
    Returns (tail state list, teacher label dict,
    teacher confidence dict)."""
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
    """Project retained verdicts onto all states (#347's,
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
    """Per-state logit table trained by full-batch SGD.
    Feedback channel (#347's, verbatim): the dense soft
    targets of the covered states (all states, if
    train_below_floor -- the leak diagnostic). Collection
    channel (NEW): coll maps state -> teacher label; those
    states are trained on the one-hot teacher target as
    FIRST-CLASS targets in the same summed loss -- never
    on densifier residue. Per-state losses SUMMED (#326
    round-7 lesson)."""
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
    spec = {
        "ungated": (set(lab), None, False),
        "gated": (gated_ret, None, False),
        "leak": (gated_ret, None, True),
        "coll_gated": (gated_ret, colls["coll_gated"], False),
        "coll_ungated": (gated_ret, colls["coll_ungated"], False),
        "coll_shuffled": (gated_ret, colls["coll_shuffled"], False),
        "oracle": ({j for j in lab if cl_of[j] not in world["unrel_cl"]},
                   None, False),
        "nofb": (set(), None, False),
    }
    out = {}
    for arm in ARMS:
        ret, coll, extra = spec[arm]
        entry = {}
        tgt, tot = _densify(W, world, ret)
        covered = tot >= COV_EPS
        entry["cov_tail"] = float(np.mean(covered[unrel_mask]))
        entry["coll_cov"] = (len(coll) / N_TAIL) if coll is not None else 0.0
        if ret:
            entry["adm"] = float(np.mean(
                [world["verdict"][j] == y[j] for j in ret]))
            entry["tgt_hard"] = float(np.mean(
                tgt[covered].argmax(axis=1) == y[covered]))
            entry["tgt_soft"] = float(np.mean(tgt[covered, y[covered]]))
        if coll:
            entry["coll_adm"] = float(np.mean(
                [tlab[i] == y[i] for i in coll]))
        pred, probs = _train(tgt, tot, coll=coll,
                             train_below_floor=extra)
        entry["acc_head"] = float(np.mean(pred[rel_mask] == y[rel_mask]))
        entry["acc_tail"] = float(
            np.mean(pred[unrel_mask] == y[unrel_mask]))
        entry["imp_hard"] = float(np.mean(
            pred[unrel_mask] == wrong[unrel_mask]))
        entry["soft_tail"] = float(np.mean(
            probs[unrel_mask, y[unrel_mask]]))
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


def test_gated_baseline_replicates_347_372(results):
    # The baseline must land on the anchors' numbers
    # before any collection claim is read: admission
    # 1.000 on every seed, soft ~ 0.722, imported error
    # 0.000, tail utility the no-feedback zero, and tail
    # coverage 0.000 on every seed (the hole the
    # collection route is asked to fill).
    for s in SEEDS:
        assert results[s]["gated"]["adm"] == 1.0
        assert results[s]["gated"]["imp_hard"] < 0.05
        assert abs(results[s]["gated"]["util_tail"]) < 0.01
        assert results[s]["gated"]["cov_tail"] == 0.0
    assert 0.70 < _mean(results, "gated", "tgt_soft") < 0.74
    assert _mean(results, "gated", "tgt_hard") > 0.98
    assert _mean(results, "ungated", "imp_hard") > 0.90
    assert _mean(results, "ungated", "util_tail") < -0.10
    assert _mean(results, "ungated", "cov_tail") > 0.90


def test_collection_route_buys_tail_at_no_imported_error(results):
    # LEG (a), the headline: the collection-routed arm
    # gains tail utility +0.562 over the gated baseline
    # (claim bar +0.10; every seed >= +0.433) at
    # imported error exactly 0.000 on every seed --
    # within the claim's +0.01 allowance over the gated
    # arm's 0.000 -- while head utility is unchanged
    # (the seats do not interfere) and tail soft fit is
    # lifted from the 1/C default (0.167) to 0.713.
    for s in SEEDS:
        assert (results[s]["coll_gated"]["util_tail"]
                > results[s]["gated"]["util_tail"] + 0.35)
        assert results[s]["coll_gated"]["imp_hard"] < 0.01
        assert abs(results[s]["coll_gated"]["util_head"]
                   - results[s]["gated"]["util_head"]) < 0.02
    assert (_mean(results, "coll_gated", "util_tail")
            - _mean(results, "gated", "util_tail")) > 0.50
    assert (_mean(results, "coll_gated", "imp_hard")
            <= _mean(results, "gated", "imp_hard") + 0.01)
    assert _mean(results, "coll_gated", "coll_cov") == 0.70
    assert _mean(results, "coll_gated", "coll_adm") == 1.0
    assert _mean(results, "coll_gated", "soft_tail") > 0.65
    assert _mean(results, "gated", "soft_tail") < 0.19


def test_fallback_breaking_bridge_replicates_372_price(results):
    # LEG (b), the bridge: the SAME gated feedback with
    # the fallback rule broken -- below-floor states
    # trained on densifier residue -- reproduces #372's
    # price on the nose (means: imported 0.250, tail
    # utility -0.133). The feedback seat's only tail
    # channel still costs exactly what #372 measured;
    # the collection arm above pays none of it.
    imp = _mean(results, "leak", "imp_hard")
    assert 0.20 < imp < 0.30
    assert imp > _mean(results, "gated", "imp_hard") + 0.15
    util = _mean(results, "leak", "util_tail")
    assert -0.18 < util < -0.08
    assert util < _mean(results, "gated", "util_tail") - 0.08


def test_ungated_collection_prices_the_gate(results):
    # LEG (c): collection WITHOUT the confidence gate
    # imports exactly the planted teacher error --
    # 0.300 on every seed (= K_TEACH_UNREL / N_TAIL,
    # the planted subset fitted to its wrong label) --
    # while still gaining tail utility (+0.512): the
    # coverage is real, the gate is what separates the
    # gain from the error. And the gated arm's tail
    # utility is at or above the ungated arm's on every
    # seed (mean +0.050): dropped unreliable states
    # fall back to the default instead of being fitted
    # wrong (#343's shape, at this seat).
    for s in SEEDS:
        assert abs(results[s]["coll_ungated"]["imp_hard"] - 0.30) < 0.01
        assert (results[s]["coll_gated"]["util_tail"]
                >= results[s]["coll_ungated"]["util_tail"] - 0.001)
    assert (_mean(results, "coll_ungated", "imp_hard")
            > _mean(results, "coll_gated", "imp_hard") + 0.25)
    assert _mean(results, "coll_ungated", "util_tail") > 0.45
    assert (_mean(results, "coll_gated", "util_tail")
            > _mean(results, "coll_ungated", "util_tail") + 0.03)
    assert _mean(results, "coll_ungated", "coll_cov") == 1.0
    assert abs(_mean(results, "coll_ungated", "coll_adm") - 0.70) < 0.01


def test_shuffled_collection_gate_prices_the_signal(results):
    # LEG (d): the gate applied to a permutation of the
    # collection confidences drops the same number of
    # labels with no signal and fails to filter --
    # imported 0.204 (every seed 0.167-0.267), strictly
    # between the true gate's 0.000 and the ungated
    # 0.300, and tail utility +0.362, below BOTH the
    # gated and ungated collection arms. The collection
    # gate is the signal, not the dropping.
    for s in SEEDS:
        assert results[s]["coll_shuffled"]["imp_hard"] > 0.10
    sh = _mean(results, "coll_shuffled", "imp_hard")
    assert sh > _mean(results, "coll_gated", "imp_hard") + 0.15
    assert sh < _mean(results, "coll_ungated", "imp_hard") - 0.05
    util = _mean(results, "coll_shuffled", "util_tail")
    assert util > _mean(results, "gated", "util_tail") + 0.25
    assert util < _mean(results, "coll_gated", "util_tail") - 0.10
    assert (_mean(results, "coll_shuffled", "coll_adm")
            < _mean(results, "coll_gated", "coll_adm") - 0.20)


def test_collection_leaves_feedback_channel_untouched(results):
    # The composition is clean: adding the collection
    # route does not perturb the feedback channel's
    # readouts (admission, hard/soft target precision
    # identical to the gated baseline -- the densifier
    # never sees the teacher's labels), and the oracle
    # reference still equals gated on the feedback
    # readouts (gift (i)).
    for arm in ("coll_gated", "coll_ungated", "coll_shuffled"):
        assert abs(_mean(results, arm, "adm")
                   - _mean(results, "gated", "adm")) < 0.01
        assert abs(_mean(results, arm, "tgt_hard")
                   - _mean(results, "gated", "tgt_hard")) < 0.01
        assert abs(_mean(results, arm, "tgt_soft")
                   - _mean(results, "gated", "tgt_soft")) < 0.01
    for key in ("tgt_soft", "tgt_hard", "util_head", "util_tail"):
        assert abs(_mean(results, "gated", key)
                   - _mean(results, "oracle", key)) < 0.01
