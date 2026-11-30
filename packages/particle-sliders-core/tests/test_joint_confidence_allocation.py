"""CPU gate for the JOINT confidence-ALLOCATION claim --
the chain test joining PR #380 (collection gate's
confidence price) x PR #351 (feedback gate's confidence
price) x PR #370 (the three-layer loop, verified jointly).

The chain so far. #351 priced the FEEDBACK gate's
confidence degradation (steep curve) and #380 priced the
COLLECTION gate's (far flatter: normalized 0.11-0.72 vs
feedback's 0.23-0.82 at matched degradation) and
concluded "price the feedback gate's confidence first"
-- but the two curves were measured in SEPARATE worlds
with different denominators, different fitting
mechanisms and different ungated ceilings. #370 verified
the three-layer loop spec JOINTLY (full spec fit 0.842 /
tail 0.738 / joint imported 0.000) in one categorical
world, at perfect confidence only.

CLAIM TESTED HERE: in #370's joint world, with BOTH
gates' confidence quality variable and a FIXED total
confidence budget, joint imported error is minimized by
spending on the FEEDBACK gate first: allocations ordered
feedback-first >= balanced >= collection-first on joint
imported error at every budget level, with the marginal
exchange rate (imported-error reduction per unit of
confidence moved from collection to feedback) positive
throughout.

BUDGET CURRENCY, defined explicitly: each gate g has a
signal-quality probability p_g in [0, 1] -- the #351
pooled-marginal knob's informativeness probability (with
probability p_g a gate confidence is drawn from the
state's own reliability range, else from the pooled
marginal, blind to reliability; the pooled distribution
of confidences and the gate's expected drop count are
identical at every p_g, only the correlation with
reliability varies). The total budget is
B = p_coll + p_fb, held constant across the allocations
compared at each level. Levels B = 0.5 / 1.0 / 1.5, each
with three allocations: feedback-first (the whole
budget, up to the p = 1 cap, on the feedback gate),
balanced (split evenly), collection-first (mirror).
Common random numbers: each gate's knob draws (mixture
coins, own-range and pooled draws) are fixed per seed
across all allocations, so allocation comparisons are
paired.

Toy operationalization: #370's world, consumption and
feedback mechanisms VERBATIM (120 states in 24
neighbourhoods of 5, C = 6, #343 strata and counts,
#327 Gumbel-matched consumption 40 rounds x 16 rollouts
at LR 0.5, #347 kernel densification sigma 1.1, W0 0.5,
coverage floor 0.5, 60 SGD steps at LR 0.3; the #370
partition: the 22 teacher-unreliable tail states sit in
feedback-inactive neighbourhoods, the 6 verifier-
unreliable neighbourhoods are feedback-active and
teacher-reliable). Consumption stays MATCHED in every
arm -- only the two gates' confidence quality varies.
The collection gate applies to tail states (covered
states enter unconditionally, as in #370); the feedback
gate applies to the 24 verifier verdicts. Readouts are
#370's: fit, tail fit, collection imported error (of the
22 teacher-unreliable states), feedback imported error
(of the 30 verifier-unreliable-neighbourhood states,
hard and soft), drift, and JOINT IMPORTED ERROR, the
pooled (22 * coll + 30 * fb) / 52.

Controls and bridges:
  * perfect (p = 1, 1): must replicate #370's full-spec
    row (fit / tail / imported within tolerance).
  * zero (p = 0, 0): both gates at zero signal; must
    replicate the SHUFFLED-confidence control at both
    gates (the #343/#347 shuffled anchors, combined as
    in #370's ablations).
  * ungated: no confidence spend at either gate (every
    state collected, every verdict retained) -- the
    imported-error ceiling / floor of the design.
  * shuffled: original confidences permuted at both
    gates.

Demonstrated shape asserted below (verdict PARTIAL --
the bridges and the low-budget leg hold; the claim's
universal ordering does NOT reproduce in the joint
world):
  * BRIDGES EXACT: perfect replicates #370 (fit 0.842 /
    tail 0.738 / coll 0.000 / fb 0.000 / joint 0.000);
    zero-signal joint 0.555 vs shuffled 0.560 (the knob's
    zero endpoint IS the shuffled control, as #380 found
    at the collection seat); ungated joint 0.990.
  * TOTAL BUDGET DOMINATES: within every allocation
    family, joint imported error falls monotonically
    with B (steps of 0.10-0.18 per 0.5 of budget) --
    an order of magnitude larger than any allocation
    effect at fixed B (<= 0.041).
  * LOW BUDGET (B = 0.5): the claimed ordering holds --
    feedback-first 0.435 <= balanced 0.442 <
    collection-first 0.476 -- and the FIRST increment
    is worth more at the feedback gate (zero -> +0.5
    feedback: -0.120 joint; zero -> +0.5 collection:
    -0.079). "Price feedback first" is true of the
    first unit.
  * MID BUDGET (B = 1.0): the ordering BREAKS --
    balanced 0.308 beats feedback-first 0.329 and
    collection-first 0.332. The marginal exchange rate
    from balanced to feedback-first is NEGATIVE
    (+0.021 joint per 0.5 moved): past the balanced
    point, moving confidence to feedback COSTS joint
    error, because the collection gate's remaining leak
    is fitted at full strength by matched consumption.
  * HIGH BUDGET (B = 1.5): the ordering REVERSES --
    collection-first 0.151 < balanced 0.168 <
    feedback-first 0.175 on the hard readout.
  * WHY THE SEPARATE-WORLD CURVES MISLED: in the joint
    world the collection curve is NOT flat. A leaked
    teacher label is not fitted by one 60-step one-hot
    pass (#380's seat, ceiling 0.300 over its tail
    denominator); it is fitted by 40 rounds of matched
    consumption, so collection imported error runs
    0.778 / 0.415 / 0.000 at p_coll = 0 / 0.5 / 1 --
    steeper at the top than the feedback curve's
    0.575 / 0.229 / 0.000 at matched p_fb (p_coll = 1
    column). Densification still amplifies feedback
    leaks across a neighbourhood, but consumption
    amplifies collection leaks onto their states just
    as surely. A second interaction the partition does
    not remove under degradation: at low p_fb, feedback
    imported error RISES with p_coll (0.392 at
    p_coll = 0 to 0.575 at p_coll = 1, p_fb = 0) --
    a better collection gate collects more of the
    feedback readout set and exposes it to a leaky
    densifier.
  * SOFT READOUT (named, not hidden): on the pooled
    soft joint (probability mass on the wrong labels),
    feedback-first is never the worst arm, but the
    mid/high-budget gaps shrink to <= 0.009 -- the
    rotation above is a hard-readout result at the
    margins stated, not a soft-readout one.

Measured on pop-os (particlegan 0.10.1), 8 seeds, means
(arm: fit / tail / coll imp / fb imp / fb soft / drift /
joint imp):
  perfect:   0.842 / 0.738 / 0.000 / 0.000 / 0.048 / 0.042 / 0.000
  zero:      0.618 / 0.446 / 0.778 / 0.392 / 0.317 / 0.042 / 0.555
  shuffled:  0.599 / 0.422 / 0.682 / 0.471 / 0.375 / 0.042 / 0.560
  ungated:   0.568 / 0.446 / 1.000 / 0.983 / 0.719 / 0.042 / 0.990
  B05_fb:    0.669 / 0.490 / 0.778 / 0.183 / 0.184 / 0.042 / 0.435
  B05_bal:   0.664 / 0.510 / 0.591 / 0.333 / 0.273 / 0.042 / 0.442
  B05_coll:  0.656 / 0.526 / 0.415 / 0.521 / 0.385 / 0.042 / 0.476
  B10_fb:    0.716 / 0.526 / 0.778 / 0.000 / 0.070 / 0.042 / 0.329
  B10_bal:   0.728 / 0.594 / 0.415 / 0.229 / 0.198 / 0.042 / 0.308
  B10_coll:  0.699 / 0.602 / 0.000 / 0.575 / 0.409 / 0.042 / 0.332
  B15_fb:    0.785 / 0.644 / 0.415 / 0.000 / 0.057 / 0.042 / 0.175
  B15_bal:   0.784 / 0.667 / 0.233 / 0.121 / 0.123 / 0.042 / 0.168
  B15_coll:  0.775 / 0.675 / 0.000 / 0.262 / 0.209 / 0.042 / 0.151

Iteration log (one refinement per round):
  1. Joint allocations v1 (#370 world verbatim + #351
     pooled-marginal knob at both gates, common random
     numbers, B in {0.5, 1.0, 1.5} x {fb, bal, coll},
     6 seeds): perfect bridge EXACT (0.842 / 0.738 /
     0.000); claimed ordering holds only at B = 0.5;
     balanced wins at B = 1.0, collection-first at
     B = 1.5, all allocation gaps <= 0.03.
  2. Full 5 x 5 (p_coll, p_fb) grid + per-seed paired
     diffs: collection imported error is a function of
     p_coll alone (0.750 / 0.553 / 0.386 / 0.235 /
     0.000) and steep; feedback imported error depends
     mainly on p_fb with the p_coll interaction named
     above; per-seed allocation diffs flip sign --
     the rotation is a mean effect at small margins.
  3. Seed robustness (fresh seeds 6-11, then 0-11):
     the rotation persists (B = 0.5 fb-first; B = 1.0
     balanced; B = 1.5 collection-first on 0-11).
  4. Knob-stream shift (diagnostic only, gate rng
     offsets 71000 / 72000 -> 81000 / 82000): aggregate
     pattern persists; the B = 1.5 reversal attenuates
     to a tie -- allocation effects are second-order
     vs the budget main effect. No stream was selected
     for the final test; round-1 streams ship.
  5. Soft-readout check (pooled soft joint added):
     feedback-first never worst on soft, mid/high
     gaps <= 0.009; the hard-readout rotation is kept
     as the headline (joint imported error is #370's
     hard pooled readout) and the soft picture is
     stated, not smoothed over.
  6. Final assembly at 8 seeds: assertions encode
     exactly the demonstrated margins -- bridges,
     budget main effect, the low-budget ordering and
     first-increment leg, and the two counterexamples
     (balanced at B = 1.0, collection-first at
     B = 1.5) that bound the claim. Verdict PARTIAL.

How Particle Sliders would use this: distillation.py's
missing rollout loop must budget confidence quality
across its collection (#343 / #380) and feedback
(#347 / #351) layers JOINTLY, and this test prices the
ordering for that budget. (1) FIRST INCREMENT TO
FEEDBACK: when the loop's verifier-confidence signal is
near zero-signal, the first calibration spend goes to
the feedback gate's confidence (verdict source
reliability, gate-threshold calibration in the loop's
feedback stage) -- it buys -0.120 joint imported error
per 0.5 of budget vs -0.079 at collection. (2) DO NOT
STARVE COLLECTION: the separate-world lesson "price
feedback first" does NOT license deferring the
collection gate's confidence work. In the joint loop
the collection leak is fitted by the consumption stage
itself (fit_routed_down's rows are gathered from
matched tokens), so past a balanced split every unit
moved from collection to feedback costs joint error;
the loop's collection stage (teacher-confidence
calibration for student-seeded states) needs its share
of the same budget. (3) TOTAL BUDGET FIRST: the
dominant lever is the SUM -- raising total confidence
quality at either allocation beats reallocating a
fixed sum by ~4x. A loop budget review should report
p_coll + p_fb (or its real-world proxy) before it
argues about the split.

What is NOT asserted: the claim's universal ordering
(it is REFUTED at B = 1.0 and B = 1.5 on the hard
readout, at the margins stated); the anchors' paper
numbers; any real signal's position on the p axis
(the knob is a construction, #351 gift (i) inherited);
overlapping unreliable subsets beyond the interaction
named above; shared-adapter-weight interference
(#370 gift (iv)); and sequence effects. Pure
torch/numpy toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not
provide the EMPF recipe (the house guard for this
paper-test family, PR #273's guarded-import pattern).
"""
import random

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
# #370's apparatus verbatim; the only new machinery is
# the #351 knob applied independently at both gates.
C = 6                # label classes
N_GRP = 24           # neighbourhoods
PER = 5              # states per neighbourhood
N = N_GRP * PER      # 120 states
DIM = 8              # embedding dimension
N_ACTIVE_GRP = 12    # feedback-active neighbourhoods
N_VUNREL_GRP = 6     # planted verifier-unreliable neighbourhoods
THRESH = 0.70        # confidence gate threshold (#343 / #347)
SIGMA = 1.1          # densifier kernel width (#347)
NOISE = 0.35         # within-neighbourhood embedding noise (#347)
CENT_SCALE = 1.6     # centroid spread (#347)
W0 = 0.5             # densifier default pseudo-count (#347)
COV_EPS = 0.5        # coverage floor (#347)
ROUNDS = 40          # consumption rounds (#327 seat, shortened)
M = 16               # rollouts per state per round
CONS_LR = 0.5        # consumption exact-gradient step (#327)
FB_STEPS = 60        # feedback SGD steps (#347)
FB_LR = 0.3          # feedback step size (#347)
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
# allocation arms: name -> (p_coll, p_fb); B = p_coll + p_fb
ARMS = {
    "perfect": (1.0, 1.0),
    "zero": (0.0, 0.0),
    "B05_fb": (0.0, 0.5),
    "B05_bal": (0.25, 0.25),
    "B05_coll": (0.5, 0.0),
    "B10_fb": (0.0, 1.0),
    "B10_bal": (0.5, 0.5),
    "B10_coll": (1.0, 0.0),
    "B15_fb": (0.5, 1.0),
    "B15_bal": (0.75, 0.75),
    "B15_coll": (1.0, 0.5),
}
CONTROL_MODES = ("ungated", "shuffled")


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _build_world(seed):
    """Planted joint world (#370's, verbatim)."""
    rng = np.random.default_rng(seed)
    rr = random.Random(seed)
    glab = np.array([i % C for i in range(N_GRP)])
    rng.shuffle(glab)
    cents = rng.normal(0, CENT_SCALE, size=(N_GRP, DIM))
    emb = (np.repeat(cents, PER, axis=0)
           + rng.normal(0, NOISE, size=(N, DIM)))
    cl = np.repeat(np.arange(N_GRP), PER)
    y = glab[cl]
    kind = np.empty(N, dtype=object)
    for g in range(N_GRP):
        idx = np.where(cl == g)[0]
        if g < N_ACTIVE_GRP:
            kinds = ["cov", "cov", "rel", "rel", "rel"]
        elif g < 22:
            kinds = ["cov", "cov", "rel", "unrel", "unrel"]
        else:
            kinds = ["cov", "cov", "rel", "rel", "unrel"]
        rr.shuffle(kinds)
        for i, k in zip(idx, kinds):
            kind[i] = k
    yt = y.copy()
    conf = np.zeros(N)
    for i in range(N):
        if kind[i] == "unrel":
            yt[i] = 1 if y[i] != 1 else 2
            conf[i] = rr.uniform(0.25, 0.55)
        else:
            conf[i] = rr.uniform(0.82, 0.98)
    ag = list(range(N_ACTIVE_GRP))
    rr.shuffle(ag)
    vunrel = set(ag[:N_VUNREL_GRP])
    labeled, verdict, vconf = [], {}, {}
    for g in range(N_ACTIVE_GRP):
        idx = np.where(cl == g)[0]
        for j in rr.sample(list(idx), 2):
            labeled.append(int(j))
            if g in vunrel:
                verdict[int(j)] = 1 if y[j] != 1 else 2
                vconf[int(j)] = rr.uniform(0.25, 0.55)
            else:
                verdict[int(j)] = int(y[j])
                vconf[int(j)] = rr.uniform(0.82, 0.98)
    wrong = np.array([1 if t != 1 else 2 for t in y])
    d = (y + 3) % C
    second = np.array([(y[i] + 1) % C if (y[i] + 1) % C != d[i]
                       else (y[i] + 2) % C for i in range(N)])
    tl = np.zeros((N, C))
    ql = np.zeros((N, C))
    for i in range(N):
        tl[i, yt[i]] = 3.0
        tl[i, second[i]] = 0.5
        ql[i, d[i]] = 2.6
        ql[i, y[i]] = -0.5
        ql[i, second[i]] = 0.3
    ql = ql / 0.8  # temperature-sharpened sampler (#327)
    return dict(emb=emb, y=y, cl=cl, kind=kind, yt=yt, conf=conf,
                vunrel=vunrel, labeled=labeled, verdict=verdict,
                vconf=vconf, wrong=wrong, p=_softmax(tl),
                q=_softmax(ql), d=d,
                active=np.array([g < N_ACTIVE_GRP for g in cl]))


def _gumbel(rng, shape):
    u = np.clip(rng.random(shape), 1e-12, 1 - 1e-12)
    return -np.log(-np.log(u))


def _knob_draws(seed, offset, rel_list):
    """#351's pooled-marginal knob draws for one gate,
    fixed per seed across allocations (common random
    numbers): mixture coins, own-range draws and pooled
    draws. At signal quality p, an item's confidence is
    its own-range draw when its coin < p, else its
    pooled draw (reliability-blind, drawn at the gate's
    reliable share)."""
    rng = np.random.default_rng(offset + seed)
    hi_share = float(np.mean(rel_list))
    mix = rng.random(len(rel_list))
    pool_hi = rng.random(len(rel_list)) < hi_share
    own = np.array([rng.uniform(0.82, 0.98) if r
                    else rng.uniform(0.25, 0.55) for r in rel_list])
    pool = np.array([rng.uniform(0.82, 0.98) if h
                     else rng.uniform(0.25, 0.55) for h in pool_hi])
    return mix, own, pool


def _run_arm(seed, p_coll=None, p_fb=None, mode="alloc"):
    w = _build_world(seed)
    y, kind = w["y"], w["kind"]
    cov = [i for i in range(N) if kind[i] == "cov"]
    tail = [i for i in range(N) if kind[i] != "cov"]
    lab = list(w["labeled"])
    if mode == "alloc":
        rel_c = [kind[i] != "unrel" for i in tail]
        mix_c, own_c, pool_c = _knob_draws(seed, 71000, rel_c)
        conf_c = {tail[k]: float(own_c[k] if mix_c[k] < p_coll
                                 else pool_c[k])
                  for k in range(len(tail))}
        rel_f = [w["verdict"][j] == y[j] for j in lab]
        mix_f, own_f, pool_f = _knob_draws(seed, 72000, rel_f)
        conf_f = {lab[k]: float(own_f[k] if mix_f[k] < p_fb
                                else pool_f[k])
                  for k in range(len(lab))}
        collected = set(cov) | {i for i in tail
                                if conf_c[i] >= THRESH}
        retained_fn = lambda j: conf_f[j] >= THRESH
    elif mode == "ungated":
        collected = set(range(N))
        retained_fn = lambda j: True
    elif mode == "shuffled":
        rng = np.random.default_rng(73000 + seed)
        tc = np.array([w["conf"][i] for i in tail])
        sh = tc.copy()
        rng.shuffle(sh)
        conf_c = {tail[k]: float(sh[k]) for k in range(len(tail))}
        vc = np.array([w["vconf"][j] for j in lab])
        sh2 = vc.copy()
        rng.shuffle(sh2)
        conf_f = {lab[k]: float(sh2[k]) for k in range(len(lab))}
        collected = set(cov) | {i for i in tail
                                if conf_c[i] >= THRESH}
        retained_fn = lambda j: conf_f[j] >= THRESH
    else:
        raise ValueError(mode)
    coll = sorted(collected)

    # ---- consumption phase (#370's, verbatim): matched
    # in every arm; fixed Gumbel fields per seed.
    rng = np.random.default_rng(5000 + seed)
    fields = [_gumbel(rng, (N, M, C)) for _ in range(ROUNDS)]
    logits = np.zeros((N, C))
    for r in range(ROUNDS):
        s = _softmax(logits)
        G = fields[r]
        for i in coll:
            tok = np.argmax(np.log(w["p"][i])[None, :] + G[i], axis=1)
            emp = np.bincount(tok, minlength=C) / M
            logits[i] += CONS_LR * (emp - s[i])

    # ---- feedback phase (#370's, verbatim): kernel
    # densification of the retained verdicts.
    emb = w["emb"]
    d2 = ((emb[:, None, :] - emb[None, :, :]) ** 2).sum(axis=2)
    W = np.exp(-d2 / (2 * SIGMA ** 2))
    retained = {j for j in lab if j in collected and retained_fn(j)}
    if retained:
        src = sorted(retained)
        Ws = W[:, src]
        tot = Ws.sum(axis=1)
        oh = np.zeros((len(src), C))
        for k, j in enumerate(src):
            oh[k, w["verdict"][j]] = 1.0
        tgt = (Ws @ oh + W0 / C) / (tot + W0)[:, None]
    else:
        tot = np.zeros(N)
        tgt = np.full((N, C), 1.0 / C)
    train_idx = [i for i in coll
                 if w["active"][i] and tot[i] >= COV_EPS]
    if train_idx:
        lg = torch.tensor(logits, dtype=torch.float64,
                          requires_grad=True)
        opt = torch.optim.SGD([lg], lr=FB_LR)
        tt = torch.tensor(tgt, dtype=torch.float64)
        ai = torch.tensor(train_idx)
        for _ in range(FB_STEPS):
            opt.zero_grad()
            logp = torch.log_softmax(lg, dim=1)
            loss = -(tt[ai] * logp[ai]).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            logits = lg.numpy()

    probs = _softmax(logits)
    pred = logits.argmax(axis=1)
    unrel = [i for i in range(N) if kind[i] == "unrel"]
    fbset = [i for i in range(N) if w["cl"][i] in w["vunrel"]]
    driftset = [i for i in coll
                if not w["active"][i] and kind[i] != "unrel"]
    imp_coll = float(np.mean(pred[unrel] == w["wrong"][unrel]))
    imp_fb = float(np.mean(pred[fbset] == w["wrong"][fbset]))
    return dict(
        fit=float(np.mean(pred == y)),
        tail=float(np.mean(pred[tail] == y[tail])),
        imp_coll=imp_coll,
        imp_fb=imp_fb,
        imp_fb_soft=float(np.mean(probs[fbset, w["wrong"][fbset]])),
        imp_coll_soft=float(np.mean(probs[unrel, w["wrong"][unrel]])),
        drift=float(np.mean(probs[driftset, w["d"][driftset]])),
        joint=(22 * imp_coll + 30 * imp_fb) / 52,
    )


@pytest.fixture(scope="module")
def results():
    _empf_recipe()
    out = {}
    for name, (pc, pf) in ARMS.items():
        out[name] = [_run_arm(seed, pc, pf) for seed in SEEDS]
    for mode in CONTROL_MODES:
        out[mode] = [_run_arm(seed, mode=mode) for seed in SEEDS]
    return out


def _mean(results, arm, key):
    return float(np.mean([r[key] for r in results[arm]]))


def test_bridge_perfect_replicates_370(results):
    # Both gates at perfect confidence IS #370's full
    # spec: fit 0.842 / tail 0.738 / joint imported
    # 0.000, replicated within tolerance on 8 seeds.
    for r in results["perfect"]:
        assert r["imp_coll"] < 0.05
        assert r["imp_fb"] < 0.05
        assert r["joint"] < 0.02
        assert r["drift"] < 0.08
    assert _mean(results, "perfect", "fit") > 0.80
    assert _mean(results, "perfect", "tail") > 0.65


def test_bridge_zero_signal_replicates_shuffled(results):
    # Both gates degraded to zero signal lands on the
    # shuffled-confidence control at both gates (joint
    # 0.555 vs 0.560), far above perfect and below the
    # ungated ceiling (0.990: no spend at either gate
    # imports both planted errors almost completely).
    assert abs(_mean(results, "zero", "joint")
               - _mean(results, "shuffled", "joint")) < 0.06
    assert _mean(results, "zero", "joint") > 0.45
    assert _mean(results, "ungated", "joint") > 0.90
    assert _mean(results, "ungated", "imp_coll") > 0.95
    assert _mean(results, "ungated", "imp_fb") > 0.90


def test_total_budget_dominates_allocation(results):
    # The main effect: within EVERY allocation family,
    # joint imported error falls by >= 0.06 per 0.5 of
    # total budget (demonstrated steps 0.106-0.181) --
    # dwarfing every fixed-budget allocation gap below
    # (<= 0.041). Matched consumption is untouched by
    # the allocation: drift stays at full-spec levels
    # in every arm.
    for fam in ("fb", "bal", "coll"):
        j05 = _mean(results, f"B05_{fam}", "joint")
        j10 = _mean(results, f"B10_{fam}", "joint")
        j15 = _mean(results, f"B15_{fam}", "joint")
        assert j05 > j10 + 0.06, fam
        assert j10 > j15 + 0.06, fam
    for arm in ARMS:
        assert _mean(results, arm, "drift") < 0.08, arm


def test_low_budget_feedback_first_ordering_holds(results):
    # The surviving leg of the claim (B = 0.5):
    # feedback-first 0.435 <= balanced 0.442 <
    # collection-first 0.476, and the FIRST increment
    # is worth more at the feedback gate: from zero,
    # +0.5 of feedback buys -0.120 of joint error vs
    # -0.079 for +0.5 of collection.
    fb = _mean(results, "B05_fb", "joint")
    bal = _mean(results, "B05_bal", "joint")
    coll = _mean(results, "B05_coll", "joint")
    assert fb <= bal + 0.01
    assert fb < coll - 0.02
    assert bal < coll - 0.015
    zero = _mean(results, "zero", "joint")
    assert (zero - fb) > (zero - coll) + 0.02


def test_mid_budget_balanced_beats_feedback_first(results):
    # COUNTEREXAMPLE to the claim's universal ordering
    # (B = 1.0): balanced 0.308 beats feedback-first
    # 0.329 AND collection-first 0.332. The marginal
    # exchange rate from balanced to feedback-first is
    # negative: moving 0.5 of confidence from
    # collection to feedback RAISES joint error.
    fb = _mean(results, "B10_fb", "joint")
    bal = _mean(results, "B10_bal", "joint")
    coll = _mean(results, "B10_coll", "joint")
    assert bal < fb - 0.005
    assert bal < coll - 0.005
    assert fb - bal > 0.005  # the negative exchange, priced


def test_high_budget_ordering_reverses(results):
    # COUNTEREXAMPLE, second budget (B = 1.5):
    # collection-first 0.151 < balanced 0.168 <
    # feedback-first 0.175 on the hard joint readout.
    # At high total budget the collection gate's
    # remaining leak -- fitted at full strength by
    # matched consumption -- is the binding term.
    fb = _mean(results, "B15_fb", "joint")
    bal = _mean(results, "B15_bal", "joint")
    coll = _mean(results, "B15_coll", "joint")
    assert coll < fb - 0.005
    assert coll < bal - 0.005


def test_single_gate_curves_in_the_joint_world(results):
    # Each gate's own imported error falls steeply with
    # its own signal quality in the joint world (the
    # B = 1.0 row reads both curves at once):
    # collection 0.778 / 0.415 / 0.000 at p_coll
    # 0 / 0.5 / 1 -- NOT #380's flat separate-world
    # curve -- and feedback 0.575 / 0.229 / 0.000 at
    # p_fb 0 / 0.5 / 1 (read along the same row).
    assert _mean(results, "B10_fb", "imp_coll") > 0.60
    assert _mean(results, "B10_bal", "imp_coll") > 0.30
    assert _mean(results, "B10_coll", "imp_coll") < 0.05
    assert _mean(results, "B10_coll", "imp_fb") > 0.45
    assert _mean(results, "B10_bal", "imp_fb") > 0.15
    assert _mean(results, "B10_fb", "imp_fb") < 0.05
