"""CPU gate for the three-layer loop JOINT ablation -- the
chain test joining PR #343 (collection) x PR #327
(consumption) x PR #347 (feedback). Each anchor proved its
rule in ISOLATION; no test had ever run the layers jointly.
This test decides whether the three rules compose: is each
layer's rule NECESSARY in the joint loop, or does some pair
of layers substitute for the third?

The chain, layer by layer. The distillation loop's missing
rollout loop (distillation.py still has only
fit_routed_down; see the "How Particle Sliders would use
this" section) now has a measured rule at all three layers:

  * COLLECTION (#343, PROVEN there): student-seeded states
    gated by TEACHER confidence before they supervise.
    Teacher-only collection misses the tail entirely (tail
    accuracy 0.167, the untrained default); ungated
    student-seeded collection imports the teacher's planted
    error completely (imported-error mass 1.000 under
    teacher-label training); the confidence gate keeps the
    coverage at imported error 0.000.
  * CONSUMPTION (#327, PROVEN there): collected states are
    consumed Gumbel-matched -- the scored token is
    v* = argmax(log p_teacher + G) under the SAME Gumbel
    field G that drew the sampler's rollout token -- never
    the sampler's own token. Plain consumption of the
    sampler's tokens drifts the student onto the sampler
    (q-pull +1.504 in #327's seat); matched consumption
    lands on the matched-sampler ceiling.
  * FEEDBACK (#347, PROVEN there): sparse verifier verdicts
    are densified by kernel projection onto the state
    geometry, but verdicts below the confidence threshold
    are dropped BEFORE densification and their
    neighbourhoods are routed to NO supervision (the
    fallback rule). Ungated densified feedback imported
    0.967 of the planted verifier error; gated, 0.000.

Toy operationalization. One categorical loop world, kept
as close to #343's as the joint design allows: 120 states
in 24 neighbourhoods of 5 (neighbourhoods share ONE true
label, #347's geometry-label alignment, so the feedback
densifier has its working assumption), C = 6 classes,
balanced labels (4 neighbourhoods per class). State
embeddings are neighbourhood centroids (scale 1.6, 8-D)
plus noise (0.35), exactly #347's geometry.

  * STRATA (#343's, exact counts): 48 TEACHER-COVERED
    states and 72 STUDENT-INDUCED-ONLY (tail) states. Of
    the tail, 50 are teacher-RELIABLE and 22 are
    teacher-UNRELIABLE: the teacher's label there is the
    planted shortcut (class 1, or class 2 where the truth
    is 1) with LOW confidence (0.25-0.55); reliable labels
    carry HIGH confidence (0.82-0.98). Confidence is
    informative BY CONSTRUCTION (gift (i), inherited from
    #343/#347): at threshold 0.70 the collection gate
    separates the subsets exactly.
  * CONSUMPTION GEOMETRY (#327's): per state, a teacher
    distribution p (peak 3.0 on the teacher label, 0.5 on
    a plausible second token) and a mismatched STUDENT
    SAMPLER q (temperature-sharpened: peak on the drift
    token d = (y+3) mod C, the true token suppressed).
    Consumption runs ROUNDS = 40 rounds x M = 16 rollouts
    per collected state; each round fixes a fresh Gumbel
    field, draws y = argmax(log q + G), and takes one
    exact-gradient CE step (LR 0.5) on the consumed tokens.
    The naive arm consumes y (the student's own sampled
    labels); the matched arm consumes v* under the same G.
  * FEEDBACK GEOMETRY (#347's, exact mechanism): the
    verifier labels 2 of 5 states in each of 12
    FEEDBACK-ACTIVE neighbourhoods (24 verdicts). Six of
    those neighbourhoods are planted verifier-UNRELIABLE:
    every verdict sourced from them is the shortcut label
    with low confidence. Verdicts are densified by a
    Gaussian kernel (sigma 1.1) with #347's default
    pseudo-count W0 = 0.5; a state receives feedback
    training (60 full-batch SGD steps, LR 0.3, per-state
    losses summed) only if it is collected, sits in a
    feedback-active neighbourhood, and its retained kernel
    mass clears the coverage floor COV_EPS = 0.5 -- below
    the floor, NO supervision (the fallback rule).
  * PARTITION (the joint design's load-bearing choice):
    all 22 teacher-unreliable tail states sit in
    feedback-INACTIVE neighbourhoods, and all 6
    verifier-unreliable neighbourhoods are feedback-active
    and teacher-reliable. Each layer's priced failure is
    therefore readable on its own readout set without
    another layer's mechanism reaching it: feedback cannot
    rescue (or corrupt) the collection readout set, and
    collection cannot manufacture the feedback readout
    set. The drift readout is taken over collected
    reliable states in feedback-inactive neighbourhoods,
    where only consumption acts.

Arms (5; identical worlds, fields and budgets per seed;
6 seeds). Each single ablation holds two rules ON and one
OFF -- it IS the "pair substitutes for the third" test:
  full              collection gate + matched consumption
                    + feedback gate (the full spec).
  minus_collection  teacher-only collection; matched
                    consumption + feedback gate on.
  minus_consumption naive self-label consumption;
                    collection gate + feedback gate on.
  minus_feedback    ungated densified feedback;
                    collection gate + matched consumption
                    on.
  all_naive         no rules anywhere.

Readouts per seed:
  * OVERALL FIT and TAIL FIT: hard accuracy on all 120 /
    the 72 tail states (the coverage readout family).
  * COLLECTION IMPORTED ERROR: fraction of the 22
    teacher-unreliable tail states predicted as the
    teacher's wrong label (#343's definition).
  * FEEDBACK IMPORTED ERROR: fraction of the 30 states in
    verifier-unreliable neighbourhoods predicted as the
    verifier's wrong label (#347's definition), plus its
    soft form (mean probability on the wrong label).
  * DRIFT: mean student probability on the sampler's
    drift token d over collected reliable states in
    feedback-inactive neighbourhoods (the q-pull analogue
    for this seat: mass pulled onto the student's own
    sampler distribution).
  * JOINT IMPORTED ERROR: the two imported-error sets
    pooled ((22 * coll + 30 * fb) / 52) -- the joint
    readout is FIT AT JOINT IMPORTED ERROR.

Modeling gifts, stated plainly: (i) confidence separates
both planted unreliable subsets exactly by construction,
at both gates, so each gate coincides with its oracle
here; real confidence is noisier and where a real gate
lands is exactly what this toy cannot measure (#343/#347
gift (i), inherited). (ii) The unreliable subsets, their
shortcut labels, the sampler mismatch and the
neighbourhood geometry are all PLANTED with known ground
truth; each signal is wrong in exactly one way, never
ambiguous. (iii) Neighbourhood-mates share a true label:
geometry-label alignment is perfect, the densifier's own
working assumption (#347 gift (ii)). (iv) The student is
a per-state logit table: states share parameters ONLY
through the densifier's targets, so cross-layer smearing
through shared adapter weights is out of scope by
construction. (v) The partition above is a measurement
device, not a claim about real loops, where the subsets
would overlap and the layers' failures would interact
(see the composition note in the verdict).

Demonstrated shape asserted below (verdict PROVEN, with
one composition note): FULL SPEC holds every priced
failure at zero -- fit 0.842, tail 0.738, collection
imported 0.000, feedback imported 0.000, drift 0.041 --
and each single ablation reintroduces EXACTLY its own
layer's failure while the other layers' priced readouts
stay at (or near) full-spec levels:
  * minus_collection: tail collapses to the default
    (0.167 vs 0.738; overall fit 0.500) while drift
    (0.041) and both imported errors (0.000) sit exactly
    at full-spec. No consumption or feedback rule fits
    states the pool never contained (#334's point, now
    priced inside the joint loop).
  * minus_consumption: drift explodes (0.829 vs 0.041)
    and fit collapses (0.269) while collection imported
    error stays 0.000. Feedback imported error stays near
    full on mean (0.083) with a measured seam: on 2 of 6
    seeds, densifier leakage tips some DRIFTED states in
    gated neighbourhoods onto the shortcut label (per-seed
    0.33 / 0.17) -- states fitted to the teacher resist
    the same leakage (0.000 on every seed in full).
    Drifted states are tippable states; asserted on the
    mean, named here, not hidden.
  * minus_feedback: feedback imported error returns
    almost completely (0.978 hard / 0.715 soft) while
    collection imported error (0.000) and drift (0.041)
    sit exactly at full-spec. Its fit drop (0.594) is
    downstream of its own failure: the 30 flipped states
    are the fit loss.
  * all_naive: every failure at once (fit 0.244, drift
    0.829, feedback imported 0.983, joint imported 0.644).
    Its collection imported error is only 0.182, and that
    is a FINDING, not a shortfall: ungated collection
    imports the teacher's error only under a consumption
    rule that fits teacher labels -- naive consumption
    fits the SAMPLER instead, so the wrong teacher label
    lands only at the coincidence rate (drift token ==
    shortcut label). Which label an ungated unreliable
    state is fitted to is decided by the consumption
    layer, not the collection layer.
  * Dominance: full spec beats every ablation on overall
    fit by >= +0.24 at joint imported error <= every
    ablation's (0.000, tied only by minus_collection,
    whose failure is fit itself). No pair of layers
    substitutes for the third: each pair, run alone,
    fails its missing layer's readout by the margins
    above.

COMPOSITION NOTE (why this is PROVEN and not PARTIAL):
the claim's per-layer failure modes are demonstrated as
specified -- collection's priced failure in the joint
world is tail COVERAGE (its imported-error half is
#343's, and the all_naive arm shows why it cannot
reappear under naive consumption: the state is fitted to
q, not to the teacher). The layers compose cleanly under
the partition (gift (v)); what the partition removes --
overlapping unreliable subsets, where e.g. ungated
feedback could re-import a collection-gated state through
a shared neighbourhood -- is named as not asserted, not
tuned away.

Measured on pop-os (particlegan 0.10.1), 6 seeds, means
(arm: fit / tail / coll imp / fb imp / fb soft / drift /
joint imp):
  full:              0.842 / 0.738 / 0.000 / 0.000 / 0.047 / 0.041 / 0.000
  minus_collection:  0.500 / 0.167 / 0.000 / 0.000 / 0.119 / 0.041 / 0.000
  minus_consumption: 0.269 / 0.287 / 0.000 / 0.083 / 0.103 / 0.829 / 0.048
  minus_feedback:    0.594 / 0.491 / 0.000 / 0.978 / 0.715 / 0.041 / 0.564
  all_naive:         0.244 / 0.243 / 0.182 / 0.983 / 0.720 / 0.829 / 0.644

Iteration log (one refinement per round):
  1. Joint world v1 (partition design above; #343 strata
     and counts, #327 consumption geometry, #347 kernel
     feedback verbatim): the full separation appears on
     the FIRST run -- every ablation fails only its own
     readout (table above), except minus_consumption's
     feedback imported error spikes on 2 seeds (leakage
     tipping drifted states; see the verdict seam).
  2. Joint readout added (fit at pooled imported error)
     and dominance checked per seed: full dominates every
     ablation on fit by >= +0.24 with joint imported
     <= each ablation's on every seed. No design change;
     the leakage seam is kept and asserted on the mean
     rather than tuned away (raising the coverage floor
     to suppress it would fake the composition).
  3. Torch/numpy port to this file (consumption in numpy
     exact-gradient form as in #327, feedback in torch as
     in #347) + pop-os run: table reproduced; assertions
     encode exactly the demonstrated margins. Loop stops
     at 3 rounds: PROVEN + refined.

How Particle Sliders would use this: distillation.py's
still-missing rollout loop -- the file today contains
only fit_routed_down, a single ridge solve with no
collection, consumption or feedback stage at all -- must
be built to the JOINT spec this test prices, in this
order. (1) COLLECTION (new stage feeding the loop's
calibration pool): rollouts are STUDENT-seeded, and a
teacher label supervises a collected state only when the
teacher's confidence on it clears the gate; dropped
states fall back to no supervision, never to the
teacher's low-confidence label. Teacher-only collection
is not a safe simplification: it caps tail fit at the
default no matter what the later stages do. (2)
CONSUMPTION (the loop's training step, wrapping
fit_routed_down's calibration rows): the Gumbel field is
fixed at rollout time and the scored token is
v* = argmax(log p_teacher + G); training on the sampler's
own tokens is not a neutral default -- it installs the
sampler (drift 0.829 here, q-pull +1.504 in #327).
fit_routed_down's x / routed_targets rows must therefore
be gathered from matched tokens, not raw rollout tokens.
(3) FEEDBACK (the loop's verifier stage): verifier
verdicts are confidence-gated BEFORE kernel densification
onto the state geometry, and neighbourhoods whose
verdicts were dropped route to NO supervision -- the
fallback is part of the gate, not an afterthought
(#347's leaktrain seam). Building any two of the three
stages and deferring the third is not a partial version
of this spec: each deferred stage reintroduces its priced
failure at full strength (tail 0.167 / drift 0.829 /
feedback imported 0.978) while the built stages hold
their own readouts -- the failure is silent from the
built stages' own metrics.

What is NOT asserted: the anchors' paper numbers;
overlapping unreliable subsets (gift (v)) -- the
interaction the partition removes, including feedback
leakage re-importing collection-gated states through
shared neighbourhoods or shared adapter weights (gift
(iv)); noisy real-world confidence at either gate;
multi-token / sequence effects (#327's caveat, inherited);
and anything about real LM loops, where the sampler is a
serving stack and G must be fixed per position across
both. Pure torch/numpy toy on CPU, single-threaded,
seeded. Skips cleanly when the installed particlegan does
not provide the EMPF recipe (the house guard for this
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
SEEDS = (0, 1, 2, 3, 4, 5)
ARMS = ("full", "minus_collection", "minus_consumption",
        "minus_feedback", "all_naive")


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _build_world(seed):
    """Planted joint world (see the module docstring for the
    strata counts and the partition). Neighbourhoods 0-11 in
    id order are feedback-active; the teacher-unreliable
    tail states are placed only in inactive neighbourhoods,
    and the verifier-unreliable neighbourhoods are chosen
    among the active ones."""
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


def _run_arm(seed, arm):
    w = _build_world(seed)
    y, kind = w["y"], w["kind"]
    cov = [i for i in range(N) if kind[i] == "cov"]
    tail = [i for i in range(N) if kind[i] != "cov"]
    if arm == "minus_collection":
        collected = set(cov)
    elif arm == "all_naive":
        collected = set(range(N))
    else:  # collection gate on: unreliable tail dropped
        collected = set(cov) | {i for i in tail
                                if w["conf"][i] >= THRESH}
    naive_cons = arm in ("minus_consumption", "all_naive")
    ungated_fb = arm in ("minus_feedback", "all_naive")
    coll = sorted(collected)

    # ---- consumption phase (#327): fixed Gumbel fields,
    # identical across arms; arms differ ONLY in which
    # token is scored.
    rng = np.random.default_rng(5000 + seed)
    fields = [_gumbel(rng, (N, M, C)) for _ in range(ROUNDS)]
    logits = np.zeros((N, C))
    for r in range(ROUNDS):
        s = _softmax(logits)
        G = fields[r]
        for i in coll:
            ys = np.argmax(np.log(w["q"][i])[None, :] + G[i], axis=1)
            if naive_cons:
                tok = ys
            else:  # Gumbel-matched relabelling against p
                tok = np.argmax(np.log(w["p"][i])[None, :] + G[i],
                                axis=1)
            emp = np.bincount(tok, minlength=C) / M
            logits[i] += CONS_LR * (emp - s[i])

    # ---- feedback phase (#347): kernel densification of
    # the retained verdicts; below-floor states receive NO
    # training (the fallback rule).
    emb = w["emb"]
    d2 = ((emb[:, None, :] - emb[None, :, :]) ** 2).sum(axis=2)
    W = np.exp(-d2 / (2 * SIGMA ** 2))
    if ungated_fb:
        retained = {j for j in w["labeled"] if j in collected}
    else:
        retained = {j for j in w["labeled"]
                    if j in collected and w["vconf"][j] >= THRESH}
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
            # per-state losses SUMMED (#347 / #326 lesson)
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
        drift=float(np.mean(probs[driftset, w["d"][driftset]])),
        joint=(22 * imp_coll + 30 * imp_fb) / 52,
    )


@pytest.fixture(scope="module")
def results():
    _empf_recipe()
    return {arm: [_run_arm(seed, arm) for seed in SEEDS]
            for arm in ARMS}


def _mean(results, arm, key):
    return float(np.mean([r[key] for r in results[arm]]))


def test_full_spec_holds_every_priced_failure_at_zero(results):
    # The full spec: coverage kept, no imported error at
    # either gate, no drift toward the sampler.
    for r in results["full"]:
        assert r["imp_coll"] < 0.05
        assert r["imp_fb"] < 0.05
        assert r["drift"] < 0.08
        assert r["tail"] > 0.65
    assert _mean(results, "full", "fit") > 0.80
    assert _mean(results, "full", "imp_fb_soft") < 0.08
    assert _mean(results, "full", "joint") < 0.02


def test_minus_collection_reintroduces_the_coverage_failure(results):
    # Teacher-only collection: the tail falls back to the
    # untrained default (0.167) -- no other layer's rule
    # can fit states the pool never contained -- while
    # drift and both imported errors stay AT full-spec.
    for r in results["minus_collection"]:
        assert r["tail"] < 0.25
        assert r["imp_coll"] < 0.05
        assert r["imp_fb"] < 0.05
        assert r["drift"] < 0.08
    assert (_mean(results, "full", "tail")
            - _mean(results, "minus_collection", "tail")) > 0.40
    assert (_mean(results, "full", "fit")
            - _mean(results, "minus_collection", "fit")) > 0.25


def test_minus_consumption_reintroduces_the_drift_failure(results):
    # Naive self-label consumption: the student is pulled
    # onto its own sampler (drift 0.829 vs full 0.041) and
    # fit collapses, while the collection gate still holds
    # its imported error at zero on every seed. Feedback
    # imported error stays near full ON MEAN (0.083) with
    # the leakage-tipping seam named in the docstring.
    for r in results["minus_consumption"]:
        assert r["drift"] > 0.70
        assert r["imp_coll"] < 0.05
    assert (_mean(results, "minus_consumption", "drift")
            - _mean(results, "full", "drift")) > 0.60
    assert _mean(results, "minus_consumption", "imp_fb") < 0.20
    assert (_mean(results, "full", "fit")
            - _mean(results, "minus_consumption", "fit")) > 0.40


def test_minus_feedback_reintroduces_the_feedback_failure(results):
    # Ungated densified feedback: the planted verifier
    # error returns almost completely (0.978) while the
    # collection gate and matched consumption hold their
    # readouts exactly at full-spec on every seed.
    for r in results["minus_feedback"]:
        assert r["imp_fb"] > 0.90
        assert r["imp_coll"] < 0.05
        assert r["drift"] < 0.08
    assert _mean(results, "minus_feedback", "imp_fb_soft") > 0.60
    assert (_mean(results, "full", "fit")
            - _mean(results, "minus_feedback", "fit")) > 0.15


def test_all_naive_fails_everywhere(results):
    # No rules: drift, feedback imported error and the
    # joint readout all fail at once. Collection imported
    # error is only at the coincidence rate (0.182) --
    # naive consumption fits the sampler, not the teacher,
    # so the ungated teacher error is not the label these
    # states are fitted to (see the docstring finding).
    for r in results["all_naive"]:
        assert r["drift"] > 0.70
        assert r["imp_fb"] > 0.90
    assert _mean(results, "all_naive", "fit") < 0.30
    assert _mean(results, "all_naive", "tail") < 0.30
    assert _mean(results, "all_naive", "joint") > 0.50
    assert _mean(results, "all_naive", "imp_coll") < 0.35


def test_full_spec_dominates_every_ablation_jointly(results):
    # The joint readout -- fit at pooled imported error:
    # full spec has the highest fit AND joint imported
    # error at or below every ablation's. Each ablation
    # is a pair of rules with the third removed, so this
    # is also the no-pair-substitutes statement.
    full_fit = _mean(results, "full", "fit")
    full_joint = _mean(results, "full", "joint")
    for arm in ARMS:
        if arm == "full":
            continue
        assert full_fit > _mean(results, arm, "fit") + 0.20, arm
        assert full_joint <= _mean(results, arm, "joint") + 0.01, arm
