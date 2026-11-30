"""CPU gate for the feedback-mitigation SELECTOR claim --
the chain probe joining PR #351 (feedback confidence price
curve, with its two strengthener mitigations) to PR #347
(feedback-layer confidence gate). Neither anchor chose
BETWEEN the strengtheners; this test measures the choice.

The chain so far. The distillation loop's missing rollout
loop has a FEEDBACK layer (#347, PROVEN there): a
verifier's sparse verdicts on student states are gated by
confidence BEFORE Gaussian-kernel projection
densification; the gate removed the planted
unreliable-verifier subset's imported error exactly
(0.967 -> 0.000, the oracle) when confidence was
informative by construction, and dropped neighbourhoods
must be routed to NO supervision, never to densifier
leakage. #351 (PROVEN there) swept confidence QUALITY at
that layer with a pooled-marginal knob (marginal and
expected drop count identical at every level; only the
confidence-reliability correlation varies) and priced two
strengtheners stacked on the degraded gate:

  * (A) AGREEMENT -- multi-draw agreement: the verifier is
    queried 3 times per labelled state; a verdict
    supervises only if all 3 draws unanimously agree AND
    it passes the confidence gate. At #351's low level
    (p = 0.25) it recovered 87% of the gated arm's
    excess-over-perfect imported error at fit cost 0.002.
    Its channel is a GIFT (#351 gift (v)): the planted
    unreliable verifier was UNSTABLE under re-querying
    (each draw its shortcut label w.p. 0.5, else a uniform
    other label).
  * (B) CORROBORATE -- post-densification re-gating: a
    state is supervised only if at least 2 distinct
    retained sources contribute kernel weight >= 0.25 to
    it. At the low level it recovered 50% at fit cost
    0.206. It uses no second channel, only geometry, and
    #351 named it the bound for the STABLY-wrong case.

CHAIN QUESTION (untested by either anchor): #351 left
the strengthener choice as a default -- agreement first,
corroboration as fallback -- with no measured selector.
Which strengthener wins is decided by a regime variable
neither anchor swept: the unreliable verifier's error
STABILITY s, the fraction of its wrong verdicts that are
stable under re-querying (s = 0 is #351's mitigation-A
world, every wrong verdict an independent draw; s = 1 is
the stably-wrong world, every wrong verdict a fixed
property of the state). And can an observable computed
WITHOUT ground truth -- the cross-draw disagreement rate
on gated states, from repeated verifier queries only --
pick the right strengthener per regime?

CLAIM TESTED: (1) agreement's recovery DECAYS with s
(from #351's 87% at s = 0 toward ~0 at s = 1) while
corroboration's recovery is FLAT in s, so the better
strengthener crosses over at an interior s; (2) the
cross-draw disagreement rate separates the regimes
(high disagreement = unstable-error regime, agreement
wins; near-zero disagreement while the gate still leaks
= stable-error regime, corroboration wins), and a
selector that picks agreement iff the gated disagreement
rate exceeds a fixed threshold TAU = 0.08 achieves
within a small measured margin of the per-regime best
arm at every s.

Toy operationalization. #351's feedback world is reused
verbatim in structure: 120 states in 24 clusters of 5
sharing one true label (C = 6); a sparse verifier labels
2 of 5 states per cluster; 6 clusters are the planted
unreliable-verifier subset (verdicts = the #343 shortcut
label: class 1, or class 2 where the truth is 1).
Retained verdicts are densified by a Gaussian kernel
(sigma 1.1, default pseudo-count W0 = 0.5) onto all
states; states whose retained kernel mass falls below
COV_EPS = 0.5 receive NO supervision (#347's routing
clause). Student = per-state logit table, 60 full-batch
SGD steps at LR 0.3 on the dense soft targets. Imported
error = fraction of the 30 unreliable-cluster states
predicted as the wrong label; reliable fit = accuracy
on the 90 reliable-cluster states.

  * OPERATING POINT (fixed, stated as gift (ii)): the
    confidence signal sits at #351's LOW level (pooled-
    marginal knob at p = 0.25), where the gated arm
    imports 0.650 -- enough gate leakage for a
    strengthener choice to matter. At #351's perfect
    level the gate alone imports 0.000 and there is
    nothing to select over.
  * THE STABILITY KNOB (the new construction): each
    unreliable verdict is independently STABLE with
    probability s (a per-verdict flag, drawn from one
    RNG stream shared across s values, so the stable
    set is nested as s grows). A stable verdict returns
    its shortcut label on all 3 re-query draws; an
    unstable verdict re-draws per #351 gift (v)
    (shortcut w.p. 0.5, else a uniform other label).
    Reliable verdicts repeat on every draw at every s,
    as in #351. Sweep s in {0, 0.25, 0.5, 0.75, 1.0}.
  * ARMS at each s (identical worlds, confidences and
    budgets per seed; 8 seeds): (a) gated only (#347
    form, at the low level); (b) gated + agreement
    (#351-A form: unanimous-3 AND gate); (c) gated +
    corroboration re-gate (#351-B form); (d) SELECTOR:
    per seed, agreement if the seed's gated disagreement
    rate > TAU = 0.08, else corroboration -- the pick
    uses only re-query draws, never ground truth.
    Controls at the operating point: ungated, the
    perfect-confidence gate (p = 1.00), and the shuffled
    gate (permutation of the perfect level's confidences,
    the anchors' zero-signal price). Corroboration never
    sees the re-query draws, so arm (c) is the same run
    at every s (its flatness is by construction, gift
    (iii)); it is evaluated once per seed.
  * RECOVERY of a strengthener at stability s =
    (gated - arm) / gated imported error at the same s:
    the fraction of the gated arm's excess-over-perfect
    removed (the perfect gate imports 0.000 at this
    world, so the gated arm's imported error IS its
    excess, as in #351's accounting).

Modeling gifts, stated plainly: (i) stability is a
PLANTED per-verdict property with known ground truth;
real verifier errors sit somewhere on this axis per
verdict type, not at one swept landmark, and where a
real verifier lands is exactly what a planted knob
cannot measure. (ii) Confidence quality is fixed at one
degraded level; the selector is priced at that operating
point only -- at a stronger signal the gated baseline
leaks less and every recovery denominator shrinks. (iii)
Corroboration's flatness in s is BY CONSTRUCTION (the
arm never sees re-query draws); the measured content is
its LEVEL (50% recovery, 0.206 fit cost) against
agreement's decay curve, and the crossover they make.
(iv) The disagreement rate conflates two things: the
unstable share (1 - s) and the unreliable share of the
gated set (how much wrong mass the degraded gate let
through). Both push the same way for the selector --
more leaked unstable mass is exactly when agreement
helps most -- but the rate is a regime statistic, not
an estimate of s. (v) The selector threshold TAU = 0.08
was chosen on this toy's seeds (iteration round 2 swept
TAU in {0.06, 0.08, 0.10, 0.12}); the endpoint
disagreement means (0.178 at s = 0, 0.000 at s = 1) sit
far from every swept threshold, and the selector stays
within +0.01 of the per-regime best across the whole
swept TAU range, so the choice is not knife-edge -- but
it is in-sample, and a real deployment would set TAU
from its own re-query statistics. (vi) Students are
per-state logit tables, as in the anchors: states share
parameters ONLY through the densifier's targets, which
is exactly the channel under test.

Demonstrated shape asserted below (verdict PROVEN;
8-seed means at the low operating point; gated imports
0.650 at every s, since neither the gate nor the world
depends on s):

  s      disag   agree  recA   corrob  recB   selector  sel-best
  0.00   0.178   0.083   0.87    0.325   0.50    0.083    +0.000
  0.25   0.123   0.258   0.60    0.325   0.50    0.254    -0.004
  0.50   0.100   0.338   0.48    0.325   0.50    0.325    +0.000
  0.75   0.067   0.421   0.35    0.325   0.50    0.308    -0.017
  1.00   0.000   0.650   0.00    0.325   0.50    0.325    +0.000

Controls reproduce the anchors at this operating point:
ungated 0.967, perfect gate 0.000, shuffled gate 0.792
(#351's low row and shuffled endpoint). Agreement's
recovery decays monotonically and crosses
corroboration's flat 50% between s = 0.25 (60% vs 50%)
and s = 0.75 (35% vs 50%) -- the crossover is interior,
near s = 0.5, where the two arms tie (0.338 vs 0.325).
The selector is never worse than the per-regime best
arm on 8-seed means (worst margin +0.000) and BEATS the
better fixed arm's mean at s = 0.25 / 0.75: per-seed
selection exploits that disagreement also tracks each
seed's leak composition (seeds whose gate leaked more
unstable mass disagree more AND gain more from
agreement). The selector inherits its pick's fit cost:
reliable fit 0.861 at s = 0 (agreement's ~zero cost,
vs gated 0.863) falling to 0.657 at s = 1
(corroboration's 0.206 cost) -- in the stable regime the
selector pays corroboration's price because that is the
only arm that still buys recovery there. Agreement's
own fit cost stays <= 0.002 at every s (it only ever
drops unstable unreliable verdicts; reliable verdicts
are unanimous by construction).

Iteration log (one refinement per round):
  1. Prototype (numpy-style port of #351's feedback
     world in torch, per-verdict stability flags with
     nested RNG coupling across s): endpoints reproduce
     #351's low row EXACTLY (gated 0.650, agreement at
     s = 0 recovers 87%, corroboration 50%, fit 0.863);
     agreement recovery decays monotonically
     0.87/0.60/0.48/0.35/0.00 and mean disagreement
     falls 0.178 -> 0.000 across the sweep.
  2. Selector pricing: threshold sweep TAU in
     {0.06, 0.08, 0.10, 0.12} -- TAU = 0.08 is never
     worse than the per-regime best on 8-seed means
     (margins +0.000/-0.004/+0.000/-0.017/+0.000) and
     every swept TAU stays within +0.01 of best, so
     TAU = 0.08 is fixed for the test.
  3. Torch port as this file (controls added: ungated /
     perfect / shuffled at the operating point; soft
     imported mass carried as a secondary readout) +
     assertions set on 8-seed means with margins inside
     the demonstrated values. Claims decided at round
     2; loop stops.
  4. Clean skip verified against the broken particlegan
     stub (module-level skip, no collection errors).

What is NOT asserted: the anchors' paper numbers, any
real verifier's stability (where real errors land on
the s axis is what a planted knob cannot measure), the
selector at other confidence levels (gift (ii)), any
claim that disagreement estimates s itself (gift (iv)),
and anything about sequence-level feedback or smearing
through shared adapter weights (gift (vi)).
Pure torch toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not provide
the EMPF recipe (the house guard for this paper-test
family, PR #273's guarded-import pattern).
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
N_CLUST = 24         # state clusters (neighbourhoods)
PER = 5              # states per cluster
N = N_CLUST * PER    # 120 states
DIM = 8              # embedding dimension
LAB_PER_CLUST = 2    # verifier-labelled states per cluster
N_UNREL_CLUST = 6    # planted unreliable-verifier clusters
SIGMA = 1.1          # densifier kernel width
NOISE_EMB = 0.35     # within-cluster embedding noise
CENT_SCALE = 1.6     # cluster centroid spread
W0 = 0.5             # default pseudo-count in the densifier
COV_EPS = 0.5        # coverage floor on retained kernel mass
FB_STEPS = 60        # full-batch SGD steps on the dense targets
FB_LR = 0.3
THRESH = 0.70        # confidence gate threshold (both anchors')
CORROB_W = 0.25      # arm B: per-source weight that counts as support
P_LOW = 0.25         # operating point: #351's low confidence level
TAU = 0.08           # selector: disagreement threshold (round 2)
S_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)


def _informative(rng, hi):
    return rng.uniform(0.82, 0.98) if hi else rng.uniform(0.25, 0.55)


def _draw_conf(rng, rel, p, hi_share):
    """#351's confidence-quality knob. With probability p
    the confidence is drawn from the verdict's own
    reliability range; with probability 1 - p from the
    pooled marginal (reliability-blind). The pooled
    marginal -- and so the gate's expected drop count --
    is identical at every level; only the correlation
    with reliability varies."""
    if rng.random() < p:
        return _informative(rng, rel)
    return _informative(rng, rng.random() < hi_share)


def _build_feedback(seed):
    """#347/#351's planted world: cluster embeddings, true
    labels, the unreliable-cluster set, sparse verdicts
    (shortcut label in unreliable clusters)."""
    rng = np.random.default_rng(seed)
    cl_lab = np.array([i % C for i in range(N_CLUST)])
    rng.shuffle(cl_lab)
    cents = rng.normal(0, CENT_SCALE, size=(N_CLUST, DIM))
    emb = (np.repeat(cents, PER, axis=0)
           + rng.normal(0, NOISE_EMB, size=(N, DIM)))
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
    verdict = {}
    for j in labeled:
        j = int(j)
        verdict[j] = ((1 if y[j] != 1 else 2)
                      if cl_of[j] in unrel_cl else int(y[j]))
    wrong = np.array([1 if t != 1 else 2 for t in y])
    return dict(emb=emb, y=y, cl_of=cl_of, unrel_cl=unrel_cl,
                labeled=labeled, verdict=verdict, wrong=wrong)


def _kernel(emb):
    d2 = ((emb[:, None, :] - emb[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-d2 / (2 * SIGMA ** 2))


def _densify(W, world, retained):
    """#347's densifier: retained verdicts projected onto
    all states by the Gaussian kernel; the W0 pseudo-count
    sends dropped mass toward the uniform default instead
    of renormalizing it onto the surviving sources."""
    src = [int(j) for j in world["labeled"] if int(j) in retained]
    if not src:
        return np.full((N, C), 1.0 / C), np.zeros(N), src
    Ws = W[:, src]
    tot = Ws.sum(axis=1)
    onehot = np.zeros((len(src), C))
    for k, j in enumerate(src):
        onehot[k, world["verdict"][j]] = 1.0
    tgt = (Ws @ onehot + W0 / C) / (tot + W0)[:, None]
    return tgt, tot, src


def _train_feedback(tgt, active_mask):
    """#347's student: per-state logit table, full-batch
    SGD on the dense soft targets of the active states
    (per-state losses summed). Inactive states keep the
    default."""
    logits = torch.zeros(N, C, dtype=torch.float64,
                         requires_grad=True)
    opt = torch.optim.SGD([logits], lr=FB_LR)
    target = torch.tensor(tgt, dtype=torch.float64)
    active = torch.tensor(active_mask, dtype=torch.bool)
    for _ in range(FB_STEPS):
        opt.zero_grad()
        logp = torch.log_softmax(logits, dim=1)
        loss = -(target[active] * logp[active]).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        probs = torch.softmax(logits, dim=1).numpy()
        pred = logits.argmax(dim=1).numpy()
    return pred, probs


def _run_seed(seed):
    world = _build_feedback(seed)
    W = _kernel(world["emb"])
    y, wrong = world["y"], world["wrong"]
    unrel_mask = np.array(
        [world["cl_of"][i] in world["unrel_cl"] for i in range(N)])
    rel_mask = ~unrel_mask
    lab = [int(j) for j in world["labeled"]]
    rel_of = {j: world["cl_of"][j] not in world["unrel_cl"]
              for j in lab}
    hi_share = float(np.mean([rel_of[j] for j in lab]))

    def evaluate(retained, corroborate=False):
        tgt, tot, src = _densify(W, world, retained)
        active = tot >= COV_EPS
        if corroborate and src:
            Ws = W[:, src]
            active = active & ((Ws >= CORROB_W).sum(axis=1) >= 2)
        pred, probs = _train_feedback(tgt, active)
        return dict(
            imp_hard=float(np.mean(pred[unrel_mask] == wrong[unrel_mask])),
            imp_soft=float(np.mean(probs[unrel_mask, wrong[unrel_mask]])),
            fit_rel=float(np.mean(pred[rel_mask] == y[rel_mask])),
            cov=float(np.mean(active)),
        )

    out = {}
    out["ungated"] = evaluate(set(lab))
    # Perfect gate: the p = 1.00 level's confidences
    # (#351 stream index 0), gate at the same threshold.
    rngp = random.Random(40000 + seed * 131 + 0)
    conf_perf = {j: _draw_conf(rngp, rel_of[j], 1.0, hi_share)
                 for j in lab}
    out["perfect"] = evaluate(
        {j for j in lab if conf_perf[j] >= THRESH})
    # Operating point: the low level's confidences
    # (#351 stream index 3). Same draws at every s.
    rng = random.Random(40000 + seed * 131 + 3)
    conf = {j: _draw_conf(rng, rel_of[j], P_LOW, hi_share) for j in lab}
    gated = {j for j in lab if conf[j] >= THRESH}
    out["gated"] = evaluate(gated)
    out["corroborate"] = evaluate(gated, corroborate=True)
    # Shuffled control: permutation of the perfect draws
    # (the anchors' zero-signal price; no re-query draws,
    # so the same arm at both s endpoints).
    confs = np.array([conf_perf[j] for j in lab])
    rngsh = np.random.default_rng(50000 + seed)
    sh = confs.copy()
    rngsh.shuffle(sh)
    out["shuffled"] = evaluate(
        {lab[k] for k in range(len(lab)) if sh[k] >= THRESH})
    # Stability sweep: agreement arm + disagreement rate
    # + selector pick, per s. The stability-flag stream
    # is re-seeded identically per s, so a verdict stable
    # at s stays stable at every larger s (nested sets).
    out["by_s"] = {}
    for s in S_VALUES:
        rngf = random.Random(70000 + seed)
        rngd = random.Random(60000 + seed * 131 + 3)
        retained = set()
        n_dis = 0
        for j in lab:
            if j not in gated:
                continue
            if rel_of[j]:
                draws = [world["verdict"][j]] * 3
            elif rngf.random() < s:
                draws = [world["verdict"][j]] * 3  # stable wrong
            else:
                draws = []
                for _ in range(3):
                    if rngd.random() < 0.5:
                        draws.append(world["verdict"][j])
                    else:
                        others = [c for c in range(C)
                                  if c != world["verdict"][j]]
                        draws.append(others[rngd.randrange(len(others))])
            if len(set(draws)) == 1:
                retained.add(j)
            else:
                n_dis += 1
        agree = evaluate(retained)
        disag = n_dis / len(gated) if gated else 0.0
        pick = agree if disag > TAU else out["corroborate"]
        out["by_s"][s] = dict(
            agree=agree, disag=disag,
            selector=dict(imp_hard=pick["imp_hard"],
                          fit_rel=pick["fit_rel"],
                          arm="agree" if disag > TAU else "corroborate"))
    return out


@pytest.fixture(scope="module")
def results():
    _empf_recipe()
    return {seed: _run_seed(seed) for seed in SEEDS}


def _mean(results, key, field="imp_hard"):
    return float(np.mean([results[s][key][field] for s in SEEDS]))


def _smean(results, s, arm, field="imp_hard"):
    if arm in ("agree", "selector"):
        return float(np.mean(
            [results[sd]["by_s"][s][arm][field] for sd in SEEDS]))
    return _mean(results, arm, field)


def _disag(results, s):
    return float(np.mean([results[sd]["by_s"][s]["disag"]
                          for sd in SEEDS]))


def _recovery(results, s, arm):
    g = _mean(results, "gated")
    return (g - _smean(results, s, arm)) / g


def test_anchor_controls_reproduced(results):
    # The anchors' prices at this operating point: ungated
    # densified feedback imports (nearly) everything, the
    # perfect-confidence gate imports nothing, the low
    # gate leaks the demonstrated 0.650, and the shuffled
    # control prices the signal (0.792 in #351).
    assert _mean(results, "ungated") > 0.90
    assert _mean(results, "perfect") < 0.02
    assert 0.55 < _mean(results, "gated") < 0.75
    assert _mean(results, "shuffled") > _mean(results, "gated") + 0.05
    assert _mean(results, "shuffled") < _mean(results, "ungated")


def test_agreement_recovery_decays_with_stability(results):
    # Claim (1), agreement side: recovery starts at
    # #351's low-level value (demonstrated 0.87) and
    # decays monotonically to ~0 at s = 1, where every
    # wrong verdict is stable and unanimous re-querying
    # filters nothing (demonstrated steps -0.27 / -0.12 /
    # -0.13 / -0.35).
    recs = [_recovery(results, s, "agree") for s in S_VALUES]
    assert recs[0] > 0.70
    for a, b in zip(recs, recs[1:]):
        assert b < a - 0.05
    assert recs[-1] < 0.05
    # Agreement's fit cost stays near zero at every s:
    # it only ever drops unstable unreliable verdicts.
    for s in S_VALUES:
        assert (_mean(results, "gated", "fit_rel")
                - _smean(results, s, "agree", "fit_rel")) < 0.02


def test_corroboration_flat_and_crossover(results):
    # Claim (1), corroboration side + crossover: the
    # geometry-only arm recovers a flat demonstrated 50%
    # at a real fit cost (0.206) -- it never sees the
    # re-query draws, so its level is the same run at
    # every s -- and agreement crosses it at an interior
    # s: strictly above at s = 0.25 (0.60 vs 0.50),
    # strictly below at s = 0.75 (0.35 vs 0.50).
    rec_b = _recovery(results, 0.0, "corroborate")
    assert 0.35 < rec_b < 0.65
    assert (_mean(results, "gated", "fit_rel")
            - _mean(results, "corroborate", "fit_rel")) > 0.10
    assert _recovery(results, 0.25, "agree") > rec_b + 0.03
    assert _recovery(results, 0.75, "agree") < rec_b - 0.05


def test_disagreement_separates_regimes(results):
    # Claim (2), the observable: the gated cross-draw
    # disagreement rate (repeated verifier queries only,
    # no ground truth) falls monotonically from the
    # unstable endpoint (demonstrated 0.178) to EXACTLY
    # zero at the stable endpoint, where every gated
    # verdict -- reliable or stably wrong -- repeats.
    rates = [_disag(results, s) for s in S_VALUES]
    assert rates[0] > 0.12
    for a, b in zip(rates, rates[1:]):
        assert b < a - 0.01
    assert rates[-1] < 0.01
    # Per-seed endpoint separation around TAU: every seed
    # disagrees above threshold at s = 0 and no seed
    # disagrees at all at s = 1.
    for sd in SEEDS:
        assert results[sd]["by_s"][0.0]["disag"] > TAU
        assert results[sd]["by_s"][1.0]["disag"] == 0.0


def test_selector_matches_per_regime_best(results):
    # Claim (2), the selector: picking agreement iff the
    # gated disagreement rate exceeds TAU lands within a
    # small margin of the per-regime best fixed arm at
    # EVERY s (demonstrated margins +0.000 / -0.004 /
    # +0.000 / -0.017 / +0.000 -- negative means per-seed
    # selection beats the better arm's mean), while
    # beating the gated arm outright everywhere.
    for s in S_VALUES:
        sel = _smean(results, s, "selector")
        best = min(_smean(results, s, "agree"),
                   _mean(results, "corroborate"))
        assert sel < best + 0.03
        assert sel < _mean(results, "gated") - 0.25
    # At the endpoints the selector IS the best arm on
    # every seed (see the per-seed separation test): its
    # mean equals agreement's at s = 0 and
    # corroboration's at s = 1.
    assert abs(_smean(results, 0.0, "selector")
               - _smean(results, 0.0, "agree")) < 0.01
    assert abs(_smean(results, 1.0, "selector")
               - _mean(results, "corroborate")) < 0.01


def test_selector_inherits_picked_fit_cost(results):
    # The selector's price is its pick's price: at s = 0
    # it pays agreement's ~zero fit cost, and at s = 1 it
    # pays corroboration's full cost -- in the stable
    # regime that cost is the only route to recovery.
    assert (_mean(results, "gated", "fit_rel")
            - _smean(results, 0.0, "selector", "fit_rel")) < 0.02
    assert (_mean(results, "gated", "fit_rel")
            - _smean(results, 1.0, "selector", "fit_rel")) > 0.10
