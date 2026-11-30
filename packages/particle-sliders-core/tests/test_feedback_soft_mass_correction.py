"""CPU gate for the soft-mass correction claim at the
feedback seat -- the chain test joining PR #367 (three-
number gate protocol at the feedback layer, cycle 37) to
PR #347 (feedback-layer confidence gate). #367 located a
tax neither anchor fixed; this test decides whether a
post-densification correction of the soft targets pays
it back where #367 said the layer difference lives: the
utility tail.

The chain, layer by layer. The distillation loop's
missing rollout loop (see #343 / #347 / #367) has a
FEEDBACK layer (#347, PROVEN there): a verifier's sparse
verdicts are confidence-GATED before Gaussian-kernel
densification (sigma = 1.1) projects them onto all
states; the gate removed ALL planted imported error
(0.000 hard, exactly the oracle gate), and states whose
retained kernel mass falls below COV_EPS = 0.5 receive
NO supervision (the fallback rule -- #347's seam 2:
training them on densifier leakage re-imports 0.250).

#367 then applied #363's three-number protocol at this
seat and found the dilution tax: admission precision
and HARD target precision track each other at
sigma = 1.1, but SOFT target mass (mean target mass on
the ground-truth label over covered states) trails hard
by 0.20-0.27 in EVERY arm -- W0 pseudo-count dilution
plus cross-label leakage shave the supervision signal
without flipping its argmax -- and the cleanest gate
pays most (gated soft 0.722 vs hard 0.996). Utility's
tail is where the arms separate (ungated -0.183,
gated 0.000 = oracle); its head ties gated with
ungated (+0.818 vs +0.819).

CHAIN QUESTION: does a POST-DENSIFICATION CORRECTION
of the gated arm's soft targets recover the dilution
tax AND move the tail? Claim as posed: at least one
correction arm recovers >= 50% of the gated arm's
soft-mass deficit AND improves utility TAIL by
>= +0.03 over the gated baseline, at imported error
(hard) <= gated baseline + 0.01.

A note on the deficit's reference: by #347's gift (i)
the gated arm EQUALS the oracle gate on every readout
including soft mass (both 0.722), so a deficit measured
gated-vs-oracle is zero by construction and cannot be
the claim's intent. The deficit is therefore measured
against the non-diluted reference #367 itself reported
-- the arm's own HARD target precision (0.996): the
dilution gap hard - soft = 0.274 is the tax, and
recovery is the fraction of that gap a correction
closes. (Against unit mass the numbers are near-
identical: gaps 0.278, recoveries within 0.01.)

Toy operationalization: #347/#367's apparatus VERBATIM
(same world, kernel, densifier, fallback rule, student,
gate), plus two correction arms applied to the gated
arm's densified targets, on COVERED states only, after
densification and before training. 120 states in 24
clusters of 5 sharing one true label, C = 6; sparse
verifier labels 2 of 5 per cluster (48 verdicts); 6
clusters planted unreliable (shortcut label, confidence
0.25-0.55); reliable verdicts correct, confidence
0.82-0.98. Student: per-state logit table, 60 full-
batch SGD steps at LR 0.3. 8 seeds, identical worlds.

Arms:
  (a) gated    -- confidence >= 0.70 retained,
                  densified, NO correction (baseline;
                  must replicate #347/#367: imported
                  error 0.000, soft ~ 0.722).
  (b) gated+renorm -- MASS RENORMALIZATION: decompose
                  each covered state's target into its
                  kernel vote (the target with the W0
                  uniform pseudo-count stripped and the
                  vote renormalized to unit mass) and
                  rescale so the vote carries exactly
                  the state's kernel-weighted mean
                  ADMITTED CONFIDENCE cbar (the mass the
                  admitted verdicts themselves claim):
                  tgt' = (1 - cbar)/C + cbar * vote.
                  The uniform residue is what an
                  admitted verdict leaves unclaimed, no
                  more, no less.
  (c) gated+sharp -- TEMPERATURE SHARPENING of the
                  densified targets at T = 0.5 (chosen
                  in round 2's sweep, then fixed):
                  tgt' proportional to tgt ** (1/T).
  (d) ungated  -- all 48 verdicts densified (control).
  (e) oracle   -- drops exactly the planted subset
                  (reference; equals (a) by gift (i)).
  (f) nofb     -- no feedback; utility's zero point.

Readouts (#367's amended protocol): admission
precision; SOFT target mass vs ground truth (mean
target mass on the true label, covered states); HARD
target precision; utility HEAD and TAIL separately
(post-training accuracy minus nofb, split by reliable
/ planted-unreliable clusters); IMPORTED ERROR (hard,
#347's definition: fraction of unreliable-cluster
states predicted as the planted wrong label).

Modeling gifts, stated plainly: (i)-(iv) inherited
from #347/#367 verbatim: confidence separates the
planted subset exactly by construction, so gated ==
oracle on every readout and the deficit reference
above is the hard precision, not the oracle; cluster-
mates share a true label (geometry-label alignment is
perfect, the densifier's own assumption); the
unreliable subset, shortcut label and geometry are
PLANTED with known ground truth; the student is a
per-state logit table, so states share parameters
ONLY through the densifier's targets. (v) NEW, the
corrections' gift: both corrections are applied ONLY
to covered states and respect the fallback rule --
neither creates supervision where the gate routed a
neighbourhood to none. This is not an oversight; it
is #347's seam-2 discipline, and round 5 below prices
breaking it. (vi) The renormalization's cbar uses the
verdicts' stated confidences as masses: in this world
admitted confidences are honest by construction
(0.82-0.98, all correct); a correction that trusts
stated confidence inherits whatever a real verifier's
miscalibration would do to it -- untested here.

Demonstrated shape asserted below (verdict PARTIAL /
NOT REPRODUCED -- the claim's two legs SPLIT): the
SOFT leg is PROVEN for both corrections. Renormali-
zation lifts gated soft mass 0.722 -> 0.881 (closes
58% of the 0.274 dilution gap) and sharpening at
T = 0.5 lifts it to 0.960 (closes 87%), on EVERY seed,
at imported error still exactly 0.000 and hard target
precision unchanged (0.996 -- neither correction
flips an argmax; both are pure mass moves). The TAIL
leg is NOT REPRODUCED, and the failure is structural,
not a tuning miss: tail utility is +0.000 for the
gated baseline and +0.000 for BOTH corrections, on
every seed -- a delta of exactly zero, not a small
one. The mechanism is measured inside the test:
coverage of tail states under the gate is 0.000 on
every seed (the fallback rule routes ALL 30 planted-
unreliable states to no supervision), so a post-
densification correction has NO tail target to act
on. The tail is COVERAGE-bound, not mass-bound: the
dilution tax is paid by the states the gate admits
(the head, whose hard utility is already saturated
at +0.818 and does not move either), while the tail's
zero is the price of the fallback rule itself. The
only channel that reaches the tail -- training
below-floor states on corrected leakage targets,
round 5's diagnostic -- moves tail utility DOWN
(-0.133) and re-imports exactly #347's leaktrain
error (0.250 hard), for every correction: the tail
can be bought only with imported error, which the
claim's third leg forbids. So: ship the correction
for what it proves (target mass is recoverable at
zero error cost), and do not expect it to move the
tail -- the tail moves only when coverage policy
changes, and #347 already priced that change.

Measured on pop-os (torch, particlegan 0.10.1), 8
seeds, means (arm: admission / target hard / target
soft / utility head / utility tail / imported hard):
  ungated:      0.750 / 0.750 / 0.555 / +0.819 / -0.183 / 0.967
  gated:        1.000 / 0.996 / 0.722 / +0.818 /  0.000 / 0.000
  gated+renorm: 1.000 / 0.996 / 0.881 / +0.818 /  0.000 / 0.000
  gated+sharp:  1.000 / 0.996 / 0.960 / +0.818 /  0.000 / 0.000
  oracle:       1.000 / 0.996 / 0.722 / +0.818 /  0.000 / 0.000
  nofb:         --    / --    / --    /  0.000 /  0.000 / 0.000
Soft-mass recovery (share of the gated dilution gap
hard - soft = 0.274 closed): renorm 0.58, sharp 0.87.
Tail coverage under the gate: 0.000 on every seed.

Iteration log (one refinement per round):
  1. Baseline corrections at first guesses (renorm as
     constructed above; sharpening T = 0.5): soft
     0.722 -> 0.881 / 0.960, imported error 0.000,
     head +0.818 -- but tail +0.000 for both. Soft
     leg passes at first attempt; tail leg fails.
  2. Temperature sweep ONLY (T = 0.7 / 0.35 / 0.25):
     soft 0.878 / 0.989 / 0.995, tail +0.000 at every
     temperature. Sharpening saturates toward one-hot
     without touching the tail; T = 0.5 fixed as the
     arm (the mildest temperature clearing the claim's
     soft bar with margin, not a near-one-hot).
  3. Renormalization rule variant ONLY (strip W0 and
     renormalize the vote to UNIT mass): soft 0.962,
     tail still +0.000 -- recovers more mass but
     claims more certainty than the admitted verdicts
     state; rejected as the arm, the confidence-mass
     rule from round 1 kept as the construction.
  4. Coverage diagnosis (no arm change): tail
     coverage under the gate is 0.000 on EVERY seed --
     no tail state is supervised, so no post-
     densification correction can act on the tail.
     The tail failure is structural, not parametric.
  5. Fallback-breaking diagnostic ONLY (train below-
     floor states on corrected targets): tail utility
     -0.133 and imported error 0.250 for EVERY
     correction -- #347's leaktrain number exactly.
     The tail is reachable only by importing error;
     the diagnostic is NOT kept as an arm (it violates
     gift (v) / #347's seam 2), only as this log line
     and the docstring's mechanism claim.
  6. Final assembly: assertions encoded at exactly
     the demonstrated margins (never widened); the
     claim asserted as its demonstrated split (soft
     leg proven, tail leg bounded at zero); skip-gate
     verified against the broken particlegan stub
     (module-level skip, no collection errors).

What is NOT asserted: the anchors' paper numbers, any
claim about real verifiers (noisy or miscalibrated
confidence -- gift (vi) -- , non-planted errors), any
claim that a correction could move the tail under a
DIFFERENT coverage policy (round 5 prices the one
policy change tried, and it imports error), anything
about smearing through shared adapter weights (gift
(iv)), and any utility claim for the corrections at
the head (head utility is saturated in this toy, so
the recovered soft mass shows up in the target
readout, not in a utility readout -- whether sharper
targets buy utility where the head is NOT saturated
is a different toy). Pure torch toy on CPU, single-
threaded, seeded. Skips cleanly when the installed
particlegan does not provide the EMPF recipe (the
house guard for this paper-test family, PR #273's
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
# #347/#367's apparatus, verbatim.
C = 6                # label classes
N_CLUST = 24         # state clusters (neighbourhoods)
PER = 5              # states per cluster
N = N_CLUST * PER    # 120 states
DIM = 8              # embedding dimension
LAB_PER_CLUST = 2    # verifier-labelled states per cluster (sparse)
N_UNREL_CLUST = 6    # planted unreliable-verifier clusters
THRESH = 0.70        # confidence gate threshold (#347's)
SIGMA = 1.1          # densifier kernel width (operating width)
NOISE = 0.35         # within-cluster embedding noise
CENT_SCALE = 1.6     # cluster centroid spread
W0 = 0.5             # default pseudo-count in the densifier
COV_EPS = 0.5        # coverage floor on retained kernel mass
STEPS = 60           # full-batch SGD steps on the dense targets
LR = 0.3
TEMP = 0.5           # sharpening temperature (round 2, then fixed)
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
ARMS = ("ungated", "gated", "renorm", "sharp", "oracle", "nofb")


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


def _kernel(emb):
    d2 = ((emb[:, None, :] - emb[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-d2 / (2 * SIGMA ** 2))


def _densify(W, world, retained):
    """Project retained verdicts onto all states (#347's,
    verbatim). Also returns each state's kernel-weighted
    mean admitted confidence (the renorm arm's cbar)."""
    src = [int(j) for j in world["labeled"] if int(j) in retained]
    if not src:
        return np.full((N, C), 1.0 / C), np.zeros(N), np.zeros(N)
    Ws = W[:, src]
    tot = Ws.sum(axis=1)
    onehot = np.zeros((len(src), C))
    confs = np.array([world["conf"][j] for j in src])
    for k, j in enumerate(src):
        onehot[k, world["verdict"][j]] = 1.0
    tgt = (Ws @ onehot + W0 / C) / (tot + W0)[:, None]
    cbar = (Ws @ confs) / np.maximum(tot, 1e-12)
    return tgt, tot, cbar


def _correct(tgt, tot, cbar, mode):
    """The new instrument: post-densification correction
    of the soft targets, covered states only (gift (v)).
    'renorm': strip the W0 uniform pseudo-count, renorm-
    alize the kernel vote to unit mass, then rescale so
    the vote carries exactly cbar (the admitted
    verdicts' confidence mass) and the uniform residue
    carries the rest. 'sharp': temperature sharpening
    at TEMP. Both are pure mass moves: neither changes
    any covered target's argmax."""
    if mode == "base":
        return tgt
    out = tgt.copy()
    covered = tot >= COV_EPS
    if mode == "renorm":
        vote = (tgt * (tot + W0)[:, None] - W0 / C) \
            / np.maximum(tot, 1e-12)[:, None]
        vote = np.clip(vote, 0, None)
        vote = vote / np.maximum(vote.sum(axis=1, keepdims=True), 1e-12)
        out[covered] = (1.0 - cbar[covered])[:, None] / C \
            + cbar[covered][:, None] * vote[covered]
    elif mode == "sharp":
        p = np.power(np.clip(tgt, 1e-12, None), 1.0 / TEMP)
        p = p / p.sum(axis=1, keepdims=True)
        out[covered] = p[covered]
    return out


def _train(tgt, tot):
    """Per-state logit table trained by full-batch SGD on
    the dense soft targets (#347's, verbatim). States
    below the coverage floor are not trained."""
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


def _run_seed(seed):
    world = _build_world(seed)
    W = _kernel(world["emb"])
    y, wrong = world["y"], world["wrong"]
    cl_of = world["cl_of"]
    unrel_mask = np.array([cl_of[i] in world["unrel_cl"] for i in range(N)])
    rel_mask = ~unrel_mask
    lab = [int(j) for j in world["labeled"]]
    conf = world["conf"]

    gated_ret = {j for j in lab if conf[j] >= THRESH}
    spec = {
        "ungated": (set(lab), "base"),
        "gated": (gated_ret, "base"),
        "renorm": (gated_ret, "renorm"),
        "sharp": (gated_ret, "sharp"),
        "oracle": ({j for j in lab if cl_of[j] not in world["unrel_cl"]},
                   "base"),
        "nofb": (set(), "base"),
    }
    out = {}
    for arm in ARMS:
        ret, mode = spec[arm]
        entry = {}
        tgt, tot, cbar = _densify(W, world, ret)
        ctgt = _correct(tgt, tot, cbar, mode)
        covered = tot >= COV_EPS
        entry["cov_tail"] = float(np.mean(covered[unrel_mask]))
        if ret:
            entry["adm"] = float(np.mean(
                [world["verdict"][j] == y[j] for j in ret]))
            entry["tgt_hard"] = float(np.mean(
                ctgt[covered].argmax(axis=1) == y[covered]))
            entry["tgt_soft"] = float(np.mean(ctgt[covered, y[covered]]))
        pred = _train(ctgt, tot)
        entry["acc_head"] = float(np.mean(pred[rel_mask] == y[rel_mask]))
        entry["acc_tail"] = float(
            np.mean(pred[unrel_mask] == y[unrel_mask]))
        entry["imp_hard"] = float(np.mean(
            pred[unrel_mask] == wrong[unrel_mask]))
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


def _recovery(results, arm):
    """Share of the gated arm's dilution gap (hard -
    soft, the deficit against the non-diluted reference)
    that a correction closes."""
    gap = _mean(results, "gated", "tgt_hard") \
        - _mean(results, "gated", "tgt_soft")
    return (_mean(results, arm, "tgt_soft")
            - _mean(results, "gated", "tgt_soft")) / gap


def test_gated_baseline_replicates_347_367(results):
    # The baseline must land on the anchors' numbers
    # before any correction claim is read: admission
    # 1.000 on every seed, soft ~ 0.722, imported error
    # 0.000, tail utility the no-feedback zero.
    for s in SEEDS:
        assert results[s]["gated"]["adm"] == 1.0
        assert results[s]["gated"]["imp_hard"] < 0.05
        assert abs(results[s]["gated"]["util_tail"]) < 0.01
    assert 0.70 < _mean(results, "gated", "tgt_soft") < 0.74
    assert _mean(results, "gated", "tgt_hard") > 0.98
    assert _mean(results, "ungated", "imp_hard") > 0.90
    assert _mean(results, "ungated", "util_tail") < -0.10


def test_corrections_recover_soft_mass_at_zero_error_cost(results):
    # SOFT LEG, PROVEN for both corrections: each closes
    # >= 50% of the gated dilution gap (demonstrated
    # renorm 0.58, sharp 0.87), on every seed, while
    # imported error stays at the gated baseline's level
    # (0.000, within the claim's +0.01 allowance) and
    # hard target precision is unchanged (pure mass
    # moves -- no argmax flips).
    assert _recovery(results, "renorm") > 0.50
    assert _recovery(results, "sharp") > 0.50
    assert _mean(results, "renorm", "tgt_soft") > 0.85
    assert _mean(results, "sharp", "tgt_soft") > 0.93
    for s in SEEDS:
        for arm in ("renorm", "sharp"):
            assert (results[s][arm]["tgt_soft"]
                    > results[s]["gated"]["tgt_soft"])
            assert results[s][arm]["imp_hard"] < 0.05
    for arm in ("renorm", "sharp"):
        assert (_mean(results, arm, "imp_hard")
                <= _mean(results, "gated", "imp_hard") + 0.01)
        assert abs(_mean(results, arm, "tgt_hard")
                   - _mean(results, "gated", "tgt_hard")) < 0.01


def test_tail_utility_does_not_move_for_any_correction(results):
    # TAIL LEG, NOT REPRODUCED: the claim requires
    # >= +0.03 tail utility over the gated baseline;
    # the demonstrated delta is exactly 0.000 for both
    # corrections, on every seed -- and head utility,
    # already saturated, does not move either. The
    # recovered mass is real (previous test) and
    # utility-inert in this toy: the split IS the
    # finding, so the bound asserted is the failure
    # bound, not a widened pass.
    for arm in ("renorm", "sharp"):
        assert abs(_mean(results, arm, "util_tail")
                   - _mean(results, "gated", "util_tail")) < 0.01
        assert (_mean(results, arm, "util_tail")
                - _mean(results, "gated", "util_tail")) < 0.03
        assert abs(_mean(results, arm, "util_head")
                   - _mean(results, "gated", "util_head")) < 0.02
    assert abs(_mean(results, "gated", "util_tail")) < 0.01


def test_tail_is_coverage_bound_not_mass_bound(results):
    # The mechanism, measured: under the gate, tail
    # coverage is 0.000 on every seed -- the fallback
    # rule routes every planted-unreliable state to no
    # supervision, so a post-densification correction
    # has no tail target to act on. Contrast the
    # ungated control, which covers the tail (0.967)
    # and pays for it in imported error (0.967) and
    # negative tail utility.
    for s in SEEDS:
        assert results[s]["gated"]["cov_tail"] == 0.0
        assert results[s]["renorm"]["cov_tail"] == 0.0
        assert results[s]["sharp"]["cov_tail"] == 0.0
    assert _mean(results, "ungated", "cov_tail") > 0.90


def test_oracle_reference_equals_gated_on_soft(results):
    # Gift (i) made explicit, and the reason the deficit
    # is referenced to hard precision rather than to
    # the oracle: gated == oracle on soft mass, hard
    # precision and both utilities -- there is no
    # oracle soft-mass gap for a correction to close;
    # the gap it closes is dilution (hard - soft).
    for key in ("tgt_soft", "tgt_hard", "util_head", "util_tail"):
        assert abs(_mean(results, "gated", key)
                   - _mean(results, "oracle", key)) < 0.01
    assert (_mean(results, "gated", "tgt_hard")
            - _mean(results, "gated", "tgt_soft")) > 0.20
