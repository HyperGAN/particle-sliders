"""CPU gate for the VV-OPD claim (arXiv:2611.35321,
"Verifying Visual Claims Step by Step for On-Policy
Distillation"): in on-policy distillation a teacher's
erroneous intermediate claims become supervision targets
and propagate to the student; VV-OPD verifies EACH claim
in the teacher's reasoning against evidence and builds
CONTRASTIVE PAIRS from the verification results, training
the student to favor verified steps. Reported: +6.86 /
+4.37 points over OPD with reduced step-level evidence
errors. The paper is vision-language; the transferable
structure tested here is the GRANULARITY claim: verify
and gate at the CLAIM level, not the response level.
Every gate in this stack so far operates at response /
state level -- PR #343's collection gate drops a state's
label wholesale, PR #347's feedback gate likewise -- so
the decidable question for the text pipeline is: does
claim-level gating keep the imported-error protection of
response-level gating while retaining the good claims
that share a response with a bad one, and does the
paper's contrastive-pair construction add anything on
top?

Toy operationalization, in the #343/#347 categorical
family. A world of 120 states, 6 classes, balanced true
labels, known ground truth, no shared structure between
states (each state is a turn; the student is a per-state
logit table trained by SGD on the labels an arm retains
-- a modeling simplification, stated below). Supervision
arrives as TEACHER TRAJECTORIES: 60 trajectories of 8
CLAIMS each (a claim = one state's teacher label), 480
claims in total, every state visited exactly 4 times.

  * 48 CORE states, visited only by 24 CLEAN trajectories
    whose claims are all correct.
  * 72 TAIL states, visited only by 36 NON-CLEAN
    trajectories: 24 MIXED trajectories carry exactly 2
    bad claims of 8, 12 BAD-HEAVY trajectories exactly 6
    of 8. A bad claim's label is the systematic shortcut
    (#343's: class 1, or class 2 where the truth is 1).
    Planted error rate: 120 / 480 claims = 25%; the good
    claims inside non-clean trajectories are 168 / 360 =
    46.7% of all good supervision -- the mass granularity
    can rescue, sized so the effect is measurable.
  * CONTESTED states (58-66 per seed) are tail states
    holding BOTH good and bad claims across their 4
    visits -- the states where a contrastive pair exists.

VERIFIER: a per-claim oracle -- passes every good claim,
rejects every bad one (gift (i), stated plainly, the
sibling of #343's informative-confidence gift). The
SHUFFLED control permutes the verdicts across claims
(same number passed, no signal) and prices the verifier.

Arms (student training identical across arms: SGD,
lr 0.5, 4 epochs over the retained claims):
  (a) UNGATED: all 480 claims supervise.
  (b) RESPONSE-LEVEL GATE (#343-style incumbent): drop
      any trajectory containing >= 1 rejected claim --
      only the 24 clean trajectories survive.
  (c) CLAIM-LEVEL GATE: drop only rejected claims.
  (d) CLAIM-LEVEL + CONTRASTIVE: arm (c)'s claims, plus
      the paper's pair construction -- training on a good
      claim at a contested state adds, in the SAME step,
      a pair term (weight 3.0) pushing down the softmax
      probability of that state's rejected label:
      -log(1 - p_bad). Same steps, same claims; the pair
      term is the only difference.
  (e) SHUFFLED-VERIFICATION claim-level control.

Readouts per seed (5 seeds):
  * IMPORTED-ERROR SHARE: bad claims among retained
    claims (supervision contamination).
  * IMPORTED-ERROR MASS (#343's readout): fraction of
    error-exposed states (states holding >= 1 bad claim)
    whose final prediction IS the shortcut label -- fit
    to the wrong label, not merely inaccuracy.
  * RETAINED GOOD MASS: retained good claims / 360.
  * FIT ON RELIABLE STATES: accuracy on states holding
    no bad claim. FIT ON TAIL: accuracy on the 72 tail
    states only mixed/bad trajectories cover.
  * CONTESTED SOFT FIT / WRONG-LABEL PROBABILITY: mean
    softmax probability of the true label, and of the
    rejected shortcut label, over contested states (hard
    argmax saturates between arms (c) and (d); the soft
    readout is where a pair term can show, as in #343's
    claim (b)).

MEASURED ANSWER (per-seed ranges over 5 seeds):
  ungated:   imported share 0.250; imported mass
    0.369-0.525; tail fit 0.556-0.667 -- planted errors
    import and are fitted.
  response:  imported share 0.000; imported mass 0.000;
    retained good 0.533; tail fit 0.167-0.208 (the
    untrained default); reliable fit 0.847-0.962.
  claim:     imported share 0.000; imported mass 0.000;
    retained good 1.000; tail fit 0.944-1.000; reliable
    fit 1.000; contested soft fit 0.698-0.742; contested
    wrong-label prob 0.052-0.060.
  contrast:  hard fits identical to claim on every seed;
    contested soft fit 0.736-0.779 (paired gain
    +0.037-+0.038 per seed); contested wrong-label prob
    0.022-0.027 (paired reduction 0.029-0.033 per seed).
  shuffled:  imported share 0.250-0.272; imported mass
    0.385-0.508; retained good 0.728-0.750 -- gating on
    meaningless verdicts protects nothing.

Claims asserted, exactly as demonstrated (5 seeds):
(a) EQUAL PROTECTION: per seed, claim-level and
    response-level imported share both <= 0.02 and
    within 0.02 of each other, imported mass both
    <= 0.02 -- while the ungated arm's imported mass
    >= 0.30 (the errors are really there to import).
(b) RETAINED GOOD MASS: per seed, claim-level retains
    >= 0.99 of good supervision and exceeds the
    response-level arm by >= 0.40 (demonstrated 0.467,
    exactly the planted good mass inside non-clean
    trajectories).
(c) TAIL FIT: per seed, claim-level tail fit >= 0.90
    and exceeds response-level by >= 0.60; claim-level
    reliable-state fit >= 0.99.
(d) CONTRASTIVE PAIRS ADD SOFT FIT: per seed, the pair
    arm's contested soft fit exceeds plain claim-level
    by >= 0.02 and its contested wrong-label probability
    is >= 0.02 lower, at no hard-fit cost (tail fit
    within 0.02 of plain claim-level). Scoped honestly:
    the gain is SOFT only -- hard accuracy is identical,
    so pairs buy margin against the rejected label, not
    additional correct states, in this toy.
(e) SHUFFLED CONTROL PRICES THE VERIFIER: per seed,
    shuffled imported share exceeds claim-level by
    >= 0.20, shuffled imported mass >= 0.30, and
    shuffled retained good trails claim-level by
    >= 0.20.

Modeling gifts, stated plainly: (i) The verifier is an
ORACLE -- it never misses a bad claim and never rejects
a good one, so arms (b) and (c) coincide with their
oracle ceilings and imported error is exactly zero for
both; a noisy verifier would leak into both arms, and
whether claim-level leaks MORE per retained claim than
response-level under noise is NOT tested here (the
shuffled control prices the signal's presence, not its
noise curve). (ii) Vision -> text structure transfer:
the paper verifies claims about image evidence; here a
"claim" is one state's teacher label and "evidence" is
the ground-truth label -- only the granularity structure
transfers, nothing about evidence grounding. (iii) Bad
claims are systematic (one shortcut label per state) and
clustered by trajectory by construction; i.i.d. claim
noise would shrink the response gate's collateral loss.
(iv) The student is a per-state logit table with no
generalization between states, so dropped supervision
is unrecoverable by construction (the #343 gift): a
generalizing student would soften every gap. (v) The
contrastive pair term's weight (3.0) and the 4-epoch
budget are fixed; the pair gain is demonstrated at that
one operating point, on contested states only.

Iteration log (one refinement per round):
  1. Prototype at pair weight 1.0: full granularity
     structure reproduced (claim = response on imported
     error, retained-good gap 0.467, tail-fit gap
     0.75-0.81, shuffled at ungated levels), but the
     contrastive edge was thin (+0.019 soft fit).
  2. Pair weight 1.0 -> 3.0 (one change): contested soft
     gain +0.037-+0.038 and wrong-label reduction
     0.029-0.033 on every seed, hard fits unchanged.
  3. Paired per-seed diff audit at the frozen config:
     every asserted margin holds per seed, not just in
     the mean (retention gap exactly 0.467 by
     construction; tail gap >= 0.750).
  4. Robustness re-run on shifted master seeds
     (99000+seed): all margins hold (claim tail fit
     0.958-0.986, contrastive soft 0.749-0.787 vs claim
     0.712-0.751, shuffled imported share 0.236-0.267)
     -- assertions frozen at the shipped seeds'
     demonstrated extrema plus slack.
  5. Final assembly: claims (a)-(e) asserted at exactly
     the demonstrated margins; skip-gate verified
     against the broken particlegan stub.

What is NOT asserted: anything about VV-OPD's benchmark
gains or vision-language evidence verification; noisy
(non-oracle) verifiers; i.i.d. (unclustered) claim
errors; generalizing students; contrastive gains in
hard accuracy, at other pair weights, or on
non-contested states. Pure torch toy on CPU,
single-threaded, seeded. Skips cleanly when the
installed particlegan does not provide the EMPF recipe
(house guard, PR #273).
"""
import functools

import pytest
import torch

try:
    import particlegan  # noqa: F401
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


SEEDS = (0, 1, 2, 3, 4)
C = 6
S_CORE, S_TAIL = 48, 72
S = S_CORE + S_TAIL
TRAJ_LEN = 8
N_CLEAN, N_MIXED, N_BAD = 24, 24, 12
BAD_MIXED, BAD_HEAVY = 2, 6
EPOCHS = 4
LR = 0.5
PAIR_W = 3.0


def _shortcut(true_label):
    return 1 if true_label != 1 else 2


def _build(seed):
    """One seed's world: truth, trajectories, flat claim list.

    Claims are (traj_idx, state, label, is_bad). Every state
    is visited exactly 4 times; core states only by clean
    trajectories, tail states only by mixed/bad-heavy ones.
    """
    g = torch.Generator().manual_seed(47000 + seed)
    rp = lambda n: torch.randperm(n, generator=g)  # noqa: E731
    truth = (torch.arange(S) % C)[rp(S)]
    core_slots = torch.arange(S_CORE).repeat(4)[rp(S_CORE * 4)]
    tail_slots = (torch.arange(S_TAIL) + S_CORE).repeat(4)[rp(S_TAIL * 4)]
    trajs = []
    for i in range(N_CLEAN):
        st = core_slots[i * TRAJ_LEN:(i + 1) * TRAJ_LEN].tolist()
        trajs.append((st, [False] * TRAJ_LEN))
    for i in range(N_MIXED + N_BAD):
        st = tail_slots[i * TRAJ_LEN:(i + 1) * TRAJ_LEN].tolist()
        nbad = BAD_MIXED if i < N_MIXED else BAD_HEAVY
        pos = rp(TRAJ_LEN)[:nbad].tolist()
        trajs.append((st, [j in pos for j in range(TRAJ_LEN)]))
    claims = []
    for ti, (sts, bads) in enumerate(trajs):
        for s, b in zip(sts, bads):
            t = int(truth[s])
            claims.append((ti, s, _shortcut(t) if b else t, b))
    return g, truth, trajs, claims


def _train(kept, g, pairs=None):
    logits = torch.zeros(S, C, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([logits], lr=LR)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(kept), generator=g).tolist()
        for idx in perm:
            _, s, lab, _ = kept[idx]
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                logits[s:s + 1], torch.tensor([lab]))
            if pairs and s in pairs:
                p = torch.softmax(logits[s], dim=0)
                loss = loss + PAIR_W * (
                    -torch.log(1.0 - p[pairs[s]] + 1e-12))
            loss.backward()
            opt.step()
    return logits.detach()


def _readouts(logits, kept, truth, claims, total_good, contested):
    pred = logits.argmax(dim=1)
    probs = torch.softmax(logits, dim=1)
    bad_states = sorted({s for _, s, _, b in claims if b})
    good_states = [s for s in range(S) if s not in set(bad_states)]
    tail = list(range(S_CORE, S))
    return {
        "imp_share": sum(1 for c in kept if c[3]) / max(len(kept), 1),
        "ret_good": sum(1 for c in kept if not c[3]) / total_good,
        "imp_mass": sum(
            1 for s in bad_states
            if int(pred[s]) == _shortcut(int(truth[s]))) / len(bad_states),
        "acc_rel": float((pred[good_states] == truth[good_states])
                         .double().mean()),
        "acc_tail": float((pred[tail] == truth[tail]).double().mean()),
        "cont_soft": float(torch.stack(
            [probs[s, int(truth[s])] for s in contested]).mean()),
        "cont_wrong": float(torch.stack(
            [probs[s, contested[s]] for s in contested]).mean()),
    }


def _run(seed):
    _empf_recipe()
    g, truth, trajs, claims = _build(seed)
    total_good = sum(1 for c in claims if not c[3])
    verdict = [not c[3] for c in claims]  # oracle: pass == good
    perm = torch.randperm(len(claims), generator=g).tolist()
    verdict_shuf = [verdict[i] for i in perm]
    bad_traj = {ti for ti, (_, bads) in enumerate(trajs) if any(bads)}
    contested = {}
    for _, s, lab, b in claims:
        if b:
            contested.setdefault(s, lab)
    contested = {s: lab for s, lab in contested.items()
                 if any(not b and ss == s for _, ss, _, b in claims)}
    arms = {
        "ungated": claims,
        "response": [c for c in claims if c[0] not in bad_traj],
        "claim": [c for c, v in zip(claims, verdict) if v],
        "shuffled": [c for c, v in zip(claims, verdict_shuf) if v],
    }
    out = {name: _readouts(_train(kept, g), kept, truth, claims,
                            total_good, contested)
           for name, kept in arms.items()}
    out["contrast"] = _readouts(
        _train(arms["claim"], g, pairs=contested), arms["claim"],
        truth, claims, total_good, contested)
    return out


@functools.lru_cache(maxsize=None)
def _cell(seed):
    return _run(seed)


def test_claim_gate_matches_response_gate_on_imported_error():
    for seed in SEEDS:
        c = _cell(seed)
        assert c["claim"]["imp_share"] <= 0.02, (seed, c)
        assert c["response"]["imp_share"] <= 0.02, (seed, c)
        assert abs(c["claim"]["imp_share"]
                   - c["response"]["imp_share"]) <= 0.02, (seed, c)
        assert c["claim"]["imp_mass"] <= 0.02, (seed, c)
        assert c["response"]["imp_mass"] <= 0.02, (seed, c)
        assert c["ungated"]["imp_mass"] >= 0.30, (seed, c)


def test_claim_gate_retains_good_mass_response_gate_drops():
    for seed in SEEDS:
        c = _cell(seed)
        assert c["claim"]["ret_good"] >= 0.99, (seed, c)
        assert (c["claim"]["ret_good"]
                - c["response"]["ret_good"]) >= 0.40, (seed, c)


def test_claim_gate_fits_tail_states_response_gate_cannot():
    for seed in SEEDS:
        c = _cell(seed)
        assert c["claim"]["acc_tail"] >= 0.90, (seed, c)
        assert (c["claim"]["acc_tail"]
                - c["response"]["acc_tail"]) >= 0.60, (seed, c)
        assert c["claim"]["acc_rel"] >= 0.99, (seed, c)


def test_contrastive_pairs_add_contested_soft_fit():
    for seed in SEEDS:
        c = _cell(seed)
        assert (c["contrast"]["cont_soft"]
                - c["claim"]["cont_soft"]) >= 0.02, (seed, c)
        assert (c["claim"]["cont_wrong"]
                - c["contrast"]["cont_wrong"]) >= 0.02, (seed, c)
        assert (c["contrast"]["acc_tail"]
                >= c["claim"]["acc_tail"] - 0.02), (seed, c)


def test_shuffled_verification_prices_the_signal():
    for seed in SEEDS:
        c = _cell(seed)
        assert (c["shuffled"]["imp_share"]
                - c["claim"]["imp_share"]) >= 0.20, (seed, c)
        assert c["shuffled"]["imp_mass"] >= 0.30, (seed, c)
        assert (c["claim"]["ret_good"]
                - c["shuffled"]["ret_good"]) >= 0.20, (seed, c)
