"""CPU gate for the answer-gate measurement-decomposition claim
(arXiv:2611.35051): "Measuring Answer-Gate Selection in
Multimodal Self-Training" -- in self-training, a GATE is a
complete admission rule (which candidate answers enter
training, with what targets), and three quantities that are
routinely reported as one number are in fact SEPARATE
measurements: gate quality (how well the gate rejects wrong
answers), selected-target precision (how often the targets
that actually supervise training are correct), and downstream
update utility (how much the student improves from training
on the admitted set). The paper's central finding is a
DECOUPLING: a gate can reject wrong answers well while
changing WHICH examples enter training, so admission
precision does not determine update utility -- and replacing
the admitted examples' targets changes utility at fixed
admission. This toy tests the decoupling directly: an
admission-precision ranking and a utility ranking that
INVERT, a target-replacement arm that moves utility with
admission metrics held identical by construction, and the
coverage difference as the mechanism readout.

Provenance and anchors inside this watch:

  * PR #343 (CARE-OPD, the collection gate): confidence gating
    at collection time filters unreliable teacher labels, and
    the shuffled-confidence control prices the gate's SIGNAL.
    This toy is #343's world turned one quarter: the same
    categorical loop, the same confidence gate and shuffled
    control -- but here the confidence gate WINS the precision
    measurement and LOSES the utility measurement, because
    what it filters out is not only wrong labels but the tail
    region itself. #343 priced the gate's signal; this prices
    the gate's SELECTION.
  * PR #318 (the gate installs what it rewards): a gate's
    admitted set is the curriculum the student actually gets.
    The confidence gate below installs an easy-skewed
    curriculum at the highest precision in the room -- and
    the student, already fitted to the easy region, learns
    almost nothing from it.
  * The cycle-33/34 feedback-gate tests (a gate is priced by
    what passes it, not by what it blocks): the shuffled arm
    here makes the same point from the other side -- destroying
    the confidence signal LOWERS admission precision by 0.15
    while RAISING downstream utility, because the shuffled
    gate admits the tail the true gate was excluding.

Toy operationalization. A categorical world of 120 states in
#343's spirit, known ground truth, no shared structure
between states (the student is a per-state logit table
trained by SGD on the targets an arm admits -- a modeling
simplification, stated below). Every state has a true label
in 6 classes, balanced by construction, in two regions:

  * 60 MAJORITY (easy) states: the teacher labels them
    correctly with probability 0.98 and with HIGH confidence
    (0.80-0.98). The student is PRE-FITTED to this region
    (its logits start at the true labels) -- the majority
    region is what earlier training already bought, so
    admitting more of it has near-zero marginal utility.
  * 60 TAIL states: the teacher labels them correctly with
    probability 0.65 and with LOW confidence (0.30-0.65) --
    confidence is lowest exactly where the remaining
    learnable mass lives. The student starts untrained here
    (default prediction: class 0 by argmax tie-break).

Every candidate also carries a CHECKER score from a
coverage-blind verifier: the score distribution depends on
whether the teacher label is correct (correct: U(0.25, 0.95);
wrong: U(0.15, 0.85)) but NOT on the region -- the checker
cannot see the easy/tail split, so a gate on its score admits
both regions in proportion while still filtering for
correctness within each.

Gates, all at a FIXED admission budget B = 72 enforced
exactly (every gate admits exactly 72 of the 120 candidates;
budget differences are not allowed to explain any gap):

  (a) CONFIDENCE gate: top-B by teacher confidence. Admits
      all 60 easy states plus the 12 highest-confidence tail
      states -- the precision champion, easy-skewed.
  (b) CHECKER gate: top-B by checker score. Region-blind, so
      its admitted set covers the tail in proportion.
  (c) RANDOM gate (control): B candidates uniformly.
  (d) ORACLE gate (ceiling): correct candidates first,
      tail-first -- admission precision 1.0 by construction.
  (e) SHUFFLED-CONFIDENCE gate (signal control): arm (a)'s
      gate applied to a per-seed permutation of the
      confidences -- same budget, same marginal distribution,
      no signal.
  (f) TARGET-REPLACEMENT arm: arm (b)'s admitted set,
      unchanged, with every target replaced by the ground
      truth before training. Admission metrics are arm (b)'s
      BY CONSTRUCTION; only the targets move.

Readouts per gate, measured SEPARATELY (that is the claim):
  * ADMISSION PRECISION: fraction admitted whose PROPOSED
    (teacher) label is correct -- a property of the gate and
    the proposer only; training never enters it.
  * SELECTED-TARGET PRECISION: fraction admitted whose FINAL
    training target is correct. In arms (a)-(e) the final
    target IS the teacher label, so the two precisions
    coincide; arm (f) separates them (admission precision
    unchanged at 0.833, target precision 1.000).
  * TAIL COVERAGE: fraction of the 60 tail states admitted --
    the mechanism readout.
  * DOWNSTREAM UTILITY: the student's held-out fit after
    training on the admitted set (hard accuracy over all 120
    states; held-out examples share state identity in this
    toy, so fit is read at the state level), with TAIL FIT
    (accuracy on the 60 tail states) reported separately.

Modeling gifts, stated plainly: (i) confidence is
region-confounded BY CONSTRUCTION -- the easy and tail
confidence ranges are disjoint, so the confidence gate's
easy skew is exact, not estimated; real teacher confidence
is noisier and the skew would be partial, which is why the
shuffled control (not the skew's size) is the honest price
of the signal. (ii) The teacher's per-region accuracies
(0.98 / 0.65), its systematic shortcut label on errors
(class 1, or class 2 where the truth is 1), and the checker's
region-blind score distributions are all PLANTED with known
ground truth. (iii) The student is pre-fitted to the easy
region by construction (initial logits at the true labels);
that pre-fit is what makes easy admissions redundant, and it
is the toy's stand-in for "the majority region is already
learned" in any real self-training round past the first.
(iv) States share no representation -- training one state
teaches nothing about another, so coverage effects are exact
(an unadmitted state's fit is the default's) and nothing
here speaks to how the decoupling changes once states share
parameters and admitted examples generalize.

Demonstrated shape asserted below (verdict PROVEN, stated
exactly): the admission-precision ranking and the utility
ranking INVERT on the (a)/(b) pair, on every one of 6 seeds.
The confidence gate has the higher admission precision
(0.933 vs the checker gate's 0.833, +0.100 mean, ahead on
every seed) and the LOWER downstream utility (0.631 vs
0.711, -0.080 mean, behind on every seed); the mechanism
readout is tail coverage (0.200 vs 0.569). The shuffled
control prices the confidence signal in the decoupled
direction: shuffling drops admission precision to 0.787
(-0.146 vs the true gate) while RAISING utility to 0.714 --
the signal was buying precision and costing utility. The
replacement arm moves utility at fixed admission: same set,
same admission precision 0.833, target precision 0.833 ->
1.000, utility 0.711 -> 0.811 (+0.100 mean, ahead on every
seed). The oracle gate is the ceiling on both axes (1.000 /
0.835), which is what makes the (a)/(b) inversion a
decoupling rather than a trade-off frontier: a gate exists
that wins both measurements, so neither ranking implies the
other.

Measured locally and on pop-os (particlegan 0.10.1), 6 seeds
(gate: admission precision / target precision / tail
coverage / utility / tail fit):
  confidence:       0.933 / 0.933 / 0.200 / 0.631 / 0.275
  checker:          0.833 / 0.833 / 0.569 / 0.711 / 0.431
  random:           0.785 / 0.785 / 0.608 / 0.694 / 0.394
  shuffled-conf:    0.787 / 0.787 / 0.617 / 0.714 / 0.428
  oracle:           1.000 / 1.000 / 0.594 / 0.835 / 0.669
  checker+replace:  0.833 / 1.000 / 0.569 / 0.811 / 0.622

What is NOT asserted: the paper's exact numbers, anything
about multimodal models or real self-training corpora, and
any claim about noisy real-world confidence -- where a real
confidence gate would land between the shuffled control and
this toy's exact skew is exactly what this toy cannot
measure. Pure torch toy on CPU, single-threaded, seeded.
Skips cleanly when the installed particlegan does not
provide the EMPF recipe (the house guard for this paper-test
family, PR #273's guarded-import pattern).
"""
import random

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
C = 6               # label classes
N_EASY = 60         # majority-region states (student pre-fitted)
N_TAIL = 60         # tail states (student untrained)
BUDGET = 72         # fixed admission budget, every gate, exactly
ACC_EASY = 0.98     # planted teacher accuracy, easy region
ACC_TAIL = 0.65     # planted teacher accuracy, tail region
STEPS = 10          # training steps per admitted state
SEEDS = (0, 1, 2, 3, 4, 5)


def _build_world(seed):
    """Planted world: per-state dicts with keys region
    ('easy' / 'tail'), y (true label), yt (teacher label),
    conf (teacher confidence), chk (coverage-blind checker
    score). Easy states come first, then tail states."""
    rng = random.Random(seed)

    def balanced(n):
        labs = [i % C for i in range(n)]
        rng.shuffle(labs)
        return labs

    def emit(y, acc, conf_lo, conf_hi):
        ok = rng.random() < acc
        # The teacher's planted error is a shortcut label:
        # class 1 wherever that is wrong, class 2 where the
        # truth is 1.
        yt = y if ok else (1 if y != 1 else 2)
        # Checker score: depends on correctness only, never on
        # the region (coverage-blind by construction).
        chk = (rng.uniform(0.25, 0.95) if ok
               else rng.uniform(0.15, 0.85))
        return yt, rng.uniform(conf_lo, conf_hi), chk

    states = []
    for y in balanced(N_EASY):
        yt, conf, chk = emit(y, ACC_EASY, 0.80, 0.98)
        states.append(dict(region="easy", y=y, yt=yt,
                           conf=conf, chk=chk))
    for y in balanced(N_TAIL):
        yt, conf, chk = emit(y, ACC_TAIL, 0.30, 0.65)
        states.append(dict(region="tail", y=y, yt=yt,
                           conf=conf, chk=chk))
    return states


def _train(states, admitted, targets):
    """Per-state logit table, pre-fitted to the easy region
    (initial logits at the true labels there), then trained by
    SGD on the given targets for the admitted states. Returns
    hard predictions for all states."""
    n = len(states)
    logits = torch.zeros(n, C, dtype=torch.float64,
                         requires_grad=True)
    with torch.no_grad():
        for i, s in enumerate(states):
            if s["region"] == "easy":
                logits[i, s["y"]] = 4.0
    opt = torch.optim.SGD([logits], lr=0.8)
    for _ in range(STEPS):
        for i in admitted:
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                logits[i:i + 1], torch.tensor([targets[i]]))
            loss.backward()
            opt.step()
    with torch.no_grad():
        return logits.argmax(dim=1).tolist()


def _run_seed(seed):
    states = _build_world(seed)
    rng = random.Random(5000 + seed)
    idx = list(range(len(states)))
    tail = [i for i in idx if states[i]["region"] == "tail"]

    def top_b(key):
        return sorted(idx, key=key, reverse=True)[:BUDGET]

    confs = [states[i]["conf"] for i in idx]
    shuffled = confs[:]
    rng.shuffle(shuffled)
    sh_conf = {idx[k]: shuffled[k] for k in range(len(idx))}
    correct = [i for i in idx if states[i]["yt"] == states[i]["y"]]
    correct.sort(key=lambda i: 0 if states[i]["region"] == "tail"
                 else 1)

    gates = {
        "conf": top_b(lambda i: states[i]["conf"]),
        "checker": top_b(lambda i: states[i]["chk"]),
        "random": rng.sample(idx, BUDGET),
        "shuffled": top_b(lambda i: sh_conf[i]),
        "oracle": correct[:BUDGET],
    }

    def measure(adm, targets):
        adm_prec = (sum(1 for i in adm
                        if states[i]["yt"] == states[i]["y"])
                    / BUDGET)
        tgt_prec = (sum(1 for i in adm
                        if targets[i] == states[i]["y"]) / BUDGET)
        coverage = (sum(1 for i in adm
                        if states[i]["region"] == "tail") / N_TAIL)
        pred = _train(states, adm, targets)
        utility = (sum(1 for i in idx if pred[i] == states[i]["y"])
                   / len(idx))
        tail_fit = (sum(1 for i in tail
                        if pred[i] == states[i]["y"]) / N_TAIL)
        return adm_prec, tgt_prec, coverage, utility, tail_fit

    out = {}
    for name, adm in gates.items():
        assert len(adm) == BUDGET  # fixed budget, enforced exactly
        out[name] = measure(adm, {i: states[i]["yt"] for i in adm})
    adm = gates["checker"]
    out["replace"] = measure(adm, {i: states[i]["y"] for i in adm})
    return out


def test_answer_gate_decomposition():
    _empf_recipe()
    per_seed = [_run_seed(seed) for seed in SEEDS]

    def mean(gate, idx):
        return sum(r[gate][idx] for r in per_seed) / len(per_seed)

    # ---- The decoupling, decisive form: on the confidence /
    # checker pair the admission-precision ranking and the
    # utility ranking INVERT -- on every seed, not just on
    # mean. Precision does not determine utility.
    for r in per_seed:
        assert r["conf"][0] > r["checker"][0] + 0.04
        assert r["checker"][3] > r["conf"][3] + 0.03
    assert mean("conf", 0) > mean("checker", 0) + 0.07
    assert mean("checker", 3) > mean("conf", 3) + 0.05

    # ---- Mechanism readout: the inversion runs through
    # coverage. The confidence gate's admitted set is
    # easy-skewed (it spends only its overflow slots on the
    # tail); the region-blind checker covers the tail in
    # proportion, and its tail fit follows.
    for r in per_seed:
        assert r["checker"][2] > r["conf"][2] + 0.25
    assert mean("checker", 4) > mean("conf", 4) + 0.08

    # ---- Signal control: shuffling the confidences destroys
    # the gate's precision (the signal was real) while RAISING
    # its utility above the true gate's -- the decoupled
    # direction, priced. The gate was buying precision with
    # coverage.
    assert mean("shuffled", 0) < mean("conf", 0) - 0.08
    assert mean("shuffled", 3) > mean("conf", 3) + 0.04

    # ---- The checker's own signal is worth something on the
    # precision axis (it beats the random control there) --
    # it is a worse precision instrument than confidence and
    # a better utility instrument, not merely a random one.
    assert mean("checker", 0) > mean("random", 0) + 0.02

    # ---- Ceiling: the oracle gate wins BOTH measurements, so
    # the inversion above is a decoupling, not a frontier --
    # no law forces the precision winner to lose utility.
    for r in per_seed:
        assert r["oracle"][0] > 0.99
    assert mean("oracle", 3) > mean("checker", 3) + 0.05
    assert mean("oracle", 3) > mean("conf", 3) + 0.15

    # ---- Target replacement at fixed admission: arm (f) is
    # arm (b) with ground-truth targets. Admission precision
    # is identical BY CONSTRUCTION (same set, same proposed
    # labels), selected-target precision goes to 1.000, and
    # utility moves -- the third measurement, separated.
    for r in per_seed:
        assert r["replace"][0] == r["checker"][0]
        assert r["replace"][2] == r["checker"][2]
        assert r["replace"][1] > 0.99
        assert r["checker"][1] < 0.95
        assert r["replace"][3] > r["checker"][3] + 0.05
    assert mean("replace", 3) > mean("checker", 3) + 0.07
