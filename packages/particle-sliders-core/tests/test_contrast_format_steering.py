"""CPU gate for the claims of "One Concept, Three Vectors:
How the Contrast Format Shapes Activation Steering" (Wang,
Otmakhova, Lau & Hovy, arXiv:2612.20485).

The paper's claims, in its own measured terms. Three
contrast formats build a steering vector (mean difference)
for the SAME concept, on Llama-3.1-8B and Qwen-2.5-7B,
3 lexical tasks x 15 concept pairs, steering success
S in [0, 2] scored by three LLM judges:

  * MCQ      -- the same prompt with opposite committed
                answer labels, read at the label token;
  * Hangman  -- swap an association word-list evoking the
                target vs the source concept;
  * Winograd -- minimal pairs differing in ONE
                event-structural variable (agent swap,
                argument order, negation pattern).

  (1) Every judge puts MCQ at least 0.30 below the best
      format in every (task, model) cell; Winograd is
      generally best on success and on minimal damage.
      Task-mean S on Llama, negation: MCQ 0.83 / Hangman
      1.19 / Winograd 1.14; best-single per task 1.34
      (causal), 1.29 (comparative), 1.19 (negation).

  (2) SAE decomposition: all three vectors carry the core
      concept, and each adds a format-specific component
      -- MCQ an "option-marker scaffolding" (answer-label
      format) component, Hangman a "semantic-field
      vocabulary" (lexical) component, Winograd an
      "argument-role and scope cues" (relational)
      component. The vector for a concept is
      under-specified without its contrast format.

  (3) Counterfactual completion (log-prob of the target
      word set minus the source word set, on prefixes
      written to expect the SOURCE; Llama): unsteered
      -0.70 / -0.86 / -0.55 (causal / comparative /
      negation); Hangman +0.54 / +0.41 / +0.35 -- it
      promotes the target WORD regardless of context;
      MCQ +0.07 / +0.05 / +0.12; Winograd -0.31 / -0.43 /
      -0.05 -- it follows the RELATION, and does not
      promote the target word when the context's relation
      expects the source.

  (4) Combination: the naive sum of the three vectors is
      worse than the best single; combining SAE-distilled
      vectors helps; dropping MCQ (Hangman + Winograd) is
      best -- MCQ's component is format scaffolding, not
      a facet of the concept.

Toy operationalization, smallest faithful form. A
synthetic activation world in R^64. A concept is a true
core direction c (first column of a seeded random
orthonormal basis). Three planted format directions:
label (MCQ's answer-label axis, orthogonal to c and to
both readouts), lex (Hangman's lexical axis, planted
cos(lex, c) = 0.35 -- the lexical field neighbours the
concept), rel (Winograd's relational axis, orthogonal
to c). A format's contrast pairs are states whose
positive-minus-negative center difference is
AMP_CORE * c + AMP_FMT * (that format's direction),
plus isotropic noise sigma = 0.5; pair counts matched
(100 per format). The harvest is the paper's Eq. 1 mean
difference; a regularized logistic-regression extractor
on the same pairs is the second arm, checking that the
format effect is a property of the DATA (the contrast
format), not of the extractor.

READOUTS. Steering adds a unit vector v to a context
state. The word channel is the projection on lex (the
toy lexical field IS the target-word promotion channel).
The relational channel couples a context's relational
sign s (which pole the context's event structure
selects, +1 = target, -1 = source) to the vector's rel
component: word score on a context =
(v . lex) + (v . rel) * s. Counterfactual contexts are
constructed with s ~ -1 (the relation expects the
source); relation-consistent contexts with s ~ +1. The
relation score of a vector is v . rel. Damage is the
off-target readout movement on unrelated contexts
(weak random relational signs, mean |s| ~ 0.12):
|v . lex| + |v . label| + |v . rel| * mean|s| -- a
lexical component fires the word channel everywhere, a
label component fires the label channel everywhere, a
relational component only acts where a relational state
is actually present.

Toy gifts / re-scopes, stated plainly. (i) The planted
format components are the toy's ASSUMPTION -- the paper
finds them in real activations with SAEs; what the toy
measures is the CONSEQUENCE: given that each format's
pairs differ along a format direction as well as the
concept, the harvested vector decomposes as core +
format residue, and the residues have different
behavioral signatures. (ii) The relation-gated word
channel is planted: it is the toy's model of "a
relational vector acts through the context's relational
state"; the measured content is the sign pattern it
forces (Winograd negative on counterfactual contexts,
strongest on consistent ones), not the gating's
existence in a real model. (iii) Toy scores are
projections, not the paper's judge scores or
log-prob differences; the asserted content is the
ORDERING and the SIGN pattern of Table 5, not its
absolute values -- the toy's MCQ word score (~0.30)
sits higher relative to Hangman's (~0.70) than the
paper's (+0.07 vs +0.54), because the toy's core
direction itself has a planted 0.35 lexical projection
that every format inherits. (iv) One layer, isotropic
noise, no token structure.

What is NOT asserted: the paper's exact percentages or
scores, anything about real models, and any claim that
one format dominates for concepts whose nature is
lexical rather than relational (the paper's own tasks
are lexical; its Winograd advantage is stated as
general, not universal).

Measured in this toy (5 seeds, mean-diff harvest):
cos(v, c) 0.81-0.90 for all three formats; residue
alignment with the vector's OWN format direction
0.82-0.93 against |other| <= 0.13; counterfactual word
score Hangman 0.66-0.72 > MCQ 0.26-0.36 > Winograd
-0.22..-0.15; relation score Winograd 0.48-0.52 vs
|others| <= 0.05; naive-sum residue keeps the label
component at 0.46-0.58 while Hangman+Winograd removes
it (|.| <= 0.13) and scores HIGHER on the relation
readout (0.26-0.28 vs 0.17-0.19); damage Winograd
0.36-0.44 < Hangman 0.69-0.74 and MCQ 0.77-0.84. The
logistic extractor reproduces the decomposition at
looser margins (cos(v, c) 0.79-0.89, own-residue
0.72-0.88).

Pure torch toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not provide
the EMPF recipe (the house guard for this paper-test
family).
"""
import math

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
D = 64
SIG = 0.5                # isotropic state noise
N_PAIRS = 100
AMP_CORE = 2.0           # core-concept amplitude in pair differences
AMP_FMT = 1.2            # format-component amplitude (all formats)
COS_LEX_C = 0.35         # planted cos(lexical axis, core axis)
N_CTX = 32               # contexts per readout condition
SEEDS = (0, 1, 2, 3, 4)
FORMATS = ("mcq", "hang", "wino")


def _unit(v):
    return v / v.norm()


def _logistic(pos, neg, iters=400, lr=0.3, l2=1.0):
    X = torch.cat([pos, neg])
    y = torch.cat([torch.ones(len(pos), dtype=torch.float64),
                   torch.zeros(len(neg), dtype=torch.float64)])
    w = torch.zeros(D, dtype=torch.float64)
    for _ in range(iters):
        p = torch.sigmoid(X @ w)
        grad = X.T @ (p - y) / len(X) + l2 * w
        w = w - lr * grad
    return _unit(w)


def _residue(v, c):
    """The part of v that is not the core concept."""
    r = v - (v @ c) * c
    return _unit(r)


def _run_seed(seed):
    g = torch.Generator().manual_seed(100 * seed + 1)
    Q, _ = torch.linalg.qr(torch.randn(D, D, generator=g,
                                       dtype=torch.float64))
    c, q2, rel, label = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 4]
    lex = COS_LEX_C * c + math.sqrt(1.0 - COS_LEX_C ** 2) * q2
    fmt_dir = {"mcq": label, "hang": lex, "wino": rel}

    vecs, vecs_log, pair_sets = {}, {}, {}
    for i, name in enumerate(FORMATS):
        gp = torch.Generator().manual_seed(100 * seed + 20 + i)
        center = AMP_CORE * c + AMP_FMT * fmt_dir[name]
        pos = center.unsqueeze(0) + SIG * torch.randn(
            N_PAIRS, D, generator=gp, dtype=torch.float64)
        neg = SIG * torch.randn(N_PAIRS, D, generator=gp,
                                dtype=torch.float64)
        pair_sets[name] = (pos, neg)
        vecs[name] = _unit(pos.mean(0) - neg.mean(0))
        vecs_log[name] = _logistic(pos, neg)

    # shuffled-label control on the MCQ pairs
    gs = torch.Generator().manual_seed(100 * seed + 30)
    pos, neg = pair_sets["mcq"]
    allx = torch.cat([pos, neg])
    lab = torch.cat([torch.ones(N_PAIRS, dtype=torch.float64),
                     torch.zeros(N_PAIRS, dtype=torch.float64)])
    lab = lab[torch.randperm(2 * N_PAIRS, generator=gs)]
    v_shuf = _unit(allx[lab == 1].mean(0) - allx[lab == 0].mean(0))

    gr = torch.Generator().manual_seed(100 * seed + 31)
    v_rand = _unit(torch.randn(D, generator=gr, dtype=torch.float64))

    # contexts: counterfactual (relation expects the source)
    # and relation-consistent (relation expects the target)
    gc = torch.Generator().manual_seed(100 * seed + 40)
    s_cf = -1.0 + 0.1 * torch.randn(N_CTX, generator=gc,
                                    dtype=torch.float64)
    s_ok = +1.0 + 0.1 * torch.randn(N_CTX, generator=gc,
                                    dtype=torch.float64)

    def word(v, s):
        return float(v @ lex) + float(v @ rel) * float(s.mean())

    # damage: unrelated contexts carry only weak relational
    # signs, so a purely relational component barely fires
    gu = torch.Generator().manual_seed(100 * seed + 50)
    s_un = 0.15 * torch.randn(64, generator=gu, dtype=torch.float64)

    def damage(v):
        return (abs(float(v @ lex)) + abs(float(v @ label))
                + abs(float(v @ rel)) * float(s_un.abs().mean()))

    def resid_table(vs):
        out = {}
        for name, v in vs.items():
            r = _residue(v, c)
            out[name] = {o: float(r @ fmt_dir[o]) for o in FORMATS}
        return out

    v_all = _unit(vecs["mcq"] + vecs["hang"] + vecs["wino"])
    v_hw = _unit(vecs["hang"] + vecs["wino"])

    return {
        "cos_c": {k: float(v @ c) for k, v in vecs.items()},
        "cos_c_log": {k: float(v @ c) for k, v in vecs_log.items()},
        "resid": resid_table(vecs),
        "resid_log": resid_table(vecs_log),
        "word_cf": {k: word(v, s_cf) for k, v in vecs.items()},
        "word_ok": {k: word(v, s_ok) for k, v in vecs.items()},
        "rel": {k: float(v @ rel) for k, v in vecs.items()},
        "damage": {k: damage(v) for k, v in vecs.items()},
        "shuf_cos": float(v_shuf @ c),
        "rand_word_cf": word(v_rand, s_cf),
        "rand_rel": float(v_rand @ rel),
        "comb": {
            "all_cos_c": float(v_all @ c),
            "hw_cos_c": float(v_hw @ c),
            "all_resid_label": float(_residue(v_all, c) @ label),
            "hw_resid_label": float(_residue(v_hw, c) @ label),
            "all_rel": float(v_all @ rel),
            "hw_rel": float(v_hw @ rel),
        },
    }


def test_contrast_format_shapes_the_vector():
    _empf_recipe()
    results = {seed: _run_seed(seed) for seed in SEEDS}
    for seed, r in results.items():
        # (2a) every format recovers the core concept
        for name in FORMATS:
            assert r["cos_c"][name] > 0.78, (seed, name, r["cos_c"])
        # (2b) and each carries its OWN format component:
        # the residue (vector minus core) aligns with its
        # own format direction far above the other two
        for name in FORMATS:
            own = r["resid"][name][name]
            other = max(r["resid"][name][o] for o in FORMATS
                        if o != name)
            assert own > 0.78, (seed, name, r["resid"])
            assert own > other + 0.55, (seed, name, r["resid"])
        # (2c) the decomposition is a property of the
        # contrast data, not of the extractor: a logistic
        # extractor on the same pairs shows the same split
        for name in FORMATS:
            own = r["resid_log"][name][name]
            other = max(r["resid_log"][name][o] for o in FORMATS
                        if o != name)
            assert r["cos_c_log"][name] > 0.74, (
                seed, name, r["cos_c_log"])
            assert own > 0.65, (seed, name, r["resid_log"])
            assert own > other + 0.45, (seed, name, r["resid_log"])
        # (3) behavioral signature on counterfactual
        # contexts (the relation expects the SOURCE):
        # Hangman promotes the target word regardless,
        # MCQ weakly, Winograd not at all -- it follows
        # the relation instead
        w = r["word_cf"]
        assert w["hang"] > w["mcq"] + 0.25, (seed, w)
        assert w["mcq"] > w["wino"] + 0.30, (seed, w)
        assert w["wino"] < -0.08, (seed, w)
        # on relation-consistent contexts the ordering
        # flips: Winograd is the strongest word mover,
        # because its component acts WITH the relation
        assert r["word_ok"]["wino"] > r["word_ok"]["hang"] + 0.03, (
            seed, r["word_ok"])
        # the relation readout itself: only Winograd
        # carries the relational component
        assert r["rel"]["wino"] > 0.42, (seed, r["rel"])
        assert r["rel"]["wino"] > max(r["rel"]["mcq"],
                                      r["rel"]["hang"]) + 0.35, (
            seed, r["rel"])
        # (4) combination: the naive sum keeps MCQ's label
        # scaffolding at full strength in its residue;
        # dropping MCQ removes it, keeps the core, and
        # scores higher on the relation readout
        comb = r["comb"]
        assert comb["all_resid_label"] > 0.38, (seed, comb)
        assert abs(comb["hw_resid_label"]) < 0.20, (seed, comb)
        assert comb["hw_cos_c"] > 0.88, (seed, comb)
        assert comb["hw_rel"] > comb["all_rel"] + 0.05, (seed, comb)
        # damage on unrelated contexts: the relational
        # vector is the quietest -- its component only
        # acts where a relational state is present
        d = r["damage"]
        assert d["wino"] < min(d["mcq"], d["hang"]) - 0.20, (seed, d)
        # controls: shuffled labels recover no concept;
        # a random direction moves no readout
        assert abs(r["shuf_cos"]) < 0.35, (seed, r["shuf_cos"])
        assert abs(r["rand_word_cf"]) < 0.32, (seed, r["rand_word_cf"])
        assert r["rand_word_cf"] < w["hang"] - 0.30, (seed, r)
        assert abs(r["rand_rel"]) < 0.25, (seed, r["rand_rel"])
    # headline orderings hold in the mean as well
    mean = lambda key, name: sum(r[key][name] for r in results.values()) / len(results)
    assert mean("word_cf", "hang") > mean("word_cf", "mcq") + 0.30
    assert mean("word_cf", "wino") < -0.12
    assert mean("rel", "wino") > 0.45
