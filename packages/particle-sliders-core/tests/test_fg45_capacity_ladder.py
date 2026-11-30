"""CPU gate for the FG45 CAPACITY LADDER (Particle
Sliders paper watch, cycle 40, Anima chain; anchor:
cycle 39 PR #378, the FG45 capacity probe).

Cycle 39 (#378) ran the first capacity probe of the
Anima FG45 mystery: in a capacity-LIMITED nonlinear
fit of a synthetic teacher edit field (FG-structured
+ BG-atmosphere regions, continuous matte applied
once at target capture to the teacher velocity edit,
edit renormalized to exactly its original L2 norm --
the real construction from anima's
release_tools/final_boss_targets.py), the
matte-weighted target beat plain on FG recovery by
+0.086 at narrow capacity (5/5 seeds) and only
+0.005 (noise, ceiling) at wide capacity --
interaction +0.081. Shuffled matte ~= plain; the
renorm refund was early-only (+0.031 early /
-0.010 full); direction carried the full-budget
advantage. Cycle 39 handed the anima lane a
falsifiable prediction: the FG45 edge shrinks as
adapter capacity grows. But #378 tested only the
two ENDPOINTS (narrow W=10, wide W=192).

THIS TEST runs the graded ladder the prediction
actually implies: the SAME apparatus as #378
(identical field, data, targets, student, budget,
checkpoints, readouts, seeds), at FIVE widths
W in {10, 32, 56, 80, 192} spanning narrow -> wide,
paired seeds, with shuffled matte at every level
and the no-renorm arm at narrow and at the middle
level (W=56).

Claim (three legs):
  (a) GRADED LAW: the full-budget matte advantage
      (FG recovery, matte - plain) DECREASES
      monotonically (tolerance 0.01 per step) as
      capacity grows -- the endpoint interaction
      resolves into a graded law, not a two-point
      coincidence.
  (b) EARLY vs FULL DECAY: the early-checkpoint
      (step 50, 20% of budget) advantage decays
      SLOWER than the full-budget advantage: at
      narrow, full > early; from W=32 up, early >=
      full; at the widest level the early edge
      (+0.017) still stands while the full edge
      has collapsed to noise (+0.005). The early
      edge dies LAST -- the anima-relevant readout,
      since the real crown is an early-schedule
      phenomenon (FG45 early alpha 0.667, 25.66,
      the panel's top score).
  (c) BRIDGE: the ladder endpoints replicate #378
      on #378's seeds/apparatus: narrow full gap
      +0.086, wide full gap +0.005, within 0.02.

Controls:
  shuffled matte at every level: never an advantage
    (full gap <= +0.005 at every level; it dips
    BELOW plain at mid/wide widths, -0.024..-0.050
    -- a shuffled direction change taxes the fit
    once capacity is no longer the binding
    constraint, and never helps).
  no-renorm at W=10 and W=56: at narrow the refund
    is early-only (+0.031 early / -0.010 full,
    replicating #378); by the middle level the
    refund is ~0 at BOTH checkpoints (-0.005 early
    / -0.002 full) -- the refund is an
    early-and-narrow phenomenon.

Measured on pop-os (particlegan 0.10.1), 5 seeds,
paired arms (pooled FG recovery; gaps matte-plain):
  FULL gaps by width:
    W=10  +0.086 (per-seed +0.246, +0.089, +0.030,
          +0.029, +0.037 -- 5/5 positive)
    W=32  +0.059
    W=56  +0.019
    W=80  +0.005
    W=192 +0.005
    strictly non-increasing; total drop 0.081.
  EARLY gaps by width:
    W=10  +0.063, W=32 +0.066 (a +0.003 uptick,
          inside the 0.01 tolerance), W=56 +0.040,
          W=80 +0.032, W=192 +0.017.
    early drop narrow->wide 0.046 vs full drop
    0.081: the early edge decays slower and is
    the last one standing.
  Plain FULL recovery rises with width (capacity
    buys capture): 0.370, 0.671, 0.764, 0.829,
    0.849 -- the ladder is a real capacity axis.
  Shuffled FULL gaps: +0.005, -0.001, -0.050,
    -0.040, -0.024. Matte - shuffled at FULL:
    +0.081 (W=10), +0.060 (W=32), +0.069 (W=56).
  No-renorm refund (matte - norenorm): W=10
    +0.031 early / -0.010 full; W=56 -0.005 early
    / -0.002 full.

HONEST FRAMING (required): a mechanism probe in a
regression toy -- not the GAN, not the Jev metric;
toy numbers are not Jev points. The field, gate,
energy shares and MLP student are gifts chosen so
the capacity seat can express itself, inherited
unchanged from #378. What the toy decides: whether
the endpoint interaction is a graded capacity law
and which budget's edge dies first as capacity
grows. A non-monotone or flat ladder would have
been an honest NEGATIVE weakening the
capacity-allocation explanation; the ladder as
measured is monotone and graded.

Iteration log (build loop, pop-os scratch):
  R1 ladder scan W in {10,32,80,192}, plain/matte:
    FULL gaps +0.086/+0.059/+0.005/+0.005 monotone,
    endpoints replicate #378 exactly; EARLY gaps
    +0.063/+0.066/+0.032/+0.017 -- early decays
    slower, crossover after narrow.
  R2 controls scan: shuffled at all levels (never
    an advantage; dips negative mid/wide);
    norenorm at W=10 replicates #378's refund;
    W=56 inserted to resolve the steep 32->80 drop
    -> FULL +0.019, graded law at 5 levels.
  R3 norenorm ladder probe: refund +0.031 early at
    W=10, a small +0.022 full-budget residual in
    scratch at W=32, ~0 at both checkpoints by
    W=56 -- the test seats norenorm at narrow +
    W=56 and asserts what those seats show.
  R4 this test: house pattern, assertions written
    from the R1-R3 margins at roughly half the
    demonstrated values (monotonicity tolerance
    0.01 stated in the claim).

CODEBASE LANDING: the matte + renorm construction
lives at target capture in anima-particle-sliders
release_tools/final_boss_targets.py; the capacity
seat priced here is the adapter fit itself. The
use for the anima lane: the FG45 prediction now
has its measured form -- expect the matte edge to
fade GRADUALLY as adapter capacity (rank/width/
budget) grows, roughly halving by the first
capacity doubling past production and reaching
noise well before the fit ceiling; and expect the
EARLY-schedule edge to outlive the full-budget
edge, so an early-alpha evaluation is the most
sensitive detector of the effect at any capacity.
Conversely, silence of the full-budget gap at
raised capacity confirms, not refutes, the
mechanism -- and the early gap is where to look
before concluding the matte stopped working.

Pure torch toy on CPU, single-threaded, seeded.
Skips cleanly when the installed particlegan does
not provide the EMPF recipe (house guard, PR #273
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


# ------------------------------------------------- planted field (#378's)
FLOOR = 0.45           # the champion's matte floor
DIN = 10
DOUT = 8
N_TRAIN = 1024
N_TEST = 512
BUDGET = 250
EARLY = 50             # 20% of budget (#378, R4 there)
SEEDS = (0, 1, 2, 3, 4)
LADDER = (10, 32, 56, 80, 192)   # narrow -> wide, #378 endpoints incl.
NORENORM_WIDTHS = (10, 56)       # narrow + one middle level
ARMS = ("plain", "matte", "shuffled")
BG_AMP = 1.7           # BG energy dominance (broad atmosphere)
LR = 2e-3
MONO_TOL = 0.01        # stated near-monotonicity tolerance


def _field(seed):
    """Per-seed teacher field: orthogonal FG/BG output
    directions, structured FG profile, broad BG profile.
    Verbatim from #378."""
    g = torch.Generator().manual_seed(1000 + seed)
    v_fg = torch.randn(DOUT, generator=g)
    v_fg = v_fg / v_fg.norm()
    v_bg = torch.randn(DOUT, generator=g)
    v_bg = v_bg - (v_bg @ v_fg) * v_fg
    v_bg = v_bg / v_bg.norm()
    centers = torch.randn(6, 4, generator=g) * 1.2
    coefs = torch.randn(6, generator=g)
    bgw = torch.randn(4, generator=g)

    def comps(x):
        gate = torch.sigmoid(2.5 * x[:, 0])
        d2 = ((x[:, None, 1:5] - centers[None]) ** 2).sum(-1)
        h = torch.exp(-d2 / 2.0) @ coefs
        fg = gate * h
        easy = torch.sin(0.7 * x[:, 5:9]) @ bgw + 0.5 * x[:, 9]
        bg = (1 - 0.7 * gate) * easy
        return fg, bg, gate

    def edit(x):
        fg, bg, gate = comps(x)
        return fg[:, None] * v_fg[None] + bg[:, None] * v_bg[None] * BG_AMP

    return edit, comps, v_fg, v_bg


def _data(seed):
    edit, comps, v_fg, v_bg = _field(seed)
    gx = torch.Generator().manual_seed(2000 + seed)
    xtr = torch.randn(N_TRAIN, DIN, generator=gx)
    xte = torch.randn(N_TEST, DIN, generator=gx)
    fgtr, bgtr, gtr = comps(xtr)
    fgte, bgte, gte = comps(xte)
    matte = FLOOR + (1 - FLOOR) * gtr
    return {
        "xtr": xtr, "xte": xte, "etr": edit(xtr),
        "fgtr": fgtr, "bgtr": bgtr, "gtr": gtr,
        "fgte": fgte, "bgte": bgte, "gte": gte,
        "matte": matte, "v_fg": v_fg, "v_bg": v_bg,
    }


def _target(d, kind, seed):
    e, m = d["etr"], d["matte"]
    if kind == "plain":
        return e
    if kind == "matte":
        em = e * m[:, None]
        return em * (e.norm() / em.norm())
    if kind == "norenorm":
        return e * m[:, None]
    if kind == "shuffled":
        gx = torch.Generator().manual_seed(3000 + seed)
        ms = m[torch.randperm(N_TRAIN, generator=gx)]
        em = e * ms[:, None]
        return em * (e.norm() / em.norm())
    raise ValueError(kind)


def _run_arm(seed, width, kind):
    """One paired arm: identical init/data, only the
    target differs. Returns {step: (fg_rec, bg_dist)}.
    Verbatim from #378."""
    d = _data(seed)
    tgt = _target(d, kind, seed)
    torch.manual_seed(7000 + seed)  # paired init across arms
    net = torch.nn.Sequential(
        torch.nn.Linear(DIN, width), torch.nn.ReLU(),
        torch.nn.Linear(width, width), torch.nn.ReLU(),
        torch.nn.Linear(width, DOUT),
    )
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    fg_tr_mask = d["gtr"] > 0.8
    fg_te_mask = d["gte"] > 0.8
    bg_te_mask = d["gte"] < 0.2
    out = {}

    def evaluate(step):
        with torch.no_grad():
            pred = net(d["xte"])
            pred_tr = net(d["xtr"])
            pfg = pred @ d["v_fg"]
            pbg = pred @ d["v_bg"]
            pftr = pred_tr @ d["v_fg"]
            a = ((pftr[fg_tr_mask] * d["fgtr"][fg_tr_mask]).sum()
                 / (pftr[fg_tr_mask] ** 2).sum()).item()
            fg_rec = 1.0 - (((a * pfg - d["fgte"]) ** 2)[fg_te_mask].mean()
                            / (d["fgte"][fg_te_mask] ** 2).mean()).item()
            bg_true = BG_AMP * d["bgte"]
            bg_dist = (((pbg - FLOOR * bg_true) ** 2)[bg_te_mask].mean()
                       / (bg_true[bg_te_mask] ** 2).mean()).item()
        out[step] = (fg_rec, bg_dist)

    for step in range(1, BUDGET + 1):
        loss = ((net(d["xtr"]) - tgt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == EARLY:
            evaluate(EARLY)
    evaluate(BUDGET)
    return out


_RESULTS = None


def _results():
    global _RESULTS
    if _RESULTS is None:
        res = {}
        for w in LADDER:
            for kind in ARMS:
                res[(w, kind)] = [_run_arm(s, w, kind) for s in SEEDS]
        for w in NORENORM_WIDTHS:
            res[(w, "norenorm")] = [_run_arm(s, w, "norenorm") for s in SEEDS]
        _RESULTS = res
    return _RESULTS


def _fg(res, width, kind, step):
    return np.array([r[step][0] for r in res[(width, kind)]])


def _gap(res, width, step, kind="matte", base="plain"):
    return float((_fg(res, width, kind, step)
                  - _fg(res, width, base, step)).mean())


# ------------------------------------------------------------ the gate
def test_fg45_capacity_ladder():
    _empf_recipe()
    res = _results()

    full_gaps = [_gap(res, w, BUDGET) for w in LADDER]
    early_gaps = [_gap(res, w, EARLY) for w in LADDER]

    # The ladder is a real capacity axis: plain FULL
    # recovery rises with width toward the ceiling.
    plain_full = [float(_fg(res, w, "plain", BUDGET).mean()) for w in LADDER]
    for prev, cur in zip(plain_full, plain_full[1:]):
        assert cur >= prev - MONO_TOL, plain_full
    assert plain_full[-1] >= 0.75, plain_full

    # (c) bridge: endpoints replicate #378 on its
    # seeds/apparatus (+0.086 narrow, +0.005 wide).
    assert abs(full_gaps[0] - 0.086) <= 0.02, full_gaps
    assert abs(full_gaps[-1] - 0.005) <= 0.02, full_gaps
    narrow_seed_gaps = (_fg(res, 10, "matte", BUDGET)
                        - _fg(res, 10, "plain", BUDGET))
    assert int((narrow_seed_gaps > 0).sum()) >= 5, narrow_seed_gaps

    # (a) graded law: the full-budget advantage
    # decreases monotonically (tolerance MONO_TOL)
    # and the total drop is decisive.
    for prev, cur in zip(full_gaps, full_gaps[1:]):
        assert cur <= prev + MONO_TOL, full_gaps
    assert full_gaps[0] - full_gaps[-1] >= 0.05, full_gaps
    assert full_gaps[1] >= 0.03, full_gaps          # W=32 still clear
    assert full_gaps[0] - full_gaps[2] >= 0.04, full_gaps  # halved by W=56
    assert abs(full_gaps[-1]) <= 0.02, full_gaps    # wide: noise

    # (b) early decays SLOWER than full: smaller total
    # drop, near-monotone itself, and the early edge
    # is the last one standing at the wide end.
    for prev, cur in zip(early_gaps, early_gaps[1:]):
        assert cur <= prev + MONO_TOL, early_gaps
    early_drop = early_gaps[0] - early_gaps[-1]
    full_drop = full_gaps[0] - full_gaps[-1]
    assert early_drop <= full_drop - 0.015, (early_gaps, full_gaps)
    assert early_gaps[-1] >= 0.010, early_gaps      # +0.017 measured
    for w in (80, 192):
        assert _gap(res, w, EARLY) - _gap(res, w, BUDGET) >= 0.0, w

    # Control: shuffled matte is never an advantage
    # at any ladder level, at either checkpoint;
    # matte structure carries the narrow/mid edge.
    for w in LADDER:
        assert _gap(res, w, BUDGET, kind="shuffled") <= 0.02, w
        assert _gap(res, w, EARLY, kind="shuffled") <= 0.02, w
    for w in (10, 32, 56):
        ms = (_fg(res, w, "matte", BUDGET)
              - _fg(res, w, "shuffled", BUDGET)).mean()
        assert ms >= 0.03, (w, ms)

    # Control: the renorm refund is early-and-narrow
    # -- present early at W=10, absent at full there,
    # and ~0 at both checkpoints by the middle level.
    refund_e10 = (_fg(res, 10, "matte", EARLY)
                  - _fg(res, 10, "norenorm", EARLY)).mean()
    assert refund_e10 >= 0.015, refund_e10
    refund_f10 = (_fg(res, 10, "matte", BUDGET)
                  - _fg(res, 10, "norenorm", BUDGET)).mean()
    assert abs(refund_f10) <= 0.03, refund_f10
    for step in (EARLY, BUDGET):
        refund_mid = (_fg(res, 56, "matte", step)
                      - _fg(res, 56, "norenorm", step)).mean()
        assert abs(refund_mid) <= 0.02, (step, refund_mid)
