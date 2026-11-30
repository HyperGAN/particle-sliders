"""CPU gate for the FG45 FLOOR x CAPACITY probe
(Particle Sliders paper watch, cycle 41, Anima
chain; anchors: cycle 39 PR #378, cycle 40 PR #383).

Cycle 39 (#378) proved the matte advantage in a
capacity-limited nonlinear regression fit of a
synthetic teacher edit field (FG-structured +
BG-atmosphere regions, continuous matte applied
once at target capture to the teacher velocity
edit, edit renormalized to exactly its original
L2 norm -- the real construction from anima's
release_tools/final_boss_targets.py) is
capacity-gated: +0.086 FG recovery at narrow
capacity (W=10), +0.005 (noise) at wide (W=192).
Cycle 40 (#383) resolved the endpoints into a
graded ladder law across W in {10, 32, 56, 80,
192}: the full-budget advantage falls monotone
+0.086 -> +0.005, and the EARLY-checkpoint
advantage decays slower (early dies last).

Both #378 and #383 ran the FG45 matte at its
real floor, the ramp minimum 0.45:
matte(x) = floor + (1 - floor) * gate(x).
The real panel's README phenomenology says floor
preference differs by arm (plain prefers 0.45,
pairing prefers 0.65) -- but the floor's own
contribution has never been swept against
capacity.

THIS TEST runs #383's apparatus verbatim (same
field, data, targets, student, budget,
checkpoints, readouts, paired seeds), sweeping
the matte FLOOR in {0.45, 0.65, 0.80} at the two
capacity endpoints W in {10, 192}, with a
shuffled matte at every (floor, capacity) cell
and the plain arm at each capacity.

Claim (two legs):
  (a) NARROW (W=10): the floor's contribution is
      real and ordered -- at full budget the
      interior floor 0.45 beats the high floor
      0.80 (near-plain) by a clear margin, with
      0.65 between them (monotone ordering in
      the seed means, and paired per-seed).
  (b) WIDE (W=192): the floor sweep is FLAT --
      every floor's full-budget advantage over
      plain is within noise of #383's +0.005;
      the floor stops mattering when capacity
      is abundant.
  Bridge: the floor-0.45 cells replicate #383's
  endpoints (narrow +0.086, wide +0.005).

Controls:
  shuffled matte at every (floor, capacity)
    cell: never an advantage at either
    checkpoint (full gaps +0.005 / -0.000 /
    +0.002 at narrow; -0.024 / -0.009 / -0.005
    at wide).
  plain arm per capacity: the capacity axis is
    real (plain FULL recovery 0.370 narrow ->
    0.849 wide, as in #378/#383).

Measured on pop-os (particlegan 0.10.1), 5
seeds, paired arms (FG recovery gaps,
matte - plain):
  FULL gaps:
    W=10:  floor 0.45 +0.086 (per-seed +0.246,
           +0.089, +0.029, +0.029, +0.037; 5/5
           positive), 0.65 +0.056, 0.80 +0.027.
           Paired floor steps: 0.45-0.65 +0.030
           (5/5 positive), 0.65-0.80 +0.029
           (5/5), 0.45-0.80 +0.059 (5/5).
    W=192: floor 0.45 +0.005, 0.65 +0.001,
           0.80 -0.003 -- a range of 0.008,
           flat within noise.
  EARLY (step 50) gaps:
    W=10:  +0.063, +0.032, +0.015 -- the SAME
           monotone floor ordering as full,
           compressed (0.45-0.80 paired +0.048,
           4/5 positive). The floor ordering
           does NOT differ at early at narrow;
           the early gaps are simply smaller
           than full there.
    W=192: +0.017, +0.009, +0.002 -- the same
           ordering again, and per #383's
           early-dies-last law the early gap
           exceeds the full gap at EVERY floor
           (+0.012 / +0.008 / +0.005): the
           0.45 early edge (+0.017) is the last
           floor signal standing at wide.
  Matte - shuffled at FULL, narrow: +0.081
    (0.45), +0.056 (0.65), +0.025 (0.80) -- the
    floor ordering is carried by matte
    structure, not by any reweighting.

HONEST FRAMING (required): a mechanism probe in
a regression toy -- NOT the GAN, NOT the Anima
metric; toy numbers are not Jev points. The
field, gate, energy shares and MLP student are
gifts chosen so the capacity seat can express
itself, inherited unchanged from #378/#383.
What the toy decides: whether the matte floor's
contribution is itself capacity-gated, and the
ordering/shape of that gating only. It does NOT
decide the real panel's arm-dependent floor
preference (plain 0.45 vs pairing 0.65) -- the
toy has no pairing arm; it predicts only that
whatever floor preference exists will be
visible at narrow/production capacity and
washed out at abundant capacity. A flat narrow
sweep, or a wide sweep with a clear floor
margin, would have been an honest NEGATIVE.

Iteration log (build loop, pop-os scratch):
  R1 floor sweep scan (floors 0.45/0.65/0.80 x
    W 10/192, plain/matte/shuffled, 5 seeds):
    narrow FULL gaps +0.086/+0.056/+0.027
    monotone, wide FULL +0.005/+0.001/-0.003
    flat, shuffled never an advantage, floor-
    0.45 bridges replicate #383 exactly.
  R2 paired per-seed refinement: narrow FULL
    floor steps are 5/5 positive per seed at
    both steps (0.45-0.65 +0.030, 0.65-0.80
    +0.029); early ordering is the same
    direction (4/5 per step); wide paired
    steps shrink to +0.003/+0.004 at full --
    flat, not a hidden ordering.
  R3 this test: house pattern, assertions
    written from the R1-R2 margins at roughly
    half the demonstrated values.

CODEBASE LANDING / USE: the matte weighting +
renorm construction lives at target capture in
anima-particle-sliders
release_tools/final_boss_targets.py (the seat);
the anima lane inherits the prediction. Use:
when sweeping the matte floor on the real
panel, run the sweep at production (narrow)
capacity -- that is where the floor's
contribution lives (+0.059 between floors 0.45
and 0.80 in the toy) -- and do not read a flat
floor sweep at raised capacity as evidence the
floor never mattered: at abundant capacity
every floor collapses to the same noise-level
edge, exactly as the capacity ladder predicts.
The early-schedule readout remains the most
sensitive detector: at wide capacity the floor
signal survives early (+0.017 at floor 0.45)
after the full-budget signal is gone.

Pure torch toy on CPU, single-threaded, seeded.
Skips cleanly when the installed particlegan
does not provide the EMPF recipe (house guard,
PR #273 pattern).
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
DIN = 10
DOUT = 8
N_TRAIN = 1024
N_TEST = 512
BUDGET = 250
EARLY = 50             # 20% of budget (#378/#383)
SEEDS = (0, 1, 2, 3, 4)
WIDTHS = (10, 192)     # #383 ladder endpoints: narrow, wide
FLOORS = (0.45, 0.65, 0.80)  # real floor, panel pairing floor, near-plain
BG_AMP = 1.7           # BG energy dominance (broad atmosphere)
LR = 2e-3


def _field(seed):
    """Per-seed teacher field: orthogonal FG/BG output
    directions, structured FG profile, broad BG profile.
    Verbatim from #378/#383."""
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


def _data(seed, floor):
    """Verbatim from #378/#383 except the matte floor is
    the swept parameter: matte = floor + (1-floor)*gate."""
    edit, comps, v_fg, v_bg = _field(seed)
    gx = torch.Generator().manual_seed(2000 + seed)
    xtr = torch.randn(N_TRAIN, DIN, generator=gx)
    xte = torch.randn(N_TEST, DIN, generator=gx)
    fgtr, bgtr, gtr = comps(xtr)
    fgte, bgte, gte = comps(xte)
    matte = floor + (1 - floor) * gtr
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
    if kind == "shuffled":
        gx = torch.Generator().manual_seed(3000 + seed)
        ms = m[torch.randperm(N_TRAIN, generator=gx)]
        em = e * ms[:, None]
        return em * (e.norm() / em.norm())
    raise ValueError(kind)


def _run_arm(seed, width, kind, floor):
    """One paired arm: identical init/data, only the
    target (and its matte floor) differs. Returns
    {step: (fg_rec, bg_dist)}. Verbatim from
    #378/#383 apart from the floor parameter; the
    BG readout's floor reference follows the arm."""
    d = _data(seed, floor)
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
            bg_dist = (((pbg - floor * bg_true) ** 2)[bg_te_mask].mean()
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
        for w in WIDTHS:
            res[(w, "plain", 0.45)] = [_run_arm(s, w, "plain", 0.45)
                                       for s in SEEDS]
            for fl in FLOORS:
                for kind in ("matte", "shuffled"):
                    res[(w, kind, fl)] = [_run_arm(s, w, kind, fl)
                                          for s in SEEDS]
        _RESULTS = res
    return _RESULTS


def _fg(res, width, kind, floor, step):
    return np.array([r[step][0] for r in res[(width, kind, floor)]])


def _gap(res, width, floor, step, kind="matte"):
    return float((_fg(res, width, kind, floor, step)
                  - _fg(res, width, "plain", 0.45, step)).mean())


# ------------------------------------------------------------ the gate
def test_fg45_floor_capacity():
    _empf_recipe()
    res = _results()

    # The capacity axis is real: plain FULL recovery
    # rises from narrow to wide toward the ceiling.
    plain_n = float(_fg(res, 10, "plain", 0.45, BUDGET).mean())
    plain_w = float(_fg(res, 192, "plain", 0.45, BUDGET).mean())
    assert plain_w >= plain_n + 0.30, (plain_n, plain_w)
    assert plain_w >= 0.75, plain_w

    full_n = {fl: _gap(res, 10, fl, BUDGET) for fl in FLOORS}
    full_w = {fl: _gap(res, 192, fl, BUDGET) for fl in FLOORS}
    early_n = {fl: _gap(res, 10, fl, EARLY) for fl in FLOORS}
    early_w = {fl: _gap(res, 192, fl, EARLY) for fl in FLOORS}

    # Bridge: floor-0.45 cells replicate #383's
    # endpoints (+0.086 narrow, +0.005 wide).
    assert abs(full_n[0.45] - 0.086) <= 0.02, full_n
    assert abs(full_w[0.45] - 0.005) <= 0.02, full_w
    narrow_seed_gaps = (_fg(res, 10, "matte", 0.45, BUDGET)
                        - _fg(res, 10, "plain", 0.45, BUDGET))
    assert int((narrow_seed_gaps > 0).sum()) >= 4, narrow_seed_gaps

    # (a) narrow: the floor's contribution is real
    # and ordered at full budget -- 0.45 clear,
    # 0.65 between, 0.80 near-plain.
    assert full_n[0.45] >= 0.04, full_n
    assert full_n[0.45] - full_n[0.65] >= 0.010, full_n
    assert full_n[0.65] - full_n[0.80] >= 0.010, full_n
    assert full_n[0.45] - full_n[0.80] >= 0.03, full_n
    assert full_n[0.80] <= 0.045, full_n
    paired_45_80 = (_fg(res, 10, "matte", 0.45, BUDGET)
                    - _fg(res, 10, "matte", 0.80, BUDGET))
    assert int((paired_45_80 > 0).sum()) >= 4, paired_45_80

    # (b) wide: the floor sweep is FLAT at full
    # budget -- every floor within noise of
    # #383's +0.005, total range a fraction of
    # the narrow floor margin.
    for fl in FLOORS:
        assert abs(full_w[fl]) <= 0.02, full_w
    assert max(full_w.values()) - min(full_w.values()) <= 0.02, full_w
    assert (full_n[0.45] - full_n[0.80]) >= 3.0 * max(
        max(full_w.values()) - min(full_w.values()), 0.002), (full_n, full_w)

    # Early readouts: at narrow the floor ordering
    # is the SAME as at full (monotone, compressed);
    # at wide the early gap exceeds the full gap at
    # every floor (early dies last, per #383), and
    # the 0.45 early edge is the last signal standing.
    assert early_n[0.45] >= 0.03, early_n
    assert early_n[0.45] - early_n[0.80] >= 0.02, early_n
    assert early_n[0.45] >= early_n[0.65] - 0.005, early_n
    assert early_n[0.65] >= early_n[0.80] - 0.005, early_n
    for fl in FLOORS:
        assert early_w[fl] >= full_w[fl] - 0.005, (fl, early_w, full_w)
        assert abs(early_w[fl]) <= 0.025, early_w
    assert early_w[0.45] >= 0.008, early_w

    # Control: shuffled matte is never an advantage
    # in any (floor, capacity) cell, at either
    # checkpoint; matte structure carries the
    # narrow floor ordering.
    for w in WIDTHS:
        for fl in FLOORS:
            assert _gap(res, w, fl, BUDGET, kind="shuffled") <= 0.02, (w, fl)
            assert _gap(res, w, fl, EARLY, kind="shuffled") <= 0.02, (w, fl)
    for fl, thresh in ((0.45, 0.03), (0.65, 0.02), (0.80, 0.008)):
        ms = (_fg(res, 10, "matte", fl, BUDGET)
              - _fg(res, 10, "shuffled", fl, BUDGET)).mean()
        assert ms >= thresh, (fl, ms)
