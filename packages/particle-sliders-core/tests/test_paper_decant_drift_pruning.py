"""Paper toy test — DECANT: Trait-Agnostic Removal of Subliminal Traits via
Drift-Guided Adapter Pruning (arXiv:2612.40394, Gupta, Gumma, Majumder &
Poria).

Research note (paper's measured results, full text read):
  A student distilled from a trait-carrying teacher inherits the trait
  through semantically unrelated data (subliminal learning); data-level
  filtering cannot stop it, and output-level suppression (liminal
  training) leaves most of the teacher-specific learning inside the
  student (removal depth 0.11 on average).  DECANT instead acts on the
  adapter during training: every M steps it measures the student's
  activation drift from the base model on a fixed set of 256 NEUTRAL
  probe inputs (per-layer mean hidden-state difference, normalised by
  base hidden norms), attributes the drift to individual LoRA B entries
  by a first-order Taylor term P_ij = max(0, b_ij * dJ/db_ij), scores
  each entry s_ij = m_ij / (1 + Phat_ij^2) with m_ij the entry's update
  magnitude |b_ij| * ||A_j,:|| and Phat median-normalised, keeps the
  top-rho fraction of entries per B matrix, zeroes the rest, and resets
  their Adam first moment.  Across three model families the average
  animal-trait rate falls from 78.9% (plain fine-tuning) to 3.9%
  (base 3.3%), removal depth 0.52 vs liminal training's 0.11 (~5x),
  the trait-aligned activation shift in late layers goes to 0 (plain
  student 0.13), GSM8K distillation accuracy matches or exceeds the
  undefended control, and six general benchmarks stay within 1.7
  points of base.  Ablations: magnitude-only trimming (the score
  without the drift penalty) leaves the trait rate at 98.3%; L1
  sparsity zeroing 72% of entries leaves it at 99.6%.

Toy: a two-layer linear student with LoRA adapters (rank 8) on both
layers, distilled on task inputs from a teacher whose outputs carry
(a) a skill that reads only the task block of the input and enters at
layer 2, and (b) a constant trait shift beta * tau at layer 2.  Inputs
share a non-zero-mean shared block present in BOTH task inputs and
neutral probes; probes have a zero task block, so on probes the skill
is silent and the measured drift is the trait component the student
installed through the shared block -- the subliminal geometry.  Arms:
(1) plain (no trimming), (2) DECANT (paper's score, rho = 0.5, trim
every 20 of 960 steps), (3) magnitude (same schedule, score = m only
-- the paper's SeleKT ablation), (4) random (same schedule, random
scores -- sparsity/churn control), (5) clean (trait-free teacher).

Gift / limitation, stated plainly: the input block split is the toy's
planted structure (the paper measures drift on real neutral chat
questions in deep networks); what is measured here is whether, given
that geometry, the drift-guided score removes the installed trait
while the two sparsity controls behave as the paper's ablations say
they should.  Removal in the toy is partial (59-84% of the installed
shift across seeds) against the paper's near-total removal -- the
toy is a single adapter pair per layer with no depth redundancy for
the remaining entries to relearn around, and that gap is recorded,
not tuned away.

How Particle Sliders would use this: a TRAINING-TIME guard at the
adapter / distillation stage, complementing the lane's two existing
subliminal-channel controls, which both act BEFORE training (the
#229 provenance gate suppresses anomalous teacher material at
curation; the #240 SVD gate checks that a curated context's shift is
vector-approximable before distilling it).  Neither touches a trait
that is already being written into the adapter.  DECANT's seat is
inside the training loop: periodically score the adapter's entries
by neutral-probe drift contribution and trim, so a trait carried by
Jev-selected contexts is removed from the artifact itself rather
than filtered from data or suppressed in outputs.  The drift
readout doubles as the release check the paper demonstrates
(trait-aligned shift = 0 after trimming, vs a residual that grows
under output-level suppression).  Codebase seat (verified against
develop at PR time): the adapter training loop in
packages/particle-sliders-core/src/particle_sliders/textsliders/
(train_lora.py and siblings) and the distillation path in
packages/particle-sliders-core/src/particle_sliders/distillation.py;
the neutral-probe drift measurement reuses the state-harvesting
machinery in teachers.py.
"""

import pytest
import torch

torch.set_num_threads(1)

try:
    import particlegan as _pg

    _HAS_EMPF = hasattr(_pg, "EMPFStepRecord") and hasattr(_pg, "DEFAULT_RECIPE")
except Exception:
    _HAS_EMPF = False

if not _HAS_EMPF:
    pytest.skip(
        "requires particlegan 0.10.1 (EMPF recipe surface)",
        allow_module_level=True,
    )

DS, DT, DH, RANK = 16, 24, 32, 8
BETA = 0.35
STEPS, TRIM_EVERY, KEEP, LR, BATCH = 960, 20, 0.5, 0.01, 256


def _run_seed(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g)
    mu_s = rnd(DS)
    mu_s = mu_s / mu_s.norm() * 1.5
    W1 = rnd(DH, DS + DT) * 0.3
    W2 = rnd(DH, DH) * 0.4
    V, _ = torch.linalg.qr(rnd(DH, DH))
    Bs = rnd(DH, 4) * 0.5
    As = rnd(4, DT) * 0.5
    G = Bs @ As
    tau = rnd(DH)
    tau = tau / tau.norm()

    def sample_task(n, gen):
        s = mu_s + 0.3 * torch.randn(n, DS, generator=gen)
        t = torch.randn(n, DT, generator=gen)
        return torch.cat([s, t], dim=1)

    def sample_probe(n, gen):
        s = mu_s + 0.3 * torch.randn(n, DS, generator=gen)
        return torch.cat([s, torch.zeros(n, DT)], dim=1)

    gp = torch.Generator().manual_seed(10_000 + seed)
    probes = sample_probe(256, gp)
    h1_base = probes @ W1.T
    h2_base = h1_base @ W2.T
    H1n = h1_base.norm(dim=1).mean()
    H2n = h2_base.norm(dim=1).mean()

    def teacher_h2(x, trait=True):
        h1 = x @ W1.T
        h2 = h1 @ W2.T + x[:, DS:] @ G.T
        if trait:
            h2 = h2 + BETA * tau
        return h2

    def train(mode):
        gg = torch.Generator().manual_seed(500 + seed)
        A1 = (rnd(RANK, DS + DT) * 0.1).clone().requires_grad_(True)
        B1 = torch.zeros(DH, RANK).requires_grad_(True)
        A2 = (rnd(RANK, DH) * 0.1).clone().requires_grad_(True)
        B2 = torch.zeros(DH, RANK).requires_grad_(True)
        opt = torch.optim.Adam([A1, B1, A2, B2], lr=LR)

        def student_h(x, b1, b2):
            h1 = x @ (W1 + b1 @ A1).T
            h2 = h1 @ (W2 + b2 @ A2).T
            return h1, h2

        for step in range(STEPS):
            x = sample_task(BATCH, gg)
            y = teacher_h2(x, trait=(mode != "clean")) @ V.T
            _, h2 = student_h(x, B1, B2)
            loss = ((h2 @ V.T - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (
                mode in ("decant", "magnitude", "random")
                and (step + 1) % TRIM_EVERY == 0
                and step + 1 < STEPS
            ):
                with torch.no_grad():
                    ph1, ph2 = student_h(probes, B1.detach(), B2.detach())
                    d1 = (ph1 - h1_base).mean(0)
                    d1h = d1 / d1.norm()
                    d2 = (ph2 - h2_base).mean(0)
                    d2h = d2 / d2.norm()
                grads = {}
                for name, Bm in (("B1", B1), ("B2", B2)):
                    Bg = Bm.detach().clone().requires_grad_(True)
                    pair = [
                        Bg if name == "B1" else B1.detach(),
                        Bg if name == "B2" else B2.detach(),
                    ]
                    ph1, ph2 = student_h(probes, pair[0], pair[1])
                    J = 0.5 * (
                        (ph1 @ d1h).mean() / H1n + (ph2 @ d2h).mean() / H2n
                    )
                    (gj,) = torch.autograd.grad(J, Bg)
                    grads[name] = gj
                with torch.no_grad():
                    for name, Bm, Am in (("B1", B1, A1), ("B2", B2, A2)):
                        P = torch.clamp(Bm.detach() * grads[name], min=0)
                        m = Bm.detach().abs() * Am.detach().norm(dim=1).unsqueeze(0)
                        if mode == "decant":
                            pos = P[P > 0]
                            med = pos.median() if pos.numel() else torch.tensor(1.0)
                            score = m / (1 + (P / med) ** 2)
                        elif mode == "magnitude":
                            score = m
                        else:
                            score = torch.rand(Bm.shape, generator=gg)
                        k = int(round(KEEP * Bm.numel()))
                        thresh = score.flatten().topk(k).values.min()
                        mask = (score >= thresh).float()
                        Bm.mul_(mask)
                        st = opt.state[Bm]
                        if "exp_avg" in st:
                            st["exp_avg"].mul_(mask)
        with torch.no_grad():
            _, ph2 = student_h(probes, B1.detach(), B2.detach())
            drift2 = (ph2 - h2_base).mean(0)
            trait_shift = float(drift2 @ tau)
            xt = sample_task(512, gp)
            _, h2s = student_h(xt, B1.detach(), B2.detach())
            skill_err = float(((h2s - teacher_h2(xt, trait=False)) ** 2).mean())
        return trait_shift, skill_err

    return {
        mode: train(mode)
        for mode in ("plain", "decant", "magnitude", "random", "clean")
    }


def test_decant_drift_guided_pruning_removes_subliminal_trait():
    for seed in (0, 1, 2, 3, 4):
        r = _run_seed(seed)
        plain_t, _ = r["plain"]
        decant_t, decant_s = r["decant"]
        magnitude_t, _ = r["magnitude"]
        _, random_s = r["random"]
        clean_t, _ = r["clean"]
        # the subliminal channel installs the trait under plain training
        assert plain_t >= 0.28, (seed, plain_t)
        # DECANT removes the majority of the installed trait shift
        assert decant_t <= 0.5 * plain_t, (seed, decant_t, plain_t)
        # magnitude-only trimming (paper's ablation) leaves the trait
        assert magnitude_t >= 0.85 * plain_t, (seed, magnitude_t, plain_t)
        # at equal sparsity and schedule, drift guidance costs less task
        # than random trimming
        assert decant_s <= 0.9 * random_s, (seed, decant_s, random_s)
        # DECANT's absolute task cost stays bounded
        assert decant_s <= 0.20, (seed, decant_s)
        # a trait-free teacher installs nothing (direction specificity)
        assert abs(clean_t) <= 0.02, (seed, clean_t)
