"""Paper toy test — Tangent Geometry Structures Fine-Tuning Forgetting
(arXiv:2612.28623, Hidekel & Raviv).

Research note (paper's measured results, full text read):
  Before any fine-tuning update, a per-capability UNNORMALISED cross-task
  transport score -- the old capability's gradient transported against the
  new task's gradient, retaining gradient magnitude -- ranks held-out
  per-capability damage from a subsequent LoRA fine-tune: pooled Spearman
  rho = +0.776 across 90 cells (Qwen development grid +0.760, 39/40 cells
  positive; held-out families +0.789, 49/50), precision@5 = 0.711 against a
  0.25 chance level.  Cosine-NORMALISED gradient similarity (sign-aligned)
  ranks worse in 18/18 configurations (precision@5 ~= 0.536 for the
  sign-flipped oracle): the magnitude that normalisation discards carries
  the interference signal.  The predictor ranks relative vulnerability, not
  damage magnitude, and is most reliable over short adaptations.

Toy: a two-pathway linear world.  Each of 40 capabilities is two independent
sub-tasks: an S sub-task read through a shared S pathway (the pathway the
new task B trains) and an O sub-task read through a disjoint O pathway,
weighted by w_c drawn log-uniform(0.05, 8).  B's gradient has exactly zero
O-block, so the transport score <g_c, g_B> sees only the S stream, while
the full gradient norm ||g_c|| carries independent O-stream mass that
scrambles the cosine arm.  Scores are computed ONCE at the base point,
before any update; realised damage is the S-sub-task loss change after
4 gradient steps on B.

Arms: (1) transport (unnormalised), (2) cosine (sign-aligned, full norm),
(3) S-gradient norm only, (4) wrong-subspace transport (capability
O-gradients against a random O-task gradient -- matched null).

Gift / limitation, stated plainly: the pathway split is the toy's planted
structure (the paper measures tangent geometry in real LoRA fine-tunes);
what is measured here is that, given such a split, the unnormalised score
ranks realised damage near-perfectly while normalisation and norm-only
heuristics lose exactly the information the paper says they lose.

How Particle Sliders would use this: a PRE-TRAINING diagnostic at the
adapter-training stage.  Before a ParticleGAN adapter run, rank existing
capabilities / previously trained sliders by predicted collateral movement
from the candidate training gradient using the unnormalised transport
score -- never cosine similarity, whose normalisation discards the
signal -- and spend the paired post-hoc abstention/retention audit budget
on the top-ranked capabilities first.  Codebase seat (verified against
develop at PR time): computed at the base point ahead of the text-slider
training entry points in
packages/particle-sliders-core/src/particle_sliders/textsliders/
(train_lora.py and siblings), with the ranking ordering the post-hoc
acceptance/audit pass whose current seat is scripts/check_slider_gate.py.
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


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    def rank(x: torch.Tensor) -> torch.Tensor:
        return torch.argsort(torch.argsort(x)).to(torch.float64)

    ra, rb = rank(a), rank(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = torch.sqrt((ra**2).sum() * (rb**2).sum())
    return float(ra @ rb / denom) if float(denom) > 0 else 0.0


def _run_seed(seed: int) -> dict:
    C, Ds, Do, H, N, steps, lr = 40, 16, 32, 24, 256, 4, 0.05
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)

    Fs, Fo = rnd(Ds, 16) / 4.0, rnd(Do, 16) / 4.0
    X = rnd(N, 16)
    PS, PO = torch.tanh(X @ Fs.T), torch.tanh(X @ Fo.T)

    def unit_rows(M):
        return M / M.norm(dim=1, keepdim=True)

    AS = unit_rows(rnd(C + 1, H))
    AO = unit_rows(rnd(C, H))
    s_scales = torch.exp(torch.empty(C + 1, dtype=torch.float64).uniform_(float(torch.log(torch.tensor(0.7))), float(torch.log(torch.tensor(1.4))), generator=g))
    o_scales = torch.exp(torch.empty(C, dtype=torch.float64).uniform_(float(torch.log(torch.tensor(0.7))), float(torch.log(torch.tensor(1.4))), generator=g))
    wgt = torch.exp(torch.empty(C, dtype=torch.float64).uniform_(float(torch.log(torch.tensor(0.05))), float(torch.log(torch.tensor(8.0))), generator=g))
    TS = unit_rows(rnd(C + 1, Ds)) * s_scales[:, None]
    TO = unit_rows(rnd(C, Do)) * o_scales[:, None]
    YS = PS @ TS.T + 0.05 * rnd(N, C + 1)
    YO = PO @ TO.T + 0.05 * rnd(N, C)
    WS0 = 0.1 * rnd(H, Ds)
    WO0 = 0.1 * rnd(H, Do)

    def cap_S_loss_grad(WS, c):
        out = AS[c] @ (WS @ PS.T)
        err = out - YS[:, c]
        loss = float((err**2).mean())
        gS = torch.outer(AS[c], (2.0 / N) * (err @ PS))
        return loss, gS

    def cap_O_grad(WO, c):
        out = AO[c] @ (WO @ PO.T)
        err = out - YO[:, c]
        return torch.outer(AO[c], (2.0 / N) * (err @ PO)) * wgt[c]

    base, gS_list, gO_list = [], [], []
    for c in range(C):
        loss, gS = cap_S_loss_grad(WS0, c)
        base.append(loss)
        gS_list.append(gS)
        gO_list.append(cap_O_grad(WO0, c))
    _, gB = cap_S_loss_grad(WS0, C)

    transport = torch.tensor([-float((gS_list[c] * gB).sum()) for c in range(C)], dtype=torch.float64)
    full_norm = torch.tensor(
        [float(torch.sqrt((gS_list[c] ** 2).sum() + (gO_list[c] ** 2).sum())) for c in range(C)],
        dtype=torch.float64,
    )
    cosine = transport / (full_norm * float(gB.norm()))
    s_norm = torch.tensor([float(gS_list[c].norm()) for c in range(C)], dtype=torch.float64)

    tR = rnd(Do)
    tR = tR / tR.norm()
    YR = PO @ tR
    outR = AO[0] @ (WO0 @ PO.T)
    errR = outR - YR
    gR = torch.outer(AO[0], (2.0 / N) * (errR @ PO))
    wrong = torch.tensor([-float((gO_list[c] * gR).sum()) for c in range(C)], dtype=torch.float64)

    WS = WS0.clone()
    for _ in range(steps):
        _, gg = cap_S_loss_grad(WS, C)
        WS = WS - lr * gg
    realised = torch.tensor(
        [cap_S_loss_grad(WS, c)[0] - base[c] for c in range(C)], dtype=torch.float64
    )

    k = 8

    def prec(score):
        top_pred = set(torch.argsort(-score)[:k].tolist())
        top_true = set(torch.argsort(-realised)[:k].tolist())
        return len(top_pred & top_true) / k

    return {
        "sp_transport": _spearman(transport, realised),
        "sp_cosine": _spearman(cosine, realised),
        "sp_snorm": _spearman(s_norm, realised),
        "sp_wrong": _spearman(wrong, realised),
        "prec_transport": prec(transport),
        "prec_cosine": prec(cosine),
    }


def test_tangent_transport_ranks_forgetting_before_training():
    rows = [_run_seed(s) for s in range(5)]
    for r in rows:
        # The paper's headline: the unnormalised score ranks damage, strongly, per seed.
        assert r["sp_transport"] >= 0.95
        # Normalisation loses in every configuration (paper: 18/18).
        assert r["sp_transport"] - r["sp_cosine"] >= 0.02
        # Decision metric: top-8 recovery beats the cosine arm, far above the 0.20 chance level.
        assert r["prec_transport"] >= 0.875
        assert r["prec_transport"] > r["prec_cosine"]
        # Controls: gradient magnitude alone is not the signal; the wrong subspace is a null.
        assert r["sp_snorm"] <= 0.2
        assert abs(r["sp_wrong"]) <= 0.25
