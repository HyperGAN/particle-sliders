"""CPU Toy Benchmark Harness (v7) for the Sliders Merge Leaderboard.

Evaluates routed particle-slider merging at N=2, 3, 4, 6, 8 against the frozen
reference board:
  - Ensemble-sum (upper reference, non-single-adapter)
  - Jointly trained same-size oracle
  - Naive weight averaging (KILLED control)
  - Global-only mirage refit (KILLED control)
  - Plain unconditioned LS refit (KILLED control)
  - Procedure v4.2 candidate (block-union + attention-mass clustering + Taylor
    pruning + per-source Wd SVD + per-branch anchored ridge/TSVD + scalar alpha)

Enforces fresh-seed discipline: tune hyperparameters on DEV_SEEDS only, then
validate on untouched FRESH_SEEDS and 17-seed-set replication (REPLICATION_17_SEEDS).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from particle_slider_merging.fp8 import roundtrip_branch_scaled_fp8
from particle_slider_merging.metrics import (
    ToyMetrics,
    assert_finite_json,
    check_toy_success_bar,
    compute_size_metrics,
    compute_toy_metrics,
    count_parameters,
    evaluate_branch_rescaling,
)
from particle_slider_merging.solver import Budget
from particle_slider_merging.v42 import (
    V42Config,
    fit_branch_v42_from_x,
)

from .candidate import CandidateConfig, V42Candidate

DEV_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105)
FRESH_SEEDS: tuple[int, ...] = (201, 202, 203, 204, 205)
REPLICATION_17_SEEDS: tuple[int, ...] = tuple(1000 + i for i in range(17))
DEFAULT_N_LIST: tuple[int, ...] = (2, 3, 4, 6, 8)


def _mlp(widths: Sequence[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for inp, out in zip(widths[:-1], widths[1:], strict=True):
        layers.append(nn.Linear(inp, out))
        layers.append(nn.LeakyReLU(0.2))
    layers.pop()
    return nn.Sequential(*layers)


class ToyRoutedModule(nn.Module):
    """Routed particle module matching Anima routed-v1 geometry."""

    def __init__(self, rank: int, particle_dim: int, router_width: int, hidden: int) -> None:
        super().__init__()
        self.router = _mlp((rank, router_width, router_width, router_width, particle_dim))
        self.net = _mlp((rank + particle_dim, hidden, hidden, hidden, rank))

    def forward(self, u: torch.Tensor, particles: torch.Tensor) -> torch.Tensor:
        cloud = particles.to(device=u.device, dtype=u.dtype)
        logits = self.router(u) @ cloud.T / math.sqrt(cloud.shape[-1])
        z = logits.softmax(dim=-1) @ cloud
        return self.net(torch.cat((u, z), dim=-1))


class ToyRoutedBranch(nn.Module):
    """Single-slider routed particle branch matching Anima routed-v1."""

    def __init__(
        self,
        d_in: int = 128,
        d_out: int = 128,
        rank: int = 8,
        particle_dim: int = 4,
        router_width: int = 12,
        hidden: int = 32,
        particles: int = 64,
    ) -> None:
        super().__init__()
        self.down = nn.Linear(d_in, rank, bias=False)
        self.routed = ToyRoutedModule(rank, particle_dim, router_width, hidden)
        self.up = nn.Linear(rank, d_out, bias=False)
        self.particles = nn.Parameter(torch.randn(particles, particle_dim) * 0.5)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5.0))
        nn.init.normal_(self.up.weight, std=0.05)

    def forward(self, x: torch.Tensor, particles: torch.Tensor | None = None) -> torch.Tensor:
        cloud = self.particles if particles is None else particles
        return self.up(self.routed(self.down(x.float()), cloud))


@dataclass(frozen=True)
class ToySpec:
    d_in: int = 160
    d_out: int = 160
    rank: int = 8
    particle_dim: int = 4
    router_width: int = 8
    hidden: int = 32
    particles: int = 64
    concept_dim: int = 3
    shared_dim: int = 3
    solo_steps: int = 220
    oracle_steps: int = 360
    solo_lr: float = 1.5e-2
    oracle_lr: float = 1.2e-2
    concept_samples_train: int = 192
    calib_samples_per_concept: int = 160
    calib_mixed_samples: int = 192
    calib_unrelated_samples: int = 96
    eval_samples_per_concept: int = 128
    eval_mixed_samples: int = 160
    eval_unrelated_samples: int = 128


def default_toy_budget(n_sliders: int, spec: ToySpec) -> Budget:
    """Procedure v4.2 budget keeping merged size <= 2.0x single at N=4 and compact at N=6,8."""
    # Single ToyRoutedBranch params (d_in=160, d_out=160, r=8, rw=8, h=32) = 5,604.
    h_base = spec.hidden
    if n_sliders <= 2:
        return Budget(
            particles=min(spec.particles * n_sliders, 32),
            hidden=min(h_base, max(8, int(round(h_base * 0.65)))),
            down=min(spec.rank, 6),
            up=min(spec.d_out, spec.rank * n_sliders),
        )
    if n_sliders == 3:
        return Budget(
            particles=min(spec.particles * n_sliders, 32),
            hidden=min(h_base, max(8, int(round(h_base * 0.55)))),
            down=min(spec.rank, 5),
            up=min(spec.d_out, 18),
        )
    if n_sliders == 4:
        # At default spec: 4*(5*160+40+252+net(16)=880) + 16*32 + 16*160 = 10,960 (~1.96x single <= 2.0x!)
        # For smaller d_in specs (e.g. d_in=64 smoke tests), scale down/hidden/up proportionally.
        h4 = min(h_base, 16 if spec.d_in >= 128 else 10)
        d4 = min(spec.rank, 5 if spec.d_in >= 128 else 4)
        up4 = min(spec.d_out, 16 if spec.d_in >= 128 else 12)
        return Budget(
            particles=min(spec.particles * n_sliders, 40),
            hidden=h4,
            down=d4,
            up=up4,
        )
    if n_sliders <= 6:
        return Budget(
            particles=min(spec.particles * n_sliders, 48),
            hidden=min(h_base, 16 if spec.d_in >= 128 else 10),
            down=min(spec.rank, 5 if spec.d_in >= 128 else 4),
            up=min(spec.d_out, 24),
        )
    return Budget(
        particles=min(spec.particles * n_sliders, 56),
        hidden=min(h_base, 16 if spec.d_in >= 128 else 10),
        down=min(spec.rank, 5 if spec.d_in >= 128 else 4),
        up=min(spec.d_out, 32),
    )


@dataclass
class ConceptWorld:
    n_sliders: int
    spec: ToySpec
    in_bases: list[torch.Tensor]        # [N] each (d_in, concept_dim)
    out_bases: list[torch.Tensor]       # [N] each (d_out, concept_dim)
    shared_in: torch.Tensor             # (d_in, shared_dim)
    shared_out: torch.Tensor            # (d_out, shared_dim)
    amplitudes: list[float]             # heterogeneous amplitudes (index 1 is canary!)
    maps_a: list[torch.Tensor]
    maps_b: list[torch.Tensor]
    biases: list[torch.Tensor]
    maps_c: list[torch.Tensor]
    maps_d: list[torch.Tensor]
    gate_dirs: list[torch.Tensor]
    unrel_basis: torch.Tensor           # (d_in, concept_dim * 2)

    def target_delta(self, j: int, x: torch.Tensor) -> torch.Tensor:
        """Ground-truth nonlinear target delta for slider j on input batch x."""
        z = x @ self.in_bases[j]           # (B, c)
        s = x @ self.shared_in             # (B, s)
        z_norm = z.norm(dim=-1, keepdim=True)
        # Smooth activation gate: active when concept j is present, near zero off-concept.
        gate = torch.sigmoid(2.4 * (z_norm - 1.6))
        feat1 = torch.tanh(z @ self.maps_a[j] + self.biases[j]) @ self.maps_b[j]
        feat2 = F.leaky_relu(torch.cat((z, 0.35 * s), dim=-1) @ self.maps_c[j], 0.2) @ self.maps_d[j]
        out_c = (feat1 + 0.45 * feat2) @ self.out_bases[j].T
        return self.amplitudes[j] * gate * out_c

    def sample_concept(self, j: int, n_rows: int, gen: torch.Generator) -> torch.Tensor:
        """Sample activations where concept j is strongly active + mild background context."""
        c = self.spec.concept_dim
        s = self.spec.shared_dim
        z_main = torch.randn((n_rows, c), generator=gen) * 1.45 + 0.35
        z_shared = torch.randn((n_rows, s), generator=gen) * 0.70
        bg = torch.randn((n_rows, self.spec.d_in), generator=gen) * 0.14
        return z_main @ self.in_bases[j].T + z_shared @ self.shared_in.T + bg

    def sample_mixed(self, n_rows: int, gen: torch.Generator) -> torch.Tensor:
        """Sample multi-concept activations (2-3 concepts simultaneously active)."""
        xs = torch.randn((n_rows, self.spec.d_in), generator=gen) * 0.14
        z_shared = torch.randn((n_rows, self.spec.shared_dim), generator=gen) * 0.70
        xs = xs + z_shared @ self.shared_in.T
        k_active = min(self.n_sliders, 3)
        for row in range(n_rows):
            chosen = torch.randperm(self.n_sliders, generator=gen)[:k_active]
            for j_t in chosen:
                j = int(j_t.item())
                z = torch.randn((self.spec.concept_dim,), generator=gen) * 1.25 + 0.25
                xs[row] = xs[row] + z @ self.in_bases[j].T
        return xs

    def sample_unrelated(self, n_rows: int, gen: torch.Generator) -> torch.Tensor:
        """Sample neutral/unrelated activations orthogonal to all concept subspaces."""
        z_u = torch.randn((n_rows, self.unrel_basis.shape[1]), generator=gen) * 1.4
        z_s = torch.randn((n_rows, self.spec.shared_dim), generator=gen) * 0.35
        return z_u @ self.unrel_basis.T + z_s @ self.shared_in.T


def build_concept_world(n_sliders: int, seed: int, spec: ToySpec) -> ConceptWorld:
    """Deterministically construct N distinct concepts + shared context + orthogonal unrelated space."""
    gen = torch.Generator().manual_seed(seed * 997 + n_sliders * 31 + 17)
    c = spec.concept_dim
    s = spec.shared_dim
    u_dim = min(c * 2, max(4, spec.d_in - n_sliders * c - s))
    total_in = n_sliders * c + s + u_dim
    if total_in > spec.d_in:
        raise ValueError(f"d_in={spec.d_in} too small for N={n_sliders}, concept_dim={c}")

    q_in, _ = torch.linalg.qr(torch.randn((spec.d_in, total_in), generator=gen), mode="reduced")
    total_out = n_sliders * c + s
    q_out, _ = torch.linalg.qr(torch.randn((spec.d_out, total_out), generator=gen), mode="reduced")

    in_bases = [q_in[:, j * c : (j + 1) * c].contiguous() for j in range(n_sliders)]
    shared_in = q_in[:, n_sliders * c : n_sliders * c + s].contiguous()
    unrel_basis = q_in[:, n_sliders * c + s : n_sliders * c + s + u_dim].contiguous()

    out_bases = [q_out[:, j * c : (j + 1) * c].contiguous() for j in range(n_sliders)]
    shared_out = q_out[:, n_sliders * c : n_sliders * c + s].contiguous()
    # Add controlled cross-concept output subspace overlap (~25% shared) mirroring
    # real visual/style sliders so joint oracle capacity scales smoothly at N=2/4.
    mixed_out_bases = []
    for j in range(n_sliders):
        col = 0.88 * out_bases[j] + 0.475 * shared_out
        q_j, _ = torch.linalg.qr(col, mode="reduced")
        mixed_out_bases.append(q_j.contiguous())
    out_bases = mixed_out_bases

    # Heterogeneous slider amplitudes (index 1 is the weaker "canary" slider like Dusk).
    base_amps = [1.20, 0.55, 0.95, 1.05, 0.80, 1.10, 0.70, 0.90]
    amplitudes = [base_amps[j % len(base_amps)] for j in range(n_sliders)]

    maps_a, maps_b, biases, maps_c, maps_d, gate_dirs = [], [], [], [], [], []
    for _ in range(n_sliders):
        maps_a.append(torch.randn((c, 2 * c), generator=gen) / math.sqrt(c))
        maps_b.append(torch.randn((2 * c, c), generator=gen) / math.sqrt(2 * c))
        biases.append(torch.randn((2 * c,), generator=gen) * 0.25)
        maps_c.append(torch.randn((c + s, 2 * c), generator=gen) / math.sqrt(c + s))
        maps_d.append(torch.randn((2 * c, c), generator=gen) / math.sqrt(2 * c))
        g = torch.randn((c,), generator=gen)
        gate_dirs.append(g / g.norm().clamp_min(1e-8))

    return ConceptWorld(
        n_sliders=n_sliders,
        spec=spec,
        in_bases=in_bases,
        out_bases=out_bases,
        shared_in=shared_in,
        shared_out=shared_out,
        amplitudes=amplitudes,
        maps_a=maps_a,
        maps_b=maps_b,
        biases=biases,
        maps_c=maps_c,
        maps_d=maps_d,
        gate_dirs=gate_dirs,
        unrel_basis=unrel_basis,
    )


def _train_model(
    model: ToyRoutedBranch,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    steps: int,
    lr: float,
    seed: int,
    batch_size: int = 128,
) -> ToyRoutedBranch:
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_rows = int(x_train.shape[0])
    bs = min(batch_size, n_rows)
    model.train()
    for step in range(steps):
        # Cosine LR schedule
        frac = step / max(1, steps - 1)
        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        idx = torch.randint(0, n_rows, (bs,), generator=gen)
        xb = x_train[idx]
        yb = y_train[idx]
        pred = model(xb)
        loss = F.mse_loss(pred, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def train_solo_sliders(world: ConceptWorld, seed: int) -> list[ToyRoutedBranch]:
    """Train N independent routed particle sliders (distinct random initializations)."""
    spec = world.spec
    gen = torch.Generator().manual_seed(seed * 131 + world.n_sliders * 7 + 3)
    concept_xs = [world.sample_concept(j, spec.concept_samples_train, gen) for j in range(world.n_sliders)]
    unrel_x = world.sample_unrelated(spec.concept_samples_train // 2, gen)

    sliders: list[ToyRoutedBranch] = []
    for j in range(world.n_sliders):
        # Positive concept-j probes + negative off-concept & unrelated probes (target = 0)
        neg_parts = [unrel_x]
        neg_per_other = max(16, spec.concept_samples_train // max(1, world.n_sliders))
        for k in range(world.n_sliders):
            if k != j:
                neg_parts.append(concept_xs[k][:neg_per_other])
        x_neg = torch.cat(neg_parts, dim=0)
        x_tr = torch.cat((concept_xs[j], x_neg), dim=0)
        y_pos = world.target_delta(j, concept_xs[j])
        y_neg = torch.zeros((x_neg.shape[0], spec.d_out), dtype=torch.float32)
        y_tr = torch.cat((y_pos, y_neg), dim=0)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed * 1009 + j * 97 + 11)
            branch = ToyRoutedBranch(
                d_in=spec.d_in,
                d_out=spec.d_out,
                rank=spec.rank,
                particle_dim=spec.particle_dim,
                router_width=spec.router_width,
                hidden=spec.hidden,
                particles=spec.particles,
            )
        _train_model(
            branch,
            x_tr,
            y_tr,
            steps=spec.solo_steps,
            lr=spec.solo_lr,
            seed=seed * 313 + j * 53,
        )
        sliders.append(branch)
    return sliders


def train_joint_oracle(
    world: ConceptWorld,
    sliders: Sequence[ToyRoutedBranch],
    seed: int,
) -> ToyRoutedBranch:
    """Train one single-adapter-sized routed oracle jointly on all N sliders' outputs."""
    spec = world.spec
    gen = torch.Generator().manual_seed(seed * 521 + world.n_sliders * 19 + 5)
    concept_xs = [world.sample_concept(j, spec.concept_samples_train, gen) for j in range(world.n_sliders)]
    mixed_x = world.sample_mixed(spec.concept_samples_train, gen)
    unrel_x = world.sample_unrelated(spec.concept_samples_train // 2, gen)
    parts_x = [*concept_xs, mixed_x, unrel_x]
    x_tr = torch.cat(parts_x, dim=0)
    with torch.no_grad():
        y_tr = sum(s(x_tr) for s in sliders)
        # Per-sample inverse-energy weights so weaker concepts (canary) are not drowned out.
        sample_weights = []
        for xj in concept_xs:
            yj = sum(s(xj) for s in sliders)
            e = float(yj.square().mean().item()) + 1e-6
            sample_weights.append(torch.full((xj.shape[0],), 1.0 / math.sqrt(e)))
        e_mix = float(sum(s(mixed_x) for s in sliders).square().mean().item()) + 1e-6
        sample_weights.append(torch.full((mixed_x.shape[0],), 1.0 / math.sqrt(e_mix)))
        sample_weights.append(torch.full((unrel_x.shape[0],), 1.0))
        w_tr = torch.cat(sample_weights, dim=0)
        w_tr = w_tr / w_tr.mean().clamp_min(1e-8)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed * 733 + world.n_sliders * 41)
        oracle = ToyRoutedBranch(
            d_in=spec.d_in,
            d_out=spec.d_out,
            rank=spec.rank,
            particle_dim=spec.particle_dim,
            router_width=spec.router_width,
            hidden=spec.hidden,
            particles=spec.particles,
        )

    opt = torch.optim.AdamW(oracle.parameters(), lr=spec.oracle_lr, weight_decay=1e-4)
    n_rows = int(x_tr.shape[0])
    bs = min(192, n_rows)
    o_gen = torch.Generator().manual_seed(seed * 617 + world.n_sliders * 29)
    oracle.train()
    for step in range(spec.oracle_steps):
        frac = step / max(1, spec.oracle_steps - 1)
        cur_lr = spec.oracle_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        idx = torch.randint(0, n_rows, (bs,), generator=o_gen)
        pred = oracle(x_tr[idx])
        per_row = (pred - y_tr[idx]).square().mean(dim=-1)
        loss = (per_row * w_tr[idx]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    oracle.eval()
    for p in oracle.parameters():
        p.requires_grad_(False)
    return oracle


@torch.no_grad()
def naive_weight_average(sliders: Sequence[ToyRoutedBranch]) -> ToyRoutedBranch:
    """KILLED baseline: direct parameter-by-parameter arithmetic mean across N sliders."""
    avg = deepcopy(sliders[0])
    n = float(len(sliders))
    for name, param in avg.named_parameters():
        acc = sum(dict(s.named_parameters())[name].detach().double() for s in sliders) / n
        param.copy_(acc.float())
    avg.eval()
    return avg


@torch.no_grad()
def _evaluate_callable(
    fn,
    *,
    sliders: Sequence[ToyRoutedBranch],
    world: ConceptWorld,
    eval_concept_xs: Sequence[torch.Tensor],
    eval_all_x: torch.Tensor,
    eval_unrel_x: torch.Tensor,
    solo_concept_ys: Sequence[torch.Tensor],
    solo_all_ys: Sequence[torch.Tensor],
    ensemble_all_y: torch.Tensor,
    merged_params: int,
    single_params: int,
    block_outputs_fn=None,
    oracle_mean: float | None = None,
    oracle_worst: float | None = None,
    merged_bytes_fp8: int | None = None,
) -> ToyMetrics:
    merged_concept_ys = [fn(xj) for xj in eval_concept_xs]
    merged_all_y = fn(eval_all_x)
    unrel_y = fn(eval_unrel_x)
    blk_all = None if block_outputs_fn is None else block_outputs_fn(eval_all_x)
    size = compute_size_metrics(
        merged_params,
        single_params,
        len(sliders),
        merged_bytes_fp8=merged_bytes_fp8,
    )
    return compute_toy_metrics(
        merged_concept_outputs=merged_concept_ys,
        solo_concept_outputs=solo_concept_ys,
        ensemble_all_output=ensemble_all_y,
        merged_all_output=merged_all_y,
        unrelated_output=unrel_y,
        size=size,
        block_outputs_all=blk_all,
        solo_outputs_all=solo_all_ys,
        concept_subspaces=world.out_bases,
        oracle_mean=oracle_mean,
        oracle_worst=oracle_worst,
    )


def evaluate_single_seed(
    n_sliders: int,
    seed: int,
    *,
    spec: ToySpec | None = None,
    v42_config: V42Config | None = None,
    budget: Budget | None = None,
    include_oracle: bool = True,
    include_controls: bool = True,
    include_fp8: bool = True,
    include_rescaling: bool = True,
) -> dict[str, Any]:
    """Run all frozen board methods on one (N, seed) instance with disjoint calib & eval splits."""
    sp = ToySpec() if spec is None else spec
    v42_cfg = V42Config() if v42_config is None else v42_config
    bgt = default_toy_budget(n_sliders, sp) if budget is None else budget

    world = build_concept_world(n_sliders, seed, sp)
    sliders = train_solo_sliders(world, seed)
    clouds = [s.particles.detach() for s in sliders]
    weights = [1.0] * n_sliders
    single_params = count_parameters(sliders[0]) - int(sliders[0].particles.numel())

    # Disjoint calibration split (unlabeled activations seen by merge solvers)
    cal_gen = torch.Generator().manual_seed(seed * 1901 + n_sliders * 59 + 1)
    cal_parts = [world.sample_concept(j, sp.calib_samples_per_concept, cal_gen) for j in range(n_sliders)]
    cal_parts.append(world.sample_mixed(sp.calib_mixed_samples, cal_gen))
    cal_parts.append(world.sample_unrelated(sp.calib_unrelated_samples, cal_gen))
    x_calib = torch.cat(cal_parts, dim=0)

    # Disjoint held-out evaluation split (never seen during training OR merge fitting)
    ev_gen = torch.Generator().manual_seed(seed * 2707 + n_sliders * 83 + 2)
    eval_concept_xs = [world.sample_concept(j, sp.eval_samples_per_concept, ev_gen) for j in range(n_sliders)]
    eval_mixed_x = world.sample_mixed(sp.eval_mixed_samples, ev_gen)
    eval_unrel_x = world.sample_unrelated(sp.eval_unrelated_samples, ev_gen)
    eval_all_x = torch.cat([*eval_concept_xs, eval_mixed_x], dim=0)

    with torch.no_grad():
        solo_concept_ys = [sliders[j](eval_concept_xs[j]) for j in range(n_sliders)]
        solo_all_ys = [s(eval_all_x) for s in sliders]
        ensemble_all_y = sum(solo_all_ys)

    common = dict(
        sliders=sliders,
        world=world,
        eval_concept_xs=eval_concept_xs,
        eval_all_x=eval_all_x,
        eval_unrel_x=eval_unrel_x,
        solo_concept_ys=solo_concept_ys,
        solo_all_ys=solo_all_ys,
        ensemble_all_y=ensemble_all_y,
        single_params=single_params,
    )

    # 1. Jointly trained same-size oracle
    oracle_metrics: ToyMetrics | None = None
    if include_oracle:
        oracle = train_joint_oracle(world, sliders, seed)
        oracle_metrics = _evaluate_callable(
            lambda x: oracle(x),
            merged_params=single_params,
            **common,
        )
    o_mean = None if oracle_metrics is None else oracle_metrics.mean_retention
    o_worst = None if oracle_metrics is None else oracle_metrics.worst_retention

    # 2. Ensemble-sum upper reference
    ensemble_metrics = _evaluate_callable(
        lambda x: sum(s(x) for s in sliders),
        merged_params=single_params * n_sliders,
        block_outputs_fn=lambda x: [s(x) for s in sliders],
        oracle_mean=o_mean,
        oracle_worst=o_worst,
        **common,
    )

    # 3. Naive weight averaging (KILLED control)
    naive = naive_weight_average(sliders)
    naive_metrics = _evaluate_callable(
        lambda x: naive(x),
        merged_params=single_params,
        oracle_mean=o_mean,
        oracle_worst=o_worst,
        **common,
    )

    # 4. Procedure v4.2 candidate (canonical)
    cand = V42Candidate(
        CandidateConfig(
            name="v4.2",
            v42=v42_cfg,
            enable_repair=False,
            enable_fp8=False,
        )
    )
    v42_res = cand.merge_branch_from_x(
        sliders,
        clouds,
        weights,
        x_calib,
        x_held=eval_all_x,
        budget=bgt,
    )
    v42_metrics = _evaluate_callable(
        lambda x: v42_res.branch(x, v42_res.codebook),
        merged_params=v42_res.param_count,
        block_outputs_fn=lambda x: v42_res.branch.block_outputs(x, v42_res.codebook),
        oracle_mean=o_mean,
        oracle_worst=o_worst,
        **common,
    )

    methods: dict[str, Any] = {
        "ensemble_sum": ensemble_metrics.to_dict(),
        "naive_avg_killed": naive_metrics.to_dict(),
        "v42": {
            **v42_metrics.to_dict(),
            "alpha": v42_res.alpha,
            "condition_number": v42_res.condition_number,
            "truncated_eigs": v42_res.truncated_eigs,
            "budget": asdict(v42_res.budget),
        },
    }
    if oracle_metrics is not None:
        methods["joint_oracle"] = oracle_metrics.to_dict()

    # Optional scaled FP8 round-trip of v4.2
    if include_fp8:
        fp8_branch, fp8_payload = roundtrip_branch_scaled_fp8(v42_res.branch, mode="per_row")
        fp8_metrics = _evaluate_callable(
            lambda x: fp8_branch(x, v42_res.codebook),
            merged_params=v42_res.param_count,
            block_outputs_fn=lambda x: fp8_branch.block_outputs(x, v42_res.codebook),
            oracle_mean=o_mean,
            oracle_worst=o_worst,
            merged_bytes_fp8=fp8_payload.stats.compressed_bytes,
            **common,
        )
        methods["v42_scaled_fp8"] = {
            **fp8_metrics.to_dict(),
            "fp8_stats": fp8_payload.stats.to_dict(),
        }

    # Optional per-slider strength rescaling verification (x0.5 / x1.5)
    rescaling_summary: dict[str, Any] | None = None
    if include_rescaling:
        vecs = [
            [0.5 if i == 0 else (1.5 if i == 1 else 1.0) for i in range(n_sliders)],
            [1.5 if i == 0 else (0.5 if i == 1 else 1.0) for i in range(n_sliders)],
        ]
        rescaling_summary = evaluate_branch_rescaling(
            v42_res.branch,
            sliders,
            clouds,
            weights,
            eval_all_x,
            vecs,
            codebook=v42_res.codebook,
        )

    # Killed refit negative controls: global-only mirage & plain unconditioned LS
    if include_controls:
        mirage_cfg = V42Config(
            anchor_weight=0.0,
            ridge=v42_cfg.ridge,
            tsvd_rtol=v42_cfg.tsvd_rtol,
            refit_mode="global_only",
            balance_up_svd=False,
            allow_killed_controls=True,
        )
        mirage_res = fit_branch_v42_from_x(
            sliders,
            x_calib,
            eval_all_x,
            clouds=clouds,
            weights=weights,
            codebook=v42_res.codebook,
            budget=bgt,
            config=mirage_cfg,
            rung_name="mirage_control",
        )
        mirage_metrics = _evaluate_callable(
            lambda x: mirage_res.branch(x, mirage_res.codebook),
            merged_params=mirage_res.param_count,
            block_outputs_fn=lambda x: mirage_res.branch.block_outputs(x, mirage_res.codebook),
            oracle_mean=o_mean,
            oracle_worst=o_worst,
            **common,
        )
        methods["mirage_global_only_killed"] = mirage_metrics.to_dict()

        # Plain unconditioned LS on repeated/rank-deficient calibration probes
        noise = torch.randn(x_calib[:96].shape, generator=cal_gen)
        x_collinear = torch.cat((x_calib[:96].repeat(2, 1), x_calib[:96] + 1e-6 * noise), dim=0)
        plain_cfg = V42Config(
            anchor_weight=0.0,
            ridge=0.0,
            tsvd_rtol=0.0,
            refit_mode="plain_ls",
            balance_up_svd=False,
            allow_killed_controls=True,
        )
        plain_res = fit_branch_v42_from_x(
            sliders,
            x_collinear,
            eval_all_x,
            clouds=clouds,
            weights=weights,
            codebook=v42_res.codebook,
            budget=bgt,
            config=plain_cfg,
            rung_name="plain_ls_control",
        )
        plain_metrics = _evaluate_callable(
            lambda x: plain_res.branch(x, plain_res.codebook),
            merged_params=plain_res.param_count,
            block_outputs_fn=lambda x: plain_res.branch.block_outputs(x, plain_res.codebook),
            oracle_mean=o_mean,
            oracle_worst=o_worst,
            **common,
        )
        methods["plain_ls_killed"] = {
            **plain_metrics.to_dict(),
            "condition_number": plain_res.condition_number,
        }

    success_bar = None
    if n_sliders == 4:
        success_bar = check_toy_success_bar(v42_metrics, naive_metrics.mean_retention)

    return {
        "n_sliders": n_sliders,
        "seed": seed,
        "methods": methods,
        "rescaling": rescaling_summary,
        "success_bar": success_bar,
    }


def _aggregate_seed_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    method_names = sorted({m for r in runs for m in r["methods"]})
    summary: dict[str, Any] = {}
    for m in method_names:
        items = [r["methods"][m] for r in runs if m in r["methods"]]
        means = [float(x["mean_retention"]) for x in items]
        worsts = [float(x["worst_retention"]) for x in items]
        ens = [float(x["ensemble_retention"]) for x in items]
        blk_mins = [float(min(x["block_contribution_retention"])) for x in items]
        cross = [float(x["cross_interference"]) for x in items]
        drift = [float(x["unrelated_drift"]) for x in items]
        sz_single = [float(x["size"]["size_vs_single"]) for x in items]
        sz_sum = [float(x["size"]["size_vs_summed"]) for x in items]
        ogaps = [float(x["oracle_gap"]) for x in items if x.get("oracle_gap") is not None]
        summary[m] = {
            "n_seeds": len(items),
            "mean_retention": sum(means) / len(means),
            "mean_retention_min_seed": min(means),
            "worst_retention": sum(worsts) / len(worsts),
            "worst_retention_min_seed": min(worsts),
            "ensemble_retention": sum(ens) / len(ens),
            "min_block_retention": sum(blk_mins) / len(blk_mins),
            "cross_interference": sum(cross) / len(cross),
            "unrelated_drift": sum(drift) / len(drift),
            "size_vs_single": sum(sz_single) / len(sz_single),
            "size_vs_summed": sum(sz_sum) / len(sz_sum),
            "oracle_gap": (sum(ogaps) / len(ogaps)) if ogaps else None,
        }
    return summary


def _compact_seed_run(run: dict[str, Any]) -> dict[str, Any]:
    """Strip bulky raw per-seed arrays/tensors while retaining full per-seed audit metrics."""
    methods_compact: dict[str, Any] = {}
    for m_name, m in run["methods"].items():
        if "block_contribution_retention" in m:
            min_blk = float(min(m["block_contribution_retention"]))
        else:
            min_blk = float(m["min_block_retention"])
        sz_single = float(m["size"]["size_vs_single"]) if isinstance(m.get("size"), dict) else float(m["size_vs_single"])
        methods_compact[m_name] = {
            "mean_retention": round(float(m["mean_retention"]), 6),
            "worst_retention": round(float(m["worst_retention"]), 6),
            "min_block_retention": round(min_blk, 6),
            "size_vs_single": round(sz_single, 6),
        }
    out: dict[str, Any] = {
        "seed": int(run["seed"]),
        "n_sliders": int(run["n_sliders"]),
        "methods": methods_compact,
    }
    if run.get("success_bar") is not None:
        out["success_bar_passed"] = bool(run["success_bar"]["passed"])
    elif "success_bar_passed" in run:
        out["success_bar_passed"] = bool(run["success_bar_passed"])
    return out


def compact_v7_payload(
    payload: dict[str, Any],
    *,
    summary_only: bool = False,
) -> dict[str, Any]:
    """Return a compact (<256 KB) version of a v7 toy benchmark payload."""
    out = dict(payload)
    out["splits"] = {}
    for split_name, split_data in payload["splits"].items():
        s_copy = dict(split_data)
        by_n_copy: dict[str, Any] = {}
        for n_str, block in split_data["by_n"].items():
            b_copy = dict(block)
            raw_runs = block.get("per_seed") or []
            if summary_only:
                b_copy.pop("per_seed", None)
                if raw_runs:
                    b_copy["last_seed"] = _compact_seed_run(raw_runs[-1])
            else:
                b_copy["per_seed"] = [_compact_seed_run(r) for r in raw_runs]
            by_n_copy[n_str] = b_copy
        s_copy["by_n"] = by_n_copy
        out["splits"][split_name] = s_copy
    assert_finite_json(out)
    return out


def run_split(
    split_name: str,
    seeds: Sequence[int],
    n_list: Sequence[int],
    *,
    spec: ToySpec | None = None,
    v42_config: V42Config | None = None,
    include_oracle: bool = True,
    include_controls: bool = True,
    include_fp8: bool = True,
    include_rescaling: bool = True,
    compact_per_seed: bool = True,
    summary_only: bool = False,
) -> dict[str, Any]:
    """Run a full seed split (dev / fresh / 17-seed replication) across all requested N."""
    t0 = time.perf_counter()
    by_n: dict[str, Any] = {}
    for n in n_list:
        runs = [
            evaluate_single_seed(
                int(n),
                int(seed),
                spec=spec,
                v42_config=v42_config,
                include_oracle=include_oracle,
                include_controls=include_controls,
                include_fp8=include_fp8,
                include_rescaling=include_rescaling,
            )
            for seed in seeds
        ]
        agg = _aggregate_seed_runs(runs)
        n4_bar = None
        if int(n) == 4:
            v42_agg = agg["v42"]
            naive_agg = agg["naive_avg_killed"]
            margin = v42_agg["mean_retention"] - naive_agg["mean_retention"]
            per_seed_pass = sum(1 for r in runs if r["success_bar"] and r["success_bar"]["passed"])
            n4_bar = {
                "passed": (
                    v42_agg["mean_retention"] >= 0.90
                    and v42_agg["worst_retention"] >= 0.80
                    and v42_agg["size_vs_single"] <= 2.0
                    and margin >= 0.20
                ),
                "seeds_passed": per_seed_pass,
                "seeds_total": len(runs),
                "mean_retention": v42_agg["mean_retention"],
                "worst_retention": v42_agg["worst_retention"],
                "size_vs_single": v42_agg["size_vs_single"],
                "margin_over_naive": margin,
            }
        entry: dict[str, Any] = {
            "n_sliders": int(n),
            "summary": agg,
            "success_bar": n4_bar,
        }
        if summary_only:
            if runs:
                entry["last_seed"] = _compact_seed_run(runs[-1])
        elif compact_per_seed:
            entry["per_seed"] = [_compact_seed_run(r) for r in runs]
        else:
            entry["per_seed"] = runs
        by_n[str(n)] = entry
    return {
        "split": split_name,
        "seeds": [int(s) for s in seeds],
        "n_list": [int(n) for n in n_list],
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "by_n": by_n,
    }


def run_benchmark(
    *,
    mode: str = "dev_fresh",
    n_list: Sequence[int] = DEFAULT_N_LIST,
    spec: ToySpec | None = None,
    v42_config: V42Config | None = None,
    replication_n_list: Sequence[int] = (2, 4, 6),
    compact_per_seed: bool = True,
    summary_only: bool = False,
) -> dict[str, Any]:
    """Run the v7 toy benchmark in 'dev', 'fresh', 'dev_fresh', 'replicate17', or 'full' mode."""
    sp = ToySpec() if spec is None else spec
    cfg = V42Config() if v42_config is None else v42_config
    cfg.validate()
    t0 = time.perf_counter()
    splits: dict[str, Any] = {}

    if mode in ("dev", "dev_fresh", "full"):
        splits["dev"] = run_split(
            "dev",
            DEV_SEEDS,
            n_list,
            spec=sp,
            v42_config=cfg,
            compact_per_seed=compact_per_seed,
            summary_only=summary_only,
        )
    if mode in ("fresh", "dev_fresh", "full"):
        splits["fresh"] = run_split(
            "fresh",
            FRESH_SEEDS,
            n_list,
            spec=sp,
            v42_config=cfg,
            compact_per_seed=compact_per_seed,
            summary_only=summary_only,
        )
    if mode in ("replicate17", "full"):
        splits["replicate17"] = run_split(
            "replicate17",
            REPLICATION_17_SEEDS,
            replication_n_list,
            spec=sp,
            v42_config=cfg,
            include_oracle=False,
            include_controls=False,
            include_fp8=False,
            include_rescaling=False,
            compact_per_seed=compact_per_seed,
            summary_only=summary_only,
        )
    if not splits:
        raise ValueError(f"Unknown v7 benchmark mode: {mode!r}")

    payload = {
        "schema": "particle-slider-merging-v7-toy-v1",
        "procedure_version": "v4.2",
        "mode": mode,
        "spec": asdict(sp),
        "v42_config": cfg.to_dict(),
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
        "splits": splits,
    }
    assert_finite_json(payload)
    return payload


def _format_summary_table(payload: dict[str, Any]) -> str:
    lines = [f"=== v7 CPU Toy Benchmark ({payload['procedure_version']}, mode={payload['mode']}, {payload['total_wall_seconds']}s) ==="]
    for split_name, split_data in payload["splits"].items():
        lines.append(f"\n[{split_name}] seeds={split_data['seeds']} ({split_data['wall_seconds']}s)")
        for n_str, block in split_data["by_n"].items():
            lines.append(f"  N={n_str}:")
            for m_name, s in block["summary"].items():
                og = "n/a" if s["oracle_gap"] is None else f"{s['oracle_gap']:+.4f}"
                lines.append(
                    f"    {m_name:26s} mean={s['mean_retention']:.4f} worst={s['worst_retention']:.4f} "
                    f"ens={s['ensemble_retention']:.4f} min_blk={s['min_block_retention']:.4f} "
                    f"cross={s['cross_interference']:.4f} drift={s['unrelated_drift']:.4f} "
                    f"sz={s['size_vs_single']:.2f}x ogap={og}"
                )
            if block["success_bar"] is not None:
                sb = block["success_bar"]
                status = "PASS" if sb["passed"] else "FAIL"
                lines.append(
                    f"    --> N=4 SUCCESS BAR: {status} ({sb['seeds_passed']}/{sb['seeds_total']} seeds; "
                    f"mean={sb['mean_retention']:.4f}>=0.90, worst={sb['worst_retention']:.4f}>=0.80, "
                    f"size={sb['size_vs_single']:.2f}x<=2.00x, margin={sb['margin_over_naive']:+.4f}>=+0.20)"
                )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU Toy Benchmark Harness (v7) for Procedure v4.2")
    parser.add_argument(
        "--mode",
        choices=("dev", "fresh", "dev_fresh", "replicate17", "full"),
        default="dev_fresh",
        help="Seed split mode to run",
    )
    parser.add_argument(
        "--n-list",
        type=int,
        nargs="+",
        default=list(DEFAULT_N_LIST),
        help="Slider counts N to evaluate on dev/fresh splits",
    )
    parser.add_argument(
        "--rep17-n-list",
        type=int,
        nargs="+",
        default=[2, 4, 6],
        help="Slider counts N for 17-seed-set replication",
    )
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--ridge", type=float, default=5e-4)
    parser.add_argument("--tsvd-rtol", type=float, default=1e-4)
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Omit per-seed arrays from JSON output (retains summaries + last_seed only)",
    )
    parser.add_argument(
        "--full-per-seed",
        action="store_true",
        help="Include full raw per-seed dicts instead of compact per-seed records",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args(argv)

    import os
    if "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(1)

    cfg = V42Config(
        anchor_weight=args.anchor_weight,
        ridge=args.ridge,
        tsvd_rtol=args.tsvd_rtol,
    )
    payload = run_benchmark(
        mode=args.mode,
        n_list=args.n_list,
        v42_config=cfg,
        replication_n_list=args.rep17_n_list,
        compact_per_seed=not args.full_per_seed,
        summary_only=args.summary_only,
    )
    print(_format_summary_table(payload))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
