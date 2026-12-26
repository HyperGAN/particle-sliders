"""SYNTHETIC CPU probe validating sampling-invariant slider isolation primitives on Joint2Game.

Clearly labeled synthetic benchmark (NO pretrained model or media quality claim).
Runs real ``Joint2Game`` + ``ConditionalParticleGAN`` (``particlegan==0.20.0``,
``boundary_mode="strict"``, ``ema_decay=None``, ``PRESET="unified_v22"``) with
``SharedNetAttentionAdapter`` on a deterministic 4-compartment + context-washout
synthetic problem comparing six arms under matched seeds, budget, and constant
scalar-dial inference:

  1. ``ordinary``        — unmodified observed teacher targets, raw export.
  2. ``anchor_only``     — ``anchor_target_residuals`` target cleanup, raw export.
  3. ``cross_K1_local1`` — single-partner ``cross_context_correction`` (``K=1, local=1.0``).
  4. ``cross_K3``        — multi-partner ``multi_context_adjust`` (``K=3, local=0.25``).
  5. ``paired_export_v2``— post-training ``PairedUpCalibrator`` on trained ``ordinary`` weights.
  6. ``composed``        — ``multi_context_adjust(K=3)`` + ``anchor_target_residuals`` +
                           post-training ``PairedUpCalibrator`` export.

Zero oracle clean targets are ever exposed to training or export calibration;
all metrics are evaluated blindly on a held-out split against clean ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import pytest
import torch
from torch import nn

from particle_sliders.anima_v2_attachment import ProjectionSlice
from particle_sliders.isolation import (
    CalibrationConfig,
    CalibrationExample,
    CrossContextRule,
    anchor_target_residuals,
    apply_calibration,
    cross_context_correction,
    multi_context_adjust,
)
from particle_sliders.joint2 import (
    JointComparatorCritic,
    PRESET,
    initialize_fresh,
    pair_condition,
)
from particle_sliders.joint2_attachment import SharedNetAttentionAdapter


# ---------------------------------------------------------------------------
# Synthetic 4-compartment + context-washout problem
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SyntheticCompartments:
    concept: int = 4
    identity: int = 4
    sign: int = 2
    background: int = 6

    @property
    def total(self) -> int:
        return self.concept + self.identity + self.sign + self.background

    @property
    def concept_slice(self) -> slice:
        return slice(0, self.concept)

    @property
    def identity_slice(self) -> slice:
        a = self.concept
        return slice(a, a + self.identity)

    @property
    def sign_slice(self) -> slice:
        a = self.concept + self.identity
        return slice(a, a + self.sign)

    @property
    def background_slice(self) -> slice:
        a = self.concept + self.identity + self.sign
        return slice(a, self.total)


@dataclass(frozen=True)
class SyntheticRow:
    row: dict[str, torch.Tensor]
    target: torch.Tensor
    neutral: torch.Tensor


class FrozenSyntheticBackbone(nn.Module):
    """Frozen 2-projection residual host for SharedNetAttentionAdapter."""

    def __init__(self, channels: int = 16, seed: int = 2026):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        scale = 1.0 / math.sqrt(channels)
        self.proj_in = nn.Linear(channels, channels, bias=False)
        self.proj_out = nn.Linear(channels, channels, bias=False)
        with torch.no_grad():
            self.proj_in.weight.copy_(torch.randn(channels, channels, generator=gen) * scale)
            self.proj_out.weight.copy_(torch.randn(channels, channels, generator=gen) * scale)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x_pc: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(self.proj_in(x_pc))
        return x_pc + 0.5 * self.proj_out(h)


class SyntheticJoint2Backend:
    """Host backend attaching stock ``SharedNetAttentionAdapter`` to the frozen backbone."""

    def __init__(self, backbone: FrozenSyntheticBackbone):
        self.backbone = backbone
        self.network = SharedNetAttentionAdapter(
            backbone,
            [
                ProjectionSlice("proj_in", backbone.proj_in),
                ProjectionSlice("proj_out", backbone.proj_out),
            ],
        )

    def metadata(self) -> dict[str, Any]:
        return {"synthetic_probe": "isolation-primitives-v1", "preset": PRESET}

    def forward_cp(self, x_cp: torch.Tensor, *, strength: float = 1.0) -> torch.Tensor:
        x_pc = x_cp.movedim(1, -1).contiguous()
        with self.network.scaled(strength):
            y_pc = self.backbone(x_pc)
        return y_pc.movedim(-1, 1).contiguous()

    def generated(self, prepared: SyntheticRow) -> torch.Tensor:
        return self.forward_cp(prepared.row["x"], strength=self.network.strength)

    def close(self) -> None:
        self.network.close()


@dataclass(frozen=True)
class SyntheticSplit:
    """Matched frozen-state context groups: shapes [G, K_ctx, C, P]."""

    x: torch.Tensor
    neutral: torch.Tensor
    target_obs: torch.Tensor
    target_clean: torch.Tensor


@dataclass(frozen=True)
class SyntheticProblem:
    backbone: FrozenSyntheticBackbone
    comp: SyntheticCompartments
    train: SyntheticSplit
    cal: SyntheticSplit
    eval: SyntheticSplit


def build_synthetic_problem(
    *,
    seed: int = 20261225,
    channels: int = 16,
    n_train_groups: int = 12,
    n_cal_groups: int = 8,
    n_eval_groups: int = 8,
    contexts_per_group: int = 4,
    washout_gamma: float = 0.58,
) -> SyntheticProblem:
    """Generate a deterministic multi-compartment + context-washout synthetic benchmark.

    Models three mathematically distinct, realistic isolation failure modes at
    matched frozen states ``s_g`` across ``K_ctx`` distinct conditioning contexts:
      1. **Spatially broad context washout** across non-concept compartments
         (``identity`` + ``background``, ``b = gamma * a``), matching diffusion/flow
         scene & subject washout where context features attenuate toward a generic
         mean while the concept edit stays localized.
      2. **Shared state-correlated collateral drift** on ``sign`` and ``background``
         (identical across partner contexts so ``b == a`` — algebraically invisible
         to cross-context differencing, requiring residual deadzone anchoring).
      3. **Partner-localized stray perturbation** (each partner context has a
         distinct localized spike on non-concept positions, exposing single-partner
         ``K=1, local=1`` variance vs multi-partner ``K=3, local=0.25`` averaging)
         plus student low-rank adapter leakage pruned by post-training ``PairedUpCalibrator``.
    """
    comp = SyntheticCompartments()
    gen = torch.Generator().manual_seed(seed)
    backbone = FrozenSyntheticBackbone(channels=channels, seed=seed + 17)

    # Orthonormal channel subspaces for concept, identity, sign, background, tags
    q_mat, _ = torch.linalg.qr(torch.randn(channels, channels, generator=gen))
    b_prompt = q_mat[:, 0:4]
    b_id = q_mat[:, 4:8]
    b_sign = q_mat[:, 8:10]
    b_bg = q_mat[:, 10:14]
    b_tag = q_mat[:, 14:16]

    w_concept = torch.randn(4, 4, generator=gen) / 2.0
    w_sign_drift = torch.randn(4, 2, generator=gen) / 2.0
    w_bg_drift = torch.randn(4, 4, generator=gen) / 2.0

    tag_c = torch.tensor([1.1, 1.1]).view(1, 1, 1, 2)
    tag_i = torch.tensor([-0.8, 0.8]).view(1, 1, 1, 2)
    tag_s = torch.tensor([0.6, 0.2]).view(1, 1, 1, 2)
    tag_b = torch.tensor([-1.0, -0.9]).view(1, 1, 1, 2)

    def _make_split(n_groups: int) -> SyntheticSplit:
        k = contexts_per_group
        # Shared frozen state per group (analogous to shared noise/timestep latent)
        z_state = torch.randn(n_groups, 1, 1, 4, generator=gen) * 1.00
        # Distinct per-context prompt & identity/sign/background features
        z_ctx_prompt = torch.randn(n_groups, k, 1, 4, generator=gen) * 0.35
        z_prompt = z_state + z_ctx_prompt
        z_id = torch.randn(n_groups, k, 1, 4, generator=gen) * 1.40
        z_sign = torch.randn(n_groups, k, 1, 2, generator=gen) * 1.25
        z_bg = torch.randn(n_groups, k, 1, 4, generator=gen) * 1.35

        # Construct per-compartment inputs [G, K, P_part, C]
        z_pc = z_prompt + 0.20 * torch.randn(n_groups, k, comp.concept, 4, generator=gen)
        x_c = (
            z_pc @ b_prompt.T
            + 0.15 * torch.randn(n_groups, k, comp.concept, 4, generator=gen) @ b_bg.T
            + tag_c @ b_tag.T
        )
        z_pi = 0.50 * z_prompt + 0.15 * torch.randn(n_groups, k, comp.identity, 4, generator=gen)
        x_i = (
            z_pi @ b_prompt.T
            + (z_id + 0.20 * torch.randn(n_groups, k, comp.identity, 4, generator=gen)) @ b_id.T
            + tag_i @ b_tag.T
        )
        z_ps = 0.85 * z_state + 0.15 * torch.randn(n_groups, k, comp.sign, 4, generator=gen)
        x_s = (
            z_ps @ b_prompt.T
            + (z_sign + 0.20 * torch.randn(n_groups, k, comp.sign, 2, generator=gen)) @ b_sign.T
            + tag_s @ b_tag.T
        )
        z_pb = 0.45 * z_state + 0.15 * torch.randn(n_groups, k, comp.background, 4, generator=gen)
        x_b = (
            z_pb @ b_prompt.T
            + (z_bg + 0.25 * torch.randn(n_groups, k, comp.background, 4, generator=gen)) @ b_bg.T
            + tag_b @ b_tag.T
        )

        x_pc = torch.cat((x_c, x_i, x_s, x_b), dim=2)  # [G, K, P, C]
        with torch.no_grad():
            n_pc = backbone(x_pc.reshape(-1, comp.total, channels)).reshape(
                n_groups, k, comp.total, channels
            )
            # Clean concept edit: predictable from z_pc, lives in b_prompt subspace
            raw_dc = (0.6 * (torch.tanh(z_pc) @ w_concept) + 0.4 * (z_pc @ w_concept)) @ b_prompt.T
            dc = raw_dc * math.sqrt(1.10 / max(float(raw_dc.square().mean()), 1e-12))

            t_clean_pc = n_pc.clone()
            t_clean_pc[:, :, comp.concept_slice, :] += dc

            # Drifting teacher:
            # 1) Broad context washout across non-concept positions (identity + sign + background)
            t_obs_pc = t_clean_pc.clone()
            non_c = slice(comp.concept, comp.total)
            n_nc = n_pc[:, :, non_c, :]
            n_nc_mean = n_nc.mean(dim=1, keepdim=True)
            t_obs_pc[:, :, non_c, :] = n_nc - (1.0 - washout_gamma) * (n_nc - n_nc_mean)

            # 2) Shared across-context collateral drift on sign & background (driven by z_state -> b == a!)
            z_st_sign = z_state.expand(-1, k, comp.sign, -1)
            raw_ds = (torch.tanh(z_st_sign) @ w_sign_drift) @ b_sign.T
            ds = raw_ds * math.sqrt(0.065 / max(float(raw_ds.square().mean()), 1e-12))
            z_st_bg = z_state.expand(-1, k, comp.background, -1)
            raw_db = (torch.tanh(z_st_bg) @ w_bg_drift) @ b_bg.T
            db = raw_db * math.sqrt(0.055 / max(float(raw_db.square().mean()), 1e-12))

            t_obs_pc[:, :, comp.sign_slice, :] += ds
            t_obs_pc[:, :, comp.background_slice, :] += db

            # 3) Per-context localized stray spike on 1 background position per partner
            partner_spike = torch.zeros_like(t_obs_pc)
            for ctx_i in range(k):
                pos = comp.concept + comp.identity + comp.sign + (ctx_i % comp.background)
                partner_spike[:, ctx_i, pos, :] = 0.70 * (
                    torch.tanh(z_ctx_prompt[:, ctx_i, 0, :]) @ w_bg_drift
                ) @ b_bg.T
            t_obs_pc = t_obs_pc + partner_spike

        return SyntheticSplit(
            x=x_pc.movedim(-1, 2).contiguous(),
            neutral=n_pc.movedim(-1, 2).contiguous(),
            target_obs=t_obs_pc.movedim(-1, 2).contiguous(),
            target_clean=t_clean_pc.movedim(-1, 2).contiguous(),
        )

    return SyntheticProblem(
        backbone=backbone,
        comp=comp,
        train=_make_split(n_train_groups),
        cal=_make_split(n_cal_groups),
        eval=_make_split(n_eval_groups),
    )


# ---------------------------------------------------------------------------
# Target preprocessing helpers (strictly admissible: zero oracle access)
# ---------------------------------------------------------------------------

def _transform_split_targets(split: SyntheticSplit, mode: str) -> torch.Tensor:
    """Apply admissible ``targets``-seat transform to ``[G, K, C, P]`` observed targets."""
    g_count, k_ctx, c_dim, p_dim = split.target_obs.shape
    if mode == "ordinary":
        return split.target_obs.clone()
    if mode == "anchor_only":
        return anchor_target_residuals(
            split.target_obs.reshape(-1, c_dim, p_dim),
            split.neutral.reshape(-1, c_dim, p_dim),
            quantile=0.55,
            scale=0.25,
            channel_axis=1,
        ).reshape(g_count, k_ctx, c_dim, p_dim)

    if mode in ("cross_K1_local1", "cross_K3", "composed"):
        out = torch.empty_like(split.target_obs)
        rule = (
            CrossContextRule(amount=1.0, radial=0.75, local=1.0, guard=0.25, cap=0.6875)
            if mode == "cross_K1_local1"
            else CrossContextRule(amount=1.0, radial=0.75, local=0.25, guard=0.25, cap=0.6875)
        )
        for ctx_idx in range(k_ctx):
            partners = [j for j in range(k_ctx) if j != ctx_idx]
            n_cur = split.neutral[:, ctx_idx]  # [G, C, P]
            p_cur = split.target_obs[:, ctx_idx]
            if mode == "cross_K1_local1":
                other_idx = partners[0]
                out[:, ctx_idx] = cross_context_correction(
                    n_cur,
                    p_cur,
                    split.neutral[:, other_idx],
                    split.target_obs[:, other_idx],
                    rule=rule,
                    channel_axis=1,
                )
            else:
                out[:, ctx_idx] = multi_context_adjust(
                    n_cur,
                    p_cur,
                    [split.neutral[:, j] for j in partners],
                    [split.target_obs[:, j] for j in partners],
                    rule=rule,
                    channel_axis=1,
                )
        if mode == "composed":
            out = anchor_target_residuals(
                out.reshape(-1, c_dim, p_dim),
                split.neutral.reshape(-1, c_dim, p_dim),
                quantile=0.55,
                scale=0.25,
                channel_axis=1,
            ).reshape(g_count, k_ctx, c_dim, p_dim)
        return out
    raise ValueError(f"Unknown target mode {mode!r}")


# ---------------------------------------------------------------------------
# Training, export calibration, and held-out evaluation
# ---------------------------------------------------------------------------

def _train_joint2_arm(
    problem: SyntheticProblem,
    targets_gkcp: torch.Tensor,
    *,
    seed: int = 20261225,
    steps: int = 24,
    batch_size: int = 8,
    lr: float = 0.045,
) -> SyntheticJoint2Backend:
    from particle_sliders.joint2_game import Joint2Game

    torch.manual_seed(int(seed))
    backend = SyntheticJoint2Backend(problem.backbone)
    g_count, k_ctx, c_dim, p_dim = targets_gkcp.shape
    x_flat = problem.train.x.reshape(g_count * k_ctx, 1, c_dim, p_dim)
    n_flat = problem.train.neutral.reshape(g_count * k_ctx, 1, c_dim, p_dim)
    t_flat = targets_gkcp.reshape(g_count * k_ctx, 1, c_dim, p_dim)

    rows = [
        SyntheticRow({"x": x_flat[i]}, t_flat[i], n_flat[i])
        for i in range(x_flat.shape[0])
    ]
    conditions = torch.cat(
        [pair_condition(r.target, r.neutral, channel_axis=1) for r in rows], dim=0
    )
    critic = JointComparatorCritic(c_dim, channel_axis=1)
    initialize_fresh(
        backend.network,
        critic,
        particles=backend.network.particles,
        seed=seed,
        cohort_id="synthetic-isolation-probe",
        source_identity={"probe": "synthetic-isolation-v1"},
    )
    game = Joint2Game(
        backend,
        rows,
        critic,
        particles=backend.network.particles,
        conditions=conditions,
        response_domain="continuous_packed",
        total_steps=steps,
        batch_size=batch_size,
        recipe_overrides={"lr": float(lr)},
        seed=seed,
        boundary_mode="strict",
    )
    with backend.network.scaled(1.0):
        for _ in range(steps):
            game.step()
    return backend


def _calibrate_arm(
    backend: SyntheticJoint2Backend,
    split: SyntheticSplit,
    targets_gkcp: torch.Tensor,
) -> Any:
    g_count, k_ctx, c_dim, p_dim = targets_gkcp.shape
    n_val_groups = max(2, g_count // 3)
    n_fit_groups = g_count - n_val_groups

    def _examples_for_groups(g_range: range) -> list[CalibrationExample]:
        out: list[CalibrationExample] = []
        for g in g_range:
            for k in range(k_ctx):
                x_row = split.x[g, k : k + 1]
                n_row = split.neutral[g, k : k + 1]
                t_row = targets_gkcp[g, k : k + 1]
                out.append(
                    CalibrationExample(
                        group=f"cal_g{g}",
                        neutral=n_row,
                        target=t_row,
                        predict=(lambda _x=x_row: backend.forward_cp(_x, strength=1.0)),
                    )
                )
        return out

    fit_exs = _examples_for_groups(range(0, n_fit_groups))
    val_exs = _examples_for_groups(range(n_fit_groups, g_count))
    cfg = CalibrationConfig(
        objective="paired",
        basis="qr_normalized",
        folds=min(4, n_fit_groups),
        max_branch_op=1.0,
        max_rms=0.5,
        min_cv_improvement=0.01,
        min_gain_ratio=0.92,
    )
    return apply_calibration(backend.network, fit_exs, validation=val_exs, config=cfg)


@torch.no_grad()
def _evaluate_arm(
    backend: SyntheticJoint2Backend,
    problem: SyntheticProblem,
    *,
    match_concept_nr: float | None = None,
) -> dict[str, float]:
    ev = problem.eval
    comp = problem.comp
    g_count, k_ctx, c_dim, p_dim = ev.x.shape
    x_flat = ev.x.reshape(g_count * k_ctx, c_dim, p_dim)

    y_off = backend.forward_cp(x_flat, strength=0.0).reshape(g_count, k_ctx, c_dim, p_dim).double()
    y_half = backend.forward_cp(x_flat, strength=0.5).reshape(g_count, k_ctx, c_dim, p_dim).double()
    y_full = backend.forward_cp(x_flat, strength=1.0).reshape(g_count, k_ctx, c_dim, p_dim).double()

    n = ev.neutral.double()
    t_clean = ev.target_clean.double()
    dc_true = t_clean[:, :, :, comp.concept_slice] - n[:, :, :, comp.concept_slice]
    dc_true_norm = dc_true.norm().clamp_min(1e-12)

    off_err = float((y_off - n).abs().max())
    d_half_norm = float((y_half - n).square().mean().sqrt())
    d_full_norm = float((y_full - n).square().mean().sqrt())

    def _metrics_for_output(y: torch.Tensor) -> tuple[float, float, float, float, float, float]:
        dc_pred = y[:, :, :, comp.concept_slice] - n[:, :, :, comp.concept_slice]
        c_sse = float((dc_pred - dc_true).square().sum() / dc_true.square().sum().clamp_min(1e-12))
        c_nr = float(dc_pred.norm() / dc_true_norm)
        i_mse = float((y[:, :, :, comp.identity_slice] - n[:, :, :, comp.identity_slice]).square().mean())
        s_mse = float((y[:, :, :, comp.sign_slice] - n[:, :, :, comp.sign_slice]).square().mean())
        b_mse = float((y[:, :, :, comp.background_slice] - n[:, :, :, comp.background_slice]).square().mean())
        return c_sse, c_nr, i_mse, s_mse, b_mse, (i_mse + s_mse + b_mse) / 3.0

    concept_rel_sse, concept_norm_ratio, id_mse, sign_mse, bg_mse, composite_collateral = (
        _metrics_for_output(y_full)
    )

    # Constant-dial strength-matched collateral drift (evaluates the actual nonlinear host
    # at the scalar strength s* where concept_norm_ratio(s*) matches the ordinary baseline).
    matched_strength = 1.0
    matched_collateral = composite_collateral
    if match_concept_nr is not None:
        lo_s, hi_s = 0.0, 2.0
        for _ in range(20):
            mid_s = 0.5 * (lo_s + hi_s)
            y_mid = backend.forward_cp(x_flat, strength=mid_s).reshape(g_count, k_ctx, c_dim, p_dim).double()
            mid_nr = float((y_mid[:, :, :, comp.concept_slice] - n[:, :, :, comp.concept_slice]).norm() / dc_true_norm)
            if mid_nr < match_concept_nr:
                lo_s = mid_s
            else:
                hi_s = mid_s
        matched_strength = 0.5 * (lo_s + hi_s)
        y_matched = backend.forward_cp(x_flat, strength=matched_strength).reshape(
            g_count, k_ctx, c_dim, p_dim
        ).double()
        _, _, _, _, _, matched_collateral = _metrics_for_output(y_matched)

    # Context contrast retention across distinct contexts on non-concept compartments
    non_c = slice(comp.concept, comp.total)
    s_nc = y_full[:, :, :, non_c]
    n_nc = n[:, :, :, non_c]
    pair_ratios = []
    for i in range(k_ctx):
        for j in range(i + 1, k_ctx):
            num = (s_nc[:, i] - s_nc[:, j]).flatten(1).norm(dim=1)
            den = (n_nc[:, i] - n_nc[:, j]).flatten(1).norm(dim=1).clamp_min(1e-8)
            pair_ratios.append(num / den)
    contrast_retention = float(torch.cat(pair_ratios).mean())

    return {
        "concept_rel_sse": concept_rel_sse,
        "concept_norm_ratio": concept_norm_ratio,
        "identity_drift_mse": id_mse,
        "sign_drift_mse": sign_mse,
        "background_drift_mse": bg_mse,
        "composite_collateral_mse": composite_collateral,
        "matched_strength": matched_strength,
        "matched_collateral_mse": matched_collateral,
        "context_contrast_retention": contrast_retention,
        "off_max_abs_err": off_err,
        "dial_half_rms": d_half_norm,
        "dial_full_rms": d_full_norm,
    }


def run_synthetic_probe(*, seed: int = 20261225, steps: int = 32) -> dict[str, dict[str, Any]]:
    """Run all 6 arms on the synthetic CPU benchmark and return exact metrics."""
    problem = build_synthetic_problem(seed=seed)
    results: dict[str, dict[str, Any]] = {}

    # 1. Ordinary baseline
    ordinary_targets = _transform_split_targets(problem.train, "ordinary")
    be_ord = _train_joint2_arm(problem, ordinary_targets, seed=seed, steps=steps)
    results["ordinary"] = _evaluate_arm(be_ord, problem)
    base_nr = results["ordinary"]["concept_norm_ratio"]

    # 5. paired_export_v2: calibrate the EXACT trained ordinary weights (zero retraining!)
    # Uses admissible cross_K3 + anchor calibration targets on the separate calibration split
    # (zero oracle clean targets, zero inference-time hooks).
    cal_targets_admissible = _transform_split_targets(problem.cal, "composed")
    rep_export = _calibrate_arm(be_ord, problem.cal, cal_targets_admissible)
    results["paired_export_v2"] = {
        **_evaluate_arm(be_ord, problem, match_concept_nr=base_nr),
        "calibration_report": rep_export.to_dict(),
    }
    be_ord.close()

    # 2, 3, 4. Target-seat ablations (anchor_only, cross_K1_local1, cross_K3)
    for arm_name in ("anchor_only", "cross_K1_local1", "cross_K3"):
        t_arm = _transform_split_targets(problem.train, arm_name)
        be = _train_joint2_arm(problem, t_arm, seed=seed, steps=steps)
        results[arm_name] = _evaluate_arm(be, problem, match_concept_nr=base_nr)
        be.close()

    # 6. Composed: cross_K3 + anchor_target_residuals + paired_export_v2
    t_comp = _transform_split_targets(problem.train, "composed")
    be_comp = _train_joint2_arm(problem, t_comp, seed=seed, steps=steps)
    rep_comp = _calibrate_arm(be_comp, problem.cal, cal_targets_admissible)
    results["composed"] = {
        **_evaluate_arm(be_comp, problem, match_concept_nr=base_nr),
        "calibration_report": rep_comp.to_dict(),
    }
    be_comp.close()

    return results


# ---------------------------------------------------------------------------
# Pytest suite
# ---------------------------------------------------------------------------

def test_synthetic_target_transforms_cpu_without_particlegan():
    """Verify target-seat primitives improve synthetic teacher targets without needing ParticleGAN."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        problem = build_synthetic_problem(seed=20261225)
        comp = problem.comp
        n = problem.train.neutral.double()
        t_clean = problem.train.target_clean.double()
        t_obs = problem.train.target_obs.double()
        t_anc = _transform_split_targets(problem.train, "anchor_only").double()
        t_k1 = _transform_split_targets(problem.train, "cross_K1_local1").double()
        t_k3 = _transform_split_targets(problem.train, "cross_K3").double()
        t_comp = _transform_split_targets(problem.train, "composed").double()

        non_c = slice(comp.concept, comp.total)

        def _collateral_mse(t: torch.Tensor) -> float:
            return float((t[:, :, :, non_c] - n[:, :, :, non_c]).square().mean())

        def _concept_err(t: torch.Tensor) -> float:
            return float((t[:, :, :, comp.concept_slice] - t_clean[:, :, :, comp.concept_slice]).square().mean())

        # Every admissible cleanup lowers collateral target MSE vs raw drifting teacher
        assert _collateral_mse(t_anc) < _collateral_mse(t_obs)
        assert _collateral_mse(t_k3) < _collateral_mse(t_obs)
        assert _collateral_mse(t_comp) < _collateral_mse(t_obs)
        # Multi-partner K=3 + local=0.25 has strictly lower collateral & total error than K=1 + local=1.0
        assert _collateral_mse(t_k3) < _collateral_mse(t_k1)
        assert _concept_err(t_k3) < 0.01
        assert float((t_k3 - t_clean).square().mean()) < float((t_k1 - t_clean).square().mean())
        assert not torch.cuda.is_initialized()
    finally:
        torch.set_num_threads(prev)


def test_joint2_synthetic_isolation_primitives_probe():
    """Live Joint2Game (particlegan==0.20.0, strict, ema_decay=None) synthetic 6-arm probe."""
    pytest.importorskip("particlegan")
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        results = run_synthetic_probe(seed=20261225, steps=32)

        header = (
            f"\n{'ARM':<18} {'CONCEPT_SSE':>11} {'CONCEPT_NR':>10} {'ID_MSE':>9} "
            f"{'SIGN_MSE':>9} {'BG_MSE':>9} {'COLLAT_MSE':>10} {'MATCH_COL':>10} {'DIAL*':>6} {'CONTRAST':>9} {'OFF_ERR':>8}"
        )
        print(header)
        print("-" * len(header))
        for arm in ("ordinary", "anchor_only", "cross_K1_local1", "cross_K3", "paired_export_v2", "composed"):
            m = results[arm]
            print(
                f"{arm:<18} {m['concept_rel_sse']:11.4f} {m['concept_norm_ratio']:10.4f} "
                f"{m['identity_drift_mse']:9.5f} {m['sign_drift_mse']:9.5f} "
                f"{m['background_drift_mse']:9.5f} {m['composite_collateral_mse']:10.5f} "
                f"{m['matched_collateral_mse']:10.5f} {m['matched_strength']:6.3f} "
                f"{m['context_contrast_retention']:9.4f} {m['off_max_abs_err']:8.1e}"
            )
            if "calibration_report" in m:
                print(f"  [{arm} report] {m['calibration_report']}")

        ord_m = results["ordinary"]
        anc_m = results["anchor_only"]
        k1_m = results["cross_K1_local1"]
        k3_m = results["cross_K3"]
        exp_m = results["paired_export_v2"]
        comp_m = results["composed"]

        # 1. Exact OFF parity & monotonic constant-dial inference across all 6 arms
        for arm, m in results.items():
            assert m["off_max_abs_err"] == 0.0, f"{arm} violated exact OFF parity"
            assert 0.0 < m["dial_half_rms"] < m["dial_full_rms"], f"{arm} failed constant-dial monotonicity"
            assert m["concept_norm_ratio"] >= 0.70, f"{arm} collapsed concept edit magnitude"

        # 2. Each clean primitive measurably reduces both raw & strength-matched collateral vs ordinary
        for arm_m in (anc_m, k3_m, exp_m, comp_m):
            assert arm_m["composite_collateral_mse"] < ord_m["composite_collateral_mse"]
            assert arm_m["matched_collateral_mse"] < ord_m["matched_collateral_mse"]

        # 3. Multi-partner cross_K3 beats single-partner local=1.0 at matched concept effect
        assert k3_m["matched_collateral_mse"] < k1_m["matched_collateral_mse"]
        assert k3_m["context_contrast_retention"] > ord_m["context_contrast_retention"]

        # 4. Composed arm achieves lowest collateral drift (raw & matched) with stronger concept effect
        assert comp_m["composite_collateral_mse"] < anc_m["composite_collateral_mse"]
        assert comp_m["composite_collateral_mse"] < k3_m["composite_collateral_mse"]
        assert comp_m["matched_collateral_mse"] < k3_m["matched_collateral_mse"]
        assert comp_m["matched_collateral_mse"] < exp_m["matched_collateral_mse"]
        assert comp_m["concept_rel_sse"] <= ord_m["concept_rel_sse"] + 0.03
        assert comp_m["concept_norm_ratio"] >= ord_m["concept_norm_ratio"]

        # 5. Export calibration reports succeeded (did not degenerate to null fallback)
        assert exp_m["calibration_report"]["fallback"] is None
        assert comp_m["calibration_report"]["fallback"] is None
        assert not torch.cuda.is_initialized()
    finally:
        torch.set_num_threads(prev)
