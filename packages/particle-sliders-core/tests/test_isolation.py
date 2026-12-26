"""Tests for sampling-invariant, model-independent slider isolation primitives."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from particle_sliders.anima_v2_attachment import ProjectionSlice
from particle_sliders.isolation import (
    CalibrationConfig,
    CalibrationExample,
    CalibrationReport,
    CrossContextRule,
    PairedUpCalibrator,
    UpSite,
    anchor_target_residuals,
    apply_calibration,
    calibrated_export,
    cross_context_correction,
    cross_context_delta,
    extract_up_sites,
    multi_context_adjust,
    symmetric_pair_correction,
)
from particle_sliders.joint2 import (
    JointComparatorCritic,
    SharedNetBranch,
    SharedNetProjection,
    pair_condition,
    shared_net,
    shared_particles,
)
from particle_sliders.joint2_attachment import SharedNetAttentionAdapter
from particle_sliders.native_lora import LoRANetwork
from particle_sliders.routed_projection import TinyParticleProjection


@pytest.fixture(autouse=True)
def single_thread_cpu():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


# ---------------------------------------------------------------------------
# Helpers for adapter construction & export testing
# ---------------------------------------------------------------------------

class _ToyHost(nn.Module):
    def __init__(self, dim: int = 16, seed: int = 11):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.proj1 = nn.Linear(dim, dim, bias=False)
        self.proj2 = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.proj1.weight.copy_(torch.randn(dim, dim, generator=gen) * 0.25)
            self.proj2.weight.copy_(torch.randn(dim, dim, generator=gen) * 0.25)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.4 * torch.nn.functional.gelu(self.proj1(x)) + 0.4 * self.proj2(x)


class _Rank8SharedBranch(nn.Module):
    """Minimal rank-8 shared-net style branch exercising non-default rank extraction."""

    def __init__(self, inputs: int, outputs: int, rank: int = 8):
        super().__init__()
        self.down = nn.Linear(inputs, rank, bias=False)
        self.up = nn.Linear(rank, outputs, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5.0 ** 0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(torch.tanh(self.down(x)))


class _Rank8Adapter(nn.Module):
    def __init__(self, dim: int = 16, rank: int = 8, seed: int = 17):
        super().__init__()
        torch.manual_seed(seed)
        self.branches = nn.ModuleList([_Rank8SharedBranch(dim, dim, rank=rank) for _ in range(2)])
        with torch.no_grad():
            for br in self.branches:
                br.up.weight.normal_(0.0, 0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.branches[0](x) + self.branches[1](x)


class _MixedConvLinearHost(nn.Module):
    """Host with Linear + Conv1d + Conv2d to exercise heterogeneous LoRANetwork ranks."""

    def __init__(self, seed: int = 23):
        super().__init__()
        torch.manual_seed(seed)
        self.lin = nn.Linear(12, 12, bias=False)
        self.c1 = nn.Conv1d(12, 4, kernel_size=3, padding=1, bias=False)
        self.c2 = nn.Conv2d(12, 3, kernel_size=3, padding=1, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x4d: torch.Tensor) -> torch.Tensor:
        # x4d: [B, 12, 2, 2]
        b, c, h, w = x4d.shape
        x_lin = self.lin(x4d.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # [B, 12, 2, 2]
        x_c1 = self.c1(x4d.reshape(b, c, h * w)).reshape(b, 4, h, w)  # [B, 4, 2, 2]
        x_c2 = self.c2(x4d)  # [B, 3, 2, 2]
        return torch.cat((x_lin, x_c1, x_c2), dim=1)  # [B, 19, 2, 2]


class _FakePeftLoraLayer(nn.Module):
    """Duck-typed PEFT LoraLayer (.lora_A / .lora_B ModuleDict + active_adapters)."""

    def __init__(self, in_dim: int = 12, out_dim: int = 12, rank: int = 4):
        super().__init__()
        self.active_adapters = ["default"]
        self.lora_A = nn.ModuleDict({
            "default": nn.Linear(in_dim, rank, bias=False),
            "inactive": nn.Linear(in_dim, rank, bias=False),
        })
        self.lora_B = nn.ModuleDict({
            "default": nn.Linear(rank, out_dim, bias=False),
            "inactive": nn.Linear(rank, out_dim, bias=False),
        })


def _make_shared_net_host_and_adapter(dim: int = 16, seed: int = 31):
    torch.manual_seed(seed)
    host = _ToyHost(dim=dim, seed=seed)
    adapter = SharedNetAttentionAdapter(
        host,
        [
            ProjectionSlice("proj1", host.proj1),
            ProjectionSlice("proj2", host.proj2),
        ],
    )
    with torch.no_grad():
        for idx, br in enumerate(adapter.branches):
            gen = torch.Generator().manual_seed(seed + 100 + idx)
            br.up.weight.copy_(torch.randn(br.up.weight.shape, generator=gen) * 0.25)
    return host, adapter


def _build_linear_calibration_problem(
    host: nn.Module,
    adapter: nn.Module,
    *,
    num_groups: int = 6,
    per_group: int = 2,
    seed: int = 41,
    shape: tuple[int, ...] = (1, 6, 16),
    eval_fn=None,
):
    """Construct calibration examples where current adapter has systematic orthogonal leakage."""
    gen = torch.Generator().manual_seed(seed)
    xs = []
    groups = []
    for g in range(num_groups):
        proto = torch.randn(shape, generator=gen)
        for _ in range(per_group):
            xs.append(proto + 0.15 * torch.randn(shape, generator=gen))
            groups.append(f"g{g}")

    fn = eval_fn if eval_fn is not None else host
    # Compute base (neutral) and current adapter outputs
    if hasattr(adapter, "scaled"):
        with torch.no_grad(), adapter.scaled(0.0):
            neutrals = [fn(x) for x in xs]
    else:
        with torch.no_grad():
            neutrals = [x.clone() for x in xs]

    with torch.no_grad():
        currents = [fn(x) for x in xs]

    # Define desired edit: keep half of channels as concept edit, zero out the other half (collateral).
    # Create fixed projection onto the clean subspace so orthogonal leakage is systematic & learnable.
    c_dim = currents[0].shape[-1] if len(shape) == 3 else currents[0].shape[1]
    keep_mask = torch.zeros(c_dim)
    keep_mask[: c_dim // 2] = 1.0

    examples: list[CalibrationExample] = []
    for grp, x, n, cur in zip(groups, xs, neutrals, currents, strict=True):
        diff = cur - n
        if len(shape) == 3:
            clean_diff = diff * keep_mask.view(1, 1, -1)
        else:
            clean_diff = diff * keep_mask.view(1, -1, 1, 1)
        target = n + clean_diff
        examples.append(
            CalibrationExample(
                group=grp,
                neutral=n,
                target=target,
                predict=(lambda _x=x: fn(_x)),
            )
        )
    return examples


# ---------------------------------------------------------------------------
# 1. Targets seat: anchor_target_residuals
# ---------------------------------------------------------------------------

class TestAnchorTargetResiduals:
    def test_2d_returns_exact_clone(self):
        n = torch.randn(4, 16)
        t = n + torch.randn(4, 16) * 0.2
        out = anchor_target_residuals(t, n)
        assert torch.equal(out, t)
        assert out.data_ptr() != t.data_ptr()
        assert out.shape == t.shape and out.dtype == t.dtype and out.device == t.device

    @pytest.mark.parametrize("quantile", [0.0, -0.25])
    def test_nonpositive_quantile_returns_exact_clone(self, quantile):
        n = torch.randn(3, 8, 12)
        t = n + torch.randn(3, 8, 12) * 0.3
        out = anchor_target_residuals(t, n, quantile=quantile)
        assert torch.equal(out, t)
        assert out.data_ptr() != t.data_ptr()

    def test_target_equals_neutral_and_clean_teacher_bit_exact(self):
        gen = torch.Generator().manual_seed(7)
        n = torch.randn(4, 12, 20, generator=gen)
        # Exact identity when target == neutral
        assert torch.equal(anchor_target_residuals(n.clone(), n), n)

        # Clean teacher: 14/20 positions have exact zero delta (q_0.55 == 0 <= min_norm)
        t_clean = n.clone()
        t_clean[:, :, :6] += torch.randn(4, 12, 6, generator=gen) * 0.9
        anchored = anchor_target_residuals(t_clean, n, quantile=0.55, scale=0.25)
        assert torch.equal(anchored, t_clean)

    def test_drifting_teacher_pins_collateral_preserves_concept(self):
        gen = torch.Generator().manual_seed(13)
        n = torch.randn(6, 16, 24, generator=gen)
        t = n.clone()
        concept_delta = torch.randn(6, 16, 6, generator=gen)
        concept_delta = concept_delta / concept_delta.norm(dim=1, keepdim=True) * 2.5
        collateral_delta = torch.randn(6, 16, 18, generator=gen)
        collateral_delta = collateral_delta / collateral_delta.norm(dim=1, keepdim=True) * 0.20
        t[:, :, :6] += concept_delta
        t[:, :, 6:] += collateral_delta

        out = anchor_target_residuals(t, n, quantile=0.55, scale=0.25)
        before_bg = (t[:, :, 6:] - n[:, :, 6:]).square().mean().item()
        after_bg = (out[:, :, 6:] - n[:, :, 6:]).square().mean().item()
        concept_err = (out[:, :, :6] - t[:, :, :6]).abs().max().item()

        assert after_bg < 0.05 * before_bg
        assert concept_err == 0.0

    def test_3d_4d_5d_layout_and_channel_axis_equivalence(self):
        gen = torch.Generator().manual_seed(19)
        n5 = torch.randn(2, 8, 2, 3, 4, generator=gen)
        t5 = n5.clone()
        t5[:, :, :, :, :] += 0.1 * torch.randn(2, 8, 2, 3, 4, generator=gen)
        t5[:, :, 0, 0, :3] += 2.0 * torch.randn(2, 8, 3, generator=gen)

        out5 = anchor_target_residuals(t5, n5, channel_axis=1)
        out4 = anchor_target_residuals(t5.reshape(2, 8, 2, 12), n5.reshape(2, 8, 2, 12), channel_axis=1)
        out3_c1 = anchor_target_residuals(t5.reshape(2, 8, 24), n5.reshape(2, 8, 24), channel_axis=1)
        out3_clast = anchor_target_residuals(
            t5.reshape(2, 8, 24).movedim(1, -1),
            n5.reshape(2, 8, 24).movedim(1, -1),
            channel_axis=-1,
        )

        torch.testing.assert_close(out5.reshape(2, 8, 24), out3_c1, rtol=0.0, atol=0.0)
        torch.testing.assert_close(out4.reshape(2, 8, 24), out3_c1, rtol=0.0, atol=0.0)
        torch.testing.assert_close(out3_clast.movedim(-1, 1), out3_c1, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
    def test_dtype_preservation(self, dtype):
        gen = torch.Generator().manual_seed(29)
        n = torch.randn(2, 8, 12, generator=gen).to(dtype=dtype)
        t = (n.float() + 0.1 * torch.randn(2, 8, 12, generator=gen)).to(dtype=dtype)
        out = anchor_target_residuals(t, n)
        assert out.dtype == dtype and out.shape == t.shape and out.device == t.device

    def test_invalid_inputs_rejected(self):
        x = torch.randn(2, 8, 10)
        with pytest.raises(ValueError):
            anchor_target_residuals(x, torch.randn(2, 8, 9))
        with pytest.raises(ValueError):
            anchor_target_residuals(x, x, channel_axis=0)
        with pytest.raises(ValueError):
            anchor_target_residuals(x, x, quantile=1.0)
        with pytest.raises(ValueError):
            anchor_target_residuals(x, x, scale=-0.1)
        with pytest.raises(ValueError):
            anchor_target_residuals(x, x, min_norm=0.0)
        with pytest.raises(ValueError):
            anchor_target_residuals(x.long(), x.long())


# ---------------------------------------------------------------------------
# 2. Targets seat: counterfactual cross-context restoration
# ---------------------------------------------------------------------------

class TestCrossContextRestoration:
    def test_rule_validation(self):
        assert CrossContextRule().local == 0.25
        with pytest.raises(ValueError):
            CrossContextRule(amount=-0.1)
        with pytest.raises(ValueError):
            CrossContextRule(radial=1.5)
        with pytest.raises(ValueError):
            CrossContextRule(local=-0.1)
        with pytest.raises(ValueError):
            CrossContextRule(guard=1.1)
        with pytest.raises(ValueError):
            CrossContextRule(cap=-1.0)
        with pytest.raises(ValueError):
            CrossContextRule(min_scale=0.0)
        with pytest.raises(ValueError):
            CrossContextRule(amount=float("nan"))
        with pytest.raises(ValueError):
            CrossContextRule(amount=True)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("shape", "channel_axis"),
        [
            ((3, 12), 1),
            ((3, 12, 8), 1),
            ((3, 8, 12), -1),
            ((3, 12, 2, 4), 1),
            ((3, 12, 2, 2, 2), 1),
        ],
    )
    def test_exact_invariants_across_2d_3d_4d_5d(self, shape, channel_axis):
        gen = torch.Generator().manual_seed(101)
        n = torch.randn(shape, generator=gen)
        on = torch.randn(shape, generator=gen)
        shift = torch.randn(shape, generator=gen) * 0.6

        # 1. Null edit => exact zero delta
        d_null = cross_context_delta(n, n.clone(), on, on + shift, channel_axis=channel_axis)
        assert torch.count_nonzero(d_null) == 0
        assert d_null.shape == shape and d_null.dtype == n.dtype

        # 2. Identical contexts => exact zero delta
        d_same = cross_context_delta(n, n + shift, n.clone(), n + shift, channel_axis=channel_axis)
        assert torch.count_nonzero(d_same) == 0

        # 3. Pure translation (p - n == op - on => b == a) => zero delta
        d_trans = cross_context_delta(n, n + shift, on, on + shift, channel_axis=channel_axis)
        torch.testing.assert_close(d_trans, torch.zeros_like(n), atol=1e-6, rtol=0.0)

        # 4. Complete erasure (p == op => b == 0) guarded by guard > 0 => zero delta
        mean_n = 0.5 * (n + on)
        d_erase = cross_context_delta(
            n, mean_n + shift, on, mean_n + shift, channel_axis=channel_axis
        )
        assert torch.count_nonzero(d_erase) == 0

        # 5. Linear attenuation exact recovery (radial=0, guard=0, amount=1, cap=2, local=1)
        gamma = 0.7
        a = 0.5 * (n - on)
        p = mean_n + gamma * a + shift
        op = mean_n - gamma * a + shift
        exact_rule = CrossContextRule(amount=1.0, radial=0.0, local=1.0, guard=0.0, cap=2.0)
        d_rec = cross_context_delta(n, p, on, op, rule=exact_rule, channel_axis=channel_axis)
        expected = (1.0 - gamma) * a
        torch.testing.assert_close(d_rec, expected, atol=1e-5, rtol=1e-4)

        # 6. Symmetric pair exact zero-mean shift: delta0 + delta1 == 0 bit-exact
        d0, d1 = symmetric_pair_correction(n, p, on, op, channel_axis=channel_axis)
        assert torch.equal(d0 + d1, torch.zeros_like(d0))
        assert d0.abs().max().item() > 0.0

    def test_rotation_protection_via_radial(self):
        # Construct orthogonal rotation preserving ||b|| == ||a||: b ⟂ a, ||b|| == ||a||
        n = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        on = torch.tensor([[-1.0, 0.0, 0.0, 0.0]])
        p = torch.tensor([[0.0, 1.0, 0.5, 0.0]])
        op = torch.tensor([[0.0, -1.0, 0.5, 0.0]])

        rule_radial = CrossContextRule(amount=1.0, radial=1.0, local=1.0, guard=0.0, cap=2.0)
        rule_axial = CrossContextRule(amount=1.0, radial=0.0, local=1.0, guard=0.0, cap=2.0)
        d_radial = cross_context_delta(n, p, on, op, rule=rule_radial, channel_axis=1)
        d_axial = cross_context_delta(n, p, on, op, rule=rule_axial, channel_axis=1)

        torch.testing.assert_close(d_radial, torch.zeros_like(d_radial), atol=1e-6, rtol=0.0)
        assert d_axial.norm().item() > 0.5

    def test_3d_axis_transpose_and_dtype_preservation(self):
        gen = torch.Generator().manual_seed(55)
        n = torch.randn(2, 10, 6, generator=gen)
        on = torch.randn(2, 10, 6, generator=gen)
        p = 0.75 * n + 0.25 * on + 0.5 * torch.randn(2, 10, 6, generator=gen)
        op = 0.75 * on + 0.25 * n + 0.5 * torch.randn(2, 10, 6, generator=gen)

        c1 = cross_context_correction(n, p, on, op, channel_axis=1)
        cl = cross_context_correction(
            n.movedim(1, -1), p.movedim(1, -1), on.movedim(1, -1), op.movedim(1, -1), channel_axis=-1
        )
        torch.testing.assert_close(cl.movedim(-1, 1), c1, atol=1e-6, rtol=1e-6)

        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            out = cross_context_correction(
                n.to(dtype), p.to(dtype), on.to(dtype), op.to(dtype), channel_axis=1
            )
            assert out.dtype == dtype and out.shape == p.shape

    def test_multi_context_adjust_reduces_variance_over_single_partner(self):
        """Averaging K >= 3 partners suppresses single-partner spatial leakage vs K == 1."""
        gen = torch.Generator().manual_seed(77)
        # Context 0 has true context feature c0 and localized concept edit;
        # teacher washes out 30% of context 0 toward the global mean (gamma = 0.70).
        gamma = 0.70
        n_pos = 16
        c_dim = 12
        c0 = torch.randn(8, c_dim, n_pos, generator=gen)
        edit = torch.zeros(8, c_dim, n_pos)
        edit[:, :, :4] = torch.randn(8, c_dim, 4, generator=gen) * 1.4

        n0 = c0
        p0_clean = c0 + edit
        p0_washed = gamma * c0 + edit  # washed toward 0 (population mean)

        k_partners = 5
        other_ns = []
        other_ps = []
        for _ in range(k_partners):
            ck = torch.randn(8, c_dim, n_pos, generator=gen)
            other_ns.append(ck)
            other_ps.append(gamma * ck + edit)

        # K=1 matches cross_context_correction bit-for-bit
        k1_via_multi = multi_context_adjust(n0, p0_washed, [other_ns[0]], [other_ps[0]])
        k1_direct = cross_context_correction(n0, p0_washed, other_ns[0], other_ps[0])
        assert torch.equal(k1_via_multi, k1_direct)

        # Compare K=1 (noisy single partner) vs K=5 (multi-partner averaged)
        rule_local1 = CrossContextRule(local=1.0, radial=0.0, guard=0.25, cap=1.0)
        p_k1 = multi_context_adjust(n0, p0_washed, [other_ns[0]], [other_ps[0]], rule=rule_local1)
        p_k5 = multi_context_adjust(n0, p0_washed, other_ns, other_ps, rule=rule_local1)

        mse_raw = (p0_washed - p0_clean).square().mean().item()
        mse_k1 = (p_k1 - p0_clean).square().mean().item()
        mse_k5 = (p_k5 - p0_clean).square().mean().item()

        assert mse_k5 < mse_k1
        assert mse_k5 < mse_raw


# ---------------------------------------------------------------------------
# 3. Export seat: extract_up_sites across adapter families
# ---------------------------------------------------------------------------

class TestExtractUpSites:
    def test_supports_all_adapter_families(self):
        # 1. SharedNetAttentionAdapter (rank 16)
        host, shared_adapter = _make_shared_net_host_and_adapter(dim=16, seed=1)
        sites_shared = extract_up_sites(shared_adapter)
        assert len(sites_shared) == 2
        assert all(s.rank == 16 and s.out_features == 16 for s in sites_shared)
        shared_adapter.close()

        # 2. Rank-8 shared-net style adapter
        r8 = _Rank8Adapter(dim=16, rank=8)
        sites_r8 = extract_up_sites(r8)
        assert len(sites_r8) == 2
        assert all(s.rank == 8 and s.out_features == 16 for s in sites_r8)

        # 3. SharedNetProjection
        lin = nn.Linear(12, 12, bias=False)
        snp = SharedNetProjection("proj_a", lin, shared_particles(), shared_net())
        sites_snp = extract_up_sites(snp)
        assert len(sites_snp) == 1 and sites_snp[0].rank == 16

        # 4. routed_mixer.Branch (rank 8) — requires hypergan (installed in CI venv)
        try:
            from particle_sliders.routed_mixer import Branch as RoutedMixerBranch
        except ModuleNotFoundError:
            RoutedMixerBranch = None
        if RoutedMixerBranch is not None:
            rmb = RoutedMixerBranch(12, 10)
            sites_rmb = extract_up_sites(rmb)
            assert len(sites_rmb) == 1 and sites_rmb[0].rank == 8 and sites_rmb[0].out_features == 10

        # 5. TinyParticleProjection (rank 6)
        lin2 = nn.Linear(12, 10, bias=False)
        tpp = TinyParticleProjection("tiny_a", lin2, nn.Parameter(torch.randn(128, 4)), rank=6, alpha=3.0)
        sites_tpp = extract_up_sites(tpp)
        assert len(sites_tpp) == 1 and sites_tpp[0].rank == 6 and sites_tpp[0].out_features == 10

        # 6. LoRANetwork (Linear + Conv1d + Conv2d with heterogeneous ranks!)
        mixed_host = _MixedConvLinearHost(seed=5)
        lora = LoRANetwork(
            mixed_host,
            rank=6,
            alpha=3.0,
            target_plan=[("lin", mixed_host.lin), ("c1", mixed_host.c1), ("c2", mixed_host.c2)],
        )
        sites_lora = extract_up_sites(lora)
        assert len(sites_lora) == 3
        ranks = [s.rank for s in sites_lora]
        shapes = [s.orig_shape for s in sites_lora]
        assert ranks == [6, 4, 3]
        assert shapes == [(12, 6), (4, 4, 1), (3, 3, 1, 1)]

        # 7. PEFT LoraLayer (.lora_B with active_adapters)
        peft = _FakePeftLoraLayer(12, 10, rank=4)
        sites_peft = extract_up_sites(peft)
        assert len(sites_peft) == 1
        assert "default" in sites_peft[0].name
        assert sites_peft[0].param is peft.lora_B["default"].weight

        # 8. Explicit params override
        custom_p = nn.Parameter(torch.randn(8, 3))
        sites_explicit = extract_up_sites(None, params={"custom": custom_p})
        assert len(sites_explicit) == 1 and sites_explicit[0].name == "custom"

    def test_rejects_aliased_storage_and_non_floating_or_non_contiguous(self):
        base = torch.randn(8, 4)
        p1 = nn.Parameter(base)
        p2 = nn.Parameter(base.view(8, 4))
        assert p1.untyped_storage().data_ptr() == p2.untyped_storage().data_ptr()
        with pytest.raises(ValueError, match="Aliased"):
            extract_up_sites(None, params={"a": p1, "b": p2})

        non_float = nn.Parameter(torch.zeros(4, 2, dtype=torch.int64), requires_grad=False)
        with pytest.raises(ValueError, match="floating-point"):
            extract_up_sites(None, params={"int_p": non_float})

        non_contig = nn.Parameter(torch.randn(4, 6).T)
        assert not non_contig.is_contiguous()
        with pytest.raises(ValueError, match="contiguous"):
            extract_up_sites(None, params={"nc": non_contig})


# ---------------------------------------------------------------------------
# 4. Export seat: PairedUpCalibrator math, edge cases, and lifecycle
# ---------------------------------------------------------------------------

class TestPairedUpCalibrator:
    @pytest.mark.parametrize("basis", ["qr_normalized", "right_mul"])
    @pytest.mark.parametrize("adapter_kind", ["shared_r16", "rank8", "lora_heterogeneous"])
    def test_finite_difference_vjp_and_primal_dual_parity(self, basis, adapter_kind):
        """Verify finite-difference directional VJP AND exact dual-to-primal identity."""
        if adapter_kind == "shared_r16":
            host, adapter = _make_shared_net_host_and_adapter(dim=16, seed=301)
            examples = _build_linear_calibration_problem(
                host, adapter, num_groups=4, per_group=1, seed=302, shape=(1, 4, 16)
            )
            cleanup = adapter.close
        elif adapter_kind == "rank8":
            adapter = _Rank8Adapter(dim=16, rank=8, seed=303)
            examples = _build_linear_calibration_problem(
                adapter, adapter, num_groups=4, per_group=1, seed=304, shape=(1, 4, 16)
            )
            cleanup = lambda: None
        else:
            host = _MixedConvLinearHost(seed=305)
            adapter = LoRANetwork(
                host,
                rank=6,
                alpha=3.0,
                target_plan=[("lin", host.lin), ("c1", host.c1), ("c2", host.c2)],
            )
            with torch.no_grad():
                for idx, mod in enumerate(adapter.unet_loras):
                    gen = torch.Generator().manual_seed(310 + idx)
                    mod.lora_up.weight.copy_(torch.randn(mod.lora_up.weight.shape, generator=gen) * 0.25)

            def _eval_lora(x4d):
                return host(x4d)

            gen = torch.Generator().manual_seed(320)
            xs = [torch.randn(1, 12, 2, 2, generator=gen) for _ in range(4)]
            with torch.no_grad():
                for m in adapter.unet_loras:
                    m.multiplier = 0.0
                neutrals = [_eval_lora(x) for x in xs]
                for m in adapter.unet_loras:
                    m.multiplier = 1.0
                currents = [_eval_lora(x) for x in xs]

            mask_c = torch.zeros(19)
            mask_c[:9] = 1.0
            examples = [
                CalibrationExample(
                    group=f"g{i}",
                    neutral=n,
                    target=n + (cur - n) * mask_c.view(1, -1, 1, 1),
                    predict=(lambda _x=x: _eval_lora(_x)),
                )
                for i, (x, n, cur) in enumerate(zip(xs, neutrals, currents, strict=True))
            ]
            cleanup = lambda: None

        try:
            # 1) Unclamped fit to test exact primal-dual parity
            cfg = CalibrationConfig(
                basis=basis,
                alphas=(0.5,),
                ridges=(1.0,),
                max_branch_op=1e6,
                max_rms=1e6,
                min_cv_improvement=0.0,
            )
            cal = PairedUpCalibrator(adapter, config=cfg)
            values, j_scalar, j_full, _groups = cal._probe_examples(examples)

            # Reconstruct primal steps for an arbitrary dual vector and check exact inner-product parity:
            # sum_b <G_{r, b}, Delta U_b> == (K(alpha) @ dual)_r
            from particle_sliders.isolation import _normalized_kernel

            k0, s0 = _normalized_kernel(j_scalar)
            k1, s1 = _normalized_kernel(j_full)
            alpha = 0.5
            k_mat = (1.0 - alpha) * k0 + alpha * k1
            gen_d = torch.Generator().manual_seed(999)
            dual = torch.randn(values.numel(), generator=gen_d, dtype=torch.float64)
            deltas, clamped, trust, _rms, _op = cal._reconstruct_steps(
                dual, alpha, j_scalar, s0, j_full, s1
            )
            assert clamped == 0 and trust == 1.0

            # Compute exact raw parameter gradients G_{r, b} on example 0 (both components)
            params = [s.param for s in cal.sites]
            for p in params:
                p.requires_grad_(True)
            ex0 = examples[0]
            pred = ex0.predict()
            goal = ex0.target.detach().float() - ex0.neutral.detach().float()
            delta = pred.float() - ex0.neutral.detach().float()
            from particle_sliders.isolation import _response_components

            par, oth = _response_components(delta, goal, mask=ex0.mask, min_scale=cfg.min_scale)
            denom = torch.maximum(delta.detach().norm(), 0.01 * goal.detach().norm()).clamp_min(cfg.min_scale)
            scaled = torch.stack((par / denom, oth / denom))
            expected_dual = k_mat @ dual

            for comp_idx in (0, 1):
                grads = torch.autograd.grad(scaled[comp_idx], params, retain_graph=(comp_idx == 0))
                primal_ip = sum(
                    float((g.detach().double() * du.double()).sum())
                    for g, du in zip(grads, deltas, strict=True)
                )
                torch.testing.assert_close(
                    torch.tensor(primal_ip, dtype=torch.float64),
                    expected_dual[comp_idx],
                    atol=1e-4,
                    rtol=1e-4,
                )

            # 2) Finite-difference VJP directional derivative check along the reconstructed delta
            step_norm = math.sqrt(sum(float(d.double().square().sum()) for d in deltas))
            eps_fd = 1e-3 / max(step_norm, 1.0)
            unit_deltas = [d * eps_fd for d in deltas]

            with torch.no_grad():
                def _eval_scaled(sign: float) -> torch.Tensor:
                    for site, orig, du in zip(cal.sites, cal._originals, unit_deltas, strict=True):
                        site.param.copy_(orig + sign * du)
                    p_out = ex0.predict().float()
                    d_out = p_out - ex0.neutral.float()
                    p_val, o_val = _response_components(d_out, goal, mask=ex0.mask, min_scale=cfg.min_scale)
                    # Keep denominator fixed at base (matching VJP where denom is detached)
                    return torch.stack((p_val / denom, o_val / denom)).double()

                plus = _eval_scaled(+1.0)
                minus = _eval_scaled(-1.0)
                cal.restore()

            fd_dir = (plus - minus) / (2.0 * eps_fd)
            torch.testing.assert_close(fd_dir, expected_dual[:2], atol=2e-3, rtol=2e-2)
        finally:
            cleanup()

    def test_qr_normalized_outperforms_right_mul_on_ill_conditioned_up(self):
        """With kappa(up) == 1e4, qr_normalized stays well-conditioned while right_mul stalls."""
        torch.manual_seed(401)
        dim, rank = 16, 8
        # Linear single-branch model y = x + up @ (down @ x)
        down = nn.Linear(dim, rank, bias=False)
        up = nn.Linear(rank, dim, bias=False)
        for p in down.parameters():
            p.requires_grad_(False)

        # Build ill-conditioned up = U diag(s) V^T with s spanning [1.0, 1e-4]
        u_q, _ = torch.linalg.qr(torch.randn(dim, rank))
        v_q, _ = torch.linalg.qr(torch.randn(rank, rank))
        svals = torch.tensor([1.0, 0.5, 1e-2, 5e-3, 1e-3, 5e-4, 2e-4, 1e-4])
        # Construct down so the small singular directions carry strong collateral leakage!
        with torch.no_grad():
            down.weight.copy_(v_q.T @ torch.diag(1.0 / svals) @ torch.randn(rank, dim) * 0.05)
            up.weight.copy_(u_q @ torch.diag(svals) @ v_q.T)

        class _IllCondAdapter(nn.Module):
            def __init__(self, d_mod, u_mod):
                super().__init__()
                self.down = d_mod
                self.up = u_mod

            def forward(self, x):
                return x + self.up(self.down(x))

        adapter_qr = _IllCondAdapter(down, deepcopy(up))
        adapter_rm = _IllCondAdapter(down, deepcopy(up))

        gen = torch.Generator().manual_seed(402)
        xs = [torch.randn(1, 4, dim, generator=gen) for _ in range(12)]
        keep_mask = torch.zeros(dim)
        keep_mask[: dim // 2] = 1.0

        def _make_examples(adp):
            with torch.no_grad():
                curs = [adp(x) for x in xs]
            return [
                CalibrationExample(
                    group=f"g{i // 2}",
                    neutral=x,
                    target=x + (cur - x) * keep_mask.view(1, 1, -1),
                    predict=(lambda _x=x, _a=adp: _a(_x)),
                )
                for i, (x, cur) in enumerate(zip(xs, curs, strict=True))
            ]

        ex_qr = _make_examples(adapter_qr)
        ex_rm = _make_examples(adapter_rm)

        def _orth_mse(adp, exs):
            errs = []
            with torch.no_grad():
                for ex in exs:
                    diff = adp(ex.neutral) - ex.neutral
                    errs.append((diff * (1.0 - keep_mask).view(1, 1, -1)).square().mean().item())
            return sum(errs) / len(errs)

        base_orth = _orth_mse(adapter_qr, ex_qr)
        cfg_qr = CalibrationConfig(basis="qr_normalized", max_branch_op=1.0, max_rms=0.5, min_cv_improvement=0.0)
        cfg_rm = CalibrationConfig(basis="right_mul", max_branch_op=1.0, max_rms=0.5, min_cv_improvement=0.0)

        rep_qr = apply_calibration(adapter_qr, ex_qr, config=cfg_qr)
        rep_rm = apply_calibration(adapter_rm, ex_rm, config=cfg_rm)

        orth_qr = _orth_mse(adapter_qr, ex_qr)
        orth_rm = _orth_mse(adapter_rm, ex_rm)

        assert rep_qr.fallback is None
        assert rep_qr.max_branch_op_step <= cfg_qr.max_branch_op + 1e-6
        assert orth_qr < 0.35 * base_orth
        assert orth_qr < orth_rm

    def test_mask_ignores_masked_out_positions(self):
        host, adapter = _make_shared_net_host_and_adapter(dim=16, seed=501)
        try:
            base_examples = _build_linear_calibration_problem(
                host, adapter, num_groups=4, per_group=2, seed=502, shape=(1, 6, 16)
            )
            mask = torch.tensor([[[1.0], [1.0], [1.0], [1.0], [0.0], [0.0]]])

            clean_masked = [
                CalibrationExample(
                    group=ex.group,
                    neutral=ex.neutral,
                    target=ex.target,
                    predict=ex.predict,
                    mask=mask,
                )
                for ex in base_examples
            ]
            noisy_masked = []
            gen = torch.Generator().manual_seed(503)
            for ex in base_examples:
                noisy_t = ex.target.clone()
                noisy_t[:, 4:, :] += 500.0 * torch.randn(1, 2, 16, generator=gen)
                noisy_masked.append(
                    CalibrationExample(
                        group=ex.group,
                        neutral=ex.neutral,
                        target=noisy_t,
                        predict=ex.predict,
                        mask=mask,
                    )
                )

            cal1 = PairedUpCalibrator(adapter)
            rep1 = cal1.fit(clean_masked)
            d1 = [d.clone() for d in cal1._deltas]

            cal2 = PairedUpCalibrator(adapter)
            rep2 = cal2.fit(noisy_masked)
            d2 = [d.clone() for d in cal2._deltas]

            assert rep1.to_dict() == rep2.to_dict()
            for a, b in zip(d1, d2, strict=True):
                assert torch.equal(a, b)
        finally:
            adapter.close()

    def test_cv_null_fallback_on_pure_unpredictable_noise(self):
        """When held-out groups have zero cross-group generalization, CV triggers fallback='identity'."""
        torch.manual_seed(601)
        dim, rank = 16, 4

        # 8 disjoint branches where each group activates only its own branch (exact zero cross-group
        # Jacobian overlap in BOTH K0 and K1 — testing that memorization cannot pass grouped CV).
        class _DisjointBranches(nn.Module):
            def __init__(self):
                super().__init__()
                self.branches = nn.ModuleList([_Rank8SharedBranch(2, 2, rank=rank) for _ in range(8)])
                with torch.no_grad():
                    for br in self.branches:
                        br.up.weight.normal_(0.0, 0.3)

            def forward(self, x):
                chunks = x.split(2, dim=-1)
                outs = [c + br(c) for c, br in zip(chunks, self.branches, strict=True)]
                return torch.cat(outs, dim=-1)

        adapter = _DisjointBranches()
        orig_weights = [p.detach().clone() for p in adapter.parameters()]

        gen = torch.Generator().manual_seed(603)
        examples = []
        for g in range(8):
            x = torch.zeros(1, 2, dim)
            x[:, :, 2 * g : 2 * (g + 1)] = torch.randn(1, 2, 2, generator=gen)
            rand_goal = torch.zeros(1, 2, dim)
            rand_goal[:, :, 2 * g : 2 * (g + 1)] = torch.randn(1, 2, 2, generator=gen)
            examples.append(
                CalibrationExample(
                    group=f"noise_{g}",
                    neutral=x,
                    target=x + rand_goal,
                    predict=(lambda _x=x: adapter(_x)),
                )
            )

        cfg = CalibrationConfig(folds=4, min_cv_improvement=0.05)
        report = apply_calibration(adapter, examples, config=cfg)

        assert report.fallback == "identity"
        assert report.cv_relative_mse is not None
        assert report.cv_relative_mse >= 1.0 - cfg.min_cv_improvement
        assert report.rms_step == 0.0
        for before, after in zip(orig_weights, adapter.parameters(), strict=True):
            assert torch.equal(before, after)

    def test_per_branch_clamp_isolates_noisy_branch(self):
        """Clamping one runaway branch must not shrink a well-behaved sibling branch."""
        torch.manual_seed(701)
        dim, rank = 16, 8

        class _TwoBranchLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.b0 = _Rank8SharedBranch(dim, dim, rank=rank)
                self.b1 = _Rank8SharedBranch(dim, dim, rank=rank)
                for p in (self.b0.down.weight, self.b1.down.weight):
                    p.requires_grad_(False)
                with torch.no_grad():
                    # Make b0 carry large response needing a large step (> max_branch_op),
                    # while b1 carries a smaller response staying well inside max_branch_op.
                    self.b0.up.weight.normal_(0.0, 1.5)
                    self.b1.up.weight.normal_(0.0, 0.08)

            def forward(self, x):
                return x + self.b0(x) + self.b1(x)

        adapter = _TwoBranchLinear()
        # Inputs split cleanly: first 8 channels feed b0, last 8 channels feed b1
        with torch.no_grad():
            adapter.b0.down.weight[:, 8:] = 0.0
            adapter.b1.down.weight[:, :8] = 0.0

        gen = torch.Generator().manual_seed(702)
        xs = [torch.randn(1, 4, dim, generator=gen) for _ in range(12)]
        keep_mask = torch.zeros(dim)
        keep_mask[: dim // 2] = 1.0
        with torch.no_grad():
            curs = [adapter(x) for x in xs]
        examples = [
            CalibrationExample(
                group=f"g{i // 2}",
                neutral=x,
                target=x + (cur - x) * keep_mask.view(1, 1, -1),
                predict=(lambda _x=x: adapter(_x)),
            )
            for i, (x, cur) in enumerate(zip(xs, curs, strict=True))
        ]

        cfg_clamped = CalibrationConfig(
            alphas=(1.0,),
            ridges=(0.1,),
            max_branch_op=0.15,
            max_rms=10.0,
            min_cv_improvement=0.0,
        )
        cfg_loose = CalibrationConfig(
            alphas=(1.0,),
            ridges=(0.1,),
            max_branch_op=100.0,
            max_rms=10.0,
            min_cv_improvement=0.0,
        )
        cal_clamped = PairedUpCalibrator(adapter, config=cfg_clamped)
        rep_clamped = cal_clamped.fit(examples)
        cal_loose = PairedUpCalibrator(adapter, config=cfg_loose)
        rep_loose = cal_loose.fit(examples)

        assert rep_clamped.branch_clamped_count == 1
        assert rep_clamped.global_trust_multiplier == 1.0
        assert rep_clamped.max_branch_op_step <= cfg_clamped.max_branch_op + 1e-6
        assert rep_loose.branch_clamped_count == 0
        # Branch 0 was clamped strictly smaller; branch 1 was NOT shrunk!
        assert cal_clamped._deltas[0].norm().item() < cal_loose._deltas[0].norm().item()
        torch.testing.assert_close(cal_clamped._deltas[1], cal_loose._deltas[1], atol=1e-6, rtol=1e-6)

    def test_nonlinear_validation_damping_selects_intermediate_scale(self):
        """On a nonlinear host where full linear step overshoots, validation selects damped step."""
        torch.manual_seed(801)
        dim, rank = 12, 6
        adapter = _Rank8SharedBranch(dim, dim, rank=rank)
        adapter.down.weight.requires_grad_(False)
        with torch.no_grad():
            # Clean signal in channels [0:6], collateral leakage in [6:12]
            adapter.up.weight.zero_()
            adapter.up.weight[:6, :3] = torch.eye(6, 3) * 0.6
            adapter.up.weight[6:, 3:] = torch.eye(6, 3) * 0.4

        def nonlinear_host(x: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(adapter.down(x))
            lin = adapter.up(h)
            # Strong cubic nonlinearity in collateral channels when step overshoots!
            # At base (lin[6:] ~ 0.4), cubic term is small; large negative step causes overshoot!
            # Even sharper: wrap output with quadratic deviation from base up weights
            delta_u = adapter.up.weight - orig_up
            overshoot = 6.0 * delta_u.square().sum() * torch.cat(
                (torch.zeros_like(x[..., :6]), torch.ones_like(x[..., 6:])), dim=-1
            )
            return x + lin + overshoot

        orig_up = adapter.up.weight.detach().clone()

        gen = torch.Generator().manual_seed(802)
        train_xs = [torch.randn(1, 4, dim, generator=gen) for _ in range(8)]
        val_xs = [torch.randn(1, 4, dim, generator=gen) for _ in range(4)]

        keep = torch.zeros(dim)
        keep[:6] = 1.0

        def _make_exs(xs):
            with torch.no_grad():
                curs = [nonlinear_host(x) for x in xs]
            return [
                CalibrationExample(
                    group=f"g{i // 2}",
                    neutral=x,
                    target=x + (cur - x) * keep.view(1, 1, -1),
                    predict=(lambda _x=x: nonlinear_host(_x)),
                )
                for i, (x, cur) in enumerate(zip(xs, curs, strict=True))
            ]

        train_exs = _make_exs(train_xs)
        val_exs = _make_exs(val_xs)

        cfg = CalibrationConfig(
            alphas=(1.0,),
            ridges=(0.1,),
            max_branch_op=1.0,
            max_rms=0.8,
            min_cv_improvement=0.0,
            damp_candidates=(0.0, 0.25, 0.5, 0.75, 1.0),
            min_gain_ratio=0.90,
        )
        report = apply_calibration(adapter, train_exs, validation=val_exs, config=cfg)

        assert report.fallback is None
        assert 0.0 < report.damp_scale < 1.0
        assert report.validation_orth_ratio is not None and report.validation_orth_ratio < 1.0
        assert report.validation_gain_ratio is not None and report.validation_gain_ratio >= 0.90

    def test_paired_push_boosts_gain_over_paired(self):
        host, adapter_p = _make_shared_net_host_and_adapter(dim=16, seed=850)
        host2, adapter_pp = _make_shared_net_host_and_adapter(dim=16, seed=850)
        try:
            exs_p = _build_linear_calibration_problem(
                host, adapter_p, num_groups=4, per_group=2, seed=851, shape=(1, 4, 16)
            )
            exs_pp = _build_linear_calibration_problem(
                host2, adapter_pp, num_groups=4, per_group=2, seed=851, shape=(1, 4, 16)
            )
            rep_p = apply_calibration(
                adapter_p, exs_p, config=CalibrationConfig(objective="paired", min_cv_improvement=0.0)
            )
            rep_pp = apply_calibration(
                adapter_pp, exs_pp, config=CalibrationConfig(objective="paired-push", min_cv_improvement=0.0)
            )
            assert rep_p.objective == "paired" and rep_pp.objective == "paired-push"

            def _mean_parallel(exs):
                vals = []
                with torch.no_grad():
                    for ex in exs:
                        g = (ex.target - ex.neutral).reshape(-1)
                        d = (ex.predict() - ex.neutral).reshape(-1)
                        vals.append(float(d.dot(g / g.norm().clamp_min(1e-8))))
                return sum(vals) / len(vals)

            assert _mean_parallel(exs_pp) > _mean_parallel(exs_p)
        finally:
            adapter_p.close()
            adapter_pp.close()

    def test_exception_rollback_restores_weights_bit_exact(self):
        host, adapter = _make_shared_net_host_and_adapter(dim=16, seed=901)
        try:
            orig_up = [br.up.weight.detach().clone() for br in adapter.branches]
            examples = _build_linear_calibration_problem(
                host, adapter, num_groups=4, per_group=2, seed=902, shape=(1, 4, 16)
            )

            # 1. calibrated_export rolls back cleanly on exception inside with-block
            with pytest.raises(RuntimeError, match="boom inside export"):
                with calibrated_export(adapter, examples, config=CalibrationConfig(min_cv_improvement=0.0)) as rep:
                    assert isinstance(rep, CalibrationReport)
                    assert any(
                        not torch.equal(br.up.weight, orig)
                        for br, orig in zip(adapter.branches, orig_up, strict=True)
                    )
                    raise RuntimeError("boom inside export")

            for br, orig in zip(adapter.branches, orig_up, strict=True):
                assert torch.equal(br.up.weight, orig)

            # 2. apply_calibration rolls back cleanly if an error happens during predict()
            bad_examples = list(examples[:2]) + [
                CalibrationExample(
                    group="bad",
                    neutral=examples[0].neutral,
                    target=examples[0].target,
                    predict=lambda: (_ for _ in ()).throw(RuntimeError("probe boom")),
                )
            ]
            with pytest.raises(RuntimeError, match="probe boom"):
                apply_calibration(adapter, bad_examples)
            for br, orig in zip(adapter.branches, orig_up, strict=True):
                assert torch.equal(br.up.weight, orig)
        finally:
            adapter.close()

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), -float("inf")])
    def test_calibrated_adapters_keep_exact_zero_strength_off_parity(self, bad_val):
        """After calibration (and even with non-finite up weights), strength==0 is bit-exact OFF."""
        # A. SharedNetAttentionAdapter
        host, adapter = _make_shared_net_host_and_adapter(dim=16, seed=1001)
        try:
            examples = _build_linear_calibration_problem(
                host, adapter, num_groups=4, per_group=2, seed=1002, shape=(1, 4, 16)
            )
            apply_calibration(adapter, examples, config=CalibrationConfig(min_cv_improvement=0.0))

            x = torch.randn(1, 4, 16, requires_grad=True)
            with adapter.scaled(0.0):
                base_out = host(x)
                base_grad = torch.autograd.grad(base_out.sum(), x)[0]

            # Corrupt calibrated up weights with NaN/Inf and prove OFF still bypasses completely
            with torch.no_grad():
                for br in adapter.branches:
                    br.up.weight.fill_(bad_val)

            x2 = x.detach().clone().requires_grad_(True)
            with adapter.scaled(0.0):
                off_out = host(x2)
                off_grad = torch.autograd.grad(off_out.sum(), x2)[0]

            assert torch.equal(off_out, base_out) and torch.isfinite(off_out).all()
            assert torch.equal(off_grad, base_grad)
            assert all(br.up.weight.grad is None for br in adapter.branches)
        finally:
            adapter.close()

        # B. LoRANetwork (Linear + Conv1d + Conv2d)
        mhost = _MixedConvLinearHost(seed=1003)
        lora = LoRANetwork(
            mhost,
            rank=6,
            alpha=3.0,
            target_plan=[("lin", mhost.lin), ("c1", mhost.c1), ("c2", mhost.c2)],
        )
        with torch.no_grad():
            for idx, m in enumerate(lora.unet_loras):
                gen = torch.Generator().manual_seed(1010 + idx)
                m.lora_up.weight.copy_(torch.randn(m.lora_up.weight.shape, generator=gen) * 0.2)
            for m in lora.unet_loras:
                m.multiplier = 0.0
        x4 = torch.randn(1, 12, 2, 2, requires_grad=True)
        base_lora_out = mhost(x4)
        base_lora_grad = torch.autograd.grad(base_lora_out.sum(), x4)[0]

        for m in lora.unet_loras:
            m.multiplier = 1.0
        gen = torch.Generator().manual_seed(1020)
        xs = [torch.randn(1, 12, 2, 2, generator=gen) for _ in range(8)]
        with torch.no_grad():
            for m in lora.unet_loras:
                m.multiplier = 0.0
            ns = [mhost(xi) for xi in xs]
            for m in lora.unet_loras:
                m.multiplier = 1.0
            cs = [mhost(xi) for xi in xs]
        mask_c = torch.zeros(19)
        mask_c[:9] = 1.0
        lora_exs = [
            CalibrationExample(
                group=f"g{i // 2}",
                neutral=n,
                target=n + (c - n) * mask_c.view(1, -1, 1, 1),
                predict=(lambda _x=xi: mhost(_x)),
            )
            for i, (xi, n, c) in enumerate(zip(xs, ns, cs, strict=True))
        ]
        apply_calibration(lora, lora_exs, config=CalibrationConfig(min_cv_improvement=0.0))
        with torch.no_grad():
            for m in lora.unet_loras:
                m.lora_up.weight.fill_(bad_val)
                m.multiplier = 0.0

        x4b = x4.detach().clone().requires_grad_(True)
        off_lora_out = mhost(x4b)
        off_lora_grad = torch.autograd.grad(off_lora_out.sum(), x4b)[0]
        assert torch.equal(off_lora_out, base_lora_out) and torch.isfinite(off_lora_out).all()
        assert torch.equal(off_lora_grad, base_lora_grad)
        assert all(m.lora_up.weight.grad is None for m in lora.unet_loras)

    def test_inference_v2_export_round_trip_preserves_native_identity_and_zero_hooks(self, tmp_path):
        """Calibrated weights export cleanly through INFERENCE_V2 with identical spec & zero extra hooks."""
        pytest.importorskip("particlegan")
        pytest.importorskip("hypergan")
        from particle_sliders import engine
        from particle_sliders.inference import (
            INFERENCE_V2,
            InferenceBackend,
            InferenceBinding,
            export_inference,
            native_identity,
            open_inference,
        )
        from particle_sliders.joint2_game import Joint2Game
        from particle_sliders.lifecycle import Binding, SessionConfig, SliderSession
        from particle_sliders.response import ResponseCapabilities

        dim = 16
        protocol = "isolation-test-v2-v1"
        model_id = {"fixture": "toy-shared-net-host", "dim": dim}
        caps = ResponseCapabilities(
            "routed_particle_gan",
            "synthetic_vector",
            "toy_shared_net",
            "continuous_packed",
            (1, dim, 4),
            engine.PG_VERSION,
            getattr(engine, "PG_SOURCE_PROFILE", "release"),
        )

        @dataclass(frozen=True)
        class _Row:
            row: dict
            target: torch.Tensor
            neutral: torch.Tensor

        class _NativeSharedNet:
            def __init__(self, seed: int = 1101):
                self.host = _ToyHost(dim=dim, seed=seed)
                self.network = SharedNetAttentionAdapter(
                    self.host,
                    [
                        ProjectionSlice("proj1", self.host.proj1),
                        ProjectionSlice("proj2", self.host.proj2),
                    ],
                )

            def generated(self, prepared):
                x_pc = prepared.row["x"].movedim(1, -1).contiguous()
                return self.host(x_pc).movedim(-1, 1).contiguous()

            def metadata(self):
                return {"model_identity": model_id, "protocol": protocol}

            def response(self, *, strength: float = 1.0, seed: int = 0, x: torch.Tensor | None = None):
                if x is None:
                    gen = torch.Generator().manual_seed(seed)
                    x = torch.randn(1, dim, 4, generator=gen)
                with self.network.scaled(strength):
                    return self.host(x.movedim(1, -1).contiguous()).movedim(-1, 1).contiguous()

            def close(self):
                self.network.close()

        def _validate(options, spec):
            if set(options) != {"seed"}:
                raise ValueError("expected seed option")

        def _prepare(options, spec):
            native = _NativeSharedNet(seed=int(options["seed"]))
            return InferenceBinding(
                native.network,
                native_identity(native, model_identity=model_id, protocol=protocol),
                native.close,
                response=native.response,
            )

        inf_backend = InferenceBackend("isolation-toy", caps, _prepare, _validate)

        native = _NativeSharedNet(seed=1101)
        spec = inf_backend.specification(native, model_identity=model_id, protocol=protocol)

        gen = torch.Generator().manual_seed(1105)
        rows = []
        conds = []
        for _ in range(4):
            x_cp = torch.randn(1, dim, 4, generator=gen)
            with torch.no_grad(), native.network.scaled(0.0):
                n_cp = native.host(x_cp.movedim(1, -1)).movedim(-1, 1).contiguous()
            delta_cp = torch.zeros_like(n_cp)
            delta_cp[:, : dim // 2, :] = 0.5 * torch.randn(1, dim // 2, 4, generator=gen)
            t_cp = n_cp + delta_cp
            rows.append(_Row({"x": x_cp}, t_cp, n_cp))
            conds.append(pair_condition(t_cp, n_cp, channel_axis=1))
        conditions = torch.cat(conds, dim=0)

        critic = JointComparatorCritic(dim, channel_axis=1)
        game = Joint2Game(
            native,
            rows,
            critic,
            particles=native.network.particles,
            conditions=conditions,
            response_domain="continuous_packed",
            total_steps=2,
            batch_size=2,
            seed=1106,
        )
        cfg = SessionConfig("isolation-toy", "isolation-export-cohort", ema_decay=None)
        session = SliderSession(cfg, caps, Binding(game, native.close, inference=spec))
        try:
            session.train()
            with torch.no_grad():
                for idx, br in enumerate(native.network.branches):
                    g_init = torch.Generator().manual_seed(1150 + idx)
                    br.up.weight.add_(torch.randn(br.up.weight.shape, generator=g_init) * 0.25)

            examples = _build_linear_calibration_problem(
                native.host, native.network, num_groups=4, per_group=2, seed=1102, shape=(1, 4, dim)
            )
            orig_up = [br.up.weight.detach().clone() for br in native.network.branches]
            raw_packet = export_inference(session, path=tmp_path / "raw.pt")

            probe_x_cp = examples[0].neutral.movedim(-1, 1).contiguous()
            cal_path = tmp_path / "calibrated.pt"
            with calibrated_export(
                native.network, examples, config=CalibrationConfig(min_cv_improvement=0.0)
            ) as report:
                assert report.fallback is None
                with torch.no_grad():
                    expected_cal_out = native.response(strength=1.0, x=probe_x_cp)
                    expected_off_out = native.response(strength=0.0, x=probe_x_cp)
                cal_packet = export_inference(session, path=cal_path)

            # In-memory training session weights restored after calibrated_export exit
            for br, orig in zip(native.network.branches, orig_up, strict=True):
                assert torch.equal(br.up.weight, orig)

            # INFERENCE_V2 schema and native identity are identical (zero runtime hooks added)
            assert cal_packet["schema"] == INFERENCE_V2
            assert cal_packet["specification"] == raw_packet["specification"]
            assert any(
                not torch.equal(cal_packet["network"][k], raw_packet["network"][k])
                for k in cal_packet["network"]
            )

            # Re-open exported calibrated artifact through stock open_inference (no isolation code needed!)
            with open_inference(
                cal_path,
                options={"seed": 1101},
                backend=inf_backend,
                operation="response",
            ) as inf_session:
                loaded_cal = inf_session.response(strength=1.0, x=probe_x_cp)
                loaded_off = inf_session.response(strength=0.0, x=probe_x_cp)
                assert torch.equal(loaded_cal, expected_cal_out)
                assert torch.equal(loaded_off, expected_off_out)
        finally:
            session.close()

    def test_twice_run_cpu_determinism(self):
        """All three primitives must be bit-exact deterministic across repeated CPU runs."""
        def _run_once():
            gen = torch.Generator().manual_seed(1201)
            n = torch.randn(4, 12, 16, generator=gen)
            p = n + 0.4 * torch.randn(4, 12, 16, generator=gen)
            on_list = [torch.randn(4, 12, 16, generator=gen) for _ in range(3)]
            op_list = [0.75 * on + 0.25 * n + 0.4 * torch.randn(4, 12, 16, generator=gen) for on in on_list]
            cc = multi_context_adjust(n, p, on_list, op_list)
            anc = anchor_target_residuals(cc, n)

            host, adapter = _make_shared_net_host_and_adapter(dim=16, seed=1202)
            try:
                exs = _build_linear_calibration_problem(
                    host, adapter, num_groups=4, per_group=2, seed=1203, shape=(1, 4, 16)
                )
                rep = apply_calibration(adapter, exs, config=CalibrationConfig(min_cv_improvement=0.0))
                weights = [br.up.weight.detach().clone() for br in adapter.branches]
            finally:
                adapter.close()
            return cc, anc, rep.to_dict(), weights

        cc1, anc1, rep1, w1 = _run_once()
        cc2, anc2, rep2, w2 = _run_once()

        assert torch.equal(cc1, cc2)
        assert torch.equal(anc1, anc2)
        assert rep1 == rep2
        for a, b in zip(w1, w2, strict=True):
            assert torch.equal(a, b)
        assert not torch.cuda.is_initialized()
