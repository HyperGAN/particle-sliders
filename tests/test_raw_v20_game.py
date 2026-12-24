"""CPU test suite for zero-special-cases raw ParticleGAN unified_v20 slider game."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from particle_sliders import engine as engine_mod
from particle_sliders.raw_v20_game import (
    DEFAULT_TARGETS,
    DirectPriorAdapter,
    PlainNormlessCritic,
    RAW_V20_CHECKPOINT_SCHEMA,
    RawV20Config,
    RawV20Game,
)


@pytest.fixture(autouse=True)
def _single_thread_and_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@dataclass(frozen=True)
class ToyRow:
    x: torch.Tensor
    target: torch.Tensor
    neutral: torch.Tensor


class ToyAttentionBlock(nn.Module):
    def __init__(self, channels: int = 8) -> None:
        super().__init__()
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> tokens [B, H*W, C]
        b, c, h, w = x.shape
        tokens = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        q = self.to_q(tokens)
        k = self.to_k(tokens)
        v = self.to_v(tokens)
        out = self.to_out[0](torch.tanh(q + k + v) * 0.25)
        return out.reshape(b, h, w, c).permute(0, 3, 1, 2)


class ToyBackbone(nn.Module):
    """Frozen toy DiT-like backbone with optional Diffusers-style gradient checkpointing."""

    def __init__(self, channels: int = 8, *, checkpointing: bool = False) -> None:
        super().__init__()
        self.block0 = ToyAttentionBlock(channels)
        self.block1 = ToyAttentionBlock(channels)
        self.is_gradient_checkpointing = checkpointing
        self._gradient_checkpointing_func: Any = None
        for p in self.parameters():
            p.requires_grad_(False)

    def enable_gradient_checkpointing(self, *, gradient_checkpointing_func=None) -> None:
        self.is_gradient_checkpointing = True
        self._gradient_checkpointing_func = gradient_checkpointing_func

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for block in (self.block0, self.block1):
            if self.is_gradient_checkpointing and self._gradient_checkpointing_func is not None:
                h = h + self._gradient_checkpointing_func(block, h)
            else:
                h = h + block(h)
        return h


class ToyBackend:
    def __init__(self, model: ToyBackbone, adapter: DirectPriorAdapter) -> None:
        self.model = model
        self.network = adapter

    def metadata(self) -> dict[str, Any]:
        return {"family": "toy-raw-v20-backbone", "targets": list(self.network.target_names)}

    def generated(self, prepared: ToyRow) -> torch.Tensor:
        return self.model(prepared.x)


class LazyToyProvider:
    def __init__(self, rows: list[ToyRow]) -> None:
        self._rows = list(rows)
        self.response_shape = tuple(rows[0].target.shape)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> ToyRow:
        return self._rows[index]

    def identity(self) -> dict[str, Any]:
        return {"provider": "lazy-toy-rows-v1", "count": len(self._rows)}


def _make_toy_rows(model: ToyBackbone, *, count: int = 6, channels: int = 8, side: int = 4) -> list[ToyRow]:
    rng = torch.Generator().manual_seed(42)
    rows: list[ToyRow] = []
    with torch.no_grad():
        for i in range(count):
            x = torch.randn((1, channels, side, side), generator=rng)
            neutral = model(x)
            target = neutral + 0.25 * torch.sin(neutral) + 0.1 * ((i % 2) * 2 - 1)
            rows.append(ToyRow(x=x, target=target, neutral=neutral))
    return rows


def _build_fixture(
    *,
    prior_kind: str = "particles",
    num_particles: int = 256,
    z_dim: int = 4,
    sigma_rel: float = 0.0,
    critic_kind: str = "conv",
    critic_width: int = 32,
    mlp_width: int = 32,
    rank: int = 4,
    channels: int = 8,
    side: int = 4,
    noise_sigma: float = 0.0,
    checkpointing: bool = False,
    lazy_rows: bool = False,
    seed: int = 0,
    preset: str | None = None,
    boundary_mode: str | None = None,
) -> tuple[ToyBackbone, DirectPriorAdapter, RawV20Game, list[ToyRow]]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(777)
        model = ToyBackbone(channels=channels, checkpointing=checkpointing)
        rows = _make_toy_rows(model, count=6, channels=channels, side=side)
    cfg_kwargs: dict[str, Any] = dict(
        prior_kind=prior_kind,
        num_particles=num_particles,
        z_dim=z_dim,
        sigma_rel=sigma_rel,
        standardize=True,
        prior_reg=0.0 if prior_kind == "none" else 0.02,
        rank=rank,
        alpha=float(rank) * 0.5,
        mlp_width=mlp_width,
        critic_kind=critic_kind,
        critic_width=critic_width,
        batch_size=2,
        total_steps=2048,
        lr=0.014,
        d_lr_mult=1.5,
        prior_lr_mult=2.9,
        noise_sigma=noise_sigma,
        training_precision="bf16_channels_last",
        seed=seed,
    )
    if preset is not None:
        cfg_kwargs["preset"] = preset
    config = RawV20Config(**cfg_kwargs)
    adapter = DirectPriorAdapter.from_config(model, config)
    backend = ToyBackend(model, adapter)
    row_source: Any = LazyToyProvider(rows) if lazy_rows else rows
    game = RawV20Game(backend, row_source, adapter, config, boundary_mode=boundary_mode)
    return model, adapter, game, rows


@pytest.mark.parametrize(
    "case_name,kwargs",
    [
        ("particles_256_z4_conv", dict(prior_kind="particles", num_particles=256, z_dim=4, sigma_rel=0.0, critic_kind="conv")),
        ("particles_256_z4_mlp", dict(prior_kind="particles", num_particles=256, z_dim=4, sigma_rel=0.0, critic_kind="mlp")),
        ("particles_2048_z32", dict(prior_kind="particles", num_particles=2048, z_dim=32, sigma_rel=0.0, critic_kind="conv")),
        ("mog_400_z4", dict(prior_kind="mog", num_particles=400, z_dim=4, sigma_rel=0.025, critic_kind="conv")),
        ("mog_2048_z32", dict(prior_kind="mog", num_particles=2048, z_dim=32, sigma_rel=0.025, critic_kind="conv")),
        ("none_zero_dims", dict(prior_kind="none", num_particles=0, z_dim=0, sigma_rel=0.0, critic_kind="conv")),
        ("none_default_dims", dict(prior_kind="none", num_particles=256, z_dim=4, sigma_rel=0.0, critic_kind="conv")),
        ("particles_noise_ablation", dict(prior_kind="particles", num_particles=256, z_dim=4, sigma_rel=0.0, noise_sigma=0.15, lazy_rows=True)),
    ],
)
def test_raw_v20_configs_step_zero_softmax_and_sparse_updates(monkeypatch, case_name, kwargs):
    import particlegan as pg

    model, adapter, game, _rows = _build_fixture(**kwargs)
    try:
        # Verify zero router, zero spectral norm, zero batch/layer/group norm, zero antisymmetry.
        assert not any("router" in name for name, _ in adapter.named_modules())
        assert not any("router" in name for name, _ in adapter.named_parameters())
        assert game.critic.score_bound == 0
        norm_types = (
            nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
            nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
        )
        for mod in game.critic.modules():
            assert not isinstance(mod, norm_types)
            assert not hasattr(mod, "weight_orig")
            assert not hasattr(mod, "spectral_sigma")

        # Verify native ParticlePrior / MoGParticlePrior / None.
        if kwargs["prior_kind"] == "particles":
            assert isinstance(game.prior, pg.ParticlePrior)
        elif kwargs["prior_kind"] == "mog":
            assert isinstance(game.prior, pg.MoGParticlePrior)
            assert float(game.prior.sigma.item()) > 0.0
        else:
            assert game.prior is None

        # Forbid ANY softmax call during training and evaluation.
        def forbid_softmax(*_args, **_kw):
            raise AssertionError("softmax is strictly forbidden in RawV20Game")

        monkeypatch.setattr(torch, "softmax", forbid_softmax)
        monkeypatch.setattr(torch.nn.functional, "softmax", forbid_softmax)
        monkeypatch.setattr(torch.Tensor, "softmax", forbid_softmax)

        # Spy on sparse sampled rows passed to opt_g.set_sampled_rows.
        sampled_bindings: list[torch.Tensor] = []
        if game.prior is not None:
            orig_bind = game.opt_g.set_sampled_rows

            def spy_bind(bank, ids):
                assert bank is game.prior.z
                sampled_bindings.append(ids.detach().cpu().clone())
                return orig_bind(bank, ids)

            monkeypatch.setattr(game.opt_g, "set_sampled_rows", spy_bind)

        # Spy on critic calls: cond must NEVER be packed [target, neutral] and must match neutral shape.
        seen_conds: list[torch.Tensor] = []
        seen_adv_conds: list[torch.Tensor] = []

        def spy_cond(_m, args):
            c = args[1].detach().clone()
            seen_conds.append(c)
            if not getattr(game.opt_d.record, "_in_penalty", False):
                seen_adv_conds.append(c)

        hook = game.critic.register_forward_pre_hook(spy_cond)
        try:
            z_before = game.prior.z.detach().clone() if game.prior is not None else None
            m1 = game.step()
            m2 = game.step()
        finally:
            hook.remove()

        assert m1["step"] == 1 and m2["step"] == 2
        for m in (m1, m2):
            for key in ("g_loss", "g_adv", "d_loss", "d_adv", "d_pen", "prior_regularization"):
                assert isinstance(m[key], float) and m[key] == m[key] and abs(m[key]) != float("inf")
        assert seen_conds and all(c.shape[1:] == (8, 4, 4) for c in seen_conds)
        assert len(seen_adv_conds) == 8 and all(c.shape == (2, 8, 4, 4) for c in seen_adv_conds)

        if game.prior is not None:
            assert len(sampled_bindings) == 2
            for binding in sampled_bindings:
                assert binding.shape == (2,)
                assert binding.numel() < len(game.prior.z)
            # Only the union of sampled rows across steps 1 & 2 should have moved in prior.z!
            touched = set(sampled_bindings[0].tolist()) | set(sampled_bindings[1].tolist())
            changed_rows = set(((game.prior.z.detach() - z_before).abs().sum(dim=1) > 0).nonzero().squeeze(-1).tolist())
            assert changed_rows.issubset(touched)
            assert len(changed_rows) >= 1

        # Verify evaluation under zero softmax too.
        eval_out = game.evaluate(0, scale=1.0)
        assert eval_out.shape == (1, 8, 4, 4) and torch.isfinite(eval_out).all()
    finally:
        adapter.close()


@pytest.mark.parametrize("preset", ["unified_v22", "unified_v21", "unified_v20"])
def test_hooks_has_cont_cond_law245_and_constant_lr_across_2048(preset: str):
    if preset == "unified_v22":
        from particlegan._unified_v22.critic import _lookup_t1c_capture_parts
    elif preset == "unified_v21":
        from particlegan._unified_v21.critic import _lookup_t1c_capture_parts
    else:
        from particlegan._unified_v20.critic import _lookup_t1c_capture_parts

    model, adapter, game, rows = _build_fixture(
        prior_kind="particles",
        num_particles=256,
        z_dim=4,
        critic_kind="conv",
        critic_width=128,
        channels=8,
        side=8,
        preset=preset,
    )
    try:
        assert game.recipe.effective_critic_formulation == preset
        assert game.recipe.optimizer_family == f"{preset}_equil"
        expected_bm = "strict" if preset == engine_mod.DEFAULT_PRESET else "upstream_settlement"
        assert game.engine.boundary_mode == expected_bm

        # Law 4 / spatial capacity ramp recognized for width-128 Conv2d critic.
        assert game.opt_d.record._critic_spatial_cap == pytest.approx(1.0)
        # Law 5 FP32 readout guard attached to critic readout Linear(width, 1).
        assert any(type(m.forward).__name__ == "_FP32ReadoutForward" for m in game.critic.modules())

        # Capture has_cont_cond=True on all adversarial D and G critic forwards (excluding penalty probes).
        captured_cont_flags: list[bool] = []

        def inspect_out(_mod, _inp, output):
            if getattr(game.opt_d.record, "_in_penalty", False):
                return
            parts = _lookup_t1c_capture_parts(output)
            if parts is not None:
                captured_cont_flags.append(bool(parts[3]))

        handle = game.critic.register_forward_hook(inspect_out)
        try:
            metrics = game.step()
            metrics2 = game.step()
        finally:
            handle.remove()

        assert len(captured_cont_flags) == 8 and all(captured_cont_flags), (
            f"{preset} GAN loss must see has_cont_cond=True on every D/G pass"
        )
        for m in (metrics, metrics2):
            assert f"{preset}_ell" in m
            assert f"{preset}_step_scale" in m
            assert f"{preset}_cond_strata" in m
        if preset in ("unified_v21", "unified_v22"):
            assert hasattr(game.opt_d.record, "p_mem")
            assert hasattr(game.opt_d.record, "ema_rt")
            assert 0.0 <= float(game.opt_d.record.p_mem) <= 1.0
            assert -1.0 <= float(game.opt_d.record.ema_rt) <= 1.0

        # PlainNormlessCritic must reject packed 2*C [target, neutral] conditioning!
        x = rows[0].target.repeat(2, 1, 1, 1)
        bad_packed = torch.cat((rows[0].target, rows[0].neutral), dim=1).repeat(2, 1, 1, 1)
        with pytest.raises(ValueError, match="neutral velocity"):
            game.critic(x, bad_packed)

        # Verify constant LR across full 0..2048 overtraining horizon.
        assert game.recipe.lr_floor == 1.0
        assert game.recipe.resolved_network_lr_floor == 1.0
        assert game.recipe.reg_coeff_end is None
        assert game.recipe.ema_decay == 0.0
        initial_lrs = [[g["lr"] for g in opt.param_groups] for opt in (game.opt_g, game.opt_d)]
        for step in (0, 64, 128, 256, 448, 768, 1024, 1536, 2048):
            engine_mod.scale_learning_rates(
                step, game.recipe, (game.opt_g, game.opt_d), game.engine.base_lrs, game.prior
            )
            current_lrs = [[g["lr"] for g in opt.param_groups] for opt in (game.opt_g, game.opt_d)]
            assert current_lrs == initial_lrs
    finally:
        adapter.close()


def test_raw_v20_preset_validation_strict_boundary_and_cross_preset_checkpoint_rejection(tmp_path: Path):
    assert RawV20Config().preset == engine_mod.DEFAULT_PRESET == "unified_v22"
    with pytest.raises(ValueError, match="preset"):
        RawV20Config(preset="unified_v99")

    # Explicit strict boundary_mode must still reject non-default preset unified_v20.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(777)
        model = ToyBackbone(channels=8)
        rows = _make_toy_rows(model, count=4, channels=8, side=4)
    v20_cfg = RawV20Config(preset="unified_v20", num_particles=32, z_dim=4, rank=4, alpha=2.0, mlp_width=16, critic_width=16, total_steps=8)
    adapter = DirectPriorAdapter.from_config(model, v20_cfg)
    try:
        with pytest.raises(ValueError, match="strict boundary_mode"):
            RawV20Game(ToyBackend(model, adapter), rows, adapter, v20_cfg, boundary_mode="strict")
    finally:
        adapter.close()

    # Cross-preset checkpoint loading must fail closed.
    _m22, a22, g22, _r22 = _build_fixture(preset="unified_v22", num_particles=32, z_dim=4, seed=11)
    _m20, a20, g20, _r20 = _build_fixture(preset="unified_v20", num_particles=32, z_dim=4, seed=11)
    try:
        g22.step()
        ckpt = tmp_path / "v22_raw.safetensors"
        g22.export_raw_checkpoint(ckpt)
        with pytest.raises(ValueError, match="config differs"):
            g20.load_raw_checkpoint(ckpt)
    finally:
        a22.close()
        a20.close()


def test_connectivity_check_runs_only_on_step_zero(monkeypatch):
    model, adapter, game, _rows = _build_fixture(prior_kind="particles", num_particles=64, z_dim=4)
    try:
        connectivity_calls = 0
        orig_autograd_grad = torch.autograd.grad

        def spy_grad(outputs, inputs, *args, **kwargs):
            nonlocal connectivity_calls
            if kwargs.get("allow_unused") is True and kwargs.get("retain_graph") is True:
                connectivity_calls += 1
            return orig_autograd_grad(outputs, inputs, *args, **kwargs)

        monkeypatch.setattr(torch.autograd, "grad", spy_grad)
        game.step()
        assert connectivity_calls == 1
        game.step()
        game.step()
        assert connectivity_calls == 1
    finally:
        adapter.close()


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("prior_kind,sigma_rel", [("particles", 0.0), ("mog", 0.025)])
def test_nonzero_adversarial_gradients_reach_all_components_by_step_1(monkeypatch, checkpointing, prior_kind, sigma_rel):
    model, adapter, game, _rows = _build_fixture(
        prior_kind=prior_kind,
        num_particles=64,
        z_dim=4,
        sigma_rel=sigma_rel,
        checkpointing=checkpointing,
    )
    try:
        # Step 0: up starts at zero -> up receives non-zero adversarial grad and becomes non-zero.
        game.step()
        assert any(torch.count_nonzero(b.up.weight) > 0 for b in adapter.branches)

        # Step 1 (second step): capture purely adversarial gradients BEFORE prior spread aux runs!
        adv_grads: dict[str, torch.Tensor] = {}
        orig_bwp = game.opt_g.backward_with_protected

        def spy_bwp(adv_loss, aux_loss=None):
            # Probe pure adversarial gradients without touching live graph by calling orig after.
            # Actually compute pure adv grads cleanly on a retained pass via autograd.grad:
            params = [
                ("up", adapter.branches[0].up.weight),
                ("down", adapter.branches[0].down.weight),
                ("shared_mlp", adapter.shared_mlp.net[0].weight),
                ("prior_z", adapter.prior.z),
            ]
            grads = torch.autograd.grad(
                adv_loss,
                [p for _, p in params],
                retain_graph=True,
                allow_unused=True,
            )
            for (name, _), g in zip(params, grads):
                assert g is not None, f"Missing adversarial gradient for {name}"
                adv_grads[name] = g.detach().clone()
            return orig_bwp(adv_loss, aux_loss)

        monkeypatch.setattr(game.opt_g, "backward_with_protected", spy_bwp)
        m2 = game.step()
        idx = m2["sampled_prior_indices"]
        assert idx is not None and len(idx) == 2

        assert adv_grads["up"].abs().max().item() > 0.0
        assert adv_grads["down"].abs().max().item() > 0.0
        assert adv_grads["shared_mlp"].abs().max().item() > 0.0
        # Sampled prior rows MUST receive strictly non-zero adversarial gradient!
        for row_i in idx:
            assert adv_grads["prior_z"][row_i].abs().max().item() > 0.0
        if prior_kind == "particles":
            # For non-standardized ParticlePrior, unsampled rows must have zero adversarial grad.
            unsampled = [r for r in range(len(adapter.prior.z)) if r not in set(idx)]
            assert adv_grads["prior_z"][unsampled].abs().max().item() == 0.0
    finally:
        adapter.close()


@pytest.mark.parametrize(
    "prior_kind,num_particles,z_dim,sigma_rel",
    [
        ("particles", 128, 4, 0.0),
        ("mog", 128, 8, 0.025),
        ("none", 0, 0, 0.0),
    ],
)
def test_medoid_scales_and_exact_raw_and_full_checkpoint_roundtrip(
    tmp_path: Path, prior_kind: str, num_particles: int, z_dim: int, sigma_rel: float
):
    model, adapter, game, rows = _build_fixture(
        prior_kind=prior_kind,
        num_particles=num_particles,
        z_dim=z_dim,
        sigma_rel=sigma_rel,
        seed=5,
    )
    try:
        game.step()
        game.step()

        # Check medoid is strictly on-support and matches nearest mean to centroid.
        if prior_kind != "none":
            medoid_idx = game.compute_medoid_index()
            medoid_z = game.compute_medoid_z()
            assert medoid_idx is not None and medoid_z is not None
            assert medoid_z.shape == (1, z_dim)
            torch.testing.assert_close(medoid_z, game.get_particle_z(medoid_idx), rtol=0, atol=0)
            p0 = game.get_particle_z(0)
            p1 = game.get_particle_z(1)
            assert p0 is not None and p1 is not None and not torch.equal(p0, p1)
        else:
            assert game.compute_medoid_index() is None
            assert game.compute_medoid_z() is None
            assert game.get_particle_z(0) is None

        # Verify scale=0.0 equals exact frozen base model, and scale=-1.0 works cleanly.
        out_zero = game.evaluate(0, scale=0.0)
        torch.testing.assert_close(out_zero, rows[0].neutral, rtol=0, atol=0)
        out_pos = game.evaluate(0, scale=1.0)
        out_neg = game.evaluate(0, scale=-1.0)
        assert not torch.allclose(out_pos, out_zero)
        assert not torch.allclose(out_neg, out_pos)

        # Save RAW (.safetensors) and FULL (.pt) checkpoints.
        raw_path = tmp_path / f"RAW_{prior_kind}.safetensors"
        full_path = tmp_path / f"FULL_{prior_kind}.pt"
        raw_receipt = game.export_raw_checkpoint(raw_path, metadata={"tag": "unit-test"})
        full_receipt = game.save_full_checkpoint(full_path)
        assert raw_receipt["step"] == 2 and len(raw_receipt["sha256"]) == 64
        assert full_receipt["step"] == 2 and len(full_receipt["sha256"]) == 64
        if prior_kind == "mog":
            assert raw_receipt["prior_sigma"] is not None and raw_receipt["prior_sigma"] > 0.0

        # Advance original game by 1 more step for exact resume reference.
        expected_step3 = game.step()
        expected_state3 = game.engine.state_dict()

        # 1) Reload RAW into a fresh model via DirectPriorAdapter.from_raw_checkpoint.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(777)
            fresh_model = ToyBackbone(channels=8)
        loaded_adapter, loaded_meta = DirectPriorAdapter.from_raw_checkpoint(fresh_model, raw_path)
        try:
            assert loaded_meta["schema"] == RAW_V20_CHECKPOINT_SCHEMA
            assert loaded_meta["completed_steps"] == 2
            assert loaded_meta["extra_metadata"] == {"tag": "unit-test"}
            # Medoid latent is auto-activated on load; forward must match out_pos bit-identically!
            with torch.no_grad(), loaded_adapter.scaled(1.0):
                reloaded_out = fresh_model(rows[0].x)
            torch.testing.assert_close(reloaded_out, out_pos, rtol=0, atol=0)
            if prior_kind != "none":
                torch.testing.assert_close(
                    loaded_adapter.compute_medoid_z(),
                    medoid_z,
                    rtol=0,
                    atol=0,
                )
        finally:
            loaded_adapter.close()

        # 2) Reload FULL into a fresh RawV20Game and verify bit-identical step 3!
        _m2, adapter2, game2, _r2 = _build_fixture(
            prior_kind=prior_kind,
            num_particles=num_particles,
            z_dim=z_dim,
            sigma_rel=sigma_rel,
            seed=5,
        )
        try:
            game2.load_full_checkpoint(full_path)
            assert game2.completed_steps == 2
            actual_step3 = game2.step()
            assert actual_step3 == expected_step3
            actual_state3 = game2.engine.state_dict()
            for key in ("completed_steps", "network", "critic", "prior"):
                left, right = actual_state3[key], expected_state3[key]
                if isinstance(left, dict):
                    assert left.keys() == right.keys()
                    for k in left:
                        if isinstance(left[k], torch.Tensor):
                            assert torch.equal(left[k], right[k])
                        else:
                            assert left[k] == right[k]
                else:
                    assert left == right
        finally:
            adapter2.close()
    finally:
        adapter.close()


def test_config_roundtrip_validation_and_non_antisymmetric_single_pass_critic(tmp_path: Path):
    cfg = RawV20Config(prior_kind="mog", num_particles=400, z_dim=32, sigma_rel=0.025, critic_kind="conv")
    assert RawV20Config.from_dict(cfg.to_dict()) == cfg

    with pytest.raises(ValueError, match="sigma_rel"):
        RawV20Config(prior_kind="mog", sigma_rel=0.0)
    with pytest.raises(ValueError, match="noise_sigma"):
        RawV20Config(noise_sigma=-0.1)
    with pytest.raises(ValueError, match="prior_kind"):
        RawV20Config(prior_kind="softmax")

    # PlainNormlessCritic must NOT antisymmetrize: single pass on (x, cond), nonzero when x == cond.
    for kind in ("conv", "mlp"):
        torch.manual_seed(11)
        critic = PlainNormlessCritic(8, kind=kind, width=32)
        x = torch.randn(2, 8, 4, 4)
        out_same = critic(x, x)
        assert out_same.shape == (2, 1)
        assert out_same.abs().max().item() > 0.0

    # Verify DirectPriorAdapter.using(scale, None) under prior_kind="none" and RawV20Game.load_raw_checkpoint().
    model, adapter, game, rows = _build_fixture(prior_kind="none", num_particles=0, z_dim=0, seed=9)
    try:
        game.step()
        raw_path = tmp_path / "none_raw.safetensors"
        game.export_raw_checkpoint(raw_path)
        expected = game.evaluate(0, scale=1.0)
        with torch.no_grad(), adapter.using(scale=1.0, z=None):
            direct_out = model(rows[0].x)
        torch.testing.assert_close(direct_out, expected, rtol=0, atol=0)

        _m2, adapter2, game2, _r2 = _build_fixture(prior_kind="none", num_particles=0, z_dim=0, seed=9)
        try:
            meta = game2.load_raw_checkpoint(raw_path)
            assert meta["completed_steps"] == 1
            torch.testing.assert_close(game2.evaluate(0, scale=1.0), expected, rtol=0, atol=0)
        finally:
            adapter2.close()
    finally:
        adapter.close()


def test_bf16_frozen_backbone_with_fp32_direct_prior_adapter():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(321)
        model = ToyBackbone(channels=8, checkpointing=True).to(dtype=torch.bfloat16)
        rows = []
        rng = torch.Generator().manual_seed(99)
        with torch.no_grad():
            for i in range(4):
                x = torch.randn((1, 8, 4, 4), generator=rng, dtype=torch.bfloat16)
                neutral = model(x).float()
                target = neutral + 0.2 * torch.cos(neutral)
                rows.append(ToyRow(x=x, target=target, neutral=neutral))

    config = RawV20Config(
        prior_kind="mog",
        num_particles=64,
        z_dim=4,
        sigma_rel=0.025,
        rank=4,
        alpha=2.0,
        mlp_width=32,
        critic_kind="conv",
        critic_width=32,
        batch_size=2,
        total_steps=16,
        seed=3,
    )
    adapter = DirectPriorAdapter.from_config(model, config)
    try:
        assert all(p.dtype == torch.float32 for p in adapter.parameters())
        backend = ToyBackend(model, adapter)
        game = RawV20Game(backend, rows, adapter, config)
        m1 = game.step()
        m2 = game.step()
        assert m1["step"] == 1 and m2["step"] == 2
        assert all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in adapter.parameters())
        out = game.evaluate(0, scale=1.0)
        assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    finally:
        adapter.close()


def test_raw_v20_game_is_exported_by_core_build_strict_boundary():
    import ast
    import importlib.util
    from pathlib import Path
    from setuptools import Distribution

    core_root = Path(__file__).resolve().parents[1] / "packages" / "particle-sliders-core"
    spec = importlib.util.spec_from_file_location("_core_build_test", core_root / "_core_build.py")
    assert spec is not None and spec.loader is not None
    core_build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core_build)

    assert "raw_v20_game" in core_build.CORE_MODULES

    # Exercise the actual CoreBuildPy strict package-module filter used by PEP 660 editable installs.
    dist = Distribution({
        "name": "particle-sliders-core",
        "packages": ["particle_sliders"],
        "script_name": str(core_root / "setup.py"),
    })
    cmd = core_build.CoreBuildPy(dist)
    cmd.finalize_options()
    found = cmd.find_package_modules("particle_sliders", str(core_root / "src" / "particle_sliders"))
    exported_names = {mod_name for _pkg, mod_name, _file in found}
    assert "raw_v20_game" in exported_names
    assert "engine" in exported_names
    assert "joint2_game" in exported_names

    # Verify every relative import inside raw_v20_game.py resolves to a packaged CORE_MODULES entry.
    src_dir = core_root / "src" / "particle_sliders"
    tree = ast.parse((src_dir / "raw_v20_game.py").read_text(encoding="utf-8"), "raw_v20_game.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            top = node.module.split(".")[0]
            assert top in core_build.CORE_MODULES, f"raw_v20_game.py:{node.lineno} imports unpackaged module {top!r}"
