"""CPU smoke for the shared package and the winning-formulation stamp."""
import warnings

import pytest
import torch

from particle_sliders import (
    GradRegularizer,
    GradientPenalty,
    JointPairErrorCritic,
    RoutedMLP,
    gmix_architecture,
    gmix_formulation,
    gmix_recipe,
    joint_architecture,
    joint2_architecture,
    joint_softmin_formulation,
    locked_shared_recipe,
    particle_gmix_1600_v2,
    particle_joint_1600_v1,
    particle_joint2_r16_v1,
    particlegan_locked_shared,
    winning_formulation,
)
from particle_sliders.formulation import (
    CURRENT_FORMULATION,
    CURRENT_FORMULATION_ID,
    CURRENT_FORMULATION_PROVISIONAL,
    JOINT_WINNER_GATE,
    JOINT_WINNER_SOURCE,
    JOINT2_WINNER_GATE,
    JOINT2_WINNER_SOURCE,
    WINNER_GATE,
    WINNER_SOURCE,
    particle_gmix_1600_raw,
)


def test_package_exports_the_stamp_and_regularizer():
    stamp = winning_formulation()
    assert stamp.formulation is particle_joint2_r16_v1()
    assert stamp.architecture == joint2_architecture()
    assert CURRENT_FORMULATION is particle_joint2_r16_v1
    assert stamp.architecture_id == stamp.id == "joint2"
    assert stamp.formulation_id == CURRENT_FORMULATION_ID == "particle-joint2-r16-v1"
    assert stamp.family == "particle-joint2"
    assert stamp.formulation_provisional is False
    assert CURRENT_FORMULATION_PROVISIONAL is False
    assert stamp.architecture["critic"] == "joint2"
    assert stamp.spec["critic_memory_form"] == "joint-memvis"
    assert stamp.spec["critic_pooling"] == "mean"
    assert "critic_softmin_temp" not in stamp.spec
    assert stamp.spec["critic_width"] == 128
    assert stamp.spec["critic_layers"] == 2
    assert stamp.spec["critic_position_dim"] == 64
    # Generator geometry: shared-net rank 16 / f384 over a [256, 4] bank.
    assert stamp.spec["generator"] == "shared-net"
    assert stamp.spec["adapter_rank"] == 16
    assert stamp.spec["adapter_width"] == 384
    assert (stamp.spec["parts"], stamp.spec["particle_dim"]) == (256, 4)
    assert stamp.spec["sigma"] == 0.15
    assert stamp.spec["preset"] == "unified_v20"
    assert stamp.spec["particlegan"] == "0.18.0"
    assert stamp.winner_source == JOINT2_WINNER_SOURCE
    assert "PairedFormJointComparatorCritic" in stamp.winner_source
    assert "0.1073" in stamp.winner_gate == JOINT2_WINNER_GATE
    # The new stamp never reuses the soft-min stamp's name.
    assert stamp.formulation_id != particle_joint_1600_v1().id
    # Training parameters carry over from the raw gmix record except the
    # particle bank: the win is the critic and generator architecture.
    raw = particle_gmix_1600_raw()
    for key, value in raw.parameters.items():
        if key in stamp.provenance_keys or key == "parts":
            continue
        assert stamp.spec[key] == value, key
    regularizer = stamp.regularizer()
    assert isinstance(regularizer, GradRegularizer)
    assert isinstance(regularizer, GradientPenalty)
    assert regularizer.arm == "b_cap"
    assert regularizer.lazy_k == 4
    assert isinstance(regularizer, __import__("particlegan.grad_regularizers", fromlist=["GradientPenalty"]).GradientPenalty)


def test_softmin_stamp_stays_available_for_its_checkpoints():
    from particle_sliders import JointSoftMinPairErrorCritic

    stamp = joint_softmin_formulation()
    assert stamp.formulation is particle_joint_1600_v1()
    assert stamp.architecture == joint_architecture()
    assert stamp.formulation_id == "particle-joint-1600-v1"
    assert stamp.spec["critic_softmin_temp"] == 0.5
    assert stamp.winner_source == JOINT_WINNER_SOURCE
    assert "0.1033" in stamp.winner_gate == JOINT_WINNER_GATE
    critic = stamp.critic(torch.randn(4, 128), neutrals=torch.randn(4, 128))
    assert type(critic) is JointSoftMinPairErrorCritic


def test_gmix_stamp_stays_available_for_legacy_checkpoints():
    stamp = gmix_formulation()
    assert stamp.formulation is particle_gmix_1600_raw()
    assert gmix_recipe() == gmix_architecture()
    assert stamp.architecture == gmix_architecture()
    assert stamp.architecture_id == stamp.id == "gmix"
    assert stamp.formulation_id == "particle-gmix-1600-v2-raw"
    assert stamp.family == "particle-gmix"
    assert stamp.architecture["critic"] == "gmix"
    assert stamp.winner_source == WINNER_SOURCE
    assert "pull/38" in stamp.winner_source
    assert "pull/39" in stamp.related_search
    assert "9 trained toys" in WINNER_GATE and "29 live bounds" in WINNER_GATE
    critic = stamp.critic(torch.randn(4, 6), neutrals=torch.randn(4, 6))
    assert type(critic).__name__ == "GlobalMixErrorCritic"


def test_require_locks_the_game_and_allows_model_surfaces():
    stamp = winning_formulation()
    declared = stamp.as_dict()
    declared["g_lr"] = 2e-5
    declared["adv_batch"] = 4
    stamp.require(declared)
    forked = stamp.as_dict()
    forked["aux_weights"] = dict(forked["aux_weights"], cover_weight=1.0)
    with pytest.raises(ValueError, match="drift"):
        stamp.require(forked)
    with pytest.raises(ValueError, match="incomplete"):
        stamp.require({"critic": "gmix"})
    with pytest.raises(ValueError, match="unknown"):
        stamp.require({**stamp.as_dict(), "local_mse": 1.0})


def test_builders_run_on_cpu():
    torch.manual_seed(7)
    stamp = winning_formulation()
    targets = torch.randn(4, 6)
    neutrals = torch.randn(4, 6)
    critic = stamp.critic(targets, neutrals=neutrals)
    assert isinstance(critic, JointPairErrorCritic)
    scores = critic(torch.randn(3, 6))
    assert scores.shape == (3,)
    assert torch.isfinite(scores).all()
    bridge = stamp.bridge()
    assert isinstance(bridge, RoutedMLP)
    particles = torch.randn(int(stamp.spec["parts"]), int(stamp.spec["particle_dim"]))
    out = bridge(torch.randn(2, int(stamp.spec["adapter_rank"])), particles)
    assert out.shape == (2, int(stamp.spec["adapter_rank"]))
    assert torch.isfinite(out).all()
    # joint2 fixes sigma at 0.15 at every step.
    assert stamp.noise_std_at(0, edit_rms=1.0) == 0.15
    assert stamp.noise_std_at(int(stamp.spec["noise_decay_steps"]), edit_rms=3.0) == 0.15
    legacy = gmix_formulation()
    assert legacy.noise_std_at(0, edit_rms=1.0) > legacy.noise_std_at(1600, edit_rms=1.0)
    d_loss, g_loss, vic = stamp.losses()
    real, fake = torch.ones(4), -torch.ones(4)
    assert torch.isfinite(d_loss(real, fake))
    assert torch.isfinite(g_loss(real, fake))
    assert torch.isfinite(vic(particles[: int(stamp.spec["particle_vic_batch"])]))


def test_locked_shared_stays_a_named_recipe():
    recipe = locked_shared_recipe()
    recipe.require_locked_shared()
    stamp = winning_formulation()
    assert recipe is not stamp
    assert stamp.spec["aux_weights"]["cover_weight"] == 0.0
    assert recipe.cover_weight == 1.0
    assert recipe.teacher == "faithful_guard_e"
    assert stamp.spec["vicreg_weight"] == 1.0
    assert recipe.vicreg_weight == 0.0
    assert isinstance(recipe.regularizer(), GradientPenalty)
    pg = particlegan_locked_shared()
    assert pg["stamp"].cover_weight == 1.5
    assert pg["stamp"].reg_norm == "l2"
    assert isinstance(pg["b_cap"], GradientPenalty)


def test_deprecated_import_alias_matches_and_warns():
    import sys

    sys.modules.pop("concept_slider_core", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import concept_slider_core
    assert any(issubclass(item.category, DeprecationWarning) for item in caught)
    assert concept_slider_core.winning_formulation() is winning_formulation()
    assert concept_slider_core.RoutedMLP is RoutedMLP
