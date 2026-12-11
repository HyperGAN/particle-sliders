"""Native particle-joint2-r16-v1 profile: shared-net generator, joint2 / joint-memvis critics.

Includes a short CPU toy training run through the stock ParticleGAN
engine. Few-step GAN losses need not decrease; the run must be finite
and round-trip FULL and RAW exactly.
"""
from dataclasses import dataclass
from importlib.metadata import version

import pytest
import torch
from torch import nn

from particle_sliders.anima_v2 import PairedFormCritic
from particle_sliders.joint2 import (
    PROFILE, PRESET, SIGMA, RESPONSE_SCALE, JointComparatorCritic, JointMemVisCritic,
    SharedNetBranch, SharedNetProjection, critic as joint_critic, geometry, initialize_fresh,
    pair_condition, parameter_count, shared_net, shared_particles,
)
from particle_sliders.joint2_game import Joint2Game


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_geometry_is_the_handoff_recipe():
    g = geometry()
    assert g["formulation"] == PROFILE == "particle-joint2-r16-v1"
    assert (g["generator"], g["rank"], g["net_width"], g["shared_net"]) == ("shared-net", 16, 384, True)
    assert (g["particles"], g["particle_dim"]) == (256, 4)
    assert (g["critic"], g["pooling"], g["antisymmetric"]) == ("joint2", "mean", True)
    assert (g["critic_width"], g["hidden_layers"], g["spectral_norm"]) == (128, 2, "fixed-stateless")
    assert (g["preset"], g["sigma"], g["response_scale"]) == ("unified_v17", .15, 1.)
    m = geometry("joint-memvis")
    assert (m["critic"], m["pooling"], m["antisymmetric"]) == ("joint-memvis", "mean", False)
    with pytest.raises(ValueError):
        geometry("joint-softmin")


@pytest.mark.parametrize("shape, axis", [((3, 4), 1), ((3, 2, 4), -1), ((3, 4, 2, 3), 1), ((3, 2, 3, 4), -1)])
def test_native_comparator_zero_swap_and_layout(shape, axis):
    critic = JointComparatorCritic(4, channel_axis=axis)
    target, neutral, response = [torch.randn(shape) for _ in range(3)]
    cond = pair_condition(target, neutral, channel_axis=axis)
    # Exactly zero when the candidate is the target.
    assert torch.equal(critic(torch.zeros(shape), cond), torch.zeros(shape[0]))
    def j(a, b):
        sites = torch.cat((a, b, neutral), dim=axis).movedim(axis, -1)
        return critic.enc(sites).flatten(1).mean(1)
    candidate = target + response
    torch.testing.assert_close(critic(response, cond), 0.5 * (j(candidate, target) - j(target, candidate)), rtol=0, atol=0)
    # Pair swap: the candidate becomes the target and vice versa.
    swapped = critic(target - candidate, pair_condition(candidate, neutral, channel_axis=axis))
    torch.testing.assert_close(swapped, -critic(response, cond), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="Packed"):
        critic(response, cond[:, :-1])


def test_native_memvis_scores_memory_positions_in_one_mean():
    critic = joint_critic(4, memory=True)
    assert isinstance(critic, JointMemVisCritic)
    # 12 response + 12 memory positions, as in the toy.
    target, neutral, response = [torch.randn(2, 4, 24) for _ in range(3)]
    cond = pair_condition(target, neutral)
    sites = torch.cat((target + response, target, neutral), dim=1).movedim(1, -1)
    per_position = critic.enc(sites).squeeze(-1)
    assert per_position.shape == (2, 24)
    torch.testing.assert_close(critic(response, cond), per_position.mean(1), rtol=0, atol=0)
    moved = response.clone()
    moved[..., 12:] += 1.0
    assert not torch.allclose(critic(moved, cond), critic(response, cond))
    assert critic(torch.zeros_like(response), cond).abs().min() > 0  # single pass: no constructed zero


def test_comparator_is_not_the_legacy_scalar_difference():
    torch.manual_seed(3)
    critic = JointComparatorCritic(4)
    legacy = PairedFormCritic(4)
    assert critic.enc[0].in_features == 12 and legacy.enc[0].in_features == 8
    assert not any(hasattr(m, "weight_orig") for m in critic.enc)


def test_shared_net_generator_geometry_and_ownership():
    torch.manual_seed(5)
    net = shared_net()
    bank = shared_particles()
    branches = nn.ModuleList([SharedNetBranch(6, 5, net), SharedNetBranch(3, 7, net)])
    assert all(b.net is net for b in branches)
    assert all(b.down.out_features == 16 and b.up.in_features == 16 for b in branches)
    assert all(torch.count_nonzero(b.up.weight) == 0 for b in branches)
    assert net.net[0].in_features == 20 and net.net[0].out_features == 384
    assert bank.shape == (256, 4)
    # The net is not registered on branches: one copy, owned by the adapter.
    assert not any("net" in name for name, _ in branches.named_parameters())
    owner = nn.Module()
    owner.branches, owner.net, owner.particles = branches, net, bank
    total = sum(p.numel() for p in owner.parameters())
    assert total == parameter_count([(6, 5), (3, 7)])
    with pytest.raises(ValueError, match="shared mixing net"):
        SharedNetBranch(3, 3, nn.Linear(2, 2))


def test_projection_attaches_and_routes_through_the_shared_net():
    host = nn.Linear(5, 8)
    x = torch.randn(3, 5)
    output = host(x)
    net, bank = shared_net(), shared_particles()
    branch = SharedNetProjection("attention.to_q", host, bank, net)
    branch.multiplier = .75
    with torch.no_grad():
        branch.up.weight.fill_(.125)
    h = branch.down(x)
    w = (branch.router(h) @ bank.T / 2).softmax(-1)
    expected = output + .75 * .5 * branch.up(net(h, w @ bank))
    torch.testing.assert_close(host(x), expected)


class Slider(nn.Module):
    def __init__(self):
        super().__init__()
        self.particles = shared_particles()
        self.net = shared_net()
        self.branches = nn.ModuleList([SharedNetBranch(4, 4, self.net) for _ in range(2)])

    def forward(self, x):
        return sum(branch(x, self.particles) for branch in self.branches)


@dataclass(frozen=True)
class Row:
    row: dict
    target: torch.Tensor
    neutral: torch.Tensor


class Backend:
    def __init__(self):
        self.network = Slider()

    def metadata(self):
        return {"format": PROFILE, "geometry": geometry()}

    def generated(self, row):
        delta = self.network(row.row['x'].movedim(1, -1)).movedim(-1, 1)
        return row.neutral + delta


def fixture(*, memory=False, critic=None, **options):
    if version("particlegan") != "0.18.0":
        pytest.skip("The joint2 profile uses ParticleGAN 0.18.0")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        backend = Backend()
        critic = critic if critic is not None else joint_critic(4, memory=memory)
        receipt = initialize_fresh(backend.network, critic, seed=71, cohort_id="test",
                                   source_identity={"id": "toy"}, particles=backend.network.particles)
        x = torch.randn(6, 4, 2, 2)
        targets = x + .2 * x.sin() + .3
        rows = [Row({"x": a}, t, a) for a, t in zip(x.split(1), targets.split(1))]
        game = Joint2Game(backend, rows, critic, conditions=pair_condition(targets, x),
                          particles=backend.network.particles, seed=1, batch_size=2, total_steps=12,
                          recipe_overrides={"lr": .00075, "d_lr_mult": 12., "prior_lr_mult": 40.}, **options)
    return game, receipt


@pytest.mark.parametrize("memory", [False, True])
def test_toy_training_run_full_and_raw_roundtrip(tmp_path, memory):
    game, init = fixture(memory=memory)
    assert init["formulation"] == PROFILE
    assert game.signature["formulation"] == geometry("joint-memvis" if memory else "joint2")
    assert game.signature["sigma"] == SIGMA and game.signature["response_scale"] == RESPONSE_SCALE
    before = [p.detach().clone() for p in game.network.parameters()]
    history = [game.step() for _ in range(8)]
    for metrics in history:
        for key, value in metrics.items():
            if isinstance(value, float):
                assert value == value and abs(value) != float("inf"), key
    after = list(game.network.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    assert any(torch.count_nonzero(b.up.weight) for b in game.network.branches)
    expected = game.backend.generated(game.rows[0]).detach()
    full, raw = tmp_path / "FULL.pt", tmp_path / "RAW.pt"
    torch.save(game.state_dict(), full)
    torch.save(game.export_state_dict(), raw)
    inference, _ = fixture(memory=memory)
    inference.load_export_state_dict(torch.load(raw, weights_only=False))
    torch.testing.assert_close(inference.backend.generated(game.rows[0]), expected, rtol=0, atol=0)
    resumed, _ = fixture(memory=memory)
    resumed.load_state_dict(torch.load(full, weights_only=False))
    assert game.step() == resumed.step()


def test_game_refuses_the_legacy_critic_and_unshared_nets():
    with pytest.raises(ValueError, match="joint2 / joint-memvis"):
        fixture(critic=PairedFormCritic(4))
    game, _ = fixture()
    game.backend.network.branches.append(SharedNetBranch(4, 4, shared_net()))
    with pytest.raises(ValueError, match="share one mixing net"):
        Joint2Game(game.backend, game.rows, game.critic, particles=game.backend.network.particles)


def test_profile_rejects_a_different_noise_law_or_preset():
    with pytest.raises(ValueError, match="sigma"):
        fixture(sigma=0.25)
    with pytest.raises(ValueError, match="unified_v17"):
        fixture(preset="unified_v19")


def test_attention_adapter_owns_one_net_one_bank_and_hooks_native_slices():
    from particle_sliders.joint2_attachment import ProjectionSlice, SharedNetAttentionAdapter
    torch.manual_seed(9)
    model = nn.Sequential(nn.Linear(6, 12), nn.Linear(12, 6)).requires_grad_(False)
    x = torch.randn(2, 3, 6)
    base = model(x)
    adapter = SharedNetAttentionAdapter(model, [
        ProjectionSlice("qkv.q", model[0], output_start=0, output_stop=4),
        ProjectionSlice("qkv.k", model[0], output_start=4, output_stop=8),
        ProjectionSlice("o", model[1]),
    ])
    assert all(b.net is adapter.net for b in adapter.branches)
    names = [n for n, _ in adapter.named_parameters()]
    assert sum(n.startswith("net.") for n in names) == len(list(adapter.net.parameters()))
    assert not any(".net." in n for n in names if n.startswith("branches."))
    assert torch.equal(model(x), base)  # zero-initialized ups
    with torch.no_grad():
        for b in adapter.branches:
            b.up.weight.fill_(.1)
    assert not torch.allclose(model(x), base)
    with adapter.scaled(0.):
        assert torch.equal(model(x), base)
    adapter.close()
    assert torch.equal(model(x), base)


def test_audio_slider_owns_one_net_and_the_bank_and_restores_hosts():
    from particle_sliders import joint2
    from particle_sliders import joint2_audio
    torch.manual_seed(5)
    targets = {f"layers.{i}.{p}": nn.Linear(8, 8).requires_grad_(False) for i in range(2) for p in ("q", "o")}
    x = torch.randn(3, 8)
    base = {k: m(x) for k, m in targets.items()}
    slider = joint2_audio.AudioSlider(targets)
    try:
        branches = list(slider.adapters.values())
        assert all(b.net is slider.net for b in branches)
        assert tuple(slider.particles.shape) == (256, 4)
        names = slider.names
        assert sum(n.startswith("net.") for n in names) == len(list(slider.net.parameters()))
        assert not any(".net." in n for n in names if n.startswith("adapters."))
        with slider.scaled(1.):
            assert all(torch.equal(m(x), base[k]) for k, m in targets.items())  # zero ups
            critic = joint2.JointComparatorCritic(8)
            receipt = joint2.initialize_fresh(slider, critic, seed=3, cohort_id="audio-toy",
                                              source_identity=dict(model="audio-toy"), particles=slider.particles)
            assert receipt["formulation"] == joint2.PROFILE
            with torch.no_grad():
                for b in branches:
                    b.up.weight.fill_(.05)
            assert any(not torch.equal(m(x), base[k]) for k, m in targets.items())
    finally:
        slider.close()
    assert all(torch.equal(m(x), base[k]) for k, m in targets.items())
    assert joint2_audio.FORMAT == "particle-sliders/audio-joint2-raw-v1"
    with pytest.raises(ValueError, match="joint2 audio"):
        joint2_audio.validate(dict(lr=.001))


def test_archived_routed_branches_keep_their_rank8_geometry():
    from particle_sliders.routed_mixer import Branch
    branch = Branch(16, 16)
    assert branch.down.out_features == 8 and branch.up.in_features == 8
