"""Exercise the paired native game and the same state layout used by Anima V2."""
from dataclasses import dataclass
from importlib.metadata import version

import pytest
import torch
from torch import nn

from particle_sliders.anima_v2 import (
    PROFILE, PRESET, SIGMA, RESPONSE_SCALE, Cycle28Branch, Cycle28Projection,
    PairedFormCritic, geometry, initialize_fresh, pair_condition, shared_particles,
)
from particle_sliders.anima_v2_game import AnimaV2Game, PG_WHEEL_SHA256, PG_SOURCE_COMMIT


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class Slider(nn.Module):
    def __init__(self):
        super().__init__()
        self.particles = shared_particles()
        self.branches = nn.ModuleList([Cycle28Branch(4, 4) for _ in range(2)])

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


def fixture(*, indirect_owner=False, **options):
    if version("particlegan") != "0.17.0":
        pytest.skip("The fresh Anima V2 integration uses ParticleGAN 0.17.0")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        backend = Backend()
        critic = PairedFormCritic(4)
        receipt = initialize_fresh(backend.network, critic, seed=71, cohort_id="test",
                                   source_identity={"id":"test-model"}, particles=backend.network.particles)
        x = torch.randn(6, 4, 2, 2)
        targets = x + .2 * x.sin() + .3
        rows = [Row({"x":a}, t, a) for a, t in zip(x.split(1), targets.split(1))]
        cond = pair_condition(targets, x)
        particles = backend.network.particles
        if indirect_owner:
            backend.slider = backend.network
            backend.network = nn.ParameterList(backend.slider.parameters())
        game = AnimaV2Game(backend, rows, critic, conditions=cond, particles=particles,
            seed=1, batch_size=2, total_steps=8, **options,
            recipe_overrides={"lr":.00075, "d_lr_mult":12., "prior_lr_mult":40.})
    return game, receipt


def test_common_noise_full_and_raw_roundtrip(tmp_path):
    game, init = fixture()
    assert init["policy"] == "anima-fresh-downQR-sqrt5-bankR2std1-otherKEEP-v1"
    signature = game.signature
    assert signature["pg_version"] == version("particlegan") == "0.17.0"
    assert signature["pg_source_profile"] == "release-0.17.0"
    assert signature["pg_release_wheel_sha256"] == PG_WHEEL_SHA256
    assert signature["pg_source_commit"] == PG_SOURCE_COMMIT
    assert signature["formulation"] == geometry()
    assert signature["sigma"] == SIGMA and signature["response_scale"] == RESPONSE_SCALE
    assert len(game.network.branches) == 2 and game.network.particles.shape == (256, 4)
    assert all(torch.count_nonzero(b.up.weight) == 0 for b in game.network.branches)
    assert [i for i,m in enumerate(game.critic.enc) if hasattr(m, "weight_orig")] == [0, 2, 4]
    before = game.network.particles.clone()
    batches = []
    def collect(_, args):
        batches.append(tuple(t.detach().clone() for t in args))
    hook = game.critic.register_forward_pre_hook(collect)
    metrics = game.step()
    hook.remove()
    for calls, own in ((batches[:2], "d"), (batches[-2:][::-1], "g")):
        (real, cond), (fake, again) = calls
        assert torch.equal(again, cond)
        rows = [game.rows[i] for i in metrics[own + "_rows"]]
        target, neutral = (torch.cat([getattr(r,name) for r in rows]) for name in ("target","neutral"))
        torch.testing.assert_close(cond, pair_condition(target, neutral))
        # Before the first G update all UP projections are zero. Both sides
        # reconstruct their own response with exactly the same engine draw.
        torch.testing.assert_close(target + fake, neutral + real)
    assert not torch.equal(before, game.network.particles)
    assert any(torch.count_nonzero(b.up.weight) for b in game.network.branches)
    expected = game.backend.generated(game.rows[0]).detach()
    assert not torch.equal(expected, game.rows[0].neutral)
    full, raw = tmp_path/"FULL.pt", tmp_path/"RAW.pt"
    torch.save(game.state_dict(), full)
    torch.save(game.export_state_dict(), raw)
    inference, _ = fixture()
    inference.load_export_state_dict(torch.load(raw, weights_only=False))
    torch.testing.assert_close(inference.backend.generated(game.rows[0]), expected, rtol=0, atol=0)
    resumed, _ = fixture()
    resumed.load_state_dict(torch.load(full, weights_only=False))
    assert game.step() == resumed.step()
    for a,b in zip(game.network.parameters(), resumed.network.parameters(), strict=True):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.parametrize("shape, axis", [((3, 4), 1), ((3, 2, 4), -1), ((3, 4, 2, 3), 1), ((3, 2, 3, 4), -1), ((3, 4, 1, 2, 3), 1)])
def test_per_position_shared_encoder_in_native_layout(shape, axis):
    # Spectral norm buffers are held fixed while directly evaluating the two encoder passes.
    critic = PairedFormCritic(4, channel_axis=axis).eval()
    target, neutral, sample = [torch.randn(shape) for _ in range(3)]
    frozen = pair_condition(target.requires_grad_(), neutral, channel_axis=axis)
    assert not frozen.requires_grad
    def psi(x):
        sites = torch.cat((x,neutral),dim=axis).movedim(axis,-1).reshape(shape[0],-1,8)
        return critic.enc(sites).squeeze(-1).mean(1)
    torch.testing.assert_close(critic(sample, frozen), psi(target+sample)-psi(target))
    with pytest.raises(ValueError, match="Packed"):
        critic(sample, frozen[:, :-1])


@pytest.mark.parametrize("attach", [True, False])
def test_attached_projection_stores_shared_cloud_only_on_the_root(attach):
    host = nn.Linear(5, 8)
    x = torch.randn(3, 5)
    output = host(x)
    bank = shared_particles()
    branch = Cycle28Projection("attention.to_q", host, bank, attach=attach)
    if not attach:
        assert host.forward == branch.org_forward
        host.forward = branch.forward
    assert torch.equal(host(x), output)
    assert all(p is not bank for p in branch.parameters())
    branch.multiplier = .75
    assert torch.equal(host(x), output)
    with torch.no_grad():
        branch.up.weight.fill_(.125)
    rank = branch.routed(branch.down(x), bank)
    torch.testing.assert_close(host(x), output + .75 * .5 * branch.up(rank))
    host.forward = branch.org_forward
    torch.testing.assert_close(host(x), output, atol=0, rtol=0)


def test_initialization_refuses_nonfresh_and_reused_parameters():
    game, _ = fixture()
    with pytest.raises(ValueError, match="already initialized"):
        initialize_fresh(game.network, game.critic, particles=game.network.particles,
                         seed=71, cohort_id="repeat",source_identity={"id":"fixture"})
    with pytest.raises(ValueError, match="target|Target"):
        pair_condition(torch.zeros(1,8), torch.zeros(1,2))


def test_fresh_profile_rejects_a_different_noise_law():
    with pytest.raises(ValueError, match="sigma"):
        fixture(sigma=0.25)


def test_separate_native_slider_and_optimizer_parameter_owner():
    game, _ = fixture(indirect_owner=True)
    assert game.prior.z is game.backend.slider.particles
    assert isinstance(game.network, nn.ParameterList)
    game.network.append(nn.Parameter(torch.ones(1)))
    with pytest.raises(ValueError, match="optimizer owner"):
        AnimaV2Game(game.backend, game.rows, game.critic, particles=game.prior.z)


def test_union_projection_returns_delta_on_the_native_activation():
    host = nn.Linear(5, 8).to(torch.bfloat16)
    branch = Cycle28Projection("to_k", host, shared_particles())
    branch.org_forward = lambda x: 0  # existing routed-union extra branch
    branch.multiplier = -0.75
    with torch.no_grad():
        branch.up.weight.fill_(0.2)
    x = torch.randn(3, 5, dtype=torch.bfloat16)
    output = branch(x)
    assert output.dtype == x.dtype and output.shape == (3, 8)
    expected = Cycle28Branch.forward(branch, x, branch._particles) * branch.multiplier
    torch.testing.assert_close(output, expected.to(x), rtol=0, atol=0)
