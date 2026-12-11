"""Joint pair critic: the winner's load-bearing properties (stamp particle-joint2-r16-v1).

CPU only. Plain form joint2 is the antisymmetrized comparator with mean
pooling: score(0) is EXACTLY zero by construction and the score is odd
under the pair swap. Memory form joint-memvis is a single pass whose
memory positions sit in the same mean pool as the response positions.
This file also pins that the shipped critic is NOT the retired
single-pass soft-min construction of core PR #649 (the #649 regression
test, inverted), which collapsed under ParticleGAN 0.17.0 (0.1421).
"""
import pytest
import torch
from torch import nn

from particle_sliders import JointPairErrorCritic, JointSoftMinPairErrorCritic, winning_formulation
from particle_sliders.reference import bound_score


def _critic(dim=128, **kwargs):
    torch.manual_seed(7)
    targets = torch.randn(8, dim)
    neutrals = torch.randn(8, dim)
    kwargs.setdefault("position_dim", 64)
    kwargs.setdefault("width", 32)
    return JointPairErrorCritic(targets, neutrals=neutrals, **kwargs)


def _enc_mean(critic, first, second):
    a = critic._positions(first)
    b = critic._positions(second)
    return critic.enc(torch.cat((a, b, torch.zeros_like(a)), dim=-1)).squeeze(-1).mean(-1)


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_plain_score_is_exactly_zero_at_candidate_equals_target(mode):
    critic = _critic()
    getattr(critic, mode)()
    zero = torch.zeros(5, 128)
    scores = critic(zero)
    assert scores.shape == (5,)
    assert torch.equal(scores, torch.zeros(5))
    # Not a learned zero: perturb every weight, still exactly zero.
    with torch.no_grad():
        for p in critic.parameters():
            p.add_(torch.randn_like(p))
    assert torch.equal(critic(zero), torch.zeros(5))
    out = critic(torch.randn(4, 128) * 5)
    assert torch.isfinite(out).all() and out.abs().max() <= critic.score_bound
    assert out.abs().min() > 0


def test_plain_form_is_the_antisymmetrized_mean_comparator():
    critic = _critic()
    x = torch.randn(3, 128)
    zero = torch.zeros_like(x)
    assert critic.form == "joint2"
    forward = 0.5 * (_enc_mean(critic, x, zero) - _enc_mean(critic, zero, x))
    torch.testing.assert_close(critic(x), bound_score(forward, critic.score_bound), rtol=0, atol=0)
    # Odd under the pair swap: exchanging candidate and target negates it.
    swapped = 0.5 * (_enc_mean(critic, zero, x) - _enc_mean(critic, x, zero))
    assert torch.equal(bound_score(swapped, critic.score_bound), -critic(x))


def test_not_the_retired_single_pass_softmin_construction():
    # Core PR #649's regression test, inverted: the shipped critic must
    # NOT equal the single-pass soft-min construction (P-v7, collapsed
    # under 0.17.0), nor single-pass mean (0.1164, Batch 5Z).
    critic = _critic()
    assert not hasattr(critic, "softmin_temp") and not hasattr(critic, "_pool")
    x = torch.randn(3, 128)
    pos = critic._positions(x)
    s = critic.enc(torch.cat((pos, torch.zeros_like(pos), torch.zeros_like(pos)), dim=-1)).squeeze(-1)
    w = torch.softmax(-s / 0.5, dim=-1)
    softmin = bound_score((w * s).sum(dim=-1), critic.score_bound)
    single_mean = bound_score(s.mean(-1), critic.score_bound)
    assert not torch.allclose(critic(x), softmin)
    assert not torch.allclose(critic(x), single_mean)
    # The retired class is still the soft-min construction, for restores.
    legacy = JointSoftMinPairErrorCritic(torch.randn(8, 128), neutrals=torch.randn(8, 128),
                                         position_dim=64, width=32)
    assert legacy.softmin_temp == 0.5
    assert torch.isfinite(legacy(torch.zeros(2, 128))).all()


def test_memory_positions_enter_the_same_single_pass_mean_pool():
    critic = _critic(dim=192, memory_dim=64)
    assert critic.form == "joint-memvis"
    assert critic.positions == 3 and critic.memory_positions == 1
    x = torch.randn(4, 192)
    zero = torch.zeros_like(x)
    # One pass, MEAN over response AND memory positions together.
    pos = critic._positions(x)
    per_position = critic.enc(torch.cat((pos, torch.zeros_like(pos), torch.zeros_like(pos)), dim=-1)).squeeze(-1)
    assert per_position.shape == (4, 3)
    expected = bound_score(per_position.mean(-1), critic.score_bound)
    torch.testing.assert_close(critic(x), expected, rtol=0, atol=0)
    # Not antisymmetrized, so not the comparator, and score(0) is learned.
    comparator = 0.5 * (_enc_mean(critic, x, zero) - _enc_mean(critic, zero, x))
    assert not torch.allclose(critic(x), bound_score(comparator, critic.score_bound))
    assert critic(zero).abs().min() > 0
    # The memory channel is visible: moving only memory moves the score,
    # by exactly 1/positions of that position's change (same mean pool).
    moved = x.clone()
    moved[:, 128:] += 1.0
    mpos = critic._positions(moved)
    m_scores = critic.enc(torch.cat((mpos, torch.zeros_like(mpos), torch.zeros_like(mpos)), dim=-1)).squeeze(-1)
    raw_delta = (m_scores.mean(-1) - per_position.mean(-1))
    torch.testing.assert_close(raw_delta, (m_scores[:, 2] - per_position[:, 2]) / 3)
    assert not torch.allclose(critic(moved), critic(x))
    with pytest.raises(ValueError, match="whole positions"):
        _critic(dim=192, memory_dim=32)


def test_fixed_spectral_norm_on_every_encoder_linear():
    critic = _critic()
    linears = [m for m in critic.enc if isinstance(m, nn.Linear)]
    assert len(linears) == 3  # depth 2: input, hidden, head
    assert all(type(m).__name__ == "_FixedSpectralLinear" for m in linears)
    assert sum(isinstance(m, nn.GELU) for m in critic.enc) == 2
    for linear in linears:
        effective = linear.weight.detach() / linear.spectral_sigma()
        top = torch.linalg.svdvals(effective.float()).max()
        assert top <= 1.0 + 0.02


def test_two_passes_see_identical_weights_any_call_count():
    # The comparator calls the encoder twice per score. Stock spectral
    # norm would advance its power iteration between the passes and the
    # exact antisymmetry would break; the stateless form must not drift.
    critic = _critic()
    critic.train()
    x = torch.randn(4, 128)
    first = critic(x)
    for _ in range(5):
        critic(torch.randn(7, 128))
    assert torch.equal(critic(x), first)
    assert not any(isinstance(b, torch.Tensor) and n.endswith(("_u", "_v")) for n, b in critic.named_buffers())


def test_gradient_flows_to_every_position_and_double_backprops():
    for critic in (_critic(), _critic(dim=192, memory_dim=64)):
        dim = critic.positions * critic.position_dim
        x = torch.randn(2, dim, requires_grad=True)
        grad = torch.autograd.grad(critic(x).sum(), x, create_graph=True)[0]
        assert torch.isfinite(grad).all()
        for p in range(critic.positions):
            assert grad[:, p * 64:(p + 1) * 64].abs().sum() > 0
        grad.square().sum().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in critic.parameters())


def test_stamped_relativistic_logistic_loss_signs():
    d_loss, g_loss, _ = winning_formulation().losses()
    real = torch.tensor([3.0, -2.0])
    fake = torch.tensor([1.0, -4.0], requires_grad=True)
    torch.testing.assert_close(d_loss(real, fake), nn.functional.softplus(fake - real).mean())
    torch.testing.assert_close(g_loss(real, fake), nn.functional.softplus(real - fake).mean())
    (d_grad,) = torch.autograd.grad(d_loss(real, fake), fake)
    (g_grad,) = torch.autograd.grad(g_loss(real, fake), fake)
    assert (d_grad > 0).all()
    assert (g_grad < 0).all()


@pytest.mark.parametrize("memory_dim, form", [(0, "joint2"), (64, "joint-memvis")])
def test_stamp_builds_the_joint_critic_at_recipe_geometry(memory_dim, form):
    stamp = winning_formulation()
    critic = stamp.critic(torch.randn(4, 192), neutrals=torch.randn(4, 192), memory_dim=memory_dim)
    assert type(critic) is JointPairErrorCritic
    assert critic.form == form
    assert critic.width == 128 and critic.depth == 2 and critic.position_dim == 64
    d_loss, g_loss, vic = stamp.losses()
    real = critic(torch.randn(4, 192) * 0.1)
    fake = critic(torch.randn(4, 192))
    assert torch.isfinite(d_loss(real, fake))
    assert torch.isfinite(g_loss(real, fake))
    penalty, _ = stamp.regularizer().penalty(critic, torch.randn(4, 192),
                                              torch.randn(4, 192), step=4,
                                              collect_stats=False)
    assert torch.isfinite(penalty)
