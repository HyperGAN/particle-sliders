"""Joint pair critic: the leaderboard winner's load-bearing properties.

CPU only. Every property checked here is one the toy evidence ranks:
antisymmetrized scoring with an exact zero at match (L22), soft-min
pooling over per-position scores (P-v7), fixed spectral-norm slope
budget (L20), and critic-visible memory positions (P-v6 / B-11).
"""
import pytest
import torch
from torch import nn

from particle_sliders import JointPairErrorCritic, winning_formulation


def _critic(dim=128, **kwargs):
    torch.manual_seed(7)
    targets = torch.randn(8, dim)
    neutrals = torch.randn(8, dim)
    kwargs.setdefault("position_dim", 64)
    kwargs.setdefault("width", 32)
    return JointPairErrorCritic(targets, neutrals=neutrals, **kwargs)


def test_exact_zero_at_match_and_bounded_scores():
    critic = _critic()
    zero = torch.zeros(4, 128)
    scores = critic(zero)
    assert scores.shape == (4,)
    assert torch.equal(scores, torch.zeros(4))
    out = critic(torch.randn(4, 128) * 5)
    assert torch.isfinite(out).all()
    assert out.abs().max() <= critic.score_bound


def test_antisymmetry_is_constructed_not_learned():
    critic = _critic()
    critic.eval()  # fixed spectral-norm weights across separate calls
    x = torch.randn(3, 128)
    zero = torch.zeros_like(x)
    manual = 0.5 * (critic._j(x, zero) - critic._j(zero, x))
    from particle_sliders.reference import bound_score

    assert torch.allclose(critic(x), bound_score(manual, critic.score_bound))


def test_fixed_spectral_norm_on_every_encoder_linear():
    critic = _critic()
    linears = [m for m in critic.enc if isinstance(m, nn.Linear)]
    assert len(linears) == 3  # depth 2: input, hidden, head
    # The slope budget is the fixed 1.0 per layer, never a learned gain:
    # the effective (normalized) weight's top singular value is ~1.
    for linear in linears:
        effective = linear.weight.detach() / linear.spectral_sigma()
        top = torch.linalg.svdvals(effective.float()).max()
        assert top <= 1.0 + 0.02


def test_critic_is_a_pure_function_of_its_parameters():
    # Stock spectral norm updates its power-iteration buffers on every
    # training forward, so the critic's function drifts with call count
    # and microbatch splits stop being equivalent. The fixed form must
    # not: same parameters + same input = same score, any call count.
    critic = _critic()
    critic.train()
    x = torch.randn(4, 128)
    first = critic(x)
    for _ in range(5):
        critic(torch.randn(7, 128))
    assert torch.equal(critic(x), first)


def test_gradient_flows_to_every_position_and_double_backprops():
    critic = _critic()
    x = torch.randn(2, 128, requires_grad=True)
    scores = critic(x)
    grad = torch.autograd.grad(scores.sum(), x, create_graph=True)[0]
    assert torch.isfinite(grad).all()
    # No position is pooled away: both halves of the field get gradient.
    assert grad[:, :64].abs().sum() > 0
    assert grad[:, 64:].abs().sum() > 0
    # The b_cap penalty differentiates through D with create_graph=True.
    penalty = grad.square().sum()
    penalty.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in critic.parameters())


def test_memory_positions_are_visible_to_the_critic():
    critic = _critic(dim=192, memory_dim=64)
    assert critic.memory_positions == 1
    x = torch.zeros(2, 192)
    x[:, :128] = torch.randn(2, 128)
    base = critic(x)
    moved = x.clone()
    moved[:, 128:] += 1.0
    # Changing only the memory channel changes the score: it is inside
    # the pair the critic grades, not sliced off (B-11's blind form).
    assert not torch.allclose(critic(moved), base)
    with pytest.raises(ValueError, match="whole positions"):
        _critic(dim=192, memory_dim=32)


def test_softmin_emphasizes_the_worst_position():
    critic = _critic()
    critic.eval()
    # A field wrong in exactly one position must score further from the
    # zero-at-match anchor than the same total error spread evenly, in
    # the direction the encoder reads it. Property checked structurally:
    # pooled score equals the detached-weight soft-min of _j's scores.
    x = torch.randn(2, 128)
    zero = torch.zeros_like(x)
    per_position = critic.enc(
        torch.cat((critic._positions(x), critic._positions(zero),
                   torch.zeros_like(critic._positions(x))), dim=-1)
    ).squeeze(-1)
    weights = torch.softmax(-per_position.detach() / critic.softmin_temp, dim=-1)
    assert torch.allclose(critic._j(x, zero), (weights * per_position).sum(-1))
    assert weights.max() > 1.0 / per_position.shape[-1]


def test_stamp_builds_the_joint_critic_at_recipe_geometry():
    stamp = winning_formulation()
    critic = stamp.critic(torch.randn(4, 128), neutrals=torch.randn(4, 128))
    assert isinstance(critic, JointPairErrorCritic)
    assert critic.width == 128
    assert critic.depth == 2
    assert critic.position_dim == 64
    assert critic.softmin_temp == 0.5
    d_loss, g_loss, vic = stamp.losses()
    real = critic(torch.randn(4, 128) * 0.1)
    fake = critic(torch.randn(4, 128))
    assert torch.isfinite(d_loss(real, fake))
    assert torch.isfinite(g_loss(real, fake))
    penalty, _ = stamp.regularizer().penalty(critic, torch.randn(4, 128),
                                              torch.randn(4, 128), step=4,
                                              collect_stats=False)
    assert torch.isfinite(penalty)
