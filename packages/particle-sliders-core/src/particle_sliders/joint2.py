"""The winning slider for native hosts: shared-net rank-16 generator, joint2 critic.

Stamp ``particle-joint2-r16-v1`` (leaderboard handoff 2026-12-09, settled
under ParticleGAN 0.17.0 with ``unified_v17``). Fresh training now uses
ParticleGAN 0.20.1 and ``unified_v22``. This is
the native-host counterpart of ``formulation.winning_formulation()`` and
replaces the ``anima_v2`` cycle28 + ``PairedFormCritic`` profile for new
training. ``anima_v2`` stays importable so its archived RAWs keep loading.

Generator ("shared-net", A-v11): every adapted projection keeps its own
rank-16 down/up pair (zero-initialized up, alpha 8) and its own small
router into ONE shared [256, 4] particle bank, and all branches share ONE
mixing net ``mlp([h, z] -> h)`` of width 384. Rank stays 16 by Mikkel's
decision of 2026-12-09 (rank 24 is proven in toy and not taken).

Critic: one spectral-normed per-position encoder ``J`` sees
``[candidate, target, neutral]`` with ``candidate = target + response``.

* plain form ``joint2`` (``JointComparatorCritic``)::

      score = 0.5 * (mean_p J(c, t, n) - mean_p J(t, c, n))

  exactly 0 at ``candidate == target`` and odd under the pair swap.
* memory form ``joint-memvis`` (``JointMemVisCritic``), for sliders that
  carry a memory channel: the response is the augmented ``[y, m_hat]``
  laid out as extra positions, scored in ONE pass, MEAN over response and
  memory positions together. Not antisymmetrized, no soft-min.

Both encoders use the stateless ``_FixedSpectralLinear`` so the two
comparator passes see identical effective weights. Sigma is fixed at
0.15, response scale 1. Training is adversarial only; the pool is the
original backbone states.
"""
import hashlib
import math

import torch
from torch import nn

from .anima_v2 import pair_condition, _channel_index  # noqa: F401  (shared packing law)
from ._release import DEFAULT_PRESET as PRESET, PG_SOURCE_PROFILE, PG_VERSION, raw_preset
from .reference import joint_encoder, mlp


PROFILE = "particle-joint2-r16-v1"
PG_RAW_VERSIONS = ("0.17.0", "0.18.0", "0.18.1", "0.19.0", "0.19.1", "0.20.0", PG_VERSION)
GENERATOR = "shared-net"
PLAIN_FORM = "joint2"
MEMORY_FORM = "joint-memvis"
RANK = 16
ALPHA = 8
NET_WIDTH = 384
ROUTER_WIDTH = 16
PARTICLES = 256
PARTICLE_DIM = 4
CRITIC_WIDTH = 128
CRITIC_DEPTH = 2
SIGMA = .15
RESPONSE_SCALE = 1.
_INIT_POLICY = "joint2-fresh-downU-sqrt5-bankR2std1-otherKEEP-v1"


def geometry(form=PLAIN_FORM, *, pg_version=PG_VERSION):
    """The transferable native recipe. Projection names belong to the host."""
    if form not in (PLAIN_FORM, MEMORY_FORM):
        raise ValueError(f"Unknown joint critic form {form!r}")
    return dict(formulation=PROFILE, generator=GENERATOR, rank=RANK, alpha=ALPHA,
                net_width=NET_WIDTH, shared_net=True, particles=PARTICLES,
                particle_dim=PARTICLE_DIM, router_width=ROUTER_WIDTH, routing="dense-softmax",
                shared_cloud=True, zero_init_up=True, critic=form, critic_width=CRITIC_WIDTH,
                hidden_layers=CRITIC_DEPTH, per_position=True, pooling="mean",
                antisymmetric=form == PLAIN_FORM, spectral_norm="fixed-stateless",
                condition="target-neutral", coordinates="absolute", score_bound=0,
                preset=raw_preset(pg_version, PG_RAW_VERSIONS), sigma=SIGMA,
                response_scale=RESPONSE_SCALE, weights="RAW",
                ema_decay=None, objective="adversarial", training_pool="original-backbone-states")


def shared_particles(*, device=None):
    """Construct the single FP32 [256, 4] bank owned by the adapter and its PG prior."""
    return nn.Parameter(torch.randn(PARTICLES, PARTICLE_DIM, device=device, dtype=torch.float32))


class SharedMixingNet(nn.Module):
    """The ONE mixing MLP every branch routes through: ``[h, z] -> h`` at width 384."""

    def __init__(self):
        super().__init__()
        self.net = mlp(RANK + PARTICLE_DIM, RANK, NET_WIDTH)

    def forward(self, h, z):
        return self.net(torch.cat((h, z), dim=-1))


def shared_net(*, device=None):
    """Construct the FP32 shared mixing net. The adapter registers it exactly once."""
    return SharedMixingNet().to(device=device, dtype=torch.float32)


def parameter_count(shapes, *, include_bank=True):
    """Trainable generator parameters for branch ``(inputs, outputs)`` shapes."""
    shapes = list(shapes)
    router = sum(p.numel() for p in mlp(RANK, PARTICLE_DIM, ROUTER_WIDTH).parameters())
    net = sum(p.numel() for p in SharedMixingNet().parameters())
    branches = sum(RANK * (int(i) + int(o)) + router for i, o in shapes)
    return branches + net + (PARTICLES * PARTICLE_DIM if include_bank else 0)


class SharedNetBranch(nn.Module):
    """One adapted projection: own down/router/up, the shared net and bank passed in.

    The shared net is held, not registered, so it is saved once by the
    adapter that owns it rather than once per branch.
    """
    rank = RANK
    scale = ALPHA / RANK

    def __init__(self, inputs, outputs, net):
        super().__init__()
        if not isinstance(net, SharedMixingNet):
            raise ValueError("Expected the adapter's shared mixing net")
        self.down = nn.Linear(inputs, RANK, bias=False)
        self.router = mlp(RANK, PARTICLE_DIM, ROUTER_WIDTH)
        self.up = nn.Linear(RANK, outputs, bias=False)
        object.__setattr__(self, "_net", net)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    @property
    def net(self):
        return self._net

    def routed(self, h, particles):
        q = self.router(h)
        weights = (q @ particles.T / math.sqrt(particles.shape[1])).softmax(-1)
        return self._net(h, weights @ particles)

    def forward(self, x, particles):
        return self.up(self.routed(self.down(x.float()), particles)) * self.scale


class SharedNetProjection(SharedNetBranch):
    """Attach a shared-net residual to a native projection managed by the host's mixer."""

    def __init__(self, name, module, particles, net, *, attach=True):
        if not isinstance(particles, nn.Parameter) or particles.shape != (PARTICLES, PARTICLE_DIM):
            raise ValueError("Expected the adapter's shared 256 × 4 particle parameter")
        super().__init__(module.in_features, module.out_features, net)
        self.to(device=particles.device, dtype=torch.float32)
        self.lora_name = name
        self.multiplier = 0.
        object.__setattr__(self, "_particles", particles)
        self.org_forward = module.forward
        if attach:
            module.forward = self.forward

    def forward(self, x):
        base = self.org_forward(x)
        if self.multiplier == 0:
            return base
        delta = super().forward(x.to(device=self.down.weight.device), self._particles) * self.multiplier
        output = base if torch.is_tensor(base) else x
        return base + delta.to(device=output.device, dtype=output.dtype)


class _NativeJointCritic(nn.Module):
    """Per-position joint encoder over native ``[candidate, target, neutral]`` triplets."""
    score_bound = 0
    width = CRITIC_WIDTH
    depth = CRITIC_DEPTH
    coordinates = "absolute"
    response_scale = RESPONSE_SCALE
    form = None

    def __init__(self, channels, *, channel_axis=1):
        super().__init__()
        if type(channels) is not int or channels < 1 or type(channel_axis) is not int or channel_axis == 0:
            raise ValueError("Expected positive channels and a non-batch channel axis")
        self.channels = channels
        self.channel_axis = channel_axis
        self.enc = joint_encoder(3 * channels, self.width, self.depth)

    def extra_repr(self):
        return f"form={self.form}, channels={self.channels}, channel_axis={self.channel_axis}"

    def j(self, first, second, neutral):
        """Mean over positions of ``J([first, second, neutral])``."""
        axis = _channel_index(first.ndim, self.channel_axis)
        triplet = torch.cat((first, second, neutral), dim=axis).movedim(axis, -1)
        return self.enc(triplet).flatten(1).mean(1)

    def unpack(self, response, condition):
        axis = _channel_index(response.ndim, self.channel_axis)
        if response.shape[axis] != self.channels or condition.shape != (response.shape[0], 2 * math.prod(response.shape[1:])):
            raise ValueError("Packed target and neutral must match the native response shape")
        target, neutral = (part.reshape_as(response) for part in condition.chunk(2, dim=1))
        return target + self.response_scale * response, target, neutral


class JointComparatorCritic(_NativeJointCritic):
    """Plain form ``joint2``: antisymmetrized, exactly zero when the candidate is the target."""
    form = PLAIN_FORM

    def forward(self, response, condition):
        candidate, target, neutral = self.unpack(response, condition)
        return 0.5 * (self.j(candidate, target, neutral) - self.j(target, candidate, neutral))


class JointMemVisCritic(_NativeJointCritic):
    """Memory form ``joint-memvis``: one pass, memory positions in the same mean.

    The host lays the augmented ``[y, m_hat]`` response out with memory as
    additional positions (same channel width), and packs the matching
    target/neutral memory positions into the condition.
    """
    form = MEMORY_FORM

    def forward(self, response, condition):
        candidate, target, neutral = self.unpack(response, condition)
        return self.j(candidate, target, neutral)


def critic(channels, *, channel_axis=1, memory=False):
    """The stamp's critic for a native field; ``memory=True`` selects joint-memvis."""
    cls = JointMemVisCritic if memory else JointComparatorCritic
    return cls(channels, channel_axis=channel_axis)


def initialize_fresh(adapter, critic, *, seed, cohort_id, source_identity, particles,
                     completed_steps=0, restored_from=None, optimizers=()):
    """Initialize the fresh bank and projection downs before constructing optimizers.

    Same laws as the cycle28 profile: bank R2Normal(0, 1), downs
    Uniform(+-1/sqrt(in)), every other tensor keeps its seeded constructor.
    """
    from .initialization import ComponentInitialization, initialize_fresh_components
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Expected a nonnegative training seed below 2**63")
    if not isinstance(critic, _NativeJointCritic):
        raise ValueError("Expected the joint2 / joint-memvis critic")
    if not isinstance(particles, nn.Parameter) or particles.shape != (PARTICLES, PARTICLE_DIM):
        raise ValueError("Expected the adapter's shared particle parameter")
    branches = [m for m in adapter.modules() if isinstance(m, SharedNetBranch)]
    owned = {id(p) for p in adapter.parameters()}
    if not branches or id(particles) not in owned:
        raise ValueError("Expected a shared-net generator with its owned shared particle bank")
    nets = {id(b.net): b.net for b in branches}
    if len(nets) != 1 or not all(id(p) in owned for p in next(iter(nets.values())).parameters()):
        raise ValueError("Expected every branch to route through one adapter-owned shared net")
    if any(torch.count_nonzero(branch.up.weight).item() for branch in branches):
        raise ValueError("Expected fresh zero-initialized projection ups")
    downs = {id(b.down.weight): b.down.in_features for b in branches}
    holder = nn.Module()
    names, distributions, seeds = {}, {}, {}
    for prefix, module in (("adapter", adapter), ("critic", critic)):
        for name, parameter in module.named_parameters():
            if not parameter.requires_grad or parameter.dtype != torch.float32:
                raise ValueError("Only owned FP32 trainables may be included in the initialization")
            alias = f"p{len(names)}"
            path = prefix + "." + name
            holder.register_parameter(alias, parameter)
            names[alias] = path
            seeds[alias] = int.from_bytes(hashlib.sha256(f"{_INIT_POLICY}:{seed}:{path}".encode()).digest()[:8], "big") % 2**63
            if parameter is particles:
                distributions[alias] = ("r2_normal", 0., 1.)
            elif id(parameter) in downs:
                bound = 1 / math.sqrt(downs[id(parameter)])
                distributions[alias] = ("uniform", -bound, bound)
            else:
                distributions[alias] = "keep"
    detail = initialize_fresh_components(
        {"trainables": ComponentInitialization(holder, "deterministic_orthogonal", seeds, distributions)},
        cohort_id=cohort_id, source_identity=source_identity, completed_steps=completed_steps,
        restored_from=restored_from, optimizers=optimizers).as_dict()
    detail["parameter_names"] = names
    detail.update(formulation=PROFILE, policy=_INIT_POLICY, seed=seed, selection="raw", ema_decay=None)
    return detail
