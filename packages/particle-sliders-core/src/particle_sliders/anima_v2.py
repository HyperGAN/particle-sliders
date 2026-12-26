"""The cycle28 generator and paired-form critic trained by the Anima V2 Studio target.

Backends own their frozen projections, response layout, teacher rows and archive
format. This module supplies their common trainable components and the condition
used by the stock ConditionalParticleGAN real/fake draw.
"""
import hashlib
import math

import torch
from torch import nn

from ._release import DEFAULT_PRESET as PRESET, PG_SOURCE_PROFILE, PG_VERSION, raw_preset
from .reference import RoutedMLP


PROFILE = "anima-2b-v2"
PG_RAW_VERSIONS = ("0.16.2", "0.17.0", "0.18.0", "0.18.1", "0.19.0", "0.19.1", "0.20.0", PG_VERSION)
RANK = 16
PARTICLES = 256
PARTICLE_DIM = 4
ALPHA = 8
BRANCH_WIDTH = 96
ROUTER_WIDTH = 16
CRITIC_WIDTH = 128
SIGMA = .15
RESPONSE_SCALE = 1.
_INIT_POLICY = "anima-fresh-downQR-sqrt5-bankR2std1-otherKEEP-v1"


def geometry(*, pg_version=PG_VERSION):
    """Return the transferable native recipe. Projection names belong to the host."""
    return dict(formulation=PROFILE, generator="cycle28", rank=RANK, alpha=ALPHA,
                particles=PARTICLES, particle_dim=PARTICLE_DIM, router_width=ROUTER_WIDTH,
                branch_width=BRANCH_WIDTH, routing="dense-softmax", shared_cloud=True,
                zero_init_up=True, critic="paired-form-mlp", critic_width=CRITIC_WIDTH,
                hidden_layers=2, per_position=True, spectral_norm=True,
                condition="target-neutral", coordinates="absolute", score_bound=0,
                preset=raw_preset(pg_version, PG_RAW_VERSIONS), sigma=SIGMA,
                response_scale=RESPONSE_SCALE, weights="RAW",
                ema_decay=None)


def shared_particles(*, device=None):
    """Construct the single FP32 bank owned by the adapter and its PG prior."""
    return nn.Parameter(torch.randn(PARTICLES, PARTICLE_DIM, device=device, dtype=torch.float32))


class Cycle28Branch(nn.Module):
    """Anima's zero-up projection with dense particle routing and alpha/rank gain."""
    rank = RANK
    scale = ALPHA / RANK

    def __init__(self, inputs, outputs):
        super().__init__()
        self.down = nn.Linear(inputs, RANK, bias=False)
        self.routed = RoutedMLP(RANK, RANK, z_dim=PARTICLE_DIM, width=BRANCH_WIDTH, router_width=ROUTER_WIDTH)
        self.up = nn.Linear(RANK, outputs, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x, particles):
        return self.up(self.routed(self.down(x.float()), particles)) * self.scale


class Cycle28Projection(Cycle28Branch):
    """Attach a cycle28 residual to a native projection managed by the host's mixer."""
    def __init__(self, name, module, particles, *, attach=True):
        if not isinstance(particles, nn.Parameter) or particles.shape != (PARTICLES, PARTICLE_DIM):
            raise ValueError("Expected the adapter's shared 256 × 4 particle parameter")
        super().__init__(module.in_features, module.out_features)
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
        # A routed union uses an integer zero as the base for its additional
        # branches. Their deltas return to the native activation's device/dtype.
        output = base if torch.is_tensor(base) else x
        return base + delta.to(device=output.device, dtype=output.dtype)


def _channel_index(ndim, channel_axis):
    if type(channel_axis) is not int or ndim < 2 or not -ndim <= channel_axis < ndim or channel_axis % ndim == 0:
        raise ValueError("channel_axis must select a native response dimension after the batch axis")
    return channel_axis % ndim


def pair_condition(target, neutral, *, channel_axis=1):
    """Pack frozen native tensors into the [rows, coordinates] condition expected by PG.

    The target travels first, in its original axis order. The encoder moves the
    channel axis only after reconstructing both tensors on each engine draw.
    """
    if (target.shape != neutral.shape or target.device != neutral.device
            or not target.is_floating_point() or not neutral.is_floating_point()):
        raise ValueError("Target and neutral must be equally shaped floating-point responses on the same device")
    _channel_index(target.ndim, channel_axis)
    return torch.cat((target.detach().flatten(1), neutral.detach().flatten(1)), dim=1).float()


class PairedFormCritic(nn.Module):
    """Score the candidate and reference against the same neutral at every position."""
    score_bound = 0
    width = CRITIC_WIDTH
    coordinates = "absolute"
    response_scale = RESPONSE_SCALE

    def __init__(self, channels, *, channel_axis=1):
        super().__init__()
        if type(channels) is not int or channels < 1 or type(channel_axis) is not int or channel_axis == 0:
            raise ValueError("Expected positive channels and a non-batch channel axis")
        self.channels = channels
        self.channel_axis = channel_axis
        def linear(inputs, outputs):
            return nn.utils.spectral_norm(nn.Linear(inputs, outputs))
        self.enc = nn.Sequential(linear(2 * channels, self.width), nn.GELU(),
                                 linear(self.width, self.width), nn.GELU(), linear(self.width, 1))

    def extra_repr(self):
        return f"channels={self.channels}, channel_axis={self.channel_axis}, coordinates={self.coordinates}"

    def psi(self, candidate, neutral):
        axis = _channel_index(candidate.ndim, self.channel_axis)
        pair = torch.cat((candidate, neutral), dim=axis).movedim(axis, -1)
        return self.enc(pair).flatten(1).mean(1)

    def forward(self, response, condition):
        axis = _channel_index(response.ndim, self.channel_axis)
        if response.shape[axis] != self.channels or condition.shape != (response.shape[0], 2 * math.prod(response.shape[1:])):
            raise ValueError("Packed target and neutral must match the native response shape")
        reference, neutral = (part.reshape_as(response) for part in condition.chunk(2, dim=1))
        candidate = reference + self.response_scale * response
        return self.psi(candidate, neutral) - self.psi(reference, neutral)


def initialize_fresh(adapter, critic, *, seed, cohort_id, source_identity, particles,
                     completed_steps=0, restored_from=None, optimizers=()):
    """Initialize the fresh bank and projection downs before constructing optimizers.

    The upstream initializer owns the down-QR and R2Normal laws. The seeded
    constructor owns the routers, MLPs and spectral vectors. FULL restoration
    and RAW loading are separate operations.
    """
    from .initialization import ComponentInitialization, initialize_fresh_components
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Expected a nonnegative training seed below 2**63")
    if not isinstance(critic, PairedFormCritic):
        raise ValueError("Expected the paired-form critic")
    if not isinstance(particles, nn.Parameter) or particles.shape != (PARTICLES, PARTICLE_DIM):
        raise ValueError("Expected the adapter's shared particle parameter")
    branches = [m for m in adapter.modules() if isinstance(m, Cycle28Branch)]
    if not branches or not any(p is particles for p in adapter.parameters()):
        raise ValueError("Expected a cycle28 generator with its owned shared particle bank")
    if any(torch.count_nonzero(branch.up.weight).item() for branch in branches):
        raise ValueError("Expected fresh zero-initialized projection ups")
    downs = {id(b.down.weight): b.down.in_features for b in branches}
    holder = nn.Module()
    names, distributions, seeds = {}, {}, {}
    for prefix, module in (("adapter", adapter), ("critic", critic)):
        for name, parameter in module.named_parameters(remove_duplicate=False):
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
