"""The stock ParticleGAN game for the ``particle-joint2-r16-v1`` native profile."""
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from hypergan import backend as training_backend

from .joint2 import (
    PARTICLES, PARTICLE_DIM, PG_SOURCE_PROFILE, PG_VERSION, PRESET, RESPONSE_SCALE,
    SIGMA, SharedNetBranch, _NativeJointCritic, geometry,
)
from .engine import ConditionalParticleGAN, PG_SOURCE_COMMIT, PG_WHEEL_SHA256  # noqa: F401


@torch.no_grad()
def _finite_blocks(tensors):
    """Use the same elementwise predicate, with one host read per check.

    Joint2 has thousands of small FP32 leaves. Pack their flat views in
    bounded groups so validation doesn't need a second copy of the adapter.
    Check oversized leaves directly.
    """
    limit = 1 << 20  # At most 4 MiB of packed FP32 values per group.
    flags, block = [], []
    elements = 0
    for tensor in tensors:
        if block and elements + tensor.numel() > limit:
            flags.append(torch.isfinite(torch.cat(block)).all())
            block, elements = [], 0
        if tensor.numel() > limit:
            flags.append(torch.isfinite(tensor).all())
        else:
            block.append(tensor.view(-1))
            elements += tensor.numel()
    if block:
        flags.append(torch.isfinite(torch.cat(block)).all())
    return not flags or bool(torch.stack(flags).all())


def _all_finite(tensors):
    values = list(tensors)
    if (values and values[0].is_cuda
            and all(t.device == values[0].device and t.dtype == torch.float32
                    and t.is_contiguous() for t in values)):
        return _finite_blocks(values)
    return all(torch.isfinite(t).all() for t in values)


class Joint2Game(ConditionalParticleGAN):
    """Use the stock engine's real/fake draw, losses, optimizers and RAW export.

    The backend supplies the native matched teacher rows, a joint2 (or
    joint-memvis) critic and the shared-net adapter. Learning rates and
    schedules belong to the product profile and are recorded by the engine.
    Fresh training uses ParticleGAN 0.19.1's unified_v21 preset.
    """

    def __init__(self, backend, prepared_rows, critic, *, particles, response_domain="continuous_field",
                 response_scale=RESPONSE_SCALE, sigma=SIGMA, preset=PRESET,
                 pg_source_profile=PG_SOURCE_PROFILE, penalty_input_domain=None,
                 boundary_mode="strict", **options):
        if boundary_mode != "upstream_settlement":
            installed = training_backend.version()
            if installed != PG_VERSION:
                raise ValueError(f"particle-joint2-r16-v1 requires ParticleGAN {PG_VERSION}, found {installed}")
            if (preset, sigma, response_scale, pg_source_profile) != (PRESET, SIGMA, RESPONSE_SCALE, PG_SOURCE_PROFILE):
                raise ValueError(f"particle-joint2-r16-v1 requires {PRESET}, sigma {SIGMA}, response scale 1 and {PG_SOURCE_PROFILE}")
        elif (sigma, response_scale) != (SIGMA, RESPONSE_SCALE):
            raise ValueError(f"particle-joint2-r16-v1 requires sigma {SIGMA} and response scale 1")
        if particles is None or tuple(particles.shape) != (PARTICLES, PARTICLE_DIM):
            raise ValueError("particle-joint2-r16-v1 requires the generator's shared 256 × 4 bank")
        owner = backend.network
        branches = [module for module in owner.modules() if isinstance(module, SharedNetBranch)]
        if not branches and isinstance(getattr(backend, "slider", None), nn.Module):
            branches = [module for module in backend.slider.modules() if isinstance(module, SharedNetBranch)]
        nets = {id(branch.net): branch.net for branch in branches}
        if len(nets) != 1:
            raise ValueError("particle-joint2-r16-v1 requires every branch to share one mixing net")
        expected = {id(parameter) for branch in branches for parameter in branch.parameters()}
        expected |= {id(parameter) for parameter in next(iter(nets.values())).parameters()}
        expected.add(id(particles))
        if not branches or expected != {id(parameter) for parameter in owner.parameters()}:
            raise ValueError("particle-joint2-r16-v1 requires the optimizer owner to contain exactly "
                             "its shared-net branches, the shared net and the bank")
        forms = {module.form for module in critic.modules() if isinstance(module, _NativeJointCritic)}
        if len(forms) != 1:
            raise ValueError("particle-joint2-r16-v1 requires one joint2 or joint-memvis critic")
        if penalty_input_domain is None:
            penalty_input_domain = "continuous" if response_domain == "continuous_vector" else "auto"
        super().__init__(backend, prepared_rows, critic, particles=particles,
                         response_domain=response_domain, response_scale=response_scale, sigma=sigma,
                         preset=preset, pg_source_profile=pg_source_profile,
                         penalty_input_domain=penalty_input_domain, boundary_mode=boundary_mode, **options)
        self._signature["formulation"] = geometry(forms.pop())
        self._signature["implementation_sources"][__name__] = sha256(Path(__file__).read_bytes()).hexdigest()

    @staticmethod
    def _require_finite_gradients(module):
        if not _all_finite(p.grad for p in module.parameters() if p.grad is not None):
            raise FloatingPointError("nonfinite gradients")

    @staticmethod
    def _require_finite_parameters(module):
        if not _all_finite(module.parameters()):
            raise FloatingPointError("nonfinite parameters after optimizer step")

    def federated_parameters(self) -> dict[str, nn.Parameter]:
        """Expose live trainables to HyperGAN only between complete local updates.

        The adapter owns every projection, the one shared mixing network and
        the bank. The prior is another view of that bank, never another update.
        Optimizer moments, regularizer state, clocks and sampling stay local.
        """
        if self._failed or self._export_loaded:
            raise RuntimeError("Federation requires a healthy training game")
        parameters = {
            name: parameter
            for prefix, module in (("network", self.network), ("critic", self.critic))
            for name, parameter in module.named_parameters(prefix=prefix)
            if parameter.requires_grad
        }
        if sum(p is self.prior.z for p in parameters.values()) != 1:
            raise ValueError("The shared bank must be owned by the network exactly once")
        if len({p.untyped_storage().data_ptr() for p in parameters.values()}) != len(parameters):
            raise ValueError("Federated trainables have overlapping storage")
        return parameters

    def federated_snapshot(self) -> dict[str, torch.Tensor]:
        """Copy the portable trainable state without retaining a live view."""
        return {name: p.detach().to(device="cpu", copy=True)
                for name, p in self.federated_parameters().items()}

    @torch.no_grad()
    def apply_federated_snapshot(self, snapshot: Mapping[str, torch.Tensor]) -> None:
        """Validate an entire snapshot before copying into optimizer-owned leaves."""
        parameters = self.federated_parameters()
        if not isinstance(snapshot, Mapping) or snapshot.keys() != parameters.keys():
            raise ValueError("Federated parameter names differ")
        staged = {}
        for name, parameter in parameters.items():
            value = snapshot[name]
            if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                    or value.shape != parameter.shape or value.dtype != parameter.dtype
                    or value.device.type == "meta"):
                raise ValueError(f"Invalid federated tensor for {name}")
            staged[name] = value.detach().to(device=parameter.device, copy=True)
            if not torch.isfinite(staged[name]).all():
                raise ValueError(f"Nonfinite federated tensor for {name}")
        for name, parameter in parameters.items():
            parameter.copy_(staged[name])
