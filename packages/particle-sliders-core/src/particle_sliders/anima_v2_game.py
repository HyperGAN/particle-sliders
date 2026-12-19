"""Anima V2's released ParticleGAN game with its native checkpoint identity."""
from hashlib import sha256
from pathlib import Path

from torch import nn
from hypergan import backend as training_backend

from .anima_v2 import (
    PARTICLES, PARTICLE_DIM, PG_SOURCE_PROFILE, PG_VERSION, PRESET, RESPONSE_SCALE,
    SIGMA, Cycle28Branch, PairedFormCritic, geometry,
)
from .engine import ConditionalParticleGAN, PG_SOURCE_COMMIT, PG_WHEEL_SHA256

class AnimaV2Game(ConditionalParticleGAN):
    """Use the stock engine's real/fake draw, losses, optimizers and RAW export.

    The backend supplies the native matched teacher rows, paired-form critic
    and cycle28 adapter. Schedules and explicit learning rates belong to the
    product training profile and are recorded by the stock engine.
    """

    def __init__(self, backend, prepared_rows, critic, *, particles, response_domain="continuous_field",
                 response_scale=RESPONSE_SCALE, sigma=SIGMA, preset=PRESET,
                 pg_source_profile=PG_SOURCE_PROFILE, penalty_input_domain=None, **options):
        installed = training_backend.version()
        if installed != PG_VERSION:
            raise ValueError(f"Anima V2 requires ParticleGAN {PG_VERSION}, found {installed}")
        if (preset, sigma, response_scale, pg_source_profile) != (PRESET, SIGMA, RESPONSE_SCALE, PG_SOURCE_PROFILE):
            raise ValueError(f"Anima V2 requires {PRESET}, sigma {SIGMA}, response scale 1 and {PG_SOURCE_PROFILE}")
        if particles is None or tuple(particles.shape) != (PARTICLES, PARTICLE_DIM):
            raise ValueError("Anima V2 requires the generator's shared 256 × 4 bank")
        # Some native adapters deliberately expose only a ParameterList as the
        # optimizer owner, with their executable projection tree on backend.slider.
        owner = backend.network
        branches = [module for module in owner.modules() if isinstance(module, Cycle28Branch)]
        if not branches and isinstance(getattr(backend, "slider", None), nn.Module):
            branches = [module for module in backend.slider.modules() if isinstance(module, Cycle28Branch)]
        expected = {id(parameter) for branch in branches for parameter in branch.parameters()}
        expected.add(id(particles))
        if not branches or expected != {id(parameter) for parameter in owner.parameters()}:
            raise ValueError("Anima V2 requires the optimizer owner to contain exactly its cycle28 branches and bank")
        if not any(isinstance(module, PairedFormCritic) for module in critic.modules()):
            raise ValueError("Anima V2 requires the shared spectral paired-form critic")
        if penalty_input_domain is None:
            penalty_input_domain = "continuous" if response_domain == "continuous_vector" else "auto"
        super().__init__(backend, prepared_rows, critic, particles=particles,
                         response_domain=response_domain, response_scale=response_scale, sigma=sigma,
                         preset=preset, pg_source_profile=pg_source_profile,
                         penalty_input_domain=penalty_input_domain, **options)
        self._signature["formulation"] = geometry()
        self._signature["implementation_sources"][__name__] = sha256(Path(__file__).read_bytes()).hexdigest()
