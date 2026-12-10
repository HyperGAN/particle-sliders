"""Shared slider package; new image applications use ``particle_sliders.lifecycle``.

The root retains explicitly named historical engines for checkpoint/API
compatibility. Their objectives are not silently substituted for ConditionalParticleGAN.
"""
from importlib import import_module

_EXPORTS = {
    "BISPFGame": "bispf_game",
    "ConditionalParticleGAN": "engine",
    "ComponentInitialization": "initialization",
    "InitializationReceipt": "initialization",
    "initialize_fresh_components": "initialization",
    "fit_routed_down": "distillation",
    "EndpointGame": "endpoint_game",
    "endpoint_terms": "endpoint_game",
    "teacher_poles": "endpoint_game",
    "FormulationGame": "formulation_game",
    "dummy_features": "formulation_game",
    "run_formulation_game": "formulation_game",
    "WinningFormulation": "formulation",
    "gmix_architecture": "formulation",
    "gmix_formulation": "formulation",
    "gmix_recipe": "formulation",
    "joint_architecture": "formulation",
    "joint_formulation": "formulation",
    "joint2_architecture": "formulation",
    "joint_softmin_formulation": "formulation",
    "locked_shared_recipe": "formulation",
    "particle_gmix_1600_v2": "formulation",
    "particle_gmix_1600_raw": "formulation",
    "particle_joint_1600_v1": "formulation",
    "particle_joint2_r16_v1": "formulation",
    "particlegan_get_recipe": "formulation",
    "particlegan_locked_shared": "formulation",
    "winning_formulation": "formulation",
    "GradRegularizer": "grad_regularizers",
    "GradientPenalty": "grad_regularizers",
    "SliderRecipe": "recipe",
    "require_same_critic": "recipe",
    "GlobalMixErrorCritic": "reference",
    "JointPairErrorCritic": "reference",
    "JointSoftMinPairErrorCritic": "reference",
    "joint_encoder": "reference",
    "RoutedMLP": "reference",
    "noise_std": "reference",
    "particle_vic": "reference",
    "rp_d_loss": "reference",
    "rp_g_loss": "reference",
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = _EXPORTS[name]
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))


__version__ = "0.17.0"

__all__ = [
    "BISPFGame",
    "ConditionalParticleGAN",
    "ComponentInitialization",
    "InitializationReceipt",
    "initialize_fresh_components",
    "EndpointGame",
    "FormulationGame",
    "GlobalMixErrorCritic",
    "GradRegularizer",
    "GradientPenalty",
    "JointPairErrorCritic",
    "JointSoftMinPairErrorCritic",
    "RoutedMLP",
    "SliderRecipe",
    "WinningFormulation",
    "endpoint_terms",
    "dummy_features",
    "fit_routed_down",
    "gmix_architecture",
    "gmix_formulation",
    "gmix_recipe",
    "joint_architecture",
    "joint_formulation",
    "joint2_architecture",
    "joint_softmin_formulation",
    "joint_encoder",
    "locked_shared_recipe",
    "noise_std",
    "particle_gmix_1600_v2",
    "particle_gmix_1600_raw",
    "particle_joint_1600_v1",
    "particle_joint2_r16_v1",
    "particle_vic",
    "particlegan_get_recipe",
    "particlegan_locked_shared",
    "require_same_critic",
    "rp_d_loss",
    "rp_g_loss",
    "run_formulation_game",
    "teacher_poles",
    "winning_formulation",
]
