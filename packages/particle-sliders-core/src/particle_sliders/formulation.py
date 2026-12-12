"""Product architecture plus the winning formulation overlay.

Import ``winning_formulation()`` from anima-particle-sliders,
krea2-particle-sliders, supra-concept-sliders, and any later
``*-particle-sliders`` product. Do not copy this module into a product repo.

Two architectures are stamped here:

* ``joint2`` — the current winner (particle-sliders leaderboard lane,
  2026-12-09 handoff, settled under ParticleGAN 0.17.0 / unified_v17):
  a shared-net rank-16 / f384 generator over a [256, 4] bank, sigma
  0.15, and the joint pair critic ``JointPairErrorCritic`` with MEAN
  pooling: the antisymmetrized comparator ("joint2") for plain fields
  and a single-pass mean over augmented [response, memory] positions
  ("joint-memvis") for fields with a memory channel. See
  ``particle_joint2_r16_v1``.
* ``joint`` — the RETIRED soft-min joint critic (``particle-joint-1600-v1``,
  crowned 2026-12-08 under 0.16.2, collapsed under 0.17.0). It stays
  available as ``joint_softmin_formulation()`` so checkpoints stamped
  with it restore with their original construction.
* ``gmix`` — the legacy architecture: routed particles and a
  global-mix critic (``GlobalMixErrorCritic``). It stays fully
  available; legacy checkpoints restore with their original gmix
  stamp via ``gmix_formulation()``. Do not retarget them.

The routed-particle generator, the relativistic paired game, the
losses, the gradient penalty and the noise schedule are shared by
both architectures and are not formulation variables. A formulation
overlay carries only parameters (caps, coefficients, learning rates,
particle counts, schedules); it may not restate architecture keys.
Swap the current winner in the ``CURRENT_FORMULATION`` block at the
bottom of this file. Products keep calling ``winning_formulation()``.
"""
from types import MappingProxyType

from ._release import DEFAULT_PRESET, PG_VERSION
from .grad_regularizers import GradientPenalty
from .recipe import SliderRecipe
from .reference import (
    GlobalMixErrorCritic,
    JointPairErrorCritic,
    JointSoftMinPairErrorCritic,
    RoutedMLP,
    noise_std,
    particle_vic,
    rp_d_loss,
    rp_g_loss,
)

# Fixed product architecture. Formulation overlays may not change these.
ARCHITECTURE_ID = "gmix"
ARCHITECTURE_FAMILY = "particle-gmix"
_ARCHITECTURE_SPEC = {
    "generator_objective": "paired_error_rpgan_plus_particle_vic",
    "critic": "gmix",
    "critic_tokens": 8,
    "critic_width": 48,
    "critic_layers": 1,
    "critic_heads": 4,
    "critic_score_bound": 8.0,
    "adapter_rank": 8,
    "adapter_alpha": 8.0,
    "adapter_width": 48,
    "router_width": 16,
}
ARCHITECTURE_SPEC_KEYS = frozenset(_ARCHITECTURE_SPEC)
# The 2D exam records the current parameter set as propose_only so it cannot
# retarget Music. That flag is not an exemption from the gmix architecture.
RESEARCH_EXAM_IS_PROPOSE_ONLY = True

# Winning architecture (leaderboard lane, crowned 2026-12-08). The critic
# change is architecture-level, not a parameter overlay: a single joint
# pair critic replaces the global mix. The crowned construction is the
# SINGLE-PASS joint critic with soft-min pooling (P-v7, 0.1033, harness
# method pairform-archg-s015-default, class PairedFormJointSoftMinCritic).
# Load-bearing properties: (1) per-position joint encoding (the global
# view scored 0.3786, B-16); (2) soft-min pooling over positions,
# temperature 0.5, live weights (mean pooling on the same base: the
# antisymmetrized comparator's 0.1067; single-pass with mean: 0.1164);
# (3) critic-visible memory positions pooled in the same soft-min
# (softmin-memvis, P-v8: paired 0.1037 / memory 0.0087, Batch 8);
# (4) fixed spectral-norm slope budget on the pair encoder
# (learned/flexible slope collapses — law L20). WARNING: soft-min does
# NOT stack on the antisymmetrized comparator — that composition
# FAILED in Batch 8 (0.1203). RECIPE's prose calls P-v7
# "antisymmetrized"; the class that produced the number is
# single-pass, and this stamp follows the class.
JOINT_ARCHITECTURE_ID = "joint"
JOINT_ARCHITECTURE_FAMILY = "particle-joint"
_JOINT_ARCHITECTURE_SPEC = {
    "generator_objective": "paired_error_rpgan_plus_particle_vic",
    "critic": "joint",
    "critic_width": 128,
    "critic_layers": 2,
    "critic_position_dim": 64,
    "critic_softmin_temp": 0.5,
    "critic_score_bound": 8.0,
    "adapter_rank": 8,
    "adapter_alpha": 8.0,
    "adapter_width": 48,
    "router_width": 16,
}
JOINT_ARCHITECTURE_SPEC_KEYS = frozenset(_JOINT_ARCHITECTURE_SPEC)

# Winning architecture (leaderboard lane handoff, 2026-12-09). Supersedes
# the soft-min ``joint`` architecture above. Settled under ParticleGAN
# 0.17.0 with unified_v17. The historical results below cover the
# architecture under that trainer. Fresh games now use unified_v20.
#   * Batch 18 re-settlement under 0.17.0: joint2 0.1073, joint-memvis
#     0.1029 / memory 0.0122 (both reproduce their pre-upgrade numbers);
#     the soft-min forms collapsed (joint-softmin 0.1421,
#     joint-softmin-memvis 0.1414, B-20).
#   * Batch 19, pooled n=6: joint-memvis paired 0.1038 vs joint2 0.1080,
#     better on all six seeds; joint-memvis memory 0.0126.
#   * Antisymmetrization is load-bearing in the mean-pooled family
#     (single-pass + mean 0.1164, Batch 5Z); soft-min does not stack on
#     the comparator (0.1203, Batch 8); a flattened global view 0.3786
#     (B-16).
# Generator: shared mixing net, rank 16, f384 (A-v11, arch-toy paired
# 0.0693). Rank 24 (A-v12, 0.0613) is proven in toy and deliberately not
# taken (Mikkel, 2026-12-09). Bank [256, 4] as in the kvothe challenger.
# Adversarial training only; MSE/KL/cosine are diagnostics.
JOINT2_ARCHITECTURE_ID = "joint2"
JOINT2_ARCHITECTURE_FAMILY = "particle-joint2"
_JOINT2_ARCHITECTURE_SPEC = {
    "generator_objective": "paired_error_rpgan_plus_particle_vic",
    "generator": "shared-net",
    "critic": "joint2",
    "critic_memory_form": "joint-memvis",
    "critic_pooling": "mean",
    "critic_width": 128,
    "critic_layers": 2,
    "critic_position_dim": 64,
    "critic_score_bound": 8.0,
    "adapter_rank": 16,
    "adapter_alpha": 8.0,
    "adapter_width": 384,
    "router_width": 16,
    "sigma": 0.15,
    "preset": DEFAULT_PRESET,
    "particlegan": PG_VERSION,
}
JOINT2_ARCHITECTURE_SPEC_KEYS = frozenset(_JOINT2_ARCHITECTURE_SPEC)
JOINT2_WINNER_SOURCE = (
    "particle-sliders leaderboard lane handoff (2026-12-09); reference classes "
    "PairedFormJointComparatorCritic and PairedFormJointMemVisCritic, code/toy_paired_lb.py"
)
JOINT2_WINNER_GATE = (
    "paired toy under ParticleGAN 0.17.0: joint2 0.1073 and joint-memvis 0.1029 / "
    "memory 0.0122 (Batch 18); joint-memvis 0.1038 vs joint2 0.1080 pooled n=6, "
    "memory 0.0126 (Batch 19); soft-min forms collapsed 0.1421/0.1414 (B-20); "
    "single-pass mean 0.1164 and global view 0.3786 refuted"
)
JOINT_WINNER_SOURCE = (
    "particle-sliders leaderboard lane, RECIPE.md 'THE DEFAULT' (2026-12-08); "
    "harness method pairform-archg-s015-default"
)
JOINT_WINNER_GATE = (
    "paired toy, frozen protocol, 3-seed means: single-pass joint + "
    "soft-min 0.1033 (P-v7); softmin-memvis paired 0.1037 / memory "
    "0.0087 (P-v8, Batch 8); comparator+softmin 0.1203 FAILED (Batch 8); "
    "antisymmetrized comparator (mean) 0.1067, single-pass mean 0.1164, "
    "scalar-difference control 0.1117 and global view 0.3786 refuted"
)

WINNER_SOURCE = "https://github.com/255BITS/ParticleGAN/pull/38"
RELATED_SEARCH = "https://github.com/255BITS/ParticleGAN/pull/39"
WINNER_GATE = "full live leaderboard: 9 trained toys and all 29 live bounds"

# Provisional formulation parameters. Keep in lockstep with V2_SPEC except
# propose_only and the architecture keys above.
GMIX_1600_FORMULATION_ID = "particle-gmix-1600-v2"
_GMIX_1600_PARAMETERS = {
    "recipe_name": "anneal-routed-particle-error-yue2-v1",
    "config_sha256": "1ef39a623505691b8710cd37cb768452cd79f6666d109614af297e9d270d88bb",
    "model_glue_reference": "df70ccb2ca8f532bdcc07a343fd12bec77362523",
    "g_lr": 0.0006,
    "d_lr": 0.0009,
    "particle_lr": 0.006,
    "betas": (0.0, 0.999),
    "schedule": "constant",
    "ema": 0.995,
    "parts": 128,
    "particle_dim": 4,
    "particle_vic_batch": 64,
    "particle_vic_target_std": 1.0,
    "particle_vic_eps": 1e-4,
    "vicreg_weight": 1.0,
    "adv_b_cap": 1.0,
    "adv_reg_kappa": 1.0,
    "penalty_lazy_k": 4,
    "penalty_method": "autograd",
    "penalty_anneal": "none",
    "cap_coordinates": "normalized_paired_error_plus_shared_gaussian",
    "target_normalization": "paired_edit_per_coordinate_std_median_rms_gain",
    "edit_rms_target": 1.0,
    "edit_noise_ratio": 0.28,
    "noise_start": "edit_rms/edit_noise_ratio",
    "noise_floor": 0.03,
    "noise_decay_steps": 1600,
    "noise_hold": "edit_rms*noise_hold_ratio",
    "noise_hold_ratio": 1.3,
    "adv_batch": 8,
    "sample_seeds": 128,
    "history_tokens": 32,
    "seedbank_sources": 512,
    "polarity": "unipolar",
    "lm_target": "faithful_plus_neu",
    "trained_scales": (1.0,),
    "recommended_range": (0.0, 1.0),
    "adv_weight": 1.0,
    "aux_weights": {
        "anchor_weight": 0.0,
        "cover_weight": 0.0,
        "fm_weight": 0.0,
        "end_weight": 0.0,
        "lyrichold_weight": 0.0,
        "plan_weight": 0.0,
        "pole_weight": 0.0,
    },
}

# Keys require() locks. Architecture keys are included so a product cannot
# swap the critic or the routed adapter while claiming this stamp.
FORMULATION_KEYS = frozenset({
    "generator_objective",
    "critic",
    "critic_tokens",
    "critic_width",
    "critic_layers",
    "critic_heads",
    "critic_score_bound",
    "betas",
    "schedule",
    "ema",
    "parts",
    "particle_dim",
    "particle_vic_batch",
    "particle_vic_target_std",
    "particle_vic_eps",
    "vicreg_weight",
    "adv_b_cap",
    "adv_reg_kappa",
    "penalty_lazy_k",
    "penalty_method",
    "penalty_anneal",
    "cap_coordinates",
    "target_normalization",
    "edit_rms_target",
    "edit_noise_ratio",
    "noise_start",
    "noise_floor",
    "noise_decay_steps",
    "noise_hold",
    "noise_hold_ratio",
    "polarity",
    "trained_scales",
    "recommended_range",
    "adapter_rank",
    "adapter_alpha",
    "adapter_width",
    "router_width",
    "adv_weight",
    "aux_weights",
})

# Backbone step size, batch, and data-budget fields. Products may override
# these through require(); they may not re-declare the game to do it.
MODEL_SURFACE_KEYS = frozenset({
    "g_lr",
    "d_lr",
    "particle_lr",
    "adv_batch",
    "sample_seeds",
    "history_tokens",
    "seedbank_sources",
})

# Identity of the golden record. Omitted keys are fine. Present keys must match.
PROVENANCE_KEYS = frozenset({
    "recipe_name",
    "config_sha256",
    "model_glue_reference",
    "lm_target",
})


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value):
    if isinstance(value, MappingProxyType):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple) and value and isinstance(value[0], (tuple, dict, MappingProxyType)):
        return tuple(_thaw(item) for item in value)
    return value


_ALL_ARCHITECTURE_SPEC_KEYS = (
    ARCHITECTURE_SPEC_KEYS | JOINT_ARCHITECTURE_SPEC_KEYS | JOINT2_ARCHITECTURE_SPEC_KEYS
)
# Locked parameter keys shared by every architecture: the old
# FORMULATION_KEYS minus the gmix architecture keys they carried.
_PARAMETER_LOCK_KEYS = frozenset(FORMULATION_KEYS - ARCHITECTURE_SPEC_KEYS)


class _Architecture:
    """One stamped architecture: id, family and its locked spec keys."""

    def __init__(self, architecture_id, family, spec):
        self.id = architecture_id
        self.family = family
        self.spec = dict(spec)
        self.keys = frozenset(spec)


_GMIX_ARCH = _Architecture(ARCHITECTURE_ID, ARCHITECTURE_FAMILY, _ARCHITECTURE_SPEC)
_JOINT_ARCH = _Architecture(JOINT_ARCHITECTURE_ID, JOINT_ARCHITECTURE_FAMILY, _JOINT_ARCHITECTURE_SPEC)
_JOINT2_ARCH = _Architecture(JOINT2_ARCHITECTURE_ID, JOINT2_ARCHITECTURE_FAMILY, _JOINT2_ARCHITECTURE_SPEC)


class FormulationParameters:
    """Swappable parameter overlay. Does not include any architecture."""

    def __init__(self, formulation_id, parameters, *, winner_source=None,
                 related_search=None, winner_gate=None):
        clash = _ALL_ARCHITECTURE_SPEC_KEYS & set(parameters)
        if clash:
            raise RuntimeError(f"formulation overlay restates architecture keys: {sorted(clash)}")
        self.id = formulation_id
        self.parameters = _freeze(dict(parameters))
        self.provisional = False
        self.winner_source = winner_source
        self.related_search = related_search
        self.winner_gate = winner_gate


class WinningFormulation:
    """One architecture plus one formulation overlay. Products use ``winning_formulation()``.

    ``architecture`` defaults to the legacy gmix architecture so existing
    constructions keep their exact stamp; the crowned winner passes the
    joint architecture explicitly (see ``joint_formulation()``).
    """

    def __init__(self, formulation, architecture=None):
        arch = _GMIX_ARCH if architecture is None else architecture
        overlap = FORMULATION_KEYS & MODEL_SURFACE_KEYS | FORMULATION_KEYS & PROVENANCE_KEYS | MODEL_SURFACE_KEYS & PROVENANCE_KEYS
        if overlap:
            raise RuntimeError(f"stamp key classified twice: {sorted(overlap)}")
        formulation_keys = frozenset(_PARAMETER_LOCK_KEYS | arch.keys)
        parameters = dict(formulation.parameters)
        spec = {**arch.spec, **parameters}
        covered = formulation_keys | MODEL_SURFACE_KEYS | PROVENANCE_KEYS
        if covered != set(spec):
            raise RuntimeError(
                f"stamp keys drifted from the classifier: missing={sorted(set(spec) - covered)} "
                f"extra={sorted(covered - set(spec))}"
            )
        self.architecture_id = arch.id
        self.family = arch.family
        self.architecture = _freeze({
            "architecture_id": arch.id,
            "family": arch.family,
            "adapter": "routed_particle",
            "game": arch.spec["generator_objective"],
            **arch.spec,
        })
        self.architecture_keys = arch.keys
        self.formulation_id = formulation.id
        self.formulation = formulation
        self.formulation_provisional = formulation.provisional
        self.id = arch.id
        self.spec = _freeze(spec)
        self.formulation_keys = formulation_keys
        self.parameter_keys = frozenset(parameters)
        self.model_surface_keys = MODEL_SURFACE_KEYS
        self.provenance_keys = PROVENANCE_KEYS
        self.winner_source = formulation.winner_source or WINNER_SOURCE
        self.related_search = formulation.related_search or RELATED_SEARCH
        self.winner_gate = formulation.winner_gate or WINNER_GATE

    def as_dict(self):
        """Plain copy of the golden record, including reference model-surface values."""
        return {key: _thaw(self.spec[key]) for key in self.spec}

    def require(self, actual):
        """Reject a product-local restatement that drifts from this stamp.

        Formulation keys are required and must match. Model-surface keys may
        differ. Provenance keys may be omitted; if present they must match.
        Any other key is a fork and raises.
        """
        if not isinstance(actual, dict):
            raise TypeError("winning formulation require() expects a dict of knobs")
        missing = sorted(self.formulation_keys - set(actual))
        if missing:
            raise ValueError(f"winning formulation {self.formulation_id} on {self.architecture_id} incomplete: {missing}")
        differences = {}
        for key in sorted(self.formulation_keys | (self.provenance_keys & set(actual))):
            if actual[key] != self.spec[key]:
                differences[key] = {"expected": _thaw(self.spec[key]), "actual": actual[key]}
        if differences:
            raise ValueError(
                f"winning formulation drift ({self.architecture_id}/{self.formulation_id}): {differences}. "
                "Change the stamp in HyperGAN/particle-sliders; do not fork it in a product repo."
            )
        unknown = sorted(set(actual) - self.formulation_keys - self.model_surface_keys - self.provenance_keys)
        if unknown:
            raise ValueError(f"unknown formulation knobs (possible fork): {unknown}")
        return self

    def regularizer(self):
        """ParticleGAN ``GradientPenalty`` ``b_cap`` at this stamp's coeff/kappa/lazy.

        Backed by the ``particlegan`` develop API (``GradientPenalty`` /
        ``GradRegularizer`` alias). Products that still import
        ``GradRegularizer`` from ``particle_sliders`` keep working.
        """
        return GradientPenalty(
            arm="b_cap",
            coeff=float(self.spec["adv_b_cap"]),
            kappa=float(self.spec["adv_reg_kappa"]),
            norm="l2",
            lazy_k=int(self.spec["penalty_lazy_k"]),
            method=str(self.spec["penalty_method"]),
            target_anneal=str(self.spec["penalty_anneal"]),
        )

    def bridge(self):
        """Routed particle MLP at the stamp's rank, width, and particle dimension."""
        rank = int(self.spec["adapter_rank"])
        return RoutedMLP(
            rank,
            rank,
            z_dim=int(self.spec["particle_dim"]),
            width=int(self.spec["adapter_width"]),
            router_width=int(self.spec["router_width"]),
        )

    def critic(self, targets, neutrals=None, *, position_dim=None, memory_dim=0):
        """Critic at this stamp's architecture geometry.

        gmix stamps build the legacy ``GlobalMixErrorCritic``. joint2
        stamps build ``JointPairErrorCritic``: ``position_dim`` overrides
        the stamp's per-position width for a product field with a native
        position geometry, and ``memory_dim`` marks a trailing memory
        channel; with it the critic is the single-pass joint-memvis form,
        without it the antisymmetrized joint2 comparator. The retired
        ``joint`` (soft-min) stamp builds ``JointSoftMinPairErrorCritic``.
        """
        if self.spec["critic"] == "gmix":
            return GlobalMixErrorCritic(
                targets,
                neutrals=neutrals,
                tokens=int(self.spec["critic_tokens"]),
                width=int(self.spec["critic_width"]),
                layers=int(self.spec["critic_layers"]),
                heads=int(self.spec["critic_heads"]),
                score_bound=float(self.spec["critic_score_bound"]),
            )
        if self.spec["critic"] == "joint2":
            return JointPairErrorCritic(
                targets,
                neutrals=neutrals,
                position_dim=int(self.spec["critic_position_dim"] if position_dim is None else position_dim),
                width=int(self.spec["critic_width"]),
                depth=int(self.spec["critic_layers"]),
                memory_dim=int(memory_dim),
                score_bound=float(self.spec["critic_score_bound"]),
            )
        if self.spec["critic"] == "joint":
            return JointSoftMinPairErrorCritic(
                targets,
                neutrals=neutrals,
                position_dim=int(self.spec["critic_position_dim"] if position_dim is None else position_dim),
                width=int(self.spec["critic_width"]),
                depth=int(self.spec["critic_layers"]),
                softmin_temp=float(self.spec["critic_softmin_temp"]),
                memory_dim=int(memory_dim),
                score_bound=float(self.spec["critic_score_bound"]),
            )
        raise ValueError(f"stamp critic {self.spec['critic']!r} has no builder")

    def noise_std_at(self, step, edit_rms):
        """Noise std at ``step``.

        joint2 fixes sigma at 0.15 (architecture key ``sigma``); the older
        stamps use the shared geometric curve for their horizon and hold.
        """
        if "sigma" in self.architecture_keys:
            return float(self.spec["sigma"])
        edit_rms = float(edit_rms)
        start = max(edit_rms / float(self.spec["edit_noise_ratio"]), float(self.spec["noise_floor"]))
        hold = edit_rms * float(self.spec["noise_hold_ratio"])
        return noise_std(step, start=start, decay_steps=self.spec["noise_decay_steps"], hold=hold)

    def losses(self):
        """Relativistic paired losses and the particle VIC term. Do not reimplement."""
        return rp_d_loss, rp_g_loss, particle_vic


_GMIX_ARCHITECTURE = _freeze({
    "architecture_id": ARCHITECTURE_ID,
    "family": ARCHITECTURE_FAMILY,
    "adapter": "routed_particle",
    "game": _ARCHITECTURE_SPEC["generator_objective"],
    **_ARCHITECTURE_SPEC,
})
_GMIX_1600 = FormulationParameters(GMIX_1600_FORMULATION_ID, _GMIX_1600_PARAMETERS)
_GMIX_1600_RAW = FormulationParameters("particle-gmix-1600-v2-raw", {**_GMIX_1600_PARAMETERS, "ema": None})

# Joint winner overlay. Training parameters carry over from the raw gmix
# record unchanged (caps, coefficients, learning rates, particle counts,
# noise schedule — the game did not change; the critic architecture did).
# Provenance is this overlay's own: the recipe name is the leaderboard
# method, the config hash is the sha256 of the canonical parameter set
# below, and the glue reference is the harness method that crowned it.
JOINT_1600_FORMULATION_ID = "particle-joint-1600-v1"


def _overlay_config_sha(parameters):
    import hashlib
    import json

    payload = {key: value for key, value in parameters.items() if key not in PROVENANCE_KEYS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


_JOINT_1600_PARAMETERS = {
    **_GMIX_1600_PARAMETERS,
    "ema": None,
    "recipe_name": "leaderboard-joint-softmin-v1",
    "model_glue_reference": "pairform-archg-s015-default",
}
_JOINT_1600_PARAMETERS["config_sha256"] = _overlay_config_sha(_JOINT_1600_PARAMETERS)
_JOINT_1600 = FormulationParameters(
    JOINT_1600_FORMULATION_ID,
    _JOINT_1600_PARAMETERS,
    winner_source=JOINT_WINNER_SOURCE,
    related_search="particle-sliders leaderboard lane, Batches 5-8 (joint-base program)",
    winner_gate=JOINT_WINNER_GATE,
)

_JOINT_ARCHITECTURE = _freeze({
    "architecture_id": JOINT_ARCHITECTURE_ID,
    "family": JOINT_ARCHITECTURE_FAMILY,
    "adapter": "routed_particle",
    "game": _JOINT_ARCHITECTURE_SPEC["generator_objective"],
    **_JOINT_ARCHITECTURE_SPEC,
})


# joint2 winner overlay (2026-12-09). Training parameters carry over from
# the 1600-v1 raw record unchanged except the particle bank, which is
# [256, 4] as in the challenger record (spec section 6, item 5). The game,
# caps, coefficients and learning rates did not change.
JOINT2_FORMULATION_ID = "particle-joint2-r16-v1"
_JOINT2_PARAMETERS = {
    **_JOINT_1600_PARAMETERS,
    "parts": 256,
    "particle_dim": 4,
    "recipe_name": "leaderboard-joint2-memvis-sharednet-r16-v1",
    "model_glue_reference": "PairedFormJointComparatorCritic+PairedFormJointMemVisCritic",
}
_JOINT2_PARAMETERS.pop("config_sha256")
_JOINT2_PARAMETERS["config_sha256"] = _overlay_config_sha(_JOINT2_PARAMETERS)
_JOINT2 = FormulationParameters(
    JOINT2_FORMULATION_ID,
    _JOINT2_PARAMETERS,
    winner_source=JOINT2_WINNER_SOURCE,
    related_search="particle-sliders leaderboard lane, Batches 18-19 (PG 0.17.0 re-settlement)",
    winner_gate=JOINT2_WINNER_GATE,
)

_JOINT2_ARCHITECTURE = _freeze({
    "architecture_id": JOINT2_ARCHITECTURE_ID,
    "family": JOINT2_ARCHITECTURE_FAMILY,
    "adapter": "routed_particle",
    "game": _JOINT2_ARCHITECTURE_SPEC["generator_objective"],
    **_JOINT2_ARCHITECTURE_SPEC,
})


def gmix_architecture():
    """Fixed product architecture: routed particles and a global-mix critic."""
    return _GMIX_ARCHITECTURE


def gmix_recipe():
    """Alias of :func:`gmix_architecture`. The gmix structure is not a swappable placeholder."""
    return gmix_architecture()


def joint_architecture():
    """Retired soft-min joint architecture (``particle-joint-1600-v1``)."""
    return _JOINT_ARCHITECTURE


def joint2_architecture():
    """Winning product architecture: shared-net rank 16 and the joint2 critic."""
    return _JOINT2_ARCHITECTURE


def particle_joint_1600_v1():
    """Retired soft-min formulation parameters (crowned 2026-12-08 under 0.16.2).

    Same training parameters as the raw gmix record; the win was the
    soft-min joint critic architecture it was stamped with. Superseded by
    ``particle_joint2_r16_v1``; kept so its checkpoints restore.
    """
    return _JOINT_1600


def particle_joint2_r16_v1():
    """Winning formulation parameters (leaderboard handoff, 2026-12-09)."""
    return _JOINT2


def joint_softmin_formulation():
    """Retired soft-min joint stamp, exactly as shipped by core PRs #648/#649.

    Restore ``particle-joint-1600-v1`` checkpoints with this stamp; do not
    train new sliders on it.
    """
    return WinningFormulation(_JOINT_1600, _JOINT_ARCH)


def joint_formulation():
    """joint2 architecture with the winning overlay. What ``winning_formulation()`` returns."""
    return WinningFormulation(_JOINT2, _JOINT2_ARCH)


def gmix_formulation():
    """Legacy gmix architecture with the raw v2 overlay, exactly as previously stamped.

    Restore legacy checkpoints with this stamp; do not retarget them to
    the joint architecture.
    """
    return WinningFormulation(_GMIX_1600_RAW)


def particle_gmix_1600_v2():
    """Provisional formulation parameters from the Hub ``particle-gmix-1600-v2`` record.

    Caps, coefficients, learning rates, particle counts, and schedules. Not the
    architecture. Replaced when ParticleGAN #38 crowns a full-board winner.
    """
    return _GMIX_1600


def particle_gmix_1600_raw():
    """Raw-only derivative; the named historical v2 record remains unchanged."""
    return _GMIX_1600_RAW


def locked_shared_recipe():
    """Named endpoint recipe (Music Arm B / ``require_locked_shared``).

    VIC, noise, and feature matching are off. The teacher is ``faithful_guard_e``.
    Callable for a run that asks for that body. It is not the product
    architecture. ParticleGAN #38 updates ``CURRENT_FORMULATION`` on gmix.

    The endpoint's ``regularizer()`` is ParticleGAN ``GradientPenalty``. For the
    ParticleGAN develop locked stamp builders themselves, see
    :func:`particlegan_locked_shared`.
    """
    recipe = SliderRecipe()
    recipe.require_locked_shared()
    return recipe


def particlegan_locked_shared():
    """Historical frozen stamp fields plus upstream fixed cap/RpGAN builders.

    The retired upstream stamp records metadata. Restore legacy checkpoints
    with their original runtime.
    """
    from hypergan.backend import relativistic_loss
    from .legacy_compat import LEGACY_LOCKED_SHARED

    return {
        "stamp": LEGACY_LOCKED_SHARED,
        "b_cap": GradientPenalty(arm="b_cap", coeff=1., kappa=1.),
        "gan_loss": relativistic_loss(),
    }


def particlegan_get_recipe(name="gan", *, optimizer_dense_profile="auto", trainer=None, **overrides):
    """Upstream Recipe with the same shared dense policy as ConditionalParticleGAN.

    Implicit product recipes use Unified v20. Auto changes only the dense
    profile where supported. Returned Recipe owns all optimizer builders.
    """
    from .weight_policy import require_no_weight_ema
    decay = overrides.get("ema_decay")
    if decay != 0.0 or isinstance(decay, bool):
        require_no_weight_ema(decay)
    if decay is None:
        overrides.pop("ema_decay", None)
    from hypergan.backend import recipe as get_recipe
    from .optimizer_policy import configure_dense_profile

    if trainer is None and name in ("gan", "mog", "ddgan", "ddgan_mog", "ae_gan", "vae_gan", "ae_ddgan"):
        trainer = DEFAULT_PRESET
    recipe, _ = configure_dense_profile(get_recipe(name, trainer=trainer, **overrides), optimizer_dense_profile)
    return recipe


# ---------------------------------------------------------------------------
# Current winner: joint2 / joint-memvis on a shared-net rank-16 generator
# (leaderboard handoff 2026-12-09, settled under ParticleGAN 0.17.0). It
# supersedes the soft-min joint stamp (``joint_softmin_formulation()``)
# and the provisional gmix overlay (``gmix_formulation()``); both remain
# available for their legacy checkpoints. The export's ``.id``
# must equal CURRENT_FORMULATION_ID, and its parameters must not restate
# architecture keys. Products keep calling ``winning_formulation()``.
# ---------------------------------------------------------------------------
CURRENT_FORMULATION_ID = JOINT2_FORMULATION_ID
CURRENT_FORMULATION = particle_joint2_r16_v1
CURRENT_FORMULATION_PROVISIONAL = False

_OVERLAY = CURRENT_FORMULATION()
if getattr(_OVERLAY, "id", None) != CURRENT_FORMULATION_ID:
    raise RuntimeError(
        f"CURRENT_FORMULATION {CURRENT_FORMULATION!r} returned id {getattr(_OVERLAY, 'id', None)!r}, "
        f"expected {CURRENT_FORMULATION_ID!r}"
    )
_OVERLAY.provisional = CURRENT_FORMULATION_PROVISIONAL
_CURRENT = joint_formulation()


def winning_formulation():
    """Joint architecture with the winning formulation overlay.

    This is the only entry point products import.
    """
    return _CURRENT
