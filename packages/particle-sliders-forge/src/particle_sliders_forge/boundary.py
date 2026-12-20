"""Import-time exhaustive field ownership, steering guard, and AST/JSON scanner.

Finalized 2026-12-11 boundary policy:
- ``critic.form``, ``critic.pooling``, and stateless spectral norm are ratified
  under ``FieldOwner.CORE_ARCHITECTURE``.
- ParticleGAN adversarial loss, ``b_cap`` gradient penalty, regularizer
  (including ``regularizer.l2_alpha``), optimizer class, and ``ema_decay=None``
  are strictly ``FieldOwner.UPSTREAM_LOCKED``.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable, Mapping

from .schemas import format_sha256, sha256_canonical


class FieldOwner(StrEnum):
    UPSTREAM_LOCKED = "upstream_locked"
    CORE_ARCHITECTURE = "core_architecture"
    SLIDER_SEAT = "slider_seat"
    PRODUCT_TASK = "product_task"


class BoundaryViolationError(ValueError):
    """Raised when an override, candidate, or config breaches ownership boundaries."""


@dataclass(frozen=True)
class BoundaryViolation:
    path: str
    line: int
    rule: str
    field: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "rule": self.rule,
            "field": self.field,
            "detail": self.detail,
        }


VALID_OWNER_SEATS: dict[FieldOwner, frozenset[str]] = {
    FieldOwner.UPSTREAM_LOCKED: frozenset({"upstream"}),
    FieldOwner.CORE_ARCHITECTURE: frozenset({"core_critic", "core_adapter"}),
    FieldOwner.SLIDER_SEAT: frozenset({
        "collection",
        "targets",
        "lr_budget",
        "judge",
        "gate",
        "merge",
        "strength",
        "export",
        "removal",
        "diagnostic",
    }),
    FieldOwner.PRODUCT_TASK: frozenset({"product_task"}),
}

RETIRED_STEERING_MODULES = frozenset({"adaptive_steering.py", "prompt_steering.py"})
RETIRED_STEERING_STEMS = frozenset({"adaptive_steering", "prompt_steering"})

# Exhaustive field ownership registry across EngineConfig, AdapterSpec,
# CriticSpec, SearchSpace, and TrainingProfile.
BOUNDARY_REGISTRY: dict[str, tuple[FieldOwner, str]] = {
    # --- UPSTREAM_LOCKED (ParticleGAN game) ---
    "particlegan.version": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.preset": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.source_profile": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.ema_decay": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.loss": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.b_cap.coeff": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.b_cap.kappa": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.b_cap.norm": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.b_cap.lazy_k": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.b_cap.method": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.b_cap.target_anneal": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.regularizer.l2_alpha": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.regularizer.vicreg_weight": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.optimizer.class": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.optimizer.betas": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.gradient_processing": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    "particlegan.aux_losses": (FieldOwner.UPSTREAM_LOCKED, "upstream"),
    # --- CORE_ARCHITECTURE (ratified critic topology + adapter topology) ---
    "critic.form": (FieldOwner.CORE_ARCHITECTURE, "core_critic"),
    "critic.pooling": (FieldOwner.CORE_ARCHITECTURE, "core_critic"),
    "critic.spectral_norm": (FieldOwner.CORE_ARCHITECTURE, "core_critic"),
    "critic.width": (FieldOwner.CORE_ARCHITECTURE, "core_critic"),
    "critic.depth": (FieldOwner.CORE_ARCHITECTURE, "core_critic"),
    "critic.position_dim": (FieldOwner.CORE_ARCHITECTURE, "core_critic"),
    "critic.score_bound": (FieldOwner.CORE_ARCHITECTURE, "core_critic"),
    "critic.memory_dim": (FieldOwner.CORE_ARCHITECTURE, "core_critic"),
    "critic.softmin_temp": (FieldOwner.CORE_ARCHITECTURE, "core_critic"),
    "adapter.topology": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.rank": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.alpha": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.net_width": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.router_width": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.routing": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.shared_net": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.shared_cloud": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.particles": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.particle_dim": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.particle_temperature": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.zero_init_up": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.init_policy": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    "adapter.target_projections": (FieldOwner.CORE_ARCHITECTURE, "core_adapter"),
    # --- SLIDER_SEAT (9 active outside-boundary seats + diagnostic) ---
    "collection.admission_threshold": (FieldOwner.SLIDER_SEAT, "collection"),
    "collection.relax_step_pp": (FieldOwner.SLIDER_SEAT, "collection"),
    "collection.batch_size": (FieldOwner.SLIDER_SEAT, "collection"),
    "collection.ordering": (FieldOwner.SLIDER_SEAT, "collection"),
    "collection.replay_policy": (FieldOwner.SLIDER_SEAT, "collection"),
    "collection.max_examples": (FieldOwner.SLIDER_SEAT, "collection"),
    "targets.bg_floor": (FieldOwner.SLIDER_SEAT, "targets"),
    "targets.deflation_method": (FieldOwner.SLIDER_SEAT, "targets"),
    "targets.norm_refund": (FieldOwner.SLIDER_SEAT, "targets"),
    "targets.mask_mode": (FieldOwner.SLIDER_SEAT, "targets"),
    "targets.residual_anchor_quantile": (FieldOwner.SLIDER_SEAT, "targets"),
    "targets.residual_anchor_mode": (FieldOwner.SLIDER_SEAT, "targets"),
    "targets.response_scale": (FieldOwner.SLIDER_SEAT, "targets"),
    "targets.sigma": (FieldOwner.SLIDER_SEAT, "targets"),
    "lr_budget.generator_lr": (FieldOwner.SLIDER_SEAT, "lr_budget"),
    "lr_budget.critic_lr": (FieldOwner.SLIDER_SEAT, "lr_budget"),
    "lr_budget.particle_lr": (FieldOwner.SLIDER_SEAT, "lr_budget"),
    "lr_budget.schedule": (FieldOwner.SLIDER_SEAT, "lr_budget"),
    "lr_budget.total_updates": (FieldOwner.SLIDER_SEAT, "lr_budget"),
    "lr_budget.batch_size": (FieldOwner.SLIDER_SEAT, "lr_budget"),
    "lr_budget.warmup_steps": (FieldOwner.SLIDER_SEAT, "lr_budget"),
    "judge.provider": (FieldOwner.SLIDER_SEAT, "judge"),
    "judge.model": (FieldOwner.SLIDER_SEAT, "judge"),
    "judge.judge_id": (FieldOwner.SLIDER_SEAT, "judge"),
    "judge.rubric_sha256": (FieldOwner.SLIDER_SEAT, "judge"),
    "judge.tier": (FieldOwner.SLIDER_SEAT, "judge"),
    "judge.fixtures_ref": (FieldOwner.SLIDER_SEAT, "judge"),
    "judge.presentation_orders": (FieldOwner.SLIDER_SEAT, "judge"),
    "judge.subtle_preservation": (FieldOwner.SLIDER_SEAT, "judge"),
    "gate.catastrophic_fail_threshold": (FieldOwner.SLIDER_SEAT, "gate"),
    "gate.catastrophic_pass_threshold": (FieldOwner.SLIDER_SEAT, "gate"),
    "gate.max_unmeasured_cases": (FieldOwner.SLIDER_SEAT, "gate"),
    "gate.null_e95_floor": (FieldOwner.SLIDER_SEAT, "gate"),
    "gate.min_gain_floor": (FieldOwner.SLIDER_SEAT, "gate"),
    "merge.method": (FieldOwner.SLIDER_SEAT, "merge"),
    "merge.gamma": (FieldOwner.SLIDER_SEAT, "merge"),
    "merge.weights": (FieldOwner.SLIDER_SEAT, "merge"),
    "merge.overlap_threshold": (FieldOwner.SLIDER_SEAT, "merge"),
    "merge.anchor_fit": (FieldOwner.SLIDER_SEAT, "merge"),
    "merge.anchor_weight": (FieldOwner.SLIDER_SEAT, "merge"),
    "merge.ridge_lambda": (FieldOwner.SLIDER_SEAT, "merge"),
    "merge.budget_profile": (FieldOwner.SLIDER_SEAT, "merge"),
    "merge.repair_floor": (FieldOwner.SLIDER_SEAT, "merge"),
    "merge.repair_cap": (FieldOwner.SLIDER_SEAT, "merge"),
    "merge.storage_dtype": (FieldOwner.SLIDER_SEAT, "merge"),
    "merge.scalar_alpha": (FieldOwner.SLIDER_SEAT, "merge"),
    "strength.alpha": (FieldOwner.SLIDER_SEAT, "strength"),
    "strength.schedule_profile": (FieldOwner.SLIDER_SEAT, "strength"),
    "strength.interval_bounds": (FieldOwner.SLIDER_SEAT, "strength"),
    "strength.trained_scales": (FieldOwner.SLIDER_SEAT, "strength"),
    "strength.recommended_range": (FieldOwner.SLIDER_SEAT, "strength"),
    "export.format": (FieldOwner.SLIDER_SEAT, "export"),
    "export.peft_scaling": (FieldOwner.SLIDER_SEAT, "export"),
    "export.raw_weights_only": (FieldOwner.SLIDER_SEAT, "export"),
    "export.fuse_mode": (FieldOwner.SLIDER_SEAT, "export"),
    "removal.off_exact_parity": (FieldOwner.SLIDER_SEAT, "removal"),
    "removal.suppression_mode": (FieldOwner.SLIDER_SEAT, "removal"),
    "diagnostic.displacement_probe": (FieldOwner.SLIDER_SEAT, "diagnostic"),
    "diagnostic.layer_attribution": (FieldOwner.SLIDER_SEAT, "diagnostic"),
    # --- PRODUCT_TASK (host / modality / hardware profile) ---
    "product.repo": (FieldOwner.PRODUCT_TASK, "product_task"),
    "product.commit_sha": (FieldOwner.PRODUCT_TASK, "product_task"),
    "product.backbone": (FieldOwner.PRODUCT_TASK, "product_task"),
    "product.model_rev": (FieldOwner.PRODUCT_TASK, "product_task"),
    "product.modality": (FieldOwner.PRODUCT_TASK, "product_task"),
    "product.prompt_panel": (FieldOwner.PRODUCT_TASK, "product_task"),
    "product.render_sampler": (FieldOwner.PRODUCT_TASK, "product_task"),
    "product.response_domain": (FieldOwner.PRODUCT_TASK, "product_task"),
    "product.penalty_input_domain": (FieldOwner.PRODUCT_TASK, "product_task"),
    "product.native_geometry": (FieldOwner.PRODUCT_TASK, "product_task"),
    "product.memory_budget": (FieldOwner.PRODUCT_TASK, "product_task"),
    "product.runtime_python": (FieldOwner.PRODUCT_TASK, "product_task"),
}

# Canonical surface contracts checked exhaustively at import time.
CONFIG_SURFACES: dict[str, frozenset[str]] = {
    "EngineConfig": frozenset({
        "particlegan.version",
        "particlegan.preset",
        "particlegan.source_profile",
        "particlegan.ema_decay",
        "particlegan.loss",
        "particlegan.b_cap.coeff",
        "particlegan.b_cap.kappa",
        "particlegan.b_cap.norm",
        "particlegan.b_cap.lazy_k",
        "particlegan.b_cap.method",
        "particlegan.b_cap.target_anneal",
        "particlegan.regularizer.l2_alpha",
        "particlegan.regularizer.vicreg_weight",
        "particlegan.optimizer.class",
        "particlegan.optimizer.betas",
        "particlegan.gradient_processing",
        "particlegan.aux_losses",
        "targets.response_scale",
        "targets.sigma",
    }),
    "AdapterSpec": frozenset({
        "adapter.topology",
        "adapter.rank",
        "adapter.alpha",
        "adapter.net_width",
        "adapter.router_width",
        "adapter.routing",
        "adapter.shared_net",
        "adapter.shared_cloud",
        "adapter.particles",
        "adapter.particle_dim",
        "adapter.particle_temperature",
        "adapter.zero_init_up",
        "adapter.init_policy",
        "adapter.target_projections",
    }),
    "CriticSpec": frozenset({
        "critic.form",
        "critic.pooling",
        "critic.spectral_norm",
        "critic.width",
        "critic.depth",
        "critic.position_dim",
        "critic.score_bound",
        "critic.memory_dim",
        "critic.softmin_temp",
    }),
    "SearchSpace": frozenset({
        "lr_budget.generator_lr",
        "lr_budget.critic_lr",
        "lr_budget.particle_lr",
        "lr_budget.schedule",
        "lr_budget.total_updates",
        "lr_budget.batch_size",
        "lr_budget.warmup_steps",
        "strength.alpha",
        "strength.schedule_profile",
        "strength.interval_bounds",
        "targets.bg_floor",
        "targets.deflation_method",
        "collection.admission_threshold",
        "merge.gamma",
    }),
    "TrainingProfile": frozenset({
        "product.repo",
        "product.commit_sha",
        "product.backbone",
        "product.model_rev",
        "product.modality",
        "product.prompt_panel",
        "product.render_sampler",
        "product.response_domain",
        "product.penalty_input_domain",
        "product.native_geometry",
        "product.memory_budget",
        "product.runtime_python",
        "judge.provider",
        "judge.model",
        "judge.judge_id",
        "judge.tier",
        "judge.fixtures_ref",
        "gate.catastrophic_fail_threshold",
        "gate.catastrophic_pass_threshold",
        "gate.max_unmeasured_cases",
        "export.raw_weights_only",
    }),
}

FIELD_ALIASES: dict[str, str] = {
    "ema_decay": "particlegan.ema_decay",
    "regularizer.l2_alpha": "particlegan.regularizer.l2_alpha",
    "regularizer.vicreg_weight": "particlegan.regularizer.vicreg_weight",
    "lr.generator": "lr_budget.generator_lr",
    "lr.critic": "lr_budget.critic_lr",
    "lr.particle": "lr_budget.particle_lr",
    "particles.population": "adapter.particles",
    "particles.temperature": "adapter.particle_temperature",
    "b_cap": "particlegan.b_cap.coeff",
    "adv_b_cap": "particlegan.b_cap.coeff",
    "optimizer.class": "particlegan.optimizer.class",
    "loss": "particlegan.loss",
}

# Pure numeric tuning knobs excluded from structural technique_signature hashing
# so LR/alpha grid sweeps stay distinguishable from structural mechanism toggles.
NON_STRUCTURAL_TUNING_PREFIXES = ("lr_budget.", "strength.alpha", "product.")


def canonicalize_field_name(name: str) -> str:
    """Resolve parameter-search shorthand aliases to canonical registry keys."""
    return FIELD_ALIASES.get(name, name)


def lookup_field_owner(field_name: str) -> tuple[FieldOwner, str]:
    """Return ``(FieldOwner, seat)`` or raise :class:`BoundaryViolationError`."""
    canonical = canonicalize_field_name(field_name)
    entry = BOUNDARY_REGISTRY.get(canonical)
    if entry is None:
        raise BoundaryViolationError(f"undeclared configuration field {field_name!r} (canonical={canonical!r})")
    return entry


def validate_boundary_registry(
    extra_surfaces: Mapping[str, Iterable[str]] | None = None,
) -> dict[str, int]:
    """Exhaustively validate ``BOUNDARY_REGISTRY`` against all config surfaces.

    Called automatically at module import time and in CI. Raises
    :class:`BoundaryViolationError` if any surface knob is undeclared or any
    registry entry violates finalized ownership invariants.
    """
    counts: dict[str, int] = {owner.value: 0 for owner in FieldOwner}
    for field_name, pair in BOUNDARY_REGISTRY.items():
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise BoundaryViolationError(f"registry entry for {field_name!r} must be (FieldOwner, seat)")
        owner, seat = pair
        if not isinstance(owner, FieldOwner):
            raise BoundaryViolationError(f"invalid FieldOwner for {field_name!r}: {owner!r}")
        if seat not in VALID_OWNER_SEATS[owner]:
            raise BoundaryViolationError(f"seat {seat!r} is incompatible with owner {owner.value!r} on {field_name!r}")
        counts[owner.value] += 1

    # Enforce finalized 2026-12-11 architectural ratifications.
    for critic_key in ("critic.form", "critic.pooling", "critic.spectral_norm"):
        if BOUNDARY_REGISTRY.get(critic_key) != (FieldOwner.CORE_ARCHITECTURE, "core_critic"):
            raise BoundaryViolationError(f"{critic_key!r} must remain ratified under CORE_ARCHITECTURE/core_critic")
    for locked_key in (
        "particlegan.loss",
        "particlegan.b_cap.coeff",
        "particlegan.regularizer.l2_alpha",
        "particlegan.optimizer.class",
        "particlegan.ema_decay",
    ):
        if BOUNDARY_REGISTRY.get(locked_key) != (FieldOwner.UPSTREAM_LOCKED, "upstream"):
            raise BoundaryViolationError(f"{locked_key!r} must remain strictly UPSTREAM_LOCKED")

    surfaces = dict(CONFIG_SURFACES)
    if extra_surfaces:
        surfaces.update({k: frozenset(v) for k, v in extra_surfaces.items()})
    for surface_name, surface_fields in surfaces.items():
        missing = sorted(f for f in surface_fields if f not in BOUNDARY_REGISTRY)
        if missing:
            raise BoundaryViolationError(
                f"surface {surface_name!r} exposes undeclared fields outside BOUNDARY_REGISTRY: {missing}"
            )
    return counts


def check_steering_guard(
    *,
    mechanism_class: str | None = None,
    code_refs: Iterable[str] = (),
    seat: str | None = None,
) -> None:
    """Reject inference-time steering routes unless explicitly read-only ``diagnostic``."""
    if seat == "diagnostic":
        return
    if mechanism_class == "inference_steering":
        raise BoundaryViolationError(
            "blocked_steering: mechanism_class='inference_steering' is forbidden outside seat='diagnostic'"
        )
    for ref in code_refs:
        norm = str(ref).replace("\\", "/")
        for retired in RETIRED_STEERING_MODULES:
            if norm.endswith(f"/{retired}") or norm == retired or retired in norm.split(":"):
                raise BoundaryViolationError(
                    f"blocked_steering: candidate references retired steering module {retired!r} "
                    f"(seat={seat!r}; only seat='diagnostic' allowed)"
                )


def technique_signature(base_stamp_id: str, overrides: Mapping[str, Any]) -> str:
    """Compute a mechanism-boundary signature over structural overrides.

    Pure hyperparameter sweeps (``lr_budget.*``, ``strength.alpha``) leave the
    mechanism signature stable; toggling any ``CORE_ARCHITECTURE``,
    ``UPSTREAM_LOCKED``, or structural ``SLIDER_SEAT`` knob changes it.
    """
    structural: dict[str, Any] = {}
    owners_touched: set[str] = set()
    seats_touched: set[str] = set()
    for raw_key, value in sorted(overrides.items()):
        key = canonicalize_field_name(raw_key)
        owner, seat = lookup_field_owner(key)
        owners_touched.add(owner.value)
        seats_touched.add(seat)
        if not key.startswith(NON_STRUCTURAL_TUNING_PREFIXES):
            structural[key] = value
    payload = {
        "base_stamp_id": base_stamp_id,
        "structural_overrides": structural,
        "owners": sorted(owners_touched),
        "seats": sorted(seats_touched),
    }
    return format_sha256(sha256_canonical(payload))


def ownership_receipt(
    overrides: Mapping[str, Any],
    *,
    track: str,
    base_stamp_id: str = "particle-joint2-r16-v1",
    boundary_mode: str = "strict",
    mechanism_class: str | None = None,
    seat: str | None = None,
    code_refs: Iterable[str] = (),
) -> dict[str, Any]:
    """Validate *overrides* against track & boundary rules and emit an ownership receipt."""
    if boundary_mode not in ("strict", "upstream_settlement"):
        raise BoundaryViolationError(f"unknown boundary_mode: {boundary_mode!r}")
    if track not in ("slider_seat", "core_architecture", "upstream_settlement"):
        raise BoundaryViolationError(f"unknown track: {track!r}")
    if track == "upstream_settlement" and boundary_mode != "upstream_settlement":
        raise BoundaryViolationError("track='upstream_settlement' requires boundary_mode='upstream_settlement'")

    check_steering_guard(mechanism_class=mechanism_class, code_refs=code_refs, seat=seat)

    canonical_overrides: dict[str, Any] = {}
    classification: dict[str, dict[str, str]] = {}
    owners_touched: set[FieldOwner] = set()
    seats_touched: set[str] = set()

    for raw_key, value in sorted(overrides.items()):
        key = canonicalize_field_name(raw_key)
        owner, field_seat = lookup_field_owner(key)
        canonical_overrides[key] = value
        classification[key] = {"owner": owner.value, "seat": field_seat}
        owners_touched.add(owner)
        seats_touched.add(field_seat)

        if key == "particlegan.ema_decay" and boundary_mode == "strict" and value is not None:
            raise BoundaryViolationError(
                f"blocked_formulation: particlegan.ema_decay must be None in strict mode (got {value!r})"
            )
        if owner is FieldOwner.UPSTREAM_LOCKED and boundary_mode == "strict":
            # Explicitly declaring ema_decay=None is allowed as an invariant assertion;
            # any other UPSTREAM_LOCKED override is forbidden in strict mode.
            if not (key == "particlegan.ema_decay" and value is None):
                raise BoundaryViolationError(
                    f"blocked_formulation: field {key!r} is UPSTREAM_LOCKED and forbidden in boundary_mode='strict'"
                )
        if owner is FieldOwner.CORE_ARCHITECTURE and track == "slider_seat":
            raise BoundaryViolationError(
                f"blocked_track: field {key!r} belongs to CORE_ARCHITECTURE and cannot be modified in track='slider_seat'"
            )

    evidence_use = "upstream_settlement" if boundary_mode == "upstream_settlement" else "discovery"
    return {
        "base_stamp_id": base_stamp_id,
        "track": track,
        "boundary_mode": boundary_mode,
        "evidence_use": evidence_use,
        "owners_touched": sorted(o.value for o in owners_touched),
        "seats_touched": sorted(seats_touched),
        "fields": classification,
        "canonical_overrides_sha256": format_sha256(sha256_canonical(canonical_overrides)),
        "technique_signature": technique_signature(base_stamp_id, canonical_overrides),
    }


# ---------------------------------------------------------------------------
# AST & JSON formulation boundary scanner
# ---------------------------------------------------------------------------

def _is_locked_json_key(key: str) -> bool:
    canonical = canonicalize_field_name(key)
    if canonical in BOUNDARY_REGISTRY:
        return BOUNDARY_REGISTRY[canonical][0] is FieldOwner.UPSTREAM_LOCKED
    return (
        key.startswith("regularizer.")
        or key.startswith("particlegan.")
        or key in ("ema_decay", "ema", "b_cap", "adv_b_cap", "loss", "optimizer.class")
    )


def _scan_parameter_search_json(path: Path, repo_root: Path) -> list[BoundaryViolation]:
    violations: list[BoundaryViolation] = []
    rel = path.relative_to(repo_root).as_posix()
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [BoundaryViolation(rel, 1, "invalid_json", "", f"failed to parse JSON: {exc}")]
    if not isinstance(doc, dict):
        return violations

    text_lines = path.read_text(encoding="utf-8").splitlines()

    def _find_line(needle: str) -> int:
        quoted = f'"{needle}"'
        for idx, line in enumerate(text_lines, start=1):
            if quoted in line:
                return idx
        return 1

    space = doc.get("space", {})
    if isinstance(space, dict):
        for key in sorted(space):
            if _is_locked_json_key(key):
                violations.append(
                    BoundaryViolation(
                        path=rel,
                        line=_find_line(key),
                        rule="upstream_locked_search_space",
                        field=canonicalize_field_name(key),
                        detail=f"parameter search 'space' attempts to search UPSTREAM_LOCKED field {key!r}",
                    )
                )

    fixed = doc.get("fixed", {})
    if isinstance(fixed, dict):
        for key, val in sorted(fixed.items()):
            if not _is_locked_json_key(key):
                continue
            if key == "ema_decay" and val is None:
                continue
            # Parameter-search Space requires binding every backend capability
            # parameter exactly once. Pinning a regularizer to a positive
            # constant in `fixed` is valid; searching it (`space`) or zeroing it
            # (`fixed` <= 0) is blocked_formulation (01-admissibility.md:69).
            if key.startswith("regularizer."):
                if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                    continue
                violations.append(
                    BoundaryViolation(
                        path=rel,
                        line=_find_line(key),
                        rule="upstream_locked_regularizer_zero",
                        field=canonicalize_field_name(key),
                        detail=f"parameter search 'fixed' zeroes/disables UPSTREAM_LOCKED regularizer {key!r}={val!r}",
                    )
                )
                continue
            violations.append(
                BoundaryViolation(
                    path=rel,
                    line=_find_line(key),
                    rule="upstream_locked_fixed_override",
                    field=canonicalize_field_name(key),
                    detail=f"parameter search 'fixed' overrides UPSTREAM_LOCKED field {key!r}={val!r}",
                )
            )

    backend_opts = doc.get("backend_options", {})
    if isinstance(backend_opts, dict):
        if "ema_decay" in backend_opts and backend_opts["ema_decay"] is not None:
            violations.append(
                BoundaryViolation(
                    path=rel,
                    line=_find_line("ema_decay"),
                    rule="upstream_locked_ema_decay",
                    field="particlegan.ema_decay",
                    detail=f"backend_options.ema_decay must be null, got {backend_opts['ema_decay']!r}",
                )
            )
        for key, val in sorted(backend_opts.items()):
            if key != "ema_decay" and _is_locked_json_key(key):
                violations.append(
                    BoundaryViolation(
                        path=rel,
                        line=_find_line(key),
                        rule="upstream_locked_backend_option",
                        field=canonicalize_field_name(key),
                        detail=f"backend_options overrides UPSTREAM_LOCKED field {key!r}={val!r}",
                    )
                )
    return violations


def _is_zero_or_none_ast(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        if node.value is None:
            return True
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool) and node.value == 0:
            return True
    return False


def _scan_python_ast(path: Path, repo_root: Path) -> list[BoundaryViolation]:
    violations: list[BoundaryViolation] = []
    rel = path.relative_to(repo_root).as_posix()
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
    except (OSError, SyntaxError) as exc:
        return [BoundaryViolation(rel, 1, "python_parse_error", "", f"failed to parse AST: {exc}")]

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr

            for kw in node.keywords:
                if kw.arg == "ema_decay" and isinstance(kw.value, ast.Constant):
                    if not _is_zero_or_none_ast(kw.value):
                        violations.append(
                            BoundaryViolation(
                                path=rel,
                                line=getattr(kw, "lineno", node.lineno),
                                rule="upstream_locked_ema_decay",
                                field="particlegan.ema_decay",
                                detail=f"forbidden non-zero/non-None literal ema_decay={kw.value.value!r}",
                            )
                        )
                if func_name == "get_recipe" and kw.arg in ("loss", "optimizer", "optimizer_class", "b_cap", "l2_alpha"):
                    violations.append(
                        BoundaryViolation(
                            path=rel,
                            line=getattr(kw, "lineno", node.lineno),
                            rule="upstream_locked_recipe_override",
                            field=f"particlegan.{kw.arg}",
                            detail=f"get_recipe() call overrides UPSTREAM_LOCKED kwarg {kw.arg!r}",
                        )
                    )
                if kw.arg == "l2_alpha" and isinstance(kw.value, ast.Constant) and kw.value.value == 0:
                    violations.append(
                        BoundaryViolation(
                            path=rel,
                            line=getattr(kw, "lineno", node.lineno),
                            rule="upstream_locked_regularizer_zero",
                            field="particlegan.regularizer.l2_alpha",
                            detail="literal l2_alpha=0 disables locked ParticleGAN regularizer",
                        )
                    )

        # Detect forbidden active-code imports of retired steering-vector modules.
        if path.name not in RETIRED_STEERING_MODULES:
            if isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                hit = parts & RETIRED_STEERING_STEMS
                if hit:
                    violations.append(
                        BoundaryViolation(
                            path=rel,
                            line=node.lineno,
                            rule="blocked_steering_import",
                            field="steering_vector",
                            detail=f"active module imports retired steering module {sorted(hit)[0]!r}",
                        )
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is None:
                for alias in node.names:
                    if alias.name in RETIRED_STEERING_STEMS:
                        violations.append(
                            BoundaryViolation(
                                path=rel,
                                line=node.lineno,
                                rule="blocked_steering_import",
                                field="steering_vector",
                                detail=f"active module imports retired steering module {alias.name!r}",
                            )
                        )
    return violations


def check_boundary_ast(repo_root: str | Path) -> list[BoundaryViolation]:
    """Scan ``packages/particle-sliders-core/src`` and ``examples/parameter_search/``."""
    root = Path(repo_root).resolve()
    violations: list[BoundaryViolation] = []

    param_dir = root / "examples" / "parameter_search"
    if param_dir.is_dir():
        for json_path in sorted(param_dir.rglob("*.json")):
            violations.extend(_scan_parameter_search_json(json_path, root))

    core_pkg = root / "packages" / "particle-sliders-core" / "src" / "particle_sliders"
    if core_pkg.is_dir():
        for py_path in sorted(core_pkg.rglob("*.py")):
            rel_parts = py_path.relative_to(core_pkg).parts
            # Skip legacy unshipped textsliders/ tree (excluded by _core_build.py).
            if "textsliders" in rel_parts or "provenance_sources" in rel_parts:
                continue
            violations.extend(_scan_python_ast(py_path, root))

    return violations


# Execute exhaustive ownership validation at import time (fail closed).
validate_boundary_registry()
