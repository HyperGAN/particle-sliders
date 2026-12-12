"""Plugin-first, artifact-centric research framework for particle-sliders."""

from __future__ import annotations

__version__ = "0.1.0"

CANONICAL_BRANCH = "develop"

from .boundary import (
    BOUNDARY_REGISTRY,
    BoundaryViolation,
    BoundaryViolationError,
    FieldOwner,
    check_boundary_ast,
    check_steering_guard,
    ownership_receipt,
    technique_signature,
    validate_boundary_registry,
)
from .schemas import (
    KNOWN_SCHEMAS,
    SchemaValidationError,
    canonical_bytes,
    canonical_json,
    require_valid_document,
    sha256_bytes,
    sha256_canonical,
    sha256_file,
    validate_document,
)

__all__ = [
    "__version__",
    "CANONICAL_BRANCH",
    "BOUNDARY_REGISTRY",
    "BoundaryViolation",
    "BoundaryViolationError",
    "FieldOwner",
    "KNOWN_SCHEMAS",
    "SchemaValidationError",
    "canonical_bytes",
    "canonical_json",
    "check_boundary_ast",
    "check_steering_guard",
    "ownership_receipt",
    "require_valid_document",
    "sha256_bytes",
    "sha256_canonical",
    "sha256_file",
    "technique_signature",
    "validate_boundary_registry",
    "validate_document",
]
