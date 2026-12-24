"""Problem-side capability registry, solution-mechanism bleed guard, and RBAC joins."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .schemas import load_json_strict, require_valid_document
from .theories import TheoryRegistry

# Solution-mechanism tokens forbidden inside problem-side capability IDs/titles.
FORBIDDEN_MECHANISM_TOKENS: frozenset[str] = frozenset({
    "joint2",
    "joint_memvis",
    "memvis",
    "softmin",
    "gmix",
    "shared_net",
    "sharednet",
    "cycle28",
    "bcap",
    "b_cap",
    "bispf",
    "unified",
    "unified_v22",
    "unified_v21",
    "unified_v20",
    "unified_v17",
    "pcgrad",
    "cagrad",
    "steering_vector",
    "lora_plus",
    "dual_ridge",
    "jev",
    "mercury",
    "adam",
    "muon",
    "sinkhorn",
    "kvothe",
    "rpgan",
    "vicreg",
    "dualnorm",
    "openai",
    "nanogpt",
})

FORBIDDEN_MECHANISM_PHRASES: tuple[str, ...] = (
    "shared mixing net",
    "shared mixing mlp",
    "antisymmetrized comparator",
    "soft-min pooling",
    "softmin pooling",
    "spectral norm",
    "steering vector",
    "gradient surgery",
    "dual ridge",
    "unified v22",
    "unified v21",
    "unified v20",
    "unified v17",
    "b_cap penalty",
    "jev rubric",
    "openai judge",
)

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


class CapabilityBleedError(ValueError):
    """Raised when a capability ID or title embeds solution-mechanism names."""


def check_bleed_guard(cap_id: str, title: str) -> list[str]:
    """Return list of bleed violations if *cap_id* or *title* mentions solution mechanisms."""
    violations: list[str] = []
    for label, text in (("id", cap_id), ("title", title)):
        lowered = text.lower()
        # Check exact underscore-joined identifiers AND split atomic tokens.
        raw_parts = set(re.split(r"[\s\-/:,().]+", lowered))
        atomic_tokens = {tok for tok in _TOKEN_SPLIT_RE.split(lowered) if tok}
        candidates = raw_parts | atomic_tokens
        for tok in sorted(FORBIDDEN_MECHANISM_TOKENS):
            if tok in candidates or (len(tok) >= 4 and "_" in tok and tok in lowered):
                violations.append(f"capability {label} {text!r} contains forbidden mechanism token {tok!r}")
        for phrase in FORBIDDEN_MECHANISM_PHRASES:
            if phrase in lowered:
                violations.append(f"capability {label} {text!r} contains forbidden mechanism phrase {phrase!r}")
    return violations


@dataclass(frozen=True)
class Capability:
    id: str
    title: str
    description: str
    track: str
    seat: str
    modalities: tuple[str, ...]
    primary_observables: tuple[str, ...]
    bypass_risks: tuple[str, ...]
    theory_ids: tuple[str, ...]
    required_host_prereqs: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Capability:
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            description=str(data["description"]),
            track=str(data["track"]),
            seat=str(data["seat"]),
            modalities=tuple(str(m) for m in data["modalities"]),
            primary_observables=tuple(str(o) for o in data["primary_observables"]),
            bypass_risks=tuple(str(r) for r in data["bypass_risks"]),
            theory_ids=tuple(str(t) for t in data.get("theory_ids", [])),
            required_host_prereqs=tuple(str(p) for p in data.get("required_host_prereqs", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "track": self.track,
            "seat": self.seat,
            "modalities": list(self.modalities),
            "primary_observables": list(self.primary_observables),
            "bypass_risks": list(self.bypass_risks),
            "theory_ids": list(self.theory_ids),
        }
        if self.required_host_prereqs:
            out["required_host_prereqs"] = list(self.required_host_prereqs)
        return out


@dataclass
class CapabilityRegistry:
    capabilities: dict[str, Capability] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, doc: dict[str, Any], *, enforce_bleed_guard: bool = True) -> CapabilityRegistry:
        require_valid_document(doc, expected_schema="psf-capabilities-v1")
        caps: dict[str, Capability] = {}
        bleed_errors: list[str] = []
        for raw in doc["capabilities"]:
            cap = Capability.from_dict(raw)
            if enforce_bleed_guard:
                bleed_errors.extend(check_bleed_guard(cap.id, cap.title))
            caps[cap.id] = cap
        if bleed_errors:
            raise CapabilityBleedError("; ".join(bleed_errors))
        return cls(caps)

    @classmethod
    def load(cls, path: str | Path, *, enforce_bleed_guard: bool = True) -> CapabilityRegistry:
        return cls.from_dict(load_json_strict(path), enforce_bleed_guard=enforce_bleed_guard)

    def get(self, cap_id: str) -> Capability | None:
        return self.capabilities.get(cap_id)

    def search(self, query: str) -> list[Capability]:
        needle = query.lower().strip()
        hits: list[Capability] = []
        for cap in self.capabilities.values():
            hay = " ".join([
                cap.id,
                cap.title,
                cap.description,
                cap.track,
                cap.seat,
                " ".join(cap.modalities),
                " ".join(cap.theory_ids),
            ]).lower()
            if needle in hay:
                hits.append(cap)
        return hits

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "psf-capabilities-v1",
            "capabilities": [self.capabilities[k].to_dict() for k in sorted(self.capabilities)],
        }


def deduce_probe_theories(
    probe: Any,
    capabilities: CapabilityRegistry,
    theories: TheoryRegistry,
) -> list[str]:
    """Dynamically derive governing theory IDs for *probe* via its capability links.

    Refactoring theory definitions requires zero probe edits.
    """
    cap_ids = set(getattr(probe, "isolates", ())) | set(getattr(probe, "exercises", ()))
    derived: set[str] = set()
    for cap_id in cap_ids:
        cap = capabilities.get(cap_id)
        if cap is not None:
            derived.update(cap.theory_ids)
        for theory in theories.by_capability(cap_id):
            derived.add(theory.id)
    return sorted(tid for tid in derived if tid in theories.theories)


def deduce_theory_probes(
    theory_id: str,
    capabilities: CapabilityRegistry,
    theories: TheoryRegistry,
    probes: Iterable[Any],
) -> dict[str, list[str]]:
    """Dynamically derive isolating and exercising probes for *theory_id*."""
    theory = theories.get(theory_id)
    cap_ids: set[str] = set(theory.capabilities) if theory else set()
    for cap in capabilities.capabilities.values():
        if theory_id in cap.theory_ids:
            cap_ids.add(cap.id)
    isolating: set[str] = set()
    exercising: set[str] = set()
    for probe in probes:
        pid = probe.probe_id
        if set(probe.isolates) & cap_ids:
            isolating.add(pid)
        if set(probe.exercises) & cap_ids:
            exercising.add(pid)
    return {"isolating": sorted(isolating), "exercising": sorted(exercising)}


def compute_capability_coverage(
    capabilities: CapabilityRegistry,
    probes: Iterable[Any],
    *,
    witness_verified_pairs: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Separate active-suite witnessed isolation from diagnostic-only coverage.

    Closes ParticleGAN Forge's 12-blind-spot gap where diagnostic isolators
    masked missing active-suite coverage.
    """
    probe_list = list(probes)
    active_isolated: dict[str, list[str]] = {cid: [] for cid in sorted(capabilities.capabilities)}
    diagnostic_isolated: dict[str, list[str]] = {cid: [] for cid in sorted(capabilities.capabilities)}
    exercised: dict[str, list[str]] = {cid: [] for cid in sorted(capabilities.capabilities)}

    for probe in probe_list:
        for cid in probe.isolates:
            if cid not in capabilities.capabilities:
                continue
            if witness_verified_pairs is not None and (probe.probe_id, cid) not in witness_verified_pairs:
                # Unwitnessed isolate is mechanically demoted to exercise-only!
                exercised[cid].append(probe.probe_id)
                continue
            if probe.suite == "active":
                active_isolated[cid].append(probe.probe_id)
            else:
                diagnostic_isolated[cid].append(probe.probe_id)
        for cid in probe.exercises:
            if cid in capabilities.capabilities:
                exercised[cid].append(probe.probe_id)

    blind_spots: list[str] = []
    diagnostic_only: list[str] = []
    uncovered: list[str] = []
    per_capability: dict[str, dict[str, Any]] = {}

    for cid in sorted(capabilities.capabilities):
        act = sorted(set(active_isolated[cid]))
        diag = sorted(set(diagnostic_isolated[cid]))
        ex = sorted(set(exercised[cid]))
        is_blind_spot = len(act) == 0
        if is_blind_spot:
            blind_spots.append(cid)
            if diag:
                diagnostic_only.append(cid)
            elif not ex:
                uncovered.append(cid)
        per_capability[cid] = {
            "active_isolators": act,
            "diagnostic_isolators": diag,
            "exercisers": ex,
            "active_suite_covered": not is_blind_spot,
            "status": (
                "active_isolated"
                if act
                else ("diagnostic_only_blind_spot" if diag else ("exercised_only_blind_spot" if ex else "uncovered_blind_spot"))
            ),
        }

    total = len(capabilities.capabilities)
    covered = total - len(blind_spots)
    return {
        "total_capabilities": total,
        "active_suite_covered_count": covered,
        "active_suite_blind_spot_count": len(blind_spots),
        "active_suite_blind_spots": blind_spots,
        "diagnostic_only_capabilities": diagnostic_only,
        "uncovered_capabilities": uncovered,
        "per_capability": per_capability,
    }


def check_crosswalk(
    theories: TheoryRegistry,
    capabilities: CapabilityRegistry,
    probes: Iterable[Any],
) -> list[str]:
    """Verify referential integrity across Theories <-> Capabilities <-> Probes."""
    errors: list[str] = []
    for tid, theory in sorted(theories.theories.items()):
        for cid in theory.capabilities:
            if cid not in capabilities.capabilities:
                errors.append(f"theory {tid!r} references unknown capability {cid!r}")
    for cid, cap in sorted(capabilities.capabilities.items()):
        bleed = check_bleed_guard(cap.id, cap.title)
        errors.extend(bleed)
        for tid in cap.theory_ids:
            if tid not in theories.theories:
                errors.append(f"capability {cid!r} references unknown theory {tid!r}")
    for probe in probes:
        for cid in probe.isolates:
            if cid not in capabilities.capabilities:
                errors.append(f"probe {probe.probe_id!r} isolates unknown capability {cid!r}")
        for cid in probe.exercises:
            if cid not in capabilities.capabilities:
                errors.append(f"probe {probe.probe_id!r} exercises unknown capability {cid!r}")
    return errors
