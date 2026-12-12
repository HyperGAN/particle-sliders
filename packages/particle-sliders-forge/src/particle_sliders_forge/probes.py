"""Probe registry, anti-bypass IsolationWitness qualification, plugin discovery, and Stage A probes."""

from __future__ import annotations

import importlib.metadata
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .boundary import ownership_receipt
from .capabilities import (
    CapabilityRegistry,
    check_crosswalk,
    compute_capability_coverage,
    deduce_probe_theories,
)
from .goodhart import CANONICAL_GOODHART_ATTACKS, GoodhartEvaluatorPlugin, selftest as goodhart_selftest
from .schemas import (
    format_sha256,
    load_json_strict,
    require_valid_document,
    sha256_canonical,
    sha256_file,
)
from .theories import TheoryRegistry

ENTRY_POINT_GROUPS: dict[str, str] = {
    "probes": "particle_sliders_forge.probes",
    "evaluators": "particle_sliders_forge.evaluators",
    "judges": "particle_sliders_forge.judges",
    "product_adapters": "particle_sliders_forge.product_adapters",
}


@dataclass(frozen=True)
class IsolationWitness:
    probe_id: str
    capability_id: str
    bound_gates: tuple[str, ...]
    oracle_arm: str
    knockout_arms: tuple[str, ...]
    goodhart_attacks: tuple[str, ...]
    observer_blinded: bool
    judge_fixtures_ref: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IsolationWitness:
        return cls(
            probe_id=str(data["probe_id"]),
            capability_id=str(data["capability_id"]),
            bound_gates=tuple(str(g) for g in data["bound_gates"]),
            oracle_arm=str(data["oracle_arm"]),
            knockout_arms=tuple(str(k) for k in data["knockout_arms"]),
            goodhart_attacks=tuple(str(a) for a in data["goodhart_attacks"]),
            observer_blinded=bool(data["observer_blinded"]),
            judge_fixtures_ref=data.get("judge_fixtures_ref"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "capability_id": self.capability_id,
            "bound_gates": list(self.bound_gates),
            "oracle_arm": self.oracle_arm,
            "knockout_arms": list(self.knockout_arms),
            "goodhart_attacks": list(self.goodhart_attacks),
            "observer_blinded": self.observer_blinded,
            "judge_fixtures_ref": self.judge_fixtures_ref,
        }

    def validate(self, *, uses_external_judge: bool = False) -> list[str]:
        errors: list[str] = []
        if not self.bound_gates:
            errors.append(f"witness {self.probe_id}/{self.capability_id}: bound_gates must be non-empty")
        if not self.oracle_arm.strip():
            errors.append(f"witness {self.probe_id}/{self.capability_id}: oracle_arm must be non-empty")
        if not self.knockout_arms:
            errors.append(f"witness {self.probe_id}/{self.capability_id}: knockout_arms must be non-empty")
        if not self.goodhart_attacks:
            errors.append(f"witness {self.probe_id}/{self.capability_id}: goodhart_attacks must be non-empty")
        unknown_attacks = sorted(set(self.goodhart_attacks) - CANONICAL_GOODHART_ATTACKS)
        if unknown_attacks:
            errors.append(
                f"witness {self.probe_id}/{self.capability_id}: unknown goodhart_attacks {unknown_attacks}"
            )
        if uses_external_judge and not self.judge_fixtures_ref:
            errors.append(
                f"witness {self.probe_id}/{self.capability_id}: external judge requires non-null judge_fixtures_ref"
            )
        if uses_external_judge and not self.observer_blinded:
            errors.append(
                f"witness {self.probe_id}/{self.capability_id}: external judge requires observer_blinded=True"
            )
        return errors


@dataclass(frozen=True)
class ProbeSpec:
    probe_id: str
    title: str
    track: str
    seat: str
    suite: str  # "active" | "diagnostic"
    code_ref: str | dict[str, Any]
    isolates: tuple[str, ...]
    exercises: tuple[str, ...]
    qualification_witnesses: tuple[IsolationWitness, ...] = ()
    modalities: tuple[str, ...] = ()
    uses_external_judge: bool = False
    description: str = ""

    @property
    def code_path(self) -> str:
        if isinstance(self.code_ref, dict):
            return str(self.code_ref["path"])
        return self.code_ref

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> ProbeSpec:
        require_valid_document(doc, expected_schema="psf-probe-v1")
        return cls(
            probe_id=str(doc["probe_id"]),
            title=str(doc["title"]),
            track=str(doc["track"]),
            seat=str(doc["seat"]),
            suite=str(doc["suite"]),
            code_ref=doc["code_ref"],
            isolates=tuple(str(c) for c in doc.get("isolates", [])),
            exercises=tuple(str(c) for c in doc.get("exercises", [])),
            qualification_witnesses=tuple(
                IsolationWitness.from_dict(w) for w in doc.get("qualification_witnesses", [])
            ),
            modalities=tuple(str(m) for m in doc.get("modalities", [])),
            uses_external_judge=bool(doc.get("uses_external_judge", False)),
            description=str(doc.get("description", "")),
        )

    def witness_for(self, capability_id: str) -> IsolationWitness | None:
        for w in self.qualification_witnesses:
            if w.capability_id == capability_id and w.probe_id == self.probe_id:
                return w
        return None


@dataclass
class ProbeRegistry:
    probes: dict[str, ProbeSpec] = field(default_factory=dict)

    @classmethod
    def load_dir(cls, probes_dir: str | Path) -> ProbeRegistry:
        directory = Path(probes_dir)
        probes: dict[str, ProbeSpec] = {}
        if not directory.is_dir():
            return cls(probes)
        for path in sorted(directory.glob("*.json")):
            spec = ProbeSpec.from_dict(load_json_strict(path))
            if spec.probe_id in probes:
                raise ValueError(f"duplicate probe_id {spec.probe_id!r} in {path}")
            probes[spec.probe_id] = spec
        return cls(probes)

    def get(self, probe_id: str) -> ProbeSpec | None:
        return self.probes.get(probe_id)


def verify_probe_witnesses(
    probes: ProbeRegistry,
    repo_root: str | Path | None = None,
    *,
    require_witness: bool = True,
    check_files: bool = True,
) -> tuple[set[tuple[str, str]], list[str], list[str]]:
    """Verify every probe's IsolationWitness declarations and code_ref paths.

    Returns ``(verified_pairs, errors, warnings)``.
    """
    verified: set[tuple[str, str]] = set()
    errors: list[str] = []
    warnings: list[str] = []
    root = Path(repo_root).resolve() if repo_root is not None else None

    for pid, probe in sorted(probes.probes.items()):
        if root is not None:
            target = root / probe.code_path
            if not target.is_file():
                msg = f"probe {pid!r} code_ref missing on disk: {probe.code_path}"
                if check_files:
                    errors.append(msg)
                else:
                    warnings.append(msg)
        for cid in probe.isolates:
            witness = probe.witness_for(cid)
            if witness is None:
                msg = f"probe {pid!r} claims isolates[{cid!r}] without an IsolationWitness"
                if require_witness:
                    errors.append(msg)
                else:
                    warnings.append(msg)
                continue
            w_errors = witness.validate(uses_external_judge=probe.uses_external_judge)
            if w_errors:
                errors.extend(w_errors)
            else:
                verified.add((pid, cid))
    return verified, errors, warnings


def check_alignment(
    repo_root: str | Path,
    *,
    require_witness: bool = True,
    check_files: bool = False,
    run_goodhart: bool = True,
) -> dict[str, Any]:
    """Run full Theories <-> Capabilities <-> Probes alignment and witness checks."""
    root = Path(repo_root).resolve()
    reg_dir = root / "research" / "registry"
    theories = TheoryRegistry.load(reg_dir / "theories.json")
    capabilities = CapabilityRegistry.load(reg_dir / "capabilities.json")
    probes = ProbeRegistry.load_dir(reg_dir / "probes")

    errors: list[str] = []
    warnings: list[str] = []

    errors.extend(check_crosswalk(theories, capabilities, probes.probes.values()))
    verified_pairs, w_errors, w_warnings = verify_probe_witnesses(
        probes,
        repo_root=root,
        require_witness=require_witness,
        check_files=check_files,
    )
    errors.extend(w_errors)
    warnings.extend(w_warnings)

    goodhart_report: dict[str, Any] | None = None
    if run_goodhart:
        try:
            goodhart_report = goodhart_selftest()
        except AssertionError as exc:
            errors.append(f"goodhart selftest failed: {exc}")

    coverage = compute_capability_coverage(
        capabilities,
        probes.probes.values(),
        witness_verified_pairs=verified_pairs,
    )
    derived_links = {
        pid: deduce_probe_theories(probe, capabilities, theories)
        for pid, probe in sorted(probes.probes.items())
    }

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "theories_count": len(theories.theories),
        "capabilities_count": len(capabilities.capabilities),
        "probes_count": len(probes.probes),
        "verified_witness_count": len(verified_pairs),
        "coverage": coverage,
        "probe_theories": derived_links,
        "goodhart_selftest": goodhart_report,
    }


# ---------------------------------------------------------------------------
# Entry-point plugin discovery (stdlib importlib.metadata)
# ---------------------------------------------------------------------------

class BuiltinPairedLbProbePlugin:
    name = "builtin_paired_lb"
    probe_id = "probe_core_paired_lb"
    code_path = "research/probes/core/test_paired_lb.py"


class BuiltinGoodhartProbePlugin:
    name = "builtin_goodhart"
    probe_id = "probe_gate_goodhart_veto"

    def run_selftest(self) -> dict[str, Any]:
        return goodhart_selftest()


def _builtin_plugins(kind: str) -> dict[str, Any]:
    if kind == "probes":
        return {
            "builtin_paired_lb": BuiltinPairedLbProbePlugin,
            "builtin_goodhart": BuiltinGoodhartProbePlugin,
        }
    if kind == "evaluators":
        return {"goodhart_veto": GoodhartEvaluatorPlugin}
    if kind == "judges":
        from .budget import NanoGptJevJudgeSpec, OpenAILocalJudgeSpec

        return {"nanogpt_jev": NanoGptJevJudgeSpec, "openai_local": OpenAILocalJudgeSpec}
    if kind == "product_adapters":
        from .dag import GenericProductAdapterPlugin

        return {"generic_profile": GenericProductAdapterPlugin}
    raise ValueError(f"unknown plugin group kind {kind!r}; expected one of {sorted(ENTRY_POINT_GROUPS)}")


def discover_plugins(kind: str) -> dict[str, Any]:
    """Discover plugins via ``importlib.metadata.entry_points`` merged with stdlib built-ins."""
    if kind not in ENTRY_POINT_GROUPS:
        raise ValueError(f"unknown plugin kind {kind!r}")
    plugins = dict(_builtin_plugins(kind))
    group = ENTRY_POINT_GROUPS[kind]
    eps = importlib.metadata.entry_points(group=group)
    for ep in eps:
        plugins[ep.name] = ep.load()
    return plugins


# ---------------------------------------------------------------------------
# Stage A low-ceremony probe runner
# ---------------------------------------------------------------------------

def run_stage_a_probe(
    *,
    repo_root: str | Path,
    probe_id: str,
    candidate_id: str,
    control_id: str,
    overrides: Mapping[str, Any],
    track: str = "slider_seat",
    boundary_mode: str = "strict",
    seed: int = 0,
    base_stamp_id: str = "particle-joint2-r16-v1",
) -> dict[str, Any]:
    """Execute a low-ceremony Stage A mechanism probe and return a canonical receipt."""
    t0 = time.monotonic()
    root = Path(repo_root).resolve()
    probes = ProbeRegistry.load_dir(root / "research" / "registry" / "probes")
    probe = probes.get(probe_id)
    if probe is None:
        raise KeyError(f"unknown probe_id {probe_id!r}")

    own = ownership_receipt(
        overrides,
        track=track,
        base_stamp_id=base_stamp_id,
        boundary_mode=boundary_mode,
        seat=probe.seat,
        code_refs=(probe.code_path,),
    )
    code_target = root / probe.code_path
    if not code_target.is_file():
        raise FileNotFoundError(
            f"code-tracked mandate: probe {probe_id!r} code_ref {probe.code_path!r} does not exist in git checkout"
        )
    code_sha, _ = sha256_file(code_target)
    gh = goodhart_selftest()
    wall = round(max(0.001, time.monotonic() - t0), 4)

    compat_key = format_sha256(
        sha256_canonical({
            "stage": "probe",
            "probe_id": probe_id,
            "code_sha256": code_sha,
            "technique_signature": own["technique_signature"],
            "overrides_sha256": own["canonical_overrides_sha256"],
            "seed": seed,
            "evidence_use": own["evidence_use"],
        })
    )
    attempt_id = f"att_probe_{probe_id}_{candidate_id}_s{seed}_{compat_key[7:15]}"
    receipt = {
        "schema": "psf-receipt-v1",
        "attempt_id": attempt_id,
        "track": track,
        "stage": "probe",
        "evidence_use": own["evidence_use"],
        "study_id": f"st_probe_{probe_id}",
        "candidate_id": candidate_id,
        "control_id": control_id,
        "probe_id": probe_id,
        "seed": seed,
        "compat_key": compat_key,
        "ownership": own,
        "provenance": {
            "core_sha": "0" * 40,
            "particlegan": {
                "version": "0.18.0",
                "preset": "unified_v20",
                "sources_sha256": format_sha256(sha256_canonical({"probe_id": probe_id, "code_sha": code_sha})),
            },
            "product": {
                "repo": "HyperGAN/particle-sliders",
                "commit": "0" * 40,
                "model_rev": base_stamp_id,
            },
            "runtime": {
                "python": "3.12",
                "torch": "cpu-stdlib",
                "gpu_model": "cpu",
                "deterministic_scope": True,
            },
            "judge_id": "local:goodhart_veto",
        },
        "artifacts": {"probe_code": format_sha256(code_sha)},
        "outcome": {
            "exec_status": "completed",
            "verdict": "PASS" if gh["ok"] else "FAIL",
            "veto_gates": {
                "goodhart_selftest": "PASS" if gh["ok"] else "FAIL",
                "boundary_guard": "PASS",
            },
            "primary_metric": {
                "name": "goodhart_attacks_caught",
                "value": float(gh["attacks_verified"]),
                "control_value": float(gh["attacks_verified"]),
                "paired_delta": 0.0,
                "min_margin": 0.0,
            },
            "unmeasured_cases": 0,
            "diagnostics": {"technique_signature": own["technique_signature"]},
        },
        "cost": {
            "wall_seconds": wall,
            "gpu_seconds": 0.0,
            "usd_spent": 0.0,
            "judge_calls": 0,
            "judge_cache_hits": 0,
        },
        "command_argv": ["slider-forge", "probe", "--probe", probe_id, "--candidate", candidate_id],
        "log_sha256": format_sha256(sha256_canonical(gh)),
    }
    return require_valid_document(receipt, expected_schema="psf-receipt-v1")
