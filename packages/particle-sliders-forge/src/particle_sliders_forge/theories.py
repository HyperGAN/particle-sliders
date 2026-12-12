"""Theory and operational rule registry (`psf-theories-v1`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schemas import load_json_strict, require_valid_document


@dataclass(frozen=True)
class OperationalRule:
    rule_id: str
    seat: str
    track: str
    status: str
    summary: str = ""
    provider: str | None = None
    evidence_readouts: tuple[str, ...] = ()
    legacy_ledger_ids: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OperationalRule:
        return cls(
            rule_id=str(data["rule_id"]),
            seat=str(data["seat"]),
            track=str(data["track"]),
            status=str(data["status"]),
            summary=str(data.get("summary", "")),
            provider=data.get("provider"),
            evidence_readouts=tuple(str(x) for x in data.get("evidence_readouts", [])),
            legacy_ledger_ids=tuple(str(x) for x in data.get("legacy_ledger_ids", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "rule_id": self.rule_id,
            "seat": self.seat,
            "track": self.track,
            "status": self.status,
        }
        if self.summary:
            out["summary"] = self.summary
        if self.provider is not None:
            out["provider"] = self.provider
        if self.evidence_readouts:
            out["evidence_readouts"] = list(self.evidence_readouts)
        if self.legacy_ledger_ids:
            out["legacy_ledger_ids"] = list(self.legacy_ledger_ids)
        return out


@dataclass(frozen=True)
class Theory:
    id: str
    title: str
    kind: str
    open_empirical: bool
    capabilities: tuple[str, ...]
    provenance: tuple[str, ...]
    operational_rules: tuple[OperationalRule, ...] = ()
    description: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Theory:
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            kind=str(data["kind"]),
            open_empirical=bool(data["open_empirical"]),
            capabilities=tuple(str(c) for c in data.get("capabilities", [])),
            provenance=tuple(str(p) for p in data.get("provenance", [])),
            operational_rules=tuple(
                OperationalRule.from_dict(r) for r in data.get("operational_rules", [])
            ),
            description=str(data.get("description", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "kind": self.kind,
            "open_empirical": self.open_empirical,
            "capabilities": list(self.capabilities),
            "provenance": list(self.provenance),
            "operational_rules": [r.to_dict() for r in self.operational_rules],
        }
        if self.description:
            out["description"] = self.description
        return out


@dataclass
class TheoryRegistry:
    theories: dict[str, Theory] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> TheoryRegistry:
        require_valid_document(doc, expected_schema="psf-theories-v1")
        items = [Theory.from_dict(raw) for raw in doc["theories"]]
        return cls({t.id: t for t in items})

    @classmethod
    def load(cls, path: str | Path) -> TheoryRegistry:
        return cls.from_dict(load_json_strict(path))

    def get(self, theory_id: str) -> Theory | None:
        return self.theories.get(theory_id)

    def by_capability(self, capability_id: str) -> list[Theory]:
        return [t for t in self.theories.values() if capability_id in t.capabilities]

    def all_rules(self) -> list[tuple[str, OperationalRule]]:
        out: list[tuple[str, OperationalRule]] = []
        for theory in self.theories.values():
            for rule in theory.operational_rules:
                out.append((theory.id, rule))
        return out

    def search(self, query: str) -> list[Theory]:
        needle = query.lower().strip()
        hits: list[Theory] = []
        for t in self.theories.values():
            haystack = " ".join([
                t.id,
                t.title,
                t.description,
                " ".join(t.capabilities),
                " ".join(t.provenance),
                " ".join(r.rule_id + " " + r.summary for r in t.operational_rules),
            ]).lower()
            if needle in haystack:
                hits.append(t)
        return hits

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "psf-theories-v1",
            "theories": [self.theories[k].to_dict() for k in sorted(self.theories)],
        }
