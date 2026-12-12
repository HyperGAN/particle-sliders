"""Atomic flock-protected BudgetLedger, J0->J1->J2 judge funnel, and Judge cohort specs.

Security invariant: NEVER logs, commits, embeds, or includes any secret key bytes
(such as ``~/.openai-key`` or ``OPENAI_API_KEY``) in receipts, ledgers, or errors.
"""

from __future__ import annotations

import fcntl
import os
import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .schemas import atomic_write_json, load_json_strict, require_valid_document


class BudgetExceededError(RuntimeError):
    """Raised before dispatch when a reservation would breach a hard ceiling."""


@contextmanager
def _ledger_lock(path: Path) -> Iterator[None]:
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def new_budget_ledger_doc(
    *,
    scope: str,
    usd_limit: float,
    max_judge_calls: int,
    gpu_seconds_limit: float = 43200.0,
) -> dict[str, Any]:
    doc = {
        "schema": "psf-budget-ledger-v1",
        "scope": scope,
        "caps": {
            "usd_limit": float(usd_limit),
            "max_judge_calls": int(max_judge_calls),
            "gpu_seconds_limit": float(gpu_seconds_limit),
        },
        "accounting": {
            "usd_spent": 0.0,
            "usd_reserved": 0.0,
            "judge_calls_spent": 0,
            "judge_calls_reserved": 0,
            "gpu_seconds_spent": 0.0,
            "gpu_seconds_reserved": 0.0,
        },
        "reservations": [],
    }
    return require_valid_document(doc, expected_schema="psf-budget-ledger-v1")


class BudgetLedger:
    """Atomic ``flock``-protected USD, judge-call, and GPU-second reservation ledger."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def ensure_initialized(
        self,
        *,
        scope: str,
        usd_limit: float,
        max_judge_calls: int,
        gpu_seconds_limit: float = 43200.0,
    ) -> dict[str, Any]:
        with _ledger_lock(self.path):
            if self.path.is_file():
                return require_valid_document(load_json_strict(self.path), expected_schema="psf-budget-ledger-v1")
            doc = new_budget_ledger_doc(
                scope=scope,
                usd_limit=usd_limit,
                max_judge_calls=max_judge_calls,
                gpu_seconds_limit=gpu_seconds_limit,
            )
            atomic_write_json(self.path, doc)
            return doc

    def load(self) -> dict[str, Any]:
        with _ledger_lock(self.path):
            return require_valid_document(load_json_strict(self.path), expected_schema="psf-budget-ledger-v1")

    def status(self) -> dict[str, Any]:
        doc = self.load()
        caps = doc["caps"]
        acct = doc["accounting"]
        gpu_res = float(acct.get("gpu_seconds_reserved", 0.0))
        return {
            "scope": doc["scope"],
            "caps": caps,
            "accounting": acct,
            "remaining": {
                "usd": round(max(0.0, caps["usd_limit"] - acct["usd_spent"] - acct["usd_reserved"]), 6),
                "judge_calls": max(0, caps["max_judge_calls"] - acct["judge_calls_spent"] - acct["judge_calls_reserved"]),
                "gpu_seconds": round(max(0.0, caps["gpu_seconds_limit"] - acct["gpu_seconds_spent"] - gpu_res), 3),
            },
            "active_reservations": [r for r in doc["reservations"] if r["status"] == "active"],
        }

    def reserve(
        self,
        *,
        study_id: str,
        tier: str,
        usd_max: float,
        calls_max: int,
        gpu_seconds_max: float = 0.0,
        reservation_id: str | None = None,
    ) -> dict[str, Any]:
        """Atomically reserve budget BEFORE any paid HTTP call or GPU launch."""
        if usd_max < 0 or calls_max < 0 or gpu_seconds_max < 0:
            raise ValueError("reservation amounts must be non-negative")
        with _ledger_lock(self.path):
            doc = require_valid_document(load_json_strict(self.path), expected_schema="psf-budget-ledger-v1")
            caps = doc["caps"]
            acct = doc["accounting"]
            gpu_res = float(acct.get("gpu_seconds_reserved", 0.0))

            if acct["usd_spent"] + acct["usd_reserved"] + usd_max > caps["usd_limit"] + 1e-9:
                raise BudgetExceededError(
                    f"USD hard ceiling breached: spent={acct['usd_spent']}, reserved={acct['usd_reserved']}, "
                    f"requested={usd_max}, limit={caps['usd_limit']}"
                )
            if acct["judge_calls_spent"] + acct["judge_calls_reserved"] + calls_max > caps["max_judge_calls"]:
                raise BudgetExceededError(
                    f"judge call hard ceiling breached: spent={acct['judge_calls_spent']}, "
                    f"reserved={acct['judge_calls_reserved']}, requested={calls_max}, limit={caps['max_judge_calls']}"
                )
            if acct["gpu_seconds_spent"] + gpu_res + gpu_seconds_max > caps["gpu_seconds_limit"] + 1e-9:
                raise BudgetExceededError(
                    f"GPU seconds hard ceiling breached: spent={acct['gpu_seconds_spent']}, "
                    f"reserved={gpu_res}, requested={gpu_seconds_max}, limit={caps['gpu_seconds_limit']}"
                )

            rid = reservation_id or f"res_{secrets.token_hex(4)}"
            entry = {
                "reservation_id": rid,
                "study_id": study_id,
                "tier": tier,
                "usd_max": round(float(usd_max), 6),
                "calls_max": int(calls_max),
                "gpu_seconds_max": round(float(gpu_seconds_max), 3),
                "status": "active",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            acct["usd_reserved"] = round(acct["usd_reserved"] + float(usd_max), 6)
            acct["judge_calls_reserved"] = int(acct["judge_calls_reserved"]) + int(calls_max)
            acct["gpu_seconds_reserved"] = round(gpu_res + float(gpu_seconds_max), 3)
            doc["reservations"].append(entry)
            require_valid_document(doc, expected_schema="psf-budget-ledger-v1")
            atomic_write_json(self.path, doc)
            return entry

    def reconcile(
        self,
        reservation_id: str,
        *,
        usd_actual: float,
        calls_actual: int,
        gpu_seconds_actual: float = 0.0,
        status: str = "reconciled",
    ) -> dict[str, Any]:
        """Reconcile an active reservation with exact measured spend."""
        if status not in ("reconciled", "released", "aborted"):
            raise ValueError(f"invalid terminal reservation status: {status!r}")
        with _ledger_lock(self.path):
            doc = require_valid_document(load_json_strict(self.path), expected_schema="psf-budget-ledger-v1")
            acct = doc["accounting"]
            target = next((r for r in doc["reservations"] if r["reservation_id"] == reservation_id), None)
            if target is None:
                raise KeyError(f"unknown reservation_id: {reservation_id!r}")
            if target["status"] != "active":
                raise ValueError(f"reservation {reservation_id!r} already terminal ({target['status']!r})")

            acct["usd_reserved"] = round(max(0.0, acct["usd_reserved"] - float(target["usd_max"])), 6)
            acct["judge_calls_reserved"] = max(0, int(acct["judge_calls_reserved"]) - int(target["calls_max"]))
            gpu_res = float(acct.get("gpu_seconds_reserved", 0.0))
            acct["gpu_seconds_reserved"] = round(max(0.0, gpu_res - float(target.get("gpu_seconds_max", 0.0))), 3)

            acct["usd_spent"] = round(acct["usd_spent"] + float(usd_actual), 6)
            acct["judge_calls_spent"] = int(acct["judge_calls_spent"]) + int(calls_actual)
            acct["gpu_seconds_spent"] = round(acct["gpu_seconds_spent"] + float(gpu_seconds_actual), 3)

            target["status"] = status
            target["usd_actual"] = round(float(usd_actual), 6)
            target["calls_actual"] = int(calls_actual)
            target["gpu_seconds_actual"] = round(float(gpu_seconds_actual), 3)
            target["reconciled_at"] = datetime.now(timezone.utc).isoformat()

            require_valid_document(doc, expected_schema="psf-budget-ledger-v1")
            atomic_write_json(self.path, doc)
            return target


# ---------------------------------------------------------------------------
# Tiered J0 -> J1 -> J2 gate evaluation
# ---------------------------------------------------------------------------

def evaluate_judge_tier_gate(
    *,
    tier: str,
    j0_passed: bool,
    j1_passed: bool = False,
    fixtures_qualified: bool = False,
    direct_confirmatory: bool = False,
    owner_approved: bool = False,
) -> dict[str, Any]:
    """Evaluate admission across the J0 ($0 local) -> J1 (micro-VLM) -> J2 (confirmatory) funnel."""
    if tier == "J0_local":
        return {"tier": tier, "admitted": True, "usd_required": False, "reason": "J0 local $0 gate always eligible"}
    if tier == "J1_micro_vlm":
        if not j0_passed:
            return {"tier": tier, "admitted": False, "usd_required": True, "reason": "blocked: failed J0 $0 local proxy"}
        if not fixtures_qualified:
            return {"tier": tier, "admitted": False, "usd_required": True, "reason": "blocked: judge fixtures not qualified"}
        return {"tier": tier, "admitted": True, "usd_required": True, "reason": "admitted to J1 micro-VLM screen"}
    if tier == "J2_confirmatory":
        if not j0_passed:
            return {"tier": tier, "admitted": False, "usd_required": True, "reason": "blocked: failed J0 $0 local proxy"}
        if not (j1_passed or direct_confirmatory):
            return {
                "tier": tier,
                "admitted": False,
                "usd_required": True,
                "reason": "blocked: requires J1 pass or explicit direct_confirmatory=True",
            }
        if not fixtures_qualified:
            return {"tier": tier, "admitted": False, "usd_required": True, "reason": "blocked: judge fixtures not qualified"}
        if not owner_approved:
            return {"tier": tier, "admitted": False, "usd_required": True, "reason": "blocked: J2 requires owner budget approval"}
        return {"tier": tier, "admitted": True, "usd_required": True, "reason": "admitted to J2 confirmatory evaluation"}
    raise ValueError(f"unknown judge tier {tier!r}")


# ---------------------------------------------------------------------------
# Judge cohort specs (NanoGPT Jev + Local OpenAI reading ~/.openai-key safely)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NanoGptJevJudgeSpec:
    name: str = "nanogpt_jev"
    provider: str = "nanogpt"
    model: str = "typesafe/jev-1.14"
    requires_fixture_qualification: bool = True
    usd_per_1k_calls_estimate: float = 0.25

    @property
    def judge_id(self) -> str:
        return f"{self.provider}:{self.model}"

    def cohort_binding(self, rubric_sha256: str) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "provider": self.provider,
            "model": self.model,
            "rubric_sha256": rubric_sha256,
            "requires_fixture_qualification": self.requires_fixture_qualification,
        }


@dataclass(frozen=True)
class OpenAILocalJudgeSpec:
    name: str = "openai_local"
    provider: str = "openai"
    model: str = "gpt-4.1-mini"
    endpoint: str = "https://api.openai.com/v1/chat/completions"
    key_file: str = "~/.openai-key"
    requires_fixture_qualification: bool = True
    usd_per_1k_calls_estimate: float = 0.40

    @property
    def judge_id(self) -> str:
        return f"{self.provider}:{self.model}"

    def key_source_status(self, *, key_path: Path | None = None) -> dict[str, Any]:
        """Report whether a key source exists WITHOUT ever reading or logging secret contents."""
        if os.environ.get("OPENAI_API_KEY"):
            return {"configured": True, "source": "env:OPENAI_API_KEY"}
        p = Path(key_path) if key_path is not None else Path(self.key_file).expanduser()
        return {"configured": p.is_file() and p.stat().st_size > 0, "source": str(p)}

    def load_api_key(self, *, key_path: Path | None = None) -> str:
        """Read API key from env or ``~/.openai-key``; never exposes secret in error messages."""
        env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if env_key:
            return env_key
        p = Path(key_path) if key_path is not None else Path(self.key_file).expanduser()
        if not p.is_file():
            raise RuntimeError(f"OpenAI API key missing (checked OPENAI_API_KEY and {p})")
        secret = p.read_text(encoding="utf-8").strip()
        if not secret:
            raise RuntimeError(f"OpenAI API key file is empty ({p})")
        return secret

    def cohort_binding(self, rubric_sha256: str) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.endpoint,
            "rubric_sha256": rubric_sha256,
            "requires_fixture_qualification": self.requires_fixture_qualification,
        }
