"""Local OpenAI decision judge with durable .pending receipts and pre-invocation budget guard.

Uses pure Python stdlib HTTP (urllib.request) with zero external dependencies.
API key material is NEVER written to exceptions, logs, bindings, or receipts.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from . import canonical, digest, read_json, write_json

DEFAULT_OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_DECISIONS_ENDPOINT = "https://api.openai.com/v1/decisions"
DEFAULT_DECISIONS_MODEL = "gpt-6-luna"
VALID_API_MODES = frozenset({"auto", "chat_completions", "decisions"})
BUDGET_LEDGER_SCHEMA = "psf-budget-ledger-v1"
VALID_BUDGET_TIERS = frozenset({"J0_local", "J1_micro_vlm", "J2_confirmatory"})
VALID_RESERVATION_STATUSES = frozenset({"active", "reconciled", "released", "aborted"})

# Conservative per-1M-token (input_usd, output_usd) pricing table.
MODEL_PRICING_PER_MILLION_USD: dict[str, tuple[float, float]] = {
    "gpt-6-luna": (0.10, 0.0),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o4-mini": (1.10, 4.40),
}
DEFAULT_PRICING_PER_MILLION_USD: tuple[float, float] = (2.50, 10.00)

_SYSTEM_PROMPT = (
    "You are a strict, calibrated evaluation judge. Assess only visible or quoted evidence "
    "in the user input and return ONLY a JSON object matching the required schema.\n"
    "- For 'score' questions, return a numeric score from 0 to (number of criteria - 1) "
    "matching the ordered criteria (0 = lowest criterion, max = highest criterion).\n"
    "- For 'noul' questions, return a probability in [0.0, 1.0] indicating how strongly "
    "the answer is YES (0.0 = definitely no, 1.0 = definitely yes).\n"
    "Include every requested answer key exactly once and no additional keys."
)


class BudgetExceededError(RuntimeError):
    """Raised before any paid HTTP call when a budget cap would be exceeded."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_key_path() -> Path:
    return Path.home() / ".openai-key"


def _sanitize_secret(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def resolve_openai_api_key(
    api_key: str | None = None,
    *,
    key_path: str | Path | None = None,
) -> str:
    """Resolve OpenAI API key: explicit arg -> OPENAI_API_KEY -> ~/.openai-key.

    Never includes key material in raised exceptions.
    """
    if api_key is not None:
        cleaned = str(api_key).strip()
        if cleaned:
            return cleaned
    env_key = os.environ.get("OPENAI_API_KEY")
    if env_key is not None:
        cleaned = env_key.strip()
        if cleaned:
            return cleaned
    path = Path(key_path).expanduser() if key_path is not None else _default_key_path()
    if path.is_file():
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise RuntimeError("Could not read OpenAI key file") from exc
        for line in text.splitlines():
            cleaned = line.strip()
            if cleaned:
                return cleaned
    raise RuntimeError(
        "OpenAI API key is required: pass api_key, set OPENAI_API_KEY, "
        "or provide a non-empty key file (default ~/.openai-key)"
    )


def pricing_for_model(
    model: str,
    pricing: tuple[float, float] | None = None,
) -> tuple[float, float]:
    if pricing is not None:
        in_rate, out_rate = pricing
        if (
            type(in_rate) not in (int, float)
            or type(out_rate) not in (int, float)
            or not math.isfinite(in_rate)
            or not math.isfinite(out_rate)
            or in_rate < 0
            or out_rate < 0
        ):
            raise ValueError("pricing must be a pair of finite non-negative USD per-1M-token rates")
        return float(in_rate), float(out_rate)
    if model in MODEL_PRICING_PER_MILLION_USD:
        return MODEL_PRICING_PER_MILLION_USD[model]
    for prefix, rates in MODEL_PRICING_PER_MILLION_USD.items():
        if model.startswith(prefix + "-"):
            return rates
    return DEFAULT_PRICING_PER_MILLION_USD


def compute_actual_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    pricing: tuple[float, float] | None = None,
) -> float:
    in_rate, out_rate = pricing_for_model(model, pricing)
    return round(
        (max(0, int(prompt_tokens)) * in_rate + max(0, int(completion_tokens)) * out_rate) / 1_000_000.0,
        10,
    )


def estimate_call_cost(
    model: str,
    images: list[bytes] | tuple[bytes, ...],
    state: str,
    questions: dict,
    *,
    max_completion_tokens: int = 256,
    pricing: tuple[float, float] | None = None,
) -> float:
    """Conservative upper-bound USD estimate for pre-invocation budget reservation."""
    text_chars = len(_SYSTEM_PROMPT) + len(str(state)) + len(canonical(questions))
    est_prompt_tokens = max(64, text_chars // 3 + 128 + 1105 * len(images))
    est_usd = compute_actual_cost(model, est_prompt_tokens, max_completion_tokens, pricing=pricing)
    return max(est_usd, 1e-6)


def _validate_ledger_doc(doc: dict) -> dict:
    if not isinstance(doc, dict) or doc.get("schema") != BUDGET_LEDGER_SCHEMA:
        raise ValueError(f"Expected {BUDGET_LEDGER_SCHEMA} budget ledger")
    caps = doc.get("caps")
    accounting = doc.get("accounting")
    reservations = doc.get("reservations")
    if not isinstance(caps, dict) or not isinstance(accounting, dict) or not isinstance(reservations, list):
        raise ValueError("Budget ledger requires caps, accounting, and reservations")
    for key in ("usd_limit", "max_judge_calls", "gpu_seconds_limit"):
        value = caps.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Budget ledger cap {key} must be a finite non-negative number")
    for key in ("usd_spent", "usd_reserved", "judge_calls_spent", "judge_calls_reserved", "gpu_seconds_spent"):
        value = accounting.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Budget ledger accounting.{key} must be a finite non-negative number")
    return doc


class BudgetLedger:
    """Atomic flock-protected psf-budget-ledger-v1 tracker with pre-invocation reservations."""

    def __init__(
        self,
        path: str | Path,
        *,
        scope: str = "local",
        usd_limit: float | None = None,
        max_judge_calls: int = 10_000,
        gpu_seconds_limit: float = 43_200.0,
    ):
        self.path = Path(path).resolve()
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.scope = scope
        self.usd_limit = usd_limit
        self.max_judge_calls = max_judge_calls
        self.gpu_seconds_limit = gpu_seconds_limit
        if usd_limit is not None:
            if type(usd_limit) not in (int, float) or not math.isfinite(usd_limit) or usd_limit < 0:
                raise ValueError("usd_limit must be a finite non-negative number")
            self.initialize(
                usd_limit=float(usd_limit),
                max_judge_calls=max_judge_calls,
                gpu_seconds_limit=gpu_seconds_limit,
                scope=scope,
            )

    def _new_doc(
        self,
        *,
        usd_limit: float,
        max_judge_calls: int,
        gpu_seconds_limit: float,
        scope: str,
    ) -> dict:
        return {
            "schema": BUDGET_LEDGER_SCHEMA,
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
            },
            "reservations": [],
        }

    def initialize(
        self,
        *,
        usd_limit: float,
        max_judge_calls: int = 10_000,
        gpu_seconds_limit: float = 43_200.0,
        scope: str | None = None,
    ) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.path.is_file():
                return _validate_ledger_doc(read_json(self.path))
            doc = self._new_doc(
                usd_limit=usd_limit,
                max_judge_calls=max_judge_calls,
                gpu_seconds_limit=gpu_seconds_limit,
                scope=scope or self.scope,
            )
            write_json(self.path, doc)
            return doc

    def read(self) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            if not self.path.is_file():
                raise FileNotFoundError(f"Budget ledger does not exist: {self.path}")
            return _validate_ledger_doc(read_json(self.path))

    def reserve(
        self,
        usd_max: float,
        calls_max: int = 1,
        *,
        study_id: str = "judge",
        tier: str = "J1_micro_vlm",
    ) -> str:
        if type(usd_max) not in (int, float) or not math.isfinite(usd_max) or usd_max < 0:
            raise ValueError("usd_max must be a finite non-negative number")
        if type(calls_max) is not int or calls_max < 1:
            raise ValueError("calls_max must be a positive integer")
        if tier not in VALID_BUDGET_TIERS:
            raise ValueError(f"tier must be one of {sorted(VALID_BUDGET_TIERS)!r}, got {tier!r}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not self.path.is_file():
                if self.usd_limit is None:
                    raise FileNotFoundError(f"Budget ledger does not exist: {self.path}")
                doc = self._new_doc(
                    usd_limit=float(self.usd_limit),
                    max_judge_calls=self.max_judge_calls,
                    gpu_seconds_limit=self.gpu_seconds_limit,
                    scope=self.scope,
                )
            else:
                doc = _validate_ledger_doc(read_json(self.path))
            caps = doc["caps"]
            acc = doc["accounting"]
            projected_usd = float(acc["usd_spent"]) + float(acc["usd_reserved"]) + float(usd_max)
            projected_calls = int(acc["judge_calls_spent"]) + int(acc["judge_calls_reserved"]) + calls_max
            if projected_usd > float(caps["usd_limit"]) + 1e-12:
                raise BudgetExceededError(
                    f"Budget ledger USD cap exceeded: projected ${projected_usd:.6f} > limit ${caps['usd_limit']:.6f}"
                )
            if projected_calls > int(caps["max_judge_calls"]):
                raise BudgetExceededError(
                    f"Budget ledger judge call cap exceeded: projected {projected_calls} > limit {caps['max_judge_calls']}"
                )
            reservation_id = "res_" + uuid4().hex[:12]
            acc["usd_reserved"] = round(float(acc["usd_reserved"]) + float(usd_max), 10)
            acc["judge_calls_reserved"] = int(acc["judge_calls_reserved"]) + calls_max
            doc["reservations"].append(
                {
                    "reservation_id": reservation_id,
                    "study_id": study_id,
                    "tier": tier,
                    "usd_max": float(usd_max),
                    "calls_max": calls_max,
                    "status": "active",
                    "created_at": _utc_now(),
                }
            )
            write_json(self.path, doc)
            return reservation_id

    def reconcile(
        self,
        reservation_id: str,
        *,
        usd_spent: float,
        calls_spent: int = 1,
        status: str = "reconciled",
    ) -> dict:
        if type(usd_spent) not in (int, float) or not math.isfinite(usd_spent) or usd_spent < 0:
            raise ValueError("usd_spent must be finite and non-negative")
        if type(calls_spent) is not int or calls_spent < 0:
            raise ValueError("calls_spent must be a non-negative integer")
        if status not in VALID_RESERVATION_STATUSES:
            raise ValueError(
                f"reservation status must be one of {sorted(VALID_RESERVATION_STATUSES)!r}, got {status!r}"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            doc = _validate_ledger_doc(read_json(self.path))
            acc = doc["accounting"]
            target = None
            for row in doc["reservations"]:
                if row.get("reservation_id") == reservation_id:
                    target = row
                    break
            if target is None:
                raise KeyError(f"Unknown budget reservation: {reservation_id}")
            if target.get("status") != "active":
                return doc
            if status == "active":
                # Interrupted transport: retain conservative active reservation so caps cannot be breached.
                target["status"] = "active"
            else:
                acc["usd_reserved"] = max(0.0, round(float(acc["usd_reserved"]) - float(target["usd_max"]), 10))
                acc["judge_calls_reserved"] = max(0, int(acc["judge_calls_reserved"]) - int(target["calls_max"]))
                acc["usd_spent"] = round(float(acc["usd_spent"]) + float(usd_spent), 10)
                acc["judge_calls_spent"] = int(acc["judge_calls_spent"]) + calls_spent
                target["status"] = status
                target["usd_spent"] = float(usd_spent)
                target["calls_spent"] = calls_spent
                target["settled_at"] = _utc_now()
            write_json(self.path, doc)
            return doc


def _choice_entries(question: dict, name: str) -> list[tuple[str, str, float]]:
    """Return validated list of ``(value, description, normalized_weight)`` for a ``choice`` question."""
    raw_choices = question.get("choices")
    if not isinstance(raw_choices, list) or len(raw_choices) < 2:
        raise ValueError(f"choice question {name!r} requires at least 2 choices")
    denom = float(len(raw_choices) - 1)
    entries: list[tuple[str, str, float]] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw_choices):
        if isinstance(item, dict):
            val = item.get("value")
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"choice question {name!r} item {idx} requires non-empty string 'value'")
            val = val.strip()
            desc = str(item.get("description", val))
            w_raw = item.get("weight", idx / denom)
        elif isinstance(item, str) and item.strip():
            val = item.strip()
            desc = val
            w_raw = idx / denom
        else:
            raise ValueError(f"choice question {name!r} item {idx} must be a non-empty string or dict")
        if val in seen:
            raise ValueError(f"choice question {name!r} has duplicate choice value {val!r}")
        if isinstance(w_raw, bool) or type(w_raw) not in (int, float) or not math.isfinite(w_raw) or not 0.0 <= float(w_raw) <= 1.0:
            raise ValueError(f"choice question {name!r} weight must be finite in [0, 1]")
        seen.add(val)
        entries.append((val, desc, float(w_raw)))
    return entries


def _validate_questions(questions: dict) -> None:
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a non-empty dictionary")
    for name, question in questions.items():
        if not isinstance(name, str) or not name:
            raise ValueError("question names must be non-empty strings")
        if not isinstance(question, dict):
            raise ValueError(f"question {name!r} must be a dict")
        kind = question.get("type")
        if kind == "score":
            criteria = question.get("criteria")
            if not isinstance(criteria, list) or len(criteria) < 2:
                raise ValueError(f"score question {name!r} requires at least 2 criteria")
        elif kind in ("noul", "predicate"):
            pass
        elif kind == "choice":
            _choice_entries(question, name)
        else:
            raise ValueError(f"Unsupported question type for {name!r}: {kind!r}")


def build_response_format(questions: dict) -> dict:
    """Construct OpenAI strict json_schema response_format matching exact question keys & bounds."""
    _validate_questions(questions)
    answer_props = {}
    for name, question in sorted(questions.items()):
        kind = question["type"]
        if kind == "score":
            upper = len(question["criteria"]) - 1
        elif kind == "choice":
            upper = len(question["choices"]) - 1
        else:
            upper = 1
        answer_props[name] = {
            "type": "number",
            "minimum": 0,
            "maximum": upper,
        }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "particle_sliders_decision",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "answers": {
                        "type": "object",
                        "properties": answer_props,
                        "required": sorted(questions.keys()),
                        "additionalProperties": False,
                    }
                },
                "required": ["answers"],
                "additionalProperties": False,
            },
        },
    }


def build_decisions_questions(questions: dict) -> list[dict]:
    """Build native OpenAI ``POST /v1/decisions`` typed ``questions`` array."""
    _validate_questions(questions)
    out: list[dict] = []
    for name, question in sorted(questions.items()):
        kind = question["type"]
        instructions = str(question.get("instructions") or f"Evaluate {name}.")
        if kind == "score":
            out.append(
                {
                    "type": "score",
                    "name": name,
                    "instructions": instructions,
                    "levels": [
                        {"label": f"level_{idx}", "description": str(text)}
                        for idx, text in enumerate(question["criteria"])
                    ],
                }
            )
        elif kind in ("noul", "predicate"):
            out.append(
                {
                    "type": "predicate",
                    "name": name,
                    "instructions": instructions,
                }
            )
        elif kind == "choice":
            entries = _choice_entries(question, name)
            out.append(
                {
                    "type": "choice",
                    "name": name,
                    "instructions": instructions,
                    "choices": [{"value": val, "description": desc} for val, desc, _ in entries],
                }
            )
    return out


def _detect_media_type(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _format_questions_prompt(state: str, questions: dict) -> str:
    lines = [str(state), "", "Questions (return JSON with top-level key 'answers'):"]
    for name, question in sorted(questions.items()):
        kind = question["type"]
        instructions = question.get("instructions", "")
        if kind == "score":
            criteria = question["criteria"]
            scale = "; ".join(f"{idx}={text}" for idx, text in enumerate(criteria))
            lines.append(
                f"- {name} (type=score, numeric range 0..{len(criteria) - 1}): {instructions} "
                f"Criteria: [{scale}]"
            )
        elif kind == "choice":
            entries = _choice_entries(question, name)
            scale = "; ".join(f"{idx}={val} ({desc})" for idx, (val, desc, _) in enumerate(entries))
            lines.append(
                f"- {name} (type=choice, numeric range 0..{len(entries) - 1}): {instructions} "
                f"Choices: [{scale}]"
            )
        else:
            lines.append(f"- {name} (type=noul, numeric range 0.0..1.0): {instructions}")
    return "\n".join(lines)


def _parse_openai_answers(body: dict, questions: dict) -> dict[str, float]:
    if not isinstance(body, dict):
        raise ValueError("OpenAI response must be a JSON object")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("OpenAI response missing choices")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("OpenAI response missing message")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("OpenAI response content must be a non-empty JSON string")
    parsed = json.loads(content)
    if not isinstance(parsed, dict) or set(parsed.keys()) != {"answers"}:
        raise ValueError("OpenAI decision JSON must contain exact top-level key 'answers'")
    answers = parsed["answers"]
    if not isinstance(answers, dict) or set(answers.keys()) != set(questions.keys()):
        raise ValueError("OpenAI answer keys differ from requested questions")
    normalized: dict[str, float] = {}
    for name, question in questions.items():
        kind = question["type"]
        if kind == "score":
            upper = len(question["criteria"]) - 1
        elif kind == "choice":
            upper = len(question["choices"]) - 1
        else:
            upper = 1
        raw_val = answers[name]
        if (
            isinstance(raw_val, bool)
            or type(raw_val) not in (int, float)
            or not math.isfinite(raw_val)
            or not 0 <= raw_val <= upper
        ):
            raise ValueError(f"OpenAI answer for {name!r} out of bounds [0, {upper}]")
        normalized[name] = float(raw_val) / float(upper)
    return normalized


def _parse_decisions_answers(body: dict, questions: dict) -> dict[str, float]:
    """Parse native OpenAI ``/v1/decisions`` response into exact calibrated ``[0.0, 1.0]`` floats."""
    if not isinstance(body, dict):
        raise ValueError("OpenAI Decisions response must be a JSON object")
    answers_list = body.get("answers")
    if not isinstance(answers_list, list) or not answers_list:
        raise ValueError("OpenAI Decisions response missing answers array")
    by_name: dict[str, dict] = {}
    for item in answers_list:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ValueError("Each OpenAI Decisions answer must be an object with string 'name'")
        name = item["name"]
        if name in by_name:
            raise ValueError(f"Duplicate OpenAI Decisions answer for {name!r}")
        by_name[name] = item
    if set(by_name.keys()) != set(questions.keys()):
        raise ValueError("OpenAI Decisions answer keys differ from requested questions")

    normalized: dict[str, float] = {}
    for name, question in questions.items():
        kind = question["type"]
        ans = by_name[name]
        if kind == "score":
            upper = len(question["criteria"]) - 1
            probs = ans.get("probabilities")
            if isinstance(probs, list) and probs:
                total_p = 0.0
                expected = 0.0
                for idx, entry in enumerate(probs):
                    if not isinstance(entry, dict):
                        raise ValueError(f"Invalid score probability entry for {name!r}")
                    val = entry.get("value", idx)
                    p = entry.get("probability")
                    if (
                        isinstance(val, bool)
                        or type(val) not in (int, float)
                        or not math.isfinite(val)
                        or not 0 <= float(val) <= upper
                        or isinstance(p, bool)
                        or type(p) not in (int, float)
                        or not math.isfinite(p)
                        or not 0.0 <= float(p) <= 1.0
                    ):
                        raise ValueError(f"Out-of-bounds score probability for {name!r}")
                    expected += float(val) * float(p)
                    total_p += float(p)
                if not 0.95 <= total_p <= 1.05:
                    raise ValueError(f"Score probabilities for {name!r} do not sum to 1 (sum={total_p})")
                val_norm = (expected / total_p) / float(upper)
            else:
                raw_score = ans.get("score")
                if (
                    isinstance(raw_score, bool)
                    or type(raw_score) not in (int, float)
                    or not math.isfinite(raw_score)
                    or not 0.0 <= float(raw_score) <= float(upper)
                ):
                    raise ValueError(f"OpenAI Decisions score for {name!r} out of bounds [0, {upper}]")
                val_norm = float(raw_score) / float(upper)
            normalized[name] = max(0.0, min(1.0, float(val_norm)))
        elif kind in ("noul", "predicate"):
            p = ans.get("probability")
            if (
                isinstance(p, bool)
                or type(p) not in (int, float)
                or not math.isfinite(p)
                or not 0.0 <= float(p) <= 1.0
            ):
                raise ValueError(f"OpenAI Decisions predicate probability for {name!r} out of bounds [0, 1]")
            normalized[name] = float(p)
        elif kind == "choice":
            entries = _choice_entries(question, name)
            weight_by_val = {val: w for val, _, w in entries}
            probs = ans.get("probabilities")
            if isinstance(probs, list) and probs:
                total_p = 0.0
                expected = 0.0
                for entry in probs:
                    if not isinstance(entry, dict):
                        raise ValueError(f"Invalid choice probability entry for {name!r}")
                    val = entry.get("value")
                    p = entry.get("probability")
                    if (
                        val not in weight_by_val
                        or isinstance(p, bool)
                        or type(p) not in (int, float)
                        or not math.isfinite(p)
                        or not 0.0 <= float(p) <= 1.0
                    ):
                        raise ValueError(f"Invalid choice probability for {name!r}: {entry!r}")
                    expected += weight_by_val[val] * float(p)
                    total_p += float(p)
                if not 0.95 <= total_p <= 1.05:
                    raise ValueError(f"Choice probabilities for {name!r} do not sum to 1 (sum={total_p})")
                val_norm = expected / total_p
            elif isinstance(probs, dict) and probs:
                total_p = 0.0
                expected = 0.0
                for val, p in probs.items():
                    if (
                        val not in weight_by_val
                        or isinstance(p, bool)
                        or type(p) not in (int, float)
                        or not math.isfinite(p)
                        or not 0.0 <= float(p) <= 1.0
                    ):
                        raise ValueError(f"Invalid choice probability map for {name!r}")
                    expected += weight_by_val[val] * float(p)
                    total_p += float(p)
                if not 0.95 <= total_p <= 1.05:
                    raise ValueError(f"Choice probabilities for {name!r} do not sum to 1 (sum={total_p})")
                val_norm = expected / total_p
            else:
                chosen = ans.get("choice", ans.get("selected"))
                if chosen not in weight_by_val:
                    raise ValueError(f"OpenAI Decisions choice for {name!r} invalid: {chosen!r}")
                val_norm = weight_by_val[chosen]
            normalized[name] = max(0.0, min(1.0, float(val_norm)))
        else:
            raise ValueError(f"Unsupported question type for {name!r}: {kind!r}")
    return normalized


def _extract_usage(body: dict, model: str, pricing: tuple[float, float] | None) -> dict:
    usage = body.get("usage") if isinstance(body, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    prompt_tokens = usage["prompt_tokens"] if "prompt_tokens" in usage else usage.get("input_tokens", 0)
    completion_tokens = usage["completion_tokens"] if "completion_tokens" in usage else usage.get("output_tokens", 0)
    if isinstance(prompt_tokens, bool) or type(prompt_tokens) is not int or prompt_tokens < 0:
        prompt_tokens = 0
    if isinstance(completion_tokens, bool) or type(completion_tokens) is not int or completion_tokens < 0:
        completion_tokens = 0
    usd_spent = compute_actual_cost(model, prompt_tokens, completion_tokens, pricing=pricing)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "usd_spent": usd_spent,
    }


class OpenAIDecisionProvider:
    """OpenAI vision/text judge provider implementing the Vibe/Core decision contract.

    Compatible with:
    - ``particle_sliders_vibe.image_judge.Reader`` (``.decide(role, images, state, questions)``)
    - ``particle_sliders_vibe.text_workflow.TextJudge`` & ``teacher_search_binding()``
    - ``particle_sliders_vibe.image_run.ImageRun`` (``.config``, ``.writer``, ``.chat``)
    - ``particle_sliders.alpha_tune_jev.JevJudge(..., provider=...)``
    """

    def __init__(
        self,
        receipts: str | Path,
        *,
        model: str = DEFAULT_OPENAI_MODEL,
        endpoint: str | None = None,
        api_mode: str = "auto",
        api_key: str | None = None,
        key_path: str | Path | None = None,
        budget_ledger: str | Path | BudgetLedger | None = None,
        budget_usd: float | None = None,
        max_judge_calls: int = 10_000,
        study_id: str = "judge",
        tier: str = "J1_micro_vlm",
        timeout: int = 120,
        max_completion_tokens: int = 256,
        pricing: tuple[float, float] | None = None,
        retry_pending: bool = False,
        subtle_preservation: bool = False,
    ):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        mode_raw = str(api_mode).strip().lower()
        if mode_raw not in VALID_API_MODES:
            raise ValueError(f"api_mode must be one of {sorted(VALID_API_MODES)!r}, got {api_mode!r}")
        if endpoint is not None and (not isinstance(endpoint, str) or not endpoint.strip()):
            raise ValueError("endpoint must be a non-empty URL")
        if not isinstance(subtle_preservation, bool):
            raise ValueError("subtle_preservation must be a boolean")
        self.receipts = Path(receipts).resolve()
        self.model = model.strip()
        ep_clean = endpoint.strip() if endpoint is not None else None
        if mode_raw == "auto":
            if (ep_clean and ep_clean.rstrip("/").endswith("/decisions")) or self.model.startswith("gpt-6-luna"):
                resolved_mode = "decisions"
            else:
                resolved_mode = "chat_completions"
        else:
            resolved_mode = mode_raw
        self.api_mode = resolved_mode
        if ep_clean is not None:
            self.endpoint = ep_clean
        else:
            self.endpoint = DEFAULT_DECISIONS_ENDPOINT if self.api_mode == "decisions" else DEFAULT_OPENAI_ENDPOINT
        self.provider_name = "openai"
        self.subtle_preservation = subtle_preservation
        prefix = "openai-decisions" if self.api_mode == "decisions" else "openai"
        self.judge_id = f"{prefix}:{self.model}+subtle" if subtle_preservation else f"{prefix}:{self.model}"
        self._api_key = api_key
        self.key_path = Path(key_path).expanduser() if key_path is not None else None
        self.study_id = study_id
        self.tier = tier
        self.timeout = timeout
        self.max_completion_tokens = max_completion_tokens
        self.pricing = pricing_for_model(self.model, pricing)
        self.retry_pending = bool(retry_pending)
        if isinstance(budget_ledger, BudgetLedger):
            self.ledger: BudgetLedger | None = budget_ledger
        elif budget_ledger is not None:
            self.ledger = BudgetLedger(
                budget_ledger,
                usd_limit=budget_usd,
                max_judge_calls=max_judge_calls,
            )
        elif budget_usd is not None:
            self.ledger = BudgetLedger(
                self.receipts / "budget-ledger.json",
                usd_limit=budget_usd,
                max_judge_calls=max_judge_calls,
            )
        else:
            self.ledger = None

        # Cohort metadata compatible with ImageRun and text_workflow.teacher_search_binding().
        # Explicitly excludes any API key or key path.
        self.config = {
            "provider": self.provider_name,
            "endpoint": self.endpoint,
            "model": self.model,
            "judge_id": self.judge_id,
            "judge": {
                "provider": self.provider_name,
                "model": self.model,
                "endpoint": self.endpoint,
                "judge_id": self.judge_id,
            },
            "quality": {
                "provider": self.provider_name,
                "model": self.model,
                "endpoint": self.endpoint,
                "judge_id": self.judge_id,
            },
        }
        if self.api_mode == "decisions":
            self.config["api_mode"] = "decisions"
            self.config["judge"]["api_mode"] = "decisions"
            self.config["quality"]["api_mode"] = "decisions"
        if self.subtle_preservation:
            self.config["subtle_preservation"] = True
            self.config["judge"]["subtle_preservation"] = True
        self.writer = {
            "provider": self.provider_name,
            "model": self.model,
        }
        self._stats_lock = threading.Lock()
        self._stats = {
            "judge_calls": 0,
            "judge_cache_hits": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "usd_spent": 0.0,
        }

    def __repr__(self) -> str:
        return (
            f"OpenAIDecisionProvider(judge_id={self.judge_id!r}, "
            f"endpoint={self.endpoint!r}, receipts={str(self.receipts)!r})"
        )

    def resolve_api_key(self) -> str:
        return resolve_openai_api_key(self._api_key, key_path=self.key_path)

    def cost_summary(self) -> dict:
        with self._stats_lock:
            return dict(self._stats, judge_id=self.judge_id)

    def _record_stats(self, *, cache_hit: bool, usage: dict | None = None) -> None:
        with self._stats_lock:
            if cache_hit:
                self._stats["judge_cache_hits"] += 1
            else:
                self._stats["judge_calls"] += 1
                if usage:
                    self._stats["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
                    self._stats["completion_tokens"] += int(usage.get("completion_tokens", 0))
                    self._stats["usd_spent"] = round(
                        self._stats["usd_spent"] + float(usage.get("usd_spent", 0.0)), 10
                    )

    def _coerce_image_bytes(self, images) -> list[bytes]:
        out: list[bytes] = []
        for item in images:
            if isinstance(item, (bytes, bytearray)):
                out.append(bytes(item))
            elif hasattr(item, "raw") and isinstance(item.raw, (bytes, bytearray)):
                out.append(bytes(item.raw))
            else:
                raise ValueError("images must be bytes or objects with raw bytes")
        return out

    def _build_decisions_payload(self, raw_images: list[bytes], state: str, questions: dict) -> dict:
        if raw_images:
            content: list[dict] = [{"type": "input_text", "text": str(state)}]
            for index, raw in enumerate(raw_images, 1):
                media_type = _detect_media_type(raw)
                encoded = base64.b64encode(raw).decode("ascii")
                content.append({"type": "input_text", "text": f"image_{index}:"})
                content.append(
                    {
                        "type": "input_image",
                        "image_url": f"data:{media_type};base64,{encoded}",
                    }
                )
            input_field: list[dict] | str = [{"role": "user", "content": content}]
        else:
            input_field = str(state)
        return {
            "model": self.model,
            "input": input_field,
            "questions": build_decisions_questions(questions),
        }

    def _build_payload(self, raw_images: list[bytes], state: str, questions: dict) -> dict:
        if self.api_mode == "decisions":
            return self._build_decisions_payload(raw_images, state, questions)
        prompt_text = _format_questions_prompt(state, questions)
        if raw_images:
            user_content: list[dict] | str = [{"type": "text", "text": prompt_text}]
            for index, raw in enumerate(raw_images, 1):
                media_type = _detect_media_type(raw)
                encoded = base64.b64encode(raw).decode("ascii")
                user_content.append({"type": "text", "text": f"image_{index}:"})
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{encoded}"},
                    }
                )
        else:
            user_content = prompt_text
        return {
            "model": self.model,
            "temperature": 0,
            "max_completion_tokens": self.max_completion_tokens,
            "response_format": build_response_format(questions),
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }

    def _parse_answers(self, body: dict, questions: dict) -> dict[str, float]:
        if self.api_mode == "decisions":
            return _parse_decisions_answers(body, questions)
        return _parse_openai_answers(body, questions)

    def decide(
        self,
        role: str,
        images,
        state: str,
        questions: dict,
    ) -> dict[str, float] | None:
        """Execute or replay a durable, budget-guarded OpenAI decision call."""
        _validate_questions(questions)
        raw_images = self._coerce_image_bytes(images)
        binding = {
            "provider": self.provider_name,
            "endpoint": self.endpoint,
            "model": self.model,
            "judge_id": self.judge_id,
            "role": str(role),
            "state": state,
            "questions": questions,
            "images": [sha256(raw).hexdigest() for raw in raw_images],
        }
        if self.subtle_preservation:
            binding["subtle_preservation"] = True
        key = digest(binding)
        self.receipts.mkdir(parents=True, exist_ok=True)
        complete = self.receipts / f"{key}.json"
        pending = self.receipts / f"{key}.pending"
        lock_file = self.receipts / f"{key}.lock"

        with lock_file.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            pending_exists = pending.exists()
            if pending_exists and read_json(pending) != binding:
                raise ValueError("OpenAI in-flight receipt does not bind the request")
            if complete.exists():
                receipt = read_json(complete)
                if (
                    receipt.get("request") != binding
                    or receipt.get("response_sha256") != digest(receipt.get("response"))
                ):
                    raise ValueError("OpenAI receipt does not bind the request and response")
                self._record_stats(cache_hit=True)
                status = receipt.get("status")
                if status == "ok":
                    return self._parse_answers(receipt["response"], questions)
                if status in ("http_error", "invalid_result"):
                    return None
                raise ValueError(f"OpenAI receipt has an invalid status: {status!r}")
            if pending_exists and not self.retry_pending:
                # Ambiguous interrupted call: never silently double-bill.
                return None

            secret = self.resolve_api_key()
            reservation_id: str | None = None
            if self.ledger is not None:
                est_usd = estimate_call_cost(
                    self.model,
                    raw_images,
                    state,
                    questions,
                    max_completion_tokens=0 if self.api_mode == "decisions" else self.max_completion_tokens,
                    pricing=self.pricing,
                )
                reservation_id = self.ledger.reserve(
                    est_usd,
                    calls_max=1,
                    study_id=self.study_id,
                    tier=self.tier,
                )

            payload = self._build_payload(raw_images, state, questions)
            request = Request(
                self.endpoint,
                data=canonical(payload).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            request.add_unredirected_header("Authorization", f"Bearer {secret}")

            write_json(pending, binding)
            values: dict[str, float] | None = None
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "usd_spent": 0.0}
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    body = json.load(response)
                response_sha256 = digest(body)
                usage = _extract_usage(body, self.model, self.pricing)
                try:
                    values = self._parse_answers(body, questions)
                    status = "ok"
                except (ValueError, json.JSONDecodeError):
                    status = "invalid_result"
                if self.ledger is not None and reservation_id is not None:
                    self.ledger.reconcile(
                        reservation_id,
                        usd_spent=usage["usd_spent"],
                        calls_spent=1,
                        status="reconciled",
                    )
                self._record_stats(cache_hit=False, usage=usage)
            except HTTPError as error:
                status = "http_error"
                body = {"http_status": error.code}
                response_sha256 = digest(body)
                error.close()
                if self.ledger is not None and reservation_id is not None:
                    self.ledger.reconcile(
                        reservation_id,
                        usd_spent=0.0,
                        calls_spent=0,
                        status="released",
                    )
            except (OSError, HTTPException, ValueError):
                # Interrupted transport: retain .pending and conservative active ledger
                # reservation so retries never double-bill or exceed hard caps.
                return None

            receipt_record = {
                "provider": self.provider_name,
                "judge_id": self.judge_id,
                "request": binding,
                "status": status,
                "response": body,
                "response_sha256": response_sha256,
                "usage": usage,
            }
            write_json(complete, receipt_record)
            if pending.exists():
                pending.unlink()
            return values

    def chat(self, body: dict) -> dict:
        """Budget-guarded OpenAI chat completion pass-through for Vibe prompt writers."""
        if self.api_mode == "decisions":
            raise ValueError("chat() is only supported for chat_completions mode, not /v1/decisions")
        secret = self.resolve_api_key()
        payload = dict(body)
        payload["model"] = self.model
        reservation_id: str | None = None
        if self.ledger is not None:
            est_usd = estimate_call_cost(
                self.model,
                [],
                canonical(payload.get("messages", [])),
                {"reply": {"type": "noul"}},
                max_completion_tokens=int(payload.get("max_tokens", 1024) or 1024),
                pricing=self.pricing,
            )
            reservation_id = self.ledger.reserve(
                est_usd,
                calls_max=1,
                study_id=self.study_id,
                tier=self.tier,
            )
        request = Request(
            self.endpoint,
            data=canonical(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        request.add_unredirected_header("Authorization", f"Bearer {secret}")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
            usage = _extract_usage(data, self.model, self.pricing)
            if self.ledger is not None and reservation_id is not None:
                self.ledger.reconcile(
                    reservation_id,
                    usd_spent=usage["usd_spent"],
                    calls_spent=1,
                    status="reconciled",
                )
            self._record_stats(cache_hit=False, usage=usage)
            return data
        except HTTPError as error:
            if self.ledger is not None and reservation_id is not None:
                self.ledger.reconcile(
                    reservation_id,
                    usd_spent=0.0,
                    calls_spent=0,
                    status="released",
                )
            raise HTTPError(
                error.url,
                error.code,
                _sanitize_secret(str(error.msg), secret),
                error.headers,
                error.fp,
            ) from None
        except (OSError, HTTPException, ValueError) as exc:
            # Keep active reservation conservatively on uncertain transport failure.
            raise RuntimeError(_sanitize_secret(str(exc), secret)) from None


def add_judge_cli_args(parser) -> None:
    """Register standard --judge-provider / OpenAI / budget flags on an argparse parser."""
    parser.add_argument(
        "--judge-provider",
        choices=("nanogpt", "openai"),
        default="nanogpt",
        help="Judge backend: NanoGPT Jev (default) or local OpenAI vision/text judge",
    )
    parser.add_argument(
        "--openai-model",
        default=DEFAULT_OPENAI_MODEL,
        help=f"OpenAI model when --judge-provider=openai (default: {DEFAULT_OPENAI_MODEL})",
    )
    parser.add_argument(
        "--openai-key-file",
        type=Path,
        default=None,
        help="Path to OpenAI API key file (default: ~/.openai-key)",
    )
    parser.add_argument(
        "--budget-ledger",
        type=Path,
        default=None,
        help="Path to psf-budget-ledger-v1 JSON file enforcing hard pre-invocation spend caps",
    )
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=None,
        help="Hard USD spend ceiling for a new budget ledger",
    )


def build_judge_provider(
    *,
    judge_provider: str = "nanogpt",
    receipts: str | Path | None = None,
    openai_model: str = DEFAULT_OPENAI_MODEL,
    openai_key_file: str | Path | None = None,
    budget_ledger: str | Path | None = None,
    budget_usd: float | None = None,
    study_id: str = "judge",
    tier: str = "J1_micro_vlm",
    subtle_preservation: bool = False,
) -> OpenAIDecisionProvider | None:
    """Build a configured judge provider, returning None for default NanoGPT Jev."""
    if judge_provider == "nanogpt":
        return None
    if judge_provider != "openai":
        raise ValueError(f"Unsupported judge_provider: {judge_provider!r}")
    if receipts is None:
        raise ValueError("receipts directory is required for OpenAIDecisionProvider")
    return OpenAIDecisionProvider(
        receipts=receipts,
        model=openai_model,
        key_path=openai_key_file,
        budget_ledger=budget_ledger,
        budget_usd=budget_usd,
        study_id=study_id,
        tier=tier,
        subtle_preservation=subtle_preservation,
    )
