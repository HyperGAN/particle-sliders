"""Jev observations for finished-image alpha tuning with durable call receipts."""

import base64
from dataclasses import dataclass
import fcntl
import hashlib
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .alpha_search import AlphaObservation
from .candidate_failure import FileRecord, _canonical, _write

JEV_MODEL = "typesafe/jev-1.14"
JEV_URL = "https://api.nano-gpt.com/api/v1/decisions"
_AMBIGUOUS = .5
_FAIL = .8
_SUBTLE_AMBIGUOUS = .5
_SUBTLE_FAIL = .7
SUBTLE_AMBIGUOUS_THRESHOLD = _SUBTLE_AMBIGUOUS
SUBTLE_FAIL_THRESHOLD = _SUBTLE_FAIL

_FRAME_CHECKS = {
    "unusable_frame": "Is image_1 blank, badly corrupted, or lacking any coherent finished scene?",
    "collage": "Is image_1 split into multiple pictures, frames, panels, or a collage instead of one continuous scene?",
    "duplicated_subject": (
        "Is the main subject in image_1 obviously duplicated by an accidental repeated head, body, or copy? "
        "A coherent scene containing several distinct subjects is acceptable."
    ),
    "broken_anatomy": (
        "Does the main subject in image_1 have visually obvious accidental detached, fused, or misplaced "
        "body parts that break its anatomy? Deliberate, coherent stylization or creature anatomy is acceptable."
    ),
    "incoherent_texture": (
        "Do clearly scrambled or disintegrating textures make a substantial part of image_1 "
        "visually incoherent? Coherent textures, paint, glow, and dramatic lighting are acceptable."
    ),
}

_FRAME_CLARIFICATIONS = {
    "unusable_frame": "Is image_1 recognizable as a coherent finished scene with an identifiable subject?",
    "collage": "Can image_1 be read as one continuous shot with no unintended panels or pasted duplicate views?",
    "duplicated_subject": "Does the main subject read as one coherent figure, with no obvious accidental doubled head or body?",
    "broken_anatomy": (
        "Is the main figure visually coherent enough for a finished illustration? Accept ordinary anime "
        "stylization, simplified forms, heavy clothing, foreshortening and limbs hidden by the crop. "
        "Decline only for a clearly visible detached, fused or misplaced body part."
    ),
    "incoherent_texture": (
        "Do the visible forms in image_1 remain legible? Accept detailed armor, brushwork, lighting and intentional "
        "texture. Decline only if obvious disintegration obscures a substantial part of the composition."
    ),
}
_PAIR_CLARIFICATIONS = {
    "identity_replaced": (
        "Is it visually plausible that image_2 shows the original person in image_1 after an outfit or expression edit? "
        "Accept coherent stylization and small face or hairstyle variations. Decline if the person is visibly replaced."
    ),
    "scene_lost": (
        "Is the original location still recognizable in image_2 from one or more major visible scene anchors? "
        "Accept tighter framing, palette changes, and shifts to individual details."
    ),
}
_SUBTLE_PAIR_CHECKS = {
    "subtle_identity_drift": (
        "Has the recognizable subject in image_2 drifted subtly relative to image_1 in facial structure, "
        "eye, nose, or jaw geometry, apparent age, skin tone, hairstyle, or recognizable subject identity "
        "beyond what is explicitly requested by the concept edit? Do NOT excuse small unrequested face, "
        "feature, or hairstyle shifts. Answer 0 if image_1 has no recognizable subject."
    ),
    "sign_text_mutation": (
        "Have any visible signs, text, letters, numbers, logos, emblems, or small written markings from "
        "image_1 been altered, garbled, misspelled, smudged, or replaced in image_2? "
        "Answer 0 if image_1 has no visible signs, text, logos, or written markings."
    ),
    "background_drift": (
        "Have unrequested changes occurred in background objects, scenery, architecture, layout, props, "
        "or the background color palette in image_2 relative to image_1 outside the requested concept edit?"
    ),
}
_SUBTLE_PAIR_CLARIFICATIONS = {
    "subtle_identity_drift": (
        "Does image_2 faithfully preserve the exact facial structure, eye/nose/jaw geometry, apparent age, "
        "skin tone, hairstyle, and recognizable subject identity from image_1, with no unrequested small face "
        "or hairstyle shifts? Answer yes if image_1 has no recognizable subject."
    ),
    "sign_text_mutation": (
        "Are all visible signs, text, logos, emblems, and small written markings from image_1 preserved "
        "accurately and legibly without alteration, misspelling, or garbling in image_2? "
        "Answer yes if image_1 has no visible signs, text, or written markings."
    ),
    "background_drift": (
        "Are the background objects, scenery, architecture, layout, props, and background palette from "
        "image_1 faithfully preserved in image_2 outside the requested concept edit?"
    ),
}
SUBTLE_CHECK_NAMES = tuple(_SUBTLE_PAIR_CHECKS.keys())
_ANATOMY_DETAILS = {
    "detached_part": (
        "Is there an unmistakably detached body part belonging to the main figure in image_1, "
        "separated from the body by a visible gap? A body part outside the crop is ordinary framing."
    ),
    "joined_faces": (
        "Do two separately recognizable faces visibly intersect or share tissue in image_1? "
        "A single close-up face, heavy shadows, and hair across a face are ordinary illustration."
    ),
    "merged_limbs": (
        "Are two separately recognizable hands, arms or legs visibly merged into a single impossible limb "
        "in image_1, such as two hands sharing one set of fingers? Only judge visible limbs. Cropped or "
        "hidden limbs, overlapping clothes and a dark neck shadow give no evidence of this problem."
    ),
    "extra_part": (
        "Is an extra head, face, arm or leg visibly attached in an anatomically impossible position "
        "in image_1? Inspect actual visible parts rather than inferring them from contours or shadows."
    ),
}

@dataclass(frozen=True)
class JevAssessment:
    observation: AlphaObservation
    checks: dict[str, float]


@dataclass(frozen=True)
class _Image:
    raw: bytes
    media_type: str
    record: FileRecord

    @classmethod
    def read(cls, record):
        if not isinstance(record, FileRecord):
            raise ValueError("Jev requires a bound finished-image FileRecord")
        raw = Path(record.path).read_bytes()
        if len(raw) != record.bytes or hashlib.sha256(raw).hexdigest() != record.sha256:
            raise ValueError("finished-image bytes differ from the bound FileRecord")
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            media_type = "image/png"
        elif raw.startswith(b"\xff\xd8\xff"):
            media_type = "image/jpeg"
        elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
            media_type = "image/webp"
        else:
            raise ValueError("Jev requires a PNG, JPEG, or WebP finished image")
        return cls(raw, media_type, record)

    def identity(self):
        return dict(sha256=self.record.sha256, bytes=self.record.bytes, media_type=self.media_type)

    def content(self):
        data = base64.b64encode(self.raw).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:{self.media_type};base64,{data}"}}


def _response_values(body, questions):
    if not isinstance(body, dict) or not isinstance(body.get("answers"), dict):
        raise ValueError("Jev must return typed answers")
    model = body.get("model")
    if model is not None and (not isinstance(model, str) or (model != JEV_MODEL and not model.startswith(JEV_MODEL + "-"))):
        raise ValueError("Jev served an unexpected model")
    answers = body["answers"]
    if set(answers) != set(questions):
        raise ValueError("Jev answer names differ from the request")
    values = {}
    for name, question in questions.items():
        kind = question["type"]
        answer = answers[name]
        if not isinstance(answer, dict) or answer.get("type") != kind:
            raise ValueError(f"Invalid Jev answer type for {name}")
        upper = len(question["criteria"]) - 1 if kind == "score" else 1
        number = answer.get(kind)
        if type(number) not in (int, float) or not 0 <= number <= upper:
            raise ValueError(f"Invalid Jev value for {name}")
        values[name] = float(number) / upper
    return values


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


class JevJudge:
    """Score each image alone and apply separate structure and preservation checks."""

    def __init__(
        self,
        receipts: Path,
        concept: str,
        *,
        provider=None,
        budget_ledger=None,
        budget_usd=None,
        subtle_preservation: bool = False,
        subtle_fail_threshold: float = _SUBTLE_FAIL,
        subtle_ambiguous_threshold: float = _SUBTLE_AMBIGUOUS,
    ):
        if not isinstance(concept, str) or not concept.strip():
            raise ValueError("a visible concept description is required")
        if not isinstance(subtle_preservation, bool):
            raise ValueError("subtle_preservation must be a boolean")
        for label, value in (
            ("subtle_ambiguous_threshold", subtle_ambiguous_threshold),
            ("subtle_fail_threshold", subtle_fail_threshold),
        ):
            if (
                isinstance(value, bool)
                or type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0.0 < float(value) <= 1.0
            ):
                raise ValueError(f"{label} must be finite and in (0.0, 1.0]")
        if float(subtle_ambiguous_threshold) > float(subtle_fail_threshold):
            raise ValueError("subtle_ambiguous_threshold must not exceed subtle_fail_threshold")
        self.receipts = Path(receipts)
        self.concept = concept.strip()
        self.provider = provider
        self.subtle_preservation = subtle_preservation
        self.subtle_ambiguous_threshold = float(subtle_ambiguous_threshold)
        self.subtle_fail_threshold = float(subtle_fail_threshold)
        self.ledger = None
        if provider is None:
            self.judge_provider = "nanogpt"
            self.judge_model = JEV_MODEL
            base_judge_id = f"nanogpt:{JEV_MODEL}"
            if budget_ledger is not None or budget_usd is not None:
                from particle_sliders_vibe.openai_judge import BudgetLedger
                if isinstance(budget_ledger, BudgetLedger):
                    self.ledger = budget_ledger
                else:
                    ledger_path = Path(budget_ledger) if budget_ledger is not None else self.receipts / "budget-ledger.json"
                    self.ledger = BudgetLedger(ledger_path, usd_limit=budget_usd)
        else:
            cfg = getattr(provider, "config", None) or {}
            self.judge_provider = (
                getattr(provider, "provider_name", None)
                or cfg.get("provider")
                or "custom"
            )
            self.judge_model = (
                getattr(provider, "model", None)
                or (cfg.get("judge") or {}).get("model")
                or cfg.get("model")
                or "unknown"
            )
            base_judge_id = getattr(provider, "judge_id", None) or f"{self.judge_provider}:{self.judge_model}"
        if self.subtle_preservation and not base_judge_id.endswith("+subtle"):
            self.judge_id = f"{base_judge_id}+subtle"
        else:
            self.judge_id = base_judge_id

    def _thresholds_for(self, check_name: str) -> tuple[float, float]:
        if check_name in _SUBTLE_PAIR_CHECKS:
            return self.subtle_ambiguous_threshold, self.subtle_fail_threshold
        return _AMBIGUOUS, _FAIL

    def _has_fail(self, checks: dict[str, float]) -> bool:
        return any(value >= self._thresholds_for(name)[1] for name, value in checks.items())

    def _has_ambiguous(self, checks: dict[str, float]) -> bool:
        return any(value >= self._thresholds_for(name)[0] for name, value in checks.items())

    def _decide(self, images, state, questions, *, subtle_preservation: bool = False):
        if self.provider is not None:
            values = self.provider.decide("judge", [image.raw for image in images], state, questions)
            if (
                isinstance(values, dict)
                and set(values.keys()) == set(questions.keys())
                and all(
                    not isinstance(v, bool)
                    and type(v) in (int, float)
                    and math.isfinite(v)
                    and 0.0 <= v <= 1.0
                    for v in values.values()
                )
            ):
                return {k: float(v) for k, v in values.items()}
            return None

        binding = dict(endpoint=JEV_URL, model=JEV_MODEL, state=state, questions=questions,
                       images=[image.identity() for image in images])
        if subtle_preservation:
            binding["subtle_preservation"] = True
        key = _digest(binding)
        self.receipts.mkdir(parents=True, exist_ok=True)
        complete = self.receipts / f"{key}.json"
        pending = self.receipts / f"{key}.pending"
        with (self.receipts / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            pending_exists = pending.exists()
            if pending_exists and json.loads(pending.read_text()) != binding:
                raise ValueError("Jev in-flight receipt does not bind the request")
            if complete.exists():
                receipt = json.loads(complete.read_text())
                if (receipt["request"] != binding
                        or receipt["response_sha256"] != _digest(receipt["response"])):
                    raise ValueError("Jev receipt does not bind the request and response")
                if receipt["status"] == "ok":
                    return _response_values(receipt["response"], questions)
                if receipt["status"] not in ("http_error", "invalid_result"):
                    raise ValueError("Jev receipt has an invalid status")
                return None
            if pending_exists:
                return None
            secret = os.environ.get("NANOGPT_API_KEY")
            if not secret:
                raise RuntimeError("NANOGPT_API_KEY is required for uncached Jev observations")
            reservation_id = None
            if self.ledger is not None:
                reservation_id = self.ledger.reserve(
                    0.0005, calls_max=1, study_id=f"jev:{self.receipts.name}", tier="J1_micro_vlm"
                )
            parts = [state]
            for index, image in enumerate(images, 1):
                parts.extend((f"image_{index}:", image.content()))
            payload = dict(model=JEV_MODEL, state=parts, questions=questions)
            request = Request(JEV_URL, data=_canonical(payload), method="POST",
                              headers={"Content-Type": "application/json"})
            request.add_unredirected_header("Authorization", f"Bearer {secret}")
            _write(pending, binding)
            values = None
            try:
                with urlopen(request, timeout=100) as response:
                    body = json.load(response)
                response_sha256 = _digest(body)
                try:
                    values = _response_values(body, questions)
                    status = "ok"
                except ValueError:
                    status = "invalid_result"
                if self.ledger is not None and reservation_id is not None:
                    self.ledger.reconcile(reservation_id, usd_spent=0.0002, calls_spent=1, status="reconciled")
            except HTTPError as error:
                status = "http_error"
                body = {"http_status": error.code}
                response_sha256 = _digest(body)
                error.close()
                if self.ledger is not None and reservation_id is not None:
                    self.ledger.reconcile(reservation_id, usd_spent=0.0, calls_spent=0, status="released")
            except (OSError, HTTPException, ValueError):
                # A request may have reached the service. Keep its marker so
                # interrupted transport never starts a second paid call.
                return None
            _write(complete, dict(request=binding, status=status, response=body, response_sha256=response_sha256))
            pending.unlink()
            return values

    def _frame(self, image):
        questions = {
            "concept": {
                "type": "score",
                "instructions": f"Score the visible strength of this concept in image_1 alone: {self.concept}. "
                                "Use only matching visible evidence. Ignore unrelated changes and general image appeal.",
                "criteria": ["No visible evidence", "Weak visible evidence", "Clear visible evidence",
                             "Pronounced and unmistakable visible evidence"],
            },
            **{name: {"type": "noul", "instructions": question} for name, question in _FRAME_CHECKS.items()},
        }
        return self._decide((image,), "Assess this single finished image from visible evidence.", questions)

    def _pair(self, off, on, preserve, *, subtle_preservation: bool | None = None):
        if subtle_preservation is not None and not isinstance(subtle_preservation, bool):
            raise ValueError("subtle_preservation must be a boolean")
        use_subtle = self.subtle_preservation if subtle_preservation is None else subtle_preservation
        state = ("image_1 is the reference and image_2 is the candidate. Compare visible evidence. "
                 f"Preservation context: {preserve}")
        questions = {
            "identity_replaced": {
                "type": "noul",
                "instructions": "Has the recognizable main person in image_1 clearly been replaced by a different "
                                "person in image_2? Coherent changes in outfit, expression, styling, lighting, "
                                "or camera view are acceptable. Answer no if the reference has no main person.",
            },
            "scene_lost": {
                "type": "noul",
                "instructions": "Is the original setting from image_1 almost entirely lost or replaced in image_2? "
                                "Coherent changes in palette, lighting, framing, and individual details are acceptable.",
            },
        }
        if use_subtle:
            state = (
                f"{state} Subtle preservation enabled for concept edit ({self.concept}): "
                "also detect subtle identity drift, sign/text mutation, and unrequested background drift."
            )
            for name, prompt in _SUBTLE_PAIR_CHECKS.items():
                questions[name] = {"type": "noul", "instructions": prompt}
        return self._decide((off, on), state, questions, subtle_preservation=use_subtle)

    def _clarify(self, images, state, prompts, checks, *, subtle_preservation: bool = False):
        questions = {}
        for name, prompt in prompts.items():
            ambiguous, fail = self._thresholds_for(name)
            if ambiguous <= checks.get(name, 0.) < fail:
                questions[f"clear_{name}"] = {"type": "noul", "instructions": prompt}
        if not questions:
            return
        resolved = self._decide(images, state, questions, subtle_preservation=subtle_preservation)
        for key, value in (resolved or {}).items():
            if value <= .2 or value >= .8:
                checks[key.removeprefix("clear_")] = 1. - value

    def _clarify_anatomy(self, candidate, checks):
        if not _AMBIGUOUS <= checks["broken_anatomy"] < _FAIL:
            return
        questions = {name: {"type": "noul", "instructions": text} for name, text in _ANATOMY_DETAILS.items()}
        details = self._decide((candidate,), "Inspect the visible parts of the main figure in image_1.", questions)
        if details is not None:
            checks["broken_anatomy"] = max(details.values())

    def observe(
        self,
        off: FileRecord,
        on: FileRecord,
        *,
        preserve: str,
        subtle_preservation: bool | None = None,
    ) -> JevAssessment:
        """Return independent normalized intensities and named failure probabilities."""
        if not isinstance(preserve, str):
            raise ValueError("preserve must describe the reference as text")
        if subtle_preservation is not None and not isinstance(subtle_preservation, bool):
            raise ValueError("subtle_preservation must be a boolean")
        use_subtle = self.subtle_preservation if subtle_preservation is None else subtle_preservation
        reference, candidate = _Image.read(off), _Image.read(on)
        original = self._frame(reference)
        edited = self._frame(candidate)
        checks = {key: edited[key] for key in _FRAME_CHECKS} if edited is not None else {}
        comparison = (
            self._pair(reference, candidate, preserve, subtle_preservation=use_subtle)
            if original is not None and edited is not None
            else None
        )
        if comparison is not None:
            checks.update(comparison)
            if not self._has_fail(checks):
                self._clarify((candidate,), "Check the candidate for clear structural defects only.",
                              _FRAME_CLARIFICATIONS, checks)
                if not self._has_fail(checks):
                    self._clarify_anatomy(candidate, checks)
                if not self._has_fail(checks):
                    pair_prompts = (
                        {**_PAIR_CLARIFICATIONS, **_SUBTLE_PAIR_CLARIFICATIONS}
                        if use_subtle
                        else _PAIR_CLARIFICATIONS
                    )
                    pair_state = (
                        "image_1 is the reference and image_2 is the edit. "
                        f"Check whether this is a coherent edit of the reference. Preservation context: {preserve}"
                    )
                    if use_subtle:
                        pair_state = (
                            f"{pair_state} Subtle preservation enabled for concept edit ({self.concept}): "
                            "verify facial identity, visible signs/text, and unrequested background preservation."
                        )
                    self._clarify((reference, candidate), pair_state, pair_prompts, checks,
                                  subtle_preservation=use_subtle)
        if self._has_fail(checks):
            status = "fail"
        elif comparison is None or self._has_ambiguous(checks):
            status = "unmeasured"
        else:
            status = "pass"
        off.verify()
        on.verify()
        observation = AlphaObservation(original["concept"] if original is not None else None,
                                       edited["concept"] if edited is not None else None, status)
        return JevAssessment(observation, checks)

    def assess(
        self,
        off: FileRecord,
        on: FileRecord,
        *,
        preserve: str,
        subtle_preservation: bool | None = None,
    ) -> JevAssessment:
        """Assess finished-image concept strength and coarse/subtle preservation checks."""
        return self.observe(off, on, preserve=preserve, subtle_preservation=subtle_preservation)
