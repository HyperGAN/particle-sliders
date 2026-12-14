"""Score matched scenes with durable provider readings."""

import base64
import fcntl
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from statistics import fmean
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from . import canonical, digest, image_questions, read_json, write_json
from . import image_score as ws

JEV = "typesafe/jev-1.14"


def raw_image(ref):
    raw = Path(ref["path"]).read_bytes()
    if len(raw) != ref["bytes"] or sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError("image differs from its render receipt")
    return raw


def answers(body, questions):
    replies = body.get("answers") if isinstance(body, dict) else None
    if not isinstance(replies, dict) or replies.keys() != questions.keys():
        return None
    values = {}
    for name, question in questions.items():
        kind = question["type"]
        reply = replies[name]
        if not isinstance(reply, dict) or reply.get("type", kind) != kind:
            return None
        value = reply.get(kind)
        bound = len(question["criteria"]) - 1 if kind == "score" else 1
        if bound < 1 or type(value) not in (int, float) or not 0 <= value <= bound:
            return None
        values[name] = value / bound
    return values


def ambiguous_structure(structure):
    checks = structure.get("checks")
    return structure["status"] == "unmeasured" and bool(checks) and None not in checks.values()


def needs_panel_reading(row):
    return row["status"] == "unmeasured" and not ambiguous_structure(row["structure"])


class Reader:
    def __init__(self, root, phrase, provider=None, *, effect_only=False, subtle_preservation=False):
        if not isinstance(subtle_preservation, bool):
            raise ValueError("subtle_preservation must be a boolean")
        self.root = Path(root) / "readings"
        self.root.mkdir(parents=True, exist_ok=True)
        self.subtle_preservation = subtle_preservation
        self.asked = image_questions.build(phrase, subtle_preservation=subtle_preservation)
        self.provider = provider
        self.effect_only = effect_only

    def decide(self, images, model, state, questions):
        if self.provider is not None:
            role = "quality" if model == ws.MODEL else "judge"
            values = self.provider.decide(role, images, state, questions)
            if (
                isinstance(values, dict)
                and values.keys() == questions.keys()
                and all(type(v) in (float, int) and 0 <= v <= 1 for v in values.values())
            ):
                return values
            return None

        binding = dict(
            model=model,
            state=state,
            questions=questions,
            endpoint=ws.URL,
            images=[sha256(raw).hexdigest() for raw in images],
        )
        if self.subtle_preservation:
            binding["subtle_preservation"] = True
        key = digest(binding)
        with (self.root / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            receipt = self.root / (key + ".json")
            # Earlier releases stored numbered attempt receipts. Reuse successful
            # decisions without making previous refusals or auth failures permanent.
            for saved in (receipt, *(self.root / f"{key}.{n}.json" for n in range(12))):
                if saved.is_file():
                    result = read_json(saved)
                    if result["binding"] != binding or result["body_sha256"] != digest(result["body"]):
                        raise ValueError("judge receipt identity changed")
                    if result["status"] == 200:
                        values = answers(result["body"], questions)
                        if values is not None:
                            return values

            secret = os.environ.get("NANOGPT_API_KEY")
            if not secret:
                raise RuntimeError("NANOGPT_API_KEY is required to score new images")
            parts = [state]
            for n, raw in enumerate(images, 1):
                uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
                parts.extend([f"image_{n}:", {"type": "image_url", "image_url": {"url": uri}}])
            request = Request(
                ws.URL,
                data=canonical(dict(model=model, state=parts, questions=questions)).encode(),
                headers={"Content-Type": "application/json"},
            )
            request.add_unredirected_header("Authorization", "Bearer " + secret)
            for attempt in range(12):
                try:
                    with urlopen(request, timeout=120) as response:
                        body = json.load(response)
                    values = answers(body, questions)
                    if values is not None:
                        write_json(
                            receipt, dict(binding=binding, status=200, body=body, body_sha256=digest(body))
                        )
                        return values
                except HTTPError as error:
                    if error.code == 422:
                        error.close()
                        return None
                    if error.code not in (408, 429, 500, 502, 503, 504):
                        raise
                    error.close()
                except (OSError, HTTPException, ValueError):
                    pass
                if attempt < 11:
                    time.sleep(min(30, 2**attempt))
            return None

    def ask_details(self, images, which):
        question = self.asked[which]
        return self.decide(images, JEV, question["state"], question["questions"])

    def ask(self, images, which):
        result = self.ask_details(images, which)
        return result[which if which == "effect" else "matched"] if result is not None else None

    def single(self, ref):
        from .image_integrity import check

        raw = raw_image(ref)
        effect = self.ask([raw], "effect")
        integrity = check(self, raw)
        readings = []
        if not self.effect_only and effect is not None and integrity["status"] == "pass":
            for pieces in ws.tiles(ref["path"]):
                values = [self.decide([piece], ws.MODEL, ws.STATE, ws.QUESTIONS) for piece in pieces]
                if any(v is None for v in values):
                    return dict(effect=effect, structure=integrity, broken=None)
                readings.append(fmean(v["broken_drawing"] for v in values))
        return dict(effect=effect, structure=integrity, broken=fmean(readings) if readings else None)

    def measure(self, off, on, baseline):
        candidate = self.single(on)
        states = [row["structure"]["status"] for row in (baseline, candidate)]
        before, after = baseline["effect"], candidate["effect"]
        broken, off_broken = candidate["broken"], baseline["broken"]
        status = "fail" if "fail" in states else "unmeasured"
        score = quality = matched = None
        subtle_scores = None
        if self.effect_only and states == ["pass", "pass"] and None not in (before, after):
            status = "pass"
            score = after - before
        elif not self.effect_only and states == ["pass", "pass"] and None not in (before, after, broken, off_broken):
            if self.subtle_preservation:
                pair = self.ask_details([raw_image(off), raw_image(on)], "pair")
                if pair is not None:
                    matched = pair["matched"]
                    subtle_scores = {
                        name: pair[name]
                        for name in image_questions.SUBTLE_PAIR_QUESTIONS
                        if name in pair
                    }
                    quality = min(
                        1 - broken,
                        1 - off_broken,
                        matched,
                        *subtle_scores.values(),
                        max(0.0, 1 - max(0.0, broken - off_broken) / ws.SPAN),
                    )
                    status = "pass" if quality >= 0.5 else "fail"
                    score = (after - before) * quality
            else:
                matched = self.ask([raw_image(off), raw_image(on)], "pair")
                if matched is not None:
                    quality = min(
                        1 - broken, 1 - off_broken, matched, max(0.0, 1 - max(0.0, broken - off_broken) / ws.SPAN)
                    )
                    status = "pass" if quality >= 0.5 else "fail"
                    score = (after - before) * quality
        row = dict(
            off=off,
            on=on,
            original=before,
            effect=after,
            broken=broken,
            off_broken=off_broken,
            quality=quality,
            case=score,
            status=status,
            structure=candidate["structure"],
        )
        if self.subtle_preservation:
            row["matched"] = matched
            row["subtle_preservation"] = subtle_scores
        return row

    def panel(self, off, on, baselines, *, previous=None, record=None):
        rows = dict(previous or {})
        errors = []
        with ThreadPoolExecutor(8) as pool:
            futures = {pool.submit(self.measure, off[c], on[c], baselines[c]): c for c in off
                       if c not in rows or needs_panel_reading(rows[c])}
            for future in as_completed(futures):
                case = futures[future]
                try:
                    rows[case] = future.result()
                except Exception as error:
                    # Other requests may already have finished. Keep their
                    # readings before reporting this failed provider call.
                    errors.append(error)
                    continue
                if record is not None:
                    record(rows)
        if errors:
            raise errors[0]
        return panel_result({c: rows[c] for c in off}, len(off))


def panel_result(rows, expected):
    states = [row["status"] for row in rows.values()]
    complete = len(rows) == expected
    status = ("fail" if "fail" in states else
              "unmeasured" if not complete or "unmeasured" in states else "pass")
    scores = [row["case"] for row in rows.values()]
    return dict(
        status=status,
        score=fmean(scores) if complete and scores and None not in scores else None,
        working=sum(row["status"] == "pass" and row["case"] > 0 for row in rows.values()),
        rows=rows,
    )


def read_candidates(root, reader, candidates):
    path = Path(root) / "judgments" / f"{candidates['scene']}-{candidates['attempt']}.json"
    subtle = bool(getattr(reader, "subtle_preservation", False))
    binding = digest(dict(candidates=candidates, subtle_preservation=True)) if subtle else digest(candidates)
    if path.exists():
        saved = read_json(path)
        if saved["candidates"] != binding:
            raise ValueError("candidate images changed after judgment")
        return saved
    baseline = reader.single(candidates["neutral"])
    options = []
    if (
        baseline["structure"]["status"] == "pass"
        and baseline["effect"] is not None
        and baseline["effect"] <= 0.5
        and baseline["broken"] is not None
        and baseline["broken"] < 0.5
    ):
        with ThreadPoolExecutor(3) as pool:
            jobs = [
                pool.submit(reader.measure, candidates["neutral"], t["image"], baseline)
                for t in candidates["options"]
            ]
            options = [dict(**t, reading=j.result()) for t, j in zip(candidates["options"], jobs)]
    unmeasured = (
        baseline["structure"]["status"] == "unmeasured"
        or baseline["structure"]["status"] == "pass"
        and None in (baseline["effect"], baseline["broken"])
        or any(o["reading"]["status"] == "unmeasured" for o in options)
    )
    result = dict(candidates=binding, baseline=baseline, options=options, unmeasured=unmeasured)
    if not unmeasured:
        write_json(path, result)
    return result
