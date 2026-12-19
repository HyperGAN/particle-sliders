"""Read immutable score bindings. Only digests, counts and aggregate statistics leave this process."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageStat


def digest(value, ascii=False):
    payload = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=ascii,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class Evidence:
    def __init__(self, workspace):
        self.workspace = workspace
        self.manifest = {}
        self.media = {}
        self.readings = {}
        self.by_request = defaultdict(list)
        self.index = defaultdict(set)
        self.status = Counter()
        self.questions = Counter()

    def read(self, path):
        data = path.read_bytes()
        self.manifest[str(path.relative_to(self.workspace))] = hashlib.sha256(
            data
        ).hexdigest()
        return json.loads(data)

    def verify(self, ref):
        key = ref["sha256"]
        if key not in self.media:
            path = Path(ref["path"])
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != key or (
                "bytes" in ref and ref["bytes"] != len(raw)
            ):
                raise ValueError(f"media binding differs: {key}")
            self.media[key] = path
        return key

    def load(self, dirs):
        for folder in dirs:
            for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_ino):
                doc = self.read(path)
                core = "request" in doc and "response_sha256" in doc
                if not core and "body_sha256" not in doc:
                    self.status["unbound"] += 1
                    continue
                binding = doc["request" if core else "binding"]
                key = digest(binding, core)
                body = doc["response" if core else "body"]
                if (
                    key != path.name.split(".")[0]
                    or digest(body, core)
                    != doc["response_sha256" if core else "body_sha256"]
                ):
                    raise ValueError(f"request or response hash mismatch: {path.name}")
                if doc["status"] != ("ok" if core else 200):
                    self.status["unsuccessful"] += 1
                    continue
                model = binding["model"]
                served = body.get("model", model)
                if served != model and not served.startswith(model + "-"):
                    self.status["different_served_model"] += 1
                    continue
                if body.get("answers", {}).keys() != binding["questions"].keys():
                    self.status["invalid_answers"] += 1
                    continue
                images = tuple(
                    i["sha256"] if isinstance(i, dict) else i for i in binding["images"]
                )
                q = digest(binding["questions"])
                for role, spec in binding["questions"].items():
                    response = body["answers"][role]
                    kind = spec["type"]
                    limit = len(spec["criteria"]) - 1 if kind == "score" else 1
                    val = response.get(kind)
                    if (
                        response.get("type", kind) != kind
                        or type(val) not in (float, int)
                        or not 0 <= val <= limit
                        or limit < 1
                    ):
                        self.status["invalid_value"] += 1
                        continue
                    value = val / limit
                    item = {
                        "images": images,
                        "value": value,
                        "role": role,
                        "state": digest(binding["state"]),
                        "questions": q,
                        "model": served,
                        "endpoint": digest(binding["endpoint"]),
                    }
                    identity = (
                        key,
                        role,
                        doc["response_sha256" if core else "body_sha256"],
                    )
                    request = (key, role)
                    if (
                        self.by_request[request]
                        and item not in self.by_request[request]
                    ):
                        self.status["distinct_readings_for_shared_request"] += 1
                    if identity not in self.readings:
                        self.questions[(served, role, q)] += 1
                        self.index[(images, role, round(value, 10))].add(q)
                        self.readings[identity] = item
                        self.by_request[request].append(item)
                self.status["successful_files"] += 1

    def matches(self, images, role, value):
        return (
            self.index.get((tuple(images), role, round(value, 10)), ())
            if value is not None
            else ()
        )

    def image_features(self, key):
        path = self.media[key]
        with Image.open(path) as image:
            if image.format != "PNG":
                raise ValueError("expected a PNG")
            hsv = ImageStat.Stat(image.convert("RGB").convert("HSV"))
            return [path.stat().st_size, hsv.mean[1] / 255, hsv.mean[2] / 255]
