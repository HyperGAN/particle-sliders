"""Read retained collections locally. Returned rows contain features and provenance only."""

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


def digest(value):
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as source:
        result = sha256()
        while chunk := source.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


@dataclass
class Source:
    workspace: Path
    manifests: dict = field(default_factory=dict)
    media: set = field(default_factory=set)

    def read(self, path):
        content = path.read_bytes()
        self.manifests[str(path.relative_to(self.workspace))] = sha256(content).hexdigest()
        return json.loads(content)

    def output(self, ref):
        path = Path(ref["path"])
        if not path.is_absolute():
            raise ValueError(f"Unexpected relative output path: {path}")
        self.media.add(ref["sha256"])
        return features(path, ref["sha256"])


@lru_cache(maxsize=4096)
def features(path, expected):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"Media digest mismatch: {path}")
    if path.suffix == ".txt":
        return Counter(re.findall(r"\b\w+\b", content.decode().casefold()))
    with Image.open(BytesIO(content)) as image:
        rgb = image.convert("RGB").resize((128, 128), Image.Resampling.BOX)
        hsv = np.asarray(rgb.convert("HSV"), dtype=float) / 255
        # Hue is circular. Saturation weighting suppresses undefined grays.
        hue = np.angle(np.mean(hsv[..., 1] * np.exp(2j * np.pi * hsv[..., 0]))) / (2 * np.pi)
        luminance = np.asarray(rgb.convert("L"), dtype=float) / 255
        dy, dx = np.gradient(luminance)
        return np.array([hue, hsv[..., 1].mean(), hsv[..., 2].mean(),
                         np.mean(np.hypot(dx, dy) > 0.08)])


def difference(source, neutral, positive):
    a, b = source.output(neutral), source.output(positive)
    if isinstance(a, Counter):
        changes = {}
        for token in a.keys() | b.keys():
            # Jeffreys-smoothed odds of this word against all other words in each reply.
            def odds(counter):
                n = counter[token]
                return np.log((n + 0.5) / (counter.total() - n + 0.5))
            changes[token] = float(odds(b) - odds(a))
        # Unseen-on-both tokens still have a length-dependent smoothed log-odds change.
        return changes, float(np.log((a.total() + 0.5) / (b.total() + 0.5)))
    delta = b - a
    delta[0] = (delta[0] + 0.5) % 1 - 0.5
    return dict(zip(("hue_turns", "saturation", "brightness", "edge_density"), delta)), 0.0


@dataclass
class Attempt:
    scene: str
    frame: str | None
    round: int | None
    options: list
    selected: int | None
    admitted: bool


def best_of(source, path, audit=None):
    data = source.read(path)
    if audit is not None and source.read(audit)["collection_sha256"] != digest(data):
        raise ValueError("Saved audit and collection digests differ")
    def identity(pair, round_index):
        return (round_index, pair["seed"], pair["neutral"]["output"]["sha256"],
                pair["positive"]["output"]["sha256"])

    selected = Counter(identity(s, s["round"]) for s in data["selected"])
    observed = Counter()
    rows = []
    for group in data["rounds"]:
        for rank in group["ranking"]:
            key = digest(rank["prompt"])
            options = []
            for case in rank["cases"]:
                neutral, positive = (case[s]["output"] for s in ("neutral", "positive"))
                options.append(difference(source, neutral, positive))
            best = rank["best"]
            case = rank["cases"][best]
            pair = identity(case, group["index"])
            admitted = observed[pair] < selected[pair]
            if admitted:
                observed[pair] += 1
            rows.append(Attempt(key, None, group["index"], options, best, admitted))
    if observed != selected:
        raise ValueError("Some selected seed, round and media bindings were not found in the ranked cases")
    return data["identity"]["vibe"], rows, {"declared_selected": len(data["selected"])}


def teacher_file(source, path):
    data = source.read(path)
    spec = source.read(path.with_name("spec.json"))
    grid = {s["id"]: s for s in spec.get("grid", spec)["teaching"]}
    observed = []
    rows = []
    for record in data.get("attempts", data.get("record", [])):
        scene, attempt = record["scene"], record["attempt"]
        if "options" in record:
            options = [o for o in record["options"] if isinstance(o.get("case"), (float, int))]
            neutral = record["neutral"]
        else:
            # Some products store only status in the progress file. Bind the full
            # judgment to its exact candidates document and match its image IDs.
            key = f"{scene}-{attempt}.json"
            candidates = source.read(path.parent / "candidates" / key)
            judgment = source.read(path.parent / "judgments" / key)
            if (candidates["scene"], candidates["attempt"], candidates["seed"]) != (
                    scene, attempt, record["seed"]):
                raise ValueError(f"Different scene, round or seed in candidate record: {key}")
            if judgment["candidates"] != digest(candidates):
                raise ValueError(f"Candidate binding mismatch: {key}")
            allowed = {o["image"]["sha256"] for o in candidates["options"]}
            if any(o["image"]["sha256"] not in allowed for o in judgment["options"]):
                raise ValueError("Judged image absent from bound candidate set")
            options = [o for o in judgment["options"] if isinstance(o["reading"].get("case"), (int, float))]
            neutral = candidates["neutral"]
        chosen = None
        if record["chosen"] is not None:
            pair = data["kept"][scene]
            if pair["seed"] != record["seed"]:
                raise ValueError("Chosen case seed differs from the frozen teacher")
            if pair["neutral_image"]["sha256"] != neutral["sha256"]:
                raise ValueError("Chosen case has a different neutral")
            chosen = next(i for i, o in enumerate(options)
                          if o["image"]["sha256"] == pair["positive_image"]["sha256"]
                          and o["positive"] == record["chosen"])
            observed.append(scene)
        vals = [difference(source, neutral, o["image"]) for o in options]
        rows.append(Attempt(scene, grid[scene].get("framing"), attempt, vals, chosen, chosen is not None))
    if sorted(observed) != sorted(data["kept"]):
        raise ValueError("Incomplete admission record")
    return data["vibe"], rows, {"threshold_changes": data.get("admission", {}).get("changes"),
                                "declared_selected": len(observed)}


def final_boss(source, root, arm):
    import torch
    selection = source.read(root / "teachers" / (arm + "-selection.json"))
    directory = root / "targets" / arm
    index = source.read(directory / "index.json")
    shards = {s["row"]: s for s in index["shards"]}
    rows = []
    for scene in selection["scenes"]:
        key = scene["scene"]
        shard = shards[key]
        path = directory / shard["path"]
        if file_hash(path) != shard["sha256"]:
            raise ValueError("Frozen target shard checksum mismatch")
        # mmap reads only the row metadata. No tensor calculation is required.
        pair = torch.load(path, mmap=True, weights_only=True, map_location="cpu")["row"]["selection"]
        options = [o for o in scene["options"] if isinstance(o.get("case"), (int, float))]
        chosen = next(i for i, o in enumerate(options) if o["name"] == scene["selected"])
        if options[chosen]["image"]["sha256"] != pair["positive"]["output"]["sha256"]:
            raise ValueError("Frozen target does not match the recorded selection")
        vals = [difference(source, pair["neutral"]["output"], o["image"]) for o in options]
        frame = "added portrait" if key.startswith("portrait-") else "parent scene"
        rows.append(Attempt(key, frame, None, vals, chosen, True))
    return "Final Boss", rows, {"target_fingerprint": index["fingerprint"],
                                "declared_selected": len(index["shards"])}
