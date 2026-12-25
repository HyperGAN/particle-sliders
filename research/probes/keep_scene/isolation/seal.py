"""Record the final comparison before any of its candidate images are rendered.

No tensors are evaluated here. The inputs, settings, parent hashes and image scoring
sources are bound to a small shareable receipt. After the run, check every case and
method against it, including ordinary dials and weaker results.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
TEST = "202090b7a067981505c1857dd2d403fdafac73f8f4a664c417fb63465ede1cae"
NATIVE = (
    "panel.py",
    "native.py",
    "edit.py",
    "timing.py",
    "timing_rule.py",
    "screen.py",
    "measure.py",
    "routing.py",
    "universal/auto/bundle.py",
    "universal/auto/probe.py",
    "universal/auto/gate.py",
)
STUDY = (
    "PROTOCOL.md",
    "seal.py",
    "universal/manifest.py",
    "universal/locked.py",
    "universal/audit.py",
    "universal/inspection.py",
    "scenes.py",
    *NATIVE,
    "report.py",
    "vision.py",
    "universal/visual.py",
    "universal/dose_votes.py",
    "universal/pairing.py",
    "subjects.py",
    "packet.py",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def digest_rows(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def rgb(path):
    with Image.open(path) as img:
        assert img.mode == "RGB" and img.size == (512, 512)
        return hashlib.sha256(img.tobytes()).hexdigest()


def recipe(task, method, roots, source, stats, geometry):
    parent = method.get("embedded") or method.get("parent", "raw")
    sha = source if parent == "raw" else digest(Path(roots[task][parent]))
    row = {"method": method, "source": source, "weights": sha}
    if method.get("matrix"):
        row["matrix"] = digest(geometry / task / (method["matrix"] + ".safetensors"))
    if method.get("edit") or method.get("matrix"):
        row["moments"] = digest(stats / task / "stats.safetensors")
    return row


def evaluators():
    files = {key: digest(Path(os.environ[key])) for key in ("CLIP", "RN50")}
    for key in ("DINO", "VLM"):
        root = Path(os.environ[key])
        files[key] = {
            p.name: digest(p)
            for p in sorted(root.iterdir())
            if p.suffix in (".json", ".safetensors", ".txt", ".jinja")
        }
        assert "config.json" in files[key] and any(
            n.endswith(".safetensors") for n in files[key]
        )
    return files


def validated_dials(methods):
    values = []
    for m in methods:
        label = m["name"]
        if label.startswith("dial"):
            assert len(label) == 7 and label[4:].isdigit()
            scale = int(label[4:])
            assert (
                scale > 0 and scale != 100 and m == {"name": label, "gain": scale / 100}
            )
            values.append(scale)
    assert values == sorted(set(values))
    assert values and values[0] < 100 < values[-1]
    return [f"dial{i:03d}" for i in values]


def validate_heads(methods, roots, proofs, tasks):
    labels = {m["name"] for m in methods if m.get("embedded")}
    assert labels == set(proofs)
    for m in methods:
        key = m["name"]
        if key not in labels:
            continue
        info = proofs[key]
        combined = info["parent"] != "raw"
        expected = {"name": key, "embedded": key}
        if combined:
            expected["parent"] = info["parent"]
        assert m == expected
        assert info["implementation"] == "embedded"
        assert info["target"] == ("delay3" if combined else key.removeprefix("cold-"))
        assert len(info["intended"]) == 10 and all(
            0 <= v <= 2 for v in info["intended"]
        )
        for task, original in tasks.items():
            child = info["sliders"][task]
            assert child["head_sha256"] == info["head"]
            assert child["packed_sha256"] == digest(Path(roots[task][key]))
            if combined:
                assert child["source_sha256"] == digest(Path(roots[task][m["parent"]]))
                assert child["original_sha256"] == original["old"]
            else:
                assert child["source_sha256"] == original["old"]
    return labels


def check_times(path, method, rows):
    duration = read(path / "duration.json")
    assert len(duration) == len(rows)
    for row, seconds in zip(rows, duration, strict=True):
        assert seconds > 0
        assert read(path / (row["key"] + ".seconds.json")) == {
            "key": row["key"],
            "method": method,
            "rgb": row["sha"],
            "seconds": seconds,
        }


def build(args):
    assert digest(args.inputs) == TEST
    data = read(args.inputs)
    roots = read(args.roots) if args.roots else {}
    methods = read(args.methods)
    keys = [m["name"] for m in methods]
    assert len(set(keys)) == len(keys) and not set(keys) & {"raw", "off"}
    assert set(args.primary).issubset(keys) and set(args.pack) <= set(keys)
    dials = validated_dials(methods)
    assert len(args.primary) == len(set(args.primary))
    assert not any(name.startswith("dial") for name in args.primary)
    proofs = read(args.methods.parent / "head-proofs.json")
    panel = {}
    for task, subdir in [("fur", "fur1"), ("glass", "stage2")]:
        raw = digest(args.root / subdir / "raw-256.safetensors")
        meta = read(args.root / subdir / "pair-256.json")
        assert raw == meta["baseline"]
        assert all(p["backbone"] == meta["model"]["sha256"] for p in proofs.values())
        rows = data[task]
        assert len(rows) == 48 and len({v["prompt"] for v in rows}) == 24
        assert len({v["seed"] for v in rows}) == len(rows)
        panel[task] = {
            "old": raw,
            "model": digest_rows(meta["model"]),
            "rows": digest_rows(rows),
            "candidates": [
                recipe(task, r, roots, raw, args.stats, args.geometry)
                for r in [{"name": "raw"}, *methods]
            ],
        }
    auto = validate_heads(methods, roots, proofs, panel)
    assert not auto.intersection(args.pack)
    assert set(keys) == set(dials) | auto | set(args.pack)
    assert all(
        m["name"] == m.get("parent") and set(m) == {"name", "parent"}
        for m in methods
        if m["name"] in args.pack
    )
    return {
        "version": 2,
        "heads": proofs,
        "test": TEST,
        "evaluators": evaluators(),
        "method_file": digest(args.methods),
        "pack": args.pack,
        "steps": 10,
        "primary": args.primary,
        "arms": keys,
        "dials": dials,
        "rule": "Show all matched samples and effect versus drift curves by concept. Compare to ordinary at the same estimated effect where bracketed. Historical cutoffs are diagnostics only. See PROTOCOL.md.",
        "sources": {k: digest(HERE / k) for k in STUDY},
        "data": panel,
    }


def check(root, seal):
    verified = 0
    for task, spec in seal["data"].items():
        info = read(root / task / "inputs.json")
        assert (info["source"], info["steps"], info["test"]) == (
            spec["old"],
            seal["steps"],
            seal["test"],
        )
        assert digest_rows(info["rows"]) == spec["rows"]
        assert digest_rows(info["model"]) == spec["model"]
        assert info.get("size", 512) == 512
        order = [(v["key"], v["seed"]) for v in info["rows"]]
        off = root / task / "off"
        baseline = read(off / "hashes.json")
        assert baseline == {k: rgb(off / (k + ".png")) for k, _ in order}
        check_times(
            off,
            {"name": "off", "gain": 0.0},
            [{"key": k, "sha": baseline[k]} for k, _ in order],
        )
        actual = {x.parent.name for x in (root / task).glob("*/metrics.json")}
        assert actual == {"raw", *seal["arms"]}
        for item in spec["candidates"]:
            name = item["method"]["name"]
            path = root / task / name
            rec = read(path / "source.json")
            for k in ("source", "weights", "method"):
                assert rec[k] == item[k]
            if name in seal["pack"]:
                assert rec["packed"] == digest(
                    root / "adapters" / task / (name + ".safetensors")
                )
            if item["method"].get("embedded"):
                for key, _ in order:
                    gain = read(path / (key + ".gains.json"))
                    assert len(gain) == seal["steps"] and all(0 <= v <= 2 for v in gain)
            rows = read(path / "metrics.json")
            assert [(v["key"], v["seed"]) for v in rows] == order
            assert all(v["task"] == task and v["name"] == name for v in rows)
            assert all(rgb(path / (v["key"] + ".png")) == v["sha"] for v in rows)
            check_times(path, item["method"], rows)
            verified += len(rows)
    return verified


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--methods", type=Path, required=True)
    p.add_argument("--roots", type=Path)
    p.add_argument("--stats", type=Path)
    p.add_argument("--geometry", type=Path)
    p.add_argument("--primary", nargs="+", required=True)
    p.add_argument("--pack", nargs="+", required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    record = build(a)
    if a.verify:
        assert record == read(a.receipt)
        print("verified", check(a.folder, record), "scored observations")
    else:
        assert not a.folder.exists()
        with a.receipt.open("x") as output:
            json.dump(record, output, indent=1, sort_keys=True, allow_nan=False)
    print("sealed", digest(a.receipt), record["primary"], record["arms"])


if __name__ == "__main__":
    main()
