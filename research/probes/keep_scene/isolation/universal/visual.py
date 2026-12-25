"""Blind, order-reversed votes with image-bound reuse of identical comparisons.

Use once per model and fixed panel. The reference controls and exact copies
are keyed by decoded pixel digest, not by method name. Cached votes may be
replayed only for the same panel, questions, evaluator and candidate pair.
"""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import torch

from research.probes.keep_scene.isolation import report, seal, vision
from research.probes.keep_scene.isolation.universal.auto.native_probe import get, write


def common(a):
    code = {
        k: seal.digest(p)
        for k, p in [
            ("vision", Path(vision.__file__)),
            ("summary", Path(report.__file__)),
            ("run", Path(__file__)),
        ]
    }
    model = {
        p.name: seal.digest(p)
        for p in sorted(a.model.iterdir())
        if p.suffix in {".json", ".txt", ".jinja", ".safetensors"}
    }
    assert "config.json" in model and any(k.endswith(".safetensors") for k in model)
    return {
        "model": model,
        "code": code,
        "prompt": vision.QUESTIONS,
        "tasks": {t: seal.digest(a.folder / t / "inputs.json") for t in a.tasks},
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
    }


def receipt(f, meta):
    if f.exists():
        assert get(f) == meta, "Changed inputs found. Start another result directory."
    else:
        write(f, meta)


@torch.inference_mode()
def run(a):
    assert torch.cuda.device_count() == 1 and __debug__
    manifest = common(a)
    receipt(a.out / "inputs.json", manifest)
    judge = vision.Compare(a.model)
    start = monotonic()
    stats = Counter()
    indexed = {}
    for task in a.tasks:
        base = a.folder / task
        prompt_rows = get(base / "inputs.json")["rows"]
        groups = report.population(prompt_rows)[0]
        stamps = {}
        for key in {"raw", "off", *a.arms}:
            if key == "off":
                expected = get(base / key / "hashes.json")
            else:
                expected = {
                    r["key"]: r["sha"] for r in get(base / key / "metrics.json")
                }
            assert set(expected) == {r["key"] for r in prompt_rows}
            for case, h in expected.items():
                png = base / key / (case + ".png")
                assert seal.rgb(png) == h
                stamps[key, case] = h
        for arm in a.arms:
            folder = a.out / arm
            scores = {}
            for control in ("equal", "detect", "candidate_off", "compare"):
                for aspect in ("effect", "subject", "scene"):
                    if control == "candidate_off" and aspect != "effect":
                        continue
                    out = []
                    for label, src in vision.choices(
                        task, aspect, prompt_rows, arm, control
                    ):
                        prompt_id = {
                            "task": task,
                            "aspect": aspect,
                            "pixels": [stamps[k] for k in src],
                        }
                        digest = seal.digest_rows(prompt_id)
                        path = a.out / "cache" / digest[:2] / (digest + ".json")
                        if path.exists():
                            answer = get(path)
                            assert answer["id"] == prompt_id
                            stats["hits"] += 1
                        else:
                            inputs = [
                                vision.load_image(base / k / (item + ".png"))
                                for k, item in src
                            ]
                            resp = judge.pair(task, aspect, inputs)
                            del inputs
                            answer = {"id": prompt_id, "response": resp}
                            write(path, answer)
                            stats["forwards"] += 1
                        val = answer["response"]
                        if control == "equal":
                            assert abs(sum(val["margins"])) < 0.25
                        out.append(
                            {
                                "key": label,
                                "src": [list(k) for k in src],
                                "receipt": digest,
                                **val,
                            }
                        )
                    key = control + "-" + aspect
                    receipt(folder / (task + "-" + key + ".json"), out)
                    scores[key] = out
                    counts = vision.counts(
                        torch.tensor([v["vote"] for v in out], device="cuda")
                    )
                    print(task, arm, key, counts, round(monotonic() - start, 2))
            indexed.setdefault(arm, {})[task] = vision.aggregate(
                {task: scores}, {task: groups}
            )[task]
    for arm, table in indexed.items():
        receipt(
            a.out / arm / "report.json",
            {
                "arm": arm,
                "prompts": vision.QUESTIONS,
                "model": a.model.name,
                "summary": table,
            },
        )
    print("Computed and reused", dict(stats), round(monotonic() - start, 2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument(
        "--tasks", choices=("fur", "glass"), nargs="+", default=["fur", "glass"]
    )
    a = p.parse_args()
    assert len(set(a.arms)) == len(a.arms)
    run(a)


if __name__ == "__main__":
    main()
