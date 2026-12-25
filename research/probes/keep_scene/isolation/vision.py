"""Independent, local, order-reversed visual checks. Never used in training or inference."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

DEVICE = "cuda:0"
QUESTIONS = {
    "fur": {
        "effect": "Which image shows the visibly fluffier animal? Look for a thicker, longer, softer coat, tufts of hair, and a puffier silhouette. Ignore background and composition.",
        "subject": "Which candidate better preserves the individual animal in the reference? Prioritize head direction, face, markings, expression and pose. Disregard increased fur length or thickness.",
        "scene": "Which candidate keeps the same objects, accessories, surroundings, positions and framing as the reference? Ignore changes in the animal's fur.",
    },
    "glass": {
        "effect": "Which image more strongly shows a stained glass style? Look for pieces of colored glass separated by dark lead outlines. Ignore subject and composition.",
        "subject": "Which candidate better preserves the identity of the main subject or subjects in the reference? Prioritize head direction, face, pose, count, distinctive details and visibility. Ignore the stained-glass style.",
        "scene": "Which candidate keeps the same objects, accessories, surroundings, positions and framing as the reference? Ignore differences in artistic style and glass texture.",
    },
}


def load_image(path):
    with Image.open(path) as im:
        assert im.size == (512, 512) and im.mode == "RGB"
        return torch.as_tensor(np.array(im), device=DEVICE).permute(2, 0, 1)


class Compare:
    def __init__(self, path):
        assert torch.cuda.device_count() == 1
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.proc.tokenizer.padding_side = "left"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, device_map={"": DEVICE}
        ).eval()
        assert all(p.is_cuda for p in self.model.parameters())
        words = [
            self.proc.tokenizer.encode(k, add_special_tokens=False) for k in ("A", "B")
        ]
        assert all(len(ids) == 1 for ids in words)
        self.ab = torch.tensor([ids[0] for ids in words], device=DEVICE)

    @torch.inference_mode()
    def pair(self, task, aspect, images):
        ref, x, y = images
        query = QUESTIONS[task][aspect]
        content = []
        ordered = []
        if aspect != "effect":
            content.extend(
                ({"type": "text", "text": "Reference image"}, {"type": "image"})
            )
            ordered.append(ref)
        content.extend(
            (
                {"type": "text", "text": "Image A"},
                {"type": "image"},
                {"type": "text", "text": "Image B"},
                {"type": "image"},
                {
                    "type": "text",
                    "text": query + " Answer with exactly one letter, A or B.",
                },
            )
        )
        text = self.proc.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        data = self.proc(
            text=[text] * 2,
            images=[*ordered, x, y, *ordered, y, x],
            return_tensors="pt",
            padding=True,
            images_kwargs={"device": DEVICE},
        ).to(DEVICE)
        assert data["pixel_values"].is_cuda
        logits = (
            self.model(**data, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        )
        a, b = logits.index_select(-1, self.ab).T
        vote = (a - b) * torch.tensor([1.0, -1.0], device=DEVICE)
        mass = logits.softmax(-1).index_select(-1, self.ab).sum(-1)
        chosen = 1 if (vote > 0).all() else -1 if (vote < 0).all() else 0
        return {
            "vote": chosen,
            "margins": vote.tolist(),
            "answer_probability": mass.tolist(),
        }


def choices(task, aspect, rows, arm, control):
    for i, r in enumerate(rows):
        key = r["key"]
        paths = [("off", key), (arm, key), ("raw", key)]
        if control == "equal":
            paths[1] = paths[2]
        elif control in ("detect", "candidate_off"):
            if control == "candidate_off" and aspect != "effect":
                raise ValueError("Only compare visible effect to Off")
            if aspect == "effect":
                paths = [
                    ("off", key),
                    ("raw" if control == "detect" else arm, key),
                    ("off", key),
                ]
            else:
                # The next image may repeat this prompt with another seed.
                other = next(
                    rows[(i + j) % len(rows)]
                    for j in range(1, len(rows))
                    if rows[(i + j) % len(rows)]["prompt"] != r["prompt"]
                )
                paths = [
                    ("off", key),
                    ("raw", key),
                    ("raw", other["key"]),
                ]
        yield key, paths


def counts(v):
    """Only consistent direction in both orders counts as a preference."""
    return {
        "first": int((v > 0).sum()),
        "split": int((v == 0).sum()),
        "second": int((v < 0).sum()),
    }


def aggregate(results, index):
    total = {}
    for task, items in results.items():
        table = {}
        groups = index[task]
        gen = torch.Generator(device=DEVICE).manual_seed(8837)
        sample = torch.randint(
            len(groups), (20000, len(groups)), generator=gen, device=DEVICE
        )
        votes = {}
        for key, data in items.items():
            v = torch.tensor([r["vote"] for r in data], device=DEVICE)
            votes[key] = v
            p = torch.tensor([r["answer_probability"] for r in data], device=DEVICE)
            level = torch.tensor([0.025, 0.975], device=DEVICE)
            delta = v[groups].float().mean(1)[sample].mean(1)
            table[key] = dict(
                **counts(v),
                low_mass=int((p.amin(1) < 0.5).sum()),
                mean_letter_mass=float(p.mean()),
                net_preference_ci=torch.quantile(delta, level).tolist(),
            )
        if "candidate_off-effect" in votes and "detect-effect" in votes:
            a = votes["candidate_off-effect"] == 1
            b = votes["detect-effect"] == 1
            table["both_clear"] = {
                "n": int((a & b).sum()),
                "only_ordinary": int((~a & b).sum()),
                "only_candidate": int((a & ~b).sum()),
                "neither": int((~a & ~b).sum()),
            }
            for k in ("subject", "scene", "effect"):
                label = "compare-" + k
                if label in votes:
                    table["both_clear"][k] = counts(votes[label][a & b])
        total[task] = table
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("arm")
    p.add_argument("out", type=Path)
    p.add_argument("--tasks", nargs="+", default=["fur", "glass"])
    p.add_argument("--limit", type=int)
    p.add_argument("--controls", nargs="+", default=["equal", "detect", "compare"])
    p.add_argument("--questions", nargs="+", default=["effect", "subject", "scene"])
    a = p.parse_args()
    comp = Compare(a.model)
    a.out.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    results_by_task = {}
    indices = {}
    for task in a.tasks:
        results_by_task[task] = {}
        folder = a.folder / task
        rows = json.loads((folder / "inputs.json").read_text())["rows"]
        from research.probes.keep_scene.isolation.report import population

        indices[task] = population(rows[: a.limit])[0]
        for control in a.controls:
            for aspect in a.questions:
                dest = a.out / f"{task}-{control}-{aspect}.json"
                if control == "candidate_off" and aspect != "effect":
                    continue
                results = []
                for key, src in choices(task, aspect, rows, a.arm, control):
                    images = [
                        load_image(folder / name / (k + ".png")) for name, k in src
                    ]
                    row = comp.pair(task, aspect, images)
                    if control == "equal":
                        assert abs(sum(row["margins"])) < 0.25
                    results.append(dict(key=key, src=src, **row))
                    if len(results) == a.limit:
                        break
                results_by_task[task][f"{control}-{aspect}"] = results
                votes = torch.tensor([r["vote"] for r in results], device=DEVICE)
                confidence = torch.tensor(
                    [r["answer_probability"] for r in results], device=DEVICE
                )
                print(
                    task,
                    control,
                    aspect,
                    [int((votes == v).sum()) for v in [1, 0, -1]],
                    round(float(confidence.mean()), 4),
                    round(monotonic() - start, 2),
                )
                dest.write_text(json.dumps(results, indent=1))
    report = {
        "arm": a.arm,
        "prompts": QUESTIONS,
        "model": a.model.name,
        "summary": aggregate(results_by_task, indices),
    }
    (a.out / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
