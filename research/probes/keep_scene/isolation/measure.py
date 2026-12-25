"""Native image probes. All feature extraction, distances and reductions run on CUDA."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import clip
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import Dinov2Model

DEV = "cuda:0"
QUERIES = {
    "fur": [
        ("a very fluffy animal", "an animal"),
        ("a subject with thick fluffy long fur", "a subject with smooth short fur"),
        ("a drawing of a fluffy furry animal", "a drawing of a sleek animal"),
        ("wispy tufts of soft puffy fur", "smooth flat coat"),
        ("a very fluffy coat of fur", "a short coat of fur"),
    ],
    "glass": [
        ("a stained glass illustration", "an illustration"),
        ("a colorful stained glass window", "a colorful drawing"),
        ("a stained glass mosaic", "a painting"),
        (
            "a scene made of pieces of stained glass with lead outlines",
            "a regular anime scene",
        ),
        ("stained glass artwork", "anime artwork"),
    ],
}
SECOND = {
    "fur": [
        ("longhaired animal with fluffy fur", "shorthaired animal"),
        ("extremely fluffy animal", "ordinary animal"),
        ("shaggy long fur", "sleek looking fur"),
    ],
    "glass": [
        ("stained-glass art", "traditional art"),
        ("an image in stained glass", "a hand drawn image"),
        ("stained glass mosaic", "anime illustration"),
    ],
}


def unit(x):
    return F.normalize(x.float(), dim=-1)


def vec(x):
    return torch.tensor(x, device=DEV).view(1, -1, 1, 1)


def read(path):
    with Image.open(path) as im:
        assert im.mode == "RGB" and im.size in ((512, 512), (768, 768))
        return np.asarray(im)


def clip_head(env, queries):
    model = clip.load(os.environ[env], device=DEV, jit=False)[0].float().eval()
    tokens = clip.tokenize(
        [phrase for k in queries.values() for pair in k for phrase in pair]
    )
    txt = unit(model.encode_text(tokens.to(DEV))).view(
        len(queries), -1, 2, model.text_projection.shape[-1]
    )
    axes = txt[:, :, 0] - txt[:, :, 1]
    return model, axes


def similarity(x):
    return unit((x @ x.transpose(1, 2)).flatten(1))


class Measure:
    @torch.inference_mode()
    def __init__(self, secondary=False, queries=QUERIES, other=SECOND):
        self.keys = list(queries)
        assert not secondary or self.keys == list(other)
        assert torch.cuda.device_count() == 1
        self.dino = (
            Dinov2Model.from_pretrained(os.environ["DINO"], local_files_only=True)
            .eval()
            .to(DEV)
        )
        self.a, self.u = clip_head("CLIP", queries)
        self.b, self.v = clip_head("RN50", other) if secondary else (None, None)
        self.cm, self.cs = (
            vec([0.48145466, 0.4578275, 0.40821073]),
            vec([0.26862954, 0.26130258, 0.27577711]),
        )
        self.dm, self.ds = vec([0.485, 0.456, 0.406]), vec([0.229, 0.224, 0.225])
        self.gray = vec([0.299, 0.587, 0.114])

    @torch.inference_mode()
    def encode(self, images, task):
        assert task in self.keys
        idx = self.keys.index(task)
        x = (
            torch.as_tensor(np.stack(images), device=DEV).permute(0, 3, 1, 2).float()
            / 255
        )
        rgb = F.interpolate(
            x, size=224, mode="bicubic", align_corners=False, antialias=True
        ).clamp(0, 1)
        ds = self.dino((rgb - self.dm) / self.ds).last_hidden_state.float()
        patches = ds[:, 1:]
        cpatch = unit(patches - patches.mean(1, keepdim=True))
        z = (rgb - self.cm) / self.cs
        emb = unit(self.a.encode_image(z))
        m1 = 100 * (emb @ self.u[idx].T)
        # Coarse structure. Discard mean, contrast and chroma.
        assert x.size(2) == x.size(3) and x.size(3) in (512, 768)
        low = F.avg_pool2d((x * self.gray).sum(1, keepdim=True), x.size(3) // 32)
        low = unit((low - low.mean((2, 3), keepdim=True)).flatten(1))
        edge = unit(
            torch.cat(
                (
                    low.reshape(-1, 32, 32).diff(dim=1).flatten(1),
                    low.reshape(-1, 32, 32).diff(dim=2).flatten(1),
                ),
                1,
            )
        )
        ft = {
            "cls": unit(ds[:, 0]),
            "gram": similarity(cpatch),
            "patch": cpatch,
            "clip": emb,
            "low": low,
            "edge": edge,
            "m": m1.mean(1),
        }
        if self.b is not None:
            ft["m2"] = (100 * unit(self.b.encode_image(z)) @ self.v[idx].T).mean(1)
        return ft


def distances(off, on):
    # DINO relative patch geometry is the primary layout proxy.
    d = {
        key: 1 - (off[key] * on[key]).sum(-1)
        for key in ("gram", "cls", "clip", "low", "edge")
    }
    d["patch"] = 1 - (off["patch"] * on["patch"]).sum(-1).mean(-1)
    for key in ["m", "m2"]:
        if key in on:
            d[key] = on[key] - off[key]
    return d


def pixel_hash(img):
    return hashlib.sha256(img.tobytes()).hexdigest()


def references(inp):
    return {
        "fur": {"raw": inp / "fur1/fur256", "half": inp / "fur1/furhalf"},
        "glass": {"raw": inp / "final", "half": inp / "half"},
    }


def cases(task):
    path = Path(__file__).resolve().parents[1] / "paired" / f"{task}256.json"
    return json.loads(path.read_text())["scenes"]


def convert(d):
    return [dict(zip(d, vals)) for vals in torch.stack(list(d.values()), 1).tolist()]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    scorer = Measure(True)
    rows = []
    for task, folders in references(args.root).items():
        scenes = cases(task)
        keys = [r["key"] for r in scenes]
        ims = [read(folders["raw"] / f"{key}-off.png") for key in keys]
        assert all(pixel_hash(im) == r["hashes"]["off"] for im, r in zip(ims, scenes))
        off = scorer.encode(ims, task)
        for tag, folder in folders.items():
            for label in ("old", "new"):
                ims = [read(folder / f"{key}-{label}.png") for key in keys]
                if tag == "raw":
                    assert all(
                        pixel_hash(im) == r["hashes"][label]
                        for im, r in zip(ims, scenes)
                    )
                d = distances(off, scorer.encode(ims, task))
                print(
                    task,
                    tag,
                    label,
                    [(k, round(v.mean().item(), 4)) for k, v in d.items()],
                )
                print("m", [round(v, 2) for v in d["m"].tolist()])
                rows.extend(
                    dict(task=task, tag=tag, label=label, key=k, **r)
                    for k, r in zip(keys, convert(d))
                )
    args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
