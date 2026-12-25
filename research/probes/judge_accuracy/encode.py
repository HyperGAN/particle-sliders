"""Optional, local-only feature extraction for paired reference/edit panels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn.functional import normalize
from transformers import AutoModel, AutoProcessor


def load_image(images, key):
    path = images / key
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("expected SHA-256 image name")
    if hashlib.sha256(path.read_bytes()).hexdigest() != key:
        raise ValueError("changed image bytes")
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def pooled(features):
    return normalize(features.pooler_output.float(), dim=-1)


@torch.inference_mode()
def encode_images(cache, corpus, name, checkpoint, batch):
    panels = json.loads((cache / (corpus + ".json")).read_text())
    keys = sorted(
        {
            key
            for p in panels.values()
            for key in [p["off"], *(e["image"] for e in p["edits"].values())]
        }
    )
    model = AutoModel.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True
    ).eval()
    if name == "dino":
        from torchvision.transforms import (
            Compose,
            InterpolationMode,
            Normalize,
            Resize,
            ToTensor,
        )

        convert = Compose(
            [
                Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
                ToTensor(),
                Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
    else:
        processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    out = []
    for i in range(0, len(keys), batch):
        pictures = [load_image(cache / "images", k) for k in keys[i : i + batch]]
        if name == "dino":
            state = model(pixel_values=torch.stack([convert(im) for im in pictures]))
            vectors = normalize(state.last_hidden_state.float(), dim=-1)
        else:
            pixels = processor(images=pictures, return_tensors="pt").pixel_values
            vectors = pooled(model.get_image_features(pixel_values=pixels))
        out.append(vectors.numpy())
        if i % (batch * 10) == 0:
            print(corpus, name, i, "/", len(keys), flush=True)
    np.savez(cache / f"{corpus}-{name}.npz", keys=keys, vectors=np.concatenate(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("corpus")
    p.add_argument("name", choices=["siglip", "clip", "dino"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    encode_images(**vars(args))
