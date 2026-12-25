"""Evaluate literal and request-specific phrases with the same frozen encoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from .encode import pooled
from .rubrics import QUALITY, rubric


def phrases(panels):
    words = set(QUALITY)
    for case in panels.values():
        card = rubric(case["request"])
        words.update(card[k] for k in ("request", "target", "foil"))
    return sorted(words)


@torch.inference_mode()
def encode_text(cache, corpus, name, checkpoint, batch=32):
    casebook = json.loads((cache / (corpus + ".json")).read_text())
    words = phrases(casebook)
    model = AutoModel.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True
    ).eval()
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    embedded = []
    for start in range(0, len(words), batch):
        tokens = processor(
            text=words[start : start + batch],
            padding="max_length",
            truncation=True,
            max_length=64 if name == "siglip" else 77,
            return_tensors="pt",
        )
        outputs = model.get_text_features(
            input_ids=tokens.input_ids, attention_mask=tokens.get("attention_mask")
        )
        embedded.append(pooled(outputs).numpy())
    print(corpus, name, "texts", len(words), flush=True)
    np.savez(cache / f"{corpus}-{name}-text.npz", keys=words, vectors=np.concatenate(embedded))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("corpus")
    p.add_argument("name", choices=["siglip", "clip"])
    p.add_argument("checkpoint", type=Path)
    encode_text(**vars(p.parse_args()))
