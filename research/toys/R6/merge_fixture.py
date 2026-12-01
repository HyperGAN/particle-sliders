"""Small additive adapters on a fixed tanh receiver, with disjoint input domains."""
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SEEDS = (0, 1, 2, 3, 4)
DOWN = "transformer.readout.lora_A.weight"
UP = "transformer.readout.lora_B.weight"


def record(ledger_id, rows):
    if directory := os.getenv("RESEARCH_METRICS_DIR"):
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / f"{ledger_id}.json").write_text(json.dumps(rows, indent=2) + "\n")


def merge_factors(merge, root, factors, gamma):
    root.mkdir(parents=True, exist_ok=True)
    sources = []
    for index, (up, down) in enumerate(factors):
        path = root / f"source-{index}.safetensors"
        save_file({UP: up.contiguous(), DOWN: down.contiguous()}, str(path))
        sources.append({"path": path, "weight": gamma / len(factors)})
    output = root / "merged.safetensors"
    merge({"model": "krea-2", "sources": sources, "output": output})
    state = load_file(str(output))
    return state[UP], state[DOWN]


class Receiver:
    def __init__(self, seed):
        generator = torch.Generator().manual_seed(6200 + seed)
        width, outputs, count = 24, 48, 3
        self.base = torch.randn(outputs, width, generator=generator) * 0.4
        # A rank-one signal per input domain. Specialists are calibrated only
        # on their own domains and over-respond elsewhere.
        signs = torch.randint(2, (outputs, count), generator=generator) * 2 - 1
        self.up = signs.float() * (0.75 + 0.5 * torch.rand(outputs, count, generator=generator))
        self.down = torch.zeros(count, width)
        for i, block in enumerate(self.down.chunk(count, dim=1)):
            block[i] = torch.randn(width // count, generator=generator)
            block[i] /= block[i].norm()
        self.factors = []
        spill = (1.45, 1.8, 2.0, 1.55, 1.9)[seed]
        for i in range(count):
            gain = torch.full((count,), spill)
            gain[i] = 1 + 0.06 * (torch.rand((), generator=generator) - 0.5)
            self.factors.append((self.up * gain, self.down))
        self.truth = self.up @ self.down
        self.calibration = self.inputs(generator)
        self.held = self.inputs(generator)

    def inputs(self, generator):
        result = []
        for i in range(len(self.factors)):
            x = 0.01 * torch.randn(128, self.base.shape[1], generator=generator)
            x.chunk(len(self.factors), dim=1)[i].copy_(torch.randn(128, 8, generator=generator))
            result.append(x)
        return result

    def predict(self, x, delta):
        return x.tanh() @ (self.base + delta).T

    def retention(self, delta):
        scores = []
        for x, (up, down) in zip(self.held, self.factors, strict=True):
            target = self.predict(x, self.truth)
            def loss(d):
                return (self.predict(x, d) - target).square().mean().item()
            off = loss(torch.zeros_like(delta))
            scores.append((off - loss(delta)) / (off - loss(up @ down)))
        return scores


def dense_factors(deltas):
    return [(delta, torch.eye(delta.shape[1], dtype=delta.dtype)) for delta in deltas]

