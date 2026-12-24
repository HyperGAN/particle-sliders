"""Time Joint2's two safety checks on the tensors of an existing RAW export.

Run against the installed wheel in a CPU environment or under a GPU lease.
The checkpoint is read-only. This measures validation overhead, not model training.
"""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from safetensors import safe_open
from torch import nn

from particle_sliders.engine import ConditionalParticleGAN
from particle_sliders.joint2_game import Joint2Game


def measure(path, device, rounds):
    with safe_open(path, framework="pt", device="cpu") as archive:
        values = [archive.get_tensor(name) for name in archive.keys()]
    if not values or any(t.dtype != torch.float32 for t in values):
        raise ValueError("Expected a nonempty FP32 adapter")
    module = nn.ParameterList(nn.Parameter(x.to(device, copy=True)) for x in values)
    for p in module:
        p.grad = p.detach().clone()

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    def check(cls):
        cls._require_finite_gradients(module)
        cls._require_finite_parameters(module)

    # Compare the superclass to the live subclass in alternating order.
    methods = [("individual", ConditionalParticleGAN), ("joint2", Joint2Game)]
    for _, cls in methods:
        check(cls)
    timings = []
    for i in range(rounds):
        pair = {}
        for label, cls in (methods if i % 2 == 0 else reversed(methods)):
            start = clock()
            check(cls)
            pair[label] = clock() - start
        timings.append(pair)

    for value, p in zip(values, module, strict=True):
        if not torch.equal(p.detach().cpu(), value) or not torch.equal(p.grad.cpu(), value):
            raise RuntimeError("Safety checks altered a parameter or gradient")
    with path.open("rb") as f:
        checksum = file_digest(f, "sha256").hexdigest()
    return dict(raw_sha256=checksum, parameters=len(values), numel=sum(t.numel() for t in values),
                torch=str(torch.__version__), device=str(device), seconds=timings,
                median_seconds={name: median(row[name] for row in timings) for name, _ in methods})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    print(json.dumps(measure(args.raw, torch.device(args.device), args.rounds), indent=2))
