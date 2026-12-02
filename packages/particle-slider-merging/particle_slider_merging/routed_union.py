"""Portable exact sums of rank-eight, four-dimensional routed attention deltas."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

FORMAT = "particle-slider-exact-routed-v1"
HIDDEN = ((16, 8), (16,), (16, 16), (16,), (16, 16), (16,), (4, 16), (4,),
          (48, 12), (48,), (48, 48), (48,), (48, 48), (48,), (8, 48), (8,))


@dataclass
class RoutedSource:
    """Each branch is (down, up, router weights/biases, feature weights/biases)."""
    particles: torch.Tensor
    branches: tuple


def validate(source):
    if tuple(source.particles.shape) != (128, 4) or not source.branches:
        raise ValueError("Expected a nonempty rank-eight routed source with a 128x4 bank")
    tensors = [source.particles]
    for branch in source.branches:
        if (len(branch) != 18 or branch[0].ndim != 2 or branch[1].ndim != 2
                or branch[0].shape[0] != 8 or branch[1].shape[1] != 8
                or branch[0].shape[1] == 0 or branch[1].shape[0] == 0
                or tuple(tuple(t.shape) for t in branch[2:]) != HIDDEN):
            raise ValueError("Invalid routed projection geometry")
        tensors.extend(branch)
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in tensors):
        raise ValueError("Expected finite FP32 routed weights")


def _mlp(x, parameters):
    for offset in range(0, 8, 2):
        x = F.linear(x, parameters[offset], parameters[offset + 1])
        if offset < 6:
            x = F.leaky_relu(x, .2)
    return x


def residual(x, bank, branch):
    features = F.linear(x.float(), branch[0])
    query = _mlp(features, branch[2:10])
    attended = (query @ bank.T * .5).softmax(dim=-1) @ bank
    return F.linear(_mlp(torch.cat((features, attended), dim=-1), branch[10:]), branch[1])


def read(path, model, identity, names):
    with safe_open(str(path), framework="pt") as file:
        header = file.metadata() or {}
        if header.get("format") != FORMAT:
            raise ValueError("Expected an exact routed merge")
        meta = json.loads(header["merge"])
        if (meta["model"] != model or meta["identity"] != identity or meta["targets"] != list(names)
                or not 2 <= len(meta["weights"]) <= 16 or not names or len(names) != len(set(names))):
            raise ValueError("Routed merge model, target order or source count mismatch")
    tensors = load_file(str(path))
    sources = []
    for i, weight in enumerate(meta["weights"]):
        if type(weight) not in (int, float) or not math.isfinite(weight):
            raise ValueError("Invalid routed source strength")
        bank = tensors.pop(f"{i}.particles")
        branches = tuple(tuple(tensors.pop(f"{i}.{j}.{k}") for k in range(18)) for j in range(len(names)))
        source = RoutedSource(bank, branches)
        validate(source)
        sources.append((weight, source))
    if tensors:
        raise ValueError("Unexpected routed merge tensors")
    return sources


def write(request, *, identity, targets, read_native):
    """Read verified native leaves, flatten existing unions, save, then replay each projection."""
    model, names = request["model"], tuple(targets)
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected ordered unique native target names")
    sources = []
    for spec in request["sources"]:
        path, weight = Path(spec["path"]), spec["weight"]
        if type(weight) not in (float, int) or not math.isfinite(weight):
            raise ValueError("Invalid routed source strength")
        if path.suffix == ".safetensors":
            with safe_open(str(path), framework="pt") as file:
                merged = (file.metadata() or {}).get("format") == FORMAT
            if merged:
                sources.extend((w * weight, src) for w, src in read(path, model, identity, names))
                continue
        src = read_native(path)
        validate(src)
        sources.append((weight, src))
    if not 2 <= len(sources) <= 16 or any(len(src.branches) != len(names) for _, src in sources):
        raise ValueError("Expected two to sixteen routed sources with all target projections")
    first = sources[0][1]
    packed = {}
    for i, (weight, source) in enumerate(sources):
        if not math.isfinite(weight):
            raise ValueError("Combined routed strength is nonfinite")
        packed[f"{i}.particles"] = source.particles.contiguous()
        for j, branch in enumerate(source.branches):
            if (branch[0].shape != first.branches[j][0].shape
                    or branch[1].shape != first.branches[j][1].shape):
                raise ValueError("Routed source projection sizes differ")
            for k, tensor in enumerate(branch):
                packed[f"{i}.{j}.{k}"] = tensor.contiguous()
    meta = dict(model=model, identity=identity, targets=names, weights=[w for w, _ in sources])
    save_file(packed, request["output"], metadata={"format": FORMAT, "merge": json.dumps(meta)})
    reloaded = read(request["output"], model, identity, names)
    generator = torch.Generator().manual_seed(239)
    error, energy = torch.zeros(1 + len(sources), 2, dtype=torch.float64).T
    for j, branch in enumerate(first.branches):
        x = torch.randn(4, branch[0].shape[1], generator=generator)
        expected = [residual(x, s.particles, s.branches[j]) * w for w, s in sources]
        actual = [residual(x, s.particles, s.branches[j]) * w for w, s in reloaded]
        for n, (a, b) in enumerate(zip([sum(expected), *expected], [sum(actual), *actual])):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            error[n] += (a.double() - b.double()).square().sum()
            energy[n] += a.double().square().sum()
    scores = 1. - error / energy.clamp_min(torch.finfo(torch.float64).tiny)
    return {"method": "exact_routed_union", "scores": {
        "ensemble_retention": scores[0].item(), "block_retention": scores[1:].tolist(),
        "projections": len(names), "probe_rows": 4}}


class AttachedUnion:
    def __init__(self):
        self.strength = 0.

    @contextmanager
    def scaled(self, strength):
        if type(strength) not in (float, int) or not math.isfinite(strength):
            raise ValueError("Invalid routed merge strength")
        previous, self.strength = self.strength, float(strength)
        try:
            yield self
        finally:
            self.strength = previous


@contextmanager
def attach(host, path, *, model, identity, targets):
    """Add each projection's separately routed deltas to the caller-owned base."""
    names = tuple(targets)
    sources = read(path, model, identity, names)
    modules = dict(host.named_modules())
    control = AttachedUnion()
    with ExitStack() as stack:
        banks = {}
        for j, name in enumerate(names):
            module = modules.get(name)
            if module is None or not hasattr(module, "weight"):
                raise ValueError(f"Missing native routed target {name}")
            device = module.weight.device
            parts = []
            for i, (weight, source) in enumerate(sources):
                branch = source.branches[j]
                if (module.in_features, module.out_features) != (branch[0].shape[1], branch[1].shape[0]):
                    raise ValueError(f"Routed union dimensions differ at {name}")
                if (i, device) not in banks:
                    banks[i, device] = source.particles.to(device)
                parts.append((weight, banks[i, device], tuple(t.to(device) for t in branch)))

            def apply(_module, args, output, parts=parts):
                if control.strength == 0:
                    return output
                rows = args[0].reshape(-1, args[0].shape[-1])
                out = output.reshape(-1, output.shape[-1])
                slices = []
                for offset in range(0, len(rows), 512):
                    x = rows[offset:offset + 512]
                    delta = sum(residual(x, bank, branch) * weight for weight, bank, branch in parts)
                    slices.append(out[offset:offset + len(x)] + (delta * control.strength).to(out.dtype))
                return torch.cat(slices).reshape_as(output) if slices else output

            stack.callback(module.register_forward_hook(apply).remove)
        yield control
