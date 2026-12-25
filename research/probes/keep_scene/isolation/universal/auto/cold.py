"""Calibrate a phase readout from the frozen backbone with no slider or prompts.

The native grid is used only when making synthetic calibration states.
Deployment uses the same reader for every file on this backbone. There is
no grid data, scheduler callback, history or prompt in the reader. Agreement
with an existing clock is an engineering test, not evidence for a better clock.
"""

import argparse
from pathlib import Path
from time import monotonic

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from research.probes.keep_scene.isolation.native import runtime, sha
from research.probes.keep_scene.isolation.timing_rule import SEARCH_WINNER, WAIT_THREE
from research.probes.keep_scene.isolation.universal.auto.gate import state
from research.probes.keep_scene.isolation.universal.auto.native_probe import write
from research.probes.keep_scene.isolation.universal.auto.shared import (
    fidelity,
    fit_sparse,
)

FIRST = "transformer_blocks.0.attn1.to_q"
SIZES = (8, 10, 12)


@torch.no_grad()
def grid(rt, steps):
    seq = torch.cat([rt.scheduler(n).timesteps.to(rt.device) for n in steps])
    normalized = (
        seq.to(rt.dtype) / rt.pipe.scheduler.config.num_train_timesteps
    ).float()
    values = torch.unique(normalized, sorted=True).flip(0)
    assert 1 <= len(values) <= 32 and (values > 0).all() and (values <= 1).all()
    return values


@torch.no_grad()
def samples(rt, b, n, seed):
    """White, correlated, and shifted synthetic inputs, all sampled on CUDA."""
    g = torch.Generator(device=rt.device).manual_seed(seed)

    def rand(k):
        return torch.randn(b, rt.channels, 1, k, k, device=rt.device, generator=g)

    clean = (
        rand(n) * 0.7
        + rand(n // 4).repeat_interleave(4, -1).repeat_interleave(4, -2) * 0.7
        + rand(1) * 0.32
    )
    return rand(n), clean


@torch.no_grad()
def collect(rt, levels, b, n, seed):
    # Interrupt the forward on entry to the first eligible projection.
    # Includes the real input projection, positional code and conditioning.
    class First(Exception):
        pass

    assert not rt.mixer.adapters and not rt.mixer.handles
    result = []

    def capture(module, args):
        h = state(args[0], tokenwise=False)
        if len(h) != b:
            raise ValueError("Expected one hidden vector per synthetic image")
        result.append(h.clone())
        raise First

    layer = rt.transformer.get_submodule(FIRST)
    pre = layer.register_forward_pre_hook(capture)
    noise, signal = samples(rt, b, n, seed)
    device = rt.device
    prompt = torch.zeros(b, 8, 1024, device=device, dtype=rt.dtype)
    mask = torch.zeros(1, 1, n * rt.scale, n * rt.scale, device=device, dtype=rt.dtype)
    try:
        for t in levels:
            x = noise * t + signal * (1 - t)
            try:
                rt.transformer(
                    hidden_states=x.to(rt.dtype),
                    timestep=t.to(rt.dtype).expand(b),
                    encoder_hidden_states=prompt,
                    padding_mask=mask,
                    return_dict=False,
                )
            except First:
                continue
            raise AssertionError("Missing first projection")
    finally:
        pre.remove()
    assert len(result) == len(levels)
    return torch.stack(result, 1)


def freeze(out, head, meta):
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "shared.safetensors"
    tensors = {
        "indices": head.channels,
        "weight": head.gate.weight.contiguous(),
        "bias": head.gate.bias,
        "gain": head.gate.gain,
    }
    if not dst.exists():
        save_file(tensors, dst, metadata=meta)
    with safe_open(dst, framework="pt") as f:
        assert f.metadata() == meta
    check = load_file(dst, device="cuda:0")
    assert set(check) == set(tensors)
    assert all(torch.equal(check[k], v) for k, v in tensors.items())
    return {"sha": sha(dst), "bytes": dst.stat().st_size, "provenance": meta}


@torch.no_grad()
def fit(rt, a):
    torch.cuda.synchronize()
    start = monotonic()
    levels = grid(rt, a.steps)
    data = collect(rt, levels, a.samples, 64, 78653)
    torch.cuda.synchronize()
    collect_seconds = monotonic() - start
    print("Backbone prefixes", len(levels), a.samples, collect_seconds)
    plans = {}
    for name, teacher in (("h1", SEARCH_WINNER), ("delay3", WAIT_THREE)):
        start = monotonic()
        labels = tuple(teacher.apply(s) for s in levels.tolist())
        metadata = {
            "backbone": rt.identity["sha256"],
            "target": name,
            "format": "sparse-activation-research-v1",
            "training_source": "synthetic-backbone-prefix",
            "training_projection": FIRST,
            "training_grids": ",".join(map(str, a.steps)),
        }
        gate = fit_sparse(data, labels, a.channels)
        proof = freeze(a.out / name, gate, metadata)
        torch.cuda.synchronize()
        proof.update(
            {
                "fitting_seconds": monotonic() - start,
                "prefix_seconds": collect_seconds,
                "samples": a.samples,
                "phase_count": len(levels),
                "levels": levels.tolist(),
                "labels": labels,
                "channels": gate.channels.tolist(),
                "train": fidelity(gate, data, labels),
            }
        )
        plans[name] = (gate, proof, teacher)
    # Verification consumes no training prompts, generated images, or scores.
    full = grid(rt, SIZES)
    other = collect(rt, full, a.samples, 96, 171754)
    records = {}
    if a.reference:
        for key in ("fur", "glass"):
            path = a.reference / key / "calibration.safetensors"
            x = load_file(path, device="cuda:0")["x"].reshape(8, 10, -1)
            records[key] = x
    for name, (head, proof, teacher) in plans.items():
        expanded = tuple(teacher.apply(s) for s in full.tolist())
        proof["verification"] = {"synthetic768": fidelity(head, other, expanded)}
        for key, x in records.items():
            proof["verification"][key] = fidelity(head, x, teacher.weights())
        write(a.out / name / "fit.json", proof)
        print(name, proof["bytes"], proof["verification"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--channels", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=16)
    p.add_argument("--steps", type=int, nargs="+", choices=SIZES, default=list(SIZES))
    p.add_argument("--samples", type=int, choices=(2, 4, 8, 12, 16), default=8)
    a = p.parse_args()
    with runtime(a.model) as rt:
        fit(rt, a)


if __name__ == "__main__":
    main()
