"""CUDA-only synthetic residual chains. No generated-image evaluation data."""

import argparse
import json
import time
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path

import torch
from torch import nn

from research.probes.keep_scene.isolation.universal.carrier import switch, transport


def world(seed, variation, noise, bias):
    """One shared transformer, with disjoint artificial prompts for tuning and checks."""
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    p, t, l, c, k = 24, 10, 7, 16, 6
    # Time never enters the key or value. Only queries / residual multipliers
    # observe the denoising state.
    tau = torch.linspace(0, 1, t, device="cuda")
    gains = (
        0.48 * r(1, l, 2, c)
        + 0.25 * r(t, l, 2, c)
        + 0.6 * tau[:, None, None, None] * r(1, l, 2, c)
    )
    keys = r(p, 1, l, k, c)
    vals = variation * r(p, 1, l, k, c) + bias * r(1, 1, l, 1, c)
    qs = r(p, t, l, 1, c)
    context = (((qs @ keys.mT) / c**0.5).softmax(-1) @ vals).squeeze(-2)
    early = (tau < 0.3).float()
    target = 1.7 * (1 - early)
    scores = early[None, :, None, None] + noise * r(p, t, l, 2) * torch.tensor(
        [0.75, 1.30], device="cuda"
    )
    closed = switch.pulse(scores, 128.0)
    act = torch.stack((1 - closed, closed), -1)
    dynamic = 1.7 * (1 - closed) - target[None, :, None, None]
    local = dynamic[..., None] * (0.40 * r(1, 1, l, 2, c) + 0.24 * r(p, t, l, 2, c))
    local[:, :, :, 1] += context * (1 - target)[None, :, None, None]
    local = (gains[None] * local).sum(-2).flatten(0, 1)
    act = act.flatten(0, 1)
    gates = gains.repeat(p, 1, 1, 1)
    mix = (0.16 / c**0.5) * r(l, c, c)

    def propagate(x):
        y = torch.zeros_like(x[:, 0])
        out = []
        for j in range(l):
            y = 0.94 * y + y.tanh() @ mix[j] + x[:, j]
            out.append(y)
        return torch.stack(out, 1)

    measured = propagate(local)
    flat = torch.ones_like(act[..., :1])

    def eval_fit(fit, split, *, constant=False):
        m = split * t * 8
        region = slice(m, m + 8 * t)
        a = flat if constant else act
        adjust = 0.0
        if fit is not None:
            delta = transport.solve(-measured[: t * 8], gates[: t * 8], a[: t * 8], fit)
            adjust = transport.response(gates[region], a[region], delta)
        e = propagate(local[region] + adjust).reshape(8, t, l, c).square().mean((0, 3))
        return torch.stack(
            [e[:3].mean(), e[3:].mean(), e[:3, -1].mean(), e[3:, -1].mean()]
        ).sqrt()

    return eval_fit


def neighbors(fit):
    for key, val in asdict(fit).items():
        for d in (-1, 1):
            if key == "ridge":
                alt = max(0.001, min(4.0, val * 3**d))
            elif key == "clip":
                alt = max(0.25, min(8.0, val * 1.6**d))
            elif key == "carry":
                alt = max(0.0, min(1.0, val + 0.175 * d))
            elif key == "gain":
                alt = max(0.2, min(1.25, val + 0.15 * d))
            if alt != val:
                yield replace(fit, **{key: alt})


def roundtrip():
    gen = torch.Generator(device="cuda").manual_seed(1521)
    n, l, a, c = 48, 5, 2, 9
    gates = torch.randn(n, l, a, c, device="cuda", generator=gen)
    p = (torch.rand(n, l, a, device="cuda", generator=gen) > 0.5).float()
    activity = torch.stack([1.0 - p, p], dim=-1)
    known = torch.randn(l, a, 2, c, device="cuda", generator=gen)
    # Construct the direct recurrence independently of the regression helper.
    local = gates * (
        (1.0 - p[..., None]) * known[:, :, 0] + p[..., None] * known[:, :, 1]
    )
    target = torch.stack(
        [local[:, : j + 1].double().sum((1, 2)) for j in range(l)], dim=1
    ).float()
    fit = transport.Fit(carry=0.65, ridge=1.0e-7, clip=100.0)
    actual = transport.solve(target, gates, activity, fit, chunk=4)
    relative = (actual - known).norm() / known.norm()
    assert relative < 1.0e-5, relative
    return float(relative)


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("One visible CUDA GPU is required")
    start = time.perf_counter()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    spec = [20, 384, 384, 384, 16]
    modules = []
    for i, (a, b) in enumerate(pairwise(spec)):
        if i:
            modules.append(nn.LeakyReLU(0.2))
        modules.append(nn.Linear(a, b, device="cuda"))
    consistency = switch.validate(nn.Sequential(*modules))
    cases = {
        "shared": world(888, 0.15, 0.12, 1.0),
        "mixed": world(971, 0.75, 0.23, 0.80),
        "ambiguous": world(234, 0.5, 0.48, 0.7),
        "no_shared_direction": world(899, 1.0, 0.13, 0.0),
    }
    # Score changes over prompts that were not used to estimate corrections.
    # The last synthetic world is a stress test and excluded from the search.
    search = list(cases.values())[:3]
    weights = torch.tensor([0.25, 0.25, 0.25, 0.25], device="cuda")
    base = torch.stack([f(None, 1) for f in search]).clamp_min(1.0e-6)
    trace = {}

    def loss(h):
        if h not in trace:
            value = torch.stack([f(h, 1) for f in search]) / base
            trace[h] = float((value @ weights).mean())
        return trace[h]

    h = transport.Fit()
    for _ in range(4):
        nxt = min([h, *neighbors(h)], key=loss)
        if nxt == h:
            break
        h = nxt
    check = {}
    for name, f in cases.items():
        check[name] = {
            "uncorrected": f(None, 2).tolist(),
            "constant": f(h, 2, constant=True).tolist(),
            "local": f(replace(h, carry=0.0), 2).tolist(),
            "joint": f(h, 2).tolist(),
        }
    report = {
        "winner": asdict(h),
        "switch": consistency,
        "known_coefficient_relative_error": roundtrip(),
        "synthetic": check,
        "columns": [
            "early_chain_RMS",
            "late_chain_RMS",
            "early_final_RMS",
            "late_final_RMS",
        ],
        "search": [{"fit": asdict(k), "validation_ratio": v} for k, v in trace.items()],
        "cuda": torch.cuda.get_device_name(),
        "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "seconds": time.perf_counter() - start,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "toy.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps({k: v for k, v in report.items() if k != "search"}, allow_nan=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
