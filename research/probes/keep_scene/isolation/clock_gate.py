"""Post-training inference of early noise from the existing projection input.

One of the sixteen bottleneck coordinates predicts early noise. The shared leaky
MLP gates fifteen affine coordinates plus a constant. All weights stay in the
original tensor shapes. The fit uses real cached training activations only.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from time import monotonic

import torch
from lumen_studio.study.training import check_native_cache
from safetensors.torch import save_file
from torch import nn

from research.probes.keep_scene.isolation.edit import verify_names
from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.train import save

DEV = "cuda:0"


@torch.no_grad()
def compile_gate(mixer, threshold=0.5, slope=28.0):
    """Exact ReLU differences using the existing fixed LeakyReLU(.2) MLP."""
    seq = mixer.net
    assert len(seq) == 7 and seq[0].in_features == 20 and seq[6].out_features == 16
    assert all(
        isinstance(seq[i], nn.LeakyReLU) and seq[i].negative_slope == 0.2
        for i in (1, 3, 5)
    )
    assert all(p.is_cuda for p in mixer.parameters())
    for p in mixer.parameters():
        p.zero_()
    a = 0.2
    # First hidden layer contains L(x+s), L(-x+s), L(x), L(-x) with
    # s = slope * (threshold - noise_score). The last x is always one.
    for k in range(16):
        for axis, sign in enumerate((1.0, -1.0, 1.0, -1.0)):
            j = k + 16 * axis
            if k < 15:
                seq[0].weight[j, k] = sign
            else:
                seq[0].bias[j] = sign
            if axis < 2:
                seq[0].weight[j, 15] = -slope
                seq[0].bias[j] += slope * threshold
            # Remove the linear leak, then recover half of the ordinary ReLU difference.
            coeff = sign * (1.0 if axis < 2 else -2 * a / (1 + a)) / (2 * (1 - a))
            seq[2].weight[k, j] = coeff
            seq[2].weight[k + 16, j] = -coeff
        for idx in (4, 6):
            seq[idx].weight[k, k] = 1 / (1 + a)
            seq[idx].weight[k, k + 16] = -1 / (1 + a)
        seq[4].weight[k + 16, k] = -1 / (1 + a)
        seq[4].weight[k + 16, k + 16] = 1 / (1 + a)


def gate(x, score, threshold, slope):
    s = (threshold - score) * slope
    u = torch.cat((x, torch.ones_like(score)), -1)
    return ((u + s).relu() - (s - u).relu()) * 0.5


@torch.no_grad()
def check_gate(mixer, threshold, slope):
    generator = torch.Generator(device=DEV).manual_seed(123)
    h = torch.randn(1000, 16, generator=generator, device=DEV)
    z = torch.randn(1000, 4, generator=generator, device=DEV)
    calc = mixer(h, z)
    expected = gate(h[:, :15], h[:, 15:], threshold, slope)
    err = (calc - expected).abs().max()
    assert err < 2.0e-5, err
    return float(err)


def capture_hook(buffer, step, indices, position, counts):
    def hook(_, inputs):
        x = inputs[0].reshape(-1, inputs[0].shape[-1])
        n = len(x)
        j = position[0]
        if (n, j) not in indices:
            # Systematic sample with a shifting phase to avoid fixed spatial patches.
            q = torch.arange(buffer.size(-2), device=DEV, dtype=torch.long)
            indices[n, j] = (((q * n) // len(q)) + (j * 53) % n) % n
        buffer[j].copy_(x.index_select(0, indices[n, j]))
        counts[step] += 1

    return hook


@torch.no_grad()
def capture(rt, net, network, cache, folder, samples, *, timed=False):
    verify_names(net.names)
    count = len(cache) // 2
    assert count == 80
    shapes = defaultdict(list)
    for k, b in enumerate(net.branches):
        shapes[b.down.in_features].append(k)
    data = {}
    handles = []
    calls = defaultdict(int)
    pos = [0]
    indices = {}
    # Test a necessary assumption of any branch-local clock. Use complete text
    # tokens here, because the systematic sampling phase changes across calls.
    text = [j for j in range(len(net.branches)) if j % 8 in (5, 6)]
    first = {}
    witness = torch.full((count, len(text), 3), float("nan"), device=DEV)

    def invariance(j):
        def observe(_, args, out):
            x = args[0]
            if pos[0] % 10 == 0:
                first[j] = (x.clone(), out.clone())
            base, contribution = first[j]
            witness[pos[0], j] = torch.stack(
                (
                    (x - base).abs().max(),
                    (out - contribution).abs().max(),
                    out.float().square().mean(),
                )
            )

        return observe

    for j, index in enumerate(text):
        handles.append(net.branches[index].register_forward_hook(invariance(j)))
    for width, branches in shapes.items():
        x = torch.empty(
            len(branches), count, samples, width, dtype=torch.bfloat16, device=DEV
        )
        y = torch.empty(
            len(branches), count, samples, 16, dtype=torch.float32, device=DEV
        )
        data[width] = {"x": x, "y": y, "ids": branches}
        for j, i in enumerate(branches):
            b = net.branches[i]
            for layer, buffer in ((b.down, x[j]), (b.up, y[j])):
                handles.append(
                    layer.register_forward_pre_hook(
                        capture_hook(buffer, i, indices, pos, calls)
                    )
                )
    if timed:

        def mute(_, inputs, output):
            # Keep collecting the unmixed branch features even when this edit
            # is disabled. The backbone must exactly follow the neutral path.
            if pos[0] % 10 < 3:
                return torch.zeros_like(output)

        handles.extend(b.register_forward_hook(mute) for b in net.branches)
    start = monotonic()
    try:
        with network.scaled(1.7 if timed else 1.0):
            for index in range(count):
                pos[0] = index
                r = cache[(index // 10) * 20 + index % 10]
                assert r["trajectory"] == "neutral" and r["position"] == index % 10
                if timed and index % 10 == 0:
                    latent = r["latent"].to(rt.device)
                    schedule = rt.scheduler(10)
                pred = rt.predict(
                    latent if timed else r["latent"].to(rt.device),
                    r["timestep"],
                    r["embedding"].to(rt.device),
                )
                if timed:
                    if index % 10 < 3:
                        assert torch.equal(pred, r["neutral"].to(rt.device))
                    latent = rt.step(
                        schedule, pred, schedule.timesteps[index % 10], latent
                    )
    finally:
        for h in handles:
            h.remove()
    assert all(calls[j] == count * 2 for j in range(len(net.names)))
    torch.cuda.synchronize()
    print("capture", round(monotonic() - start, 2))
    if folder is not None:
        folder.mkdir(exist_ok=True, parents=True)
        for w, rec in data.items():
            save_file(
                {"x": rec["x"], "y": rec["y"]},
                folder / f"tokens{w}.safetensors",
                metadata={
                    "source": cache.index["fingerprint"],
                    "ids": json.dumps(rec["ids"]),
                },
            )
    assert torch.isfinite(witness).all()
    diff = witness.reshape(8, 10, len(text), 3)[:, :, :, :2].amax(1)
    active = witness[:, :, 2].view(8, 10, len(text)).amax(1) > 0
    stable = (diff == 0).all(-1) & active
    record = {
        "branches": len(text),
        "prompts": 8,
        "positions": 10,
        "active": int(active.sum()),
        "max_input_difference": float(diff[:, :, 0].max()),
        "max_output_difference": float(diff[:, :, 1].max()),
        "stable_active": int(stable.sum()),
    }
    return data, record


@dataclass(frozen=True)
class Variant:
    name: str
    ridge: float = 0.04
    timing: bool = True
    split: int = 3
    threshold: float = 0.5
    slope: float = 28.0
    gain: float = 1.35
    text_gain: float = 1.0
    fit_late: bool = False
    mask_roles: tuple = ()


def all_variants():
    yield Variant("affine", timing=False, gain=1.0)
    yield Variant("learn", gain=1.0)
    yield Variant("learn-mid", gain=1.35)
    yield Variant("learn-high", gain=1.70)
    yield Variant("learn-soft", slope=8.0, gain=1.5)
    yield Variant("learn-text", gain=1.5, text_gain=0.65)
    yield Variant("learn-both", gain=1.45, text_gain=1.35)
    yield Variant("learn-late", gain=1.5, fit_late=True)
    yield Variant("learn-light", gain=1.5, ridge=0.3)
    yield Variant("learn-tight", gain=1.5, ridge=0.003)
    yield Variant("learn-wait2", gain=1.35, split=2)


def time_input(x):
    batch, calls, tokens, _width = x.shape
    assert calls % 10 == 0
    return (
        torch.arange(calls, device=x.device)
        .repeat_interleave(tokens)
        .remainder(10)
        .view(1, calls * tokens, 1)
        .expand(batch, -1, -1)
    )


def ridge_solve(mat, cross, lam, design=None):
    # Nearly collinear token features can lose positive definiteness in
    # single precision. Recompute those systems in double at the SAME ridge.
    diag = mat.diagonal(dim1=-2, dim2=-1)
    scale = diag.mean(-1, keepdim=True).clamp_min(1.0e-9)
    diag.add_(scale * lam)
    factor, bad = torch.linalg.cholesky_ex(mat)
    if not bad.any():
        return torch.cholesky_solve(cross, factor)
    assert design is not None and design.is_cuda
    out = torch.empty_like(cross)
    ok = bad == 0
    if ok.any():
        out[ok] = torch.cholesky_solve(cross[ok], factor[ok])
    x = design[~ok].double()
    gram = x.mT @ x
    d = gram.diagonal(dim1=-2, dim2=-1)
    d.add_(d.mean(-1, keepdim=True).clamp_min(1e-9) * lam)
    solution = torch.cholesky_solve(cross[~ok].double(), torch.linalg.cholesky(gram))
    out[~ok] = solution.to(cross.dtype)
    assert torch.isfinite(out).all()
    return out


def system(x, y, u, *, ridge, split, fit_late=False):
    """Solve affine response and uncentered noise-readout regression jointly."""
    b = x.shape[0]
    early = (time_input(x) < split).float()
    x = x.flatten(1, 2).float()
    y = y.flatten(1, 2).float()
    xt = x.mT
    cov = xt @ x
    # A constant input produces equal signal at every time, so keep that branch open.
    # Score regression uses zero/one labels. The threshold is a shared MLP bias.
    time = ridge_solve(cov, xt @ early, ridge, x)
    if fit_late:
        assert b == early.size(0)
        w = 1.0 - early
        xm = (x * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)
        ym = (y * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)
        xc, yc = (x - xm) * w, (y - ym) * w
    else:
        xm, ym = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
        xc, yc = x - xm, y - ym
    # Explicit centering avoids cancellation when many text tokens repeat.
    cov = xc.mT @ xc
    cross = xc.mT @ yc
    # Use output-space PCA so that the omitted direction matters least after up.
    gram = u.double().mT @ u.double()
    gram = gram + torch.eye(16, device=x.device, dtype=gram.dtype) * 1e-10
    root = torch.linalg.cholesky(gram.double())
    pcs = yc.double() @ root
    _, v = torch.linalg.eigh(pcs.mT @ pcs)
    keep = v[:, :, 1:]
    enc = (root @ keep).float()
    dec = torch.linalg.solve(root.mT, keep).float().mT
    reg = ridge_solve(cov, cross @ enc, ridge, xc)
    center = ym - xm @ reg @ dec
    rms = (x @ reg).square().mean(1, keepdim=True).sqrt().clamp_min(1e-6)
    down = torch.cat((reg / rms, time), 2)
    lift = torch.cat((dec * rms.mT, center), 1)
    return down, lift


def measure(x, y, u, mat, step, variant):
    early = time_input(x) < variant.split
    h = x.flatten(1, 2).float() @ mat
    g = gate(h[:, :, :15], h[:, :, 15:], variant.threshold, variant.slope)
    z = g @ step
    y = y.flatten(1, 2)
    # Equivalent to norms in output space, avoiding expansion to 2048.
    gram = u.mT @ u

    def sq(r):
        return ((r @ gram) * r).sum(-1, keepdim=True)

    target = sq(y)
    e = torch.cat(
        (
            target,
            sq(z),
            sq(z - y),
            ((z @ gram) * y).sum(-1, keepdim=True),
            h[:, :, 15:],
            ((h[:, :, 15:] > variant.threshold) == early).float(),
        ),
        2,
    )
    return torch.stack(((e * early).sum(1), (e * ~early).sum(1)), 1)


def summary(values):
    def numbers(q):
        t, z, res, inner, _score, _ok = q.sum(0).unbind(-1)
        t = t.clamp_min(1.0e-10)
        return torch.stack(
            ((z / t).clamp_min(0.0).sqrt(), (res / t).clamp_min(0.0).sqrt(), inner / t),
            -1,
        )

    return {
        "total": numbers(values).tolist(),
        "roles": [numbers(values[i::8]).tolist() for i in range(8)],
    }


@torch.no_grad()
def estimate(net, data, variants, train_n, original):
    count = len(net.names)
    backup = {v.name: torch.zeros(count, 2, 6, device=DEV) for v in variants}
    assembled = {v.name: {} for v in variants}
    for w, rec in data.items():
        for base in range(0, len(rec["ids"]), 8):
            ids = rec["ids"][base : base + 8]
            x = rec["x"][base : base + 8]
            y = rec["y"][base : base + 8]
            u = torch.stack([original[i] for i in ids])
            memo = {}
            for v in variants:
                key = (v.ridge, v.split, v.fit_late)
                if key not in memo:
                    memo[key] = system(
                        x[:, :train_n],
                        y[:, :train_n],
                        u,
                        ridge=v.ridge,
                        split=v.split,
                        fit_late=v.fit_late,
                    )
                mat, step = memo[key]
                mat = mat.clone()
                # The text-only K/V inputs are invariant across noise levels.
                if w == 1024 or not v.timing:
                    mat[:, :, -1].zero_()
                if v.mask_roles:
                    for j, i in enumerate(ids):
                        if i % 8 in v.mask_roles:
                            mat[j, :, -1].zero_()
                if train_n < 80:
                    backup[v.name][ids] = measure(
                        x[:, train_n:], y[:, train_n:], u, mat, step, v
                    )
                else:
                    up = (u @ step.mT) * (v.text_gain if w == 1024 else v.gain)
                    for j, i in enumerate(ids):
                        assembled[v.name][i] = (mat[j].mT, up[j])
        print("fit", w, train_n)
    return (
        assembled
        if train_n == 80
        else {k: summary(value) for k, value in backup.items()}
    )


@torch.no_grad()
def run(a, rt, task):
    raw, meta, path = assets(a, task)
    cache = TargetCache(path, verify=True)
    assert check_native_cache(
        rt,
        cache,
        {
            "model_identity": rt.identity,
            "cache_fingerprint": meta["cache"],
            "response_shape": list(cache[0]["positive"].shape),
        },
    )
    dest = a.out / task
    dest.mkdir(exist_ok=True, parents=True)
    variants = list(all_variants())
    if a.only:
        variants = [v for v in variants if v.name in a.only]
    start = monotonic()
    with attach(rt, raw, meta) as (net, network):
        orig = [b.up.weight.clone() for b in net.branches]
        data, witness = capture(
            rt, net, network, cache, dest / "calibration" if a.keep else None, a.samples
        )
        print(task, "text evidence", witness)
        (dest / "evidence.json").write_text(json.dumps(witness, indent=1))
        stats = estimate(net, data, variants, 60, orig)
        for name, values in stats.items():
            print(task, name, "diagnostic", values["total"])
        (dest / "diagnostic.json").write_text(json.dumps(stats, indent=1))
        fitted = estimate(net, data, variants, 80, orig)
        fit_seconds = monotonic() - start
        for v in variants:
            compile_gate(net.net, v.threshold, v.slope)
            check = check_gate(net.net, v.threshold, v.slope)
            for i, b in enumerate(net.branches):
                down, up = fitted[v.name][i]
                b.down.weight.copy_(down)
                b.up.weight.copy_(up)
            folder = dest / v.name
            folder.mkdir(exist_ok=True)
            report = save(
                net,
                folder,
                {
                    "source": sha(raw),
                    "task": task,
                    "cache": meta["cache"],
                    "method": "gate",
                    "variant": asdict(v),
                    "samples": a.samples,
                    "step": 256,
                    "gate_error": check,
                    "seconds": fit_seconds,
                },
            )
            (folder / "result.json").write_text(json.dumps(report, indent=1))
        print(
            task,
            "done",
            len(variants),
            round(fit_seconds, 2),
            round(monotonic() - start, 1),
        )


def main():
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("--keep", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--samples", type=int, default=96)
    a = p.parse_args()
    with runtime(a.model) as rt:
        for task in a.tasks:
            run(a, rt, task)


if __name__ == "__main__":
    main()
