"""Fold each full attention edit into one fixed output branch, using actual activations.

Text keys and values cannot individually tell how noisy the image is. After attention,
the token features depend on the image as well as the text. Regress the difference of
the entire edited attention and its unedited counterpart, at the SAME block input.
Use either ordinary reduced-rank regression or an additional learnt early-noise gate.
No target prompt or teacher velocity is needed beyond the archived start and embedding.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from time import monotonic

import torch
from lumen_studio.study.training import check_native_cache

from research.probes.keep_scene.isolation.clock_gate import (
    check_gate,
    compile_gate,
    gate,
    ridge_solve,
    time_input,
)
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


@dataclass(frozen=True)
class Setting:
    name: str
    method: str = "gate"
    ridge: float = 0.12
    threshold: float = 0.5
    slope: float = 22.0
    self_gain: float = 1.0
    cross_gain: float = 1.0


def settings():
    yield Setting("joined-base", "plain", self_gain=1 / 1.7, cross_gain=1 / 1.7)
    yield Setting("joined-regress", "regress")
    yield Setting("joined", "gate")
    yield Setting("joined-late", "late")
    yield Setting("joined-high", "gate", self_gain=1.3, cross_gain=1.3)
    yield Setting("joined-low", "gate", self_gain=0.8, cross_gain=0.8)
    yield Setting("joined-cross", "gate", self_gain=0.7, cross_gain=1.25)
    yield Setting("joined-soft", "gate", slope=6.0)
    yield Setting("joined-tight", "gate", ridge=0.01)
    yield Setting("joined-light", "gate", ridge=0.8)


@torch.no_grad()
def capture(rt, net, network, cache, samples, images=8):
    """Capture [attn, time, sampled token, feature] on the timed model's own path."""
    verify_names(net.names)
    inputs = (key for key, v in rt.mixer.adapters.items() if v is net)
    (key,) = inputs
    blocks = [
        m
        for block in rt.transformer.transformer_blocks
        for m in (block.attn1, block.attn2)
    ]
    assert len(blocks) == len(net.names) // 4 == 56
    cols = {m.to_out[0].in_features for m in blocks}
    assert len(cols) == 1 and all(m.to_out[0].out_features in cols for m in blocks)
    data = torch.empty(
        2, len(blocks), images * 10, samples, cols.pop(), device=DEV, dtype=rt.dtype
    )
    handles = []
    pos = None
    count = [0] * len(blocks)
    mode = False
    positions = {}
    full = 1.7

    def take(x):
        y = x.flatten(0, -2)
        n = len(y)
        if n not in positions:
            assert samples <= n
            grid = torch.arange(samples, device=DEV)
            phase = torch.arange(images * 10, device=DEV) * 53
            positions[n] = ((grid * n) // samples + phase[:, None]) % n
        return y.index_select(0, positions[n][pos])

    def head(j):
        def read_heads(module, args):
            if not mode:
                data[0, j, pos].copy_(take(args[0]))

        return read_heads

    def delta(j):
        def compare(module, args, kwargs, y):
            nonlocal mode
            active = mode
            mode = not active
            try:
                with rt.mixer.scales({key: full if mode else 0.0}):
                    # Bypass THIS outer module's hooks. Internal projection hooks still run.
                    other = module.forward(*args, **kwargs)
            finally:
                mode = active
            a, b = (y, other) if active else (other, y)
            data[1, j, pos].copy_(take(a).float() - take(b).float())
            count[j] += 1

        return compare

    for j, m in enumerate(blocks):
        handles += [
            m.to_out[0].register_forward_pre_hook(head(j)),
            m.register_forward_hook(delta(j), with_kwargs=True),
        ]
    start = monotonic()
    try:
        for i in range(images):
            first = cache[20 * i]
            x = first["latent"].to(DEV)
            embed = first["embedding"].to(DEV)
            sched = rt.scheduler(10)
            for t, time in enumerate(sched.timesteps):
                pos = 10 * i + t
                mode = t >= 3
                with network.scaled(full if mode else 0.0):
                    pred = rt.predict(x, time, embed)
                if not mode:
                    # Calibration must not disturb the neutral trajectory.
                    assert torch.equal(pred, cache[20 * i + t]["neutral"].to(DEV))
                x = rt.step(sched, pred, time, x)
            print("attention capture", i + 1, round(monotonic() - start, 2))
    finally:
        for handle in handles:
            handle.remove()
    assert all(n == images * 10 for n in count)
    for x in data:
        for chunk in x.split(4):
            assert torch.isfinite(chunk).all()
    return data


def principal(mat, k, generator):
    """Randomized top-k subspace of a PSD matrix, with a symmetric reduced solve."""
    assert mat.is_cuda and mat.shape[1] == mat.shape[2]
    p = min(k + 25, mat.shape[1])
    u = torch.randn(
        *mat.shape[:2], p, dtype=mat.dtype, device=mat.device, generator=generator
    )
    mat = (mat + mat.mT) * 0.5
    for _ in range(5):
        u = torch.linalg.qr(mat @ u).Q
    center = u.mT @ mat @ u
    _, q = torch.linalg.eigh((center + center.mT) * 0.5)
    return u @ q[:, :, -k:]


def system(x, y, method, ridge, gen):
    """Solve reduced-rank ridge with offset plus one optional gating coordinate."""
    assert x.is_cuda and x.shape == y.shape
    early = (time_input(x) < 3).float()
    x = x.flatten(1, 2).float()
    y = y.flatten(1, 2).float()
    clock = torch.zeros_like(x[:, :1, :]).mT.contiguous()
    if method in ("gate", "late"):
        clock = ridge_solve(x.mT @ x, x.mT @ early, ridge, x)
    elif method == "regress":
        y = y * (1 - early)
    else:
        assert method == "plain"
    w = 1 - early if method == "late" else torch.ones_like(early)
    n = w.sum(1, keepdim=True)
    xm, ym = (x * w).sum(1, keepdim=True) / n, (y * w).sum(1, keepdim=True) / n
    xx, yy = (x - xm) * w, (y - ym) * w
    cross = xx.mT @ yy
    reg = ridge_solve(xx.mT @ xx, cross, ridge, xx)
    # Within the regression model these 15 directions maximize explained energy.
    dec = principal(cross.mT @ reg, 15, gen)
    reg = reg @ dec
    center = ym - (xm @ reg) @ dec.mT
    rms = (x @ reg).square().mean(1, keepdim=True).sqrt().clamp_min(1e-7)
    mat = torch.cat((reg / rms, clock), 2)
    lift = torch.cat((dec.mT * rms.mT, center), 1)
    assert torch.isfinite(mat).all() and torch.isfinite(lift).all()
    return mat, lift


def errors(x, y, mat, lift, setting):
    early = time_input(x) < 3
    h = x.flatten(1, 2).float() @ mat
    f = gate(h[:, :, :15], h[:, :, 15:], setting.threshold, setting.slope)
    z = f @ lift
    delta = y.flatten(1, 2).float()
    vals = torch.stack(
        [
            delta.square().sum(-1),
            z.square().sum(-1),
            (delta * z).sum(-1),
            (delta - z).square().sum(-1),
        ],
        -1,
    )
    return torch.stack([(vals * early).sum(1), (vals * (~early)).sum(1)], 1)


def report(sums):
    def explain(x):
        a, b, c, d = x.sum(0).unbind(-1)
        return {
            "early_rms": float((b[0] / a[0]).sqrt()),
            "late_amplitude": float(c[1] / a[1]),
            "late_error": float((d[1] / a[1]).sqrt()),
        }

    return {
        "total": explain(sums),
        "self_attention": explain(sums[0::2]),
        "cross_attention": explain(sums[1::2]),
    }


@torch.no_grad()
def learn(net, data, variants, train_n):
    gen = torch.Generator(device=DEV).manual_seed(81132)
    diagnostic = train_n < data.shape[2]
    checks = {v.name: torch.zeros(data.shape[1], 2, 4, device=DEV) for v in variants}
    weights = {v.name: [] for v in variants}
    t0 = monotonic()
    for start in range(0, data.shape[1], 4):
        x, y = data[:, start : start + 4]
        memo = {}
        for cfg in variants:
            key = cfg.method, cfg.ridge
            if key not in memo:
                memo[key] = system(x[:, :train_n], y[:, :train_n], *key, gen)
            mat, lift = memo[key]
            gain = torch.tensor([cfg.self_gain, cfg.cross_gain], device=DEV).repeat(
                len(x) // 2
            )
            step = lift * gain[:, None, None]
            if diagnostic:
                checks[cfg.name][start : start + len(x)] = errors(
                    x[:, train_n:], y[:, train_n:], mat, step, cfg
                )
            else:
                weights[cfg.name].extend(zip(mat.mT, step.mT, strict=True))
        if start % 16 == 0:
            print("attention fit", train_n, start, round(monotonic() - t0, 2))
    if diagnostic:
        return {k: report(v) for k, v in checks.items()}
    return weights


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
    folder = a.out / task
    folder.mkdir(parents=True, exist_ok=False)
    variants = [v for v in settings() if not a.only or v.name in a.only]
    assert variants and (not a.only or len(variants) == len(a.only))
    with attach(rt, raw, meta) as (net, network):
        t0 = monotonic()
        data = capture(rt, net, network, cache, a.samples, a.scenes)
        collected = monotonic() - t0
        diagnostic = learn(net, data, variants, 10 * a.train_count)
        for name, res in diagnostic.items():
            print(task, name, res["total"])
        (folder / "diagnostic.json").write_text(json.dumps(diagnostic, indent=1))
        begin = monotonic()
        weights = learn(net, data, variants, 10 * a.scenes)
        fit = monotonic() - begin
        del data
        for b in net.branches:
            b.up.weight.zero_()
        for cfg in variants:
            compile_gate(net.net, cfg.threshold, cfg.slope)
            check = check_gate(net.net, cfg.threshold, cfg.slope)
            for branch, (down, up) in zip(
                list(net.branches)[3::4], weights[cfg.name], strict=True
            ):
                branch.down.weight.copy_(down)
                branch.up.weight.copy_(up / branch.scale)
            dest = folder / cfg.name
            dest.mkdir()
            item = save(
                net,
                dest,
                {
                    "task": task,
                    "method": "joined",
                    "source": sha(raw),
                    "cache": meta["cache"],
                    "variant": asdict(cfg),
                    "scenes": a.scenes,
                    "train_images": a.train_count,
                    "samples": a.samples,
                    "step": 256,
                    "gate_error": check,
                    "capture": collected,
                    "fit_seconds": fit,
                },
            )
            (dest / "result.json").write_text(json.dumps(item, indent=1))
        print("joined", task, len(variants), round(collected, 2), round(fit, 2))


def main():
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--scenes", type=int, default=8)
    p.add_argument("--train-count", type=int, default=6)
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    assert 0 < a.train_count < a.scenes <= 8 and a.samples > 0
    with runtime(a.model) as rt:
        for task in a.tasks:
            run(a, rt, task)


if __name__ == "__main__":
    main()
