"""Can an ordinary output projection cancel the part that cannot switch?

The text input of cross-attention is invariant over evaluation steps. Keep a
strong constant edit to those keys and values. Estimate its unwanted early
output after attention, then make the existing output adapter cancel that
residual in one regime and add missing detail in the other regime. This is
an alternative to zeroing keys and values and approximating the whole edit
in one output matrix. No inference hook, clock or custom forward is used.
"""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch
from lumen_studio.study.training import check_native_cache
from safetensors.torch import load_file

from research.probes.keep_scene.isolation.edit import verify_names
from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.timing_rule import WAIT_THREE
from research.probes.keep_scene.isolation.train import save
from research.probes.keep_scene.isolation.universal.residual.compile import (
    Split,
    check,
    configure,
)
from research.probes.keep_scene.isolation.universal.residual.fit import (
    fit,
    metric,
    summarize,
)


@dataclass
class Layer:
    x: torch.Tensor
    y: torch.Tensor
    contexts: list


def dump(path, value):
    path.write_text(json.dumps(value, indent=1, allow_nan=False))


@torch.no_grad()
def capture(rt, net, network, cache, n):
    """Each cross attention query can be sampled independently after normalization."""
    verify_names(net.names)
    modules = [b.attn2 for b in rt.transformer.transformer_blocks]
    states = []
    batch = 80
    gen = torch.Generator(device=rt.device).manual_seed(944)
    selected = None
    index = None

    def read(record):
        def hook(module, args, kwargs, out):
            nonlocal selected
            assert len(args) == 1 and out.shape == args[0].shape and len(out) == 1
            assert kwargs["encoder_hidden_states"] is not None
            if selected is None:
                assert n <= out.shape[1]
                selected = torch.randperm(
                    out.shape[1], device=out.device, generator=gen
                )[:n]
            assert len(record.contexts) == index
            inputs = kwargs.copy()
            mask = inputs.get("attention_mask")
            if mask is not None and mask.ndim >= 3 and mask.shape[-2] > 1:
                assert mask.size(-2) == out.size(1)
                inputs["attention_mask"] = mask.index_select(-2, selected)
            record.x[index].copy_(args[0][0].index_select(0, selected))
            record.y[index].copy_(out[0].index_select(0, selected))
            record.contexts.append(inputs)

        return hook

    with ExitStack() as pending:
        for m in modules:
            width = m.to_q.in_features
            x = torch.empty(batch, n, width, device=rt.device, dtype=rt.dtype)
            row = Layer(x, torch.empty_like(x), [])
            states.append(row)
            pending.callback(
                m.register_forward_hook(read(row), with_kwargs=True).remove
            )
        for i in range(8):
            initial = cache[i * 20]
            x = initial["latent"].to(rt.device)
            emb = initial["embedding"].to(rt.device)
            sched = rt.scheduler(10)
            for j, (t, amount) in enumerate(
                zip(sched.timesteps, WAIT_THREE.weights(), strict=True)
            ):
                index = i * 10 + j
                with network.scaled(amount):
                    pred = rt.predict(x, t, emb)
                if amount == 0:
                    assert torch.equal(pred, cache[i * 20 + j]["neutral"].to(rt.device))
                x = rt.step(sched, pred, t, x)
            print("capture", i + 1, flush=True)
    assert all(len(row.contexts) == batch for row in states)
    return list(zip(modules, states, strict=True))


@torch.no_grad()
def response(module, record):
    """Compute the missing output at identical queries, with new Q/K/V already active."""
    features = torch.empty_like(record.x)
    error = torch.empty_like(record.y)
    count = 0

    def before(_, args):
        nonlocal count
        features[count].copy_(args[0][0])
        count += 1

    handle = module.to_out[0].register_forward_pre_hook(before)
    try:
        for j, kw in enumerate(record.contexts):
            observed = module(record.x[j : j + 1], **kw)[0]
            error[j].copy_(record.y[j].float() - observed.float())
    finally:
        handle.remove()
    assert count == len(record.contexts)
    return features, error


@torch.no_grad()
def estimate(net, network, layers, spec, ridge, refit):
    # First six prompts fit this correction, last two check the residual
    # after attention. All eight helped fit the *previous* local adapter.
    ids = range(7, len(net.branches), 8)
    assert len(ids) == len(layers)
    for j in ids:
        net.branches[j].up.weight.zero_()
    rng = torch.Generator(device=net.particles.device).manual_seed(2758)
    train = 60
    early = torch.arange(80, device=net.particles.device) % 10 < 3
    diag = []
    with network.scaled(1.0):
        for start in range(0, len(layers), 4):
            chunk = layers[start : start + 4]
            X, Y = (
                torch.stack(k)
                for k in zip(*(response(m, r) for m, r in chunk), strict=True)
            )
            down, up = fit(X[:, :train], Y[:, :train], early[:train], spec, ridge, rng)
            diag.append(
                metric(X[:, train:], Y[:, train:], early[train:], spec, down, up)
            )
            if refit:
                down, up = fit(X, Y, early, spec, ridge, rng)
            for j, (d, u) in enumerate(zip(down, up, strict=True), start):
                branch = net.branches[ids[j]]
                branch.down.weight.copy_(d.T)
                branch.up.weight.copy_(u.T / branch.scale)
            del X, Y
    return summarize(torch.cat(diag))


@torch.no_grad()
def run(a, rt, task):
    raw, meta, cache_path = assets(a, task)
    warm = a.warm / task / "learn-high"
    manifest = json.loads((warm / "result.json").read_text())
    source = warm / "trial-256.safetensors"
    assert manifest["source"] == sha(raw) and manifest["cache"] == meta["cache"]
    assert (
        manifest["sha256"] == sha(source)
        and manifest["variant"]["name"] == "learn-high"
    )
    cache = TargetCache(cache_path, verify=True)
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
    roots = {}
    with attach(rt, raw, meta) as (net, network):
        start = monotonic()
        layers = capture(rt, net, network, cache, a.samples)
        data = load_file(source, device=str(rt.device))
        ids = list(range(7, len(net.branches), 8))
        prep = monotonic() - start
        for kv in a.text:
            spec = Split(a.width)
            key = f"cancel-{round(kv * 100)}"
            net.load_state_dict(data, strict=True)
            configure(net, net.branches, spec, ids)
            test = check(net, net.branches, spec, ids)
            for i, b in enumerate(net.branches):
                if i % 8 in (5, 6):
                    b.up.weight.mul_(kv)
            # Both attention groups use the same ordinary Joint2 MLP.
            # The cross-output correction sees the student's projection inputs.
            t = monotonic()
            score = estimate(net, network, layers, spec, a.ridge, a.refit)
            elapsed = monotonic() - t
            out = folder / key
            out.mkdir()
            info = {
                "task": task,
                "method": "cancel",
                "spec": asdict(spec),
                "text_gain": kv,
                "step": 256,
                "samples": a.samples,
                "source": sha(raw),
                "cache": meta["cache"],
                "warm": manifest["sha256"],
                "reference": WAIT_THREE.weights(),
                "gate_error": test,
                "residual": score,
                "seconds": elapsed,
                "prep": prep,
                "refit": a.refit,
                "ridge": a.ridge,
            }
            row = save(net, out, info)
            dump(out / "result.json", row)
            roots[key] = str(out / "trial-256.safetensors")
            print(task, key, score, round(elapsed, 3), flush=True)
    return roots


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--warm", type=Path, required=True)
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--width", type=int, default=7)
    p.add_argument("--text", type=float, nargs="+", default=[1.0, 1.7, 0.6])
    p.add_argument("--ridge", type=float, default=0.09)
    p.add_argument("--refit", action="store_true")
    a = p.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    assert len({round(k * 100) for k in a.text}) == len(a.text)
    assert 0 < a.samples <= 1024 and a.ridge > 0.0
    roots = {}
    with runtime(a.model) as rt:
        for task in a.tasks:
            roots[task] = run(a, rt, task)
            dump(a.out / "roots.json", roots)
    methods = [{"name": m, "parent": m} for m in roots[a.tasks[0]]]
    dump(a.out / "methods.json", methods)


if __name__ == "__main__":
    main()
