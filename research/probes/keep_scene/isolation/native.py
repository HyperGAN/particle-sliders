"""Matched Anima Turbo experiments with research-only, reversible copies of Joint2."""

import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from lumen_studio import execution
from lumen_studio.cache import TargetCache
from safetensors.torch import save_file

from research.probes.keep_scene.isolation.measure import cases, pixel_hash, read


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arguments(p):
    for k in ("model", "root", "glass-cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--tasks", choices=["fur", "glass"], nargs="+", default=["fur", "glass"]
    )


def assets(args, task):
    assert task in ("fur", "glass")
    src = args.root / ("fur1" if task == "fur" else "stage2")
    raw = src / "raw-256.safetensors"
    meta = json.loads((src / "pair-256.json").read_text())
    target = src / "cache" if task == "fur" else args.glass_cache
    assert sha(raw) == meta["baseline"]
    assert (
        json.loads((target / "index.json").read_text())["fingerprint"] == meta["cache"]
    )
    return raw, meta, target


@contextmanager
def runtime(model):
    from lumen_studio.model_profiles import load_runtime

    assert (
        __debug__
        and torch.cuda.device_count() == 1
        and torch.are_deterministic_algorithms_enabled()
    )
    print("Device", torch.cuda.get_device_name(), execution.DETERMINISM)
    rt = load_runtime(model, device="cuda:0", checkpointing=True)
    try:
        yield rt
    finally:
        rt.close()


@contextmanager
def attach(rt, raw, meta):
    from lumen_studio.lifecycle import NativeOwner
    from lumen_studio.particles import ParticleAdapter
    from lumen_studio_scoped.training import Attachment

    assert meta["model"] == rt.identity
    alt = Attachment(rt, "isolation-research")
    try:
        with torch.random.fork_rng(devices=[rt.device.index or 0]):
            torch.manual_seed(1)
            net = ParticleAdapter.for_export(rt.transformer, raw).to(rt.device)
        net.load_export(raw, model_identity=rt.identity)
        net.eval()
        backend = alt.attach(net)
        print("Attached", len(net.names), net.names[:8], net.names[-1])
        with NativeOwner.observation(alt):
            yield net, backend.network
    finally:
        alt.close()
    assert not rt.mixer.adapters


@torch.no_grad()
def generate(rt, network, r, dial, steps=10, *, size=512):
    """Scalar dial is the unchanged renderer. Lists are diagnostic upper bounds only."""
    if isinstance(dial, (int, float)):
        with network.scaled(float(dial)):
            return rt.render(
                r["prompt"], r["seed"], width=size, height=size, steps=steps
            )
    assert len(dial) == steps
    embed = rt.encode(r["prompt"])
    x = rt.noise(r["seed"], size, size)
    s = rt.scheduler(steps)
    for t, w in zip(s.timesteps, dial):
        with network.scaled(float(w)):
            x = rt.step(s, rt.predict(x, t, embed), t, x)
    return rt.decode(x)


def record(im, path, expected=None, *, size=512):
    assert im.mode == "RGB" and im.size == (size, size) and size in (512, 768)
    h = pixel_hash(im)
    if expected is not None:
        assert h == expected, (path, h, expected)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path, compress_level=1)
    assert pixel_hash(read(path)) == h
    return h


@torch.no_grad()
def moments(rt, net, network, cache, dest):
    # Each image contributes one set of 16x16 moments per branch and time.
    # Record the full token mean as well as per-token second moments.
    n = len(net.names)
    m = len(cache) // 20
    assert len(cache) == 20 * m
    data = torch.zeros(m, 10, n, 16, 16, device=rt.device)
    mu = torch.zeros(m, 10, n, 16, device=rt.device)
    seen = [0] * n

    def capture(j):
        def hook(module, inputs):
            f = inputs[0].reshape(-1, 16).float()
            data[i, t, j].copy_((f.T @ f) / len(f))
            mu[i, t, j].copy_(f.mean(0))
            seen[j] += 1

        return hook

    handles = [
        b.up.register_forward_pre_hook(capture(j)) for j, b in enumerate(net.branches)
    ]
    start = time.monotonic()
    try:
        with network.scaled(1.0):
            for i in range(m):
                for t in range(10):
                    r = cache[20 * i + t]
                    assert r["trajectory"] == "neutral" and r["position"] == t
                    rt.predict(
                        r["latent"].to(rt.device),
                        r["timestep"],
                        r["embedding"].to(rt.device),
                    )
                print("stats", i, round(time.monotonic() - start, 1))
    finally:
        for h in handles:
            h.remove()
    assert all(k == 10 * m for k in seen), (min(seen), max(seen))
    assert torch.isfinite(data).all() and torch.isfinite(mu).all()
    save_file(
        {"cov": data, "mean": mu},
        str(dest),
        metadata={"cache": cache.index["fingerprint"]},
    )
    print("moments", round(time.monotonic() - start, 2), "s", sha(dest))


DIAGNOSTICS = {
    "restored": 1.0,
    "euler": [1.0] * 10,
    "dial080": 0.8,
    "dial090": 0.9,
    "dial110": 1.1,
    "dial120": 1.2,
    "delay1": [0.0] + [1.2] * 9,
    "delay2": [0.0, 0.0] + [1.4] * 8,
    "ramp": [0.1, 0.35, 0.65, 0.9, 1.2, 1.5, 1.6, 1.65, 1.65, 1.65],
    "fade": [1.15, 1.15, 1.15, 1.15, 1.1, 1.0, 0.9, 0.65, 0.4, 0.2],
}


def main():
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("--skip-stats", action="store_true")
    p.add_argument("--skip-images", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with runtime(a.model) as rt:
        for task in a.tasks:
            raw, meta, target = assets(a, task)
            scenes = cases(task)
            with attach(rt, raw, meta) as (net, network):
                d = a.out / task
                d.mkdir(exist_ok=True)
                record(
                    generate(rt, network, scenes[0], 0.0),
                    d / "off.png",
                    scenes[0]["hashes"]["off"],
                )
                print("Verified zero", task)
                if not a.skip_stats:
                    moments(
                        rt,
                        net,
                        network,
                        TargetCache(target, verify=True),
                        d / "stats.safetensors",
                    )
                if a.skip_images:
                    continue
                for name, dial in DIAGNOSTICS.items():
                    start = time.monotonic()
                    for r in scenes:
                        strict = name in ("restored", "euler")
                        path = d / name / (r["key"] + ".png")
                        if not strict and path.exists():
                            continue
                        record(
                            generate(rt, network, r, dial),
                            path,
                            r["hashes"]["old"] if strict else None,
                        )
                        if strict:
                            break
                    print(task, name, round(time.monotonic() - start, 2), "s")


if __name__ == "__main__":
    main()
