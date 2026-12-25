"""Backpropagate a finished sequence into a stock, static Joint2 adapter.

Uses only original training embeddings and initial latents or new CUDA noise
on those same embeddings. Neither the text scorer nor the image evaluator is
in the optimization loop. The reference is the earlier timing intervention.
"""

import argparse
import json
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import torch
from lumen_studio.study.training import check_native_cache
from safetensors.torch import load_file

from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.timing_rule import SEARCH_WINNER, WAIT_THREE
from research.probes.keep_scene.isolation.train import save
from research.probes.keep_scene.isolation.universal.endpoints.core import (
    Coefficients,
    reverse,
    states,
)


@dataclass(frozen=True)
class Reference:
    steps: list
    neutral: list
    wanted: list
    key: int
    anchor: float


def trajectory(rt, embedding):
    """State-indexed copies let reverse replay use the exact native transition."""
    scheduler = rt.scheduler(10)
    assert not scheduler.config.stochastic_sampling
    steps = []
    for index, t in enumerate(scheduler.timesteps):
        schedule = copy(scheduler)
        schedule.set_begin_index(index)
        assert schedule.step_index is None

        def step(state, schedule=schedule, t=t):
            return rt.step(copy(schedule), rt.predict(state, t, embedding), t, state)

        steps.append(step)
    return steps


@torch.no_grad()
def example(rt, network, cache, index, amounts, fresh=None, *, check=False):
    r = cache[20 * index]
    start = r["latent"].to(rt.device)
    embedding = r["embedding"].to(rt.device)
    if fresh is not None:
        start = torch.randn(
            start.shape, generator=fresh, device=rt.device, dtype=start.dtype
        )
    assert r["position"] == 0 and r["trajectory"] == "neutral"
    steps = trajectory(rt, embedding)
    with network.scaled(0.0):
        neutral = states(steps, start)
    if check and fresh is None:
        assert all(
            torch.equal(cache[20 * index + j]["latent"].to(rt.device), v)
            for j, v in enumerate(neutral[:-1])
        )
    result = [start]
    for j, (w, step) in enumerate(zip(amounts, steps, strict=True)):
        if not w:
            assert torch.equal(result[-1], neutral[j])
            result.append(neutral[j + 1])
        else:
            with network.scaled(w):
                result.append(step(result[-1]))
    if check:
        # Compare to sequential stateful stepping, independent of our replay utility.
        scheduler = rt.scheduler(10)
        x = start
        for j, (w, t) in enumerate(zip(amounts, scheduler.timesteps, strict=True)):
            with network.scaled(w):
                x = rt.step(scheduler, rt.predict(x, t, embedding), t, x)
            assert torch.equal(x, result[j + 1])
    anchor = float((neutral[-1].float() - result[-1].float()).square().mean())
    assert anchor > 0.0
    return Reference(steps, neutral, result, index, anchor)


@torch.no_grad()
def diagnostic(network, record):
    with network.scaled(1.0):
        path = states(record.steps, record.wanted[0])
    x = torch.stack(path[1:]).float().flatten(1)
    y = torch.stack(record.wanted[1:]).float().flatten(1)
    n = torch.stack(record.neutral[1:]).float().flatten(1)
    err = (x - y).square().mean(1) / record.anchor
    gain = ((x[-1] - n[-1]) * (y[-1] - n[-1])).mean() / record.anchor
    orthogonal = (
        (x[-1] - n[-1]) - (y[-1] - n[-1]) * gain
    ).square().mean() / record.anchor
    return {
        "key": record.key,
        "mse": err.tolist(),
        "aligned": float(gain),
        "residual": float(orthogonal),
    }


def dump(path, data):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False))
    tmp.replace(path)


def fit(a, rt, task, kind):
    folder = a.out / task / kind
    folder.mkdir(parents=True, exist_ok=True)
    raw, meta, source = assets(a, task)
    cache = TargetCache(source, verify=True)
    assert len(cache) == 160
    assert check_native_cache(
        rt,
        cache,
        {
            "model_identity": rt.identity,
            "cache_fingerprint": meta["cache"],
            "response_shape": list(cache[0]["positive"].shape),
        },
    )
    profile = SEARCH_WINNER if a.teacher == "search" else WAIT_THREE
    amounts = profile.weights()
    amount = 0.0
    if a.direction:
        from research.probes.keep_scene.isolation.universal.endpoints.direction import (
            directional,
        )

        setting = json.loads(a.direction.read_text())
        amount = float(setting["extra"])
        assert amount > 0 and amount == setting["rounds"][-1]["amount"]
    rng = torch.Generator(device=rt.device).manual_seed(1191)
    order = torch.Generator(device=rt.device).manual_seed(412)
    with attach(rt, raw, meta) as (net, network):
        t0 = monotonic()
        frozen = {
            k: id(p)
            for k, p in rt.transformer.named_parameters()
            if not p.requires_grad
        }
        assert len(frozen) > 0 and len(frozen) == len(list(rt.transformer.parameters()))
        info = {
            "method": "terminal",
            "task": task,
            "source": sha(raw),
            "cache": meta["cache"],
            "kind": kind,
            "profile_reference": list(amounts),
            "train_ids": list(range(7)),
            "validation_ids": [7],
            "landmarks": a.landmarks,
            "fresh_noise": not a.fixed,
        }
        if a.direction:
            info.update(
                method="terminal-direction", extra=amount, rule=sha(a.direction)
            )
        init = load_file(raw, device=str(rt.device))
        assert all(torch.equal(v, init[k]) for k, v in net.state_dict().items())
        net.requires_grad_(False)
        val = example(rt, network, cache, 7, amounts, check=True)
        initial = diagnostic(network, val)
        print("held initial", task, kind, initial)
        refs = (
            [example(rt, network, cache, i, amounts) for i in range(7)]
            if a.fixed
            else None
        )
        co = Coefficients([b.up.weight for b in net.branches], kind)
        lr = a.lr or {"scalar": 0.065, "diag": 0.045, "full": 0.008}[kind]
        info.update(rate=lr, parameters=co.a.numel())
        opt = torch.optim.Adam([co.a], lr=lr)
        metrics = {"source": info, "initial": initial, "records": [], "events": []}
        queue = []
        train_start = monotonic()
        for iteration in range(1, a.stops[-1] + 1):
            if not queue:
                queue = torch.randperm(7, device=rt.device, generator=order).tolist()
            i = queue.pop()
            if refs is None:
                with co.original():
                    rec = example(rt, network, cache, i, amounts, rng)
            else:
                rec = refs[i]
            scales = {10: 1.0 / rec.anchor}
            if a.landmarks > 0.0:
                for j in (3, 6):
                    scales[j] = a.landmarks / rec.anchor
            opt.zero_grad(set_to_none=True)
            with network.scaled(1.0):
                hist = states(rec.steps, rec.wanted[0])
                value = (
                    directional(
                        rec.steps, hist, rec.wanted, scales, rec.neutral[-1], amount
                    )
                    if a.direction
                    else reverse(rec.steps, hist, rec.wanted, scales)
                )
            co.pullback()
            assert torch.isfinite(value)
            opt.step()
            co.commit()
            assert not any(p.grad is not None for p in rt.transformer.parameters())
            report = {
                "iteration": iteration,
                "key": i,
                "elapsed": monotonic() - train_start,
                "loss": float(value),
                "rms": float(co.a.detach().square().mean().sqrt()),
                "max": float(co.a.detach().abs().max()),
            }
            print(task, kind, report)
            metrics["records"].append(report)
            if iteration in a.stops:
                held = diagnostic(network, val)
                desc = dict(**info, step=iteration, elapsed=monotonic() - t0, held=held)
                event = save(net, folder, desc)
                loaded = load_file(
                    folder / f"trial-{iteration}.safetensors", device=str(rt.device)
                )
                assert all(
                    k.endswith(".up.weight") or torch.equal(v, init[k])
                    for k, v in loaded.items()
                )
                net.load_state_dict(loaded, strict=True)
                print("held", held)
                metrics["events"].append(event)
            dump(folder / "progress.json", metrics)
        co.close()
        print("time", task, kind, round(monotonic() - t0, 2))
        return {
            (("target" if a.direction else "end") + f"-{kind}-{s}"): str(
                folder / f"trial-{s}.safetensors"
            )
            for s in a.stops
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--teacher", choices=["search", "wait3"], default="search")
    p.add_argument(
        "--scope", nargs="+", choices=["scalar", "diag", "full"], default=["diag"]
    )
    p.add_argument("--stops", nargs="+", type=int, default=[7, 21, 35])
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--landmarks", type=float, default=0.0)
    p.add_argument("--lr", type=float)
    p.add_argument("--direction", type=Path)
    a = p.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    assert a.stops == sorted(set(a.stops)) and 0 < a.stops[0] <= a.stops[-1] <= 84
    assert a.landmarks >= 0.0 and (a.lr is None or a.lr > 0.0)
    assert len(set(a.scope)) == len(a.scope)
    assert not a.out.exists(), a.out
    a.out.mkdir(parents=True)
    roots = {}
    with runtime(a.model) as rt:
        for task in a.tasks:
            roots[task] = {}
            for kind in a.scope:
                roots[task].update(fit(a, rt, task, kind))
                dump(a.out / "roots.json", roots)
    methods = [{"name": k, "parent": k} for k in roots[a.tasks[0]]]
    dump(a.out / "methods.json", methods)
    curve = [
        {"name": m["name"] + s, "parent": m["name"], "edit": {"gain": v}}
        for m in methods
        if m["name"].endswith("-" + str(a.stops[-1]))
        for s, v in (("-x85", 0.85), ("-x95", 0.95), ("-x105", 1.05), ("-x115", 1.15))
    ]
    dump(a.out / "curve.json", curve)


if __name__ == "__main__":
    main()
