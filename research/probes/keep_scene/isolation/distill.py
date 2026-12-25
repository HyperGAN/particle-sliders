"""Post-training compression of a time-dependent teacher into an ordinary adapter.

No test prompt or image metric is used. Learn only from original training prompts
and starting latents. A normalized field regression is an extra calibration cost.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import torch
from lumen_studio.study.training import check_native_cache
from safetensors import safe_open
from safetensors.torch import load_file

from research.probes.keep_scene.isolation.geometry import chart
from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.timing import Profile
from research.probes.keep_scene.isolation.train import save


@dataclass
class Pair:
    step: int
    x: torch.Tensor
    t: float
    embed: torch.Tensor
    base: torch.Tensor
    goal: torch.Tensor
    norm: torch.Tensor


@torch.no_grad()
def teachers(rt, net, network, cache, profile, path):
    """Cached neutral trajectory or a single teacher roll-out, always from the original noise."""
    rows = []
    for i in range(0, len(cache), 20):
        r = cache[i]
        x = r["latent"].to(rt.device)
        embed = r["embedding"].to(rt.device)
        schedule = rt.scheduler(10)
        for j, w in enumerate(profile.weights()):
            rec = cache[i + j]
            t = rec["timestep"]
            assert rec["position"] == j and rec["trajectory"] == "neutral"
            if path == "neutral":
                x = rec["latent"].to(rt.device)
            if path == "neutral" or j <= profile.skip - 1:
                n = rec["neutral"].to(rt.device)
            else:
                with network.scaled(0.0):
                    n = rt.predict(x, t, embed)
            with network.scaled(float(w) or profile.body):
                full = rt.predict(x, t, embed)
            d = (full - n).square().mean()
            q = n if w == 0 else full
            rows.append(Pair(j, x, t, embed, n, q, d))
            if path == "on-policy":
                x = rt.step(schedule, q, schedule.timesteps[j], x)
        print("prepared", i // 20)
    norms = torch.stack([b.norm for b in rows])
    assert torch.isfinite(norms).all()
    scales = norms.reshape(-1, 10).mean(0).clamp_min(1e-7)
    print("scale", scales.sqrt().tolist())
    for row in rows:
        row.norm = scales[row.step]
    return rows


def make_optimizer(net, lr, which):
    # Adam updates expressed relative to original RMS for up and down projections.
    proj = [b.up.weight for b in net.branches]
    down = [b.down.weight for b in net.branches]
    up_size = (
        torch.stack([w.detach().square().mean() for w in proj]).mean().sqrt().item()
    )
    down_size = (
        torch.stack([w.detach().square().mean() for w in down]).mean().sqrt().item()
    )
    opt = [{"params": proj, "lr": up_size * lr}]
    if which in ("both", "all"):
        opt.append({"params": down, "lr": down_size * lr * 0.33})
    if which == "all":
        taken = {id(p) for p in proj + down}
        other = [w for w in net.parameters() if id(w) not in taken]
        opt.append({"params": other, "lr": lr * 0.003})
    chosen = {id(p) for group in opt for p in group["params"]}
    for v in net.parameters():
        v.requires_grad_(id(v) in chosen)
    print("optimization", [(len(g["params"]), g["lr"]) for g in opt])
    return torch.optim.AdamW(opt, weight_decay=0.0, foreach=True)


def loss_for(row, now, metric):
    """Flat velocity discrepancy or chart at the matching neutral reference."""
    if metric == "linear":
        return (now - row.goal).square().mean() / row.norm

    def coordinates(v):
        return chart((v - row.base) / row.norm.sqrt(), 2.0, metric)

    return (coordinates(now) - coordinates(row.goal)).square().mean()


@torch.no_grad()
def evaluate(rt, network, rows):
    vals = []
    with network.scaled(1.0):
        for r in rows:
            y = rt.predict(r.x, r.t, r.embed)
            a, b = y - r.base, r.goal - r.base
            vals.append(
                torch.stack(
                    (
                        (y - r.goal).square().mean() / r.norm,
                        (a * b).mean() / r.norm,
                        b.square().mean() / r.norm,
                    )
                )
            )
    err, num, den = torch.stack(vals).reshape(-1, 10, 3).mean(0).T
    return {
        "step_error": err.tolist(),
        "relative_gain": (num / den.clamp_min(1e-8)).tolist(),
        "late_gain": float(num.sum() / den.sum()),
        "normalized": float(err.mean()),
    }


def start_from(net, task, raw, path):
    with safe_open(path, framework="pt") as f:
        meta = f.metadata()
    assert meta["purpose"] == "research-only-isolation"
    provenance = json.loads(meta["provenance"])
    assert provenance["task"] == task and provenance["source"] == sha(raw)
    assert provenance["method"] == "gate"
    net.load_state_dict(load_file(path, device="cuda:0"), strict=True)
    return {"file": sha(path), "variant": provenance["variant"]["name"]}


def learn(a, rt, task, shared=None, name=None, parent=None):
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
    if name:
        dest = dest / name
    dest.mkdir(exist_ok=False, parents=True)
    profile = Profile(**json.loads(a.profile)) if a.profile else Profile(3, 1.7, 1.7)
    with attach(rt, raw, meta) as (net, network):
        begin = monotonic()
        key = (task, profile, a.path)
        shared = {} if shared is None else shared
        cached = key in shared
        if not cached:
            shared[key] = teachers(rt, net, network, cache, profile, a.path)
        data = shared[key]
        warm = start_from(net, task, raw, parent) if parent else None
        assert len(data) == 80
        train = data[: 10 * (8 - a.hold)]
        val = data[len(train) :] or data[:10]
        assert len(val) > 0
        prep = monotonic() - begin
        opts = make_optimizer(net, a.lr, a.scope)
        generator = torch.Generator(device=rt.device).manual_seed(511)
        rng = []
        results = []
        info = {
            "task": task,
            "method": "distill",
            "source": sha(raw),
            "cache": meta["cache"],
            "weights": list(profile.weights()),
            "train": len(train),
            "hold": a.hold,
            "path": a.path,
            "lr": a.lr,
            "scope": a.scope,
            "metric": a.metric,
            "prep": prep,
            "early_weight": a.early,
        }
        if name:
            info.update(arm=name, warm=warm, reused_teacher=cached)
        initial = evaluate(rt, network, val)
        print("start", info, initial)
        start = monotonic()
        losses = []
        for i in range(1, a.stops[-1] + 1):
            if not rng:
                rng = torch.randperm(
                    len(train), generator=generator, device=rt.device
                ).tolist()
            r = train[rng.pop()]
            opts.zero_grad(set_to_none=True)
            with network.scaled(1.0):
                now = rt.predict(r.x, r.t, r.embed)
                loss = loss_for(r, now, a.metric)
                assert torch.isfinite(loss)
                wt = a.early if r.step < profile.skip else 1.0
                (wt * loss).backward()
            opts.step()
            assert not any(p.grad is not None for p in rt.transformer.parameters())
            losses.append(float(loss.detach()))
            if i == 1 or i % 20 == 0:
                print(
                    task,
                    i,
                    round(monotonic() - start, 2),
                    round(sum(losses[-20:]) / min(20, i), 5),
                )
            if i in a.stops:
                check = evaluate(rt, network, val)
                print("field", i, check)
                result = save(
                    net,
                    dest,
                    dict(**info, elapsed=monotonic() - begin, step=i, field=check),
                )
                results.append(result)
                (dest / "report.json").write_text(
                    json.dumps(
                        {"initial": initial, "history": results, "loss": losses},
                        indent=1,
                    )
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--path", choices=["neutral", "on-policy"], default="on-policy")
    p.add_argument("--scope", choices=["up", "both", "all"], default="both")
    p.add_argument(
        "--metric", choices=["linear", "sphere", "flat-prob"], default="linear"
    )
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--early", type=float, default=1.0)
    p.add_argument("--hold", type=int, default=1)
    p.add_argument("--profile")
    p.add_argument("--sweep", type=Path)
    p.add_argument("--gates", type=Path)
    p.add_argument("--stops", type=int, nargs="+", default=[35, 70, 140, 280])
    a = p.parse_args()
    assert a.stops == sorted(set(a.stops)) and 0 < a.stops[0] and 0 <= a.hold < 8
    with runtime(a.model) as rt:
        for task in a.tasks:
            if not a.sweep:
                learn(a, rt, task)
                continue
            shared = {}
            for name, fields in json.loads(a.sweep.read_text()).items():
                assert set(fields) <= {"metric", "scope", "lr", "early", "init"}
                init = fields.pop("init", None)
                parent = (
                    a.gates / task / init / "trial-256.safetensors" if init else None
                )
                params = argparse.Namespace(**{**vars(a), **fields})
                learn(params, rt, task, shared, name, parent)


if __name__ == "__main__":
    main()
