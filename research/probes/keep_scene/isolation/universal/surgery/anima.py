"""Calibrate ordinary Anima slider weights using final-response derivatives.

Replay only the training cache. No image test inputs, scores or masks enter
this fit. Keep two original training prompts aside for a direct nonlinear
field check of the local prediction, separate from the external image panel.
"""

import argparse
import json
from time import monotonic

import torch
from lumen_studio.particles import ParticleAdapter
from lumen_studio.study.training import check_native_cache
from safetensors import safe_open
from safetensors.torch import save_file

from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.train import compare
from research.probes.keep_scene.isolation.universal.surgery.response import (
    Surgery,
    components,
)
from research.probes.keep_scene.isolation.universal.surgery.toy import run as toy

TASK_METHODS = (
    "paired",
    "paired-push",
    "paired-time",
    "paired-time-clean",
    "paired-half",
)


def dump(path, item):
    path.write_text(json.dumps(item, indent=1, allow_nan=False))


def rows(rt, cache, groups, steps):
    for group in groups:
        for step in steps:
            row = cache[group * 20 + step]
            assert row["position"] == step and row["trajectory"] == "neutral"
            latent = row["latent"].to(rt.device)
            emb = row["embedding"].to(rt.device)
            time = row["timestep"]
            base = row["neutral"].to(rt.device)
            target = row["positive"].to(rt.device)

            def predict(x=latent, t=time, e=emb):
                return rt.predict(x, t, e)

            yield group, step, predict, base, target


@torch.no_grad()
def check(rt, network, validation):
    measures = []
    with network.scaled(1.0):
        for group, step, predict, base, target in validation:
            edit = predict() - base
            goal = target - base
            denom = goal.norm().clamp_min(1.0e-10)
            gain, ortho = components(edit, goal) / denom
            cosine = gain / (edit.norm() / denom).clamp_min(1.0e-10)
            measures.append(torch.stack((gain, ortho, cosine, edit.norm() / denom)))
    m = torch.stack(measures)
    early = torch.tensor([row[1] < 3 for row in validation], device=rt.device)
    assert torch.isfinite(m).all()
    return {
        "columns": [
            "aligned_gain",
            "orthogonal_amplitude",
            "cosine",
            "total_amplitude",
        ],
        "mean": m.mean(0).tolist(),
        "first_three": m[early].mean(0).tolist(),
        "last_seven": m[~early].mean(0).tolist(),
        "rows": m.tolist(),
    }


@torch.no_grad()
def packet(rt, net, raw, path, provenance):
    # The native host can load the ordinary tensors without code from this
    # study. Mark weights as a research derivative, never live or EMA.
    with safe_open(raw, framework="pt") as source:
        original = json.loads(source.metadata()["anima"])
    header = dict(original, weights="research-only-isolation")
    state = {k: v.detach().contiguous() for k, v in net.state_dict().items()}
    assert all(x.is_cuda for x in state.values())
    assert torch.stack([torch.isfinite(x).all() for x in state.values()]).all()
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    save_file(
        state,
        path,
        metadata={
            "purpose": "research-only-isolation",
            "anima": json.dumps(header, sort_keys=True),
            "provenance": json.dumps(provenance, sort_keys=True),
        },
    )
    verified = compare(net, path)
    assert verified["different"] == 0
    # Exercise both construction and loading via the original host.
    with torch.random.fork_rng(devices=[rt.device.index or 0]):
        clone = ParticleAdapter.for_export(rt.transformer, path).to(rt.device)
    read_header = clone.load_export(path, model_identity=rt.identity)
    assert read_header == header
    fresh = clone.state_dict()
    assert state.keys() == fresh.keys()
    assert torch.stack([(x == fresh[k]).all() for k, x in state.items()]).all()
    return {"sha256": sha(path), "verified": verified, "native_reload": True}


def fit(a, rt, task):
    raw, meta, path = assets(a, task)
    target = a.out / task
    target.mkdir(parents=True, exist_ok=False)
    cache = TargetCache(path, verify=True)
    assert len(cache) == 160
    assert cache.index["identity"]["split"] == "train"
    assert check_native_cache(
        rt,
        cache,
        {
            "model_identity": rt.identity,
            "cache_fingerprint": meta["cache"],
            "response_shape": list(cache[0]["positive"].shape),
        },
    )
    train = list(range(a.prompts))
    hold = list(range(6, 8))
    assert not set(train) & set(hold)
    info = {
        "task": task,
        "source": sha(raw),
        "cache": meta["cache"],
        "step": 256,
        "prompts": train,
        "positions": a.positions,
        "hold": hold,
    }
    records = {}
    paths = {}
    with attach(rt, raw, meta) as (net, network):
        net.requires_grad_(False)
        assert not any(p.requires_grad for p in rt.transformer.parameters())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        session = Surgery(net)
        with network.scaled(1.0):
            for i, (group, step, predict, n, p) in enumerate(
                rows(rt, cache, train, a.positions), 1
            ):
                x = session.probe(predict, n, p, group=group, position=step / 10)
                if i == 1 or i % len(a.positions) == 0:
                    print(task, "probed", i, round(monotonic() - start, 2), x.tolist())
        assert not any(p.grad is not None for p in rt.transformer.parameters())
        torch.cuda.synchronize()
        probe_time = monotonic() - start
        solutions = session.solve(diagnostic=True)
        torch.cuda.synchronize()
        seconds = monotonic() - start
        info.update(
            seconds=seconds,
            probe_seconds=probe_time,
            max_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
        print(task, "fitted", seconds, "s", session.report["selected"])
        dump(target / "fit.json", {"info": info, "solver": session.report})
        validation = list(rows(rt, cache, hold, a.positions))
        records["raw"] = {"field": check(rt, network, validation)}
        print(task, "raw", records["raw"]["field"]["mean"])
        for key in a.methods:
            t0 = monotonic()
            session.apply(solutions[key])
            arm = "surg-" + key
            export = target / arm / "trial-256.safetensors"
            strategy = session.report["selected"][
                "paired" if key == "paired-half" else key
            ]
            data = packet(
                rt,
                net,
                raw,
                export,
                {
                    **info,
                    "method": "paired-output-jacobian",
                    "arm": arm,
                    "solver": strategy,
                },
            )
            data["save_reload_seconds"] = monotonic() - t0
            data["field"] = check(rt, network, validation)
            records[arm] = data
            paths[arm] = str(export.absolute())
            print(task, arm, data["field"]["mean"])
            dump(target / "checks.json", records)
        session.restore()
        assert compare(net, raw)["different"] == 0
    return paths


def main():
    parser = argparse.ArgumentParser()
    arguments(parser)
    parser.add_argument("--prompts", type=int, default=6)
    parser.add_argument("--positions", type=int, nargs="+", default=[0, 2, 3, 5, 8])
    parser.add_argument("--toy-seeds", type=int, default=0)
    parser.add_argument(
        "--methods", choices=TASK_METHODS, nargs="+", default=list(TASK_METHODS)
    )
    a = parser.parse_args()
    assert 2 <= a.prompts <= 6 and a.positions == sorted(set(a.positions))
    assert 0 <= min(a.positions) < 3 <= max(a.positions) < 10
    assert len(set(a.methods)) == len(a.methods)
    a.out.mkdir(exist_ok=True, parents=True)
    if a.toy_seeds:
        dump(a.out / "toy.json", toy(list(range(1291, 1291 + a.toy_seeds))))
    outputs = {}
    with runtime(a.model) as rt:
        for task in a.tasks:
            outputs[task] = fit(a, rt, task)
            dump(a.out / "roots.json", outputs)
    methods = [{"name": "surg-" + name, "parent": "surg-" + name} for name in a.methods]
    dump(a.out / "methods.json", methods)
    dump(a.out / "edits.json", methods)


if __name__ == "__main__":
    main()
