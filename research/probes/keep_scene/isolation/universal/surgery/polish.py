"""Correct an existing weights-only approximation to the automatic teacher.

At one operating point, the norm of a displacement is represented exactly by
its parallel component and its distance to an axis. The approximation here is
the local derivative of those two scalars, not a linearized sampler. Training
alone knows the time bins. New tensors stay in the ordinary parameterization.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from lumen_studio.study.training import check_native_cache
from safetensors import safe_open
from safetensors.torch import load_file

from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.timing_rule import WAIT_THREE
from research.probes.keep_scene.isolation.train import compare
from research.probes.keep_scene.isolation.universal.surgery.anima import (
    check,
    dump,
    packet,
    rows,
)
from research.probes.keep_scene.isolation.universal.surgery.response import (
    Linearized,
    Surgery,
    objectives,
)


def parent(args, task, raw):
    name = "learn-high-x103"
    p = args.baked / task / name / "trial-256.safetensors"
    with safe_open(p, framework="pt") as f:
        info = json.loads(f.metadata()["provenance"])
    assert (
        info["task"] == task
        and info["source"] == sha(raw)
        and info["recipe"]["name"] == name
    )
    (r,) = [
        r
        for r in json.loads((args.baked / "verified.json").read_text())
        if r["filename"] == f"{task}-{name}.safetensors"
    ]
    other = args.baked / "copies" / r["filename"]
    assert r["matches"] == 10 and sha(other) == r["sha256"]
    return p, other


def solve(session, ratios):
    data = session.evidence()
    late = torch.tensor(data.positions, device="cuda").ge(0.3).double()[:, None]
    scale = torch.stack(ratios).double()[:, None]
    unit = torch.cat((scale, torch.zeros_like(scale)), dim=1)
    v = data.values.double()
    # The reference response used only in calibration is the *ordinary*
    # slider with the strong switch already applied. At early positions
    # its residual target is zero, so any axis suffices.
    exact = late * unit - v
    obj = objectives(data, False)
    targets = {
        "paired": obj["paired"],
        "quiet": (late - 1.0) * v,
        "teacher": exact,
        "hybrid": late * obj["paired"] + (late - 1.0) * v,
        "push": late * obj["paired-push"] + (late - 1.0) * v,
    }
    system = Linearized(data)
    system.labels = list(targets)
    system.target = torch.stack([k.flatten() for k in targets.values()], dim=1)
    assert torch.isfinite(system.target).all()
    answers, report = system.solve()
    return answers, report


@torch.no_grad()
def teacher(rt, net, network, cache, groups, steps):
    truth = []
    for item in rows(rt, cache, groups, steps):
        group, step, forward, n, p = item
        if step >= 3:
            with network.scaled(WAIT_THREE.weights()[step]):
                p = forward()
        truth.append((group, step, forward, n, p))
    return truth


def probe(session, sample):
    group, step, predict, n, p = sample
    sizes = []

    def observe():
        x = predict()
        size = (x.detach().float() - n.float()).norm()
        wish = (p.float() - n.float()).norm()
        sizes.append(wish / torch.maximum(size, 0.01 * wish).clamp_min(1e-12))
        return x

    session.probe(observe, n, p, group=group, position=step / 10)
    assert len(sizes) == 1
    return sizes[0]


def fit(args, rt, task):
    raw, meta, path = assets(args, task)
    cache = TargetCache(path, verify=True)
    assert cache.index["identity"]["split"] == "train" and len(cache) == 160
    assert check_native_cache(
        rt,
        cache,
        {
            "model_identity": rt.identity,
            "cache_fingerprint": meta["cache"],
            "response_shape": list(cache[0]["positive"].shape),
        },
    )
    base, copy = parent(args, task, raw)
    folder = args.out / task
    folder.mkdir(parents=True, exist_ok=False)
    steps = [0, 2, 3, 5, 8]
    records = {}
    files = {}
    with attach(rt, raw, meta) as (net, network):
        net.requires_grad_(False)
        tic = monotonic()
        samples = teacher(rt, net, network, cache, range(6), steps)
        reserved = teacher(rt, net, network, cache, range(6, 8), steps)
        net.load_state_dict(load_file(base, device="cuda:0"), strict=True)
        assert compare(net, copy)["different"] == 0
        torch.cuda.synchronize()
        timings = {"prep_seconds": monotonic() - tic}
        session = Surgery(net)
        ratios = []
        with network.scaled(1.0):
            for i, item in enumerate(samples):
                ratios.append(probe(session, item))
                if i % 5 == 4:
                    print(task, "probed", i + 1, monotonic() - tic)
        assert not any(p.grad is not None for p in rt.transformer.parameters())
        answers, report = solve(session, ratios)
        torch.cuda.synchronize()
        timings.update(
            total_seconds=monotonic() - tic,
            max_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        dump(
            folder / "fit.json",
            {
                "timings": timings,
                "system": report,
                "steps": steps,
                "calibrate": list(range(6)),
                "hold": [6, 7],
            },
        )
        records["baked"] = check(rt, network, reserved)
        for label in args.arms:
            arm = "polish-" + label
            session.apply(answers[label])
            file = folder / arm / "trial-256.safetensors"
            provenance = {
                "task": task,
                "source": sha(raw),
                "cache": meta["cache"],
                "method": arm,
                "step": 256,
                "parent": sha(base),
            }
            data = packet(rt, net, raw, file, provenance)
            data.update(check(rt, network, reserved))
            print(task, label, data["first_three"][-1], data["last_seven"])
            files[arm] = str(file)
            records[arm] = data
        session.restore()
        assert compare(net, base)["different"] == 0
        dump(folder / "checks.json", records)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--baked", type=Path, required=True)
    parser.add_argument(
        "--arms", nargs="+", default=["paired", "teacher", "quiet", "hybrid", "push"]
    )
    args = parser.parse_args()
    with runtime(args.model) as rt:
        paths = {k: fit(args, rt, k) for k in args.tasks}
    dump(args.out / "roots.json", paths)
    dump(
        args.out / "methods.json",
        [{"name": k, "parent": k} for k in paths[args.tasks[0]]],
    )


if __name__ == "__main__":
    main()
