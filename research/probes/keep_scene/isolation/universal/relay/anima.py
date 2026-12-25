"""Transfer response from time-invariant inputs to existing conditional branches.

The base model and every learned switch stay frozen. This is a separate
research calibration. Only the ordinary adapter tensor shapes are retained.
"""

import json
import time
from argparse import ArgumentParser
from pathlib import Path

import torch
from lumen_studio.study.training import check_native_cache
from safetensors.torch import load_file

from research.probes.keep_scene.isolation.distill import evaluate, start_from, teachers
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


def write(path, value):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False))
    tmp.replace(path)


def recipe(toy, key):
    setting = toy["winner"]
    if key == "fit":
        return setting[0], setting[1]
    if key == "mute":
        return 0.0, 1.0
    if key == "open":
        return 1.0, 1.0
    if key == "late":
        return 0.0, 0.0
    raise KeyError(key)


def configure(net, scale, lr, adjust_down):
    """Separate fixed switching logic from the affine response in the same MLP."""
    verify_names(net.names)
    net.requires_grad_(False)
    invariant = []
    up = []
    down = []
    anchors = []
    with torch.no_grad():
        for i, branch in enumerate(net.branches):
            # Earlier calibration independently measured these 56 inputs
            # across the whole trajectory, using the same text embeddings.
            if i % 8 in (5, 6):
                assert torch.count_nonzero(branch.down.weight[-1]) == 0
                branch.up.weight.mul_(scale)
                invariant.append(branch)
            else:
                up.append(branch.up.weight.requires_grad_(True))
                if adjust_down:
                    down.append(branch.down.weight.requires_grad_(True))
                    anchors.append(branch.down.weight[-1].clone())

    def magnitude(items):
        return float(
            torch.stack([x.detach().square().mean() for x in items]).mean().sqrt()
        )

    groups = [{"params": up, "lr": magnitude(up) * lr}]
    if adjust_down:
        groups.append({"params": down, "lr": magnitude(down) * lr * 0.33})
    opt = torch.optim.AdamW(groups, weight_decay=0.0, foreach=True)

    def update():
        # The last input coordinate predicts phase. Fitting may only change
        # the other rows. No separately stored projection is needed at use.
        for d in down:
            d.grad[-1].zero_()
        opt.step()

    def check():
        if adjust_down:
            assert torch.stack(
                [(w[-1] == h).all() for w, h in zip(down, anchors, strict=True)]
            ).all()
        assert all(b.up.weight.grad is None for b in invariant)

    return opt, update, check


def fit(args, rt, task, toy):
    raw, meta, path = assets(args, task)
    cache = TargetCache(path, verify=True)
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
    parent = args.warm / task
    evidence = json.loads((parent / "evidence.json").read_text())
    assert evidence["stable_active"] == 448 and evidence["max_input_difference"] == 0
    with attach(rt, raw, meta) as (net, network):
        first = time.monotonic()
        data = teachers(rt, net, network, cache, WAIT_THREE, args.path)
        assert len(data) == 80
        train, val = data[:70], data[70:]
        prepared = time.monotonic() - first
        results = {}
        used = {}
        for arm in args.arms:
            keep, price = recipe(toy, arm)
            if (keep, price) in used:
                print(task, arm, "same settings as", used[(keep, price)])
                continue
            used[(keep, price)] = arm
            folder = args.out / task / arm
            folder.mkdir(exist_ok=False, parents=True)
            weight = parent / "learn-high" / "trial-256.safetensors"
            parent_meta = start_from(net, task, raw, weight)
            for p in net.parameters():
                p.grad = None
            opt, step, check = configure(net, keep, args.lr, not args.up_only)
            order = []
            generator = torch.Generator(device=rt.device).manual_seed(511)
            spec = {
                "task": task,
                "method": "relay",
                "variant": arm,
                "source": sha(raw),
                "cache": meta["cache"],
                "toy": sha(args.toy),
                "init": parent_meta,
                "constant_gain": keep,
                "early_loss_weight": price,
                "lr": args.lr,
                "up_only": args.up_only,
                "train_ids": list(range(7)),
                "hold": [7],
                "teacher_seconds": prepared,
                "teacher": list(WAIT_THREE.weights()),
                "path": args.path,
            }
            print(task, arm, keep, price)
            start = time.monotonic()
            events = []
            losses = []
            for i in range(1 + args.stops[-1]):
                if i:
                    if not order:
                        order = torch.randperm(
                            len(train), generator=generator, device=rt.device
                        ).tolist()
                    r = train[order.pop()]
                    opt.zero_grad(set_to_none=True)
                    scale = price if r.step < 3 else 1.0
                    if scale:
                        with network.scaled(1.0):
                            loss = (
                                rt.predict(r.x, r.t, r.embed) - r.goal
                            ).square().mean() / r.norm
                            (scale * loss).backward()
                        assert torch.isfinite(loss)
                        step()
                        losses.append(float(loss.detach()))
                    else:
                        losses.append(None)
                    if i == 1 or i % 20 == 0:
                        print(
                            task, arm, i, round(time.monotonic() - start, 2), losses[-1]
                        )
                if i not in args.stops:
                    continue
                check()
                assert all(p.grad is None for p in rt.transformer.parameters())
                field = evaluate(rt, network, val)
                event = save(
                    net,
                    folder,
                    dict(**spec, step=i, elapsed=time.monotonic() - start, field=field),
                )
                key = f"relay-{arm}-{i}"
                out = folder / f"trial-{i}.safetensors"
                disk = load_file(out, device=str(rt.device))
                assert all(torch.equal(disk[k], v) for k, v in net.state_dict().items())
                del disk
                events.append(event)
                print(
                    task,
                    key,
                    round(field["normalized"], 4),
                    round(field["late_gain"], 4),
                )
                results[key] = str(out.resolve())
                write(folder / "fit.json", {"events": events, "losses": losses})
    return results


def main():
    p = ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--toy", type=Path, required=True)
    p.add_argument("--warm", type=Path, required=True)
    p.add_argument(
        "--arms",
        nargs="+",
        choices=["fit", "open", "mute", "late"],
        default=["fit", "mute"],
    )
    p.add_argument("--path", choices=["neutral", "on-policy"], default="on-policy")
    p.add_argument("--stops", type=int, nargs="+", default=[0, 70, 140])
    p.add_argument("--lr", type=float, default=0.024)
    p.add_argument("--up-only", action="store_true")
    a = p.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1 and 0 < a.lr < 1
    assert sorted(set(a.stops)) == a.stops and a.stops[0] >= 0
    assert a.out != a.warm
    toy = json.loads(a.toy.read_text())
    roots = {}
    with runtime(a.model) as rt:
        for task in a.tasks:
            roots[task] = fit(a, rt, task, toy)
    keys = list(next(iter(roots.values())))
    assert all(list(x) == keys for x in roots.values())
    write(a.out / "roots.json", roots)
    write(a.out / "methods.json", [{"name": k, "parent": k} for k in keys])


if __name__ == "__main__":
    main()
