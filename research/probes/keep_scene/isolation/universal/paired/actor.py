"""Post-training version. Restore contrast lost by the actual loaded slider.

Each target pair leaves its original mean unchanged and restores a portion of
its contrast with equal and opposite corrections. The optimizer sees only
training prompts and the standard, time-invariant slider. All four frozen
responses are computed at one original training state. No images are scored.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file, save_file

from research.probes.keep_scene.isolation.distill import make_optimizer
from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.train import save
from research.probes.keep_scene.isolation.universal.paired.anima import (
    GPU,
    check_cache,
    cos,
    crossed,
    dot,
    panel_files,
    ratio,
    source,
    tokens,
    write,
)
from research.probes.keep_scene.isolation.universal.paired.cheap import (
    CONTEXT,
    SCENE_CYCLE,
)
from research.probes.keep_scene.isolation.universal.paired.cross import Rule, correction

# Directed edges 0-3-6-1-4-7 for training and 2-5 for validation.
# The two crossing edges participate in description only.
TRAIN = SCENE_CYCLE[:5]
VAL = SCENE_CYCLE[6]
assert not set(SCENE_CYCLE[:6]).intersection({VAL, (VAL + CONTEXT) % 8})


def stats(neutral, positive, change):
    n, alt = neutral.unbind(1)
    p, other = positive.unbind(1)
    c, b = n - alt, p - other
    d = p - n
    move = change[:, 0]
    values = {
        "retained_contrast": ratio(dot(c, b), dot(c, c)),
        "contrast_cos": cos(c, b),
        "edit_agreement": cos(d, other - alt),
        "corrected_contrast": ratio(dot(c, b + 2 * move), dot(c, c)),
        "correction_fraction": ratio(dot(move, move), dot(d, d)).sqrt(),
        "projection_on_original": ratio(dot(d + move, d), dot(d, d)),
    }
    return {
        k: {"mean": float(x.mean()), "by_position": x.view(-1, 10).mean(0).tolist()}
        for k, x in values.items()
    }


def symmetric(neutral, positive, rule):
    ab = []
    for i in (0, 1):
        v = correction(
            tokens(neutral[:, i]),
            tokens(positive[:, i]),
            tokens(neutral[:, 1 - i]),
            tokens(positive[:, 1 - i]),
            rule,
        )
        ab.append(v.mT.reshape_as(neutral[:, i]))
    move = 0.5 * (ab[0] - ab[1])
    d = positive - neutral
    size = torch.minimum(dot(d[:, 0], d[:, 0]), dot(d[:, 1], d[:, 1]))
    weight = (rule.cap * ratio(size, dot(move, move)).sqrt()).clamp_max(1.0)
    move = move * weight[:, None, None, None]
    change = torch.stack((move, -move), 1)
    assert torch.equal(change.sum(1), torch.zeros_like(move))
    return change


def predict(rt, x, t, embeds, j, side):
    e = (j // 10 + side * CONTEXT) % 8
    return rt.predict(x[j : j + 1].unsqueeze(2), t[j], embeds[e]).squeeze(2)


@torch.no_grad()
def observe(rt, network, data, ids):
    with network.scaled(1.0):
        return torch.stack(
            [torch.cat([predict(rt, *data, j, side) for side in (0, 1)]) for j in ids]
        )


@torch.no_grad()
def validation(rt, network, data, neutral, actor, change):
    held = slice(VAL * 10, VAL * 10 + 10)
    actual = observe(rt, network, data, range(held.start, held.stop))
    n, p, move = neutral[held], actor[held], change[held]
    error = actual - p
    scale = dot(p - n, p - n).clamp_min(1e-10)
    normalized = lambda a, b: (dot(a, b) / scale).mean()
    energy = normalized(move, move).clamp_min(1e-10)
    mean_shift = error.mean(1)
    return {
        "relative_error": float(normalized(error - move, error - move) / energy),
        "correction_recovered": float(normalized(error, move) / energy),
        "mean_prompt_shift_in_effect_units": float(
            (2 * normalized(mean_shift, mean_shift)).sqrt()
        ),
        "effect_projection": float(normalized(actual - n, p - n)),
        "contrast": stats(n, actual, torch.zeros_like(actual))["retained_contrast"],
    }


def optimize(a, rt, net, network, data, neutral, actor, move, info, folder):
    # One backward for each member of the pair. Preserve the counterfactual
    # symmetry during optimization even when the prompt lengths differ.
    target = actor + move
    opt = make_optimizer(net, a.lr, a.scope)
    generator = torch.Generator(device=GPU).manual_seed(159)
    ids = [10 * scene + i for scene in TRAIN for i in range(10)]
    norm = (actor - neutral).square().flatten(1).mean(1)
    order, losses, runs = [], [], []
    start = monotonic()
    for step in range(1, a.stops[-1] + 1):
        if not order:
            order = torch.randperm(len(ids), generator=generator, device=GPU).tolist()
        j = ids[order.pop()]
        opt.zero_grad(set_to_none=True)
        total = 0.0
        with network.scaled(1.0):
            for k in (0, 1):
                y = predict(rt, *data, j, k)
                err = (
                    0.5
                    * (y - target[j : j + 1, k]).square().mean()
                    / norm[j].clamp_min(1e-8)
                )
                assert torch.isfinite(err)
                err.backward()
                total += float(err.detach())
        assert not any(p.grad is not None for p in rt.transformer.parameters())
        opt.step()
        losses.append(total)
        if step == 1 or step % 10 == 0:
            print(info["task"], step, round(monotonic() - start, 2), round(total, 5))
        if step in a.stops:
            held = validation(rt, network, data, neutral, actor, move)
            print(info["task"], "held", step, held)
            result = {
                **info,
                "step": step,
                "elapsed": monotonic() - start,
                "validation": held,
            }
            runs.append(save(net, folder, result))
            write(folder / "training.json", {"history": runs, "losses": losses})


def run(a, rt, task, rule):
    raw, meta, path = assets(a, task)
    cache = TargetCache(path, verify=True, max_shards=8)
    rows = check_cache(rt, cache)
    inputs = source(rows)
    fields, hashes = crossed(cache, a.fields / task, 1)
    original = json.loads((a.fields / task / "summary.json").read_text())
    assert original["cache"] == meta["cache"]
    assert all(original["hashes"][k] == v for k, v in hashes.items())
    use = torch.arange(160, device=GPU).view(8, 20)[:, :10].flatten()
    neutral = torch.stack((inputs["neutral"][use], fields[0][use, 0]), 1)
    teacher = torch.stack((inputs["positive"][use], fields[0][use, 1]), 1)
    data = (
        inputs["latent"][use],
        inputs["timestep"][use],
        [r["embedding"].to(GPU) for r in rows[::20]],
    )
    info = {
        "method": "paired-post",
        "task": task,
        "source": sha(raw),
        "cache": meta["cache"],
        "fields": hashes,
        "rule": asdict(rule),
        "script": sha(Path(__file__)),
        "implementation": sha(Path(__file__).with_name("cross.py")),
        "train": TRAIN,
        "held": VAL,
        "offset": CONTEXT,
    }
    folder = a.out / task / a.name
    folder.mkdir(parents=True, exist_ok=False)
    with attach(rt, raw, meta) as (net, network):
        if a.actor:
            path = a.actor / task / "fields.safetensors"
            report = json.loads((path.parent / "summary.json").read_text())
            assert report["actor"] == sha(path)
            assert all(
                info[k] == report[k] for k in ("source", "cache", "fields", "offset")
            )
            actor = load_file(path, device=GPU)["responses"]
            assert torch.equal(actor[[0, 79]], observe(rt, network, data, [0, 79]))
            info["actor"] = report["actor"]
        else:
            start = monotonic()
            actor = observe(rt, network, data, range(80))
            assert actor.shape == neutral.shape and torch.isfinite(actor).all()
            torch.cuda.synchronize()
            info["calibration_seconds"] = monotonic() - start
            path = folder.parent / "fields.safetensors"
            assert not path.exists()
            save_file({"responses": actor}, path, metadata={"source": sha(raw)})
            assert torch.equal(load_file(path, device=GPU)["responses"], actor)
            info["actor"] = sha(path)
        move = symmetric(neutral, actor, rule)
        target = symmetric(neutral, teacher, rule)
        info.update(
            trained=stats(neutral, actor, move),
            teacher=stats(neutral, teacher, target),
            correction_agreement=float(cos(move, target).mean()),
            trained_vs_teacher_cos=float(
                cos(actor - neutral, teacher - neutral).mean()
            ),
        )
        write(folder.parent / "summary.json", info)
        for label in ("teacher", "trained"):
            print(task, label, {k: round(v["mean"], 3) for k, v in info[label].items()})
        print(task, "correction agreement", round(info["correction_agreement"], 4))
        if not a.probe:
            assert move.abs().max() > 0
            info.update(scope=a.scope, lr=a.lr, gain=a.gain)
            optimize(
                a, rt, net, network, data, neutral, actor, move * a.gain, info, folder
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--rule", default="selected")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--stops", nargs="+", type=int, default=[25, 50])
    parser.add_argument("--scope", choices=("up", "both"), default="up")
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--name", default="pairedpost")
    a = parser.parse_args()
    assert a.name.isidentifier() and a.name not in ("off", "raw")
    assert 0 < a.lr <= 0.05 and 0 < a.gain <= 2
    assert a.stops == sorted(set(a.stops)) and 0 < a.stops[0] <= a.stops[-1] <= 200
    rule = Rule(**json.loads(a.rules.read_text())[a.rule])
    a.out.mkdir(parents=True, exist_ok=False)
    with runtime(a.model) as rt:
        for task in a.tasks:
            run(a, rt, task, rule)
    if not a.probe:
        panel_files(a)


if __name__ == "__main__":
    main()
