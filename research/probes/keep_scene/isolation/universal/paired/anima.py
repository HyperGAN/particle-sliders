"""Replay other training conditions at the same Anima states and fit a normal slider.

Use capture for the reusable frozen measurements. Fit starts a fresh copy of
the original training game with revised paired targets, no sampler changes.
Never train from an altered source cache or write a release-format checkpoint.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from research.probes.keep_scene.isolation import train
from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.universal.paired.cross import Rule, correction

GPU = "cuda:0"
OFFSETS = (3, 5, 1, 7, 2, 6, 4)
FIELDS = ("latent", "neutral", "positive")


def write(path, value):
    data = json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def signature(cache, offset, scene):
    return {
        "format": "crossed-training-conditions-v1",
        "cache": cache.index["fingerprint"],
        "scene": str(scene),
        "other": str((scene + offset) % 8),
        "offset": str(offset),
    }


def block(folder, offset, scene):
    return folder / f"cross-{offset}-{scene}.safetensors"


def check_cache(rt, cache):
    identity = cache.index["identity"]
    assert (
        identity["split"] == "train"
        and identity["model"] == rt.identity
        and identity["layout"] == "vibe/winning-prompt-v1"
        and identity["field_recipe"].get("edit_scale", 1.0) == 1.0
        and len(cache.index["shards"]) == 8
        and len(cache) == 160
    )
    assert len({s["row"] for s in cache.index["shards"]}) == 8
    rows = [cache[i] for i in range(len(cache))]
    for i, r in enumerate(rows):
        assert r["position"] == i % 10
        assert r["trajectory"] == ("neutral" if i % 20 < 10 else "positive")
        assert r["row"]["id"] == cache.index["shards"][i // 20]["row"]
    return rows


@torch.no_grad()
def source(rows):
    parts = {f: torch.cat([r[f].to(GPU) for r in rows]).squeeze(2) for f in FIELDS}
    parts["timestep"] = torch.tensor([r["timestep"] for r in rows], device=GPU)
    for f in FIELDS:
        assert parts[f].is_cuda and parts[f].shape == (160, 16, 64, 64)
        assert torch.equal(parts[f][0::20], parts[f][10::20])
    return parts


@torch.no_grad()
def capture(rt, cache, rows, folder, controls):
    """Each extra control replaces the prompt pair, keeping x, t, model and CFG fixed."""
    assert not rt.mixer.adapters
    folder.mkdir(parents=True, exist_ok=True)
    embeddings = []
    for shard in cache.index["shards"]:
        data = cache.shards[shard["path"]]
        embeddings.append(
            (data["embedding"].to(GPU), data["positive_embedding"].to(GPU))
        )
    calls = checks = 0
    started = monotonic()
    with rt.mixer.scales({}):
        for idx in (0, 159):
            r = rows[idx]
            for key, embed in zip(
                ("neutral", "positive"), embeddings[idx // 20], strict=True
            ):
                observed = rt.predict(r["latent"].to(GPU), r["timestep"], embed)
                assert torch.equal(observed, r[key].to(GPU)), (idx, key)
                checks += 1
        for offset in OFFSETS[:controls]:
            for i in range(8):
                path = block(folder, offset, i)
                if path.exists():
                    continue
                other = (i + offset) % 8
                assert other != i
                results = []
                before = monotonic()
                for j in range(20):
                    if j == 10:  # same state at the start of either trajectory
                        results.append(results[0])
                        continue
                    r = rows[20 * i + j]
                    x = r["latent"].to(GPU)
                    results.append(
                        torch.cat(
                            [rt.predict(x, r["timestep"], e) for e in embeddings[other]]
                        ).squeeze(2)
                    )
                    calls += 2
                values = torch.stack(results)
                assert values.shape == (20, 2, 16, 64, 64)
                assert values.is_cuda and torch.isfinite(values).all()
                tmp = path.with_suffix(".tmp")
                meta = signature(cache, offset, i)
                save_file({"responses": values.contiguous()}, tmp, metadata=meta)
                assert torch.equal(values, load_file(tmp, device=GPU)["responses"])
                tmp.replace(path)
                print(
                    folder.name,
                    "paired",
                    i,
                    other,
                    calls,
                    round(monotonic() - before, 3),
                )
    return {
        "new_controls": calls,
        "new_parity": checks,
        "all_control_predictions": 304 * controls,
        "capture_seconds": monotonic() - started,
    }


def crossed(cache, folder, controls):
    packets, hashes = [], {}
    for offset in OFFSETS[:controls]:
        data = []
        for i in range(8):
            path = block(folder, offset, i)
            hashes[path.name] = sha(path)
            with safe_open(path, framework="pt") as reader:
                assert reader.metadata() == signature(cache, offset, i)
            z = load_file(path, device=GPU)["responses"]
            assert z.shape == (20, 2, 16, 64, 64) and torch.isfinite(z).all()
            data.append(z)
        packets.append(torch.cat(data, 0))
    return packets, hashes


def tokens(x):
    return x.flatten(2).mT


def correction_field(base, packets, rule):
    n = tokens(base["neutral"])
    p = tokens(base["positive"])
    changes = [
        correction(n, p, tokens(z[:, 0]), tokens(z[:, 1]), rule) for z in packets
    ]
    return torch.stack(changes).mean(0).mT.reshape_as(base["positive"])


def dot(x, y):
    return (x * y).flatten(1).sum(1)


def ratio(x, y):
    return x / y.clamp_min(1e-12)


def cos(x, y):
    return ratio(dot(x, y), (dot(x, x) * dot(y, y)).sqrt())


def describe(values):
    summary = {}
    for key, value in values.items():
        assert value.shape == (160,) and torch.isfinite(value).all()
        summary[key] = {
            "mean": float(value.mean()),
            "by_position": value.view(16, 10).mean(0).tolist(),
            "by_scene": value.view(8, 20).mean(1).tolist(),
        }
    return summary


@torch.no_grad()
def diagnostics(base, packets, rules):
    n, p = base["neutral"], base["positive"]
    d = p - n
    shared = []
    for z in packets:
        a, b = n - z[:, 0], p - z[:, 1]
        e = z[:, 1] - z[:, 0]
        shared.append(
            {
                "neutral_vs_positive_context_cos": cos(a, b),
                "context_projection": ratio(dot(a, b), dot(a, a)),
                "context_rms_ratio": ratio(dot(b, b), dot(a, a)).sqrt(),
                "effect_vs_other_cos": cos(d, e),
                "effect_vs_context_cos": cos(d, a),
            }
        )
    stats = describe(
        {k: torch.stack([v[k] for v in shared]).mean(0) for k in shared[0]}
    )
    proposals = {}
    for name, rule in rules.items():
        move = correction_field(base, packets, rule)
        y = d + move
        summary = describe(
            {
                "projection_on_original": ratio(dot(y, d), dot(d, d)),
                "correction_fraction": ratio(dot(move, move), dot(d, d)).sqrt(),
                "rms_ratio": ratio(dot(y, y), dot(d, d)).sqrt(),
                "cos_original": cos(d, y),
            }
        )
        if name == "stock":
            assert torch.count_nonzero(move) == 0
        proposals[name] = {"rule": asdict(rule), "responses": summary}
        print(name, {k: round(v["mean"], 4) for k, v in summary.items()})
    return {"contexts": stats, "proposals": proposals}


def fit(a, rt, task, base, packets, hashes, rule):
    revised = base["positive"] + correction_field(base, packets, rule)
    assert torch.isfinite(revised).all()
    assert not torch.equal(revised, base["positive"])
    field = {
        "method": "crossed-training-conditions-v1",
        "controls": a.controls,
        "tag": a.rule,
        "rule": asdict(rule),
        "offsets": OFFSETS[: a.controls],
        "hashes": hashes,
        "source": sha(Path(__file__)),
        "implementation": sha(Path(__file__).with_name("cross.py")),
    }
    i = 0

    def target(x, t, n, p, request):
        """Scoped callback after native admission. Validate every source row."""
        nonlocal i
        assert request == field
        for key, data in zip(FIELDS, (x, n, p), strict=True):
            assert torch.equal(data, base[key][i : i + 1])
        assert torch.equal(
            t, base["timestep"][i] / rt.pipe.scheduler.config.num_train_timesteps
        )
        i += 1
        return revised[i - 1 : i]

    # The unchanged trial function performs the native admission, batch/control
    # setup, update loop, shape and checkpoint reload checks. Only research
    # field_target is rebound, only while the caller owns a single experiment.
    with patch.object(train, "field_target", target):
        train.trial(a, rt, task, a.name, {"field": field})
    assert i == 160


def panel_files(a):
    final = a.stops[-1]
    roots = {
        task: {
            a.name: str(
                (a.out / task / a.name / f"trial-{final}.safetensors").resolve(
                    strict=True
                )
            )
        }
        for task in a.tasks
    }
    variants = [
        {
            "name": a.name if gain == 1.0 else f"{a.name}-x{round(gain * 100)}",
            "parent": a.name,
            "gain": gain,
        }
        for gain in (1.0, 0.85, 1.15)
    ]
    write(a.out / "paired-roots.json", roots)
    write(a.out / "paired.json", variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "inspect", "fit"))
    arguments(parser)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument(
        "--rule",
        choices=("selected", "axis", "radial", "pair-average-capped"),
        default="selected",
    )
    parser.add_argument("--controls", type=int, choices=(1, 2, 3, 7), default=1)
    parser.add_argument("--name", default="paired")
    parser.add_argument("--fields", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--stops", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    assert a.name.isidentifier() and a.name not in ("off", "raw")
    assert a.stops == sorted(set(a.stops)) and 0 < a.stops[0] <= a.stops[-1] <= 256
    if a.mode == "capture":
        assert a.fields is None
        a.fields = a.out
    else:
        assert a.fields is not None and not a.smoke
    rules = {k: Rule(**v) for k, v in json.loads(a.rules.read_text()).items()}
    a.out.mkdir(parents=True, exist_ok=True)
    print("verified", train.verify_joint_core())
    with runtime(a.model) as rt:
        for task in a.tasks:
            _, meta, path = assets(a, task)
            assert meta["model"] == rt.identity
            cache = TargetCache(path, verify=True, max_shards=8)
            rows = check_cache(rt, cache)
            base = source(rows)
            folder = a.fields / task
            info = {}
            if a.mode == "capture":
                info = capture(rt, cache, rows, folder, a.controls)
            packets, hashes = crossed(cache, folder, a.controls)
            if a.mode == "fit":
                original = json.loads((folder / "summary.json").read_text())
                assert original["cache"] == meta["cache"]
                assert all(original["hashes"][k] == v for k, v in hashes.items())
                fit(a, rt, task, base, packets, hashes, rules[a.rule])
            else:
                result = diagnostics(base, packets, rules)
                summary = {
                    "task": task,
                    "cache": meta["cache"],
                    "controls": a.controls,
                    "hashes": hashes,
                    "device": torch.cuda.get_device_name(),
                    **info,
                    **result,
                }
                report = a.out / task / "summary.json"
                report.parent.mkdir(parents=True, exist_ok=True)
                write(report, summary)
                if a.smoke:
                    smoke = argparse.Namespace(
                        **{**vars(a), "out": a.out / "smoke", "stops": [2]}
                    )
                    fit(smoke, rt, task, base, packets, hashes, rules[a.rule])
            del base, packets
    if a.mode == "fit":
        panel_files(a)


if __name__ == "__main__":
    main()
