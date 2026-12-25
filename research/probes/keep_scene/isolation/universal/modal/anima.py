"""Fit orthogonal changes of up weights to paired Anima hidden responses.

Calibration reads the training history alone. The resulting plain sliders
reload with the original product loader and use an unchanged scalar dial.
"""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from time import monotonic

import torch

from research.probes.keep_scene.isolation.edit import verify_names
from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.train import compare
from research.probes.keep_scene.isolation.universal.modal.grouped import (
    PRIORS,
    controls,
    search,
)
from research.probes.keep_scene.isolation.universal.surgery.anima import packet

NAMES = ("rotate", "rotate-cv", "rotate-soft", "rotate-strong", "rotate-latent")


def dump(path, value):
    path.write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n")


class Capture:
    """Observe the frozen projection before the normal additive hook runs."""

    def __init__(self, rt, net, samples):
        verify_names(net.names)
        modules = dict(rt.transformer.named_modules())
        self.layers = [modules[k] for k in net.names]
        self.branches = list(net.branches)
        self.pooled = [
            name.endswith(("attn2.to_k", "attn2.to_v")) for name in net.names
        ]
        if sum(self.pooled) != 56:
            raise ValueError(
                "Expected one text key/value pair per cross-attention layer"
            )
        self.z = [[] for _ in self.layers]
        self.residual = [[] for _ in self.layers]
        self.samples = samples
        self.indices = {}
        self.reference = {}
        self.slot = 0
        self.positive = False
        self.first = False
        self.seen = [0] * len(self.layers)

    def sample(self, j, x):
        if not x.is_cuda:
            raise RuntimeError("Need CUDA activations")
        tokens = x.reshape(-1, x.size(-1))
        if self.pooled[j]:
            # Cue words can move or split other words. Only compare whole-text
            # means. The up map is linear, so its mean equals U times the mean.
            return tokens.mean(0, keepdim=True, dtype=torch.float32)
        length = len(tokens)
        if self.samples > length:
            raise ValueError("Fewer image positions than requested")
        key = self.slot, length
        if key not in self.indices:
            grid = torch.arange(self.samples, device=x.device)
            self.indices[key] = (
                (grid * length) // self.samples + 53 * self.slot
            ) % length
        return tokens.index_select(0, self.indices[key]).float()

    def projection(self, j):
        def track(_, inputs, output):
            self.seen[j] += 1
            if self.pooled[j] and not self.first:
                return
            y = self.sample(j, output)
            if self.positive:
                if j in self.reference:
                    raise RuntimeError("Repeated teacher projection")
                self.reference[j] = y
                return
            ref = self.reference.pop(j)
            if y.shape != ref.shape:
                raise RuntimeError(
                    "Positive and adapted token positions are not aligned"
                )
            self.residual[j].append(ref - y)

        return track

    def feature(self, j):
        def track(_, inputs):
            if self.positive:
                raise RuntimeError("Positive pass must be adapter-free")
            if self.first or not self.pooled[j]:
                self.z[j].append(self.sample(j, inputs[0]))

        return track

    @torch.no_grad()
    def collect(self, rt, network, cache, steps):
        with ExitStack() as stack:
            for j, (layer, branch) in enumerate(
                zip(self.layers, self.branches, strict=True)
            ):
                stack.callback(
                    layer.register_forward_hook(self.projection(j), prepend=True).remove
                )
                stack.callback(
                    branch.up.register_forward_pre_hook(self.feature(j)).remove
                )
            for i, shard in enumerate(cache.index["shards"]):
                first = cache[i * 20]
                data = cache.shards[shard["path"]]
                explicit = data["positive_embedding"].to(rt.device)
                neutral = first["embedding"].to(rt.device)
                for j, step in enumerate(steps):
                    row = cache[i * 20 + step]
                    if row["trajectory"] != "neutral" or row["position"] != step:
                        raise RuntimeError("Expected a documented training trajectory")
                    x, t = row["latent"].to(rt.device), row["timestep"]
                    self.positive, self.first = True, j == 0
                    with network.scaled(0):
                        prediction = rt.predict(x, t, explicit)
                    if not torch.equal(prediction, row["positive"].to(rt.device)):
                        raise RuntimeError("Mismatched frozen teacher")
                    self.positive = False
                    with network.scaled(1):
                        ordinary = rt.predict(x, t, neutral)
                    if not torch.isfinite(ordinary).all() or self.reference:
                        raise RuntimeError("Incomplete ordinary prediction")
                    self.slot += 1
        for j, pooled in enumerate(self.pooled):
            expected = self.slot // len(steps) if pooled else self.slot
            if (
                self.seen[j] != 2 * self.slot
                or len(self.residual[j]) != expected
                or len(self.z[j]) != expected
            ):
                raise RuntimeError("Missing branch call")

    def batches(self, chunk=8):
        groups = defaultdict(list)
        for j, branch in enumerate(self.branches):
            groups[(self.pooled[j], branch.up.weight.shape)].append(j)
        for (pooled, _), group in groups.items():
            for k in range(0, len(group), chunk):
                ids = group[k : k + chunk]
                z = torch.stack([torch.cat(self.z[j]) for j in ids])
                target = torch.stack([torch.cat(self.residual[j]) for j in ids])
                w = torch.stack([self.branches[j].up.weight for j in ids])
                yield ids, pooled, w, z, target


def report(stats):
    cv = torch.cat([s["cv"] for s in stats])
    gram = torch.cat([s["gram_relative"] for s in stats])
    chosen = torch.cat([s["choice"] for s in stats])
    cosine = torch.cat([s["up_cosine"] for s in stats])
    counts = (chosen[:, None] == torch.arange(cv.size(1), device=cv.device)).sum(0)
    return {
        "projections": len(chosen),
        "priors": ["ordinary", *PRIORS],
        "cv_aligned_cosine": cv.mean(0).tolist(),
        "cv_selection_counts": counts.tolist(),
        "up_cosine": cosine.mean(0).tolist(),
        "max_relative_gram_error": gram.max().item(),
    }


@torch.no_grad()
def solve(data):
    stats = defaultdict(list)
    candidates = {name: [None] * len(data.branches) for name in NAMES}
    for ids, pooled, w, z, target in data.batches():
        results, checks = search(w, z, target)
        stats["pooled_text" if pooled else "latent"].append(checks)
        results["rotate-latent"] = w if pooled else results["rotate"]
        for name, values in results.items():
            for j, value in zip(ids, values, strict=True):
                candidates[name][j] = value
    return candidates, {key: report(v) for key, v in stats.items()}


@torch.no_grad()
def fit(a, rt, task):
    raw, meta, path = assets(a, task)
    cache = TargetCache(path, verify=True)
    if (
        len(cache) != 160
        or cache.index["fingerprint"] != meta["cache"]
        or cache.index["identity"]["split"] != "train"
        or cache.index["identity"]["layout"] != "vibe/winning-prompt-v1"
        or len(cache.index["shards"]) != 8
        or len({s["row"] for s in cache.index["shards"]}) != 8
    ):
        raise ValueError("Expected the eight 10-step paired training contexts")
    folder = a.out / task
    folder.mkdir(parents=True, exist_ok=False)
    paths = {}
    with attach(rt, raw, meta) as (net, network):
        net.requires_grad_(False)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        data = Capture(rt, net, a.samples)
        data.collect(rt, network, cache, a.positions)
        torch.cuda.synchronize()
        capture_s = monotonic() - start
        print(task, "captured", data.slot, "paired states in", round(capture_s, 2))
        candidates, diagnostics = solve(data)
        torch.cuda.synchronize()
        total_s = monotonic() - start
        overview = {
            "task": task,
            "source": sha(raw),
            "cache": meta["cache"],
            "step": 256,
            "states": data.slot,
            "sampled_positions": a.positions,
            "sampled_tokens": a.samples,
            "verified_positive": True,
            "capture_seconds": capture_s,
            "calibration_seconds_all_variants": total_s,
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            "checks": diagnostics,
        }
        dump(folder / "checks.json", overview)
        print(task, "fit complete", round(total_s, 2), diagnostics)
        original = [b.up.weight.clone() for b in net.branches]
        for name in a.variants:
            for b, value in zip(net.branches, candidates[name], strict=True):
                b.up.weight.copy_(value)
            provenance = {**overview, "method": "orthogonal-up-alignment", "name": name}
            dest = folder / name / "trial-256.safetensors"
            result = packet(rt, net, raw, dest, provenance)
            dump(dest.with_name("result.json"), {**provenance, **result})
            paths[name] = str(dest.resolve())
        for b, value in zip(net.branches, original, strict=True):
            b.up.weight.copy_(value)
        if compare(net, raw)["different"]:
            raise RuntimeError("Failed to restore ordinary weights")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--positions", type=int, nargs="+", default=[1, 3, 6, 8])
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--variants", nargs="+", choices=NAMES, default=list(NAMES))
    a = parser.parse_args()
    if not (
        a.samples > 0
        and len(set(a.positions)) == len(a.positions)
        and set(a.positions) <= set(range(10))
        and len(set(a.variants)) == len(a.variants)
    ):
        raise ValueError("Expected distinct calibration states and variants")
    a.out.mkdir(exist_ok=True, parents=True)
    with runtime(a.model) as rt:
        test = controls(rt.device)
        dump(a.out / "controls.json", test)
        print("Rotation controls", test)
        roots = {task: fit(a, rt, task) for task in a.tasks}
    dump(a.out / "roots.json", roots)
    methods = [{"name": name, "parent": name} for name in a.variants]
    primary = [m for m in methods if m["name"] in ("rotate", "rotate-cv")]
    dump(a.out / "methods.json", methods)
    dump(a.out / "primary.json", primary)
    dump(
        a.out / "curve.json",
        [
            {
                "name": f"{m['name']}-{round(100 * g):03d}",
                "parent": m["parent"],
                "gain": g,
            }
            for m in [*primary, {"name": "standard", "parent": "raw"}]
            for g in (0.85, 1.0, 1.15)
            if m["name"] != "standard" or g != 1.0
        ],
    )


if __name__ == "__main__":
    main()
