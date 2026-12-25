"""Learn a transferable profile for one slider's strength. The sampler remains untouched."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from research.probes.keep_scene.isolation.measure import (
    Measure,
    cases,
    convert,
    distances,
    pixel_hash,
    read,
    references,
)
from research.probes.keep_scene.isolation.native import (
    arguments,
    assets,
    attach,
    generate,
    record,
    runtime,
)
from research.probes.keep_scene.isolation.screen import features
from research.probes.keep_scene.isolation.timing_rule import Profile, loader


@torch.inference_mode()
def reward(now, raw):
    # Paired across scenes, each task contributes equally. Lower is better.
    r = {
        k: now[k].mean() / raw[k].mean()
        for k in ("m", "m2", "gram", "low", "cls", "edge")
    }
    strength = (r["m"] + r["m2"]) * 0.5
    drift = 0.55 * r["gram"] + 0.20 * r["low"] + 0.15 * r["cls"] + 0.1 * r["edge"]
    gap = (1.0 - strength).relu() + 0.4 * torch.stack(
        [(0.90 - r[k]).relu() for k in ["m", "m2"]]
    ).sum()
    # Additional strength is welcome, but encourage sane dials in the sweep.
    cost = drift + 2 * gap + 0.25 * (strength - 1.35).relu()
    return torch.stack((cost, strength, r["gram"], r["low"], r["cls"], r["m"], r["m2"]))


def scalar(tot):
    return 0.5 * (tot[:, 0].max() + tot[:, 0].mean()) + (1.0 - tot[:, 1].min()).relu()


def neighbors(p, step):
    def adjust(k, v):
        return replace(p, **{k: round(v, 3)})

    for v in (p.skip + 1, p.skip - 1):
        if 1 <= v < p.stop:
            yield adjust("skip", v)
    for sign in [-1, 1]:
        d = sign * step
        yield replace(p, body=round(p.body + d, 3), end=round(p.end + d, 3))
        for k in ("body", "end", "shoulder"):
            yield adjust(k, getattr(p, k) + d)
        j = p.stop + sign
        if p.skip < j <= 9:
            yield adjust("stop", j)


def candidates(best=None, step=0.2):
    if best is None:
        yield Profile()
        yield Profile(3, 1.5, 1.5)
        yield Profile(4, 1.7, 1.7)
        yield Profile(5, 1.9, 1.9)
        yield Profile(4, 1.9, 1.1)
        yield Profile(3, 1.7, 1.0)
        yield Profile(3, 1.25, 1.9)
        yield Profile(4, 1.4, 2.1)
        yield Profile(2, 1.25, 1.25)
    else:
        for p in neighbors(best, step):
            if (
                1.0 <= p.body <= 2.25
                and 0.25 <= p.end <= 2.4
                and 0.0 <= p.shoulder <= 1.0
            ):
                yield p


class Runner:
    def __init__(self, a, rt, metric):
        self.a = a
        self.rt = rt
        self.metric = metric
        self.inputs = {}
        self.assets = {}
        self.scores = {}
        for task in a.tasks:
            self.assets[task] = assets(a, task)
            scenes = cases(task)
            folder = references(a.root)[task]["raw"]

            def base(k, task=task, folder=folder, scenes=scenes):
                return features(
                    metric, task, [folder / f"{r['key']}-{k}.png" for r in scenes]
                )

            off = base("off")
            self.inputs[task] = scenes, off, distances(off, base("old"))

    def run(self, p):
        start = monotonic()
        name = p.name()
        if name in self.scores:
            return
        rows = {}
        vals = []
        for task, (scenes, off, base) in self.inputs.items():
            folder = self.a.out / task / name
            paths = [folder / (r["key"] + ".png") for r in scenes]
            raw, meta, _ = self.assets[task]
            if not all(f.is_file() for f in paths):
                with (
                    attach(self.rt, raw, meta) as (net, network),
                    loader(self.rt, net, p) as seen,
                ):
                    for r, f in zip(scenes, paths):
                        if f.exists():
                            continue
                        seen.clear()
                        want = None
                        if p == Profile():
                            want = pixel_hash(
                                read(self.a.stats / task / "delay2" / f.name)
                            )
                        record(generate(self.rt, network, r, 1.0), f, want)
                        assert tuple(seen) == p.weights(), seen
            now = distances(off, features(self.metric, task, paths))
            rows[task] = [
                dict(
                    key=r["key"],
                    task=task,
                    name=name,
                    seed=r["seed"],
                    sha=pixel_hash(read(path)),
                    **d,
                )
                for r, d, path in zip(scenes, convert(now), paths, strict=True)
            ]
            (folder / "metrics.json").write_text(json.dumps(rows[task], indent=1))
            vals.append(reward(now, base))
        t = torch.stack(vals)
        v = scalar(t).item()
        print(
            "trial",
            name,
            round(v, 4),
            [[round(x, 3) for x in row] for row in t.tolist()],
            round(monotonic() - start, 1),
        )
        self.scores[name] = {"profile": asdict(p), "cost": v, "by_task": t.tolist()}
        (self.a.out / "search.json").write_text(json.dumps(self.scores, indent=2))

    def climb(self, rounds, limit):
        for p in candidates():
            self.run(p)
        for i in range(rounds):
            parent = min(self.scores, key=lambda k: self.scores[k]["cost"])
            print("round", i + 1, parent)
            for p in candidates(
                Profile(**self.scores[parent]["profile"]), [0.2, 0.15, 0.1, 0.075][i]
            ):
                if len(self.scores) >= limit:
                    break
                self.run(p)
            if len(self.scores) >= limit:
                break
        print("best", min(self.scores, key=lambda k: self.scores[k]["cost"]))


def main():
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--limit", type=int, default=29)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    metric = Measure(secondary=True)
    with runtime(a.model) as rt:
        Runner(a, rt, metric).climb(a.rounds, a.limit)


if __name__ == "__main__":
    main()
