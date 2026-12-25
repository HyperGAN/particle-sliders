"""Native-budget research fits with alternative objectives on already verified pairs.

No product code change. Never resume or emit a native RAW after an intervention.
The research checkpoints contain ordinary adapter tensors and explicit provenance.
"""

import argparse
import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from time import monotonic

import torch
from lumen_studio.cache import TargetCache
from lumen_studio.core_source import verify_joint_core
from lumen_studio.study.training import check_native_cache, resolve_rates
from lumen_studio_scoped import open_training
from safetensors.torch import load_file, save_file

from research.probes.keep_scene.isolation.alignment import align_target
from research.probes.keep_scene.isolation.geometry import (
    critic_coordinates,
    field_target,
)
from research.probes.keep_scene.isolation.native import arguments, assets, runtime, sha
from research.probes.keep_scene.isolation.routing import retract, routing

RECIPES = {
    "plain": {},
    # Both adversarial real and fake comparisons use the same revised target.
    "wait2": {"time": [0.0, 0.0] + [1.4] * 8},
    "wait3": {"time": [0.0] * 3 + [1.65] * 7},
    "gradual": {"time": [0.05, 0.1, 0.35, 1.0, 1.4, 1.55, 1.55, 1.55, 1.55, 1.55]},
    "relative": {"critic": "linear", "tau": 0.25},
    "prob": {"critic": "flat-prob", "tau": 0.25},
    "lift": {"critic": "sphere", "tau": 0.25},
    "flat-motion": {"field": {"kind": "flat", "size": 3, "remove": 1.0, "ridge": 0.1}},
    "sphere-motion": {
        "field": {"kind": "sphere", "size": 3, "remove": 1.0, "ridge": 0.1}
    },
}


class ChangedPairs:
    """One method supplies targets to both critic conditions and generator residuals."""

    def __init__(self, rows, opts, scale):
        assert rows.paired
        self.original = rows
        self.response_shape = rows.response_shape
        self.opts = opts
        self.data = []
        assert len(rows) % 20 == 0
        weights = opts.get("time", [1.0] * 10)
        assert len(weights) == 10
        for i in range(len(rows)):
            r = rows[i]
            n, t = r.neutral, r.target
            scale_t = r.row.timestep.float() / scale
            assert n.is_cuda and t.is_cuda and r.row.latent.is_cuda
            if "field" in opts:
                t = field_target(
                    r.row.latent.float().squeeze(2), scale_t, n, t, opts["field"]
                )
            if "align" in opts:
                assert "field" not in opts
                t = align_target(
                    r.row.latent.float().squeeze(2), scale_t, n, t, opts["align"]
                )
            w = weights[i % 10]
            if w != 1.0:
                t = n + (t - n) * w
            assert torch.isfinite(t).all()
            if opts == {}:
                assert torch.equal(t, r.target)
            self.data.append(replace(r, target=t))
        assert self.data[0].target.shape == self.response_shape

    def __getitem__(self, i):
        return self.data[i]

    def __len__(self):
        return len(self.data)

    def conditions(self, ids):
        return torch.cat(
            [
                torch.cat(
                    (self.data[i].target.flatten(1), self.data[i].neutral.flatten(1)), 1
                )
                for i in ids.tolist()
            ]
        )

    def identity(self):
        return {"original": self.original.identity(), "research": self.opts}


def compare(adapter, reference):
    with torch.no_grad():
        live = adapter.state_dict()
        known = load_file(reference, device="cuda:0")
        assert live.keys() == known.keys()
        diff = torch.stack([(v - known[k]).abs().max() for k, v in live.items()])
        return {
            "tensors": len(diff),
            "different": int((diff > 0).sum().item()),
            "max_abs": float(diff.max()),
        }


def save(adapter, folder, report):
    data = {k: v.detach().contiguous() for k, v in adapter.state_dict().items()}
    assert all(v.is_cuda for v in data.values())
    assert torch.stack([torch.isfinite(v).all() for v in data.values()]).all()
    path = folder / f"trial-{report['step']}.safetensors"
    save_file(
        data,
        path,
        metadata={
            "purpose": "research-only-isolation",
            "provenance": json.dumps(report, sort_keys=True),
        },
    )
    check = compare(adapter, path)
    assert check["different"] == 0
    return dict(**report, sha256=sha(path), verified=check)


def trial(a, rt, task, name, opts):
    raw, meta, path = assets(a, task)
    target = a.out / task / name
    target.mkdir(parents=True, exist_ok=False)
    cache = TargetCache(path, verify=True)
    assert cache.index["fingerprint"] == meta["cache"]
    assert len(cache) == 160 and meta["model"] == rt.identity
    base = "fluffy" if task == "fur" else "stained-glass"
    cohort = "paired-fluffy-1" if task == "fur" else "joint2-timing-1"
    owner = open_training(
        rt,
        cache,
        target / "entry",
        base,
        mode="fresh",
        cohort_id=cohort,
        seed=a.seed,
        architecture="joint2",
        sigma=0.15,
        batch_size=2,
        total_steps=256,
        preset="unified_v21",
        ema_decay=None,
        lr=0.00075,
        d_lr_mult=12.0,
        prior_lr_mult=40.0,
        native_admission=lambda req: check_native_cache(rt, cache, req),
    )
    stack = ExitStack()
    try:
        owner._admit_native_update()
        assert owner.game.completed_steps == owner.step == 0
        rates = resolve_rates(owner.game, {"g": 0.00075, "d": 0.009, "particle": 0.03})
        g = owner.game
        # The trained path uses a new in-memory provider only after external native
        # parity was verified for the original cache. No product FULL/RAW is written.
        assert g.rows is g.provider
        t0 = monotonic()
        new = ChangedPairs(g.rows, opts, rt.pipe.scheduler.config.num_train_timesteps)
        if not set(opts).intersection(("field", "time", "align")):
            ids = torch.arange(len(new), device="cuda:0")
            assert torch.equal(new.conditions(ids), g.provider.conditions(ids))
        g.rows = g.provider = new
        if opts.get("critic"):
            hook = critic_coordinates(g.critic, opts["critic"], opts["tau"])
            stack.callback(hook.remove)
        if opts.get("route_gradient"):
            stack.enter_context(
                routing(owner.adapter, opts["route_gradient"], gradient_only=True)
            )
        if opts.get("retract"):
            bank = owner.adapter.particles
            assert bank is g.prior.z
            prior = bank.detach().norm(dim=1, keepdim=True)
            retract(bank, opts["retract"], prior)
        torch.cuda.synchronize()
        report = {
            "task": task,
            "arm": name,
            "options": opts,
            "seed": a.seed,
            "recipe": "unified_v21",
            "source": sha(raw),
            "cache": meta["cache"],
            "entry": owner.entry_RAW.sha256,
            "rates": rates,
            "prepare": monotonic() - t0,
        }
        print("research", name, report)
        state = []
        start = monotonic()
        while owner.step < a.stops[-1]:
            i = owner.step + 1
            owner.update()
            if opts.get("retract"):
                retract(bank, opts["retract"], prior)
            assert i == owner.step == g.completed_steps
            torch.cuda.synchronize()
            elapsed = monotonic() - start
            if i <= 2 or i % 16 == 0:
                print(task, name, i, round(elapsed, 2), round(elapsed / i, 3))
            if i in a.stops:
                item = dict(**report, step=i, elapsed=elapsed)
                if name == "plain" and a.seed == 1:
                    ref = raw.parent / f"raw-{i}.safetensors"
                    if ref.is_file():
                        item["replay"] = compare(owner.adapter, ref)
                        print("replay", item["replay"])
                        assert item["replay"]["different"] == 0
                state.append(save(owner.adapter, target, item))
                (target / "result.json").write_text(json.dumps(state, indent=2))
    finally:
        stack.close()
        owner.close()
    assert not rt.mixer.adapters


def main():
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recipes", nargs="+", required=True)
    p.add_argument("--custom", type=Path)
    p.add_argument("--stops", type=int, nargs="+", default=[128, 256])
    a = p.parse_args()
    assert a.stops == sorted(set(a.stops)) and 0 < a.stops[0] <= a.stops[-1] <= 256
    recipes = dict(RECIPES)
    if a.custom:
        more = json.loads(a.custom.read_text())
        assert not set(more) & set(recipes)
        recipes.update(more)
    print("joint2", verify_joint_core())
    with runtime(a.model) as rt:
        for name in a.recipes:
            for task in a.tasks:
                trial(a, rt, task, name, recipes[name])


if __name__ == "__main__":
    main()
