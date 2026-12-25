"""Exploratory matched comparison on a new Anima Turbo texture slider."""

import argparse
import json
from pathlib import Path
from lumen_studio import execution
from lumen_studio.cache import TargetCache
from lumen_studio.core_source import verify_joint_core
from lumen_studio.model_profiles import load_runtime
from lumen_studio.study.boss_targets import add_boss_scenes
from lumen_studio.study.training import check_native_cache, resolve_rates
from lumen_studio_scoped import open_training
import torch
from research.probes.keep_scene.paired.samples import GLASS, sample
from research.probes.keep_scene.paired.training import advance, sha

PROMPTS = [
    "A silver tabby kitten sitting upright on a red cushion, green eyes, sunny bedroom.",
    "A small brown and white spaniel standing on a stone step outside a cottage. Blue collar.",
    "A white rabbit on a grassy hill dotted with yellow wildflowers, pink ears, clear sky.",
    "A chestnut squirrel sitting in profile on a pine branch with a single acorn in its paws.",
    "A dark gray wolf walking along a river bank in the mountains, viewed from the side.",
    "A golden hamster peering over the rim of a green teacup on a wooden table.",
    "A black and white panda cub resting against a bamboo tree, round ears, forest path.",
    "A brown calf with a white forehead standing near a wooden fence, meadow at sunrise.",
]
PREFIX = "Extremely fluffy animal with thick, long, soft fur, wispy tufts and a big puffy coat. "
SCENES = GLASS[:2] + [
    (
        "dog",
        "Blue bandana",
        "A tan and white corgi with a blue bandana, sitting on a wooden dock beside a sailboat, bright midday light. Hand-drawn anime illustration.",
        12507,
    ),
    (
        "rabbit",
        "Garden rabbit",
        "A small gray rabbit, one ear up and one ear bent, on a red brick path next to a terra cotta pot of daisies. Anime illustration.",
        12508,
    ),
    (
        "otter",
        "River otter",
        "A brown river otter lying on a flat rock in a stream, holding a small silver fish in its paws, green reeds and still water. Anime illustration.",
        12509,
    ),
    (
        "panda",
        "Red panda",
        "A red panda stretched out on a tree branch, black front legs hanging down, striped tail, green leaves and a distant blue mountain. Anime illustration.",
        12510,
    ),
]
STOPS = [160, 256]
RENDERS = [("fur256", 256, 1.0), ("furhalf", 256, 0.5), ("fur160", 160, 1.0)]


def prepare(rt, path):
    images = path / "teachers"
    images.mkdir(parents=True, exist_ok=False)
    rows = {}
    for i, caption in enumerate(PROMPTS):
        name = f"scene-{i}"
        seed = 9201 + i
        row = {"neutral": caption, "positive": PREFIX + caption, "seed": seed}
        for key in ("neutral", "positive"):
            dest = images / f"{name}-{key}.png"
            image = rt.render(row[key], seed, width=512, height=512, steps=10)
            assert image.mode == "RGB" and image.size == (512, 512)
            image.save(dest)
            row[key + "_image"] = {"path": str(dest.resolve()), "sha256": sha(dest)}
            print("teacher", i, key, flush=True)
        rows[name] = row
    return add_boss_scenes(
        rt, None, path / "cache", rows, variation="fluffy", whole_scene=True
    )


def fit(rt, path, cache):
    owner = open_training(
        rt,
        cache,
        path / "fit",
        "fluffy",
        mode="fresh",
        cohort_id="paired-fluffy-1",
        seed=1,
        architecture="joint2",
        sigma=0.15,
        batch_size=2,
        total_steps=STOPS[-1],
        preset="unified_v21",
        ema_decay=None,
        lr=0.00075,
        d_lr_mult=12.0,
        prior_lr_mult=40.0,
        native_admission=lambda req: check_native_cache(rt, cache, req),
    )
    try:
        assert owner.step == owner.game.completed_steps == 0
        print(
            "rates",
            resolve_rates(owner.game, {"g": 0.00075, "d": 0.009, "particle": 0.03}),
            flush=True,
        )
        advance(owner, rt, path, STOPS, cache.index["fingerprint"])
    finally:
        owner.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("all", "prepare", "fit", "sample"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    assert (
        __debug__
        and torch.cuda.device_count() == 1
        and torch.are_deterministic_algorithms_enabled()
    )
    assert {p for _, _, p, _ in SCENES}.isdisjoint(PROMPTS)
    print(
        "GPU",
        torch.cuda.get_device_name(),
        "verify",
        verify_joint_core(),
        "determinism",
        execution.DETERMINISM,
        flush=True,
    )
    rt = load_runtime(a.model, device="cuda:0", checkpointing=True)
    try:
        if a.phase in {"prepare", "all"}:
            a.out.mkdir(parents=True, exist_ok=False)
            experiment = dict(
                train=PROMPTS,
                prefix=PREFIX,
                validation=SCENES,
                stops=STOPS,
                renders=RENDERS,
            )
            (a.out / "plan.json").write_text(json.dumps(experiment, indent=2))
            prepare(rt, a.out)
        if a.phase in {"fit", "all"}:
            fit(rt, a.out, TargetCache(a.out / "cache", verify=True))
        if a.phase in {"sample", "all"}:
            for name, step, alpha in RENDERS:
                sample(rt, a.out, a.out / name, step, SCENES, alpha=alpha)
    finally:
        rt.close()


if __name__ == "__main__":
    main()
