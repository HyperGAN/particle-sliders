"""Collect complete one-step SD-Turbo menus locally. A replay pays for revealed cells."""

import argparse
import hashlib
import json
import time
from functools import cache
from pathlib import Path

import numpy as np

from ..archive import require
from . import portrait

MODEL = "stabilityai/sd-turbo"
REVISION = "c6e32bc7d06218c06c7b893ff91f82ddf487e1e5"
SCENES = Path(__file__).with_name("scenes.txt").read_text().splitlines()
EXTRA = Path(__file__).with_name("additional-scenes.txt").read_text().splitlines()
FOLDS = {
    "dev": range(16),
    "first": range(16, 40),
    "second": range(40, 64),
    "cal": range(64, 88),
    "test": range(88, 152),
    "confirmation": range(400, 528),
    "heldout": range(528, 592),
    "subjects": range(600, 664),
    "collections": range(700, 956),
    "shades": range(1000, 1032),
    "sepia": range(1100, 1612),
    "capped": range(1700, 2852),
}
SHADES = {
    "rust": "rust red ink on ivory paper",
    "gold": "golden yellow ink on ivory paper",
    "chocolate": "deep chocolate brown ink on cream paper",
    "peach": "delicate pale peach ink on white paper",
    "cobalt": "vivid cobalt blue ink on white paper",
    "turquoise": "deep turquoise ink on white paper",
    "midnight": "dark midnight blue ink on pale blue paper",
    "sky": "delicate pale sky blue ink on white paper",
}
PHRASES = {
    "silver": (
        "black and white photograph",
        "silver gelatin print, monochrome photography",
        "pure grayscale photograph, shades of gray from black shadows to white highlights",
    ),
    "sepia": (
        "sepia photograph",
        "vintage sepia toned albumen print",
        "monochrome photograph in warm brown ink on cream paper",
    ),
    "cyan": (
        "cyanotype photograph",
        "Prussian blue cyanotype sun print",
        "monochrome print in deep blue ink, pale blue midtones and white highlights",
    ),
    "ink": (
        "ink drawing",
        "black ink pen sketch on white paper",
        "fine black contour lines, hatched shadows, white paper, hand drawn illustration",
    ),
}


@cache
def confirmation():
    rows = Path(__file__).with_name("print-confirmation.txt").read_text().splitlines()
    require(
        len(rows) == 192
        and len(set(rows + SCENES + EXTRA)) == 192 + len(SCENES) + len(EXTRA),
        "incomplete or repeated print captions",
    )
    return rows


@cache
def subjects():
    rows = Path(__file__).with_name("print-subjects.txt").read_text().splitlines()
    old = set(confirmation() + SCENES + EXTRA)
    require(
        len(set(rows)) == len(rows) == len(FOLDS["subjects"])
        and not old.intersection(rows)
        and all(rows),
        "incomplete or repeated subject captions",
    )
    return rows


@cache
def collections():
    rows = Path(__file__).with_name("print-collections.txt").read_text().splitlines()
    old = set(confirmation() + SCENES + EXTRA + subjects())
    require(
        len(set(rows)) == len(rows) == len(FOLDS["collections"])
        and not old.intersection(rows)
        and all(rows),
        "incomplete or repeated training captions",
    )
    return rows


@cache
def shades():
    rows = Path(__file__).with_name("print-shades.txt").read_text().splitlines()
    old = set(confirmation() + SCENES + EXTRA + subjects() + collections())
    require(
        len(set(rows)) == len(rows) == len(FOLDS["shades"])
        and not old.intersection(rows)
        and all(rows),
        "incomplete or repeated shade captions",
    )
    return rows


@cache
def sepia():
    rows = Path(__file__).with_name("print-sepia.txt").read_text().splitlines()
    old = set(confirmation() + SCENES + EXTRA + subjects() + collections() + shades())
    require(
        len(set(rows)) == len(rows) == len(FOLDS["sepia"])
        and not old.intersection(rows)
        and all(rows),
        "incomplete or repeated sepia captions",
    )
    return rows


@cache
def capped_sources():
    """Draw six different prompts per category in each collection with new noise."""
    rows = []
    for j in range(48):
        rng = np.random.default_rng([2410000, j])
        groups = [k + 4 * rng.choice(128, 6, replace=False) for k in range(4)]
        rows.extend(np.stack(groups, axis=1).ravel().tolist())
    require(len(rows) == len(FOLDS["capped"]), "incomplete prompt draw")
    return tuple(rows)


def side(i):
    return (
        512
        if 64 <= i < len(SCENES) or i in FOLDS["heldout"] or i in FOLDS["subjects"]
        else 384
    )


def prompt(i, effect, action):
    if i in FOLDS["capped"]:
        require(effect == "sepia" and action == 2, "expected only the sepia suffix")
        subject = sepia()[capped_sources()[i - FOLDS["capped"].start]]
        return f"{subject}, {PHRASES[effect][action]}"
    if i in FOLDS["sepia"]:
        require(effect == "sepia" and action == 2, "expected only the sepia suffix")
        subject = sepia()[i - FOLDS["sepia"].start]
        return f"{subject}, {PHRASES[effect][action]}"
    if i in FOLDS["shades"]:
        require(effect in SHADES and action == 0, "expected one pigment suffix")
        subject = shades()[i - FOLDS["shades"].start]
        return f"{subject}, monochrome photograph printed in {SHADES[effect]}"
    if i in FOLDS["collections"]:
        require(effect in ("sepia", "cyan") and action == 2, "positive suffix only")
        subject = collections()[i - FOLDS["collections"].start]
        return f"{subject}, {PHRASES[effect][action]}"
    if i in FOLDS["subjects"]:
        require(effect == "off" and action == 0, "subjects are test images only")
        return subjects()[i - FOLDS["subjects"].start]
    if i in FOLDS["confirmation"] or i in FOLDS["heldout"]:
        require(
            (effect == "off" and action == 0)
            or (
                i in FOLDS["confirmation"]
                and effect in ("sepia", "cyan")
                and action in (2, 5)
            ),
            "unplanned confirmation render",
        )
        subject = confirmation()[i - FOLDS["confirmation"].start]
    elif i >= portrait.START:
        return portrait.prompt(i, effect, action)
    else:
        subject = (SCENES + EXTRA)[i]
    if effect == "off" and action == 0:
        return subject
    require(0 <= action < 6, "unknown prompt strategy")
    cue = PHRASES[effect][action % 3]
    return f"{subject}, {cue}" if action < 3 else f"{cue}, {subject}"


def requests(fold, effects):
    for i in FOLDS[fold]:
        for effect in effects:
            if fold in ("sepia", "capped"):
                require(effect == "sepia", "expected a sepia print")
                yield i, effect, 2
            elif fold == "shades":
                require(effect in SHADES, "expected a named shade")
                yield i, effect, 0
            elif fold == "collections":
                require(effect in ("sepia", "cyan"), "expected a print tint")
                yield i, effect, 2
            elif effect == "off":
                yield i, effect, 0
            elif fold == "confirmation":
                require(effect in ("sepia", "cyan"), "unknown print style")
                for k in (2, 5):
                    yield i, effect, k
            else:
                require(
                    fold not in ("cal", "test", "heldout", "subjects"),
                    "no positive evaluation renders",
                )
                for k in range(6):
                    yield i, effect, k


def path(out, i, effect, action):
    return out / f"{i:03}-{effect}-{action}.npy"


def seed(i):
    if i in FOLDS["capped"]:
        return 2420000 + i - FOLDS["capped"].start
    if i in FOLDS["sepia"]:
        return 2310000 + i - FOLDS["sepia"].start
    if i in FOLDS["shades"]:
        return 1940000 + i - FOLDS["shades"].start
    if i in FOLDS["collections"]:
        return 1670000 + i - FOLDS["collections"].start
    if i in FOLDS["subjects"]:
        return 890000 + i - FOLDS["subjects"].start
    if i in FOLDS["confirmation"] or i in FOLDS["heldout"]:
        return 880000 + i - FOLDS["confirmation"].start
    return portrait.seed(i) if i >= portrait.START else 610000 + i


def load(out, i, effect="off", action=0):
    p = path(out, i, effect, action)
    data = np.load(p, allow_pickle=False)
    require(data.shape == (side(i), side(i), 3) and data.dtype == np.float32, "bad RGB")
    require(np.isfinite(data).all(), "invalid pixels")
    return data


def signature(i, effect, k, rgb):
    """Bind exact pre-clamp samples to the scene, recipe and noise generation."""
    return {
        "scene": i,
        "effect": effect,
        "action": k,
        "seed": seed(i),
        "side": side(i),
        "prompt": hashlib.sha256(prompt(i, effect, k).encode()).hexdigest(),
        "rgb": hashlib.sha256(rgb.tobytes()).hexdigest(),
    }


MODEL_FILES = Path(__file__).with_name("model.json")
MODEL_DIGEST = "85b7d646407c5a3f94adf5ca0c3d876170ef18e442496c8d39b1cf96ca8666bc"


def verify_model(model):
    manifest = MODEL_FILES.read_bytes()
    require(
        hashlib.sha256(manifest).hexdigest() == MODEL_DIGEST, "model manifest mismatch"
    )
    for name, expected in json.loads(manifest).items():
        with (model / name).open("rb") as f:
            require(
                hashlib.file_digest(f, "sha256").hexdigest() == expected,
                f"different {name}",
            )


def settings():
    return {
        "model": MODEL,
        "revision": REVISION,
        "model_files": MODEL_DIGEST,
        "inference_steps": 1,
        "guidance": 0,
        "precision": "FP32 from FP16",
        "device": "cpu",
        "memory_format": "channels_last",
        "scenes": hashlib.sha256(
            Path(__file__).with_name("scenes.txt").read_bytes()
        ).hexdigest(),
        "extension": hashlib.sha256(
            Path(__file__).with_name("additional-scenes.txt").read_bytes()
        ).hexdigest(),
        "phrases": hashlib.sha256(
            json.dumps(PHRASES, sort_keys=True).encode()
        ).hexdigest(),
    }


def verify_cache(out, jobs):
    """Bind an order-independent menu digest to the exact generator and noise settings."""
    cells = []
    for job in sorted(jobs):
        p = path(out, *job)
        meta = signature(*job, load(out, *job))
        require(
            meta == json.loads(p.with_suffix(".json").read_text()), "cache mismatch"
        )
        cells.append(meta)
    require(
        len(cells) > 0
        and len({(m["scene"], m["effect"], m["action"]) for m in cells}) == len(cells),
        "empty or duplicate menu entries",
    )
    return {
        **settings(),
        "renders": len(cells),
        "receipt": hashlib.sha256(
            json.dumps([settings(), cells], sort_keys=True).encode()
        ).hexdigest(),
    }


def pipeline(model):
    import torch
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        str(model),
        variant="fp16",
        dtype=torch.float32,
        local_files_only=True,
        use_safetensors=True,
    )
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
    pipe.set_progress_bar_config(disable=True)
    require(
        pipe.device.type == "cpu" and pipe.unet.dtype == torch.float32,
        "require CPU FP32",
    )
    return pipe


def one(pipe, i, effect, k):
    """The decoder's unrounded RGB output is the input to our filter probe."""
    import torch

    capture = []

    def save(_m, _args, value):
        capture.append(value.detach().permute(0, 2, 3, 1).numpy()[0] / 2 + 0.5)

    hook = pipe.vae.decoder.conv_out.register_forward_hook(save)
    try:
        rng = torch.Generator(device="cpu").manual_seed(seed(i))
        pred = pipe(
            prompt(i, effect, k),
            generator=rng,
            num_inference_steps=1,
            guidance_scale=0.0,
            height=side(i),
            width=side(i),
            output_type="np",
        ).images[0]
    finally:
        hook.remove()
    require(
        len(capture) == 1 and np.array_equal(np.clip(capture[0], 0, 1), pred),
        "decoder hook does not reproduce the render",
    )
    return capture[0]


def collect(model, out, jobs):
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    pipe = None
    for i, effect, k in jobs:
        t = time.perf_counter()
        p = path(out, i, effect, k)
        receipt = p.with_suffix(".json")
        if receipt.exists():
            meta = json.loads(receipt.read_text())
            require(
                meta == signature(i, effect, k, load(out, i, effect, k)),
                "cache mismatch",
            )
            continue
        if pipe is None:
            pipe = pipeline(model)
        rgb = one(pipe, i, effect, k)
        temp = p.with_suffix(".tmp.npy")
        np.save(temp, rgb, allow_pickle=False)
        temp.replace(p)
        meta = signature(i, effect, k, load(out, i, effect, k))
        receipt.write_text(json.dumps(meta, sort_keys=True) + "\n")
        print(i, effect, k, round(time.perf_counter() - t, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help=f"Local {MODEL} snapshot {REVISION}")
    parser.add_argument(
        "out", type=Path, help="New private image cache outside this checkout"
    )
    parser.add_argument("fold", choices=FOLDS)
    parser.add_argument("--effects", choices=("off", *PHRASES), nargs="+")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("invalid shard")
    if args.fold == "shades" and args.effects is not None:
        parser.error("shades always runs the eight named requests")
    effects = SHADES if args.fold == "shades" else args.effects or ["off"]
    tasks = list(requests(args.fold, effects))
    verify_model(args.model)
    collect(args.model, args.out, tasks[args.shard :: args.shards])
