"""Matched, deterministic native image pairs. Only the learned weights may change."""

import argparse
from pathlib import Path
import hashlib
import json
import time

from lumen_studio import execution
from lumen_studio.model_profiles import load_runtime
from lumen_studio.lifecycle import NativeOwner
from lumen_studio.particles import ParticleAdapter
from lumen_studio_scoped import open_inference
from lumen_studio_scoped.training import file_pin, Attachment
from PIL import Image
import torch
from safetensors.torch import load_file

GLASS = [
    ("fox", "Snow fox", "A red fox in a snowy forest beneath the winter moon.", 12501),
    (
        "cat",
        "Window seat",
        "An orange tabby cat asleep on a striped armchair by the window.",
        12502,
    ),
    (
        "koi",
        "Koi pond",
        "Two bright orange koi circling in a teal pond, white water lilies, ripples reflecting the sky. Hand-drawn anime illustration.",
        12503,
    ),
    (
        "violin",
        "Violinist",
        "Anime illustration of an adult violinist with a curly black bob and round glasses in a red coat playing violin under cherry trees, close portrait, evening sunlight.",
        12504,
    ),
    (
        "station",
        "Rainy station",
        "Hand-drawn anime landscape of a blue train arriving at a small mountain station in the rain, glowing lamps on the platform, wet rails, cypress trees.",
        12505,
    ),
    (
        "market",
        "Flower shop",
        "Hand-drawn anime illustration, a tiny flower shop in a cobblestone lane, yellow bicycle, striped sun awning, colorful bouquets of flowers in buckets.",
        12506,
    ),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixels(im):
    return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()


def sample(rt, folder, out, end, scenes, origin=None, alpha=1.0, repeat=True):
    assert 0 < alpha <= 1 and rt.device.type == "cuda"
    raw = folder / f"raw-{end}.safetensors"
    fitted = folder / f"line-{end}.safetensors"
    report = json.loads((folder / f"pair-{end}.json").read_bytes())
    assert (
        report["model"] == rt.identity
        and report["first"] == end - 31
        and report["step"] == end
    )
    assert sha(raw) == report["baseline"] and sha(fitted) == report["line"]
    out.mkdir(exist_ok=False, parents=True)
    seen = {}

    def draw(label, scene):
        key, title, prompt, seed = scene
        t = time.monotonic()
        im = rt.render(prompt, seed, width=512, height=512, steps=10)
        assert im.size == (512, 512) and im.mode == "RGB"
        value = pixels(im)
        if label in ["zero", "zero-fit", "repeat"]:
            assert value == seen[key]["old" if label == "repeat" else "off"], label
        else:
            path = out / f"{key}-{label}.png"
            im.save(path)
            with Image.open(path) as f:
                assert pixels(f) == value
            seen.setdefault(key, {})[label] = value
        print(label, key, value[:9], round(time.monotonic() - t, 2), flush=True)

    for scene in scenes:
        draw("off", scene)
    pin = file_pin(raw)

    def reference():
        return open_inference(
            rt,
            "raw-comparison",
            raw=pin,
            owner_admission=lambda r: (
                r["model_identity"] == rt.identity
                and r["RAW"]["sha256"] == pin.sha256
                and r["operation"] == "native-inference"
            ),
        )

    std = reference()
    try:
        assert len(std.adapter.state_dict()) == report["n"]
        with std.scaled(0.0):
            draw("zero", scenes[0])
        with std.scaled(alpha):
            for scene in scenes:
                draw("old", scene)
    finally:
        std.close()
    del std
    # A distinct research adapter for the derived weights. Never pass it off as an original RAW.
    alt = Attachment(rt, "derived-comparison")
    try:
        with torch.random.fork_rng(devices=[rt.device.index or 0]):
            torch.manual_seed(1)
            net = ParticleAdapter.for_export(rt.transformer, raw).to(rt.device)
        net.load_export(raw, model_identity=rt.identity)
        derived = load_file(fitted, device="cuda:0")
        net.load_state_dict(derived, strict=True)
        assert all(torch.equal(v, derived[k]) for k, v in net.state_dict().items())
        net.eval()
        backend = alt.attach(net)
        with NativeOwner.observation(alt), backend.network.scaled(0.0):
            draw("zero-fit", scenes[0])
        with NativeOwner.observation(alt), backend.network.scaled(float(alpha)):
            for scene in scenes:
                draw("new", scene)
    finally:
        alt.close()
    del alt, backend, net, derived
    if repeat:
        old = reference()
        try:
            with old.scaled(alpha):
                draw("repeat", scenes[0])
        finally:
            old.close()
    replay = []
    if origin and end == 256 and alpha == 1.0:
        for i, scene in enumerate(scenes[:2]):
            for label, file in [("off", "base"), ("old", "one")]:
                with Image.open(origin / f"{file}-{i}.png") as im:
                    ok = pixels(im) == seen[scene[0]][label]
                    replay.append(ok)
                    print("archived image", i, label, ok, flush=True)
    assert all(set(v) == {"old", "new", "off"} for v in seen.values())
    assert not rt.mixer.adapters
    summary = dict(
        scenes=scenes,
        step=end,
        seed=1,
        alpha=alpha,
        images=seen,
        zero_exact=True,
        restored=repeat,
        archive=replay,
        weights=report,
        determinism=execution.DETERMINISM,
    )
    (out / "images.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    a = argparse.ArgumentParser()
    for k in ("model", "folder", "out", "origin"):
        a.add_argument("--" + k, type=Path, required=k != "origin")
    a.add_argument("--step", type=int, required=True)
    a.add_argument("--strength", type=float, default=1.0)
    a.add_argument("--count", type=int, default=6)
    a.add_argument("--include-checks", action="store_true")
    opt = a.parse_args()
    assert (
        __debug__
        and torch.cuda.device_count() == 1
        and torch.are_deterministic_algorithms_enabled()
    )
    rt = load_runtime(opt.model, device="cuda:0", checkpointing=True)
    try:
        sample(
            rt,
            opt.folder,
            opt.out,
            opt.step,
            GLASS[: opt.count],
            opt.origin,
            opt.strength,
        )
        if opt.include_checks:
            assert opt.step == 256 and opt.strength == 1
            for tag, step, dial in [("half", 256, 0.5), ("middle", 192, 1.0)]:
                sample(
                    rt, opt.folder, opt.out.parent / tag, step, GLASS, opt.origin, dial
                )
    finally:
        rt.close()


if __name__ == "__main__":
    main()
