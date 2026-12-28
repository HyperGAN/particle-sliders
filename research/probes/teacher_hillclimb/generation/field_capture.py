"""Replay unrounded renders to capture the last U-Net features and VAE inputs."""

import argparse
import json
import time
from pathlib import Path

from ..archive import digest, read, require
from ..study import dump
from . import render, simulate

MENU = simulate.DATA / "field-menu.json"
MENU_HASH = "8c98c7378ab089cd5b258353786fe503cf7c42c5744544aa4687ecad3bb6f284"


def collect(pipe, job):
    data = {}

    def conv(module, args, out):
        if job[1] == "off":
            data["hidden"] = args[0].detach().contiguous()
        data["eps"] = out.detach().contiguous()

    def latent(module, args):
        data["latent"] = args[0].detach().contiguous()

    handles = [
        pipe.unet.conv_out.register_forward_hook(conv),
        pipe.vae.post_quant_conv.register_forward_pre_hook(latent),
    ]
    try:
        rgb = render.one(pipe, *job)
    finally:
        for handle in handles:
            handle.remove()
    return data, render.signature(*job, rgb)


def validate(data, job):
    import torch

    side = render.side(job[0]) // 8
    channels = {"eps": 4, "latent": 4}
    if job[1] == "off":
        channels["hidden"] = 320
    require(
        channels.keys() == data.keys()
        and all(
            tensor.shape == (1, channels[name], side, side)
            and tensor.dtype == torch.float32
            and torch.isfinite(tensor).all()
            for name, tensor in data.items()
        ),
        f"invalid captured field for {job}",
    )


def extract(model, cache, output, *, verify_only=False):
    import torch
    from safetensors.torch import load_file, save_file

    require(digest(MENU.read_bytes()) == MENU_HASH, "changed field experiment")
    jobs = read(MENU)["jobs"]
    require(torch.get_num_threads() == 1, "use one CPU thread")
    render.verify_model(model)
    images = render.verify_cache(cache, jobs)
    fields, pipe = [], None
    output.mkdir(exist_ok=True, parents=True)
    for n, job in enumerate(jobs, 1):
        start = time.perf_counter()
        image = render.path(cache, *job)
        ref = read(image.with_suffix(".json"))
        dest = output / (image.stem + ".safetensors")
        meta = dest.with_suffix(".json")
        if meta.is_file():
            require(
                read(meta) == {"original": ref, "sha256": digest(dest.read_bytes())},
                f"field replay failed for {job}",
            )
        else:
            require(not verify_only and not dest.exists(), f"missing receipt for {job}")
            if pipe is None:
                pipe = render.pipeline(model)
            data, identity = collect(pipe, job)
            require(identity == ref, f"changed render for {job}")
            validate(data, job)
            save_file(data, str(dest))
            dump(meta, {"original": ref, "sha256": digest(dest.read_bytes())})
            print(n, job, "exact", round(time.perf_counter() - start, 2), flush=True)
        validate(load_file(str(dest)), job)
        fields.append(read(meta))
    return {
        "menu": MENU_HASH,
        "images": images,
        "fields": digest(json.dumps(fields, sort_keys=True).encode()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "cache", "output", "receipt"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = extract(args.model, args.cache, args.output, verify_only=args.verify_only)
    if args.receipt.exists():
        require(read(args.receipt) == result, "changed field capture")
    else:
        dump(args.receipt, result)
    print(result["fields"])
