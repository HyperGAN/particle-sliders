"""Matched positive control for silver. Use separate directories for the two studies."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..archive import digest, read, require
from ..study import dump
from . import field_transfer as field
from . import palette, render, simulate
from .field_readout import load_menu, sha

RECIPE = "silver-8bit-luma-vae-mode-v1"


def gray(cache, i):
    image = render.load(cache, i)
    require(
        render.signature(i, "off", 0, image)
        == read(render.path(cache, i, "off", 0).with_suffix(".json")),
        "changed neutral",
    )
    y = np.rint(palette.luma(palette.display(image)) * 255).astype(np.uint8)
    return np.repeat(y[:, :, None], 3, axis=2)


@torch.no_grad()
def encode(vae, rgb):
    x = torch.from_numpy(rgb).movedim(-1, 0).unsqueeze(0).float() / 127.5 - 1
    z = vae.encode(x).latent_dist.mode()
    side = rgb.shape[0] // 8
    require(z.shape == (1, 4, side, side) and torch.isfinite(z).all(), "bad encoding")
    return z


class Aligned(field.Run):
    """Only replace the positive teacher latent. Inference uses the original path."""

    def load(self, i, style="off", action=0):
        if style == "off":
            return super().load(i, style, action)
        require(style == "silver", "unexpected effect")
        rgb = gray(self.cache, i)
        z = encode(self.vae, rgb)
        self.targets.append(
            {
                "key": [i, style, action],
                "gray": digest(rgb.tobytes()),
                "latent": digest(z.numpy().tobytes()),
            }
        )
        return {"latent": z}

    def fit(self, teachers):
        self.targets = []
        raw = super().fit(teachers)
        require([r["key"] for r in self.targets] == teachers, "different order")
        receipt = {"recipe": RECIPE, "teachers": self.targets, "raw": raw["sha256"]}
        path = self.root / "targets.json"
        if path.is_file():
            require(read(path) == receipt, "aligned targets changed")
        else:
            dump(path, receipt)
        return raw


class Control(field.Run):
    """Direct applications on the same subjects, without an adapter."""

    @torch.no_grad()
    def decode(self, i, strength):
        require(strength == 1.0, "direct controls use full strength")
        rgb = gray(self.cache, i)
        if self.vae is None:
            return rgb / 255
        z = encode(self.vae, rgb)
        decoded = self.vae.decode(z).sample[0].movedim(0, -1).numpy() / 2 + 0.5
        require(np.isfinite(decoded).all(), "nonfinite VAE output")
        return decoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("first", "second", "controls"))
    for name in ("model", "cache", "source", "work", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    menu = load_menu(simulate.DATA)
    args.work = args.work / RECIPE
    args.out = args.out / RECIPE
    if args.group != "controls":
        args.cell, args.arm, args.stage = args.group + "-silver", "after", "measure"
        field.experiment(args, run_type=Aligned)
        return
    require(torch.get_num_threads() == 1, "use one CPU thread")
    torch.use_deterministic_algorithms(True)
    render.verify_model(args.model)
    for name in ("gray", "encoded"):
        vae = field.decoder(args.model) if name == "encoded" else None
        run = Control(args.work / name, args.source, args.cache, vae)
        raw = {"sha256": sha([RECIPE, name])}
        root = args.out / name
        panel = run.measure(root / "test", menu["test"], "silver", 1.0, raw)
        dump(root / "test.json", panel)


if __name__ == "__main__":
    main()
