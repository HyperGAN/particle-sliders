"""Evaluate a single Joint2 attachment before the frozen SD-Turbo decoder.

Requires installed Vibe 0.5.0 and the paired 0.20.1 training runtime.
See FIELD_PLAN.md for the hypotheses and fixed evaluation rules.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from particle_sliders import joint2
from particle_sliders.joint2_game import Joint2Game
from particle_sliders_vibe import digest, file_digest, read_json, write_json
from particle_sliders_vibe.image_run import pin
from particle_sliders_vibe.image_targets import save_tensors
from particle_sliders_vibe.image_training import train
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import nn

from ..archive import require
from . import palette, render
from .simulate import DATA

SCALE = 0.18215
STRENGTHS = (0.25, 0.5, 1.0, 2.0)
MODEL = {
    "sd_turbo": render.REVISION,
    "input": "unet.conv_out",
    "response": "clean-sample-v1",
}
MENU = DATA / "field-menu.json"


@dataclass(frozen=True)
class Field:
    hidden: torch.Tensor
    neutral: torch.Tensor
    target: torch.Tensor


class Slider(nn.Module):
    def __init__(self):
        super().__init__()
        self.particles = joint2.shared_particles()
        self.net = joint2.shared_net()
        self.branch = joint2.SharedNetBranch(320, 4, self.net)

    def forward(self, hidden):
        return self.branch(hidden.movedim(1, -1), self.particles).movedim(-1, 1)

    def export(self, path, **provenance):
        save_file(
            self.state_dict(), str(path), metadata={"binding": digest(provenance)}
        )


class Host:
    training_formulation = joint2.PROFILE
    raw_profile = "sd-turbo-final-field-research-v1"
    rates = (0.00075, 0.009, 0.03)
    rate_source = "Illustrious XL Joint2 starting rates"
    runtime = SimpleNamespace(identity=MODEL)

    def metadata(self):
        return MODEL

    def generated(self, row):
        return row.neutral + self.network(row.hidden)

    def training_row(self, record, neutral, positive):
        return Field(record["hidden"], record["neutral"], record["target"])

    @contextmanager
    def game(self, rows, conditions, initial, seed, horizon, overrides, *, formulation):
        require(
            formulation == self.training_formulation and conditions is None,
            "recipe mismatch",
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = Slider()
            critic = joint2.critic(4)
            if initial is None:
                init = joint2.initialize_fresh(
                    self.network,
                    critic,
                    seed=seed,
                    cohort_id="frozen-field",
                    source_identity=MODEL,
                    particles=self.network.particles,
                )
            else:
                self.network.load_state_dict(initial["adapter"])
                critic.load_state_dict(initial["critic"])
                init = initial["initialization"]
            game = Joint2Game(
                self,
                rows,
                critic,
                conditions=None,
                particles=self.network.particles,
                seed=seed,
                total_steps=horizon,
                recipe_overrides=overrides,
                optimizer_dense_profile="recipe",
                batch_size=2,
            )
            yield game, self.network, critic, init


class Screen:
    """Use only the prespecified contrast and clipping test for progress screens."""

    def decide(self, images, model, state, questions):
        with Image.open(BytesIO(images[0])) as im:
            readable = palette.describe(np.asarray(im, dtype=float) / 255).readable
        return dict.fromkeys(questions, float(not readable))


def pixels(x):
    return np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)


class Run:
    def __init__(self, root, source, cache, vae):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.source = source
        self.cache = cache
        self.vae = vae
        self.host = Host()
        self.grid = {
            "watched": [
                {"seed": render.seed(i), "neutral": i}
                for i in read_json(MENU)["development"]
            ]
        }
        self.read = lru_cache(maxsize=4)(self.load)

    def load(self, i, style="off", action=0):
        rgb = render.path(self.cache, i, style, action)
        path = self.source / (rgb.stem + ".safetensors")
        evidence = read_json(path.with_suffix(".json"))
        require(file_digest(path) == evidence["sha256"], "captured field changed")
        require(
            evidence["original"] == read_json(rgb.with_suffix(".json")),
            "render identity changed",
        )
        return load_file(str(path))

    def shard(self, key):
        neutral = self.read(key[0])
        edited = self.read(*key)
        row = {
            "neutral": neutral["latent"] * SCALE,
            "target": edited["latent"] * SCALE,
            "hidden": neutral["hidden"],
        }
        require(
            row["hidden"].shape == (1, 320, 48, 48)
            and row["target"].shape == row["neutral"].shape == (1, 4, 48, 48),
            "expected a 384px teacher",
        )
        dest = self.root / "training" / (digest(key) + ".pt")
        # Same noise and one Euler interval, so both sampler paths start at the same state.
        save_tensors(dest, {"rows": [row, row], "plain": key[0], "treated": key})
        return {
            "shard": pin(dest),
            "count": 2,
            "response_shape": list(row["neutral"].shape),
        }

    @torch.no_grad()
    def decode(self, i, strength):
        data = self.read(i)
        sample = data["latent"]
        if strength:
            sample = sample + self.host.network(data["hidden"]) * (strength / SCALE)
        decoded = self.vae.decode(sample).sample[0].movedim(0, -1).numpy() / 2 + 0.5
        require(np.isfinite(decoded).all(), "nonfinite VAE output")
        return decoded

    def image(self, prompt, seed, *, raw=None, strength=0.0):
        require(seed == render.seed(prompt), "unexpected screen seed")
        path = self.root / f"{prompt}-{raw}-{strength}.png"
        rgb = (
            self.decode(prompt, strength)
            if strength
            else render.load(self.cache, prompt)
        )
        Image.fromarray(pixels(rgb)).save(path)
        return pin(path)

    def fit(self, teachers):
        shards = [self.shard(key) for key in teachers]
        raw = train(self, shards, Screen())
        # Exercise the strict recovery path before reloading the actual export.
        require(raw == train(self, shards, Screen()), "failed to replay a finished fit")
        self.host.network = Slider()
        self.host.network.load_state_dict(load_file(raw["path"]))
        self.host.network.eval()
        return raw

    def measure(self, folder, indices, style, strength, raw):
        results = []
        folder.mkdir(parents=True, exist_ok=True)
        for i in indices:
            key = {
                "scene": i,
                "strength": strength,
                "effect": style,
                "raw": raw["sha256"],
            }
            path = folder / f"{i}.png"
            receipt = path.with_suffix(".json")
            if receipt.exists():
                saved = read_json(receipt)
                require(
                    saved == dict(key, sha256=file_digest(path)),
                    "output differs from receipt",
                )
                with Image.open(path) as image:
                    edited = np.asarray(image, dtype=float) / 255
            else:
                edited = pixels(self.decode(i, strength))
                Image.fromarray(edited).save(path)
                saved = dict(key, sha256=file_digest(path))
                write_json(receipt, saved)
                edited = edited.astype(float) / 255
            original = palette.display(render.load(self.cache, i))
            values = palette.measure(
                palette.describe(original), palette.describe(edited), style
            )
            off, on, quality, _, a, b, valid = values
            results.append(
                dict(
                    saved,
                    **dict(zip(palette.HEAD[3:], values, strict=True)),
                    success=int(bool(valid and a in (0, 1) and b == 2)),
                    gain=round((on - off) * quality, 10) if valid else 0.0,
                )
            )
            if len(results) % 8 == 0:
                print(folder.name, len(results), flush=True)
        return {
            "strength": strength,
            "success": sum(r["success"] for r in results),
            "gain": round(sum(r["gain"] for r in results) / len(results), 10),
            "rows": results,
        }


def decoder(model):
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(
        str(model),
        subfolder="vae",
        variant="fp16",
        dtype=torch.float32,
        use_safetensors=True,
        local_files_only=True,
    ).to(memory_format=torch.channels_last)
    require(
        vae.config.scaling_factor == SCALE and not vae.training, "unexpected decoder"
    )
    return vae


def experiment(args, *, run_type=Run):
    require(
        version("particle-sliders-vibe") == "0.5.0"
        and version("particle-sliders-core") == version("particlegan") == "0.20.1",
        "expected the release training stack",
    )
    require(torch.get_num_threads() == 1, "use one CPU thread")
    torch.use_deterministic_algorithms(True)
    menu = read_json(MENU)
    render.verify_model(args.model)
    vae = decoder(args.model)
    for key in sorted(
        menu["menus"],
        key=lambda k: max(
            menu["jobs"].index(j)
            for arm in ("before", "after")
            for j in menu["menus"][k][arm]
        ),
    ):
        bank, style, _ = key.split("/")
        study = menu["menus"][key]
        if args.cell and args.cell != f"{bank}-{style}":
            continue
        for arm in ("before", "after"):
            if args.arm and args.arm != arm:
                continue
            if arm == "after" and study[arm] == study["before"]:
                continue
            tag = f"{bank}-{style}-{arm}"
            print(args.stage, tag, flush=True)
            run = run_type(args.work / tag, args.source, args.cache, vae)
            raw = run.fit(study[arm])
            out = args.out / tag
            out.mkdir(parents=True, exist_ok=True)
            finished = read_json(run.root / "fit/finished.json")
            identity = {
                "menu": file_digest(MENU),
                "teachers": digest(study[arm]),
                "raw": raw["sha256"],
                "export": finished["export_v2"],
            }
            proof = out / "fit.json"
            if proof.exists():
                require(read_json(proof) == identity, "changed training result")
            else:
                write_json(proof, identity)
            if args.stage == "train":
                continue
            panels = [
                run.measure(
                    out / f"development-{s}", menu["development"], style, s, raw
                )
                for s in STRENGTHS
            ]
            best = max(panels, key=lambda p: (p["success"], p["gain"], -p["strength"]))
            decision = {
                "raw": identity["raw"],
                "panels": panels,
                "chosen": best["strength"],
            }
            target = out / "strength.json"
            if target.is_file():
                require(read_json(target) == decision, "changed development result")
            else:
                write_json(target, decision)
            print(tag, "strength", best["strength"], flush=True)
            if args.stage == "measure":
                final = run.measure(
                    out / "test", menu["test"], style, best["strength"], raw
                )
                print(
                    tag, "success", final["success"], "gain", final["gain"], flush=True
                )
                write_json(out / "test.json", final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "select", "measure"])
    for name in ("model", "cache", "source", "work", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cell")
    parser.add_argument("--arm", choices=("before", "after"))
    experiment(parser.parse_args())
