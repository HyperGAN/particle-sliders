"""Native music render dispatch and shared ParticleGAN fitting."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import digest, file_digest, read_json, write_json
from .music_workflow import pin, ref_file


def verify_checkpoint(root, step, profile=None):
    folder = root / "fit" / f"{step:05d}"
    record = read_json(folder / "receipt.json")
    if record["step"] != step:
        raise ValueError("Music checkpoint is filed under the wrong step")
    if record.get("training") != profile:
        raise ValueError("Music checkpoint uses another training formulation")
    ref_file(root, record["raw"])
    ref_file(root, record["full"])
    return record


def freeze_targets(root, run, profile=None):
    import torch
    from safetensors.torch import load_file, save_file

    rows = [run.game.rows[index] for index in range(len(run.game.rows))]
    arrays = {
        "neutral": torch.cat([row.neutral for row in rows]).cpu().contiguous(),
        "positive": torch.cat([row.target for row in rows]).cpu().contiguous(),
    }
    if profile:
        from particle_sliders.anima_v2 import pair_condition
        actual = run.game.conditions
        if actual is None:
            actual = run.game.rows.conditions(torch.arange(len(rows)))
        expected = pair_condition(arrays["positive"], arrays["neutral"])
        if not torch.equal(actual.detach().cpu(), expected):
            raise ValueError("Music conditions must carry each target and its matched neutral")
    receipt = root / "fit-targets.json"
    if receipt.exists():
        saved = read_json(receipt)
        previous = load_file(ref_file(root, saved["targets"]))
        if (
            saved["rows_sha256"] != run.game.signature["rows_sha256"]
            or previous.keys() != arrays.keys()
            or any(
                not torch.equal(value, previous[key]) for key, value in arrays.items()
            )
        ):
            raise ValueError(
                "The reconstructed music teachers differ from the frozen responses"
            )
        return
    path = root / "fit-targets.safetensors"
    with TemporaryDirectory(dir=root) as staging:
        staged = Path(staging) / path.name
        save_file(arrays, staged)
        staged.replace(path)
    write_json(
        receipt,
        {"targets": pin(root, path), "rows_sha256": run.game.signature["rows_sha256"]},
    )


def train_raw(root, backend, options, rows, steps, seed, progress):
    from particle_sliders.lifecycle import SessionConfig
    from particle_sliders.response import open_response

    profile = None
    if options.get("formulation") is not None:
        from importlib.metadata import version
        from particle_sliders.anima_v2 import PROFILE, Cycle28Branch, PairedFormCritic, geometry
        if options["formulation"] != PROFILE or version("particlegan") != "0.16.2":
            raise ValueError("Expected the anima-2b-v2 music profile on ParticleGAN 0.16.2")
        profile = dict(formulation=PROFILE, particlegan="0.16.2", geometry=geometry())
    cohort = "music-vibe-" + file_digest(root / "fit-inputs.json")
    config = SessionConfig(
        backend, cohort, rows=rows, steps=steps, seed=seed, ema_decay=None, **options
    )
    fit = root / "fit"
    fit.mkdir(exist_ok=True)
    config_path = fit / "config.json"
    if config_path.exists() and read_json(config_path) != config.as_dict():
        raise ValueError("Music fit configuration changed")
    write_json(config_path, config.as_dict())
    stops = sorted({(steps * quarter + 3) // 4 for quarter in range(1, 5)})
    recorded = []
    for step in stops:
        if not (fit / f"{step:05d}").is_dir():
            break
        recorded.append(verify_checkpoint(root, step, profile))
    if any((fit / f"{step:05d}").exists() for step in stops[len(recorded) + 1 :]):
        raise ValueError("Music fit is missing a previously committed checkpoint")
    if len(recorded) == len(stops):
        ref_file(root, read_json(root / "fit-targets.json")["targets"])
    else:
        resume = ref_file(root, recorded[-1]["full"]) if recorded else None
        with open_response(config, resume=resume) as run:
            game = run.game
            if profile and (game.signature.get("pg_version") != "0.16.2" or not isinstance(game.critic, PairedFormCritic)
                    or not any(isinstance(m, Cycle28Branch) for m in game.network.modules())
                    or tuple(game.prior.z.shape) != (256, 4)
                    or game.sigma != .15 or game.response_scale != 1.
                    or game.recipe.effective_critic_formulation != "unified_v17"
                    or game.recipe.ema_decay != 0.):
                raise ValueError("Music game differs from its requested training formulation")
            freeze_targets(root, run, profile)
            for step in stops[len(recorded) :]:
                progress("fit", f"Training through update {step} of {steps}")
                run.train(stop_after=step)
                folder = fit / f"{step:05d}"
                with TemporaryDirectory(dir=fit, prefix=".update-") as staging:
                    staging = Path(staging)
                    files = {
                        "full": (staging / "training.pt"),
                        "raw": (staging / "adapter.pt"),
                    }
                    run.checkpoint(files["full"])
                    run.export_inference(files["raw"], selection="raw")
                    refs = {
                        name: dict(
                            pin(root, path),
                            path=str((folder / path.name).relative_to(root)),
                        )
                        for name, path in files.items()
                    }
                    receipt = dict(step=step, **refs)
                    if profile:
                        receipt["training"] = profile
                    write_json(staging / "receipt.json", receipt)
                    staging.rename(folder)
                recorded.append(verify_checkpoint(root, step, profile))
    return [dict(entry["raw"], step=entry["step"]) for entry in recorded]


class NativeMusicHost:
    def __init__(
        self,
        model,
        backend,
        sample_module,
        sample_options,
        train_options,
        identity,
        configure_training,
        teacher_rows,
        *,
        history=False,
    ):
        self.model, self.backend, self.sample_module = model, backend, sample_module
        self.sample_options, self.train_options = sample_options, train_options
        self.configure_training, self.rows = configure_training, teacher_rows
        self.identity = dict(
            id=model,
            **identity,
            sampler=sample_module,
            fit_options_sha256=digest(train_options),
        )
        if train_options.get("formulation") is not None:
            from particle_sliders.anima_v2 import PROFILE, geometry
            if train_options["formulation"] != PROFILE:
                raise ValueError("Unknown native music formulation")
            self.identity.update(formulation=PROFILE, geometry=geometry())
        self.history = history

    def render(self, settings, out, artifact):
        request = {
            "model": self.model,
            "options": self.sample_options,
            "output": str(out),
            "scene": {
                "prompt": settings["caption"],
                "lyrics": settings["lyrics"],
                "seed": settings["seed"],
                "duration_sec": settings["seconds"],
            },
            "strength": settings["strength"],
            "adapter": str(artifact) if artifact else None,
            "strict_music_vibe": True,
            "semantic_history": self.history and artifact is None,
        }
        # Model stages own a short-lived process. The frozen renderer and the
        # training game never overlap in GPU memory.
        result = subprocess.run(
            [sys.executable, "-m", self.sample_module],
            text=True,
            input=json.dumps(request),
            stdout=subprocess.PIPE,
            check=True,
        )
        receipt = json.loads(result.stdout)
        if Path(receipt["output"]).resolve() != out.resolve():
            raise ValueError("The sampler returned a different music output")
        if request["semantic_history"] and not receipt.get("semantic_history"):
            raise ValueError("The sampler omitted the judged semantic continuation")
        return receipt.get("semantic_history")

    def fit(self, root, rows, steps, seed, progress):
        self.configure_training()
        return train_raw(
            root, self.backend, self.train_options, rows, steps, seed, progress
        )


def check_native_sampler(module, model, options):
    result = subprocess.run(
        [sys.executable, "-m", module, "--check"],
        text=True,
        input=json.dumps({"model": model, "options": options}),
        stdout=subprocess.PIPE,
        check=True,
    )
    if json.loads(result.stdout).get("ready") is not True:
        raise ValueError("The native music sampler is unavailable")
