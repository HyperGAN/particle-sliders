"""Native music render dispatch and shared ParticleGAN fitting."""

from contextlib import nullcontext
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import digest, file_digest, read_json, weight_export, write_json
from .music_workflow import pin, ref_file


def verify_checkpoint(root, step, profile=None, *, export_policy=None):
    folder = root / "fit" / f"{step:05d}"
    record = read_json(folder / "receipt.json")
    if record["step"] != step:
        raise ValueError("Music checkpoint is filed under the wrong step")
    if record.get("training") != profile:
        raise ValueError("Music checkpoint uses another training formulation")
    raw = ref_file(root, record["raw"])
    weight_export.verify(raw, record.get("export_v2"), policy=export_policy)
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


def write_candidate(run, path, model, *, metadata=None):
    """Snapshot joint2 weights without a serving dose alongside the recovery state."""
    from particle_sliders import joint2, joint2_audio
    from particle_sliders.joint2_game import Joint2Game
    from safetensors.torch import save_file

    game = run.game
    if not isinstance(game, Joint2Game) or not 0 < game.completed_steps <= game.recipe.total_steps:
        raise ValueError("Expected a trained joint2 checkpoint")
    native = game.backend
    if not isinstance(native.slider, joint2_audio.AudioSlider) or game.signature["formulation"] != joint2.geometry():
        raise ValueError("Expected the joint2 native music projections")
    record = dict(
        format=joint2_audio.FORMAT,
        model=model,
        base=native.model_identity,
        formulation=game.signature["formulation"],
        targets=native.slider.targets,
        completed_steps=game.completed_steps,
        init_receipt_sha256=hashlib.sha256(json.dumps(
            game.initialization_receipt, sort_keys=True, allow_nan=False
        ).encode()).hexdigest(),
        pg_version=game.signature["pg_version"],
        pg_sources_sha256=game.signature["pg_sources_sha256"],
    )
    state = {key: value.detach().float().contiguous().cpu()
             for key, value in native.slider.state_dict().items()}
    save_file(state, str(path), metadata={**(metadata or {}), "audio_slider": json.dumps(record, sort_keys=True)})


def _song_groups(rows, count):
    """Keep a song's matched histories, trajectories and native taps together."""
    if not rows or not count or count % len(rows):
        raise ValueError("Music response bank does not match its frozen teacher rows")
    def key(row):
        if row.get("lyrics"):
            return row["lyrics"]
        if "neutral_ids" in row:
            prefix = len(row["neutral_ids"]) - row.get("history_tokens", 0)
            if not 0 < prefix <= len(row["neutral_ids"]):
                raise ValueError("Invalid music history length")
            return row["neutral_ids"][:prefix]
        return (row["neutral"], row["positive"])

    return [digest(key(row)) for row in rows for _ in range(count // len(rows))]


def train_raw(root, backend, options, rows, steps, seed, progress, *, open_fit=None, export=None):
    from particle_sliders.lifecycle import SessionConfig, read_packet
    from particle_sliders.response import open_response

    profile = None
    if options.get("formulation") is not None:
        from importlib.metadata import version
        from particle_sliders import anima_v2, joint2
        from particle_sliders.anima_v2_game import AnimaV2Game
        from particle_sliders.joint2_game import Joint2Game
        formulation = options["formulation"]
        source = {anima_v2.PROFILE: anima_v2, joint2.PROFILE: joint2}.get(formulation)
        if source is None or version("particlegan") != source.PG_VERSION:
            raise ValueError(f"Expected the {joint2.PROFILE} music profile on ParticleGAN {joint2.PG_VERSION}")
        game_type = Joint2Game if formulation == joint2.PROFILE else AnimaV2Game
        profile = dict(formulation=formulation, particlegan=source.PG_VERSION, geometry=source.geometry())
    cohort = "music-vibe-" + file_digest(root / "fit-inputs.json")
    config = SessionConfig(
        backend, cohort, rows=rows, steps=steps, seed=seed, ema_decay=None, **options
    )
    fit = root / "fit"
    fit.mkdir(exist_ok=True)
    config_path = fit / "config.json"
    policy = weight_export.fit_policy(config_path)
    saved_config = config.as_dict()
    if policy:
        saved_config["export_policy"] = policy
    if config_path.exists() and read_json(config_path) != saved_config:
        raise ValueError("Music fit configuration changed")
    write_json(config_path, saved_config)

    def checked(step):
        return verify_checkpoint(root, step, profile, export_policy=policy if step == steps else None)

    stops = sorted({(steps * quarter + 3) // 4 for quarter in range(1, 5)})
    recorded = []
    for step in stops:
        if not (fit / f"{step:05d}").is_dir():
            break
        recorded.append(checked(step))
    if any((fit / f"{step:05d}").exists() for step in stops[len(recorded) + 1 :]):
        raise ValueError("Music fit is missing a previously committed checkpoint")
    if len(recorded) == len(stops):
        ref_file(root, read_json(root / "fit-targets.json")["targets"])
    else:
        resume = ref_file(root, recorded[-1]["full"]) if recorded else None
        if open_fit:
            session = open_fit(config)
        else:
            session = open_response(config, resume=resume)
        with session as run:
            if open_fit and resume:
                run.restore(read_packet(resume))
            game = run.game
            if profile and (not isinstance(game, game_type) or game.recipe.ema_decay != 0.):
                raise ValueError("Music game differs from its requested training formulation")
            freeze_targets(root, run, profile)
            for step in stops[len(recorded) :]:
                def update(metrics):
                    progress("fit", f"Trained {metrics['step']} of {steps} updates")

                progress("fit", f"Trained {game.completed_steps} of {steps} updates")
                run.train(stop_after=step, on_step=update)
                folder = fit / f"{step:05d}"
                with TemporaryDirectory(dir=fit, prefix=".update-") as staging:
                    staging = Path(staging)
                    files = {
                        "full": (staging / "training.pt"),
                        "raw": staging / ("adapter.safetensors" if export else "adapter.pt"),
                    }
                    run.checkpoint(files["full"])
                    # Only the final update can enter music strength selection.
                    context = nullcontext()
                    if policy and step == steps:
                        from particle_sliders.export_v2 import export_weights

                        context = export_weights(game, policy=policy, groups=_song_groups(rows, len(game.rows)),
                                                 observation=run.binding.observation)
                    with context as proof:
                        if export:
                            export(run, files["raw"])
                        else:
                            run.export_inference(files["raw"], selection="raw")
                    refs = {
                        name: dict(
                            pin(root, path),
                            path=str((folder / path.name).relative_to(root)),
                        )
                        for name, path in files.items()
                    }
                    receipt = dict(step=step, **refs)
                    if policy and step == steps:
                        receipt["export_v2"] = weight_export.bind(files["raw"], proof)
                    if profile:
                        receipt["training"] = profile
                    write_json(staging / "receipt.json", receipt)
                    staging.rename(folder)
                recorded.append(checked(step))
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
        open_fit=None,
        export=None,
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
            from particle_sliders import anima_v2, joint2
            source = {anima_v2.PROFILE: anima_v2, joint2.PROFILE: joint2}.get(train_options["formulation"])
            if source is None:
                raise ValueError("Unknown native music formulation")
            self.identity.update(formulation=source.PROFILE, geometry=source.geometry())
        self.history = history
        self.open_fit, self.export = open_fit, export
        if export:
            self.identity["native_export"] = "calibrated-audio-v1"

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
            "music_candidate": bool(artifact and settings.get("raw") and not settings.get("published")),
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
        try:
            return train_raw(
                root, self.backend, self.train_options, rows, steps, seed, progress,
                open_fit=self.open_fit, export=self.export,
            )
        finally:
            # The waveform sampler is another process. Release the training
            # allocator before loading its decoder on the same GPU.
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()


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
