"""Train from immutable fields with the product's stock ParticleGAN implementation."""
from contextlib import nullcontext
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from . import digest, file_digest, read_json, weight_export, write_json
from .image_run import pin
from .image_targets import TrainingRows, save_tensors

UPDATES, HORIZON, SEED = 448, 1024, 1


def export_raw(adapter, path, **provenance):
    # The product exporter requires a fresh path. Compare an interrupted export
    # with the weights reconstructed from the final FULL before adopting it.
    with TemporaryDirectory(dir=path.parent) as directory:
        candidate = Path(directory) / path.name
        adapter.export(candidate, **provenance)
        try:
            os.link(candidate, path)
        except FileExistsError:
            if file_digest(candidate) != file_digest(path):
                raise ValueError("existing RAW differs from the final checkpoint") from None
    return pin(path)


def export_sidecars(manifest, raw_hash, initialization):
    return {
        ".engine.json": dict(**manifest, regularizer_calls=manifest["updates"], sha256=raw_hash),
        ".scoped.json": dict(initialization=initialization, sha256=raw_hash),
    }


def verify_finished(done, path, manifest, fingerprint):
    saved = read_json(done)
    if saved["manifest"] != fingerprint or saved["raw"] != pin(path):
        raise ValueError("frozen adapter changed")
    weight_export.verify(path, saved.get("export_v2"), policy=manifest.get("export_policy"))
    if "sidecars" in saved:
        hashes = {suffix: file_digest(path.with_suffix(suffix)) for suffix in (".engine.json", ".scoped.json")}
        if hashes != saved["sidecars"]:
            raise ValueError("frozen adapter sidecars changed")
    else:
        # A 0.3.0 receipt pinned only the RAW. Validate the original sidecars
        # against the fit's recorded recipe and initialization.
        init_path = path.parent / "initialization.json"
        if init_path.exists():
            initialization = read_json(init_path)
        else:
            checkpoint = torch.load(path.parent / "FULL.pt", map_location="cpu", weights_only=False)
            if checkpoint["manifest"] != fingerprint:
                raise ValueError("checkpoint belongs to a different training manifest")
            initialization = checkpoint["initialization"]
        expected = export_sidecars(manifest, saved["raw"]["sha256"], initialization)
        for suffix, contents in expected.items():
            if read_json(path.with_suffix(suffix)) != contents:
                raise ValueError("frozen adapter sidecars changed")
    return saved["raw"]


def check_checkpoint(run, reader, step, fingerprint):
    """Check finished native renders with the in-training adapter attached."""
    from .image_integrity import check
    from .image_judge import raw_image

    path = run.root / "fit" / "screens" / f"{step}.json"
    binding = dict(manifest=fingerprint, step=step)
    failure = f"No intact native render for image training screen at step {step}"

    def finish_screen(examples):
        outcomes = [row["structure"]["status"] for row in examples if "on" in row]
        if "pass" in outcomes:
            status = "pass"
        elif "unmeasured" in outcomes:
            status = "unmeasured"
        else:
            status = "failed"
        write_json(path, dict(binding=binding, status=status, examples=examples))
        if status == "failed":
            raise ValueError(failure)
        if status == "unmeasured":
            raise ValueError(f"Unmeasured native render for image training screen at step {step}")

    measured_baselines = {}
    if path.is_file():
        saved = read_json(path)
        if saved["binding"] != binding:
            raise ValueError("Training screen belongs to another fit")
        if saved["status"] == "pass":
            return
        examples = saved["examples"]
        trials = [row for row in examples if "on" in row]
        if trials:
            # The screen has a matched OFF and saved ON images. Their individual
            # readings disambiguate old receipts that also called uncertainty "failed".
            if all(row["structure"]["status"] == "fail" for row in trials):
                raise ValueError(failure)
            for row in trials:
                if row["structure"]["status"] == "unmeasured":
                    row["structure"] = check(reader, raw_image(row["on"]))
                    if row["structure"]["status"] == "pass":
                        break
            return finish_screen(examples)
        measured_baselines = {digest(row["off"]): row["baseline"] for row in examples
                              if row["baseline"]["status"] == "fail"}

    # Rotate the held-back scene each quarter and select an intact baseline.
    scene = run.grid["watched"][(step // (UPDATES // 4) - 1) % len(run.grid["watched"])]
    examples = []
    for attempt in range(4):
        seed = scene["seed"] + attempt * 104729
        off = run.image(scene["neutral"], seed)
        baseline = measured_baselines.get(digest(off)) or check(reader, raw_image(off))
        examples.append(dict(off=off, baseline=baseline))
        if baseline["status"] == "pass":
            break
    else:
        write_json(path, dict(binding=binding, status="unmeasured", examples=examples))
        raise ValueError(f"No intact baseline for image training screen at step {step}")
    # A damaged render at unit strength can still calibrate at a smaller alpha.
    for strength in (1., .25, 1/32):
        ref = run.image(scene["neutral"], seed, raw=digest(binding), strength=strength)
        decision = check(reader, raw_image(ref))
        examples.append(dict(strength=strength, on=ref, structure=decision))
        if decision["status"] == "pass":
            break
    finish_screen(examples)


_HOST_DEFAULT = object()


def train(run, shards, reader, *, formulation=_HOST_DEFAULT):
    from particle_sliders.engine import DEFAULT_PRESET

    host = run.host
    root = run.root / "fit"
    root.mkdir(exist_ok=True)
    manifest = dict(model=host.runtime.identity, teacher_shards=[s["shard"]["sha256"] for s in shards],
                    preset=DEFAULT_PRESET, particlegan=version("particlegan"), updates=UPDATES, horizon=HORIZON,
                    seed=SEED, batch_size=2, ema_decay=None)
    manifest_path = root/"manifest.json"
    policy = weight_export.fit_policy(manifest_path)
    if policy:
        manifest["export_policy"] = policy
    capable = getattr(host, "training_formulation", None)
    if manifest_path.exists():
        saved_formulation = read_json(manifest_path).get("formulation")
        if formulation is not _HOST_DEFAULT and formulation != saved_formulation:
            raise ValueError("Saved image training formulation differs from the requested fit")
        formulation = saved_formulation
    elif formulation is _HOST_DEFAULT:
        formulation = capable
    if formulation is not None:
        from particle_sliders import anima_v2, joint2
        formulation_profile = {anima_v2.PROFILE: anima_v2, joint2.PROFILE: joint2}.get(formulation)
        if formulation_profile is None or capable != formulation:
            raise ValueError("Image host does not implement the requested formulation")
        if (manifest["particlegan"] != formulation_profile.PG_VERSION
                or manifest["preset"] != formulation_profile.PRESET):
            raise ValueError(f"Expected the native {formulation} ParticleGAN {formulation_profile.PG_VERSION} "
                             f"{formulation_profile.PRESET} recipe")
        g, d, bank = host.rates
        manifest.update(formulation=formulation, geometry=formulation_profile.geometry(), rate_source=host.rate_source)
    else:
        g, d, bank = getattr(host, "legacy_rates", host.rates)
        manifest["rate_source"] = getattr(host, "legacy_rate_source", host.rate_source)
    manifest.update(g=g, d=d, bank=bank)
    fingerprint = digest(manifest)
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("training inputs or recipe changed")
    write_json(manifest_path,manifest)
    raw_path = root / f"RAW{UPDATES}.safetensors"
    done = root / "finished.json"
    if done.exists():
        return verify_finished(done, raw_path, manifest, fingerprint)

    rows = TrainingRows(host, shards)
    ckpt = root/"FULL.pt"
    initial = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt.exists() else None
    if initial and initial["manifest"] != fingerprint:
        raise ValueError("checkpoint belongs to a different training manifest")
    kwargs = dict(lr=g, d_lr_mult=d/g, prior_lr_mult=bank/g)
    native = host.game(rows, None if formulation else rows.features(), initial, SEED, HORIZON, kwargs,
                       **({"formulation": formulation} if hasattr(host, "training_formulation") else {}))
    with native as (game,adapter,critic,report):
        if formulation:
            from particle_sliders import joint2
            from particle_sliders.anima_v2_game import AnimaV2Game
            from particle_sliders.joint2_game import Joint2Game
            expected = Joint2Game if formulation == joint2.PROFILE else AnimaV2Game
            if not isinstance(game, expected) or game.critic is not critic:
                raise ValueError("Image game does not match the paired formulation in its manifest")
        if (game.recipe.effective_critic_formulation != DEFAULT_PRESET
                or game.recipe.reg_every != 1 or game.recipe.ema_decay != 0.):
            raise ValueError("expected stock ParticleGAN regularization and live weights")
        def checkpoint(metrics):
            step = game.completed_steps
            save_tensors(ckpt, dict(manifest=fingerprint,game=game.state_dict(),adapter=adapter.state_dict(),
                                    critic=critic.state_dict(),initialization=report,metrics=metrics))
            record = dict(step=step, budget=UPDATES, metrics=metrics)
            write_json(root/"updates"/f"{step:04}.json",record)
            if step and step % (UPDATES//4) == 0:
                snapshot = root/f"FULL{step}.pt"
                if not snapshot.exists():
                    os.link(ckpt,snapshot)
                write_json(root/"progress.json",record)
                # Screen the final candidate inside its export context below.
                if step < UPDATES or not policy:
                    check_checkpoint(run, reader, step, fingerprint)
                print(f"training {step}/{UPDATES}",flush=True)
        if initial:
            game.load_state_dict(initial["game"])
            # Recover the receipt if interrupted between saving state and writing its cursor.
            checkpoint(initial["metrics"])
            del initial
        else:
            for i in (0, rows.count-1):
                if not torch.equal(game.evaluate(i).cpu(), rows[i].neutral.cpu()):
                    raise ValueError("zero-output adapter changed native prediction")
            write_json(root/"initialization.json", report)
            checkpoint({})
        while game.completed_steps < UPDATES:
            checkpoint(game.step())
        calls = game.opt_d.record.calls
        if calls != UPDATES or game.completed_steps != UPDATES:
            raise RuntimeError("training update/regularizer accounting differs from declared budget")
        profile = host.raw_profile if formulation else getattr(host, "legacy_raw_profile", host.raw_profile)
        normalization = dict(profile=profile, ema_decay=None)
        if formulation:
            normalization.update(formulation=formulation, geometry=manifest["geometry"])
        context = nullcontext()
        if policy:
            from particle_sliders.export_v2 import export_weights

            # All positions on both trajectories belong to the same teacher.
            context = export_weights(game, policy=policy, adapter=adapter,
                                     groups=lambda i, row: i // rows.count)
        with context as proof:
            if policy:
                check_checkpoint(run, reader, UPDATES, fingerprint)
            raw = export_raw(adapter, raw_path, model_identity=host.runtime.identity,
                             normalization=normalization,
                             manifest_hash=fingerprint, step=UPDATES)
        finished = dict(manifest=fingerprint, raw=raw)
        if policy:
            finished["export_v2"] = weight_export.bind(raw_path, proof)
        hashes = {}
        for suffix, contents in export_sidecars(manifest, raw["sha256"], report).items():
            path = raw_path.with_suffix(suffix)
            write_json(path, contents)
            hashes[suffix] = file_digest(path)
        write_json(done, dict(finished, sidecars=hashes))
    rows.load.cache_clear()
    return raw
