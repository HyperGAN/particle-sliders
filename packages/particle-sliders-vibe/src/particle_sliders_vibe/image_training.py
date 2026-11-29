"""Train from immutable fields with the product's stock ParticleGAN implementation."""
import os
from importlib.metadata import version
import torch

from . import digest, read_json, write_json
from .image_run import pin
from .image_targets import TrainingRows, save_tensors

UPDATES, HORIZON, SEED = 448, 1024, 1


def check_checkpoint(run, reader, step, fingerprint):
    """Check finished native renders with the in-training adapter attached."""
    from .image_integrity import check
    from .image_judge import raw_image

    path = run.root / "fit" / "screens" / f"{step}.json"
    binding = dict(manifest=fingerprint, step=step)
    if path.is_file():
        saved = read_json(path)
        if saved["binding"] != binding:
            raise ValueError("Training screen belongs to another fit")
        if saved["status"] == "pass":
            return
    # A damaged render at unit strength can still calibrate at a smaller alpha.
    # Rotate the held-back scene at each quarter. Check the baseline at the same seed.
    scene = run.grid["watched"][(step // (UPDATES // 4) - 1) % len(run.grid["watched"])]
    examples = []
    for attempt in range(4):
        seed = scene["seed"] + attempt * 104729
        off = run.image(scene["neutral"], seed)
        baseline = check(reader, raw_image(off))
        examples.append(dict(off=off, baseline=baseline))
        if baseline["status"] == "pass":
            break
    else:
        write_json(path, dict(binding=binding, status="unmeasured", examples=examples))
        raise ValueError(f"No intact baseline for image training screen at step {step}")
    for strength in (1., .25, 1/32):
        ref = run.image(scene["neutral"], seed, raw=digest(binding), strength=strength)
        decision = check(reader, raw_image(ref))
        examples.append(dict(strength=strength, on=ref, structure=decision))
        if decision["status"] == "pass":
            write_json(path, dict(binding=binding, status="pass", examples=examples))
            return
    write_json(path, dict(binding=binding, status="failed", examples=examples))
    raise ValueError(f"No intact native render for image training screen at step {step}")


def train(run, shards, reader):
    host = run.host
    root = run.root / "fit"
    root.mkdir(exist_ok=True)
    g,d,bank = host.rates
    manifest = dict(model=host.runtime.identity, teacher_shards=[s["shard"]["sha256"] for s in shards],
                    preset="empf", particlegan=version("particlegan"), updates=UPDATES, horizon=HORIZON,
                    seed=SEED, batch_size=2, g=g, d=d, bank=bank, rate_source=host.rate_source, ema_decay=None)
    fingerprint = digest(manifest)
    manifest_path = root/"manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("training inputs or recipe changed")
    write_json(manifest_path,manifest)
    raw_path = root / f"RAW{UPDATES}.safetensors"
    done = root / "finished.json"
    if done.exists():
        saved = read_json(done)
        if saved["manifest"] != fingerprint or saved["raw"] != pin(raw_path):
            raise ValueError("frozen adapter changed")
        return saved["raw"]

    rows = TrainingRows(host, shards)
    ckpt = root/"FULL.pt"
    initial = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt.exists() else None
    if initial and initial["manifest"] != fingerprint:
        raise ValueError("checkpoint belongs to a different training manifest")
    kwargs = dict(lr=g, d_lr_mult=d/g, prior_lr_mult=bank/g)
    with host.game(rows, rows.features(), initial, SEED, HORIZON, kwargs) as (game,adapter,critic,report):
        if game.recipe.reg_every != 1 or game.recipe.ema_decay != 0.:
            raise ValueError("expected stock EMPF regularization and live weights")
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
        calls = game.opt_d.state_dict()["regularizer"]["record"]["calls"]
        if calls != UPDATES or game.completed_steps != UPDATES:
            raise RuntimeError("training update/regularizer accounting differs from declared budget")
        adapter.export(raw_path, model_identity=host.runtime.identity,
                       normalization=dict(profile=host.raw_profile,ema_decay=None), manifest_hash=fingerprint, step=UPDATES)
        raw = pin(raw_path)
        write_json(raw_path.with_suffix(".engine.json"),dict(**manifest,regularizer_calls=calls,sha256=raw["sha256"]))
        write_json(raw_path.with_suffix(".scoped.json"),dict(initialization=report,sha256=raw["sha256"]))
        write_json(done,dict(manifest=fingerprint,raw=raw))
    rows.load.cache_clear()
    return raw
