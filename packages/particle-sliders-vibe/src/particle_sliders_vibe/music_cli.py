"""Train or replay a music vibe with an explicit local native product."""

import argparse
import json
from importlib import import_module
from pathlib import Path

from . import read_json, weight_export
from .music_judge import JUDGE, WRITER
from .music_workflow import MusicVibeRun, ref_file

PRODUCTS = {
    "ace-music-v1-flash": "ace_sliders.vibe",
    "minimax-music3": "music3.vibe",
    "yue2-3b": "yue2_sliders.vibe",
    "yue2-ftw-4.6b": "yue2_sliders.ftw_vibe",
}


def host_for(model, options, *, check=False):
    module = PRODUCTS.get(model)
    if module is None:
        raise ValueError(f"Unknown music model {model!r}. Choose from {list(PRODUCTS)}")
    return import_module(module).host(options, check=check)


def train(model, options, directory, vibe, *, progress=None, **settings):
    saved = Path(directory) / "spec.json"
    if saved.is_file():
        formulation = read_json(saved)["product"].get("formulation")
        if "formulation" in options and options["formulation"] != formulation:
            raise ValueError("Saved music fit uses a different training formulation")
        options = dict(options, formulation=formulation)
    host = host_for(model, options, check=True)
    attempts = settings.pop("max_attempts", 48)
    retry_pending = settings.pop("retry_pending", False)
    run = MusicVibeRun(directory, host, vibe, progress=progress, **settings)
    return run.fit_and_qualify(attempts, retry_pending=retry_pending)


def replay(model, options, outcome_path, out, *, prompt=None, lyrics=None, seed=None):
    outcome_path = Path(outcome_path).resolve(strict=True)
    root = outcome_path.parent
    outcome = read_json(outcome_path)
    host = host_for(model, dict(options, formulation=outcome["model"].get("formulation")), check=True)
    if (
        outcome["schema"] != "particle-music-vibe-outcome-v1"
        or (outcome["model"] != host.identity and outcome["model"] not in getattr(host, "previous_identities", ()))
        or outcome["selection"] != "raw"
    ):
        raise ValueError(
            "The outcome belongs to another music model, sampler or fit cohort"
        )
    recorded = outcome["samples"][0]["case"]
    provided = [prompt, lyrics, seed]
    if any(value is None for value in provided) and any(
        value is not None for value in provided
    ):
        raise ValueError(
            "Supply prompt, lyrics and seed together for a new music sample"
        )
    settings = {
        "caption": recorded["neutral"] if prompt is None else prompt,
        "lyrics": recorded["lyrics"] if lyrics is None else lyrics,
        "seed": recorded["seed"] if seed is None else seed,
        "seconds": outcome["seconds"],
        "strength": 1.0 if "adapter" in outcome else outcome["strength"],
    }
    out = Path(out).resolve()
    if out.exists() or out.suffix != ".mp3":
        raise ValueError("Choose a new MP3 output path")
    artifact = ref_file(root, outcome.get("adapter", outcome["raw"]))
    proof = outcome.get("export_v2")
    weight_export.verify(artifact, proof, policy=proof["policy"] if proof else None)
    host.render(settings, out, artifact)
    return out


def product_main(model, argv=None):
    """Product shortcut, with the same options, budgets and recovery as train."""
    import sys
    return main(["train", *(sys.argv[1:] if argv is None else argv)], product=model)


def main(argv=None, *, product=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="collect, train, choose a playback strength and save previews")
    play = commands.add_parser(
        "replay", help="replay a qualified adapter with the native sampler"
    )
    for command in (fit, play):
        if product:
            command.set_defaults(model=product)
        else:
            command.add_argument("--model", choices=PRODUCTS, required=True)
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("--options", type=Path, help="JSON file with native runtime options")
        if not product or product.startswith("yue2-"):
            source.add_argument("--cache-dir", type=Path, help="Local YuE2 and VAE snapshot cache")
        if not product or not product.startswith("yue2-"):
            source.add_argument("--model-dir", type=Path, help="Local ACE Music or MiniMax Music3 checkpoint")
        command.add_argument("--device", help="Override the local device")
        command.add_argument("--out", type=Path, required=True)
    fit.add_argument("--vibe", required=True)
    fit.add_argument("--steps", type=int, default=128)
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--teachers", type=int, default=12)
    fit.add_argument(
        "--review-after", "--max-attempts", dest="max_attempts", type=int, default=48,
        help="Scene target for adjusting the teacher cutoff (default 48). Collection continues until full.",
    )
    fit.add_argument("--panel-size", type=int, default=4)
    fit.add_argument(
        "--seconds", type=int, help="Listening interval (12 seconds for a new run)"
    )
    fit.add_argument("--minimum", type=float, default=0.75)
    fit.add_argument("--writer", default=WRITER)
    fit.add_argument("--judge", default=JUDGE)
    fit.add_argument("--retry-pending", action="store_true")
    play.add_argument("--outcome", type=Path, required=True)
    play.add_argument("--prompt")
    play.add_argument("--lyrics")
    play.add_argument("--seed", type=int)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    model, out = args.pop("model"), args.pop("out")
    path = args.pop("options")
    cache, root, device = args.pop("cache_dir", None), args.pop("model_dir", None), args.pop("device")
    if path:
        options = read_json(path)
        if not isinstance(options, dict):
            parser.error("Runtime options must be a JSON object")
    elif model.startswith("yue2-") and cache:
        options = {"cache_dir": str(cache)}
    elif not model.startswith("yue2-") and root:
        options = {"model_dir": str(root)}
    else:
        parser.error("Use --cache-dir for YuE2 or --model-dir for ACE Music and Music3")
    if device:
        options["device"] = device
    if command == "train":
        import sys

        result = train(
            model,
            options,
            out,
            progress=lambda _stage, message: print(
                message, file=sys.stderr, flush=True
            ),
            **args,
        )
        print(
            json.dumps(
                {
                    "outcome": str(out.resolve() / "outcome.json"),
                    **({"adapter": str(out.resolve() / result["adapter"]["path"])} if "adapter" in result else {}),
                    "strength": result["strength"],
                    "development_gain": result["development_gain"],
                }
            )
        )
    else:
        print(replay(model, options, args.pop("outcome"), out, **args))


if __name__ == "__main__":
    main()
