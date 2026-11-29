"""Select the product interpreter for a merge without importing its numerical stack."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import entry_points
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic


# Cold torch imports during concurrent jobs can take tens of seconds on shared hosts.
_DISCOVERY_TIMEOUT = 90


def _runtime_models():
    explicit = os.environ.get("PARTICLE_SLIDER_MERGE_CONFIG")
    default = (
        Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        / "particle-sliders/merge-models.json"
    )
    path = Path(explicit).expanduser() if explicit else default
    if not explicit and not path.exists():
        return {}
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or not isinstance(config.get("models"), dict):
        raise ValueError("merge runtime config requires a models object")
    models = {}
    for name, spec in config["models"].items():
        if not isinstance(spec, dict) or not name or not isinstance(spec.get("options", {}), dict):
            raise ValueError(f"invalid merge runtime config for {name!r}")
        python = spec.get("python")
        if not isinstance(python, str) or not python:
            raise ValueError(f"merge runtime for {name!r} requires a python path")
        # Keep the venv's executable path even when it symlinks to the OS interpreter.
        models[name] = (
            str((path.parent / Path(python).expanduser()).absolute()),
            spec.get("options", {}),
        )
    return models


def _discovery(python):
    deadline = monotonic() + _DISCOVERY_TIMEOUT
    try:
        proc = subprocess.run(
            [python, "-m", "particle_slider_merging.task", "--list"],
            capture_output=True,
            text=True,
            timeout=_DISCOVERY_TIMEOUT,
            check=False,
        )
        if proc.returncode:
            diagnostics = proc.stderr.strip().splitlines()
            raise ValueError(diagnostics[-1] if diagnostics else f"exit {proc.returncode}")
        response = json.loads(proc.stdout)
        if response.get("schema") != "particle-slider-merge-providers-v1":
            raise ValueError("unexpected merge discovery schema")
        if response.get("probe") != "callable_import":
            # Historical product runtimes advertised installed metadata. Resolve those
            # callables using the same pinned interpreter before offering their models.
            verified = subprocess.run(
                [python, str(Path(__file__).with_name("merge_probe.py"))],
                capture_output=True,
                text=True,
                timeout=max(0, deadline - monotonic()),
                check=True,
            )
            response = json.loads(verified.stdout)
        if not all(isinstance(response[k], list) for k in ("providers", "unavailable")):
            raise ValueError("invalid merge discovery result")
        return response, None
    except subprocess.TimeoutExpired:
        return {}, f"provider discovery timed out after {_DISCOVERY_TIMEOUT:g}s in {python}"
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        return {}, str(exc)


def _installed(models):
    available, unavailable = [], []
    runtimes = defaultdict(set)
    for ep in entry_points(group="particle_sliders.merge_backends"):
        if ep.name not in models:
            runtimes[sys.executable].add(ep.name)
    for name, (python, _) in models.items():
        runtimes[python].add(name)
    if runtimes:
        with ThreadPoolExecutor(max_workers=min(4, len(runtimes))) as pool:
            for python, (response, error) in zip(runtimes, pool.map(_discovery, runtimes)):
                matches = {v["model"]: v for v in response.get("providers", ())}
                failed = {v["model"]: v for v in response.get("unavailable", ())}
                for model in runtimes[python]:
                    route = {"runtime_python": python} if model in models else {}
                    if model in matches:
                        available.append({**matches[model], **route})
                    else:
                        reason = (
                            error or failed.get(model, {}).get("reason") or "provider is missing"
                        )
                        unavailable.append({"model": model, **route, "reason": reason})
    return {
        "schema": "particle-slider-merge-providers-v1",
        "probe": "callable_import",
        "providers": sorted(available, key=lambda v: v["model"]),
        "unavailable": sorted(unavailable, key=lambda v: v["model"]),
    }


def dispatch(args):
    models = _runtime_models()
    if args.list:
        if args.model or args.slider or args.out is not None or args.options is not None:
            raise ValueError("--list does not accept merge inputs")
        if args.runtime_python:
            result, error = _discovery(args.runtime_python)
            if error is not None:
                raise ValueError(f"merge runtime discovery failed: {error}")
        else:
            result = _installed(models)
        print(json.dumps(result, indent=2))
        return 0
    if not args.model or not args.slider or args.out is None:
        raise ValueError("provide --model, at least two --slider PATH STRENGTH inputs and --out")
    runtime, default_options = models.get(args.model, (None, {}))
    python = args.runtime_python or runtime
    options = json.loads(args.options.read_text()) if args.options else {}
    if not isinstance(options, dict):
        raise ValueError("merge options must be a JSON object")
    options = {**default_options, **options}
    with TemporaryDirectory(prefix="particle-merge-options-") as scratch:
        command = ["--model", args.model, "--out", str(args.out)]
        for path, weight in args.slider:
            command.extend(["--slider", path, weight])
        if options:
            path = Path(scratch) / "options.json"
            path.write_text(json.dumps(options, allow_nan=False))
            command.extend(["--options", str(path)])
        if python is not None:
            return subprocess.run(
                [python, "-m", "particle_slider_merging.task", *command]
            ).returncode
        try:
            from particle_slider_merging.task import main
        except ModuleNotFoundError as exc:
            if exc.name not in ("particle_slider_merging", "particle_slider_merging.task"):
                raise
            raise ValueError(
                "install particle-slider-merging or select the product's --runtime-python"
            ) from exc
        return main(command)
