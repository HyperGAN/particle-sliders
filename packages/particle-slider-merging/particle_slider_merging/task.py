"""Fit an installed model's native merge and atomically publish one slider."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from importlib.metadata import entry_points
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from safetensors import SafetensorError, safe_open

from .union import file_hash, read_manifest, strength

GROUP = "particle_sliders.merge_backends"


def discovery():
    """Test each distinct product entry point once without constructing a model."""
    entries = sorted(entry_points(group=GROUP), key=lambda ep: (ep.name, ep.value))
    names = {}
    for ep in entries:
        names[ep.name] = names.get(ep.name, 0) + 1
    checked, available, unavailable = {}, [], []
    for ep in entries:
        item = {"model": ep.name, "provider": ep.value}
        if names[ep.name] != 1:
            unavailable.append({**item, "reason": "multiple providers registered for this model"})
            continue
        if ep.value not in checked:
            try:
                if not callable(ep.load()):
                    raise TypeError("registered merge provider must be callable")
                checked[ep.value] = None
            except Exception as exc:
                # A broken optional native dependency belongs to this provider only.
                checked[ep.value] = f"{type(exc).__name__}: {exc}"
        if checked[ep.value] is None:
            available.append(item)
        else:
            unavailable.append({**item, "reason": checked[ep.value]})
    return {
        "schema": "particle-slider-merge-providers-v1",
        "probe": "callable_import",
        "providers": available,
        "unavailable": unavailable,
    }


def _provider(model):
    matches = list(entry_points(group=GROUP, name=model))
    if len(matches) != 1:
        reason = "missing" if not matches else "ambiguous"
        raise ValueError(
            f"{reason} installed merge provider for {model!r}; run particle-slider merge --list"
        )
    fn = matches[0].load()
    if not callable(fn):
        raise TypeError(f"merge provider for {model!r} must be callable")
    return fn


def open_merged_inference(artifact, **request):
    """Open a saved exact union through its installed native product reader."""
    model = read_manifest(artifact)["model"]
    opener = getattr(_provider(model), "open_inference", None)
    if not callable(opener):
        raise ValueError(
            f"{model!r} has no core inference session opener; use its native slider loader"
        )
    return opener(artifact, **request)


def merge(model, sources, output, *, options=None, provider=None):
    """Merge ordered (local path, signed strength) pairs in the product runtime."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("merge requires a model ID")
    options = {} if options is None else options
    if not isinstance(options, dict):
        raise TypeError("merge options must be a JSON object")
    json.dumps(options, allow_nan=False)
    out = Path(output).expanduser().absolute()
    if out.suffix != ".safetensors":
        raise ValueError("merge output must end in .safetensors")
    if os.path.lexists(out):
        raise FileExistsError(f"merge output already exists: {out}")
    fn = provider if provider is not None else _provider(model)
    active = []
    for source, weight in sources:
        weight = strength(weight)
        if not weight:
            continue
        path = Path(source).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"merge source must be a regular file: {path}")
        active.append({"path": str(path), "sha256": file_hash(path), "weight": weight})
    if len(active) < 2:
        raise ValueError("merge requires at least two active sources")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".particle-merge-") as scratch:
        candidate = Path(scratch) / out.name
        request = {
            "schema": "particle-slider-merge-v1",
            "model": model,
            "sources": active,
            "output": str(candidate),
            "options": options,
        }
        evidence = fn(deepcopy(request))
        if (
            not isinstance(evidence, dict)
            or not isinstance(evidence.get("method"), str)
            or not evidence["method"]
            or not isinstance(evidence.get("scores"), dict)
        ):
            raise ValueError("merge provider must return method and scores")
        if candidate.is_symlink() or not candidate.is_file():
            raise ValueError("merge provider did not write its single native adapter")
        with safe_open(str(candidate), framework="np") as validated:
            if not validated.keys():
                raise ValueError("merge provider returned an empty safetensors archive")
        for source in active:
            if file_hash(source["path"]) != source["sha256"]:
                raise ValueError("merge source changed during execution")
        receipt = {
            **evidence,
            "schema": "particle-slider-merge-result-v1",
            "model": model,
            "sources": active,
            "output": str(out),
            "size_bytes": candidate.stat().st_size,
            "sha256": file_hash(candidate),
        }
        json.dumps(receipt, allow_nan=False)
        # Candidate and destination share a filesystem. Only one concurrent publish can succeed.
        os.link(candidate, out)
    return receipt


@contextmanager
def _provider_output():
    """Reserve stdout for the JSON receipt, including subprocess/native provider logs."""
    sys.stdout.flush()
    fd = os.dup(1)
    try:
        os.dup2(2, 1)
        yield
    finally:
        sys.stdout.flush()
        os.dup2(fd, 1)
        os.close(fd)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="particle-slider merge", description=__doc__)
    parser.add_argument(
        "--list", action="store_true", help="list registered model IDs and providers"
    )
    parser.add_argument("--model", help="registered product model ID")
    parser.add_argument(
        "--slider",
        nargs=2,
        action="append",
        metavar=("PATH", "STRENGTH"),
        help="local slider path and signed strength; repeat in rack order",
    )
    parser.add_argument("--out", type=Path, help="new .safetensors file")
    parser.add_argument(
        "--options", type=Path, help="product runtime or calibration options in JSON"
    )
    args = parser.parse_args(argv)
    try:
        if args.list:
            if args.model or args.slider or args.out or args.options:
                parser.error("--list does not accept merge inputs")
            with _provider_output():
                result = discovery()
        else:
            if not args.model or not args.slider or args.out is None:
                parser.error("--model, repeated --slider PATH STRENGTH and --out are required")
            options = json.loads(args.options.read_text()) if args.options else None
            with _provider_output():
                result = merge(
                    args.model, [(p, float(w)) for p, w in args.slider], args.out, options=options
                )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
        TypeError,
        ImportError,
        SafetensorError,
    ) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
