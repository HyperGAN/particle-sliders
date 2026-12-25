"""Use the noise value already provided to the native Anima Turbo model.

Packaged with the existing reader. The original learned policy stays unchanged
on v1 files. A v2 inference copy contains a name and a content binding only.
Always verify the entire file in the host's trusted manifest before loading.
"""

import argparse
import json
import math
import os
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open

from .bundle import MAX_HEADER, _identity, _json, _parts
from .export import BACKBONE, STRUCTURE, _check
from .reader import Loaded, _own
from .reader import read_sliders as read_legacy

TAG = "particle_turbo_noise_v2"
TABLE = {
    "auto": (0.0,) * 3 + (1.55,) * 4 + (1.7,) * 3,
    "strong": (0.0,) * 3 + (1.7,) * 7,
}


def _policy(path):
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        if TAG not in meta:
            return None
        if set(meta) != {"anima", TAG} or len(f.keys()) != 2249 or len(meta[TAG]) > 100:
            raise ValueError(
                "Expected a single native profile and verified live weights"
            )
    header, data = _parts(path)
    entry = header["__metadata__"].pop(TAG)
    mode, _, code = entry.partition("/")
    if entry != meta[TAG] or mode not in TABLE or _identity(header, data) != code:
        raise ValueError("Profile or content binding mismatch")
    info = json.loads(header.pop("__metadata__")["anima"])
    layout = [
        info["targets"],
        info["architecture"],
        {k: [v["dtype"], v["shape"]] for k, v in header.items()},
    ]
    if (
        info.get("format") != "anima-turbo-joint2-sharednet-particles-v1"
        or info.get("weights") != "live"
        or info["model_identity"]["sha256"] != BACKBONE
        or sha256(_json(layout).encode()).hexdigest() != STRUCTURE
    ):
        raise ValueError("Expected the qualified Anima Turbo v1.1 layout")
    return mode


def prepare_slider(source, destination, *, policy="auto"):
    """Prepare one new research copy from a previously validated final export."""
    if policy not in TABLE:
        raise ValueError("Unknown profile")
    src = Path(source).resolve(strict=True)
    dest = Path(destination)
    if dest.is_symlink() or dest.resolve() == src or dest.suffix != ".safetensors":
        raise ValueError("Provide a different safetensors path for the inference copy")
    _check(src)
    original = sha256(src.read_bytes()).hexdigest()
    header, data = _parts(src)
    header["__metadata__"][TAG] = policy + "/" + _identity(header, data)
    encoded = _json(header).encode()
    encoded += b" " * ((-len(encoded)) % 8)
    if len(encoded) > MAX_HEADER:
        raise ValueError("Profile too large")
    contents = len(encoded).to_bytes(8, "little") + encoded + data
    checksum = sha256(contents).hexdigest()
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        copy = Path(tmp) / "copy.safetensors"
        with copy.open("xb") as f:
            f.write(contents)
        if _policy(copy) != policy or sha256(src.read_bytes()).hexdigest() != original:
            raise RuntimeError("File changed while preparing the inference copy")
        try:
            os.link(copy, dest)
        except FileExistsError:
            if (
                dest.is_symlink()
                or not dest.is_file()
                or sha256(dest.read_bytes()).hexdigest() != checksum
            ):
                raise FileExistsError("Refusing to replace an existing file") from None
    return {
        "source_sha256": original,
        "packed_sha256": checksum,
        "policy": policy,
        "additional_bytes": len(contents) - src.stat().st_size,
        "unchanged_tensor_count": len(header) - 1,
    }


def _bin(value):
    """Inverse of the native shift of three. Use the actual precision of the call."""
    if value is None or value.numel() != 1:
        raise ValueError("Expected one shared native noise value")
    t = float(value.reshape(-1)[0])
    if not math.isfinite(t) or not 0 <= t <= 1:
        raise ValueError("Unexpected native noise value")
    return min(9, max(0, int(10 * (1 - t / (3 - 2 * t)) + 0.5)))


@contextmanager
def _direct(runtime, files, history):
    table = {}
    for k, path in files.items():
        mode = _policy(path)
        if mode is None:
            continue
        if (
            runtime.identity.get("sha256") != BACKBONE
            or k not in runtime.mixer.adapters
        ):
            raise ValueError("Missing matched Anima Turbo runtime or slider")
        table[k] = TABLE[mode]
    traces = {k: [] for k in table}
    if not table:
        yield traces
        return
    frames = []

    def begin(module, args, kwargs):
        d = runtime.mixer.strengths
        active = {k: d[k] for k in table if d.get(k, 0.0)}
        frames.append((d, active))
        if not active:
            return
        if len(frames) != 1:
            raise RuntimeError("Expected serial transformer calls")
        idx = _bin(kwargs.get("timestep"))
        for k, s in active.items():
            multiplier = table[k][idx]
            d[k] = s * multiplier
            if history:
                traces[k].append(multiplier)

    def end(*_):
        if frames:
            d, active = frames.pop()
            d.update(active)

    with ExitStack() as hooks:
        module = runtime.transformer
        hooks.callback(module.register_forward_pre_hook(begin, with_kwargs=True).remove)
        hooks.callback(module.register_forward_hook(end, always_call=True).remove)
        try:
            yield traces
            if frames:
                raise RuntimeError("Incomplete denoiser call")
        finally:
            while frames:
                end()


@contextmanager
def read_sliders(runtime, files, *, history=False):
    """Load a private, serial runtime with ordinary, v1, or v2 research files."""
    with (
        read_legacy(runtime, files, history=history) as items,
        _direct(runtime, files, history=history) as trace,
    ):
        result = dict(items)
        for k, values in trace.items():
            if items[k].trace is not None:
                raise ValueError("Conflicting slider policies")
            result[k] = Loaded(items[k].adapter, values)
        yield result


@contextmanager
def read_loaded(runtime, files, *, history=False):
    """After Studio loads validated leaves and before the rack releases its paths."""
    from .activation_v1 import read_loaded as legacy_loaded

    with ExitStack() as scope:
        original = scope.enter_context(legacy_loaded(runtime, files, history=history))
        if not original:
            scope.enter_context(_own(runtime))
        more = scope.enter_context(_direct(runtime, files, history))
        if set(more).intersection(original):
            raise ValueError("Conflicting Studio profiles")
        yield {
            **original,
            **{k: {"trace": t, "classifier": None} for k, t in more.items()},
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--policy", choices=TABLE, default="auto")
    a = p.parse_args()
    print(
        json.dumps(prepare_slider(a.source, a.destination, policy=a.policy), indent=2)
    )


if __name__ == "__main__":
    main()
