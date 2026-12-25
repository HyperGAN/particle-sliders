"""Research integration for Anima's ordinary, single-image, additive mixer.

Own the runtime for a request or for a serial worker's lifetime. Only the
host's load path changes. Existing render calls and slider strengths remain
unchanged. The host must still validate the file, model and deployment
manifest according to its normal policy before calling this helper.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from weakref import WeakSet

import torch
from safetensors import safe_open

from .bundle import TAG, automatic, embedded
from .gate import state
from .probe import Sparse, dial_multiplier

_owners = WeakSet()
_lock = Lock()


@contextmanager
def _own(runtime):
    """Do not let two reader contexts change the same mixer's hooks."""
    with _lock:
        if runtime in _owners:
            raise RuntimeError("A reader already owns this runtime")
        _owners.add(runtime)
    try:
        yield
    finally:
        with _lock:
            _owners.discard(runtime)


@dataclass(frozen=True)
class Loaded:
    adapter: object
    trace: object
    shared_head: int | None = None


def _classifiers(definitions):
    # Compare at load time, once. Different users can have different gain
    # tables for an identical classifier. Never assume equal weights from a
    # filename, a declared model, or matching tensor dimensions.
    heads = []
    slots = {}
    for name, sparse in definitions.items():
        for i, ref in enumerate(heads):
            if (
                torch.equal(sparse.channels, ref.channels)
                and torch.equal(sparse.gate.weight, ref.gate.weight)
                and torch.equal(sparse.gate.bias, ref.gate.bias)
            ):
                break
        else:
            i = len(heads)
            heads.append(sparse)
        table = tuple(dial_multiplier(sparse, v) for v in sparse.gate.gain.tolist())
        slots[name] = i, table
    return heads, slots


def _phase(sparse, pooled):
    x = pooled.index_select(-1, sparse.channels).float()
    return (x @ sparse.gate.weight + sparse.gate.bias).argmax(-1)


@contextmanager
def _shared(runtime, first, definitions, *, history):
    """One pooled input and a single device-to-host transfer per call."""
    heads, slots = _classifiers(definitions)
    projector = runtime.transformer.get_submodule(first)
    traces = {k: [] for k in definitions}
    frames = []

    def begin(*_):
        d = runtime.mixer.strengths
        active = {k: d[k] for k in slots if d.get(k, 0.0)}
        frames.append([d, active, False])

    def observe(_, args):
        d, original, seen = frames[-1]
        if not original:
            return
        if seen or d is not runtime.mixer.strengths:
            raise RuntimeError("Expected one first projection per call")
        pooled = state(args[0], tokenwise=False)
        if pooled.shape[0] != 1:
            raise ValueError("Expected a single-item batch")
        frames[-1][2] = True
        if len(heads) == 1:
            phases = {0: _phase(heads[0], pooled).item()}
        else:
            need = tuple(dict.fromkeys(slots[k][0] for k in original))
            values = torch.cat([_phase(heads[i], pooled) for i in need])
            phases = dict(zip(need, values.tolist(), strict=True))
        for k, value in original.items():
            i, table = slots[k]
            g = table[phases[i]]
            d[k] = value * g
            if history:
                traces[k].append(g)

    def restore(*_):
        if frames:
            d, original, _ = frames.pop()
            d.update(original)

    with ExitStack() as stack:
        stack.callback(runtime.transformer.register_forward_pre_hook(begin).remove)
        stack.callback(projector.register_forward_pre_hook(observe).remove)
        stack.callback(
            runtime.transformer.register_forward_hook(restore, always_call=True).remove
        )
        try:
            yield traces, {k: i for k, (i, _) in slots.items()}
            if frames:
                raise RuntimeError("Model did not return cleanly")
        finally:
            while frames:
                restore()


def _remove_owned(mixer, key, net):
    if mixer.adapters.get(key) is net:
        del mixer.adapters[key]
        mixer.strengths.pop(key, None)


def _restore_handles(mixer, original):
    if not mixer.adapters:
        for handle in list(mixer.handles):
            if handle not in original:
                handle.remove()
                mixer.handles.remove(handle)


@contextmanager
def read_sliders(runtime, files, *, history=False):
    """Load named Joint2 research sliders. Users supply only files and dials.

    An untagged file runs unchanged. Enable history for short diagnostic runs.
    Caller owns synchronization against nonparticipating host code, including
    ordinary rendering. Use a separate runtime for a concurrent request.
    """
    from lumen_studio.particles import ParticleAdapter

    mixer = runtime.mixer
    if not files or not all(isinstance(k, str) and k.strip() for k in files):
        raise ValueError("Expected named slider paths")
    with _own(runtime), ExitStack() as cleanup:
        if (set(mixer.adapters) | set(mixer.strengths)).intersection(files):
            raise ValueError("A slider by that name is already attached")
        cleanup.callback(_restore_handles, mixer, set(mixer.handles))
        loaded = {}
        sparse = {}
        for key, path in files.items():
            path = Path(path)
            with torch.random.fork_rng(devices=[runtime.device.index or 0]):
                net = ParticleAdapter.for_export(runtime.transformer, path).to(
                    runtime.device
                )
            net.load_export(path, model_identity=runtime.identity)
            net.eval()
            cleanup.callback(_remove_owned, mixer, key, net)
            mixer.add(key, net)
            with safe_open(path, framework="pt") as h:
                tagged = TAG in (h.metadata() or {})
            definition = embedded(path, net)
            if (definition is not None) != tagged:
                raise RuntimeError("Slider changed during load")
            trace = None
            if definition:
                gate, start, tokenwise = definition
                if isinstance(gate, Sparse) and start == 0 and not tokenwise:
                    sparse[key] = gate
                else:
                    trace = cleanup.enter_context(
                        automatic(path, net, runtime=runtime, history=history)
                    )
                    if trace is None:
                        raise RuntimeError("Slider changed during load")
            loaded[key] = Loaded(net, trace)
        if sparse:
            (first,) = {loaded[k].adapter.names[0] for k in sparse}
            traces, slots = cleanup.enter_context(
                _shared(runtime, first, sparse, history=history)
            )
            for k in sparse:
                loaded[k] = Loaded(loaded[k].adapter, traces[k], slots[k])
        yield loaded
