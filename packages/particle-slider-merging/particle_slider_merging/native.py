"""Replay independently weighted, native inference-v2 adapters on one verified base."""
from pathlib import Path


def _raw_packet(path, backend_names):
    import torch
    from particle_sliders.inference import read_inference

    packet = read_inference(Path(path))
    spec = packet["specification"]
    if spec["backend"] not in backend_names:
        raise ValueError(f"Unexpected native merge backend {spec['backend']!r}")
    if spec["capabilities"]["generator_arm"] != packet["origin"]["generator_arm"]:
        raise ValueError("Native merge source has a different generator arm from its receipt")
    schema = spec["identity"]["network_schema"]
    state = packet["network"]
    if not isinstance(state, dict) or not state or state.keys() != schema.keys():
        raise ValueError("Native merge source has an incomplete network")
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or list(schema[name]) != [list(tensor.shape), str(tensor.dtype)]:
            raise ValueError(f"Native merge source tensor schema differs for {name}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Native merge source has nonfinite weights in {name}")
    return packet


def raw_identity(path, backend_names, *, identity=None):
    """Check a RAW with its installed lifecycle reader and compare its model/factory contract."""
    packet = _raw_packet(path, backend_names)
    return packet["specification"] if identity is None else identity(packet)


def open_raw_union(artifact, *, model, backend_names, install, options=None,
                   operation="response", identity=None, **inference_request):
    """Open one validated native base and install all projection deltas on that host.

    install(session, packets, signed_weights) must roll back a partial install.
    It returns a retryable teardown restoring the first leaf's native ownership.
    """
    from particle_sliders.inference import InferenceSpec, inference_backend, open_inference
    from .union import file_hash, open_union

    envelope_sha = file_hash(artifact)
    with open_union(artifact, model=model) as leaves:
        packets, weights = [], []
        for path, weight in leaves:
            packet = _raw_packet(path, backend_names)
            cohort = packet["specification"] if identity is None else identity(packet)
            if packets and cohort != expected:
                raise ValueError("Native merge inputs belong to different model or factory configurations")
            if identity is not None and packets:
                # Products can exclude training-only initialization receipts from cohort
                # equality. Validate each distinct recorded configuration with its own
                # original native factory before allocating the common base.
                spec = InferenceSpec(packet["specification"])
                backend = inference_request.get("backend") or inference_backend(packet["specification"]["backend"])
                if backend.name != packet["specification"]["backend"] or backend._sources() != packet["specification"]["factory_sources"]:
                    raise ValueError("Native merge source factory identity differs")
                backend.validate(dict(options or {}), spec)
            expected = cohort
            packets.append(packet)
            weights.append(weight)
    if not packets:
        raise ValueError("An empty merge has no native base")
    session = open_inference(packets[0], options=options, operation=operation, **inference_request)
    try:
        teardown = install(session, packets, weights)
    except BaseException:
        session.close()
        raise
    return _MergedSession(session, teardown, model, envelope_sha, packets, weights)


class _MergedSession:
    """Retain the native binding and its owner while restoring union hooks before close."""

    def __init__(self, session, teardown, model, envelope_sha, packets, weights):
        self._session = session
        self._teardown = teardown
        self._envelope_sha = envelope_sha
        self._merge = {
            "model": model,
            "sources": [{"packet_sha256": packet["sha256"], "weight": weight}
                        for packet, weight in zip(packets, weights, strict=True)],
        }
        self._closing = False

    def __getattr__(self, name):
        if self._closing and name in ("render", "response"):
            raise RuntimeError("Merge session is closing")
        return getattr(self._session, name)

    @property
    def manifest(self):
        from copy import deepcopy
        return dict(self._session.manifest, sha256=self._envelope_sha, origin=deepcopy(self._merge))

    def close(self):
        self._closing = True
        if self._teardown is not None:
            self._teardown()
            self._teardown = None
        self._session.close()

    def __enter__(self):
        if self._closing:
            raise RuntimeError("Merge session is closing")
        self._session.__enter__()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
