"""A CPU-only toy sampler for tests and for checking a new surface end to end.

It writes a JSON "render" whose numbers depend on the prompt, seed and every
leaf's dose, so tests can see that strength 0 is the base, that alpha scales
the dose, and that a merge renders exactly like its rack.
"""

from __future__ import annotations

import hashlib
import json

from .contract import Sampler, SamplerInfo

TOY_MODEL = "toy-1"


class ToySampler(Sampler):
    info = SamplerInfo(model=TOY_MODEL, name="Toy", modality="text", outputs=("json",),
                       aliases=("toy",), options={"steps": {"type": "integer", "default": 4}},
                       comfyui="plugin", links={"code": "particle_sliders.sampling.testing"})

    def __init__(self):
        self.loaded = False
        self.renders = 0

    def render(self, request, rack, output):
        self.loaded = True
        self.renders += 1
        base = int(hashlib.sha256(f"{request.prompt}\0{request.seed}".encode()).hexdigest()[:8], 16) / 2**32
        doses = sorted((leaf.sha256, round(leaf.dose, 12)) for leaf in rack)
        value = base + sum(d for _, d in doses)
        output.write_text(json.dumps({"value": value, "doses": doses}, sort_keys=True))
        return {"toy_value": value}

    def validate_adapter(self, path, model):
        return {"model": model, "cohort": "toy"}

    def unload(self):
        self.loaded = False


class ToyMergeSampler(ToySampler):
    """Same toy, but a product that loads one adapter (composition = merge)."""

    info = SamplerInfo(model="toy-merge-1", name="Toy (single adapter)", modality="text",
                       outputs=("json",), composition="merge", merge_modes=("exact", "native"))

    def merge_provider(self):
        def provider(request):
            import numpy as np
            from safetensors.numpy import load_file, save_file

            total = None
            for source in request["sources"]:
                tensor = load_file(source["path"])["w"] * source["weight"]
                total = tensor if total is None else total + tensor
            save_file({"w": total.astype(np.float32)}, request["output"])
            return {"method": "toy_sum", "scores": {}}
        return provider


def write_toy_adapter(path, value, *, alpha=None):
    """Write a tiny safetensors adapter, optionally with a calibrated alpha."""
    import numpy as np
    from safetensors.numpy import save_file

    from ..calibration import calibrate

    record = {"kind": "toy"}
    if alpha is not None:
        record.update(calibrate(alpha, method="toy-search"))
    save_file({"w": np.full((2,), value, dtype=np.float32)}, str(path),
              metadata={"text_vibe": json.dumps(record)})
    return path
