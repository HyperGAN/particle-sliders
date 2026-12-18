"""Shared ComfyUI nodes for every slider model (no ComfyUI import at load time).

A product's ComfyUI package re-exports these, or a user drops
``packages/particle-sliders-core/comfyui`` into ``custom_nodes``, a thin
wrapper that does exactly this::

    from particle_sliders.sampling.comfy import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

Nodes
-----
Particle Slider (rack)   PARTICLE_RACK → PARTICLE_RACK, adds one slider at a strength
Particle Slider Merge    PARTICLE_RACK → PARTICLE_RACK + path, one exact union file
Particle Slider Apply    MODEL + PARTICLE_RACK → MODEL via the product's comfy_attach
Particle Slider Sample   PARTICLE_RACK + prompt → file path, through the product's own
                         sampler (for models ComfyUI cannot host natively)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .contract import SliderRef

RACK = "PARTICLE_RACK"


@dataclass(frozen=True)
class ComfyRack:
    model: str
    sliders: tuple = field(default_factory=tuple)  # SliderRef values

    def add(self, ref, strength):
        return ComfyRack(self.model, (*self.sliders, SliderRef(ref, float(strength))))


_hub = None


def hub():
    global _hub
    if _hub is None:
        from .catalog import Client
        from .hub import Hub

        try:
            import folder_paths  # ComfyUI
            output = folder_paths.get_output_directory()
        except ImportError:
            output = None
        _hub = Hub(output_dir=output, client=Client.from_environment(required=False))
    return _hub


def _models():
    from . import registry
    return registry.available() or ["anima-2b"]


class ParticleSliderRack:
    CATEGORY = "particle sliders"
    RETURN_TYPES = (RACK,)
    FUNCTION = "add"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_id": (_models(),),
                             "slider": ("STRING", {"default": "", "tooltip": "sl_… id, sha256:…, or a local path"}),
                             "strength": ("FLOAT", {"default": 1.0, "min": -8.0, "max": 8.0, "step": 0.05})},
                "optional": {"rack": (RACK,)}}

    def add(self, model_id, slider, strength, rack=None):
        rack = rack or ComfyRack(model_id)
        if rack.model != model_id:
            raise ValueError(f"this rack is for {rack.model}, not {model_id}")
        return (rack.add(slider, strength) if slider.strip() and strength else rack,)


class ParticleSliderMerge:
    CATEGORY = "particle sliders"
    RETURN_TYPES = (RACK, "STRING")
    RETURN_NAMES = ("rack", "path")
    FUNCTION = "merge"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"rack": (RACK,), "mode": (["default", "exact", "native"],)}}

    def merge(self, rack, mode):
        receipt = hub().merge(rack.model, [s.to_json() for s in rack.sliders],
                              mode=None if mode == "default" else mode)
        return (ComfyRack(rack.model, (SliderRef(receipt["output"], 1.0),)), receipt["output"])


class ParticleSliderApply:
    CATEGORY = "particle sliders"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "rack": (RACK,)}}

    def apply(self, model, rack):
        from .rack import open_rack

        runner = hub().runner(rack.model)
        items = runner.resolve(rack.sliders)
        # comfy_attach must read every tensor it needs before returning: union
        # leaves live in a temporary directory only for the ``with`` block.
        with open_rack(items, model=rack.model, calibrate=runner.sampler.calibrate) as leaves:
            return (runner.sampler.comfy_attach(model, leaves),)


class ParticleSliderSample:
    CATEGORY = "particle sliders"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("path", "receipt")
    FUNCTION = "sample"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"rack": (RACK,), "prompt": ("STRING", {"multiline": True}),
                             "seed": ("INT", {"default": 0, "min": 0, "max": 2**63 - 1})},
                "optional": {"options_json": ("STRING", {"default": "{}", "multiline": True})}}

    def sample(self, rack, prompt, seed, options_json="{}"):
        import json

        receipt = hub().sample({"schema": "particle-slider-sample-v1", "model": rack.model, "prompt": prompt,
                                "seed": seed, "sliders": [s.to_json() for s in rack.sliders],
                                "options": json.loads(options_json or "{}")})
        return (receipt["output"], json.dumps(receipt))


NODE_CLASS_MAPPINGS = {
    "ParticleSliderRack": ParticleSliderRack,
    "ParticleSliderMerge": ParticleSliderMerge,
    "ParticleSliderApply": ParticleSliderApply,
    "ParticleSliderSample": ParticleSliderSample,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ParticleSliderRack": "Particle Slider",
    "ParticleSliderMerge": "Particle Slider Merge",
    "ParticleSliderApply": "Particle Slider Apply",
    "ParticleSliderSample": "Particle Slider Sample",
}
