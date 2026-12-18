"""The sampler contract every model product implements.

One request shape and one result shape for every model, whether it renders
an image, a song or a chat reply. Products own native loading and rendering;
core owns the request, the rack (which sliders, at what dose), merges, the
catalog client and every agent surface (JSON CLI, HTTP, MCP, ComfyUI).

This module is stdlib-only so agents, the site and ComfyUI can import it
without torch or a model package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math

SAMPLE_SCHEMA = "particle-slider-sample-v1"
SAMPLE_RESULT_SCHEMA = "particle-slider-sample-result-v1"
DESCRIBE_SCHEMA = "particle-slider-sampler-v1"
MODALITIES = ("image", "video", "audio", "text")
# rack: the product applies several adapters additively in one native pass.
# merge: the product renders one adapter; core builds an exact union first.
COMPOSITIONS = ("rack", "merge")


class RequestError(ValueError):
    """A request is malformed. The message is safe to show to an agent or user."""


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RequestError(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class SliderRef:
    """One slider on the rack, as the caller names it.

    ``ref`` is a local path, ``sha256:<hex>``, a site catalog ID (``sl_...``,
    a UUID or ``merge:<id>``), or a catalog name. ``strength`` is relative to
    the slider's searched best: 1.0 is the calibrated dose on every model.
    """

    ref: str
    strength: float = 1.0

    @classmethod
    def parse(cls, value):
        if isinstance(value, SliderRef):
            return value
        if isinstance(value, str):
            # "name:0.8" shorthand used by the CLIs.
            ref, sep, tail = value.rpartition(":")
            if sep and ref and not ref.endswith("sha256"):
                try:
                    return cls(ref, _finite(float(tail), "strength"))
                except (ValueError, RequestError):
                    pass
            return cls(value, 1.0)
        if isinstance(value, dict):
            ref = value.get("ref") or value.get("slider") or value.get("path") or value.get("slider_id")
            if not isinstance(ref, str) or not ref.strip():
                raise RequestError("each slider needs a ref")
            raw = value.get("strength", value.get("weight", 1.0))
            return cls(ref.strip(), _finite(raw, "strength"))
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return cls.parse({"ref": value[0], "strength": value[1]})
        raise RequestError("a slider is a ref string, {ref, strength} or [ref, strength]")

    def to_json(self):
        return {"ref": self.ref, "strength": self.strength}


@dataclass(frozen=True)
class SampleRequest:
    """What an agent, the site or a ComfyUI graph asks a sampler for."""

    model: str
    prompt: str
    seed: int = 0
    sliders: tuple[SliderRef, ...] = ()
    negative_prompt: str | None = None
    options: dict = field(default_factory=dict)
    output: str | None = None

    @classmethod
    def from_json(cls, value):
        if not isinstance(value, dict):
            raise RequestError("a sample request is a JSON object")
        schema = value.get("schema", SAMPLE_SCHEMA)
        if schema != SAMPLE_SCHEMA:
            raise RequestError(f"unsupported request schema {schema!r}")
        model = value.get("model")
        if not isinstance(model, str) or not model.strip():
            raise RequestError("model is required")
        prompt = value.get("prompt", "")
        if not isinstance(prompt, str):
            raise RequestError("prompt must be text")
        seed = value.get("seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 63:
            raise RequestError("seed must be a non-negative integer")
        sliders = value.get("sliders") or []
        if not isinstance(sliders, list):
            raise RequestError("sliders must be a list")
        options = value.get("options") or {}
        if not isinstance(options, dict):
            raise RequestError("options must be a JSON object")
        try:
            json.dumps(options, allow_nan=False)
        except ValueError as error:
            raise RequestError("options must be plain JSON") from error
        negative = value.get("negative_prompt")
        if negative is not None and not isinstance(negative, str):
            raise RequestError("negative_prompt must be text")
        output = value.get("output")
        if output is not None and not isinstance(output, str):
            raise RequestError("output must be a path")
        return cls(model.strip(), prompt, seed, tuple(SliderRef.parse(s) for s in sliders),
                   negative, dict(options), output)

    def to_json(self):
        out = {"schema": SAMPLE_SCHEMA, "model": self.model, "prompt": self.prompt,
               "seed": self.seed, "sliders": [s.to_json() for s in self.sliders],
               "options": dict(self.options)}
        if self.negative_prompt is not None:
            out["negative_prompt"] = self.negative_prompt
        if self.output is not None:
            out["output"] = self.output
        return out


@dataclass(frozen=True)
class SamplerInfo:
    """Static facts an agent needs before calling a sampler. No allocation."""

    model: str
    name: str
    modality: str
    outputs: tuple[str, ...]
    composition: str = "rack"
    aliases: tuple[str, ...] = ()
    merge_modes: tuple[str, ...] = ("exact",)
    options: dict = field(default_factory=dict)  # option name -> {type, default, help}
    adapter_formats: tuple[str, ...] = ()
    comfyui: str | None = None  # "native" | "plugin" | None, with notes in links
    links: dict = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def __post_init__(self):
        if self.modality not in MODALITIES:
            raise ValueError(f"modality must be one of {MODALITIES}")
        if self.composition not in COMPOSITIONS:
            raise ValueError(f"composition must be one of {COMPOSITIONS}")
        if not self.outputs:
            raise ValueError("a sampler declares at least one output format")

    def to_json(self):
        return {"schema": DESCRIBE_SCHEMA, "model": self.model, "name": self.name,
                "modality": self.modality, "outputs": list(self.outputs),
                "composition": self.composition, "aliases": list(self.aliases),
                "merge_modes": list(self.merge_modes), "options": dict(self.options),
                "adapter_formats": list(self.adapter_formats), "comfyui": self.comfyui,
                "links": dict(self.links), "notes": list(self.notes)}


class Sampler:
    """Base class for a model product's sampler.

    A product subclasses this and registers a factory under the
    ``particle_sliders.samplers`` entry-point group, keyed by its model ID.
    It implements ``info`` and ``render``; core supplies everything else.

    ``render(request, rack, output)`` receives the parsed request, the resolved
    rack (a tuple of :class:`~particle_sliders.sampling.rack.RackLeaf` with
    local paths and final doses, never empty-strength) and an output path that
    does not exist yet. It writes exactly one file there and returns a dict of
    extra receipt fields (for example ``{"nsfw_level": 0}``). For a
    ``composition = "merge"`` product, the rack holds at most one leaf whose
    dose is already applied by the union.
    """

    info: SamplerInfo
    #: Apply each leaf's searched alpha (``effective_dose = strength * alpha``).
    #: Only a product that already folds alpha into its exported weights sets
    #: this to False, and should say so in ``info.notes``.
    calibrate = True
    #: Set True when the product's native merge provider (or the merge backend
    #: registered for this model) already applies each source's alpha itself,
    #: as vibe ``text_merge`` does. The core then passes raw strengths, so alpha
    #: is applied exactly once.
    merge_applies_alpha = False

    def render(self, request: SampleRequest, rack, output):  # pragma: no cover - product hook
        raise NotImplementedError

    def merge_provider(self):
        """Optional fitted/native merge (``particle_slider_merging.task`` provider)."""
        return None

    def validate_adapter(self, path, model):
        """Return the native cohort identity of one adapter; raise if foreign.

        Exact unions refuse to mix cohorts. The default reads no tensors and
        trusts the caller; products should override with their header check.
        """
        return None

    def adapter_companions(self, path):
        """Sibling files the native loader needs next to ``path`` (e.g. slider.json)."""
        return ()

    def comfy_attach(self, model_patcher, rack):  # pragma: no cover - optional
        """Optional ComfyUI hook: return a patched clone of ``model_patcher``."""
        raise NotImplementedError(f"{self.info.model} has no ComfyUI attach hook")

    def unload(self):
        """Release resident native state. Safe to call twice."""

    def health(self):
        return {"model": self.info.model, "status": "ok"}
