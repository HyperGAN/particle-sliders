"""Find a model's sampler by ID through the ``particle_sliders.samplers`` group.

A product registers::

    [project.entry-points."particle_sliders.samplers"]
    anima-2b = "anima_particle_sliders.sampler:AnimaSampler"

The value is a zero-argument factory (usually the class). Construction must be
cheap: weights load lazily on the first ``render``.
"""

from __future__ import annotations

from importlib.metadata import entry_points

from .contract import RequestError

GROUP = "particle_sliders.samplers"
_extra = {}


def register(model, factory):
    """Register a factory in-process (tests, notebooks, site-local samplers)."""
    _extra[model] = factory


def discovery():
    found = {ep.name: ep for ep in entry_points(group=GROUP)}
    return {**found, **_extra}


def available():
    return sorted(discovery())


def open_sampler(model):
    factories = discovery()
    factory = factories.get(model)
    if factory is None:
        for name, candidate in factories.items():
            loaded = candidate.load() if hasattr(candidate, "load") else candidate
            info = getattr(loaded, "info", None)
            if info is not None and model in getattr(info, "aliases", ()):
                factory, model = candidate, name
                break
    if factory is None:
        known = ", ".join(available()) or "none installed"
        raise RequestError(f"no sampler for {model!r} ({known})")
    loaded = factory.load() if hasattr(factory, "load") else factory
    sampler = loaded()
    if sampler.info.model != model:
        raise RequestError(f"sampler registered as {model!r} reports {sampler.info.model!r}")
    return sampler
