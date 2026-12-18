"""Shared sample + merge core for every particle slider model.

Products implement :class:`Sampler` (``info`` + ``render``) and register it
under the ``particle_sliders.samplers`` entry-point group. Everything else is
shared with sliders.ntcai.xyz: the request/receipt schema, slider resolution
from the platform, the calibrated rack rule (``dose = strength * alpha``),
exact merging, and the CLI / HTTP / MCP / ComfyUI surfaces.

Importing this package needs only the standard library.
"""

from importlib import import_module

_EXPORTS = {
    "RequestError": ".contract", "SliderRef": ".contract", "SampleRequest": ".contract",
    "SamplerInfo": ".contract", "Sampler": ".contract", "SAMPLE_SCHEMA": ".contract",
    "SAMPLE_RESULT_SCHEMA": ".contract",
    "RackItem": ".rack", "RackLeaf": ".rack", "open_rack": ".rack", "combine": ".rack",
    "merge": ".merging", "MergeCache": ".merging",
    "open_sampler": ".registry", "register": ".registry", "available": ".registry",
    "Runner": ".runner", "Hub": ".hub", "Client": ".catalog", "resolve_ref": ".catalog",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module = import_module(_EXPORTS[name], __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
