"""ComfyUI custom node pack for every installed particle slider sampler.

Install ``particle-sliders-core`` plus the product package for your model into
ComfyUI's Python, then copy (or symlink) this folder into ``custom_nodes``.
"""

from particle_sliders.sampling.comfy import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
