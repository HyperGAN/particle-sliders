"""Native merge task and optional PyTorch compression kernels."""

from importlib import import_module

__all__ = [
    "Budget",
    "CompactBlock",
    "CompactBranch",
    "attention_mass",
    "fit_branch",
    "important_units",
    "retention",
    "weighted_centers",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module(".solver", __name__), name)
