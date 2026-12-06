"""Installed model adapters for the shared text Vibe workflow."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .text_model import TextModel


ENTRY_POINTS = "particle_sliders.text_vibe_backends"


@dataclass(frozen=True)
class TextRecipe:
    steps: int
    horizon: int
    seed: int
    generator_lr: float
    critic_lr: float


@dataclass(frozen=True)
class TextGpuLimits:
    max_gpu_gib: float
    min_gpu_gib: float
    max_rss_gib: float
    load_headroom_gib: float


@dataclass(frozen=True)
class TextBackend:
    load: Callable[[Path], "TextModel"]
    recipe: TextRecipe
    gpu_limits: TextGpuLimits
    targets: tuple[str, ...]
    writer_target: str
    writer_model_env: str
    dual_gpu_limits: TextGpuLimits | None = None
    formulation_targets: tuple[str, ...] | None = None
    formulation_target_history: tuple[tuple[str, ...], ...] = ()


def available_text_backends():
    return entry_points(group=ENTRY_POINTS).names


def writes_text_prompts(model):
    return model == "inkling-2-mini" or model in available_text_backends()


def text_backend(model):
    matches = tuple(entry_points(group=ENTRY_POINTS, name=model))
    if not matches:
        return None
    if len(matches) != 1:
        raise RuntimeError(f"More than one text Vibe backend is installed for {model}")
    backend = matches[0].load()
    if not isinstance(backend, TextBackend):
        raise TypeError(f"Invalid text Vibe backend for {model}")
    return backend
