"""Installed model adapters for the shared text Vibe workflow."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING
import unicodedata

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


def prompt_key(prompt):
    if not isinstance(prompt, str):
        return ""
    text = unicodedata.normalize("NFKC", prompt).casefold()
    return " ".join(text.split()).rstrip(".!? ").strip()


@dataclass(frozen=True)
class CompletionWriter:
    """A product-specific format for worked examples, versioned with the prompt cache."""

    version: str
    instructions: str
    prepare_scene: Callable[[dict], dict]
    example_words: int = 35
    batch_size: int = 3
    example_chars: int = 2400

    def __post_init__(self):
        if min(self.batch_size, self.example_words, self.example_chars) < 1:
            raise ValueError("The completion writer requires a positive batch and example budget")


@dataclass(frozen=True)
class ContinuationPrompts:
    """Neutral text prefixes and held-out panels for an autocomplete backend."""

    tasks: tuple[str, ...]
    ranking: tuple[str, ...]
    rank_reserve: tuple[str, ...]
    confirmation: tuple[str, ...]
    confirm_reserve: tuple[str, ...]
    topics: tuple[str, ...] = ()
    writer: CompletionWriter | None = None

    def __post_init__(self):
        panels = (*self.ranking, *self.rank_reserve, *self.confirmation, *self.confirm_reserve)
        if not self.tasks or not self.ranking or not self.confirmation or any(
            not prompt_key(item) for item in (*self.tasks, *panels, *self.topics)
        ):
            raise ValueError("Completion tasks and evaluation prefixes must be nonempty")
        if len({prompt_key(item) for item in panels}) != len(panels):
            raise ValueError("Completion evaluation prefixes must be distinct")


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
    completion: ContinuationPrompts | None = None
    select_completion: Callable[[str], ContinuationPrompts] | None = None
    reply_tokens: int | None = None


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
