#!/usr/bin/env python3
"""c15: Real 224-branch Anima particle-slider loader, activation collector, and evaluator.

Self-contained real-weight infrastructure for the Sliders Merge Leaderboard:
1. Public Hugging Face loader for all 32 real 224-branch ``anima-turbo-routed-particles-v1`` /
   ``alpha-v2`` checkpoints (zero HF token required):
   - 6 distinct published concepts in ``ntc-ai/anima-particle-sliders``:
     ``moonlit``, ``dusk`` (canary), ``candlelit``, ``bad-intent``, ``afterimage``, ``final-form``
   - 26 trained checkpoints in ``ntc-ai/anima-final-boss-research`` (4 maximally diverse
     defaults selected for N=10; up to all 32 addressable by name).
2. Self-contained ``circlestone-labs/Anima:turbo-v1.1`` loader/converter and 10-step Euler
   activation collector capturing all 224 attention linear inputs (``train``, ``held``, and
   strictly unseen ``audit`` splits) into sharded FP16 ``.pt`` files (32 branches per shard)
   plus deterministic synthetic activation & mini-branch generators for CPU smoke testing.
3. Frozen real-weight evaluation (per-branch, per-32-branch range including hardest ``192-223``,
   and overall), Dusk canary surfacing, strength rescaling, incremental block unfolding,
   and killed-family negative controls (naive weight averaging, global-only mirage refit,
   plain unconditioned LS, and unscaled FP8).
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
import urllib.request

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from particle_slider_merging.solver import (  # noqa: E402
    Budget,
    CompactBlock,
    CompactBranch,
    attention_mass,
    important_units,
    retention as solver_retention,
    weighted_centers,
)

# ---------------------------------------------------------------------------
# Anima 224-branch geometry & canonical ranges
# ---------------------------------------------------------------------------

ANIMA_NUM_BLOCKS = 28
ANIMA_ATTNS = ("attn1", "attn2")
ANIMA_PROJS = ("to_q", "to_k", "to_v", "to_out.0")
ANIMA_TARGETS_PER_BLOCK = len(ANIMA_ATTNS) * len(ANIMA_PROJS)  # 8
ANIMA_NUM_BRANCHES = ANIMA_NUM_BLOCKS * ANIMA_TARGETS_PER_BLOCK  # 224

ANIMA_BRANCH_NAMES: tuple[str, ...] = tuple(
    f"transformer_blocks.{b}.{attn}.{proj}"
    for b in range(ANIMA_NUM_BLOCKS)
    for attn in ANIMA_ATTNS
    for proj in ANIMA_PROJS
)

ANIMA_RANGE_SIZE = 32
ANIMA_BRANCH_RANGES: tuple[tuple[int, int], ...] = tuple(
    (lo, min(lo + ANIMA_RANGE_SIZE, ANIMA_NUM_BRANCHES))
    for lo in range(0, ANIMA_NUM_BRANCHES, ANIMA_RANGE_SIZE)
)
HARDEST_RANGE_LABEL = "192-223"

ANIMA_RANK = 8
ANIMA_BRANCH_WIDTH = 48
ANIMA_ROUTER_WIDTH = 16
ANIMA_PARTICLES = 128
ANIMA_PARTICLE_DIM = 4
ANIMA_D_OUT = 2048
ANIMA_D_IN_SELF = 2048
ANIMA_D_IN_CROSS_KV = 1024

ROUTED_V1_FORMAT = "anima-turbo-routed-particles-v1"
ROUTED_ALPHA_V2_FORMAT = "anima-turbo-routed-particles-alpha-v2"

CANARY_SLIDER = "dusk"

# ---------------------------------------------------------------------------
# Public Hugging Face Anima slider catalog (32 real 224-branch checkpoints)
# ---------------------------------------------------------------------------

PRIMARY_SLIDER_REPO = "ntc-ai/anima-particle-sliders"
RESEARCH_SLIDER_REPO = "ntc-ai/anima-final-boss-research"


@dataclass(frozen=True)
class SliderSpec:
    """Catalog entry for a public 224-branch Anima routed-v1 / alpha-v2 slider."""

    slider_id: str
    repo_id: str
    raw_filename: str
    unit_alpha_filename: str | None = None
    expected_network_alpha: float = 8.0
    family: str = "primary"
    description: str = ""

    def filename_for_variant(self, variant: str = "unit_alpha") -> str:
        if variant == "unit_alpha":
            return self.unit_alpha_filename or self.raw_filename
        if variant == "raw":
            return self.raw_filename
        raise ValueError(f"Unknown weight variant {variant!r}; expected 'unit_alpha' or 'raw'")


PRIMARY_SLIDERS: dict[str, SliderSpec] = {
    "moonlit": SliderSpec(
        slider_id="moonlit",
        repo_id=PRIMARY_SLIDER_REPO,
        raw_filename="weights/moonlit.safetensors",
        unit_alpha_filename="weights/moonlit-unit-alpha.safetensors",
        expected_network_alpha=23.08072421821097,
        family="primary",
        description="Cool silvery moonlit chiaroscuro atmosphere",
    ),
    "dusk": SliderSpec(
        slider_id="dusk",
        repo_id=PRIMARY_SLIDER_REPO,
        raw_filename="weights/dusk.safetensors",
        unit_alpha_filename="weights/dusk-unit-alpha.safetensors",
        expected_network_alpha=32.0,
        family="primary",
        description="Dusk lighting atmosphere (primary canary slider)",
    ),
    "candlelit": SliderSpec(
        slider_id="candlelit",
        repo_id=PRIMARY_SLIDER_REPO,
        raw_filename="weights/candlelit.safetensors",
        unit_alpha_filename="weights/candlelit-unit-alpha.safetensors",
        expected_network_alpha=16.0,
        family="primary",
        description="Warm amber candlelit chiaroscuro atmosphere",
    ),
    "bad-intent": SliderSpec(
        slider_id="bad-intent",
        repo_id=PRIMARY_SLIDER_REPO,
        raw_filename="weights/bad-intent.safetensors",
        unit_alpha_filename="weights/bad-intent-balanced-alpha.safetensors",
        expected_network_alpha=12.0,
        family="primary",
        description="Menacing expression and tight framing",
    ),
    "afterimage": SliderSpec(
        slider_id="afterimage",
        repo_id=PRIMARY_SLIDER_REPO,
        raw_filename="weights/afterimage.safetensors",
        unit_alpha_filename="weights/afterimage-unit-alpha.safetensors",
        expected_network_alpha=8.0,
        family="primary",
        description="Translucent offset echoes of faces and gestures",
    ),
    "final-form": SliderSpec(
        slider_id="final-form",
        repo_id=PRIMARY_SLIDER_REPO,
        raw_filename="weights/final-form.safetensors",
        unit_alpha_filename="weights/final-form-unit-alpha.safetensors",
        expected_network_alpha=12.0,
        family="primary",
        description="Supernatural final-form transformation",
    ),
}

_RESEARCH_CHECKPOINT_FILES: tuple[tuple[str, str, str], ...] = (
    ("soft-floor45", "soft-floor45-raw192.safetensors", "Root manifest soft-floor45 RAW192"),
    (
        "strong-boss-mix35",
        "strong-boss-45-mix35-raw192.safetensors",
        "Root manifest strong-boss-45-mix35 RAW192",
    ),
    (
        "vibe12-costume-teachers",
        "vibe12/costume-teachers/RAW000192.safetensors",
        "Vibe12 costume-teachers RAW192",
    ),
    (
        "vibe12-soft45-bg-ortho",
        "vibe12/soft45-background-orthogonal/RAW000192.safetensors",
        "Vibe12 background-orthogonal RAW192",
    ),
    ("vibe12-early-cues", "vibe12/early-cues/RAW000192.safetensors", "Vibe12 early-cues RAW192"),
    (
        "vibe12-in-scene-costume",
        "vibe12/in-scene-costume/RAW000192.safetensors",
        "Vibe12 in-scene-costume RAW192",
    ),
    (
        "vibe12-incumbent-refit",
        "vibe12/incumbent-refit/RAW000192.safetensors",
        "Vibe12 incumbent-refit RAW192",
    ),
    ("vibe12-late-cues", "vibe12/late-cues/RAW000192.safetensors", "Vibe12 late-cues RAW192"),
    (
        "vibe12-matched-attire",
        "vibe12/matched-attire/RAW000192.safetensors",
        "Vibe12 matched-attire RAW192",
    ),
    (
        "vibe12-shared-best-divergence",
        "vibe12/shared-best-divergence/RAW000192.safetensors",
        "Vibe12 shared-best-divergence RAW192",
    ),
    (
        "vibe12-shared-best-middle",
        "vibe12/shared-best-middle/RAW000192.safetensors",
        "Vibe12 shared-best-middle RAW192",
    ),
    (
        "vibe12-shared-best-neutral-path",
        "vibe12/shared-best-neutral-path/RAW000192.safetensors",
        "Vibe12 shared-best-neutral-path RAW192",
    ),
    (
        "vibe12-shared-best-opening",
        "vibe12/shared-best-opening/RAW000192.safetensors",
        "Vibe12 shared-best-opening RAW192",
    ),
    (
        "vibe12-shared-best-seed-split",
        "vibe12/shared-best-seed-split/RAW000192.safetensors",
        "Vibe12 shared-best-seed-split RAW192",
    ),
    (
        "vibe12-shared-best-stock",
        "vibe12/shared-best-stock/RAW000192.safetensors",
        "Vibe12 shared-best-stock RAW192",
    ),
    (
        "vibe12-shared-best-uniform-steps",
        "vibe12/shared-best-uniform-steps/RAW000192.safetensors",
        "Vibe12 shared-best-uniform-steps RAW192",
    ),
    (
        "vibe12-soft-contexts-45",
        "vibe12/soft-contexts-45-blend50/RAW000192.safetensors",
        "Vibe12 soft-contexts-45-blend50 RAW192",
    ),
    (
        "vibe12-soft-contexts-65",
        "vibe12/soft-contexts-65-blend50/RAW000192.safetensors",
        "Vibe12 soft-contexts-65-blend50 RAW192",
    ),
    (
        "vibe12-soft-floor45",
        "vibe12/soft-floor45/RAW000192.safetensors",
        "Vibe12 soft-floor45 RAW192",
    ),
    (
        "vibe12-soft-projection-65",
        "vibe12/soft-projection-65-blend50/RAW000192.safetensors",
        "Vibe12 soft-projection-65-blend50 RAW192",
    ),
    (
        "vibe12-soft45-adapter-rollout",
        "vibe12/soft45-adapter-rollout/RAW000192.safetensors",
        "Vibe12 soft45-adapter-rollout RAW192",
    ),
    (
        "vibe12-sparse-first",
        "vibe12/sparse-first/RAW000192.safetensors",
        "Vibe12 sparse-first RAW192",
    ),
    (
        "vibe12-strong-boss-dose100",
        "vibe12/strong-boss-45-dose100/RAW000192.safetensors",
        "Vibe12 strong-boss-45-dose100 RAW192",
    ),
    (
        "vibe12-strong-boss-mix35",
        "vibe12/strong-boss-45-mix35/RAW000192.safetensors",
        "Vibe12 strong-boss-45-mix35 RAW192",
    ),
    (
        "vibe12-subject-apg",
        "vibe12/subject-apg/RAW000192.safetensors",
        "Vibe12 subject-apg RAW192",
    ),
    (
        "vibe12-two-cue-average",
        "vibe12/two-cue-average/RAW000192.safetensors",
        "Vibe12 two-cue-average RAW192",
    ),
)

RESEARCH_SLIDERS: dict[str, SliderSpec] = {
    sid: SliderSpec(
        slider_id=sid,
        repo_id=RESEARCH_SLIDER_REPO,
        raw_filename=fname,
        unit_alpha_filename=None,
        expected_network_alpha=8.0,
        family="final_boss_research",
        description=desc,
    )
    for sid, fname, desc in _RESEARCH_CHECKPOINT_FILES
}

ALL_SLIDERS: dict[str, SliderSpec] = {**PRIMARY_SLIDERS, **RESEARCH_SLIDERS}

DEFAULT_N2_SLIDERS: tuple[str, ...] = ("moonlit", "dusk")
DEFAULT_N3_SLIDERS: tuple[str, ...] = ("moonlit", "dusk", "candlelit")
DEFAULT_N10_EXTRA_SLIDERS: tuple[str, ...] = (
    "soft-floor45",
    "strong-boss-mix35",
    "vibe12-costume-teachers",
    "vibe12-soft45-bg-ortho",
)
DEFAULT_N10_SLIDERS: tuple[str, ...] = (
    "moonlit",
    "dusk",
    "candlelit",
    "bad-intent",
    "afterimage",
    "final-form",
    *DEFAULT_N10_EXTRA_SLIDERS,
)

# ---------------------------------------------------------------------------
# Pinned Anima Turbo v1.1 base model lock (mirrors anima-particle-sliders)
# ---------------------------------------------------------------------------

ANIMA_BASE_MODEL_ID = "circlestone-labs/Anima:turbo-v1.1"
ANIMA_BASE_REPO = "circlestone-labs/Anima"
ANIMA_BASE_REV = "f973fc41ec7545364ac9776c2440285f43ff2a30"
ANIMA_TOKENIZER_REPO = "circlestone-labs/Anima-Base-v1.0-Diffusers"
ANIMA_TOKENIZER_REV = "073c3a9db359c31ad0e8aa268d15775473c2176c"
ANIMA_DIFFUSERS_REV = "d5baa4fb548294f47dbca49890abd4b291204c60"

ANIMA_SOURCE_FILES: dict[str, str] = {
    "split_files/diffusion_models/anima-turbo-v1.1.safetensors": (
        "fba11953276b57edf59d1dc4f1857ac05aa079c56f982b4d7c20298d57d3f7eb"
    ),
    "split_files/text_encoders/qwen_3_06b_base.safetensors": (
        "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
    ),
    "split_files/vae/qwen_image_vae.safetensors": (
        "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"
    ),
}

ANIMA_CONVERTER_FILES: dict[str, str] = {
    "convert_cosmos_to_diffusers.py": (
        "9651cea76cd9e8528968858593e10832278c7fcb3d762f16d44dc5572b3752ff"
    ),
    "convert_anima_to_diffusers.py": (
        "aa806278cb19658aa4eb33f15f57e09f7fb5bc47795ac711860cfc888344e0dc"
    ),
}

# Strictly disjoint prompt & seed splits for train / held / audit activation capture
DEFAULT_TRAIN_PROMPTS: tuple[tuple[str, int], ...] = (
    (
        "masterpiece, best quality, safe, solo, 1girl, portrait, head and shoulders, "
        "natural window light, wooden cafe interior, anime illustration",
        1001,
    ),
    (
        "masterpiece, best quality, safe, solo, 1boy, dark navy jacket, standing on a quiet "
        "rainy city street with blurred storefronts, evening light, anime illustration",
        1002,
    ),
    (
        "masterpiece, best quality, safe, landscape, mountain lake at twilight, stone bridge, "
        "pine forest, drifting clouds, detailed scenery, anime background",
        1003,
    ),
    (
        "masterpiece, best quality, safe, 1girl, dynamic full body pose, flowing coat, "
        "ancient library hall with tall bookshelves, dramatic perspective, anime illustration",
        1004,
    ),
)

DEFAULT_HELD_PROMPTS: tuple[tuple[str, int], ...] = (
    (
        "masterpiece, best quality, safe, solo, 1girl, silver hair, cream sweater, looking at viewer, "
        "quiet botanical conservatory with glass arches, soft daylight, anime illustration",
        2001,
    ),
    (
        "masterpiece, best quality, safe, solo, 1boy, traveler with satchel on a coastal cliff path, "
        "lighthouse in distance, breezy sky, anime illustration",
        2002,
    ),
)

DEFAULT_AUDIT_PROMPTS: tuple[tuple[str, int], ...] = (
    (
        "masterpiece, best quality, safe, solo, 1girl, red scarf, violin case, old train station platform, "
        "overcast afternoon, medium shot, anime illustration",
        3001,
    ),
    (
        "masterpiece, best quality, safe, cozy apothecary workshop interior, glass bottles on oak shelves, "
        "hanging herbs, quiet sunbeam through leaded window, anime background",
        3002,
    ),
)


# ---------------------------------------------------------------------------
# Utility helpers: paths, hashes, finite JSON, branch ranges
# ---------------------------------------------------------------------------


def default_cache_dir() -> Path:
    """Resolve default cache directory (/content on Colab, /nvme/tmp locally)."""
    env = os.environ.get("ANIMA_MERGE_CACHE_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    if Path("/content").is_dir():
        return Path("/content/cache/anima-merge")
    if Path("/nvme").is_dir():
        return Path("/nvme/tmp/anima-merge-cache")
    return Path.home() / ".cache" / "anima-merge"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def range_label(lo: int, hi: int) -> str:
    """Format half-open [lo, hi) as inclusive 'lo-hi_incl' (e.g. '192-223')."""
    return f"{lo}-{hi - 1}"


def branch_range_for_index(branch_idx: int, range_size: int = ANIMA_RANGE_SIZE) -> str:
    lo = (branch_idx // range_size) * range_size
    hi = min(lo + range_size, ANIMA_NUM_BRANCHES)
    return range_label(lo, hi)


def parse_branch_ranges(
    spec: str | Sequence[str] | None,
    num_branches: int = ANIMA_NUM_BRANCHES,
    range_size: int = ANIMA_RANGE_SIZE,
) -> list[tuple[int, int]]:
    """Parse range spec like '0-31,192-223' or 'all' into half-open (lo, hi) pairs."""
    if spec is None or spec == "all":
        return [
            (lo, min(lo + range_size, num_branches))
            for lo in range(0, num_branches, range_size)
        ]
    tokens = [t.strip() for t in (spec.split(",") if isinstance(spec, str) else spec) if t.strip()]
    if not tokens or tokens == ["all"]:
        return parse_branch_ranges(None, num_branches=num_branches, range_size=range_size)
    out: list[tuple[int, int]] = []
    for tok in tokens:
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            lo = int(a_s)
            hi = int(b_s) + 1  # inclusive end -> half-open
        else:
            lo = int(tok)
            hi = lo + 1
        if not (0 <= lo < hi <= num_branches):
            raise ValueError(f"Branch range {tok!r} out of bounds for num_branches={num_branches}")
        out.append((lo, hi))
    return out


def expand_branch_indices(ranges: Sequence[tuple[int, int]]) -> list[int]:
    indices: list[int] = []
    seen: set[int] = set()
    for lo, hi in ranges:
        for idx in range(lo, hi):
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
    return indices


def assert_finite_json(obj: Any, path: str = "$") -> None:
    """Recursively verify every float is finite before serialization."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_finite_json(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite_json(v, f"{path}[{i}]")
        return
    raise TypeError(f"Non-JSON value at {path}: {type(obj).__name__}")


def atomic_write_json(path: str | Path, data: Mapping[str, Any]) -> None:
    assert_finite_json(data)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def branch_input_dim(branch_idx: int) -> int:
    """Return exact Anima Turbo v1.1 input width for branch index 0..223."""
    name = ANIMA_BRANCH_NAMES[branch_idx]
    if ".attn2.to_k" in name or ".attn2.to_v" in name:
        return ANIMA_D_IN_CROSS_KV
    return ANIMA_D_IN_SELF


# ---------------------------------------------------------------------------
# Lightweight routed-v1 / alpha-v2 PyTorch modules (exact forward pass)
# ---------------------------------------------------------------------------


def _make_leaky_mlp(in_dim: int, out_dim: int, hidden_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for width in (in_dim, hidden_dim, hidden_dim):
        layers.extend((nn.Linear(width, hidden_dim), nn.LeakyReLU(0.2)))
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class AnimaRoutedMLP(nn.Module):
    """Exact ``anima-turbo-routed-particles-v1`` per-branch routed bottleneck."""

    def __init__(
        self,
        rank: int = ANIMA_RANK,
        particle_dim: int = ANIMA_PARTICLE_DIM,
        branch_width: int = ANIMA_BRANCH_WIDTH,
        router_width: int = ANIMA_ROUTER_WIDTH,
    ) -> None:
        super().__init__()
        self.rank = int(rank)
        self.particle_dim = int(particle_dim)
        self.branch_width = int(branch_width)
        self.router_width = int(router_width)
        self.router = _make_leaky_mlp(self.rank, self.particle_dim, self.router_width)
        self.net = _make_leaky_mlp(self.rank + self.particle_dim, self.rank, self.branch_width)

    def forward(self, u: torch.Tensor, particles: torch.Tensor) -> torch.Tensor:
        q = self.router(u)
        w = (q @ particles.T / math.sqrt(particles.shape[-1])).softmax(dim=-1)
        z = w @ particles
        return self.net(torch.cat((u, z), dim=-1))


class AnimaRoutedBranch(nn.Module):
    """One real Anima 224-branch routed particle adapter branch.

    Exact unscaled forward pass (matching ``particle_sliders.routed_mixer.Branch``):
        u = x.float() @ W_d.T
        w = softmax(router(u) @ P.T / sqrt(d_z))
        z = w @ P
        raw_delta = net([u, z]) @ W_u.T

    Calibrated output (``calibrated_forward``):
        delta = raw_delta * (alpha / rank) * strength

    Keeping ``forward(x, particles)`` unscaled avoids double-multiplying ``alpha / rank``
    when callers pass ``weights = [strength * src.source_gain]`` into ``v42`` / ``solver``.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        rank: int = ANIMA_RANK,
        particle_dim: int = ANIMA_PARTICLE_DIM,
        branch_width: int = ANIMA_BRANCH_WIDTH,
        router_width: int = ANIMA_ROUTER_WIDTH,
        alpha: float = float(ANIMA_RANK),
        name: str = "",
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.rank = int(rank)
        self.particle_dim = int(particle_dim)
        self.branch_width = int(branch_width)
        self.router_width = int(router_width)
        self.alpha = float(alpha)
        self.name = str(name)
        self.down = nn.Linear(self.d_in, self.rank, bias=False)
        self.routed = AnimaRoutedMLP(
            rank=self.rank,
            particle_dim=self.particle_dim,
            branch_width=self.branch_width,
            router_width=self.router_width,
        )
        self.up = nn.Linear(self.rank, self.d_out, bias=False)

    @property
    def source_gain(self) -> float:
        return self.alpha / float(self.rank)

    def raw_delta(self, x: torch.Tensor, particles: torch.Tensor) -> torch.Tensor:
        """Unscaled branch output ``up(routed(down(x), particles))``."""
        return self.up(self.routed(self.down(x.float()), particles))

    def forward(self, x: torch.Tensor, particles: torch.Tensor) -> torch.Tensor:
        """Unscaled forward matching ``routed_mixer.Branch``."""
        return self.raw_delta(x, particles)

    def calibrated_forward(
        self,
        x: torch.Tensor,
        particles: torch.Tensor,
        strength: float = 1.0,
    ) -> torch.Tensor:
        """Calibrated output: ``raw_delta * (alpha / rank) * strength``."""
        scale = self.source_gain * float(strength)
        out = self.raw_delta(x, particles)
        return out if scale == 1.0 else out * scale

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass
class SliderRecord:
    """Loaded metadata & lazy/materialized weights handle for one 224-branch Anima slider."""

    slider_id: str
    path: Path
    repo_id: str
    hf_filename: str
    variant: str
    sha256: str
    file_bytes: int
    format_name: str
    num_branches: int
    rank: int
    branch_width: int
    router_width: int
    num_particles: int
    particle_dim: int
    network_alpha: float
    single_param_count: int
    particles: torch.Tensor  # [P, d_z] float32 on CPU
    metadata: dict[str, Any] = field(default_factory=dict)
    _synthetic_branches: list[AnimaRoutedBranch] | None = field(default=None, repr=False)

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "slider_id": self.slider_id,
            "path": str(self.path),
            "repo_id": self.repo_id,
            "hf_filename": self.hf_filename,
            "variant": self.variant,
            "sha256": self.sha256,
            "file_bytes": int(self.file_bytes),
            "format": self.format_name,
            "num_branches": int(self.num_branches),
            "rank": int(self.rank),
            "branch_width": int(self.branch_width),
            "router_width": int(self.router_width),
            "num_particles": int(self.num_particles),
            "particle_dim": int(self.particle_dim),
            "network_alpha": float(self.network_alpha),
            "source_gain": float(self.network_alpha / float(self.rank)),
            "single_param_count": int(self.single_param_count),
        }

    def load_branch(self, branch_idx: int, device: torch.device | str = "cpu") -> AnimaRoutedBranch:
        """Load a single branch cleanly from safetensors without materializing all 224 on GPU."""
        if self._synthetic_branches is not None:
            return self._synthetic_branches[branch_idx].to(device=device)
        prefix = f"branches.{branch_idx}."
        with safe_open(str(self.path), framework="pt", device="cpu") as fh:
            down_w = fh.get_tensor(prefix + "down.weight")
            up_w = fh.get_tensor(prefix + "up.weight")
            alpha_key = prefix + "alpha"
            alpha = float(fh.get_tensor(alpha_key).item()) if alpha_key in fh.keys() else self.network_alpha
            branch = AnimaRoutedBranch(
                d_in=int(down_w.shape[1]),
                d_out=int(up_w.shape[0]),
                rank=self.rank,
                particle_dim=self.particle_dim,
                branch_width=self.branch_width,
                router_width=self.router_width,
                alpha=alpha,
                name=(
                    ANIMA_BRANCH_NAMES[branch_idx]
                    if branch_idx < len(ANIMA_BRANCH_NAMES)
                    else f"branch_{branch_idx}"
                ),
            )
            state: dict[str, torch.Tensor] = {
                "down.weight": down_w.float(),
                "up.weight": up_w.float(),
            }
            for sub in ("router", "net"):
                for layer_idx in (0, 2, 4, 6):
                    for param in ("weight", "bias"):
                        k = f"routed.{sub}.{layer_idx}.{param}"
                        state[k] = fh.get_tensor(prefix + k).float()
        branch.load_state_dict(state, strict=True)
        return branch.requires_grad_(False).eval().to(device=device)

    def load_branches(
        self,
        branch_indices: Sequence[int],
        device: torch.device | str = "cpu",
    ) -> dict[int, AnimaRoutedBranch]:
        """Batch-load a slice of branches (e.g. a 32-branch range) in one file open."""
        if self._synthetic_branches is not None:
            return {i: self._synthetic_branches[i].to(device=device) for i in branch_indices}
        out: dict[int, AnimaRoutedBranch] = {}
        with safe_open(str(self.path), framework="pt", device="cpu") as fh:
            all_keys = set(fh.keys())
            for branch_idx in branch_indices:
                prefix = f"branches.{branch_idx}."
                down_w = fh.get_tensor(prefix + "down.weight")
                up_w = fh.get_tensor(prefix + "up.weight")
                alpha_key = prefix + "alpha"
                alpha = float(fh.get_tensor(alpha_key).item()) if alpha_key in all_keys else self.network_alpha
                branch = AnimaRoutedBranch(
                    d_in=int(down_w.shape[1]),
                    d_out=int(up_w.shape[0]),
                    rank=self.rank,
                    particle_dim=self.particle_dim,
                    branch_width=self.branch_width,
                    router_width=self.router_width,
                    alpha=alpha,
                    name=(
                        ANIMA_BRANCH_NAMES[branch_idx]
                        if branch_idx < len(ANIMA_BRANCH_NAMES)
                        else f"branch_{branch_idx}"
                    ),
                )
                state: dict[str, torch.Tensor] = {
                    "down.weight": down_w.float(),
                    "up.weight": up_w.float(),
                }
                for sub in ("router", "net"):
                    for layer_idx in (0, 2, 4, 6):
                        for param in ("weight", "bias"):
                            k = f"routed.{sub}.{layer_idx}.{param}"
                            state[k] = fh.get_tensor(prefix + k).float()
                branch.load_state_dict(state, strict=True)
                out[branch_idx] = branch.requires_grad_(False).eval().to(device=device)
        return out


# ---------------------------------------------------------------------------
# Public Hugging Face slider downloader (zero HF token required)
# ---------------------------------------------------------------------------


def _download_hf_public_file(repo_id: str, filename: str, dest_dir: Path) -> Path:
    """Download a public file from Hugging Face Hub without requiring an HF token."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_rel = Path(repo_id.replace("/", "__")) / filename
    local_target = dest_dir / safe_rel
    if local_target.exists() and local_target.stat().st_size > 0:
        return local_target
    local_target.parent.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=str(dest_dir / "hf_hub"),
            token=False,
        )
        src = Path(cached).resolve()
        if not local_target.exists():
            try:
                os.symlink(src, local_target)
            except OSError:
                shutil.copy2(src, local_target)
        return local_target
    except ImportError:
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        fd, tmp_name = tempfile.mkstemp(dir=local_target.parent, prefix=".dl-")
        os.close(fd)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "particle-slider-merging/c15"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_name, "wb") as out_fh:
                shutil.copyfileobj(resp, out_fh, length=4 * 1024 * 1024)
            os.replace(tmp_name, local_target)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        return local_target


def resolve_slider_spec(slider_id: str) -> SliderSpec:
    if slider_id in ALL_SLIDERS:
        return ALL_SLIDERS[slider_id]
    raise KeyError(
        f"Unknown Anima slider {slider_id!r}. Primary: {sorted(PRIMARY_SLIDERS)}; "
        f"Research ({len(RESEARCH_SLIDERS)}): {list(DEFAULT_N10_EXTRA_SLIDERS)}..."
    )


def load_slider_checkpoint(
    slider_id: str,
    *,
    variant: str = "unit_alpha",
    cache_dir: str | Path | None = None,
    local_path: str | Path | None = None,
) -> SliderRecord:
    """Download (if needed) and inspect a real 224-branch Anima routed slider checkpoint."""
    if local_path is not None:
        path = Path(local_path).resolve()
        repo_id = "local"
        hf_filename = path.name
    else:
        spec = resolve_slider_spec(slider_id)
        hf_filename = spec.filename_for_variant(variant)
        repo_id = spec.repo_id
        root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        path = _download_hf_public_file(repo_id, hf_filename, root / "sliders")

    resolved_path = path.resolve()
    sha = file_sha256(resolved_path)
    fbytes = resolved_path.stat().st_size

    with safe_open(str(resolved_path), framework="pt", device="cpu") as fh:
        raw_meta = fh.metadata() or {}
        if "anima" not in raw_meta:
            raise ValueError(f"Checkpoint {resolved_path} missing 'anima' metadata header")
        meta = json.loads(raw_meta["anima"])
        fmt = meta.get("format")
        if fmt not in (ROUTED_V1_FORMAT, ROUTED_ALPHA_V2_FORMAT):
            raise ValueError(
                f"Slider {slider_id!r} at {resolved_path} has format={fmt!r}; "
                f"expected {ROUTED_V1_FORMAT!r} or {ROUTED_ALPHA_V2_FORMAT!r}"
            )
        arch = meta["architecture"]
        targets = meta.get("targets", [])
        num_branches = len(targets)
        if num_branches != ANIMA_NUM_BRANCHES:
            raise ValueError(f"Expected {ANIMA_NUM_BRANCHES} branches, got {num_branches}")
        particles = fh.get_tensor("particles").float().contiguous()
        keys = list(fh.keys())
        param_count = 0
        for k in keys:
            if k.endswith(".alpha"):
                continue
            sl = fh.get_slice(k)
            n_el = 1
            for dim in sl.get_shape():
                n_el *= int(dim)
            param_count += n_el
        network_alpha = float(meta.get("network_alpha", arch["rank"]))

    return SliderRecord(
        slider_id=slider_id,
        path=resolved_path,
        repo_id=repo_id,
        hf_filename=hf_filename,
        variant=variant,
        sha256=sha,
        file_bytes=fbytes,
        format_name=fmt,
        num_branches=num_branches,
        rank=int(arch["rank"]),
        branch_width=int(arch["branch_width"]),
        router_width=int(arch["router_width"]),
        num_particles=int(arch["particles"]),
        particle_dim=int(arch["particle_dim"]),
        network_alpha=network_alpha,
        single_param_count=param_count,
        particles=particles,
        metadata=meta,
    )


def load_slider_set(
    slider_ids: Sequence[str],
    *,
    variant: str = "unit_alpha",
    cache_dir: str | Path | None = None,
) -> list[SliderRecord]:
    out: list[SliderRecord] = []
    for idx, sid in enumerate(slider_ids, start=1):
        print(f"[c15] Loading slider {idx}/{len(slider_ids)}: {sid} (variant={variant})", flush=True)
        out.append(load_slider_checkpoint(sid, variant=variant, cache_dir=cache_dir))
    return out


# ---------------------------------------------------------------------------
# Self-contained circlestone-labs/Anima:turbo-v1.1 converter & collector
# ---------------------------------------------------------------------------


def _ensure_converter_scripts(converter_dir: Path) -> None:
    converter_dir.mkdir(parents=True, exist_ok=True)
    for name, expected_sha in ANIMA_CONVERTER_FILES.items():
        path = converter_dir / name
        if not path.exists():
            url = (
                f"https://raw.githubusercontent.com/huggingface/diffusers/"
                f"{ANIMA_DIFFUSERS_REV}/scripts/{name}"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "particle-slider-merging/c15"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                path.write_bytes(resp.read())
        actual = file_sha256(path)
        if actual != expected_sha:
            raise ValueError(f"Converter checksum mismatch for {name}: {actual} != {expected_sha}")


def ensure_anima_turbo_model(
    model_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
    verify_hashes: bool = True,
) -> Path:
    """Ensure converted Diffusers ModularPipeline for ``circlestone-labs/Anima:turbo-v1.1``.

    Self-contained: does NOT require the external ``anima-particle-sliders`` repository.
    If ``model_dir`` already contains ``modular_model_index.json`` and transformer weights
    (e.g. ``/nvme/dev/hypergan/anima-qualification-1211/model`` or cached ``/content/anima-turbo-v1.1``),
    returns immediately without re-downloading.
    """
    out_dir = Path(model_dir).expanduser().resolve()
    required_files = (
        out_dir / "modular_model_index.json",
        out_dir / "transformer" / "diffusion_pytorch_model.safetensors",
        out_dir / "text_encoder" / "model.safetensors",
        out_dir / "text_conditioner" / "diffusion_pytorch_model.safetensors",
    )
    if all(p.exists() for p in required_files):
        print(f"[c15] Reusing converted Anima Turbo v1.1 model at {out_dir}", flush=True)
        return out_dir

    print(f"[c15] Downloading & converting {ANIMA_BASE_MODEL_ID} -> {out_dir} ...", flush=True)

    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download circlestone-labs/Anima:turbo-v1.1"
        ) from exc

    cache_root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    hf_cache = str(cache_root / "hf_hub")
    converter_dir = out_dir.parent / "_anima_converter"
    _ensure_converter_scripts(converter_dir)

    weights: dict[str, str] = {}
    for rel_name, expected_sha in ANIMA_SOURCE_FILES.items():
        downloaded = hf_hub_download(
            repo_id=ANIMA_BASE_REPO,
            filename=rel_name,
            revision=ANIMA_BASE_REV,
            cache_dir=hf_cache,
            token=False,
        )
        if verify_hashes:
            actual = file_sha256(downloaded)
            if actual != expected_sha:
                raise ValueError(f"Weight checksum mismatch for {rel_name}: {actual} != {expected_sha}")
        weights[Path(rel_name).name] = downloaded

    tokenizers = Path(
        snapshot_download(
            repo_id=ANIMA_TOKENIZER_REPO,
            revision=ANIMA_TOKENIZER_REV,
            allow_patterns=["tokenizer/*", "t5_tokenizer/*"],
            cache_dir=hf_cache,
            token=False,
        )
    )

    state = load_file(weights["anima-turbo-v1.1.safetensors"], device="cpu")
    prefix = "model.diffusion_model."
    normalized_tmp: Path | None = None
    if any(k.startswith(prefix) for k in state):
        if not all(k.startswith(prefix) for k in state):
            raise ValueError("Unexpected mixed transformer key prefixes in anima-turbo-v1.1")
        normalized_tmp = converter_dir / "turbo-unprefixed.safetensors"
        save_file({"net." + k[len(prefix) :]: v for k, v in state.items()}, str(normalized_tmp))
        weights["anima-turbo-v1.1.safetensors"] = str(normalized_tmp)
    del state
    gc.collect()

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(converter_dir / "convert_anima_to_diffusers.py"),
        "--transformer_ckpt_path",
        weights["anima-turbo-v1.1.safetensors"],
        "--text_encoder_ckpt_path",
        weights["qwen_3_06b_base.safetensors"],
        "--vae_ckpt_path",
        weights["qwen_image_vae.safetensors"],
        "--qwen_tokenizer_path",
        str(tokenizers / "tokenizer"),
        "--t5_tokenizer_path",
        str(tokenizers / "t5_tokenizer"),
        "--output_path",
        str(out_dir),
        "--save_pipeline",
        "--dtype",
        "bf16",
    ]
    try:
        subprocess.run(cmd, check=True)
    finally:
        if normalized_tmp is not None and normalized_tmp.exists():
            normalized_tmp.unlink()

    return out_dir


@dataclass(frozen=True)
class ActivationCaptureConfig:
    """Configuration for real 224-branch Anima activation capture."""

    train_rows: int = 2048
    held_rows: int = 1024
    audit_rows: int = 1024
    width: int = 512
    height: int = 512
    steps: int = 10
    train_prompts: tuple[tuple[str, int], ...] = DEFAULT_TRAIN_PROMPTS
    held_prompts: tuple[tuple[str, int], ...] = DEFAULT_HELD_PROMPTS
    audit_prompts: tuple[tuple[str, int], ...] = DEFAULT_AUDIT_PROMPTS

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


def _encode_anima_prompt(pipe: Any, prompt: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    tok = pipe.tokenizer([prompt], padding="longest", max_length=512, truncation=True, return_tensors="pt")
    ids = tok.input_ids.to(device)
    mask = tok.attention_mask.to(device)
    if ids.shape[-1] == 0:
        ids = ids.new_zeros((1, 1))
        mask = mask.new_zeros((1, 1))
    qwen = pipe.text_encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    qwen = qwen * mask.to(qwen.dtype).unsqueeze(-1)
    t5 = pipe.t5_tokenizer([prompt], padding="longest", max_length=512, truncation=True, return_tensors="pt")
    return pipe.text_conditioner(
        source_hidden_states=qwen,
        target_input_ids=t5.input_ids.to(device),
        target_attention_mask=t5.attention_mask.to(device),
        source_attention_mask=mask,
    )


@torch.no_grad()
def _capture_split_activations(
    pipe: Any,
    prompts_and_seeds: Sequence[tuple[str, int]],
    target_rows: int,
    *,
    width: int,
    height: int,
    steps: int,
    device: torch.device,
    dtype: torch.dtype,
    active_adapters: Sequence[tuple[SliderRecord, float]] = (),
) -> list[torch.Tensor]:
    """Run 10-step Euler denoising and capture FP16 linear inputs for all 224 branches on CPU."""
    import numpy as np

    transformer = pipe.transformer
    modules = dict(transformer.named_modules())
    target_modules = [modules[name] for name in ANIMA_BRANCH_NAMES]
    scale = int(pipe.vae_scale_factor)
    in_channels = int(transformer.config.in_channels)

    total_calls = len(prompts_and_seeds) * steps
    captured: list[list[torch.Tensor]] = [[] for _ in range(ANIMA_NUM_BRANCHES)]
    call_counter = [0]

    # Optional rack-anchored adapters attached on GPU during denoising
    loaded_rack: list[tuple[dict[int, AnimaRoutedBranch], torch.Tensor, float]] = []
    if active_adapters:
        all_idx = list(range(ANIMA_NUM_BRANCHES))
        for rec, strength in active_adapters:
            if float(strength) == 0.0:
                continue
            loaded_rack.append((rec.load_branches(all_idx, device=device), rec.particles.to(device), float(strength)))

    with ExitStack() as stack:
        for b_idx, mod in enumerate(target_modules):
            def pre_hook(_module, args, idx: int = b_idx):
                c = call_counter[0]
                count = (c + 1) * target_rows // total_calls - c * target_rows // total_calls
                if count <= 0:
                    return
                x = args[0].reshape(-1, args[0].shape[-1])
                sel = torch.arange(count, device=x.device) * len(x) // count
                captured[idx].append(x[sel].detach().to(dtype=torch.float16, device="cpu"))

            stack.callback(mod.register_forward_pre_hook(pre_hook).remove)

            if loaded_rack:
                def post_hook(_module, args, output, idx: int = b_idx):
                    delta = None
                    x_in = args[0]
                    for bmap, cloud, strength in loaded_rack:
                        part = bmap[idx].calibrated_forward(x_in, cloud, strength=strength)
                        delta = part if delta is None else delta + part
                    return output if delta is None else output + delta.to(output.dtype)

                stack.callback(mod.register_forward_hook(post_hook).remove)

        padding_mask = torch.zeros(1, 1, height, width, device=device, dtype=dtype)
        # Pre-encode prompts first so text encoders can be offloaded on 24GB GPUs
        embeds: list[torch.Tensor] = []
        if hasattr(pipe, "text_encoder") and hasattr(pipe, "text_conditioner"):
            pipe.text_encoder.requires_grad_(False).eval().to(device=device)
            pipe.text_conditioner.requires_grad_(False).eval().to(device=device)
            for prompt, _ in prompts_and_seeds:
                embeds.append(_encode_anima_prompt(pipe, prompt, device, dtype).detach().cpu())
            pipe.text_encoder.to("cpu")
            pipe.text_conditioner.to("cpu")
            if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        else:
            for prompt, _ in prompts_and_seeds:
                embeds.append(_encode_anima_prompt(pipe, prompt, device, dtype).detach().cpu())

        transformer.requires_grad_(False).eval().to(device=device)
        for (_, seed), embed_cpu in zip(prompts_and_seeds, embeds, strict=True):
            embed = embed_cpu.to(device=device, dtype=dtype)
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            latent = torch.randn(
                1,
                in_channels,
                1,
                height // scale,
                width // scale,
                generator=gen,
                dtype=torch.float32,
            ).to(device)
            sched = pipe.scheduler.from_config(pipe.scheduler.config)
            sched.set_timesteps(sigmas=np.linspace(1.0, 1.0 / steps, steps), device=device)
            sched.set_begin_index(0)

            for timestep in sched.timesteps:
                t = torch.as_tensor(timestep, device=device).reshape(-1).expand(1)
                t = t.to(dtype) / sched.config.num_train_timesteps
                vel = transformer(
                    hidden_states=latent.to(dtype),
                    timestep=t,
                    encoder_hidden_states=embed,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0]
                latent = sched.step(vel.to(dtype), timestep, latent, return_dict=False)[0]
                call_counter[0] += 1

    del loaded_rack
    out: list[torch.Tensor] = []
    for idx in range(ANIMA_NUM_BRANCHES):
        if not captured[idx]:
            raise RuntimeError(f"No activations captured for branch {idx} ({ANIMA_BRANCH_NAMES[idx]})")
        cat = torch.cat(captured[idx], dim=0).contiguous()
        if cat.shape[0] != target_rows:
            raise RuntimeError(f"Branch {idx} captured {cat.shape[0]} rows, expected {target_rows}")
        out.append(cat)
    return out


def activation_shard_path(cache_dir: Path, split: str, lo: int, hi: int) -> Path:
    return cache_dir / f"activations_{split}_range_{lo:03d}_{hi - 1:03d}.pt"


def collect_anima_activations(
    *,
    model_dir: str | Path,
    activation_dir: str | Path,
    config: ActivationCaptureConfig = ActivationCaptureConfig(),
    device: str = "cuda:0",
    cache_dir: str | Path | None = None,
    active_adapters: Sequence[tuple[SliderRecord, float]] = (),
    force: bool = False,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """Capture (or reuse) sharded FP16 224-branch Anima activations for train/held/audit splits."""
    act_dir = Path(activation_dir).expanduser().resolve()
    manifest_path = act_dir / "manifest.json"
    expected_fp = config.fingerprint()

    if not force and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fp_ok = reuse_existing or (manifest.get("config_fingerprint") == expected_fp)
        if fp_ok:
            all_present = all(
                activation_shard_path(act_dir, split, lo, hi).exists()
                for split in ("train", "held", "audit")
                for lo, hi in ANIMA_BRANCH_RANGES
            )
            if all_present:
                manifest["manifest_sha256"] = file_sha256(manifest_path)
                manifest["reused"] = True
                print(
                    f"[c15] Reusing cached 224-branch activations at {act_dir} "
                    f"(fingerprint={manifest.get('config_fingerprint')}, sha={manifest['manifest_sha256'][:12]})",
                    flush=True,
                )
                return manifest

    try:
        from diffusers import ModularPipeline
    except ImportError as exc:
        raise RuntimeError(
            "diffusers is required for real Anima activation capture. Install pinned revision:\n"
            f"  uv pip install --system --no-deps git+https://github.com/huggingface/diffusers.git@{ANIMA_DIFFUSERS_REV}"
        ) from exc

    converted = ensure_anima_turbo_model(model_dir, cache_dir=cache_dir)
    dev = torch.device(device)
    dtype = torch.bfloat16

    t0 = time.monotonic()
    print(f"[c15] Loading ModularPipeline from {converted} on {dev} (bf16)...", flush=True)
    pipe = ModularPipeline.from_pretrained(str(converted), local_files_only=True)
    pipe.load_components(dtype=dtype)

    act_dir.mkdir(parents=True, exist_ok=True)
    shards_meta: dict[str, dict[str, Any]] = {}
    try:
        split_specs = (
            ("train", config.train_prompts, config.train_rows),
            ("held", config.held_prompts, config.held_rows),
            ("audit", config.audit_prompts, config.audit_rows),
        )
        for split, prompts_seeds, rows in split_specs:
            t_sp = time.monotonic()
            print(
                f"[c15] Capturing {split} activations ({rows} rows/branch across "
                f"{len(prompts_seeds)} prompts x {config.steps} Euler steps)...",
                flush=True,
            )
            tensors = _capture_split_activations(
                pipe,
                prompts_seeds,
                rows,
                width=config.width,
                height=config.height,
                steps=config.steps,
                device=dev,
                dtype=dtype,
                active_adapters=active_adapters,
            )
            shards_meta[split] = {}
            for lo, hi in ANIMA_BRANCH_RANGES:
                shard_path = activation_shard_path(act_dir, split, lo, hi)
                shard_dict = {idx: tensors[idx] for idx in range(lo, hi)}
                tmp = shard_path.with_suffix(".pt.tmp")
                torch.save(shard_dict, tmp)
                os.replace(tmp, shard_path)
                shards_meta[split][range_label(lo, hi)] = {
                    "path": shard_path.name,
                    "bytes": shard_path.stat().st_size,
                    "sha256": file_sha256(shard_path),
                    "rows": rows,
                }
            print(f"[c15] Saved {split} shards ({round(time.monotonic() - t_sp, 1)}s)", flush=True)
            del tensors
            gc.collect()
    finally:
        del pipe
        gc.collect()
        if dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    manifest = {
        "schema": "anima-activations-v1",
        "model_id": ANIMA_BASE_MODEL_ID,
        "model_dir": str(converted),
        "config": asdict(config),
        "config_fingerprint": expected_fp,
        "num_branches": ANIMA_NUM_BRANCHES,
        "rack_anchored": bool(active_adapters),
        "rack_sliders": [(r.slider_id, float(s)) for r, s in active_adapters],
        "capture_wall_seconds": round(time.monotonic() - t0, 3),
        "shards": shards_meta,
    }
    atomic_write_json(manifest_path, manifest)
    manifest["manifest_sha256"] = file_sha256(manifest_path)
    manifest["reused"] = False
    return manifest


class ActivationStore:
    """Memory-bounded reader over sharded FP16 activation files OR in-memory synthetic tensors."""

    def __init__(
        self,
        *,
        activation_dir: Path | None = None,
        memory_splits: dict[str, dict[int, torch.Tensor]] | None = None,
        num_branches: int = ANIMA_NUM_BRANCHES,
        range_size: int = ANIMA_RANGE_SIZE,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        self.activation_dir = activation_dir
        self.memory_splits = memory_splits
        self.num_branches = int(num_branches)
        self.range_size = int(range_size)
        self.manifest = manifest or {}
        self._shard_cache: dict[tuple[str, int, int], dict[int, torch.Tensor]] = {}

    def _range_bounds(self, branch_idx: int) -> tuple[int, int]:
        lo = (branch_idx // self.range_size) * self.range_size
        hi = min(lo + self.range_size, self.num_branches)
        return lo, hi

    def clear_cache(self) -> None:
        self._shard_cache.clear()

    def get(
        self,
        split: str,
        branch_idx: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if self.memory_splits is not None:
            return self.memory_splits[split][branch_idx].to(device=device, dtype=dtype)
        assert self.activation_dir is not None
        lo, hi = self._range_bounds(branch_idx)
        key = (split, lo, hi)
        if key not in self._shard_cache:
            # Keep at most 3 shards (train/held/audit for current 32-branch range) in RAM
            if len(self._shard_cache) >= 3:
                for old_k in list(self._shard_cache):
                    if old_k[1:] != (lo, hi):
                        del self._shard_cache[old_k]
            shard_path = activation_shard_path(self.activation_dir, split, lo, hi)
            self._shard_cache[key] = torch.load(shard_path, map_location="cpu", weights_only=True)
        return self._shard_cache[key][branch_idx].to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Synthetic Anima-geometry fixture & activation generator (CPU smoke mode)
# ---------------------------------------------------------------------------


def make_synthetic_anima_bundle(
    slider_ids: Sequence[str],
    *,
    num_branches: int = 8,
    d_in_self: int = 32,
    d_in_cross: int = 24,
    d_out: int = 32,
    rank: int = ANIMA_RANK,
    branch_width: int = 24,
    router_width: int = 12,
    num_particles: int = 32,
    particle_dim: int = ANIMA_PARTICLE_DIM,
    train_rows: int = 192,
    held_rows: int = 96,
    audit_rows: int = 96,
    seed: int = 210,
) -> tuple[list[SliderRecord], ActivationStore]:
    """Build realistic miniature routed-v1 sliders & structured activations for CPU smoke tests.

    Includes:
    - Exact ``anima-turbo-routed-particles-v1`` / ``alpha-v2`` branch topology
    - Distinct per-slider routing manifolds + calibrated alpha spread (making ``dusk`` a
      genuine weak/distinct canary whose energy can be overshadowed by stronger sliders)
    - Structured low-rank + heavy-tail activations with progressively harder late branches.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    branch_dims = [
        (d_in_cross if (b % 8 in (5, 6)) else d_in_self, d_out)
        for b in range(num_branches)
    ]

    # Build structured activations per branch (shared latent subspace + rank-deficient cross-attn)
    memory_splits: dict[str, dict[int, torch.Tensor]] = {"train": {}, "held": {}, "audit": {}}
    for b_idx, (d_in, _) in enumerate(branch_dims):
        eff_rank = max(6, d_in // (3 if (b_idx % 8 in (5, 6)) else 2))
        basis = torch.randn(eff_rank, d_in, generator=gen) / math.sqrt(eff_rank)
        # Late branches have sharper anisotropy (mimicking harder 192-223 late transformer blocks)
        depth_factor = 1.0 + 1.5 * (b_idx / max(1, num_branches - 1))
        spectrum = torch.linspace(depth_factor, 0.25, eff_rank)
        for split, n_rows in (("train", train_rows), ("held", held_rows), ("audit", audit_rows)):
            coeffs = torch.randn(n_rows, eff_rank, generator=gen) * spectrum
            noise = 0.08 * torch.randn(n_rows, d_in, generator=gen)
            x = coeffs @ basis + noise
            if split == "audit":
                # Slight natural domain shift on unseen prompts
                x = 1.05 * x + 0.05 * torch.randn(1, d_in, generator=gen)
            memory_splits[split][b_idx] = x.to(torch.float16)

    records: list[SliderRecord] = []
    for s_idx, sid in enumerate(slider_ids):
        s_gen = torch.Generator(device="cpu").manual_seed(seed + 1009 * (s_idx + 1))
        # Distinct particle cloud center per slider so naive weight averaging fails cleanly
        center = torch.randn(1, particle_dim, generator=s_gen) * 1.5
        particles = center + 0.6 * torch.randn(num_particles, particle_dim, generator=s_gen)
        # Make dusk genuinely lower-energy/distinct (canary behavior) unless overridden
        if sid == CANARY_SLIDER:
            up_scale = 0.35
            net_alpha = 16.0
        elif sid == "moonlit":
            up_scale = 1.15
            net_alpha = 23.0
        else:
            up_scale = 0.75 + 0.1 * (s_idx % 4)
            net_alpha = 8.0 + 2.0 * (s_idx % 4)

        branches: list[AnimaRoutedBranch] = []
        total_params = particles.numel()
        for b_idx, (d_in, d_o) in enumerate(branch_dims):
            b = AnimaRoutedBranch(
                d_in=d_in,
                d_out=d_o,
                rank=rank,
                particle_dim=particle_dim,
                branch_width=branch_width,
                router_width=router_width,
                alpha=net_alpha,
                name=(
                    ANIMA_BRANCH_NAMES[b_idx]
                    if b_idx < len(ANIMA_BRANCH_NAMES)
                    else f"synthetic_branch_{b_idx}"
                ),
            )
            with torch.no_grad():
                for p in b.parameters():
                    p.copy_(torch.randn(p.shape, generator=s_gen) * (1.0 / math.sqrt(max(1, p.shape[-1]))))
                # Distinct orthogonal-ish output emphasis per slider
                b.up.weight.mul_(up_scale / math.sqrt(rank))
            b.requires_grad_(False).eval()
            branches.append(b)
            total_params += b.param_count()

        records.append(
            SliderRecord(
                slider_id=sid,
                path=Path(f"synthetic://{sid}.safetensors"),
                repo_id="synthetic",
                hf_filename=f"{sid}.safetensors",
                variant="synthetic",
                sha256=hashlib.sha256(f"synthetic:{seed}:{sid}:{num_branches}".encode()).hexdigest(),
                file_bytes=total_params * 4,
                format_name=ROUTED_ALPHA_V2_FORMAT,
                num_branches=num_branches,
                rank=rank,
                branch_width=branch_width,
                router_width=router_width,
                num_particles=num_particles,
                particle_dim=particle_dim,
                network_alpha=net_alpha,
                single_param_count=total_params,
                particles=particles,
                metadata={"synthetic": True, "seed": seed},
                _synthetic_branches=branches,
            )
        )

    store = ActivationStore(
        memory_splits=memory_splits,
        num_branches=num_branches,
        range_size=min(ANIMA_RANGE_SIZE, max(1, num_branches // 2)),
        manifest={
            "schema": "anima-activations-synthetic-v1",
            "seed": seed,
            "num_branches": num_branches,
            "train_rows": train_rows,
            "held_rows": held_rows,
            "audit_rows": audit_rows,
        },
    )
    return records, store


# ---------------------------------------------------------------------------
# Solver Bridge: wires to @solver-author's particle_slider_merging.{v42,repair,fp8,metrics}
# with a clean standalone shim ONLY when unmerged in an isolated worktree.
# ---------------------------------------------------------------------------


def _has_v42_package() -> bool:
    try:
        import particle_slider_merging.v42  # noqa: F401
        return True
    except ImportError:
        return False


def _has_repair_package() -> bool:
    try:
        import particle_slider_merging.repair  # noqa: F401
        return True
    except ImportError:
        return False


def _has_fp8_package() -> bool:
    try:
        import particle_slider_merging.fp8  # noqa: F401
        return True
    except ImportError:
        return False


def _moments(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    p = pred.double()
    t = truth.double()
    return torch.stack((p.square().sum(), (p * t).sum(), t.square().sum()))


def _retention_from_tensors(pred: torch.Tensor, truth: torch.Tensor, alpha: float = 1.0) -> float:
    m = _moments(pred, truth)
    energy = float(m[2].item())
    if energy <= 0.0 or not math.isfinite(energy):
        return 0.0
    return float(solver_retention(m, alpha).item())


def _forward_compact_branch_with_strengths(
    branch: CompactBranch,
    x: torch.Tensor,
    codebook: torch.Tensor,
    strengths: Sequence[float] | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Evaluate a CompactBranch with optional per-slider strength rescaling.

    Uses ``CompactBranch.block_outputs(x, particles=..., strengths=...)`` from
    ``particle_slider_merging.solver`` (v4.2 contract) when available so exact-union
    blocks with ``own_particles`` are handled natively; falls back to manual
    per-block projection through ``reduce`` and ``up`` for legacy ``CompactBranch``.
    """
    n_blocks = len(branch.blocks)
    if strengths is None:
        scales = [1.0] * n_blocks
    else:
        if len(strengths) != n_blocks:
            raise ValueError(f"Expected {n_blocks} strengths, got {len(strengths)}")
        scales = [float(s) for s in strengths]

    if hasattr(branch, "block_outputs"):
        per_block_outs = list(branch.block_outputs(x, particles=codebook, strengths=scales))
        total = per_block_outs[0]
        for out_j in per_block_outs[1:]:
            total = total + out_j
        return total, per_block_outs

    per_block_outs = []
    offset = 0
    reduce_w = branch.reduce.weight
    up_w = branch.up.weight
    for block, s in zip(branch.blocks, scales, strict=True):
        own_p = getattr(block, "_own_particles", None)
        if own_p is None:
            own_p = getattr(block, "own_particles", None)
        feat = block(x, own_p if own_p is not None else codebook)
        r = feat.shape[-1]
        part_w = reduce_w[:, offset : offset + r]
        offset += r
        out_j = (feat @ part_w.T) @ up_w.T
        if s != 1.0:
            out_j = out_j * s
        per_block_outs.append(out_j)

    total = per_block_outs[0]
    for out_j in per_block_outs[1:]:
        total = total + out_j
    return total, per_block_outs


def _compact_branch_param_count(branch: CompactBranch) -> int:
    return sum(p.numel() for p in branch.parameters())


@dataclass(frozen=True)
class ShimBudgetRung:
    """Fallback rung matching ``particle_slider_merging.repair.BudgetRung``."""

    name: str
    budget: Budget | None
    exact_union: bool = False


@dataclass(frozen=True)
class ShimBudgetLadder:
    """Fallback ladder matching ``particle_slider_merging.repair.BudgetLadder``."""

    rungs: tuple[ShimBudgetRung, ...]


def make_budget_ladder(
    n_sources: int,
    *,
    rank: int = ANIMA_RANK,
    hidden: int = ANIMA_BRANCH_WIDTH,
    particles: int = ANIMA_PARTICLES,
    up_max: int | None = None,
) -> Any:
    """Return ``repair.BudgetLadder.default(...)`` when installed, else matching fallback ladder."""
    if _has_repair_package():
        from particle_slider_merging import repair  # type: ignore[import-not-found]

        return repair.BudgetLadder.default(
            n_sources,
            rank=rank,
            hidden=hidden,
            particles=particles,
            up_max=up_max,
        )

    full_up = rank * n_sources if up_max is None else min(rank * n_sources, int(up_max))
    p_base = min(particles, 16 if n_sources <= 3 else min(64, 16 * ((n_sources + 2) // 3)))
    return ShimBudgetLadder(
        rungs=(
            ShimBudgetRung(
                "compact",
                Budget(
                    particles=min(particles, max(8, p_base)),
                    hidden=min(hidden, 16 if n_sources <= 3 else 20),
                    down=min(rank, 6),
                    up=min(full_up, max(rank, n_sources * 4)),
                ),
                exact_union=False,
            ),
            ShimBudgetRung(
                "medium",
                Budget(
                    particles=min(particles, max(16, p_base * 2)),
                    hidden=min(hidden, 28),
                    down=min(rank, 7),
                    up=min(full_up, max(rank, n_sources * 6)),
                ),
                exact_union=False,
            ),
            ShimBudgetRung(
                "gentle",
                Budget(
                    particles=min(particles, max(32, 8 * n_sources)),
                    hidden=min(hidden, 36),
                    down=rank,
                    up=min(full_up, max(rank, n_sources * 7)),
                ),
                exact_union=False,
            ),
            ShimBudgetRung(
                "high",
                Budget(
                    particles=min(particles, max(48, 12 * n_sources)),
                    hidden=hidden,
                    down=rank,
                    up=full_up,
                ),
                exact_union=False,
            ),
            ShimBudgetRung(
                "exact_union",
                Budget(
                    particles=min(particles * n_sources, max(particles, 32 * n_sources)),
                    hidden=hidden,
                    down=rank,
                    up=full_up,
                ),
                exact_union=True,
            ),
        )
    )


@dataclass
class BranchMergeOutput:
    """Normalized per-branch merge output decoupled from internal solver layout."""

    branch_idx: int
    branch_name: str
    merged_branch: CompactBranch
    codebook: torch.Tensor
    alpha: float
    rung_name: str
    budget: Budget | None
    exact_union: bool
    ensemble_retention: float
    block_retentions: list[float]
    min_block_retention: float
    worst_score: float
    merged_params: int
    single_params: int
    summed_singles_params: int
    used_v42_package: bool = False
    raw_result: Any = field(default=None, repr=False)

    def to_cpu(self) -> "BranchMergeOutput":
        """Offload module & codebook weights to CPU to keep GPU VRAM minimal across 224 branches."""
        self.merged_branch = self.merged_branch.to("cpu")
        self.codebook = self.codebook.to("cpu")
        if self.raw_result is not None:
            if hasattr(self.raw_result, "branch") and self.raw_result.branch is not None:
                self.raw_result.branch.to("cpu")
            if hasattr(self.raw_result, "codebook") and torch.is_tensor(self.raw_result.codebook):
                self.raw_result.codebook = self.raw_result.codebook.to("cpu")
            if hasattr(self.raw_result, "ensemble_moments") and torch.is_tensor(self.raw_result.ensemble_moments):
                self.raw_result.ensemble_moments = self.raw_result.ensemble_moments.to("cpu")
            if hasattr(self.raw_result, "block_moments") and self.raw_result.block_moments is not None:
                bm = self.raw_result.block_moments
                if torch.is_tensor(bm):
                    self.raw_result.block_moments = bm.to("cpu")
                elif isinstance(bm, list):
                    self.raw_result.block_moments = [t.to("cpu") if torch.is_tensor(t) else t for t in bm]
        return self

    def to_branch_row(self, *, range_size: int = ANIMA_RANGE_SIZE, num_branches_total: int = ANIMA_NUM_BRANCHES) -> dict[str, Any]:
        lo = (self.branch_idx // range_size) * range_size
        hi = min(lo + range_size, num_branches_total)
        d_in = int(self.merged_branch.blocks[0].down.in_features) if self.merged_branch.blocks else 0
        attn_kind = "cross_attn" if ".attn2." in self.branch_name else "self_attn"
        return {
            "branch_idx": int(self.branch_idx),
            "branch_name": str(self.branch_name),
            "range": range_label(lo, hi),
            "d_in": d_in,
            "attn_kind": attn_kind,
            "rung_name": str(self.rung_name),
            "exact_union": bool(self.exact_union),
            "alpha": float(self.alpha),
            "ensemble_retention": float(self.ensemble_retention),
            "block_retentions": [float(v) for v in self.block_retentions],
            "min_block_retention": float(self.min_block_retention),
            "worst_score": float(self.worst_score),
            "merged_params": int(self.merged_params),
            "single_params": int(self.single_params),
            "summed_singles_params": int(self.summed_singles_params),
        }


def _clone_module(mod: nn.Module) -> nn.Module:
    import copy

    return copy.deepcopy(mod)


@torch.no_grad()
def _shim_fit_branch_v42(
    sources: Sequence[AnimaRoutedBranch],
    clouds: Sequence[torch.Tensor],
    effective_weights: Sequence[float],
    x_train: torch.Tensor,
    x_held: torch.Tensor,
    budget: Budget | None,
    *,
    codebook: torch.Tensor | None = None,
    exact_union: bool = False,
    anchor_weight: float = 1.0,
    ridge: float = 1e-3,
    tsvd_rtol: float = 1e-4,
    probe_cap: int = 1024,
    alpha_grid: Sequence[float] = (0.85, 0.92, 0.96, 1.0, 1.04, 1.08, 1.15),
    allow_plain_ls_control: bool = False,
) -> tuple[CompactBranch, torch.Tensor, float, float, list[float]]:
    """Fallback Procedure v4.2 anchored ridge/TSVD refit used ONLY when unmerged."""
    n = len(sources)
    rank = sources[0].rank
    device = x_train.device

    u_train = [src.down(x_train.float()) for src in sources]
    u_held = [src.down(x_held.float()) for src in sources]

    if exact_union:
        # Exact union rung: preserve full down, full hidden, per-block own_particles, exact up!
        blocks: list[CompactBlock] = []
        for src, cloud in zip(sources, clouds, strict=True):
            r_src, d_in = src.down.weight.shape
            h_full = src.routed.net[0].out_features
            b_full = Budget(particles=cloud.shape[0], hidden=h_full, down=r_src, up=r_src * n)
            block = CompactBlock(d_in, r_src, cloud.shape[1], _clone_module(src.routed.router), b_full).to(device)
            block.down.weight.copy_(src.down.weight)
            block.expand.weight.copy_(torch.eye(r_src, device=device))
            block.net.load_state_dict(src.routed.net.state_dict(), strict=True)
            block.register_buffer("own_particles", cloud.detach().clone().to(device))
            blocks.append(block)
        up_cat = torch.cat([src.up.weight * float(w) for src, w in zip(sources, effective_weights, strict=True)], dim=1)
        q_mat, r_mat = torch.linalg.qr(up_cat, mode="reduced")
        k_up = int(r_mat.shape[0])
        branch = CompactBranch(blocks, sources[0].d_out, rank, k_up).to(device)
        branch.reduce.weight.copy_(r_mat.float())
        branch.up.weight.copy_(q_mat.float())
        cb = clouds[0].detach().clone().to(device)
        branch.requires_grad_(False).eval()
        # Exact union has exact 1.0 retention on held
        ev = evaluate_merged_branch_on_x(
            branch,
            cb,
            sources,
            clouds,
            [float(w) / src.source_gain for w, src in zip(effective_weights, sources, strict=True)],
            x_held,
        )
        return branch, cb, 1.0, float(ev["ensemble_retention"]), [float(v) for v in ev["block_retentions"]]

    assert budget is not None
    if codebook is None:
        masses = [
            attention_mass(src, u[:: max(1, len(u) // 512)], cloud)
            for src, u, cloud in zip(sources, u_train, clouds, strict=True)
        ]
        all_pts = torch.cat(list(clouds), dim=0)
        all_mass = torch.cat(masses, dim=0)
        k_particles = min(int(budget.particles), int(all_pts.shape[0]))
        codebook = weighted_centers(all_pts, all_mass, k_particles)
    else:
        codebook = codebook.to(device)
        k_particles = int(codebook.shape[0])

    blocks = []
    for src, cloud, u_tr in zip(sources, clouds, u_train, strict=True):
        r_src, d_in = src.down.weight.shape
        r_d = min(int(budget.down), r_src)
        h_keep = min(int(budget.hidden), src.routed.net[0].out_features)
        eff_budget = Budget(particles=k_particles, hidden=h_keep, down=r_d, up=budget.up)
        block = CompactBlock(d_in, r_src, cloud.shape[1], _clone_module(src.routed.router), eff_budget).to(device)
        if r_d == r_src:
            block.down.weight.copy_(src.down.weight)
            block.expand.weight.copy_(torch.eye(r_src, device=device))
        else:
            u_svd, s_svd, vh_svd = torch.linalg.svd(src.down.weight, full_matrices=False)
            block.down.weight.copy_(s_svd[:r_d, None] * vh_svd[:r_d])
            block.expand.weight.copy_(u_svd[:, :r_d])
        keep = important_units(src, u_tr[: min(probe_cap, len(u_tr))], cloud, h_keep)
        prev = torch.arange(r_src + cloud.shape[1], device=device)
        for layer_idx, selected in zip((0, 2, 4, 6), [*keep, torch.arange(r_src, device=device)]):
            old_l = src.routed.net[layer_idx]
            new_l = block.net[layer_idx]
            new_l.weight.copy_(old_l.weight[selected][:, prev])
            new_l.bias.copy_(old_l.bias[selected])
            prev = selected
        blocks.append(block)

    up_cat = torch.cat([src.up.weight * float(w) for src, w in zip(sources, effective_weights, strict=True)], dim=1)
    q_mat, r_mat = torch.linalg.qr(up_cat, mode="reduced")
    m_dim = int(r_mat.shape[0])
    k_up = min(int(budget.up), m_dim, n * rank)
    r_parts = list(r_mat.split(rank, dim=1))

    t_train_parts = [src.routed(u, c) @ rp.T for src, u, c, rp in zip(sources, u_train, clouds, r_parts, strict=True)]
    t_train_ens = sum(t_train_parts)
    t_held_parts = [src.routed(u, c) @ rp.T for src, u, c, rp in zip(sources, u_held, clouds, r_parts, strict=True)]
    t_held_ens = sum(t_held_parts)

    f_train_parts = [blk(x_train, codebook) for blk in blocks]
    f_train = torch.cat(f_train_parts, dim=-1).double()
    f_held_parts = [blk(x_held, codebook) for blk in blocks]
    prior = r_mat.T.double()

    if allow_plain_ls_control:
        inv = torch.linalg.pinv(f_train, rtol=1e-12)
        fit = prior + inv @ (t_train_ens.double() - f_train @ prior)
    else:
        e_ens = float(t_train_ens.double().square().sum().item()) + 1e-12
        gram = (f_train.T @ f_train) / e_ens
        rhs = (f_train.T @ t_train_ens.double()) / e_ens
        if anchor_weight > 0.0:
            for j in range(n):
                fj = f_train_parts[j].double()
                tj = t_train_parts[j].double()
                e_j = float(tj.square().sum().item()) + 1e-12
                w_j = float(anchor_weight) / (float(n) * e_j)
                sl = slice(j * rank, (j + 1) * rank)
                gram[sl, sl] = gram[sl, sl] + w_j * (fj.T @ fj)
                rhs[sl, :] = rhs[sl, :] + w_j * (fj.T @ tj)
        reg_scale = float(torch.trace(gram).item()) / max(1, gram.shape[0])
        lam = max(float(ridge) * max(reg_scale, 1e-8), 1e-10)
        rhs_delta = rhs - gram @ prior
        eye = torch.eye(gram.shape[0], device=device, dtype=torch.float64)
        eigvals, eigvecs = torch.linalg.eigh(gram + lam * eye)
        cutoff = float(tsvd_rtol) * float(eigvals.max().item())
        inv_eigs = torch.where(eigvals > cutoff, 1.0 / eigvals.clamp_min(1e-18), torch.zeros_like(eigvals))
        delta_m = (eigvecs * inv_eigs) @ (eigvecs.T @ rhs_delta)
        fit = prior + delta_m

    u_fit, s_fit, vh_fit = torch.linalg.svd(fit.T, full_matrices=False)
    branch = CompactBranch(blocks, sources[0].d_out, rank, k_up).to(device)
    branch.reduce.weight.copy_(vh_fit[:k_up].float())
    left = (u_fit[:, :k_up] * s_fit[:k_up]).float()
    branch.up.weight.copy_(q_mat @ left)

    refit_q = left @ branch.reduce.weight
    refit_parts = list(refit_q.split(rank, dim=1))
    pred_held_parts = [f @ wp.T for f, wp in zip(f_held_parts, refit_parts, strict=True)]
    pred_held_ens = sum(pred_held_parts)
    m_ens = _moments(pred_held_ens, t_held_ens)
    m_parts = [_moments(p, t) for p, t in zip(pred_held_parts, t_held_parts, strict=True)]

    best_alpha = 1.0
    best_obj = -float("inf")
    best_ens = -float("inf")
    best_blocks: list[float] = []
    for alpha in alpha_grid:
        a = float(alpha)
        e_ret = float(solver_retention(m_ens, a).item())
        b_rets = [float(solver_retention(mp, a).item()) for mp in m_parts]
        obj = min(e_ret, min(b_rets))
        if obj > best_obj:
            best_obj = obj
            best_alpha = a
            best_ens = e_ret
            best_blocks = b_rets

    if best_alpha != 1.0:
        branch.up.weight.mul_(best_alpha)
    branch.requires_grad_(False).eval()
    return branch, codebook, best_alpha, best_ens, best_blocks


def _wrap_branch_fit_result(
    res: Any,
    *,
    branch_idx: int,
    branch_name: str,
    single_params: int,
    summed_singles_params: int,
) -> BranchMergeOutput:
    """Wrap ``particle_slider_merging.v42.BranchFitResult`` into ``BranchMergeOutput``."""
    blocks = [float(v) for v in res.block_retentions]
    ens = float(res.ensemble_retention)
    min_blk = float(getattr(res, "min_block_retention", min(blocks) if blocks else ens))
    worst = float(getattr(res, "worst_score", min(ens, min_blk)))
    return BranchMergeOutput(
        branch_idx=branch_idx,
        branch_name=branch_name,
        merged_branch=res.branch,
        codebook=res.codebook,
        alpha=float(res.alpha),
        rung_name=str(getattr(res, "rung_name", "v42")),
        budget=getattr(res, "budget", None),
        exact_union=bool(getattr(res, "exact_union", False)),
        ensemble_retention=ens,
        block_retentions=blocks,
        min_block_retention=min_blk,
        worst_score=worst,
        merged_params=int(getattr(res, "param_count", _compact_branch_param_count(res.branch))),
        single_params=int(getattr(res, "single_param_count", single_params)),
        summed_singles_params=int(getattr(res, "summed_singles_param_count", summed_singles_params)),
        used_v42_package=True,
        raw_result=res,
    )


def fit_single_branch_v42(
    sources: Sequence[AnimaRoutedBranch],
    clouds: Sequence[torch.Tensor],
    strengths: Sequence[float],
    x_train: torch.Tensor,
    x_held: torch.Tensor,
    budget: Budget | None,
    *,
    branch_idx: int = 0,
    branch_name: str = "",
    rung_name: str = "compact",
    exact_union: bool = False,
    codebook: torch.Tensor | None = None,
    anchor_weight: float = 1.0,
    ridge: float = 1e-3,
    tsvd_rtol: float = 1e-4,
    require_v42_package: bool = False,
    fit_branch_fn: Callable[..., Any] | None = None,
) -> BranchMergeOutput:
    """Fit one branch with Procedure v4.2 or a pluggable climb callable (e.g. ``fit_branch_iter211``)."""
    eff_weights = [float(s) * src.source_gain for s, src in zip(strengths, sources, strict=True)]
    single_params = sources[0].param_count()
    summed_params = sum(src.param_count() for src in sources)

    if fit_branch_fn is not None:
        cfg = None
        if _has_v42_package():
            from particle_slider_merging import v42  # type: ignore[import-not-found]

            cfg = v42.V42Config(
                anchor_weight=anchor_weight,
                ridge=ridge,
                tsvd_rtol=tsvd_rtol,
            )
        res = fit_branch_fn(
            list(sources),
            x_train,
            x_held,
            clouds=list(clouds),
            weights=eff_weights,
            codebook=codebook,
            budget=budget,
            config=cfg,
            rung_name=rung_name,
            exact_union=exact_union,
        )
        if isinstance(res, BranchMergeOutput):
            res.branch_idx = branch_idx
            res.branch_name = branch_name
            return res
        return _wrap_branch_fit_result(
            res,
            branch_idx=branch_idx,
            branch_name=branch_name,
            single_params=single_params,
            summed_singles_params=summed_params,
        )

    if _has_v42_package():
        from particle_slider_merging import v42  # type: ignore[import-not-found]

        cfg = v42.V42Config(
            anchor_weight=anchor_weight,
            ridge=ridge,
            tsvd_rtol=tsvd_rtol,
        )
        res = v42.fit_branch_v42_from_x(
            list(sources),
            x_train,
            x_held,
            clouds=list(clouds),
            weights=eff_weights,
            codebook=codebook,
            budget=budget,
            config=cfg,
            rung_name=rung_name,
            exact_union=exact_union,
        )
        return _wrap_branch_fit_result(
            res,
            branch_idx=branch_idx,
            branch_name=branch_name,
            single_params=single_params,
            summed_singles_params=summed_params,
        )

    if require_v42_package:
        raise RuntimeError(
            "particle_slider_merging.v42 is required (--require-v42-package) but not installed."
        )

    merged, cb, alpha, ens, brets = _shim_fit_branch_v42(
        sources,
        clouds,
        eff_weights,
        x_train,
        x_held,
        budget,
        codebook=codebook,
        exact_union=exact_union,
        anchor_weight=anchor_weight,
        ridge=ridge,
        tsvd_rtol=tsvd_rtol,
    )
    min_blk = min(brets)
    return BranchMergeOutput(
        branch_idx=branch_idx,
        branch_name=branch_name,
        merged_branch=merged,
        codebook=cb,
        alpha=alpha,
        rung_name=rung_name,
        budget=budget,
        exact_union=exact_union,
        ensemble_retention=ens,
        block_retentions=brets,
        min_block_retention=min_blk,
        worst_score=min(ens, min_blk),
        merged_params=_compact_branch_param_count(merged),
        single_params=single_params,
        summed_singles_params=summed_params,
        used_v42_package=False,
        raw_result=None,
    )


def run_worst_first_repair(
    initial_outputs: Sequence[BranchMergeOutput],
    refit_pos_fn: Callable[[int, Any], BranchMergeOutput],
    *,
    ladder: Any,
    floor_target: float = 0.98,
    repair_cap: int | None = None,
    max_repair_steps: int | None = None,
    max_size_vs_summed: float | None = None,
) -> tuple[list[BranchMergeOutput], dict[str, Any]]:
    """Run worst-first iterative branch repair (delegates to ``particle_slider_merging.repair`` when available)."""
    if _has_repair_package() and initial_outputs and initial_outputs[0].raw_result is not None:
        from particle_slider_merging import repair  # type: ignore[import-not-found]

        outputs = list(initial_outputs)
        raw_list = [o.raw_result for o in outputs]
        updated_map: dict[int, BranchMergeOutput] = {}

        def _raw_refit(pos: int, rung: Any) -> Any:
            new_out = refit_pos_fn(pos, rung)
            updated_map[pos] = new_out
            return new_out.raw_result

        report = repair.worst_first_repair(
            raw_list,
            _raw_refit,
            ladder=ladder,
            floor_target=floor_target,
            repair_cap=repair_cap,
            max_repair_steps=max_repair_steps,
            max_size_vs_summed=max_size_vs_summed,
        )
        final_outputs: list[BranchMergeOutput] = []
        for pos, (orig, raw_res) in enumerate(zip(outputs, report.results, strict=True)):
            if pos in updated_map and updated_map[pos].raw_result is raw_res:
                final_outputs.append(updated_map[pos])
            else:
                final_outputs.append(
                    _wrap_branch_fit_result(
                        raw_res,
                        branch_idx=orig.branch_idx,
                        branch_name=orig.branch_name,
                        single_params=orig.single_params,
                        summed_singles_params=orig.summed_singles_params,
                    )
                )
        rep_dict = report.to_dict()
        raw_rep = rep_dict.get("repaired_branches", [])
        if isinstance(raw_rep, (list, tuple, set)):
            rep_indices = [int(i) for i in raw_rep]
            rep_dict["repaired_branch_indices"] = rep_indices
            rep_dict["repaired_branches"] = len(rep_indices)
        else:
            rep_dict.setdefault("repaired_branch_indices", [])
            rep_dict["repaired_branches"] = int(raw_rep)
        return final_outputs, rep_dict

    # Fallback greedy worst-first repair loop (matching repair.py semantics)
    rungs = list(ladder.rungs)
    outputs = list(initial_outputs)
    rung_indices = [0] * len(outputs)
    repaired_set: set[int] = set()
    trace: list[dict[str, Any]] = []
    initial_scores = [o.worst_score for o in outputs]
    total_summed = sum(o.summed_singles_params for o in outputs)
    steps_taken = 0
    step_limit = max_repair_steps if max_repair_steps is not None else len(outputs) * len(rungs)

    while steps_taken < step_limit:
        candidates = [
            (o.worst_score, pos)
            for pos, o in enumerate(outputs)
            if o.worst_score < floor_target and rung_indices[pos] + 1 < len(rungs)
        ]
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0])
        chosen_pos: int | None = None
        for _, pos in candidates:
            if repair_cap is not None and pos not in repaired_set and len(repaired_set) >= repair_cap:
                continue
            chosen_pos = pos
            break
        if chosen_pos is None:
            break

        next_rung_idx = rung_indices[chosen_pos] + 1
        rung = rungs[next_rung_idx]
        prev = outputs[chosen_pos]
        cand = refit_pos_fn(chosen_pos, rung)

        if max_size_vs_summed is not None and total_summed > 0:
            new_total_params = sum(o.merged_params for o in outputs) - prev.merged_params + cand.merged_params
            if (new_total_params / total_summed) > max_size_vs_summed:
                rung_indices[chosen_pos] = len(rungs) - 1  # cannot grow this branch further
                continue

        outputs[chosen_pos] = cand
        rung_indices[chosen_pos] = next_rung_idx
        repaired_set.add(chosen_pos)
        steps_taken += 1
        trace.append(
            {
                "step": steps_taken,
                "position": chosen_pos,
                "branch_idx": cand.branch_idx,
                "branch_name": cand.branch_name,
                "from_rung": prev.rung_name,
                "to_rung": rung.name,
                "score_before": prev.worst_score,
                "score_after": cand.worst_score,
                "delta_params": cand.merged_params - prev.merged_params,
            }
        )

    final_scores = [o.worst_score for o in outputs]
    rung_counts: dict[str, int] = {}
    for r_idx in rung_indices:
        r_name = rungs[r_idx].name
        rung_counts[r_name] = rung_counts.get(r_name, 0) + 1
    total_merged = sum(o.merged_params for o in outputs)
    total_single = sum(o.single_params for o in outputs)
    report_dict = {
        "floor_target": float(floor_target),
        "repair_cap": repair_cap,
        "initial_min_score": min(initial_scores),
        "final_min_score": min(final_scores),
        "initial_below_floor": sum(1 for s in initial_scores if s < floor_target),
        "final_below_floor": sum(1 for s in final_scores if s < floor_target),
        "repaired_branch_indices": sorted(repaired_set),
        "repaired_branches": len(repaired_set),
        "repair_steps": steps_taken,
        "rung_counts": rung_counts,
        "total_params": total_merged,
        "total_single_params": total_single,
        "total_summed_params": total_summed,
        "size_vs_single": total_merged / max(1, total_single),
        "size_vs_summed": total_merged / max(1, total_summed),
        "trace": trace,
    }
    return outputs, report_dict


# ---------------------------------------------------------------------------
# Scaled FP8 & Unscaled FP8 Control
# ---------------------------------------------------------------------------


def _payload_byte_counts(payload: Any, raw_state: Mapping[str, torch.Tensor]) -> tuple[int, int]:
    fp32_bytes = sum(t.numel() * 4 for t in raw_state.values())
    stats = getattr(payload, "stats", None)
    if stats is not None:
        for attr in ("compressed_bytes", "fp8_bytes", "total_bytes", "quantized_bytes"):
            val = getattr(stats, attr, None)
            if isinstance(val, int) and val > 0:
                return fp32_bytes, val
    tensors = getattr(payload, "tensors", {})
    scales = getattr(payload, "scales", {})
    comp_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    comp_bytes += sum(s.numel() * s.element_size() for s in scales.values() if torch.is_tensor(s))
    return fp32_bytes, comp_bytes


def quantize_dequantize_branch_fp8(
    branch: CompactBranch,
    codebook: torch.Tensor,
    *,
    scaled: bool = True,
    mode: str = "per_row",
    fp8_roundtrip_fn: Callable[..., Any] | None = None,
    sources: Sequence[AnimaRoutedBranch] | None = None,
    clouds: Sequence[torch.Tensor] | None = None,
    eff_weights: Sequence[float] | None = None,
    x_train: torch.Tensor | None = None,
    group_size: int = 32,
    anchor_weight: float = 1.0,
    ridge: float = 1e-3,
    tsvd_rtol: float = 1e-4,
) -> tuple[CompactBranch, torch.Tensor, dict[str, Any]]:
    """Round-trip a merged branch + codebook through scaled FP8 (or custom climb hook / unscaled control)."""
    raw_state = {k: v.detach().clone() for k, v in branch.state_dict().items()}
    cb_state = {"codebook": codebook.detach().clone()}

    # Pluggable scaled-FP8 climb hook (e.g. iter212 roundtrip_branch_iter212); never used for unscaled control
    if scaled and fp8_roundtrip_fn is not None:
        if sources is None or clouds is None or eff_weights is None or x_train is None:
            raise ValueError(
                "Custom fp8_roundtrip_fn requires sources, clouds, eff_weights, and x_train"
            )
        cfg = None
        if _has_v42_package():
            from particle_slider_merging import v42  # type: ignore[import-not-found]

            cfg = v42.V42Config(
                anchor_weight=anchor_weight,
                ridge=ridge,
                tsvd_rtol=tsvd_rtol,
            )
        rebuilt, hook_meta = fp8_roundtrip_fn(
            branch,
            list(sources),
            x_train,
            clouds=list(clouds),
            weights=list(eff_weights),
            codebook=codebook,
            config=cfg,
            group_size=int(group_size),
        )
        meta_dict = dict(hook_meta) if isinstance(hook_meta, Mapping) else {}
        cb_out = meta_dict.pop("codebook", None)
        if cb_out is None:
            attached = getattr(rebuilt, "_codebook", None)
            cb_out = attached.detach().clone() if torch.is_tensor(attached) else codebook.detach().clone()
        cb_out = cb_out.to(device=codebook.device, dtype=codebook.dtype)

        default_fp32 = sum(t.numel() * 4 for t in raw_state.values()) + codebook.numel() * 4
        fp32_bytes = int(
            meta_dict.get("fp32_bytes")
            or meta_dict.get("fp32_total_bytes")
            or meta_dict.get("raw_fp32_bytes")
            or meta_dict.get("total_fp32_bytes")
            or default_fp32
        )
        fp8_bytes = None
        for key in ("fp8_total_bytes", "compressed_bytes", "fp8_bytes", "total_fp8_bytes", "quantized_bytes"):
            val = meta_dict.get(key)
            if isinstance(val, (int, float)) and val > 0:
                fp8_bytes = int(val)
                break
        if fp8_bytes is None:
            stats = meta_dict.get("stats")
            if isinstance(stats, Mapping):
                for key in ("compressed_bytes", "fp8_total_bytes", "fp8_bytes"):
                    val = stats.get(key)
                    if isinstance(val, (int, float)) and val > 0:
                        fp8_bytes = int(val)
                        break
            elif stats is not None:
                for attr in ("compressed_bytes", "fp8_total_bytes", "fp8_bytes"):
                    val = getattr(stats, attr, None)
                    if isinstance(val, (int, float)) and val > 0:
                        fp8_bytes = int(val)
                        break
        if fp8_bytes is None:
            fp8_bytes = sum(t.numel() for t in raw_state.values()) + codebook.numel()
        comp_ratio = meta_dict.get("compression_ratio")
        if not isinstance(comp_ratio, (int, float)) or not math.isfinite(float(comp_ratio)) or float(comp_ratio) <= 0.0:
            comp_ratio = float(fp8_bytes) / max(1, fp32_bytes)
        else:
            comp_ratio = float(comp_ratio)
        return (
            rebuilt.to(device=codebook.device).requires_grad_(False).eval(),
            cb_out,
            {
                "scaled": True,
                "mode": str(meta_dict.get("mode", f"group_{group_size}")),
                "group_size": int(meta_dict.get("group_size", group_size)),
                "fp32_bytes": int(fp32_bytes),
                "fp8_bytes": int(fp8_bytes),
                "fp8_total_bytes": int(fp8_bytes),
                "compression_vs_fp32": comp_ratio,
                "compression_ratio": comp_ratio,
                "used_v42_package": True,
                "used_custom_fp8_hook": True,
            },
        )

    if _has_fp8_package():
        from particle_slider_merging import fp8 as fp8_mod  # type: ignore[import-not-found]

        effective_mode = mode if scaled else "unscaled"
        rebuilt, b_payload = fp8_mod.roundtrip_branch_scaled_fp8(
            branch,
            mode=effective_mode,
            allow_unscaled_control=not scaled,
        )
        cb_payload = fp8_mod.quantize_scaled_fp8(
            cb_state,
            mode=effective_mode,
            allow_unscaled_control=not scaled,
        )
        cb_out = fp8_mod.dequantize_scaled_fp8(
            cb_payload,
            allow_unscaled_control=not scaled,
            target_dtype=codebook.dtype,
        )["codebook"].to(codebook.device)
        b_fp32, b_fp8 = _payload_byte_counts(b_payload, raw_state)
        c_fp32, c_fp8 = _payload_byte_counts(cb_payload, cb_state)
        fp32_bytes = b_fp32 + c_fp32
        fp8_bytes = b_fp8 + c_fp8
        comp_ratio = float(fp8_bytes) / max(1, fp32_bytes)
        return (
            rebuilt.requires_grad_(False).eval(),
            cb_out,
            {
                "scaled": scaled,
                "mode": effective_mode,
                "fp32_bytes": int(fp32_bytes),
                "fp8_bytes": int(fp8_bytes),
                "fp8_total_bytes": int(fp8_bytes),
                "compression_vs_fp32": comp_ratio,
                "compression_ratio": comp_ratio,
                "used_v42_package": True,
                "used_custom_fp8_hook": False,
            },
        )

    state = {**raw_state, "__codebook__": codebook.detach().clone()}
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    fp8_max = 448.0
    deq_state: dict[str, torch.Tensor] = {}
    fp32_bytes = 0
    fp8_bytes = 0
    for k, tensor in state.items():
        t = tensor.float()
        fp32_bytes += t.numel() * 4
        if scaled:
            if t.ndim >= 2:
                scale = (t.abs().amax(dim=-1, keepdim=True) / fp8_max).clamp_min(1e-12)
                fp8_bytes += t.numel() + scale.numel() * 4
            else:
                scale = (t.abs().max() / fp8_max).clamp_min(1e-12)
                fp8_bytes += t.numel() + 4
            normed = (t / scale).clamp(-fp8_max, fp8_max)
            q = normed.to(fp8_dtype).float() if fp8_dtype is not None else normed.half().float()
            deq_state[k] = (q * scale).to(tensor.dtype)
        else:
            fp8_bytes += t.numel()
            if fp8_dtype is not None:
                deq_state[k] = t.clamp(-fp8_max, fp8_max).to(fp8_dtype).float().to(tensor.dtype)
            else:
                deq_state[k] = t.clamp(-fp8_max, fp8_max).half().float().to(tensor.dtype)

    cb_out = deq_state.pop("__codebook__")
    rebuilt = _clone_module(branch)
    rebuilt.load_state_dict(deq_state, strict=True)
    return (
        rebuilt.requires_grad_(False).eval(),
        cb_out,
        {
            "scaled": scaled,
            "mode": mode,
            "fp32_bytes": int(fp32_bytes),
            "fp8_bytes": int(fp8_bytes),
            "fp8_total_bytes": int(fp8_bytes),
            "compression_vs_fp32": float(fp8_bytes) / max(1, fp32_bytes),
            "compression_ratio": float(fp8_bytes) / max(1, fp32_bytes),
            "used_v42_package": False,
            "used_custom_fp8_hook": False,
        },
    )


# ---------------------------------------------------------------------------
# Incremental merge-in helper: unfold a CompactBranch back into AnimaRoutedBranches
# ---------------------------------------------------------------------------


@torch.no_grad()
def unfold_compact_branch_to_sources(
    merged: CompactBranch,
    codebook: torch.Tensor,
    *,
    branch_width: int = ANIMA_BRANCH_WIDTH,
    branch_name: str = "",
) -> tuple[list[AnimaRoutedBranch], list[torch.Tensor]]:
    """Unfold an existing merged ``CompactBranch`` back into per-block ``AnimaRoutedBranch``es.

    Preserves per-block ``own_particles`` when present (exact-union blocks) so incremental
    merge-in works seamlessly across all repair rungs without needing original checkpoints.
    """
    device = merged.up.weight.device
    unfolded: list[AnimaRoutedBranch] = []
    clouds: list[torch.Tensor] = []
    offset = 0
    for block in merged.blocks:
        rank = int(block.expand.out_features)
        d_in = int(block.down.in_features)
        d_out = int(merged.up.out_features)
        h_cur = int(block.net[0].out_features)
        r_width = int(block.router[0].out_features)
        own_p = getattr(block, "_own_particles", None)
        if own_p is None:
            own_p = getattr(block, "own_particles", None)
        blk_cloud = own_p.detach().clone().to(device) if own_p is not None else codebook.detach().clone().to(device)
        p_dim = int(blk_cloud.shape[-1])
        width = max(branch_width, h_cur)
        src = AnimaRoutedBranch(
            d_in=d_in,
            d_out=d_out,
            rank=rank,
            particle_dim=p_dim,
            branch_width=width,
            router_width=r_width,
            alpha=float(rank),  # effective gain already baked into up.weight
            name=branch_name,
        ).to(device)
        src.down.weight.copy_(block.expand.weight @ block.down.weight)
        part_reduce = merged.reduce.weight[:, offset : offset + rank]
        offset += rank
        src.up.weight.copy_(merged.up.weight @ part_reduce)
        src.routed.router.load_state_dict(block.router.state_dict(), strict=True)
        for layer_idx in (0, 2, 4, 6):
            old_l = block.net[layer_idx]
            new_l = src.routed.net[layer_idx]
            new_l.weight.zero_()
            new_l.bias.zero_()
            new_l.weight[: old_l.out_features, : old_l.in_features].copy_(old_l.weight)
            new_l.bias[: old_l.out_features].copy_(old_l.bias)
        unfolded.append(src.requires_grad_(False).eval())
        clouds.append(blk_cloud)
    return unfolded, clouds


# ---------------------------------------------------------------------------
# Real-weight evaluation & negative-control evaluators
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_merged_branch_on_x(
    merged: CompactBranch,
    codebook: torch.Tensor,
    sources: Sequence[AnimaRoutedBranch],
    clouds: Sequence[torch.Tensor],
    base_strengths: Sequence[float],
    x: torch.Tensor,
    *,
    rescale_multipliers: Sequence[float] | None = None,
    alpha_scale: float = 1.0,
) -> dict[str, Any]:
    """Evaluate a merged branch against the exact ground-truth source ensemble on ``x``."""
    n = len(sources)
    mults = [1.0] * n if rescale_multipliers is None else [float(m) for m in rescale_multipliers]
    truth_parts = [
        src.calibrated_forward(x, cloud, strength=float(s) * m)
        for src, cloud, s, m in zip(sources, clouds, base_strengths, mults, strict=True)
    ]
    truth_ens = truth_parts[0]
    for t in truth_parts[1:]:
        truth_ens = truth_ens + t

    pred_ens, pred_parts = _forward_compact_branch_with_strengths(merged, x, codebook, strengths=mults)
    if alpha_scale != 1.0:
        pred_ens = pred_ens * float(alpha_scale)
        pred_parts = [p * float(alpha_scale) for p in pred_parts]

    ens_ret = _retention_from_tensors(pred_ens, truth_ens)
    block_rets = [_retention_from_tensors(p, t) for p, t in zip(pred_parts, truth_parts, strict=True)]
    active_rets = [r for r, m in zip(block_rets, mults, strict=True) if abs(m) > 0.0]
    return {
        "ensemble_retention": ens_ret,
        "block_retentions": block_rets,
        "min_block_retention": min(active_rets) if active_rets else ens_ret,
        "mean_block_retention": sum(active_rets) / max(1, len(active_rets)),
    }


@torch.no_grad()
def eval_naive_weight_average(
    sources: Sequence[AnimaRoutedBranch],
    clouds: Sequence[torch.Tensor],
    strengths: Sequence[float],
    x_eval: torch.Tensor,
) -> dict[str, Any]:
    """Killed-family negative control: naive weight averaging across routed particle branches."""
    n = len(sources)
    avg_branch = _clone_module(sources[0])
    avg_state = {k: torch.zeros_like(v) for k, v in avg_branch.state_dict().items()}
    for src, s in zip(sources, strengths, strict=True):
        gain = src.source_gain * float(s)
        st = src.state_dict()
        for k, v in st.items():
            if k == "up.weight":
                avg_state[k] = avg_state[k] + (v * gain) / float(n)
            else:
                avg_state[k] = avg_state[k] + v / float(n)
    avg_branch.load_state_dict(avg_state, strict=True)
    avg_branch.alpha = float(avg_branch.rank)
    avg_cloud = sum(clouds) / float(n)

    pred_ens = avg_branch.calibrated_forward(x_eval, avg_cloud, strength=float(n))
    pred_single = avg_branch.calibrated_forward(x_eval, avg_cloud, strength=1.0)
    truth_parts = [
        src.calibrated_forward(x_eval, c, strength=float(s))
        for src, c, s in zip(sources, clouds, strengths, strict=True)
    ]
    truth_ens = sum(truth_parts)
    ens_ret = _retention_from_tensors(pred_ens, truth_ens)
    block_rets = [_retention_from_tensors(pred_single, t) for t in truth_parts]
    return {
        "control": "naive_weight_average",
        "killed_family": True,
        "ensemble_retention": ens_ret,
        "block_retentions": block_rets,
        "min_block_retention": min(block_rets),
        "mean_block_retention": sum(block_rets) / max(1, len(block_rets)),
    }


@torch.no_grad()
def eval_global_mirage_refit(
    sources: Sequence[AnimaRoutedBranch],
    clouds: Sequence[torch.Tensor],
    strengths: Sequence[float],
    x_train: torch.Tensor,
    x_held: torch.Tensor,
    budget: Budget,
    *,
    ridge: float = 1e-4,
) -> dict[str, Any]:
    """Killed-family negative control: global ensemble-only refit (anchor_weight=0 -> mirage merge)."""
    eff_weights = [float(s) * src.source_gain for s, src in zip(strengths, sources, strict=True)]
    if _has_v42_package():
        from particle_slider_merging import v42  # type: ignore[import-not-found]

        try:
            cfg = v42.V42Config(
                anchor_weight=0.0,
                ridge=ridge,
                refit_mode="global_only",
                allow_killed_controls=True,
            )
            res = v42.fit_branch_v42_from_x(
                list(sources),
                x_train,
                x_held,
                clouds=list(clouds),
                weights=eff_weights,
                budget=budget,
                config=cfg,
                rung_name="mirage_control",
            )
        except ValueError:
            cfg = v42.V42Config(
                anchor_weight=0.0,
                ridge=ridge,
                allow_killed_controls=True,
            )
            res = v42.fit_branch_v42_from_x(
                list(sources),
                x_train,
                x_held,
                clouds=list(clouds),
                weights=eff_weights,
                budget=budget,
                config=cfg,
                rung_name="mirage_control",
            )
        ev = evaluate_merged_branch_on_x(res.branch, res.codebook, sources, clouds, strengths, x_held)
        return {"control": "global_mirage_refit", "killed_family": True, "alpha": float(res.alpha), **ev}

    merged, codebook, alpha, _, _ = _shim_fit_branch_v42(
        sources,
        clouds,
        eff_weights,
        x_train,
        x_held,
        budget,
        anchor_weight=0.0,
        ridge=ridge,
    )
    ev = evaluate_merged_branch_on_x(merged, codebook, sources, clouds, strengths, x_held)
    return {"control": "global_mirage_refit", "killed_family": True, "alpha": alpha, **ev}


@torch.no_grad()
def eval_plain_ls_control(
    sources: Sequence[AnimaRoutedBranch],
    clouds: Sequence[torch.Tensor],
    strengths: Sequence[float],
    x_train: torch.Tensor,
    x_held: torch.Tensor,
    budget: Budget,
    *,
    clamp_floor: float = -100.0,
) -> dict[str, Any]:
    """Killed-family negative control: unconditioned plain LS refit (bounded for finite JSON)."""
    eff_weights = [float(s) * src.source_gain for s, src in zip(strengths, sources, strict=True)]
    try:
        used_v42 = False
        if _has_v42_package():
            from particle_slider_merging import v42  # type: ignore[import-not-found]

            try:
                cfg = v42.V42Config(
                    anchor_weight=0.0,
                    ridge=0.0,
                    tsvd_rtol=0.0,
                    refit_mode="plain_ls",
                    allow_killed_controls=True,
                )
                res = v42.fit_branch_v42_from_x(
                    list(sources),
                    x_train,
                    x_held,
                    clouds=list(clouds),
                    weights=eff_weights,
                    budget=budget,
                    config=cfg,
                    rung_name="plain_ls_control",
                )
                merged, codebook, alpha = res.branch, res.codebook, float(res.alpha)
                used_v42 = True
            except ValueError:
                used_v42 = False
        if not used_v42:
            merged, codebook, alpha, _, _ = _shim_fit_branch_v42(
                sources,
                clouds,
                eff_weights,
                x_train,
                x_held,
                budget,
                anchor_weight=0.0,
                ridge=0.0,
                allow_plain_ls_control=True,
            )
        ev = evaluate_merged_branch_on_x(merged, codebook, sources, clouds, strengths, x_held)
        raw_ens = ev["ensemble_retention"]
        ens = max(clamp_floor, raw_ens) if math.isfinite(raw_ens) else clamp_floor
        brets = [
            max(clamp_floor, r) if math.isfinite(r) else clamp_floor
            for r in ev["block_retentions"]
        ]
        return {
            "control": "plain_unconditioned_ls",
            "killed_family": True,
            "exploded": bool(ens < 0.0 or min(brets) < 0.0),
            "alpha": alpha if math.isfinite(alpha) else 1.0,
            "ensemble_retention": ens,
            "block_retentions": brets,
            "min_block_retention": min(brets),
            "mean_block_retention": sum(brets) / max(1, len(brets)),
        }
    except Exception as exc:
        return {
            "control": "plain_unconditioned_ls",
            "killed_family": True,
            "exploded": True,
            "error": str(exc),
            "ensemble_retention": clamp_floor,
            "block_retentions": [clamp_floor] * len(sources),
            "min_block_retention": clamp_floor,
            "mean_block_retention": clamp_floor,
        }


# ---------------------------------------------------------------------------
# Aggregation across all 224 branches and per 32-branch range (0-31..192-223)
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    idx = max(0, min(len(xs) - 1, int(math.floor(q * (len(xs) - 1)))))
    return xs[idx]


def aggregate_branch_metrics(
    branch_rows: Sequence[Mapping[str, Any]],
    slider_ids: Sequence[str],
    *,
    range_size: int = ANIMA_RANGE_SIZE,
    num_branches_total: int = ANIMA_NUM_BRANCHES,
    codebook_params: int = 0,
    single_cloud_params: int = 0,
) -> dict[str, Any]:
    """Aggregate per-branch retention & size stats overall and per 32-branch range."""
    if not branch_rows:
        raise ValueError("Cannot aggregate empty branch_rows")

    def _summarize(rows: Sequence[Mapping[str, Any]], include_cloud: bool) -> dict[str, Any]:
        ens_vals = [float(r["ensemble_retention"]) for r in rows]
        worst_ens_row = min(rows, key=lambda r: float(r["ensemble_retention"]))
        per_slider: dict[str, dict[str, Any]] = {}
        for j, sid in enumerate(slider_ids):
            vals = [float(r["block_retentions"][j]) for r in rows]
            worst_j = min(rows, key=lambda r, idx=j: float(r["block_retentions"][idx]))
            per_slider[sid] = {
                "mean": sum(vals) / len(vals),
                "min": min(vals),
                "p05": _percentile(vals, 0.05),
                "median": _percentile(vals, 0.50),
                "worst_branch_idx": int(worst_j["branch_idx"]),
                "worst_branch_name": str(worst_j.get("branch_name", "")),
            }

        merged_p = sum(int(r.get("merged_params", 0)) for r in rows) + (codebook_params if include_cloud else 0)
        single_p = sum(int(r.get("single_params", 0)) for r in rows) + (single_cloud_params if include_cloud else 0)
        summed_p = sum(int(r.get("summed_singles_params", 0)) for r in rows) + (
            single_cloud_params * len(slider_ids) if include_cloud else 0
        )

        all_slider_mins = [per_slider[sid]["min"] for sid in slider_ids]
        combined_mins = [
            min(float(r["ensemble_retention"]), min(float(v) for v in r["block_retentions"]))
            for r in rows
        ]
        summary: dict[str, Any] = {
            "branch_count": len(rows),
            "ensemble_retention": {
                "mean": sum(ens_vals) / len(ens_vals),
                "min": min(ens_vals),
                "p05": _percentile(ens_vals, 0.05),
                "median": _percentile(ens_vals, 0.50),
                "max": max(ens_vals),
                "count_below_0_90": sum(1 for v in ens_vals if v < 0.90),
                "count_below_0_98": sum(1 for v in ens_vals if v < 0.98),
                "worst_branch_idx": int(worst_ens_row["branch_idx"]),
                "worst_branch_name": str(worst_ens_row.get("branch_name", "")),
            },
            "block_contribution_retention": per_slider,
            "per_slider_mean": sum(per_slider[sid]["mean"] for sid in slider_ids) / len(slider_ids),
            "per_slider_min": min(all_slider_mins),
            "min_combined_branch_retention": min(combined_mins),
            "branches_below_0_98_combined": sum(1 for v in combined_mins if v < 0.98),
            "branches_below_0_90_combined": sum(1 for v in combined_mins if v < 0.90),
            "merged_params": merged_p,
            "single_params": single_p,
            "summed_singles_params": summed_p,
            "size_vs_single": (merged_p / single_p) if single_p > 0 else 0.0,
            "size_vs_summed_singles": (merged_p / summed_p) if summed_p > 0 else 0.0,
        }
        if CANARY_SLIDER in per_slider:
            summary["dusk_canary"] = per_slider[CANARY_SLIDER]
        return summary

    # Group by range
    by_range: dict[str, list[Mapping[str, Any]]] = {}
    for row in branch_rows:
        b_idx = int(row["branch_idx"])
        lo = (b_idx // range_size) * range_size
        hi = min(lo + range_size, num_branches_total)
        lbl = range_label(lo, hi)
        by_range.setdefault(lbl, []).append(row)

    per_range = {
        lbl: _summarize(rows, include_cloud=False)
        for lbl, rows in sorted(by_range.items(), key=lambda kv: int(kv[0].split("-")[0]))
    }

    return {
        "overall": _summarize(branch_rows, include_cloud=True),
        "per_range": per_range,
        "hardest_range": per_range.get(HARDEST_RANGE_LABEL),
    }


# ---------------------------------------------------------------------------
# Lightweight CLI for downloading sliders & pre-warming activation caches
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="merging/c15.py",
        description="Download public 224-branch Anima sliders and capture/verify real activations.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list-sliders", help="Print the 32 registered real 224-branch Anima sliders.")
    p_list.add_argument("--json", action="store_true")

    p_dl = sub.add_parser("download-sliders", help="Download public Anima sliders from HF Hub.")
    p_dl.add_argument(
        "--sliders",
        default=",".join(DEFAULT_N10_SLIDERS),
        help="Comma-separated slider IDs (default: N=10 set).",
    )
    p_dl.add_argument("--variant", default="unit_alpha", choices=("unit_alpha", "raw"))
    p_dl.add_argument("--cache-dir", type=Path, default=None)

    p_cap = sub.add_parser("capture-activations", help="Capture 224-branch train/held/audit activations on GPU.")
    p_cap.add_argument("--model-dir", type=Path, default=Path("/content/anima-turbo-v1.1"))
    p_cap.add_argument("--activation-dir", type=Path, required=True)
    p_cap.add_argument("--cache-dir", type=Path, default=None)
    p_cap.add_argument("--train-rows", type=int, default=2048)
    p_cap.add_argument("--held-rows", type=int, default=1024)
    p_cap.add_argument("--audit-rows", type=int, default=1024)
    p_cap.add_argument("--width", type=int, default=512)
    p_cap.add_argument("--height", type=int, default=512)
    p_cap.add_argument("--device", default="cuda:0")
    p_cap.add_argument("--force", action="store_true")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.cmd == "list-sliders":
        rows = [asdict(spec) for spec in ALL_SLIDERS.values()]
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(f"Registered real 224-branch Anima sliders: {len(rows)} total")
            print(f"  Default N=2:  {DEFAULT_N2_SLIDERS}")
            print(f"  Default N=3:  {DEFAULT_N3_SLIDERS}")
            print(f"  Default N=10: {DEFAULT_N10_SLIDERS}")
            for spec in ALL_SLIDERS.values():
                print(f"  - {spec.slider_id:34s} [{spec.family:19s}] {spec.repo_id}/{spec.raw_filename}")
        return 0

    if args.cmd == "download-sliders":
        ids = [s.strip() for s in args.sliders.split(",") if s.strip()]
        recs = load_slider_set(ids, variant=args.variant, cache_dir=args.cache_dir)
        print(json.dumps([r.to_manifest_dict() for r in recs], indent=2))
        return 0

    if args.cmd == "capture-activations":
        cfg = ActivationCaptureConfig(
            train_rows=args.train_rows,
            held_rows=args.held_rows,
            audit_rows=args.audit_rows,
            width=args.width,
            height=args.height,
        )
        manifest = collect_anima_activations(
            model_dir=args.model_dir,
            activation_dir=args.activation_dir,
            config=cfg,
            device=args.device,
            cache_dir=args.cache_dir,
            force=args.force,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
