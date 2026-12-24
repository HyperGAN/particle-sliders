"""Single source of truth for the Anima raw ParticleGAN unified_v20 study.

Zero heavy ML imports at module import time so local Colab orchestration,
remote Colab GPU training/rendering, and CPU unit tests can all import this
module directly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Sequence

STUDY_ROOT_ENV = "ANIMA_V20_STUDY_ROOT"
DEFAULT_STUDY_ROOT = Path("/nvme/dev/hypergan/runs/anima-unified-v20-study")
MIN_ROOT_FREE_GIB = 30.0

RUN_META_SCHEMA = "anima-raw-v20-run-meta-v1"
GPU_METRICS_SCHEMA = "anima-raw-v20-gpu-metrics-v1"

SUPPORTED_PRESETS: tuple[str, ...] = ("unified_v20", "unified_v21", "unified_v22")
DEFAULT_PRESET: str = "unified_v22"

ANIMA_MODEL_ID = "circlestone-labs/Anima:turbo-v1.1"
ANIMA_SAMPLER_LABEL = "Euler10-CFG1"
ANIMA_RESOLUTION = 512
ANIMA_SAMPLING_STEPS = 10
ANIMA_CFG = 1.0
ANIMA_SHIFT = 3.0

DEFAULT_TOTAL_STEPS = 2048
DEFAULT_MILESTONES: tuple[int, ...] = (64, 128, 256, 448, 768, 1024, 1536, 2048)

PREFLIGHT_TOTAL_STEPS = 128
PREFLIGHT_MILESTONES: tuple[int, ...] = (32, 64, 128)

SEARCH_SCALES: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
HELDOUT_SCALES: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
NEGATIVE_SCALES: tuple[float, ...] = (-1.0,)

LR_PROFILES: dict[str, dict[str, float]] = {
    # Stock ParticleGAN 0.18.1 unified_v20 defaults: g=0.014, d=0.021, prior=0.0406
    "stock": {
        "lr": 0.014,
        "d_lr_mult": 1.5,
        "prior_lr_mult": 2.9,
    },
    # Uniform 0.1x base-LR scaling preserving exact native unified_v20 ratios:
    # g=0.0014, d=0.0021, prior=0.00406
    "stock_01x": {
        "lr": 0.0014,
        "d_lr_mult": 1.5,
        "prior_lr_mult": 2.9,
    },
    # Uniform 0.2x base-LR scaling preserving exact native unified_v20 ratios:
    # g=0.0028, d=0.0042, prior=0.00812
    "stock_02x": {
        "lr": 0.0028,
        "d_lr_mult": 1.5,
        "prior_lr_mult": 2.9,
    },
    # Anima-tuned rates from anima-particle-sliders modal-boxes / study-recipes:
    # g=0.00075, d=0.009, prior=0.03
    "tuned": {
        "lr": 0.00075,
        "d_lr_mult": 12.0,
        "prior_lr_mult": 40.0,
    },
    # Wave 6 critic-throttle override: g=0.00075, d=0.027 (effective 0.00405 at step_scale=0.15), prior=0.03
    "tuned_d36": {
        "lr": 0.00075,
        "d_lr_mult": 36.0,
        "prior_lr_mult": 40.0,
    },
}


@dataclass(frozen=True)
class ConceptSpec:
    """Frozen prompt/seed split specification aligned with anima-particle-sliders."""

    concept: str
    variation: str
    train_source: str
    search_split: str
    search_ids: tuple[str, ...]
    search_seed: int
    heldout_split: str
    heldout_ids: tuple[str, ...]
    heldout_seed: int
    negative_diag_cases: tuple[str, ...]
    particle_sample_cases: tuple[str, ...]


CONCEPTS: dict[str, ConceptSpec] = {
    "candlelit": ConceptSpec(
        concept="candlelit",
        variation="candlelit",
        train_source="compile:train",
        search_split="compile:dev",
        search_ids=(
            "candlelit-dev-00",
            "candlelit-dev-01",
            "candlelit-dev-02",
            "candlelit-dev-03",
        ),
        search_seed=29001,
        heldout_split="compile:test",
        heldout_ids=(
            "candlelit-test-00",
            "candlelit-test-01",
            "candlelit-test-02",
            "candlelit-test-03",
            "candlelit-test-04",
            "candlelit-test-05",
            "candlelit-test-06",
            "candlelit-test-07",
        ),
        heldout_seed=81013,
        negative_diag_cases=(
            "candlelit-test-00",
            "candlelit-test-01",
            "candlelit-test-04",
            "candlelit-test-05",
        ),
        particle_sample_cases=(
            "candlelit-test-00",
            "candlelit-test-01",
        ),
    ),
    "bad_intent": ConceptSpec(
        concept="bad_intent",
        variation="uncanny",
        train_source="bad-intent:train",
        search_split="bad-intent:dev",
        search_ids=(
            "uncanny-dev-00",
            "uncanny-dev-01",
            "uncanny-dev-02",
            "uncanny-dev-03",
        ),
        search_seed=29001,
        heldout_split="bad-intent:dev",
        heldout_ids=(
            "uncanny-dev-04",
            "uncanny-dev-05",
            "uncanny-dev-06",
            "uncanny-dev-07",
            "uncanny-dev-08",
            "uncanny-dev-09",
            "uncanny-dev-10",
            "uncanny-dev-11",
        ),
        heldout_seed=29027,
        negative_diag_cases=(
            "uncanny-dev-04",
            "uncanny-dev-05",
            "uncanny-dev-08",
            "uncanny-dev-09",
        ),
        particle_sample_cases=(
            "uncanny-dev-04",
            "uncanny-dev-05",
        ),
    ),
}


@dataclass(frozen=True)
class ExperimentConfig:
    """Single experiment configuration for Wave 1-4 matrix (A-H) or preflight."""

    config_id: str
    wave: int
    formulation: str  # "baseline_joint2" | "raw_v20"
    description: str
    preset: str = DEFAULT_PRESET
    prior_kind: str = "particles"  # "table_softmax" | "particles" | "mog" | "none"
    num_particles: int = 256
    z_dim: int = 4
    sigma_rel: float = 0.0
    standardize: bool = True
    prior_reg: float = 0.02
    rank: int = 16
    alpha: float = 8.0
    mlp_width: int = 384
    critic_kind: str = "conv"  # "joint2_comparator" | "conv" | "mlp"
    critic_width: int = 128
    noise_sigma: float = 0.0
    batch_size: int = 2
    total_steps: int = DEFAULT_TOTAL_STEPS
    milestones: tuple[int, ...] = DEFAULT_MILESTONES
    lr: float = 0.014
    d_lr_mult: float = 1.5
    prior_lr_mult: float = 2.9
    lr_profile: str = "stock"
    ema_decay: float = 0.0
    training_precision: str = "bf16_channels_last"
    seed: int = 1
    resolution: int = ANIMA_RESOLUTION
    sampling_steps: int = ANIMA_SAMPLING_STEPS
    cfg: float = ANIMA_CFG
    shift: float = ANIMA_SHIFT
    particle_samples: int = 3

    def rates(self) -> dict[str, float]:
        return {
            "g": float(self.lr),
            "d": float(self.lr) * float(self.d_lr_mult),
            "particle": float(self.lr) * float(self.prior_lr_mult),
        }

    def to_raw_v20_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments matching ``particle_sliders.raw_v20_game.RawV20Config``."""
        if self.formulation != "raw_v20":
            raise ValueError(f"Config {self.config_id!r} is formulation={self.formulation!r}, not 'raw_v20'")
        return {
            "prior_kind": self.prior_kind,
            "num_particles": int(self.num_particles),
            "z_dim": int(self.z_dim),
            "sigma_rel": float(self.sigma_rel),
            "standardize": bool(self.standardize),
            "prior_reg": float(self.prior_reg),
            "rank": int(self.rank),
            "alpha": float(self.alpha),
            "mlp_width": int(self.mlp_width),
            "critic_kind": self.critic_kind,
            "critic_width": int(self.critic_width),
            "batch_size": int(self.batch_size),
            "total_steps": int(self.total_steps),
            "lr": float(self.lr),
            "d_lr_mult": float(self.d_lr_mult),
            "prior_lr_mult": float(self.prior_lr_mult),
            "noise_sigma": float(self.noise_sigma),
            "training_precision": self.training_precision,
            "seed": int(self.seed),
            "preset": self.preset,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["milestones"] = list(self.milestones)
        data["rates"] = self.rates()
        return data


EXPERIMENT_MATRIX: dict[str, ExperimentConfig] = {
    "A_baseline_joint2": ExperimentConfig(
        config_id="A_baseline_joint2",
        wave=1,
        formulation="baseline_joint2",
        description=(
            "Current origin/develop baseline: unmodified anima-particle-sliders FreshTrainer "
            "(Joint2Game, dense softmax router, sigma=0.15, JointComparatorCritic 20-iter SN, QR/R2 init)."
        ),
        prior_kind="table_softmax",
        num_particles=256,
        z_dim=4,
        sigma_rel=0.0,
        critic_kind="joint2_comparator",
        critic_width=128,
        noise_sigma=0.15,
        particle_samples=0,
    ),
    "B_raw_v20_minimal": ExperimentConfig(
        config_id="B_raw_v20_minimal",
        wave=1,
        formulation="raw_v20",
        description=(
            "Simplest zero-special-cases raw ParticleGAN unified_v20 baseline: "
            "native ParticlePrior(N=256, z=4), no softmax, no router, plain norm-less critic, "
            "direct target velocity (noise_sigma=0.0), stock PyTorch init."
        ),
        prior_kind="particles",
        num_particles=256,
        z_dim=4,
        sigma_rel=0.0,
        noise_sigma=0.0,
        particle_samples=3,
    ),
    "C_raw_v20_N2048": ExperimentConfig(
        config_id="C_raw_v20_N2048",
        wave=2,
        formulation="raw_v20",
        description="Raw unified_v20 knob 1: 8x more particles (N=2048, z=4) with sparse row updates.",
        prior_kind="particles",
        num_particles=2048,
        z_dim=4,
        sigma_rel=0.0,
        noise_sigma=0.0,
        particle_samples=3,
    ),
    "D_raw_v20_mog": ExperimentConfig(
        config_id="D_raw_v20_mog",
        wave=2,
        formulation="raw_v20",
        description="Raw unified_v20 knob 2: native MoGParticlePrior (N=400, z=4, sigma_rel=0.025).",
        prior_kind="mog",
        num_particles=400,
        z_dim=4,
        sigma_rel=0.025,
        noise_sigma=0.0,
        particle_samples=3,
    ),
    "E_raw_v20_z32": ExperimentConfig(
        config_id="E_raw_v20_z32",
        wave=3,
        formulation="raw_v20",
        description="Raw unified_v20 knob 3: 8x larger latent z_dim=32 (N=256, particles).",
        prior_kind="particles",
        num_particles=256,
        z_dim=32,
        sigma_rel=0.0,
        noise_sigma=0.0,
        particle_samples=3,
    ),
    "F_raw_v20_mog_z32": ExperimentConfig(
        config_id="F_raw_v20_mog_z32",
        wave=3,
        formulation="raw_v20",
        description="Raw unified_v20 combo 1: MoGParticlePrior (N=400, sigma_rel=0.025) + z_dim=32.",
        prior_kind="mog",
        num_particles=400,
        z_dim=32,
        sigma_rel=0.025,
        noise_sigma=0.0,
        particle_samples=3,
    ),
    "G_raw_v20_mog_N2048_z32": ExperimentConfig(
        config_id="G_raw_v20_mog_N2048_z32",
        wave=4,
        formulation="raw_v20",
        description="Raw unified_v20 combo 2: MoGParticlePrior (N=2048, sigma_rel=0.025) + z_dim=32.",
        prior_kind="mog",
        num_particles=2048,
        z_dim=32,
        sigma_rel=0.025,
        noise_sigma=0.0,
        particle_samples=3,
    ),
    "H1_raw_v20_noprior": ExperimentConfig(
        config_id="H1_raw_v20_noprior",
        wave=4,
        formulation="raw_v20",
        description=(
            "Adaptive control H1: deterministic LoRA without particle prior (prior_kind='none') "
            "under plain norm-less critic and raw unified_v20."
        ),
        prior_kind="none",
        num_particles=0,
        z_dim=0,
        sigma_rel=0.0,
        prior_reg=0.0,
        noise_sigma=0.0,
        particle_samples=0,
    ),
    "H2_raw_v20_sigma015": ExperimentConfig(
        config_id="H2_raw_v20_sigma015",
        wave=4,
        formulation="raw_v20",
        description=(
            "Adaptive control H2: B_raw_v20_minimal with noise_sigma=0.15 "
            "to isolate noise-injection effect under plain norm-less critic."
        ),
        prior_kind="particles",
        num_particles=256,
        z_dim=4,
        sigma_rel=0.0,
        noise_sigma=0.15,
        particle_samples=3,
    ),
    "E2_raw_v20_z64": ExperimentConfig(
        config_id="E2_raw_v20_z64",
        wave=6,
        formulation="raw_v20",
        description=(
            "Wave 6 follow-up: scale z_dim 4 -> 32 -> 64 (upper edge of native <=64 regime) "
            "with native ParticlePrior(N=256, z=64, sigma_rel=0.0)."
        ),
        prior_kind="particles",
        num_particles=256,
        z_dim=64,
        sigma_rel=0.0,
        noise_sigma=0.0,
        particle_samples=3,
    ),
    "E3_raw_v20_z32_B4_d36": ExperimentConfig(
        config_id="E3_raw_v20_z32_B4_d36",
        wave=6,
        formulation="raw_v20",
        description=(
            "Wave 6 follow-up on E_raw_v20_z32: batch_size=4 (3.1x stronger cond_ot restoring pull) "
            "and d_lr_mult=36 (effective d_lr=0.00405 past step_scale=0.15 lock; requires A100/H100)."
        ),
        prior_kind="particles",
        num_particles=256,
        z_dim=32,
        sigma_rel=0.0,
        noise_sigma=0.0,
        batch_size=4,
        lr=0.00075,
        d_lr_mult=36.0,
        prior_lr_mult=40.0,
        lr_profile="tuned_d36",
        particle_samples=3,
    ),
}

CONFIG_ALIASES: dict[str, str] = {
    "A": "A_baseline_joint2",
    "B": "B_raw_v20_minimal",
    "C": "C_raw_v20_N2048",
    "D": "D_raw_v20_mog",
    "E": "E_raw_v20_z32",
    "E2": "E2_raw_v20_z64",
    "E3": "E3_raw_v20_z32_B4_d36",
    "F": "F_raw_v20_mog_z32",
    "G": "G_raw_v20_mog_N2048_z32",
    "H1": "H1_raw_v20_noprior",
    "H2": "H2_raw_v20_sigma015",
}


def canonical_config_id(config_id: str) -> str:
    raw = config_id.strip()
    if raw in EXPERIMENT_MATRIX:
        return raw
    if raw in CONFIG_ALIASES:
        return CONFIG_ALIASES[raw]
    valid = ", ".join(EXPERIMENT_MATRIX)
    raise KeyError(f"Unknown config_id {config_id!r}; choose from: {valid}")


def parse_config_spec(spec: str) -> tuple[str, str | None]:
    """Parse ``<config_id_or_alias>[@<lr_profile>]`` into ``(canonical_config_id, lr_profile)``."""
    raw = spec.strip()
    if "@" not in raw:
        return canonical_config_id(raw), None
    cid_part, prof_part = raw.split("@", 1)
    cid = canonical_config_id(cid_part)
    prof = prof_part.strip().lower()
    if prof not in LR_PROFILES:
        raise ValueError(f"Unknown lr_profile {prof_part!r} in {spec!r}; choose from {sorted(LR_PROFILES)}")
    return cid, prof


def get_concept_spec(concept: str) -> ConceptSpec:
    key = concept.strip().lower().replace("-", "_")
    if key not in CONCEPTS:
        raise KeyError(f"Unknown concept {concept!r}; choose from: {', '.join(CONCEPTS)}")
    return CONCEPTS[key]


def parse_milestones(raw: str | Sequence[int]) -> tuple[int, ...]:
    if isinstance(raw, str):
        items = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    else:
        items = [int(v) for v in raw]
    if not items:
        raise ValueError("milestones must be non-empty")
    if any(m <= 0 for m in items):
        raise ValueError(f"milestones must be positive integers, got {items}")
    unique = tuple(sorted(set(items)))
    return unique


def get_experiment_config(
    config_id: str,
    *,
    lr_profile: str | None = None,
    max_steps: int | None = None,
    milestones: str | Sequence[int] | None = None,
    seed: int | None = None,
    preflight: bool = False,
    lr: float | None = None,
    d_lr_mult: float | None = None,
    prior_lr_mult: float | None = None,
    critic_kind: str | None = None,
    batch_size: int | None = None,
    preset: str | None = None,
) -> ExperimentConfig:
    """Resolve an ExperimentConfig with optional preflight, LR profile, preset, and step overrides."""
    cid = canonical_config_id(config_id)
    cfg = EXPERIMENT_MATRIX[cid]

    updates: dict[str, Any] = {}
    if preset is not None:
        resolved_preset = preset.strip()
        if resolved_preset not in SUPPORTED_PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {SUPPORTED_PRESETS}")
        updates["preset"] = resolved_preset
    if lr_profile is not None:
        prof = lr_profile.strip().lower()
        if prof not in LR_PROFILES:
            raise ValueError(f"Unknown lr_profile {lr_profile!r}; choose from {sorted(LR_PROFILES)}")
        updates.update(LR_PROFILES[prof])
        updates["lr_profile"] = prof

    if lr is not None:
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError(f"lr must be finite positive, got {lr}")
        updates["lr"] = float(lr)
        updates["lr_profile"] = "custom"
    if d_lr_mult is not None:
        if not math.isfinite(d_lr_mult) or d_lr_mult <= 0:
            raise ValueError(f"d_lr_mult must be finite positive, got {d_lr_mult}")
        updates["d_lr_mult"] = float(d_lr_mult)
        updates["lr_profile"] = "custom"
    if prior_lr_mult is not None:
        if not math.isfinite(prior_lr_mult) or prior_lr_mult <= 0:
            raise ValueError(f"prior_lr_mult must be finite positive, got {prior_lr_mult}")
        updates["prior_lr_mult"] = float(prior_lr_mult)
        updates["lr_profile"] = "custom"

    if critic_kind is not None:
        if cfg.formulation == "baseline_joint2" and critic_kind != "joint2_comparator":
            raise ValueError("Cannot override critic_kind for baseline_joint2")
        if cfg.formulation == "raw_v20" and critic_kind not in ("conv", "mlp"):
            raise ValueError(f"raw_v20 critic_kind must be 'conv' or 'mlp', got {critic_kind!r}")
        updates["critic_kind"] = critic_kind

    if batch_size is not None:
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        updates["batch_size"] = int(batch_size)

    if seed is not None:
        updates["seed"] = int(seed)

    resolved_steps = PREFLIGHT_TOTAL_STEPS if preflight else cfg.total_steps
    if max_steps is not None:
        if int(max_steps) < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        resolved_steps = int(max_steps)
    updates["total_steps"] = resolved_steps

    if milestones is not None:
        resolved_milestones = parse_milestones(milestones)
    elif preflight and max_steps is None:
        resolved_milestones = PREFLIGHT_MILESTONES
    else:
        filtered = [m for m in cfg.milestones if m <= resolved_steps]
        if not filtered or filtered[-1] != resolved_steps:
            filtered.append(resolved_steps)
        resolved_milestones = tuple(sorted(set(filtered)))

    if any(m > resolved_steps for m in resolved_milestones):
        raise ValueError(
            f"All milestones {resolved_milestones} must be <= total_steps={resolved_steps}"
        )
    updates["milestones"] = resolved_milestones

    return replace(cfg, **updates)


def scale_tag(scale: float) -> str:
    """Format a slider scale into the canonical filesystem tag shared with eval-dev.

    Examples:
        0.25 -> 's0p25', 0.5 -> 's0p50', 1.0 -> 's1p00', 3.0 -> 's3p00', -1.0 -> 'sm1p00'.
    """
    val = float(scale)
    if not math.isfinite(val):
        raise ValueError(f"scale must be finite, got {scale!r}")
    if val < 0.0:
        return f"sm{abs(val):.2f}".replace(".", "p")
    return f"s{val:.2f}".replace(".", "p")


def make_run_id(
    config_id: str,
    concept: str,
    seed: int = 1,
    *,
    lr_profile: str | None = None,
    preflight: bool = False,
    suffix: str | None = None,
) -> str:
    cid = canonical_config_id(config_id)
    cspec = get_concept_spec(concept)
    parts = [cid, cspec.concept, f"seed{int(seed)}"]
    if lr_profile and lr_profile != "stock":
        parts.append(f"lr-{lr_profile}")
    if preflight:
        parts.append("preflight")
    if suffix:
        clean = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in suffix.strip())
        if clean:
            parts.append(clean)
    return "__".join(parts)


def render_relpath_off(split: str, case_id: str) -> str:
    if split not in ("search", "heldout"):
        raise ValueError(f"split must be 'search' or 'heldout', got {split!r}")
    return f"renders/off/{split}/{case_id}.png"


def render_relpath_on(step: int, split: str, scale: float, case_id: str) -> str:
    if split not in ("search", "heldout"):
        raise ValueError(f"split must be 'search' or 'heldout', got {split!r}")
    return f"renders/step_{int(step):06d}/{split}/{scale_tag(scale)}/{case_id}.png"


def render_relpath_particle(step: int, case_id: str, sample_idx: int) -> str:
    return f"renders/step_{int(step):06d}/particles/{case_id}/p{int(sample_idx):02d}.png"


def _existing_ancestor(path: Path) -> Path:
    cur = path
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def validate_storage_path(
    path: str | Path,
    *,
    allow_low_space: bool = False,
    min_root_free_gib: float = MIN_ROOT_FREE_GIB,
    stat_fn: Callable[[str | Path], Any] = os.stat,
    disk_usage_fn: Callable[[str | Path], Any] = shutil.disk_usage,
) -> Path:
    """Resolve a host storage path and refuse writing study artifacts onto a cramped `/` filesystem."""
    resolved = Path(path).expanduser().resolve()
    if allow_low_space:
        return resolved

    ancestor = _existing_ancestor(resolved)
    try:
        root_stat = stat_fn("/")
        target_stat = stat_fn(ancestor)
        usage = disk_usage_fn(ancestor)
    except OSError:
        return resolved

    free_gib = float(usage.free) / float(1024**3)
    if target_stat.st_dev == root_stat.st_dev and free_gib < float(min_root_free_gib):
        raise RuntimeError(
            f"Refusing to store study artifacts at {resolved} because it resides on the root "
            f"filesystem '/' with only {free_gib:.1f} GiB free (< {min_root_free_gib:.1f} GiB). "
            f"Use {DEFAULT_STUDY_ROOT} or set {STUDY_ROOT_ENV}=/nvme/..."
        )
    return resolved


def resolve_study_root(
    study_root: str | Path | None = None,
    *,
    allow_low_space: bool = False,
    min_root_free_gib: float = MIN_ROOT_FREE_GIB,
    stat_fn: Callable[[str | Path], Any] = os.stat,
    disk_usage_fn: Callable[[str | Path], Any] = shutil.disk_usage,
) -> Path:
    if study_root is not None:
        raw = Path(study_root)
    else:
        env = os.environ.get(STUDY_ROOT_ENV, "").strip()
        raw = Path(env) if env else DEFAULT_STUDY_ROOT
    return validate_storage_path(
        raw,
        allow_low_space=allow_low_space,
        min_root_free_gib=min_root_free_gib,
        stat_fn=stat_fn,
        disk_usage_fn=disk_usage_fn,
    )


def validate_run_meta(doc: dict[str, Any]) -> list[str]:
    """Validate `run_meta.json` against the locked `anima-raw-v20-run-meta-v1` schema."""
    errs: list[str] = []
    if not isinstance(doc, dict):
        return ["run_meta must be a JSON object"]
    if doc.get("schema") != RUN_META_SCHEMA:
        errs.append(f"schema must be {RUN_META_SCHEMA!r}, got {doc.get('schema')!r}")
    required_top = (
        "run_id",
        "config_id",
        "concept",
        "seed",
        "formulation",
        "config",
        "provenance",
        "milestones",
        "search_scales",
        "heldout_scales",
        "negative_scales",
        "cases",
        "negative_diag_cases",
        "checkpoints",
    )
    for key in required_top:
        if key not in doc:
            errs.append(f"missing top-level key {key!r}")
    prov = doc.get("provenance")
    if isinstance(prov, dict):
        for pkey in (
            "particle_sliders_sha",
            "anima_sha",
            "particlegan_version",
            "preset",
            "model_id",
            "sampler",
            "teacher_cache_sha256",
            "gpu_model",
            "wall_seconds",
            "started_at",
            "finished_at",
        ):
            if pkey not in prov:
                errs.append(f"missing provenance.{pkey}")
    else:
        errs.append("provenance must be a dict")
    cases = doc.get("cases")
    if isinstance(cases, dict):
        for split in ("search", "heldout"):
            rows = cases.get(split)
            if not isinstance(rows, list) or not rows:
                errs.append(f"cases.{split} must be a non-empty list")
            else:
                for idx, row in enumerate(rows):
                    for ckey in ("id", "prompt", "seed", "bare", "character"):
                        if not isinstance(row, dict) or ckey not in row:
                            errs.append(f"cases.{split}[{idx}] missing {ckey!r}")
    else:
        errs.append("cases must be a dict")
    return errs


def validate_gpu_metrics(doc: dict[str, Any]) -> list[str]:
    """Validate `metrics_gpu.json` against the locked `anima-raw-v20-gpu-metrics-v1` schema."""
    errs: list[str] = []
    if not isinstance(doc, dict):
        return ["metrics_gpu must be a JSON object"]
    if doc.get("schema") != GPU_METRICS_SCHEMA:
        errs.append(f"schema must be {GPU_METRICS_SCHEMA!r}, got {doc.get('schema')!r}")
    if not isinstance(doc.get("run_id"), str) or not doc["run_id"]:
        errs.append("missing non-empty run_id")
    milestones = doc.get("milestones")
    if not isinstance(milestones, dict):
        errs.append("milestones must be a dict keyed by step string")
        return errs
    for step_key, entry in milestones.items():
        if not isinstance(entry, dict):
            errs.append(f"milestones[{step_key!r}] must be a dict")
            continue
        for req in ("step", "velocity", "inter_particle_spread", "renders"):
            if req not in entry:
                errs.append(f"milestones[{step_key!r}] missing {req!r}")
    return errs


def list_wave_configs(wave: int | None = None) -> list[ExperimentConfig]:
    items = list(EXPERIMENT_MATRIX.values())
    if wave is not None:
        items = [cfg for cfg in items if cfg.wave == int(wave)]
    return items
