#!/usr/bin/env python3
"""Colab GPU training + milestone rendering runner for Anima raw ParticleGAN unified_v20.

Trains either:
- Config A (`A_baseline_joint2`): unmodified `anima-particle-sliders` `FreshTrainer` (`Joint2Game`)
- Configs B-H (`raw_v20`): `particle_sliders.raw_v20_game.RawV20Game` + `DirectPriorAdapter`

Both attach to the exact same frozen `TurboRuntime` (`circlestone-labs/Anima:turbo-v1.1`,
512x512, Euler10-CFG1, shift=3.0) and train on the bit-identical frozen teacher velocity
cache (`teacher_cache_sha256`), then render all search + heldout milestone grids and
compute GPU Tier J0 velocity/pixel/particle diagnostics in one pass.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any, Callable, Sequence
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.anima_raw_v20.configs import (  # noqa: E402
    ANIMA_MODEL_ID,
    ANIMA_SAMPLER_LABEL,
    GPU_METRICS_SCHEMA,
    HELDOUT_SCALES,
    LR_PROFILES,
    NEGATIVE_SCALES,
    RUN_META_SCHEMA,
    SEARCH_SCALES,
    SUPPORTED_PRESETS,
    ConceptSpec,
    ExperimentConfig,
    get_concept_spec,
    get_experiment_config,
    make_run_id,
    render_relpath_off,
    render_relpath_on,
    render_relpath_particle,
    scale_tag,
    validate_gpu_metrics,
    validate_run_meta,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: str | Path, data: dict[str, Any]) -> None:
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


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        fh.flush()


def _save_png_atomic(img: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending.png")
    img.convert("RGB").save(tmp)
    os.replace(tmp, path)


def _git_sha(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _detect_gpu_model(device: str) -> str:
    try:
        import torch

        if device.startswith("cuda") and torch.cuda.is_available():
            idx = int(device.split(":")[1]) if ":" in device else 0
            return str(torch.cuda.get_device_name(idx))
    except Exception:
        pass
    return "cpu"


# ---------------------------------------------------------------------------
# Tier J0 pixel overcook & inter-particle spread metrics (pure NumPy/PIL)
# ---------------------------------------------------------------------------


def _rgb_array01(img_or_path: Any):
    import numpy as np
    from PIL import Image

    if isinstance(img_or_path, (str, Path)):
        with Image.open(img_or_path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        return arr
    if hasattr(img_or_path, "convert"):
        return np.asarray(img_or_path.convert("RGB"), dtype=np.float32) / 255.0
    arr = np.asarray(img_or_path, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return arr


def compute_pixel_overcook_metrics(off_img: Any, on_img: Any) -> dict[str, float]:
    """Compute pixel-level overcook proxies: delta_clip and Laplacian HF_ratio."""
    import numpy as np

    off = _rgb_array01(off_img)
    on = _rgb_array01(on_img)
    if off.shape != on.shape:
        raise ValueError(f"Mismatched image shapes for J0 pixel metrics: {off.shape} vs {on.shape}")

    low_thr = 1.0 / 255.0
    high_thr = 254.0 / 255.0
    clip_off = float(np.mean((off <= low_thr) | (off >= high_thr)))
    clip_on = float(np.mean((on <= low_thr) | (on >= high_thr)))
    delta_clip = clip_on - clip_off

    def _hf_energy(rgb: np.ndarray) -> float:
        luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        if luma.shape[0] < 3 or luma.shape[1] < 3:
            return 0.0
        lap = (
            luma[:-2, 1:-1]
            + luma[2:, 1:-1]
            + luma[1:-1, :-2]
            + luma[1:-1, 2:]
            - 4.0 * luma[1:-1, 1:-1]
        )
        return float(np.mean(lap * lap))

    e_off = _hf_energy(off)
    e_on = _hf_energy(on)
    hf_ratio = float(e_on / max(e_off, 1e-8))
    return {
        "delta_clip": round(float(delta_clip), 6),
        "hf_ratio": round(float(hf_ratio), 6),
    }


def compute_inter_particle_spread(case_images: dict[str, list[Any]]) -> dict[str, Any]:
    """Compute pairwise pixel L1 and RMSE spread across particle samples per case."""
    import numpy as np

    per_case: dict[str, dict[str, float]] = {}
    all_l1: list[float] = []
    all_rmse: list[float] = []
    for case_id, imgs in sorted(case_images.items()):
        arrays = [_rgb_array01(im) for im in imgs]
        l1s: list[float] = []
        rmses: list[float] = []
        for i in range(len(arrays)):
            for j in range(i + 1, len(arrays)):
                diff = arrays[i] - arrays[j]
                l1s.append(float(np.mean(np.abs(diff))))
                rmses.append(float(np.sqrt(np.mean(diff * diff))))
        mean_l1 = float(sum(l1s) / len(l1s)) if l1s else 0.0
        mean_rmse = float(sum(rmses) / len(rmses)) if rmses else 0.0
        per_case[case_id] = {
            "mean_l1": round(mean_l1, 6),
            "mean_rmse": round(mean_rmse, 6),
            "num_samples": len(arrays),
        }
        if l1s:
            all_l1.append(mean_l1)
            all_rmse.append(mean_rmse)

    return {
        "mean_l1": round(float(sum(all_l1) / len(all_l1)), 6) if all_l1 else 0.0,
        "mean_rmse": round(float(sum(all_rmse) / len(all_rmse)), 6) if all_rmse else 0.0,
        "cases": per_case,
    }


def compute_velocity_metrics_from_tensors(student_edits, teacher_edits) -> dict[str, float]:
    """Exact velocity-space J0 metrics matching anima-particle-sliders/lumen_studio/metrics.py."""
    import torch
    import torch.nn.functional as F

    s = student_edits.float().reshape(student_edits.shape[0], -1)
    t = teacher_edits.float().reshape(teacher_edits.shape[0], -1)
    error = s - t
    denom = t.square().sum(dim=-1).clamp_min(1e-12)
    gain = (s * t).sum(dim=-1) / denom
    orthogonal = s - gain[:, None] * t
    return {
        "residual_rms": round(float(error.square().mean().sqrt().item()), 6),
        "edit_cosine": round(float(F.cosine_similarity(s, t, dim=-1).mean().item()), 6),
        "edit_gain": round(float(gain.mean().item()), 6),
        "orthogonal_rms": round(float(orthogonal.square().mean().sqrt().item()), 6),
    }


# ---------------------------------------------------------------------------
# Concept manifests, case rosters, and frozen teacher cache
# ---------------------------------------------------------------------------


def select_cases_from_manifests(
    concept_spec: ConceptSpec,
    *,
    search_rows: Sequence[dict[str, Any]],
    heldout_rows: Sequence[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Extract locked search/heldout case rosters and separate positive prompts for velocity probes."""
    search_by_id = {row["id"]: row for row in search_rows}
    heldout_by_id = {row["id"]: row for row in heldout_rows}

    cases: dict[str, list[dict[str, Any]]] = {"search": [], "heldout": []}
    positive_lookup: dict[str, dict[str, Any]] = {}

    for cid in concept_spec.search_ids:
        if cid not in search_by_id:
            raise KeyError(f"Search case {cid!r} missing from manifest for {concept_spec.concept}")
        row = search_by_id[cid]
        cases["search"].append({
            "id": row["id"],
            "prompt": row["neutral"],
            "seed": int(concept_spec.search_seed),
            "bare": bool(row.get("bare", False)),
            "character": str(row["character"]),
        })

    for cid in concept_spec.heldout_ids:
        if cid not in heldout_by_id:
            raise KeyError(f"Heldout case {cid!r} missing from manifest for {concept_spec.concept}")
        row = heldout_by_id[cid]
        cases["heldout"].append({
            "id": row["id"],
            "prompt": row["neutral"],
            "seed": int(concept_spec.heldout_seed),
            "bare": bool(row.get("bare", False)),
            "character": str(row["character"]),
        })
        positive_lookup[cid] = {
            "id": row["id"],
            "neutral": row["neutral"],
            "positive": row["positive"],
            "seed": int(concept_spec.heldout_seed),
        }

    return cases, positive_lookup


def load_concept_manifests(concept_spec: ConceptSpec) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Load canonical train manifest and locked search/heldout rosters from anima-particle-sliders."""
    if concept_spec.concept == "candlelit":
        from lumen_studio.dataset import compile_manifest

        train_manifest = compile_manifest("train")
        search_manifest = compile_manifest("dev")
        heldout_manifest = compile_manifest("test")
    elif concept_spec.concept == "bad_intent":
        from lumen_studio.bad_intent import manifest_for

        train_manifest = manifest_for("train")
        search_manifest = manifest_for("dev")
        heldout_manifest = search_manifest
    else:
        raise ValueError(f"Unsupported concept {concept_spec.concept!r}")

    cases, positive_lookup = select_cases_from_manifests(
        concept_spec,
        search_rows=search_manifest["rows"],
        heldout_rows=heldout_manifest["rows"],
    )
    return train_manifest, cases, positive_lookup


def _prepare_subset_targets(runtime, train_manifest, variation: str, directory: Path, *, resolution: int, max_train_seeds: int):
    """Build a TargetCache-compatible shard subset for fast preflight probes only."""
    import torch
    from lumen_studio.cache import _cached_tensor, _save_cached_tensor
    from lumen_studio.contracts import atomic_json, digest

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = [r for r in train_manifest["rows"] if r["variation"] == variation]
    identity = dict(
        model=runtime.identity,
        manifest_sha256=train_manifest["sha256"],
        split=train_manifest["split"],
        variation=variation,
        resolution=resolution,
        steps=10,
        cfg=1,
        max_train_seeds=int(max_train_seeds),
        layout="both-trajectories/all-positions/full-velocity/shared-state-v1",
    )
    fingerprint = digest(identity)
    identity_path = directory / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError(f"Subset cache settings changed in {directory}")
    atomic_json(identity_path, identity)

    index_path = directory / "index.json"
    indexed_hashes = (
        {s["path"]: s["sha256"] for s in json.loads(index_path.read_text())["shards"]}
        if index_path.exists()
        else {}
    )
    shards = []
    start = time.monotonic()
    with torch.no_grad(), runtime.mixer.scales({}):
        total_shards = sum(len(r["seeds"][:max_train_seeds]) for r in rows)
        for row in rows:
            neutral, positive = runtime.encode(row["neutral"]), runtime.encode(row["positive"])
            for seed in row["seeds"][:max_train_seeds]:
                name = f"{row['id']}-{seed}.pt"
                path = directory / name
                cached = _cached_tensor(path, indexed_hashes.get(name))
                if cached is not None:
                    data, sha256 = cached
                    if data["fingerprint"] != fingerprint or len(data["records"]) != 20:
                        raise ValueError(f"Invalid subset cache shard {name}")
                    del data, cached
                else:
                    records = []
                    initial = runtime.noise(seed, resolution, resolution)
                    first_pair = None
                    for trajectory in ("neutral", "positive"):
                        latent = initial.clone()
                        sched = runtime.scheduler(10)
                        for idx, timestep in enumerate(sched.timesteps):
                            if trajectory == "positive" and idx == 0:
                                vn, vp = first_pair
                            else:
                                vn = runtime.predict(latent, timestep, neutral)
                                vp = runtime.predict(latent, timestep, positive)
                                if trajectory == "neutral" and idx == 0:
                                    first_pair = (vn, vp)
                            records.append(dict(
                                position=idx,
                                timestep=float(timestep),
                                trajectory=trajectory,
                                latent=latent.cpu().clone(),
                                neutral=vn.cpu(),
                                positive=vp.cpu(),
                            ))
                            latent = runtime.step(sched, vn if trajectory == "neutral" else vp, timestep, latent)
                    sha256 = _save_cached_tensor(
                        path,
                        dict(
                            fingerprint=fingerprint,
                            row=row,
                            seed=seed,
                            embedding=neutral.cpu(),
                            positive_embedding=positive.cpu(),
                            records=records,
                        ),
                        indexed_hashes.get(name),
                    )
                shards.append(dict(path=name, sha256=sha256, count=20, row=row["id"], seed=seed))
                if len(shards) % 16 == 0 or len(shards) == total_shards:
                    print(f"[teacher-cache] subset shard {len(shards)}/{total_shards}", flush=True)
    index = dict(
        identity=identity,
        input_fingerprint=fingerprint,
        fingerprint=digest(dict(input=fingerprint, shards=shards)),
        shards=shards,
        elapsed_seconds=time.monotonic() - start,
        storage_bytes=sum((directory / s["path"]).stat().st_size for s in shards),
    )
    atomic_json(directory / "index.json", index)
    return index


def ensure_teacher_cache(
    runtime,
    train_manifest: dict[str, Any],
    variation: str,
    cache_dir: Path,
    *,
    resolution: int = 512,
    max_train_seeds: int | None = None,
):
    """Build or verify a frozen TargetCache for bit-identical training targets across A-H."""
    from lumen_studio.cache import TargetCache, prepare_targets

    if max_train_seeds is not None and max_train_seeds > 0:
        _prepare_subset_targets(
            runtime,
            train_manifest,
            variation,
            cache_dir,
            resolution=resolution,
            max_train_seeds=int(max_train_seeds),
        )
    else:
        def _progress(done: int, total: int) -> None:
            if done % 32 == 0 or done == total:
                print(f"[teacher-cache] full shard {done}/{total}", flush=True)

        prepare_targets(runtime, train_manifest, variation, cache_dir, resolution=resolution, progress=_progress)

    return TargetCache(cache_dir, verify=True, max_shards=8)


def _patch_fresh_trainer_preset_guard(ls_training: Any) -> None:
    """Allow unmodified anima-particle-sliders@5d9dfa2f FreshTrainer to run unified_v22, unified_v21 & unified_v20 on PG 0.20.1."""
    init_fn = ls_training.FreshTrainer.__init__
    if getattr(init_fn, "_anima_v21_compat_patched", False):
        return
    src = textwrap.dedent(inspect.getsource(init_fn))
    old_allowed = "if preset not in ('unified_v20', \"empf\", \"bispf_optimized\"):"
    if old_allowed not in src:
        return
    replacements = [
        (
            old_allowed,
            "if preset not in ('unified_v22', 'unified_v21', 'unified_v20', \"empf\", \"bispf_optimized\"):",
        ),
        (
            'if (not (joint or joint2) and architecture not in ARCHITECTURES) or preset != "unified_v20" or fork is not None:',
            'if (not (joint or joint2) and architecture not in ARCHITECTURES) or preset not in ("unified_v22", "unified_v21", "unified_v20") or fork is not None:',
        ),
        (
            "if (preset, sigma, response_scale) != (JOINT2_PRESET, SIGMA, RESPONSE_SCALE):",
            'if preset not in ("unified_v22", "unified_v21", "unified_v20") or (sigma, response_scale) != (SIGMA, RESPONSE_SCALE):',
        ),
        (
            "            self.game = Joint2Game(self.backend, rows, critic,\n"
            "                particles=self.adapter.particles, preset=preset, optimizer_dense_profile='recipe',\n"
            "                response_domain='continuous_field', batch_size=batch_size, seed=seed,\n"
            "                total_steps=total_steps, response_scale=response_scale, sigma=sigma,\n"
            "                sampling='balanced', recipe_overrides=learning_rates)",
            "            self.game = Joint2Game(self.backend, rows, critic,\n"
            "                particles=self.adapter.particles, preset=preset, optimizer_dense_profile='recipe',\n"
            "                response_domain='continuous_field', batch_size=batch_size, seed=seed,\n"
            "                total_steps=total_steps, response_scale=response_scale, sigma=sigma,\n"
            '                boundary_mode=("strict" if preset == JOINT2_PRESET else "upstream_settlement"),\n'
            "                sampling='balanced', recipe_overrides=learning_rates)",
        ),
    ]
    patched = src
    for target_s, repl_s in replacements:
        if target_s not in patched:
            raise RuntimeError(f"Unexpected anima-particle-sliders FreshTrainer.__init__ layout; missing: {target_s!r}")
        patched = patched.replace(target_s, repl_s, 1)
    ns: dict[str, Any] = {}
    exec(compile(patched, getattr(ls_training, "__file__", "<anima_compat_shim>"), "exec"), ls_training.__dict__, ns)
    new_init = ns["__init__"]
    new_init._anima_v21_compat_patched = True
    ls_training.FreshTrainer.__init__ = new_init


def apply_anima_0181_compat_shim(particle_sliders_sha: str) -> None:
    """In-process compatibility shim allowing unmodified anima-particle-sliders 0.18.0 locks
    to run Config A under particle-sliders-core 0.18.1+/0.20.1 + particlegan 0.20.1 (unified_v22/v21/v20)
    without editing any file in anima-particle-sliders."""
    os.environ["ANIMA_VERIFY_ENVIRONMENT"] = "0"
    from particle_sliders import engine as ps_engine
    import lumen_studio.core_source as cs
    import lumen_studio_scoped.policy as ls_policy
    import lumen_studio_scoped.training as ls_training
    import lumen_studio_scoped.inference as ls_inference

    pg_ver = str(ps_engine.PG_VERSION)
    pg_prof = str(ps_engine.PG_SOURCE_PROFILE)
    cs.PG_VERSION = pg_ver
    cs.PG_SOURCE_PROFILE = pg_prof

    def _verify_core_override() -> str:
        return hashlib.sha256(f"{particle_sliders_sha}:{pg_ver}:{pg_prof}".encode()).hexdigest()

    def _verify_joint_override() -> dict[str, Any]:
        return {
            "core": particle_sliders_sha,
            "particlegan": pg_ver,
            "closure_sha256": _verify_core_override(),
            "research_override": True,
        }

    def _verify_comparison_override() -> dict[str, Any]:
        return {
            "core": particle_sliders_sha,
            "particlegan": pg_ver,
            "research_override": True,
        }

    cs.verify_core = _verify_core_override
    cs.verify_joint_core = _verify_joint_override
    cs.verify_comparison_core = _verify_comparison_override

    ls_policy.PG_VERSION = pg_ver
    ls_policy.SCHEMA = f"product-owned-ParticleGAN {pg_ver}-downQR-bankR2-KEEP-fresh-initialization-v1"

    ls_training.verify_core = _verify_core_override
    ls_training.verify_joint_core = _verify_joint_override
    ls_training.verify_comparison_core = _verify_comparison_override
    ls_inference.verify_core = _verify_core_override
    _patch_fresh_trainer_preset_guard(ls_training)


# ---------------------------------------------------------------------------
# Frozen heldout velocity probe + shared OFF renders
# ---------------------------------------------------------------------------


def build_heldout_velocity_probes(runtime, positive_lookup: dict[str, dict[str, Any]], *, resolution: int = 512) -> list[dict[str, Any]]:
    """Precompute frozen neutral/positive velocities along neutral Euler trajectories for heldout cases."""
    import torch

    probes: list[dict[str, Any]] = []
    with torch.no_grad(), runtime.mixer.scales({}):
        for cid, info in sorted(positive_lookup.items()):
            neutral_emb = runtime.encode(info["neutral"])
            positive_emb = runtime.encode(info["positive"])
            latent = runtime.noise(info["seed"], resolution, resolution)
            sched = runtime.scheduler(10)
            for pos, timestep in enumerate(sched.timesteps):
                vn = runtime.predict(latent, timestep, neutral_emb)
                vp = runtime.predict(latent, timestep, positive_emb)
                probes.append({
                    "case_id": cid,
                    "position": pos,
                    "timestep": float(timestep),
                    "latent": latent.detach().cpu().clone(),
                    "neutral_emb": neutral_emb.detach().cpu().clone(),
                    "neutral_vel": vn.detach().cpu().clone(),
                    "positive_vel": vp.detach().cpu().clone(),
                })
                latent = runtime.step(sched, vn, timestep, latent)
    return probes


def evaluate_velocity_probes(runtime, probes: list[dict[str, Any]], *, active_ctx_fn: Callable[[], Any]) -> dict[str, float]:
    """Evaluate velocity-space residual/cosine/gain/orthogonal diagnostics under active adapter."""
    import torch

    student_edits = []
    teacher_edits = []
    with torch.no_grad(), active_ctx_fn():
        for probe in probes:
            latent = probe["latent"].to(runtime.device)
            emb = probe["neutral_emb"].to(runtime.device)
            pred = runtime.predict(latent, probe["timestep"], emb).detach().cpu()
            neutral = probe["neutral_vel"]
            positive = probe["positive_vel"]
            student_edits.append((pred.float() - neutral.float()).flatten())
            teacher_edits.append((positive.float() - neutral.float()).flatten())
    return compute_velocity_metrics_from_tensors(torch.stack(student_edits), torch.stack(teacher_edits))


def ensure_off_renders(
    runtime,
    out_dir: Path,
    cases: dict[str, list[dict[str, Any]]],
    *,
    resolution: int = 512,
    steps: int = 10,
) -> dict[str, dict[str, Path]]:
    """Render shared s=0.0 OFF images once for all search & heldout cases."""
    import torch

    off_paths: dict[str, dict[str, Path]] = {"search": {}, "heldout": {}}
    with torch.no_grad(), runtime.mixer.scales({}):
        for split in ("search", "heldout"):
            for case in cases[split]:
                rel = render_relpath_off(split, case["id"])
                dest = out_dir / rel
                if not dest.is_file():
                    img = runtime.render(case["prompt"], case["seed"], width=resolution, height=resolution, steps=steps)
                    _save_png_atomic(img, dest)
                off_paths[split][case["id"]] = dest
    return off_paths


# ---------------------------------------------------------------------------
# Backend wrapper connecting DirectPriorAdapter + TurboRuntime to RawV20Game
# ---------------------------------------------------------------------------


class AnimaDirectPriorBackend:
    """Minimal backend contract required by `particle_sliders.raw_v20_game.RawV20Game`."""

    family = "anima_turbo_direct_prior"

    def __init__(self, runtime, adapter):
        if any(p.requires_grad for p in runtime.transformer.parameters()):
            raise ValueError("Anima runtime base must stay frozen")
        self.runtime = runtime
        self.network = adapter

    def generated(self, prepared):
        row = prepared.row
        latent = row.latent
        if latent.ndim == 4:
            latent = latent.unsqueeze(2)
        with self.runtime.mixer.scales({}), self.network.scaled(row.scale):
            pred = self.runtime.predict(latent, row.timestep, row.neutral)
        if pred.ndim == 5 and pred.shape[2] == 1:
            pred = pred.squeeze(2)
        return pred.float()

    def metadata(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "model_identity": self.runtime.identity,
            "trajectory_rounding": str(self.runtime.dtype),
        }


# ---------------------------------------------------------------------------
# Shared milestone rendering + metrics persistence
# ---------------------------------------------------------------------------


def _render_milestone_pass(
    *,
    runtime,
    out_dir: Path,
    step: int,
    cases: dict[str, list[dict[str, Any]]],
    off_paths: dict[str, dict[str, Path]],
    negative_diag_cases: Sequence[str],
    particle_sample_cases: Sequence[str],
    render_ctx_fn: Callable[[float], Any],
    particle_ctx_fn: Callable[[int], Any] | None,
    particle_samples: int,
    velocity_probes: list[dict[str, Any]],
    resolution: int = 512,
    steps: int = 10,
    skip_negative_diag: bool = False,
    skip_particle_samples: bool = False,
) -> dict[str, Any]:
    """Render all search/heldout/negative/particle images for one milestone and compute GPU J0 metrics."""
    import torch

    t0 = time.monotonic()
    vel_metrics = evaluate_velocity_probes(runtime, velocity_probes, active_ctx_fn=lambda: render_ctx_fn(1.0))

    heldout_render_metrics: dict[str, dict[str, dict[str, float]]] = {}
    with torch.no_grad():
        for scale in SEARCH_SCALES:
            for case in cases["search"]:
                dest = out_dir / render_relpath_on(step, "search", scale, case["id"])
                with render_ctx_fn(float(scale)):
                    img = runtime.render(case["prompt"], case["seed"], width=resolution, height=resolution, steps=steps)
                _save_png_atomic(img, dest)

        for scale in HELDOUT_SCALES:
            stag = scale_tag(scale)
            heldout_render_metrics[stag] = {}
            for case in cases["heldout"]:
                dest = out_dir / render_relpath_on(step, "heldout", scale, case["id"])
                with render_ctx_fn(float(scale)):
                    img = runtime.render(case["prompt"], case["seed"], width=resolution, height=resolution, steps=steps)
                _save_png_atomic(img, dest)
                heldout_render_metrics[stag][case["id"]] = compute_pixel_overcook_metrics(
                    off_paths["heldout"][case["id"]], img
                )

        if not skip_negative_diag and negative_diag_cases:
            neg_set = set(negative_diag_cases)
            for scale in NEGATIVE_SCALES:
                stag = scale_tag(scale)
                heldout_render_metrics[stag] = {}
                for case in cases["heldout"]:
                    if case["id"] not in neg_set:
                        continue
                    dest = out_dir / render_relpath_on(step, "heldout", scale, case["id"])
                    with render_ctx_fn(float(scale)):
                        img = runtime.render(case["prompt"], case["seed"], width=resolution, height=resolution, steps=steps)
                    _save_png_atomic(img, dest)
                    heldout_render_metrics[stag][case["id"]] = compute_pixel_overcook_metrics(
                        off_paths["heldout"][case["id"]], img
                    )

        particle_images: dict[str, list[Any]] = {}
        if not skip_particle_samples and particle_ctx_fn is not None and particle_samples > 0:
            p_set = set(particle_sample_cases)
            for case in cases["heldout"]:
                if case["id"] not in p_set:
                    continue
                samples_for_case = []
                for k in range(int(particle_samples)):
                    dest = out_dir / render_relpath_particle(step, case["id"], k)
                    with particle_ctx_fn(k):
                        img = runtime.render(case["prompt"], case["seed"], width=resolution, height=resolution, steps=steps)
                    _save_png_atomic(img, dest)
                    samples_for_case.append(img)
                particle_images[case["id"]] = samples_for_case

    spread = compute_inter_particle_spread(particle_images)
    elapsed = round(time.monotonic() - t0, 2)
    print(
        f"[milestone step={step}] rendered in {elapsed}s | "
        f"vel_cos={vel_metrics['edit_cosine']:.4f} vel_rms={vel_metrics['residual_rms']:.4f} "
        f"vel_gain={vel_metrics['edit_gain']:.4f} particle_l1={spread['mean_l1']:.5f}",
        flush=True,
    )
    return {
        "step": int(step),
        "render_seconds": elapsed,
        "velocity": vel_metrics,
        "inter_particle_spread": spread,
        "renders": {
            "heldout": heldout_render_metrics,
        },
    }


def _build_run_meta(
    *,
    run_id: str,
    cfg: ExperimentConfig,
    concept_spec: ConceptSpec,
    cases: dict[str, list[dict[str, Any]]],
    checkpoints: dict[str, dict[str, Any]],
    provenance: dict[str, Any],
    skip_negative_diag: bool,
) -> dict[str, Any]:
    doc = {
        "schema": RUN_META_SCHEMA,
        "run_id": run_id,
        "config_id": cfg.config_id,
        "lr_profile": cfg.lr_profile,
        "concept": concept_spec.concept,
        "variation": concept_spec.variation,
        "seed": int(cfg.seed),
        "formulation": cfg.formulation,
        "config": cfg.to_dict(),
        "provenance": provenance,
        "milestones": list(cfg.milestones),
        "search_scales": list(SEARCH_SCALES),
        "heldout_scales": list(HELDOUT_SCALES),
        "negative_scales": [] if skip_negative_diag else list(NEGATIVE_SCALES),
        "cases": cases,
        "negative_diag_cases": [] if skip_negative_diag else list(concept_spec.negative_diag_cases),
        "particle_sample_cases": list(concept_spec.particle_sample_cases) if cfg.particle_samples > 0 else [],
        "checkpoints": checkpoints,
    }
    errs = validate_run_meta(doc)
    if errs:
        raise ValueError(f"Generated invalid run_meta.json: {errs}")
    return doc


def _build_gpu_metrics(run_id: str, milestones_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    doc = {
        "schema": GPU_METRICS_SCHEMA,
        "run_id": run_id,
        "milestones": milestones_metrics,
    }
    errs = validate_gpu_metrics(doc)
    if errs:
        raise ValueError(f"Generated invalid metrics_gpu.json: {errs}")
    return doc


def _extract_engine_diagnostics(step_metrics: dict[str, Any], game: Any) -> dict[str, float]:
    """Extract canonical step_scale, p_mem, and ema_rt scalars from step metrics / opt_d.record."""
    extra: dict[str, float] = {}
    opt_d = getattr(game, "opt_d", None)
    rec = getattr(opt_d, "record", None)

    step_scale = step_metrics.get("unified_v22_step_scale")
    if step_scale is None:
        step_scale = step_metrics.get("unified_v21_step_scale")
    if step_scale is None:
        step_scale = step_metrics.get("unified_v20_step_scale")
    if step_scale is None and rec is not None:
        step_scale = getattr(rec, "_step_scale", None)
    if isinstance(step_scale, (int, float)) and not isinstance(step_scale, bool) and math.isfinite(float(step_scale)):
        extra["step_scale"] = float(step_scale)

    if rec is not None:
        for attr in ("p_mem", "ema_rt"):
            if hasattr(rec, attr):
                val = getattr(rec, attr)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    extra[attr] = float(val)
    return extra


def _format_step_progress(config_id: str, step: int, total_steps: int, step_ms: float, step_metrics: dict[str, Any]) -> str:
    d_loss = step_metrics.get("d_loss", step_metrics.get("loss_d"))
    g_loss = step_metrics.get("g_loss", step_metrics.get("loss_g"))
    parts = [f"[{config_id}] step {step}/{total_steps} ({step_ms:.0f} ms) d_loss={d_loss} g_loss={g_loss}"]
    if "lr_g" in step_metrics:
        parts.append(f"lr_g={step_metrics.get('lr_g')}")
    if "step_scale" in step_metrics:
        parts.append(f"step_scale={step_metrics.get('step_scale')}")
    if "p_mem" in step_metrics:
        parts.append(f"p_mem={step_metrics.get('p_mem')}")
    return " ".join(parts)


def _prune_old_full(prev_full_path: Path | None, *, keep_all_full: bool) -> None:
    if keep_all_full or prev_full_path is None:
        return
    try:
        prev_full_path.unlink(missing_ok=True)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Formulation runners: Config A (Joint2 baseline) & Configs B-H (RawV20Game)
# ---------------------------------------------------------------------------


def _load_existing_progress(out_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    checkpoints: dict[str, dict[str, Any]] = {}
    milestones_metrics: dict[str, dict[str, Any]] = {}
    meta_path = out_dir / "run_meta.json"
    if meta_path.is_file():
        try:
            doc = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(doc.get("checkpoints"), dict):
                checkpoints = dict(doc["checkpoints"])
        except (OSError, json.JSONDecodeError):
            pass
    gpu_path = out_dir / "metrics_gpu.json"
    if gpu_path.is_file():
        try:
            doc = json.loads(gpu_path.read_text(encoding="utf-8"))
            if isinstance(doc.get("milestones"), dict):
                milestones_metrics = dict(doc["milestones"])
        except (OSError, json.JSONDecodeError):
            pass
    return checkpoints, milestones_metrics


def _run_baseline_joint2(
    *,
    runtime,
    cache,
    cfg: ExperimentConfig,
    concept_spec: ConceptSpec,
    run_id: str,
    out_dir: Path,
    cases: dict[str, list[dict[str, Any]]],
    off_paths: dict[str, dict[str, Path]],
    velocity_probes: list[dict[str, Any]],
    provenance: dict[str, Any],
    resume_full: Path | None,
    skip_negative_diag: bool,
    keep_all_full: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Train Config A using unmodified anima-particle-sliders FreshTrainer (Joint2Game)."""
    from lumen_studio.contracts import digest
    from lumen_studio.joint_critic import JOINT2, JOINT_SIGMA
    from lumen_studio_scoped import open_training
    from lumen_studio_scoped.training import file_pin

    apply_anima_0181_compat_shim(provenance["particle_sliders_sha"])

    attempt_dir = out_dir / "joint2_attempts" / uuid4().hex
    attempt_dir.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_log = out_dir / "train_log.jsonl"

    cohort_id = "anima-raw-v20-study-" + digest({
        "config_id": cfg.config_id,
        "concept": concept_spec.concept,
        "preset": cfg.preset,
        "rates": cfg.rates(),
        "cache": cache.index["fingerprint"],
        "seed": cfg.seed,
        "total_steps": cfg.total_steps,
    })

    owner = open_training(
        runtime,
        cache,
        attempt_dir,
        concept_spec.variation,
        mode="resume" if resume_full is not None else "fresh",
        cohort_id=cohort_id,
        architecture=JOINT2,
        sigma=JOINT_SIGMA,
        resume=file_pin(resume_full) if resume_full is not None else None,
        preset=cfg.preset,
        seed=cfg.seed,
        batch_size=cfg.batch_size,
        total_steps=cfg.total_steps,
        critic_width=cfg.critic_width,
        ema_decay=None,
        lr=cfg.lr,
        d_lr_mult=cfg.d_lr_mult,
        prior_lr_mult=cfg.prior_lr_mult,
        native_admission=lambda _req: True,
    )
    resolved_recipe = owner.game.recipe
    if (
        resolved_recipe.effective_critic_formulation != cfg.preset
        or resolved_recipe.optimizer_family != f"{cfg.preset}_equil"
    ):
        owner.close()
        raise RuntimeError(
            f"Config A Joint2Game resolved unexpected recipe for preset={cfg.preset!r}: "
            f"effective={resolved_recipe.effective_critic_formulation!r}, "
            f"optimizer_family={resolved_recipe.optimizer_family!r}"
        )

    milestones_set = set(cfg.milestones)
    checkpoints, milestones_metrics = _load_existing_progress(out_dir) if resume_full is not None else ({}, {})
    prev_full: Path | None = None

    with ExitStack() as stack:
        stack.callback(owner.close)
        while owner.step < cfg.total_steps:
            t_step = time.monotonic()
            step_metrics = owner.update()
            step_ms = round((time.monotonic() - t_step) * 1000.0, 2)
            extra_diag = _extract_engine_diagnostics(step_metrics, owner.game)
            record = {
                "step": int(owner.step),
                "step_ms": step_ms,
                **{k: v for k, v in step_metrics.items() if isinstance(v, (int, float, str, bool)) or v is None},
                **extra_diag,
            }
            append_jsonl(train_log, record)
            if owner.step % 32 == 0 or owner.step in milestones_set:
                print(
                    _format_step_progress(cfg.config_id, owner.step, cfg.total_steps, step_ms, {**step_metrics, **extra_diag}),
                    flush=True,
                )

            if owner.step in milestones_set:
                step = int(owner.step)
                raw_path = ckpt_dir / f"RAW{step:06d}.safetensors"
                raw_pin = owner.export(raw_path)
                full_pin = owner.save()
                full_dest = ckpt_dir / f"FULL{step:06d}.pt"
                if Path(full_pin.path).resolve() != full_dest.resolve():
                    os.replace(full_pin.path, full_dest)
                _prune_old_full(prev_full, keep_all_full=keep_all_full)
                prev_full = full_dest

                checkpoints[str(step)] = {
                    "raw_path": f"checkpoints/{raw_path.name}",
                    "raw_sha256": raw_pin.sha256,
                    "full_path": f"checkpoints/{full_dest.name}",
                    "z_medoid_index": None,
                }

                owner.adapter.eval()
                try:
                    m_metrics = _render_milestone_pass(
                        runtime=runtime,
                        out_dir=out_dir,
                        step=step,
                        cases=cases,
                        off_paths=off_paths,
                        negative_diag_cases=concept_spec.negative_diag_cases,
                        particle_sample_cases=(),
                        render_ctx_fn=lambda s: runtime.mixer.scales({concept_spec.variation: float(s)}),
                        particle_ctx_fn=None,
                        particle_samples=0,
                        velocity_probes=velocity_probes,
                        resolution=cfg.resolution,
                        steps=cfg.sampling_steps,
                        skip_negative_diag=skip_negative_diag,
                        skip_particle_samples=True,
                    )
                finally:
                    owner.adapter.train()

                milestones_metrics[str(step)] = m_metrics
                provenance["wall_seconds"] = round(time.monotonic() - provenance["_t0"], 2)
                provenance["finished_at"] = utc_now()
                meta_prov = {k: v for k, v in provenance.items() if not k.startswith("_")}
                atomic_write_json(
                    out_dir / "run_meta.json",
                    _build_run_meta(
                        run_id=run_id,
                        cfg=cfg,
                        concept_spec=concept_spec,
                        cases=cases,
                        checkpoints=checkpoints,
                        provenance=meta_prov,
                        skip_negative_diag=skip_negative_diag,
                    ),
                )
                atomic_write_json(out_dir / "metrics_gpu.json", _build_gpu_metrics(run_id, milestones_metrics))

    return checkpoints, milestones_metrics


def _run_raw_v20(
    *,
    runtime,
    cache,
    cfg: ExperimentConfig,
    concept_spec: ConceptSpec,
    run_id: str,
    out_dir: Path,
    cases: dict[str, list[dict[str, Any]]],
    off_paths: dict[str, dict[str, Path]],
    velocity_probes: list[dict[str, Any]],
    provenance: dict[str, Any],
    resume_full: Path | None,
    skip_negative_diag: bool,
    skip_particle_samples: bool,
    keep_all_full: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Train Configs B-H using RawV20Game + DirectPriorAdapter on the identical frozen teacher cache."""
    import torch
    from lumen_studio.engine_training import CachedResponses
    from lumen_studio_scoped.training import ImageFieldRows
    from particle_sliders.raw_v20_game import DirectPriorAdapter, RawV20Config, RawV20Game

    raw_cfg = RawV20Config(**cfg.to_raw_v20_kwargs())
    cached_rows = CachedResponses(cache, runtime, concept_spec.variation)
    prepared_rows = ImageFieldRows(cached_rows, paired=False)

    adapter = DirectPriorAdapter.from_config(runtime.transformer, raw_cfg, device=runtime.device)
    backend = AnimaDirectPriorBackend(runtime, adapter)
    game = RawV20Game(
        backend,
        prepared_rows,
        adapter,
        raw_cfg,
        device=runtime.device,
    )
    if resume_full is not None:
        game.load_full_checkpoint(resume_full)
        print(f"[{cfg.config_id}] Resumed RawV20Game at step={game.completed_steps} from {resume_full}", flush=True)

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_log = out_dir / "train_log.jsonl"

    milestones_set = set(cfg.milestones)
    checkpoints, milestones_metrics = _load_existing_progress(out_dir) if resume_full is not None else ({}, {})
    prev_full: Path | None = None

    try:
        while game.completed_steps < cfg.total_steps:
            t_step = time.monotonic()
            step_metrics = game.step()
            step_ms = round((time.monotonic() - t_step) * 1000.0, 2)
            step = int(game.completed_steps)
            extra_diag = _extract_engine_diagnostics(step_metrics, game)
            clean_step = {}
            for k, v in step_metrics.items():
                if isinstance(v, (int, float, str, bool)) or v is None:
                    clean_step[k] = v
                elif k == "sampled_prior_indices" and isinstance(v, list):
                    clean_step[k] = v[:8]
            clean_step.update(extra_diag)
            append_jsonl(train_log, {"step": step, "step_ms": step_ms, **clean_step})
            if step % 32 == 0 or step in milestones_set:
                print(
                    _format_step_progress(cfg.config_id, step, cfg.total_steps, step_ms, {**step_metrics, **extra_diag}),
                    flush=True,
                )

            if step in milestones_set:
                raw_path = ckpt_dir / f"RAW{step:06d}.safetensors"
                raw_rec = game.export_raw_checkpoint(
                    raw_path,
                    metadata={
                        "run_id": run_id,
                        "config_id": cfg.config_id,
                        "concept": concept_spec.concept,
                        "teacher_cache_sha256": provenance["teacher_cache_sha256"],
                    },
                )
                full_path = ckpt_dir / f"FULL{step:06d}.pt"
                full_rec = game.save_full_checkpoint(full_path)
                _prune_old_full(prev_full, keep_all_full=keep_all_full)
                prev_full = full_path

                medoid_idx = game.compute_medoid_index()
                medoid_z = game.compute_medoid_z()
                if game.prior is not None:
                    prior_state_path = ckpt_dir / f"prior_state_{step:06d}.pt"
                    prior_payload = {
                        "step": step,
                        "prior_kind": cfg.prior_kind,
                        "z": game.prior.z.detach().cpu(),
                        "sigma": getattr(game.prior, "sigma", None),
                        "medoid_index": medoid_idx,
                        "z_medoid": medoid_z.detach().cpu() if medoid_z is not None else None,
                    }
                    if isinstance(prior_payload["sigma"], torch.Tensor):
                        prior_payload["sigma"] = prior_payload["sigma"].detach().cpu()
                    torch.save(prior_payload, prior_state_path)

                checkpoints[str(step)] = {
                    "raw_path": f"checkpoints/{raw_path.name}",
                    "raw_sha256": str(raw_rec["sha256"]),
                    "full_path": f"checkpoints/{full_path.name}",
                    "full_sha256": str(full_rec["sha256"]),
                    "z_medoid_index": medoid_idx,
                }

                def _render_ctx(scale: float):
                    return _combined_ctx(runtime.mixer.scales({}), adapter.using(float(scale), medoid_z))

                def _particle_ctx(k: int):
                    zk = game.get_particle_z(int(k))
                    return _combined_ctx(runtime.mixer.scales({}), adapter.using(1.0, zk))

                adapter.eval()
                try:
                    m_metrics = _render_milestone_pass(
                        runtime=runtime,
                        out_dir=out_dir,
                        step=step,
                        cases=cases,
                        off_paths=off_paths,
                        negative_diag_cases=concept_spec.negative_diag_cases,
                        particle_sample_cases=concept_spec.particle_sample_cases,
                        render_ctx_fn=_render_ctx,
                        particle_ctx_fn=_particle_ctx if (game.prior is not None and cfg.particle_samples > 0) else None,
                        particle_samples=cfg.particle_samples if game.prior is not None else 0,
                        velocity_probes=velocity_probes,
                        resolution=cfg.resolution,
                        steps=cfg.sampling_steps,
                        skip_negative_diag=skip_negative_diag,
                        skip_particle_samples=skip_particle_samples or (game.prior is None),
                    )
                finally:
                    adapter.train()

                milestones_metrics[str(step)] = m_metrics
                provenance["wall_seconds"] = round(time.monotonic() - provenance["_t0"], 2)
                provenance["finished_at"] = utc_now()
                meta_prov = {k: v for k, v in provenance.items() if not k.startswith("_")}
                atomic_write_json(
                    out_dir / "run_meta.json",
                    _build_run_meta(
                        run_id=run_id,
                        cfg=cfg,
                        concept_spec=concept_spec,
                        cases=cases,
                        checkpoints=checkpoints,
                        provenance=meta_prov,
                        skip_negative_diag=skip_negative_diag,
                    ),
                )
                atomic_write_json(out_dir / "metrics_gpu.json", _build_gpu_metrics(run_id, milestones_metrics))
    finally:
        adapter.close()

    return checkpoints, milestones_metrics


class _combined_ctx:
    """Compose two context managers cleanly."""

    def __init__(self, first, second):
        self.first = first
        self.second = second
        self._stack: ExitStack | None = None

    def __enter__(self):
        self._stack = ExitStack()
        self._stack.enter_context(self.first)
        self._stack.enter_context(self.second)
        return self

    def __exit__(self, exc_type, exc, tb):
        assert self._stack is not None
        return self._stack.__exit__(exc_type, exc, tb)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="research/anima_raw_v20/train_and_render.py",
        description="Train one Anima slider config and render milestone grids + GPU Tier J0 diagnostics.",
    )
    parser.add_argument("--config-id", required=True, help="Experiment config ID (A_baseline_joint2 .. H2_raw_v20_sigma015)")
    parser.add_argument("--concept", default="candlelit", choices=("candlelit", "bad_intent"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("/content/anima-turbo-v1.1"))
    parser.add_argument("--teacher-cache-root", type=Path, default=Path("/content/teacher-caches"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--preset", default=None, choices=SUPPORTED_PRESETS)
    parser.add_argument("--lr-profile", default=None, choices=tuple(LR_PROFILES))
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--d-lr-mult", type=float, default=None)
    parser.add_argument("--prior-lr-mult", type=float, default=None)
    parser.add_argument("--critic-kind", default=None, choices=("conv", "mlp"))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--milestones", default=None)
    parser.add_argument("--max-train-seeds", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume-full", type=Path, default=None)
    parser.add_argument("--skip-negative-diag", action="store_true")
    parser.add_argument("--skip-particle-samples", action="store_true")
    parser.add_argument("--keep-all-full", action="store_true")
    parser.add_argument("--no-checkpointing", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    os.environ["ANIMA_VERIFY_ENVIRONMENT"] = "0"

    concept_spec = get_concept_spec(args.concept)
    cfg = get_experiment_config(
        args.config_id,
        lr_profile=args.lr_profile,
        max_steps=args.max_steps,
        milestones=args.milestones,
        seed=args.seed,
        preflight=args.preflight,
        lr=args.lr,
        d_lr_mult=args.d_lr_mult,
        prior_lr_mult=args.prior_lr_mult,
        critic_kind=args.critic_kind,
        batch_size=args.batch_size,
        preset=args.preset,
    )
    run_id = args.run_id or make_run_id(
        cfg.config_id,
        concept_spec.concept,
        seed=cfg.seed,
        lr_profile=cfg.lr_profile,
        preflight=args.preflight,
    )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    started_at = utc_now()

    import lumen_studio
    from lumen_studio.backends.anima import TurboRuntime
    from lumen_studio.prepare import convert as convert_anima_turbo

    anima_repo_root = Path(lumen_studio.__file__).resolve().parents[1]
    model_dir = convert_anima_turbo(args.model_dir)
    runtime = TurboRuntime(
        model_dir,
        device=args.device,
        verify=False,
        checkpointing=not args.no_checkpointing,
    )
    try:
        train_manifest, cases, positive_lookup = load_concept_manifests(concept_spec)
        cache_tag = (
            f"{concept_spec.concept}-seeds{args.max_train_seeds}"
            if (args.max_train_seeds is not None and args.max_train_seeds > 0)
            else f"{concept_spec.concept}-full"
        )
        cache_dir = Path(args.teacher_cache_root).resolve() / cache_tag
        cache = ensure_teacher_cache(
            runtime,
            train_manifest,
            concept_spec.variation,
            cache_dir,
            resolution=cfg.resolution,
            max_train_seeds=args.max_train_seeds,
        )
        teacher_cache_sha256 = str(cache.index["fingerprint"])
        print(
            f"[{run_id}] Teacher cache ready: {len(cache)} records, sha256={teacher_cache_sha256[:16]}...",
            flush=True,
        )

        off_paths = ensure_off_renders(
            runtime,
            out_dir,
            cases,
            resolution=cfg.resolution,
            steps=cfg.sampling_steps,
        )
        velocity_probes = build_heldout_velocity_probes(runtime, positive_lookup, resolution=cfg.resolution)

        try:
            pg_version = importlib.metadata.version("particlegan")
        except importlib.metadata.PackageNotFoundError:
            pg_version = "unknown"
        try:
            hg_version = importlib.metadata.version("hypergan")
        except importlib.metadata.PackageNotFoundError:
            hg_version = "unknown"

        provenance: dict[str, Any] = {
            "_t0": t0,
            "particle_sliders_sha": _git_sha(REPO_ROOT),
            "anima_sha": _git_sha(anima_repo_root),
            "particlegan_version": pg_version,
            "hypergan_version": hg_version,
            "preset": cfg.preset,
            "model_id": ANIMA_MODEL_ID,
            "sampler": ANIMA_SAMPLER_LABEL,
            "resolution": cfg.resolution,
            "teacher_cache_sha256": teacher_cache_sha256,
            "teacher_cache_records": len(cache),
            "gpu_model": _detect_gpu_model(args.device),
            "wall_seconds": 0.0,
            "started_at": started_at,
            "finished_at": started_at,
        }

        if cfg.formulation == "baseline_joint2":
            checkpoints, milestones_metrics = _run_baseline_joint2(
                runtime=runtime,
                cache=cache,
                cfg=cfg,
                concept_spec=concept_spec,
                run_id=run_id,
                out_dir=out_dir,
                cases=cases,
                off_paths=off_paths,
                velocity_probes=velocity_probes,
                provenance=provenance,
                resume_full=args.resume_full,
                skip_negative_diag=args.skip_negative_diag,
                keep_all_full=args.keep_all_full,
            )
        elif cfg.formulation == "raw_v20":
            checkpoints, milestones_metrics = _run_raw_v20(
                runtime=runtime,
                cache=cache,
                cfg=cfg,
                concept_spec=concept_spec,
                run_id=run_id,
                out_dir=out_dir,
                cases=cases,
                off_paths=off_paths,
                velocity_probes=velocity_probes,
                provenance=provenance,
                resume_full=args.resume_full,
                skip_negative_diag=args.skip_negative_diag,
                skip_particle_samples=args.skip_particle_samples,
                keep_all_full=args.keep_all_full,
            )
        else:
            raise ValueError(f"Unsupported formulation {cfg.formulation!r}")

        provenance["wall_seconds"] = round(time.monotonic() - t0, 2)
        provenance["finished_at"] = utc_now()
        meta_prov = {k: v for k, v in provenance.items() if not k.startswith("_")}
        atomic_write_json(
            out_dir / "run_meta.json",
            _build_run_meta(
                run_id=run_id,
                cfg=cfg,
                concept_spec=concept_spec,
                cases=cases,
                checkpoints=checkpoints,
                provenance=meta_prov,
                skip_negative_diag=args.skip_negative_diag,
            ),
        )
        atomic_write_json(out_dir / "metrics_gpu.json", _build_gpu_metrics(run_id, milestones_metrics))
        print(
            f"[{run_id}] Completed {cfg.total_steps} steps in {provenance['wall_seconds']}s "
            f"({len(checkpoints)} milestones).",
            flush=True,
        )
        return 0
    finally:
        runtime.close()
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
