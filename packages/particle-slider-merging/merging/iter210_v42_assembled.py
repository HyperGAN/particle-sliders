#!/usr/bin/env python3
"""iter210_v42_assembled: Full 224-branch real-Anima Procedure v4.2 validation & N=10 battery.

Modes:
  - ``v42_core``    : N=2 (moonlit + dusk + killed negative controls), N=3 (moonlit + dusk +
                      candlelit), and end-to-end strength rescaling (x0.5 / x1.5) on held + audit.
  - ``n10_battery`` : N=10 across every 32-branch range (0-31..192-223 hardest): base v4.2 vs
                      worst-first repair, scaled FP8 vs unscaled FP8 control, triple crossings,
                      incremental merge-in, audit draws, repair-cap sweep, shift/scale stress.
  - ``full``        : ``v42_core`` + ``n10_battery`` + failure-case diagnostic ranking.
  - ``smoke``       : Fast CPU-only synthetic mini-branch run exercising every stage end-to-end.

Example (Colab GPU, all 224 branches):
    python3 packages/particle-slider-merging/merging/iter210_v42_assembled.py \\
        --mode full --device cuda:0 --branch-ranges all \\
        --out packages/particle-slider-merging/results/iter210_v42_anima_real.json

Example (CPU-only smoke test):
    CUDA_VISIBLE_DEVICES="" python3 packages/particle-slider-merging/merging/iter210_v42_assembled.py \\
        --mode smoke --synthetic-activations --mini-branches 8 --device cpu \\
        --out /tmp/iter210_smoke.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gc
import importlib
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import types
from typing import Any, Callable, Mapping, Sequence

import torch

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from merging.c15 import (  # noqa: E402
    ANIMA_BRANCH_NAMES,
    ANIMA_BRANCH_RANGES,
    ANIMA_NUM_BRANCHES,
    ANIMA_RANGE_SIZE,
    CANARY_SLIDER,
    DEFAULT_N2_SLIDERS,
    DEFAULT_N3_SLIDERS,
    DEFAULT_N10_SLIDERS,
    HARDEST_RANGE_LABEL,
    ActivationCaptureConfig,
    ActivationStore,
    AnimaRoutedBranch,
    BranchMergeOutput,
    SliderRecord,
    activation_shard_path,
    aggregate_branch_metrics,
    assert_finite_json,
    atomic_write_json,
    collect_anima_activations,
    default_cache_dir,
    eval_global_mirage_refit,
    eval_naive_weight_average,
    eval_plain_ls_control,
    evaluate_merged_branch_on_x,
    expand_branch_indices,
    fit_single_branch_v42,
    load_slider_set,
    make_budget_ladder,
    make_synthetic_anima_bundle,
    parse_branch_ranges,
    quantize_dequantize_branch_fp8,
    range_label,
    run_worst_first_repair,
    unfold_compact_branch_to_sources,
)


# ---------------------------------------------------------------------------
# Runtime & provenance helpers
# ---------------------------------------------------------------------------


def _git_sha(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _gpu_name(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        return str(torch.cuda.get_device_name(idx))
    return "cpu"


def _init_cuda_peak_stats(device: torch.device) -> None:
    """Safely initialize the CUDA caching allocator before resetting peak VRAM stats.

    PyTorch 2.14+cu130 raises ``RuntimeError: Invalid device argument`` if
    ``torch.cuda.reset_peak_memory_stats(device)`` runs before the allocator is initialized.
    """
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device)
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_initialized():
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
    return 0.0


def _clear_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def _default_model_dir(cache_dir: Path) -> Path:
    local_converted = Path("/nvme/dev/hypergan/anima-qualification-1211/model")
    if (local_converted / "modular_model_index.json").exists():
        return local_converted
    if Path("/content").is_dir():
        return Path("/content/anima-turbo-v1.1")
    return cache_dir / "anima-turbo-v1.1"


# ---------------------------------------------------------------------------
# Candidate pluggability & configuration
# ---------------------------------------------------------------------------


CANDIDATE_ALIASES: dict[str, str] = {
    "v4.2": "v42",
    "v42": "v42",
    "iter210": "v42",
    "iter211": "iter211",
    "iter212": "iter212",
    "iter213": "iter213_combined",
    "iter213_combined": "iter213_combined",
    "iter214": "iter214",
    "iter214_v43_guarded": "iter214",
    "v43_guarded": "iter214",
    "v43": "iter215",
    "v4.3": "iter215",
    "iter215": "iter215",
    "iter215_v43_champion": "iter215",
    "v43_champion": "iter215",
}

CANDIDATE_DEFAULTS: dict[str, dict[str, Any]] = {
    "v42": {
        "iteration": "iter210",
        "procedure": "v4.2",
        "candidate_id": "v4.2",
        "method": "v4.2_anchored_ridge",
        "fit_branch_spec": None,
        "fp8_roundtrip_spec": None,
        "repair_metric_spec": None,
        "hypothesis": (
            "Procedure v4.2 (block-union + attention-mass clustering + Taylor hidden pruning + "
            "per-source Wd SVD + target-energy-normalized anchored ridge/TSVD + scalar alpha + "
            "worst-first repair + scaled FP8) preserves all 224 Anima branches including Dusk canary "
            "and N=10 hardest range 192-223."
        ),
        "default_verdict": "BASELINE",
    },
    "iter211": {
        "iteration": "iter211",
        "procedure": "v4.2+iter211",
        "candidate_id": "iter211",
        "method": "iter211_minimax_ridge_cv",
        "fit_branch_spec": "merging.iter211_minimax_ridge_cv:fit_branch_iter211",
        "fp8_roundtrip_spec": None,
        "repair_metric_spec": None,
        "hypothesis": (
            "Iter211 minimax per-slider target weighting + held-out ridge CV raises base N=10 branch "
            "floor and cuts worst-first exact_union repair overhead across all 224 Anima branches."
        ),
        "default_verdict": "REFINE",
    },
    "iter212": {
        "iteration": "iter212",
        "procedure": "v4.2+iter212",
        "candidate_id": "iter212",
        "method": "iter212_fp8_refit_and_group_scale",
        "fit_branch_spec": None,
        "fp8_roundtrip_spec": "merging.iter212_fp8_refit_and_group_scale:roundtrip_branch_iter212",
        "repair_metric_spec": None,
        "hypothesis": (
            "Iter212 post-quantization W_u anchored-ridge refit + group-scaled FP8 closes the "
            "scaled-FP8 drop on hardest Anima branches while staying near ~0.30x FP32 storage."
        ),
        "default_verdict": "REFINE",
    },
    "iter213_combined": {
        "iteration": "iter213",
        "procedure": "v4.2+iter213_combined",
        "candidate_id": "iter213_combined",
        "method": "iter213_combined_minimax_cv_fp8_refit",
        "fit_branch_spec": "merging.iter211_minimax_ridge_cv:fit_branch_iter211",
        "fp8_roundtrip_spec": "merging.iter212_fp8_refit_and_group_scale:roundtrip_branch_iter212",
        "repair_metric_spec": None,
        "hypothesis": (
            "Iter213 combines iter211 minimax ridge-CV branch fitting with iter212 post-quantization "
            "FP8 refit + group scaling across all 224 Anima branches."
        ),
        "default_verdict": "REFINE",
    },
    "iter214": {
        "iteration": "iter214",
        "procedure": "v4.3-guarded",
        "candidate_id": "iter214",
        "method": "iter214_v43_guarded",
        "fit_branch_spec": "merging.iter214_v43_guarded:fit_branch_iter214",
        "fp8_roundtrip_spec": "merging.iter214_v43_guarded:roundtrip_branch_iter214",
        "repair_metric_spec": "merging.iter214_v43_guarded:fp8_guarded_repair_score",
        "hypothesis": (
            "Iter214 (v4.3-guarded) combines N>=4 minimax ridge-CV + small-N conservative ridge "
            "fallback, 100% leak-free train-set FP8 mode gate (per_row vs group_32 vs post-quant "
            "refit), and FP8-guarded worst-first repair to preserve N=2/N=3 FP8 & audit while "
            "eliminating N=10 FP8-fragile compact outliers."
        ),
        "default_verdict": "REFINE",
    },
    "iter215": {
        "iteration": "iter215",
        "procedure": "v4.3",
        "candidate_id": "iter215",
        "method": "iter215_v43_champion",
        "fit_branch_spec": "merging.iter215_v43_champion:fit_branch_iter215",
        "fp8_roundtrip_spec": "merging.iter215_v43_champion:roundtrip_branch_iter215",
        "repair_metric_spec": "merging.iter215_v43_champion:fp8_guarded_repair_score_iter215",
        "hypothesis": (
            "Iter215 (Procedure v4.3 Champion) delegates N<=3 strictly to exact v4.2 + per_row "
            "scaled FP8 (0.0000 regression on N=2/N=3/rescaling/standalone triples) while applying "
            "N>=4 minimax ridge-CV + 3-way leak-free FP8 gate + exact full-space OOF+jitter "
            "FP8-guarded worst-first repair to eliminate FP8-fragile compact outliers (like b123) "
            "and achieve strict all-gates Pareto dominance over v4.2."
        ),
        "default_verdict": "REFINE",
    },
}


def _import_callable(spec: str) -> Callable[..., Any]:
    if ":" not in spec:
        raise ValueError(f"Callable spec must be 'module.path:attr_name', got {spec!r}")
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name.strip())
    fn = getattr(mod, attr_name.strip())
    if not callable(fn):
        raise TypeError(f"Resolved object {spec!r} is not callable")
    return fn


def _round_floats(obj: Any, ndigits: int = 6) -> Any:
    """Recursively round floats to ``ndigits`` decimals to keep 224-branch JSON compact (<220 KB)."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return round(obj, ndigits) if math.isfinite(obj) else obj
    if isinstance(obj, list):
        return [_round_floats(item, ndigits) for item in obj]
    if isinstance(obj, dict):
        return {k: _round_floats(v, ndigits) for k, v in obj.items()}
    return obj


@dataclass
class BatteryConfig:
    mode: str = "full"  # v42_core | n10_battery | full | smoke
    candidate: str = "v42"  # v42 | iter211 | iter212 | iter213_combined | iter214 | iter215
    iteration_id: str | None = None
    hypothesis: str | None = None
    verdict: str | None = None
    fit_branch_spec: str | None = None
    fp8_roundtrip_spec: str | None = None
    repair_metric_spec: str | None = None
    fp8_group_size: int = 32
    fp8_repair_floor: float = 0.955
    branch_ranges_spec: str = "all"
    device: str = "auto"
    weight_variant: str = "unit_alpha"
    cache_dir: Path | None = None
    model_dir: Path | None = None
    activation_dir: Path | None = None
    reuse_activations_dir: Path | None = None
    train_rows: int = 2048
    held_rows: int = 1024
    audit_rows: int = 1024
    width: int = 512
    height: int = 512
    synthetic_activations: bool = False
    mini_branches: int = 8
    synthetic_seed: int = 210
    floor_target: float = 0.98
    anchor_weight: float = 1.0
    ridge: float = 1e-3
    tsvd_rtol: float = 1e-4
    fp8_mode: str = "per_row"
    incremental_steps: int = 4
    repair_cap_fractions: tuple[float, ...] = (0.0, 0.10, 0.25, 0.50, 1.0)
    require_v42_package: bool = False
    skip_killed_controls: bool = False
    full_per_branch: bool = False
    n10_sliders: tuple[str, ...] = DEFAULT_N10_SLIDERS
    fit_branch_fn: Callable[..., Any] | None = field(default=None, repr=False)
    fp8_roundtrip_fn: Callable[..., Any] | None = field(default=None, repr=False)
    repair_metric_fn: Callable[..., Any] | None = field(default=None, repr=False)


def _resolve_candidate_hooks(
    cfg: BatteryConfig,
) -> tuple[
    Callable[..., Any] | None,
    Callable[..., Any] | None,
    Callable[..., Any] | None,
    dict[str, Any],
]:
    raw_cand = str(cfg.candidate or "v42").strip()
    cand_key = CANDIDATE_ALIASES.get(raw_cand.lower(), raw_cand)
    if cand_key not in CANDIDATE_DEFAULTS:
        raise ValueError(
            f"Unknown --candidate {cfg.candidate!r}; choose from {sorted(CANDIDATE_DEFAULTS)}"
        )
    spec = CANDIDATE_DEFAULTS[cand_key]
    fit_spec = cfg.fit_branch_spec if cfg.fit_branch_spec is not None else spec["fit_branch_spec"]
    fp8_spec = cfg.fp8_roundtrip_spec if cfg.fp8_roundtrip_spec is not None else spec["fp8_roundtrip_spec"]
    rep_spec = cfg.repair_metric_spec if cfg.repair_metric_spec is not None else spec.get("repair_metric_spec")

    fit_fn = cfg.fit_branch_fn if cfg.fit_branch_fn is not None else (_import_callable(fit_spec) if fit_spec else None)
    fp8_fn = (
        cfg.fp8_roundtrip_fn
        if cfg.fp8_roundtrip_fn is not None
        else (_import_callable(fp8_spec) if fp8_spec else None)
    )
    rep_fn = (
        cfg.repair_metric_fn
        if cfg.repair_metric_fn is not None
        else (_import_callable(rep_spec) if rep_spec else None)
    )
    meta = {
        "candidate_key": cand_key,
        "iteration": cfg.iteration_id if cfg.iteration_id else spec["iteration"],
        "procedure": spec["procedure"],
        "candidate_id": spec["candidate_id"],
        "method": spec["method"],
        "hypothesis": cfg.hypothesis if cfg.hypothesis else spec["hypothesis"],
        "verdict": cfg.verdict if cfg.verdict else spec["default_verdict"],
        "fit_branch_hook": (
            getattr(fit_fn, "__module__", "") + ":" + getattr(fit_fn, "__name__", repr(fit_fn))
            if fit_fn is not None
            else "default:fit_branch_v42_from_x"
        ),
        "fp8_roundtrip_hook": (
            getattr(fp8_fn, "__module__", "") + ":" + getattr(fp8_fn, "__name__", repr(fp8_fn))
            if fp8_fn is not None
            else "default:quantize_dequantize_branch_fp8"
        ),
        "repair_metric_hook": (
            getattr(rep_fn, "__module__", "") + ":" + getattr(rep_fn, "__name__", repr(rep_fn))
            if rep_fn is not None
            else "default:fp32_worst_score"
        ),
    }
    return fit_fn, fp8_fn, rep_fn, meta


def _resolve_reuse_dirs(cfg: BatteryConfig) -> tuple[Path, Path, bool]:
    """Resolve ``(cache_dir, activation_dir, reuse_existing)`` supporting ``--reuse-activations-dir``."""
    default_subname = f"activations_r{cfg.train_rows}_h{cfg.held_rows}_a{cfg.audit_rows}_{cfg.width}x{cfg.height}"
    if cfg.reuse_activations_dir is None:
        cache_dir = cfg.cache_dir if cfg.cache_dir is not None else default_cache_dir()
        act_dir = cfg.activation_dir if cfg.activation_dir is not None else (cache_dir / default_subname)
        return cache_dir, act_dir, False

    reuse_root = cfg.reuse_activations_dir.expanduser().resolve()
    if (reuse_root / "manifest.json").exists():
        cache_dir = cfg.cache_dir if cfg.cache_dir is not None else reuse_root.parent
        return cache_dir, reuse_root, True

    cache_dir = cfg.cache_dir if cfg.cache_dir is not None else reuse_root
    if cfg.activation_dir is not None:
        return cache_dir, cfg.activation_dir, True

    expected = reuse_root / default_subname
    if (expected / "manifest.json").exists():
        return cache_dir, expected, True

    for cand_manifest in sorted(reuse_root.glob("activations_*/manifest.json")):
        cand_dir = cand_manifest.parent
        if all(
            activation_shard_path(cand_dir, split, lo, hi).exists()
            for split in ("train", "held", "audit")
            for lo, hi in ANIMA_BRANCH_RANGES
        ):
            return cache_dir, cand_dir, True

    return cache_dir, expected, True


def _repaired_count(report: Mapping[str, Any]) -> int:
    val = report.get("repaired_branches", 0)
    if isinstance(val, (list, tuple, set)):
        return len(val)
    return int(val)


def _lean_overall(agg_overall: Mapping[str, Any]) -> dict[str, Any]:
    """Lean overall summary preserving nested ensemble_retention + flat metrics (omits 10-slider per-branch dumps)."""
    ens = agg_overall["ensemble_retention"]
    out: dict[str, Any] = {
        "branch_count": int(agg_overall["branch_count"]),
        "ensemble_retention": {
            "mean": round(float(ens["mean"]), 6),
            "min": round(float(ens["min"]), 6),
            "p05": round(float(ens["p05"]), 6),
        },
        "per_slider_mean": round(float(agg_overall["per_slider_mean"]), 6),
        "per_slider_min": round(float(agg_overall["per_slider_min"]), 6),
        "min_combined_branch_retention": round(float(agg_overall["min_combined_branch_retention"]), 6),
        "branches_below_0_98_combined": int(agg_overall["branches_below_0_98_combined"]),
        "branches_below_0_90_combined": int(agg_overall["branches_below_0_90_combined"]),
        "size_vs_single": round(float(agg_overall["size_vs_single"]), 6),
        "size_vs_summed_singles": round(float(agg_overall["size_vs_summed_singles"]), 6),
    }
    if "dusk_canary" in agg_overall:
        out["dusk_canary"] = {
            "mean": round(float(agg_overall["dusk_canary"]["mean"]), 6),
            "min": round(float(agg_overall["dusk_canary"]["min"]), 6),
        }
    return out


def _compact_agg(
    agg: Mapping[str, Any],
    *,
    keep_per_range: bool = False,
    lean: bool = False,
    lean_hardest: bool | None = None,
) -> dict[str, Any]:
    ov = _lean_overall(agg["overall"]) if lean else agg["overall"]
    hr = agg.get("hardest_range")
    use_lean_hr = lean if lean_hardest is None else lean_hardest
    out: dict[str, Any] = {
        "overall": ov,
        "hardest_range": (_lean_overall(hr) if (use_lean_hr and isinstance(hr, Mapping)) else hr),
    }
    if keep_per_range and "per_range" in agg:
        out["per_range"] = agg["per_range"]
    return out


def _compact_repair_report(report: Mapping[str, Any], *, full: bool = False) -> dict[str, Any]:
    out = dict(report)
    out["repaired_branches"] = _repaired_count(report)
    max_trace = 8
    if not full and isinstance(out.get("trace"), list) and len(out["trace"]) > max_trace:
        out["trace_total_steps"] = len(out["trace"])
        out["trace"] = out["trace"][:max_trace]
    return out


# ---------------------------------------------------------------------------
# Core chunked fitting & evaluation helpers (memory-bounded across 224 branches)
# ---------------------------------------------------------------------------


def _load_branch_sources(
    records: Sequence[SliderRecord],
    branch_idx: int,
    device: torch.device,
) -> tuple[list[AnimaRoutedBranch], list[torch.Tensor]]:
    branches = [rec.load_branch(branch_idx, device=device) for rec in records]
    clouds = [rec.particles.to(device=device, dtype=torch.float32) for rec in records]
    return branches, clouds


def _fit_all_branches_initial(
    records: Sequence[SliderRecord],
    strengths: Sequence[float],
    branch_indices: Sequence[int],
    store: ActivationStore,
    ladder: Any,
    device: torch.device,
    cfg: BatteryConfig,
    *,
    rung_index: int = 0,
    fit_branch_fn: Callable[..., Any] | None = None,
) -> list[BranchMergeOutput]:
    """Fit all requested branches at ``ladder.rungs[rung_index]``, offloading each to CPU."""
    rung = ladder.rungs[rung_index]
    outputs: list[BranchMergeOutput] = []
    # Process in range-aligned chunks so only one activation shard stays in RAM at a time
    chunk = max(1, store.range_size)
    for start in range(0, len(branch_indices), chunk):
        sub_indices = branch_indices[start : start + chunk]
        if len(branch_indices) >= 32:
            print(
                f"[iter210]   fitting N={len(records)} rung={rung.name} "
                f"branches {sub_indices[0]}-{sub_indices[-1]} ({start + len(sub_indices)}/{len(branch_indices)})",
                flush=True,
            )
        # Batch-load the chunk from safetensors (one open per slider per 32-branch range!)
        loaded_maps = [rec.load_branches(sub_indices, device="cpu") for rec in records]
        clouds_dev = [rec.particles.to(device=device, dtype=torch.float32) for rec in records]
        for b_idx in sub_indices:
            sources = [bmap[b_idx].to(device=device) for bmap in loaded_maps]
            x_tr = store.get("train", b_idx, device=device, dtype=torch.float32)
            x_he = store.get("held", b_idx, device=device, dtype=torch.float32)
            b_name = ANIMA_BRANCH_NAMES[b_idx] if b_idx < len(ANIMA_BRANCH_NAMES) else f"branch_{b_idx}"
            out = fit_single_branch_v42(
                sources,
                clouds_dev,
                strengths,
                x_tr,
                x_he,
                rung.budget,
                branch_idx=b_idx,
                branch_name=b_name,
                rung_name=rung.name,
                exact_union=bool(rung.exact_union),
                anchor_weight=cfg.anchor_weight,
                ridge=cfg.ridge,
                tsvd_rtol=cfg.tsvd_rtol,
                require_v42_package=cfg.require_v42_package,
                fit_branch_fn=fit_branch_fn,
            ).to_cpu()
            outputs.append(out)
            del sources, x_tr, x_he
        del loaded_maps, clouds_dev
        _clear_cuda(device)
    return outputs


def _make_cached_refit_fn(
    records: Sequence[SliderRecord],
    strengths: Sequence[float],
    branch_indices: Sequence[int],
    store: ActivationStore,
    device: torch.device,
    cfg: BatteryConfig,
    cache: dict[tuple[int, str], BranchMergeOutput],
    *,
    fit_branch_fn: Callable[..., Any] | None = None,
):
    """Build a memoized ``refit_pos_fn(pos, rung)`` so repair-cap sweeps reuse exact refits."""

    def _refit(pos: int, rung: Any) -> BranchMergeOutput:
        key = (pos, str(rung.name))
        if key in cache:
            return cache[key]
        b_idx = branch_indices[pos]
        sources, clouds = _load_branch_sources(records, b_idx, device)
        x_tr = store.get("train", b_idx, device=device, dtype=torch.float32)
        x_he = store.get("held", b_idx, device=device, dtype=torch.float32)
        b_name = ANIMA_BRANCH_NAMES[b_idx] if b_idx < len(ANIMA_BRANCH_NAMES) else f"branch_{b_idx}"
        out = fit_single_branch_v42(
            sources,
            clouds,
            strengths,
            x_tr,
            x_he,
            rung.budget,
            branch_idx=b_idx,
            branch_name=b_name,
            rung_name=rung.name,
            exact_union=bool(rung.exact_union),
            anchor_weight=cfg.anchor_weight,
            ridge=cfg.ridge,
            tsvd_rtol=cfg.tsvd_rtol,
            require_v42_package=cfg.require_v42_package,
            fit_branch_fn=fit_branch_fn,
        ).to_cpu()
        del sources, clouds, x_tr, x_he
        _clear_cuda(device)
        cache[key] = out
        return out

    return _refit


def _normalize_cached_fp8_entry(
    rebuilt: Any,
    hook_meta: Any,
    orig_branch: torch.nn.Module,
    orig_codebook: torch.Tensor,
    group_size: int,
) -> tuple[Any, torch.Tensor, dict[str, Any]]:
    """Normalize a quantized ``(rebuilt_branch, meta)`` pair for CPU reuse in ``fp8_branch_cache``."""
    meta_dict = dict(hook_meta) if isinstance(hook_meta, Mapping) else {}
    cb_out = meta_dict.pop("codebook", None)
    if cb_out is None:
        attached = getattr(rebuilt, "_codebook", None)
        cb_out = attached.detach().clone() if torch.is_tensor(attached) else orig_codebook.detach().clone()
    cb_cpu = cb_out.detach().to(device="cpu", dtype=orig_codebook.dtype)
    rebuilt_cpu = rebuilt.to(device="cpu").requires_grad_(False).eval()

    default_fp32 = sum(t.numel() * 4 for t in orig_branch.state_dict().values()) + orig_codebook.numel() * 4
    fp32_bytes = int(
        meta_dict.get("fp32_bytes")
        or meta_dict.get("fp32_total_bytes")
        or meta_dict.get("raw_fp32_bytes")
        or meta_dict.get("total_fp32_bytes")
        or default_fp32
    )
    fp8_bytes: int | None = None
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
        fp8_bytes = sum(t.numel() for t in orig_branch.state_dict().values()) + orig_codebook.numel()

    comp_ratio = meta_dict.get("compression_ratio")
    if not isinstance(comp_ratio, (int, float)) or not math.isfinite(float(comp_ratio)) or float(comp_ratio) <= 0.0:
        comp_ratio = float(fp8_bytes) / max(1, fp32_bytes)
    else:
        comp_ratio = float(comp_ratio)

    selected_mode = meta_dict.get("selected_fp8_mode") or meta_dict.get("mode") or f"group_{group_size}"
    qmeta: dict[str, Any] = {
        "scaled": True,
        "mode": str(selected_mode),
        "group_size": int(meta_dict.get("group_size", group_size)),
        "fp32_bytes": int(fp32_bytes),
        "fp8_bytes": int(fp8_bytes),
        "fp8_total_bytes": int(fp8_bytes),
        "compression_vs_fp32": comp_ratio,
        "compression_ratio": comp_ratio,
        "used_v42_package": True,
        "used_custom_fp8_hook": True,
    }
    if meta_dict.get("selected_fp8_mode") is not None:
        qmeta["selected_fp8_mode"] = str(meta_dict["selected_fp8_mode"])
    return rebuilt_cpu, cb_cpu, qmeta


def _extract_cached_fp8_pair(
    ret: Any,
    local_cache: Mapping[str, Any],
    branch_arg: Any,
    key: tuple[int, str],
) -> tuple[Any, Any] | None:
    """Extract an optional ``(rebuilt_branch, meta_dict)`` exposed by ``fp8_guarded_repair_score``."""
    if isinstance(ret, tuple) and len(ret) >= 2:
        if len(ret) >= 3 and isinstance(ret[1], torch.nn.Module):
            return ret[1], ret[2]
        if isinstance(ret[1], tuple) and len(ret[1]) == 2 and isinstance(ret[1][0], torch.nn.Module):
            return ret[1][0], ret[1][1]
    for candidate in (
        local_cache.get("result"),
        local_cache.get(key),
        *(local_cache.values()),
    ):
        if isinstance(candidate, tuple) and len(candidate) == 2 and isinstance(candidate[0], torch.nn.Module):
            return candidate[0], candidate[1]
    for attr in ("_fp8_cached", "_iter214_fp8_cached", "fp8_cached"):
        candidate = getattr(branch_arg, attr, None)
        if isinstance(candidate, tuple) and len(candidate) == 2 and isinstance(candidate[0], torch.nn.Module):
            return candidate[0], candidate[1]
    return None


def _make_fp8_guarded_metric_fn(
    records: Sequence[SliderRecord],
    strengths: Sequence[float],
    store: ActivationStore,
    ladder: Any,
    device: torch.device,
    cfg: BatteryConfig,
    repair_metric_fn: Callable[..., Any],
    score_cache: dict[tuple[int, str], float],
    fp8_rung_cache: dict[tuple[int, str], tuple[Any, torch.Tensor, dict[str, Any]]],
) -> Callable[[BranchMergeOutput], float]:
    """Build memoized leak-free ``x_train`` FP8-guarded repair scorer caching quantized branches by ``(branch_idx, rung)``."""
    try:
        sig_params = inspect.signature(repair_metric_fn).parameters
    except (TypeError, ValueError):
        sig_params = {}
    top_rung_name = str(ladder.rungs[-1].name)

    def _metric(out: BranchMergeOutput) -> float:
        key = (int(out.branch_idx), str(out.rung_name))
        if key in score_cache:
            return score_cache[key]

        fp32_score = float(out.worst_score)
        # Only invoke leak-free train FP8 check when FP32 passes floor_target on non-top rungs
        if fp32_score < cfg.floor_target or out.exact_union or str(out.rung_name) == top_rung_name:
            score_cache[key] = fp32_score
            return fp32_score

        sources, clouds = _load_branch_sources(records, out.branch_idx, device)
        x_tr = store.get("train", out.branch_idx, device=device, dtype=torch.float32)
        eff_weights = [float(s) * src.source_gain for s, src in zip(strengths, sources, strict=True)]
        out.merged_branch.to(device=device)
        cb_dev = out.codebook.to(device=device, dtype=torch.float32)
        raw_res = out.raw_result
        orig_raw_cb = getattr(raw_res, "codebook", None) if raw_res is not None else None
        if raw_res is not None:
            raw_res.codebook = cb_dev
            branch_arg: Any = raw_res
        else:
            branch_arg = types.SimpleNamespace(
                branch=out.merged_branch,
                codebook=cb_dev,
                worst_score=out.worst_score,
                ensemble_retention=out.ensemble_retention,
                min_block_retention=out.min_block_retention,
                rung_name=out.rung_name,
                exact_union=out.exact_union,
            )

        local_cache: dict[str, Any] = {}
        call_kwargs: dict[str, Any] = {
            "clouds": clouds,
            "weights": eff_weights,
            "codebook": cb_dev,
            "group_size": int(cfg.fp8_group_size),
            "fp8_floor": float(cfg.fp8_repair_floor),
            "fp32_floor": float(cfg.floor_target),
        }
        if "config" in sig_params:
            try:
                from particle_slider_merging import v42 as _v42_mod  # type: ignore[import-not-found]

                call_kwargs["config"] = _v42_mod.V42Config(
                    anchor_weight=cfg.anchor_weight,
                    ridge=cfg.ridge,
                    tsvd_rtol=cfg.tsvd_rtol,
                )
            except ImportError:
                pass
        if "fp8_cache" in sig_params:
            call_kwargs["fp8_cache"] = local_cache
        elif "cache" in sig_params:
            call_kwargs["cache"] = local_cache
        elif "out_cache" in sig_params:
            call_kwargs["out_cache"] = local_cache
        elif "return_quantized" in sig_params:
            call_kwargs["return_quantized"] = True

        try:
            with torch.no_grad():
                ret = repair_metric_fn(branch_arg, sources, x_tr, **call_kwargs)
            score = float(ret[0]) if isinstance(ret, tuple) else float(ret)
            cached_pair = _extract_cached_fp8_pair(ret, local_cache, branch_arg, key)
            if cached_pair is not None:
                fp8_rung_cache[key] = _normalize_cached_fp8_entry(
                    cached_pair[0],
                    cached_pair[1],
                    out.merged_branch,
                    out.codebook,
                    cfg.fp8_group_size,
                )
        finally:
            out.merged_branch.to("cpu")
            if raw_res is not None:
                raw_res.codebook = orig_raw_cb
            del sources, clouds, x_tr, cb_dev
            _clear_cuda(device)

        score_cache[key] = score
        return score

    return _metric


def _run_repair_maybe_guarded(
    initial_outputs: Sequence[BranchMergeOutput],
    refit_pos_fn: Callable[[int, Any], BranchMergeOutput],
    *,
    ladder: Any,
    floor_target: float = 0.98,
    repair_cap: int | None = None,
    max_repair_steps: int | None = None,
    max_size_vs_summed: float | None = None,
    metric_fn: Callable[[BranchMergeOutput], float] | None = None,
) -> tuple[list[BranchMergeOutput], dict[str, Any]]:
    """Run worst-first repair, delegating verbatim to ``run_worst_first_repair`` when ``metric_fn is None``."""
    if metric_fn is None:
        return run_worst_first_repair(
            initial_outputs,
            refit_pos_fn,
            ladder=ladder,
            floor_target=floor_target,
            repair_cap=repair_cap,
            max_repair_steps=max_repair_steps,
            max_size_vs_summed=max_size_vs_summed,
        )

    outputs = list(initial_outputs)
    if outputs and outputs[0].raw_result is not None:
        try:
            from particle_slider_merging import repair  # type: ignore[import-not-found]
        except ImportError:
            repair = None
        if repair is not None:
            raw_list = [o.raw_result for o in outputs]
            raw_to_out: dict[int, BranchMergeOutput] = {id(o.raw_result): o for o in outputs}

            def _raw_refit(pos: int, rung: Any) -> Any:
                new_out = refit_pos_fn(pos, rung)
                raw_to_out[id(new_out.raw_result)] = new_out
                return new_out.raw_result

            report = repair.worst_first_repair(
                raw_list,
                _raw_refit,
                ladder=ladder,
                floor_target=floor_target,
                repair_cap=repair_cap,
                max_repair_steps=max_repair_steps,
                max_size_vs_summed=max_size_vs_summed,
                metric_fn=lambda raw_res: float(metric_fn(raw_to_out[id(raw_res)])),
            )
            final_outputs = [raw_to_out[id(raw_res)] for raw_res in report.results]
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

    # Fallback greedy worst-first loop matching particle_slider_merging.repair semantics
    rungs = list(ladder.rungs)
    rung_indices = [0] * len(outputs)
    repaired_set: set[int] = set()
    trace: list[dict[str, Any]] = []
    initial_scores = [float(metric_fn(o)) for o in outputs]
    total_summed = sum(o.summed_singles_params for o in outputs)
    steps_taken = 0
    step_limit = max_repair_steps if max_repair_steps is not None else len(outputs) * len(rungs)

    while steps_taken < step_limit:
        candidates: list[tuple[float, int]] = []
        for pos, o in enumerate(outputs):
            if rung_indices[pos] + 1 >= len(rungs):
                continue
            sc = float(metric_fn(o))
            if sc < floor_target:
                candidates.append((sc, pos))
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0])
        chosen_pos: int | None = None
        chosen_score = math.inf
        for sc, pos in candidates:
            if repair_cap is not None and pos not in repaired_set and len(repaired_set) >= repair_cap:
                continue
            chosen_pos = pos
            chosen_score = sc
            break
        if chosen_pos is None:
            break

        next_rung_idx = rung_indices[chosen_pos] + 1
        rung = rungs[next_rung_idx]
        prev = outputs[chosen_pos]
        cand = refit_pos_fn(chosen_pos, rung)
        cand_score = float(metric_fn(cand))

        if max_size_vs_summed is not None and total_summed > 0:
            new_total_params = sum(o.merged_params for o in outputs) - prev.merged_params + cand.merged_params
            if (new_total_params / total_summed) > max_size_vs_summed:
                rung_indices[chosen_pos] = len(rungs) - 1
                continue

        rung_indices[chosen_pos] = next_rung_idx
        repaired_set.add(chosen_pos)
        accepted = cand_score >= chosen_score - 1e-12 or bool(rung.exact_union)
        if accepted:
            outputs[chosen_pos] = cand
        steps_taken += 1
        trace.append(
            {
                "step": steps_taken,
                "position": chosen_pos,
                "branch_idx": cand.branch_idx,
                "branch_name": cand.branch_name,
                "from_rung": prev.rung_name,
                "to_rung": rung.name,
                "score_before": chosen_score,
                "score_after": cand_score,
                "delta_params": (cand.merged_params - prev.merged_params) if accepted else 0,
                "accepted": accepted,
            }
        )

    final_scores = [float(metric_fn(o)) for o in outputs]
    rung_counts: dict[str, int] = {r.name: 0 for r in rungs}
    for o in outputs:
        rung_counts[o.rung_name] = rung_counts.get(o.rung_name, 0) + 1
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


def _seed_fp8_branch_cache(
    outputs: Sequence[BranchMergeOutput],
    fp8_rung_cache: Mapping[tuple[int, str], tuple[Any, torch.Tensor, dict[str, Any]]],
) -> tuple[dict[int, tuple[Any, torch.Tensor, dict[str, Any]]], int]:
    """Transfer winning ``(branch_idx, final_rung)`` cached FP8 branches into ``fp8_branch_cache``."""
    seeded: dict[int, tuple[Any, torch.Tensor, dict[str, Any]]] = {}
    for out in outputs:
        entry = fp8_rung_cache.get((int(out.branch_idx), str(out.rung_name)))
        if entry is not None:
            seeded[int(out.branch_idx)] = entry
    return seeded, len(seeded)


def _aggregate_outputs(
    outputs: Sequence[BranchMergeOutput],
    records: Sequence[SliderRecord],
    store: ActivationStore,
) -> dict[str, Any]:
    rows = [o.to_branch_row(range_size=store.range_size, num_branches_total=store.num_branches) for o in outputs]
    cb_params = max(int(o.codebook.numel()) for o in outputs) if outputs else 0
    cloud_params = int(records[0].particles.numel()) if records else 0
    return aggregate_branch_metrics(
        rows,
        [r.slider_id for r in records],
        range_size=store.range_size,
        num_branches_total=store.num_branches,
        codebook_params=cb_params,
        single_cloud_params=cloud_params,
    )


@torch.no_grad()
def _evaluate_outputs_on_split(
    outputs: Sequence[BranchMergeOutput],
    records: Sequence[SliderRecord],
    base_strengths: Sequence[float],
    store: ActivationStore,
    split: str,
    device: torch.device,
    *,
    rescale_multipliers: Sequence[float] | None = None,
    alpha_scale: float = 1.0,
    x_scale: float = 1.0,
    x_shift: float = 0.0,
    fp8_mode: str | None = None,
    fp8_scaled: bool = True,
    fp8_roundtrip_fn: Callable[..., Any] | None = None,
    fp8_group_size: int = 32,
    cfg: BatteryConfig | None = None,
    fp8_branch_cache: dict[int, tuple[Any, torch.Tensor, dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate a list of fitted branch outputs on any split, with optional rescaling/FP8/shift-scale."""
    rows: list[dict[str, Any]] = []
    total_fp32_bytes = 0
    total_fp8_bytes = 0
    observed_fp8_mode = fp8_mode
    used_custom_fp8_hook = False
    observed_group_size: int | None = None
    selected_mode_counts: dict[str, int] = {}
    cache_hits = 0
    chunk = max(1, store.range_size)

    for start in range(0, len(outputs), chunk):
        sub_outs = outputs[start : start + chunk]
        sub_indices = [o.branch_idx for o in sub_outs]
        loaded_maps = [rec.load_branches(sub_indices, device="cpu") for rec in records]
        clouds_dev = [rec.particles.to(device=device, dtype=torch.float32) for rec in records]

        for out in sub_outs:
            b_idx = out.branch_idx
            sources = [bmap[b_idx].to(device=device) for bmap in loaded_maps]
            x = store.get(split, b_idx, device=device, dtype=torch.float32)
            if x_scale != 1.0 or x_shift != 0.0:
                x_std = x.std(dim=0, keepdim=True).clamp_min(1e-6)
                x = float(x_scale) * x + float(x_shift) * x_std

            cached_hit = False
            qmeta: dict[str, Any] | None = None
            if fp8_mode is not None and fp8_scaled and fp8_branch_cache is not None and b_idx in fp8_branch_cache:
                c_branch, c_cb, qmeta = fp8_branch_cache[b_idx]
                branch_eval = c_branch.to(device=device)
                cb_eval = c_cb.to(device=device, dtype=torch.float32)
                cached_hit = True
                cache_hits += 1
            else:
                branch_eval = out.merged_branch.to(device=device)
                cb_eval = out.codebook.to(device=device, dtype=torch.float32)
                if fp8_mode is not None:
                    if fp8_scaled and fp8_roundtrip_fn is not None:
                        x_tr = store.get("train", b_idx, device=device, dtype=torch.float32)
                        eff_weights = [
                            float(s) * src.source_gain for s, src in zip(base_strengths, sources, strict=True)
                        ]
                        branch_eval, cb_eval, qmeta = quantize_dequantize_branch_fp8(
                            branch_eval,
                            cb_eval,
                            scaled=True,
                            mode=fp8_mode,
                            fp8_roundtrip_fn=fp8_roundtrip_fn,
                            sources=sources,
                            clouds=clouds_dev,
                            eff_weights=eff_weights,
                            x_train=x_tr,
                            group_size=fp8_group_size,
                            anchor_weight=(cfg.anchor_weight if cfg is not None else 1.0),
                            ridge=(cfg.ridge if cfg is not None else 1e-3),
                            tsvd_rtol=(cfg.tsvd_rtol if cfg is not None else 1e-4),
                        )
                        del x_tr
                    else:
                        branch_eval, cb_eval, qmeta = quantize_dequantize_branch_fp8(
                            branch_eval,
                            cb_eval,
                            scaled=fp8_scaled,
                            mode=fp8_mode,
                        )

            if qmeta is not None:
                total_fp32_bytes += int(qmeta["fp32_bytes"])
                total_fp8_bytes += int(qmeta.get("fp8_total_bytes", qmeta["fp8_bytes"]))
                observed_fp8_mode = str(qmeta.get("mode", observed_fp8_mode))
                used_custom_fp8_hook = used_custom_fp8_hook or bool(qmeta.get("used_custom_fp8_hook", False))
                if qmeta.get("group_size") is not None:
                    observed_group_size = int(qmeta["group_size"])
                sel_m = str(qmeta.get("selected_fp8_mode") or qmeta.get("mode") or fp8_mode)
                selected_mode_counts[sel_m] = selected_mode_counts.get(sel_m, 0) + 1

            ev = evaluate_merged_branch_on_x(
                branch_eval,
                cb_eval,
                sources,
                clouds_dev,
                base_strengths,
                x,
                rescale_multipliers=rescale_multipliers,
                alpha_scale=alpha_scale,
            )

            # Store/offload quantized branch to CPU cache when requested so audit reuses exact train-refit FP8
            if fp8_mode is not None and fp8_scaled and fp8_branch_cache is not None and qmeta is not None:
                branch_eval.to("cpu")
                cb_eval_cpu = cb_eval.to("cpu")
                if not cached_hit:
                    fp8_branch_cache[b_idx] = (branch_eval, cb_eval_cpu, qmeta)

            # Offload original output back to CPU (no-op if fp8 created a clone)
            out.merged_branch.to("cpu")
            out.codebook.to("cpu")

            base_row = out.to_branch_row(range_size=store.range_size, num_branches_total=store.num_branches)
            base_row["ensemble_retention"] = float(ev["ensemble_retention"])
            base_row["block_retentions"] = [float(v) for v in ev["block_retentions"]]
            base_row["min_block_retention"] = float(ev["min_block_retention"])
            base_row["worst_score"] = float(min(ev["ensemble_retention"], ev["min_block_retention"]))
            rows.append(base_row)
            del sources, x, branch_eval, cb_eval

        del loaded_maps, clouds_dev
        _clear_cuda(device)

    cb_params = max(int(o.codebook.numel()) for o in outputs) if outputs else 0
    cloud_params = int(records[0].particles.numel()) if records else 0
    agg = aggregate_branch_metrics(
        rows,
        [r.slider_id for r in records],
        range_size=store.range_size,
        num_branches_total=store.num_branches,
        codebook_params=cb_params,
        single_cloud_params=cloud_params,
    )
    storage_meta: dict[str, Any] = {}
    if fp8_mode is not None:
        comp_ratio = float(total_fp8_bytes) / max(1, total_fp32_bytes)
        storage_meta = {
            "scaled": bool(fp8_scaled),
            "mode": str(observed_fp8_mode),
            "total_fp32_bytes": int(total_fp32_bytes),
            "total_fp8_bytes": int(total_fp8_bytes),
            "fp8_total_bytes": int(total_fp8_bytes),
            "compression_vs_fp32": comp_ratio,
            "compression_ratio": comp_ratio,
            "used_custom_fp8_hook": bool(used_custom_fp8_hook),
        }
        if observed_group_size is not None:
            storage_meta["group_size"] = int(observed_group_size)
        if used_custom_fp8_hook and selected_mode_counts:
            storage_meta["selected_fp8_mode_counts"] = selected_mode_counts
        if fp8_branch_cache is not None:
            storage_meta["fp8_cache_hits"] = int(cache_hits)
    return agg, rows, storage_meta


# ---------------------------------------------------------------------------
# Negative controls suite (proving killed families collapse on real weights)
# ---------------------------------------------------------------------------


def _run_negative_controls(
    records: Sequence[SliderRecord],
    strengths: Sequence[float],
    branch_indices: Sequence[int],
    store: ActivationStore,
    compact_budget: Any,
    device: torch.device,
) -> dict[str, Any]:
    naive_rows: list[dict[str, Any]] = []
    mirage_rows: list[dict[str, Any]] = []
    plain_ls_rows: list[dict[str, Any]] = []
    plain_ls_exploded_count = 0
    chunk = max(1, store.range_size)

    for start in range(0, len(branch_indices), chunk):
        sub_indices = branch_indices[start : start + chunk]
        loaded_maps = [rec.load_branches(sub_indices, device="cpu") for rec in records]
        clouds_dev = [rec.particles.to(device=device, dtype=torch.float32) for rec in records]

        for b_idx in sub_indices:
            sources = [bmap[b_idx].to(device=device) for bmap in loaded_maps]
            x_tr = store.get("train", b_idx, device=device, dtype=torch.float32)
            x_he = store.get("held", b_idx, device=device, dtype=torch.float32)
            b_name = ANIMA_BRANCH_NAMES[b_idx] if b_idx < len(ANIMA_BRANCH_NAMES) else f"branch_{b_idx}"
            single_p = sources[0].param_count()
            summed_p = sum(s.param_count() for s in sources)

            nv = eval_naive_weight_average(sources, clouds_dev, strengths, x_he)
            naive_rows.append(
                {
                    "branch_idx": b_idx,
                    "branch_name": b_name,
                    "ensemble_retention": nv["ensemble_retention"],
                    "block_retentions": nv["block_retentions"],
                    "merged_params": single_p,
                    "single_params": single_p,
                    "summed_singles_params": summed_p,
                }
            )

            mr = eval_global_mirage_refit(sources, clouds_dev, strengths, x_tr, x_he, compact_budget)
            mirage_rows.append(
                {
                    "branch_idx": b_idx,
                    "branch_name": b_name,
                    "ensemble_retention": mr["ensemble_retention"],
                    "block_retentions": mr["block_retentions"],
                    "merged_params": single_p,
                    "single_params": single_p,
                    "summed_singles_params": summed_p,
                }
            )

            pls = eval_plain_ls_control(sources, clouds_dev, strengths, x_tr, x_he, compact_budget)
            if pls.get("exploded"):
                plain_ls_exploded_count += 1
            plain_ls_rows.append(
                {
                    "branch_idx": b_idx,
                    "branch_name": b_name,
                    "ensemble_retention": pls["ensemble_retention"],
                    "block_retentions": pls["block_retentions"],
                    "merged_params": single_p,
                    "single_params": single_p,
                    "summed_singles_params": summed_p,
                }
            )
            del sources, x_tr, x_he

        del loaded_maps, clouds_dev
        _clear_cuda(device)

    sids = [r.slider_id for r in records]
    cloud_p = int(records[0].particles.numel())
    naive_agg = aggregate_branch_metrics(
        naive_rows,
        sids,
        range_size=store.range_size,
        num_branches_total=store.num_branches,
        codebook_params=cloud_p,
        single_cloud_params=cloud_p,
    )
    mirage_agg = aggregate_branch_metrics(
        mirage_rows,
        sids,
        range_size=store.range_size,
        num_branches_total=store.num_branches,
        codebook_params=cloud_p,
        single_cloud_params=cloud_p,
    )
    plain_ls_agg = aggregate_branch_metrics(
        plain_ls_rows,
        sids,
        range_size=store.range_size,
        num_branches_total=store.num_branches,
        codebook_params=cloud_p,
        single_cloud_params=cloud_p,
    )
    return {
        "naive_weight_average": {
            "killed_family": True,
            **_compact_agg(naive_agg, lean=True),
        },
        "global_mirage_refit": {
            "killed_family": True,
            **_compact_agg(mirage_agg, lean=True),
        },
        "plain_unconditioned_ls": {
            "killed_family": True,
            "exploded_branch_count": plain_ls_exploded_count,
            **_compact_agg(plain_ls_agg, lean=True),
        },
    }


# ---------------------------------------------------------------------------
# Suite 1 & 2 & 3: v4.2 Core (N=2, N=3, Strength Rescaling, Controls)
# ---------------------------------------------------------------------------


def _flat_run_summary(agg_overall: Mapping[str, Any]) -> dict[str, Any]:
    """Build flat scalar summary dict compatible with ``merging/export_leaderboard.py``."""
    ens = agg_overall["ensemble_retention"]
    out: dict[str, Any] = {
        "ensemble_retention_mean": float(ens["mean"]),
        "ensemble_retention_min": float(ens["min"]),
        "min_branch_retention": float(agg_overall["min_combined_branch_retention"]),
        "p05_branch_retention": float(ens["p05"]),
        "block_contrib_min": float(agg_overall["per_slider_min"]),
        "block_contrib_mean": float(agg_overall["per_slider_mean"]),
        "branches_below_098": int(agg_overall["branches_below_0_98_combined"]),
        "branches_below_090": int(agg_overall["branches_below_0_90_combined"]),
        "size_vs_summed_singles": float(agg_overall["size_vs_summed_singles"]),
        "size_vs_single": float(agg_overall["size_vs_single"]),
        "branches_evaluated": int(agg_overall["branch_count"]),
    }
    if "dusk_canary" in agg_overall:
        out["dusk_canary"] = float(agg_overall["dusk_canary"]["mean"])
        out["dusk_canary_min"] = float(agg_overall["dusk_canary"]["min"])
    return out


def run_v42_core_suite(
    slider_map: Mapping[str, SliderRecord],
    branch_indices: Sequence[int],
    store: ActivationStore,
    device: torch.device,
    cfg: BatteryConfig,
    *,
    fit_branch_fn: Callable[..., Any] | None = None,
    fp8_roundtrip_fn: Callable[..., Any] | None = None,
    repair_metric_fn: Callable[..., Any] | None = None,
) -> tuple[dict[str, Any], list[BranchMergeOutput], list[BranchMergeOutput]]:
    """Run N=2 (moonlit+dusk), N=3 (moonlit+dusk+candlelit), negative controls, & strength rescaling."""
    print(f"[iter210] Stage v42_core: N=2 {DEFAULT_N2_SLIDERS} ({len(branch_indices)} branches)...", flush=True)
    # --- N=2: moonlit + dusk ---
    n2_recs = [slider_map[s] for s in DEFAULT_N2_SLIDERS]
    n2_strengths = [1.0, 1.0]
    n2_ladder = make_budget_ladder(
        2,
        rank=n2_recs[0].rank,
        hidden=n2_recs[0].branch_width,
        particles=n2_recs[0].num_particles,
    )
    n2_base = _fit_all_branches_initial(
        n2_recs, n2_strengths, branch_indices, store, n2_ladder, device, cfg, fit_branch_fn=fit_branch_fn
    )
    n2_cache: dict[tuple[int, str], BranchMergeOutput] = {(i, o.rung_name): o for i, o in enumerate(n2_base)}
    n2_refit_fn = _make_cached_refit_fn(
        n2_recs, n2_strengths, branch_indices, store, device, cfg, n2_cache, fit_branch_fn=fit_branch_fn
    )
    n2_score_cache: dict[tuple[int, str], float] = {}
    n2_fp8_rung_cache: dict[tuple[int, str], tuple[Any, torch.Tensor, dict[str, Any]]] = {}
    n2_metric_fn = (
        _make_fp8_guarded_metric_fn(
            n2_recs, n2_strengths, store, n2_ladder, device, cfg, repair_metric_fn, n2_score_cache, n2_fp8_rung_cache
        )
        if repair_metric_fn is not None
        else None
    )
    n2_repaired, n2_repair_report = _run_repair_maybe_guarded(
        n2_base,
        n2_refit_fn,
        ladder=n2_ladder,
        floor_target=cfg.floor_target,
        metric_fn=n2_metric_fn,
    )
    n2_fp8_cache, _ = _seed_fp8_branch_cache(n2_repaired, n2_fp8_rung_cache)
    n2_fp8_rung_cache.clear()
    n2_rep_agg = _aggregate_outputs(n2_repaired, n2_recs, store)
    n2_audit_agg, _, _ = _evaluate_outputs_on_split(n2_repaired, n2_recs, n2_strengths, store, "audit", device)
    n2_fp8_agg, _, n2_fp8_storage = _evaluate_outputs_on_split(
        n2_repaired,
        n2_recs,
        n2_strengths,
        store,
        "held",
        device,
        fp8_mode=cfg.fp8_mode,
        fp8_scaled=True,
        fp8_roundtrip_fn=fp8_roundtrip_fn,
        fp8_group_size=cfg.fp8_group_size,
        cfg=cfg,
        fp8_branch_cache=n2_fp8_cache if repair_metric_fn is not None else None,
    )
    n2_fp8_cache.clear()
    if cfg.skip_killed_controls:
        n2_unscaled_entry: dict[str, Any] = {"killed_family": True, "skipped": True}
        n2_controls: dict[str, Any] = {}
        n2_controls_flat: dict[str, Any] = {}
    else:
        n2_unscaled_fp8_agg, _, _ = _evaluate_outputs_on_split(
            n2_repaired, n2_recs, n2_strengths, store, "held", device, fp8_mode=cfg.fp8_mode, fp8_scaled=False
        )
        n2_unscaled_entry = {"killed_family": True, "overall": _lean_overall(n2_unscaled_fp8_agg["overall"])}
        n2_controls = _run_negative_controls(
            n2_recs, n2_strengths, branch_indices, store, n2_ladder.rungs[0].budget, device
        )
        n2_nv_ov = n2_controls["naive_weight_average"]["overall"]
        n2_mr_ov = n2_controls["global_mirage_refit"]["overall"]
        n2_controls_flat = {
            "naive_avg": _flat_run_summary(n2_nv_ov),
            "mirage": _flat_run_summary(n2_mr_ov),
        }

    n2_base_agg = _aggregate_outputs(n2_base, n2_recs, store)
    n2_section = {
        "sliders": list(DEFAULT_N2_SLIDERS),
        "v42": _flat_run_summary(n2_rep_agg["overall"]),
        "controls": n2_controls_flat,
        "base_v42": _compact_agg(n2_base_agg, keep_per_range=cfg.full_per_branch, lean=not cfg.full_per_branch),
        "repaired_v42": {
            **_compact_agg(n2_rep_agg, keep_per_range=cfg.full_per_branch),
            "repair_report": _compact_repair_report(n2_repair_report, full=cfg.full_per_branch),
        },
        "scaled_fp8": {"overall": _lean_overall(n2_fp8_agg["overall"]), "storage": n2_fp8_storage},
        "unscaled_fp8_control": n2_unscaled_entry,
        "audit_draws": _compact_agg(n2_audit_agg, lean=not cfg.full_per_branch),
        "negative_controls": n2_controls,
    }

    # --- N=3: moonlit + dusk + candlelit ---
    print(f"[iter210] Stage v42_core: N=3 {DEFAULT_N3_SLIDERS} ({len(branch_indices)} branches)...", flush=True)
    n3_recs = [slider_map[s] for s in DEFAULT_N3_SLIDERS]
    n3_strengths = [1.0, 1.0, 1.0]
    n3_ladder = make_budget_ladder(
        3,
        rank=n3_recs[0].rank,
        hidden=n3_recs[0].branch_width,
        particles=n3_recs[0].num_particles,
    )
    n3_base = _fit_all_branches_initial(
        n3_recs, n3_strengths, branch_indices, store, n3_ladder, device, cfg, fit_branch_fn=fit_branch_fn
    )
    n3_cache: dict[tuple[int, str], BranchMergeOutput] = {(i, o.rung_name): o for i, o in enumerate(n3_base)}
    n3_refit_fn = _make_cached_refit_fn(
        n3_recs, n3_strengths, branch_indices, store, device, cfg, n3_cache, fit_branch_fn=fit_branch_fn
    )
    n3_score_cache: dict[tuple[int, str], float] = {}
    n3_fp8_rung_cache: dict[tuple[int, str], tuple[Any, torch.Tensor, dict[str, Any]]] = {}
    n3_metric_fn = (
        _make_fp8_guarded_metric_fn(
            n3_recs, n3_strengths, store, n3_ladder, device, cfg, repair_metric_fn, n3_score_cache, n3_fp8_rung_cache
        )
        if repair_metric_fn is not None
        else None
    )
    n3_repaired, n3_repair_report = _run_repair_maybe_guarded(
        n3_base,
        n3_refit_fn,
        ladder=n3_ladder,
        floor_target=cfg.floor_target,
        metric_fn=n3_metric_fn,
    )
    n3_fp8_cache, _ = _seed_fp8_branch_cache(n3_repaired, n3_fp8_rung_cache)
    n3_fp8_rung_cache.clear()
    n3_rep_agg = _aggregate_outputs(n3_repaired, n3_recs, store)
    n3_audit_agg, _, _ = _evaluate_outputs_on_split(n3_repaired, n3_recs, n3_strengths, store, "audit", device)
    n3_fp8_agg, _, n3_fp8_storage = _evaluate_outputs_on_split(
        n3_repaired,
        n3_recs,
        n3_strengths,
        store,
        "held",
        device,
        fp8_mode=cfg.fp8_mode,
        fp8_scaled=True,
        fp8_roundtrip_fn=fp8_roundtrip_fn,
        fp8_group_size=cfg.fp8_group_size,
        cfg=cfg,
        fp8_branch_cache=n3_fp8_cache if repair_metric_fn is not None else None,
    )
    n3_fp8_cache.clear()

    n3_base_agg = _aggregate_outputs(n3_base, n3_recs, store)
    n3_section = {
        "sliders": list(DEFAULT_N3_SLIDERS),
        "v42": _flat_run_summary(n3_rep_agg["overall"]),
        "base_v42": _compact_agg(n3_base_agg, keep_per_range=cfg.full_per_branch, lean=not cfg.full_per_branch),
        "repaired_v42": {
            **_compact_agg(n3_rep_agg, keep_per_range=cfg.full_per_branch),
            "repair_report": _compact_repair_report(n3_repair_report, full=cfg.full_per_branch),
        },
        "scaled_fp8": {"overall": _lean_overall(n3_fp8_agg["overall"]), "storage": n3_fp8_storage},
        "audit_draws": _compact_agg(n3_audit_agg, lean=not cfg.full_per_branch),
    }

    # --- End-to-end per-slider strength rescaling (x0.5 / x1.5) on held + audit ---
    print("[iter210] Stage v42_core: end-to-end strength rescaling (x0.5 / x1.5)...", flush=True)
    rescaling: dict[str, Any] = {"n2": {}, "n3": {}}
    rs_ens_means: list[float] = []
    rs_mins: list[float] = []
    for label, vec in (("0.5_1.5", (0.5, 1.5)), ("1.5_0.5", (1.5, 0.5))):
        held_agg, _, _ = _evaluate_outputs_on_split(
            n2_repaired, n2_recs, n2_strengths, store, "held", device, rescale_multipliers=vec
        )
        audit_agg, _, _ = _evaluate_outputs_on_split(
            n2_repaired, n2_recs, n2_strengths, store, "audit", device, rescale_multipliers=vec
        )
        rescaling["n2"][label] = {
            "multipliers": list(vec),
            "held": _compact_agg(held_agg, lean=not cfg.full_per_branch),
            "audit": _compact_agg(audit_agg, lean=not cfg.full_per_branch),
        }
        rs_ens_means.extend(
            [held_agg["overall"]["ensemble_retention"]["mean"], audit_agg["overall"]["ensemble_retention"]["mean"]]
        )
        rs_mins.extend(
            [held_agg["overall"]["min_combined_branch_retention"], audit_agg["overall"]["min_combined_branch_retention"]]
        )

    for label, vec in (("0.5_1.5_1.0", (0.5, 1.5, 1.0)), ("1.5_0.5_1.5", (1.5, 0.5, 1.5))):
        held_agg, _, _ = _evaluate_outputs_on_split(
            n3_repaired, n3_recs, n3_strengths, store, "held", device, rescale_multipliers=vec
        )
        audit_agg, _, _ = _evaluate_outputs_on_split(
            n3_repaired, n3_recs, n3_strengths, store, "audit", device, rescale_multipliers=vec
        )
        rescaling["n3"][label] = {
            "multipliers": list(vec),
            "held": _compact_agg(held_agg, lean=not cfg.full_per_branch),
            "audit": _compact_agg(audit_agg, lean=not cfg.full_per_branch),
        }
        rs_ens_means.extend(
            [held_agg["overall"]["ensemble_retention"]["mean"], audit_agg["overall"]["ensemble_retention"]["mean"]]
        )
        rs_mins.extend(
            [held_agg["overall"]["min_combined_branch_retention"], audit_agg["overall"]["min_combined_branch_retention"]]
        )

    rescaling["min_retention"] = min(rs_mins)
    rescaling["mean_retention"] = sum(rs_ens_means) / len(rs_ens_means)

    return (
        {
            "n2_moonlit_dusk": n2_section,
            "n3_moonlit_dusk_candlelit": n3_section,
            "strength_rescaling": rescaling,
        },
        n2_repaired,
        n3_repaired,
    )


# ---------------------------------------------------------------------------
# Suite 4: Full N=10 Battery across EVERY branch range (incl. hardest 192-223)
# ---------------------------------------------------------------------------


def _run_triple_crossings(
    n10_repaired: Sequence[BranchMergeOutput],
    n10_recs: Sequence[SliderRecord],
    n10_strengths: Sequence[float],
    branch_indices: Sequence[int],
    store: ActivationStore,
    device: torch.device,
    cfg: BatteryConfig,
    *,
    fit_branch_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Test 3-slider active subsets inside the N=10 adapter + standalone opposing-sign 3-merges."""
    id_to_pos = {r.slider_id: i for i, r in enumerate(n10_recs)}
    n = len(n10_recs)

    # 1. In-adapter 3-slider active subsets (both same-sign and opposing-sign masks!)
    subset_specs = [
        ("moonlit_dusk_candlelit_pos", ("moonlit", "dusk", "candlelit"), (1.0, 1.0, 1.0)),
        ("moonlit_dusk_badintent_opposing", ("moonlit", "dusk", "bad-intent"), (1.0, -1.0, 1.0)),
        ("dusk_afterimage_finalform_opposing", ("dusk", "afterimage", "final-form"), (1.0, 1.0, -1.0)),
    ]
    in_adapter: dict[str, Any] = {}
    for name, triple, signs in subset_specs:
        if not all(s in id_to_pos for s in triple):
            continue
        mask = [0.0] * n
        for s, sign in zip(triple, signs, strict=True):
            mask[id_to_pos[s]] = float(sign)
        held_agg, _, _ = _evaluate_outputs_on_split(
            n10_repaired, n10_recs, n10_strengths, store, "held", device, rescale_multipliers=mask
        )
        audit_agg, _, _ = _evaluate_outputs_on_split(
            n10_repaired, n10_recs, n10_strengths, store, "audit", device, rescale_multipliers=mask
        )
        active_held = {s: held_agg["overall"]["block_contribution_retention"][s] for s in triple}
        active_audit = {s: audit_agg["overall"]["block_contribution_retention"][s] for s in triple}
        hr_held = held_agg.get("hardest_range")
        in_adapter[name] = {
            "triple": list(triple),
            "signs": list(signs),
            "held_ensemble_mean": held_agg["overall"]["ensemble_retention"]["mean"],
            "held_ensemble_min": held_agg["overall"]["ensemble_retention"]["min"],
            "held_active_min": min(v["min"] for v in active_held.values()),
            "held_active_sliders": active_held,
            "audit_ensemble_mean": audit_agg["overall"]["ensemble_retention"]["mean"],
            "audit_ensemble_min": audit_agg["overall"]["ensemble_retention"]["min"],
            "audit_active_min": min(v["min"] for v in active_audit.values()),
            "audit_active_sliders": active_audit,
            "hardest_range_held": (
                _lean_overall(hr_held)
                if (not cfg.full_per_branch and isinstance(hr_held, Mapping))
                else hr_held
            ),
        }

    # 2. Standalone opposing-sign 3-slider merges (fresh v4.2 + repair on signed strengths)
    standalone_specs = [
        ("opposing_moonlit_negdusk_badintent", ("moonlit", "dusk", "bad-intent"), (1.0, -1.0, 1.0)),
        (
            "opposing_candlelit_softfloor_negstrongboss",
            ("candlelit", "soft-floor45", "strong-boss-mix35"),
            (1.0, 1.0, -1.0),
        ),
    ]
    standalone: dict[str, Any] = {}
    for name, triple, signs in standalone_specs:
        if not all(s in id_to_pos for s in triple):
            continue
        sub_recs = [n10_recs[id_to_pos[s]] for s in triple]
        ladder = make_budget_ladder(
            3,
            rank=sub_recs[0].rank,
            hidden=sub_recs[0].branch_width,
            particles=sub_recs[0].num_particles,
        )
        base = _fit_all_branches_initial(
            sub_recs, list(signs), branch_indices, store, ladder, device, cfg, fit_branch_fn=fit_branch_fn
        )
        cache = {(i, o.rung_name): o for i, o in enumerate(base)}
        refit = _make_cached_refit_fn(
            sub_recs, list(signs), branch_indices, store, device, cfg, cache, fit_branch_fn=fit_branch_fn
        )
        rep, rep_report = run_worst_first_repair(base, refit, ladder=ladder, floor_target=cfg.floor_target)
        audit_agg, _, _ = _evaluate_outputs_on_split(rep, sub_recs, list(signs), store, "audit", device)
        standalone[name] = {
            "triple": list(triple),
            "signs": list(signs),
            "held": {"overall": _lean_overall(_aggregate_outputs(rep, sub_recs, store)["overall"])},
            "audit": {"overall": _lean_overall(audit_agg["overall"])},
            "repair_steps": int(rep_report["repair_steps"]),
            "repaired_branches": _repaired_count(rep_report),
        }

    tc_mins: list[float] = []
    for v in in_adapter.values():
        tc_mins.extend([float(v["held_active_min"]), float(v["audit_active_min"])])
    for v in standalone.values():
        tc_mins.extend(
            [
                float(v["held"]["overall"]["min_combined_branch_retention"]),
                float(v["audit"]["overall"]["min_combined_branch_retention"]),
            ]
        )
    return {
        "min_retention": min(tc_mins) if tc_mins else 0.0,
        "in_adapter_subsets": in_adapter,
        "standalone_opposing_sign": standalone,
    }


def _run_incremental_merge_in(
    records: Sequence[SliderRecord],
    branch_indices: Sequence[int],
    store: ActivationStore,
    device: torch.device,
    cfg: BatteryConfig,
    *,
    fit_branch_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Compare sequential merge-in (unfolding previous CompactBranch) vs one-shot v4.2 merge."""
    max_k = min(max(2, int(cfg.incremental_steps)), len(records))
    seq_recs = list(records[:max_k])
    steps_out: list[dict[str, Any]] = []

    # Step k=2: seed merged state M_2 from sliders [0, 1]
    cur_recs = seq_recs[:2]
    cur_strengths = [1.0, 1.0]
    lad2 = make_budget_ladder(2, rank=cur_recs[0].rank, hidden=cur_recs[0].branch_width, particles=cur_recs[0].num_particles)
    m_cur = _fit_all_branches_initial(
        cur_recs, cur_strengths, branch_indices, store, lad2, device, cfg, fit_branch_fn=fit_branch_fn
    )
    c2 = {(i, o.rung_name): o for i, o in enumerate(m_cur)}
    r2 = _make_cached_refit_fn(
        cur_recs, cur_strengths, branch_indices, store, device, cfg, c2, fit_branch_fn=fit_branch_fn
    )
    m_cur, _ = run_worst_first_repair(m_cur, r2, ladder=lad2, floor_target=cfg.floor_target)

    held_2, _, _ = _evaluate_outputs_on_split(m_cur, cur_recs, cur_strengths, store, "held", device)
    audit_2, _, _ = _evaluate_outputs_on_split(m_cur, cur_recs, cur_strengths, store, "audit", device)
    steps_out.append(
        {
            "k": 2,
            "sliders": [r.slider_id for r in cur_recs],
            "incremental_held": _lean_overall(held_2["overall"]),
            "oneshot_held": _lean_overall(held_2["overall"]),
            "incremental_audit": _lean_overall(audit_2["overall"]),
            "oneshot_audit": _lean_overall(audit_2["overall"]),
            "held_ensemble_delta_vs_oneshot": 0.0,
            "held_min_slider_delta_vs_oneshot": 0.0,
            "audit_ensemble_delta_vs_oneshot": 0.0,
        }
    )

    # Sequential steps k = 3 .. max_k
    for k in range(3, max_k + 1):
        new_rec = seq_recs[k - 1]
        cur_recs = seq_recs[:k]
        cur_strengths = [1.0] * k
        lad_k = make_budget_ladder(k, rank=cur_recs[0].rank, hidden=cur_recs[0].branch_width, particles=cur_recs[0].num_particles)

        # Incremental: unfold each branch of m_cur (k-1 blocks) + append new_rec -> fit at rung 0, then repair
        inc_base: list[BranchMergeOutput] = []
        inc_sources_cache: dict[int, tuple[list[AnimaRoutedBranch], list[torch.Tensor], list[float]]] = {}
        for pos, b_idx in enumerate(branch_indices):
            prev_out = m_cur[pos]
            prev_branch = prev_out.merged_branch.to(device=device)
            prev_cb = prev_out.codebook.to(device=device)
            unfolded, unf_clouds = unfold_compact_branch_to_sources(
                prev_branch,
                prev_cb,
                branch_width=new_rec.branch_width,
                branch_name=prev_out.branch_name,
            )
            prev_out.merged_branch.to("cpu")
            prev_out.codebook.to("cpu")
            new_b = new_rec.load_branch(b_idx, device=device)
            new_c = new_rec.particles.to(device=device, dtype=torch.float32)
            comb_sources = [*unfolded, new_b]
            comb_clouds = [*unf_clouds, new_c]
            comb_strengths = [1.0] * k
            x_tr = store.get("train", b_idx, device=device, dtype=torch.float32)
            x_he = store.get("held", b_idx, device=device, dtype=torch.float32)
            rung0 = lad_k.rungs[0]
            out_k = fit_single_branch_v42(
                comb_sources,
                comb_clouds,
                comb_strengths,
                x_tr,
                x_he,
                rung0.budget,
                branch_idx=b_idx,
                branch_name=prev_out.branch_name,
                rung_name=rung0.name,
                exact_union=bool(rung0.exact_union),
                anchor_weight=cfg.anchor_weight,
                ridge=cfg.ridge,
                tsvd_rtol=cfg.tsvd_rtol,
                require_v42_package=cfg.require_v42_package,
                fit_branch_fn=fit_branch_fn,
            ).to_cpu()
            inc_base.append(out_k)
            # Keep unfolded sources on CPU only if repair needs them
            inc_sources_cache[pos] = (
                [s.to("cpu") for s in comb_sources],
                [c.to("cpu") for c in comb_clouds],
                comb_strengths,
            )
            del x_tr, x_he
        _clear_cuda(device)

        def _inc_refit(pos: int, rung: Any) -> BranchMergeOutput:
            b_idx = branch_indices[pos]
            srcs_cpu, clds_cpu, strs = inc_sources_cache[pos]
            srcs = [s.to(device=device) for s in srcs_cpu]
            clds = [c.to(device=device) for c in clds_cpu]
            x_tr = store.get("train", b_idx, device=device, dtype=torch.float32)
            x_he = store.get("held", b_idx, device=device, dtype=torch.float32)
            b_name = ANIMA_BRANCH_NAMES[b_idx] if b_idx < len(ANIMA_BRANCH_NAMES) else f"branch_{b_idx}"
            out_r = fit_single_branch_v42(
                srcs,
                clds,
                strs,
                x_tr,
                x_he,
                rung.budget,
                branch_idx=b_idx,
                branch_name=b_name,
                rung_name=rung.name,
                exact_union=bool(rung.exact_union),
                anchor_weight=cfg.anchor_weight,
                ridge=cfg.ridge,
                tsvd_rtol=cfg.tsvd_rtol,
                require_v42_package=cfg.require_v42_package,
                fit_branch_fn=fit_branch_fn,
            ).to_cpu()
            del srcs, clds, x_tr, x_he
            _clear_cuda(device)
            return out_r

        inc_rep, inc_rep_report = run_worst_first_repair(
            inc_base, _inc_refit, ladder=lad_k, floor_target=cfg.floor_target
        )
        del inc_sources_cache

        # One-shot reference merge of the exact same k original sliders
        os_base = _fit_all_branches_initial(
            cur_recs, cur_strengths, branch_indices, store, lad_k, device, cfg, fit_branch_fn=fit_branch_fn
        )
        os_cache = {(i, o.rung_name): o for i, o in enumerate(os_base)}
        os_refit = _make_cached_refit_fn(
            cur_recs, cur_strengths, branch_indices, store, device, cfg, os_cache, fit_branch_fn=fit_branch_fn
        )
        os_rep, os_rep_report = run_worst_first_repair(os_base, os_refit, ladder=lad_k, floor_target=cfg.floor_target)

        # Evaluate BOTH against the true original k sliders on held + audit!
        inc_held, _, _ = _evaluate_outputs_on_split(inc_rep, cur_recs, cur_strengths, store, "held", device)
        os_held, _, _ = _evaluate_outputs_on_split(os_rep, cur_recs, cur_strengths, store, "held", device)
        inc_audit, _, _ = _evaluate_outputs_on_split(inc_rep, cur_recs, cur_strengths, store, "audit", device)
        os_audit, _, _ = _evaluate_outputs_on_split(os_rep, cur_recs, cur_strengths, store, "audit", device)

        steps_out.append(
            {
                "k": k,
                "sliders": [r.slider_id for r in cur_recs],
                "incremental_held": _lean_overall(inc_held["overall"]),
                "oneshot_held": _lean_overall(os_held["overall"]),
                "incremental_audit": _lean_overall(inc_audit["overall"]),
                "oneshot_audit": _lean_overall(os_audit["overall"]),
                "incremental_repair_steps": int(inc_rep_report["repair_steps"]),
                "oneshot_repair_steps": int(os_rep_report["repair_steps"]),
                "held_ensemble_delta_vs_oneshot": (
                    inc_held["overall"]["ensemble_retention"]["mean"]
                    - os_held["overall"]["ensemble_retention"]["mean"]
                ),
                "held_min_slider_delta_vs_oneshot": (
                    inc_held["overall"]["per_slider_min"] - os_held["overall"]["per_slider_min"]
                ),
                "audit_ensemble_delta_vs_oneshot": (
                    inc_audit["overall"]["ensemble_retention"]["mean"]
                    - os_audit["overall"]["ensemble_retention"]["mean"]
                ),
            }
        )
        m_cur = inc_rep

    last = steps_out[-1]
    inc_min = min(
        float(last["incremental_held"]["min_combined_branch_retention"]),
        float(last["incremental_audit"]["min_combined_branch_retention"]),
    )
    return {
        "min_retention": inc_min,
        "steps": steps_out,
        "final_k": last["k"],
        "final_held_ensemble_delta_vs_oneshot": last["held_ensemble_delta_vs_oneshot"],
        "final_held_min_slider_delta_vs_oneshot": last["held_min_slider_delta_vs_oneshot"],
        "final_audit_ensemble_delta_vs_oneshot": last["audit_ensemble_delta_vs_oneshot"],
    }


def _run_shift_scale_stress(
    outputs: Sequence[BranchMergeOutput],
    records: Sequence[SliderRecord],
    strengths: Sequence[float],
    store: ActivationStore,
    device: torch.device,
) -> dict[str, Any]:
    """Stress-test activation distribution shift/scale and scalar alpha perturbation."""
    baseline_audit, _, _ = _evaluate_outputs_on_split(outputs, records, strengths, store, "audit", device)
    base_ens = baseline_audit["overall"]["ensemble_retention"]["mean"]
    base_min = baseline_audit["overall"]["min_combined_branch_retention"]

    act_regimes = (
        ("scale_0.80", 0.80, 0.0),
        ("scale_1.25", 1.25, 0.0),
        ("shift_pos_0.25", 1.0, 0.25),
        ("scale_1.20_shift_neg_0.20", 1.20, -0.20),
    )
    act_results: dict[str, Any] = {}
    for name, sc, sh in act_regimes:
        agg, _, _ = _evaluate_outputs_on_split(
            outputs, records, strengths, store, "audit", device, x_scale=sc, x_shift=sh
        )
        hr = agg.get("hardest_range")
        act_results[name] = {
            "x_scale": sc,
            "x_shift": sh,
            "overall": _lean_overall(agg["overall"]),
            "hardest_range": _lean_overall(hr) if isinstance(hr, Mapping) else hr,
            "ensemble_delta_vs_unperturbed_audit": agg["overall"]["ensemble_retention"]["mean"] - base_ens,
            "min_combined_delta_vs_unperturbed_audit": agg["overall"]["min_combined_branch_retention"] - base_min,
        }

    alpha_results: dict[str, Any] = {}
    for name, amult in (("alpha_0.90", 0.90), ("alpha_1.10", 1.10)):
        agg, _, _ = _evaluate_outputs_on_split(
            outputs, records, strengths, store, "audit", device, alpha_scale=amult
        )
        alpha_results[name] = {
            "alpha_multiplier": amult,
            "overall": _lean_overall(agg["overall"]),
            "ensemble_delta_vs_unperturbed_audit": agg["overall"]["ensemble_retention"]["mean"] - base_ens,
            "min_combined_delta_vs_unperturbed_audit": agg["overall"]["min_combined_branch_retention"] - base_min,
        }

    ss_mins = [
        float(v["overall"]["min_combined_branch_retention"]) for v in act_results.values()
    ] + [float(v["overall"]["min_combined_branch_retention"]) for v in alpha_results.values()]
    return {
        "min_branch_retention": min(ss_mins) if ss_mins else base_min,
        "unperturbed_audit_baseline": {
            "ensemble_mean": base_ens,
            "min_combined_branch_retention": base_min,
        },
        "activation_perturbations": act_results,
        "alpha_perturbations": alpha_results,
    }


def run_n10_battery_suite(
    slider_map: Mapping[str, SliderRecord],
    branch_indices: Sequence[int],
    store: ActivationStore,
    device: torch.device,
    cfg: BatteryConfig,
    *,
    fit_branch_fn: Callable[..., Any] | None = None,
    fp8_roundtrip_fn: Callable[..., Any] | None = None,
    repair_metric_fn: Callable[..., Any] | None = None,
) -> tuple[dict[str, Any], list[BranchMergeOutput], list[BranchMergeOutput]]:
    """Run the complete N=10 224-branch battery across every range (incl. 192-223)."""
    n10_recs = [slider_map[s] for s in cfg.n10_sliders]
    n = len(n10_recs)
    n10_strengths = [1.0] * n
    ladder = make_budget_ladder(
        n,
        rank=n10_recs[0].rank,
        hidden=n10_recs[0].branch_width,
        particles=n10_recs[0].num_particles,
    )

    # 1. Base v4.2 across every branch range
    print(f"[iter210] Stage n10_battery: base {cfg.candidate} ({n} sliders x {len(branch_indices)} branches)...", flush=True)
    base_outputs = _fit_all_branches_initial(
        n10_recs, n10_strengths, branch_indices, store, ladder, device, cfg, fit_branch_fn=fit_branch_fn
    )
    base_agg = _aggregate_outputs(base_outputs, n10_recs, store)

    # 2. Worst-first repair (cap = 100%, floor_target = 0.98) with memoized refit & optional FP8-guard cache
    print(
        f"[iter210] Stage n10_battery: worst-first repair (floor={cfg.floor_target}, "
        f"fp8_guarded={repair_metric_fn is not None}, "
        f"base_min={base_agg['overall']['min_combined_branch_retention']:.4f})...",
        flush=True,
    )
    refit_cache: dict[tuple[int, str], BranchMergeOutput] = {(i, o.rung_name): o for i, o in enumerate(base_outputs)}
    refit_fn = _make_cached_refit_fn(
        n10_recs, n10_strengths, branch_indices, store, device, cfg, refit_cache, fit_branch_fn=fit_branch_fn
    )
    n10_score_cache: dict[tuple[int, str], float] = {}
    n10_fp8_rung_cache: dict[tuple[int, str], tuple[Any, torch.Tensor, dict[str, Any]]] = {}
    n10_metric_fn = (
        _make_fp8_guarded_metric_fn(
            n10_recs, n10_strengths, store, ladder, device, cfg, repair_metric_fn, n10_score_cache, n10_fp8_rung_cache
        )
        if repair_metric_fn is not None
        else None
    )
    repaired_outputs, repair_report = _run_repair_maybe_guarded(
        base_outputs,
        refit_fn,
        ladder=ladder,
        floor_target=cfg.floor_target,
        repair_cap=None,
        metric_fn=n10_metric_fn,
    )
    repaired_agg = _aggregate_outputs(repaired_outputs, n10_recs, store)
    print(
        f"[iter210] Stage n10_battery: repair done (steps={repair_report['repair_steps']}, "
        f"repaired={_repaired_count(repair_report)}, "
        f"final_min={repaired_agg['overall']['min_combined_branch_retention']:.4f}); "
        f"running cap sweep + FP8 + audit + crossings + incremental + shift/scale...",
        flush=True,
    )

    # 3. Repair-cap sweep (instant via refit_cache & n10_score_cache!)
    cap_sweep: list[dict[str, Any]] = []
    n_branches = len(base_outputs)
    for frac in cfg.repair_cap_fractions:
        cap_count = int(round(frac * n_branches))
        if frac <= 0.0:
            cap_outs = list(base_outputs)
            cap_rep = {
                "repair_cap": 0,
                "repaired_branches": 0,
                "repair_steps": 0,
                "rung_counts": {ladder.rungs[0].name: n_branches},
            }
        elif frac >= 1.0:
            cap_outs = repaired_outputs
            cap_rep = repair_report
        else:
            cap_outs, cap_rep = _run_repair_maybe_guarded(
                base_outputs,
                refit_fn,
                ladder=ladder,
                floor_target=cfg.floor_target,
                repair_cap=cap_count,
                metric_fn=n10_metric_fn,
            )
        cap_agg = _aggregate_outputs(cap_outs, n10_recs, store)
        entry: dict[str, Any] = {
            "cap_fraction": float(frac),
            "cap_branches": cap_count,
            "repaired_branches": _repaired_count(cap_rep),
            "repair_steps": int(cap_rep["repair_steps"]),
            "ensemble_mean": cap_agg["overall"]["ensemble_retention"]["mean"],
            "ensemble_min": cap_agg["overall"]["ensemble_retention"]["min"],
            "per_slider_min": cap_agg["overall"]["per_slider_min"],
            "min_combined_branch_retention": cap_agg["overall"]["min_combined_branch_retention"],
            "branches_below_0_98": cap_agg["overall"]["branches_below_0_98_combined"],
            "branches_below_0_90": cap_agg["overall"]["branches_below_0_90_combined"],
            "size_vs_single": cap_agg["overall"]["size_vs_single"],
            "size_vs_summed_singles": cap_agg["overall"]["size_vs_summed_singles"],
            "rung_counts": cap_rep["rung_counts"],
        }
        if "dusk_canary" in cap_agg["overall"]:
            entry["dusk_canary_min"] = cap_agg["overall"]["dusk_canary"]["min"]
            entry["dusk_canary_mean"] = cap_agg["overall"]["dusk_canary"]["mean"]
        cap_sweep.append(entry)

    # 4. Scaled FP8 storage round-trip vs Unscaled FP8 negative control (on held)
    # Seed n10_fp8_cache from winning (branch_idx, final_rung) entries computed during FP8-guarded repair
    n10_fp8_cache, _ = _seed_fp8_branch_cache(repaired_outputs, n10_fp8_rung_cache)
    n10_fp8_rung_cache.clear()
    fp8_agg, fp8_rows, fp8_storage = _evaluate_outputs_on_split(
        repaired_outputs,
        n10_recs,
        n10_strengths,
        store,
        "held",
        device,
        fp8_mode=cfg.fp8_mode,
        fp8_scaled=True,
        fp8_roundtrip_fn=fp8_roundtrip_fn,
        fp8_group_size=cfg.fp8_group_size,
        cfg=cfg,
        fp8_branch_cache=n10_fp8_cache,
    )
    fp8_delta = {
        "ensemble_mean_delta": (
            fp8_agg["overall"]["ensemble_retention"]["mean"] - repaired_agg["overall"]["ensemble_retention"]["mean"]
        ),
        "min_combined_delta": (
            fp8_agg["overall"]["min_combined_branch_retention"] - repaired_agg["overall"]["min_combined_branch_retention"]
        ),
    }
    if cfg.skip_killed_controls:
        unscaled_fp8_entry: dict[str, Any] = {"killed_family": True, "skipped": True}
        unscaled_fp8_control_entry: dict[str, Any] = {"killed_family": True, "skipped": True}
    else:
        unscaled_fp8_agg, _, unscaled_fp8_storage = _evaluate_outputs_on_split(
            repaired_outputs, n10_recs, n10_strengths, store, "held", device, fp8_mode=cfg.fp8_mode, fp8_scaled=False
        )
        unscaled_delta = {
            "ensemble_mean_delta": (
                unscaled_fp8_agg["overall"]["ensemble_retention"]["mean"]
                - repaired_agg["overall"]["ensemble_retention"]["mean"]
            ),
            "min_combined_delta": (
                unscaled_fp8_agg["overall"]["min_combined_branch_retention"]
                - repaired_agg["overall"]["min_combined_branch_retention"]
            ),
        }
        unscaled_fp8_entry = {
            "killed_family": True,
            "min_branch_retention": float(unscaled_fp8_agg["overall"]["min_combined_branch_retention"]),
            "roundtrip_delta": float(unscaled_delta["min_combined_delta"]),
        }
        unscaled_fp8_control_entry = {
            "killed_family": True,
            **_compact_agg(unscaled_fp8_agg, lean=not cfg.full_per_branch),
            "storage": unscaled_fp8_storage,
            "delta_vs_fp32": unscaled_delta,
        }

    # 5. Audit draws on strictly unseen prompts/seeds (base, repaired, repaired+scaled_fp8)
    audit_base, _, _ = _evaluate_outputs_on_split(base_outputs, n10_recs, n10_strengths, store, "audit", device)
    audit_rep, audit_rep_rows, _ = _evaluate_outputs_on_split(
        repaired_outputs, n10_recs, n10_strengths, store, "audit", device
    )
    audit_fp8, _, _ = _evaluate_outputs_on_split(
        repaired_outputs,
        n10_recs,
        n10_strengths,
        store,
        "audit",
        device,
        fp8_mode=cfg.fp8_mode,
        fp8_scaled=True,
        fp8_roundtrip_fn=fp8_roundtrip_fn,
        fp8_group_size=cfg.fp8_group_size,
        cfg=cfg,
        fp8_branch_cache=n10_fp8_cache,
    )
    n10_fp8_cache.clear()
    audit_section = {
        "min_branch_retention": float(audit_rep["overall"]["min_combined_branch_retention"]),
        "base_v42": _compact_agg(audit_base, keep_per_range=cfg.full_per_branch, lean=not cfg.full_per_branch),
        "repaired_v42": _compact_agg(audit_rep, keep_per_range=cfg.full_per_branch, lean=not cfg.full_per_branch),
        "repaired_scaled_fp8": _compact_agg(audit_fp8, keep_per_range=cfg.full_per_branch, lean=not cfg.full_per_branch),
        "held_to_audit_delta_repaired": {
            "ensemble_mean_delta": (
                audit_rep["overall"]["ensemble_retention"]["mean"]
                - repaired_agg["overall"]["ensemble_retention"]["mean"]
            ),
            "min_combined_delta": (
                audit_rep["overall"]["min_combined_branch_retention"]
                - repaired_agg["overall"]["min_combined_branch_retention"]
            ),
        },
    }

    # 6. Triple crossings (in-adapter subsets + standalone opposing-sign 3-slider merges)
    triple_crossings = _run_triple_crossings(
        repaired_outputs,
        n10_recs,
        n10_strengths,
        branch_indices,
        store,
        device,
        cfg,
        fit_branch_fn=fit_branch_fn,
    )

    # 7. Incremental merge-in vs one-shot merge
    incremental = _run_incremental_merge_in(
        n10_recs, branch_indices, store, device, cfg, fit_branch_fn=fit_branch_fn
    )

    # 8. Shift/scale & alpha perturbation stress test
    shift_scale = _run_shift_scale_stress(repaired_outputs, n10_recs, n10_strengths, store, device)

    # Per-branch table (full block_retentions retained for failure diagnostics, compacted on disk unless --full-per-branch)
    slider_ids = [r.slider_id for r in n10_recs]
    dusk_idx = slider_ids.index(CANARY_SLIDER) if CANARY_SLIDER in slider_ids else None
    per_branch_rows: list[dict[str, Any]] = []
    for b_out, r_out, f_row, a_row in zip(base_outputs, repaired_outputs, fp8_rows, audit_rep_rows, strict=True):
        row = r_out.to_branch_row(range_size=store.range_size, num_branches_total=store.num_branches)
        min_s_idx = min(range(len(slider_ids)), key=lambda j: row["block_retentions"][j])
        row["worst_slider"] = slider_ids[min_s_idx]
        row["worst_slider_retention"] = float(row["block_retentions"][min_s_idx])
        if dusk_idx is not None:
            row["dusk_retention"] = float(row["block_retentions"][dusk_idx])
        row["base_worst_score"] = float(b_out.worst_score)
        row["base_ensemble_retention"] = float(b_out.ensemble_retention)
        row["scaled_fp8_worst_score"] = float(f_row["worst_score"])
        row["audit_worst_score"] = float(a_row["worst_score"])
        row["audit_ensemble_retention"] = float(a_row["ensemble_retention"])
        if not cfg.full_per_branch:
            row.pop("block_retentions", None)
        per_branch_rows.append(row)

    # Per-range table normalized for export_leaderboard.py
    repaired_by_range: dict[str, int] = {}
    for b_out, r_out in zip(base_outputs, repaired_outputs, strict=True):
        if r_out.rung_name != b_out.rung_name:
            lo = (r_out.branch_idx // store.range_size) * store.range_size
            hi = min(lo + store.range_size, store.num_branches)
            rlbl = range_label(lo, hi)
            repaired_by_range[rlbl] = repaired_by_range.get(rlbl, 0) + 1

    ranges_table: dict[str, Any] = {}
    for rlbl, b_r in base_agg["per_range"].items():
        r_r = repaired_agg["per_range"][rlbl]
        ranges_table[rlbl] = {
            "base": _flat_run_summary(b_r),
            "repaired": {
                **_flat_run_summary(r_r),
                "repaired_branches": int(repaired_by_range.get(rlbl, 0)),
            },
        }

    overall_flat = {
        **_flat_run_summary(repaired_agg["overall"]),
        "final_min_score": float(repaired_agg["overall"]["min_combined_branch_retention"]),
        "initial_min_score": float(base_agg["overall"]["min_combined_branch_retention"]),
        "repaired_branches": _repaired_count(repair_report),
        "repair_steps": int(repair_report["repair_steps"]),
    }

    n10_section = {
        "sliders": slider_ids,
        "overall": overall_flat,
        "worst_first_repair": overall_flat,
        "ranges": ranges_table,
        "base_v42": _compact_agg(
            base_agg,
            keep_per_range=cfg.full_per_branch,
            lean_hardest=not cfg.full_per_branch,
        ),
        "repaired_v42": {
            **_compact_agg(
                repaired_agg,
                keep_per_range=cfg.full_per_branch,
                lean_hardest=not cfg.full_per_branch,
            ),
            "repair_report": _compact_repair_report(repair_report, full=cfg.full_per_branch),
        },
        "scaled_fp8": {
            "min_branch_retention": float(fp8_agg["overall"]["min_combined_branch_retention"]),
            "roundtrip_delta": float(fp8_delta["min_combined_delta"]),
            "fp8_total_bytes": int(fp8_storage["fp8_total_bytes"]),
            "compression_ratio": float(fp8_storage["compression_ratio"]),
            **_compact_agg(fp8_agg, keep_per_range=cfg.full_per_branch, lean=not cfg.full_per_branch),
            "storage": fp8_storage,
            "delta_vs_fp32": fp8_delta,
        },
        "unscaled_fp8": unscaled_fp8_entry,
        "unscaled_fp8_control": unscaled_fp8_control_entry,
        "triple_crossings": triple_crossings,
        "incremental_merge_in": incremental,
        "audit_draws": audit_section,
        "repair_cap_sweep": cap_sweep,
        "shift_scale": {"min_branch_retention": float(shift_scale["min_branch_retention"])},
        "shift_scale_stress": shift_scale,
        "per_branch": per_branch_rows,
    }
    return n10_section, base_outputs, repaired_outputs


# ---------------------------------------------------------------------------
# Suite 5: Failure-case diagnostic ranking (targets for climb iterations)
# ---------------------------------------------------------------------------


def build_failure_diagnostics(
    *,
    v42_core: Mapping[str, Any] | None,
    n10_battery: Mapping[str, Any] | None,
    floor_target: float,
) -> dict[str, Any]:
    """Automatically rank hardest branches, worst slider interactions, repair misses, & stress deltas."""
    hardest_branches: list[dict[str, Any]] = []
    worst_repair_misses: list[dict[str, Any]] = []
    worst_slider_interactions: dict[str, Any] = {}
    stress_deltas: list[dict[str, Any]] = []
    climb_targets: list[dict[str, Any]] = []

    if n10_battery is not None:
        sliders = list(n10_battery["sliders"])
        dusk_idx = sliders.index(CANARY_SLIDER) if CANARY_SLIDER in sliders else None
        per_branch = list(n10_battery["per_branch"])

        # Rank hardest branches by repaired worst_score (tie-break by base_worst_score)
        ranked = sorted(per_branch, key=lambda r: (r["worst_score"], r["base_worst_score"]))
        for r in ranked[:15]:
            if "worst_slider" in r:
                w_slider = r["worst_slider"]
                w_ret = r["worst_slider_retention"]
            else:
                min_s_idx = min(range(len(sliders)), key=lambda j: r["block_retentions"][j])
                w_slider = sliders[min_s_idx]
                w_ret = r["block_retentions"][min_s_idx]
            item = {
                "branch_idx": r["branch_idx"],
                "branch_name": r["branch_name"],
                "range": r["range"],
                "d_in": r["d_in"],
                "attn_kind": r["attn_kind"],
                "rung_name": r["rung_name"],
                "base_worst_score": r["base_worst_score"],
                "repaired_worst_score": r["worst_score"],
                "scaled_fp8_worst_score": r["scaled_fp8_worst_score"],
                "audit_worst_score": r["audit_worst_score"],
                "worst_slider": w_slider,
                "worst_slider_retention": w_ret,
            }
            if "dusk_retention" in r:
                item["dusk_retention"] = r["dusk_retention"]
            elif dusk_idx is not None and "block_retentions" in r:
                item["dusk_retention"] = r["block_retentions"][dusk_idx]
            hardest_branches.append(item)

        # Repair misses: still below floor_target OR forced all the way to exact_union
        for r in ranked:
            if r["worst_score"] < floor_target or r["exact_union"]:
                worst_repair_misses.append(
                    {
                        "branch_idx": r["branch_idx"],
                        "branch_name": r["branch_name"],
                        "range": r["range"],
                        "rung_name": r["rung_name"],
                        "exact_union": r["exact_union"],
                        "base_worst_score": r["base_worst_score"],
                        "repaired_worst_score": r["worst_score"],
                        "gap_to_floor": max(0.0, floor_target - r["worst_score"]),
                    }
                )

        # Worst slider interactions
        bcr = n10_battery["repaired_v42"]["overall"]["block_contribution_retention"]
        ranked_sliders = sorted(
            (
                {
                    "slider_id": sid,
                    "mean": bcr[sid]["mean"],
                    "min": bcr[sid]["min"],
                    "p05": bcr[sid]["p05"],
                    "worst_branch_idx": bcr[sid]["worst_branch_idx"],
                }
                for sid in sliders
            ),
            key=lambda x: (x["min"], x["mean"]),
        )
        tc_in = n10_battery["triple_crossings"]["in_adapter_subsets"]
        worst_tc = None
        if tc_in:
            k_worst = min(tc_in, key=lambda k: tc_in[k]["audit_active_min"])
            worst_tc = {"name": k_worst, **tc_in[k_worst]}
        worst_slider_interactions = {
            "sliders_ranked_worst_first": ranked_sliders,
            "dusk_canary_repaired": bcr.get(CANARY_SLIDER),
            "dusk_canary_base": n10_battery["base_v42"]["overall"]["block_contribution_retention"].get(CANARY_SLIDER),
            "worst_triple_crossing": worst_tc,
        }

        # Worst stress deltas
        stress_deltas.append(
            {
                "stress": "n10_scaled_fp8",
                "ensemble_delta": n10_battery["scaled_fp8"]["delta_vs_fp32"]["ensemble_mean_delta"],
                "min_combined_delta": n10_battery["scaled_fp8"]["delta_vs_fp32"]["min_combined_delta"],
            }
        )
        unscaled_ctrl = n10_battery.get("unscaled_fp8_control", {})
        if isinstance(unscaled_ctrl, Mapping) and "delta_vs_fp32" in unscaled_ctrl:
            stress_deltas.append(
                {
                    "stress": "n10_unscaled_fp8_control",
                    "killed_family": True,
                    "ensemble_delta": unscaled_ctrl["delta_vs_fp32"]["ensemble_mean_delta"],
                    "min_combined_delta": unscaled_ctrl["delta_vs_fp32"]["min_combined_delta"],
                }
            )
        stress_deltas.append(
            {
                "stress": "n10_audit_draw_generalization",
                "ensemble_delta": n10_battery["audit_draws"]["held_to_audit_delta_repaired"]["ensemble_mean_delta"],
                "min_combined_delta": n10_battery["audit_draws"]["held_to_audit_delta_repaired"]["min_combined_delta"],
            }
        )
        stress_deltas.append(
            {
                "stress": "n10_incremental_vs_oneshot",
                "ensemble_delta": n10_battery["incremental_merge_in"]["final_held_ensemble_delta_vs_oneshot"],
                "min_combined_delta": n10_battery["incremental_merge_in"]["final_held_min_slider_delta_vs_oneshot"],
            }
        )
        for pname, pval in n10_battery["shift_scale_stress"]["activation_perturbations"].items():
            stress_deltas.append(
                {
                    "stress": f"shift_scale_{pname}",
                    "ensemble_delta": pval["ensemble_delta_vs_unperturbed_audit"],
                    "min_combined_delta": pval["min_combined_delta_vs_unperturbed_audit"],
                }
            )
        for pname, pval in n10_battery["shift_scale_stress"]["alpha_perturbations"].items():
            stress_deltas.append(
                {
                    "stress": f"alpha_perturb_{pname}",
                    "ensemble_delta": pval["ensemble_delta_vs_unperturbed_audit"],
                    "min_combined_delta": pval["min_combined_delta_vs_unperturbed_audit"],
                }
            )

        # Concrete climb targets for iter211+
        if hardest_branches:
            hb = hardest_branches[0]
            climb_targets.append(
                {
                    "target": "hardest_branch_floor",
                    "detail": (
                        f"Branch {hb['branch_idx']} ({hb['branch_name']}, range {hb['range']}) "
                        f"base={hb['base_worst_score']:.4f} -> repaired={hb['repaired_worst_score']:.4f} "
                        f"(rung={hb['rung_name']}, worst_slider={hb['worst_slider']})"
                    ),
                    "metric_value": hb["repaired_worst_score"],
                }
            )
        base_192 = n10_battery["base_v42"].get("hardest_range")
        rep_192 = n10_battery["repaired_v42"].get("hardest_range")
        if base_192 and rep_192:
            climb_targets.append(
                {
                    "target": "hardest_range_192_223",
                    "detail": (
                        f"Range {HARDEST_RANGE_LABEL}: base_min={base_192['min_combined_branch_retention']:.4f}, "
                        f"repaired_min={rep_192['min_combined_branch_retention']:.4f}, "
                        f"size_vs_summed={rep_192['size_vs_summed_singles']:.3f}x"
                    ),
                    "metric_value": rep_192["min_combined_branch_retention"],
                }
            )

    if v42_core is not None:
        rs = v42_core["strength_rescaling"]
        for n_key in ("n2", "n3"):
            for r_lbl, r_val in rs[n_key].items():
                stress_deltas.append(
                    {
                        "stress": f"strength_rescaling_{n_key}_{r_lbl}_audit",
                        "ensemble_delta": r_val["audit"]["overall"]["ensemble_retention"]["mean"] - 1.0,
                        "min_combined_delta": r_val["audit"]["overall"]["min_combined_branch_retention"] - 1.0,
                    }
                )

    stress_deltas.sort(key=lambda d: d["min_combined_delta"])
    return {
        "hardest_branches_top15": hardest_branches,
        "worst_slider_interactions": worst_slider_interactions,
        "worst_repair_misses": worst_repair_misses[:32],
        "worst_stress_deltas": stress_deltas,
        "next_climb_targets": climb_targets,
    }


# ---------------------------------------------------------------------------
# Top-level runner & CLI
# ---------------------------------------------------------------------------


def run_battery(cfg: BatteryConfig) -> dict[str, Any]:
    """Execute the configured real-Anima (or synthetic smoke) battery and return finite JSON dict."""
    t0 = time.monotonic()
    fit_branch_fn, fp8_roundtrip_fn, repair_metric_fn, cand_meta = _resolve_candidate_hooks(cfg)
    device = _resolve_device(cfg.device)
    _init_cuda_peak_stats(device)
    print(
        f"[iter210] Starting battery candidate={cand_meta['candidate_id']} ({cand_meta['iteration']}) "
        f"mode={cfg.mode} device={device} ({_gpu_name(device)}) "
        f"synthetic={cfg.synthetic_activations} skip_killed_controls={cfg.skip_killed_controls}",
        flush=True,
    )

    needed_ids: list[str] = []
    if cfg.mode in ("v42_core", "full", "smoke"):
        for s in (*DEFAULT_N2_SLIDERS, *DEFAULT_N3_SLIDERS):
            if s not in needed_ids:
                needed_ids.append(s)
    if cfg.mode in ("n10_battery", "full", "smoke"):
        for s in cfg.n10_sliders:
            if s not in needed_ids:
                needed_ids.append(s)

    if cfg.synthetic_activations or cfg.mode == "smoke":
        num_branches = int(cfg.mini_branches)
        records, store = make_synthetic_anima_bundle(
            needed_ids,
            num_branches=num_branches,
            train_rows=min(cfg.train_rows, 192),
            held_rows=min(cfg.held_rows, 96),
            audit_rows=min(cfg.audit_rows, 96),
            seed=cfg.synthetic_seed,
        )
        branch_ranges = parse_branch_ranges(
            cfg.branch_ranges_spec,
            num_branches=num_branches,
            range_size=store.range_size,
        )
        synthetic = True
    else:
        cache_dir, act_dir, reuse_existing = _resolve_reuse_dirs(cfg)
        records = load_slider_set(needed_ids, variant=cfg.weight_variant, cache_dir=cache_dir)
        model_dir = cfg.model_dir if cfg.model_dir is not None else _default_model_dir(cache_dir)
        cap_cfg = ActivationCaptureConfig(
            train_rows=cfg.train_rows,
            held_rows=cfg.held_rows,
            audit_rows=cfg.audit_rows,
            width=cfg.width,
            height=cfg.height,
        )
        manifest = collect_anima_activations(
            model_dir=model_dir,
            activation_dir=act_dir,
            config=cap_cfg,
            device=str(device),
            cache_dir=cache_dir,
            reuse_existing=reuse_existing,
        )
        store = ActivationStore(
            activation_dir=act_dir,
            num_branches=ANIMA_NUM_BRANCHES,
            range_size=ANIMA_RANGE_SIZE,
            manifest=manifest,
        )
        branch_ranges = parse_branch_ranges(
            cfg.branch_ranges_spec,
            num_branches=ANIMA_NUM_BRANCHES,
            range_size=ANIMA_RANGE_SIZE,
        )
        synthetic = False

    slider_map = {r.slider_id: r for r in records}
    branch_indices = expand_branch_indices(branch_ranges)

    v42_core_res: dict[str, Any] | None = None
    n10_res: dict[str, Any] | None = None
    used_v42_pkg = False

    if cfg.mode in ("v42_core", "full", "smoke"):
        v42_core_res, n2_rep, _ = run_v42_core_suite(
            slider_map,
            branch_indices,
            store,
            device,
            cfg,
            fit_branch_fn=fit_branch_fn,
            fp8_roundtrip_fn=fp8_roundtrip_fn,
            repair_metric_fn=repair_metric_fn,
        )
        if n2_rep:
            used_v42_pkg = bool(n2_rep[0].used_v42_package)
        gc.collect()
        _clear_cuda(device)

    if cfg.mode in ("n10_battery", "full", "smoke"):
        n10_res, _, n10_rep = run_n10_battery_suite(
            slider_map,
            branch_indices,
            store,
            device,
            cfg,
            fit_branch_fn=fit_branch_fn,
            fp8_roundtrip_fn=fp8_roundtrip_fn,
            repair_metric_fn=repair_metric_fn,
        )
        if n10_rep:
            used_v42_pkg = bool(n10_rep[0].used_v42_package)
        gc.collect()
        _clear_cuda(device)

    diagnostics = build_failure_diagnostics(
        v42_core=v42_core_res,
        n10_battery=n10_res,
        floor_target=cfg.floor_target,
    )
    if n10_res is not None and not cfg.full_per_branch and "per_branch" in n10_res:
        n10_res["per_branch"] = [
            {
                "idx": int(r["branch_idx"]),
                "range": r["range"],
                "rung": r["rung_name"],
                "base": round(float(r["base_worst_score"]), 5),
                "rep": round(float(r["worst_score"]), 5),
                "fp8": round(float(r["scaled_fp8_worst_score"]), 5),
                "audit": round(float(r["audit_worst_score"]), 5),
                "ens": round(float(r["ensemble_retention"]), 5),
                "dusk": round(float(r["dusk_retention"]), 5) if "dusk_retention" in r else None,
                "worst_slider": r.get("worst_slider"),
            }
            for r in n10_res["per_branch"]
        ]

    wall_seconds = round(time.monotonic() - t0, 3)
    gpu_name_str = _gpu_name(device)
    gpu_seconds = wall_seconds if device.type == "cuda" else 0.0
    failure_case_lines = [
        f"Branch {hb['branch_idx']} ({hb['branch_name']}, {hb['range']}): "
        f"base={hb['base_worst_score']:.4f} -> repaired={hb['repaired_worst_score']:.4f} "
        f"(worst_slider={hb['worst_slider']})"
        for hb in diagnostics["hardest_branches_top15"][:5]
    ]
    next_hypothesis_lines = [t["detail"] for t in diagnostics["next_climb_targets"]]

    result: dict[str, Any] = {
        "schema": "iter210-v42-anima-real-v1",
        "suite": "anima_real",
        "iteration": cand_meta["iteration"],
        "procedure": cand_meta["procedure"],
        "candidate_id": cand_meta["candidate_id"],
        "control_id": "naive_weight_average",
        "method": cand_meta["method"],
        "hypothesis": cand_meta["hypothesis"],
        "verdict": cand_meta["verdict"],
        "mode": cfg.mode,
        "synthetic": synthetic,
        "used_v42_package": used_v42_pkg,
        "wall_seconds": wall_seconds,
        "gpu_seconds": gpu_seconds,
        "gpu_model": gpu_name_str,
        "provenance": {
            "git_sha": _git_sha(_PKG_ROOT.parent.parent),
            "device": str(device),
            "gpu_name": gpu_name_str,
            "torch_version": torch.__version__,
            "wall_seconds": wall_seconds,
            "gpu_seconds": gpu_seconds,
            "peak_vram_mb": _peak_vram_mb(device),
            "candidate": cand_meta["candidate_key"],
            "fit_branch_hook": cand_meta["fit_branch_hook"],
            "fp8_roundtrip_hook": cand_meta["fp8_roundtrip_hook"],
            "repair_metric_hook": cand_meta["repair_metric_hook"],
            "skip_killed_controls": bool(cfg.skip_killed_controls),
            "reuse_activations_dir": str(cfg.reuse_activations_dir) if cfg.reuse_activations_dir is not None else None,
            "weight_variant": cfg.weight_variant,
            "branch_ranges": [range_label(lo, hi) for lo, hi in branch_ranges],
            "num_branches_evaluated": len(branch_indices),
            "config": {
                "floor_target": cfg.floor_target,
                "fp8_repair_floor": cfg.fp8_repair_floor,
                "anchor_weight": cfg.anchor_weight,
                "ridge": cfg.ridge,
                "tsvd_rtol": cfg.tsvd_rtol,
                "fp8_mode": cfg.fp8_mode,
                "fp8_group_size": int(cfg.fp8_group_size),
                "incremental_steps": cfg.incremental_steps,
                "repair_cap_fractions": list(cfg.repair_cap_fractions),
                "train_rows": cfg.train_rows,
                "held_rows": cfg.held_rows,
                "audit_rows": cfg.audit_rows,
            },
        },
        "sliders": {r.slider_id: r.to_manifest_dict() for r in records},
        "activations": store.manifest,
        "v42_core": v42_core_res,
        "n10_battery": n10_res,
        "failure_cases": failure_case_lines,
        "next_hypotheses": next_hypothesis_lines,
        "failure_diagnostics": diagnostics,
    }
    if not cfg.full_per_branch:
        result = _round_floats(result, ndigits=6)
    assert_finite_json(result)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="merging/iter210_v42_assembled.py",
        description="Full 224-branch real-Anima Procedure v4.2 validation & pluggable climb battery.",
    )
    p.add_argument("--mode", default="full", choices=("v42_core", "n10_battery", "full", "smoke"))
    p.add_argument(
        "--candidate",
        default="v42",
        choices=(
            "v42",
            "v4.2",
            "iter210",
            "iter211",
            "iter212",
            "iter213",
            "iter213_combined",
            "iter214",
            "iter214_v43_guarded",
            "v43",
            "v4.3",
            "iter215",
            "iter215_v43_champion",
            "v43_champion",
        ),
        help="Merge candidate to evaluate ('v42' default; or climb candidates iter211/iter212/iter213_combined/iter214/iter215).",
    )
    p.add_argument("--iteration-id", default=None, help="Override JSON 'iteration' label (e.g. iter211).")
    p.add_argument("--hypothesis", default=None, help="Override JSON 'hypothesis' description.")
    p.add_argument(
        "--verdict",
        default=None,
        choices=("BASELINE", "REFINE", "KEEP", "KILL", "PASS", "FAIL"),
        help="Optional explicit verdict label in emitted JSON.",
    )
    p.add_argument(
        "--fit-branch-spec",
        default=None,
        help="Optional 'module.path:callable' override for per-branch fitting.",
    )
    p.add_argument(
        "--fp8-roundtrip-spec",
        default=None,
        help="Optional 'module.path:callable' override for scaled FP8 roundtrip.",
    )
    p.add_argument(
        "--repair-metric-spec",
        default=None,
        help="Optional 'module.path:callable' override for worst-first repair scoring (e.g. fp8_guarded_repair_score).",
    )
    p.add_argument("--fp8-group-size", type=int, default=32, help="Group size for custom group-scaled FP8 hooks.")
    p.add_argument(
        "--fp8-repair-floor",
        type=float,
        default=0.955,
        help="Train-set scaled-FP8 floor target for FP8-guarded repair (--candidate iter214/iter215).",
    )
    p.add_argument(
        "--branch-ranges",
        default="all",
        help="Comma-separated inclusive branch ranges (e.g. '0-31,192-223') or 'all' (default).",
    )
    p.add_argument("--device", default="auto", help="Torch device ('auto', 'cuda:0', 'cpu').")
    p.add_argument("--weight-variant", default="unit_alpha", choices=("unit_alpha", "raw"))
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--activation-dir", type=Path, default=None)
    p.add_argument(
        "--reuse-activations-dir",
        type=Path,
        default=None,
        help="Cache root or activations dir to reuse across sequential candidate runs without recapturing.",
    )
    p.add_argument("--train-rows", type=int, default=2048)
    p.add_argument("--held-rows", type=int, default=1024)
    p.add_argument("--audit-rows", type=int, default=1024)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--synthetic-activations", action="store_true")
    p.add_argument("--mini-branches", type=int, default=8)
    p.add_argument("--synthetic-seed", type=int, default=210)
    p.add_argument("--floor-target", type=float, default=0.98)
    p.add_argument("--anchor-weight", type=float, default=1.0)
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--tsvd-rtol", type=float, default=1e-4)
    p.add_argument("--fp8-mode", default="per_row", choices=("per_row", "per_tensor"))
    p.add_argument("--incremental-steps", type=int, default=4)
    p.add_argument("--repair-caps", default="0,0.1,0.25,0.5,1.0")
    p.add_argument("--n10-sliders", default=",".join(DEFAULT_N10_SLIDERS))
    p.add_argument("--require-v42-package", action="store_true")
    p.add_argument(
        "--skip-killed-controls",
        action="store_true",
        help="Skip re-running already-established killed controls (naive/mirage/plain_ls/unscaled_fp8).",
    )
    p.add_argument(
        "--full-per-branch",
        action="store_true",
        help="Include verbose per-range slider breakdowns, full repair traces, and per-branch slider arrays.",
    )
    p.add_argument("--out", type=Path, required=True, help="Output JSON result path.")
    return p


def _print_concise_summary(result: Mapping[str, Any]) -> None:
    prov = result["provenance"]
    print(
        f"[{result['iteration']} {result['candidate_id']}] mode={result['mode']} "
        f"branches={prov['num_branches_evaluated']} device={prov['device']} ({prov['gpu_name']}) "
        f"wall={prov['wall_seconds']}s peak_vram={prov['peak_vram_mb']}MB v42_pkg={result['used_v42_package']}"
    )
    core = result.get("v42_core")
    if core:
        n2 = core["n2_moonlit_dusk"]
        n2r = n2["repaired_v42"]["overall"]
        n2nv = n2.get("negative_controls", {}).get("naive_weight_average", {}).get("overall")
        naive_str = f"{n2nv['dusk_canary']['min']:.4f}" if isinstance(n2nv, Mapping) and "dusk_canary" in n2nv else "skipped"
        print(
            f"  N=2 moonlit+dusk: ens={n2r['ensemble_retention']['mean']:.4f} "
            f"(min={n2r['ensemble_retention']['min']:.4f}), dusk_min={n2r['dusk_canary']['min']:.4f}, "
            f"size={n2r['size_vs_summed_singles']:.3f}x summed | "
            f"naive_dusk_min={naive_str}"
        )
        n3r = core["n3_moonlit_dusk_candlelit"]["repaired_v42"]["overall"]
        print(
            f"  N=3 +candlelit  : ens={n3r['ensemble_retention']['mean']:.4f} "
            f"(min={n3r['ensemble_retention']['min']:.4f}), dusk_min={n3r['dusk_canary']['min']:.4f}, "
            f"size={n3r['size_vs_summed_singles']:.3f}x summed"
        )
    n10 = result.get("n10_battery")
    if n10:
        b = n10["base_v42"]["overall"]
        r = n10["repaired_v42"]["overall"]
        f8 = n10["scaled_fp8"]["overall"]
        f8_st = n10["scaled_fp8"].get("storage", {})
        uf8 = n10.get("unscaled_fp8_control", {}).get("overall")
        uf8_str = f"{uf8['min_combined_branch_retention']:.4f}" if isinstance(uf8, Mapping) else "skipped"
        aud = n10["audit_draws"]["repaired_v42"]["overall"]
        print(
            f"  N=10 base->rep  : min_comb={b['min_combined_branch_retention']:.4f} -> "
            f"{r['min_combined_branch_retention']:.4f} (ens={r['ensemble_retention']['mean']:.4f}, "
            f"dusk_min={r['dusk_canary']['min']:.4f}, size={r['size_vs_summed_singles']:.3f}x summed)"
        )
        print(
            f"  N=10 fp8/audit  : scaled_fp8_min={f8['min_combined_branch_retention']:.4f} "
            f"(comp={f8_st.get('compression_ratio', 0.0):.3f}x, unscaled={uf8_str}), "
            f"audit_min={aud['min_combined_branch_retention']:.4f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    cap_fracs = tuple(float(tok.strip()) for tok in args.repair_caps.split(",") if tok.strip())
    n10_ids = tuple(tok.strip() for tok in args.n10_sliders.split(",") if tok.strip())
    cfg = BatteryConfig(
        mode=args.mode,
        candidate=args.candidate,
        iteration_id=args.iteration_id,
        hypothesis=args.hypothesis,
        verdict=args.verdict,
        fit_branch_spec=args.fit_branch_spec,
        fp8_roundtrip_spec=args.fp8_roundtrip_spec,
        repair_metric_spec=args.repair_metric_spec,
        fp8_group_size=args.fp8_group_size,
        fp8_repair_floor=args.fp8_repair_floor,
        branch_ranges_spec=args.branch_ranges,
        device=args.device,
        weight_variant=args.weight_variant,
        cache_dir=args.cache_dir,
        model_dir=args.model_dir,
        activation_dir=args.activation_dir,
        reuse_activations_dir=args.reuse_activations_dir,
        train_rows=args.train_rows,
        held_rows=args.held_rows,
        audit_rows=args.audit_rows,
        width=args.width,
        height=args.height,
        synthetic_activations=args.synthetic_activations,
        mini_branches=args.mini_branches,
        synthetic_seed=args.synthetic_seed,
        floor_target=args.floor_target,
        anchor_weight=args.anchor_weight,
        ridge=args.ridge,
        tsvd_rtol=args.tsvd_rtol,
        fp8_mode=args.fp8_mode,
        incremental_steps=args.incremental_steps,
        repair_cap_fractions=cap_fracs,
        require_v42_package=args.require_v42_package,
        skip_killed_controls=args.skip_killed_controls,
        full_per_branch=args.full_per_branch,
        n10_sliders=n10_ids,
    )
    result = run_battery(cfg)
    atomic_write_json(args.out, result)
    _print_concise_summary(result)
    print(f"[{result['iteration']} {result['candidate_id']}] Wrote finite result JSON -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
