#!/usr/bin/env python3
"""Deterministic living-report compiler for the Anima raw ParticleGAN unified_v20 study.

Reads compact per-run evaluation receipts under
``reports/anima-unified-v20-study/runs/*.json``, optional Tier J2 receipts under
``reports/anima-unified-v20-study/tier_j2/*.json``, and optional ``budget-ledger.json``
to deterministically regenerate:
1. ``reports/anima-unified-v20-study.md`` (all 8 sections)
2. Compact matplotlib PNG plots in ``reports/anima-unified-v20-study/assets/plots/``
3. Compact 256px JPEG contact sheets (<120 KB each) in
   ``reports/anima-unified-v20-study/assets/grids/`` when render dirs are available
4. Optional compact PR summary markdown (``--pr-summary-out``) for ``gh pr comment``
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.anima_raw_v20.evaluate_run import (  # noqa: E402
    DEFAULT_BUDGET_USD,
    DEFAULT_FIXED_SCALES,
    DEFAULT_REPORTS_DIR,
    DEFAULT_STUDY_ROOT,
    NORMAL_BUDGET_STEP,
    scale_tag,
    step_dir_name,
)

DEFAULT_REPORT_MD = REPO_ROOT / "reports" / "anima-unified-v20-study.md"
GRID_TILE_PX = 256
GRID_MAX_BYTES = 120 * 1024
DEFAULT_FILMSTRIP_STEPS: tuple[int, ...] = (128, 256, 448, 1024, 2048)

PLANNED_MATRIX: tuple[dict[str, str], ...] = (
    {
        "wave": "1",
        "config_id": "A_baseline_joint2",
        "formulation": "Joint2Game (softmax router, sigma=0.15, 20-iter SN antisym critic)",
        "prior": "Table [256, 4] (dense softmax)",
        "purpose": "Current origin/develop Anima baseline",
    },
    {
        "wave": "1",
        "config_id": "B_raw_v20_minimal",
        "formulation": "RawV20Game (zero special cases, plain norm-less critic, sigma=0)",
        "prior": "particles, N=256, z=4, sigma_rel=0.0",
        "purpose": "Simplest zero-special-cases raw unified_v20 baseline",
    },
    {
        "wave": "2",
        "config_id": "C_raw_v20_N2048",
        "formulation": "RawV20Game (plain norm-less critic)",
        "prior": "particles, N=2048, z=4, sigma_rel=0.0",
        "purpose": "Knob 1: 8x more particles (sparse row updates)",
    },
    {
        "wave": "2",
        "config_id": "D_raw_v20_mog",
        "formulation": "RawV20Game (plain norm-less critic)",
        "prior": "mog, N=400, z=4, sigma_rel=0.025",
        "purpose": "Knob 2: native ParticleGAN MoG prior",
    },
    {
        "wave": "3",
        "config_id": "E_raw_v20_z32",
        "formulation": "RawV20Game (plain norm-less critic)",
        "prior": "particles, N=256, z=32, sigma_rel=0.0",
        "purpose": "Knob 3: 8x larger latent z_dim",
    },
    {
        "wave": "3",
        "config_id": "F_raw_v20_mog_z32",
        "formulation": "RawV20Game (plain norm-less critic)",
        "prior": "mog, N=400, z=32, sigma_rel=0.025",
        "purpose": "Combo 1: MoG + larger z_dim",
    },
    {
        "wave": "4",
        "config_id": "G_raw_v20_mog_N2048_z32",
        "formulation": "RawV20Game (plain norm-less critic)",
        "prior": "mog, N=2048, z=32, sigma_rel=0.025",
        "purpose": "Combo 2: MoG + more particles + larger z_dim",
    },
    {
        "wave": "4",
        "config_id": "H1_raw_v20_noprior",
        "formulation": "RawV20Game (plain norm-less critic, deterministic LoRA)",
        "prior": "none (ablation control)",
        "purpose": "Control ablation: isolates direct-prior vs norm-less critic",
    },
    {
        "wave": "4",
        "config_id": "H2_raw_v20_sigma015",
        "formulation": "RawV20Game (plain norm-less critic, noise_sigma=0.15)",
        "prior": "particles, N=256, z=4, noise_sigma=0.15",
        "purpose": "Control ablation: isolates noise-residual injection",
    },
    {
        "wave": "6",
        "config_id": "E2_raw_v20_z64",
        "formulation": "RawV20Game (plain norm-less critic)",
        "prior": "particles, N=256, z=64, sigma_rel=0.0",
        "purpose": "Wave 6 follow-up: scale z_dim 4 -> 32 -> 64 (upper <=64 edge)",
    },
    {
        "wave": "6",
        "config_id": "E3_raw_v20_z32_B4_d36",
        "formulation": "RawV20Game (plain norm-less critic, B=4, d_lr_mult=36)",
        "prior": "particles, N=256, z=32, sigma_rel=0.0",
        "purpose": "Wave 6 follow-up: 3.1x cond_ot pull + awake D past step_scale=0.15",
    },
)

PLOT_PALETTE: tuple[str, ...] = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#e377c2",
    "#8c564b",
    "#7f7f7f",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


def _fmt(val: float | int | None, digits: int = 2, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "—"
    if isinstance(val, int) and digits == 0:
        return f"{val}{suffix}"
    return f"{float(val):.{digits}f}{suffix}"


def _fmt_pct(val: float | None, digits: int = 0) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{float(val) * 100.0:.{digits}f}%"


def _load_runs(reports_dir: Path, subdir: str = "runs") -> list[dict[str, Any]]:
    runs_dir = reports_dir / subdir
    if not runs_dir.is_dir():
        return []
    docs: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and doc.get("schema") == "anima-raw-v20-eval-v1":
            doc = dict(doc, _receipt_file=path.name)
            docs.append(doc)
    docs.sort(key=lambda d: (str(d.get("concept", "")), str(d.get("config_id", "")), int(d.get("seed", 0))))
    return docs


def _load_tier_j2(reports_dir: Path) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for subdir in ("tier_j2_decisions", "tier_j2"):
        j2_dir = reports_dir / subdir
        if not j2_dir.is_dir():
            continue
        for path in sorted(j2_dir.glob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and doc.get("schema") == "anima-raw-v20-tier-j2-v1":
                docs.append(doc)
    return docs


def _load_budget_ledger(ledger_path: Path | None, runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if ledger_path is not None and ledger_path.is_file():
        doc = json.loads(ledger_path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and "caps" in doc and "accounting" in doc:
            return {
                "source": str(ledger_path),
                "usd_limit": float(doc["caps"].get("usd_limit", DEFAULT_BUDGET_USD)),
                "usd_spent": float(doc["accounting"].get("usd_spent", 0.0)),
                "usd_reserved": float(doc["accounting"].get("usd_reserved", 0.0)),
                "judge_calls_spent": int(doc["accounting"].get("judge_calls_spent", 0)),
                "max_judge_calls": int(doc["caps"].get("max_judge_calls", 0)),
            }
    # Fallback: aggregate from run receipts
    total_usd = 0.0
    total_calls = 0
    total_hits = 0
    usd_limit = DEFAULT_BUDGET_USD
    for r in runs:
        judge = r.get("judge") or {}
        cs = judge.get("cost_summary") or {}
        total_usd += float(cs.get("usd_spent") or 0.0)
        total_calls += int(cs.get("judge_calls") or 0)
        total_hits += int(cs.get("judge_cache_hits") or 0)
        bl = judge.get("budget_ledger") or {}
        if isinstance(bl.get("caps"), dict) and bl["caps"].get("usd_limit") is not None:
            usd_limit = float(bl["caps"]["usd_limit"])
    return {
        "source": "run_receipts",
        "usd_limit": usd_limit,
        "usd_spent": round(total_usd, 6),
        "usd_reserved": 0.0,
        "judge_calls_spent": total_calls,
        "judge_cache_hits": total_hits,
        "max_judge_calls": 0,
    }


# ---------------------------------------------------------------------------
# Plotting (matplotlib primary, pure-PIL fallback if matplotlib is unavailable)
# ---------------------------------------------------------------------------


def _try_import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        return None


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _pil_line_chart(
    out_path: Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    series: Sequence[tuple[str, Sequence[float], Sequence[float], str]],
    width: int = 860,
    height: int = 440,
) -> Path:
    """Pure-PIL fallback plotter producing a valid labeled PNG when matplotlib is absent."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    left, top, right, bottom = 75, 45, width - 210, height - 55
    draw.rectangle([left, top, right, bottom], outline=(40, 40, 40), width=2)
    draw.text((left, 14), title, fill=(20, 20, 20), font=font)
    draw.text(((left + right) // 2 - 40, height - 24), xlabel, fill=(40, 40, 40), font=font)
    draw.text((8, (top + bottom) // 2), ylabel[:12], fill=(40, 40, 40), font=font)

    all_x = [x for _, xs, _, _ in series for x in xs]
    all_y = [y for _, _, ys, _ in series for y in ys]
    if all_x and all_y:
        xmin, xmax = min(all_x), max(all_x)
        ymin, ymax = min(0.0, min(all_y)), max(1.0, max(all_y) * 1.05)
        if xmax <= xmin:
            xmax = xmin + 1.0
        if ymax <= ymin:
            ymax = ymin + 1.0
        for idx, (label, xs, ys, color) in enumerate(series):
            rgb = _hex_to_rgb(color)
            pts = []
            for x, y in zip(xs, ys):
                px = left + int((x - xmin) / (xmax - xmin) * (right - left))
                py = bottom - int((y - ymin) / (ymax - ymin) * (bottom - top))
                pts.append((px, py))
            if len(pts) >= 2:
                draw.line(pts, fill=rgb, width=3)
            for px, py in pts:
                draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=rgb)
            ly = top + 10 + idx * 18
            draw.line([(right + 12, ly + 5), (right + 28, ly + 5)], fill=rgb, width=3)
            draw.text((right + 34, ly), label[:24], fill=(20, 20, 20), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)
    return out_path


def _milestone_rows_ordered(run: Mapping[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    ms = run.get("milestones") or {}
    return sorted(((int(k), v) for k, v in ms.items()), key=lambda pair: pair[0])


def generate_plots(runs: Sequence[Mapping[str, Any]], plots_dir: Path) -> dict[str, Path]:
    """Generate the 4 study PNG plots (skipping cleanly when 0 runs exist)."""
    if not runs:
        return {}
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt = _try_import_matplotlib()

    # Focus primary plots on the primary concept (candlelit if present, else first concept).
    concepts = sorted({str(r["concept"]) for r in runs})
    primary_concept = "candlelit" if "candlelit" in concepts else concepts[0]
    primary_runs = [r for r in runs if str(r["concept"]) == primary_concept]

    generated: dict[str, Path] = {}

    # 1. trajectory_composite.png
    p1 = plots_dir / "trajectory_composite.png"
    if plt is not None:
        fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=130)
        for idx, run in enumerate(primary_runs):
            color = PLOT_PALETTE[idx % len(PLOT_PALETTE)]
            rows = _milestone_rows_ordered(run)
            xs_cal, ys_cal, xs_s1, ys_s1 = [], [], [], []
            for step, row in rows:
                c_val = (row.get("calibrated_heldout") or {}).get("composite")
                if c_val is not None:
                    xs_cal.append(step)
                    ys_cal.append(float(c_val))
                s1_val = (row.get("s1p00_heldout") or {}).get("composite")
                if s1_val is not None:
                    xs_s1.append(step)
                    ys_s1.append(float(s1_val))
            if xs_cal:
                ax.plot(xs_cal, ys_cal, marker="o", linewidth=2.0, color=color, label=f"{run['config_id']} (α*)")
            if xs_s1:
                ax.plot(xs_s1, ys_s1, marker="x", linewidth=1.1, linestyle="--", alpha=0.6, color=color)
        ax.axvline(NORMAL_BUDGET_STEP, color="#666666", linestyle=":", linewidth=1.2, label="Normal budget (448)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Training Steps (log2 scale)")
        ax.set_ylabel("Held-Out Composite Score (0–100)")
        ax.set_title(f"Training Trajectory & Overtraining Behavior ({primary_concept}) — solid=α*, dashed=s=1.0")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")
        fig.tight_layout()
        fig.savefig(p1)
        plt.close(fig)
    else:
        series = []
        for idx, run in enumerate(primary_runs):
            rows = _milestone_rows_ordered(run)
            xs = [math.log2(max(1, s)) for s, r in rows if (r.get("calibrated_heldout") or {}).get("composite") is not None]
            ys = [float(r["calibrated_heldout"]["composite"]) for _, r in rows if (r.get("calibrated_heldout") or {}).get("composite") is not None]
            series.append((str(run["config_id"]), xs, ys, PLOT_PALETTE[idx % len(PLOT_PALETTE)]))
        _pil_line_chart(p1, title=f"Trajectory Composite ({primary_concept})", xlabel="log2(steps)", ylabel="Composite", series=series)
    generated["trajectory_composite"] = p1

    # 2. trajectory_components.png (3-panel: Delta E, 1-Artifact, Preservation)
    p2 = plots_dir / "trajectory_components.png"
    if plt is not None:
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=130, sharex=True)
        panels = (
            ("mean_delta_e", "Concept Gain (ΔE)"),
            ("mean_one_minus_artifact", "Cleanliness (1 - Artifact)"),
            ("mean_preservation_min", "Preservation (min P)"),
        )
        for ax, (field, title) in zip(axes, panels):
            for idx, run in enumerate(primary_runs):
                color = PLOT_PALETTE[idx % len(PLOT_PALETTE)]
                rows = _milestone_rows_ordered(run)
                xs, ys = [], []
                for step, row in rows:
                    val = (row.get("calibrated_heldout") or {}).get(field)
                    if val is not None:
                        xs.append(step)
                        ys.append(float(val))
                if xs:
                    ax.plot(xs, ys, marker="o", linewidth=1.8, color=color, label=run["config_id"])
            ax.axvline(NORMAL_BUDGET_STEP, color="#666666", linestyle=":", linewidth=1.0)
            ax.set_xscale("log", base=2)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Steps")
            ax.grid(True, alpha=0.3)
        axes[0].legend(fontsize=7, loc="best")
        fig.suptitle(f"Decomposed Trajectory Signals at Calibrated α* ({primary_concept})", fontsize=11)
        fig.tight_layout()
        fig.savefig(p2)
        plt.close(fig)
    else:
        series = []
        for idx, run in enumerate(primary_runs):
            rows = _milestone_rows_ordered(run)
            xs = [math.log2(max(1, s)) for s, r in rows if (r.get("calibrated_heldout") or {}).get("mean_delta_e") is not None]
            ys = [float(r["calibrated_heldout"]["mean_delta_e"]) for _, r in rows if (r.get("calibrated_heldout") or {}).get("mean_delta_e") is not None]
            series.append((str(run["config_id"]), xs, ys, PLOT_PALETTE[idx % len(PLOT_PALETTE)]))
        _pil_line_chart(p2, title=f"Trajectory Components ΔE ({primary_concept})", xlabel="log2(steps)", ylabel="Delta E", series=series)
    generated["trajectory_components"] = p2

    # 3. scale_monotonicity.png (at t=448 and t=max_step)
    p3 = plots_dir / "scale_monotonicity.png"
    all_steps = sorted({int(k) for r in primary_runs for k in (r.get("milestones") or {}).keys()})
    target_steps = []
    if NORMAL_BUDGET_STEP in all_steps:
        target_steps.append(NORMAL_BUDGET_STEP)
    if all_steps and all_steps[-1] not in target_steps:
        target_steps.append(all_steps[-1])
    if not target_steps and all_steps:
        target_steps = [all_steps[0]]

    if plt is not None:
        ncols = max(1, len(target_steps))
        fig, axes = plt.subplots(2, ncols, figsize=(5.2 * ncols, 6.2), dpi=130, squeeze=False)
        for col, st in enumerate(target_steps):
            ax_e = axes[0][col]
            ax_q = axes[1][col]
            for idx, run in enumerate(primary_runs):
                color = PLOT_PALETTE[idx % len(PLOT_PALETTE)]
                ms = (run.get("milestones") or {}).get(str(st))
                if not ms:
                    continue
                by_s = ms.get("heldout_by_scale") or {}
                xs_e, ys_e, xs_q, ys_q = [], [], [], []
                for sc in DEFAULT_FIXED_SCALES:
                    row = by_s.get(scale_tag(sc))
                    if not row:
                        continue
                    if row.get("mean_e_on") is not None:
                        xs_e.append(sc)
                        ys_e.append(float(row["mean_e_on"]))
                    if row.get("mean_quality") is not None:
                        xs_q.append(sc)
                        ys_q.append(float(row["mean_quality"]))
                if xs_e:
                    ax_e.plot(xs_e, ys_e, marker="o", linewidth=1.8, color=color, label=run["config_id"])
                if xs_q:
                    ax_q.plot(xs_q, ys_q, marker="s", linewidth=1.8, color=color, label=run["config_id"])
            ax_e.set_title(f"Step {st}: Concept Strength E(s)")
            ax_e.set_ylabel("Mean E_on")
            ax_e.set_ylim(-0.05, 1.05)
            ax_e.grid(True, alpha=0.3)
            ax_q.set_title(f"Step {st}: Quality Factor Q(s)")
            ax_q.set_xlabel("Slider Scale s")
            ax_q.set_ylabel("Mean Q")
            ax_q.set_ylim(-0.05, 1.05)
            ax_q.grid(True, alpha=0.3)
        axes[0][0].legend(fontsize=7.5, loc="best")
        fig.suptitle(f"Scale Sweep Monotonicity ({primary_concept})", fontsize=11)
        fig.tight_layout()
        fig.savefig(p3)
        plt.close(fig)
    else:
        st = target_steps[-1] if target_steps else 0
        series = []
        for idx, run in enumerate(primary_runs):
            ms = (run.get("milestones") or {}).get(str(st)) or {}
            by_s = ms.get("heldout_by_scale") or {}
            xs, ys = [], []
            for sc in DEFAULT_FIXED_SCALES:
                row = by_s.get(scale_tag(sc)) or {}
                if row.get("mean_e_on") is not None:
                    xs.append(sc)
                    ys.append(float(row["mean_e_on"]))
            series.append((str(run["config_id"]), xs, ys, PLOT_PALETTE[idx % len(PLOT_PALETTE)]))
        _pil_line_chart(p3, title=f"Scale Monotonicity Step {st} ({primary_concept})", xlabel="Scale s", ylabel="Mean E_on", series=series)
    generated["scale_monotonicity"] = p3

    # 4. pareto_effect_quality.png
    p4 = plots_dir / "pareto_effect_quality.png"
    if plt is not None:
        fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=130)
        for idx, run in enumerate(primary_runs):
            color = PLOT_PALETTE[idx % len(PLOT_PALETTE)]
            ms_map = run.get("milestones") or {}
            steps_avail = sorted(int(k) for k in ms_map.keys())
            s_early = NORMAL_BUDGET_STEP if NORMAL_BUDGET_STEP in steps_avail else (steps_avail[0] if steps_avail else None)
            s_late = steps_avail[-1] if steps_avail else None
            pt_early = None
            pt_late = None
            if s_early is not None:
                c = (ms_map[str(s_early)].get("calibrated_heldout") or {})
                if c.get("mean_delta_e") is not None and c.get("mean_quality") is not None:
                    pt_early = (float(c["mean_delta_e"]), float(c["mean_quality"]))
                    ax.scatter([pt_early[0]], [pt_early[1]], color=color, marker="o", s=70, label=f"{run['config_id']} (t={s_early})")
            if s_late is not None and s_late != s_early:
                c = (ms_map[str(s_late)].get("calibrated_heldout") or {})
                if c.get("mean_delta_e") is not None and c.get("mean_quality") is not None:
                    pt_late = (float(c["mean_delta_e"]), float(c["mean_quality"]))
                    ax.scatter([pt_late[0]], [pt_late[1]], color=color, marker="*", s=130)
                    if pt_early is not None:
                        ax.annotate(
                            "",
                            xy=pt_late,
                            xytext=pt_early,
                            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.4, "alpha": 0.75},
                        )
        ax.set_xlabel("Mean Concept Gain ΔE (at calibrated α*)")
        ax.set_ylabel("Mean Quality & Preservation Factor Q")
        ax.set_title(f"Effect vs Quality Frontier ({primary_concept}) — circle=t448, star=t_final")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")
        fig.tight_layout()
        fig.savefig(p4)
        plt.close(fig)
    else:
        series = []
        for idx, run in enumerate(primary_runs):
            rows = _milestone_rows_ordered(run)
            xs, ys = [], []
            for _, row in rows:
                c = row.get("calibrated_heldout") or {}
                if c.get("mean_delta_e") is not None and c.get("mean_quality") is not None:
                    xs.append(float(c["mean_delta_e"]))
                    ys.append(float(c["mean_quality"]))
            series.append((str(run["config_id"]), xs, ys, PLOT_PALETTE[idx % len(PLOT_PALETTE)]))
        _pil_line_chart(p4, title=f"Effect vs Quality ({primary_concept})", xlabel="Delta E", ylabel="Quality Q", series=series)
    generated["pareto_effect_quality"] = p4

    return generated


# ---------------------------------------------------------------------------
# Compact 256px JPEG Contact Sheets (< 120 KB each)
# ---------------------------------------------------------------------------


def _save_bounded_jpeg(canvas: Image.Image, dest: Path, max_bytes: int = GRID_MAX_BYTES) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    current = canvas
    best_bytes: bytes | None = None
    for _ in range(5):
        for q in (85, 78, 70, 62, 54, 46, 38):
            buf = BytesIO()
            current.save(buf, format="JPEG", quality=q, optimize=True, progressive=True)
            raw = buf.getvalue()
            best_bytes = raw
            if len(raw) <= max_bytes:
                dest.write_bytes(raw)
                return dest
        # Still above budget (e.g., high-entropy fried noise grids): shrink iteratively.
        assert best_bytes is not None
        ratio = math.sqrt(max_bytes / float(len(best_bytes))) * 0.85
        scale = min(0.85, max(0.35, ratio))
        w = max(160, int(current.width * scale))
        h = max(120, int(current.height * scale))
        if (w, h) == current.size:
            break
        current = current.resize((w, h), Image.Resampling.LANCZOS)
    assert best_bytes is not None
    dest.write_bytes(best_bytes)
    return dest


def _build_contact_sheet(
    title: str,
    col_labels: Sequence[str],
    row_labels: Sequence[str],
    image_grid: Sequence[Sequence[Path | None]],
    dest: Path,
    tile_px: int = GRID_TILE_PX,
) -> Path | None:
    if not row_labels or not col_labels:
        return None
    has_any = any(p is not None and p.is_file() for row in image_grid for p in row)
    if not has_any:
        return None

    heading_h = 34
    col_h = 24
    row_label_w = 110
    width = row_label_w + len(col_labels) * tile_px
    height = heading_h + col_h + len(row_labels) * tile_px

    canvas = Image.new("RGB", (width, height), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((10, 10), title[:120], fill=(245, 245, 245), font=font)

    for c_idx, col_lbl in enumerate(col_labels):
        x = row_label_w + c_idx * tile_px
        draw.text((x + 6, heading_h + 4), col_lbl[:28], fill=(220, 226, 235), font=font)

    for r_idx, row_lbl in enumerate(row_labels):
        y = heading_h + col_h + r_idx * tile_px
        draw.text((6, y + tile_px // 2 - 6), row_lbl[:16], fill=(210, 215, 225), font=font)
        for c_idx, img_path in enumerate(image_grid[r_idx]):
            x = row_label_w + c_idx * tile_px
            if img_path is not None and img_path.is_file():
                with Image.open(img_path) as im:
                    thumb = im.convert("RGB").resize((tile_px, tile_px), Image.Resampling.LANCZOS)
                canvas.paste(thumb, (x, y))
            else:
                draw.rectangle([x + 2, y + 2, x + tile_px - 2, y + tile_px - 2], outline=(90, 90, 100))
                draw.text((x + 12, y + tile_px // 2 - 6), "missing", fill=(140, 140, 150), font=font)

    return _save_bounded_jpeg(canvas, dest)


def _resolve_render_root(run: Mapping[str, Any], runs_root: Path | None) -> Path | None:
    candidates: list[Path] = []
    if runs_root is not None:
        candidates.append(runs_root / str(run["run_id"]))
    if run.get("render_root"):
        candidates.append(Path(str(run["render_root"])))
    for cand in candidates:
        if (cand / "renders").is_dir():
            return cand / "renders"
    return None


def _select_representative_cases(heldout_ids: Sequence[str], max_rows: int = 4) -> list[str]:
    if len(heldout_ids) <= max_rows:
        return list(heldout_ids)
    # Pick 2 from first half (scaffolded) + 2 from second half (bare)
    half = len(heldout_ids) // 2
    picked = list(heldout_ids[:2]) + list(heldout_ids[half : half + 2])
    return picked[:max_rows]


def generate_grids(
    runs: Sequence[Mapping[str, Any]],
    grids_dir: Path,
    *,
    runs_root: Path | None = None,
) -> dict[str, Any]:
    """Generate compact JPEG contact sheets when render directories exist on disk."""
    out: dict[str, Any] = {"overtrain": [], "scales": [], "comparisons": []}
    if not runs:
        return out

    # Per-run overtraining filmstrips & scale-sweep grids
    for run in runs:
        renders = _resolve_render_root(run, runs_root)
        if renders is None:
            continue
        cid = str(run["config_id"])
        concept = str(run["concept"])
        heldout_ids = list((run.get("cases") or {}).get("heldout_ids") or [])
        rep_cases = _select_representative_cases(heldout_ids, max_rows=4)
        if not rep_cases:
            continue

        ms_steps = sorted(int(k) for k in (run.get("milestones") or {}).keys())
        film_steps = [s for s in DEFAULT_FILMSTRIP_STEPS if s in ms_steps]
        if not film_steps:
            film_steps = ms_steps[-5:]

        # 1. Overtraining filmstrip at calibrated alpha*
        col_labels = ["OFF (s=0)"] + [
            f"t={s} (a*={(run['milestones'][str(s)]['calibration']['alpha_star']):g})" for s in film_steps
        ]
        grid_paths: list[list[Path | None]] = []
        for case_id in rep_cases:
            row_p: list[Path | None] = [renders / "off" / "heldout" / f"{case_id}.png"]
            for s in film_steps:
                a_star = float(run["milestones"][str(s)]["calibration"]["alpha_star"])
                row_p.append(renders / step_dir_name(s) / "heldout" / scale_tag(a_star) / f"{case_id}.png")
            grid_paths.append(row_p)
        dest = grids_dir / f"grid_{cid}_{concept}_overtrain.jpg"
        built = _build_contact_sheet(
            f"Overtraining Filmstrip | {cid} | {concept}",
            col_labels,
            rep_cases,
            grid_paths,
            dest,
        )
        if built is not None:
            out["overtrain"].append({"config_id": cid, "concept": concept, "path": built})

        # 2. Scale-sweep grids at t=448 and t=final
        sweep_steps = []
        if NORMAL_BUDGET_STEP in ms_steps:
            sweep_steps.append(NORMAL_BUDGET_STEP)
        if ms_steps and ms_steps[-1] not in sweep_steps:
            sweep_steps.append(ms_steps[-1])
        for st in sweep_steps:
            has_neg = (renders / step_dir_name(st) / "heldout" / scale_tag(-1.0)).is_dir()
            scales_cols: list[float] = ([-1.0] if has_neg else []) + list(DEFAULT_FIXED_SCALES)
            s_labels = [f"s={sc:g}" for sc in scales_cols]
            s_grid: list[list[Path | None]] = []
            for case_id in rep_cases:
                r_paths: list[Path | None] = []
                for sc in scales_cols:
                    if sc == 0.0:
                        r_paths.append(renders / "off" / "heldout" / f"{case_id}.png")
                    else:
                        r_paths.append(renders / step_dir_name(st) / "heldout" / scale_tag(sc) / f"{case_id}.png")
                s_grid.append(r_paths)
            s_dest = grids_dir / f"grid_{cid}_{concept}_scales_s{st}.jpg"
            s_built = _build_contact_sheet(
                f"Scale Sweep | {cid} | {concept} | step {st}",
                s_labels,
                rep_cases,
                s_grid,
                s_dest,
            )
            if s_built is not None:
                out["scales"].append({"config_id": cid, "concept": concept, "step": st, "path": s_built})

    # 3. Head-to-head side-by-side comparison grids per concept (OFF | Baseline | Raw v20 | Top variants)
    by_concept: dict[str, list[Mapping[str, Any]]] = {}
    for run in runs:
        by_concept.setdefault(str(run["concept"]), []).append(run)

    for concept, c_runs in sorted(by_concept.items()):
        with_renders = [(r, _resolve_render_root(r, runs_root)) for r in c_runs]
        with_renders = [(r, rr) for r, rr in with_renders if rr is not None]
        if len(with_renders) < 2:
            continue

        # Order: A_baseline_joint2, B_raw_v20_minimal, then top remaining by y_peak (up to 4 configs)
        priority_ids = ["A_baseline_joint2", "B_raw_v20_minimal"]
        chosen: list[tuple[Mapping[str, Any], Path]] = []
        for pid in priority_ids:
            for item in with_renders:
                if item[0]["config_id"] == pid and item not in chosen:
                    chosen.append(item)
        remaining = [item for item in with_renders if item not in chosen]
        remaining.sort(
            key=lambda item: float(((item[0].get("trajectory") or {}).get("calibrated") or {}).get("y_peak") or -1.0),
            reverse=True,
        )
        chosen.extend(remaining[: max(0, 4 - len(chosen))])

        rep_cases = _select_representative_cases(
            list((chosen[0][0].get("cases") or {}).get("heldout_ids") or []), max_rows=4
        )
        common_steps = sorted(
            set.intersection(*(set(int(k) for k in (r.get("milestones") or {}).keys()) for r, _ in chosen))
        )
        comp_steps = []
        if NORMAL_BUDGET_STEP in common_steps:
            comp_steps.append(NORMAL_BUDGET_STEP)
        if common_steps and common_steps[-1] not in comp_steps:
            comp_steps.append(common_steps[-1])

        for st in comp_steps:
            cols = ["OFF (s=0)"] + [
                f"{r['config_id']} (a*={r['milestones'][str(st)]['calibration']['alpha_star']:g})"
                for r, _ in chosen
            ]
            c_grid: list[list[Path | None]] = []
            for case_id in rep_cases:
                row_p: list[Path | None] = [chosen[0][1] / "off" / "heldout" / f"{case_id}.png"]
                for r, rr in chosen:
                    a_star = float(r["milestones"][str(st)]["calibration"]["alpha_star"])
                    row_p.append(rr / step_dir_name(st) / "heldout" / scale_tag(a_star) / f"{case_id}.png")
                c_grid.append(row_p)
            c_dest = grids_dir / f"grid_comparison_{concept}_s{st}.jpg"
            c_built = _build_contact_sheet(
                f"Head-to-Head Comparison | {concept} | step {st}",
                cols,
                rep_cases,
                c_grid,
                c_dest,
            )
            if c_built is not None:
                out["comparisons"].append({"concept": concept, "step": st, "path": c_built})

    return out


# ---------------------------------------------------------------------------
# Markdown Renderer (all 8 sections + compact PR summary)
# ---------------------------------------------------------------------------


def _rel_asset(report_md_path: Path, asset_path: Path) -> str:
    return os.path.relpath(asset_path.resolve(), report_md_path.resolve().parent).replace(os.sep, "/")


def _leader_for_runs(runs: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    scored = [
        r
        for r in runs
        if ((r.get("trajectory") or {}).get("calibrated") or {}).get("y_peak") is not None
    ]
    if not scored:
        return None
    return max(
        scored,
        key=lambda r: (
            float(r["trajectory"]["calibrated"]["y_final"] or 0.0),
            float(r["trajectory"]["calibrated"]["y_peak"] or 0.0),
        ),
    )


def _render_leaderboard_table(runs: Sequence[Mapping[str, Any]], *, mode: str = "calibrated") -> list[str]:
    if not runs:
        return [
            "_No completed evaluation runs yet. Leaderboard rows will populate automatically as runs finish._"
        ]
    header = (
        "| Config | Concept | Peak (`@t`) | `@448` | `@2048` | `R_over` | `MaxDD` | "
        "`Mono_step τ` | `T_80` | `AULC` | `Mono_scale ρ` | `ΔE` | `1-Art` | `Preserv` | `Pass%` | "
        "`α* (448/final)` | `α* drift` |"
    )
    sep = (
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | :---: | ---: |"
    )
    lines = [header, sep]
    ordered = sorted(
        runs,
        key=lambda r: (
            str(r.get("concept", "")),
            -float((((r.get("trajectory") or {}).get(mode) or {}).get("y_final")) or -1.0),
            str(r.get("config_id", "")),
        ),
    )
    for r in ordered:
        traj = (r.get("trajectory") or {}).get(mode) or {}
        ms_map = r.get("milestones") or {}
        t_final = traj.get("t_final")
        final_ms = ms_map.get(str(t_final)) if t_final is not None else None
        final_panel = (final_ms or {}).get("calibrated_heldout" if mode == "calibrated" else "s1p00_heldout") or {}
        final_mono = (final_ms or {}).get("scale_monotonicity") or {}

        a_448 = ((ms_map.get(str(NORMAL_BUDGET_STEP)) or {}).get("calibration") or {}).get("alpha_star")
        a_fin = ((final_ms or {}).get("calibration") or {}).get("alpha_star")
        peak_str = (
            f"{_fmt(traj.get('y_peak'), 1)} (`{traj['t_peak']}`)"
            if traj.get("y_peak") is not None
            else "—"
        )
        alpha_str = f"{_fmt(a_448, 2)} / {_fmt(a_fin, 2)}"
        lines.append(
            f"| `{r['config_id']}` | `{r['concept']}` | {peak_str} | "
            f"{_fmt(traj.get('y_448'), 1)} | {_fmt(traj.get('y_final'), 1)} | "
            f"{_fmt(traj.get('r_overtrain'), 2)} | {_fmt(traj.get('max_dd'), 1)} | "
            f"{_fmt(traj.get('mono_step_tau'), 2)} | {_fmt(traj.get('t_80'), 0)} | "
            f"{_fmt(traj.get('aulc'), 1)} | {_fmt(final_mono.get('mono_scale_rho'), 2)} | "
            f"{_fmt(final_panel.get('mean_delta_e'), 2)} | {_fmt(final_panel.get('mean_one_minus_artifact'), 2)} | "
            f"{_fmt(final_panel.get('mean_preservation_min'), 2)} | {_fmt_pct(final_panel.get('struct_pass_rate'))} | "
            f"{alpha_str} | {_fmt(traj.get('alpha_star_drift'), 2)} |"
        )
    return lines


def render_report_markdown(
    runs: Sequence[Mapping[str, Any]],
    tier_j2_docs: Sequence[Mapping[str, Any]],
    budget: Mapping[str, Any],
    plots: Mapping[str, Path],
    grids: Mapping[str, Any],
    *,
    report_path: Path,
    notes_text: str | None = None,
    preflight_notes_text: str | None = None,
    v20_fidelity_audit_text: str | None = None,
    executive_findings_text: str | None = None,
    comparison_runs: Sequence[Mapping[str, Any]] = (),
    primary_cohort_label: str | None = None,
) -> str:
    completed_ids = {str(r["config_id"]) for r in runs}
    planned_count = len(PLANNED_MATRIX)
    completed_planned = sum(1 for row in PLANNED_MATRIX if row["config_id"] in completed_ids)
    leader = _leader_for_runs(runs)

    lines: list[str] = [
        "# Anima Raw ParticleGAN `unified_v20` Slider Study — Living Report",
        "",
        f"**Last Updated:** {_utc_now()}  ",
        "**Base Branch:** `origin/develop` (`particlegan==0.20.0`, `unified_v22`, `hypergan==2.10.0`, RAW weights, `ema_decay=None`; archived `0.19.x`/`unified_v21` and `0.18.1`/`unified_v20` controls preserved)  ",
        "**Base Model & Sampler:** `circlestone-labs/Anima:turbo-v1.1`, `512×512`, Euler 10 steps, CFG 1.0, shift 3.0  ",
        "**Checkpoints Evaluated:** `t ∈ {64, 128, 256, 448, 768, 1024, 1536, 2048}` (4.5× overtraining, constant LR)",
        "",
        "---",
        "",
        "## 1. Live Status & Executive Findings",
        "",
        f"- **Campaign Progress:** `{len(runs)}` completed evaluation receipt(s) (`{completed_planned}/{planned_count}` planned primary configs completed).",
        *(
            [f"- **Primary Evaluation Cohort:** `{primary_cohort_label}` (`{len(comparison_runs)}` preserved legacy `/v1/chat/completions` receipts in Section 3.3)."]
            if primary_cohort_label
            else []
        ),
        (
            f"- **OpenAI Decision API Budget (`psf-budget-ledger-v1`):** "
            f"`${budget['usd_spent']:.4f}` spent / `${budget['usd_limit']:.2f}` hard cap "
            f"(`{budget['judge_calls_spent']}` paid calls)."
        ),
    ]

    if leader is None:
        lines.extend(
            [
                "- **Current Leader:** _Pending first completed run (Wave 1: `A_baseline_joint2` vs `B_raw_v20_minimal`)._",
                "- **Overtraining Monotonicity Verdict:** _Pending evaluation._",
                "",
                "> [!NOTE]",
                "> This report is compiled deterministically from `reports/anima-unified-v20-study/runs/*.json` via `research/anima_raw_v20/update_report.py`. Raw full-resolution PNGs, checkpoints (`.safetensors`), and OpenAI call receipts stay off-git under `/nvme/dev/hypergan/runs/anima-unified-v20-study/` and are referenced by SHA-256.",
            ]
        )
    else:
        lt = leader["trajectory"]["calibrated"]
        mono_verdict = (
            "Monotonic / stable under overtraining"
            if (lt.get("r_overtrain") or 0.0) >= 0.90 and (lt.get("mono_step_tau") or 0.0) >= 0.50
            else (
                "Mild post-peak decay under overtraining"
                if (lt.get("r_overtrain") or 0.0) >= 0.75
                else "Overtraining degradation / collapse detected"
            )
        )
        lines.extend(
            [
                (
                    f"- **Current Leader (by final overtrained calibrated Composite):** "
                    f"`{leader['config_id']}` on `{leader['concept']}` — "
                    f"Peak `{_fmt(lt.get('y_peak'), 1)}` (`@t={lt.get('t_peak')}`), "
                    f"Final `{_fmt(lt.get('y_final'), 1)}` (`@t={lt.get('t_final')}`), "
                    f"`R_overtrain={_fmt(lt.get('r_overtrain'), 2)}`, "
                    f"`Mono_step τ={_fmt(lt.get('mono_step_tau'), 2)}`, "
                    f"`MaxDD={_fmt(lt.get('max_dd'), 1)}`."
                ),
                f"- **Overtraining Monotonicity Verdict:** {mono_verdict}.",
            ]
        )

    if executive_findings_text and executive_findings_text.strip():
        lines.extend(["", executive_findings_text.strip()])

    if preflight_notes_text and preflight_notes_text.strip():
        lines.extend(
            [
                "",
                "---",
                "",
                "## Pre-Flight Diagnostic Findings",
                "",
                preflight_notes_text.strip(),
            ]
        )

    if v20_fidelity_audit_text and v20_fidelity_audit_text.strip():
        lines.extend(
            [
                "",
                "---",
                "",
                "## Pure `unified_v20` Fidelity Audit",
                "",
                v20_fidelity_audit_text.strip(),
            ]
        )

    # Section 2: Experiment Matrix & Provenance
    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Experiment Matrix & Frozen Provenance",
            "",
            "| Wave | Config ID | Concept | Status | Formulation / Knobs | Prior | Teacher Cache SHA | GPU | Wall (min) | Purpose |",
            "| :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- | ---: | :--- |",
        ]
    )
    runs_by_cfg: dict[str, list[Mapping[str, Any]]] = {}
    for r in runs:
        runs_by_cfg.setdefault(str(r["config_id"]), []).append(r)
    seen_runs: set[tuple[str, str, int]] = set()
    for row in PLANNED_MATRIX:
        cid = row["config_id"]
        matched = runs_by_cfg.get(cid) or []
        if not matched:
            lines.append(
                f"| {row['wave']} | `{cid}` | `candlelit` | queued | {row['formulation']} | {row['prior']} | "
                f"— | — | — | {row['purpose']} |"
            )
            continue
        for r in matched:
            seen_runs.add((str(r["config_id"]), str(r["concept"]), int(r.get("seed", 0))))
            prov = r.get("provenance") or {}
            t_sha = str(prov.get("teacher_cache_sha256") or "")[:12] or "—"
            gpu = str(prov.get("gpu_model") or "—")
            wall = _fmt(float(prov["wall_seconds"]) / 60.0, 1) if prov.get("wall_seconds") is not None else "—"
            lines.append(
                f"| {row['wave']} | `{cid}` | `{r['concept']}` | **completed** | {row['formulation']} | {row['prior']} | "
                f"`{t_sha}` | {gpu} | {wall} | {row['purpose']} |"
            )
    for r in runs:
        key = (str(r["config_id"]), str(r["concept"]), int(r.get("seed", 0)))
        if key in seen_runs:
            continue
        cid = str(r["config_id"])
        prov = r.get("provenance") or {}
        t_sha = str(prov.get("teacher_cache_sha256") or "")[:12] or "—"
        gpu = str(prov.get("gpu_model") or "—")
        wall = _fmt(float(prov["wall_seconds"]) / 60.0, 1) if prov.get("wall_seconds") is not None else "—"
        lines.append(
            f"| extra | `{cid}` | `{r['concept']}` | **completed** | `{r.get('formulation', '—')}` | "
            f"`{(r.get('config') or {}).get('prior_kind', '—')}` | `{t_sha}` | {gpu} | {wall} | Additional run |"
        )

    # Section 3: Main Leaderboard
    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Main Leaderboard",
            "",
            "**Primary Metric:** `CaseScore(c, s) = 100 * max(0, E_on - E_off) * Q`, where "
            "`Q = min(1 - A_overcook, max(0, 1 - max(0, A_overcook - A_off)/0.35), matched_scene, identity_preserved, background_preserved, 1[struct=pass])`. "
            "Calibrated `α*` is selected exclusively on the 4-case `search` split (zero heldout leakage) and frozen for the 8-case `heldout` split.",
            "",
            "### 3.1 Calibrated Operating Point (`α*` Frozen From `search`)",
            "",
            *_render_leaderboard_table(runs, mode="calibrated"),
            "",
            "### 3.2 Fixed Unit Scale (`s = 1.0`)",
            "",
            *_render_leaderboard_table(runs, mode="s1p00"),
        ]
    )
    if comparison_runs:
        comp_judge_ids = sorted({str((r.get("judge") or {}).get("judge_id") or "openai:gpt-4.1-mini") for r in comparison_runs})
        lines.extend(
            [
                "",
                f"### 3.3 Cross-Judge Comparison Cohort ({', '.join(f'`{j}`' for j in comp_judge_ids)} via `/v1/chat/completions`)",
                "",
                "_Preserved discrete-score `/v1/chat/completions` cohort for transparent cross-judge comparison against the primary continuous-probability `/v1/decisions` cohort above._",
                "",
                "#### Calibrated Operating Point (`α*` Frozen From `search`)",
                "",
                *_render_leaderboard_table(comparison_runs, mode="calibrated"),
                "",
                "#### Fixed Unit Scale (`s = 1.0`)",
                "",
                *_render_leaderboard_table(comparison_runs, mode="s1p00"),
            ]
        )

    # Section 4: Trajectory & Overtraining Plots
    lines.extend(["", "---", "", "## 4. Trajectory & Overtraining Plots", ""])
    if not plots:
        lines.append("_Plots (`trajectory_composite.png`, `trajectory_components.png`, `scale_monotonicity.png`, `pareto_effect_quality.png`) will appear here automatically after the first evaluated run._")
    else:
        plot_specs = (
            ("trajectory_composite", "Training Trajectory & Overtraining Monotonicity (Composite vs Steps)"),
            ("trajectory_components", "Decomposed Trajectory Signals (ΔE, Cleanliness 1-Artifact, Preservation)"),
            ("scale_monotonicity", "Scale-Sweep Monotonicity (t=448 & Overtrained Final)"),
            ("pareto_effect_quality", "Effect vs Quality Frontier & Overtraining Drift"),
        )
        for key, caption in plot_specs:
            path = plots.get(key)
            if path is not None and path.is_file():
                rel = _rel_asset(report_path, path)
                lines.extend([f"### {caption}", "", f"![{caption}]({rel})", ""])

    # Section 5: Per-Checkpoint Detailed Trajectory Tables
    lines.extend(["", "---", "", "## 5. Per-Checkpoint Detailed Trajectory Tables & Tier J0 Diagnostics", ""])
    if not runs:
        lines.append("_Per-checkpoint trajectory breakdowns will populate once runs are evaluated._")
    else:
        for r in runs:
            lines.extend(
                [
                    f"<details><summary><code>{r['config_id']}</code> ({r['concept']}, seed {r.get('seed', 0)}) — {len(r.get('milestones') or {})} checkpoints</summary>",
                    "",
                    "| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |",
                    "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for step, ms in _milestone_rows_ordered(r):
                cal = ms.get("calibrated_heldout") or {}
                s1 = ms.get("s1p00_heldout") or {}
                sm = ms.get("scale_monotonicity") or {}
                j0 = cal.get("j0") or {}
                vel = ms.get("velocity") or {}
                part = ms.get("inter_particle_spread") or {}
                neg = ms.get("negative_diagnostic") or {}
                a_star = (ms.get("calibration") or {}).get("alpha_star")
                lines.append(
                    f"| {step} | {_fmt(a_star, 2)} | {_fmt(cal.get('composite'), 1)} | "
                    f"{_fmt(s1.get('composite'), 1)} | {_fmt(cal.get('mean_delta_e'), 2)} | "
                    f"{_fmt(cal.get('mean_one_minus_artifact'), 2)} | {_fmt(cal.get('mean_preservation_min'), 2)} | "
                    f"{_fmt_pct(cal.get('struct_pass_rate'))} | {_fmt(sm.get('mono_scale_rho'), 2)} | "
                    f"{_fmt(j0.get('high_freq_edge_corr'), 2)} | {_fmt(j0.get('delta_clip'), 3)} | "
                    f"{_fmt(j0.get('hf_ratio'), 2)} | {_fmt(vel.get('residual_rms'), 3)} | "
                    f"{_fmt(vel.get('edit_cosine'), 3)} | {_fmt(part.get('mean_l1'), 3)} | "
                    f"{_fmt(neg.get('mean_delta_e'), 2)} |"
                )
            lines.extend(["", "</details>", ""])

    # Section 6: Tier J2 Blinded Pairwise & Native Tile Audit
    lines.extend(["", "---", "", "## 6. Tier J2 Blinded Pairwise Head-to-Head & Native 256×256 Tile Audit", ""])
    if not tier_j2_docs:
        lines.append("_Tier J2 confirmatory `gpt-4.1` order-swapped pairwise and 256×256 native tile audits run on finalists after primary screening._")
    else:
        for doc in tier_j2_docs:
            lines.extend(
                [
                    f"### Concept `{doc['concept']}` (scale mode: `{doc['scale_mode']}`, pairwise: `{doc['pairwise_judge_id']}`, tiles: `{doc['tile_judge_id']}`)",
                    "",
                ]
            )
            if doc.get("pairwise"):
                lines.extend(
                    [
                        "| Step | Anchor (A) | Challenger (B) | Wins A | Wins B | Ties | Order Flips | Consistency | Mean Margin (A−B) |",
                        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                    ]
                )
                for pw in doc["pairwise"]:
                    lines.append(
                        f"| {pw['step']} | `{pw['config_a']}` | `{pw['config_b']}` | "
                        f"{pw['wins_a']} | {pw['wins_b']} | {pw['ties']} | {pw['inconsistent']} | "
                        f"{_fmt_pct(pw.get('order_consistency_rate'))} | {_fmt(pw.get('mean_margin_a'), 3)} |"
                    )
                lines.append("")
            if doc.get("native_tiles"):
                lines.extend(
                    [
                        "| Step | Config | Scale | Native Tile Broken Mean ↓ | Tile Broken Max ↓ | Δ vs OFF | Tile Quality ↑ |",
                        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
                    ]
                )
                for tr in doc["native_tiles"]:
                    lines.append(
                        f"| {tr['step']} | `{tr['config_id']}` | {_fmt(tr.get('scale'), 2)} | "
                        f"{_fmt(tr.get('tile_broken_mean'), 3)} | {_fmt(tr.get('tile_broken_max'), 3)} | "
                        f"{_fmt(tr.get('tile_delta_mean'), 3)} | {_fmt(tr.get('tile_quality_mean'), 3)} |"
                    )
                lines.append("")

    # Section 7: Visual Sample Grids
    lines.extend(["", "---", "", "## 7. Visual Sample Grids (Compact 256px JPEG Contact Sheets)", ""])
    any_grids = bool(grids.get("comparisons") or grids.get("overtrain") or grids.get("scales"))
    if not any_grids:
        lines.append("_Compact 256px JPEG contact sheets (<120 KB each) for overtraining filmstrips, scale sweeps, and head-to-head comparisons will populate once Colab renders are downloaded._")
    else:
        if grids.get("comparisons"):
            lines.extend(["### Side-by-Side Head-to-Head Comparisons", ""])
            for item in grids["comparisons"]:
                rel = _rel_asset(report_path, item["path"])
                lines.extend(
                    [
                        f"**{item['concept']} — step {item['step']}**",
                        "",
                        f"![Comparison {item['concept']} step {item['step']}]({rel})",
                        "",
                    ]
                )
        if grids.get("overtrain"):
            lines.extend(["### Per-Config Overtraining Filmstrips", ""])
            for item in grids["overtrain"]:
                rel = _rel_asset(report_path, item["path"])
                lines.extend(
                    [
                        f"**`{item['config_id']}` ({item['concept']})**",
                        "",
                        f"![Overtraining {item['config_id']}]({rel})",
                        "",
                    ]
                )
        if grids.get("scales"):
            lines.extend(["### Scale-Sweep Grids", ""])
            for item in grids["scales"]:
                rel = _rel_asset(report_path, item["path"])
                lines.extend(
                    [
                        f"**`{item['config_id']}` ({item['concept']}, step {item['step']})**",
                        "",
                        f"![Scale sweep {item['config_id']} step {item['step']}]({rel})",
                        "",
                    ]
                )

    # Section 8: Append-Only Run Log & Observations
    lines.extend(["", "---", "", "## 8. Run Log & Observations", ""])
    if not runs:
        lines.append("- _Initialized living report scaffold. Ready for pre-flight sanity probe and Wave 1 (`A_baseline_joint2`, `B_raw_v20_minimal`)._")
    else:
        for r in sorted(runs, key=lambda d: str(d.get("evaluated_at", ""))):
            cal = (r.get("trajectory") or {}).get("calibrated") or {}
            cost = ((r.get("judge") or {}).get("cost_summary") or {}).get("usd_spent", 0.0)
            lines.append(
                f"- **{r.get('evaluated_at', '—')}** | `{r['run_id']}` (`{r['config_id']}` / `{r['concept']}`) | "
                f"Peak `{_fmt(cal.get('y_peak'), 1)}` (`@t={cal.get('t_peak')}`), "
                f"Final `{_fmt(cal.get('y_final'), 1)}` (`@t={cal.get('t_final')}`), "
                f"`R_overtrain={_fmt(cal.get('r_overtrain'), 2)}`, `Mono_step τ={_fmt(cal.get('mono_step_tau'), 2)}`, "
                f"`MaxDD={_fmt(cal.get('max_dd'), 1)}`, API `${float(cost):.4f}`."
            )
    if notes_text and notes_text.strip():
        lines.extend(["", "### Manual Study Notes", "", notes_text.strip()])

    lines.append("")
    return "\n".join(lines)


def render_pr_summary(
    runs: Sequence[Mapping[str, Any]],
    budget: Mapping[str, Any],
    *,
    report_rel_path: str = "reports/anima-unified-v20-study.md",
) -> str:
    """Compact PR comment/body summary ready for `gh pr comment` or `gh pr edit`."""
    leader = _leader_for_runs(runs)
    lines = [
        "## Anima Raw `unified_v20` Study — Living Summary",
        "",
        f"- **Updated:** {_utc_now()} | **Completed Runs:** `{len(runs)}` | "
        f"**OpenAI Spend:** `${budget['usd_spent']:.4f} / ${budget['usd_limit']:.2f}`",
    ]
    if leader is not None:
        lt = leader["trajectory"]["calibrated"]
        lines.append(
            f"- **Leader:** `{leader['config_id']}` (`{leader['concept']}`) — "
            f"Peak `{_fmt(lt.get('y_peak'), 1)}` (`@t={lt.get('t_peak')}`), "
            f"Final `{_fmt(lt.get('y_final'), 1)}`, `R_overtrain={_fmt(lt.get('r_overtrain'), 2)}`, "
            f"`Mono_step τ={_fmt(lt.get('mono_step_tau'), 2)}`"
        )
    else:
        lines.append("- **Status:** Scaffold initialized; awaiting Wave 1 results.")
    lines.extend(
        [
            "",
            *_render_leaderboard_table(runs, mode="calibrated"),
            "",
            f"Full report, plots, and sample grids: `{report_rel_path}`.",
            "",
        ]
    )
    return "\n".join(lines)


def update_report(
    *,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    report_md: Path = DEFAULT_REPORT_MD,
    budget_ledger_path: Path | None = None,
    runs_root: Path | None = None,
    pr_summary_out: Path | None = None,
) -> dict[str, Any]:
    reports_dir = Path(reports_dir).resolve()
    report_md = Path(report_md).resolve()
    decisions_runs = _load_runs(reports_dir, subdir="runs_decisions")
    chat_runs = _load_runs(reports_dir, subdir="runs")
    if decisions_runs:
        runs = decisions_runs
        comparison_runs = chat_runs
        j_ids = sorted({str((r.get("judge") or {}).get("judge_id") or "openai-decisions:gpt-6-luna") for r in decisions_runs})
        primary_cohort_label = f"{', '.join(j_ids)} (/v1/decisions, continuous probabilities)"
    else:
        runs = chat_runs
        comparison_runs = []
        primary_cohort_label = None
    tier_j2 = _load_tier_j2(reports_dir)
    ledger_path = budget_ledger_path or (DEFAULT_STUDY_ROOT / "budget-ledger.json")
    budget = _load_budget_ledger(ledger_path, runs)

    plots_dir = reports_dir / "assets" / "plots"
    grids_dir = reports_dir / "assets" / "grids"
    plots = generate_plots(runs, plots_dir)
    grids = generate_grids(runs, grids_dir, runs_root=runs_root)

    notes_path = reports_dir / "notes.md"
    notes_text = notes_path.read_text(encoding="utf-8") if notes_path.is_file() else None
    preflight_notes_path = reports_dir / "preflight_notes.md"
    preflight_notes_text = (
        preflight_notes_path.read_text(encoding="utf-8") if preflight_notes_path.is_file() else None
    )
    fidelity_audit_path = reports_dir / "v20_fidelity_audit.md"
    fidelity_audit_text = (
        fidelity_audit_path.read_text(encoding="utf-8") if fidelity_audit_path.is_file() else None
    )
    exec_findings_path = reports_dir / "executive_findings.md"
    exec_findings_text = (
        exec_findings_path.read_text(encoding="utf-8") if exec_findings_path.is_file() else None
    )

    md_text = render_report_markdown(
        runs,
        tier_j2,
        budget,
        plots,
        grids,
        report_path=report_md,
        notes_text=notes_text,
        preflight_notes_text=preflight_notes_text,
        v20_fidelity_audit_text=fidelity_audit_text,
        executive_findings_text=exec_findings_text,
        comparison_runs=comparison_runs,
        primary_cohort_label=primary_cohort_label,
    )
    _atomic_write_text(report_md, md_text)

    pr_summary_path: Path | None = None
    if pr_summary_out is not None:
        pr_summary_path = _atomic_write_text(
            Path(pr_summary_out),
            render_pr_summary(runs, budget),
        )

    return {
        "report_md": str(report_md),
        "runs_count": len(runs),
        "comparison_runs_count": len(comparison_runs),
        "tier_j2_count": len(tier_j2),
        "plots": {k: str(v) for k, v in plots.items()},
        "grids_count": sum(len(v) for v in grids.values()),
        "pr_summary": str(pr_summary_path) if pr_summary_path is not None else None,
        "budget": budget,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="update_report",
        description="Compile evaluation receipts into the living Anima unified_v20 PR report.",
    )
    p.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    p.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    p.add_argument("--budget-ledger", type=Path, default=None)
    p.add_argument("--runs-root", type=Path, default=DEFAULT_STUDY_ROOT / "runs")
    p.add_argument("--pr-summary-out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = update_report(
        reports_dir=args.reports_dir,
        report_md=args.report_md,
        budget_ledger_path=args.budget_ledger,
        runs_root=args.runs_root,
        pr_summary_out=args.pr_summary_out,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
