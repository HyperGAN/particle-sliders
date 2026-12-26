"""Torch-free checks for weight delivery receipts and the files they describe."""

from __future__ import annotations

from hashlib import file_digest
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

EXPORT_V2 = "paired-up-v2"
RAW = "raw"
SCHEMA = "particle-sliders-weight-export-v1"


def _digest(path):
    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _check_report(record):
    cfg = record.get("config")
    report = record.get("report")
    if not isinstance(cfg, dict) or not isinstance(report, dict):
        raise ValueError("Missing calibration config or report")
    if (cfg.get("objective") not in ("paired", "paired-push")
            or cfg.get("basis") not in ("qr_normalized", "right_mul")
            or any(report.get(k) != cfg[k] for k in ("objective", "basis"))):
        raise ValueError("Calibration objective or basis mismatch")
    for name in ("alphas", "ridges", "damp_candidates"):
        values = cfg.get(name)
        if (not isinstance(values, (list, tuple)) or not values
                or any(not _number(v) or v < 0 for v in values)):
            raise ValueError(f"Invalid calibration {name}")
    if (max(cfg["alphas"]) > 1 or min(cfg["ridges"]) <= 0
            or type(cfg.get("folds")) is not int or cfg["folds"] < 2
            or any(not _number(cfg.get(k)) or cfg[k] <= 0
                   for k in ("max_branch_op", "max_rms", "min_scale"))
            or not _number(cfg.get("min_cv_improvement")) or not 0 <= cfg["min_cv_improvement"] < 1
            or not _number(cfg.get("min_gain_ratio")) or cfg["min_gain_ratio"] < 0):
        raise ValueError("Invalid calibration bounds")
    for key in ("num_sites", "num_examples", "num_groups", "branch_clamped_count"):
        if type(report.get(key)) is not int or report[key] < (0 if key == "branch_clamped_count" else 1):
            raise ValueError(f"Invalid calibration {key}")
    if (report["num_groups"] > report["num_examples"]
            or report["branch_clamped_count"] > report["num_sites"]):
        raise ValueError("Invalid calibration counts")
    n, groups = record.get("validation_examples"), record.get("validation_groups")
    if type(n) is not int or type(groups) is not int or not 0 <= groups <= n or bool(n) != bool(groups):
        raise ValueError("Invalid calibration validation counts")
    for key, available in (("cv_relative_mse", report["num_groups"] >= 2),
                            ("validation_orth_ratio", n > 0), ("validation_gain_ratio", n > 0)):
        if key not in report or (not available and report[key] is not None) or (
                available and (not _number(report[key]) or report[key] < 0)):
            raise ValueError(f"Invalid calibration {key}")
    for key in ("alpha", "ridge", "global_trust_multiplier", "rms_step", "max_branch_op_step", "damp_scale"):
        if not _number(report.get(key)) or report[key] < 0:
            raise ValueError(f"Invalid calibration {key}")
    if (report["alpha"] not in cfg["alphas"] or report["ridge"] not in cfg["ridges"]
            or not 0 < report["global_trust_multiplier"] <= 1):
        raise ValueError("Weight export does not match calibration settings")
    if "fallback" not in report or report["fallback"] not in (None, "identity"):
        raise ValueError("Invalid calibration fallback")
    identity = report["fallback"] == "identity"
    if (record["reason"] != report["fallback"]
            or record.get("status") != ("identity" if identity else "calibrated")):
        raise ValueError("Weight export conflicts with calibration report")
    if identity:
        if any(report[k] for k in ("damp_scale", "rms_step", "max_branch_op_step")):
            raise ValueError("Identity export has a nonzero correction")
    else:
        cv = report["cv_relative_mse"]
        if ((cv is not None and cv >= 1 - cfg["min_cv_improvement"])
                or report["damp_scale"] <= 0
                or report["damp_scale"] not in (cfg["damp_candidates"] if n else (1,))
                or (n and report["validation_gain_ratio"] < cfg["min_gain_ratio"])):
            raise ValueError("Export did not pass the calibration gates")


def _validate(record, policy):
    if (not isinstance(record, dict) or policy not in (RAW, EXPORT_V2)
            or record.get("policy") != policy or record.get("schema") != SCHEMA
            or "reason" not in record or "report" not in record):
        raise ValueError("Invalid weight export policy or schema")
    if policy == RAW:
        if record.get("status") != RAW or record["report"] is not None or record["reason"] is not None:
            raise ValueError("Unexpected calibration in raw delivery")
    else:
        _check_report(record)
    json.dumps(record, allow_nan=False)


def receipt_path(path):
    return Path(str(path) + ".export-v2.json")


def write_receipt(path, receipt):
    """Atomically bind a completed native file to its calibration report."""
    record = dict(receipt, sha256=_digest(path))
    _validate(record, record.get("policy"))
    dst = receipt_path(path)
    with NamedTemporaryFile(dir=dst.parent, prefix="." + dst.name, delete=False) as file:
        tmp = Path(file.name)
        try:
            file.write((json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode())
            file.flush()
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
    return record


def verify_receipt(path, *, policy=EXPORT_V2):
    """Require the requested policy and exact delivery bytes before reuse."""
    record = json.loads(receipt_path(path).read_bytes())
    _validate(record, policy)
    if record.get("sha256") != _digest(path):
        raise ValueError("Delivered adapter SHA-256 differs from its weight export receipt")
    return record
