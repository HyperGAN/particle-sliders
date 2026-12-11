"""Searched serving alpha: the artifact field, its writer and the runtime rule.

A fit searches the dose at which its slider is best. That answer is stored in
the artifact's embedded metadata record, beside and distinct from the
adapter's internal ``geometry.alpha``::

    "alpha": 3.03125,
    "alpha_detail": {"format": "alpha-calibration-v1", "method": "fit-sweep+ranking",
                     "gain": 0.67625, "intact": true, "confirmation": "mixed",
                     "sweep": [[0.75, 0.17125], [1.0, 0.27125]]}

Every runtime serves ``effective_dose = strength * alpha``, so strength 1.0 is
the searched best on every model. The alpha is never folded into weights: the
RAW tensors stay the training record, and a stamped copy differs only in its
metadata header.

An artifact counts as calibrated only when it carries ``alpha_detail``. Older
text exports already hold a top-level ``alpha`` that runtimes multiplied by
hand, so that bare number alone is legacy: such files load at alpha 1.0, as
they always have, with a loud uncalibrated warning.

This module has no third-party dependencies, so converters and samplers can
use it without torch.
"""

from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import struct
import tempfile
import warnings

FORMAT = "alpha-calibration-v1"
ALPHA = "alpha"
DETAIL = "alpha_detail"
CONFIRMATIONS = ("passed", "failed", "mixed", "not-run")
# Embedded metadata keys used by slider families. The calibration lives in the
# family's own record, so one artifact never carries two competing values.
FAMILY_KEYS = ("text_vibe", "text_distillation", "audio_slider", "anima", "conceptmod",
               "response_backend", "merge")
MAX_HEADER = 100 * 1024 * 1024

log = logging.getLogger(__name__)


class UncalibratedWarning(UserWarning):
    """An artifact without a searched alpha is being served at its raw dose."""


@dataclass(frozen=True)
class Calibration:
    alpha: float
    detail: dict | None

    @property
    def calibrated(self):
        return self.detail is not None

    @property
    def confirmation(self):
        return self.detail["confirmation"] if self.detail else None

    def dose(self, strength):
        return effective_dose(strength, self.alpha)

    def fields(self):
        if self.detail is None:
            raise ValueError("A legacy artifact has no calibration fields to write")
        return {ALPHA: self.alpha, DETAIL: dict(self.detail)}


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def confirmation_status(intact):
    """Summarize per-pair intactness on a held-out confirmation set."""
    flags = [bool(item) for item in intact]
    if not flags:
        return "not-run"
    if all(flags):
        return "passed"
    return "failed" if not any(flags) else "mixed"


def calibrate(alpha, *, method, gain=None, intact=None, confirmation="not-run", sweep=(), **extra):
    """Build the validated ``alpha`` and ``alpha_detail`` fields for an artifact record."""
    detail = dict(extra, format=FORMAT, method=method, gain=gain, intact=intact,
                  confirmation=confirmation, sweep=[list(point) for point in sweep])
    return validate({ALPHA: alpha, DETAIL: detail})


def uncalibrated(method="none"):
    """The explicit record for a fit that ran no search: strength 1.0 is the raw dose."""
    return calibrate(1.0, method=method)


def validate(record):
    """Check the calibration fields of a metadata record and return just those fields."""
    alpha = _number(record.get(ALPHA), "Calibrated alpha", positive=True)
    detail = record.get(DETAIL)
    if not isinstance(detail, dict):
        raise ValueError("Calibrated artifacts need an alpha_detail record")
    if detail.get("format") != FORMAT:
        raise ValueError("Unsupported alpha calibration format")
    method = detail.get("method")
    if not isinstance(method, str) or not method:
        raise ValueError("Alpha calibration needs a method")
    if method == "none" and alpha != 1.0:
        raise ValueError("An unsearched artifact must record alpha 1.0")
    if detail.get("gain") is not None:
        _number(detail["gain"], "Calibration gain")
    if detail.get("intact") not in (None, True, False):
        raise ValueError("Calibration intactness must be a boolean")
    if detail.get("confirmation") not in CONFIRMATIONS:
        raise ValueError(f"Calibration confirmation must be one of {', '.join(CONFIRMATIONS)}")
    sweep = detail.get("sweep")
    if not isinstance(sweep, list):
        raise ValueError("Calibration sweep must be a list")
    for point in sweep:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("Calibration sweep points are [alpha, gain] pairs")
        _number(point[0], "Sweep alpha", positive=True)
        if point[1] is not None:
            _number(point[1], "Sweep gain")
    return {ALPHA: alpha, DETAIL: detail}


def read_calibration(record, *, source="artifact", warn=True):
    """Return the serving calibration of a metadata record.

    Records without ``alpha_detail`` are legacy: alpha 1.0, and a loud warning
    unless ``warn`` is false (internal search and training load raw on purpose).
    """
    if not isinstance(record, dict):
        raise ValueError("Artifact metadata must be a JSON object")
    if DETAIL not in record:
        if warn:
            warn_uncalibrated(source)
        return Calibration(1.0, None)
    fields = validate(record)
    return Calibration(fields[ALPHA], fields[DETAIL])


def warn_uncalibrated(source):
    message = (f"UNCALIBRATED SLIDER: {source} has no searched alpha. It is served at its raw dose "
               "(alpha 1.0), so strength 1.0 may be far from the fit's best. Stamp it with "
               "`python -m particle_sliders.calibration stamp` or refit to record the search.")
    log.warning(message)
    warnings.warn(message, UncalibratedWarning, stacklevel=3)


def effective_dose(strength, alpha):
    """The raw multiplier a runtime applies: strength is relative to the calibrated point."""
    return _number(strength, "Slider strength") * _number(alpha, "Calibrated alpha", positive=True)


def with_calibration(record, fields):
    """Return a copy of a metadata record with calibration fields set."""
    fields = validate(fields)
    return dict(record, **fields)


# Safetensors headers, read and rewritten without torch so tensor bytes never change.

def read_header(path):
    with open(path, "rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        if not 0 < size <= MAX_HEADER:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(handle.read(size))
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header")
    return header


def family_key(metadata):
    found = [key for key in FAMILY_KEYS if key in metadata]
    if len(found) != 1:
        raise ValueError("Expected exactly one slider metadata record in the artifact")
    return found[0]


def read_record(path, key=None):
    """Return ``(key, record)``: the slider family's embedded metadata record."""
    metadata = read_header(path).get("__metadata__") or {}
    key = key or family_key(metadata)
    record = json.loads(metadata[key])
    if not isinstance(record, dict):
        raise ValueError("Slider metadata record must be a JSON object")
    return key, record


def load_calibration(path, key=None, *, warn=True):
    """Read the serving calibration straight from a safetensors artifact.

    An artifact with no ``key`` record at all (a bare adapter) is uncalibrated.
    """
    if key is not None and key not in (read_header(path).get("__metadata__") or {}):
        return read_calibration({}, source=Path(path).name, warn=warn)
    _, record = read_record(path, key)
    return read_calibration(record, source=Path(path).name, warn=warn)


def stamp(source, destination, fields, key=None):
    """Write a new artifact whose metadata record carries ``fields``.

    Tensor bytes are copied unchanged; only the header's JSON metadata differs.
    """
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError("Calibrated artifacts are written to a new path")
    fields = validate(fields)
    with open(source, "rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        if not 0 < size <= MAX_HEADER:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(handle.read(size))
        metadata = dict(header.get("__metadata__") or {})
        key = key or family_key(metadata)
        record = json.loads(metadata[key])
        metadata[key] = json.dumps(dict(record, **fields), sort_keys=True, separators=(",", ":"))
        header["__metadata__"] = metadata
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
            try:
                out.write(struct.pack("<Q", len(encoded)))
                out.write(encoded)
                while chunk := handle.read(1 << 20):
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
                os.link(out.name, destination)
            finally:
                os.unlink(out.name)
    return destination


# Fit records -> calibration fields (backfill of artifacts published before the field).

def _json(path):
    with open(path) as handle:
        return json.load(handle)


def text_fit_calibration(fit, *, confirmation=None):
    """Rebuild a text fit's calibration from its committed records, without retraining.

    ``fit`` is the run's fit directory (result.json, strengths.json and, when
    present, confirmation.json). ``confirmation`` overrides the status when the
    confirmation record is kept elsewhere.
    """
    fit = Path(fit)
    report = _json(fit / "result.json")
    ranking = report.get("ranking") or {}
    schedule = report.get("schedule", ranking.get("schedule", "constant"))
    sweep = []
    if (fit / "strengths.json").is_file():
        rows = [row for row in _json(fit / "strengths.json") if row.get("schedule", schedule) == schedule]
        sweep = sorted([row["alpha"], row.get("gain")] for row in rows)
    if confirmation is None:
        record = report.get("confirmation")
        if record is None and (fit / "confirmation.json").is_file():
            record = _json(fit / "confirmation.json")
        confirmation = "not-run" if record is None else confirmation_of(record)
    return calibrate(report["alpha"], method="fit-sweep+ranking", gain=ranking.get("gain"),
                     intact=ranking.get("intact"), confirmation=confirmation, sweep=sweep,
                     schedule=schedule)


def confirmation_of(record):
    if isinstance(record, dict) and record.get("confirmation") in CONFIRMATIONS:
        return record["confirmation"]
    pairs = record.get("pairs") if isinstance(record, dict) else record
    if not isinstance(pairs, list) or not all(isinstance(p, dict) and "intact" in p for p in pairs):
        raise ValueError("Cannot read the confirmation outcome; pass --confirmation")
    return confirmation_status(p["intact"] for p in pairs)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(prog="python -m particle_sliders.calibration")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="print an artifact's serving calibration")
    inspect.add_argument("artifact")
    inspect.add_argument("--key")
    stamp_cmd = commands.add_parser("stamp", help="write a calibrated copy of a legacy artifact")
    stamp_cmd.add_argument("artifact")
    stamp_cmd.add_argument("output")
    stamp_cmd.add_argument("--key")
    stamp_cmd.add_argument("--from-text-fit", metavar="FIT_DIR")
    stamp_cmd.add_argument("--alpha", type=float)
    stamp_cmd.add_argument("--method", default="backfill")
    stamp_cmd.add_argument("--confirmation", choices=CONFIRMATIONS)
    args = parser.parse_args(argv)
    if args.command == "inspect":
        found = load_calibration(args.artifact, args.key)
        print(json.dumps({"calibrated": found.calibrated, ALPHA: found.alpha, DETAIL: found.detail}, indent=2))
        return 0
    if (args.from_text_fit is None) == (args.alpha is None):
        parser.error("give exactly one of --from-text-fit or --alpha")
    if args.from_text_fit:
        fields = text_fit_calibration(args.from_text_fit, confirmation=args.confirmation)
    else:
        fields = calibrate(args.alpha, method=args.method, confirmation=args.confirmation or "not-run")
    stamp(args.artifact, args.output, fields, args.key)
    print(json.dumps(fields, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
