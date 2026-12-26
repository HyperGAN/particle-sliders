"""ParticleGAN identity shared by the numerical host and portable RAW readers."""
import hashlib
import json
from pathlib import Path

_REFERENCE = json.loads(Path(__file__).with_name("engine_release.json").read_text())
PG_VERSION = _REFERENCE["version"]
PG_SOURCE_PROFILE = _REFERENCE["source_profile"]
PG_WHEEL_SHA256 = _REFERENCE["wheel_sha256"]
PG_SOURCE_COMMIT = _REFERENCE["source_commit"]
PG_SOURCES_SHA256 = hashlib.sha256(
    json.dumps(_REFERENCE["python_sources"], sort_keys=True, allow_nan=False).encode()
).hexdigest()
DEFAULT_PRESET = "unified_v22"
_RAW_PRESETS = {
    "0.16.2": "unified_v17",
    "0.17.0": "unified_v17",
    "0.18.0": "unified_v20",
    "0.18.1": "unified_v20",
    "0.19.0": "unified_v21",
    "0.19.1": "unified_v21",
    "0.20.0": "unified_v22",
    PG_VERSION: DEFAULT_PRESET,
}


def raw_preset(version, supported):
    """Select only the training stamp that produced this portable adapter."""
    if version not in supported:
        raise ValueError(f"Unsupported ParticleGAN RAW release {version!r}")
    return _RAW_PRESETS[version]
