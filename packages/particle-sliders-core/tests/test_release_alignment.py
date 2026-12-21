"""A shared release must advance the engine, installer and Vibe cohort together."""
import hashlib
import json
from pathlib import Path
import re
import tomllib

import pytest


def test_release_manifest_matches_installers_and_forge():
    core = Path(__file__).resolve().parents[1]
    root = core.parents[1]
    vibe = core.parent / "particle-sliders-vibe" / "pyproject.toml"
    if not vibe.exists():
        pytest.skip("The cross-package release check needs a repository checkout")

    engine = json.loads((core / "src/particle_sliders/engine_release.json").read_text())
    release = engine["version"]
    assert engine["source_tag"] == f"v{release}"
    assert engine["source_profile"] == f"release-{release}"
    assert re.fullmatch("[a-f0-9]{40}", engine["source_commit"])
    wheel = engine["wheel_sha256"]
    assert re.fullmatch("[a-f0-9]{64}", wheel) and wheel == engine["qualification_wheel_sha256"]
    pin = f"particlegan=={release}"
    assert (core / "requirements-engine.txt").read_text().strip() == f"{pin} --hash=sha256:{wheel}"
    assert pin in (root / "requirements-dev.txt").read_text().splitlines()
    assert tomllib.loads((core / "pyproject.toml").read_text())["project"]["version"] == release
    dependencies = tomllib.loads(vibe.read_text())["project"]["optional-dependencies"]["text-engine"]
    assert [dep for dep in dependencies if dep.startswith("particlegan")] == [pin]

    defaults = json.loads((root / "research/selections/defaults.json").read_text())["particlegan"]
    sha = hashlib.sha256(json.dumps(engine["python_sources"], sort_keys=True).encode()).hexdigest()
    assert defaults["sources_sha256"] == "sha256:" + sha
    assert defaults["version"] == release
    assert defaults["source_profile"] == engine["source_profile"]
