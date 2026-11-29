import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from particle_slider_merging.task import merge
from particle_slider_merging.union import (
    is_union,
    open_rack,
    open_union,
    read_manifest,
    write_union,
)


def fixture_file(folder, value, cohort="cohort-a"):
    folder.mkdir()
    source = folder / "adapter.pt"
    source.write_text(str(value))
    (folder / "cohort.json").write_text(json.dumps({"cohort": cohort}))
    return source


def validate(path, model):
    return [model, json.loads((path.parent / "cohort.json").read_text())["cohort"]]


def product(request):
    return write_union(request, validate=validate, companions=lambda p: [p.parent / "cohort.json"])


def test_exact_signed_nested_rack_storage_and_replay(tmp_path):
    a, b = (fixture_file(tmp_path / n, value) for n, value in (("a", 2), ("b", 7)))
    first, second = tmp_path / "first.safetensors", tmp_path / "second.safetensors"
    receipt = merge("fixture", [(a, 1.0), (b, -0.5)], first, provider=product)
    assert receipt["sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert receipt["size_bytes"] == first.stat().st_size
    assert is_union(first) and not is_union(a)
    result = merge("fixture", [(first, -2.0), (a, -0.25)], second, provider=product)
    assert result["unique_files"] == 3  # repeated model and shared sidecar each stored only once
    assert read_manifest(second, model="fixture")["cohort"] == ["fixture", "cohort-a"]
    with open_rack([(second, 0.5)], model="fixture") as rack:
        actual = sum(float(path.read_text()) * w for path, w in rack)
        assert actual == 0.5 * (-2.0 * (2.0 - 0.5 * 7.0) - 0.25 * 2.0)
        assert [w for _, w in rack] == [-1.0, 0.5, -0.125]
        assert all(validate(path, "fixture") == ["fixture", "cohort-a"] for path, _ in rack)
        materialized = rack[0][0]
    assert not materialized.exists()
    with pytest.raises(ValueError, match="incompatible"):
        with open_union(first, model="other"):
            pass


def test_failed_mixed_cohort_or_overwrite_preserves_state(tmp_path):
    a, b = fixture_file(tmp_path / "a", 2), fixture_file(tmp_path / "b", 5, "other")
    out = tmp_path / "test.safetensors"
    with pytest.raises(ValueError, match="cohorts"):
        merge("fixture", [(a, 1), (b, 1)], out, provider=product)
    assert not out.exists() and not list(tmp_path.glob(".particle-merge-*"))
    with pytest.raises(ValueError, match="finite"):
        merge("fixture", [(a, 1), (b, float("nan"))], out, provider=product)
    out.write_text("old")
    with pytest.raises(FileExistsError):
        merge("fixture", [(a, 1), (b, 1)], out, provider=product)
    assert out.read_text() == "old"


def test_checksum_corruption_detected_before_replay(tmp_path):
    a, b = fixture_file(tmp_path / "a", 2), fixture_file(tmp_path / "b", 7)
    out = tmp_path / "weights.safetensors"
    merge("fixture", [(a, 1), (b, -1)], out, provider=product)
    contents = bytearray(out.read_bytes())
    contents[-1] ^= 1
    out.write_bytes(contents)
    with pytest.raises(ValueError, match="digest"):
        with open_union(out, model="fixture"):
            pass


def test_new_core_cli_in_existing_runtime_with_real_plugin_discovery(tmp_path, monkeypatch):
    test_registry = tmp_path / "native_fixture-1.dist-info"
    test_registry.mkdir()
    (test_registry / "entry_points.txt").write_text(
        "[particle_sliders.merge_backends]\nfixture = demo_merge:run\n"
    )
    (tmp_path / "demo_merge.py").write_text(
        "from particle_slider_merging.union import write_union\n"
        'def run(request):\n    print("native progress")\n    return write_union(request)\n'
    )
    root = Path(__file__).resolve().parents[3]
    paths = [
        str(tmp_path),
        str(root / "packages/particle-slider-merging"),
        str(root / "packages/particle-sliders-core/src"),
    ]
    import os

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(paths))
    cli = [
        sys.executable,
        "-c",
        "from particle_sliders.session_cli import main;raise SystemExit(main())",
        "merge",
        "--runtime-python",
        sys.executable,
    ]
    found = subprocess.run([*cli, "--list"], check=True, text=True, capture_output=True)
    assert {"model": "fixture", "provider": "demo_merge:run"} in json.loads(found.stdout)[
        "providers"
    ]
    a, b = fixture_file(tmp_path / "a", 2), fixture_file(tmp_path / "b", 7)
    out = tmp_path / "from-cli.safetensors"
    proc = subprocess.run(
        [
            *cli,
            "--model",
            "fixture",
            "--slider",
            str(a),
            "1",
            "--slider",
            str(b),
            "-.5",
            "--out",
            str(out),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    assert json.loads(proc.stdout)["output"] == str(out) and "native progress" in proc.stderr


def test_repacked_union_preserves_embedded_sidecars_without_extracting_global_files(tmp_path):
    a, b = fixture_file(tmp_path / "a", 2), fixture_file(tmp_path / "b", 7)
    first = tmp_path / "first.safetensors"
    second = tmp_path / "second.safetensors"
    merge("fixture", [(a, 1.0), (b, 1.0)], first, provider=product)
    merge("fixture", [(first, 1.0), (first, -0.5)], second, provider=write_union)
    assert read_manifest(second)["cohort"] == ["fixture", "cohort-a"]
    with open_union(second, model="fixture") as leaves:
        assert all((p.parent / "cohort.json").is_file() for p, _ in leaves)


def test_standard_inference_entry_point_executes_native_union_in_one_session(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from particle_sliders.inference import open_inference
    from particle_slider_merging import task

    a, b = fixture_file(tmp_path / "a", 2), fixture_file(tmp_path / "b", 7)
    path = tmp_path / "saved.safetensors"
    merge("fixture", [(a, 1.0), (b, -0.5)], path, provider=product)

    @contextmanager
    def native(artifact, *, strength, **request):
        assert request["options"] == {"precision": "fp32"}
        with open_union(artifact, model="fixture") as parts:
            yield sum(float(p.read_text()) * w for p, w in parts) * strength

    provider = SimpleNamespace(open_inference=native)
    monkeypatch.setattr(task, "_provider", lambda model: provider)
    with open_inference(path, options={"precision": "fp32"}, strength=-2.0) as measured:
        assert measured == 3.0
