import json
import os
from pathlib import Path
import subprocess
import sys


def test_controller_discovers_configured_runtimes_and_overrides_calibration(tmp_path):
    repo = Path(__file__).resolve().parents[4]
    registry = tmp_path / "with_merge-1.dist-info"
    registry.mkdir()
    (registry / "entry_points.txt").write_text(
        "[particle_sliders.merge_backends]\nscene = scene:fit\nbroken = nonexistent_merge_model:fit\n"
    )
    (tmp_path / "scene.py").write_text(
        "from particle_slider_merging.union import write_union\n"
        "def fit(request):\n"
        "    assert request['options']=={'seed':8,'prompt':'scene'}\n"
        "    return write_union(request)\n"
    )
    config = tmp_path / "runtimes.json"
    config.write_text(
        json.dumps(
            {
                "models": {
                    "scene": {"python": sys.executable, "options": {"seed": 4, "prompt": "scene"}},
                    "missing-model": {"python": sys.executable},
                    "missing-python": {"python": "absent/bin/python"},
                }
            }
        )
    )
    env = dict(
        os.environ,
        PARTICLE_SLIDER_MERGE_CONFIG=str(config),
        PYTHONPATH=os.pathsep.join(
            [
                str(tmp_path),
                str(repo / "packages/particle-sliders-core/src"),
                str(repo / "packages/particle-slider-merging"),
            ]
        ),
    )
    # -S isolates the controller from all site packages. Only the product interpreter has the runtime.
    cli = [
        sys.executable,
        "-S",
        "-c",
        "from particle_sliders.session_cli import main;raise SystemExit(main())",
        "merge",
    ]
    discovered = json.loads(subprocess.check_output([*cli, "--list"], env=env))
    assert any(
        v["model"] == "scene" and v["runtime_python"] == sys.executable
        for v in discovered["providers"]
    )
    assert {v["model"] for v in discovered["unavailable"]} == {
        "missing-model",
        "missing-python",
        "broken",
    }
    sources = []
    for n in (1, 2):
        p = tmp_path / f"test{n}.raw"
        p.write_bytes(bytes([n]))
        sources.extend(["--slider", str(p), str(n)])
    overrides = tmp_path / "options.json"
    overrides.write_text('{"seed":8}')
    destination = tmp_path / "scene.safetensors"
    actual = json.loads(
        subprocess.check_output(
            [
                *cli,
                "--model",
                "scene",
                *sources,
                "--out",
                str(destination),
                "--options",
                str(overrides),
            ],
            env=env,
        )
    )
    assert actual["output"] == str(destination) and actual["method"] == "exact_native_union"


def test_legacy_companion_registrations_get_a_callable_probe(tmp_path, monkeypatch):
    from particle_sliders.execution.merge import _discovery

    package = tmp_path / "particle_slider_merging"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "task.py").write_text(
        'print(\'{"schema":"particle-slider-merge-providers-v1","providers":[]}\')'
    )
    ep = tmp_path / "legacy_example-1.dist-info"
    ep.mkdir()
    (ep / "entry_points.txt").write_text(
        "[particle_sliders.merge_backends]\n"
        "available = builtin_merge:merge\n"
        "broken = absent_merge_dependency:merge\n"
    )
    (tmp_path / "builtin_merge.py").write_text(
        "print('importing native model')\ndef merge(req): pass\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    result, error = _discovery(sys.executable)
    assert error is None
    assert any(v["model"] == "available" for v in result["providers"])
    broken = next(v for v in result["unavailable"] if v["model"] == "broken")
    assert "absent_merge_dependency" in broken["reason"]


def test_hung_legacy_import_expires_within_one_runtime_deadline(tmp_path, monkeypatch):
    from particle_sliders.execution import merge as dispatch

    # The registry handshake consumes part of the deadline before legacy imports start.
    times = iter((0.0, 72.0))
    monkeypatch.setattr(dispatch, "monotonic", lambda: next(times))
    calls = []

    def run(args, **kwargs):
        calls.append(kwargs["timeout"])
        if len(calls) == 1:
            return subprocess.CompletedProcess(
                args, 0, '{"schema":"particle-slider-merge-providers-v1","providers":[]}', ""
            )
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(dispatch.subprocess, "run", run)
    result, error = dispatch._discovery("/runtime/bin/python")
    assert result == {}
    assert calls == [90, 18]
    assert error == "provider discovery timed out after 90s in /runtime/bin/python"
