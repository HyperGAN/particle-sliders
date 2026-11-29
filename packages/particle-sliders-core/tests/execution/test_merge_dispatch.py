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
        "[particle_sliders.merge_backends]\nscene = scene:fit\n"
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
    assert {v["model"] for v in discovered["unavailable"]} == {"missing-model", "missing-python"}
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
