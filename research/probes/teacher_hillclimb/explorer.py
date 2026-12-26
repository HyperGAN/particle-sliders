"""Write a self-contained dial explorer from the full-image trial exports."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import field_study as field
from . import pixels, study
from .archive import require


def dataset(directory):
    table = field.load(directory)
    tests = {effect: [] for effect in pixels.EFFECTS}
    for effect, seed in field.tasks():
        draw = pixels.prepare(effect, seed)
        trial = {"seed": seed, "indices": draw.test_indices.tolist()}
        for arm in field.ARMS:
            row = table[effect, seed, arm]
            if row[field.COEF[0]] == "":
                require(int(row["teachers"]) < 16, "missing fitted weights")
                trial[arm] = None
                continue
            w = np.array([float(row[k]) for k in field.COEF]).reshape(13, 3)
            goal = pixels.filters(effect)[0]
            gain, spill = pixels.readings(draw.test, w, goal)
            _, _, alpha = pixels.score(draw.calibration, draw.test, w, goal)
            trial[arm] = {
                "w": w.ravel().tolist(),
                "a": alpha,
                "g": gain.tolist(),
                "s": spill.tolist(),
            }
        tests[effect].append(trial)
    return {
        "params": [[pixels.parameters(2, f, j) for j in range(96)] for f in range(4)],
        "goals": {e: pixels.filters(e)[0].ravel().tolist() for e in pixels.EFFECTS},
        "tests": tests,
    }


def export(out, data):
    template = Path(__file__).with_name("viewer.html").read_text()
    raw = json.dumps(data, allow_nan=False, separators=(",", ":"))
    require(
        "<" not in raw and template.count("__MEASUREMENTS__") == 1,
        "invalid embedded payload",
    )
    (out / "explorer.html").write_text(template.replace("__MEASUREMENTS__", raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=study.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    export(args.out, dataset(args.source))
