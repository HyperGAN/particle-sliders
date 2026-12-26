"""Choose 16 synthetic neutral fields from two unlabelled feature distributions."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import geometry, render, simulate

DEV = "texture-development.json"
LOCK = "texture-design.json"
POOL = tuple(product((1, 2, 4, 8, 16), (0.1, 0.25, 0.5, 0.75, 0.9), range(5), range(3)))
START = tuple(range(0, len(POOL), 24))
START_SHA = "45cab4f38ccf0a4c0f17e6008c96305f313fc23a5844f2eded494d5e50cd97b3"
EPS = 1e-8


def texture(i):
    """Tiled gray patches. No training example, effect name or positive enters."""
    block, density, mode, _ = POOL[i]
    rng = np.random.default_rng([893000, i])
    size = pixels.SIDE // block

    def tile():
        return rng.random((size, size)).repeat(block, 0).repeat(block, 1)

    mask = tile() < density
    u = tile()
    if mode == 1:
        # Both bright and dark values close to the mask threshold.
        u = np.where(mask, u * 0.16, 0.84 + u * 0.16)
    elif mode == 2:
        # Shadow and highlight levels from a common dark-to-light scale.
        u = np.where(mask, 0.72 + u * 0.28, u * 0.28)
    elif mode == 3:
        # Favor extreme levels within each half of the gray range.
        u = (u > 0.5) * 0.96 + 0.04 * u
    elif mode == 4:
        u = rng.random(mask.shape)
    return 0.5 * (mask + u)


def moments(x):
    return x.swapaxes(-1, -2) @ x


def inputs(cache):
    manifest = render.verify_cache(cache, render.requests("dev", ("off",)))
    gram = [
        moments(geometry.features(render.load(cache, i))) for i in render.FOLDS["dev"]
    ]
    return {"source": manifest, "mean": np.mean(gram, 0).tolist()}


def objectives(h, reference):
    """Columns are mean amplification on drawings and development photographs."""
    inverse = np.linalg.inv(h + EPS * np.eye(13))
    return np.einsum("...ij,bji->...b", inverse, reference) / 13


def search(pool, reference):
    """Best replacement for each successive slot, ending after a full unchanged pass."""
    selected = np.array(START)
    trace = []

    def checkpoint():
        scores = objectives(pool[selected].mean(0), reference)
        trace.append(
            {"ids": selected.tolist(), "scores": np.round(scores, 10).tolist()}
        )
        return float(max(scores))

    best = checkpoint()
    changed = True
    while changed:
        changed = False
        for slot in range(COUNT):
            base = pool[np.delete(selected, slot)].sum(0)
            values = objectives((base + pool) / COUNT, reference).max(1)
            values[selected] = np.inf
            choice = int(values.argmin())
            if values[choice] < best - 1e-9:
                selected[slot] = choice
                best = checkpoint()
                changed = True
    return trace


def design(source):
    sample = archive.read(source / DEV)
    require(sample["source"]["renders"] == COUNT, "wrong reference bank")
    photo = np.array(sample["mean"], float)
    drawings = np.mean(
        [pixels.scene(0, f, i)[0] for f in range(4) for i in range(96)], 0
    )
    refs = np.stack([drawings, photo])
    pool = np.stack([moments(pixels.features(texture(i))) for i in range(len(POOL))])
    trace = search(pool, refs)
    result = {
        "development_sha256": archive.digest((source / DEV).read_bytes()),
        "size": len(POOL),
        "trace": trace,
        "chosen": [list(POOL[i]) for i in trace[-1]["ids"]],
        "pixel_sha256": signature(trace[-1]["ids"]),
        "drawing_reference": np.round(objectives(drawings, refs), 10).tolist(),
        "photo_reference": np.round(objectives(photo, refs), 10).tolist(),
    }
    return result


def signature(ids):
    gray = np.array([texture(i) for i in ids], dtype="<f8")
    return archive.digest(gray.tobytes())


def locked(source=simulate.DATA, *, initial=False):
    record = archive.read(source / LOCK)
    ids = record["trace"][-1]["ids"]
    require(
        len(ids) == len(set(ids)) == COUNT
        and all(0 <= i < len(POOL) for i in ids)
        and [list(POOL[i]) for i in ids] == record["chosen"]
        and signature(ids) == record["pixel_sha256"]
        and archive.digest((source / DEV).read_bytes()) == record["development_sha256"],
        "different neutral design",
    )
    if initial:
        ids = record["trace"][0]["ids"]
        require(
            ids == list(START) and signature(ids) == START_SHA,
            "different initial design",
        )
    return np.stack([pixels.features(texture(i)) for i in ids])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--extract", type=Path, metavar="CACHE")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.extract is not None:
        study.dump(args.out / DEV, inputs(args.extract))
    else:
        study.dump(args.out / LOCK, design(args.source))
