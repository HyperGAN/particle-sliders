"""Compare the archived RGB arrays to the training host's VAE with no learned edit."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..archive import digest, read, require
from ..study import dump
from . import render, simulate
from .field_readout import load_menu


def compare(i, archived, decoded):
    require(
        decoded.shape == archived.shape
        and decoded.dtype == archived.dtype == np.float32
        and np.isfinite(decoded).all()
        and np.isfinite(archived).all(),
        "unexpected decoder array",
    )
    a, b = (
        np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8) for x in (archived, decoded)
    )
    diff = np.abs(a.astype(int) - b.astype(int))
    return {
        "scene": i,
        "archived": digest(archived.tobytes()),
        "standalone": digest(decoded.tobytes()),
        "max_abs_rgb": float(np.max(np.abs(archived - decoded))),
        "max_abs_code": int(diff.max()),
        "different_channels": int(np.count_nonzero(diff)),
    }


def check(model, cache, states, work):
    import torch

    from .field_transfer import Run, decoder

    require(torch.get_num_threads() == 1, "use one CPU thread")
    torch.use_deterministic_algorithms(True)
    menu = load_menu(simulate.DATA)
    render.verify_model(model)
    run = Run(work, states, cache, decoder(model))
    jobs = [(i, "off", 0) for i in menu["development"] + menu["test"]]
    receipt = render.verify_cache(cache, jobs)
    results = []
    for i, _, _ in jobs:
        original = render.load(cache, i)
        row = compare(i, original, run.decode(i, 0.0))
        results.append(row)
        print(i, row["max_abs_rgb"], row["different_channels"], flush=True)
    return {
        "vae": version("diffusers"),
        "images": receipt,
        "identical_arrays": sum(r["archived"] == r["standalone"] for r in results),
        "identical_displays": sum(r["different_channels"] == 0 for r in results),
        "rows": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "cache", "states", "work", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    report = check(args.model, args.cache, args.states, args.work)
    if args.output.exists():
        require(read(args.output) == report, "changed decoder comparison")
    else:
        dump(args.output, report)
    print(
        "Exact floats",
        report["identical_arrays"],
        "identical displays",
        report["identical_displays"],
    )
