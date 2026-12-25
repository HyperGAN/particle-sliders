"""Can one small probe trained on one concept transfer to a second slider?

Pick up to 16 first-projection input channels on a source slider's first four training
prompts. Freeze one head, reuse the same bytes for both sliders. The auxiliary
rank-16 comparison uses the previously recorded pre-up moments and no renderer.
"""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from research.probes.keep_scene.isolation.measure import pixel_hash, read
from research.probes.keep_scene.isolation.native import (
    arguments,
    assets,
    attach,
    generate,
    record,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.timing_rule import SEARCH_WINNER, WAIT_THREE
from research.probes.keep_scene.isolation.universal.auto.native_probe import get, write
from research.probes.keep_scene.isolation.universal.auto.probe import (
    Discrete,
    Sparse,
    fast_loader,
    imitate,
)


def choose(x, reference, count):
    """Greedy maximin separation of states requiring different responses."""
    means = x.double().mean(0)
    var = x.double().var(0, unbiased=False)
    gain = x.new_tensor(reference)
    pairs = torch.triu(gain[:, None] != gain[None], diagonal=1)
    a, b = torch.where(pairs)
    margin = (means[a] - means[b]).square() / (
        var[a] + var[b] + var.mean().clamp_min(1e-12) * 0.05
    )
    cov = margin.new_zeros((len(a), 1))
    taken = torch.zeros(x.size(-1), device=x.device, dtype=torch.bool)
    cols = []
    for _ in range(count):
        site = (cov + margin).amin(0).masked_fill(taken, -1).argmax()
        cols.append(site)
        taken |= torch.arange(len(taken), device=x.device) == site
        cov = cov + margin.index_select(1, site.reshape(1))
    return torch.stack(cols)


def fit_sparse(x, reference, count):
    positions = torch.arange(x.shape[1], device=x.device).repeat(x.size(0))
    idx = choose(x, reference, count)
    head = imitate(x.flatten(0, 1).index_select(-1, idx), positions, reference)
    return Sparse(idx, head)


def fidelity(gate, x, reference):
    y = gate(x).squeeze(-1)
    hits = y == x.new_tensor(reference)[None]
    return {
        "states": hits.numel(),
        "correct": int(hits.sum()),
        "whole_paths": int(hits.all(1).sum()),
        "paths": len(x),
    }


@torch.no_grad()
def frozen(a, reference):
    raw, meta, _ = assets(a, a.source)
    data = a.calibration / a.source / "calibration.safetensors"
    with safe_open(data, framework="pt") as h:
        assert (
            h.metadata()["source"] == sha(raw)
            and h.metadata()["cache"] == meta["cache"]
        )
    x = load_file(data, device="cuda:0")["x"].reshape(8, 10, -1)
    head = fit_sparse(x[:4], reference, a.channels)
    tag = {
        "backbone": meta["model"]["sha256"],
        "training_source": a.source,
        "training_cache": meta["cache"],
        "target": a.reference_method,
        "format": "sparse-activation-research-v1",
    }
    dest = a.out / "shared.safetensors"
    weights = {
        "indices": head.channels,
        "weight": head.gate.weight,
        "bias": head.gate.bias,
        "gain": head.gate.gain,
    }
    if not dest.exists():
        save_file(weights, dest, metadata=tag)
    with safe_open(dest, framework="pt") as h:
        assert h.metadata() == tag
    saved = load_file(dest, device="cuda:0")
    assert set(saved) == set(weights) and all(
        torch.equal(saved[k], v) for k, v in weights.items()
    )
    fitted = Sparse(saved.pop("indices"), Discrete(**saved))
    proof = {
        "sha": sha(dest),
        "bytes": dest.stat().st_size,
        "channels": head.channels.tolist(),
        "provenance": tag,
        "cross_checks": {},
    }
    for task in a.tasks:
        raw, other, _ = assets(a, task)
        assert other["model"] == meta["model"]
        path = a.calibration / task / "calibration.safetensors"
        with safe_open(path, framework="pt") as h:
            assert (
                h.metadata()["source"] == sha(raw)
                and h.metadata()["cache"] == other["cache"]
            )
        y = load_file(path, device="cuda:0")["x"].reshape(8, 10, -1)
        cases = y[4:] if task == a.source else y
        widths = {
            str(k): fidelity(fit_sparse(x[:4], reference, k), cases, reference)
            for k in (1, 2, 4, 8, 16)
        }
        stats = a.stats / task / "stats.safetensors"
        with safe_open(stats, framework="pt") as h:
            assert h.metadata()["cache"] == other["cache"]
        # Separate ablation fitted per slider to the existing routed features.
        z = load_file(stats, device="cuda:0")["mean"][:, :, 0]
        local = fit_sparse(z[:4], reference, 16)
        proof["cross_checks"][task] = {
            "shared": fidelity(fitted, cases, reference),
            "compact_by_channels": widths,
            "local_routed": fidelity(local, z[4:], reference),
        }
    return fitted, proof


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--reference-method", choices=("h1", "delay3"), default="h1")
    p.add_argument("--source", choices=("fur", "glass"), default="fur")
    p.add_argument("--limit", type=int)
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("--channels", type=int, choices=[1, 2, 4, 8, 16], default=16)
    a = p.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    a.out.mkdir(exist_ok=True, parents=True)
    teacher = SEARCH_WINNER if a.reference_method == "h1" else WAIT_THREE
    gate, proof = frozen(a, teacher.weights())
    write(a.out / "fit.json", proof)
    print("shared", proof["bytes"], "bytes", proof["cross_checks"])
    if a.fit_only:
        return
    with runtime(a.model) as rt:
        for task in a.tasks:
            raw, meta, _ = assets(a, task)
            panel = get(a.reference / task / "inputs.json")
            assert panel["source"] == sha(raw) and panel["model"] == rt.identity
            assert panel["steps"] == 10 and panel.get("size", 512) == 512
            result = []
            with (
                attach(rt, raw, meta) as (net, network),
                fast_loader(rt, net, gate) as values,
            ):
                for r in panel["rows"][: a.limit]:
                    values.clear()
                    im = generate(rt, network, r, 1.0)
                    assert len(values) == 10
                    name = r["key"] + ".png"
                    digest = record(im, a.out / task / name)
                    expected = pixel_hash(
                        read(a.reference / task / a.reference_method / name)
                    )
                    result.append(
                        {
                            "key": r["key"],
                            "sha": digest,
                            "reference": expected,
                            "gains": list(values),
                            "match": digest == expected,
                        }
                    )
            write(a.out / task / "checks.json", result)
            print(task, "exact", sum(r["match"] for r in result), "/", len(result))


if __name__ == "__main__":
    main()
