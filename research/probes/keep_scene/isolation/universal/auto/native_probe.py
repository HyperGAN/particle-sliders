"""Train once from the existing calibration cache, then use ordinary rendering.

Warm-baseline controls compare pixels to previous paired renders. No source
images, captions, step labels or scores are available to the loader. Tune
images are diagnostics only, never used to fit a head.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from research.probes.keep_scene.isolation.edit import verify_names
from research.probes.keep_scene.isolation.measure import Measure, pixel_hash, read
from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    generate,
    record,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.panel import paths, verify_or_write
from research.probes.keep_scene.isolation.report import NAMES, relative, rows, tensor
from research.probes.keep_scene.isolation.screen import features, score
from research.probes.keep_scene.isolation.universal.auto.gate import (
    branch_loader,
    components,
    response_stats,
    state,
)
from research.probes.keep_scene.isolation.universal.auto.probe import (
    fast_loader,
    fit,
    save_or_reload,
)

NAMES_ALL = ("imitate-h1", "imitate-delay3", "utility", "risk")


def write(path, item):
    path.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(item, indent=1, allow_nan=False)
    temp = path.with_suffix(".tmp")
    temp.write_text(text)
    temp.replace(path)


def get(path):
    return json.loads(path.read_text())


@torch.no_grad()
def capture(rt, net, network, cache):
    """One ordinary forward per neutral state. Collect only tiny moments."""
    assert len(cache) == 8 * 20
    hidden, stats, pos = [], [], []
    verify_names(net.names)

    def observe(_, args):
        hidden.append(state(args[0], tokenwise=False))

    handle = net.branches[0].down.register_forward_pre_hook(observe)
    try:
        with network.scaled(1.0):
            for i in range(8):
                for t in range(10):
                    r = cache[20 * i + t]
                    assert r["trajectory"] == "neutral" and r["position"] == t
                    pred = rt.predict(
                        r["latent"].to(rt.device),
                        r["timestep"],
                        r["embedding"].to(rt.device),
                    )
                    stats.append(
                        response_stats(
                            r["neutral"].to(rt.device),
                            pred,
                            r["positive"].to(rt.device),
                        )
                    )
                    pos.append(r["position"])
    finally:
        handle.remove()
    x, q = torch.cat(hidden), torch.cat(stats)
    assert x.shape == (80, 2048) and q.shape == (80, 3)
    assert torch.isfinite(x).all() and torch.isfinite(q).all()
    return {"x": x, "stats": q, "positions": torch.tensor(pos, device=x.device)}


@torch.no_grad()
def diagnostics(name, x, stats, positions):
    # Last two of the eight training prompts check transfer only. They do
    # not choose an arm and are included in the final fit.
    g = fit(name, x[:60], stats[:60], positions[:60])
    pred = g(x[60:]).flatten().double()
    extent, err = components(stats[60:])
    out = {
        "extent_ratio": float((pred * extent).sum() / extent.sum().clamp_min(1e-14)),
        "error_ratio": float((pred.square() * err).sum() / err.sum().clamp_min(1e-14)),
        "values": pred.tolist(),
    }
    if name.startswith("imitate-"):
        from research.probes.keep_scene.isolation.timing_rule import (
            SEARCH_WINNER,
            WAIT_THREE,
        )

        ref = SEARCH_WINNER if name.endswith("h1") else WAIT_THREE
        target = torch.tensor(ref.weights(), device=x.device).repeat(2)
        out["labels_matched"] = int((pred == target).sum())
    return out


def prepare(a, rt, net, network, task, raw, meta, folder):
    base = a.calibration / task
    base.mkdir(exist_ok=True, parents=True)
    identity = {
        "format": "activation-calibration-research-v1",
        "model": meta["model"]["sha256"],
        "source": sha(raw),
        "cache": meta["cache"],
        "target": net.names[0],
        "task": task,
    }
    data_path = base / "calibration.safetensors"
    if not data_path.exists():
        if a.reload_only:
            raise ValueError("No cached training states")
        start = monotonic()
        data = capture(rt, net, network, TargetCache(folder, verify=True))
        torch.cuda.synchronize()
        elapsed = monotonic() - start
        save_file(data, data_path, metadata=identity)
        write(
            base / "capture.json", {"seconds": elapsed, "predictions": len(data["x"])}
        )
        print(task, "calibration", elapsed)
    with safe_open(data_path, framework="pt") as h:
        assert h.metadata() == identity
    data = load_file(data_path, device="cuda:0")
    heads = {}
    for name in a.methods:
        path = base / (name + ".safetensors")
        model_info = {
            **identity,
            "head": name,
            "format": "activation-probe-research-v1",
        }
        if not path.exists():
            if a.reload_only:
                raise ValueError(f"Missing readout {name}")
            stats = diagnostics(name, **data)
            torch.cuda.synchronize()
            start = monotonic()
            gate = fit(name, **data)
            torch.cuda.synchronize()
            stats["seconds"] = monotonic() - start
            stats["fit_values"] = gate(data["x"]).flatten().view(8, 10).tolist()
            write(base / (name + ".json"), stats)
            print(
                task,
                name,
                "diagnostic",
                {k: v for k, v in stats.items() if "values" not in k},
            )
        else:
            gate = None
        heads[name] = (save_or_reload(path, gate, model_info), sha(path))
    return heads


def reference(a, task, name, r):
    return pixel_hash(read(paths(a.reference, task, name, [r])[0]))


@torch.no_grad()
def render(a, rt, net, network, task, cases, method, gate):
    dest = a.out / task / method
    files = paths(a.out, task, method, cases)
    check = method.removeprefix("imitate-") if method.startswith("imitate-") else None
    results = []
    with fast_loader(rt, net, gate) as trace:
        for r, path in zip(cases, files, strict=True):
            meta = path.with_suffix(".json")
            if path.exists() and meta.exists():
                old = get(meta)
                assert old["sha"] == pixel_hash(read(path))
                results.append(old)
                continue
            trace.clear()
            torch.cuda.synchronize()
            start = monotonic()
            im = generate(rt, network, r, a.gain, a.steps, size=a.size)
            torch.cuda.synchronize()
            elapsed = monotonic() - start
            assert len(trace) == a.steps
            digest = record(im, path, size=a.size)
            values = {
                "key": r["key"],
                "sha": digest,
                "gate": list(trace),
                "seconds": elapsed,
            }
            if check and a.gain == 1 and a.reference is not None:
                ref = paths(a.reference, task, check, [r])[0]
                if ref.exists():
                    values["equals_reference"] = digest == pixel_hash(read(ref))
            results.append(values)
            write(meta, values)
    write(dest / "traces.json", results)
    write(dest / "duration.json", [v["seconds"] for v in results])
    summary = {
        "n": len(results),
        "compared": sum("equals_reference" in v for v in results),
        "matches": sum(v.get("equals_reference", False) for v in results),
    }
    print(task, method, "native", summary, "first trace", results[0]["gate"])
    # Exercise the generic batched path on one case, including invariant text
    # branches. This is a correctness check, not used for reported timings.
    if a.check_generic and a.gain == 1:
        with branch_loader(net, gate, tokenwise=False) as generic:
            im = generate(rt, network, cases[0], a.gain, a.steps, size=a.size)
        assert len(generic) == a.steps
        summary["generic_same_pixels"] = pixel_hash(im) == results[0]["sha"]
        summary["generic_gains"] = torch.cat(generic).flatten().tolist()
    return files, summary


def baseline(a, rt, network, task, cases, net, gate):
    """Check zero isolation, restoration of ordinary inference and source identity."""
    if a.reference:
        ref = get(a.reference / task / "inputs.json")
        assert (
            ref["rows"][: len(cases)] == cases
            and ref["steps"] == a.steps
            and ref.get("size", 512) == a.size
            and ref["test"] == sha(a.inputs)
        )
        ours = get(a.out / task / "inputs.json")
        assert ref["source"] == ours["source"] and ref["model"] == ours["model"]
    # With an attached probe, the ordinary zero must still bypass all branch work.
    with fast_loader(rt, net, gate) as trace:
        zero = generate(rt, network, cases[0], 0.0, a.steps, size=a.size)
        assert not trace
    files = {}
    for label, dial in [("off", 0.0), ("raw", 1.0)]:
        root = a.reference or a.out
        files[label] = paths(root, task, label, cases)
        for i, (r, path) in enumerate(zip(cases, files[label], strict=True)):
            if a.reference and not path.exists():
                raise FileNotFoundError(path)
            if i > 0 and path.exists():
                continue
            im = generate(rt, network, r, dial, a.steps, size=a.size)
            if label == "off" and not i:
                assert pixel_hash(im) == pixel_hash(zero)
            if a.reference:
                assert pixel_hash(im) == reference(a, task, label, r)
            else:
                record(im, path, size=a.size)
    return files


def evaluate(a, rt, metric, task):
    raw, meta, target = assets(a, task)
    cases = get(a.inputs)[task][: a.limit]
    assert cases and len({r["key"] for r in cases}) == len(cases)
    dest = a.out / task
    verify_or_write(
        dest / "inputs.json",
        {
            "rows": cases,
            "steps": a.steps,
            "size": a.size,
            "source": sha(raw),
            "model": meta["model"],
            "test": sha(a.inputs),
        },
    )
    with attach(rt, raw, meta) as (net, network):
        heads = prepare(a, rt, net, network, task, raw, meta, target)
        if a.fit_only:
            return {}
        files = baseline(a, rt, network, task, cases, net, heads[a.methods[0]][0])
        off = features(metric, task, files["off"])
        score(metric, task, "raw", off, files["raw"], cases, a.out)
        den = tensor(rows(a.out, task, "raw")).mean(0)
        for r in cases:
            rt.encode(r["prompt"])
        summary = {}
        for method, (gate, link) in heads.items():
            verify_or_write(
                dest / method / "source.json",
                {
                    "source": sha(raw),
                    "weights": sha(raw),
                    "method": {"name": method, "head": link, "gain": a.gain},
                },
            )
            images, info = render(a, rt, net, network, task, cases, method, gate)
            score(metric, task, method, off, images, cases, a.out)
            obs = tensor(rows(a.out, task, method)).mean(0)
            info["observed"] = obs.tolist()
            if (den[:2] > 0).all():
                info["ratio"] = dict(
                    zip(NAMES, relative(den, obs).tolist(), strict=True)
                )
            summary[method] = info
            write(dest / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="Previously rendered panel")
    p.add_argument("--methods", choices=NAMES_ALL, nargs="+", default=list(NAMES_ALL))
    p.add_argument("--steps", type=int, choices=(8, 10, 12), default=10)
    p.add_argument("--size", type=int, choices=(512, 768), default=512)
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--limit", type=int)
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("--reload-only", action="store_true")
    p.add_argument("--check-generic", action="store_true")
    a = p.parse_args()
    assert __debug__ and a.gain != 0 and len(set(a.methods)) == len(a.methods)
    assert torch.cuda.device_count() == 1
    metric = None if a.fit_only else Measure(True)
    with runtime(a.model) as rt:
        summary = {task: evaluate(a, rt, metric, task) for task in a.tasks}
    write(a.out / "summary.json", summary)


if __name__ == "__main__":
    main()
