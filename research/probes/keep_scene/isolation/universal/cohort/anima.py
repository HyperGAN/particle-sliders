"""Fit cross-slider controls to Anima Turbo Joint2 files on synthetic inputs only."""

import argparse
import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from research.probes.keep_scene.isolation.universal.cohort.fit import (
    Pool,
    Rule,
    arms,
    grams,
)

DEVICE = "cuda:0"
N = 224
M = 128
PRIMARY = ("fur", "glass", "zoom", "dragon")
DIRS = ("fur1", "stage2", "zoom", "dragon")
CONCEPTS = ("fluffy", "stained-glass", "zoom", "dragon")
BASE = "eb5520f293d42a19df9242d8d442d5d2068e5121620814418c2b50a97de0552f"
MONO = "9584e28f7d638341e35c13d7c06c3821c6b1f3df5796cd1d4b63b02f5da8b4e0"
SUFFIX = "raw-256.safetensors"
SEEDS = {"calibration": 105421, "fresh": 706553, "shifted": 203749}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def header(path):
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    m = json.loads(header.pop("__metadata__")["anima"])
    assert m["format"] == "anima-turbo-joint2-sharednet-particles-v1"
    assert m["model_identity"]["sha256"] == BASE and m["weights"] == "live"
    arch = m["architecture"]
    assert (arch["alpha"], arch["rank"], arch["formulation"]) == (
        8,
        16,
        "particle-joint2-r16-v1",
    )
    assert len(header) == 2249 and all(v["dtype"] == "F32" for v in header.values())
    assert len(m["targets"]) == len(set(m["targets"])) == N
    shapes = {k: v["shape"] for k, v in header.items()}
    return m, shapes


def inventory(a):
    paths, panel, initials, summary = {}, {}, {}, {}
    anchor, ref_shapes = header(a.u / "release/run/fur1" / SUFFIX)

    def add(name, path, n, pg, concept=None, seed=None):
        m, shapes = header(path)
        assert m["step"] == n and m["targets"] == anchor["targets"]
        assert shapes == ref_shapes
        sha = digest(path)
        row = {"file": str(path), "sha256": sha, "step": n, "pg": pg}
        if n:
            side = path.with_suffix(".scoped.json")
            s = json.loads(side.read_text())
            assert s["completed_steps"] == n and sha == s["native_RAW_sha256"]
            assert pg == s["sources"]["joint_core"]["particlegan"]
            if concept is not None:
                opt = s["options"]
                assert (opt["variation"], opt["seed"]) == (concept, seed)
                if pg == "0.20.0":
                    assert opt["preset"] == "unified_v22"
                row.update(seed=seed, concept=concept, preset=opt["preset"])
            row["sidecar_sha256"] = digest(side)
        summary[name] = row

    for j, (name, sub, concept) in enumerate(zip(PRIMARY, DIRS, CONCEPTS, strict=True)):
        folder = a.u / ("release/run" if j < 2 else "intent/job1") / sub
        paths[name] = folder / SUFFIX
        add(name, paths[name], 256, "0.20.0", concept, 1)
        initials[name] = (
            folder / ("fit-0" if j < 2 else "fit-1") / "RAW000000.safetensors"
        )
        add(name + "-init", initials[name], 0, "0.20.0")
        if j < 2 and a.archive:
            panel[name] = a.archive / sub / SUFFIX
            add(name + "-panel", panel[name], 256, "0.19.1", concept, 1)

    omitted = []
    for name, sub, concept in zip(PRIMARY[:2], DIRS[:2], CONCEPTS[:2], strict=True):
        path = a.u / "release/repeat" / sub / SUFFIX
        key = name + "-seed7"
        if path.exists() and path.with_suffix(".scoped.json").exists():
            add(key, path, 256, "0.19.1", concept, 7)
            paths[key] = path
        else:
            omitted.append(key)
    if a.mono:
        path = a.mono if not a.mono.is_dir() else a.mono / "slider/slider.safetensors"
        add("mono", path, 160, "0.18.0")
        assert summary["mono"]["sha256"] == MONO
        paths["mono"] = path
    else:
        omitted.append("mono")
    return paths, panel, initials, {"sources": summary, "omitted": omitted}


def tensors(path):
    data = load_file(path, device=DEVICE)
    assert all(x.is_cuda and x.dtype == torch.float32 for x in data.values())
    return data


def compare(a, b):
    assert a.keys() == b.keys()
    same = torch.stack([(v == b[k]).all() for k, v in a.items()])
    return int(same.sum().item())


def native(path):
    from particle_sliders.joint2 import SharedMixingNet, SharedNetBranch

    data = tensors(path)
    with torch.device(DEVICE):
        model = nn.Module()
        model.particles = nn.Parameter(torch.empty(256, 4))
        model.net = SharedMixingNet()
        model.branches = nn.ModuleList(
            SharedNetBranch(data[f"branches.{j}.down.weight"].shape[1], 2048, model.net)
            for j in range(N)
        )
    model.load_state_dict(data, strict=True)
    model.requires_grad_(False).eval()
    return model


def check_sources(models, panel, initials):
    init = tensors(initials[PRIMARY[0]])
    zero = torch.stack(
        [v.abs().amax() for k, v in init.items() if k.endswith("up.weight")]
    )
    assert len(zero) == N and zero.amax() == 0
    agreement = {k: compare(init, tensors(v)) for k, v in initials.items()}
    archived = {
        k: compare(models[k].state_dict(), tensors(v)) for k, v in panel.items()
    }
    assert all(v == len(init) for v in archived.values()), archived
    return {
        "init_equal_to_fur": agreement,
        "init_tensors": len(init),
        "init_fur_zero_up": True,
        "same_as_panel": archived,
    }


def output(models):
    # Bound transient memory for wider projections. Cross Grams are reused.
    chunks = []
    for start in range(0, N, 16):
        block = [
            torch.stack([m.branches[j].up.weight for m in models])
            for j in range(start, min(N, start + 16))
        ]
        chunks.append(grams(torch.stack(block)))
    return torch.cat(chunks)


def probe(models, name, up):
    rng = torch.Generator(device=DEVICE).manual_seed(SEEDS[name])
    hidden, checked = [], set()
    for j in range(N):
        width = models[0].branches[j].down.in_features
        x = torch.randn((M, width), device=DEVICE, generator=rng)
        if name == "shifted":
            x = 0.5 * x + 1.1 * torch.randn((1, width), device=DEVICE, generator=rng)
        else:
            x[: M // 3] *= 0.5
            x[-(M // 3) :] *= 1.5
        values = []
        for m in models:
            site = m.branches[j]
            f = site.routed(site.down(x), m.particles) * site.scale
            if width not in checked:
                torch.testing.assert_close(f @ site.up.weight.mT, site(x, m.particles))
            values.append(f)
        checked.add(width)
        hidden.append(torch.stack(values))
    z = torch.stack(hidden)
    assert checked == {1024, 2048} and torch.isfinite(z).all()
    full = Pool(grams(z), up)
    if name != "fresh":
        return {name: full}
    mean = z.double().mean(dim=2, keepdim=True)
    bias = Pool(grams(mean) * M, up)
    centered = Pool(grams(z.double() - mean), up)
    torch.testing.assert_close(full.scale, centered.scale + bias.scale)
    return {name: full, "centered": centered, "bias": bias}


def response(p, i, coeff):
    # Per-file aggregation gives each output coordinate equal weight. The
    # unweighted per-site mean may be different if motion is concentrated.
    norms = p.scale.sum(0).clamp_min(1e-24)
    y = p.metric(i, coeff, coeff).clamp_min(1e-24)
    cross = torch.stack(
        [(p.cross(i, j) * coeff).sum((-2, -1)) for j in range(p.input.shape[1])], dim=1
    )
    cos = cross.sum(0) / (y.sum() * norms).sqrt()
    mean_cos = (cross / (y[:, None] * p.scale.clamp_min(1e-24)).sqrt()).mean(0)
    delta = coeff - p.eye
    distance = (p.metric(i, delta, delta).sum() / norms[i]).clamp_min(0).sqrt()
    values = torch.cat(
        [cos, mean_cos, torch.stack([(y.sum() / norms[i]).sqrt(), distance])]
    )
    assert torch.isfinite(values).all()
    return {
        "cos": cos.tolist(),
        "site_cos": mean_cos.tolist(),
        "rms": float(values[-2]),
        "motion": float(values[-1]),
    }


def verify(p, i, variants):
    same = None
    for name, a in variants.items():
        assert torch.isfinite(a).all()
        torch.testing.assert_close(
            p.metric(i, a, a), p.scale[:, i], rtol=2e-6, atol=1e-17
        )
        if name != "raw":
            change = p.metric(i, a - p.eye, a - p.eye)
            if same is not None:
                torch.testing.assert_close(change, same, rtol=2e-6, atol=1e-17)
            same = change


def audit(pools, names, rule):
    rng = torch.Generator(device=DEVICE).manual_seed(913372)
    cal = pools["calibration"]
    complete, reserved, maps = {}, {}, {}
    for i, name in enumerate(PRIMARY):
        others = [j for j in range(len(PRIMARY)) if j != i]
        fitted, fit = arms(cal, i, others, rule, rng)
        verify(cal, i, fitted)
        matrices = {}
        for key, a in fitted.items():
            matrices[key] = {k: response(p, i, a) for k, p in pools.items()}
        complete[name] = {
            "donors": [names[j] for j in others],
            "mean_turn": float(fit.turn(rule).mean()),
            "mean_confidence": float(fit.agreement.mean()),
            "nonzero_sites": int((fit.turn(rule) > 0).sum()),
            "arms": matrices,
        }
        maps[name] = fitted
        reserved[name] = {}
        for j in others:
            peers = [k for k in others if k != j]
            fitted, _ = arms(cal, i, peers, rule, rng)
            verify(cal, i, fitted)
            reserved[name][names[j]] = {
                "donors": [names[k] for k in peers],
                "arms": {
                    key: {
                        k: response(p, i, a)
                        for k, p in pools.items()
                        if k in ("fresh", "shifted")
                    }
                    for key, a in fitted.items()
                },
            }
    return complete, reserved, maps


def transfers(reserved, names):
    # Do the fit on two donors. Does their inferred shared direction predict
    # another slider, measured using new inputs? These 12 folds overlap.
    result = {}
    for split in ("fresh", "shifted"):
        rows = {}
        keys = reserved[PRIMARY[0]][PRIMARY[1]]["arms"].keys()
        for arm in keys:

            def each(target, other, arm=arm, split=split):
                record = reserved[target][other]["arms"][arm][split]
                return [
                    record["cos"][names.index(other)],
                    record["site_cos"][names.index(other)],
                    record["rms"],
                    record["motion"],
                ]

            table = [[each(t, o) for o in PRIMARY if t != o] for t in PRIMARY]
            values = torch.tensor(table, device=DEVICE, dtype=torch.float64)
            rows[arm] = {
                "target_means": values.mean(1).tolist(),
                "mean": values.mean((0, 1)).tolist(),
            }
        result[split] = rows
    return result


def seed_contrast(pools, names, complete, reserved):
    """Use both concepts and seeds symmetrically. Never feeds the fitted maps."""
    labels = [*PRIMARY[:2], "fur-seed7", "glass-seed7"]
    missing = [x for x in labels if x not in names]
    if missing:
        return {"status": "incomplete", "missing": missing}
    indices = [names.index(x) for x in labels]
    # Normalized output vectors are a,b,c,d in this order. Hadamard rows
    # extract common, concept, seed and interaction contrasts. No replicate
    # within a cell means there is no estimate of residual variance here.
    design = (
        torch.tensor(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
            device=DEVICE,
            dtype=torch.float64,
        )
        / 4
    )
    report = {"status": "complete", "order": labels, "splits": {}}
    for split in ("fresh", "shifted", "bias", "centered"):
        p = pools[split]
        gram = (p.input * p.output).sum(dim=(0, 3, 4))[indices][:, indices]
        assert torch.isfinite(gram).all()
        if not (gram.diagonal() > N * 1e-20).all():
            report["splits"][split] = {"status": "undefined-zero-output"}
            continue
        scale = gram.diagonal().sqrt()
        corr = gram / (scale[:, None] * scale[None, :])
        parts = (design @ corr @ design.mT).diagonal()
        torch.testing.assert_close(parts.sum(), corr.new_tensor(1.0))
        within = (corr[0, 1] + corr[2, 3]) / 2
        across = (corr[0, 3] + corr[1, 2]) / 2
        same = (corr[0, 2] + corr[1, 3]) / 2
        row = {
            "raw_cos": corr.tolist(),
            "raw_energy": dict(
                zip(
                    ("common", "concept", "seed", "interaction"),
                    parts.tolist(),
                    strict=True,
                )
            ),
            "same_seed_other": float(within),
            "cross_seed_other": float(across),
            "cross_seed_same": float(same),
            "excess_seed": float(within - across),
            "excess_concept": float(same - across),
        }
        for i, target in enumerate(labels[:2]):
            # Compare to both external repeats with the full fit and again
            # using only Zoom and Dragon. Exclude BOTH test concepts as donors
            # in the second comparison to avoid a same-concept shortcut.
            subset = {"all_three": complete[target]}
            if split in ("fresh", "shifted"):
                subset["zoom_dragon"] = reserved[target][labels[1 - i]]
                assert subset["zoom_dragon"]["donors"] == ["zoom", "dragon"]
            by_set = {}
            for key, data in subset.items():
                table = {}
                for arm, result in data["arms"].items():
                    scores = torch.tensor(
                        result[split]["cos"], device=DEVICE, dtype=torch.float64
                    )
                    self_seed7, other_seed7 = (
                        scores[indices[i + 2]],
                        scores[indices[3 - i]],
                    )
                    table[arm] = {
                        "same": float(self_seed7),
                        "other": float(other_seed7),
                        "margin": float(self_seed7 - other_seed7),
                    }
                    if arm == "raw":
                        torch.testing.assert_close(scores[indices], corr[i])
                by_set[key] = table
            row[target] = by_set
        report["splits"][split] = row
    return report


def dump(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=1)


def export(a, law, records, maps, panel, models, fresh):
    roots, files = {}, {}
    for i, key in enumerate(PRIMARY[:2]):
        base = models[key].state_dict()
        roots[key] = {}
        for arm, coeff in maps[key].items():
            if arm == "raw":
                continue
            path = a.out / key / arm / "trial-256.safetensors"
            path.parent.mkdir(parents=True, exist_ok=True)
            assert not path.exists()
            out = dict(base)
            for j in range(N):
                param = f"branches.{j}.up.weight"
                out[param] = (base[param].double() @ coeff[j].mT).float().contiguous()
            assert all(k.endswith(".up.weight") or v is base[k] for k, v in out.items())
            assert torch.stack(
                [v.isfinite().all() for k, v in out.items() if k.endswith(".up.weight")]
            ).all()
            proof = {
                "task": key,
                "source": digest(panel[key]),
                "parent": records[key]["sha256"],
                "donors": {k: records[k]["sha256"] for k in PRIMARY if k != key},
                "arm": arm,
                "step": 256,
                "rule": asdict(law),
                "seed": SEEDS["calibration"],
            }
            save_file(
                out,
                path,
                metadata={
                    "purpose": "research-only-isolation",
                    "provenance": json.dumps(proof, sort_keys=True),
                },
            )
            check = tensors(path)
            assert compare(check, out) == len(out)
            # Directly check the saved U against the theoretical edit under fresh
            # inputs. This includes rounding and catches a transposed export.
            original, changed = [], []
            for j in range(N):
                param = f"branches.{j}.up.weight"
                original.append(base[param])
                changed.append(check[param])
            stacked = torch.stack(changed).double()
            old = torch.stack(original).double()
            err = stacked - old @ coeff.mT
            power = (fresh.input[:, i, i] * (err.mT @ err)).sum((-2, -1)).clamp_min(0)
            fraction = (power.sum() / fresh.scale[:, i].sum()).sqrt()
            assert fraction < 1.0e-5, float(fraction)
            ratio = (
                stacked.square().sum((-1, -2))
                / old.square().sum((-1, -2)).clamp_min(1e-30)
            ).sqrt()
            files[f"{key}/{arm}"] = {
                "sha256": digest(path),
                "up_norm_ratio_max": float(ratio.max()),
                "rms_rounding_error": float(fraction),
                "reload": len(out),
            }
            roots[key][arm] = str(path.resolve())
    assert roots["fur"].keys() == roots["glass"].keys()
    dump(a.out / "roots.json", roots)
    dump(a.out / "methods.json", [{"name": k, "parent": k} for k in roots["fur"]])
    return files


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--u", required=True, type=Path, help="Universal run root")
    p.add_argument(
        "--archive",
        type=Path,
        help="PG191 paired-render root to enable research panel exports",
    )
    p.add_argument(
        "--mono", type=Path, help="Optional archived Mono file or its release root"
    )
    p.add_argument("--toy", type=Path, help="Frozen result from cohort.toy")
    p.add_argument("--out", type=Path)
    p.add_argument("--metadata-only", action="store_true")
    a = p.parse_args()
    assert __debug__
    start = monotonic()
    paths, panel, initials, meta = inventory(a)
    if a.metadata_only:
        print("OK", list(paths), "panel", list(panel), "omitted", meta["omitted"])
        return
    assert a.toy and a.out and torch.cuda.device_count() == 1
    assert not a.out.exists() or not any(a.out.iterdir())
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(45283)
    law = Rule(**json.loads(a.toy.read_text())["law"])
    selected = law if law.strength > 0 else Rule()
    t1 = monotonic()
    models = {k: native(v) for k, v in paths.items()}
    names = list(models)
    checks = check_sources(models, panel, initials)
    assert names[: len(PRIMARY)] == list(PRIMARY)
    torch.cuda.synchronize()
    t2 = monotonic()
    up = output(list(models.values()))
    pools = {}
    for kind in SEEDS:
        pools.update(probe(list(models.values()), kind, up))
    torch.cuda.synchronize()
    t3 = monotonic()
    complete, reserved, maps = audit(pools, names, selected)
    transfer = transfers(reserved, names)
    paired = seed_contrast(pools, names, complete, reserved)
    torch.cuda.synchronize()
    t4 = monotonic()
    files = (
        export(a, selected, meta["sources"], maps, panel, models, pools["fresh"])
        if panel
        else {}
    )
    info = {
        "names": names,
        "primary": PRIMARY,
        "inventory": meta,
        "checks": checks,
        "torch": torch.__version__,
        "pg": version("particlegan"),
        "core": version("particle-sliders-core"),
        "seed": SEEDS,
        "probes": M,
        "code": {
            k: digest(Path(__file__).with_name(k))
            for k in ("anima.py", "toy.py", "fit.py")
        },
        "selection": {
            "toy_sha256": digest(a.toy),
            "winner": asdict(law),
            "tested": asdict(selected),
            "preset_only": law.strength == 0,
        },
        "bias_fraction": (
            pools["bias"].scale.sum(0) / pools["fresh"].scale.sum(0)
        ).tolist(),
        "fold_columns": ["reserved_cos", "site_cos", "rms", "motion"],
        "fold_means": transfer,
        "seed_contrast": paired,
        "exports": files,
        "seconds": {
            "input": t1 - start,
            "load": t2 - t1,
            "probe": t3 - t2,
            "fit_and_diagnostics": t4 - t3,
            "export": monotonic() - t4,
            "total": monotonic() - start,
        },
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    dump(
        a.out / "diagnostics.json",
        {"names": names, "all": complete, "reserved": reserved},
    )
    dump(a.out / "summary.json", info)
    print("inventory", names, checks)
    print("law", info["selection"])
    print("bias_fraction", info["bias_fraction"])
    if paired["status"] == "complete":
        print("seed x concept", paired["splits"]["fresh"])
    else:
        print("seed x concept", paired)
    for kind, entries in transfer.items():
        for arm, row in entries.items():
            print(kind, arm, "reserved cosine, site cosine, rms, motion", row["mean"])
    for name, v in complete.items():
        print(name, "changed sites", v["nonzero_sites"], "mean turn", v["mean_turn"])
        for arm, row in v["arms"].items():
            print(
                name,
                arm,
                "fresh",
                row["fresh"]["cos"],
                "motion",
                row["fresh"]["motion"],
            )
    print("seconds", info["seconds"], "peak MiB", info["peak_mib"])


if __name__ == "__main__":
    main()
