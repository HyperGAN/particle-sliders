"""Time-isolation toy on exact Joint2 features.

Try to remove the first k calls of the residual and preserve the remaining ones,
using a *constant* matrix per projection. This scores output errors at fixed
inputs. Only a full native render can test whether the image improves.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from research.probes.keep_scene.isolation.edit import (
    DELAY,
    Edit,
    basis,
    identity,
    ridge_system,
)


@dataclass(frozen=True)
class Spec:
    mode: str = "flat"
    select: float = 1.0
    ridge: float = 0.01
    contrast: float = 1.0
    split: int = 2


def mean_at(c, m, r):
    return c[r].mean(0), m[r].mean(0)


def weighted(c, m, s):
    # Contrast the spatially varying part of the response against its mean.
    z = c + (s.contrast - 1) * m
    return z[: s.split].mean(0), z[s.split :].mean(0)


def whiten(c, m, s):
    a, b = weighted(c, m, s)
    r = ridge_system(0.5 * (a + b), s.ridge)
    # Treat a very low-energy axis as uninformative and share its prior equally.
    l = torch.linalg.cholesky(a + b + 2 * r)
    w = torch.linalg.solve_triangular(l, identity(l).expand_as(l), upper=False)
    val, v = torch.linalg.eigh(w @ (a + r) @ w.mT)
    return l @ v, v.mT @ w, val.clamp(1e-12, 1 - 1e-12)


def coeff(p, s):
    # p = posterior proportion of an axis's power from early states.
    if s.mode == "flat":
        return (1 - p) / (1 - p + s.select * p)
    if s.mode == "sphere":
        # Fisher–Rao distance from [p,1-p] to ideal late [0,1] divided by pi.
        # The radius-two sphere point is (2*sqrt(p),2*sqrt(1-p)).
        angle = 2 * torch.atan2(p.sqrt(), (1 - p).sqrt()) / math.pi
        return (1 - angle).pow(s.select)
    if s.mode == "euclid":
        return (1 - p).pow(s.select)
    raise ValueError(s.mode)


def matrix(c, m, s):
    left, right, p = whiten(c, m, s)
    f = coeff(p, s)
    return (left * f[:, None, :]) @ right


def inner(u, mat, c):
    # E(<U f, U M f>) with U^T U supplied as u.
    return ((u @ mat) * c).sum((-1, -2))


def fit(c, m, u, s):
    b = c[s.split :].mean(0)
    mat = matrix(c, m, s)
    gain = inner(u, mat, b).sum() / (u * b).sum()
    return mat / gain


def judge(u, mat, c, split=2, roles=False):
    def tr(x):
        v = x.sum((-1, -2))
        return v.view(-1, 8).sum(0) if roles else v.sum()

    a = c[:split].mean(0)
    b = c[split:].mean(0)
    energy = mat.mT @ u @ mat
    residual = mat - identity(mat)
    early = (tr(energy * a) / tr(u * a)).clamp_min(0.0).sqrt()
    late = tr((u @ mat) * b) / tr(u * b)
    err = (tr((residual.mT @ u @ residual) * b) / tr(u * b)).clamp_min(0.0).sqrt()
    return torch.stack((early, late, err), -1)


def objective(x):
    # At most 20% RMS error on late activations, gain between .95 and 1.05.
    score = (
        x[:, 0] + 2 * (x[:, 2] - 0.2).relu() + 5 * ((x[:, 1] - 1).abs() - 0.05).relu()
    )
    return 0.5 * score.max() + 0.5 * score.mean()


def sweep(data, mode):
    memo = {}

    def score(spec):
        if spec not in memo:
            vals = []
            for u, c, m in data.values():
                b, e = mean_at(c, m, slice(0, 4))
                vals.append(judge(u, fit(b, e, u, spec), c[4:6].mean(0)))
            val = torch.stack(vals)
            memo[spec] = {
                "parameters": asdict(spec),
                "scores": val.tolist(),
                "cost": objective(val).item(),
            }

    def best():
        return min(memo, key=lambda k: memo[k]["cost"])

    for select in (0.1, 0.3, 1.0, 3.0, 10.0):
        score(Spec(mode, select=select))
    for k in (1.0, 0.5, 0.25):
        p = best()
        for factor in (2.0**k, 2.0**-k):
            for key, power in (("ridge", 3), ("contrast", 2), ("select", 1)):
                val = getattr(p, key) * factor**power
                score(replace(p, **{key: val}))
        for i in (1, 2, 3):
            score(replace(p, split=i))
    return best(), list(memo.values())


def read(raw, folder):
    state = load_file(raw, device="cuda:0")
    up = torch.stack([state[f"branches.{i}.up.weight"] for i in range(224)]).double()
    stats = load_file(folder / "stats.safetensors", device="cuda:0")
    c = stats["cov"].double()
    v = stats["mean"].double()
    assert c.shape == (8, 10, 224, 16, 16) and up.size(1) == 2048
    return up.mT @ up, c, v[..., None] * v[..., None, :]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for k in ("root", "stats", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    assert torch.cuda.device_count() == 1
    data = {
        k: read(a.root / v / "raw-256.safetensors", a.stats / k)
        for k, v in [("fur", "fur1"), ("glass", "stage2")]
    }
    search = {}
    summary = {}
    edits = []
    for mode in ("flat", "euclid", "sphere"):
        best, trials = sweep(data, mode)
        search[mode] = trials
        summary[mode] = {"best": asdict(best), "results": {}}
        for task, (u, c, m) in data.items():
            mat = fit(*mean_at(c, m, slice(0, 6)), u, best)
            val = c[6:].mean(0)
            q = judge(u, mat, val)
            qr = judge(u, mat, val, roles=True)
            assert torch.isfinite(q).all()
            print(task, best, [round(v, 4) for v in q.tolist()])
            res = {"held": q.tolist(), "roles": qr.tolist()}
            ordinary = identity(u).expand_as(u)
            assert torch.allclose(
                judge(u, ordinary, val),
                torch.tensor([1.0, 1.0, 0.0], device="cuda", dtype=q.dtype),
            )
            if mode == "flat":
                ref = basis(*mean_at(c, m, slice(0, 6)), Edit("old", time=DELAY))
                res["delayfit"] = judge(u, ref, val).tolist()
            folder = a.out / task
            folder.mkdir(exist_ok=True, parents=True)
            for tag, factor in [("", 1.0), ("strong", 2.5)]:
                spec = replace(best, select=best.select * factor)
                name = mode + tag
                full = fit(*mean_at(c, m, slice(0, 8)), u, spec).float()
                save_file(
                    {"matrix": full.contiguous()},
                    folder / (name + ".safetensors"),
                    metadata={"recipe": json.dumps(asdict(spec))},
                )
                if task == "fur":
                    edits.append(Edit(name, mode=name).asdict())
            summary[mode]["results"][task] = res
    (a.out / "edits.json").write_text(json.dumps(edits, indent=2))
    (a.out / "toy.json").write_text(
        json.dumps({"search": search, "results": summary}, indent=1)
    )


if __name__ == "__main__":
    main()
