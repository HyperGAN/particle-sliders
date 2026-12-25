"""CUDA control search for scene directions and transported teacher cues."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from research.probes.keep_scene.isolation.universal.geometry.climb import (
    DEV,
    STAT,
    TASKS,
    dataset,
    judge,
    score,
)
from research.probes.keep_scene.isolation.universal.geometry.tangent import evaluate
from research.probes.keep_scene.isolation.universal.geometry.transport import (
    Transport,
    balance_edit,
    dot,
    fit,
    frames,
    log_at,
    perpendicular,
    remove,
    transport,
)


def check():
    rng = torch.Generator(device=DEV).manual_seed(82301)

    def draw(*shape):
        return torch.randn(*shape, generator=rng, device=DEV, dtype=torch.float64)

    p, q = [F.normalize(draw(128, 13), dim=-1) for _ in range(2)]
    v = perpendicular(draw(*p.shape), p)
    w = transport(v, p, q)
    back = transport(w, q, p)
    d = log_at(p, q)
    a = d.norm(dim=-1, keepdim=True)
    restored = p * a.cos() + d * torch.sinc(a / torch.pi)
    checks = {
        "tangent": float(dot(w, q).abs().max()),
        "inverse": float((v - back).abs().max()),
        "norm": float((v.norm(dim=-1) - w.norm(dim=-1)).abs().max()),
        "exp_log": float((q - restored).abs().max()),
    }
    # Exercise both primal and dual paths against independent dense systems.
    for width in (7, 63):
        u = draw(2, width, 5)
        y = draw(2, 2, 3, 2, width)
        f = draw(2, 2, 3, 2, 5)
        goal = y + 0.2 * draw(*y.shape)
        aligned = torch.tensor([[True, True], [False, False]], device=DEV)
        for kind in ("sphere", "flat", "chord"):
            r = Transport(kind=kind, restore=0)
            n, t = frames(y, goal, aligned, kind)
            assert torch.count_nonzero(t[1]) == 0
            metric = n.mT @ n + r.trust * t.mT @ t
            metric = metric + r.ridge * torch.eye(width, device=DEV, dtype=u.dtype)
            exact = u - torch.linalg.solve(metric, n.mT @ (n @ u))
            actual = fit(y, goal, f, u, aligned, r)
            checks[f"{width}-{kind}"] = float((actual - exact).abs().max())
            unchanged = fit(y * 0, goal * 0, f, u, aligned, r)
            assert torch.equal(unchanged, u)
    assert max(checks.values()) < 1e-9
    return checks


def cases(seeds, contamination):
    y, f, u, query, goal = dataset(seeds)
    # The teacher's latent hint can be independently cleaner or equally
    # confounded as the learned slider. It never supplies the answer to fit().
    if contamination is None:
        positive = y.roll(1, 1)
    else:
        positive = y + evaluate(f, goal + contamination * (u - goal))
    aligned = torch.ones(y.shape[:2], device=y.device, dtype=torch.bool)
    return y, positive, f, u, query, goal, aligned


def climb(data):
    y, positive, f, u, query, goal, aligned = data
    archive, deltas = {}, {}
    n, t = frames(y, positive, aligned, "sphere")

    def propose(r):
        if r in archive:
            return
        key = (r.ridge, r.trust)
        if key not in deltas:
            deltas[key] = remove(n, t, u, r)
        v = balance_edit(u, deltas[key], f, r)
        current = judge(query, v, goal)
        archive[r] = {
            "rule": asdict(r),
            "loss": float(score(current)),
            "mean": current.mean(0).tolist(),
        }

    def best():
        return min(archive, key=lambda r: archive[r]["loss"])

    for trust in (0.0, 1.0, 6.0):
        for blend in (0.45, 1.0):
            propose(Transport(trust=trust, blend=blend))
    propose(Transport(blend=0.0))
    walk = []
    for step in (1.0, 1.0, 0.5, 0.25, 0.125):
        r = best()
        walk.append(asdict(r))
        for sign in (-1, 1):
            for key in ("blend", "retain_mean", "restore"):
                z = getattr(r, key) + sign * 0.5 * step
                if 0 <= z <= (1.5 if key == "blend" else 1.0):
                    propose(replace(r, **{key: z}))
            for key in ("trust", "ridge"):
                z = round(max(getattr(r, key), 0.03) * 4 ** (step * sign), 6)
                if 0.005 <= z <= 100:
                    propose(replace(r, **{key: z}))
    return best(), {"walk": walk + [asdict(best())], "trials": list(archive.values())}


@torch.no_grad()
def run(folder):
    assert torch.cuda.device_count() == 1
    folder.mkdir(parents=True, exist_ok=True)
    checks = check()
    # Same random states under different teacher reliabilities.
    dev = tuple(
        torch.cat(d)
        for d in zip(*[cases(range(601, 605), z) for z in (0.2, 0.7, 1.0)], strict=True)
    )
    leader, steps = climb(dev)
    rules = {
        "frame-climb": leader,
        "frame-flat-match": replace(leader, kind="flat"),
        "frame-chord-match": replace(leader, kind="chord"),
        "frame-unprotected": replace(leader, trust=0),
        "frame-default": Transport(),
    }
    print("Frame", leader)
    trial = {}
    for name, amount in (
        ("useful", 0.2),
        ("mixed", 0.65),
        ("same", 1.0),
        ("shuffled", None),
    ):
        y, pos, f, u, query, goal, valid = cases(range(5510, 5526), amount)
        stats = {}
        for k, rule in {"raw": None, **rules}.items():
            v = u if rule is None else fit(y, pos, f, u, valid, rule)
            ans = judge(query, v, goal)
            stats[k] = {
                "loss": float(score(ans)),
                "mean": ans.mean(0).tolist(),
                "per_seed": ans.tolist(),
            }
        print(name, {k: round(v["loss"], 4) for k, v in stats.items()})
        trial[name] = stats
    info = {
        "checks": checks,
        "tasks": TASKS,
        "metrics": STAT,
        "trace": steps,
        "fit_seeds": [601, 604],
        "hold_seeds": [5510, 5525],
        "evaluations": trial,
    }
    (folder / "results.json").write_text(json.dumps(info, indent=1, allow_nan=False))
    (folder / "rules.json").write_text(
        json.dumps({k: asdict(v) for k, v in rules.items()}, indent=2)
    )
    return rules


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.out)
