"""How much of a rollout can an unchanging weight really reproduce?

Frozen response probes produce a linear output per adapted branch. Different
calls then amplify or suppress that output before the final observation.
We deliberately know the clean controlled behavior. The student cannot see
a clock or change its weights during generation. Cases include a collision
where the correct answers are indistinguishable, and an intentional edit
whose most important change is early. All numerical work uses CUDA.
"""

import argparse
import json
from pathlib import Path

import torch

from research.probes.keep_scene.isolation.universal.endpoints.core import (
    Coefficients,
    loss,
    reverse,
    states,
)

CUDA = "cuda:0"


def check():
    """Compare replay to a full autograd tape, including a nonlinear transition."""

    def draw(*dims):
        return torch.randn(*dims, generator=g, device=CUDA) / 3

    g = torch.Generator(device=CUDA).manual_seed(587)
    x = draw(7, 6)
    errors = {}
    for kind in ("scalar", "diag", "full"):
        weights = [torch.nn.Parameter(draw(6, 3)) for _ in range(4)]
        co = Coefficients(weights, kind)
        with torch.no_grad():
            co.a.copy_(draw(*co.a.shape))
        co.commit()
        with co.original():
            for b, w in zip(co.base, weights, strict=True):
                assert torch.equal(w, b)
        down = draw(len(weights), 6, 3)

        def f(x, down=down, weights=weights):
            return (
                x
                + sum((x @ d).tanh() @ w.T for d, w in zip(down, weights, strict=True))
                * 0.1
            )

        stream = [f] * 7
        target = [draw(*x.shape) for _ in range(len(stream) + 1)]
        vals = states(stream, x)
        marks = {4: 0.45, 7: 1.0}
        v = reverse(stream, vals, target, marks)
        co.pullback()
        got = co.a.grad.clone()
        p = co.a.detach().clone().requires_grad_()
        explicit = [
            w @ (torch.eye(3, device=CUDA) + a) if kind == "full" else w * (1 + a)
            for w, a in zip(co.base, p, strict=True)
        ]
        hist = [x]
        for _ in stream:
            u = hist[-1]
            hist.append(
                u
                + sum((u @ d).tanh() @ w.T for d, w in zip(down, explicit, strict=True))
                * 0.1
            )
        exact = loss(hist, target, marks)
        want = torch.autograd.grad(exact, p)[0]
        assert torch.allclose(want, got, rtol=3e-5, atol=3e-6)
        assert torch.allclose(v, exact.detach(), rtol=1e-6, atol=1.0e-7)
        errors[kind] = float((want - got).abs().max())
        co.close()
    return errors


def problem(rng, case, n=40):
    """Return local and terminal designs [batch, observation, branch].

    The transfer changes at each step, while the editable input is
    constant for every call within an example. This allows cancellations
    over the trajectory even if local fidelity is impossible.
    """

    def z(*shape):
        return torch.randn(*shape, device=CUDA, dtype=torch.float64, generator=rng)

    dtype = {"device": CUDA, "dtype": torch.float64}
    count = 10
    parts = 16
    dim = 10
    latent = 6
    features = z(n, latent)
    loading = z(latent, dim, parts) / (latent * parts) ** 0.5
    coeffs = features @ loading.flatten(1)
    local = coeffs.view(n, 1, dim, parts).expand(-1, count, -1, -1)
    signal = torch.tensor([0.0] * 3 + [1.7] * 7, **dtype).view(1, count, 1)
    gain = torch.ones(1, count, 1, 1, **dtype)
    transport = torch.ones(1, count, dim, 1, **dtype)
    if case == "cancellation":
        # Identical local inputs. Branch-specific downstream effects shift early vs late.
        gain = 1.0 + 0.38 * z(1, count, 1, parts)
    elif case == "fixed":
        # Equal transport at every step. A single scalar suffices at the endpoint.
        pass
    elif case == "collision":
        # Two items are observationally equivalent to the student at its final
        # readout but demand different answers from hidden schedules.
        features[1::2] = features[::2]
        local = (
            (features @ loading.flatten(1))
            .view(n, 1, dim, parts)
            .expand(-1, count, -1, -1)
        )
        signal = signal.expand(n, -1, -1).clone()
        signal[1::2].neg_()
    else:
        transport = torch.exp(0.24 * z(1, count, dim, 1))
        if case in ("weak", "variable", "early", "full"):
            gain = 1.0 + 0.6 * z(1, count, 1, parts)
        if case in ("variable", "early", "full"):
            gain = gain + 0.65 * z(n, count, 1, parts)
        if case == "early":
            # An edit intended to change the broad structure.
            signal = signal.flip(1)
        if case == "full":
            signal = torch.ones_like(signal)
    local = (local * gain).contiguous()
    wanted = local.sum(-1) * signal
    propagated = transport.flip(1).cumprod(dim=1).flip(1)
    terminal = (local * propagated).mean(1)
    t_goal = (wanted * propagated.squeeze(-1)).mean(1)
    return local.flatten(1, 2), wanted.flatten(1), terminal, t_goal


def design(x, y):
    a = x.flatten(0, 1)
    b = y.reshape(-1, 1)
    norm = b.square().sum().clamp_min(1.0e-10)
    return a.T @ a / norm, a.T @ b / norm


def probe(seed, case, recipes):
    rng = torch.Generator(device=CUDA).manual_seed(seed)
    x, y, u, v = problem(rng, case)
    split = 8
    local, lb = design(x[:split], y[:split])
    end, eb = design(u[:split], v[:split])
    eye = torch.eye(end.shape[0], device=CUDA, dtype=end.dtype)
    one = torch.ones_like(eb)
    w = torch.tensor(recipes, device=CUDA, dtype=end.dtype)
    t = w[:, 0, None, None]
    r = w[:, 1, None, None]
    left = t * local + (1 - t) * end + r * eye
    rhs = t * lb + (1 - t) * eb + r * one
    theta = torch.linalg.solve(left, rhs).squeeze(-1)
    theta = torch.cat([one.T, theta], dim=0)

    def score(a, b):
        b = b[split:]
        out = torch.einsum("ndk,vk->vnd", a[split:], theta)
        power = b.square().sum().clamp_min(1.0e-12)
        gain = (out * b).sum((1, 2)) / power
        err = (out - b).square().sum((1, 2)) / power
        side = (out - gain[:, None, None] * b).square().sum((1, 2)) / power
        return torch.stack((err, gain, side), dim=-1)

    return torch.cat((score(u, v), score(x, y)), dim=-1)


def run():
    assert torch.cuda.device_count() == 1 and __debug__
    result = {"max_gradient_error": check()}
    cases = ["cancellation", "fixed", "weak", "variable", "early", "full", "collision"]
    rules = [
        (blend, ridge)
        for blend in (0.0, 0.04, 0.2, 0.6, 1.0)
        for ridge in (1.0e-7, 0.003, 0.03, 0.15)
    ]

    def series(start, n):
        return torch.stack(
            [
                torch.stack([probe(i, case, rules) for case in cases])
                for i in range(start, start + n)
            ]
        )

    fit = series(400, 8)
    test = series(1600, 24)
    assert torch.isfinite(fit).all() and torch.isfinite(test).all()
    # Never tune on the constructed identifiability failure.
    j = int(fit[:, :-1, 1:, 0].mean((0, 1)).argmin()) + 1
    k = int(fit[:, :-1, -4:, 0].mean((0, 1)).argmin()) + len(rules) - 3
    assert rules[k - 1][0] == 1.0
    result["method"] = {"path_only": rules[k - 1], "selected": rules[j - 1]}
    result["grid"] = rules
    result["keys"] = [
        "terminal_error",
        "terminal_gain",
        "terminal_off_axis",
        "local_error",
        "local_gain",
        "local_off_axis",
    ]
    result["train"] = fit.mean(0).tolist()
    result["test"] = test.mean(0).tolist()
    result["cases"] = cases
    result["summary"] = {
        case: {
            name: result["test"][i][idx]
            for name, idx in (
                ("ordinary", 0),
                ("path_only", k),
                ("selected", j),
                ("terminal", 1),
            )
        }
        for i, case in enumerate(cases)
    }
    assert result["summary"]["cancellation"]["terminal"][0] < 1.0e-8
    assert result["summary"]["collision"]["selected"][0] >= 0.9999
    assert result["summary"]["full"]["ordinary"][0] < 1.0e-20
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = run()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("x") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    print(out["max_gradient_error"], out["method"])
    for name, row in out["summary"].items():
        print(name, {k: round(v[0], 6) for k, v in row.items()})
