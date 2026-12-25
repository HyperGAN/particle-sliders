"""Fold a 15-dimensional activation subspace through the original routers.

Only the shared output coordinates are re-estimated. The remaining three
hidden layers and all branch routers come from the original trained slider.
"""

from dataclasses import dataclass

import torch

from research.probes.keep_scene.isolation.universal.carrier import switch


@dataclass
class Control:
    signals: list
    ups: torch.Tensor
    report: dict

    @torch.no_grad()
    def set(self, net, *, timed=True, gain=1.70, text=1.0, delta=None):
        if delta is not None:
            assert delta.shape == (len(net.branches) // 8, 2, 2, self.ups.size(-2))
        for i, b in enumerate(net.branches):
            if timed:
                b.down.weight[-1].copy_(self.signals[i])
            else:
                b.down.weight[-1].zero_()
            b.up.weight.copy_(self.ups[i] * (text if i % 8 in (5, 6) else gain))
            if delta is not None and i % 8 in (3, 7):
                b.up.weight[:, -2:].add_(delta[i // 8, (i % 8) // 4].mT / b.scale)


def _states(net, records, warm, count):
    signals = [
        warm[f"branches.{i}.down.weight"][-1].clone() for i in range(len(net.branches))
    ]
    h = torch.empty(len(signals), 80, count, 16, device=net.particles.device)
    y = torch.empty_like(h)
    score = torch.empty_like(h[..., 0:1])
    for width, rec in records.items():
        ids = rec["ids"]
        assert rec["x"].size(2) >= count
        for i in ids:
            assert (width == 1024) == (i % 8 in (5, 6))
        for start in range(0, len(ids), 8):
            sub = ids[start : start + 8]
            x = rec["x"][start : start + 8, :, :count].float().flatten(1, 2)
            weights = torch.stack([net.branches[i].down.weight for i in sub])
            disc = torch.stack([signals[i] for i in sub])
            idx = torch.tensor(sub, device=x.device)
            h.index_copy_(0, idx, (x @ weights.mT).reshape(len(sub), 80, count, 16))
            score.index_copy_(
                0, idx, (x @ disc.unsqueeze(-1)).reshape(len(sub), 80, count, 1)
            )
            y.index_copy_(0, idx, rec["y"][start : start + 8, :, :count])
    return h, y, score, signals


def _regularize(x, fraction):
    d = x.diagonal()
    d.add_(fraction * d.mean().clamp_min(1.0e-18))
    return x


def _spaces(h, y, up):
    """Keep directions with high observed variance AND high effect downstream.

    Linearization is used only for deciding which dimensions to reserve for
    the switch. Content responses still follow the trained nonlinear graph.
    """
    h = h.double().flatten(0, 1)
    y = y.double()
    U = up.double()
    gu = _regularize((U.mT @ U).mean(0), 1.0e-7)
    mean = h.mean(0)
    xc = h - mean
    yc = y.flatten(0, 1)
    yc = yc - yc.mean(0)
    cov = _regularize(xc.T @ xc / len(xc), 1.0e-5)
    jac = torch.linalg.solve(cov, xc.T @ yc / len(xc))
    g = _regularize(jac @ gu @ jac.T, 0.005)
    chol = torch.linalg.cholesky(cov)
    values, vec = torch.linalg.eigh(chol.T @ g @ chol)
    direction = vec[:, 1:]
    enc = torch.linalg.solve(chol.T, direction)
    dec = (chol @ direction).T
    bias = mean - mean @ enc @ dec
    # Per-branch means are recoverable exactly via the open offset.
    root = torch.linalg.cholesky(gu)
    f = (y - y.mean(1, keepdim=True)).flatten(0, 1) @ root
    eigs, q = torch.linalg.eigh(f.T @ f / len(f))
    pc = q[:, 2:]
    sd = eigs[2:].clamp_min(1.0e-18).sqrt()
    E = (root @ pc) / sd
    D = sd[:, None] * torch.linalg.solve(root.T, pc).T
    report = {
        "linearized_input_discarded": float(values[0] / values.sum()),
        "output_discarded": float(eigs[:2].sum() / eigs.sum()),
    }
    return enc.float(), dec.float(), bias.float(), E.float(), D.float(), report


def _important(pre, next_weight, count):
    z = switch.leaky(pre)
    salience = z.std(0) * next_weight.norm(dim=0)
    return salience.topk(count, sorted=False).indices.sort().values


def _thin(pre, w, b, next_weight, count):
    """Copy retained atoms, preserving omitted means in the next bias."""
    keep = _important(pre, next_weight, count)
    avg = switch.leaky(pre).mean(0)
    avg.index_fill_(0, keep, 0.0)
    out = w.index_select(0, keep), b.index_select(0, keep)
    return out, next_weight.index_select(1, keep), next_weight @ avg


def _content(seq, x, dec, bias, target):
    # Fold the content map into the original weights. The new timing axis
    # is deliberately invisible to the particle routers and content MLP.
    a, b, c, d = (seq[i] for i in (0, 2, 4, 6))
    w = a.weight.clone()
    w[:, :15].copy_(a.weight[:, :16] @ dec.T)
    w[:, 15] = 0
    off = a.bias + a.weight[:, :16] @ bias
    first, w, add = _thin(switch.linear(x, w, off), w, off, b.weight, 382)
    z1 = switch.leaky(switch.linear(x, *first))
    pre = switch.linear(z1, w, b.bias + add)
    second, w, add = _thin(pre, w, b.bias + add, c.weight, 383)
    z2 = switch.leaky(switch.linear(z1, *second))
    pre = switch.linear(z2, w, c.bias + add)
    last, _, _ = _thin(pre, w, c.bias + add, d.weight, switch.SPEC.atoms)
    pre = switch.linear(z2, *last)
    z = switch.leaky(pre)
    # One shared calibration over all branches. No independent per-site
    # affine replacement for the original model.
    zbar = z.mean(0)
    tbar = target.mean(0)
    lhs = z - zbar
    cov = _regularize((lhs.T @ lhs).double(), 0.0002)
    out = torch.linalg.solve(cov, (lhs.T @ (target - tbar)).double()).T.float()
    intercept = tbar - zbar @ out.T
    return first, second, last, (out, intercept), pre


def _error(y, pred, U):
    gu = U.mT @ U

    def power(v):
        return ((v @ gu) * v).sum(-1).sum(-1)

    actual = power(y)
    err = power(pred - y)
    return {
        "relative_rms": float((err.sum() / actual.sum()).sqrt()),
        "per_role_relative_rms": (err.view(-1, 8).sum(0) / actual.view(-1, 8).sum(0))
        .sqrt()
        .tolist(),
    }


@torch.no_grad()
def compress(net, records, warm, *, count=2, slope=128.0):
    """Build the static rank-16 adapter in place, and return control weights."""
    seq = net.net.net
    switch._validate(seq)
    h, y, score, signals = _states(net, records, warm, count)
    early = torch.arange(80, device=h.device).remainder(10) < 3
    shut = switch.pulse(score, slope).reshape(-1, 8, 80, count)
    h = h.flatten(1, 2)
    y = y.flatten(1, 2)
    up = torch.stack([b.up.weight for b in net.branches])
    enc, dec, bias, E, D, report = _spaces(h, y, up)
    report["average_early_open_by_role"] = (
        (1 - shut[:, :, early]).mean((0, 2, 3)).tolist()
    )
    report["average_late_open_by_role"] = (
        (1 - shut[:, :, ~early]).mean((0, 2, 3)).tolist()
    )
    newh = torch.cat((h @ enc, torch.zeros_like(h[:, :, :1])), dim=-1)
    zs = []
    for i, b in enumerate(net.branches):
        layer = b.router[0]
        original = layer.weight.clone()
        layer.weight[:, :15].copy_(original @ dec.T)
        layer.weight[:, 15] = 0.0
        layer.bias.add_(original @ bias)
        b.down.weight[:15].copy_(enc.T @ b.down.weight)
        b.down.weight[15].zero_()
        q = b.router(newh[i])
        weights = (q @ net.particles.T / (net.particles.size(1) ** 0.5)).softmax(-1)
        zs.append(weights @ net.particles)
    x = torch.cat([newh, torch.stack(zs)], dim=2).flatten(0, 1)
    target = (y - y.mean((0, 1))).flatten(0, 1) @ E
    first, second, last, out, pre = _content(seq, x, dec, bias, target)
    switch.install(
        seq,
        first=first,
        second=second,
        last=last,
        out=out,
        envelope=switch.range_for(pre, out),
        slope=slope,
    )
    opened = seq(x)
    x[:, 15] = 1.0
    closed = seq(x)
    metrics = torch.stack(
        [
            (opened[:, :14] - switch.linear(switch.leaky(pre), *out)).abs().max(),
            closed[:, :14].abs().max(),
            (opened[:, -2:] - opened.new_tensor([1.0, 0.0])).abs().max(),
            (closed[:, -2:] - closed.new_tensor([0.0, 1.0])).abs().max(),
        ]
    )
    assert torch.isfinite(metrics).all() and metrics.max() < 0.005, metrics
    report["switch_absolute_max"] = metrics.tolist()
    code = opened[:, :14].reshape(*y.shape[:2], 14)
    centers = y.mean(1) - code.mean(1) @ D
    report["open_compression"] = _error(y, code @ D + centers[:, None], up)
    open_offset = up @ centers.unsqueeze(-1)
    ups = torch.cat((up @ D.T, open_offset, torch.zeros_like(open_offset)), dim=-1)
    assert torch.isfinite(ups).all() and ups.shape == up.shape
    return Control(signals, ups, report)
