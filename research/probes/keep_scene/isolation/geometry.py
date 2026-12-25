"""Two lifts of signed fields and an optional removal of coherent image motion.

The softmax lift uses the missing translation as a scalar coordinate. The radial lift
uses direction and log speed. These are research hypotheses, not World Model training.
"""

import math

import torch
import torch.nn.functional as F


def mean_channel(x):
    return x.mean(1, keepdim=True)


def dot(a, b):
    return (a * b).sum(1, keepdim=True)


def probability_lift(x, tau=1.0):
    """Softmax probabilities -> radius 2 sphere, plus one independent real coordinate."""
    assert tau > 0
    return 2 * torch.exp(0.5 * F.log_softmax(x / tau, dim=1)), mean_channel(x)


def unlift(point, offset, tau=1.0):
    z = 2 * tau * torch.log(point.clamp_min(1e-30) / 2)
    return z - mean_channel(z) + offset


def chart(x, tau, kind):
    """Equal width, centered coordinates with identity derivative at zero contrast."""
    if kind == "linear":
        return x
    n = x.shape[1]
    if kind == "sphere":
        p, offset = probability_lift(x, tau)
        return (p - mean_channel(p)) * (math.sqrt(n) * tau) + offset
    if kind == "flat-prob":
        p = (x / tau).softmax(1)
        return (p - 1 / n) * (n * tau) + mean_channel(x)
    raise ValueError(kind)


def critic_coordinates(critic, kind, tau):
    """Return an instance-local forward hook for the ordinary joint encoder.

    Use the same condition, antisymmetry, optimizer parameters, and response noise.
    The critic learns about displacements relative to the neutral velocity.
    """

    def before(module, inputs):
        first, second, neutral = inputs[0].chunk(3, dim=-1)

        def relative(field):
            x = (field - neutral).movedim(-1, 1)
            return chart(x, tau, kind).movedim(1, -1)

        return (torch.cat((relative(first), relative(second), neutral), -1),)

    return critic.enc.register_forward_pre_hook(before)


def unit_and_speed(z):
    radius = z.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return z / radius, radius.log()


def log_at(unit, dest):
    """Log map in unit directions, represented in radians."""
    cos = dot(unit, dest).clamp(-1.0, 1.0)
    diff = dest - unit * cos
    sin = diff.norm(dim=1, keepdim=True)
    return diff * (torch.atan2(sin, cos) / sin.clamp_min(1e-7))


def exp_at(unit, d):
    d = d - unit * dot(unit, d)
    angle = d.norm(dim=1, keepdim=True)
    return unit * angle.cos() + d * torch.sinc(angle / math.pi)


def roll(z, axis, k):
    # Replicate outside the frame, never wrap.
    if axis == 2:
        if k > 0:
            return torch.cat((z[:, :, 1:], z[:, :, -1:]), 2)
        return torch.cat((z[:, :, :1], z[:, :, :-1]), 2)
    if k > 0:
        return torch.cat((z[:, :, :, 1:], z[:, :, :, -1:]), 3)
    return torch.cat((z[:, :, :, :1], z[:, :, :, :-1]), 3)


def window(x, size):
    if size == 1:
        return x
    assert size % 2 == 1
    return F.avg_pool2d(x, size, stride=1, padding=size // 2, count_include_pad=False)


def separate(a, b, kind):
    if kind == "flat":
        return b - a, lambda v: a + v
    if kind == "sphere":
        u, r = unit_and_speed(a)
        v, s = unit_and_speed(b)
        # S^(C-1)(2) x R with the speed coordinate measured in the same units.
        return (
            torch.cat((2 * log_at(u, v), 2 * (s - r)), 1),
            lambda z: exp_at(u, 0.5 * z[:, :-1]) * torch.exp(r + 0.5 * z[:, -1:]),
        )
    raise ValueError(kind)


def motion_fit(d, g, h, size, ridge):
    """Weighted least squares in two directions, solved on local neighborhoods."""
    xx, xy, yy, xd, yd = window(
        torch.cat([dot(g, g), dot(g, h), dot(h, h), dot(g, d), dot(h, d)], 1), size
    ).chunk(5, 1)
    eps = (xx + yy) * (0.5 * ridge) + 1e-9
    a, c = xx + eps, yy + eps
    det = (a * c - xy.square()).clamp_min(1e-18)
    return ((c * xd - xy * yd) / det) * g + ((a * yd - xy * xd) / det) * h


def local_edit(
    a,
    b,
    *,
    kind="flat",
    size=5,
    ridge=0.1,
    remove=1.0,
    coarse=0.0,
    gain=1.0,
    radial=1.0,
):
    """Edit in neutral clean-latent coordinates. Inputs are CUDA [B,C,H,W]."""
    assert a.ndim == 4 and a.shape == b.shape and a.is_cuda
    d, back = separate(a, b, kind)
    if remove != 0:
        grads = []
        for axis in (2, 3):
            plus = separate(a, roll(a, axis, 1), kind)[0]
            minus = separate(a, roll(a, axis, -1), kind)[0]
            grads.append(0.5 * (plus - minus))
        d = d - remove * motion_fit(d, *grads, size, ridge)
    if coarse != 0:
        d = d - coarse * window(d, size)
    if radial != 1:
        if kind == "sphere":
            d = torch.cat((d[:, :-1], radial * d[:, -1:]), 1)
        else:
            u, _ = unit_and_speed(a)
            d = d + (radial - 1) * dot(d, u) * u
    return back(d * gain)


def field_target(x, t, n, p, options):
    """Velocity -> predicted clean sample -> local edit -> velocity.

    Uses two cached predictions at one latent. No extra denoiser evaluation.
    """
    assert x.shape == n.shape == p.shape and n.ndim == 4
    t = t.reshape(-1, 1, 1, 1)
    clean = x - t * n
    pos = x - t * p
    return n + (clean - local_edit(clean, pos, **options)) / t
