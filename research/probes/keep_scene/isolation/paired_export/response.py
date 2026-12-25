"""Fit small, fixed edits to up matrices via the sensitivity of the final output.

The adapter runs unmodified during calibration. A row is a matched prediction,
baseline and paired teacher, all evaluated on the same input. The two scalars
we differentiate are the component of the learned edit in the teacher direction
and the size of its orthogonal remainder. Ordinary inference uses the resulting
weights without a hook, auxiliary model, time signal or second prediction.

The remainder is a proxy for error against the teacher. It need not coincide
with what a person considers unwanted. A cross-prompt check of a local linear
prediction does not constitute evidence about generated samples.
"""

from collections import defaultdict
from dataclasses import dataclass

import torch


def components(delta, goal):
    """Return signed parallel component and orthogonal norm, in native units."""
    if delta.shape != goal.shape or not delta.is_cuda or not goal.is_cuda:
        raise ValueError("Expected paired responses of the same shape on CUDA")
    edit = delta.float().flatten()
    wanted = goal.detach().float().flatten()
    direction = wanted / wanted.norm().clamp_min(1.0e-18)
    parallel = edit.dot(direction)
    other = (edit - parallel * direction).norm()
    return torch.stack((parallel, other))


@dataclass
class Evidence:
    values: torch.Tensor  # rows x 2, normalized by the old response size
    jac: torch.Tensor  # (rows * 2) x branches x rank x rank
    groups: list
    positions: list


def _sym(x):
    return (x + x.mT) * 0.5


def _kernel(x):
    z = x.flatten(1).double()
    raw = _sym(z @ z.T)
    scale = raw.diagonal().mean()
    return raw / scale.clamp_min(1.0e-24), scale.clamp_min(1.0e-24)


def _fold_masks(data):
    # Keep the complete trajectory of each prompt within a single fold.
    labels = {g: i for i, g in enumerate(dict.fromkeys(data.groups))}
    count = min(4, len(labels))
    if count < 2:
        return None
    dev = data.values.device
    fold = torch.tensor([labels[g] % count for g in data.groups], device=dev)
    return (
        fold[None, :] != torch.arange(count, device=dev)[:, None]
    ).repeat_interleave(2, -1)


def objectives(data, diagnostic):
    v = data.values.double()
    a, b = v.unbind(-1)
    # Aim to remove most of the *measured* mismatch. A first order approximation
    # can only see its component in the original residual direction.
    target = {
        "paired": torch.stack((a.relu() - a, -0.75 * b), -1),
        "paired-push": torch.stack((1.25 * a.relu() - a, -0.75 * b), -1),
    }
    if diagnostic:
        # Diffusion-only comparison. Uses cached order to fit ordinary weights,
        # never reads or modifies the scheduler at inference.
        positions = torch.tensor(data.positions, device=v.device)
        late = (positions >= 0.3).to(v)
        target["paired-time"] = (1.7 * late - 1.0)[:, None] * v
        target["paired-time-clean"] = torch.stack(
            (late * 1.7 * a.relu() - a, (0.65 * late - 1.0) * b), -1
        )
    return target


class Linearized:
    """Interpolate branch gains and full low-rank changes with a dual kernel."""

    def __init__(self, data, diagnostic=False):
        assert data.jac.is_cuda and data.values.is_cuda and data.jac.ndim == 4
        n, _b, r, q = data.jac.shape
        assert r == q and n == data.values.numel() and n == 2 * len(data.groups)
        self.data = data
        self.eye = torch.eye(n, device=data.values.device, dtype=torch.float64)
        goals = objectives(data, diagnostic)
        self.labels = list(goals)
        self.target = torch.stack([v.flatten() for v in goals.values()], -1)
        self.mask = _fold_masks(data)
        # dY/dT = U^T @ dY/dU. The directional derivative in the identity
        # direction is the trace, i.e. dY/dg for one gain per branch.
        self.scalar = data.jac.diagonal(dim1=-2, dim2=-1).sum(-1)
        self.k0, self.s0 = _kernel(self.scalar)
        self.k1, self.s1 = _kernel(data.jac)
        assert torch.isfinite(self.k0).all() and torch.isfinite(self.k1).all()

    def score(self, proposals):
        """Cross-fit each vector of targets in one solve for each proposal."""
        assert self.mask is not None
        dev = self.target.device
        options = torch.tensor(proposals, device=dev, dtype=self.target.dtype)
        mix, ridge = options.unbind(-1)
        kernel = self.k0 + (self.k1 - self.k0) * mix[:, None, None]
        m = self.mask[None, :, :, None].to(self.target)
        grams = kernel[:, None] * m * m.mT + ridge[:, None, None, None] * self.eye
        beta = torch.linalg.solve(
            grams, (self.target * m).expand(len(options), -1, -1, -1)
        )
        fit = (kernel[:, None] @ (m * beta) * (1 - m)).sum(1)
        err = (fit - self.target).square()
        costs = err.sum(1) / self.target.square().sum(0).clamp_min(1.0e-16)
        if not torch.isfinite(costs).all():
            raise RuntimeError("Non-finite cross-prompt errors")
        return costs

    def fit(self, mix, ridge, idx):
        goal = self.target[:, idx]
        k = self.k0 + mix * (self.k1 - self.k0)
        dual = torch.linalg.solve(k + ridge * self.eye, goal)
        f = (dual @ self.scalar.double()) * ((1 - mix) / self.s0)
        w = ((dual * (mix / self.s1)).float() @ self.data.jac.flatten(1)).view(
            self.data.jac.shape[1:]
        )
        t = w.double() + torch.diag_embed(f[:, None].expand(-1, w.size(-1)))
        # Bound a step in the local linearization, without fitting an image
        # metric. Limit the global RMS and any single branch's operator norm.
        # Matrix norms use a small r by r Gram per branch.
        largest = (
            torch.linalg.eigvalsh(_sym(t.mT @ t))[:, -1].clamp_min(0).sqrt().amax()
        )
        rms = (t.square().sum(-1).mean()).sqrt()
        scale = (
            torch.stack((torch.ones_like(rms), largest / 2.0, rms / 0.65))
            .amax()
            .reciprocal()
        )
        # Check both the analytic dual and the flattened primal use the same
        # parameter orientation. The half and full exports share this fit.
        step = scale * t
        predicted = (self.data.jac.flatten(1) @ step.flatten().float()).double()
        torch.testing.assert_close(predicted, (k @ dual) * scale, rtol=1e-3, atol=3e-4)
        residual = (predicted - goal).square().sum() / goal.square().sum().clamp_min(
            1e-16
        )
        return step.float(), {
            "basis_mix": mix,
            "ridge": ridge,
            "trust_multiplier": float(scale),
            "rms_step": float(rms * scale),
            "largest_step": float(largest * scale),
            "predicted_relative_mse": float(residual),
        }

    def solve(self):
        options = [(m, r) for m in (0.0, 0.5, 1.0) for r in (0.1, 1.0, 10.0)]
        if self.mask is None:
            chosen = [1] * len(self.labels)
            scores = None
        else:
            scores = self.score(options)
            for fraction in (0.5, 0.25):
                # Independent local steps around each currently best fit.
                add = []
                for idx in scores.argmin(0).tolist():
                    m, r = options[idx]
                    for sign in (-1.0, 1.0):
                        a = max(0.0, min(1.0, m + sign * fraction * 0.5))
                        add.extend([(a, r), (m, r * 10.0 ** (sign * fraction))])
                new = [pair for pair in dict.fromkeys(add) if pair not in options]
                if new:
                    scores = torch.cat((scores, self.score(new)), 0)
                    options.extend(new)
            chosen = scores.argmin(0).tolist()
        result, checks = {}, {}
        for i, name in enumerate(self.labels):
            pick = chosen[i]
            result[name], checks[name] = self.fit(*options[pick], i)
            checks[name]["cv_relative_mse"] = (
                float(scores[pick, i]) if scores is not None else None
            )
        result["paired-half"] = result["paired"] * 0.5
        return result, {
            "targets": self.labels,
            "search": options,
            "grouped_cv": scores.tolist() if scores is not None else None,
            "selected": checks,
        }


class Surgery:
    """Temporary calibration helper. Pass a frozen host with its attached slider."""

    def __init__(self, adapter):
        if not __debug__ or torch.cuda.device_count() != 1:
            raise RuntimeError(
                "Expected one visible leased CUDA device and Python assertions"
            )
        branches = getattr(adapter, "branches", None)
        if branches is None:
            branches = adapter.adapters
        if hasattr(branches, "values"):
            branches = branches.values()
        self.up = tuple(branch.up.weight for branch in branches)
        if not self.up or not all(x.ndim == 2 and x.is_cuda for x in self.up):
            raise ValueError("Expected CUDA up projections")
        if len({x.shape[-1] for x in self.up}) != 1 or len(
            {id(x) for x in self.up}
        ) != len(self.up):
            raise ValueError("Expected independent up matrices of common rank")
        self.original = tuple(x.detach().clone() for x in self.up)
        shape_groups = defaultdict(list)
        for i, x in enumerate(self.up):
            shape_groups[x.shape].append(i)
        self.batches = []
        for indices in shape_groups.values():
            stacked = torch.stack([self.original[i].float() for i in indices])
            self.batches.append((indices, stacked))
        self.records = []
        self.applied = False
        self.report = {}

    @torch.no_grad()
    def project(self, gradients):
        pieces = [None] * len(self.up)
        for indices, u in self.batches:
            grads = torch.stack(
                [
                    gradients[i].float()
                    if gradients[i] is not None
                    else torch.zeros_like(self.original[i], dtype=torch.float32)
                    for i in indices
                ]
            )
            jac = u.mT @ grads
            for i, j in zip(indices, jac.unbind(), strict=True):
                pieces[i] = j
        return torch.stack(pieces)

    @torch.enable_grad()
    def probe(self, forward, n, p, *, group, position=0.0):
        """Record one calibration row. Keep adapter strength 1 during both VJPs."""
        if self.applied or torch.is_inference_mode_enabled():
            raise RuntimeError(
                "Probe needs unmodified slider weights and an enabled autograd graph"
            )
        if not n.is_cuda or not p.is_cuda:
            raise ValueError("Move both reference tensors to CUDA before probe")
        flags = [x.requires_grad for x in self.up]
        try:
            for x in self.up:
                x.requires_grad_(True)
            y = forward()
            if (
                not y.is_cuda
                or not y.requires_grad
                or not (y.shape == n.shape == p.shape)
            ):
                raise ValueError(
                    "Forward must return differentiable CUDA responses matching n and p"
                )
            goal = p.detach().float() - n.detach().float()
            delta = y.float() - n.detach().float()
            old = components(delta, goal)
            size = torch.maximum(delta.detach().norm(), 0.01 * goal.norm()).clamp_min(
                1.0e-12
            )
            scaled = old / size
            directions = []
            for i in range(2):
                grad = torch.autograd.grad(
                    scaled[i], self.up, retain_graph=(i == 0), allow_unused=True
                )
                directions.append(self.project(grad))
                del grad
            self.records.append(
                (scaled.detach(), torch.stack(directions), group, float(position))
            )
            return scaled.detach()
        finally:
            for x, flag in zip(self.up, flags, strict=True):
                x.requires_grad_(flag)

    def evidence(self):
        if not self.records:
            raise ValueError("No calibration pairs recorded")
        values, jac, groups, positions = zip(*self.records, strict=True)
        return Evidence(
            torch.stack(values), torch.cat(jac), list(groups), list(positions)
        )

    @torch.no_grad()
    def solve(self, *, diagnostic=False):
        data = self.evidence()
        if not bool(data.jac.abs().amax() > 0):
            raise RuntimeError("Adapter has no finite response to any calibration pair")
        result, checks = Linearized(data, diagnostic).solve()
        self.report = {
            "rows": len(data.groups),
            "groups": len(set(data.groups)),
            "branches": len(self.up),
            "rank": self.up[0].shape[1],
            "normalized_parallel_and_other": data.values.tolist(),
            **checks,
        }
        return result

    @torch.no_grad()
    def apply(self, step):
        """Bake U + U @ step from the immutable original, never cumulatively."""
        rank = self.up[0].shape[1]
        if (
            not step.is_cuda
            or tuple(step.shape) != (len(self.up), rank, rank)
            or not torch.isfinite(step).all()
        ):
            raise ValueError("Expected one finite CUDA transform per up projection")
        for indices, originals in self.batches:
            changes = step[indices].to(originals)
            newer = originals + originals @ changes
            for i, value in zip(indices, newer.unbind(), strict=True):
                self.up[i].copy_(value)
        self.applied = True

    @torch.no_grad()
    def restore(self):
        for x, original in zip(self.up, self.original, strict=True):
            x.copy_(original)
        self.applied = False
