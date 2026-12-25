"""Select the strength of a norm-preserving orientation by held-out contexts.

The ordinary orientation is in the search. A criterion measures local residual
alignment on held-out prompts. It cannot certify end-to-end sample quality.
"""

import torch
import torch.nn.functional as F

PRIORS = (0.25, 1.0, 4.0, 16.0, 64.0)


def polar(a):
    """Thin polar decomposition on the rank-size Gram, with a stable fallback."""
    if not a.is_cuda or a.dtype != torch.float64:
        raise ValueError("Expected a CUDA FP64 covariance")
    s, v = torch.linalg.eigh(a.mT @ a)
    if (s[..., 0] <= s[..., -1] * 1e-10).any():
        left, _, right = torch.linalg.svd(a, full_matrices=False)
        return left @ right
    inv = (v * s.rsqrt().unsqueeze(-2)) @ v.mT
    return a @ inv


@torch.no_grad()
def search(weight, z, target, folds=4):
    """Compare and cross-fit priors. Input shapes [B,C,r], [B,N,r], [B,N,C].

    Consecutive rows belong to one prompt. The four folds are consecutive,
    equally large groups of whole prompts and no prompt straddles two folds.
    """
    if not (
        weight.ndim == z.ndim == target.ndim == 3
        and weight.is_cuda
        and weight.device == z.device == target.device
        and len(weight) == len(z) == len(target)
        and weight.shape[1] >= weight.shape[2] == z.size(-1)
        and target.shape[1:] == (z.size(1), weight.size(1))
        and 2 <= folds <= z.size(1)
        and z.size(1) % folds == 0
    ):
        raise ValueError("Mismatched or incomplete grouped rotation inputs")
    b, _, r = weight.shape
    q, upper = torch.linalg.qr(weight.double(), mode="reduced")
    x = (z.double() @ upper.mT).unflatten(1, (folds, -1))
    t = target.double().unflatten(1, (folds, -1))
    size = t.norm(dim=-1, keepdim=True)
    valid = size > 0
    desired = torch.where(valid, t / size.clamp_min(1e-24), 0.0)
    u = x.norm(dim=-1, keepdim=True)
    cross = (desired * u).mT @ x
    energy = (u.square() * valid).sum(dim=2, keepdim=True)
    total = cross.sum(1, keepdim=True)
    mass = energy.sum(1, keepdim=True)
    # Hold out one group at a time, then refit on all calibration prompts.
    matrices = torch.cat((total - cross, total), 1)
    weights = torch.cat((mass - energy, mass), 1).clamp_min(1e-24)
    anchor = q[:, None] / r

    def held_score(axes):
        cosine = (axes * cross).sum((-1, -2)) / energy[:, :, 0, 0].clamp_min(1e-24)
        return cosine.mean(1)

    selection = [weight]
    validation = [held_score(q[:, None])]
    for value in PRIORS:
        axes = polar(matrices / weights + value * anchor)
        validation.append(held_score(axes[:, :folds]))
        candidate = (axes[:, -1] @ upper).to(weight.dtype)
        selection.append(torch.where(mass[:, 0] > 0, candidate, weight))
    old = weight.double()
    candidates = torch.stack(selection, dim=1)
    score = torch.stack(validation, 1)
    choice = score.argmax(1)
    auto = candidates[torch.arange(b, device=weight.device), choice]
    gram = old.mT @ old
    trial = candidates.double()
    diff = (trial.mT @ trial - gram[:, None]).flatten(2).norm(dim=2)
    change = diff / gram.flatten(1).norm(dim=1).clamp_min(1e-24)[:, None]
    if not (change.amax() < 2e-6 and torch.isfinite(score).all()):
        raise ArithmeticError("Invalid orientation fit")
    status = {
        "cv": score,
        "choice": choice,
        "gram_relative": change,
        "up_cosine": F.cosine_similarity(
            old.flatten(1)[:, None], trial.flatten(2), dim=2
        ),
    }
    return {
        "rotate": selection[1 + PRIORS.index(1.0)],
        "rotate-soft": selection[1 + PRIORS.index(16.0)],
        "rotate-strong": selection[1 + PRIORS.index(0.25)],
        "rotate-cv": auto,
    }, status


@torch.no_grad()
def controls(device):
    """Known orthogonal edit on held-out rank inputs and a radial counterexample."""
    from .rotation import rotate

    g = torch.Generator(device=device).manual_seed(9021009)
    w = torch.randn(4, 64, 8, device=device, generator=g, dtype=torch.float32)
    z = torch.randn(4, 128, 8, device=device, generator=g, dtype=torch.float64)
    start = z @ w.double().mT
    q = torch.linalg.qr(
        torch.randn(4, 64, 64, device=device, generator=g, dtype=torch.float64)
    )[0]
    teacher = start @ q.mT
    teacher[1] = start[1] * 2
    teacher[2] = 0
    teacher[3] = torch.randn(128, 64, device=device, generator=g, dtype=torch.float64)
    candidates, stats = search(w, z, teacher)
    ref, _ = rotate(w, z, teacher)
    if not torch.allclose(ref, candidates["rotate"], atol=3e-6, rtol=3e-6):
        raise RuntimeError("Independent SVD and grouped determinations disagree")
    # No directional signal must make this exactly the identity operation.
    if not torch.equal(candidates["rotate-cv"][2], w[2]):
        raise RuntimeError("A null perturbation changed a projection")
    # A request to double the edit cannot be implemented by an orthogonal map.
    if not torch.allclose(candidates["rotate-cv"][1], w[1], atol=3e-6, rtol=3e-6):
        raise RuntimeError("A radial perturbation changed its original orientation")
    # Score the learned orientation on completely fresh rank inputs.
    test = torch.randn(4, 96, 8, device=device, generator=g, dtype=torch.float64)
    old = test @ w.double().mT
    new = test @ candidates["rotate-cv"].double().mT
    delta = ((old.norm(dim=-1) - new.norm(dim=-1)) / old.norm(dim=-1)).abs()
    if not delta.amax() < 2e-6:
        raise RuntimeError("A local edit size changed on unseen states")
    same = old[0] @ q[0].mT
    old_cos = F.cosine_similarity(old[0], same, dim=1).mean()
    new_cos = F.cosine_similarity(new[0], same, dim=1).mean()
    if not new_cos > old_cos:
        raise RuntimeError("Did not recover the planted rotation")
    return {
        "ordered_priors": ["ordinary", *PRIORS],
        "tasks": ["fixed rotation", "double radius", "no signal", "random direction"],
        "choice": stats["choice"].tolist(),
        "cv": stats["cv"].tolist(),
        "max_gram_relative": stats["gram_relative"].amax().item(),
        "unseen_max_norm_change": delta.amax().item(),
        "unseen_teacher_cosines": [old_cos.item(), new_cos.item()],
    }
