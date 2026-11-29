"""Replay an exact signed union through independently routed native projections."""
from copy import deepcopy
from contextlib import ExitStack
import math

import torch


def install_residuals(plans):
    """Attach extra native deltas and return a teardown callable.

    Each plan is (first_projection, first_weight, [(weight, delta), ...]).
    A delta receives the same host input as the first projection and produces
    a residual at nominal strength one, including its own alpha/rank factor.
    The first projection retains its forward binding and its owner's scale
    schedule. All extra branches therefore share the same outer control.
    """
    def with_residuals(projection, base, extra):
        def forward(x):
            value = base(x)
            outer = projection.multiplier
            if outer != 0:
                for weight, delta in extra:
                    value = value + delta(x) * (outer * weight)
            return value
        return forward

    with ExitStack() as cleanup:
        seen = set()
        for projection, first_weight, extra in plans:
            extra = tuple(extra)
            if id(projection) in seen or not extra:
                raise ValueError("expected one multi-source plan per native projection")
            seen.add(id(projection))
            if not math.isfinite(first_weight) or any(not math.isfinite(w) for w, _ in extra):
                raise ValueError("nonfinite source strength")
            original = projection.org_forward
            scale = projection.scale
            projection.org_forward = with_residuals(projection, original, extra)
            cleanup.callback(setattr, projection, "org_forward", original)
            projection.scale = scale * first_weight
            cleanup.callback(setattr, projection, "scale", scale)
        if not seen:
            raise ValueError("no native routed projections to merge")
        return cleanup.pop_all().close


def _zero_base(x):
    # Every supported branch adds its native residual to the base return.
    return 0


def install_routed_union(session, packets, weights):
    """Bind a validated AdapterParameters RAW rack on one loaded native base.

    The original source has already been loaded by the product. Each extra
    source gets its own bank and detached local projection modules. Preserve
    the product's forward code, alpha, dtype conversions and graph operators.
    """
    network = session.binding.network
    adapter = network._scale_context.__self__
    if len(packets) != len(weights) or len(packets) < 2:
        raise ValueError("a native rack requires at least two weighted sources")
    leaves = {id(p): f"weights.{i}" for i, p in enumerate(network.weights)}
    cloud_key = leaves[id(network.particles)]
    expected = {f"weights.{i}" for i in range(len(network.weights))}
    extra_states = [packet["network"] for packet in packets[1:]]
    clouds = []
    for state in extra_states:
        if set(state) != expected:
            raise ValueError("source RAW leaf names differ from attached parameters")
        for i, parameter in enumerate(network.weights):
            value = state[f"weights.{i}"]
            if value.shape != parameter.shape or value.dtype != parameter.dtype or not value.isfinite().all():
                raise ValueError(f"invalid RAW source parameter weights.{i}")
        clouds.append(state[cloud_key].detach().to(network.particles))

    plans = []
    consumed = {cloud_key}
    for branch in adapter.modules():
        if getattr(branch, "_particles", None) is not network.particles:
            continue
        parameters = {k: leaves[id(p)] for k, p in branch.named_parameters()}
        consumed.update(parameters.values())
        extra = []
        for weight, state, bank in zip(weights[1:], extra_states, clouds, strict=True):
            # Memoize the base method to avoid copying any frozen model tree.
            projection = deepcopy(branch, {id(branch.org_forward): _zero_base,
                                           id(network.particles): bank})
            with torch.no_grad():
                for key, parameter in projection.named_parameters():
                    parameter.copy_(state[parameters[key]])
            projection.requires_grad_(False).eval()
            projection.multiplier = 1.
            extra.append((weight, projection))
        plans.append((branch, weights[0], extra))
    if consumed != expected:
        raise ValueError("native merge cannot account for every trainable source leaf")
    return install_residuals(plans)
