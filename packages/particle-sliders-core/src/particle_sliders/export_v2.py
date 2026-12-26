"""Calibrate delivery weights from the fitted model's own paired training rows.

Save the FULL continuation checkpoint before entering the context. Serialize
the delivered adapter (or take a deep copy) inside. Inference and distillation
consume those bytes without another fit.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, replace
from hashlib import sha256
import json
import re

import torch
from torch import nn

from .export_receipt import EXPORT_V2, RAW, SCHEMA, verify_receipt, write_receipt
from .isolation import (
    CalibrationConfig, CalibrationExample, _graph_up_parameters, calibrated_export, extract_up_sites,
)
from .lifecycle import _network_observation


__all__ = ["EXPORT_V2", "RAW", "example_weights", "export_weights", "verify_receipt", "write_receipt"]
_IN_DELIVERY = ContextVar("particle_sliders_exporting", default=False)


def _indices(count, limit):
    """Visit the full range of ordered states, bounding materialized rows."""
    if type(limit) is not int or limit < 1:
        raise ValueError("max_examples must be a positive integer")
    if not count:
        raise ValueError("Export needs at least one frozen training example")
    if count <= limit:
        return range(count)
    if limit == 1:
        return [count // 2]
    return [i * (count - 1) // (limit - 1) for i in range(limit)]


def _conditioning_key(value):
    """Group by conditioning, ignoring latent, teacher direction and timestep."""
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu().contiguous()
        raw = t.reshape(-1).view(torch.uint8)
        try:
            data = memoryview(raw.numpy())
        except RuntimeError:  # PyTorch with no NumPy bridge
            data = bytes(raw.tolist())
        return ("tensor", str(t.dtype), tuple(t.shape), sha256(data).digest())
    if isinstance(value, Mapping):
        return ("mapping", frozenset((k, _conditioning_key(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return ("sequence", tuple(map(_conditioning_key, value)))
    hash(value)
    return (type(value), value)


def _group(index, prepared):
    row = getattr(prepared, "row", prepared)
    if getattr(row, "neutral_ids", None) is not None:
        history = getattr(row, "history_tokens", 0)
        ids = row.neutral_ids
        if not 0 <= history <= len(ids):
            raise ValueError("Invalid neutral history length")
        return _conditioning_key(ids[:len(ids) - history])
    for field in ("group", "prompt_id", "case_id"):
        label = getattr(row, field, None)
        if label is not None:
            return label
    if row is not prepared and hasattr(row, "neutral"):
        return _conditioning_key(row.neutral)
    # A prepared numerical response itself is not a prompt identifier.
    return index


def _examples(game, groups, predict, limit):
    rows = game.rows
    count = len(rows)
    if groups is not None and not callable(groups) and len(groups) != count:
        raise ValueError("Expected one calibration group per training row")
    if predict is None:
        predict = game.backend.generated
    for i in _indices(count, limit):
        row = rows[i]
        if groups is None:
            label = _group(i, row)
        elif callable(groups):
            label = groups(i, row)
        else:
            label = groups[i]
        yield CalibrationExample(label, row.neutral, row.target, lambda r=row: predict(r))


def _partition(examples, validation):
    labels = tuple(dict.fromkeys(e.group for e in examples))
    if validation is not None:
        if set(labels).intersection(e.group for e in validation):
            raise ValueError("Training and validation groups overlap")
        return examples, validation
    # With at least three groups reserve every fourth group, counting
    # backwards, for nonlinear damping. Keep at least two for grouped CV.
    if len(labels) < 3:
        return examples, ()
    held = set(labels[::-4])
    return ([e for e in examples if e.group not in held],
            [e for e in examples if e.group in held])


def _sites(adapter, explicit):
    if explicit is not None:
        explicit = tuple(explicit)
        if len({s.name for s in explicit}) != len(explicit):
            raise ValueError("Duplicate output projection name")
        resolved = extract_up_sites(None, params={s.name: s.param for s in explicit})
        if len(resolved) != len(explicit):
            raise ValueError("Duplicate output projection parameter")
    elif isinstance(getattr(adapter, "weights", None), nn.ParameterList) and hasattr(adapter, "names"):
        # AdapterParameters registers the original leaves under numeric keys.
        # Resolve only its owned LoRA up projections, never the base model.
        named = dict(zip(adapter.names, adapter.weights, strict=True))
        if len(named) != len(adapter.names):
            raise ValueError("Duplicate named adapter parameter")
        owned = dict(_graph_up_parameters(named))
        for name, param in named.items():
            if re.search(r"(?:^|\.)(?:up|lora_up|lora_B(?:\.[^.]+)?)\.weight$", name):
                owned[name] = param
        resolved = extract_up_sites(None, params=owned)
    else:
        resolved = extract_up_sites(adapter)
    members = {id(p) for p in adapter.parameters()}
    if any(id(s.param) not in members for s in resolved):
        raise ValueError("Output projection is not owned by the adapter")
    return resolved


def _on_device(example, device):
    if not isinstance(example, CalibrationExample) or not callable(example.predict):
        raise TypeError("Expected a CalibrationExample with a prediction callback")

    def frozen(value):
        if not isinstance(value, torch.Tensor) or value.requires_grad or not torch.isfinite(value).all():
            raise ValueError("Expected finite, frozen response fields")
        return value.detach().to(device)

    def predict():
        result = example.predict()
        if not isinstance(result, torch.Tensor) or not torch.isfinite(result).all():
            raise ValueError("Non-finite native response during calibration")
        return result

    if (not isinstance(example.neutral, torch.Tensor) or not isinstance(example.target, torch.Tensor)
            or not example.neutral.is_floating_point() or not example.target.is_floating_point()
            or example.neutral.numel() < 1 or example.neutral.shape != example.target.shape):
        raise ValueError("Expected matching floating-point neutral and target responses")
    return replace(example, neutral=frozen(example.neutral), target=frozen(example.target),
                   mask=None if example.mask is None else frozen(example.mask), predict=predict)


@contextmanager
def _one_delivery():
    token = _IN_DELIVERY.set(True)
    try:
        yield
    finally:
        _IN_DELIVERY.reset(token)


@contextmanager
def _delivery(adapter, prepare, *, policy, observation, sites, config):
    if policy not in (EXPORT_V2, RAW):
        raise ValueError("Expected paired-up-v2 or raw export policy")
    base = dict(schema=SCHEMA, policy=policy)
    if _IN_DELIVERY.get():
        raise RuntimeError("Nested weight delivery would reuse an already calibrated teacher")
    if policy == RAW:
        yield dict(base, status=RAW, reason=None, report=None)
        return
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Paired calibration needs differentiable predictions outside inference_mode")
    if config is None:
        config = CalibrationConfig()
    if not isinstance(adapter, nn.Module):
        adapter = nn.ModuleList(list(adapter.values() if isinstance(adapter, Mapping) else adapter))
    projections = _sites(adapter, sites)
    device = projections[0].param.device
    devices = [device.index] if device.type == "cuda" else []
    with _one_delivery(), _network_observation(adapter, 0, devices=devices, observation=observation):
        samples, held = prepare()
        samples = [_on_device(x, device) for x in samples]
        if held is not None:
            held = [_on_device(x, device) for x in held]
        fit, valid = _partition(samples, held)
        with torch.enable_grad(), calibrated_export(
                adapter, fit, validation=valid, sites=projections, config=config) as result:
            status = "identity" if result.fallback == "identity" else "calibrated"
            receipt = dict(base, status=status, reason=result.fallback, report=result.to_dict(),
                           validation_examples=len(valid), validation_groups=len({e.group for e in valid}),
                           config=asdict(config))
            with torch.no_grad():
                yield json.loads(json.dumps(receipt, allow_nan=False))


@contextmanager
def export_weights(game, *, policy=EXPORT_V2, groups=None, observation=None,
                   adapter=None, predict=None, sites=None, config=None, max_examples=32):
    """Yield a JSON receipt while the calibrated live weights are installed.

    Pass group IDs for all rows or a callable (index, prepared_row) -> ID.
    Products with their own prediction conventions can supply predict(row).
    No optimizer update, schedule step or test example participates in the fit.
    """
    if getattr(game, "_failed", False):
        raise RuntimeError("Cannot deliver a failed training update")
    if isinstance(getattr(game, "completed_steps", None), int) and game.completed_steps < 1:
        raise ValueError("Delivery requires a completed training update")
    if adapter is None:
        adapter = game.network

    def prepare():
        return _examples(game, groups, predict, max_examples), None

    with _delivery(adapter, prepare, policy=policy, observation=observation,
                   sites=sites, config=config) as info:
        yield info


@contextmanager
def example_weights(adapter, examples, *, validation=None, policy=EXPORT_V2,
                    observation=None, sites=None, config=None, max_examples=32):
    """The same delivery rule for product-owned native calibration examples."""
    def prepare():
        def take(rows):
            return [rows[i] for i in _indices(len(rows), max_examples)]
        held = None if validation is None else (take(validation) if len(validation) else [])
        return take(examples), held

    with _delivery(adapter, prepare, policy=policy, observation=observation,
                   sites=sites, config=config) as info:
        yield info
