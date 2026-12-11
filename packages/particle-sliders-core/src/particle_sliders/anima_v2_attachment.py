"""Attach the cycle28 generator to native attention and pair authenticated response rows."""
from contextlib import contextmanager
from dataclasses import KW_ONLY, dataclass
import math

import torch
from torch import nn

from .anima_v2 import Cycle28Branch, PROFILE, pair_condition, shared_particles


@dataclass(frozen=True)
class ProjectionSlice:
    """One Q/K/V/O branch; half-open ranges select native fused projection slices."""
    name: str
    module: nn.Linear
    _: KW_ONLY
    input_start: int = 0
    input_stop: int | None = None
    output_start: int = 0
    output_stop: int | None = None

    def ranges(self):
        if not isinstance(self.name, str) or not self.name or not isinstance(self.module, nn.Linear):
            raise ValueError("Each named attention projection must bind a native Linear")
        inputs = (self.input_start, self.module.in_features if self.input_stop is None else self.input_stop)
        outputs = (self.output_start, self.module.out_features if self.output_stop is None else self.output_stop)
        for (start, stop), width in ((inputs, self.module.in_features), (outputs, self.module.out_features)):
            if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= width:
                raise ValueError(f"Invalid native projection slice for {self.name}")
        return *inputs, *outputs


class Cycle28AttentionAdapter(nn.Module):
    """Own only trainable branches and one bank. Forward hooks preserve native state ownership."""

    def __init__(self, model, targets):
        super().__init__()
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("Freeze the native model before attaching the slider")
        targets = tuple(targets)
        self.names = self.target_names = tuple(site.name for site in targets)
        if not targets or len(set(self.names)) != len(targets):
            raise ValueError("Expected nonempty, uniquely named native attention projections")
        native_modules = set(model.modules())
        groups = {}
        for index, site in enumerate(targets):
            if site.module not in native_modules:
                raise ValueError(f"{site.name} is outside the native model")
            groups.setdefault(site.module, []).append((index, *site.ranges()))
        for group in groups.values():
            group.sort(key=lambda entry: entry[3])
            if any(left[4] > right[3] for left, right in zip(group, group[1:])):
                raise ValueError("Overlapping native output slices")
        self.particles = shared_particles()
        self.branches = nn.ModuleList()
        for site in targets:
            start, stop, first, last = site.ranges()
            self.branches.append(Cycle28Branch(stop - start, last - first))
        object.__setattr__(self, "_model", model)
        self.strength = 1.
        self.handles = []
        try:
            for host, group in groups.items():
                self.handles.append(host.register_forward_hook(self._hook(group)))
        except BaseException:
            self.close()
            raise

    def _hook(self, group):
        def adapt(module, inputs, output):
            if self.strength == 0:
                return output
            pieces = []
            cursor = 0
            for index, start, stop, first, last in group:
                if first > cursor:
                    pieces.append(output[..., cursor:first])
                delta = self.branches[index](inputs[0][..., start:stop], self.particles)
                pieces.append(output[..., first:last] + (delta * self.strength).to(output.dtype))
                cursor = last
            if cursor < module.out_features:
                pieces.append(output[..., cursor:])
            return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)
        return adapt

    @property
    def scale(self):
        return self.strength

    @contextmanager
    def scaled(self, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Slider strength must be finite")
        previous = self.strength
        self.strength = value
        try:
            yield
        finally:
            self.strength = previous

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class PairedFieldRows:
    """Form conditions on demand from the same frozen target/neutral rows used by PG."""

    def __init__(self, rows, *, channel_axis=1):
        if not callable(getattr(rows, "identity", None)):
            raise TypeError("PairedFieldRows requires an authenticated frozen row provider")
        self.rows = rows
        self.response_shape = tuple(rows.response_shape)
        dims = len(self.response_shape)
        if (dims < 2 or self.response_shape[0] != 1 or type(channel_axis) is not int
                or not -dims < channel_axis < dims or channel_axis == 0):
            raise ValueError("Expected one native field per row and a non-batch channel axis")
        self.channel_axis = channel_axis

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def identity(self):
        return dict(formulation=PROFILE, condition="target-then-neutral",
                    channel_axis=self.channel_axis, source=self.rows.identity())

    def conditions(self, indices):
        pieces = []
        for index in indices:
            row = self.rows[int(index)]
            if tuple(row.target.shape) != self.response_shape:
                raise ValueError("Frozen target shape differs from native provider geometry")
            pieces.append(pair_condition(row.target, row.neutral, channel_axis=self.channel_axis))
        return torch.cat(pieces)


@dataclass(frozen=True)
class NativeConstruction:
    """Bind a fresh construction or the authenticated initialization receipt from its FULL."""
    config: dict
    receipt: dict | None

    def initialize(self, adapter, critic, source_identity):
        from copy import deepcopy
        from .anima_v2 import initialize_fresh
        if self.receipt is not None:
            return deepcopy(self.receipt)
        return initialize_fresh(adapter, critic, particles=adapter.particles,
                                seed=self.config["options"].get("seed", 7),
                                cohort_id=self.config["cohort"], source_identity=source_identity)


def open_native_training(backend, config, *, resume=None, **staged):
    """Establish restore intent before any optimizer or fresh-only initializer can run."""
    from copy import deepcopy
    from .lifecycle import _check_packet, read_packet
    from .restoration import _restore_all
    packet = deepcopy(resume) if isinstance(resume, dict) else read_packet(resume) if resume is not None else None
    receipt = None
    if packet is not None:
        _check_packet(packet)
        if packet["manifest"]["config"] != config.as_dict() or "game" not in packet["payload"]:
            raise ValueError("Resume requires the original native FULL configuration")
        receipt = packet["payload"]["game"]["config"]["backend"]["fresh_initialization"]
        if receipt.get("formulation") != PROFILE or receipt.get("cohort_id") != config.cohort:
            raise ValueError("Mismatched paired-form initialization lineage")
    construction = NativeConstruction(config.as_dict(), receipt)
    session = backend.open(config, operation="resume" if resume is not None else "train",
                           construction=construction, **staged)
    try:
        if packet is not None:
            session.restore(packet)
        return session
    except BaseException as primary:
        _restore_all([session.close], primary=primary)
        raise


def paired_native_game(backend, adapter, rows, critic, construction, *, response_domain):
    """Build the stock game over native rows and expose its initialization lineage to the backend."""
    from .anima_v2 import PG_SOURCE_PROFILE, PRESET, RESPONSE_SCALE, SIGMA
    from .anima_v2_game import AnimaV2Game
    options = construction.config["options"]
    backend.fresh_initialization = construction.initialize(
        adapter, critic, {"model": backend.model_identity, "projections": list(adapter.names),
                          "formulation": PROFILE})
    rates = {key: options[key] for key in ("lr", "d_lr_mult", "prior_lr_mult")
             if options.get(key) is not None}
    return AnimaV2Game(backend, rows, critic, particles=adapter.particles, preset=PRESET,
                       response_domain=response_domain, batch_size=options.get("batch", 2),
                       total_steps=options.get("steps", 4), seed=options.get("seed", 7),
                       sigma=SIGMA, response_scale=RESPONSE_SCALE, recipe_overrides=rates,
                       optimizer_dense_profile="recipe", pg_source_profile=PG_SOURCE_PROFILE)
