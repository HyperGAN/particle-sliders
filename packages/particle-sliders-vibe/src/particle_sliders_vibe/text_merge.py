"""Lossless, independently routed and token-scheduled text vibe unions."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import zlib

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load, load_file, save, save_file

from particle_sliders import joint2
from particle_sliders.anima_v2 import Cycle28Branch
from particle_sliders.calibration import calibrate, effective_dose, read_calibration
from particle_sliders.joint2 import SharedNetBranch

from .text_backend import available_text_backends, text_backend
from .text_model import (Branch, LEGACY_PG_VERSION, PROFILE, PROFILES, PROJECTIONS, ROUTED_PG_VERSIONS,
                         geometry, raw_text_format, raw_weight_policy, token_gain)


UNION_FORMAT = "text-vibe-scheduled-union-v1"
METHOD = "text_scheduled_union_v1"
MODELS = {"inkling-2-mini", "tiny-aya", "glimmer"}
# Largest supported full-attention FP32 text adapter fits comfortably in this envelope.
MAX_RAW_BYTES = 512 * 1024**2
MAX_BLOCKS = 64


@dataclass
class Block:
    state: dict
    weight: float
    schedule: str
    formulation: str | None = None


def _geometry(names, identity, formulation):
    model = identity["model"]
    if model not in MODELS:
        backend = text_backend(model)
        if backend is not None and isinstance(names, list):
            layouts = ((backend.formulation_targets, *backend.formulation_target_history)
                       if formulation else (backend.targets,))
            if tuple(names) in layouts:
                return
        raise ValueError("Unexpected text attention targets for the installed backend")
    if not isinstance(names, list) or not names or len(names) > 512:
        raise ValueError("Invalid text attention targets")
    projections = PROJECTIONS
    if model == "inkling-2-mini":
        first = re.fullmatch(r"layers\.(\d+)\.self_attn\.q_proj\.linear", names[0])
        if not first:
            raise ValueError("Expected Inkling last-block attention targets")
        if not formulation and identity.get("protocol") == "all-layers-qo-v2":
            projections = ("q_proj", "o_proj")
            layers = range(len(names) // len(projections))
        else:
            layers = range(len(names) // 4) if formulation else [int(first[1])]
        suffix = ".linear"
    else:
        layers = range(len(names) // 4)
        suffix = ""
    expected = [f"layers.{i}.self_attn.{n}{suffix}" for i in layers for n in projections]
    if names != expected:
        raise ValueError("Unexpected text attention target order")


def _read(path):
    """Read a native export, or flatten a previously saved union."""
    with safe_open(path, framework="pt", device="cpu") as src:
        meta = json.loads((src.metadata() or {}).get("text_vibe", "{}"))
    identity, targets = meta.get("identity"), meta.get("targets")
    if not isinstance(identity, dict) or identity.get("model") not in (MODELS | available_text_backends()):
        raise ValueError("Expected a supported text vibe model identity")
    formulation = meta.get("formulation")
    if formulation not in (None, *PROFILES):
        raise ValueError("Unsupported text formulation or geometry")
    releases = PROFILES[formulation].PG_RAW_VERSIONS if formulation else (LEGACY_PG_VERSION, *ROUTED_PG_VERSIONS)
    if meta.get("particlegan") not in releases:
        raise ValueError("Text formulation differs from training release")
    if formulation and meta.get("geometry") != geometry(formulation, pg_version=meta["particlegan"]):
        raise ValueError("Unsupported text formulation or geometry")
    _geometry(targets, identity, formulation)
    if not raw_weight_policy(meta):
        raise ValueError("Incompatible RAW text particle formulation")
    if raw_text_format(meta):
        schedule = meta.get("schedule", "constant")
        token_gain(schedule, 0)
        return meta, [Block(load_file(path), 1.0, schedule, formulation)]
    if meta.get("format") != UNION_FORMAT:
        raise ValueError("Unsupported text particle format")
    entries = meta.get("blocks")
    if not isinstance(entries, list) or not 2 <= len(entries) <= MAX_BLOCKS:
        raise ValueError("Invalid text union block count")
    states = []
    with safe_open(path, framework="pt", device="cpu") as src:
        if set(src.keys()) != {f"block.{i}" for i in range(len(entries))}:
            raise ValueError("Invalid text union payloads")
        for i, item in enumerate(entries):
            schedule, weight = item["schedule"], item["weight"]
            token_gain(schedule, 0)
            if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not math.isfinite(weight):
                raise ValueError("Invalid text union strength")
            size = item["uncompressed_bytes"]
            if type(size) is not int or not 0 < size <= MAX_RAW_BYTES:
                raise ValueError("Invalid text union tensor payload length")
            blob = src.get_tensor(f"block.{i}")
            if blob.dtype != torch.uint8 or blob.ndim != 1 or blob.numel() > size + 65536:
                raise ValueError("Invalid text union compressed storage")
            decoder = zlib.decompressobj()
            try:
                raw = decoder.decompress(blob.numpy().tobytes(), size + 1)
            except zlib.error as error:
                raise ValueError("Damaged text union tensor storage") from error
            if len(raw) != size or not decoder.eof or decoder.unused_data:
                raise ValueError("Damaged text union tensor storage")
            if sha256(raw).hexdigest() != item["payload_sha256"]:
                raise ValueError("Text union payload checksum mismatch")
            state = load(raw)
            if item.get("xor_previous"):
                if not states:
                    raise ValueError("Missing text union reference block")
                state = {key: _xor(value, states[-1].state[key]) for key, value in state.items()}
            for name, prior in item["shared"].items():
                if name in state or type(prior) is not int or not 0 <= prior < i:
                    raise ValueError("Invalid shared text union tensor")
                state[name] = states[prior].state[name]
            states.append(Block(state, weight, schedule, formulation))
    return meta, states


def _xor(value, reference):
    if value.dtype != reference.dtype or value.shape != reference.shape:
        raise ValueError("Text union blocks differ in tensor geometry")
    return (value.view(torch.uint8) ^ reference.view(torch.uint8)).view(value.dtype)


def _write(path, identity, targets, blocks, version):
    entries, tensors, previous = [], {}, {}
    for i, block in enumerate(blocks):
        stored, shared = {}, {}
        for k, value in block.state.items():
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError("Text particles require finite floating-point tensors")
            digest = sha256(value.contiguous().view(torch.uint8).numpy()).digest()
            key = (k, value.dtype, tuple(value.shape), digest)
            if key in previous:
                shared[k] = previous[key]
            else:
                previous[key] = i
                stored[k] = value
        raw = save(stored)
        if len(raw) > MAX_RAW_BYTES:
            raise ValueError("Text particle block exceeds its model storage budget")
        compressed = zlib.compress(raw, 4)
        xor_previous = False
        if i and stored:
            reference = blocks[i - 1].state
            if all(k in reference and v.dtype == reference[k].dtype and v.shape == reference[k].shape
                   for k, v in stored.items()):
                # Equal initializations often differ in just a few mantissa bits after fitting.
                residual = save({k: _xor(v, reference[k]) for k, v in stored.items()})
                alternative = zlib.compress(residual, 4)
                if len(alternative) < len(compressed):
                    raw, compressed, xor_previous = residual, alternative, True
        tensors[f"block.{i}"] = torch.frombuffer(bytearray(compressed), dtype=torch.uint8)
        entries.append(dict(weight=block.weight, schedule=block.schedule, shared=shared,
                            xor_previous=xor_previous, uncompressed_bytes=len(raw),
                            payload_sha256=sha256(raw).hexdigest()))
    # Block weights already hold each source's calibrated dose, so the union's own
    # strength 1.0 is every source at its requested strength.
    meta = dict(format=UNION_FORMAT, identity=identity, targets=targets, weights="raw",
                ema_decay=None, particlegan=version, blocks=entries,
                **calibrate(1.0, method="merge-of-calibrated-sources"))
    if blocks[0].formulation:
        meta.update(formulation=blocks[0].formulation, geometry=geometry(blocks[0].formulation, pg_version=version))
    save_file(tensors, path, metadata={"text_vibe": json.dumps(meta, separators=(",", ":"))})


def _block_net(state):
    """The one shared mixing net a joint2 block was saved with."""
    net = joint2.shared_net()
    net.load_state_dict({k[len("net."):]: v for k, v in state.items() if k.startswith("net.")}, strict=True)
    return net.requires_grad_(False)


class Clouds(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.banks = nn.ParameterList(nn.Parameter(b.state["particles"].float(), requires_grad=False)
                                      for b in blocks)
        # joint2 blocks each carry their own shared net beside their bank.
        self.nets = nn.ModuleList(_block_net(b.state) for b in blocks if b.formulation == PROFILE)
        self.terms = [(b.weight, b.schedule) for b in blocks]
        self.has_schedule = any(s != "constant" for _, s in self.terms)
        self.set_position(0)

    def set_position(self, position):
        self.gains = [w * token_gain(s, position) for w, s in self.terms]


class ScheduledBranch(nn.Module):
    def __init__(self, branches):
        super().__init__()
        self.parts = nn.ModuleList(branches)

    def forward(self, x, clouds):
        parts = [b(x, bank) * w for b, bank, w in zip(self.parts, clouds.banks, clouds.gains, strict=True)]
        return sum(parts[1:], parts[0])


def _branch(state, prefix, input_width, output_width, formulation, net=None):
    if formulation == PROFILE:
        branch = SharedNetBranch(input_width, output_width, net)
    else:
        branch = (Cycle28Branch if formulation else Branch)(input_width, output_width)
    weights = {k: state[prefix + k] for k in branch.state_dict()}
    branch.load_state_dict(weights, strict=True)
    return branch.requires_grad_(False)


class TextUnion(nn.Module):
    def __init__(self, targets, blocks, tower=None):
        super().__init__()
        self.names = targets
        self.particles = Clouds(blocks)
        self.branches = nn.ModuleList()
        formulation = blocks[0].formulation
        rank, bank_size = (16, 256) if formulation else (8, 128)
        if any(b.formulation != formulation or b.state["particles"].shape != (bank_size, 4) for b in blocks):
            raise ValueError("Invalid text particle bank")
        # Reject unexpected parameters as strictly as the single-adapter loader.
        with torch.device("meta"):
            if formulation == PROFILE:
                net = joint2.shared_net()
                branch_keys = tuple(SharedNetBranch(1, 1, net).state_dict())
                shared_keys = {f"net.{k}" for k in net.state_dict()}
            else:
                branch_keys = tuple((Cycle28Branch if formulation else Branch)(1, 1).state_dict())
                shared_keys = set()
        keys = {"particles"} | shared_keys | {f"branches.{i}.{k}" for i in range(len(targets)) for k in branch_keys}
        if any(keys != set(b.state) for b in blocks):
            raise ValueError("Unexpected native text branch state")
        if tower is not None and len(tower.layers) != int(targets[-1].split(".")[1]) + 1:
            raise ValueError("Text slider layer count differs from the loaded tower")
        for i, name in enumerate(targets):
            prefix = f"branches.{i}."
            down = blocks[0].state[prefix + "down.weight"]
            up = blocks[0].state[prefix + "up.weight"]
            if (down.ndim != 2 or down.shape[0] != rank or up.ndim != 2 or up.shape[1] != rank
                    or not 0 < max(down.shape[1], up.shape[0]) <= 32768):
                raise ValueError("Invalid text projection geometry")
            x, y = down.shape[1], up.shape[0]
            if tower is not None:
                module = tower.get_submodule(name)
                if (module.in_features, module.out_features) != (x, y):
                    raise ValueError("Text slider dimensions differ from the loaded tower")
            nets = list(self.particles.nets) or [None] * len(blocks)
            self.branches.append(ScheduledBranch([_branch(b.state, prefix, x, y, b.formulation, net)
                                                  for b, net in zip(blocks, nets, strict=True)]))


def load_union(path, identity, tower, *, accepts_identity=None):
    meta, blocks = _read(path)
    if accepts_identity is None:
        matches = meta["identity"] == identity
    else:
        matches = accepts_identity(meta)
    if not matches:
        raise ValueError("Incompatible text union base model")
    if any(not v.is_floating_point() or not torch.isfinite(v).all() for b in blocks for v in b.state.values()):
        raise ValueError("Invalid text union tensor")
    with torch.random.fork_rng(devices=[]):
        return TextUnion(meta["targets"], blocks, tower).requires_grad_(False).eval(), meta


@torch.inference_mode()
def _verify(output, identity, targets, originals):
    """Measure the serialized native functions at each distinct token-schedule phase."""
    meta, packed = _read(output)
    if meta["identity"] != identity or meta["targets"] != targets or len(packed) != len(originals):
        raise ValueError("Text union identity or target mismatch after reload")
    generator = torch.Generator().manual_seed(73571)
    alphas = (0.5, 0.75, 1.0, 1.25, 1.5)
    errors = dict.fromkeys(alphas, 0.0)
    energies = [0.] * len(originals)
    block_errors = [0.] * len(originals)
    ensemble_energy = 0.
    with torch.random.fork_rng(devices=[]):
        network = TextUnion(targets, packed)
        for i, branch in enumerate(network.branches):
            xdim = branch.parts[0].down.in_features
            ydim = branch.parts[0].up.out_features
            x = torch.randn(8, xdim, generator=generator)
            refs = [_branch(b.state, f"branches.{i}.", xdim, ydim, b.formulation,
                            _block_net(b.state) if b.formulation == PROFILE else None)(x, b.state["particles"].float())
                    for b in originals]
            for position in (0, 4, 8):
                network.particles.set_position(position)
                preds = [part(x, bank) * gain for part, bank, gain in
                         zip(branch.parts, network.particles.banks, network.particles.gains, strict=True)]
                truth = [v * (b.weight * token_gain(b.schedule, position)) for v, b in zip(refs, originals, strict=True)]
                target = sum(truth[1:], truth[0]).double()
                actual = branch(x, network.particles).double()
                ensemble_energy += target.square().sum().item()
                for alpha in alphas:
                    errors[alpha] += (actual * alpha - target).square().sum().item()
                for j, (pred, ref) in enumerate(zip(preds, truth, strict=True)):
                    block_errors[j] += (pred.double() - ref.double()).square().sum().item()
                    energies[j] += ref.double().square().sum().item()
    def retention(error, energy):
        if not math.isfinite(error) or not math.isfinite(energy):
            raise ValueError("Nonfinite scheduled particle output during replay")
        if energy == 0:
            return 1.0 if error == 0 else 0.0
        return 1.0 - error / energy
    sweep = {a: retention(err, ensemble_energy) for a, err in errors.items()}
    contributions = [retention(e, n) for e, n in zip(block_errors, energies, strict=True)]
    if min(sweep[1.], *contributions) < 0.999999:
        raise ValueError("Saved text union failed signed source replay")
    return dict(ensemble_retention=sweep[1.], block_retention=contributions, alpha=1.,
                alpha_sweep=sweep, projections=len(targets), schedule_positions=[0, 4, 8],
                probe_rows=8, probe_type="deterministic-native-branch")


def merge(request):
    model = request["model"]
    model = "glimmer" if model == "glimmer-30b" else model
    if model not in (MODELS | available_text_backends()) or len(request["sources"]) < 2:
        raise ValueError("A text merge requires at least two native text sources")
    output = Path(request["output"])
    template = None
    blocks = []
    versions = set()
    for item in request["sources"]:
        scale = item["weight"]
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale):
            raise ValueError("Expected a finite signed text strength")
        meta, parts = _read(item["path"])
        # Merge strengths are relative to each source's searched alpha, as when served.
        scale = effective_dose(scale, read_calibration(meta, source=Path(item["path"]).name).alpha)
        if meta["identity"]["model"] != model:
            raise ValueError("Text source belongs to a different requested model")
        identity = meta["identity"], meta["targets"]
        if template is not None and template != identity:
            raise ValueError("Text sources require the same base model identity and attention targets")
        template = identity
        versions.add(meta["particlegan"])
        for part in parts:
            part.weight *= scale
            if not math.isfinite(part.weight):
                raise ValueError("Nested text strength overflows")
            blocks.append(part)
    if len(blocks) > MAX_BLOCKS:
        raise ValueError("Too many nested text source blocks")
    if len(versions) != 1:
        raise ValueError("Text sources require the same ParticleGAN training release")
    with TemporaryDirectory(dir=output.parent) as scratch:
        candidate = Path(scratch) / "union.safetensors"
        _write(candidate, *template, blocks, versions.pop())
        scores = _verify(candidate, *template, blocks)
        os.link(candidate, output)
    return {"method": METHOD, "scores": scores}
