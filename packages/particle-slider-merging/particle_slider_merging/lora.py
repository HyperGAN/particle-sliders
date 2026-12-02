"""Merge additive LoRA factors exactly, keeping each independently trained BA product."""
import json
import math
import re
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


# Only plain additive LoRA tensors qualify. This excludes nonlinear routed
# particles, DoRA magnitude vectors, convolutional mid layers and trained biases.
_SUFFIXES = {
    ".lora_A.weight": ("diffusers", "down"), ".lora_B.weight": ("diffusers", "up"),
    ".lora_A.default.weight": ("diffusers", "down"), ".lora_B.default.weight": ("diffusers", "up"),
    ".lora_down.weight": ("comfy", "down"), ".lora_up.weight": ("comfy", "up"),
}
_COMPONENTS = {"transformer", "unet", "text_encoder", "text_encoder_2", "text_encoder_3"}
_KREA = {"krea-2", "krea2", "jimmycarter/krea2-turbo-bbox"}


def _model_family(name):
    return "krea-2" if name in _KREA else {"sdxl": "sdxl-1.0", "pony": "pony-xl"}.get(name, name)


def _pattern_value(patterns, name, default):
    # PEFT matches a key at the end of the module name in insertion order.
    for key, value in (patterns or {}).items():
        if re.fullmatch(r"(?:.*\.)?(?:" + key + ")", name):
            return value
    return default


def _split_name(prefix, model):
    prefix = prefix.removeprefix("base_model.model.")
    component, _, module = prefix.partition(".")
    if component in _COMPONENTS and module:
        return prefix, component, module
    component = "transformer" if _model_family(model) == "krea-2" else "unet"
    return component + "." + prefix, component, prefix


@dataclass
class Target:
    down_key: str
    up_key: str
    down_shape: tuple
    up_shape: tuple
    gain: float


@dataclass
class Adapter:
    handle: object
    targets: dict
    layout: str


def _read(path, handle, model):
    metadata = handle.metadata() or {}
    recorded = metadata.get("particle_slider_model")
    if recorded and _model_family(recorded) != _model_family(model):
        raise ValueError(f"{path}: merged adapter belongs to {recorded}")
    if metadata.get("model") in _KREA and _model_family(model) != "krea-2":
        raise ValueError(f"{path}: Krea2 weights require the Krea2 base model")
    global_config = {}
    sidecar = path.with_name("adapter_config.json")
    if path.name == "adapter_model.safetensors" and sidecar.exists():
        global_config = json.loads(sidecar.read_text())
        if global_config.get("peft_type", "LORA") != "LORA":
            raise ValueError(f"{path}: expected an ordinary PEFT LoRA")
    embedded = json.loads(metadata.get("lora_adapter_metadata", "{}"))
    if not isinstance(embedded, dict) or not isinstance(global_config, dict):
        raise ValueError(f"{path}: invalid PEFT configuration")
    pairs, alphas = {}, {}
    layout = None
    for key in handle.keys():
        if key.endswith(".alpha"):
            alphas[key[:-6]] = key
            continue
        suffix = next((s for s in _SUFFIXES if key.endswith(s)), None)
        if suffix is None:
            raise ValueError(f"{path}: tensor {key!r} is outside the ordinary LoRA format")
        kind, side = _SUFFIXES[suffix]
        if layout and kind != layout:
            raise ValueError(f"{path}: mixed LoRA tensor naming schemes")
        layout = kind
        prefix = key[:-len(suffix)]
        pair = pairs.setdefault(prefix, {})
        if not prefix or side in pair:
            raise ValueError(f"{path}: ambiguous target {prefix!r}")
        pair[side] = key
    if not pairs or alphas.keys() - pairs.keys():
        raise ValueError(f"{path}: expected complete LoRA factor pairs")
    targets = {}
    for prefix, pair in pairs.items():
        if set(pair) != {"up", "down"}:
            raise ValueError(f"{path}: missing factor for {prefix}")
        a, b = (tuple(handle.get_slice(pair[key]).get_shape()) for key in ("down", "up"))
        if (len(a) not in (2, 4) or len(b) != len(a) or not all((*a, *b)) or a[0] != b[1]
                or (len(a) == 4 and a[2:] != (1, 1) and b[2:] != (1, 1))):
            raise ValueError(f"{path}: incompatible ordinary LoRA shapes at {prefix}")
        name, component, module = _split_name(prefix, model) if layout == "diffusers" else (prefix, "", prefix)
        cfg = dict(global_config)
        cfg.update({k: v for k, v in embedded.items() if "." not in k})
        cfg.update({k[len(component) + 1:]: v for k, v in embedded.items() if component and k.startswith(component + ".")})
        if any(cfg.get(k) for k in ("use_dora", "fan_in_fan_out", "modules_to_save", "lora_bias")):
            raise ValueError(f"{path}: non-additive or transposed LoRA configuration at {name}")
        rank = _pattern_value(cfg.get("rank_pattern"), module, cfg.get("r", a[0]))
        if rank != a[0]:
            raise ValueError(f"{path}: recorded rank differs from tensors at {name}")
        if prefix in alphas:
            scalar = handle.get_tensor(alphas[prefix])
            if scalar.numel() != 1:
                raise ValueError(f"{path}: alpha must be scalar at {name}")
            alpha = scalar.item()
        else:
            if (prefix.startswith("base_model.model.") and "lora_alpha" not in cfg
                    and "alpha" not in metadata):
                raise ValueError(f"{path}: PEFT weights require an adapter_config.json or embedded alpha")
            alpha = _pattern_value(cfg.get("alpha_pattern"), module, cfg.get("lora_alpha", metadata.get("alpha", rank)))
        if not math.isfinite(float(alpha)) or name in targets:
            raise ValueError(f"{path}: invalid alpha or duplicate target {name}")
        gain = float(alpha) / (math.sqrt(rank) if cfg.get("use_rslora") else rank)
        targets[name] = Target(pair["down"], pair["up"], a, b, gain)
    return Adapter(handle, targets, layout)


def _shared_layout(adapters, model):
    """Translate published Krea2/SDXL target namespaces before composing overlaps."""
    layouts = {a.layout for a in adapters}
    family = _model_family(model)
    if family == "krea-2":
        for adapter in adapters:
            prefix = "transformer." if adapter.layout == "diffusers" else "diffusion_model."
            if any(not name.startswith(prefix) for name in adapter.targets):
                raise ValueError("Krea2 LoRAs must address the diffusion transformer")
    if len(layouts) == 1:
        if layouts == {"comfy"} and family in {"sdxl-1.0", "pony-xl", "illustrious-xl"}:
            # Different names for one physical layer would make Comfy apply only
            # the last patch. Multiple text encoder and U-Net targets may coexist.
            unet_namespaces = set()
            for adapter in adapters:
                for name in adapter.targets:
                    if name.startswith("diffusion_model."):
                        unet_namespaces.add("comfy")
                    elif name.startswith(("lora_unet_input_blocks_", "lora_unet_output_blocks_", "lora_unet_middle_block_")):
                        unet_namespaces.add("sgm")
                    elif name.startswith(("lora_unet_down_blocks_", "lora_unet_up_blocks_", "lora_unet_mid_block_")):
                        unet_namespaces.add("diffusers")
            if len(unet_namespaces) > 1:
                raise ValueError("Use matching SDXL target namespaces across U-Net projections")
        return adapters[0].layout
    if family == "krea-2":
        output_layout = "diffusers"
        def convert(name):
            if name.startswith("transformer."):
                return name
            match = re.fullmatch(r"diffusion_model\.(blocks\.\d+|txtfusion\.(?:layerwise|refiner)_blocks\.\d+)\.attn\.(w[qkvo])", name)
            if not match:
                raise ValueError(f"No native Krea2 mapping for mixed-layout target {name}")
            block, projection = match.groups()
            block = "transformer_" + block if block.startswith("blocks.") else block.replace("txtfusion.", "text_fusion.")
            target = {"wq":"to_q", "wk":"to_k", "wv":"to_v", "wo":"to_out.0"}[projection]
            return f"transformer.{block}.attn.{target}"
    elif family in {"sdxl-1.0", "pony-xl", "illustrious-xl"}:
        output_layout = "comfy"
        def convert(name):
            # Kohya stores the Diffusers module path with underscores, after a
            # component prefix. Legacy SGM/Comfy block numbering is different.
            components = {"unet":"lora_unet_", "text_encoder":"lora_te1_", "text_encoder_2":"lora_te2_"}
            component, _, target = name.partition(".")
            if component in components:
                return components[component] + target.replace(".", "_")
            if name.startswith("lora_te_"):
                return "lora_te1_" + name.removeprefix("lora_te_")
            if name.startswith(("lora_te1_", "lora_te2_")):
                return name
            if name.startswith("lora_unet_") and not name.startswith(("lora_unet_input_blocks_", "lora_unet_output_blocks_", "lora_unet_middle_block_")):
                return name
            raise ValueError(f"No Diffusers/Kohya mapping for mixed-layout target {name}")
    else:
        raise ValueError("Export sources using one target namespace for this model")
    for adapter in adapters:
        mapped = {convert(name): target for name, target in adapter.targets.items()}
        if len(mapped) != len(adapter.targets):
            raise ValueError("Source has ambiguous aliases for the same native projection")
        adapter.targets = mapped
    return output_layout


def _factors(adapter, name):
    target = adapter.targets[name]
    a, b = (adapter.handle.get_tensor(key) for key in (target.down_key, target.up_key))
    for tensor in (a, b):
        if not tensor.is_floating_point() or not tensor.isfinite().all():
            raise ValueError(f"Expected finite floating-point LoRA factors at {name}")
    return a, b


def concat_factors(factors, *, name="projection"):
    """Return rank-concatenated factors with unit gain for an exact signed sum."""
    downs, ups = [], []
    for down, up, gain in factors:
        if (down.ndim not in (2, 4) or down.ndim != up.ndim or down.shape[0] != up.shape[1]
                or not all((*down.shape, *up.shape)) or not math.isfinite(gain)
                or (down.ndim == 4 and down.shape[2:] != (1, 1) and up.shape[2:] != (1, 1))):
            raise ValueError(f"Incompatible ordinary LoRA dimensions at {name}")
        if not all(t.is_floating_point() and t.isfinite().all() for t in (down, up)):
            raise ValueError(f"Expected finite floating-point LoRA factors at {name}")
        dtype = torch.promote_types(torch.float32, torch.promote_types(down.dtype, up.dtype))
        downs.append(down.to(dtype))
        ups.append(up.to(dtype) * gain)
    if (not downs or len({v.shape[1:] for v in downs}) != 1
            or len({(v.shape[0], *v.shape[2:]) for v in ups}) != 1):
        raise ValueError(f"Sources have incompatible projection dimensions at {name}")
    result = torch.cat(downs, dim=0), torch.cat(ups, dim=1)
    if not result[1].isfinite().all():
        raise ValueError(f"Signed factor exceeds the supported storage range at {name}")
    return result


def _peft_header(ranks):
    config = {}
    for component in sorted({name.partition(".")[0] for name in ranks}):
        parts = {name.partition(".")[2]: rank for name, rank in ranks.items() if name.startswith(component + ".")}
        default = max(parts.values())
        pattern = {name: rank for name, rank in parts.items() if rank != default}
        cfg = dict(r=default, lora_alpha=default, rank_pattern=pattern, alpha_pattern=pattern,
                   target_modules=list(parts), inference_mode=True, lora_dropout=0.0,
                   bias="none", use_dora=False, use_rslora=False)
        config.update({component + "." + key: value for key, value in cfg.items()})
    return json.dumps(config, sort_keys=True)


def _probed(a, b, inputs):
    # A k×k down or up convolution paired with a pointwise factor has the
    # same effective-kernel contraction after flattening spatial dimensions.
    down = a.reshape(a.shape[0], -1).double()
    up = b.movedim(1, -1).reshape(-1, b.shape[1]).double()
    return up @ (down @ inputs)


def _verify(adapters, merged, names, weights):
    n = len(adapters)
    energies = torch.zeros(n + 1, dtype=torch.float64)
    errors = torch.zeros_like(energies)
    rng = torch.Generator().manual_seed(713)
    for name in names:
        a, b = _factors(merged, name)
        x = torch.randn((a[0].numel(), 4), generator=rng, dtype=torch.float64)
        actual = _probed(a, b, x) * merged.targets[name].gain
        total = torch.zeros_like(actual)
        offset = 0
        for idx, (adapter, weight) in enumerate(zip(adapters, weights, strict=True)):
            if name not in adapter.targets:
                continue
            down, up = _factors(adapter, name)
            rank = down.shape[0]
            reference = _probed(down, up, x) * (weight * adapter.targets[name].gain)
            part = _probed(a[offset:offset+rank], b[:, offset:offset+rank], x) * merged.targets[name].gain
            energies[idx+1] += reference.square().sum()
            errors[idx+1] += (reference - part).square().sum()
            total += reference
            offset += rank
        energies[0] += total.square().sum()
        errors[0] += (total - actual).square().sum()
    if not torch.isfinite(energies).all() or not torch.isfinite(errors).all():
        raise ValueError("Non-finite projection measurements in the saved LoRA")
    # Near-cancelling racks can have zero ensemble energy. Only accept a
    # residual consistent with roundoff at the scale of the individual deltas.
    if (errors[1:] > energies[1:] * 1e-12).any() or errors[0] > energies[1:].sum() * n * 1e-12:
        raise ValueError("Saved LoRA factors did not preserve the signed source deltas")
    def retention(error, energy):
        if energy:
            return float(1 - error / energy)
        return 1.0 if error == 0 else None
    scores = [retention(error, energy) for error, energy in zip(errors, energies)]
    return dict(projections=len(names), ensemble_retention=scores[0], block_retention=scores[1:],
                measurement="deterministic_projection_probes", probes_per_projection=4)


def merge(request):
    """Compose compatible Comfy or Diffusers LoRAs as a standard one-file adapter."""
    model = request["model"]
    sources = request["sources"]
    weights = [float(s["weight"]) for s in sources]
    if len(weights) < 2 or any(not math.isfinite(v) for v in weights):
        raise ValueError("A LoRA merge requires at least two finite source strengths")
    with ExitStack() as files:
        def read(path):
            path = Path(path)
            return _read(path, files.enter_context(safe_open(str(path), framework="pt", device="cpu")), model)
        adapters = [read(s["path"]) for s in sources]
        layout = _shared_layout(adapters, model)
        names = sorted(set.union(*(set(a.targets) for a in adapters)))
        state, ranks = {}, {}
        for name in names:
            factors = ((*_factors(adapter, name), weight * adapter.targets[name].gain)
                       for adapter, weight in zip(adapters, weights, strict=True) if name in adapter.targets)
            a, b = concat_factors(factors, name=name)
            ranks[name] = a.shape[0]
            if layout == "diffusers":
                state[name + ".lora_A.weight"] = a
                state[name + ".lora_B.weight"] = b
            else:
                state[name + ".lora_down.weight"] = a
                state[name + ".lora_up.weight"] = b
                state[name + ".alpha"] = torch.tensor(a.shape[0], dtype=torch.float32)
        metadata = {"format": "pt", "particle_slider_model": model, "particle_slider_method": "lora_rank_concat"}
        provenance = []
        for adapter, source in zip(adapters, sources, strict=True):
            header = adapter.handle.metadata() or {}
            record = {"weight": float(source["weight"])}
            if source.get("sha256"):
                record["sha256"] = source["sha256"]
            for key in ("license", "modelspec.license", "model", "ss_base_model_version"):
                if key in header:
                    record[key] = header[key]
            provenance.append(record)
        metadata["particle_slider_sources"] = json.dumps(provenance, sort_keys=True)
        if layout == "diffusers":
            metadata["lora_adapter_metadata"] = _peft_header(ranks)
        save_file(state, str(request["output"]), metadata=metadata)
        del state
        scores = _verify(adapters, read(request["output"]), names, weights)
    return {"method": "lora_rank_concat", "scores": scores}
