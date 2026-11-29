"""Exact signed sums of separately evaluated native image projection branches.

The product session still owns its frozen model, its outer strength schedule
and all target hooks. These hooks combine only the adapter deltas inside its
existing projection hook, before its native base-add or precision cast.
"""
from contextlib import ExitStack
from copy import deepcopy
from inspect import getclosurevars

import torch


def install_branches(branches, states, weights, *, particles_key=None):
    """Install native copies of each additional local projection, transactionally.

    `branches` maps native checkpoint prefixes to the actual bound projection
    objects. States have already passed the product's strict schema check.
    The first source is loaded by the original inference factory.
    """
    handles = ExitStack()
    try:
        for prefix, branch in branches.items():
            device = next(branch.parameters()).device
            extra = []
            for state, weight in zip(states[1:], weights[1:], strict=True):
                values = {key[len(prefix)+1:]: value for key, value in state.items()
                          if key.startswith(prefix + ".")}
                other = deepcopy(branch)
                other.load_state_dict(values, strict=True)
                other.requires_grad_(False).eval()
                particles = state[particles_key].to(device) if particles_key else None
                extra.append((other, particles, weight))

            def combine(_branch, args, first_delta, extra=extra):
                result = first_delta * weights[0]
                for other, particles, scale in extra:
                    delta = other(args[0]) if particles is None else other(args[0], particles)
                    result = result + delta * scale
                return result
            handles.callback(branch.register_forward_hook(combine).remove)
    except BaseException:
        handles.close()
        raise
    return handles.close


def _image_layout(network, kind):
    if kind == "klein":
        owner = network._scale_context.__self__
        return {f"branches.{i}": branch for i, branch in enumerate(owner.branches)}, "particles"
    if kind == "qwen":
        owner = getclosurevars(network._scale_context).nonlocals["adapter"]
        return {f"adapter.layers.{i}": branch for i, branch in enumerate(owner.layers)}, "particles"
    if kind == "flux":
        return {f"branches.{i}": branch for i, branch in enumerate(network.branches)}, None
    if kind == "zimage":
        return {f"projections.{name}": branch for name, branch in network.projections.items()}, None
    raise ValueError("Unknown native projection layout")


def native_image_provider(model, backends, kind, *, identity=None):
    """Bind a product's native v2 RAW packet formats to its existing reader."""
    def validate(path, _model):
        from .native import raw_identity
        return raw_identity(path, backends, identity=identity)

    def merge(request):
        from .union import write_union
        if request["model"] != model:
            raise ValueError(f"Expected {model} sources")
        return write_union(request, validate=validate)

    def install(session, packets, weights):
        network = session.binding.network
        branches, particles = _image_layout(network, kind)
        states = [packet["network"] for packet in packets]
        if kind in {"klein", "qwen"}:
            states = [{name: state[f"weights.{i}"] for i, name in enumerate(network.names)}
                      for state in states]
        # Fail closed if the product starts using additional state outside
        # the projections (e.g. a trained timestep gate or switched targets).
        keys = {f"{name}.{key}" for name, branch in branches.items() for key in branch.state_dict()}
        if particles:
            keys.add(particles)
        if not branches or any(set(state) != keys for state in states):
            raise ValueError("Image union requires all parameters to belong to the declared native projections")
        return install_branches(branches, states, weights, particles_key=particles)

    def open_merged(artifact, **kwargs):
        from .native import open_raw_union
        return open_raw_union(artifact, model=model, backend_names=backends, install=install,
                              identity=identity, **kwargs)

    merge.open_inference = open_merged
    return merge


def render_union_pair(artifact, *, model, provider, options, output, prompt, seed,
                      steps, strength, width=None, height=None):
    """Produce the two matched native images for an existing product render CLI."""
    import json
    from pathlib import Path
    from .union import file_hash, read_manifest

    destination = Path(output)
    if destination.exists():
        raise FileExistsError("Choose a fresh output directory")
    manifest = read_manifest(artifact, model=model)
    if width is None or height is None:
        geometry = manifest["cohort"]["configuration"]["geometry"]
        width, height = geometry["width"], geometry["height"]
    native = {"prompt":prompt, "width":width, "height":height, "steps":steps}
    sha = file_hash(artifact)
    with provider.open_inference(artifact, options=options, operation="render", strength=strength,
                                 output_type="pil", native_request=native) as session:
        destination.mkdir(parents=True, exist_ok=False)
        receipt = {"status":"running", "model":model, "merge_sha256":sha, "request":native,
                   "seed":seed, "images":[]}
        receipt_path = destination / "render-receipt.json"
        def publish():
            tmp = destination / "render-receipt.tmp"
            tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
            tmp.replace(receipt_path)
        publish()
        try:
            for name, scale in (("OFF", 0.), ("ON", strength)):
                image = session.render(seed=seed, strength=scale, output_type="pil", **native)
                path = destination / f"{name}.png"
                with path.open("xb") as image_file:
                    image.save(image_file, format="PNG")
                receipt["images"].append({"file":path.name, "strength":scale, "sha256":file_hash(path)})
                publish()
        except BaseException:
            receipt["status"] = "failed"
            publish()
            raise
        receipt["status"] = "complete"
        publish()
    return receipt
