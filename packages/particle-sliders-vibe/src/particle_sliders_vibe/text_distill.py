"""Distill a qualified text Vibe export into an ordinary PEFT LoRA."""

import argparse
import math
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from particle_sliders import fit_routed_down
from particle_sliders.calibration import calibrate, load_calibration
from particle_sliders.anima_v2 import Cycle28Branch
from particle_sliders.joint2 import SharedNetBranch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from . import canonical, collection_lock, digest, file_digest, read_json, weight_export, write_json
from .text_device import check_resources, text_host
from .text_replies import LEGACY_REPLY_TOKENS, require_complete

FORMAT = "text-vibe-distillation-v1"
REPLY_TOKENS = 16
ROWS_PER_CALL = 16
RIDGE_FRACTION = 0.01
# Behavioral acceptance: at strength 1.0 the distilled LoRA's mean judged gain on
# the source's ranking panel must be within this fraction of the source's own.
GAIN_TOLERANCE = 0.25


class DistillationMismatch(ValueError):
    """The distilled adapter at strength 1.0 does not reproduce the calibrated source."""


@torch.no_grad()
def _collect(host, adapter, prompt, strength, reply_tokens):
    inputs = {name: [] for name in adapter.names}
    targets = {name: [] for name in adapter.names}
    steps = dict.fromkeys(adapter.names, 0)
    stride = max(1, reply_tokens // 128)
    with ExitStack() as hooks:
        for name, branch in zip(adapter.names, adapter.branches, strict=True):
            layer = host.tower.get_submodule(name)

            def capture(_layer, args, _output, name=name, branch=branch):
                step = steps[name]
                steps[name] += 1
                if step >= 4 and step % stride:
                    return
                activations = args[0].detach().flatten(end_dim=-2)
                count = min(len(activations), ROWS_PER_CALL)
                if count == 0:
                    return
                indices = torch.arange(count, device=activations.device) * len(activations) // count
                x = activations.index_select(0, indices).float()
                # This includes the scale of the actual teacher step, including an early/late schedule.
                gain = host.mixer.strengths["distillation-teacher"]
                y = branch.routed(branch.down(x), adapter.particles) * gain
                if isinstance(branch, (Cycle28Branch, SharedNetBranch)):
                    y = y * branch.scale
                inputs[name].append(x)
                targets[name].append(y)

            handle = layer.register_forward_hook(capture)
            hooks.callback(handle.remove)
        require_complete(host.reply(prompt, strengths={"distillation-teacher": strength}, max_tokens=reply_tokens))
    if any(not rows for rows in inputs.values()):
        raise ValueError("Text distillation did not observe every teacher projection")
    return {name: (torch.cat(inputs[name]), torch.cat(targets[name])) for name in adapter.names}


def _keys(name):
    return f"base_model.model.{name}.lora_A.weight", f"base_model.model.{name}.lora_B.weight"


def _fit(host, adapter, cases):
    tower = next(name for name, module in host.model.named_modules() if module is host.tower)
    paths = {name: ".".join(filter(None, (tower, name))) for name in adapter.names}
    state = {}
    for name, branch in zip(adapter.names, adapter.branches, strict=True):
        rows = [case[name] for case in cases]
        # Weight each scene equally even when its generation stops early.
        x = torch.cat([values.double() / math.sqrt(len(values)) for values, _ in rows])
        y = torch.cat([targets.double() / math.sqrt(len(targets)) for _, targets in rows])
        down, _ = fit_routed_down(x, y, ridge_fraction=RIDGE_FRACTION)
        a, b = _keys(paths[name])
        state[a] = down.float().contiguous()
        state[b] = branch.up.weight.detach().float().contiguous()
    return paths, state


@torch.no_grad()
def _score(cases, paths, state):
    ratios = []
    for case in cases:
        error, energy = 0.0, 0.0
        for target, path in paths.items():
            x, y = case[target]
            a, b = _keys(path)
            down, up = state[a].double(), state[b].double()
            reference = F.linear(y.double(), up)
            actual = F.linear(F.linear(x.double(), down), up)
            error += (actual - reference).square().sum().item()
            energy += reference.square().sum().item()
        ratios.append(error / energy if energy > 0 else None)
    if all(ratio is None for ratio in ratios):
        raise ValueError("Text distillation teacher has no effect on the held-out cases")
    return ratios


@contextmanager
def _regular_lora(model, paths, state):
    with ExitStack() as hooks:
        for path in paths:
            layer = model.get_submodule(path)
            a, b = _keys(path)
            down, up = state[a].to(layer.weight.device), state[b].to(layer.weight.device)
            if (down.shape[1], up.shape[0]) != (layer.in_features, layer.out_features):
                raise ValueError("Text distillation projection shape changed")

            def apply(_layer, args, output, down=down, up=up):
                delta = F.linear(F.linear(args[0].float(), down), up)
                return (output + delta).to(output.dtype)

            handle = layer.register_forward_hook(apply)
            hooks.callback(handle.remove)
        yield


def _preview(host, source, prompt, strength, regular, reply_tokens):
    # ``strength`` is relative to the teacher's calibration, as served.
    off = host.reply(prompt, max_tokens=reply_tokens)
    require_complete(off)
    try:
        host.load_adapter("distillation-teacher", source)
        particle = host.reply(prompt, strengths={"distillation-teacher": strength}, max_tokens=reply_tokens)
        require_complete(particle)
    finally:
        host.mixer.close()
    return dict(prompt=prompt, off=off["text"], particle=particle["text"], regular=regular)


def behavioral_match(host, judge, comparison, paths, state, *, tolerance=GAIN_TOLERANCE):
    """Judge the distilled LoRA at strength 1.0 on the source's own paired panel.

    The source's calibrated effect is its recorded comparison: the same prompts,
    the same unadapted replies and readings, and the mean gain at its searched
    alpha. The distilled form passes when every reply stays intact and its mean
    gain is within ``tolerance`` of the source's.
    """
    source_gain = comparison.get("gain")
    if source_gain is None or not comparison.get("intact"):
        raise ValueError("Distillation acceptance needs an intact, measured source comparison")
    pairs = []
    with _regular_lora(host.model, paths, state):
        for row in comparison["pairs"]:
            if "off_score" not in row:
                raise ValueError("Distillation acceptance needs the source's unadapted readings")
            reply = host.reply(row["prompt"])
            score = judge.measure(row["prompt"], reply)
            intact = score is not None and score["broken"] < 0.5
            gain = score["effect"] - row["off_score"]["effect"] if intact else None
            pairs.append(dict(prompt=row["prompt"], on=reply, on_score=score, gain=gain, intact=intact,
                              source_gain=row["gain"]))
    intact = bool(pairs) and all(pair["intact"] for pair in pairs)
    gain = sum(pair["gain"] for pair in pairs) / len(pairs) if intact else None
    passed = intact and abs(gain - source_gain) <= tolerance * abs(source_gain)
    return dict(source_gain=source_gain, gain=gain, intact=intact, tolerance=tolerance,
                passed=passed, pairs=pairs)


def _calibration(dose, acceptance):
    """The distilled LoRA's own calibration: strength 1.0 is the source at its searched alpha."""
    if acceptance is None:
        return calibrate(1.0, method="distilled-to-source", source_alpha=dose)
    return calibrate(1.0, method="distilled-to-source", source_alpha=dose,
                     gain=acceptance["gain"], intact=acceptance["intact"],
                     confirmation="passed" if acceptance["passed"] else "failed")


def _require_acceptance(receipt):
    acceptance = receipt.get("acceptance")
    if acceptance is not None and not acceptance["passed"]:
        raise DistillationMismatch(
            f"Distilled LoRA at strength 1.0 reached gain {acceptance['gain']} against the source's "
            f"calibrated {acceptance['source_gain']} (tolerance {acceptance['tolerance']:.0%}); "
            "this distillation failed and must not ship")


def _completed(root, identity):
    path = root / "distillation.json"
    if not path.is_file():
        return None
    receipt = read_json(path)
    if receipt["identity"] != identity:
        raise ValueError("Saved text distillation belongs to a different qualified adapter")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        if receipt["files"][name] != file_digest(root / name):
            raise ValueError("Saved text distillation artifact changed")
    return receipt


def _teacher_report(run, source):
    journal = run / "teachers.json"
    publication_path = run / "publication.json"
    if publication_path.is_file():
        publication = read_json(publication_path)
        if publication["adapter_sha256"] != file_digest(source):
            raise ValueError("Text distillation requires the exact qualified ParticleGAN export")
        fit = read_json(run / "fit-complete.json")
        if publication["fit_sha256"] != digest(fit) or fit["source"]["teachers_sha256"] != file_digest(journal):
            raise ValueError("Text distillation inputs differ from the completed fit")
        report = publication["report"]
        policy = fit.get("fit", {}).get("export_policy")
        proof = weight_export.verify(source, report.get("export_v2"), policy=policy)
        if policy != report.get("export_policy"):
            raise ValueError("Text teacher export policy differs from the completed fit")
        if proof:
            raw = run / "trained.safetensors"
            original = weight_export.verify(raw, fit.get("export_v2"), policy=policy)
            if (original["sha256"] != fit["raw_sha256"] or report["raw_sha256"] != fit["raw_sha256"]
                    or proof != dict(original, sha256=publication["adapter_sha256"])):
                raise ValueError("Text teacher correction differs from the completed fit")
            fitted, delivered = load_file(raw), load_file(source)
            if fitted.keys() != delivered.keys() or any(
                not torch.equal(value, delivered[name]) for name, value in fitted.items()
            ):
                raise ValueError("Released text weights differ from the fitted Export V2 teacher")
        budget = fit.get("binding", {}).get("max_tokens", LEGACY_REPLY_TOKENS)
        return report, False, budget

    # Older native workers committed their frozen and final RAW files before
    # writing the report with the exact replayed held-out tokens.
    report = read_json(run / "result.json")
    weight_export.verify(source, report.get("export_v2"), policy=None)
    frozen = read_json(run / "frozen-source.json")
    raw = run / "trained.safetensors"
    if (frozen["format"] != "text-vibe-frozen-v1"
            or frozen["identity"] != report["identity"]
            or frozen["teachers_sha256"] != file_digest(journal)
            or frozen["targets_sha256"] != report["frozen_sha256"]
            or frozen["targets_sha256"] != file_digest(run / "frozen-targets.pt")
            or report["raw_sha256"] != file_digest(raw)):
        raise ValueError("Legacy text distillation inputs differ from the completed fit")
    expected, released = load_file(raw), load_file(source)
    if expected.keys() != released.keys() or any(
        not torch.equal(tensor, released[name]) for name, tensor in expected.items()
    ):
        raise ValueError("The released legacy text adapter differs from the fitted RAW")
    return report, True, LEGACY_REPLY_TOKENS


@torch.no_grad()
def distill_text_vibe(host, run, *, output=None, progress=lambda *_: None, judge=None,
                      tolerance=GAIN_TOLERANCE):
    """Fit and verify a regular adapter after native strength selection and replay.

    With a ``judge``, the adapter must also reproduce the source's calibrated
    effect at strength 1.0, or the distillation fails with DistillationMismatch.
    """
    run = Path(run)
    root = Path(output) if output is not None else run / "distillation"
    source = run / "slider.safetensors"
    report, legacy, budget = _teacher_report(run, source)
    reply_tokens = budget if budget > LEGACY_REPLY_TOKENS else REPLY_TOKENS
    if report["identity"] != host.identity:
        raise ValueError("Text distillation requires the same base runtime used for training")
    if "confirmation" in report:
        # Earlier exports recorded their comparison prompts in a separate file.
        comparison = report["confirmation"]
        if comparison != read_json(run / "confirmation.json"):
            raise ValueError("Saved text comparisons differ from the teacher report")
    else:
        comparison = report["ranking"]
    dose = report["alpha"]
    if not math.isfinite(dose) or dose <= 0:
        raise ValueError("Text distillation requires a positive teacher strength")
    # Train against the source at its calibrated dose. A calibrated export serves
    # that dose at strength 1.0; an older export is raw, so its strength is the dose.
    teacher = load_calibration(source, "text_vibe", warn=False)
    if "export_v2" in report and not teacher.calibrated:
        raise ValueError("Export V2 text teacher has no searched serving dose")
    if teacher.calibrated and teacher.alpha != dose:
        raise ValueError("Text distillation teacher calibration differs from its fit report")
    strength = 1.0 if teacher.calibrated else dose
    train = tuple(row["prompt"] for row in read_json(run / "teachers.json")["qualified"])
    held_out = tuple(row["prompt"] for row in comparison["pairs"])
    if not train or not held_out or set(train) & set(held_out):
        raise ValueError("Text distillation requires separate calibration and held-out prompts")
    identity = dict(
        format=FORMAT, base=host.identity, teacher_sha256=file_digest(source),
        strength=dose, schedule=report["schedule"], prompts_sha256=digest((train, held_out)),
        reply_tokens=reply_tokens, ridge_fraction=RIDGE_FRACTION,
    )
    if "export_v2" in report:
        identity["teacher_export_sha256"] = digest(report["export_v2"])
    weights = root / "adapter_model.safetensors"
    config = root / "adapter_config.json"
    with collection_lock(root):
        saved = _completed(root, identity)
        if saved is not None:
            if "sample" not in saved:
                host.mixer.close()
                with _regular_lora(host.model, read_json(config)["target_modules"], load_file(weights)):
                    regular = host.reply(held_out[0], max_tokens=reply_tokens)
                    require_complete(regular)
                saved["sample"] = _preview(host, source, held_out[0], strength, regular["text"], reply_tokens)
                write_json(root / "distillation.json", saved)
            _require_acceptance(saved)
            return weights, config, saved
        host.mixer.close()
        try:
            host.load_adapter("distillation-teacher", source)
            adapter = host.mixer.adapters["distillation-teacher"]
            if legacy:
                original = comparison["pairs"][0]["on"]["tokens"]
                if not original or report["replay_tokens"] != original:
                    raise ValueError("Saved legacy text confirmation did not verify token replay")
                replay = host.reply(held_out[0], strengths={"distillation-teacher": strength},
                                    max_tokens=max(96, len(original)))
                if replay["tokens"] != original:
                    raise ValueError("Reloaded legacy text teacher did not replay")
            measured = []
            for index, prompt in enumerate((*train, *held_out)):
                check_resources()
                progress("distill", index, len(train) + len(held_out), "Measuring native text activations for the regular LoRA")
                measured.append(_collect(host, adapter, prompt, strength, reply_tokens))
            paths, state = _fit(host, adapter, measured[:len(train)])
            ratios = _score(measured[len(train):], paths, state)
            del measured
        finally:
            host.mixer.close()

        ranks = {weight.shape[0] for name, weight in state.items() if name.endswith(".lora_A.weight")}
        if len(ranks) != 1:
            raise ValueError("Expected one ordinary LoRA rank for all text projections")
        rank = ranks.pop()
        base_model = host.model.config.name_or_path
        if base_model and (Path(base_model).is_absolute() or Path(base_model).exists()):
            base_model = None
        adapter_config = dict(
            peft_type="LORA", task_type="CAUSAL_LM", inference_mode=True, bias="none",
            r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=list(paths.values()),
            base_model_name_or_path=base_model or None,
        )
        temporary = weights.with_suffix(".partial")
        progress("distill", len(train) + len(held_out), len(train) + len(held_out), "Checking the reloaded regular LoRA")
        with _regular_lora(host.model, paths.values(), state):
            expected = host.reply(held_out[0], max_tokens=reply_tokens)["tokens"]
        save_file({name: value.cpu() for name, value in state.items()}, temporary,
                  metadata={"format": "pt", "text_distillation": canonical(dict(identity, **_calibration(dose, None)))})
        reloaded = load_file(temporary)
        with _regular_lora(host.model, paths.values(), reloaded):
            actual = host.reply(held_out[0], max_tokens=reply_tokens)
            require_complete(actual)
        if not expected or actual["tokens"] != expected:
            raise ValueError("Reloaded text distillation failed its native token replay")
        acceptance = None
        if judge is not None:
            progress("distill", 0, len(comparison["pairs"]), "Judging the regular LoRA against the calibrated source")
            acceptance = behavioral_match(host, judge, comparison, paths.values(), state, tolerance=tolerance)
            # The calibration record rides with the weights; rewriting it leaves tensors unchanged.
            save_file({name: value.cpu() for name, value in state.items()}, temporary,
                      metadata={"format": "pt", "text_distillation": canonical(
                          dict(identity, **_calibration(dose, acceptance)))})
        sample = _preview(host, source, held_out[0], strength, actual["text"], reply_tokens)
        temporary.replace(weights)
        write_json(config, adapter_config)
        receipt = dict(
            identity=identity, calibration_cases=len(train), held_out_cases=len(held_out),
            held_out_relative_sse=ratios, rank=rank, replay_tokens=len(expected), sample=sample,
            files={path.name: file_digest(path) for path in (weights, config)},
        )
        if acceptance is not None:
            receipt["acceptance"] = acceptance
        write_json(root / "distillation.json", receipt)
        _require_acceptance(receipt)
        return weights, config, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--accept", action="store_true",
                        help="judge the LoRA at strength 1.0 against the source's calibrated effect")
    args = parser.parse_args()
    with text_host(args.model, args.snapshot) as host:
        judge = None
        if args.accept:
            from .text_workflow import text_judge
            out = args.out if args.out is not None else args.run / "distillation"
            judge = text_judge(args.model, out / "acceptance", read_json(args.run / "result.json")["vibe"])
        weights, _, receipt = distill_text_vibe(
            host, args.run, output=args.out, judge=judge,
            progress=lambda _, step, total, message: print(f"{step}/{total} {message}", flush=True),
        )
    print(weights)
    print(canonical(receipt))


if __name__ == "__main__":
    main()
