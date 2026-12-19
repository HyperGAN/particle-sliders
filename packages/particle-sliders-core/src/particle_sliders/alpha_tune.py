"""Tune an exported RAW slider with Jev and save replayable inference settings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import fcntl
from importlib.metadata import entry_points
from math import isfinite
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

from .alpha_search import matched_effect_mean, search_alpha
from .alpha_tune_jev import JEV_MODEL, JevJudge
from .candidate_failure import FileRecord
from .execution.local import atomic_json
from .execution.request import read_json
from .forge_receipt import receipt_from_alpha_tune, write_psf_receipt
from .strength_schedule import interval_strengths

SCHEMA = "particle-slider-alpha-tune-v1"


def _record(body, directory):
    record = FileRecord(str((directory / body["path"]).resolve()), body["bytes"], body["sha256"])
    record.verify()
    return record


def _load_definition(path):
    source = FileRecord.from_path(path)
    body = source.read_json()
    if not isinstance(body, dict) or body.get("schema") != SCHEMA:
        raise ValueError(f"expected {SCHEMA} slider definition")
    if body.get("selection") != "raw" or body.get("ema_decay", False) is not None:
        raise ValueError("alpha tuning requires selection=raw and ema_decay=null")
    if body.get("judge", "jev") not in ("jev", "nanogpt", "openai"):
        raise ValueError("alpha tuning uses Jev or openai")
    if "subtle_preservation" in body and not isinstance(body["subtle_preservation"], bool):
        raise ValueError("subtle_preservation must be a boolean")
    for key in ("renderer", "concept"):
        if not isinstance(body.get(key), str) or not body[key].strip():
            raise ValueError(f"missing {key}")

    checkpoint = _record(body["checkpoint"], path.parent)
    grids = body["profiles"]
    if not isinstance(grids, dict) or not grids or set(grids) - {"constant", "early", "late"}:
        raise ValueError("define native alpha grids by strength profile")
    for alphas in grids.values():
        if (not isinstance(alphas, list) or not alphas
                or any(type(alpha) not in (int, float) or not isfinite(alpha) for alpha in alphas)):
            raise ValueError("each profile needs a finite alpha grid")
    rounds = body.get("refinement_rounds", 1)
    if type(rounds) is not int or rounds < 0:
        raise ValueError("refinement_rounds must be a nonnegative integer")

    cases = {}
    for row in body["cases"]:
        key = row["id"]
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key) or key in cases:
            raise ValueError("case IDs must be unique letters, digits, underscores, or hyphens")
        if row["split"] not in ("search", "reserved") or not isinstance(row["request"], dict):
            raise ValueError("case requires a native request and a search or reserved split")
        if not isinstance(row["preserve"], str) or not row["preserve"].strip():
            raise ValueError("case requires a description of the original content to preserve")
        cases[key] = row | {"off": _record(row["off"], path.parent)}
    if not any(row["split"] == "search" for row in cases.values()):
        raise ValueError("include at least one search case")
    fixtures = []
    for fixture in body.get("judge_fixtures", []):
        verdict = fixture["expected"]
        if verdict not in ("pass", "fail"):
            raise ValueError("judge fixture must expect pass or fail")
        fixtures.append((fixture["id"], _record(fixture["off"], path.parent),
                         _record(fixture["on"], path.parent), fixture["preserve"], verdict))
    return source, body, checkpoint, cases, fixtures


def _renderer(name):
    bindings = list(entry_points(group="particle_sliders.alpha_renderers", name=name))
    if len(bindings) != 1:
        raise ValueError(f"expected one installed alpha renderer {name!r}; found {len(bindings)}")
    return bindings[0].load()


def _render(renderer, row, gains, target):
    receipt = target.with_name("render-pin.json")
    if receipt.is_file():
        record = FileRecord(**read_json(receipt))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        record = renderer.render(row["request"], gains, target)
        if not isinstance(record, FileRecord):
            raise ValueError("native renderer must return a FileRecord")
    if Path(record.path).resolve() != target:
        raise ValueError("native renderer returned a different output path")
    record.verify()
    if not receipt.is_file():
        atomic_json(receipt, asdict(record))
    return record


def _bind_grid(root, renderer, cases):
    widths = [abs(float(delta)) for delta in renderer.interval_widths]
    interval_strengths(0., widths)
    path = root / "sampler-grid.json"
    if path.exists():
        if read_json(path) != widths:
            raise ValueError("the native sampler intervals changed since rendering started")
        return widths

    # Older runs pinned the sampler metadata and the rendered bytes, but
    # recorded the gains only after the whole panel had been judged.
    render_dir = root / "renders"
    for pin in render_dir.glob("*/*/*/render-pin.json"):
        profile, alpha, key, _ = pin.relative_to(render_dir).parts
        row = cases[key]
        original = FileRecord(**read_json(pin))
        gains = interval_strengths(float.fromhex(alpha), widths, profile=profile)
        phase = pin.parents[1] / f"{row['split']}.json"
        saved = read_json(phase) if phase.is_file() else {}
        recorded = saved.get("cases", {}).get(key, {}).get("on")
        if recorded == asdict(original):
            if saved["effective_strengths"] != list(gains):
                raise ValueError("the native sampler intervals disagree with a saved panel")
        else:
            with TemporaryDirectory(dir=pin.parent) as folder:
                replay = _render(renderer, row, gains, Path(folder) / "image.png")
                if (replay.bytes, replay.sha256) != (original.bytes, original.sha256):
                    raise ValueError("the native sampler could not replay a legacy render with unrecorded gains")
    atomic_json(path, widths)
    return widths


def _evaluate(renderer, judge, root, cases, ids, alpha, profile, widths, *, phase):
    gains = interval_strengths(alpha, widths, profile=profile)
    folder = root / "renders" / profile / alpha.hex()
    evidence = {}
    observations = {}
    with ThreadPoolExecutor(3) as pool:
        pending = []
        for key in ids:
            row = cases[key]
            output = _render(renderer, row, gains, folder / key / "image.png")
            answer = pool.submit(judge.observe, row["off"], output, preserve=row["preserve"])
            pending.append((key, row["off"], output, answer))
        for key, off, output, answer in pending:
            assessment = answer.result()
            observations[key] = assessment.observation
            evidence[key] = dict(off=asdict(off), on=asdict(output), checks=assessment.checks,
                                 observation=asdict(assessment.observation))
    atomic_json(folder / f"{phase}.json", {
        "profile": profile, "alpha": alpha, "effective_strengths": gains, "cases": evidence,
    })
    return observations


def _resolve_judge_provider(
    root,
    body,
    *,
    judge_provider=None,
    openai_model=None,
    openai_key_file=None,
    budget_ledger=None,
    budget_usd=None,
    provider=None,
    subtle_preservation=False,
):
    def _with_cohort(base_id):
        if subtle_preservation and not base_id.endswith("+subtle"):
            return f"{base_id}+subtle"
        return base_id

    if provider is not None:
        cfg = getattr(provider, "config", None) or {}
        prov_name = getattr(provider, "provider_name", None) or cfg.get("provider") or "custom"
        model_name = (
            getattr(provider, "model", None)
            or (cfg.get("judge") or {}).get("model")
            or cfg.get("model")
            or "unknown"
        )
        judge_id = _with_cohort(getattr(provider, "judge_id", None) or f"{prov_name}:{model_name}")
        return provider, prov_name, model_name, judge_id

    selected = judge_provider
    if selected is None:
        selected = "openai" if body.get("judge") == "openai" else "nanogpt"
    if selected == "nanogpt":
        return None, "nanogpt", JEV_MODEL, _with_cohort(f"nanogpt:{JEV_MODEL}")
    if selected == "openai":
        try:
            from particle_sliders_vibe.openai_judge import DEFAULT_OPENAI_MODEL, OpenAIDecisionProvider
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "judge_provider='openai' requires particle-sliders-vibe to be installed"
            ) from exc
        model_name = openai_model or body.get("openai_model") or DEFAULT_OPENAI_MODEL
        provider_kwargs = dict(
            receipts=root / "openai",
            model=model_name,
            key_path=openai_key_file,
            budget_ledger=budget_ledger,
            budget_usd=budget_usd,
            study_id=f"alpha-tune:{root.stem}",
        )
        if subtle_preservation:
            provider_kwargs["subtle_preservation"] = True
        resolved = OpenAIDecisionProvider(**provider_kwargs)
        return resolved, "openai", resolved.model, _with_cohort(resolved.judge_id)
    raise ValueError(f"unsupported judge_provider: {selected!r}")


def tune(
    path,
    *,
    judge_provider=None,
    openai_model=None,
    openai_key_file=None,
    budget_ledger=None,
    budget_usd=None,
    provider=None,
    subtle_preservation=None,
):
    path = Path(path).resolve()
    started_monotonic = time.monotonic()
    source, body, checkpoint, cases, fixtures = _load_definition(path)
    if subtle_preservation is not None and not isinstance(subtle_preservation, bool):
        raise ValueError("subtle_preservation must be a boolean")
    use_subtle = bool(body.get("subtle_preservation", False)) if subtle_preservation is None else subtle_preservation
    root = path.with_name(path.stem + ".alpha-tune")
    resolved_provider, provider_name, judge_model, judge_id = _resolve_judge_provider(
        root,
        body,
        judge_provider=judge_provider,
        openai_model=openai_model,
        openai_key_file=openai_key_file,
        budget_ledger=budget_ledger,
        budget_usd=budget_usd,
        provider=provider,
        subtle_preservation=use_subtle,
    )
    root.mkdir(exist_ok=True)
    with (root / "lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        request = root / "request.json"
        receipt = root / "tuning.json"
        source_doc = asdict(source)
        expected_request = dict(source_doc, subtle_preservation=True) if use_subtle else source_doc
        if request.exists():
            saved_request = read_json(request)
            saved_req_subtle = bool(saved_request.get("subtle_preservation", False))
            saved_req_source = {k: v for k, v in saved_request.items() if k != "subtle_preservation"}
            if saved_req_source != source_doc:
                raise ValueError(f"definition changed since this run started: {request}")
            if saved_req_subtle != use_subtle:
                raise ValueError(
                    f"saved run belongs to subtle_preservation={saved_req_subtle!r}, not {use_subtle!r}"
                )
        else:
            atomic_json(request, expected_request)
        if receipt.exists():
            saved = read_json(receipt)
            if saved.get("definition") != source_doc or saved.get("checkpoint") != asdict(checkpoint):
                raise ValueError("saved tuning belongs to a different definition or checkpoint")
            saved_judge_id = saved.get("judge_id", f"nanogpt:{JEV_MODEL}")
            if saved_judge_id != judge_id:
                raise ValueError(
                    f"saved tuning belongs to judge cohort {saved_judge_id!r}, not {judge_id!r}"
                )
            saved_subtle = bool(saved.get("subtle_preservation", False))
            if saved_subtle != use_subtle:
                raise ValueError(
                    f"saved tuning belongs to subtle_preservation={saved_subtle!r}, not {use_subtle!r}"
                )
            return receipt

        if resolved_provider is None:
            if budget_ledger is None and budget_usd is None and not use_subtle:
                judge = JevJudge(root / "jev", body["concept"])
            else:
                judge_kwargs = {}
                if budget_ledger is not None:
                    judge_kwargs["budget_ledger"] = budget_ledger
                if budget_usd is not None:
                    judge_kwargs["budget_usd"] = budget_usd
                if use_subtle:
                    judge_kwargs["subtle_preservation"] = True
                judge = JevJudge(root / "jev", body["concept"], **judge_kwargs)
        else:
            if use_subtle:
                judge = JevJudge(root / "jev", body["concept"], provider=resolved_provider, subtle_preservation=True)
            else:
                judge = JevJudge(root / "jev", body["concept"], provider=resolved_provider)
        checks = []
        for key, off, on, preserve, expected in fixtures:
            assessment = judge.observe(off, on, preserve=preserve)
            checks.append(dict(id=key, expected=expected, actual=assessment.observation.integrity,
                               checks=assessment.checks))
        if checks:
            atomic_json(root / "qualification.json", checks)
            if any(item["expected"] != item["actual"] for item in checks):
                raise ValueError(f"{judge_id} did not qualify on the definition's edit fixtures")

        searches = {}
        candidates = []
        validation = []
        selected = []
        screen = [key for key, row in cases.items() if row["split"] == "search"]
        reserved = [key for key, row in cases.items() if row["split"] == "reserved"]
        open_renderer = _renderer(body["renderer"])
        with open_renderer(checkpoint, body.get("renderer_options", {})) as renderer:
            sampler = renderer.sampler
            sampler_path = root / "sampler.json"
            if sampler_path.exists() and read_json(sampler_path) != sampler:
                raise ValueError("the native sampler or renderer identity changed")
            atomic_json(sampler_path, sampler)
            widths = _bind_grid(root, renderer, cases)
            for profile, grid in body["profiles"].items():
                def evaluate(alpha):
                    return _evaluate(renderer, judge, root, cases, screen, alpha, profile, widths, phase="search")

                result = search_alpha(checkpoint=checkpoint, case_ids=screen, alphas=grid, evaluate=evaluate,
                                      refinement_rounds=body.get("refinement_rounds", 1))
                searches[profile] = asdict(result)
                candidates.extend((trial.mean_gain, profile, trial.alpha)
                                  for trial in result.trials if trial.status == "pass")
                atomic_json(root / "searches.json", searches)

            for mean_gain, profile, alpha in sorted(candidates, key=lambda item: -item[0]):
                if selected and mean_gain < selected[0]["search_gain"]:
                    break
                assessment = _evaluate(renderer, judge, root, cases, reserved, alpha, profile, widths,
                                       phase="reserved") if reserved else {}
                statuses = [item.integrity for item in assessment.values()]
                status = "fail" if "fail" in statuses else "unmeasured" if "unmeasured" in statuses else "pass"
                validation.append(dict(profile=profile, alpha=alpha, status=status))
                atomic_json(root / "validation.json", validation)
                if status == "pass":
                    resolved = interval_strengths(alpha, widths, profile=profile)
                    reserved_gain = None
                    if reserved:
                        reserved_gain = matched_effect_mean(
                            case_ids=reserved,
                            observations=((case, item.off, item.on) for case, item in assessment.items()),
                        )
                    selected.append(dict(alpha=alpha, profile=profile, effective_strengths=resolved,
                                         step_gains=[gain / alpha if alpha else 1. for gain in resolved],
                                         search_gain=mean_gain, reserved_gain=reserved_gain))
        source.verify()
        checkpoint.verify()
        if not selected:
            raise ValueError(f"no measured alpha passed {judge_id} on all declared cases")
        judge_label = "jev" if provider_name == "nanogpt" else provider_name
        tuning_payload = dict(
            schema="particle-slider-alpha-tuning-v1",
            judge=judge_label,
            judge_provider=provider_name,
            judge_model=judge_model,
            judge_id=judge_id,
            subtle_preservation=use_subtle,
            definition=asdict(source),
            checkpoint=asdict(checkpoint),
            sampler=sampler,
            interval_widths=widths,
            selected=selected,
        )
        atomic_json(receipt, tuning_payload)
        cost_summary = (
            resolved_provider.cost_summary()
            if resolved_provider is not None and callable(getattr(resolved_provider, "cost_summary", None))
            else None
        )
        cmd_argv = ["alpha-tune", str(path), "--judge-provider", provider_name]
        if use_subtle:
            cmd_argv.append("--subtle-preservation")
        write_psf_receipt(
            root / "psf-receipt.json",
            receipt_from_alpha_tune(
                asdict(source),
                asdict(checkpoint),
                tuning_payload,
                root=root,
                judge_id=judge_id,
                cost=cost_summary,
                wall_seconds=max(0.0, time.monotonic() - started_monotonic),
                command_argv=cmd_argv,
            ),
        )
        return receipt


def add_judge_arguments(parser):
    parser.add_argument(
        "--judge-provider",
        choices=("nanogpt", "openai"),
        default=None,
        help="Judge backend: nanogpt (default Jev) or openai",
    )
    parser.add_argument(
        "--openai-model",
        default=None,
        help="OpenAI model name when --judge-provider=openai (default: gpt-4.1-mini)",
    )
    parser.add_argument(
        "--openai-key-file",
        type=Path,
        default=None,
        help="Path to OpenAI API key file (default: ~/.openai-key)",
    )
    parser.add_argument(
        "--budget-ledger",
        type=Path,
        default=None,
        help="Path to psf-budget-ledger-v1 JSON file enforcing hard pre-invocation spend caps",
    )
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=None,
        help="Hard USD spend ceiling when initializing a budget ledger",
    )
    parser.add_argument(
        "--subtle-preservation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable subtle preservation pair checks (subtle identity drift, sign/text mutation, background drift)",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="alpha-tune", description=__doc__)
    parser.add_argument("slider_definition", type=Path)
    add_judge_arguments(parser)
    args = parser.parse_args(argv)
    try:
        print(
            tune(
                args.slider_definition,
                judge_provider=args.judge_provider,
                openai_model=args.openai_model,
                openai_key_file=args.openai_key_file,
                budget_ledger=args.budget_ledger,
                budget_usd=args.budget_usd,
                subtle_preservation=args.subtle_preservation,
            ),
            flush=True,
        )
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"alpha-tune: {error}\n")


if __name__ == "__main__":
    main()
