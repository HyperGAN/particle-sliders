"""Anima's phrase-to-slider process on a product's bound native image sampler."""

import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageDraw, ImageFont

from . import digest, read_json, weight_export, write_json
from .image_gallery import teacher_gallery
from .image_judge import Reader, ambiguous_structure, needs_panel_reading, panel_result, read_candidates
from .image_run import pin
from .image_review import apply_review, option_evidence, verify_policy
from .image_targets import capture
from .image_training import UPDATES, train
from .scene_grid import DEFAULT_SCENE_SEED, author_grid
from .teacher_admission import TeacherAdmission

MIN_TEACHERS = 16
LEGACY_ROUNDS = 4
PANEL_SEED_ATTEMPTS = 4
PANEL_SEED_STRIDE = 104729
HELD_OUT = ("ranking", "confirmation")


def collect(run):
    review = verify_policy(run)
    saved = run.root / "teachers.json"
    if saved.exists():
        result = read_json(saved)
        if review:
            apply_review(run, result, reader=None, count=MIN_TEACHERS)
        elif "teacher_review" in result:
            raise ValueError("Image teacher review policy changed")
        teacher_gallery(run.root, run.vibe, result["attempts"], result["kept"])
        return result
    progress = run.root / "teacher-progress.json"
    prior = read_json(progress) if progress.exists() else {}
    if prior and prior.get("teacher_review") != review:
        raise ValueError("Image teacher review policy changed during collection")
    kept, record = prior.get("kept", {}), prior.get("attempts", [])
    if (review and (run.root / "teacher-review.json").exists()
            and len(kept) != MIN_TEACHERS):
        raise ValueError("Teacher review requires complete admission records")
    policy = TeacherAdmission(.35, prior.get("admission"))
    authored = run.root / "teacher-scenes.json"
    extras = read_json(authored) if authored.exists() else []
    base = run.grid["teaching"]
    next_round = prior.get("next_round", {})
    legacy_round = prior.get("round", 0)
    reader = Reader(run.root, run.vibe, run.provider)
    deferred = set()

    def admit(row):
        pair = row.get("best_pair")
        if (pair is None or row["scene"] in kept or len(kept) >= MIN_TEACHERS
                or pair["case"] <= 0 or pair["case"] < policy.minimum):
            return False
        row["chosen"] = pair["positive"]
        kept[row["scene"]] = pair
        return True

    def candidate_pair(scene, candidates, judged):
        passing = [o for o in judged["options"] if o["reading"]["status"] == "pass"
                   and o["reading"]["case"] is not None]
        if not passing:
            return None
        best = max(passing, key=lambda o: o["reading"]["case"])
        return dict(neutral=scene["neutral"], positive=best["positive"], explicit=best["explicit"],
                    seed=candidates["seed"], framing=scene["framing"], case=best["reading"]["case"],
                    neutral_image=candidates["neutral"], positive_image=best["image"])

    def persist():
        write_json(progress, dict(kept=kept, attempts=record, round=legacy_round, next_round=next_round,
                                  admission=policy.state, **({"teacher_review": review} if review else {})))

    scenes = {scene["id"]: scene for scene in [*base, *extras]}
    for row in record:
        key, attempt = row["scene"], row["attempt"]
        candidate_path = run.root / "candidates" / f"{key}-{attempt}.json"
        judgment_path = run.root / "judgments" / f"{key}-{attempt}.json"
        if "best_pair" not in row and key not in kept and candidate_path.is_file() and judgment_path.is_file():
            candidates = read_json(candidate_path)
            row["best_pair"] = candidate_pair(scenes[key], candidates, read_candidates(run.root, reader, candidates))

    with ThreadPoolExecutor(4) as pool:
        while len(kept) < MIN_TEACHERS:
            observed = {(r["scene"], r["attempt"]) for r in record if not r.get("unmeasured")}
            pending = [(scene, next_round.get(scene["id"], legacy_round)) for scene in base if scene["id"] not in kept]
            pending.extend((scene, 0) for scene in extras if scene["id"] not in kept)
            pending = [(scene, attempt) for scene, attempt in pending
                       if (scene["id"], attempt) not in observed and scene["id"] not in deferred
                       and attempt < LEGACY_ROUNDS]
            if not pending:
                count = min(MIN_TEACHERS - len(kept), policy.remaining)
                start = len(extras)
                anchors = [f"extra-{start + i + 1:06d}" for i in range(count)]
                history = [*(row for group in run.grid.values() for row in group), *extras]
                # Keep the historical 80000 fallback start for the default 70001 grid.
                extra_seed = run.identity.get("scene_seed", DEFAULT_SCENE_SEED) + (80000 - DEFAULT_SCENE_SEED) + start
                new = author_grid(run.root, run.vibe, run.identity["writer"], run.provider,
                                  groups={"teaching": anchors}, previous=history, seed=extra_seed)["teaching"]
                extras.extend(new)
                write_json(authored, extras)
                pending = [(scene, 0) for scene in new]
            jobs = []
            batch = pending[:policy.remaining]
            prepare = getattr(run, "prepare_scenes", None)
            if prepare is not None:
                prepare([scene for scene, _ in batch])
            for scene, attempt in batch:
                candidates = run.candidates(scene, attempt)
                write_json(run.root / "candidates" / f"{scene['id']}-{attempt}.json", candidates)
                jobs.append((scene, candidates, pool.submit(read_candidates, run.root, reader, candidates)))
            measured = False
            for scene, candidates, job in jobs:
                judged = job.result()
                key, attempt = scene["id"], candidates["attempt"]
                structure = {o["image"]["sha256"]: o["reading"]["structure"]["status"] for o in judged["options"]}
                structure[candidates["neutral"]["sha256"]] = judged["baseline"]["structure"]["status"]
                row = dict(scene=key, attempt=attempt, seed=candidates["seed"], structure=structure,
                           chosen=None, best_pair=candidate_pair(scene, candidates, judged),
                           unmeasured=bool(judged.get("unmeasured")))
                if review:
                    row["review_options"] = option_evidence(scene, candidates, judged)
                record[:] = [r for r in record if (r["scene"], r["attempt"]) != (key, attempt)]
                record.append(row)
                accepted = admit(row)
                if row["unmeasured"] and not accepted:
                    deferred.add(key)
                else:
                    measured = True
                    if policy.measure(accepted, len(record)):
                        for past in sorted(record, key=lambda r: (r.get("best_pair") or {}).get("case", 0), reverse=True):
                            admit(past)
                persist()
                if len(kept) == MIN_TEACHERS:
                    break
            teacher_gallery(run.root, run.vibe, record, kept)
            if not measured:
                raise RuntimeError("Image teacher batch was unmeasured; resume to retry the saved renders")
    result = dict(vibe=run.vibe, kept=kept, attempts=record, admission=policy.state)
    if review:
        apply_review(run, result, reader=reader, count=MIN_TEACHERS)
        teacher_gallery(run.root, run.vibe, record, result["kept"])
    write_json(saved, result)
    return result


def schedule_request(gains):
    return {"step_gains": gains} if gains is not None else {}


def named_images(run, cases, alpha=0.0, raw=None, *, step_gains=None):
    return {c: run.image(v["prompt"], v["seed"], strength=alpha, raw=raw, **schedule_request(step_gains))
            for c, v in cases.items()}


def sheet(examples, path, *, product, vibe, alpha):
    """Label matched thumbnails so the scene and applied strength survive sharing."""
    width, columns, caption, heading = 256, 4, 26, 38
    rows = (len(examples) + columns - 1) // columns
    tile_height = width + caption
    canvas = Image.new("RGB", (width * columns, heading + 2 * tile_height * rows), (24, 25, 28))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:  # Older Pillow releases offer only the fixed-size default.
        font = ImageFont.load_default()
    title = " ".join(vibe.split())
    if len(title) > 90:
        title = title[:87].rstrip() + "..."
    draw.text((8, 8), f"{product} | {title} | strength {alpha:g}", fill="white", font=font)
    for i, (name, off, on) in enumerate(examples):
        x = (i % columns) * width
        top = heading + (i // columns) * 2 * tile_height
        for j, (label, ref) in enumerate((("OFF", off), ("ON", on))):
            y = top + j * tile_height
            draw.text((x + 6, y + 4), f"{name} | {label}", fill="white", font=font)
            with Image.open(ref["path"]) as image:
                canvas.paste(
                    image.convert("RGB").resize((width, width), Image.Resampling.LANCZOS), (x, y + caption)
                )
    canvas.save(path, quality=88)


class _UnmeasuredBaseline(RuntimeError):
    """The reader could not judge an OFF example."""


class _NoNeutralBaseline(ValueError):
    """None of the permitted OFF seeds supplied a neutral control."""


def panel_cases(run, reader, split, *, attempts=None, record=None):
    attempts = {} if attempts is None else attempts
    cases, off, baselines = {}, {}, {}
    effect_only = getattr(reader, "effect_only", False)
    for scene in run.grid[split]:
        key = scene["id"]
        history = attempts.setdefault(key, {})
        for attempt in range(PANEL_SEED_ATTEMPTS):
            seed = scene["seed"] + PANEL_SEED_STRIDE * attempt
            slot = str(seed)
            saved = history.get(slot)
            if saved is not None:
                ref, baseline = saved["image"], saved["reading"]
                run.verify_render(ref, run.image_request(scene["neutral"], seed))
            else:
                ref = run.image(scene["neutral"], seed)
                baseline = None
            if baseline is None or _unmeasured_baseline(baseline, effect_only=effect_only):
                baseline = reader.single(ref)
                history[slot] = dict(image=ref, reading=baseline)
                if record is not None:
                    record(attempts)
            if _unmeasured_baseline(baseline, effect_only=effect_only):
                raise _UnmeasuredBaseline(
                    f"Unmeasured {split} baseline for {key}; resume to retry its saved image"
                )
            if (
                baseline["structure"]["status"] == "pass"
                and baseline["effect"] is not None
                and baseline["effect"] <= 0.5
                and (effect_only or baseline["broken"] is not None and baseline["broken"] < 0.5)
            ):
                cases[key] = dict(prompt=scene["neutral"], seed=seed)
                off[key], baselines[key] = ref, baseline
                break
        else:
            raise _NoNeutralBaseline(f"No intact, vibe-neutral baseline for {split} scene {scene['id']}")
    return cases, off, baselines


def _unmeasured_baseline(baseline, *, effect_only=False):
    structure = baseline["structure"]
    missing = baseline.get("effect") is None or (not effect_only and baseline.get("broken") is None)
    return (structure["status"] == "unmeasured" and not ambiguous_structure(structure)
            or structure["status"] == "pass" and missing)


def search(run, reader, raw, cases, off, baselines, *, max_alpha=5.0, gains=None,
           allow_no_gain=False, advisory_final=False):
    if not isfinite(max_alpha) or not 1 / 32 <= max_alpha <= 5.0:
        raise ValueError("Expected a maximum image strength between 1/32 and 5")

    def trial(alpha):
        binding = dict(raw=raw["sha256"], alpha=alpha, cases=cases, baselines=baselines, **schedule_request(gains))
        path = run.root / "search" / (digest(binding) + ".json")
        if path.exists():
            cached = read_json(path)
            if cached["binding"] != binding:
                raise ValueError("alpha trial belongs to a different RAW or panel")
            if cached["status"] != "unmeasured":
                return cached["score"] if cached["status"] == "pass" else None
        on = named_images(run, cases, alpha, raw["sha256"], **schedule_request(gains))
        result = reader.panel(off, on, baselines)
        write_json(path, dict(binding=binding, **result))
        return result["score"] if result["status"] == "pass" else None

    initial = (1 / 32, 0.125, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, max_alpha)
    scores = {a: trial(a) for a in dict.fromkeys(initial) if a <= max_alpha}
    for _ in range(3):
        passing = [a for a in scores if scores[a] is not None and scores[a] > 0]
        if not passing:
            break
        best = max(passing, key=lambda a: (scores[a], -a))
        ordered = sorted(scores)
        i = ordered.index(best)
        for neighbor in ordered[max(0, i - 1) : i] + ordered[i + 1 : i + 2]:
            if abs(neighbor - best) > 1 / 32:
                midpoint = (neighbor + best) / 2
                scores[midpoint] = trial(midpoint)
    passing = [a for a in scores if scores[a] is not None and scores[a] > 0]
    if not passing and advisory_final:
        # Use an actual intact observation, never a guessed default strength.
        passing = [a for a in scores if scores[a] is not None]
    if not passing:
        if allow_no_gain:
            return None, list(scores.items())
        raise ValueError("No intact strength improved on its measured OFF images")
    return max(passing, key=lambda a: (scores[a], -a)), list(scores.items())


def finish(run, *, measure=True):
    teachers = collect(run)
    shards = [capture(run, s) for _, s in sorted(teachers["kept"].items())]
    write_json(run.root / "targets" / "index.json", dict(teachers=digest(teachers), shards=shards))
    reader = Reader(run.root, run.vibe, run.provider, effect_only=run.host.profile.get("effect_only", False))
    raw = train(run, shards, reader)
    torch.cuda.empty_cache()
    run.host.attach(raw["path"])
    try:
        return evaluate(run, raw, teachers, reader, measure)
    finally:
        run.host.runtime.mixer.close()


def _save_bound(path, binding, data):
    write_json(path, dict(binding=binding, data=data, sha256=digest(data)))


def _load_bound(path, binding):
    saved = read_json(path)
    if saved["binding"] != binding or saved["sha256"] != digest(saved["data"]):
        raise ValueError(f"{path.name} differs from its reserved image qualification")
    return saved["data"]


def _ordered_cases(run, split, cases):
    expected = [scene["id"] for scene in run.grid[split]]
    if set(cases) != set(expected):
        raise ValueError(f"{split} cases differ from the frozen image grid")
    for scene in run.grid[split]:
        case = cases[scene["id"]]
        seeds = {scene["seed"] + PANEL_SEED_STRIDE * attempt for attempt in range(PANEL_SEED_ATTEMPTS)}
        if case["prompt"] != scene["neutral"] or case["seed"] not in seeds:
            raise ValueError(f"{split} input differs from the frozen image grid")
    return expected


def _verify_examples(run, split, panel, raw=None, alpha=None, gains=None):
    order = _ordered_cases(run, split, panel["cases"])
    if (panel["order"] != order or any(set(panel[field]) != set(order)
                                       for field in ("off", "on", "baselines") if field in panel)):
        raise ValueError(f"{split} evidence differs from the reserved cases")
    for key in order:
        case = panel["cases"][key]
        run.verify_render(panel["off"][key], run.image_request(**case))
        if "on" in panel:
            run.verify_render(panel["on"][key], run.image_request(**case, raw=raw, strength=alpha, **schedule_request(gains)))
    return order


def _legacy_panels(run, raw):
    """Recover an old selection from native render receipts, without rejudging it."""
    panels, strengths = {}, set()
    for split in HELD_OUT:
        path = run.root / (split + ".json")
        if not path.is_file():
            continue
        legacy = read_json(path)
        if "binding" in legacy:
            continue
        off, on, cases, baselines = {}, {}, {}, {}
        panel_strengths = set()
        for key, row in legacy["rows"].items():
            off[key], on[key] = row["off"], row["on"]
            image_path = Path(on[key]["path"]).resolve()
            if image_path.parent != run.root / "images":
                raise ValueError("Held-out image is outside the reserved native run")
            request = read_json(image_path.with_suffix(".json"))["request"]
            strength = request["strength"]
            if type(strength) not in (int, float) or not isfinite(strength) or strength <= 0:
                raise ValueError("Invalid held-out strength in saved native image")
            panel_strengths.add(strength)
            cases[key] = dict(prompt=request["prompt"], seed=request["seed"])
            baselines[key] = dict(effect=row["original"], broken=row["off_broken"],
                                  structure={"status": "pass"})
        if len(panel_strengths) != 1:
            raise ValueError(f"Saved {split} panel does not bind one native strength")
        strength = next(iter(panel_strengths))
        strengths.add(strength)
        panel = dict(order=_ordered_cases(run, split, cases), cases=cases, off=off,
                     on=on, baselines=baselines)
        _verify_examples(run, split, panel, raw["sha256"], strength)
        panels[split] = panel
    if len(strengths) > 1:
        raise ValueError("Saved ranking and confirmation have different strengths")
    return next(iter(strengths), None), panels


def _legacy_search(run, raw, alpha):
    trials = []
    for path in sorted((run.root / "search").glob("*.json")):
        trial = read_json(path)
        binding = trial["binding"]
        if binding["raw"] != raw["sha256"]:
            continue
        if path.stem != digest(binding):
            raise ValueError("Saved alpha trial differs from its request")
        trials.append(trial)
    candidates = [trial for trial in trials
                  if trial["binding"]["alpha"] == alpha and trial["status"] == "pass" and trial["score"] > 0]
    # Completed releases can identify which search panel was used when more
    # than one set was scored at the same alpha by an older run.
    for name in ("result-measured.json", "result.json"):
        path = run.root / name
        if not path.is_file():
            continue
        result = read_json(path)
        if result["alpha"] == alpha and result["raw"] == raw:
            candidates = [trial for trial in candidates if all(
                result["samples"]["off"].get(key) == row["off"]
                and result["samples"]["on"].get(key) == row["on"]
                for key, row in trial["rows"].items())]
    if len(candidates) != 1:
        raise ValueError("Cannot identify the saved search panel used for held-out qualification")
    chosen = candidates[0]
    binding = chosen["binding"]
    cases = binding["cases"]
    order = _ordered_cases(run, "search", cases)
    off = {key: chosen["rows"][key]["off"] for key in order}
    on = {key: chosen["rows"][key]["on"] for key in order}
    scores = sorted((trial["binding"]["alpha"], trial["score"] if trial["status"] == "pass" else None)
                    for trial in trials if trial["binding"]["cases"] == cases
                    and trial["binding"]["baselines"] == binding["baselines"])
    return dict(alpha=alpha, search=dict(trials=[list(pair) for pair in scores], score=chosen["score"]),
                panel=dict(order=order, cases=cases, off=off, on=on))


def image_grade(status, score):
    """Separate a structural failure from a measured weak effect and a missing reading."""
    if score is not None and (type(score) not in (int, float) or not -1 <= score <= 1):
        raise ValueError("Image review score outside the measured range")
    if status == "pass" and score is not None:
        verdict = "passed" if score > 0 else "weak"
    elif status == "fail":
        verdict = "failed"
    elif status == "unmeasured" and score is None:
        verdict = "unmeasured"
    else:
        raise ValueError("Inconsistent image review status and score")
    return dict(status=verdict, score=score)


def image_calibration(selection, review=None):
    """Record intactness at the selected strength and the actual held-out verdicts."""
    from particle_sliders.calibration import calibrate

    search = selection.get("search", {})
    sweep = sorted(list(point) for point in search.get("trials", []))
    confirmation = "passed"
    extra = {}
    if review is not None:
        extra["final_review"] = review
        statuses = {review[split]["status"] for split in HELD_OUT}
        if statuses == {"unmeasured"}:
            confirmation = "not-run"
        elif "passed" not in statuses and "unmeasured" not in statuses:
            confirmation = "failed"
        elif statuses != {"passed"}:
            confirmation = "mixed"
    return calibrate(selection["alpha"], method="image-search+held-out", gain=search.get("score"),
                     intact=True, confirmation=confirmation, sweep=sweep,
                     schedule=selection.get("schedule", "constant"), **extra)


def _search_schedules(run, reader, raw, cases, off, baselines, maximum, advisory_final):
    from particle_sliders.strength_schedule import interval_strengths

    widths = run.host.step_widths()
    if len(widths) != run.host.profile["steps"]:
        raise ValueError("Native step intervals differ from the image sampler profile")
    profiles = {}
    for name in ("constant", "early", "late"):
        gains = list(interval_strengths(1., widths, profile=name))
        alpha, trials = search(run, reader, raw, cases, off, baselines,
                               max_alpha=maximum, gains=gains, allow_no_gain=True, advisory_final=advisory_final)
        score = dict(trials).get(alpha)
        profiles[name] = dict(alpha=alpha, trials=[list(pair) for pair in trials], score=score, step_gains=gains)
    passing = [name for name, row in profiles.items() if row["score"] is not None]
    if not passing:
        raise ValueError("No intact scheduled strength improved on its measured OFF images")
    chosen = max(passing, key=lambda name: (profiles[name]["score"], -profiles[name]["alpha"]))
    row = profiles[chosen]
    return dict(alpha=row["alpha"], schedule=chosen, step_gains=row["step_gains"],
                search=dict(trials=row["trials"], score=row["score"], profiles=profiles, interval_widths=list(widths)))


def _reserve_selection(run, raw, reader, path, binding, legacy_alpha, advisory_final):
    if path.is_file():
        selection = _load_bound(path, binding)
    elif legacy_alpha is not None:
        selection = _legacy_search(run, raw, legacy_alpha)
    else:
        cases, off, baselines = panel_cases(run, reader, "search")
        maximum = run.host.profile.get("max_alpha", 5.0)
        if run.host.profile.get("compare_schedules"):
            selection = _search_schedules(run, reader, raw, cases, off, baselines, maximum, advisory_final)
            on = named_images(run, cases, selection["alpha"], raw["sha256"], step_gains=selection["step_gains"])
        else:
            alpha, trials = search(run, reader, raw, cases, off, baselines,
                                   max_alpha=maximum, advisory_final=advisory_final)
            selection = dict(alpha=alpha, search=dict(trials=[list(pair) for pair in trials], score=dict(trials)[alpha]))
            on = named_images(run, cases, alpha, raw["sha256"])
        selection["panel"] = dict(order=list(cases), cases=cases, off=off, on=on)
    if not advisory_final and selection["search"]["score"] <= 0:
        raise ValueError("No intact strength improved on its measured OFF images")
    if legacy_alpha is not None and selection["alpha"] != legacy_alpha:
        raise ValueError("Reserved strength differs from the saved held-out images")
    if selection["alpha"] > run.host.profile.get("max_alpha", 5.0):
        raise ValueError("Reserved strength exceeds this sampler's supported range")
    _verify_examples(run, "search", selection["panel"], raw["sha256"], selection["alpha"], selection.get("step_gains"))
    if not path.is_file():
        _save_bound(path, binding, selection)
    return selection


def _qualify_panel(run, reader, split, raw, selection, binding, legacy=None):
    alpha = selection["alpha"]
    gains = selection.get("step_gains")
    reservation = run.root / "qualification" / (split + "-cases.json")
    path = run.root / (split + ".json")
    if reservation.is_file():
        panel = _load_bound(reservation, binding)
    elif legacy is not None:
        panel = legacy
    else:
        progress = reservation.with_name(split + "-off-progress.json")
        attempts = _load_bound(progress, binding) if progress.is_file() else {}
        cases, off, baselines = panel_cases(
            run, reader, split, attempts=attempts,
            record=lambda rows: _save_bound(progress, binding, rows),
        )
        panel = dict(order=list(cases), cases=cases, off=off, baselines=baselines)
    order = _verify_examples(run, split, panel, raw["sha256"], alpha, gains)
    if not reservation.is_file():
        _save_bound(reservation, binding, panel)
    cases = {key: panel["cases"][key] for key in order}
    off = {key: panel["off"][key] for key in order}
    previous = read_json(path) if path.is_file() else {}
    rows = previous.get("rows", {})
    for key, row in rows.items():
        if key not in off or row["off"] != off[key]:
            raise ValueError(f"Saved {split} readings differ from the matched native renders")
        run.verify_render(row["on"], run.image_request(**cases[key], raw=raw["sha256"], strength=alpha, **schedule_request(gains)))
    on = panel.get("on")
    if on is None:
        on = named_images(run, cases, alpha, raw["sha256"], **schedule_request(gains))
    receipt_binding = digest(dict(selection=binding, cases=panel, on=on))
    if previous and "binding" in previous:
        if previous["binding"] != receipt_binding or previous["rows_sha256"] != digest(rows):
            raise ValueError(f"Saved {split} readings differ from the qualification reservation")

    def summarize(rows):
        result = panel_result({key: rows[key] for key in order if key in rows}, len(order))
        result["structure"] = {key: row["structure"] for key, row in result["rows"].items()}
        result["pending"] = [key for key in order if key not in rows or needs_panel_reading(rows[key])]
        result["inconclusive"] = [key for key in order if key in rows
                                  and rows[key]["status"] == "unmeasured" and key not in result["pending"]]
        return result

    def record(rows):
        nonlocal previous
        result = summarize(rows)
        document = dict(result, binding=receipt_binding, rows_sha256=digest(rows))
        if document != previous:
            write_json(path, document)
            previous = document
        return result

    prior = summarize(rows)
    if prior["status"] == "unmeasured" and prior["pending"]:
        measured = reader.panel(off, on, panel["baselines"], previous=rows, record=record)
        rows = measured["rows"]
    measured = record(rows)
    return measured, off, {key: on[key] for key in order}


def output_name(vibe):
    slug = re.sub(r"[^\w-]+", "-", vibe).strip("-") or "slider"
    encoded = slug.encode("utf-8")
    if len(encoded) > 200:
        prefix = encoded[:180].decode("utf-8", errors="ignore").rstrip("-")
        slug = f"{prefix}-{digest(vibe)[:12]}"
    return slug + ".safetensors"


def evaluate(run, raw, teachers, reader, measure, *, advisory_final=False):
    """Export a measured slider. Studio can keep a weak slider with its actual review."""
    if pin(raw["path"]) != raw:
        raise ValueError("RAW adapter differs from the fitted checkpoint")
    fit = run.root / "fit"
    manifest = read_json(fit / "manifest.json") if (fit / "manifest.json").exists() else {}
    finished = read_json(fit / "finished.json") if (fit / "finished.json").exists() else {}
    proof = weight_export.verify(raw["path"], finished.get("export_v2"), policy=manifest.get("export_policy"))
    if proof and (finished["manifest"] != digest(manifest) or finished["raw"] != raw):
        raise ValueError("Image export differs from its fitted checkpoint")
    reservation = run.root / "qualification-selection.json"
    binding = dict(run=digest(run.identity), raw=raw, teachers=digest(teachers), updates=UPDATES)
    legacy_alpha, legacy = _legacy_panels(run, raw)
    selection = _reserve_selection(run, raw, reader, reservation, binding, legacy_alpha, advisory_final)
    selection_id = digest(dict(binding=binding, selection=selection))
    alpha = selection["alpha"]
    panel = selection["panel"]
    off = {key: panel["off"][key] for key in panel["order"]}
    on = {key: panel["on"][key] for key in panel["order"]}
    result = dict(
        vibe=run.vibe,
        teachers=len(teachers["kept"]),
        updates=UPDATES,
        raw=raw,
        alpha=alpha,
        search=selection["search"],
    )
    statuses = []
    review = None
    if advisory_final:
        review = result["final_review"] = dict(search=image_grade("pass", selection["search"]["score"]))
    for split in HELD_OUT:
        try:
            measured, originals, edited = _qualify_panel(
                run, reader, split, raw, selection, selection_id, legacy.get(split)
            )
        except (_UnmeasuredBaseline, _NoNeutralBaseline) as error:
            if not advisory_final:
                raise
            # Keep the bound attempts on disk for a later retry. No made-up pairs.
            measured = dict(status="unmeasured", score=None, rows={}, structure={}, reason=str(error))
            originals, edited = {}, {}
        if review is not None:
            review[split] = image_grade(measured["status"], measured["score"])
        elif measured["status"] != "pass" or measured["score"] is None or measured["score"] <= 0:
            raise ValueError(f"Image slider failed {split} qualification; see {split}.json")
        result[split] = measured
        statuses.extend(r["status"] for r in measured["structure"].values())
        if split == "ranking":
            off.update(originals)
            on.update(edited)
    result["structure_summary"] = {s: statuses.count(s) for s in ("pass", "fail", "unmeasured")}
    gains = selection.get("step_gains", [1.] * run.host.profile["steps"])
    if "schedule" in selection:
        result.update(schedule=selection["schedule"], step_gains=gains)
    dest = run.root / "slider"
    dest.mkdir(exist_ok=True)
    target = dest / output_name(run.vibe)
    # Stage the complete copies before replacing published files. A failed
    # write during a rerun must leave the preceding qualified export usable.
    with TemporaryDirectory(dir=dest, prefix=".export-") as directory:
        staging = Path(directory)
        for suffix in (".safetensors", ".engine.json", ".scoped.json"):
            shutil.copyfile(Path(raw["path"]).with_suffix(suffix), staging / target.with_suffix(suffix).name)
        if proof:
            shutil.copyfile(weight_export.sidecar(raw["path"]), weight_export.sidecar(staging / target.name))
            weight_export.verify(staging / target.name, proof, policy=manifest["export_policy"])
        sheet(
            [(c, off[c], on[c]) for c in off],
            staging / "samples.jpg",
            product=run.host.profile["product"],
            vibe=run.vibe,
            alpha=alpha,
        )
        for path in staging.iterdir():
            path.replace(dest / path.name)
    if proof:
        result["export_v2"] = weight_export.verify(target, proof, policy=manifest["export_policy"])
    write_json(
        dest / "use.json",
        dict(
            vibe=run.vibe,
            updates=UPDATES,
            alpha=alpha,
            raw_sha256=raw["sha256"],
            sampler=run.host.profile,
            schedule=selection.get("schedule", "constant"),
            step_strengths=[alpha * gain for gain in gains],
            # Searched serving alpha (particle_sliders.calibration). The exported
            # tensors are a byte copy of the RAW, so the record travels here.
            calibration=image_calibration(selection, review),
            **({"export_v2": proof} if proof else {}),
        ),
    )
    result.update(slider=pin(target), samples=dict(sheet=pin(dest / "samples.jpg"), off=off, on=on))
    write_json(run.root / ("result-measured.json" if measure else "result.json"), result)
    return result
