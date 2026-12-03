"""Anima's phrase-to-slider process on a product's bound native image sampler."""

import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageDraw, ImageFont

from . import digest, read_json, write_json
from .image_gallery import teacher_gallery
from .image_judge import Reader, read_candidates
from .image_run import pin
from .image_targets import capture
from .image_training import UPDATES, train
from .scene_grid import author_grid
from .teacher_admission import TeacherAdmission

MIN_TEACHERS = 16
LEGACY_ROUNDS = 4
PANEL_SEED_ATTEMPTS = 4


def collect(run):
    saved = run.root / "teachers.json"
    if saved.exists():
        result = read_json(saved)
        teacher_gallery(run.root, run.vibe, result["attempts"], result["kept"])
        return result
    progress = run.root / "teacher-progress.json"
    prior = read_json(progress) if progress.exists() else {}
    kept, record = prior.get("kept", {}), prior.get("attempts", [])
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
                                  admission=policy.state))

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
                new = author_grid(run.root, run.vibe, run.identity["writer"], run.provider,
                                  groups={"teaching": anchors}, previous=history, seed=80000 + start)["teaching"]
                extras.extend(new)
                write_json(authored, extras)
                pending = [(scene, 0) for scene in new]
            jobs = []
            for scene, attempt in pending[:policy.remaining]:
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
    write_json(saved, result)
    return result


def named_images(run, cases, alpha=0.0, raw=None):
    return {c: run.image(v["prompt"], v["seed"], strength=alpha, raw=raw) for c, v in cases.items()}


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
    draw.text((8, 8), f"{product} | {vibe} | strength {alpha:g}", fill="white", font=font)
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


def panel_cases(run, reader, split):
    cases, off, baselines = {}, {}, {}
    for scene in run.grid[split]:
        for attempt in range(PANEL_SEED_ATTEMPTS):
            seed = scene["seed"] + 104729 * attempt
            ref = run.image(scene["neutral"], seed)
            baseline = reader.single(ref)
            if baseline["structure"]["status"] == "unmeasured" or (
                baseline["structure"]["status"] == "pass" and None in (baseline["effect"], baseline["broken"])
            ):
                raise RuntimeError(
                    f"Unmeasured {split} baseline for {scene['id']}; resume to retry its saved image"
                )
            if (
                baseline["structure"]["status"] == "pass"
                and baseline["effect"] is not None
                and baseline["effect"] <= 0.5
                and baseline["broken"] is not None
                and baseline["broken"] < 0.5
            ):
                key = scene["id"]
                cases[key] = dict(prompt=scene["neutral"], seed=seed)
                off[key], baselines[key] = ref, baseline
                break
        else:
            raise ValueError(f"No intact, vibe-neutral baseline for {split} scene {scene['id']}")
    return cases, off, baselines


def search(run, reader, raw, cases, off, baselines):
    def trial(alpha):
        binding = dict(raw=raw["sha256"], alpha=alpha, cases=cases, baselines=baselines)
        path = run.root / "search" / (digest(binding) + ".json")
        if path.exists():
            cached = read_json(path)
            if cached["binding"] != binding:
                raise ValueError("alpha trial belongs to a different RAW or panel")
            if cached["status"] != "unmeasured":
                return cached["score"] if cached["status"] == "pass" else None
        on = named_images(run, cases, alpha, raw["sha256"])
        result = reader.panel(off, on, baselines)
        write_json(path, dict(binding=binding, **result))
        return result["score"] if result["status"] == "pass" else None

    scores = {a: trial(a) for a in (1 / 32, 0.125, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)}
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
    if not passing:
        raise ValueError("No intact strength improved on its measured OFF images")
    return max(passing, key=lambda a: (scores[a], -a)), list(scores.items())


def finish(run, *, measure=True):
    teachers = collect(run)
    shards = [capture(run, s) for _, s in sorted(teachers["kept"].items())]
    write_json(run.root / "targets" / "index.json", dict(teachers=digest(teachers), shards=shards))
    reader = Reader(run.root, run.vibe, run.provider)
    raw = train(run, shards, reader)
    torch.cuda.empty_cache()
    run.host.attach(raw["path"])
    try:
        return evaluate(run, raw, teachers, reader, measure)
    finally:
        run.host.runtime.mixer.close()


def evaluate(run, raw, teachers, reader, measure):
    cases, off, baselines = panel_cases(run, reader, "search")
    alpha, trials = search(run, reader, raw, cases, off, baselines)
    on = named_images(run, cases, alpha, raw["sha256"])
    result = dict(
        vibe=run.vibe,
        teachers=len(teachers["kept"]),
        updates=UPDATES,
        raw=raw,
        alpha=alpha,
        search=dict(trials=trials, score=dict(trials)[alpha]),
    )
    statuses = []
    for split in ("ranking", "confirmation"):
        panel, originals, readings = panel_cases(run, reader, split)
        edited = named_images(run, panel, alpha, raw["sha256"])
        measured = reader.panel(originals, edited, readings)
        measured["structure"] = {c: r["structure"] for c, r in measured["rows"].items()}
        write_json(run.root / (split + ".json"), measured)
        if measured["status"] != "pass" or measured["score"] <= 0:
            raise ValueError(f"Image slider failed {split} qualification; see {split}.json")
        result[split] = measured
        statuses.extend(r["status"] for r in measured["structure"].values())
        if split == "ranking":
            off.update(originals)
            on.update(edited)
    result["structure_summary"] = {s: statuses.count(s) for s in ("pass", "fail", "unmeasured")}
    dest = run.root / "slider"
    dest.mkdir(exist_ok=True)
    slug = re.sub(r"[^\w-]+", "-", run.vibe).strip("-") or "slider"
    target = dest / (slug + ".safetensors")
    # Stage the complete copies before replacing published files. A failed
    # write during a rerun must leave the preceding qualified export usable.
    with TemporaryDirectory(dir=dest, prefix=".export-") as directory:
        staging = Path(directory)
        for suffix in (".safetensors", ".engine.json", ".scoped.json"):
            shutil.copyfile(Path(raw["path"]).with_suffix(suffix), staging / target.with_suffix(suffix).name)
        sheet(
            [(c, off[c], on[c]) for c in off],
            staging / "samples.jpg",
            product=run.host.profile["product"],
            vibe=run.vibe,
            alpha=alpha,
        )
        for path in staging.iterdir():
            path.replace(dest / path.name)
    write_json(
        dest / "use.json",
        dict(
            vibe=run.vibe,
            updates=UPDATES,
            alpha=alpha,
            raw_sha256=raw["sha256"],
            sampler=run.host.profile,
            step_strengths=[alpha] * run.host.profile["steps"],
        ),
    )
    result.update(slider=pin(target), samples=dict(sheet=pin(dest / "samples.jpg"), off=off, on=on))
    write_json(run.root / ("result-measured.json" if measure else "result.json"), result)
    return result
