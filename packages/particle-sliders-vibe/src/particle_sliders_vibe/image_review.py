"""Apply paired review to the native image collector's measured attempts."""

from . import digest, read_json
from .image_judge import JEV, raw_image
from .teacher_review import POLICY, Pair, review_pairs


def verify_policy(run):
    policy = getattr(run, "identity", {}).get("teacher_review")
    if policy not in (None, POLICY) or (
        not policy and (run.root / "teacher-review.json").exists()
    ):
        raise ValueError("Unknown or changed image teacher review policy")
    return policy


def option_evidence(scene, candidates, judged):
    """Remember measured siblings even if a third option lacks an answer."""
    # read_candidates only writes a judgment file for complete attempts.
    return {
        "binding": digest([scene, candidates, judged]),
        "partial": judged if judged["unmeasured"] else None,
    }


def _eligible_options(candidates, judged):
    eligible = []
    before = judged["baseline"]
    if judged["candidates"] != digest(candidates):
        raise ValueError("Mismatched image teacher candidates")
    for index, item in enumerate(judged["options"]):
        reading = item["reading"]
        if (
            before["structure"]["status"] != "pass"
            or reading["status"] != "pass"
            or reading["structure"]["status"] != "pass"
        ):
            continue
        original, effect = reading["original"], reading["effect"]
        quality, case = reading["quality"], reading["case"]
        if (
            not all(
                type(v) in (int, float) and 0 <= v <= 1
                for v in (
                    original,
                    effect,
                    quality,
                    case,
                    reading["broken"],
                    before["broken"],
                )
            )
            or original != before["effect"]
            or reading["off_broken"] != before["broken"]
            or before["broken"] >= 0.5
            or reading["broken"] > 0.5
            or case != (effect - original) * quality
            or original > 0.5
            or effect <= original
            or quality < 0.5
            or case <= 0
        ):
            continue
        option = candidates["options"][index]
        if (
            any(item[k] != v for k, v in option.items())
            or reading["off"] != candidates["neutral"]
            or reading["on"] != option["image"]
        ):
            raise ValueError("Mismatched image teacher reading")
        eligible.append({"index": index, "case": case, "effect": effect})
    return eligible


def _candidates(run, attempts, *, replay):
    extra = run.root / "teacher-scenes.json"
    scenes = {
        s["id"]: s
        for s in [*run.grid["teaching"], *(read_json(extra) if extra.exists() else [])]
    }
    for i, row in enumerate(attempts):
        key, attempt = row["scene"], row["attempt"]
        scene = scenes[key]
        candidates = read_json(run.root / "candidates" / f"{key}-{attempt}.json")
        evidence = row["review_options"]
        judged = evidence["partial"]
        if judged is None:
            judged = read_json(run.root / "judgments" / f"{key}-{attempt}.json")
        if (
            option_evidence(scene, candidates, judged) != evidence
            or judged["unmeasured"] != row["unmeasured"]
            or candidates["scene"] != key
            or candidates["attempt"] != attempt
            or candidates["seed"] != row["seed"]
            or candidates["seed"] != scene["seed"] + 104729 * attempt
        ):
            raise ValueError("Image teacher candidates changed after measurement")
        original = row["initial_choice"] if replay else row["chosen"]
        eligible = _eligible_options(candidates, judged)
        if not eligible:
            if original is not None:
                raise ValueError("Ineligible original teacher")
            continue
        seed = candidates["seed"]
        off = candidates["neutral"]
        run.verify_render(off, run.image_request(scene["neutral"], seed))
        for measurement in eligible:
            index = measurement["index"]
            option = candidates["options"][index]
            if any(option[k] != v for k, v in scene["treatments"][index].items()):
                raise ValueError("Image teacher treatment changed")
            run.verify_render(
                option["image"], run.image_request(option["positive"], seed)
            )
            teacher = {
                "neutral": scene["neutral"],
                "positive": option["positive"],
                "explicit": option["explicit"],
                "seed": seed,
                "framing": scene["framing"],
                "case": measurement["case"],
                "neutral_image": off,
                "positive_image": option["image"],
            }
            kept = original == teacher["positive"]
            if kept and teacher != row["best_pair"]:
                raise ValueError("Admitted image teacher changed")
            yield Pair(i, index, key, measurement["effect"], kept, teacher)


def apply_review(run, result, *, reader, count):
    """Freeze a revised collection or verify its exact replay without any provider."""
    replay = reader is None
    attempts = result["attempts"]
    if result["vibe"] != run.vibe or replay != ("teacher_review" in result):
        raise ValueError("Image teacher review does not match this run")
    pairs = list(_candidates(run, attempts, replay=replay))
    initial = {p.scene: p.teacher for p in pairs if p.kept}
    if len(initial) != count or (not replay and initial != result["kept"]):
        raise ValueError("Image teacher review requires every admitted teacher")

    def judge(pair, state, questions):
        images = [
            raw_image(pair.teacher[k]) for k in ("neutral_image", "positive_image")
        ]
        values = reader.decide(images, JEV, state, questions)
        if values is None:
            raise RuntimeError(
                "Teacher review was unmeasured. Resume if your provider can retry, "
                "or use --finish-review-early to freeze only verified replacements."
            )
        return values["useful"]

    selected = review_pairs(
        run.root,
        vibe=run.vibe,
        pairs=pairs,
        judge=None if replay else judge,
        context={
            "spec": digest(run.identity),
            "evidence": [r["review_options"]["binding"] for r in attempts],
        },
        finish_early=run.finish_review_early and not replay,
    )
    kept = {p.scene: p.teacher for p in selected}
    chosen = {p.row: p.teacher["positive"] for p in selected}
    receipt = read_json(run.root / "teacher-review.json")
    summary = {
        "policy": POLICY,
        "sha256": receipt["sha256"],
        "checked": len(receipt["readings"]),
        "finished_early": receipt["finished_early"],
        "replaced": sum(not p.kept for p in selected),
    }
    if replay:
        if (
            summary != result["teacher_review"]
            or kept != result["kept"]
            or any(row["chosen"] != chosen.get(i) for i, row in enumerate(attempts))
        ):
            raise ValueError(
                "Recorded image teacher review differs from the selected pairs"
            )
        return

    result.update(kept=kept, teacher_review=summary)
    for i, row in enumerate(attempts):
        row.update(initial_choice=row["chosen"], chosen=chosen.get(i))
