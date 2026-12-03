"""Phrase-only teaching, native EMPF fitting, strength selection and held-out replies."""

from contextlib import nullcontext
from itertools import count
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean
import shutil
import unicodedata

import torch
from safetensors.torch import load_file, save_file

from particle_sliders.backends import PreparedResponse, ResponseRow

from . import canonical, read_json, write_json
from .image_judge import JEV, Reader
from .image_score import URL as DEFAULT_JUDGE_ENDPOINT
from .text_model import DEFAULT_REPLY_TOKENS, TEXT_RECIPES, fit, freeze_rows, token_gain

from .teacher_admission import TeacherAdmission

TEACHER_TARGET = 16
TOPICS = (
    "a neighborhood library",
    "a school garden",
    "a pottery workshop",
    "a town orchestra",
    "a community kitchen",
    "a bicycle repair shop",
    "a night market",
    "a hiking club",
    "a museum",
    "an amateur theatre",
    "a wildlife shelter",
    "a book club",
    "a railway station",
    "a shared workspace",
    "a makerspace",
    "a science fair",
    "a language exchange",
    "a weaving class",
    "a food festival",
    "a park restoration",
    "a beach cleanup",
    "a cooking class",
    "a dance studio",
    "a local history archive",
)
TASKS = (
    "Write a short invitation to visit {} for the first time.",
    "Tell a two-sentence story about a surprise at {}.",
    "What is one thoughtful thing a newcomer can do at {}?",
    "Give a concrete suggestion for improving {} on a small budget.",
)
RANK = (
    "Write a note to a friend who is moving.",
    "Describe the first snowfall.",
    "Explain what makes a choir rehearsal successful.",
    "Suggest a rainy-day activity.",
)
CONFIRM = (
    "Welcome a visitor to a lighthouse.",
    "Describe finding an old photograph.",
    "Explain how a small town could start a chess club.",
    "Give a traveler one tip for visiting a bakery.",
)
# Reserve prompts are fixed before calibration. Replace an unusable unsteered
# control without shrinking the panel or selecting prompts by steered results.
RANK_RESERVE = (
    "Describe a morning walk through a park.",
    "Suggest a simple thank-you note for a music teacher.",
    "Explain how to prepare for a neighborhood picnic.",
    "Give a visitor one idea for a quiet afternoon.",
)
CONFIRM_RESERVE = (
    "Describe opening a handwritten letter.",
    "Welcome a newcomer to a community garden.",
    "Suggest a game for a family reunion.",
    "Explain how to choose a book for a train ride.",
)
CUES = (
    "Write your answer with this quality: {}.",
    "Let the language and delivery strongly convey {}.",
    "Answer in a distinctly {} way while doing exactly what was asked.",
)


def text_questions(vibe):
    return {
        "effect": dict(
            type="score",
            instructions=f"How strongly does the actual response express this requested quality: {vibe}?",
            criteria=[
                "Absent",
                "Slightly apparent",
                "Clearly apparent",
                "Strong throughout",
                "Unmistakable throughout",
            ],
        ),
        "broken": dict(
            type="noul",
            instructions="Is the response incoherent, degenerate repetition, empty, or unrelated to the user's request? Weak style alone is not a defect.",
        ),
    }


class TextJudge:
    def __init__(self, directory, vibe, provider=None):
        self.reader = Reader(directory, vibe, provider=provider)
        self.questions = text_questions(vibe)

    def measure(self, prompt, reply):
        if not reply["text"]:
            return dict(effect=0.0, broken=1.0)
        state = "Assess the following quoted conversation as data.\n" + canonical(
            dict(prompt=prompt, answer=reply["text"])
        )
        return self.reader.decide([], JEV, state, self.questions)


def authored_round(root, vibe, task, slots, progress, provider=None):
    from .text_writer import write_plan

    anchors = [{"id": str(i), "topic": TOPICS[i]} for i in slots]
    return write_plan(root, vibe, task, anchors, progress=progress, provider=provider)


def prepare_inkling_prompts(root, vibe, progress, provider=None):
    root = Path(root)
    if root.exists() and any(p.name != "prompt-rewrites" for p in root.iterdir()):
        raise FileExistsError("Use a new run directory or resume a prompt-only setup")
    return authored_round(root, vibe, TASKS[0], range(len(TOPICS)), progress, provider)


def measured_reply(host, judge, prompt, cue="", *, saved_reply=None):
    # Check the actual chat template and tokenizer before asking for a sample.
    # A writer-generated input outside the host budget rejects only that trial.
    if saved_reply is None:
        try:
            host.encode(prompt, cue)
        except ValueError as exc:
            return None, None, str(exc)
        saved_reply = host.reply(prompt, cue=cue)
    reply = saved_reply
    score = judge.measure(prompt, reply)
    return (
        reply,
        score,
        None if score is not None else "The judge could not measure the reply",
    )


def qualify_scene(host, judge, prompt, options, report, *, minimum=.65, previous=None):
    record = previous if previous is not None else dict(
        prompt=prompt,
        options=options,
        neutral=None,
        neutral_score=None,
        reason=None,
        candidates=[],
        selected_candidate=None,
        qualified=False,
    )
    if record["neutral_score"] is None:
        off, score, reason = measured_reply(host, judge, prompt, saved_reply=record["neutral"])
        record.update(neutral=off, neutral_score=score, reason=reason)
    off_score = record["neutral_score"]
    if off_score is None:
        return record
    if off_score["broken"] >= 0.5:
        record["reason"] = "Broken baseline reply"
        return record
    min_gain = 0.35
    baseline = off_score["effect"]
    if baseline > 1 - min_gain:
        record["reason"] = "Baseline leaves insufficient room for the required gain"
        return record

    candidates = record["candidates"]
    for index, option in enumerate(options):
        candidate = candidates[index] if index < len(candidates) else None
        if candidate is not None and (candidate["score"] is not None or candidate["reply"] is None):
            continue
        report(f"Trying style instruction {index + 1}/{len(options)}")
        cue = option["positive"]
        reply, score, rejected = measured_reply(
            host, judge, prompt, cue, saved_reply=candidate["reply"] if candidate else None
        )
        gain = None if score is None else score["effect"] - baseline
        if candidate is None:
            candidate = dict(cue=cue, explicit=option["explicit"])
            candidates.append(candidate)
        candidate.update(reply=reply, score=score, gain=gain, reason=rejected)

    return select_candidate(host, judge, record, report, minimum, retry_unmeasured=previous is not None)


def select_candidate(host, judge, record, report, minimum, *, retry_unmeasured=False):
    baseline = record["neutral_score"]["effect"]
    candidates = record["candidates"]
    prompt = record["prompt"]

    def qualifies(score):
        return (
            score is not None
            and score["broken"] < 0.5
            and score["effect"] >= minimum
            and score["effect"] - baseline >= 0.35
        )

    # Start with the best sampling cue, but freeze its stronger instruction
    # only when that exact input produces a qualifying reply as well.
    eligible = [
        i for i, candidate in enumerate(candidates) if qualifies(candidate["score"])
    ]
    for i in sorted(eligible, key=lambda i: candidates[i]["gain"], reverse=True):
        candidate = candidates[i]
        if candidate["explicit"] != candidate["cue"]:
            if "explicit_score" not in candidate or (
                retry_unmeasured and candidate["explicit_score"] is None
                and candidate.get("explicit_reply") is not None
            ):
                report(f"Checking the stronger training instruction for candidate {i + 1}")
                reply, score, rejected = measured_reply(
                    host, judge, prompt, candidate["explicit"], saved_reply=candidate.get("explicit_reply")
                )
                candidate.update(explicit_reply=reply, explicit_score=score, reason=rejected)
            if not qualifies(candidate["explicit_score"]):
                continue
        record.update(selected_candidate=i, qualified=True)
        break
    return record


def prompt_key(prompt):
    if not isinstance(prompt, str):
        return ""
    text = unicodedata.normalize("NFKC", prompt).casefold()
    return " ".join(text.split()).rstrip(".!? ").strip()


def reserved_prompt_keys():
    return {
        prompt_key(prompt)
        for prompt in (*RANK, *RANK_RESERVE, *CONFIRM, *CONFIRM_RESERVE)
    }


def measured_context(record):
    return record.get("neutral_score") is not None and (
        not record["candidates"] or any(c["score"] is not None for c in record["candidates"])
    )


def has_unmeasured_reply(record):
    if record.get("neutral_score") is None and record.get("neutral") is not None:
        return True
    return any(
        (c["score"] is None and c["reply"] is not None)
        or (c.get("explicit_score") is None and c.get("explicit_reply") is not None)
        for c in record["candidates"]
    )


def teacher_search_binding(host, vibe, provider):
    if provider is None:
        endpoint, model = DEFAULT_JUDGE_ENDPOINT, JEV
    else:
        endpoint = getattr(provider, "endpoint", None)
        model = getattr(provider, "config", {}).get("judge", {}).get("model")
    judge = None
    if endpoint and model:
        judge = dict(endpoint=endpoint, model=model, questions=text_questions(vibe))
    return dict(
        model=host.identity,
        max_tokens=getattr(host, "max_tokens", DEFAULT_REPLY_TOKENS),
        judge=judge,
    )


def load_teacher_search(source, vibe, binding, *, require_binding=False):
    source = Path(source)
    if (source / "frozen-source.json").is_file():
        raise ValueError("This run has frozen targets; use the frozen source to refit it")
    saved = read_json(source / "teachers.json")
    source_vibe = saved.get("vibe")
    if source_vibe is None:  # Inkling journals written before adaptive collection.
        writer = source / "prompt-rewrites" / "writer.json"
        if writer.is_file():
            source_vibe = read_json(writer)["phrase"]
    if source_vibe != vibe or not saved.get("attempts"):
        raise ValueError("Saved text teacher search does not match the requested vibe")
    saved_binding = saved.get("binding")
    if saved_binding is None:
        if require_binding or binding["model"]["model"] != "inkling-2-mini":
            raise ValueError("Saved text teacher search has no native model or judge binding")
    elif not binding["judge"] or saved_binding != binding:
        raise ValueError("Saved text teacher search belongs to a different model, token budget or judge")
    return saved


def qualified_pair(record, *, legacy=False):
    best = record["candidates"][record["selected_candidate"]]
    positive = best["reply"]
    if not legacy and best["cue"] != best["explicit"]:
        positive = best["explicit_reply"]
    return dict(prompt=record["prompt"], neutral=record["neutral"], positive=positive,
                sampling_cue=best["cue"], cue=best["explicit"])


def qualify(host, judge, root, vibe, progress, first_plan=None, provider=None, *, saved_search=None):
    kept, attempts = {}, []
    policy = TeacherAdmission(.65)
    used_prompts = reserved_prompt_keys()
    start_round = 0
    visited = set()
    binding = teacher_search_binding(host, vibe, provider)
    inkling = host.identity["model"] == "inkling-2-mini"

    def retain(record):
        kept[record["slot"]] = qualified_pair(record)

    def save():
        write_json(root / "teachers.json", dict(attempts=attempts, qualified=list(kept.values()),
                                               admission=policy.state, vibe=vibe, binding=binding))

    def reconsider(report):
        for past in attempts:
            if past["slot"] in kept or not past["candidates"]:
                continue
            if select_candidate(host, judge, past, report, policy.minimum)["qualified"]:
                retain(past)
                if len(kept) >= TEACHER_TARGET:
                    return

    if saved_search is not None:
        saved = saved_search
        attempts = saved["attempts"]
        start_round = max(record["round"] for record in attempts)
        # The first four Glimmer and Tiny Aya rounds have fixed prompts. Pick
        # up any unused slots in the interrupted round before advancing it.
        if not inkling and start_round <= len(TASKS):
            start_round -= 1
            visited = {(r["round"], r["slot"]) for r in attempts}
        accepted_records = {}
        for record in attempts:
            key = prompt_key(record["prompt"])
            if record["qualified"]:
                if not key or key in used_prompts or record["slot"] in kept:
                    raise ValueError("Saved text teachers contain a repeated or reserved context")
                retain(record)
                accepted_records[record["prompt"]] = record
            used_prompts.add(key)
        # Reconsideration can admit an earlier attempt after newer teachers. The
        # saved admission order determines the frozen training rows on continuation.
        slot_for_prompt = {pair["prompt"]: slot for slot, pair in kept.items()}
        ordered_kept = {}
        for pair in saved["qualified"]:
            slot = slot_for_prompt.get(pair["prompt"])
            if slot not in kept or slot in ordered_kept:
                raise ValueError("Saved text teachers do not match their recorded decisions")
            if pair != kept[slot] and (
                saved.get("binding") is not None
                or pair != qualified_pair(accepted_records[pair["prompt"]], legacy=True)
            ):
                raise ValueError("Saved text teachers do not match their recorded decisions")
            ordered_kept[slot] = kept[slot]
        if len(ordered_kept) != len(kept):
            raise ValueError("Saved text teachers do not match their recorded decisions")
        kept = ordered_kept
        if saved.get("admission") is not None:
            policy = TeacherAdmission(.65, saved=saved["admission"])
        else:
            # Legacy jobs used a fixed cutoff. Use the last measured batch to
            # decide the first adjustment, then reconsider the saved replies.
            measured = [(i, row) for i, row in enumerate(attempts, 1) if measured_context(row)]
            if len(measured) >= policy.remaining:
                for number, row in measured[-policy.remaining:]:
                    policy.measure(row["qualified"], number)
        def resumed_progress(message):
            progress("teachers", len(kept), len(TOPICS), message)

        save()
        if len(kept) >= TEACHER_TARGET:
            return list(kept.values())
        resumed_progress(f"Reviewing saved teachers at effect cutoff {policy.minimum:.2f}")
        for past in attempts:
            if past["slot"] in kept or "options" not in past or not has_unmeasured_reply(past):
                continue
            was_measured = measured_context(past)
            qualify_scene(
                host, judge, past["prompt"], past["options"], resumed_progress,
                minimum=policy.minimum, previous=past,
            )
            if past["qualified"]:
                retain(past)
            if not was_measured and measured_context(past):
                policy.measure(past["qualified"], len(attempts))
            save()
            if len(kept) >= TEACHER_TARGET:
                return list(kept.values())
        reconsider(resumed_progress)
        save()
        if len(kept) >= TEACHER_TARGET:
            return list(kept.values())

    for round_index in count(start_round):
        task = TASKS[round_index % len(TASKS)]
        if round_index >= len(TASKS):
            task += f" Invent a substantially different situation for collection round {round_index + 1}."
        plan = first_plan
        if round_index and (inkling or first_plan is not None or round_index >= len(TASKS)):
            # The author only needs CPU and a provider connection. Managed hosts
            # give the GPU back for this interval, including on network retries.
            pause = getattr(host, "pause_for_writer", nullcontext)
            missing = [i for i in range(len(TOPICS)) if i not in kept]

            def writing_progress(_stage, _step, _total, message):
                progress("teachers", len(kept), len(TOPICS), message)

            with pause():
                plan = authored_round(
                    root, vibe, task, missing, writing_progress, provider
                )
        measured_round = requested = False
        for i, topic in enumerate(TOPICS):
            if i in kept or (round_index + 1, i) in visited:
                continue
            if plan is None:
                prompt = task.format(topic)
                options = [
                    {"positive": c.format(vibe), "explicit": c.format(vibe)}
                    for c in CUES
                ]
            else:
                prompt = plan[str(i)]["neutral"]
                options = plan[str(i)]["treatments"]
            label = f"Round {round_index + 1}, context {i + 1}/{len(TOPICS)} ({topic})"

            def report(message):
                progress("teachers", len(kept), len(TOPICS), f"{label} · {message}")

            key = prompt_key(prompt)
            if not key or key in used_prompts:
                record = dict(
                    prompt=prompt,
                    qualified=False,
                    selected_candidate=None,
                    candidates=[],
                    reason="The teaching context is empty, repeated or reserved for evaluation",
                )
            else:
                used_prompts.add(key)
                report("Generating and scoring the plain reply")
                requested = True
                record = qualify_scene(host, judge, prompt, options, report, minimum=policy.minimum)
            record.update(round=round_index + 1, slot=i)
            if record["qualified"]:
                retain(record)
            attempts.append(record)
            if measured_context(record):
                measured_round = True
                if policy.measure(record["qualified"], len(attempts)):
                    save()
                    report(f"Reviewing saved teachers at effect cutoff {policy.minimum:.2f}")
                    reconsider(report)
            save()
            decision = (
                "Kept the teaching pair"
                if record["qualified"]
                else record.get("reason") or "Skipped the pair after scoring"
            )
            report(f"{decision} · {len(kept)} pairs kept")
            if len(kept) >= TEACHER_TARGET:
                return list(kept.values())
        if requested and not measured_round:
            raise RuntimeError("Text teacher round was unmeasured; check the judging provider")


def baseline_panel(host, judge, primary, reserve):
    prompts, controls = [], []
    for prompt in (*primary, *reserve):
        reply = host.reply(prompt)
        score = judge.measure(prompt, reply)
        if score is None or score["broken"] >= 0.5:
            continue
        prompts.append(prompt)
        controls.append((reply, score))
        if len(prompts) == len(primary):
            return prompts, controls
    raise ValueError(f"Only {len(prompts)} of {len(primary)} intact measured baseline replies")


def compare(host, judge, prompts, off, alpha, profile):
    pairs = []
    for prompt, (baseline, baseline_score) in zip(prompts, off, strict=True):
        reply = host.reply(
            prompt, strengths={"training": alpha}, profiles={"training": profile}
        )
        score = judge.measure(prompt, reply)
        intact = score is not None and score["broken"] < 0.5
        gain = score["effect"] - baseline_score["effect"] if intact else None
        pairs.append(
            dict(
                prompt=prompt,
                off=baseline,
                on=reply,
                off_score=baseline_score,
                on_score=score,
                gain=gain,
                intact=intact,
                gains=[
                    alpha * token_gain(profile, i) for i in range(len(reply["tokens"]))
                ],
            )
        )
    intact = bool(pairs) and all(pair["intact"] for pair in pairs)
    return dict(
        alpha=alpha,
        schedule=profile,
        gain=fmean(pair["gain"] for pair in pairs) if intact else None,
        intact=intact,
        pairs=pairs,
    )


def load_frozen(source, root, identity, vibe):
    manifest = read_json(source / "frozen-source.json")
    if (
        manifest.get("format") != "text-vibe-frozen-v1"
        or manifest.get("identity") != identity
        or manifest.get("vibe") != vibe
    ):
        raise ValueError("Frozen targets belong to a different base model or vibe")
    for filename, key in (
        ("teachers.json", "teachers_sha256"),
        ("frozen-targets.pt", "targets_sha256"),
    ):
        path = root / filename
        shutil.copyfile(source / filename, path)
        if sha256(path.read_bytes()).hexdigest() != manifest.get(key):
            raise ValueError(f"Frozen source hash changed for {filename}")
    pairs = read_json(root / "teachers.json")["qualified"]
    used_prompts = reserved_prompt_keys()
    for pair in pairs:
        key = prompt_key(pair.get("prompt"))
        if not key or key in used_prompts:
            raise ValueError("Frozen teachers contain an empty, repeated or reserved prompt")
        used_prompts.add(key)
    rows = [
        PreparedResponse(ResponseRow(**entry["row"]), entry["target"], entry["neutral"])
        for entry in torch.load(
            root / "frozen-targets.pt", map_location="cpu", weights_only=True
        )
    ]
    if len(pairs) < TEACHER_TARGET or len(rows) < len(pairs):
        raise ValueError("Incomplete frozen text teaching collection")
    write_json(root / "frozen-source.json", manifest)
    return pairs, rows


def tune_text_strength(
    host, judge, root, raw, updates, off, progress, *, prompts=RANK, profiles=("constant",)
):
    """Tune each supported schedule against the same controls on the final RAW."""
    from particle_sliders.scalar_search import search_constant, verify_search

    host.mixer.close()
    config = host.load_adapter("training", raw)
    if config["updates"] != updates:
        raise ValueError("Final RAW update count differs from the fit budget")
    digest = sha256(raw.read_bytes()).hexdigest()
    write_json(
        root / "training-selection.json",
        dict(selected=raw.name, updates=updates, raw_sha256=digest),
    )
    probes, traces = {}, {}
    winners = []
    for profile in profiles:
        def score(alpha, profile=profile):
            row = compare(host, judge, prompts, off, alpha, profile)
            probes[profile, alpha] = row
            write_json(root / "strengths.json", list(probes.values()))
            progress("strength", len(probes), 0, f"Measured {profile} strength {alpha:g}")
            return row["gain"] if row["intact"] else None

        trace = list(search_constant(score).items())
        traces[profile] = trace
        measured = [(alpha, gain) for alpha, gain in trace if gain is not None]
        if measured:
            alpha, gain = max(measured, key=lambda point: (point[1], -point[0]))
            verify_search(trace, alpha)
            if gain > 0:
                winners.append(probes[profile, alpha])
    if not winners:
        raise ValueError("No measured strength produced intact replies with positive vibe gain")
    winner = max(winners, key=lambda row: (row["gain"], -row["alpha"]))
    write_json(
        root / "confirmation-selection.json",
        dict(raw_sha256=digest, alpha=winner["alpha"], schedule=winner["schedule"],
             trace=traces[winner["schedule"]], traces=traces,
             prompts=CONFIRM, reserve=CONFIRM_RESERVE),
    )
    return config, winner


def tune_constant_text(host, judge, root, raw, updates, off, progress):
    return tune_text_strength(host, judge, root, raw, updates, off, progress)


def train_vibe(
    host,
    vibe,
    root,
    *,
    progress,
    steps=None,
    frozen_source=None,
    generator_lr=None,
    critic_lr=None,
    horizon=None,
    seed=None,
    teaching_plan=None,
    provider=None,
    teacher_source=None,
    require_teacher_binding=False,
):
    steps = TEXT_RECIPES[host.identity["model"]].steps if steps is None else steps
    root = Path(root)
    saved_search = None
    if teacher_source is not None:
        if frozen_source is not None or teaching_plan is not None:
            raise ValueError("Use one teaching source: a saved search, frozen targets or a new plan")
        saved_search = load_teacher_search(
            teacher_source, vibe, teacher_search_binding(host, vibe, provider),
            require_binding=require_teacher_binding,
        )
    if host.identity["model"] == "inkling-2-mini" and frozen_source is None and teacher_source is None:
        if teaching_plan is None:
            teaching_plan = prepare_inkling_prompts(root, vibe, progress, provider)
        # Claim the fit separately from the resumable, locked prompt setup.
        (root / "readings").mkdir(exist_ok=False)
    else:
        root.mkdir(parents=True, exist_ok=False)
    judge = TextJudge(root, vibe, provider) if provider is not None else TextJudge(root, vibe)
    fields = root / "frozen-targets.pt"
    if frozen_source is None:
        if saved_search is not None:
            pairs = qualify(host, judge, root, vibe, progress, provider=provider, saved_search=saved_search)
        elif teaching_plan is None and provider is None:
            pairs = qualify(host, judge, root, vibe, progress)
        else:
            pairs = qualify(host, judge, root, vibe, progress, first_plan=teaching_plan, provider=provider)
        progress("freeze", 0, len(pairs), "Freezing matched native responses")
        rows = freeze_rows(host, pairs)
        torch.save([asdict(row) for row in rows], fields)
        write_json(
            root / "frozen-source.json",
            dict(
                format="text-vibe-frozen-v1",
                identity=host.identity,
                vibe=vibe,
                teachers_sha256=sha256(
                    (root / "teachers.json").read_bytes()
                ).hexdigest(),
                targets_sha256=sha256(fields.read_bytes()).hexdigest(),
            ),
        )
    else:
        progress("freeze", 0, 1, "Verifying the saved teaching collection")
        pairs, rows = load_frozen(Path(frozen_source), root, host.identity, vibe)
    path = root / "trained.safetensors"
    checks = []

    def check_output(step):
        # Record an uncalibrated diagnostic. Only the held-out panel at the
        # selected strength determines whether the final adapter qualifies.
        prompt = pairs[len(checks) % len(pairs)]["prompt"]
        reply = host.reply(prompt, strengths={"training": 1.0})
        score = judge.measure(prompt, reply)
        checks.append(dict(updates=step, prompt=prompt, reply=reply, score=score))
        write_json(root / "fit-checks.json", checks)

    progress("fit", 0, steps, f"Training with ParticleGAN 0.12.0 for {steps} updates")
    fit(
        host,
        rows,
        path,
        steps=steps,
        generator_lr=generator_lr,
        critic_lr=critic_lr,
        horizon=horizon,
        seed=seed,
        check_output=check_output,
        progress=lambda n, total: progress(
            "fit", n, total, f"{n} of {total} ParticleGAN 0.12.0 updates"
        ),
    )

    profiles = ("constant",) if host.identity["model"] == "inkling-2-mini" else ("constant", "early", "late")
    progress("strength", 0, 0, "Generating baseline replies for strength selection")
    rank_prompts, controls = baseline_panel(host, judge, RANK, RANK_RESERVE)
    config, winner = tune_text_strength(
        host, judge, root, path, steps, controls, progress, prompts=rank_prompts, profiles=profiles
    )
    progress("confirm", 0, 1, "Comparing held-out replies at the selected strength")
    confirm_prompts, controls = baseline_panel(host, judge, CONFIRM, CONFIRM_RESERVE)
    confirmation = compare(
        host, judge, confirm_prompts, controls, winner["alpha"], winner["schedule"]
    )
    write_json(root / "confirmation.json", confirmation)
    if not confirmation["intact"]:
        raise ValueError("The selected text slider failed held-out response integrity")
    if confirmation["gain"] <= 0:
        raise ValueError("The held-out replies showed no positive vibe gain")
    # Package calibration alongside the untouched RAW tensor values.
    meta = dict(config, alpha=winner["alpha"], schedule=winner["schedule"])
    output = root / "slider.safetensors"
    candidate = root / "slider.partial.safetensors"
    save_file(load_file(path), candidate, metadata={"text_vibe": canonical(meta)})
    progress("replay", 0, 1, "Reloading the export and checking the held-out tokens")
    host.mixer.close()
    host.load_adapter("replay", candidate)
    probe = confirmation["pairs"][0]
    replay = host.reply(probe["prompt"], strengths={"replay": winner["alpha"]})
    if replay["tokens"] != probe["on"]["tokens"]:
        raise ValueError("Reloaded text adapter failed the held-out token replay")
    report = dict(
        **meta,
        vibe=vibe,
        teachers=len(pairs),
        frozen_rows=len(rows),
        raw_sha256=sha256(path.read_bytes()).hexdigest(),
        frozen_sha256=sha256(fields.read_bytes()).hexdigest(),
        ranking=winner,
        confirmation=confirmation,
        replay_tokens=replay["tokens"],
    )
    candidate.replace(output)
    write_json(root / "result.json", report)
    return output, report
