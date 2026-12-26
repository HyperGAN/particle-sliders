"""Phrase-only teaching, native ParticleGAN fitting, strength selection and held-out replies."""

from contextlib import nullcontext
from functools import partial
from itertools import count
from importlib.metadata import version
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean
import fcntl
import shutil

import torch
from safetensors.torch import load_file, save_file

from particle_sliders.backends import PreparedResponse, ResponseRow

from . import canonical, digest, file_digest, read_json, weight_export, write_json
from .image_judge import JEV, Reader
from .image_score import URL as DEFAULT_JUDGE_ENDPOINT
from .text_backend import prompt_key, text_backend, writes_text_prompts
from .text_model import DEFAULT_REPLY_TOKENS, PROFILE, fit, freeze_rows, text_recipe, token_gain
from .text_replies import REPLY_LIMIT_ERROR, full_replies, require_complete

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
FULL_TASKS = (
    "Invite a newcomer to visit {} and tell them what they can expect.",
    "Tell a story about a surprise at {}.",
    "How can a newcomer contribute to {}?",
    "How could {} make the most of a limited budget?",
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
FULL_RANK = (
    "Explain how a small library could decide which services to offer after school.",
    "What should a first-time volunteer know before joining a community garden?",
    "How can a choir help new singers get comfortable before its first performance?",
    "Plan a rainy day for a family visiting a city they have never been to.",
)
FULL_RANK_RESERVE = (
    "Explain what to look for when choosing a beginner's bicycle.",
    "How can neighbors start a shared tool library?",
    "Describe how a small museum could make an exhibit easier to explore.",
    "What can a neighborhood café do to welcome people who are new to the area?",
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


def _select_completion(backend, vibe):
    if backend is None:
        return None
    select = getattr(backend, "select_completion", None)
    return select(vibe) if select else backend.completion


def completion_prompts(model, vibe=""):
    backend = text_backend(model) if model and model != "inkling-2-mini" else None
    return _select_completion(backend, vibe)


def _topics(completion):
    return completion.topics if completion and completion.topics else TOPICS


def text_questions(vibe, *, completion=False):
    questions = {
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
    if completion:
        questions["effect"]["instructions"] = (
            "The prompt is a text prefix. Score only the newly generated continuation in answer. "
            f"How strongly does that continuation express this quality: {vibe}?"
        )
        questions["broken"]["instructions"] = (
            "Does the continuation fail to follow the prefix, go off topic, repeat degenerately, "
            "or produce empty or incoherent text? A short, natural continuation is valid. "
            "Weak style alone is not a defect."
        )
    return questions


class TextJudge:
    def __init__(self, directory, vibe, provider=None, *, completion=False):
        self.reader = Reader(directory, vibe, provider=provider)
        self.completion = completion
        self.questions = text_questions(vibe, completion=completion)

    def measure(self, prompt, reply):
        # A raw continuation may simply run out of space without emitting a
        # passage boundary. Leave it unmeasured, including on the strength panel.
        if self.completion and reply.get("finish_reason") == "length":
            return None
        require_complete(reply)
        if not reply["text"]:
            return dict(effect=0.0, broken=1.0)
        state = "Assess the following quoted conversation as data.\n" + canonical(
            dict(prompt=prompt, answer=reply["text"])
        )
        return self.reader.decide([], JEV, state, self.questions)


def text_judge(model, directory, vibe, provider=None):
    if completion_prompts(model, vibe):
        return TextJudge(directory, vibe, provider, completion=True)
    return TextJudge(directory, vibe, provider) if provider is not None else TextJudge(directory, vibe)


def authored_round(root, vibe, task, slots, progress, provider=None, *, backend=None, complete_replies=False,
                   reuse_from=None):
    from .text_writer import write_plan

    completion = _select_completion(backend, vibe)
    topics = _topics(completion)
    anchors = [{"id": str(i), "topic": topics[i]} for i in slots]
    settings = {} if backend is None else dict(
        target=backend.writer_target, model_env=backend.writer_model_env,
    )
    if completion:
        settings["completion"] = True
        if completion.writer:
            settings["completion_writer"] = completion.writer
    if complete_replies:
        settings["complete_replies"] = True
    if reuse_from is not None:
        settings["reuse_from"] = reuse_from
    return write_plan(root, vibe, task, anchors, progress=progress, provider=provider, **settings)


def _prepare_prompts(root, vibe, progress, provider, author, complete_replies, completion=None):
    root = Path(root)
    if root.exists() and any(p.name != "prompt-rewrites" for p in root.iterdir()):
        raise FileExistsError("Use a new run directory or resume a prompt-only setup")
    tasks = completion.tasks if completion else (FULL_TASKS if complete_replies else TASKS)
    if complete_replies:
        author = partial(author, complete_replies=True)
    return author(root, vibe, tasks[0], range(len(_topics(completion))), progress, provider)


def prepare_inkling_prompts(root, vibe, progress, provider=None, *, complete_replies=False):
    return _prepare_prompts(root, vibe, progress, provider, authored_round, complete_replies)


def prepare_text_prompts(model, root, vibe, progress, provider=None, *, complete_replies=False):
    if model == "inkling-2-mini":
        return prepare_inkling_prompts(root, vibe, progress, provider, complete_replies=complete_replies)
    backend = text_backend(model)
    if backend is None:
        raise ValueError(f"No text prompt writer is installed for {model}")
    author = partial(authored_round, backend=backend)
    return _prepare_prompts(root, vibe, progress, provider, author, complete_replies, _select_completion(backend, vibe))


def _skip_capped_candidate(host, reply):
    """Opt in only for models that can replace a teaching candidate or a control."""
    return reply.get("finish_reason") == "length" and getattr(host, "skip_capped_candidates", False) is True


def _candidate_rejection(host, prompt, cue, reply):
    """Apply the same local checks to new samples and saved judge retries."""
    if _skip_capped_candidate(host, reply):
        return REPLY_LIMIT_ERROR
    # The judge cannot see hidden demonstrations, but the host can detect copies.
    check_teacher = getattr(host, "teacher_rejection", None) if cue else None
    return check_teacher(prompt, cue, reply) if check_teacher else None


def measured_reply(host, judge, prompt, cue="", *, saved_reply=None):
    # Check the backend's input format and tokenizer before requesting a sample.
    # A writer-generated input outside the host budget rejects only that trial.
    if saved_reply is None:
        try:
            host.encode(prompt, cue)
        except ValueError as exc:
            return None, None, str(exc)
        saved_reply = host.reply(prompt, cue=cue)
    reply = saved_reply
    reason = _candidate_rejection(host, prompt, cue, reply)
    if reason:
        return reply, None, reason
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


def reserved_prompt_keys(complete_replies=False, completion=None):
    if completion:
        return {
            prompt_key(prompt) for prompt in (
                *completion.ranking, *completion.rank_reserve, *completion.confirmation, *completion.confirm_reserve
            )
        }
    ranking = (*FULL_RANK, *FULL_RANK_RESERVE) if complete_replies else (*RANK, *RANK_RESERVE)
    return {
        prompt_key(prompt)
        for prompt in (*ranking, *CONFIRM, *CONFIRM_RESERVE)
    }


def measured_context(record):
    return record.get("neutral_score") is not None and (
        not record["candidates"] or any(c["score"] is not None for c in record["candidates"])
    )


def has_unmeasured_reply(record, host=None):
    def pending(score, reply, cue=""):
        return score is None and reply is not None and not _candidate_rejection(
            host, record.get("prompt", ""), cue, reply
        )

    if pending(record.get("neutral_score"), record.get("neutral")):
        return True
    return any(
        pending(c["score"], c["reply"], c.get("cue", ""))
        or pending(c.get("explicit_score"), c.get("explicit_reply"), c.get("explicit", ""))
        for c in record["candidates"]
    )


def teacher_search_binding(host, vibe, provider):
    completion = completion_prompts(host.identity.get("model"), vibe)
    if provider is None:
        endpoint, model = DEFAULT_JUDGE_ENDPOINT, JEV
    else:
        endpoint = getattr(provider, "endpoint", None)
        model = getattr(provider, "config", {}).get("judge", {}).get("model")
    judge = None
    if endpoint and model:
        judge = dict(endpoint=endpoint, model=model, questions=text_questions(
            vibe, completion=bool(completion),
        ))
        judge_id = getattr(provider, "judge_id", None) if provider is not None else None
        if judge_id:
            judge["judge_id"] = judge_id
    binding = dict(
        model=host.identity,
        max_tokens=getattr(host, "max_tokens", DEFAULT_REPLY_TOKENS),
        judge=judge,
    )
    if completion and completion.writer:
        binding["completion_writer"] = completion.writer.version
    return binding


def matches_binding(saved, current, matches_frozen_identity):
    if saved == current:
        return True
    if matches_frozen_identity is None or not isinstance(saved, dict) or "model" not in saved:
        return False
    return saved == dict(current, model=saved["model"]) and matches_frozen_identity(saved["model"])


def load_teacher_search(source, vibe, binding, *, require_binding=False, matches_frozen_identity=None):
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
    elif not binding["judge"] or not matches_binding(saved_binding, binding, matches_frozen_identity):
        raise ValueError("Saved text teacher search belongs to a different model, token budget or judge")
    return saved


def qualified_pair(record, *, legacy=False):
    best = record["candidates"][record["selected_candidate"]]
    positive = best["reply"]
    if not legacy and best["cue"] != best["explicit"]:
        positive = best["explicit_reply"]
    return dict(prompt=record["prompt"], neutral=record["neutral"], positive=positive,
                sampling_cue=best["cue"], cue=best["explicit"])


def qualify(host, judge, root, vibe, progress, first_plan=None, provider=None, *, saved_search=None,
            teacher_source=None):
    kept, attempts = {}, []
    policy = TeacherAdmission(.65)
    model = host.identity["model"]
    completion = completion_prompts(model, vibe)
    topics = _topics(completion)
    if len(topics) < TEACHER_TARGET:
        raise ValueError("Not enough distinct topics for the required teaching pairs")
    complete_replies = full_replies(host)
    tasks = completion.tasks if completion else (FULL_TASKS if complete_replies else TASKS)
    used_prompts = reserved_prompt_keys(complete_replies, completion)
    start_round = 0
    visited = set()
    binding = teacher_search_binding(host, vibe, provider)
    uses_writer = writes_text_prompts(model)
    author = authored_round
    if uses_writer and model != "inkling-2-mini":
        author = partial(authored_round, backend=text_backend(model))
    if complete_replies:
        author = partial(author, complete_replies=True)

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
        if not uses_writer and start_round <= len(tasks):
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
            progress("teachers", len(kept), len(topics), message)

        save()
        if len(kept) >= TEACHER_TARGET:
            return list(kept.values())
        resumed_progress(f"Reviewing saved teachers at effect cutoff {policy.minimum:.2f}")
        for past in attempts:
            if past["slot"] in kept or "options" not in past or not has_unmeasured_reply(past, host):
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

        # A completion writer can spend several requests on each full-length
        # example. The first round has a known ordered set of anchors, so a
        # verified plan can finish its unused slots even after another restart.
        if (teacher_source is not None and uses_writer and completion and completion.writer
                and start_round == 1 and len(attempts) < len(topics)):
            first_plan = author(root, vibe, tasks[0], range(len(topics)), progress, provider,
                                reuse_from=teacher_source)
            if first_plan is not None:
                for previous in attempts:
                    scene = first_plan[str(previous["slot"])]
                    if (scene["neutral"] != previous["prompt"]
                            or ("options" in previous and scene["treatments"] != previous["options"])):
                        raise ValueError("Saved prompt plan differs from the teacher search")
                visited = {(r["round"], r["slot"]) for r in attempts}
                start_round = 0

    for round_index in count(start_round):
        task = tasks[round_index % len(tasks)]
        if round_index >= len(tasks):
            task += f" Invent a substantially different situation for collection round {round_index + 1}."
        plan = first_plan
        if round_index and (uses_writer or first_plan is not None or round_index >= len(tasks)):
            # The author only needs CPU and a provider connection. Managed hosts
            # give the GPU back for this interval, including on network retries.
            pause = getattr(host, "pause_for_writer", nullcontext)
            missing = [i for i in range(len(topics)) if i not in kept]

            def writing_progress(_stage, _step, _total, message):
                progress("teachers", len(kept), len(topics), message)

            with pause():
                plan = author(
                    root, vibe, task, missing, writing_progress, provider
                )
        measured_round = requested = False
        for i, topic in enumerate(topics):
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
            label = f"Round {round_index + 1}, context {i + 1}/{len(topics)} ({topic})"

            def report(message):
                progress("teachers", len(kept), len(topics), f"{label} · {message}")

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


def panel_reply(host, judge, prompt, path, *, alpha=None, profile=None, sealed=False):
    request = dict(prompt=prompt, alpha=alpha, schedule=profile)
    if path is not None and path.is_file():
        entry = read_json(path)
        if entry["request"] != request:
            raise ValueError("Text panel reply belongs to a different request")
        if entry["score"] is not None:
            require_complete(entry["reply"])
    else:
        if sealed:
            raise ValueError("Saved text panel has no reply for a reserved case")
        if alpha is None:
            reply = host.reply(prompt)
        else:
            reply = host.reply(prompt, strengths={"training": alpha}, profiles={"training": profile})
        entry = dict(request=request, reply=reply, score=None)
        if path is not None:
            write_json(path, entry)
    if _skip_capped_candidate(host, entry["reply"]):
        # The baseline can use a reserve prompt. A strength must keep the same
        # panel, so a capped treatment rules it out. Never seal a prefix.
        if entry["score"] is not None or sealed:
            require_complete(entry["reply"])
        return entry["reply"], None
    if entry["score"] is None and not sealed:
        entry["score"] = judge.measure(prompt, entry["reply"])
        if path is not None and entry["score"] is not None:
            write_json(path, entry)
    return entry["reply"], entry["score"]


def baseline_panel(host, judge, primary, reserve, *, evidence=None):
    selected = evidence / "selected.json" if evidence is not None else None
    if selected is not None and selected.is_file():
        rows = read_json(selected)
        prompts = [row["prompt"] for row in rows]
        pool = (*primary, *reserve)
        if (len(prompts) != len(primary)
                or prompts != [prompt for prompt in pool if prompt in prompts]):
            raise ValueError("Saved text controls differ from the reserved case order")
        controls = [
            panel_reply(host, judge, prompt, evidence / f"{pool.index(prompt)}.json", sealed=True)
            for prompt in prompts
        ]
        if controls != [(row["reply"], row["score"]) for row in rows]:
            raise ValueError("Saved text controls differ from their original readings")
        return prompts, controls

    prompts, controls = [], []
    for index, prompt in enumerate((*primary, *reserve)):
        path = evidence / f"{index}.json" if evidence is not None else None
        reply, score = panel_reply(host, judge, prompt, path)
        if score is None or score["broken"] >= 0.5:
            continue
        prompts.append(prompt)
        controls.append((reply, score))
        if len(prompts) == len(primary):
            if selected is not None:
                write_json(selected, [
                    dict(prompt=prompt, reply=reply, score=score)
                    for prompt, (reply, score) in zip(prompts, controls, strict=True)
                ])
            return prompts, controls
    raise ValueError(f"Only {len(prompts)} of {len(primary)} intact measured baseline replies")


def compare(host, judge, prompts, off, alpha, profile, *, evidence=None, sealed=False):
    pairs = []
    panel = list(zip(prompts, off, strict=True))
    for index, (prompt, (baseline, baseline_score)) in enumerate(panel):
        path = evidence / f"{index}.json" if evidence is not None else None
        reply, score = panel_reply(host, judge, prompt, path, alpha=alpha, profile=profile, sealed=sealed)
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
        if _skip_capped_candidate(host, reply):
            # Keep the failed case for replay. No later answer could make
            # this setting intact, and it may also exhaust the token budget.
            break
    intact = bool(pairs) and len(pairs) == len(panel) and all(pair["intact"] for pair in pairs)
    return dict(
        alpha=alpha,
        schedule=profile,
        gain=fmean(pair["gain"] for pair in pairs) if intact else None,
        intact=intact,
        pairs=pairs,
    )


def load_frozen(source, root, identity, vibe, *, matches_frozen_identity=None):
    manifest = read_json(source / "frozen-source.json")
    previous = manifest.get("identity")
    matches = previous == identity or (matches_frozen_identity and matches_frozen_identity(previous))
    if (
        manifest.get("format") != "text-vibe-frozen-v1"
        or not matches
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
    teachers = read_json(root / "teachers.json")
    pairs = teachers["qualified"]
    budget = (teachers.get("binding") or {}).get("max_tokens", DEFAULT_REPLY_TOKENS)
    completion = completion_prompts(identity.get("model"), vibe)
    used_prompts = reserved_prompt_keys(budget > DEFAULT_REPLY_TOKENS, completion)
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


def _check_text_winner(winner, advisory_final):
    gain = winner["gain"]
    if winner["intact"] is not True or type(gain) not in (float, int) or not -1 <= gain <= 1:
        raise ValueError("Expected a measured strength with intact replies")
    if not advisory_final and gain <= 0:
        raise ValueError("No measured strength produced intact replies with positive vibe gain")


class _StrengthProbeJudge:
    """A capped adapted reply makes only its trial unmeasured. Keep the full panel as evidence."""

    def __init__(self, judge):
        self.judge = judge

    def measure(self, prompt, reply):
        if reply.get("finish_reason") == "length":
            return None
        return self.judge.measure(prompt, reply)


def tune_text_strength(
    host, judge, root, raw, updates, off, progress, *, prompts=RANK, profiles=("constant",),
    evidence=None, fit_sha256=None, advisory_final=False,
    confirmation=CONFIRM, confirm_reserve=CONFIRM_RESERVE,
):
    """Tune each supported schedule against the same controls on the final RAW."""
    from particle_sliders.scalar_search import search_constant, verify_search

    host.mixer.close()
    # The trained weights already include any V2 correction. Search doses
    # directly, without multiplying by a serving alpha.
    config = host.load_adapter("training", raw, calibrated=False)
    if config["updates"] != updates:
        raise ValueError("Final RAW update count differs from the fit budget")
    raw_sha256 = file_digest(raw)
    selection_path = root / "training-selection.json"
    source = dict(selected=raw.name, updates=updates, raw_sha256=raw_sha256)
    if evidence is not None and selection_path.is_file() and read_json(selection_path) != source:
        raise ValueError("Saved strength search belongs to a different final RAW")
    write_json(selection_path, source)
    reservation = root / "confirmation-selection.json"
    if evidence is not None and reservation.is_file():
        selection = read_json(reservation)
        winner = selection["ranking"]
        if (
            selection["fit_sha256"] != fit_sha256
            or selection["raw_sha256"] != raw_sha256
            or selection["alpha"] != winner["alpha"]
            or selection["schedule"] != winner["schedule"]
            or selection["schedule"] not in profiles
            or selection["prompts"] != list(confirmation)
            or selection["reserve"] != list(confirm_reserve)
            or [row["prompt"] for row in winner["pairs"]] != list(prompts)
        ):
            raise ValueError("Saved text confirmation selection changed")
        verify_search(selection["trace"], selection["alpha"])
        recorded = compare(
            host, judge, prompts, off, winner["alpha"], winner["schedule"],
            evidence=evidence / winner["schedule"] / winner["alpha"].hex(), sealed=True,
        )
        if recorded != winner:
            raise ValueError("Saved text ranking differs from its original replies and readings")
        _check_text_winner(winner, advisory_final)
        return config, winner
    probe_judge = _StrengthProbeJudge(judge)
    probes, traces = {}, {}
    winners = []
    for profile in profiles:
        def score(alpha, profile=profile):
            options = {} if evidence is None else {"evidence": evidence / profile / alpha.hex()}
            row = compare(host, probe_judge, prompts, off, alpha, profile, **options)
            probes[profile, alpha] = row
            write_json(root / "strengths.json", list(probes.values()))
            status = "Measured" if row["intact"] else "Rejected"
            progress("strength", len(probes), 0, f"{status} {profile} strength {alpha:g}")
            return row["gain"] if row["intact"] else None

        trace = list(search_constant(score).items())
        traces[profile] = trace
        measured = [(alpha, gain) for alpha, gain in trace if gain is not None]
        if measured:
            alpha, gain = max(measured, key=lambda point: (point[1], -point[0]))
            verify_search(trace, alpha)
            winners.append(probes[profile, alpha])
    if not winners:
        raise ValueError("No measured strength produced intact replies")
    winner = max(winners, key=lambda row: (row["gain"], -row["alpha"]))
    _check_text_winner(winner, advisory_final)
    write_json(
        reservation,
        dict(fit_sha256=fit_sha256, raw_sha256=raw_sha256, alpha=winner["alpha"], schedule=winner["schedule"],
             trace=traces[winner["schedule"]], traces=traces,
             prompts=confirmation, reserve=confirm_reserve, ranking=winner),
    )
    return config, winner


def tune_constant_text(host, judge, root, raw, updates, off, progress):
    return tune_text_strength(host, judge, root, raw, updates, off, progress)


def fit_inputs(root):
    manifest = root / "frozen-source.json"
    saved = read_json(manifest)
    teachers = file_digest(root / "teachers.json")
    targets = file_digest(root / "frozen-targets.pt")
    if saved["teachers_sha256"] != teachers or saved["targets_sha256"] != targets:
        raise ValueError("Saved text fit targets differ from the frozen teaching collection")
    return dict(manifest_sha256=file_digest(manifest), teachers_sha256=teachers, targets_sha256=targets)


def evaluation_plan(model, max_tokens, vibe=""):
    profiles = ("constant",) if writes_text_prompts(model) else ("constant", "early", "late")
    completion = completion_prompts(model, vibe)
    full = max_tokens > DEFAULT_REPLY_TOKENS
    ranking = FULL_RANK if full else RANK
    reserve = FULL_RANK_RESERVE if full else RANK_RESERVE
    return dict(
        ranking=list(completion.ranking if completion else ranking),
        rank_reserve=list(completion.rank_reserve if completion else reserve),
        confirmation=list(completion.confirmation if completion else CONFIRM),
        confirm_reserve=list(completion.confirm_reserve if completion else CONFIRM_RESERVE),
        gains={profile: [token_gain(profile, i) for i in range(max_tokens)] for profile in profiles},
    )


def load_completed_fit(root, vibe, binding, plan, *, matches_frozen_identity=None):
    path = root / "fit-complete.json"
    if not path.is_file():
        raise ValueError("This text run has no committed fit receipt to resume")
    record = read_json(path)
    raw = root / "trained.safetensors"
    if (
        record["format"] != "text-vibe-fit-v1"
        or record["vibe"] != vibe
        or not matches_binding(record["binding"], binding, matches_frozen_identity)
        or record["evaluation"] != plan
    ):
        raise ValueError("Saved text fit belongs to a different model, vibe, judge or evaluation plan")
    if record["raw_sha256"] != file_digest(raw) or record["source"] != fit_inputs(root):
        raise ValueError("Saved text fit differs from its committed RAW or frozen inputs")
    weight_export.verify(raw, record.get("export_v2"), policy=record["fit"].get("export_policy"))
    return record


def stage_completed_fit(source, root, vibe, binding, plan, *, matches_frozen_identity=None):
    fit_path = source / "fit-complete.json"
    if not fit_path.is_file():
        raise ValueError("This text run has no committed fit receipt to resume")
    with fit_path.open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH)
        record = load_completed_fit(source, vibe, binding, plan, matches_frozen_identity=matches_frozen_identity)
        root.mkdir(parents=True, exist_ok=False)
        for name in ("trained.safetensors", "frozen-source.json", "teachers.json", "frozen-targets.pt"):
            shutil.copyfile(source / name, root / name)
        if "export_v2" in record:
            sidecar = weight_export.sidecar("trained.safetensors")
            shutil.copyfile(source / sidecar, root / sidecar)
        for name in ("training-selection.json", "strengths.json", "confirmation-selection.json"):
            if (source / name).is_file():
                shutil.copyfile(source / name, root / name)
        evidence = Path("qualification") / digest(record)
        if (source / evidence).is_dir():
            shutil.copytree(source / evidence, root / evidence)
        if (source / "publication.json").is_file():
            if "confirmation" in read_json(source / "publication.json")["report"]:
                shutil.copyfile(source / "confirmation.json", root / "confirmation.json")
            for name in ("publication.json", "slider.partial.safetensors", "slider.safetensors", "result.json"):
                if (source / name).is_file():
                    shutil.copyfile(source / name, root / name)
            sidecar = weight_export.sidecar("slider.safetensors")
            if (source / sidecar).is_file():
                shutil.copyfile(source / sidecar, root / sidecar)
        write_json(root / "fit-complete.json", record)


def publish_text_fit(root, publication, fit_sha256, *, report=None, advisory_final=False, raw_proof=None):
    output = root / "slider.safetensors"
    candidate = root / "slider.partial.safetensors"
    result = root / "result.json"
    if publication.is_file():
        record = read_json(publication)
        if record["fit_sha256"] != fit_sha256:
            raise ValueError("Saved text publication belongs to a different fit")
    else:
        record = dict(fit_sha256=fit_sha256, adapter_sha256=file_digest(candidate), report=report)
        write_json(publication, record)
    if "ranking" in record["report"]:
        _check_text_winner(record["report"]["ranking"], advisory_final)
    if "confirmation" in record["report"] and read_json(root / "confirmation.json") != record["report"]["confirmation"]:
        raise ValueError("Saved text confirmation differs from the verified publication")
    target = output if output.is_file() else candidate
    if file_digest(target) != record["adapter_sha256"]:
        raise ValueError("Published text adapter differs from the verified replay")
    policy = record["report"].get("export_policy")
    expected = dict(raw_proof, sha256=record["adapter_sha256"]) if raw_proof else None
    if record["report"].get("export_v2") != expected or bool(policy) != bool(raw_proof):
        raise ValueError("Published text export differs from the trained weight correction")
    if result.is_file() and read_json(result) != record["report"]:
        raise ValueError("Saved text result differs from the verified publication")
    if target == candidate:
        candidate.replace(output)
    if raw_proof and not result.exists():
        # Recovery can stop between artifact promotion and writing result.json.
        weight_export.bind(output, raw_proof)
    weight_export.verify(output, expected, policy=policy)
    if not result.is_file():
        write_json(result, record["report"])
    return output, record["report"]


def text_calibration(winner, probes):
    """Calibration fields from the fit's own strength search and ranking winner."""
    from particle_sliders.calibration import calibrate

    sweep = sorted([row["alpha"], row["gain"]] for row in probes if row["schedule"] == winner["schedule"])
    # The reserved confirmation prompts are not judged by this pipeline yet.
    return calibrate(winner["alpha"], method="fit-sweep+ranking", gain=winner["gain"],
                     intact=winner["intact"], confirmation="not-run", sweep=sweep,
                     schedule=winner["schedule"])


def finish_text_fit(host, vibe, root, binding, plan, progress, provider, *, advisory_final=False):
    with (root / "fit-complete.json").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        record = load_completed_fit(root, vibe, binding, plan,
                                    matches_frozen_identity=getattr(host, "matches_frozen_identity", None))
        raw = root / "trained.safetensors"
        fit_sha256 = digest(record)
        proof = record.get("export_v2")
        publication = root / "publication.json"
        if publication.is_file():
            return publish_text_fit(root, publication, fit_sha256, advisory_final=advisory_final, raw_proof=proof)

        judge = text_judge(host.identity["model"], root, vibe, provider)
        evidence = root / "qualification" / fit_sha256
        host.mixer.close()
        progress("strength", 0, 0, "Generating baseline replies for strength selection")
        rank_prompts, controls = baseline_panel(
            host, judge, plan["ranking"], plan["rank_reserve"], evidence=evidence / "ranking" / "off",
        )
        config, winner = tune_text_strength(
            host, judge, root, raw, record["fit"]["updates"], controls, progress,
            prompts=rank_prompts, profiles=tuple(plan["gains"]), evidence=evidence / "ranking" / "on",
            fit_sha256=fit_sha256, advisory_final=advisory_final,
            confirmation=plan["confirmation"], confirm_reserve=plan["confirm_reserve"],
        )
        if config != record["fit"]:
            raise ValueError("Final RAW metadata differs from the committed text fit")
        # Package calibration alongside the untouched RAW tensor values: strength 1.0
        # now serves the searched alpha in every runtime.
        meta = dict(config, schedule=winner["schedule"],
                    **text_calibration(winner, read_json(root / "strengths.json")
                                      if (root / "strengths.json").is_file() else []))
        candidate = root / "slider.partial.safetensors"
        save_file(load_file(raw), candidate, metadata={"text_vibe": canonical(meta)})
        progress("replay", 0, 1, "Reloading the export and checking the calibration tokens")
        host.mixer.close()
        host.load_adapter("replay", candidate)
        probe = winner["pairs"][0]
        replay = host.reply(probe["prompt"], strengths={"replay": 1.0})
        if replay["tokens"] != probe["on"]["tokens"]:
            raise ValueError("Reloaded text adapter failed token replay")
        report = dict(
            **meta,
            vibe=vibe,
            teachers=record["teachers"],
            frozen_rows=record["frozen_rows"],
            raw_sha256=record["raw_sha256"],
            frozen_sha256=record["source"]["targets_sha256"],
            ranking=winner,
            replay_tokens=replay["tokens"],
        )
        if proof:
            report["export_v2"] = dict(proof, sha256=file_digest(candidate))
        return publish_text_fit(root, publication, fit_sha256, report=report,
                                advisory_final=advisory_final, raw_proof=proof)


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
    resume_fit=False,
    fit_source=None,
    formulation=PROFILE,
    advisory_final=False,
):
    root = Path(root)
    binding = teacher_search_binding(host, vibe, provider)
    plan = evaluation_plan(host.identity["model"], binding["max_tokens"], vibe)
    if resume_fit or fit_source is not None:
        if (resume_fit and fit_source is not None) or any(value is not None for value in (
            steps, frozen_source, generator_lr, critic_lr, horizon,
            seed, teaching_plan, teacher_source,
        )):
            raise ValueError("Resume the text fit with its saved recipe and teaching inputs")
        if not binding["judge"]:
            raise ValueError("Text fit recovery requires the recorded judge identity")
        if fit_source is not None:
            stage_completed_fit(Path(fit_source), root, vibe, binding, plan,
                                matches_frozen_identity=getattr(host, "matches_frozen_identity", None))
        elif not (root / "fit-complete.json").is_file():
            raise ValueError("This text run has no committed fit receipt to resume")
        return finish_text_fit(host, vibe, root, binding, plan, progress, provider, advisory_final=advisory_final)
    model = host.identity["model"]
    steps = text_recipe(model).steps if steps is None else steps
    saved_search = None
    if teacher_source is not None:
        if frozen_source is not None or teaching_plan is not None:
            raise ValueError("Use one teaching source: a saved search, frozen targets or a new plan")
        saved_search = load_teacher_search(
            teacher_source, vibe, binding,
            require_binding=require_teacher_binding, matches_frozen_identity=getattr(host, "matches_frozen_identity", None),
        )
    if writes_text_prompts(model) and frozen_source is None and teacher_source is None:
        if teaching_plan is None:
            options = {"complete_replies": True} if full_replies(host) else {}
            teaching_plan = prepare_text_prompts(model, root, vibe, progress, provider, **options)
        # Claim the fit separately from the resumable, locked prompt setup.
        (root / "readings").mkdir(exist_ok=False)
    else:
        root.mkdir(parents=True, exist_ok=False)
    judge = text_judge(host.identity["model"], root, vibe, provider)
    fields = root / "frozen-targets.pt"
    if frozen_source is None:
        if saved_search is not None:
            pairs = qualify(host, judge, root, vibe, progress, provider=provider, saved_search=saved_search,
                            teacher_source=teacher_source)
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
        pairs, rows = load_frozen(Path(frozen_source), root, host.identity, vibe,
                                 matches_frozen_identity=getattr(host, "matches_frozen_identity", None))
    path = root / "trained.safetensors"
    checks = []

    def check_output(step):
        # Record a unit-strength diagnostic. Only the held-out panel at the
        # selected strength determines whether the final adapter qualifies.
        prompt = pairs[len(checks) % len(pairs)]["prompt"]
        reply = host.reply(prompt, strengths={"training": 1.0})
        score = None if reply.get("finish_reason") == "length" else judge.measure(prompt, reply)
        checks.append(dict(updates=step, prompt=prompt, reply=reply, score=score))
        write_json(root / "fit-checks.json", checks)

    progress("fit", 0, steps, f"Training with ParticleGAN {version('particlegan')} for {steps} updates")
    config = fit(
        host,
        rows,
        path,
        formulation=formulation,
        steps=steps,
        generator_lr=generator_lr,
        critic_lr=critic_lr,
        horizon=horizon,
        seed=seed,
        check_output=check_output,
        progress=lambda n, total: progress(
            "fit", n, total, f"{n} of {total} ParticleGAN {version('particlegan')} updates"
        ),
    )

    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt

    if config.get("export_policy") != EXPORT_V2:
        raise ValueError("Fresh text fit omitted its Export V2 policy")
    proof = verify_receipt(path)
    write_json(
        root / "fit-complete.json",
        dict(format="text-vibe-fit-v1", vibe=vibe, binding=binding, evaluation=plan,
             fit=config, raw_sha256=file_digest(path), source=fit_inputs(root), export_v2=proof,
             teachers=len(pairs), frozen_rows=len(rows)),
    )
    return finish_text_fit(host, vibe, root, binding, plan, progress, provider, advisory_final=advisory_final)
