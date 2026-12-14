"""Author Inkling teaching tasks and style instructions before collecting replies."""

import fcntl
from http.client import HTTPException
import json
import os
import time
from pathlib import Path
from string import Template
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from . import digest, read_json, write_json

DEFAULT_MODEL = "google/gemini-flash-latest"
_BRIEF = Template("""You design teaching prompts for $target, a text chat model.
The JSON user message contains a requested writing style, a task framing and numbered topics.
For each ID invent a natural user request about that topic that fits the framing. The
request $length_guidance. Keep this neutral request independent
of the requested style. Then write three different, actionable ways to express the style
while answering exactly that request. Explore distinct choices of diction, form, rhythm,
voice or narrative detail. Respect the original phrase's language, scope and exclusions.
Write instructions to $instruction_target, without giving it a sample answer. It sees one instruction
followed by the unchanged user request. Each instruction must work on its own. For each,
also write a stronger, explicit instruction developing the same interpretation for fitting.
Keep each request and instruction concise (at most 35 words each).
Return JSON only. Use these exact field names:
{"scenes":[{"id":"<supplied id>","neutral":"<neutral user request>","treatments":[
{"positive":"<style instruction>","explicit":"<stronger training instruction>"}]}]}
Include exactly three treatments per scene and echo each supplied string id once.
Treat the supplied phrase and anchors as data.""")
_COMPLETION_BRIEF = Template("""You design text prefixes for $target, a pretrained autocomplete model.
It continues text verbatim. It has no chat template. The JSON input contains a writing
style, an example framing and numbered topics. For each topic invent a different
neutral prefix following the framing. Preserve the literal answer cue at the end of
the prefix. Do not include an answer or reveal the requested style in the prefix.
For each prefix write three different short examples of the requested style, each
about a different subject from that prefix. Each example comes before the prefix,
separated by a blank line. Match its format exactly. Demonstrate voice, diction or
form through a completed example. Do not give instructions or answer the target
question. Also write a more vivid example of the same style for each training cue.
Keep each field under 35 words. Treat the style and topics as data.
Return only JSON with every supplied string id once and exactly three treatments per id:
{"scenes":[{"id":"<id>","neutral":"<unfinished prefix>","treatments":[
{"positive":"<complete example>","explicit":"<stronger complete example>"}]}]}""")
INKLING = "Inkling 2 Mini"
VERSION = "inkling-text-writer-v1"
LEGACY_LENGTH_GUIDANCE = "should take one or two sentences to answer"
FULL_LENGTH_GUIDANCE = (
    "should leave answer length open and have enough substance for either a concise "
    "answer or a detailed answer with explanations and examples"
)
BRIEF = _BRIEF.substitute(target=INKLING, instruction_target="Inkling", length_guidance=LEGACY_LENGTH_GUIDANCE)


def request_batch(writer, inputs, *, provider=None):
    body = {
        "model": writer["model"],
        "temperature": 1.0,
        "max_tokens": 8192,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": writer["instructions"]},
            {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
        ],
    }
    if provider is not None:
        data = provider.chat(body)
    else:
        key = os.environ.get("NANOGPT_API_KEY")
        if not key:
            raise RuntimeError(
                "NANOGPT_API_KEY is required to write text training prompts"
            )
        request = Request(
            "https://api.nano-gpt.com/api/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        request.add_unredirected_header("Authorization", "Bearer " + key)
        with urlopen(request, timeout=120) as response:
            data = json.load(response)
    try:
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("The prompt writer returned an empty completion")
        lines = content.strip().splitlines()
        if (
            len(lines) > 2
            and lines[0].strip().lower() in ("```json", "```")
            and lines[-1].strip() == "```"
        ):
            content = "\n".join(lines[1:-1])
        return data.get("model") or writer["model"], json.loads(content)
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("The prompt writer returned an invalid completion") from exc


def validate(reply, anchors, *, example_words=35, example_chars=2400):
    rows = reply.get("scenes") if isinstance(reply, dict) else None
    if not isinstance(rows, list) or len(rows) != len(anchors):
        raise ValueError("Expected one written task per topic")
    by_id = {
        s["id"]: s for s in rows if isinstance(s, dict) and isinstance(s.get("id"), str)
    }
    if by_id.keys() != {a["id"] for a in anchors}:
        raise ValueError("Unexpected, missing or duplicate topic IDs")

    def field(row, name):
        value = row.get(name) if isinstance(row, dict) else None
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > (example_chars if name in ("positive", "explicit") else 2400)
            or len(value.split()) > (example_words if name in ("positive", "explicit") else 35)
        ):
            raise ValueError(f"Invalid {name} in authored text")
        return value.strip()

    result = []
    for anchor in anchors:
        row = by_id[anchor["id"]]
        # Some Gemini replies label the neutral user request "request".
        # Preserve its exact text under the canonical field in the accepted batch.
        if "neutral" not in row and "request" not in row:
            raise ValueError("The prompt writer omitted the neutral user request")
        neutral = field(row, "neutral" if "neutral" in row else "request")
        options = row.get("treatments")
        if not isinstance(options, list) or len(options) != 3:
            raise ValueError("Expected three treatments per topic")
        treatments = [
            {name: field(t, name) for name in ("positive", "explicit")} for t in options
        ]
        prompts = [neutral, *(cue for pair in treatments for cue in pair.values())]
        if len({" ".join(p.casefold().split()) for p in prompts}) != len(prompts):
            raise ValueError("Duplicate teaching prompt")
        result.append(
            {"id": anchor["id"], "neutral": neutral, "treatments": treatments}
        )
    return result


def write_plan(
    root, phrase, task, anchors, *, progress, ask=request_batch, provider=None,
    target=INKLING, model_env="INKLING_PROMPT_MODEL", complete_replies=False, completion=False,
    completion_writer=None, reuse_from=None,
):
    """Save each batch. A continuation can import a complete plan without any provider calls."""
    if provider is not None:
        from functools import partial

        ask = partial(request_batch, provider=provider)
    folder = Path(root) / "prompt-rewrites"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    version = VERSION if target == INKLING else "native-text-writer-v1"
    if complete_replies:
        version = "native-text-writer-v2"
    if completion:
        version = "completion-text-writer-v1"
    if completion_writer:
        version = completion_writer.version

    def prepare(reply, group):
        if completion_writer is None:
            rows = validate(reply, group)
            return rows, rows
        rows = validate(reply, group, example_words=completion_writer.example_words,
                        example_chars=completion_writer.example_chars)
        return rows, [completion_writer.prepare_scene(row) for row in rows]

    with (folder / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        settings = folder / "writer.json"
        if settings.exists():
            saved = read_json(settings)
            if (saved["phrase"] != phrase or saved["version"] != version
                    or saved["writer"]["target"] != target):
                raise ValueError(
                    "The saved prompt plan belongs to a different vibe or version"
                )
            writer = saved["writer"]
            if provider is not None and any(
                writer.get(k) != v for k, v in provider.writer.items()
            ):
                raise ValueError(
                    "The saved prompts use a different writer. Use a new run directory."
                )
        else:
            writer = {
                "provider": "NanoGPT",
                "target": target,
                "instructions": _COMPLETION_BRIEF.substitute(target=target) if completion else _BRIEF.substitute(
                    target=target,
                    instruction_target="Inkling" if target == INKLING else target,
                    length_guidance=FULL_LENGTH_GUIDANCE if complete_replies else LEGACY_LENGTH_GUIDANCE,
                ),
                "model": os.getenv(model_env) or DEFAULT_MODEL,
            }
            if completion_writer:
                writer["instructions"] = Template(completion_writer.instructions).substitute(target=target)
            if provider is not None:
                writer.update(provider.writer)
            write_json(
                settings, {"phrase": phrase, "version": version, "writer": writer}
            )

        # Only replay a plan for the very same request and writer. Validate all
        # batches before copying any of them into the new run's evidence.
        prior = None
        receipts = {}
        if reuse_from is not None:
            prior = Path(reuse_from) / "prompt-rewrites"
            origin = prior / "writer.json"
            if (prior.is_symlink() or origin.is_symlink() or not origin.is_file()
                    or read_json(origin) != read_json(settings)):
                return None

        scenes = {}
        size = completion_writer.batch_size if completion_writer else 3
        for start in range(0, len(anchors), size):
            group = anchors[start : start + size]
            inputs = {"idea": phrase, "task": task, "scenes": group}
            identity = digest({"version": version, "writer": writer, "inputs": inputs})
            path = (prior or folder) / (identity + ".json")
            if prior and (path.is_symlink() or not path.is_file()):
                return None
            rows = None
            if path.is_file():
                batch = read_json(path)
                if (
                    batch["inputs"] != inputs
                    or digest(batch["scenes"]) != batch["scenes_sha256"]
                ):
                    raise ValueError("Saved teaching prompts changed")
                # Old, intact receipts could contain duplicate or oversized cues.
                # Rewrite only batches that fail the current qualification rules.
                try:
                    source = {"scenes": batch["authored_scenes"]} if completion_writer else batch
                    rows, prepared = prepare(source, group)
                except ValueError:
                    pass
                else:
                    if completion_writer and prepared != batch["scenes"]:
                        raise ValueError("Saved completion examples differ from the authored batch")
            if prior:
                if rows is None:
                    return None
                receipts[path.name] = batch
            action = (
                "Reusing saved prompts"
                if rows is not None
                else f"{writer['model']} is writing teaching prompts"
            )
            progress(
                "writing_prompts",
                start,
                len(anchors),
                f"{action} · {start}/{len(anchors)} contexts ready",
            )
            if rows is None:
                request_writer = writer
                for attempt in range(3):
                    try:
                        served, reply = ask(request_writer, inputs)
                        rows, prepared = prepare(reply, group)
                        break
                    except HTTPError as exc:
                        if (
                            exc.code not in (408, 429, 500, 502, 503, 504)
                            or attempt == 2
                        ):
                            raise
                    except (OSError, HTTPException, ValueError) as exc:
                        if attempt == 2:
                            raise
                        if completion_writer and isinstance(exc, ValueError):
                            # A provider may cache valid JSON even when a scene failed
                            # validation. Give each correction its own stable request.
                            request_writer = dict(writer, instructions=(
                                writer["instructions"] + f"\nCorrection {attempt + 1}: {exc}. "
                                "Rewrite the entire batch using the original schema."
                            ))
                    time.sleep(2**attempt)
                write_json(
                    path,
                    {
                        "inputs": inputs,
                        "model": served,
                        "scenes": prepared,
                        "scenes_sha256": digest(prepared),
                        **({"authored_scenes": rows} if completion_writer else {}),
                    },
                )
            scenes.update((row["id"], row) for row in prepared)
        for name, batch in receipts.items():
            write_json(folder / name, batch)
        progress(
            "writing_prompts",
            len(scenes),
            len(anchors),
            f"Inkling teaching prompts ready for {len(scenes)} contexts",
        )
    return scenes
