"""Validate research ledger entries and generate the shared Markdown index."""
import argparse
from collections import Counter, defaultdict
from datetime import date
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


LEDGER = Path("docs/research/ledger")
INCOMING = Path("research/incoming")
EXTERNAL_REFS_FILE = "external_refs.json"
LEGACY_RECEIPTS_FILE = "legacy_receipts.json"
WORKSTREAMS = "W0 W1 W2 R1 R2 R3 R4 R5 R6 R7 T1 A1 A2 A3 A4 A5 A6".split()
SEATS = "collection targets architecture lr_budget judge gate merge strength export removal none".split()
ADMISSIBILITY = "admissible admissible_variant blocked_formulation blocked_steering needs_mikkel".split()
VERDICTS = "proven partial not_reproduced not_validated unresolved".split()
DISPOSITIONS = "promote_toy ledger_only superseded rework_to_core reassign merge_as_is record".split()
APPLICATIONS = "image video-av music speech text-generation text-decisions all".split()
ACTIONS = "close merge merge_replacement none".split()
ROUTES = "steering targets architecture strength layer diagnostic collection merge".split()
RECEIPT_KINDS = ("head", "main", "native", "mutation", "retained")
HARNESS_RECEIPT_REQUIRED = (
    "kind", "repo_sha", "command", "exit_code", "started_at", "wall_seconds", "env", "log_sha256",
)
PSF_RECEIPT_SCHEMA = "psf-receipt-v1"
PSF_RECEIPT_REQUIRED = (
    "schema", "attempt_id", "track", "stage", "evidence_use", "study_id",
    "candidate_id", "control_id", "compat_key", "provenance", "artifacts",
    "outcome", "cost", "command_argv", "log_sha256",
)
PSF_TRACKS = ("slider_seat", "core_architecture", "upstream_settlement")
PSF_EVIDENCE_USES = ("discovery", "confirmatory", "upstream_settlement")
SHA40_RE = re.compile(r"[0-9a-fA-F]{40}")
SHA64_RE = re.compile(r"(?:sha256:)?[0-9a-fA-F]{64}")
HEX64_RE = re.compile(r"[0-9a-f]{64}")
SLUG = r"[a-z0-9]+(?:-[a-z0-9]+)*"
REQUIRED = set("id workstream pr head_sha claim verdict reproduced seat admissibility applications disposition pr_action".split())


class Invalid(ValueError):
    pass


def require(test, message):
    if not test:
        raise Invalid(message)


def member(value, choices, name):
    require(value in choices, f"invalid {name}: {value!r}")


def words(value):
    return isinstance(value, str) and bool(value.strip())


def _git_has_full_history():
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, check=False,
        )
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            return False
        shallow = subprocess.run(
            ["git", "rev-parse", "--is-shallow-repository"],
            capture_output=True, text=True, check=False,
        )
        return shallow.returncode == 0 and shallow.stdout.strip() == "false"
    except OSError:
        return False


def load_external_refs(ledger_dir=LEDGER, verify_git=True):
    path = ledger_dir / EXTERNAL_REFS_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Invalid(f"unreadable {path}: {exc}") from exc
    require(isinstance(data, dict) and data.get("schema") == "research-ledger-external-refs-v1",
            f"invalid external_refs schema in {path}")
    prs = data.get("prs")
    require(isinstance(prs, dict), f"external_refs.prs must be an object in {path}")
    check_git = verify_git and _git_has_full_history()
    verified = {}
    for key, meta in prs.items():
        require(isinstance(key, str) and key.isdigit() and int(key) > 0,
                f"invalid external_refs PR key {key!r} in {path}")
        pr_num = int(key)
        require(isinstance(meta, dict), f"external_refs entry #{pr_num} must be an object")
        require(type(meta.get("pr")) is int and meta["pr"] == pr_num,
                f"external_refs entry #{pr_num} has mismatched pr field")
        require(meta.get("status") == "merged_pre_snapshot",
                f"external_refs entry #{pr_num} must have status 'merged_pre_snapshot'")
        for sha_field in ("merge_commit", "head_sha"):
            sha = meta.get(sha_field)
            require(isinstance(sha, str) and bool(SHA40_RE.fullmatch(sha)),
                    f"external_refs entry #{pr_num} has invalid {sha_field}")
        for text_field in ("branch", "merged_at", "title"):
            require(words(meta.get(text_field)),
                    f"external_refs entry #{pr_num} missing {text_field}")
        if check_git:
            anc = subprocess.run(
                ["git", "merge-base", "--is-ancestor", meta["merge_commit"], "HEAD"],
                capture_output=True, text=True, check=False,
            )
            require(anc.returncode == 0,
                    f"external_refs entry #{pr_num} merge_commit {meta['merge_commit']} is not an ancestor of HEAD")
        verified[pr_num] = meta
    return verified


def load_legacy_receipts(ledger_dir=LEDGER):
    path = ledger_dir / LEGACY_RECEIPTS_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Invalid(f"unreadable {path}: {exc}") from exc
    require(isinstance(data, dict) and data.get("schema") == "research-ledger-legacy-receipts-v1",
            f"invalid legacy_receipts schema in {path}")
    require(data.get("frozen_before") == "2026-12-11",
            f"legacy_receipts frozen_before must remain '2026-12-11' in {path}")
    entries = data.get("receipts")
    require(isinstance(entries, dict), f"legacy_receipts.receipts must be an object in {path}")
    frozen = {}
    for rel_path, digest in entries.items():
        require(isinstance(rel_path, str) and rel_path.startswith("docs/research/receipts/")
                and ".." not in Path(rel_path).parts and not Path(rel_path).is_absolute(),
                f"invalid legacy receipt path {rel_path!r} in {path}")
        require(isinstance(digest, str) and bool(HEX64_RE.fullmatch(digest)),
                f"invalid legacy receipt sha256 for {rel_path} in {path}")
        target = Path(rel_path)
        require(target.is_file(), f"missing frozen legacy receipt {rel_path} listed in {path}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        require(actual == digest,
                f"frozen legacy receipt {rel_path} sha256 changed ({actual} != {digest}); upgrade it to strict schema")
        frozen[rel_path] = digest
    return frozen


def check_metadata(entry):
    for key in ("paper", "variant", "production_check", "pr_action_approved", "notes", "question"):
        value = entry.get(key)
        require(value is None or isinstance(value, str), f"{key} must be text or null")
    chain = entry.get("chain")
    if chain is not None:
        require(isinstance(chain, dict), "chain must be an object")
        parents = chain.get("depends_on")
        require(isinstance(parents, list) and all(type(n) is int and n > 0 for n in parents),
                "chain.depends_on must be an array of PR numbers")
        successor = chain.get("superseded_by")
        require(successor is None or (type(successor) is int and successor > 0),
                "chain.superseded_by must be a PR number or null")
    if entry.get("sources") is not None:
        sources = entry["sources"]
        require(isinstance(sources, list) and all(words(source) for source in sources),
                "sources must be an array of ledger IDs")
    if entry.get("reassign") is not None:
        member(entry["reassign"], WORKSTREAMS, "reassign owner")
    if entry["admissibility"] != "admissible_variant":
        require(entry.get("variant") is None, "variant must be null unless admissibility is admissible_variant")


def validate_psf_receipt(receipt, value):
    require(receipt.get("schema") == PSF_RECEIPT_SCHEMA,
            f"unsupported receipt schema {receipt.get('schema')!r}: {value}")
    missing = [k for k in PSF_RECEIPT_REQUIRED if k not in receipt]
    require(not missing, f"psf-receipt-v1 missing required fields ({', '.join(missing)}): {value}")
    for field in ("attempt_id", "stage", "study_id", "candidate_id", "compat_key"):
        require(words(receipt[field]), f"psf-receipt-v1 invalid {field}: {value}")
    require(receipt["control_id"] is None or words(receipt["control_id"]),
            f"psf-receipt-v1 invalid control_id: {value}")
    member(receipt["track"], PSF_TRACKS, f"psf-receipt-v1 track ({value})")
    member(receipt["evidence_use"], PSF_EVIDENCE_USES, f"psf-receipt-v1 evidence_use ({value})")
    for obj_field in ("provenance", "artifacts", "outcome", "cost"):
        require(isinstance(receipt[obj_field], dict), f"psf-receipt-v1 {obj_field} must be an object: {value}")
    argv = receipt["command_argv"]
    require(isinstance(argv, list) and len(argv) >= 1 and all(words(arg) for arg in argv),
            f"psf-receipt-v1 command_argv must be a non-empty array of strings: {value}")
    require(isinstance(receipt["log_sha256"], str) and bool(SHA64_RE.fullmatch(receipt["log_sha256"])),
            f"psf-receipt-v1 invalid log_sha256: {value}")


def validate_harness_receipt(receipt, value):
    missing = [k for k in HARNESS_RECEIPT_REQUIRED if k not in receipt]
    require(not missing, f"receipt missing required 03-validation-harness fields ({', '.join(missing)}): {value}")
    member(receipt["kind"], RECEIPT_KINDS, f"receipt kind ({value})")
    require(isinstance(receipt["repo_sha"], str) and bool(SHA40_RE.fullmatch(receipt["repo_sha"])),
            f"invalid receipt repo_sha: {value}")
    require(words(receipt["command"]), f"invalid receipt command: {value}")
    require(type(receipt["exit_code"]) is int, f"invalid receipt exit_code: {value}")
    require(words(receipt["started_at"]), f"invalid receipt started_at: {value}")
    wall = receipt["wall_seconds"]
    require(isinstance(wall, (int, float)) and not isinstance(wall, bool) and wall >= 0,
            f"invalid receipt wall_seconds: {value}")
    require(isinstance(receipt["env"], dict), f"invalid receipt env: {value}")
    require(isinstance(receipt["log_sha256"], str) and bool(SHA64_RE.fullmatch(receipt["log_sha256"])),
            f"invalid receipt log_sha256: {value}")


def check_receipt(value, path, incoming, *, legacy_receipts=None, strict_receipts=False):
    require(words(value), "missing receipt path")
    ref = Path(value)
    require(not ref.is_absolute() and ".." not in ref.parts, f"invalid receipt path: {value}")
    if incoming and ref.parent == Path("."):
        ref = path.parent / ref
    parent = path.parent.resolve() if incoming else Path.cwd().resolve()
    resolved = ref.resolve()
    require(resolved.is_relative_to(parent) and ref.is_file(), f"missing or external receipt: {value}")
    if incoming:
        require(resolved.parent == parent and re.fullmatch(r"receipt[^/]*\.json", ref.name),
                f"incoming receipt must be beside entry.json: {value}")
    try:
        raw = ref.read_bytes()
        receipt = json.loads(raw.decode("utf-8"))
    except (ValueError, OSError) as exc:
        raise Invalid(f"unreadable receipt {value}: {exc}") from exc
    require(isinstance(receipt, dict), f"receipt must be a JSON object: {value}")
    junit = receipt.get("junit")
    if junit is not None:
        require(isinstance(junit, dict) and type(junit.get("tests")) is int and junit["tests"] >= 1
                and junit.get("skipped", 0) == 0, f"skip-only, empty or invalid junit: {value}")
    if "schema" in receipt:
        validate_psf_receipt(receipt, value)
    else:
        cwd = Path.cwd().resolve()
        rel_posix = resolved.relative_to(cwd).as_posix() if resolved.is_relative_to(cwd) else None
        digest = hashlib.sha256(raw).hexdigest()
        is_frozen_legacy = (
            legacy_receipts is not None
            and rel_posix is not None
            and legacy_receipts.get(rel_posix) == digest
        )
        if is_frozen_legacy:
            member(receipt.get("kind"), RECEIPT_KINDS, f"legacy receipt kind ({value})")
        elif strict_receipts or legacy_receipts is not None or set(receipt.keys()) != {"junit"}:
            validate_harness_receipt(receipt, value)
    return resolved


def check_runs(entry, path, incoming, *, legacy_receipts=None, strict_receipts=False):
    run = entry["reproduced"]
    require(isinstance(run, dict), "reproduced must be an object")
    member(run.get("at_head"), ["pass", "fail", "not_run"], "at_head")
    member(run.get("on_main"), ["pass", "fail", "not_run", "n/a"], "on_main")
    require(isinstance(run.get("seeds"), list) and all(type(s) is int for s in run["seeds"]),
            "seeds must be an array of integers")
    require(isinstance(run.get("values"), dict), "values must be an object")
    ran = [key for key, status in (("head", run["at_head"]), ("main", run["on_main"]))
           if status in ("pass", "fail")]
    if ran or incoming or entry["verdict"] != "not_validated":
        require(words(run.get("threshold")), "missing threshold")
        require(words(run.get("metric")), "missing metric")
    if entry["verdict"] == "not_validated" and entry["pr"] is not None:
        require(words(entry.get("notes")), "not_validated needs a written reason")
    kw = {"legacy_receipts": legacy_receipts, "strict_receipts": strict_receipts}
    primary = run.get("receipt")
    if primary is not None or entry["verdict"] != "not_validated" or incoming:
        check_receipt(primary, path, incoming, **kw)
    receipts = run.get("receipts", {})
    require(isinstance(receipts, dict), "receipts must be an object")
    for name, value in receipts.items():
        if value is None:
            continue
        for ref in value if isinstance(value, list) else [value]:
            check_receipt(ref, path, incoming, **kw)
    paths = []
    for name in ran:
        value = receipts.get(name) or (primary if len(ran) == 1 else None)
        paths.append(check_receipt(value, path, incoming, **kw))
    require(len(set(paths)) == len(paths), "head and main require distinct receipts")
    if incoming:
        require(run["at_head"] in ("pass", "fail") and run["values"] and len(set(run["seeds"])) >= 5,
                "incoming entry needs its own run, per-seed values and at least five seeds")


def validate_entry(entry, path, in_flight, *, legacy_receipts=None, strict_receipts=False):
    require(isinstance(entry, dict), "expected a JSON object")
    missing = REQUIRED.difference(entry)
    require(not missing, "missing fields: " + ", ".join(sorted(missing)))
    owner, identifier, pr, sha = (entry[k] for k in ("workstream", "id", "pr", "head_sha"))
    require(words(identifier), "id must be a non-empty string")
    incoming = path.parent.parent == INCOMING.resolve() and path.name == "entry.json"
    if incoming:
        match = re.fullmatch(r"(\d{4})(\d{2})(\d{2})-(" + SLUG + ")", path.parent.name)
        require(match, "invalid incoming directory name")
        date(int(match[1]), int(match[2]), int(match[3]))
        require(owner == "incoming" and identifier == "incoming-" + path.parent.name
                and pr is None and sha is None, "invalid incoming identity")
    else:
        member(owner, WORKSTREAMS, "workstream")
        if path.parent == LEDGER.resolve():
            require(path.name == owner + ".jsonl", "ledger filename and workstream must agree")
        if pr is not None:
            require(type(pr) is int and pr > 0 and identifier == f"{owner}-{pr}", "invalid PR identity")
            require(isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{40}", sha), "invalid head_sha")
        else:
            pattern = {"T1": "T1-" + SLUG, "W0": "W0-policy"}.get(owner, "")
            if owner.startswith("A"):
                pattern = owner + "-native-" + SLUG
            require(pattern and re.fullmatch(pattern, identifier), "invalid non-PR identity")
            require(sha is None or (isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{40}", sha)),
                    "invalid non-PR head_sha")
    require(words(entry["claim"]), "empty claim")
    for key, choices in (("seat", SEATS), ("admissibility", ADMISSIBILITY), ("verdict", VERDICTS),
                         ("disposition", DISPOSITIONS),
                         ("pr_action", ACTIONS + (["keep_open"] if in_flight and not incoming else []))):
        member(entry[key], choices, key)
    apps = entry["applications"]
    require(isinstance(apps, list) and all(a in APPLICATIONS for a in apps), "invalid applications")
    if entry.get("route") is not None:
        member(entry["route"], ROUTES, "route")
    if entry["admissibility"] == "admissible_variant":
        require(words(entry.get("variant")), "admissible_variant needs an outside-boundary variant")
    if entry["disposition"] == "reassign":
        member(entry.get("reassign"), WORKSTREAMS, "reassign owner")
        require(pr is not None and entry["reassign"] != owner, "invalid reassignment")
    if pr is None or entry["disposition"] == "reassign":
        require(entry["pr_action"] == "none", "non-PR entries and reassignments require pr_action none")
    if entry["pr_action"] == "merge":
        require(entry["disposition"] == "merge_as_is", "merge requires merge_as_is")
    check_metadata(entry)
    check_runs(entry, path, incoming, legacy_receipts=legacy_receipts, strict_receipts=strict_receipts)


def _collect_ledger_universe(validated_paths, entries):
    known_prs = {e["pr"] for e in entries if e["pr"] is not None}
    known_ids = {e["id"] for e in entries}
    seen_files = {p.resolve() for p in validated_paths if p.exists()}
    if LEDGER.is_dir():
        for ledger_file in sorted(LEDGER.glob("*.jsonl")):
            if ledger_file.resolve() in seen_files:
                continue
            try:
                for row in ledger_file.read_text(encoding="utf-8").splitlines():
                    if not row.strip():
                        continue
                    obj = json.loads(row)
                    if isinstance(obj, dict):
                        if type(obj.get("pr")) is int:
                            known_prs.add(obj["pr"])
                        if isinstance(obj.get("id"), str):
                            known_ids.add(obj["id"])
            except (OSError, ValueError):
                continue
    return known_prs, known_ids


def check_referential_integrity(located_entries, known_prs, known_ids, external_refs):
    errors = []
    valid_prs = known_prs | set(external_refs)
    for path, number, entry in located_entries:
        chain = entry.get("chain")
        if isinstance(chain, dict):
            for dep in chain.get("depends_on") or []:
                if dep not in valid_prs:
                    errors.append(
                        f"{path}:{number}: {entry['id']} has dangling chain.depends_on PR #{dep} "
                        f"(not present in ledger or {LEDGER / EXTERNAL_REFS_FILE})"
                    )
            successor = chain.get("superseded_by")
            if successor is not None and successor not in valid_prs:
                errors.append(
                    f"{path}:{number}: {entry['id']} has dangling chain.superseded_by PR #{successor} "
                    f"(not present in ledger or {LEDGER / EXTERNAL_REFS_FILE})"
                )
        for src in entry.get("sources") or []:
            if src not in known_ids:
                errors.append(
                    f"{path}:{number}: {entry['id']} has dangling sources ledger id {src!r}"
                )
    return errors


def read_entries(paths, in_flight=False, *, strict_receipts=False, check_refs=True):
    result, located, errors, seen = [], [], [], set()
    external_refs = {}
    legacy_receipts = None
    try:
        external_refs = load_external_refs(LEDGER)
    except Invalid as exc:
        errors.append(f"{LEDGER / EXTERNAL_REFS_FILE}:1: {exc}")
    try:
        legacy_receipts = load_legacy_receipts(LEDGER)
    except Invalid as exc:
        errors.append(f"{LEDGER / LEGACY_RECEIPTS_FILE}:1: {exc}")

    for path in paths:
        try:
            require(not path.is_symlink(), "entry must be a regular file")
            resolved = path.resolve()
            if path.suffix == ".jsonl":
                rows = enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            else:
                require(path.name == "entry.json" and resolved.parent.parent == INCOMING.resolve(),
                        "expected a ledger JSONL or research/incoming/<submission>/entry.json")
                rows = [(1, path.read_text(encoding="utf-8"))]
            for number, row in rows:
                try:
                    entry = json.loads(row)
                    validate_entry(
                        entry, resolved, in_flight,
                        legacy_receipts=legacy_receipts,
                        strict_receipts=strict_receipts,
                    )
                    require(entry["id"] not in seen, f"duplicate id: {entry['id']}")
                    seen.add(entry["id"])
                    result.append(entry)
                    located.append((path, number, entry))
                except (OSError, ValueError) as exc:
                    if isinstance(exc, json.JSONDecodeError):
                        number += exc.lineno - 1
                    errors.append(f"{path}:{number}: {exc}")
        except (OSError, ValueError) as exc:
            errors.append(f"{path}:1: {exc}")

    if check_refs and not errors:
        known_prs, known_ids = _collect_ledger_universe(paths, result)
        errors.extend(check_referential_integrity(located, known_prs, known_ids, external_refs))
    return result, errors


def cell(value):
    return " ".join(str(value).splitlines()).replace("|", "\\|")


def questions(entry):
    # The schema puts the owner's actual wording in journal asks. Entries may
    # also carry the question explicitly or spell it out in notes.
    if words(entry.get("question")):
        return entry["question"]
    unlabelled = []
    journal = LEDGER.parent / "journal" / (entry["workstream"] + ".md")
    if journal.exists():
        content = journal.read_text(encoding="utf-8")
        field = r"(?:[-*+][ \t]+)?(?:\*\*)?"
        header = re.search(r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?" + field + r"asks(?:\*\*)?[ \t]*:(?:\*\*)?", content)
        if header:
            end = r"(?im)^[ \t]*(?:#{1,6}[ \t]+|\d{4}-\d\d-\d\d|" + field + r"(?:state|requests)(?:\*\*)?[ \t]*:)"
            section = re.split(end, content[header.end():], maxsplit=1)[0]
            keys = {entry["id"]}
            if entry["pr"] is not None:
                keys.add(f"#{entry['pr']}")
            matches = []
            for line in section.splitlines():
                ask = re.sub(r"^[-*+][ \t]+", "", line.strip())
                refs = re.findall(r"(?<![\w-])[ARTW]\d+-[a-z0-9]+(?:-[a-z0-9]+)*(?![\w-])|#\d+\b", ask)
                if keys.intersection(refs):
                    matches.append(ask)
                elif ask and not refs:
                    unlabelled.append(ask)
            if matches:
                return " ".join(matches)
    notes = entry.get("notes") or ""
    if "?" in notes:
        return notes
    if unlabelled:
        return " ".join(unlabelled)
    return f"See [{entry['workstream']} journal asks](../journal/{entry['workstream']}.md) for the boundary question."


def render_markdown(entries, external_refs=None):
    grouped = defaultdict(list)
    for entry in entries:
        grouped[entry["workstream"]].append(entry)
    lines = ["# Research ledger", "", "Generated by `python scripts/research_ledger.py render`.", ""]
    for owner in WORKSTREAMS:
        if owner not in grouped:
            continue
        lines.extend([f"## {owner}", "", f"[Entries and receipts]({owner}.jsonl)", "",
                      "| ID | PR | Verdict | Seat | Admissibility | Disposition | Applications |",
                      "|---|---|---|---|---|---|---|"])
        for e in sorted(grouped[owner], key=lambda e: (e["pr"] or 0, e["id"])):
            pr = e["pr"]
            cells = [e["id"], f"[#{pr}](https://github.com/HyperGAN/particle-sliders/pull/{pr})" if pr else "—",
                     e["verdict"], e["seat"], e["admissibility"], e["disposition"], ", ".join(e["applications"])]
            lines.append("| " + " | ".join(map(cell, cells)) + " |")
        lines.append("")
    lines.extend(["## Questions for Mikkel", ""])
    pending = [e for e in entries if e["admissibility"] == "needs_mikkel"]
    lines.extend(f"- {e['id']} — {cell(questions(e))}" for e in sorted(pending, key=lambda e: e["id"]))
    if not pending:
        lines.append("None.")
    if external_refs:
        lines.extend([
            "",
            "## Verified External Baseline PRs",
            "",
            "Pre-snapshot merged PRs referenced by `chain.depends_on` (verified in [`external_refs.json`](external_refs.json)):",
            "",
            "| PR | Merge Commit | Branch | Merged | Title |",
            "|---|---|---|---|---|",
        ])
        for pr_num in sorted(external_refs):
            meta = external_refs[pr_num]
            pr_link = f"[#{pr_num}](https://github.com/HyperGAN/particle-sliders/pull/{pr_num})"
            short_sha = f"`{meta['merge_commit'][:12]}`"
            branch = f"`{meta['branch']}`"
            merged_day = meta["merged_at"][:10]
            lines.append("| " + " | ".join(map(cell, [pr_link, short_sha, branch, merged_day, meta["title"]])) + " |")
    entry_label = "entry" if len(entries) == 1 else "entries"
    group_label = "workstream" if len(grouped) == 1 else "workstreams"
    lines.extend(["", "## Counts", "", f"{len(entries)} {entry_label} across {len(grouped)} {group_label}.",
                  "", "| Verdict | Entries |", "|---|---:|"])
    counts = Counter(e["verdict"] for e in entries)
    lines.extend(f"| {v} | {counts[v]} |" for v in VERDICTS)
    return "\n".join(lines) + "\n"


def render(entries, external_refs=None):
    if external_refs is None:
        external_refs = load_external_refs(LEDGER, verify_git=False)
    (LEDGER / "README.md").write_text(render_markdown(entries, external_refs), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    validate = actions.add_parser("validate")
    validate.add_argument("paths", nargs="*", type=Path)
    validate.add_argument("--in-flight", action="store_true",
                          help="allow open source PRs during a workstream replay")
    validate.add_argument("--check-readme", action="store_true",
                          help="fail if docs/research/ledger/README.md differs from render()")
    validate.add_argument("--strict-receipts", action="store_true",
                          help="require full psf-receipt-v1 or 03-validation-harness fields for all non-legacy receipts")
    actions.add_parser("render")
    args = parser.parse_args()
    ledger_paths = sorted(LEDGER.glob("*.jsonl"))
    paths = ledger_paths
    strict_receipts = False
    if args.action == "validate":
        paths = args.paths or ledger_paths + sorted(INCOMING.glob("*/entry.json"))
        strict_receipts = bool(args.strict_receipts or args.check_readme)
    entries, errors = read_entries(
        paths,
        args.action == "render" or args.in_flight,
        strict_receipts=strict_receipts,
    )
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    external_refs = load_external_refs(LEDGER, verify_git=False)
    if args.action == "render":
        render(entries, external_refs)
    else:
        if args.check_readme:
            if args.paths:
                readme_entries, readme_errors = read_entries(
                    ledger_paths, args.in_flight, strict_receipts=strict_receipts,
                )
                if readme_errors:
                    print("\n".join(readme_errors), file=sys.stderr)
                    return 1
            else:
                readme_entries = [e for e in entries if e["workstream"] != "incoming"]
            expected = render_markdown(readme_entries, external_refs)
            readme_path = LEDGER / "README.md"
            if not readme_path.is_file():
                print(f"{readme_path}: missing rendered ledger README.md; run `python scripts/research_ledger.py render`",
                      file=sys.stderr)
                return 1
            actual = readme_path.read_text(encoding="utf-8")
            if actual != expected:
                diff = "".join(difflib.unified_diff(
                    actual.splitlines(keepends=True),
                    expected.splitlines(keepends=True),
                    fromfile=str(readme_path),
                    tofile="rendered",
                    n=2,
                ))
                print(f"{readme_path}: out of date with render(); run `python scripts/research_ledger.py render`\n{diff[:2000]}",
                      file=sys.stderr)
                return 1
        print(f"Valid entries: {len(entries)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
