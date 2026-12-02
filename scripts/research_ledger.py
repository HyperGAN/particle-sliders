"""Validate research ledger entries and generate the shared Markdown index."""
import argparse
from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
import re
import sys


LEDGER = Path("docs/research/ledger")
INCOMING = Path("research/incoming")
WORKSTREAMS = "W0 W1 W2 R1 R2 R3 R4 R5 R6 R7 T1 A1 A2 A3 A4 A5 A6".split()
SEATS = "collection targets architecture lr_budget judge gate merge strength export removal none".split()
ADMISSIBILITY = "admissible admissible_variant blocked_formulation blocked_steering needs_mikkel".split()
VERDICTS = "proven partial not_reproduced not_validated unresolved".split()
DISPOSITIONS = "promote_toy ledger_only superseded rework_to_core reassign merge_as_is record".split()
APPLICATIONS = "image video-av music speech text-generation text-decisions all".split()
ACTIONS = "close merge merge_replacement none".split()
ROUTES = "steering targets architecture strength layer diagnostic collection merge".split()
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
    return isinstance(value, str) and value.strip()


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


def check_receipt(value, path, incoming):
    require(words(value), "missing receipt path")
    ref = Path(value)
    require(not ref.is_absolute() and ".." not in ref.parts, f"invalid receipt path: {value}")
    if incoming and ref.parent == Path("."):
        ref = path.parent / ref
    parent = path.parent.resolve() if incoming else Path.cwd()
    require(ref.resolve().is_relative_to(parent) and ref.is_file(), f"missing or external receipt: {value}")
    if incoming:
        require(ref.resolve().parent == parent and re.fullmatch(r"receipt[^/]*\.json", ref.name),
                f"incoming receipt must be beside entry.json: {value}")
    try:
        receipt = json.loads(ref.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise Invalid(f"unreadable receipt {value}: {exc}") from exc
    require(isinstance(receipt, dict), f"receipt must be a JSON object: {value}")
    junit = receipt.get("junit")
    if junit is not None:
        require(isinstance(junit, dict) and type(junit.get("tests")) is int and junit["tests"] >= 1
                and junit.get("skipped", 0) == 0, f"skip-only, empty or invalid junit: {value}")
    return ref.resolve()


def check_runs(entry, path, incoming):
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
    primary = run.get("receipt")
    if primary is not None or entry["verdict"] != "not_validated" or incoming:
        check_receipt(primary, path, incoming)
    receipts = run.get("receipts", {})
    require(isinstance(receipts, dict), "receipts must be an object")
    for name, value in receipts.items():
        if value is None:
            continue
        for ref in value if isinstance(value, list) else [value]:
            check_receipt(ref, path, incoming)
    paths = []
    for name in ran:
        value = receipts.get(name) or (primary if len(ran) == 1 else None)
        paths.append(check_receipt(value, path, incoming))
    require(len(set(paths)) == len(paths), "head and main require distinct receipts")
    if incoming:
        require(run["at_head"] in ("pass", "fail") and run["values"] and len(set(run["seeds"])) >= 5,
                "incoming entry needs its own run, per-seed values and at least five seeds")


def validate_entry(entry, path, in_flight):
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
    check_runs(entry, path, incoming)


def read_entries(paths, in_flight=False):
    result, errors, seen = [], [], set()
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
                    validate_entry(entry, resolved, in_flight)
                    require(entry["id"] not in seen, f"duplicate id: {entry['id']}")
                    seen.add(entry["id"])
                    result.append(entry)
                except (OSError, ValueError) as exc:
                    if isinstance(exc, json.JSONDecodeError):
                        number += exc.lineno - 1
                    errors.append(f"{path}:{number}: {exc}")
        except (OSError, ValueError) as exc:
            errors.append(f"{path}:1: {exc}")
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


def render(entries):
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
    entry_label = "entry" if len(entries) == 1 else "entries"
    group_label = "workstream" if len(grouped) == 1 else "workstreams"
    lines.extend(["", "## Counts", "", f"{len(entries)} {entry_label} across {len(grouped)} {group_label}.",
                  "", "| Verdict | Entries |", "|---|---:|"])
    counts = Counter(e["verdict"] for e in entries)
    lines.extend(f"| {v} | {counts[v]} |" for v in VERDICTS)
    (LEDGER / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    validate = actions.add_parser("validate")
    validate.add_argument("paths", nargs="*", type=Path)
    validate.add_argument("--in-flight", action="store_true",
                          help="allow open source PRs during a workstream replay")
    actions.add_parser("render")
    args = parser.parse_args()
    paths = sorted(LEDGER.glob("*.jsonl"))
    if args.action == "validate":
        paths = args.paths or paths + sorted(INCOMING.glob("*/entry.json"))
    entries, errors = read_entries(paths, args.action == "render" or args.in_flight)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    if args.action == "render":
        render(entries)
    else:
        print(f"Valid entries: {len(entries)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
