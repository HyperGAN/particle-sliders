"""Check submission structure at a pinned Git/GitHub PR head, without running the toy."""
import argparse
from datetime import date
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


def output(*args):
    return subprocess.check_output(args, text=True)


def check(pr, target, info):
    if info["number"] != pr:
        raise ValueError("PR number does not match retained metadata")
    head = info["head"]["sha"]
    base = info["base"]["sha"]
    if not all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (head, base)):
        raise ValueError("expected full Git object IDs")
    merge_base = output("git", "merge-base", base, head).strip()
    diff = output("git", "diff", "--name-status", "-z", "--no-renames", merge_base, head)
    fields = iter(diff.rstrip("\0").split("\0") if diff else [])
    files = dict((path, status) for status, path in zip(fields, fields))
    errors = []
    if info["base"]["ref"] != target:
        errors.append(f"expected base {target}, got {info['base']['ref']}")
    body_lines = [line.strip() for line in (info["body"] or "").splitlines() if line.strip()]
    for position, label in enumerate(("Claim", "Verdict", "Seat", "Admissibility")):
        if len(body_lines) <= position or not re.fullmatch(label + r":\s*\S.*", body_lines[position]):
            errors.append(f"PR body line {position + 1} must start with {label} and its value")

    dirs = set()
    for name, status in files.items():
        path = PurePosixPath(name)
        match = re.fullmatch(r"(\d{8})-([a-z0-9]+(?:-[a-z0-9]+)*)", path.parent.name)
        if path.parent.parent != PurePosixPath("research/incoming") or not match:
            errors.append(f"outside an incoming submission: {name}")
            continue
        try:
            date.fromisoformat(match[1][:4] + "-" + match[1][4:6] + "-" + match[1][6:])
        except ValueError:
            errors.append(f"invalid submission date: {path.parent.name}")
        dirs.add((path.parent, match[2]))
        mode = output("git", "ls-tree", head, "--", name).split(maxsplit=1)
        if mode[:1] not in (["100644"], ["100755"]):
            errors.append(f"expected a regular file: {name}")
        if status != "A":
            errors.append(f"expected new file: {name} ({status})")
        if not re.fullmatch(r"receipt[^/]*\.json", path.name) and path.name not in (
            "entry.json", f"test_{match[2].replace('-', '_')}.py"
        ):
            errors.append(f"unexpected submission file: {name}")
    if len(dirs) != 1:
        errors.append(f"expected one submission directory, found {len(dirs)}")
    for directory, slug in dirs:
        for required in ("entry.json", f"test_{slug.replace('-', '_')}.py"):
            if str(directory / required) not in files:
                errors.append(f"missing {directory / required}")
        if not any(PurePosixPath(p).match("receipt*.json") and PurePosixPath(p).parent == directory for p in files):
            errors.append(f"missing receipt beside {directory}/entry.json")
    patch = output("git", "diff", "--unified=0", merge_base, head, "--", "research/incoming")
    if re.search(r"^\+.*(clip_grad|max_norm|PCGrad|CAGrad|eps *=|ema_decay *= *[0-9])", patch, re.M):
        errors.append("optimizer or gradient change in incoming toy")
    return {"pr": pr, "pr_head_sha": head, "base": info["base"]["ref"], "base_sha": base,
            "merge_base": merge_base, "title": info["title"], "files": files, "errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pr", type=int)
    parser.add_argument("--target", default="develop")
    parser.add_argument("--receipt", type=Path, help="replay the structural check with recorded PR metadata")
    args = parser.parse_args()
    if args.receipt:
        metadata = json.loads(args.receipt.read_text())["submission"]
    else:
        metadata = json.loads(output("gh", "api", f"repos/HyperGAN/particle-sliders/pulls/{args.pr}"))
    result = check(args.pr, args.target, metadata)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    sys.exit(1 if result["errors"] else 0)
