"""List pending W2 intake work and inventory reassignments using fetched Git refs."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


REPO = "HyperGAN/particle-sliders"
LOG = Path("docs/research/intake/routing.tsv")
W2 = Path("docs/research/ledger/W2.jsonl")
NON_PAPERS = Path("docs/research/receipts/W2/non-paper.json")
OWNERS = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "A1", "A2", "A3", "A4", "A5", "A6",
          "W0", "W1", "T1"]
HANDOFF_PR = 411


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def lines_at(ref, path):
    check = subprocess.run(["git", "cat-file", "-e", f"{ref}:{path}"], capture_output=True)
    if check.returncode:
        return None
    return git("show", f"{ref}:{path}").splitlines()


def open_prs():
    page = 1
    while True:
        batch = json.loads(subprocess.check_output([
            "gh", "api", f"repos/{REPO}/pulls?state=open&per_page=100&page={page}"
        ]))
        yield from batch
        if len(batch) < 100:
            break
        page += 1


def fingerprint(pr):
    opening = [line.strip() for line in (pr["body"] or "").splitlines() if line.strip()][:4]
    return pr["head"]["sha"], pr["base"]["ref"], pr["base"]["sha"], opening


def reviewed_non_papers(prs, reviews):
    reviewed = {(r["pr"], r["head_sha"], r["base_ref"]) for r in reviews}
    return {p["number"] for p in prs if (p["number"], p["head"]["sha"], p["base"]["ref"]) in reviewed}


def candidates(prs, inventory, rows, checked):
    routed = {int(r["pr"]) for r in rows}
    pending, recheck = [], []
    for pr in prs:
        n, head = pr["number"], pr["head"]
        if n <= 408 or n == HANDOFF_PR or n in inventory or head["ref"].startswith("goal/"):
            continue
        if n not in routed:
            pending.append(n)
        elif checked.get(n) != fingerprint(pr):
            recheck.append(n)
    return sorted(pending), sorted(recheck)


def transfers(inventory, rows, sources):
    owners = dict(inventory)
    owners.update((int(row["pr"]), row["owner"]) for row in rows)
    applied = {row["reason"].split(" in ledger at ")[0] for row in rows}
    remaining = [(holder, sha, entry) for holder, sha, entry in sources if entry.get("reassign")]
    # A receiving ledger can precede its source ledger in workstream order.
    while remaining:
        deferred = []
        for holder, sha, entry in remaining:
            n, target = entry["pr"], entry["reassign"]
            reason = f"{holder} transferred {entry['id']} to {target}"
            if reason in applied:
                continue
            if owners.get(n) != holder:
                deferred.append((holder, sha, entry))
                continue
            if (target not in OWNERS or target == holder or entry["workstream"] != holder
                    or entry["disposition"] != "reassign"):
                raise ValueError(f"invalid reassignment from {holder} at {sha} for #{n}")
            owners[n] = target
            applied.add(reason)
            yield n, target, f"{reason} in ledger at {sha}"
        if len(deferred) == len(remaining):
            break
        remaining = deferred


def owner_entries(base, overrides):
    for owner in OWNERS:
        name = f"goal/{owner}-ledger"
        path = f"docs/research/ledger/{owner}.jsonl"
        refs = [overrides[owner]] if owner in overrides else [f"origin/{name}", base]
        for ref in refs:
            lines = lines_at(ref, path)
            if lines is not None:
                sha = git("rev-parse", ref).strip()
                for line in lines:
                    yield owner, sha, json.loads(line)
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-ref", default="origin/main",
                        help="use the approved #413 integration base before the handoff lands")
    parser.add_argument("--base-ref", default="origin/develop", help="branch with integrated ledgers")
    parser.add_argument("--owner-ref", action="append", default=[], metavar="ID=REF",
                        help="use a specific owner ledger commit during parallel integration")
    parser.add_argument("--apply-reassignments", action="store_true",
                        help="append confirmed owner transfers to the current W2 checkout")
    args = parser.parse_args()
    lines = lines_at(args.inventory_ref, "docs/handoff/inventory.tsv")
    if lines is None:
        sys.exit(f"handoff set not on {args.inventory_ref.removeprefix('origin/')}")
    inventory = {int(r["pr"]): r["owner"] for r in csv.DictReader(lines, delimiter="\t")}
    with LOG.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    checked = {}
    for e in map(json.loads, W2.read_text().splitlines()):
        receipt = json.loads(Path(e["reproduced"]["receipt"]).read_text())
        if receipt.get("submission"):
            checked[e["pr"]] = fingerprint(receipt["submission"])
    prs = list(open_prs())
    non_papers = reviewed_non_papers(prs, json.loads(NON_PAPERS.read_text()))
    pending, recheck = candidates((p for p in prs if p["number"] not in non_papers), inventory, rows, checked)
    overrides = dict(ref.split("=", 1) for ref in args.owner_ref)
    changes = list(transfers(inventory, rows, owner_entries(args.base_ref, overrides)))
    if args.apply_reassignments and changes:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with LOG.open("a") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerows((*row, now) for row in changes)
    summary = {"open_prs": len(prs), "inventory": len(inventory),
               "handoff_exception": HANDOFF_PR, "reviewed_non_papers": sorted(non_papers), "unrouted": pending,
               "recheck_submissions": recheck, "reassignments": changes}
    print(json.dumps(summary, indent=2))
    return int(bool(pending or recheck or (changes and not args.apply_reassignments)))


if __name__ == "__main__":
    sys.exit(main())
