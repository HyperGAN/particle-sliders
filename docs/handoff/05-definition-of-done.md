# 05. Definition of done

A brief is done when its own *Done check* passes, the global checks below pass
for its outputs, and one revamp pass ([00](00-goal-loop-contract.md)) changed
nothing.

> **Canonical Integration Branch:** All checks and PRs target **`develop`**
> (`origin/main` is verified merged into `origin/develop` as of `5902fd6e` with
> 0 unmerged commits). Never place `git worktree` checkouts inside `./worktrees/`.

## Global checks (every workstream)

Run from a clean checkout of your branch. Replace `<ID>`.

```sh
ID=<ID>
# 1. Ledger parses and every line has the required fields
python - "$ID" <<'PY'
import json, os, sys
ID = sys.argv[1]
req = {"id","workstream","pr","head_sha","claim","verdict","reproduced","seat",
       "admissibility","applications","disposition","pr_action"}
seen = set()
for i, line in enumerate(open(f"docs/research/ledger/{ID}.jsonl"), 1):
    e = json.loads(line)
    miss = req - e.keys(); assert not miss, (i, miss)
    assert e["workstream"] == ID, i
    assert e["id"] not in seen, e["id"]; seen.add(e["id"])
    r = e["reproduced"]; rs = r.get("receipts") or {}
    def ok(path, what):
        assert path and os.path.exists(path), (i, what, "receipt missing")
        j = json.load(open(path)).get("junit")   # native receipts may have none
        if j: assert j.get("tests", 0) >= 1 and j.get("skipped", 0) == 0, (i, what, "receipt is skip-only or empty")
    if e["verdict"] != "not_validated": ok(r.get("receipt"), "receipt")
    ran = [k for k in ("at_head", "on_main") if r.get(k) in ("pass", "fail")]
    for k in ran:   # every pass or fail needs its own receipt; one shared path is enough only when one side ran
        ok(rs.get({"at_head": "head", "on_main": "main"}[k]) or (r.get("receipt") if len(ran) == 1 else None), k)
    for k, v in rs.items():
        for path in ([v] if isinstance(v, str) else (v or [])): ok(path, k)
    if e["verdict"] == "not_validated" and e["pr"] is not None:
        assert (e.get("notes") or "").strip(), (i, "not_validated without a written reason")
    assert e["pr_action"] != "keep_open", (i, "keep_open at done")
print("ledger ok", len(seen))
PY

# 1b. Strict ledger, receipt schema, FK integrity, and README sync check
python scripts/research_ledger.py validate --check-readme

# 2. Every PR assigned to you (inventory + W2 routing) has an entry (Layer 1 only)
# goal/<ID>-* PRs (and product research/goal-*) are never routed and need no entry (00, "Isolation").
python - "$ID" <<'PY'
import csv, io, json, os, re, subprocess, sys
ID = sys.argv[1]
inv = subprocess.run(["git", "show", "origin/develop:docs/handoff/inventory.tsv"], capture_output=True, text=True)
assert inv.returncode == 0, "handoff set not on develop"
mine = {int(r["pr"]) for r in csv.DictReader(io.StringIO(inv.stdout), delimiter="\t") if r["owner"] == ID}
# cohort: count only rows routed at or before the cohort_cutoff in your journal's state: (00, "Stop and escalation")
m = re.search(r"cohort_cutoff:\s*(\S+)", open(f"docs/research/journal/{ID}.md").read()) if os.path.exists(f"docs/research/journal/{ID}.md") else None
cut = m.group(1) if m else None
rt = "docs/research/intake/routing.tsv"
if os.path.exists(rt):
    for r in csv.DictReader(open(rt), delimiter="\t"):
        if r["owner"] == ID:
            if cut is None or r["routed_at"] <= cut: mine.add(int(r["pr"]))   # same ISO UTC format as routed_at
        else: mine.discard(int(r["pr"]))   # reassigned away by W2
have = {json.loads(l)["pr"] for l in open(f"docs/research/ledger/{ID}.jsonl") if l.strip()}
print("missing:", sorted(mine - have)); assert not (mine - have)
PY

# 3. You changed only owned paths (list them from your brief) and no ./worktrees directory exists
test ! -e ./worktrees || { echo "FAIL: in-repo ./worktrees directory is forbidden"; exit 1; }
git diff --name-only $(git merge-base origin/develop HEAD) HEAD

# 4. Formulation guard (03) prints GUARD OK
# 5. Promoted toys pass and fail under mutation (04)
test ! -d research/toys/$ID || CUDA_VISIBLE_DEVICES='' python -m pytest -q research/toys/$ID
# 6. Default suite unaffected: same pass/fail set as origin/develop (pre-existing failures allowed)
CUDA_VISIBLE_DEVICES='' python -m pytest -q packages/particle-sliders-core/tests -p no:cacheprovider -rfE | grep -E '^(FAILED|ERROR)' | sort > /tmp/$ID-mine.txt
[ ${PIPESTATUS[0]} -le 1 ] || echo "pytest exited 2 or more (interrupted, usage or collection error): check fails"
# run the same two lines on a clean origin/develop worktree (outside repo root) into /tmp/$ID-develop.txt, then:
diff /tmp/$ID-develop.txt /tmp/$ID-mine.txt && echo "suite unchanged"
```

Check 3 is checked against the brief's *Owns* list; any path outside it fails
the check. Briefs that can express *Owns* as path prefixes add a grep that
enforces it.

## Layer 1 done (W1, R1 to R7, T1, and A1 for its four PRs)

- Every owned PR has a ledger entry with a re-run receipt (head, and main where it can run) or a written reason it could not run.
- Every entry has `admissibility` and a seat. Every `needs_mikkel` has its question in `asks:`.
- The ledger PR is open as a draft with the full close list in its description, grouped by disposition.
- After Mikkel's yes on the close list: each closed PR links its ledger entry; no owned PR remains open except replacements that are drafts awaiting his merge.

## Layer 2 done (A1 to A6)

- The recipe card exists and every recommendation in it cites ledger ids that are on `develop` (its own `A<n>-native-*` ids land with the card and are exempt), plus native receipts.
- The winning combination beats the current product default on the pre-registered finished-output score across at least 3 training seeds, on held-out cases not used to choose it, or the card says plainly that nothing beat the default and lists what was tried.
- An interaction check is done: the winner's components were also measured alone, and the card's `## Interaction check` section has the line `verdict: additive|overlap|interfere|n/a (no winner)`. `n/a (no winner)` is valid only when the Recommended recipe section says nothing beat the default.
- OFF is exact (strength 0 reproduces the base output bit-for-bit or within the product's stated tolerance) and the released strength is one measured on the same RAW.

## Whole set done

- Inventory PRs: 0 open except W0's decision and approved drafts.
- W2's intake check passes on every PR opened after the snapshot.
- `docs/research/ledger/README.md` renders every ledger and lists every `needs_mikkel` question in one place.
