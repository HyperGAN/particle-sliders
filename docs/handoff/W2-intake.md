# W2. Intake contract for new paper tests, routing and the ledger index

> Workstream ID: `W2`. Runs under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md).
>
> **Updated Policy (Locked 2026-12-11):** **`develop`** is the single canonical
> integration and PR target branch (`origin/main` is verified merged into
> `origin/develop` as of `5902fd6e` with 0 unmerged commits). W2's 4-hour local
> cron timer (`pr411-w2-routing.timer`) is **retired** in favor of event-driven
> triggers (GitHub Actions `pull_request` / `push` / `workflow_dispatch` and
> on-demand intake passes).

## Goal

The backlog exists because of how research arrives: the paper-watch loop opens
one PR per paper test, each adding one ~470-line torch-only file to the core's
test folder, and most target the stale `develop`. On 2026-12-01 it was still
opening about ten a day (cycle 49, #408, at 08:20Z). Cleaning the 164 PRs
without changing intake only moves the pile. W2 defines the intake contract
new paper tests must follow, routes every PR opened after the snapshot to an
owning workstream, and keeps the one shared index over all ledgers.

## Owns

- `docs/research/README.md` (what lives in `docs/research/`, how to read the ledgers).
- `docs/research/ledger/README.md` (generated index) and `scripts/research_ledger.py` (validate and render).
- `docs/research/intake/CONTRACT.md` and `docs/research/intake/routing.tsv`.
- `research/incoming/` (the landing area defined below), `research/tools/` and `research/README.md`.
- `.github/PULL_REQUEST_TEMPLATE/paper-test.md` and `.github/workflows/research-ledger.yml`.
- In `pytest.ini`: only the `markers =` entry registering `research`. Nothing else in that file.
- Every PR opened after 2026-12-01T08:21Z until W2 routes it (then the routed owner owns it), except PRs whose head ref starts with `goal/` (or, in a product repo, `research/goal-`): a `goal/<ID>-*` PR belongs to `<ID>` and is never routed or contract-checked.
- `docs/research/ledger/W2.jsonl`, `docs/research/receipts/W2/`, `docs/research/journal/W2.md`. Branch `goal/W2-ledger`; branch `goal/W2-ci-redtest` for the unit 3 red run only.

## Non-goals

- W2 does not judge findings. Routing only.
- W2 does not edit other workstreams' ledgers; the index is rendered from them read-only.
- W2 does not change the paper-watch loop itself (it lives outside this repo). It writes the contract and asks Mikkel to point the loop at it.

## The intake contract (what W2 writes into `docs/research/intake/CONTRACT.md`)

A new paper test PR:

1. Targets **`develop`** (the single canonical integration and PR target branch; `origin/main` is verified merged into `origin/develop`).
2. Adds files only under `research/incoming/<YYYYMMDD>-<slug>/`:
   - `test_<slug>.py` meeting [04](04-toy-benchmark-standard.md) items 1 to 8 and 10 (one claim, planted known answer, control arm, 5 or more seeds, named thresholds, under 120 s, metrics JSON, deterministic, the released ParticleGAN recipe unchanged if it imports `particlegan`);
   - `entry.json`: a ledger entry per [02](02-research-ledger.md) in the incoming form (`id: incoming-<YYYYMMDD>-<slug>`, `workstream: "incoming"`, `pr` and `head_sha` null), `seat` and `admissibility` filled by the author per [01](01-admissibility.md), and `reproduced` filled from its own run with a receipt beside it.
3. Never touches anything outside `research/incoming/`, including any ParticleGAN boundary file.
4. States in the PR body, above everything else: the claim in one sentence, the verdict, the seat, and the admissibility. The long write-up goes below.
5. One PR per test (no batching), so each PR has exactly one routed owner.

A PR from a `goal/<ID>-*` branch is not a paper test: it belongs to `<ID>` and
is never routed or contract-checked.

`research/incoming/` is outside `testpaths`, so incoming toys never slow the
default suite.

## Work units, in order

1. **Land the contract skeleton**: `CONTRACT.md`, the PR template, `research/README.md`, the `research` marker, an empty `routing.tsv` with header `pr	owner	reason	routed_at`.
2. **Write `scripts/research_ledger.py`** with two subcommands:
   - `validate [paths...] [--check-readme] [--strict-receipts]`: checks every `docs/research/ledger/*.jsonl` and `research/incoming/*/entry.json` against the 02 schema and vocabularies (01's seats and admissibility, 02's verdict, disposition and application names), verifies `chain.depends_on` / `chain.superseded_by` / `sources` referential integrity against the ledger and `external_refs.json`, validates all non-legacy receipts against `psf-receipt-v1` or required `03-validation-harness.md` fields (bounding pre-2026-12-11 retained receipts via `legacy_receipts.json`), and with `--check-readme` verifies `docs/research/ledger/README.md` matches `render()`. The incoming form (`incoming-<YYYYMMDD>-<slug>`, `pr` and `head_sha` null) is accepted only under `research/incoming/`. Exit 1 on any error, printing file and line.
   - `render`: writes `docs/research/ledger/README.md`: a table per workstream (id, PR, verdict, seat, admissibility, disposition, applications), one section listing every `needs_mikkel` question across ledgers, verified external baseline PRs, then counts.
   Put its tests in `research/tools/test_research_ledger.py` (owned by W2; `scripts/` has no test folder on `develop`).
3. **CI**: `.github/workflows/research-ledger.yml` fails immediately if `./worktrees` exists in the checkout, runs `python3 scripts/research_ledger.py validate --check-readme`, `python3 -m unittest discover -s research/tools`, and the stdlib `particle-sliders-forge` test/validation/alignment/compile checks. It needs only Python (no torch).
4. **Route new PRs.** On each event-driven intake trigger, list open PRs with number above 408, not in `inventory.tsv` (read with `git show origin/develop:docs/handoff/inventory.tsv`; stop with "handoff set not on develop" if absent) or `routing.tsv`, and whose head ref does not start with `goal/` (filter on `p['head']['ref']`). For each, read the title, body and changed files, choose the owner by seat using the cluster scopes in the R briefs' *Goal* sections (R1 collection and distillation, R2 judges, R3 gates, R4 removal, R5 contamination, R6 merging, R7 adapter geometry; A1 for Anima-only toys), and append a row. Also apply `reassign` fields found in any ledger (a misassigned inventory PR) by appending a routing row; the inventory itself is never edited.
5. **Intake check on new PRs.** For each routed PR, run the contract check (below) and record pass or fail in `W2.jsonl` (one entry per PR, id `W2-<pr>`, rewritten in place on a re-check). W2 does not fix other people's PRs.
6. **Render the index** whenever any ledger changes on `develop`.
7. **Ask Mikkel once** to point the paper-watch loop at `CONTRACT.md`.

## Validation

```sh
# Contract check for PR N (no torch needed for steps 1-3)
N=409
git fetch origin pull/$N/head:pr/$N
BASE=$(gh api repos/HyperGAN/particle-sliders/pulls/$N --jq .base.ref)
test "$BASE" = develop || { echo "FAIL base=$BASE"; exit 1; }
git diff --name-only $(git merge-base origin/develop pr/$N) pr/$N | grep -vE '^research/incoming/[0-9]{8}-[a-z0-9-]+/(test_[a-z0-9_]+\.py|entry\.json|receipt[^/]*\.json)$' \
  && { echo 'FAIL: files outside research/incoming'; exit 1; }
git diff $(git merge-base origin/develop pr/$N) pr/$N -- research/incoming | grep -E '^\+.*(clip_grad|max_norm|PCGrad|CAGrad|eps *=|ema_decay *= *[0-9])' \
  && { echo 'FAIL: optimizer or gradient change in incoming toy'; exit 1; }
# Always place temporary worktrees outside the repository root (never under ./worktrees/)
git worktree add -f ../w2-$N pr/$N && (cd ../w2-$N && python "$OLDPWD/scripts/research_ledger.py" validate research/incoming/*/entry.json)
# record this block's single exit code in W2.jsonl
# step 4 (CPU, needs torch): run the toy twice per 03 and 04, compare metrics, run the mutation check
```

| Unit | Pass |
|---|---|
| 2 | `validate` exits 0 on a hand-written valid entry, 1 on each of: missing field, bad seat, bad admissibility, `keep_open`, receipt path missing. Tests in `research/tools/` cover each case. |
| 2 | `render` output lists every entry of every ledger exactly once (count check). |
| 3 | Green on the W2 draft PR. Red on a second draft PR from `goal/W2-ci-redtest` that adds one broken entry. Then push a commit to that branch that removes the entry, and confirm the run turns green. Leave the branch and the PR open, and put their close and delete in the batched `asks:` list. |
| 4 | Every open PR above #408 whose head ref does not start with `goal/` appears in `routing.tsv` within one iteration of being opened. |
| all | Formulation guard prints `GUARD OK`. |

No GPU work.

## Done check

05's global checks with `ID=W2` (check 2 does not apply), plus:

```sh
python scripts/research_ledger.py validate --check-readme
python - <<'PY'
import csv, subprocess, json, sys
try:
    tsv = subprocess.check_output(["git","show","origin/develop:docs/handoff/inventory.tsv"], text=True)
except subprocess.CalledProcessError:
    sys.exit("handoff set not on develop")
inv = {r["pr"] for r in csv.DictReader(tsv.splitlines(), delimiter="\t")}
rt  = {r["pr"] for r in csv.DictReader(open("docs/research/intake/routing.tsv"), delimiter="\t")}
out = []
page = 1
while True:
    batch = json.loads(subprocess.check_output(["gh","api",f"repos/HyperGAN/particle-sliders/pulls?state=open&per_page=100&page={page}"]))
    out += batch
    if len(batch) < 100: break
    page += 1
unrouted = [p["number"] for p in out if str(p["number"]) not in inv | rt
            and not p["head"]["ref"].startswith("goal/")]
print("unrouted:", unrouted); assert not unrouted
PY
```

**Event-driven cadence (4-hour cron retired):** The legacy 4-hour local
systemd polling timer (`pr411-w2-routing.timer`) is **retired** (2026-12-11) to
eliminate empty maintenance commits and unreviewed routed PRs. Intake checks and
routing passes run strictly on **event-driven triggers** (GitHub Actions
`pull_request` / `push` / `workflow_dispatch` or explicit maintainer invocation)
whenever a PR opens, updates its head, or updates a ledger.

## Hands to other workstreams

- R1 to R7, A1: `routing.tsv` rows are additions to their owned PR set (00, "Isolation").
- Everyone: `scripts/research_ledger.py validate` is the ledger check in 05.
- A1 to A6: the rendered index is the fastest way to build a candidate pool.

## Likely asks for Mikkel

- "Point the paper-watch loop at `docs/research/intake/CONTRACT.md`?"
- "Should new paper tests stop targeting `develop` now, before #373 lands?"

## Stop conditions

00's conditions. W2 never closes a PR for failing the contract; it records the
failure and leaves the PR to its routed owner.
