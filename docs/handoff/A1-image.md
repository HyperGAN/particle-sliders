# A1. Image recipes

> Workstream ID: `A1`. Layer 2 (best combination per application), plus Layer-1 cleanup of four Anima toy PRs (section 14). Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md) · [inventory.tsv](inventory.tsv).
> Snapshot 2026-12-01, `main` at `9c43637`. Product facts were read from `anima-particle-sliders` at `9f0e187`; re-read the product README and VIBE.md every iteration, they change often.

## 1. Goal

Find the combination of admissible techniques (collection, targets, architecture, learning rate and budget, judges, gates, merging, strength) that produces the best finished images for image sliders, measured natively on GPU with the product's own finished-output score, and write it down as a recipe card that any image product can adopt. "Best" means it beats today's product default on a pre-registered score across at least 3 training seeds on held-out cases, without more accidental damage, with OFF exact and strength monotone. If nothing beats the default, the card says so and lists what was tried. The ParticleGAN formulation is fixed; every candidate lives outside the boundary in [01](01-admissibility.md).

## 2. Owns

- This repo: `docs/research/recipes/image.md`, `docs/research/ledger/A1.jsonl`, `docs/research/receipts/A1/`, `docs/research/journal/A1.md`, `research/toys/A1/`.
- Branch here: `goal/A1-ledger`, landed as one draft PR ([02](02-research-ledger.md), "Ledger PR").
- PRs (from [inventory.tsv](inventory.tsv)): #321, #378, #383, #387. Cleanup in section 14.
- Product repos: branches `research/goal-A1-<slug>` in `anima-particle-sliders` (primary) and the secondary chosen in section 4. Write only under `research/goal-A1/` and `docs/research/goal-A1/` of each product repo. Never touch a product's default branch or its `lumen_studio/` (or equivalent) source; if a run needs a source change, write a wrapper under `research/goal-A1/` or put it in `asks:` for Mikkel (00, Shipped code).

## 3. Non-goals

- No change inside the ParticleGAN boundary, no per-prompt formulation, no steering-vector route ([01](01-admissibility.md)).
- No edits to shipped core code (`packages/`, `scripts/`). Needs go to `asks:` for Mikkel (00, Shipped code).
- No video, audiovisual or RGBA-layer recipes (A2 owns video; layer workflows of Ming and Qwen Image are transfer checks only).
- No publishing of weights, no change to a product's released default. The card recommends; Mikkel decides.
- Not cleaning up PRs other than the four in section 14 and any PR W2 routes to A1 in `routing.tsv` (treat those exactly like section 14).

## 4. Products in scope

Strength sites are from [docs/products.md](../products.md). Memory is the largest calculated profile in [docs/memory-requirements.md](../memory-requirements.md), useful for GPU planning.

| Product | Repo (HyperGAN/) | Native strength site | Status, notes | Role |
| --- | --- | --- | --- | --- |
| Anima | anima-particle-sliders | Denoising intervals; early for Candlelit RAW256 | Most measured product: `anima-vibe-train`, working Boss score, 38-arm leaderboard, ParticleGAN 0.12.0, core 0.15.3. Default `--gpu-cap-gib 19`. | **Primary** |
| Klein | klein-particle-sliders | Native flow intervals | Different model family and sampler from Anima; 24 GiB sampling profile, cheapest flow product. Native trainer not verified. | **Secondary** (provisional) |
| Supra | supra-particle-sliders | Denoising intervals | 8 GiB, 256 px. Fallback secondary if Klein has no native trainer. | Transfer |
| Krea2 | krea2-particle-sliders | Denoising intervals | 60 GiB training profile. | Transfer |
| FLUX | flux-particle-sliders | Native packed flow intervals | 160 GiB at 1024 px; too large to iterate beside other agents. | Transfer |
| Iris | iris-particle-sliders | Denoising intervals | 80 GiB. | Transfer |
| Z-Image | zimage-particle-sliders | Denoising intervals | 144 GiB staged. | Transfer |
| Qwen Image | qwen-image-particle-sliders | Denoising intervals in image or layer workflow | 196 GiB dense fallback; RGBA layers out of scope. | Transfer |
| Ming | ming-particle-sliders | Native image or layer generation stage | RGBA; 132 GiB. | Transfer |
| P-H3 Image | p-h3-image-particle-sliders | Native image denoising intervals | 64 GiB. | Transfer |
| MiniMax H3 Image | minimax-h3-image-particle-sliders | Native PDD solver intervals | Memory table marks it unshipped/local. Separate repo from A2's MiniMax H3 AV. | Transfer |
| MOSS | moss-image-sliders | Denoising intervals | 52 GiB render. | Transfer |
| Stable Diffusion | sd-particle-sliders | none | Retired scaffold, no native renderer. SD1.5 and SD3 retired. | Out of scope |

Why Anima primary: it is the only image product with a frozen teacher cache, a pinned reference per concept, a finished-output score (working Boss score) and a leaderboard of measured recipes, so a candidate can be judged on day one. Why Klein secondary: a different model family and sampler, so a recipe that only works on Anima's model is caught; and it is small enough to share the GPUs. Before the first Klein run, read its README and MEMORY.md; if it has no native trainer and vibe host, switch to Supra and write the switch in the journal. After done, each transfer product gets a confirmation of the final card against its default at 3 training seeds under the 03 lease, queued behind primary and secondary work (no yes needed for GPU time; paid judge calls still need the NanoGPT yes).

## 5. Baseline

Establish today's default per primary product before any comparison.

0. Before any scored run, put the section 12 spend ask (call count, cost) in `asks:` ([00](00-goal-loop-contract.md)). Until it is answered, do only zero-cost units: section 6 ledger filter, CPU toy screen, scorer code, panel files, and section 14.
1. Read Anima `README.md`, `VIBE.md` (sections "Unattended native training", "Original measured settings", "Rate and checkpoint selection"), `docs/final-boss-raw192/default.json`, `docs/leaderboard.md` and `docs/post-training/README.md`.
2. Record in `docs/research/recipes/image.md` under "Baseline": the released default per concept (at 2026-12-01 fresh Final Boss fits start from the late-cues RAW192 rates G 0.00075, D 0.009, particle 0.03, 192 updates, `--boss-targets late-cues`, foreground weight 1.0 / background 0.45, 35% late cue at the last three positions; the working-score board's top row is a RAW512 continuation, so confirm which one is "the default" and ask if unclear), teacher cache fingerprint, RAW sha256, rates, update budget, alpha and schedule, and the score definition with its commit.
3. Use two concepts so the recipe is not tuned to one prompt: **Final Boss** (character edit, working Boss score) and **1990s anime** (whole-frame style, mean matched intended-effect gain). Both have pinned references in `configs/anima/`.
4. Reproduce the baseline once at 3 training seeds (seed 1 is the product default; use 1, 2, 3). `anima-vibe-train` has no `--seed` flag; `lumen_studio/study/training.py` takes `seed=` in its training function. Call it from a wrapper under `research/goal-A1/` rather than editing product source.
5. Record per-seed scores. Compute the between-seed standard deviation `sd_base`. All thresholds in section 8 use `max(fixed, sd_base)`. The post-training board shows 10+ point swings between checkpoints of one recipe, so expect `sd_base` to matter.
6. If the reproduction's mean differs from the product's published number by more than `sd_base`, record that as a finding and keep your measured mean as the baseline.

## 6. Candidate pool

Build it every iteration from the ledgers, not from this list.

```sh
git fetch -q origin main '+refs/heads/goal/*:refs/remotes/origin/goal/*'
for b in origin/main $(git branch -r --list 'origin/goal/*-ledger'); do
  git ls-tree -r --name-only "$b" -- docs/research/ledger | grep '\.jsonl$' |
    while read -r f; do git show "$b:$f" | sed "s|^|$b\t|"; done
done > /tmp/A1-ledgers.tsv
python - image /tmp/A1-ledgers.tsv <<'PY'
import json, sys
app, path = sys.argv[1:]
best = {}
for line in open(path):
    branch, raw = line.rstrip("\n").split("\t", 1)
    if not raw.strip(): continue
    e = json.loads(raw)
    if e["admissibility"] not in ("admissible", "admissible_variant") or e["seat"] == "none":
        continue
    if app not in e["applications"] and "all" not in e["applications"]:
        continue
    if e["id"] not in best or branch == "origin/main":
        best[e["id"]] = (branch, e)
for i, (b, e) in sorted(best.items()):
    print(i, e["seat"], e["verdict"], e["admissibility"], "main" if b == "origin/main" else "branch", sep="\t")
PY
```

Entries only on a branch may be screened; the card may only cite entries on `main` ([05](05-definition-of-done.md)). Also read `docs/research/synthesis/R*.md` where present. For `admissible_variant`, test the entry's `variant`, never the PR's version.

Starting list, **pending ledger** (from the open PRs' "How particle sliders would use this" sections; owner in brackets; admissibility is a guess until the owner's entry exists):

| Seat | PR [owner] | Idea for image sliders |
| --- | --- | --- |
| targets | #378, #383, #387 [A1] | Foreground matte floor is capacity-gated: sweep floor {0.45, 0.65, 1.0} and cross it with rank. |
| targets | #321 [A1] | Paired contexts and background-only deflation ordered mid-pack in a surrogate; weak prior only. |
| targets | #254 [R7] | Deflate an estimated nuisance subspace from the target, not the loss (variant). |
| targets | #220 [W1] | Guarded nuisance removal through the shipped endpoint teacher. |
| collection | #408 [R1] | Spend the teacher budget where the student is at its frontier. |
| collection | #251 [W1] | Audit retained Vibe scores before and after best-of-N selection. |
| collection | #270 [R2] | Pool-size-aware admission threshold; compare with the vibe "lower cutoff by five points" rule. |
| collection | #313, #278 [R5] | Teacher pool diversification and dilution rules. |
| architecture | #253 [W1] | Scoped initialization and the first native LoRA gradient. |
| architecture | #225 [W1], #222 [R7] | Input-dependent routing destinations in the particle projection (variant of per-cluster directions). |
| architecture | #221 [R7] | Choose adapted layers by displacement extent, not separability (diagnostic). |
| judge | #294 [R2] | Surface-manipulation audit of the visual judge before trusting a pool. |
| judge | #260, #259 [R2] | Bidirectional anchors and symmetric score scales for Jev readings. |
| merge | #341, #402, #403 [R6] | Regrouping across Anima's projections; label-free merge scale; data-metric overlap check. |
| strength | #224 [R7] | Strength chosen against a capability or damage budget (frontier). |
| export | #230 [W1] | Fused PEFT export applies a named slider exactly once. |

Also in the pool without a PR: Anima's own knobs (rank, adapted layers, update budget, rate search, constant versus early schedule, activation-gated strength from [docs/strength-schedules.md](../strength-schedules.md)). Activation-gated strength gates a trained RAW; S-PSR or any edit without the adapter is `blocked_steering`.

## 7. Combination search

Fixed for every arm: Anima Turbo v1.1, 512 px, 10 Euler steps, CFG 1, the baseline rates unless the arm is an LR arm, scoped init with matched seed, update budget 192, RAW weights, `ema_decay=None`.

- **Stage 0, ledger filter.** Section 6 query. Drop `blocked_*`, `needs_mikkel`, `not_reproduced`. Keep `partial` only if its admissible part is named. Read `R6-rules.json` and `R7-rules.json` under `docs/research/synthesis/`; a layer, init or routing rule below `adopt` may be tested but not placed in Recommended recipe.
- **Stage 1, CPU toy screen.** Where a promoted toy exists under `research/toys/*/` for the seat, run it at the candidate's setting first. A toy can only reorder the queue, never adopt or reject.
- **Stage 2, one factor at a time.** Each candidate alone against the baseline on the development panel: Final Boss with Anima's 4 search characters (alpha) and 8 ranking characters, and 1990s anime with its 4 search and 4 confirmation prompts. Seeds 1 and 2 first. Advance if the mean beats baseline by at least half the section 8 threshold and no seed is below baseline by more than the threshold; then run seed 3 and apply the full rule.
- **Stage 3, small factorial.** Up to 4 survivors as two-level factors. Use a full 2^3 or a 2^(4-1) resolution IV design (8 cells), 3 seeds each, same panel. Fit main effects and two-factor interactions; pick the best cell.
- **Stage 4, held-out confirmation.** Best cell, each of its components alone, and baseline, 3 seeds each, on 8 fresh Final Boss characters and 8 fresh 1990s anime prompts never used in stages 2 or 3 (write the panel files under `research/goal-A1/panels/` before stage 2 starts and do not open their renders until stage 4). Alpha is searched per saved RAW on the search panel only, per [docs/vibe.md](../vibe.md) section 3, then frozen.
- **Interaction check.** From stage 4: winner gain `W`, component gains `c_i` (each versus baseline). Additive if `W >= 0.8 * sum(c_i)`; overlap if `max(c_i) <= W < 0.8 * sum(c_i)`; interfere if `W < max(c_i)` (then the best single component is the recipe).
- **Secondary.** Run the stage 4 winner and the secondary's own default at 3 seeds on the secondary's panel. Report it; adopt there only if it passes the same rule.

Budget: at most 48 native training runs across stages 2 to 4 before a journal note and an `asks:` line. Panel sizes and the budget may change with a journal note written before the run that uses them. Any change that raises paid judge calls (more runs, larger panels, re-judging, re-collection) needs a new yes from Mikkel with the updated count; keep the running tally in the journal and stop Jev-scored work at the approved cap.

## 8. Metrics and thresholds

Finished-output score, chosen before any run:

- **Final Boss:** Anima's working Boss score (`lumen_studio/study/working_score.py`, `design_score.py`): `effect × quality × (1 − scene recolored)`, pairs discounted for repeated designs, 0 to 100 on the 28-pair panel. Keep the structural verdicts beside it.
- **1990s anime:** mean matched intended-effect gain (ON minus OFF), plus the [docs/vibe.md](../vibe.md) accidental-damage question per image.
- **All arms:** OFF exactness (strength 0 reproduces the base PNG byte for byte; Anima's replay path already proves this for released RAWs), strength monotonicity (effect at α 0, α*/2, α* non-decreasing on at least 2 of 3 seeds), accidental damage (structural fail or unresolved count, recolor share).

Pre-registered rules (write the numbers into each ledger entry's `threshold` before running):

- **Adopt at stage 2 or 3:** Final Boss mean at least `max(3.0, sd_base)` points above baseline, ordering holds on at least 2 of 3 seeds, structural fail plus unresolved count not above baseline's, and the 1990s anime gain not below baseline by more than `max(0.02, sd_base_anime)`.
- **Confirm at stage 4:** the same rule on the held-out panel with `max(2.0, sd_base)`.
- **Damage veto:** any arm whose recolor mean rises by more than 5 points, or with a structural failure on a character the baseline renders intact on all seeds, is rejected regardless of score.
- Missing judgments are unmeasured, never zero. An arm with more than 1 unmeasured image per seed is re-judged before it is compared.

## 9. Validation commands

```sh
ID=A1; APP=image; PROD=$HOME/goal-clones/A1/anima-particle-sliders   # product checkout on research/goal-A1-<slug>
test -d $PROD || git clone https://github.com/HyperGAN/anima-particle-sliders $PROD   # 00 Isolation: never $HOME/src
# <arm>: unique per stage and product, for example s2-anima-matte045, s4-klein-baseline; it is also the ledger id suffix
ARM=<arm>; SEED=<seed>; SLUG=$ARM-s$SEED
OUT=$HOME/runs/A1/$SLUG; LOG=/tmp/A1-$SLUG.log; REC=docs/research/receipts/A1/native-$SLUG.json
CMD="python $PROD/research/goal-A1/train_seeded.py --seed $SEED --vibe 'Final Boss' \
  --model-dir /models/anima-turbo-v11 --out $OUT --device cuda:0 <arm flags>"   # wrapper calls lumen_studio training with seed=
nvidia-smi --query-gpu=index,memory.free --format=csv          # skip if free < product need
mkdir -p "$HOME/.cache/particle-sliders"; t0=$(date +%s); start=$(date -u +%FT%TZ)
flock "$HOME/.cache/particle-sliders/gpu0.lock" env CUDA_VISIBLE_DEVICES=0 timeout 7200 \
  bash -c "$CMD" > "$LOG" 2>&1; rc=$?; t1=$(date +%s)
mkdir -p docs/research/receipts/A1
python - "$REC" "$LOG" "$rc" "$t0" "$t1" "$start" "$CMD" "$PROD" "$OUT" "$ARM" "$SEED" <<'PY'
import hashlib, json, subprocess, sys, platform
rec, log, rc, t0, t1, start, cmd, prod, out, arm, seed = sys.argv[1:]
sys.path.insert(0, f"{prod}/research/goal-A1"); from parse_run import parse   # committed parser
head = lambda p: subprocess.check_output(["git", "-C", p, "rev-parse", "HEAD"], text=True).strip()
data = open(log, "rb").read()
p = parse(prod, out if rc in ("0", "3") else None)   # pins always; run outputs only when measured
receipt = {"workstream": "A1", "pr": None, "pr_head_sha": None, "test_file": None, "junit": None,
  "kind": "native", "command": cmd, "repo_sha": head("."),
  "product_repo": "HyperGAN/anima-particle-sliders", "product_commit": head(prod),
  "core_commit": p["core_commit"], "particlegan": p["particlegan"],
  "teacher_cache_sha256": p.get("teacher_cache_sha256"), "raw_sha256": p.get("raw_sha256"),
  "arm": arm, "training_seeds": [int(seed)], "seeds": [int(seed)],
  "score": p.get("score", {"name": "working_boss", "per_seed": [], "off": [], "on": []}),
  "alpha": p.get("alpha"), "metrics": p.get("metrics", {}),
  "exit_code": int(rc), "wall_seconds": int(t1) - int(t0), "started_at": start,
  "env": {"host": platform.node(), "device": "cuda:0"}, "gpus": [0],
  "log_sha256": hashlib.sha256(data).hexdigest(),
  "log_tail": data.decode(errors="replace").splitlines()[-40:], "notes": "lease wait and run time here"}
assert "<" not in json.dumps({k: v for k, v in receipt.items() if k != "log_tail"}), "placeholder left"
json.dump(receipt, open(rec, "w"), indent=1)
PY
```

`parse_run.py` is a parser you commit under `research/goal-A1/` in the product repo; never type values by hand. `parse(prod, out)` returns `core_commit` and `particlegan` from the product's pin, and, when `out` is given, `teacher_cache_sha256` (from `training-config.json`), `raw_sha256` (`training-selection.json`), `alpha` (`confirmation-selection.json`), and `score` (03 native form: `name`, `per_seed`, `off`, `on`) and `metrics` (per-case values from `outcome.json`). A fresh clone has no environment: build it there from the product README. Exit 3 from `anima-vibe-train` means "measured but short of the reference"; that is a valid result for a comparison, record it.

Each native arm gets one ledger line in `A1.jsonl` using [02](02-research-ledger.md)'s schema: `id` `A1-native-<arm>` (`<arm>` as in `ARM`, so ids stay unique across stages and products), `pr` null, `disposition` `record`, `pr_action` `none`, `head_sha` the product commit, `reproduced.seeds` and `reproduced.values` per seed, `reproduced.receipt` one of the arm's receipts, `seat` and `admissibility` copied from the source entry, and an extra field `sources` listing the source ledger ids. OFF exactness: `anima-vibe-render --outcome $OUT/outcome.json` at strength 0 on two panel prompts and `sha256sum` against the stored OFF PNGs. Run the formulation guard ([03](03-validation-harness.md)) on this repo's branch before each push.

## 10. Recipe card format

`docs/research/recipes/image.md` must contain these headings, in order:

- `## Scope`: application, products, date, core commit, product commits.
- `## Baseline`: section 5 record and per-seed scores, `sd_base`.
- `## Recommended recipe`: one row per component: seat, setting, source ledger id(s), product flag or config that applies it.
- `## Native receipts`: table of arm, seed, score, damage counts, alpha, RAW sha256, receipt path.
- `## Interaction check`: component gains, winner gain, and one line reading exactly `verdict: additive`, `verdict: overlap`, `verdict: interfere` or `verdict: n/a (no winner)`; the last only when Recommended recipe says "nothing beat the default".
- `## OFF and strength`: OFF exactness evidence, monotonicity table, released alpha and schedule measured on the same RAW.
- `## Secondary and transfer`: secondary result; transfer runs if any.
- `## Tried and rejected`: every arm with its ledger id and the reason.
- `## Open questions`: anything for Mikkel or another workstream.

Every result row says whether it is development or held-out.

## 11. Done check

```sh
ID=A1; APP=image
# 05 global checks 1, 3, 4, 5, 6 with ID=A1; check 2 for the four owned PRs and any W2 routes to A1
python - "$ID" "$APP" <<'PY'
import json, os, re, subprocess, sys
ID, APP = sys.argv[1:]
card = open(f"docs/research/recipes/{APP}.md").read()
heads = ["## Scope", "## Baseline", "## Recommended recipe", "## Native receipts", "## Interaction check",
         "## OFF and strength", "## Secondary and transfer", "## Tried and rejected", "## Open questions"]
pos = [card.find(h) for h in heads]; assert all(p >= 0 for p in pos) and pos == sorted(pos), pos
files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "origin/main", "--", "docs/research/ledger"], text=True).split()
on_main = {json.loads(l)["id"] for f in files if f.endswith(".jsonl")
           for l in subprocess.check_output(["git", "show", f"origin/main:{f}"], text=True).splitlines() if l.strip()}
# ledger ids only: not rule labels (R2.rule-3), .json names or goal/ branch names
cited = set(re.findall(r"\b(?<!goal/)(?:(?:R[1-7]|W[0-2]|A[1-6])-\d+|T1-[a-z0-9-]+|A[1-6]-native-[\w-]+)\b", card))
missing = sorted(c for c in cited if c not in on_main and not c.startswith(ID + "-"))
assert not missing, ("cited ids not on main", missing)
for p in re.findall(r"docs/research/receipts/[\w./-]+\.json", card): assert os.path.exists(p), p
sec = card.split("## Interaction check", 1)[1].split("\n## ", 1)[0]
v = re.search(r"^verdict: (additive|overlap|interfere|n/a \(no winner\))$", sec, re.M)
assert v, "no 'verdict:' line in Interaction check"
rec_sec = card.split("## Recommended recipe", 1)[1].split("\n## ", 1)[0]
assert v.group(1) != "n/a (no winner)" or "nothing beat the default" in rec_sec, "n/a verdict but a winner is recommended"
print("card ok", len(cited), "ids")
PY
```

Plus: the card's held-out winner meets section 8 or the card states that nothing beat the default; section 14's Layer-1 checks pass; a revamp pass changed nothing.

## 12. Likely asks for Mikkel

- Which Final Boss row is "the default" to beat: late-cues RAW192 early α 1.15625, or the working-score board's top row? (choice)
- Is the NanoGPT spend for Jev and Mercury Decide readings acceptable at about 48 runs × 24 images × 4 readings, plus the 3 baseline runs, same-day baseline re-judging and any collection-time admission readings, with a cost estimate? (yes/no, or a cap)
- May A1 add a `--seed` flag to `anima-vibe-train` through a product PR, instead of a research wrapper? (yes/no)
- Notice, not a question: after done, A1 runs 3-seed transfer confirmations on Krea2, Iris and MOSS under the 03 lease, queued behind other work; their judge calls go in the NanoGPT count above.
- Close list for #321, #378, #383 and promote #387 as in section 14? (yes/no on the list)

## 13. Stop conditions

Beyond [00](00-goal-loop-contract.md):

- **GPU contention.** Six Layer-2 agents share two GPUs that also drive the display; A6 is CPU-only and A2 needs both GPUs for one LTX run. Hold at most one lease at a time and release it between runs. Check free memory before taking a lease. If a lease wait exceeds 2 hours, switch to CPU work (ledger filter, toy screen, re-reading saved renders with the scorer, writing the card) and journal the wait. If waits exceed run time for a whole day, put a scheduling ask in `asks:`. If the display freezes or another agent's process is starved, stop GPU work and journal it; never kill a process you did not start.
- **Judge outage.** If Jev or Mercury Decide returns errors on more than 10% of readings in a run, stop comparisons until it recovers; do not compare arms judged on different days without re-judging the baseline that day. No Jev-scored native run starts before the NanoGPT ask is answered.
- **Baseline drift.** If the product's released default changes mid-search, re-establish the baseline (section 5) before any further comparison.
- **Noise floor.** If `sd_base` exceeds 10 points, stop and ask whether to raise seeds to 5 or change the panel before spending the stage 2 budget.

## 14. Layer-1 cleanup of owned PRs

Follow [02](02-research-ledger.md), [03](03-validation-harness.md), [04](04-toy-benchmark-standard.md) for these four PRs, exactly as an R workstream would. All four are based on `develop` (stale, ParticleGAN 0.9.5 to 0.10.1 era) and each adds one test under `packages/particle-sliders-core/tests/`. None imports shipped code. The toys train a small MLP or a linear map with Adam or SGD; they mention ParticleGAN only in a skip gate.

| PR | File | Claim (own words) | PR verdict | Seat | Admissibility | Proposed disposition |
| --- | --- | --- | --- | --- | --- | --- |
| #321 | `test_anima_metric_recreation.py` (2510 lines, 45 tests) | A linear surrogate of the Anima Final Boss board does not reproduce its ranking (3 misses, 1 near miss). | not validated | targets | admissible | `ledger_only`; record the two mechanisms it says a surrogate needs (compounding background weight, constant-strength cue gain) in `notes`. |
| #378 | `test_anima_fg45_capacity_probe.py` | A renormalized foreground matte target beats the plain target only when student capacity is limited. | proven | targets | admissible | `superseded` by #383 if its endpoints reproduce #378's numbers on #378's seeds (verify by reading both toys). |
| #383 | `test_fg45_capacity_ladder.py` | The matte advantage shrinks monotonically as capacity grows; the early-checkpoint edge lasts longest. | proven | targets | admissible | `ledger_only` unless its ladder is needed by the stage 3 design. |
| #387 | `test_fg45_floor_capacity.py` | At low capacity, floor 0.45 beats 0.65 beats 0.80; at high capacity the floor does not matter. | proven | targets | admissible | `promote_toy` as `research/toys/A1/test_fg_matte_floor_capacity.py`. It pins A1's decision to cross matte floor with rank in stage 3. |

Work units:

1. Re-run each at head and on main with [03](03-validation-harness.md)'s commands (`git fetch origin pull/N/head:pr/N`, diff against the merge base with `origin/main`, which works for `develop`-based PRs). Write `docs/research/receipts/A1/<PR>-head.json` and `<PR>-main.json`. #321 is marked slow; if it exceeds 1800 s, record `unresolved` with the timeout.
2. Determinism check on main (two runs, identical printed metrics).
3. Read #378, #383 and #387 side by side to settle `chain.superseded_by`; do not trust the PR "chain" lines.
4. Bring #387 to [04](04-toy-benchmark-standard.md): docstring claim with ledger id, sanity arm (floor 0.45 reproduces the narrow endpoint), shuffled-matte control asserted, 5 fixed seeds, named threshold constants equal to the ledger `threshold`, under 120 s on one CPU core (trim samples if needed, keep a full-size reference receipt), `RESEARCH_METRICS_DIR` output, `pytestmark = pytest.mark.research`. Mutation check: set the matte floor to 1.0 (matte equals plain) and confirm the test fails.
5. Write the four ledger entries with `applications: ["image"]` and `production_check` naming the stage 2 or 3 arm that would confirm the claim natively (matte floor × rank on Anima Final Boss).
6. Put the close and promote list in the `goal/A1-ledger` draft PR description, grouped by disposition, and one line in `asks:`.

Validation for this section: 05 checks 1 to 6 with `ID=A1`, including check 2 (`missing: []` for #321, #378, #383, #387), and `CUDA_VISIBLE_DEVICES='' python -m pytest -q research/toys/A1` passing, with the mutation run failing.
