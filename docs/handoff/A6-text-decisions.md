# A6. Text decision recipes

> Workstream ID: `A6`. Layer 2 (best combination per application). Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md) · [inventory.tsv](inventory.tsv).
> Snapshot 2026-12-01, `main` at `9c43637`. Product facts were read from `glide-particle-sliders` at `4fcbfde`; re-read its README, `LEARNING-RATES.md`, `docs/finished-output-learning-rates.md` and `docs/HYPERPARAMETERS.md` every iteration.

## 1. Goal

Find the combination of admissible techniques that produces the best decision sliders: a readout adapter that moves a one-shot two-choice decision toward the intended option by a controllable amount, without flipping decisions it should leave alone, without depending on option order, and with honest probabilities. Measure it natively on the product's CPU runtime and write it down as a recipe card. "Best" means it beats today's product default on a pre-registered, non-saturating decision score across at least 5 training seeds on held-out rows, with no more collateral flips, OFF exact and strength monotone. If nothing beats the default, the card says so and lists what was tried. The ParticleGAN formulation is fixed; every candidate lives outside the boundary in [01](01-admissibility.md).

## 2. Owns

- This repo: `docs/research/recipes/text-decisions.md`, `docs/research/ledger/A6.jsonl`, `docs/research/receipts/A6/`, `docs/research/journal/A6.md`.
- Branch here: `goal/A6-ledger`, one draft PR ([02](02-research-ledger.md)).
- PRs: none.
- Product repo: branches `research/goal-A6-<slug>` in `glide-particle-sliders`. Write only under `research/goal-A6/` and `docs/research/goal-A6/` there.

## 3. Non-goals

- No change inside the ParticleGAN boundary, no per-prompt formulation, no steering-vector route ([01](01-admissibility.md)). The opt-in GLiDE-9B package's recurrent prompt-steering replay is out of scope as a route.
- No edits to shipped core code; file needs as `asks:` for Mikkel (00, Shipped code).
- No generation recipes (A5). No encoder fine-tuning; the product freezes the encoder by design.
- No change to the product's 255-option scope; this product is scoped to two-choice decisions.
- No publishing (the product publishes no weights; keep it that way), no default changes.

## 4. Products in scope

| Product | Repo (HyperGAN/) | Native strength site | Status, notes | Role |
| --- | --- | --- | --- | --- |
| GLiDE (0.4B) | glide-particle-sliders | Scalar for one-shot choice scoring | `fastino/GLiDE-0.4B` at `6bda7ab9`, frozen bidirectional encoder (28 layers, width 1024) with a rank-8 HNDL particle projection on the native `Linear(1024, 255)` readout, 128×4 bank, first two choice logits supervised. Core 0.15.2, ParticleGAN 0.11.1. **CPU only**, FP32, cached encoder rows; 8 GiB host for cache preparation at 512 tokens (22 GiB upper envelope at full context), 4 GiB for cached-head training. Current decision: arms 04 to 07 tie at ON minus OFF 1.0 on the 16 main DEV rows (G 0.001, batch 8, RAW512, horizon 512, seed 7). | **Primary** |
| GLiDE-9B package | glide-particle-sliders (`native9b/`) | n/a | Recurrent prompt-steering replay. | Out of scope (steering) |

There is only one decision product, so there is no secondary of a different architecture. Use two substitutes instead: (1) a second decision concept on GLiDE-0.4B, so the recipe is not tuned to concision, and (2) the readout variants that leave the critic unchanged (`glide-readout-particles`, `glide-normalized-readout-particles-v3`) as an architecture factor. `glide-residual-critic-particles-v2` changes the critic network and is excluded until Mikkel answers the critic-shape ask in section 12 ([01](01-admissibility.md), Unsettled); never run a critic-shape arm without his quoted yes in the journal. Say in the card that cross-architecture transfer is untested.

## 5. Baseline

1. Read GLiDE `README.md`, `LEARNING-RATES.md`, `docs/finished-output-learning-rates.md`, `docs/HYPERPARAMETERS.md`, `docs/EXPERIMENT.md` and the `data/` and `reports/` indexes.
2. Record: backend (v3 normalized readout), rates for the four tied arms, batch, update budget and horizon, seed, cache sha256, readout sha256, RAW sha256, strength.
3. The current metric (concise ON minus OFF over 16 rows) is saturated at 1.0 for the default, so it cannot rank improvements. Re-score the baseline on the section 8 metrics, which keep the current metric as one column.
4. Pick one of the four tied arms as the baseline by a rule written before scoring (lowest D, then lowest bank), and say so. Reproduce it at 5 training seeds (CPU is cheap; [00](00-goal-loop-contract.md) asks for at least 5 on CPU).
5. Decide which rows are development and which are held-out. List every row set in `data/` and every report that already used it for selection. If no fresh set is untouched by selection, build a new held-out set with the product's dataset-builder pattern under `research/goal-A6/data/` before stage 2, and freeze its sha256.
6. Second concept: one more instruction-to-choice distillation the product's data builders can express (for example "prefer the option that admits uncertainty"), with its own development and held-out rows.

## 6. Candidate pool

```sh
git fetch -q origin main '+refs/heads/goal/*:refs/remotes/origin/goal/*'
for b in origin/main $(git branch -r --list 'origin/goal/*-ledger'); do
  git ls-tree -r --name-only "$b" -- docs/research/ledger | grep '\.jsonl$' |
    while read -r f; do git show "$b:$f" | sed "s|^|$b\t|"; done
done > /tmp/A6-ledgers.tsv
python - text-decisions /tmp/A6-ledgers.tsv <<'PY'
import json, sys
app, path = sys.argv[1:]
best = {}
for line in open(path):
    branch, raw = line.rstrip("\n").split("\t", 1)
    if not raw.strip(): continue
    e = json.loads(raw)
    if e["admissibility"] in ("admissible", "admissible_variant") and e["seat"] != "none" \
       and (app in e["applications"] or "all" in e["applications"]):
        if e["id"] not in best or branch == "origin/main":
            best[e["id"]] = (branch, e)
for i, (b, e) in sorted(best.items()):
    print(i, e["seat"], e["verdict"], e["admissibility"], "main" if b == "origin/main" else "branch", sep="\t")
PY
```

Screen branch entries if useful; cite only entries on `main`. Read `docs/research/synthesis/R*.md` where present. For `admissible_variant`, test the `variant`.

Starting list, **pending ledger**:

| Seat | PR [owner] | Idea for decision sliders |
| --- | --- | --- |
| strength | #255 [R2] | Order-averaged, calibrated probabilities halve calibration error; average both option orders at inference. |
| export | #328 [R2] | Gate an exported head on decisions over ~200 smallest-margin held-out probes, not on accuracy. |
| gate | #300 [R2] | Certify any change on selection churn, not accuracy. |
| gate | #271 [R2] | Presentation audit: option-order swap, label permutation, irrelevant detail; watch probability movement, not only flips. |
| judge | #274, #252 [R2] | Conventions belong in option labels; check per-subset error after calibration. |
| judge | #260 [R2] | Remove anchor-direction bias by bidirectional reading. |
| gate | #270 [R2], #363 [R1] | Pool-size-aware thresholds; precision and utility of an answer gate can rank arms in opposite orders. |
| gate | #388 [R3], #215 [R7] | Abstention is not refusal; leakage between decline causes (for a second concept about uncertainty). |
| architecture | #225, #240, #253 [W1] | Input-dependent routing in the particle projection; routed fit through RAW export; scoped init first gradient. |
| collection | #216 [R7], #313 [R5] | Leave-one-behavior-out contrasts for multi-slider racks; diversified row pools. |
| targets | #254 [R7] | Deflate a nuisance (option position) from the target, not the loss (variant). |
| merge | #282, #311, #402 [R6] | Receiver-anchored composition; averaging scale; label-free merge scale for decision racks. |
| strength | #224 [R7] | Strength chosen against a budget of collateral flips on control rows. |

Product knobs in the pool: readout backend variant (not the critic variant, see section 12), rank, bank shape, batch, update budget and horizon, rates, which logits receive supervision (first two only, by design), strength.

## 7. Combination search

Fixed for every arm: GLiDE-0.4B at `6bda7ab9`, CPU FP32, the cached encoder rows from one `prepare` run (same cache sha256 for every arm that does not change collection), baseline rates unless an LR arm, matched seeds, RAW512 on horizon 512, `ema_decay=None`.

- **Stage 0, ledger filter.** As above. Read `R6-rules.json` and `R7-rules.json` under `docs/research/synthesis/`; a layer, init or routing rule below `adopt` may be tested but not placed in Recommended recipe. Exclude the `glide-residual-critic-particles-v2` backend until the section 12 critic ask is answered yes.
- **Stage 1, CPU toy screen.** Promoted toys for the seat under `research/toys/*/`, especially R2's judge and gate toys. A toy reorders the queue; it never adopts or rejects.
- **Stage 2, one factor at a time.** Development rows per concept (the 16 main DEV rows plus their correctness-control and unrelated rows). Seeds 1 to 5. A candidate passes on the full section 8 rule; no two-seed pre-screen is needed on CPU.
- **Stage 3, small factorial.** Up to 4 survivors; full 2^4 (16 cells) is affordable on CPU, 5 seeds each.
- **Stage 4, held-out confirmation.** Winner, each component alone, baseline, 5 seeds, on the frozen held-out rows from section 5. Strength searched per saved RAW on development rows ([docs/vibe.md](../vibe.md) section 3; scalar only, since schedules reduce to a scalar here), then frozen.
- **Interaction check.** From stage 4 margin gains: additive if `W >= 0.8 * sum(c_i)`, overlap if `max(c_i) <= W < 0.8 * sum(c_i)`, interfere if `W < max(c_i)`.
- **Second concept.** Stage 4 winner versus baseline on the second concept, 5 seeds; report it.
- **Live check.** The winner's exported head attached to the real encoder with `glide-particle-sliders live-check`, which the product requires before any default.

Budget: at most 200 CPU training runs. Change with a journal note before the run.

## 8. Metrics and thresholds

All metrics are computed from the first two native choice logits on matched ON and OFF rows; none needs a judge. Build the scorer under `research/goal-A6/score/` and freeze it before stage 2.

- **Intended flip rate** (exists, saturates): share of target rows where ON picks the intended option, minus OFF.
- **Intended margin** (new, non-saturating): mean change in (intended logit minus other logit), ON minus OFF, averaged over both option orders.
- **Order consistency** (new): share of scenarios whose content choice is the same in both option orders, ON.
- **Collateral flips** (exists as rows, unscored today): flips on correctness-control and unrelated rows, ON versus OFF.
- **Calibration** (new): expected calibration error of the two-way softmax on rows with an objective answer (correctness controls), 10 equal-count bins, ON versus OFF.
- **OFF exactness:** strength 0 returns the native readout logits bit for bit (the product states that outer strength zero bypasses the effect).
- **Monotonicity:** intended margin at strength 0, 0.5, 1 non-decreasing on at least 4 of 5 seeds.

Pre-registered rules:

- **Adopt (stages 2 and 3):** intended margin at least `max(0.10 × baseline margin, sd_base)` above baseline, ordering on at least 4 of 5 seeds, intended flip rate not below baseline, order consistency not below baseline by more than 1 scenario, collateral flips not above baseline by more than 1 row, ECE not above baseline by more than 0.01.
- **Confirm (stage 4):** the same rule on held-out rows, and `live-check` passing.

## 9. Validation commands

```sh
ID=A6; APP=text-decisions; PROD=$HOME/goal-clones/A6/glide-particle-sliders   # on research/goal-A6-<slug>
test -d $PROD || git clone https://github.com/HyperGAN/glide-particle-sliders $PROD   # 00 Isolation: never $HOME/src
# <arm>: unique per stage and product, for example s2-glide-rank16, s4-glide-baseline; it is also the ledger id suffix
ARM=<arm>; SEED=<seed>; SLUG=$ARM-s$SEED
OUT=$HOME/runs/A6/$SLUG; LOG=/tmp/A6-$SLUG.log; REC=docs/research/receipts/A6/native-$SLUG.json
CMD="$PROD/.venv/bin/python $PROD/research/goal-A6/run_arm.py --arm $ARM --seed $SEED \
  --cache $PROD/artifacts/cache.pt --readout $PROD/artifacts/readout.pt --out $OUT"   # wraps the product experiment path <from product README>
t0=$(date +%s); start=$(date -u +%FT%TZ)
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nice -n 10 timeout 7200 \
  bash -c "$CMD" > "$LOG" 2>&1; rc=$?; t1=$(date +%s)
mkdir -p docs/research/receipts/A6
python - "$REC" "$LOG" "$rc" "$t0" "$t1" "$start" "$CMD" "$PROD" "$OUT" "$ARM" "$SEED" <<'PY'
import hashlib, json, subprocess, sys, platform
rec, log, rc, t0, t1, start, cmd, prod, out, arm, seed = sys.argv[1:]
sys.path.insert(0, f"{prod}/research/goal-A6"); from parse_run import parse   # committed parser
head = lambda p: subprocess.check_output(["git", "-C", p, "rev-parse", "HEAD"], text=True).strip()
data = open(log, "rb").read()
p = parse(prod, out if rc == "0" else None)   # pins always; run outputs only when measured
receipt = {"workstream": "A6", "pr": None, "pr_head_sha": None, "test_file": None, "junit": None,
  "kind": "native", "command": cmd, "repo_sha": head("."),
  "product_repo": "HyperGAN/glide-particle-sliders", "product_commit": head(prod),
  "core_commit": p["core_commit"], "particlegan": p["particlegan"],
  "teacher_cache_sha256": p.get("teacher_cache_sha256"), "raw_sha256": p.get("raw_sha256"),
  "arm": arm, "training_seeds": [int(seed)], "seeds": [int(seed)],
  "score": p.get("score", {"name": "margin", "per_seed": [], "off": [], "on": []}),
  "strength": p.get("strength"), "metrics": p.get("metrics", {}),
  "exit_code": int(rc), "wall_seconds": int(t1) - int(t0), "started_at": start,
  "env": {"host": platform.node(), "device": "cpu"}, "gpus": [],
  "log_sha256": hashlib.sha256(data).hexdigest(),
  "log_tail": data.decode(errors="replace").splitlines()[-40:], "notes": ""}
assert "<" not in json.dumps({k: v for k, v in receipt.items() if k != "log_tail"}), "placeholder left"
json.dump(receipt, open(rec, "w"), indent=1)
PY
```

`parse_run.py` is a parser you commit under `research/goal-A6/` in the product repo; never type values by hand. `parse(prod, out)` returns `core_commit` and `particlegan` from the product's pin, and, when `out` is given, `teacher_cache_sha256` (the cached encoder rows' sha256), the RAW sha256, the strength, `score` (03 native form) and `metrics` (per-row margin, flip and collateral, per-scenario order consistency, ECE). A fresh clone has no `.venv` or `artifacts/`: build both there from the product README (`prepare` writes the cache). CPU only: no GPU lease, `gpus` is empty. Run at most 2 arms at once and under `nice`, because other agents use this host's CPU and RAM for their own work. Each native arm gets one ledger line in `A6.jsonl`: `id` `A6-native-<arm>` (`<arm>` as in `ARM`, so ids stay unique across stages and products), `pr` null, `disposition` `record`, `pr_action` `none`, `head_sha` the product commit, per-seed `reproduced.values`, one receipt path, `seat` and `admissibility` from the source entry, extra field `sources` with source ledger ids. Run the [03](03-validation-harness.md) formulation guard before each push here.

## 10. Recipe card format

`docs/research/recipes/text-decisions.md`, these headings in order: `## Scope`, `## Baseline` (section 5 record, the tie-break rule, per-seed metrics, `sd_base`, the row sets and which are held-out), `## Recommended recipe` (seat, setting, ledger ids, product flag or config), `## Native receipts` (arm, seed, margin, flip, order consistency, collateral, ECE, strength, RAW sha256, receipt path), `## Interaction check` (component gains, winner gain, and one line `verdict: additive`, `verdict: overlap`, `verdict: interfere` or `verdict: n/a (no winner)`, the last only when Recommended recipe says "nothing beat the default"), `## OFF and strength` (OFF exactness, monotonicity, released strength on the same RAW, live-check result), `## Secondary and transfer` (second concept; state that cross-architecture transfer is untested), `## Tried and rejected`, `## Open questions`. Add `### Scorer` under Scope. Label every row development or held-out.

## 11. Done check

```sh
ID=A6; APP=text-decisions
# 05 global checks 1, 3, 4, 6 with ID=A6 (no PRs, no toys)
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
assert "### Scorer" in card and "live-check" in card, "scorer or live-check missing"
print("card ok", len(cited), "ids")
PY
```

Plus: the held-out winner meets section 8, or the card says plainly that nothing beat the default; a revamp pass changed nothing.

## 12. Likely asks for Mikkel

- Which of the four tied arms is the baseline, or is the tie-break rule in section 5 acceptable? (choice)
- What second decision concept matters for GLiDE? (choice)
- Is the critic network (v2 residual critic versus v3 normalized readout) fair game as "architecture", given 01 lists the critic penalty but not the critic's shape inside the boundary? (yes/no)
- Is order-averaging both option orders at inference acceptable as the shipped decision, given it doubles encoder cost? (yes/no)

## 13. Stop conditions

Beyond [00](00-goal-loop-contract.md):

- **GPU contention.** A6 needs no GPU. Never take a GPU lease; if a product command tries to use CUDA, it is refused by the product, and that is correct. Keep CPU use polite: at most 2 concurrent arms, `nice -n 10`, and stop starting new arms if host memory falls below 16 GiB free, since GPU agents need host RAM for model loading.
- **Saturation everywhere.** If the margin metric also saturates (every arm at the same value within `sd_base`), stop stage 2, record it, and ask whether to harden the rows (more balanced or adversarial scenarios) before continuing.
- **Held-out leak.** If you discover a held-out row was used in any selection, discard the stage 4 result, rebuild the held-out set, and rerun stage 4.
