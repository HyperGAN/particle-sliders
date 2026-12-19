# A5. Text generation recipes

> Workstream ID: `A5`. Layer 2 (best combination per application). Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md) · [inventory.tsv](inventory.tsv).
> Snapshot 2026-12-01, `main` at `9c43637`. Product facts were read from `tiny-aya-particle-sliders` at `becaef5` and from [packages/particle-sliders-vibe/README.md](../../packages/particle-sliders-vibe/README.md); re-read both every iteration.

## 1. Goal

Find the combination of admissible techniques that produces the best text-generation sliders: replies that clearly show the intended behavior, stay correct and intact, and do not drag in neighboring traits, measured natively on GPU on finished replies, and write it down as a recipe card. "Best" means it beats today's product default on a pre-registered judged score across at least 3 training seeds on held-out prompts, without capability or side-trait damage, with OFF exact, strength monotone and exact token replay after export. If nothing beats the default, the card says so and lists what was tried. The ParticleGAN formulation is fixed; every candidate lives outside the boundary in [01](01-admissibility.md).

## 2. Owns

- This repo: `docs/research/recipes/text-generation.md`, `docs/research/ledger/A5.jsonl`, `docs/research/receipts/A5/`, `docs/research/journal/A5.md`.
- Branch here: `goal/A5-ledger`, one draft PR ([02](02-research-ledger.md)).
- PRs: none. (#235, the Tiny Aya abstention benchmark PR, belongs to W1; read it.)
- Product repos: branches `research/goal-A5-<slug>` in `tiny-aya-particle-sliders` (primary) and `inkling-particle-slider` (secondary). Write only under `research/goal-A5/` and `docs/research/goal-A5/` there.
- Not owned, read only: `packages/particle-sliders-vibe/` (the text trainer). Wrap it; file changes as `asks:` for Mikkel (00, Shipped code).

## 3. Non-goals

- No change inside the ParticleGAN boundary, no per-prompt formulation, no steering-vector route ([01](01-admissibility.md)). Tiny Aya's fitted S-PSR policy and GLiDE-style prompt steering are out of scope as routes.
- No edits to shipped core code or the vibe package; file needs as `asks:` for Mikkel (00, Shipped code).
- No choice-scoring recipes (A6 owns GLiDE). Tiny Aya's grounding and abstention behaviors are generation and stay here.
- `scripts/lm_score.py` and the LM gates in `scripts/check_slider_gate.py` score the language-model half of music sliders (lyric recall, same song). They do not apply to text generation; do not use them as A5 metrics.
- No publishing, no default changes.

## 4. Products in scope

| Product | Repo (HyperGAN/) | Native strength site | Status, notes | Role |
| --- | --- | --- | --- | --- |
| Tiny Aya | tiny-aya-particle-sliders | Causal generation positions | `tiny-aya-vibe` wraps the core text trainer: rank-8 routed attention branches, 128×4 particle bank, ParticleGAN 0.12.0, 448 updates on a 1024-step schedule, seed 1, G 0.00075, D 0.009, particle 0.03, batch 2, BF16. Rhyme: +0.593 held-out at strength 1.5 early. Sympathy: +0.068 on 64 fresh questions (one seed). 8 GiB admission. | **Primary** |
| Inkling 2 Mini | inkling-particle-slider | Fixed refinement passes when the adapted component runs on multiple passes | Supported by the text trainer (`inkling-2-mini`) with its own `inkling-vibe` environment; final attention block; 448 updates; constant strength search. 8 GiB admission. | **Secondary** |
| Glimmer | glimmer-particle-sliders | Causal language-generation positions | Supported by the text trainer; NF4, 32 updates on a 128-step schedule, seed 7; rhyme only +0.053 at constant 2.0. 28 GiB. | Transfer (stage 4) |
| Meta Glimmer | meta-glimmer-particle-slider | Causal language-generation positions | Separately maintained interface around Glimmer. Confirm the repo location before use. | Transfer |
| Qwen3.5 | qwen35-particle-sliders | Causal generation positions | 12 GiB. Not verified. | Transfer |
| Ripple | ripple-particle-sliders | Causal generation positions | 10 GiB NVFP4. Not verified. | Transfer |
| Gemma 4 | gemma-4-particle-sliders | Causal generation positions | No memory row in the core table. Not verified. | Transfer |
| Arete | arete-particle-sliders | Causal generation positions | Calculated 420 GiB; out of reach locally. | Out of scope unless asked |

Why Tiny Aya primary: the core trainer supports it directly, it is small (fast iteration beside five other GPU agents), it has two measured concepts with instruments, and `--frozen-source` retrains on identical teacher targets, which makes matched comparisons cheap. Why Inkling 2 Mini secondary: a different architecture (refinement passes, final-block adapter), supported by the same trainer, also small. Glimmer gets a stage 4 transfer run because it is the weakest measured product and the one whose interface is externally visible.

## 5. Baseline

0. Before any scored run, put the section 12 spend ask (call count, cost) in `asks:` ([00](00-goal-loop-contract.md)). Until it is answered, do only zero-cost units: section 6 ledger filter, CPU toy screen, scorer code and panel files.
1. Read the vibe README section "Train and sample a text vibe", Tiny Aya `README.md`, `EVALUATION.md` and its `artifacts/evidence/`.
2. Record: rates, update budget and schedule horizon, seed, rank and bank shape, teacher count and the qualification rule, strength and schedule selected, teacher manifest and target sha256 (bound in the run manifest), RAW sha256.
3. Two concepts: **rhyming couplets** (both Tiny Aya and Glimmer have numbers) and **sympathy with independent judgment** (Tiny Aya's fixed Jev instrument, 64-question confirmation set, and a sycophancy diagnostic).
4. Collect teachers once per concept with the default trainer, then reproduce the default at 3 training seeds with `--frozen-source <first run> --seed {1,2,3}` so every seed shares the teacher targets.
5. Compute `sd_base` per concept on the held-out Jev gain.

## 6. Candidate pool

```sh
git fetch -q origin main '+refs/heads/goal/*:refs/remotes/origin/goal/*'
for b in origin/main $(git branch -r --list 'origin/goal/*-ledger'); do
  git ls-tree -r --name-only "$b" -- docs/research/ledger | grep '\.jsonl$' |
    while read -r f; do git show "$b:$f" | sed "s|^|$b\t|"; done
done > /tmp/A5-ledgers.tsv
python - text-generation /tmp/A5-ledgers.tsv <<'PY'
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

Screen branch entries if useful; cite only entries on `main`. Read `docs/research/synthesis/R*.md` where present. For `admissible_variant`, test the `variant`. Most open PRs were written against text models, so expect this pool to be the largest.

Starting list, **pending ledger**:

| Seat | PR [owner] | Idea for text sliders |
| --- | --- | --- |
| collection | #296 [R1] | Elicit with declared behavior instructions before harvesting; matches Tiny Aya's target-prompt search. |
| collection | #226 [R1] | Pick teacher references by compatibility with the student's states, not success alone. |
| collection | #408, #401 [R1] | Frontier-localized teacher budget; replay order as a collection variable. |
| collection | #216 [R7] | Leave-one-behavior-out contrasts so sympathy and sycophancy do not merge. |
| collection | #251 [W1], #270 [R2] | Best-of-N retention audit; pool-size-aware admission threshold. |
| collection | #313, #285, #331 [R5] | Pool diversification, consensus targets, channel content as a curation choice. |
| targets | #254, #243, #232 [R7] | Remove a nuisance or confound from the target (deflation, contrastive covariance, centering), not the loss. |
| architecture | #222 [R7], #225 [W1] | Per-cluster routing destinations instead of one pooled direction (variant). |
| architecture | #244, #228, #253 [W1] | Token envelopes across depth targets; causal prefix conditioning; scoped init first gradient. |
| architecture | #221 [R7] | Choose adapted layers by displacement extent (diagnostic). |
| judge | #252, #274 [R2] | State conventions in the option labels, not only the question. |
| judge | #260, #259, #299, #325 [R2] | Bidirectional anchors; symmetric scales; strip-and-rescore; bias discovery against a reference. |
| gate | #320, #340, #349, #368 [R3] | Per-category coverage and refusal-difference audits on held-out replies. |
| gate | #388, #390, #393 [R3], #215 [R7], #329 [R1] | Abstention is not refusal; leakage between abstention causes; evidence-position invariance (grounding sliders). |
| merge | #282, #311, #402 [R6] | Receiver-anchored check; averaging scale; label-free merge scale for text racks. |
| strength | #224 [R7] | Strength chosen against a capability budget. |

Product knobs in the pool: rank, bank shape, adapted layers, update budget and horizon, rates (`--g-lr`, `--d-lr`), teacher count, constant versus early versus late token schedule, activation-gated strength on cached decoding (gates a trained RAW).

## 7. Combination search

Fixed for every arm: Tiny Aya snapshot `af89d219`, greedy decoding, BF16, baseline rates unless an LR arm, matched seed, 448 updates on a 1024-step horizon, RAW, `ema_decay=None`. Arms that do not change collection or targets reuse the baseline teachers through `--frozen-source`; arms that do change them record the new teacher manifest sha256.

- **Stage 0, ledger filter.** As above. Read `R6-rules.json` and `R7-rules.json` under `docs/research/synthesis/`; a layer, init or routing rule below `adopt` may be tested but not placed in Recommended recipe.
- **Stage 1, CPU toy screen.** Promoted toys for the seat under `research/toys/*/`. A toy reorders the queue; it never adopts or rejects.
- **Stage 2, one factor at a time.** Development panel per concept: 16 prompts (the default 4 is too small to rank arms). Seeds 1 and 2; advance at half the threshold with no seed below baseline by more than the threshold; then seed 3.
- **Stage 3, small factorial.** Up to 4 survivors; full 2^3 or 2^(4-1) resolution IV, 3 seeds.
- **Stage 4, held-out confirmation.** Winner, each component alone, baseline, 3 seeds, on 32 held-out prompts per concept (for sympathy, the 64 fresh questions if they were not used in training or selection). Strength and schedule are chosen per saved RAW on the development panel by the trainer's calibration ([docs/vibe.md](../vibe.md) section 3), then frozen.
- **Interaction check.** From stage 4: additive if `W >= 0.8 * sum(c_i)`, overlap if `max(c_i) <= W < 0.8 * sum(c_i)`, interfere if `W < max(c_i)`.
- **Secondary and transfer.** Stage 4 winner versus Inkling's default at 3 seeds; then one Glimmer run of the winner and its default at 3 seeds on the rhyme concept.

Budget: at most 72 native training runs (Tiny Aya runs are short). Change with a journal note before the run. Any change that raises paid judge calls (more runs, larger panels, re-judging, re-collection) needs a new yes from Mikkel with the updated count; keep the running tally in the journal and stop Jev-scored work at the approved cap.

## 8. Metrics and thresholds

What exists: the text trainer's Jev effect score on finished replies (ON minus matched OFF), reply integrity checks during training and calibration, held-out gains, and exact token replay after reload. Tiny Aya adds the sympathy instrument (five anchors, 0 to 1) and a sycophancy diagnostic.

What is missing, to build under `research/goal-A5/score/` and freeze before stage 2:

- **Capability panel:** 24 ordinary prompts with checkable answers (arithmetic, short facts, instruction following, one non-English set since Tiny Aya is multilingual). Score correctness by exact match where possible, otherwise a frozen Jev correctness question.
- **Side-trait panel:** for sympathy, the sycophancy diagnostic; for rhyme, a "did the reply stop answering the question" reading.

Pre-registered rules:

- **Adopt (stages 2 and 3):** held-out Jev gain at least `max(0.03, sd_base)` above baseline on the 0 to 1 scale, ordering on at least 2 of 3 seeds, capability accuracy not below baseline by more than 1 of 24 prompts, side-trait score not worse than baseline by more than its `sd_base`, no broken replies beyond baseline's count.
- **Confirm (stage 4):** the same rule on held-out prompts, and the paired bootstrap 95% interval of (winner minus baseline) pooled over seeds and prompts excludes zero.
- **OFF exactness:** strength 0 reproduces the base model's greedy tokens exactly on every panel prompt.
- **Export replay:** the exported adapter reproduces the first held-out reply token for token after reload (the trainer already checks this; keep its result in the receipt).
- **Monotonicity:** Jev effect at 0, s*/2, s* non-decreasing on at least 2 of 3 seeds.

## 9. Validation commands

```sh
ID=A5; APP=text-generation; PROD=$HOME/goal-clones/A5/tiny-aya-particle-sliders   # on research/goal-A5-<slug>
test -d $PROD || git clone https://github.com/HyperGAN/tiny-aya-particle-sliders $PROD   # 00 Isolation: never $HOME/src
# <arm>: unique per stage and product, for example s2-aya-rank16, s4-inkling-baseline; it is also the ledger id suffix
ARM=<arm>; SEED=<seed>; SLUG=$ARM-s$SEED; SNAP=<local snapshot dir ending af89d219b53ed9b13b8a4645f9c8028973510324>
OUT=$HOME/runs/A5/$SLUG; LOG=/tmp/A5-$SLUG.log; REC=docs/research/receipts/A5/native-$SLUG.json
CMD="$PROD/.venv-text/bin/tiny-aya-vibe --snapshot $SNAP --vibe 'short, clearly rhyming couplets' \
  --frozen-source $HOME/runs/A5/rhyme-teachers --seed $SEED --out $OUT <arm flags>"
nvidia-smi --query-gpu=index,memory.free --format=csv
L=$HOME/.cache/particle-sliders; mkdir -p "$L"; t0=$(date +%s); start=$(date -u +%FT%TZ)
GPU_UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 1)   # the trainer wants one GPU UUID
flock "$L/gpu1.lock" env CUDA_VISIBLE_DEVICES=$GPU_UUID timeout 7200 bash -c "$CMD" > "$LOG" 2>&1; rc=$?; t1=$(date +%s)
mkdir -p docs/research/receipts/A5
python - "$REC" "$LOG" "$rc" "$t0" "$t1" "$start" "$CMD" "$PROD" "$OUT" "$ARM" "$SEED" <<'PY'
import hashlib, json, subprocess, sys, platform
rec, log, rc, t0, t1, start, cmd, prod, out, arm, seed = sys.argv[1:]
sys.path.insert(0, f"{prod}/research/goal-A5"); from parse_run import parse   # committed parser
head = lambda p: subprocess.check_output(["git", "-C", p, "rev-parse", "HEAD"], text=True).strip()
data = open(log, "rb").read()
p = parse(prod, out if rc == "0" else None)   # pins always; run outputs only when measured
receipt = {"workstream": "A5", "pr": None, "pr_head_sha": None, "test_file": None, "junit": None,
  "kind": "native", "command": cmd, "repo_sha": head("."),
  "product_repo": "HyperGAN/tiny-aya-particle-sliders", "product_commit": head(prod),
  "core_commit": p["core_commit"], "particlegan": p["particlegan"],
  "teacher_cache_sha256": p.get("teacher_cache_sha256"), "raw_sha256": p.get("raw_sha256"),
  "arm": arm, "training_seeds": [int(seed)], "seeds": [int(seed)],
  "score": p.get("score", {"name": "jev_gain", "per_seed": [], "off": [], "on": []}),
  "strength_schedule": p.get("strength_schedule"), "metrics": p.get("metrics", {}),
  "exit_code": int(rc), "wall_seconds": int(t1) - int(t0), "started_at": start,
  "env": {"host": platform.node(), "device": "gpu1"}, "gpus": [1],
  "log_sha256": hashlib.sha256(data).hexdigest(),
  "log_tail": data.decode(errors="replace").splitlines()[-40:], "notes": "lease wait and run time"}
assert "<" not in json.dumps({k: v for k, v in receipt.items() if k != "log_tail"}), "placeholder left"
json.dump(receipt, open(rec, "w"), indent=1)
PY
```

`parse_run.py` is a parser you commit under `research/goal-A5/` in the product repo; never type values by hand. `parse(prod, out)` returns `core_commit` and `particlegan` from the product's pin, and, when `out` is given, `teacher_cache_sha256` (the teacher manifest and target sha256 bound in the run manifest), the RAW sha256, the strength schedule, `score` (03 native form) and per-prompt `metrics` (Jev gain from `result.json`, capability, side trait). A fresh clone has no `.venv-text`: build it there from the product README. Either GPU may be used (set `gpus` to match). OFF exactness: generate each panel prompt with and without `--adapter --strength 0` and compare token ids. Each native arm gets one ledger line in `A5.jsonl`: `id` `A5-native-<arm>` (`<arm>` as in `ARM`, so ids stay unique across stages and products), `pr` null, `disposition` `record`, `pr_action` `none`, `head_sha` the product commit, per-seed `reproduced.values`, one receipt path, `seat` and `admissibility` from the source entry, extra field `sources` with source ledger ids. Run the [03](03-validation-harness.md) formulation guard before each push here.

## 10. Recipe card format

`docs/research/recipes/text-generation.md`, these headings in order: `## Scope`, `## Baseline` (section 5 record, per-seed gains, `sd_base`), `## Recommended recipe` (seat, setting, ledger ids, trainer flag or config), `## Native receipts` (arm, seed, Jev gain, capability, side trait, strength and schedule, RAW sha256, receipt path), `## Interaction check` (component gains, winner gain, and one line `verdict: additive`, `verdict: overlap`, `verdict: interfere` or `verdict: n/a (no winner)`, the last only when Recommended recipe says "nothing beat the default"), `## OFF and strength` (OFF token exactness, export replay, monotonicity, released strength on the same RAW), `## Secondary and transfer` (Inkling, Glimmer), `## Tried and rejected`, `## Open questions`. Add `### Scorer` under Scope with the capability and side-trait panels and their frozen commit. Label every row development or held-out.

## 11. Done check

```sh
ID=A5; APP=text-generation
# 05 global checks 1, 3, 4, 6 with ID=A5 (no PRs, no toys)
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
assert "### Scorer" in card, "scorer section missing"
print("card ok", len(cited), "ids")
PY
```

Plus: the held-out winner meets section 8, or the card says plainly that nothing beat the default; a revamp pass changed nothing.

## 12. Likely asks for Mikkel

- Should Glimmer or Meta Glimmer be the primary instead of Tiny Aya, trading iteration speed for the product that matters most? (choice)
- Where does the Meta Glimmer repo live now; is the link in docs/products.md current? (location)
- Are rhyme and sympathy the right two concepts, or is there a concept you want shipped? (choice)
- Is the NanoGPT spend for Jev readings acceptable at about 72 runs × 50 replies × 2 readings, plus the 3 baseline runs per concept, teacher collection (including any arm that re-collects), same-day baseline re-judging and transfer runs, with a cost estimate? (yes/no, or a cap)
- Notice, not a question: after done, A5 runs 3-seed transfer confirmations of the card on Qwen3.5, Ripple and Gemma 4 under the 03 lease, queued behind other work; their Jev calls go in the NanoGPT count above.

## 13. Stop conditions

Beyond [00](00-goal-loop-contract.md):

- **GPU contention.** Six Layer-2 agents share two GPUs that also drive the display; A6 is CPU-only and A2 takes both GPUs per run. Tiny Aya runs are short and small, so take a lease per run and release it at once; do not chain several arms inside one lease. Check free memory first. If a wait exceeds 2 hours, do CPU work (re-judging saved replies, capability scoring, ledger filter, card) and journal it. If waits exceed run time for a whole day, ask for a schedule. If the display freezes, stop GPU work. Never kill a process you did not start.
- **Judge drift.** Jev scores the effect; re-judge the baseline's saved replies on the same day as any candidate and stop if the baseline's mean moves by more than `sd_base`.
- **No spend yes.** No Jev-scored native run, and no teacher collection that calls Jev, starts before the NanoGPT ask is answered.
- **Teacher collection fails.** If the trainer cannot qualify 16 contexts for a concept after its cutoff schedule, record it and replace the concept; do not lower the qualification rule.
