# A2. Video and audiovisual recipes

> Workstream ID: `A2`. Layer 2 (best combination per application). Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md) · [inventory.tsv](inventory.tsv).
> Snapshot 2026-12-01, `main` at `9c43637`. Product facts were read from `ltx25-particle-sliders` at `4afeef0`; re-read its README, `backends/ltx25-native/README.md`, `GPU-READINESS.md` and `MEMORY.md` every iteration.

## 1. Goal

Find the combination of admissible techniques that produces the best finished video sliders with the soundtrack preserved, measured natively on GPU on joint audio and video renders, and write it down as a recipe card. "Best" means it beats today's product default on a pre-registered finished-output score across at least 3 training seeds on held-out prompts, with no more accidental damage to frames, motion or audio, with OFF exact and strength monotone. If nothing beats the default, or if no native finished-output score can be built, the card says so and lists what was tried. The ParticleGAN formulation is fixed; every candidate lives outside the boundary in [01](01-admissibility.md).

## 2. Owns

- This repo: `docs/research/recipes/video-av.md`, `docs/research/ledger/A2.jsonl`, `docs/research/receipts/A2/`, `docs/research/journal/A2.md`.
- Branch here: `goal/A2-ledger`, landed as one draft PR ([02](02-research-ledger.md)).
- PRs: none.
- Product repos: branches `research/goal-A2-<slug>` in `ltx25-particle-sliders` (primary) and `minimax-h3-particle-sliders` (secondary). Write only under `research/goal-A2/` and `docs/research/goal-A2/` there. Never touch a default branch or a backend package's source; wrap it from `research/goal-A2/` or put it in `asks:` for Mikkel (00, Shipped code).

## 3. Non-goals

- No change inside the ParticleGAN boundary, no per-prompt formulation, no steering-vector route ([01](01-admissibility.md)).
- No edits to shipped core code (`packages/`, `scripts/`); file needs as `asks:` for Mikkel (00, Shipped code).
- No still-image recipes (A1) and no audio-only recipes (A3 music, A4 speech). Audio here is something to preserve, not a slider target, unless Mikkel asks otherwise.
- No changes to the products' video and audio routing (products.md: "Preserve current video/audio routing").
- No publishing, no default changes.

## 4. Products in scope

| Product | Repo (HyperGAN/) | Native strength site | Status, notes | Role |
| --- | --- | --- | --- | --- |
| LTX 2.5 | ltx25-particle-sliders | Joint native denoising intervals; preserve video/audio routing | Native owner package `backends/ltx25-native`: core 0.15.2, ParticleGAN 0.11.1, model `Lightricks/LTX-2.5-Diffusers@4791a110`, rank-4 text and video connector adapters, audio connectors not adapted. Calculated 2 GPUs 48/80 GiB training, 48/48 sampling. Needs a runner-supplied `OwnedAdmission`. `GPU-READINESS.md` still says native is blocked; settle which is current first. | **Primary** |
| MiniMax H3 | minimax-h3-particle-sliders | Native audiovisual flow intervals | Calculated 2 GPUs 96/96 GiB, 128 GiB host. Core has a legacy `textsliders/minimax_h3_backend.py`. README not read for this brief (not verified). | **Secondary** |

Why LTX primary: it has a native training and render package with scheduled per-interval strength and adaptive strength, published memory profiles, and the smaller GPU footprint of the two. Why MiniMax H3 secondary: a different model family with a native audiovisual flow sampler, so the recipe is not LTX-specific. Both need both GPUs for one run, so every A2 run blocks every other GPU agent; budget accordingly. If a product's calculated profile exceeds free memory, attempt one `stop_after=1` run under the two-GPU lease and record it infeasible only if that attempt fails (receipt kept). MiniMax H3 Image is a separate repo and belongs to A1.

## 5. Baseline

0. Before any scored run, put the section 12 spend ask (call count, cost) in `asks:` ([00](00-goal-loop-contract.md)). Until it is answered, do only zero-cost units: section 6 ledger filter, CPU toy screen, scorer code, panel files, and the unscored feasibility unit below.
1. **Feasibility unit first.** In the LTX checkout, run `ltx25-native check` (source identity only, no model load), confirm the model snapshot and `native-model-lock.json` exist locally, confirm that a runner providing `OwnedAdmission` exists on the host, and compare free GPU memory against `MEMORY.md`. Record each as pass or fail in the journal. Reconcile `GPU-READINESS.md` (blocked) with the native package README (runs natively); if they disagree, believe a successful `stop_after=1` run, not either document.
2. Read the measured rates and scope of the original matched RAW32 results (linked from `backends/ltx25-native/README.md` to the original checkout's `LEARNING-RATES.md`). The new package needs a fresh cohort, so those numbers are a starting point, not a baseline.
3. Default recipe to reproduce: the native package's default adapter set (rank-4 text and video connectors), the measured rates, 32 updates, 768×512, 24 fps, 17 frames, RAW, `ema_decay=None`, constant strength. Concepts: the two public prompt sets in the repo, `smile` (character edit) and `chiaroscuro` (whole-frame lighting).
4. Record: teacher cache fingerprint and lock hash, RAW sha256 per update, rates, budget, strength and schedule.
5. Reproduce at 3 training seeds. Compute `sd_base` per concept. If the baseline shows no effect at 32 updates on either concept, move every arm to 64 updates and journal it before stage 2.

## 6. Candidate pool

Build it every iteration from the ledgers:

```sh
git fetch -q origin main '+refs/heads/goal/*:refs/remotes/origin/goal/*'
for b in origin/main $(git branch -r --list 'origin/goal/*-ledger'); do
  git ls-tree -r --name-only "$b" -- docs/research/ledger | grep '\.jsonl$' |
    while read -r f; do git show "$b:$f" | sed "s|^|$b\t|"; done
done > /tmp/A2-ledgers.tsv
python - video-av /tmp/A2-ledgers.tsv <<'PY'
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

Starting list, **pending ledger**. No open PR targets video directly; these are the general ones most likely to matter here:

| Seat | PR [owner] | Idea for video sliders |
| --- | --- | --- |
| targets | #254 [R7] | Deflate a nuisance subspace (for example audio-conditioning drift) from the target, not the loss. |
| targets | #220 [W1] | Guarded nuisance removal through the endpoint teacher. |
| collection | #408 [R1] | Spend teacher budget at the student's frontier. |
| collection | #251 [W1], #270 [R2] | Audit best-of-N retention; pool-size-aware admission threshold. |
| collection | #313 [R5] | Diversify the teacher pool across scenes. |
| architecture | #253 [W1] | Scoped initialization's first gradient on native LoRA. |
| architecture | #221 [R7] | Choose adapted connector layers by displacement extent (diagnostic). |
| judge | #294 [R2], #260 [R2] | Judge surface-manipulation audit; bidirectional anchors. |
| gate | #323 [R5] | A trait installed in one modality can show in another; audit audio for leakage. |
| gate | #229 [W1] | Reject changed captured teacher tensors on FULL resume. |
| merge | #282, #311 [R6] | Evaluate a composition at the receiver; averaging scale as default. |
| strength | #224, #238 [R7] | Strength chosen against a damage budget; robustness off-distribution. |

Product knobs in the pool: which connectors are adapted (text, video), rank, update budget, rates, constant versus scheduled per-interval gains (`scheduled_render.render` with `step_gains`), activation-gated strength (`adaptive_render.render`, gates a trained RAW; any edit without the adapter is `blocked_steering`). Adapting the audio connectors is a routing change; ask before testing it.

## 7. Combination search

Fixed for every arm: LTX 2.5 distilled variant, 768×512, 24 fps, 17 frames, baseline rates unless an LR arm, matched scoped-init seed, fixed update budget (section 5), RAW, `ema_decay=None`.

- **Stage 0, ledger filter.** As above. Drop `blocked_*`, `needs_mikkel`, `not_reproduced`. Read `R6-rules.json` and `R7-rules.json` under `docs/research/synthesis/`; a layer, init or routing rule below `adopt` may be tested but not placed in Recommended recipe.
- **Stage 1, CPU toy screen.** Run any promoted toy for the seat under `research/toys/*/`; the LTX CPU preview (`backends/ltx25-modern`, synthetic video fields) may also be used to check that an arm runs end to end. Neither adopts or rejects.
- **Stage 2, one factor at a time.** Development panel: 6 prompts per concept (3 people, 3 scenes), one render seed each. Seeds 1 and 2; advance at half the section 8 threshold with no seed below baseline by more than the threshold; then seed 3. At most 4 candidates enter stage 2, ranked by expected effect from their ledger entries.
- **Stage 3, small factorial.** Up to 3 survivors, full 2^3 (8 cells) at 3 seeds. Four factors only with a journal note, as 2^(4-1).
- **Stage 4, held-out confirmation.** Winner, each component alone, baseline, 3 seeds, on 6 fresh prompts per concept written to `research/goal-A2/panels/` before stage 2 and not rendered until now. Strength searched per saved RAW on the development panel ([docs/vibe.md](../vibe.md) section 3): start at 1, probe 0.75 and 1.25, then constant versus early versus late on the native intervals; frozen before held-out.
- **Interaction check.** From stage 4: additive if `W >= 0.8 * sum(c_i)`, overlap if `max(c_i) <= W < 0.8 * sum(c_i)`, interfere if `W < max(c_i)`.
- **Secondary.** Stage 4 winner versus MiniMax H3's own default at 3 seeds, if MiniMax H3 fits; report only.

Budget: at most 24 native training runs across stages 2 to 4. Change with a journal note before the run. Any change that raises paid judge calls (more runs, larger panels, re-judging, re-collection) needs a new yes from Mikkel with the updated count; keep the running tally in the journal and stop Jev-scored work at the approved cap.

## 8. Metrics and thresholds

No finished-output video scorer exists in the LTX repo (not found in its README or docs). Build one in `research/goal-A2/score/` and freeze it before stage 2:

- **Concept strength** (exists as a pattern): the [docs/vibe.md](../vibe.md) question "How clearly does [subject or region] convey [concept]?" asked by Jev on frames 1, 9 and 17 of OFF and ON; effect is the ON minus OFF mean.
- **Accidental damage per frame** (exists as a pattern): the vibe.md damage question on the same frames, plus the frame checks in `packages/particle-sliders-core/src/particle_sliders/alpha_tune_jev.py`.
- **Temporal damage** (missing): a paired question on frames 1 and 17, "Is this the same continuous shot with the same people, or did identity, layout or lighting jump?", calibrated on 6 known-good and 6 deliberately broken clips before use.
- **Audio preservation** (missing): the adapter sits in the shared text encoder, so audio conditioning can change. Measure transcript equality for prompts with speech (Whisper, as in `scripts/blindspot_whisper.py`), loudness difference in dB, and a calibrated "did the soundtrack change character" judgment. ON audio must stay within the OFF-to-OFF variation measured across two render seeds.
- **OFF exactness:** strength 0 versus the base sampler on the same seed. Measure OFF versus OFF reproducibility first; OFF must match within that.
- **Monotonicity:** effect at strength 0, s*/2, s* non-decreasing on at least 2 of 3 seeds.

Pre-registered rules:

- **Adopt (stages 2 and 3):** mean effect at least `max(0.05, sd_base)` above baseline on the 0 to 1 scale, ordering on at least 2 of 3 seeds, damage and temporal-damage means not worse than baseline by more than 0.05, audio preservation passing on every clip that baseline passes.
- **Confirm (stage 4):** the same rule on held-out prompts with `max(0.04, sd_base)`.
- Unmeasured judgments are never zero; re-judge before comparing.

## 9. Validation commands

```sh
ID=A2; APP=video-av; PROD=$HOME/goal-clones/A2/ltx25-particle-sliders   # on research/goal-A2-<slug>
test -d $PROD || git clone https://github.com/HyperGAN/ltx25-particle-sliders $PROD   # 00 Isolation: never $HOME/src
# <arm>: unique per stage and product, for example s2-ltx-rank8, s4-minimax-baseline; it is also the ledger id suffix
ARM=<arm>; SEED=<seed>; SLUG=$ARM-s$SEED
OUT=$HOME/runs/A2/$SLUG; LOG=/tmp/A2-$SLUG.log; REC=docs/research/receipts/A2/native-$SLUG.json
CMD="python $PROD/research/goal-A2/run_arm.py --arm $ARM --seed $SEED --out $OUT"  # wraps ps_ltx25_execution.train, render_latents, decode_saved_boundary <from product README>
nvidia-smi --query-gpu=index,memory.free --format=csv
L=$HOME/.cache/particle-sliders; mkdir -p "$L"; t0=$(date +%s); start=$(date -u +%FT%TZ)
# two-GPU lease: always take gpu0 first, then gpu1, to avoid deadlock with other agents
flock "$L/gpu0.lock" flock "$L/gpu1.lock" env CUDA_VISIBLE_DEVICES=0,1 timeout 7200 \
  bash -c "$CMD" > "$LOG" 2>&1; rc=$?; t1=$(date +%s)
mkdir -p docs/research/receipts/A2
python - "$REC" "$LOG" "$rc" "$t0" "$t1" "$start" "$CMD" "$PROD" "$OUT" "$ARM" "$SEED" <<'PY'
import hashlib, json, subprocess, sys, platform
rec, log, rc, t0, t1, start, cmd, prod, out, arm, seed = sys.argv[1:]
sys.path.insert(0, f"{prod}/research/goal-A2"); from parse_run import parse   # committed parser
head = lambda p: subprocess.check_output(["git", "-C", p, "rev-parse", "HEAD"], text=True).strip()
data = open(log, "rb").read()
p = parse(prod, out if rc == "0" else None)   # pins always; run outputs only when measured
receipt = {"workstream": "A2", "pr": None, "pr_head_sha": None, "test_file": None, "junit": None,
  "kind": "native", "command": cmd, "repo_sha": head("."),
  "product_repo": "HyperGAN/ltx25-particle-sliders", "product_commit": head(prod),
  "core_commit": p["core_commit"], "particlegan": p["particlegan"],
  "teacher_cache_sha256": p.get("teacher_cache_sha256"), "raw_sha256": p.get("raw_sha256"),
  "arm": arm, "training_seeds": [int(seed)], "seeds": [int(seed)],
  "score": p.get("score", {"name": "effect", "per_seed": [], "off": [], "on": []}),
  "strength_schedule": p.get("strength_schedule"), "clip_sha256": p.get("clip_sha256"), "metrics": p.get("metrics", {}),
  "exit_code": int(rc), "wall_seconds": int(t1) - int(t0), "started_at": start,
  "env": {"host": platform.node(), "device": "cuda:0,1"}, "gpus": [0, 1],
  "log_sha256": hashlib.sha256(data).hexdigest(),
  "log_tail": data.decode(errors="replace").splitlines()[-40:], "notes": "lease wait and run time"}
assert "<" not in json.dumps({k: v for k, v in receipt.items() if k != "log_tail"}), "placeholder left"
json.dump(receipt, open(rec, "w"), indent=1)
PY
```

`parse_run.py` is a parser you commit under `research/goal-A2/` in the product repo; never type values by hand. `parse(prod, out)` returns `core_commit` and `particlegan` from the product's pin, and, when `out` is given, the cache and RAW sha256, the strength schedule, each clip's sha256, `score` (03 native form) and per-prompt `metrics` (effect, damage, temporal, audio). A fresh clone has no environment: build it there from the product README. Do not commit MP4 or WAV files; keep them under `$HOME/runs/A2/` and record their sha256 in the receipt. After a two-GPU run, release both locks and do not request the pair again for 10 minutes so single-GPU agents get a turn. Each native arm gets one ledger line in `A2.jsonl`: `id` `A2-native-<arm>` (`<arm>` as in `ARM`, so ids stay unique across stages and products), `pr` null, `disposition` `record`, `pr_action` `none`, `head_sha` the product commit, per-seed `reproduced.values`, one receipt path, `seat` and `admissibility` from the source entry, extra field `sources` with source ledger ids. Run the [03](03-validation-harness.md) formulation guard before each push here.

## 10. Recipe card format

`docs/research/recipes/video-av.md`, these headings in order: `## Scope` (products, commits, date), `## Baseline` (section 5 record, per-seed scores, `sd_base`, feasibility results), `## Recommended recipe` (seat, setting, ledger ids, product flag or config), `## Native receipts` (arm, seed, effect, damage, temporal, audio, strength, RAW sha256, receipt path), `## Interaction check` (component gains, winner gain, and one line `verdict: additive`, `verdict: overlap`, `verdict: interfere` or `verdict: n/a (no winner)`, the last only when Recommended recipe says "nothing beat the default"), `## OFF and strength` (OFF evidence, monotonicity, released strength and per-interval gains on the same RAW), `## Secondary and transfer`, `## Tried and rejected`, `## Open questions`. Also a short `## Scorer` note under Scope with the frozen scorer commit and calibration results. Label every row development or held-out.

## 11. Done check

```sh
ID=A2; APP=video-av
# 05 global checks 1, 3, 4, 6 with ID=A2 (A2 owns no PRs and no toys)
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

Plus: the held-out winner meets section 8, or the card states plainly that nothing beat the default (or that no native run was possible and why); a revamp pass changed nothing.

## 12. Likely asks for Mikkel

- Which runner supplies `OwnedAdmission` for LTX native training on the host? (where)
- May A2 hold both GPUs for up to 2 hours at a time, and at what times of day? (yes/no, window)
- Should audio stay a preservation constraint only, or is an audiovisual slider (changing sound with picture) in scope? (choice)
- May A2 test adapting the audio connectors, which changes routing? (yes/no)
- Is the NanoGPT spend for frame and audio judgments acceptable at about 24 runs × 12 clips × 3 frames × 3 questions, plus the 3 baseline runs per concept, scorer calibration, same-day baseline re-judging and any collection-time admission readings, with a cost estimate? (yes/no, or a cap)

## 13. Stop conditions

Beyond [00](00-goal-loop-contract.md):

- **Feasibility fails.** If the model snapshot or admission runner is missing, or the `stop_after=1` attempt fails, record it, write the card's Baseline section with the failure, put the ask in `asks:`, and stop GPU work. CPU work on the scorer may continue against saved clips.
- **GPU contention.** Six Layer-2 agents share two GPUs that also drive the display; A6 is CPU-only, and every A2 run takes both GPUs. Take `gpu0.lock` then `gpu1.lock`, never the reverse. Hold the pair for one run, then release and wait 10 minutes. If the pair wait exceeds 4 hours, do CPU work and journal the wait; if A2 has been unable to get the pair for a day, ask for a scheduled window. If the display freezes, stop GPU work and journal it. Never kill a process you did not start.
- **Scorer not calibrated.** No stage 2 comparison runs until the temporal and audio checks separate the calibration clips (known-good versus broken) on at least 5 of 6 pairs each.
- **Judge outage** over 10% of readings in a run: pause comparisons; re-judge the baseline on the same day as any candidate.
- **No spend yes.** No Jev-scored native run starts before the NanoGPT ask is answered.
