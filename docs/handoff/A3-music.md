# A3. Music recipes

> Workstream ID: `A3`. Layer 2 (best combination per application). Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md) · [inventory.tsv](inventory.tsv).
> Snapshot 2026-12-01, `main` at `9c43637`. Product facts were read from `music3-particle-sliders` at `c6b5761`; re-read its README, `LEARNING-RATES.md`, `NATIVE-CONTINUOUS.md` and `MEMORY.md` every iteration.

## 1. Goal

Find the combination of admissible techniques that produces the best finished music sliders, measured natively on GPU on rendered audio and confirmed by blind listening, and write it down as a recipe card. "Best" means it beats today's product default on a pre-registered finished-audio score across at least 3 training seeds on held-out captions, still sings the line and stays the same song, with OFF exact and strength monotone. If nothing beats the default, the card says so and lists what was tried. The ParticleGAN formulation is fixed; every candidate lives outside the boundary in [01](01-admissibility.md).

## 2. Owns

- This repo: `docs/research/recipes/music.md`, `docs/research/ledger/A3.jsonl`, `docs/research/receipts/A3/`, `docs/research/journal/A3.md`.
- Branch here: `goal/A3-ledger`, one draft PR ([02](02-research-ledger.md)).
- PRs: none.
- Product repos: branches `research/goal-A3-<slug>` in `music3-particle-sliders` (primary) and `yue2-particle-sliders` (secondary). Write only under `research/goal-A3/` and `docs/research/goal-A3/` there.
- Not owned, read only: `scripts/lm_score.py`, `scripts/check_slider_gate.py`, `scripts/build_ab_session.py`, `scripts/score_ab_session.py`, `eval/listen/`, `scratchpad/listening_protocol.md` (T1). Run the listening tools with `--out` and `--session` pointing outside this repo; never write into `eval/listen/`.

## 3. Non-goals

- No change inside the ParticleGAN boundary, no per-prompt formulation, no steering-vector route ([01](01-admissibility.md)).
- No edits to shipped core code or to T1's paths. File shipped-code needs as `asks:` for Mikkel (00, Shipped code) and needs in T1's paths in `requests:` for T1.
- No speech or audiovisual recipes (A4, A2).
- No retuning of `lm_score.py` thresholds. They were frozen on 2026-09-02 against ears and are vetoes, not scores.
- No publishing, no default changes.

## 4. Products in scope

| Product | Repo (HyperGAN/) | Native strength site | Status, notes | Role |
| --- | --- | --- | --- | --- |
| Music3 | music3-particle-sliders | Prefill and semantic audio frames before the original acoustic decoder | Core 0.15.2, ParticleGAN 0.11.1. Response lifecycle `particle-slider train --interface response`; finished audio via `music3-sample`; rack merge; scheduled and activation-gated semantic strength in [0, 1]. Current selection: cell6 G 1e-6 RAW32, D 0.018, bank 0.03, horizon 128, piano attack-rise ON minus OFF +0.089 over 4 cases. 32 GiB training. | **Primary** |
| YuE2 | yue2-particle-sliders | Causal music-generation positions where the adapter is attached | Core has `yue2_native.py` and many YuE2 scripts and results under `docs/yue2-*`. Finished-audio pipeline calculated at 92 GiB. README not read for this brief (not verified). | **Secondary** |

Why Music3 primary: it has a native finished-audio comparison with a measured selection, the core's LM-half scorer (`lm_score.py`) and listening tools were built in its environment, and it fits on one GPU at 32 GiB. Why YuE2 secondary: a different architecture (one causal generator over music tokens rather than a semantic stage followed by a flow acoustic decoder), so a recipe tied to Music3's stage split is caught. YuE2's finished-audio profile is large; run it only for the stage 4 transfer.

## 5. Baseline

1. Read Music3 `README.md`, `LEARNING-RATES.md` (exact options, all outcomes), `NATIVE-CONTINUOUS.md`, `examples/music3-response.json`.
2. Record: the selected recipe (cell6, G 1e-6, D 0.018, bank 0.03, horizon 128, RAW32), teacher cache fingerprint, RAW sha256, strength and schedule, and the piano attack-rise definition with its commit. Note its limits as the README states them: a separated-stem proxy, four cases, not human-validated.
3. Use two concepts so the recipe is not tuned to one: the piano concept behind the current selection, and one whole-mix concept (for example energy) with a frozen DSP proxy defined before training.
4. Reproduce the default once at 3 training seeds. Compute `sd_base` per concept on the proxy.
5. Run `lm_score.py score` on the baseline renders. Any baseline clip that fails the no-harm certificate is recorded; candidates are compared on the clips the baseline passes.

## 6. Candidate pool

```sh
git fetch -q origin main '+refs/heads/goal/*:refs/remotes/origin/goal/*'
for b in origin/main $(git branch -r --list 'origin/goal/*-ledger'); do
  git ls-tree -r --name-only "$b" -- docs/research/ledger | grep '\.jsonl$' |
    while read -r f; do git show "$b:$f" | sed "s|^|$b\t|"; done
done > /tmp/A3-ledgers.tsv
python - music /tmp/A3-ledgers.tsv <<'PY'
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

| Seat | PR [owner] | Idea for music sliders |
| --- | --- | --- |
| collection | #408 [R1] | Spend teacher budget at the student's frontier. |
| collection | #251 [W1], #270 [R2] | Audit best-of-N retention; pool-size-aware admission threshold. |
| collection | #313, #278 [R5] | Diversify the caption pool; clean-fraction dilution law. |
| targets | #254 [R7] | Deflate a nuisance subspace (arrangement or lyric drift) from the target, not the loss. |
| architecture | #250 [R5] | Rank as a transfer-strength dial for intended and unintended content. |
| architecture | #253 [W1] | Scoped initialization's first gradient. |
| gate | #318 [R5] | A gate that scores a surface criterion on self-generated winners can be gamed; keep `lm_score` as veto only. |
| gate | #323 [R5] | Traits cross modalities; audit lyrics and timbre for leakage. |
| gate | #287 [R3] | Trait-space monitoring separates where magnitude fails. |
| judge | #260, #259 [R2] | Bidirectional anchors and symmetric scales for any judged audio score. |
| merge | #282, #307, #308, #311 [R6] | Receiver-anchored composition check; TIES and DARE priced; averaging scale default for racks. |
| merge | #402, #403 [R6] | Label-free merge scale; data-metric overlap before composing. |
| strength | #224, #238 [R7] | Strength chosen against a damage budget; robustness off-distribution. |

Product knobs in the pool: rank and adapted layers, horizon and update budget, rates, constant versus scheduled semantic strength (`music3.scheduled_semantic.generate`), activation-gated strength (`generate_gated` with CFP or CLABS gates a trained RAW; any edit without the adapter is `blocked_steering`). Music3's rack merge is in the pool for multi-slider recipes.

## 7. Combination search

Fixed for every arm: Music3 original semantic generator, flow acoustic decoder and vocoder, 44.1 kHz stereo, baseline rates unless an LR arm, matched scoped-init seed, horizon 128, RAW32 selection rule, `ema_decay=None`.

- **Stage 0, ledger filter.** As above. Read `R6-rules.json` and `R7-rules.json` under `docs/research/synthesis/`; a layer, init or routing rule below `adopt` may be tested but not placed in Recommended recipe.
- **Stage 1, CPU toy screen.** Promoted toys for the seat under `research/toys/*/`; the Music3 CPU response fixture may check that an arm runs. Neither adopts or rejects.
- **Stage 2, one factor at a time.** Development panel: 8 captions per concept (with lyrics), one render seed, 10-second renders. Seeds 1 and 2; advance at half the threshold with no seed below baseline by more than the threshold; then seed 3. Every clip must pass `lm_score.py` or the arm is rejected.
- **Stage 3, small factorial.** Up to 4 survivors; full 2^3 or 2^(4-1) resolution IV, 3 seeds.
- **Stage 4, held-out confirmation.** Winner, each component alone, baseline, 3 seeds, on 8 fresh captions per concept fixed in `research/goal-A3/panels/` before stage 2. Strength searched per saved RAW on the development panel in [0, 1] ([docs/vibe.md](../vibe.md) section 3), constant versus scheduled compared there, then frozen. Then one blind listening session (section 8).
- **Interaction check.** From stage 4 proxy gains: additive if `W >= 0.8 * sum(c_i)`, overlap if `max(c_i) <= W < 0.8 * sum(c_i)`, interfere if `W < max(c_i)`.
- **Secondary.** Stage 4 winner versus YuE2's default at 3 seeds on 8 captions; report only.

Budget: at most 48 native training runs and 2 listening sessions. Change with a journal note before the run.

## 8. Metrics and thresholds

What exists:

- **Concept proxy:** Music3's piano attack-rise (separated stem) for the piano concept; a DSP proxy you define and freeze for the second concept.
- **No-harm certificate:** `scripts/lm_score.py` (Whisper lyric recall of the line, Whisper-embedding "same song" geometry against the caption-swap reference, level and ending). PASS means still sings the line, same song, not silent, not reversed. It is a veto, not evidence the slider works.
- **Listening protocol:** `scratchpad/listening_protocol.md` with `scripts/build_ab_session.py` and `scripts/score_ab_session.py`: same-seed two-alternative forced choice (ON extreme versus scale 0), sides tested separately, damage flagged separately, chance is 50%.
- `scripts/check_slider_gate.py` LM gates read sidecars from the older LM trainer; use them only if the native run writes compatible sidecars (check, do not assume).

What is missing: a direct blind A/B page between two recipes at matched strength (build it under `research/goal-A3/listen/`, reusing the 2AFC page pattern), and an audio-capable judge for effect strength beyond DSP proxies (not verified to exist; do not depend on it).

Pre-registered rules:

- **Adopt (stages 2 and 3):** proxy mean at least `max(0.02, sd_base)` above baseline, ordering on at least 2 of 3 seeds, every clip passing `lm_score`, and the other concept's proxy not below baseline by more than its `sd_base`.
- **Confirm (stage 4):** proxy rule on held-out captions with `max(0.015, sd_base)`, then listening: the winner's direction 2AFC correct on at least 10 of 12 trials per side, damage flagged on no more trials than baseline plus 1, and in the recipe A/B the winner preferred on at least 15 of 20 trials (one-sided binomial p about 0.02).
- **OFF exactness:** strength 0 (including zero prefill) reproduces the base waveform byte for byte on the same seed; if the decoder is nondeterministic, within the OFF-to-OFF difference on two reruns.
- **Monotonicity:** proxy at 0, s*/2, s* non-decreasing on at least 2 of 3 seeds.

## 9. Validation commands

```sh
ID=A3; APP=music; PROD=$HOME/goal-clones/A3/music3-particle-sliders   # on research/goal-A3-<slug>
test -d $PROD || git clone https://github.com/HyperGAN/music3-particle-sliders $PROD   # 00 Isolation: never $HOME/src
# <arm>: unique per stage and product, for example s2-music3-rank8, s4-yue2-baseline; it is also the ledger id suffix
ARM=<arm>; SEED=<seed>; SLUG=$ARM-s$SEED
OUT=$HOME/runs/A3/$SLUG; LOG=/tmp/A3-$SLUG.log; REC=docs/research/receipts/A3/native-$SLUG.json
CMD="python $PROD/research/goal-A3/run_arm.py --arm $ARM --seed $SEED --out $OUT"  # wraps particle-slider train --interface response, then music3-sample <from product README>
nvidia-smi --query-gpu=index,memory.free --format=csv
L=$HOME/.cache/particle-sliders; mkdir -p "$L"; t0=$(date +%s); start=$(date -u +%FT%TZ)
flock "$L/gpu1.lock" env CUDA_VISIBLE_DEVICES=1 timeout 7200 bash -c "$CMD" > "$LOG" 2>&1; rc=$?; t1=$(date +%s)
flock "$L/gpu1.lock" env CUDA_VISIBLE_DEVICES=1 HF_HOME=<from lm_score.py docstring> \
  python scripts/lm_score.py score "$OUT/renders" --cache_dir "$HOME/runs/A3/lm_score_cache" \
  --device cuda:0 --out "$OUT/board.tsv" >> "$LOG" 2>&1
mkdir -p docs/research/receipts/A3
python - "$REC" "$LOG" "$rc" "$t0" "$t1" "$start" "$CMD" "$PROD" "$OUT" "$ARM" "$SEED" <<'PY'
import hashlib, json, subprocess, sys, platform
rec, log, rc, t0, t1, start, cmd, prod, out, arm, seed = sys.argv[1:]
sys.path.insert(0, f"{prod}/research/goal-A3"); from parse_run import parse   # committed parser
head = lambda p: subprocess.check_output(["git", "-C", p, "rev-parse", "HEAD"], text=True).strip()
data = open(log, "rb").read()
p = parse(prod, out if rc == "0" else None)   # pins always; run outputs only when measured
receipt = {"workstream": "A3", "pr": None, "pr_head_sha": None, "test_file": None, "junit": None,
  "kind": "native", "command": cmd, "repo_sha": head("."),
  "product_repo": "HyperGAN/music3-particle-sliders", "product_commit": head(prod),
  "core_commit": p["core_commit"], "particlegan": p["particlegan"],
  "teacher_cache_sha256": p.get("teacher_cache_sha256"), "raw_sha256": p.get("raw_sha256"),
  "arm": arm, "training_seeds": [int(seed)], "seeds": [int(seed)],
  "score": p.get("score", {"name": "proxy", "per_seed": [], "off": [], "on": []}),
  "strength_schedule": p.get("strength_schedule"), "clip_sha256": p.get("clip_sha256"), "metrics": p.get("metrics", {}),
  "exit_code": int(rc), "wall_seconds": int(t1) - int(t0), "started_at": start,
  "env": {"host": platform.node(), "device": "cuda:1"}, "gpus": [1],
  "log_sha256": hashlib.sha256(data).hexdigest(),
  "log_tail": data.decode(errors="replace").splitlines()[-40:], "notes": "lease wait and run time"}
assert "<" not in json.dumps({k: v for k, v in receipt.items() if k != "log_tail"}), "placeholder left"
json.dump(receipt, open(rec, "w"), indent=1)
PY
# listening (stage 4 only), session files outside this repo
python scripts/build_ab_session.py --roots $HOME/runs/A3/ladders --out $HOME/runs/A3/abtest --seed 3
python scripts/score_ab_session.py --session $HOME/runs/A3/abtest --metric $HOME/runs/A3/proxy.csv
```

`parse_run.py` is a parser you commit under `research/goal-A3/` in the product repo; never type values by hand. `parse(prod, out)` returns `core_commit` and `particlegan` from the product's pin, and, when `out` is given, the cache and RAW sha256, the strength schedule, each clip's sha256, `score` (03 native form) and per-caption `metrics` (proxy, `lm_score` pass). A fresh clone has no environment: build it there from the product README. Either GPU may be used (set `gpus` to match); pick the one with the shorter queue. Do not commit audio; record each clip's sha256 in the receipt and copy the listener's response JSONL into `docs/research/receipts/A3/listen/`. Each native arm gets one ledger line in `A3.jsonl`: `id` `A3-native-<arm>` (`<arm>` as in `ARM`, so ids stay unique across stages and products), `pr` null, `disposition` `record`, `pr_action` `none`, `head_sha` the product commit, per-seed `reproduced.values`, one receipt path, `seat` and `admissibility` from the source entry, extra field `sources` with source ledger ids. Run the [03](03-validation-harness.md) formulation guard before each push here.

## 10. Recipe card format

`docs/research/recipes/music.md`, these headings in order: `## Scope`, `## Baseline` (section 5 record, per-seed proxy and `lm_score` results, `sd_base`), `## Recommended recipe` (seat, setting, ledger ids, product flag or config), `## Native receipts` (arm, seed, proxy, `lm_score`, strength, RAW sha256, receipt path), `## Interaction check` (component gains, winner gain, and one line `verdict: additive`, `verdict: overlap`, `verdict: interfere` or `verdict: n/a (no winner)`, the last only when Recommended recipe says "nothing beat the default"), `## OFF and strength` (OFF evidence, monotonicity, released strength and schedule on the same RAW), `## Secondary and transfer`, `## Tried and rejected`, `## Open questions`. Add a `### Listening` subsection under Native receipts with trial counts per side, damage flags and the A/B result. Label every row development or held-out.

## 11. Done check

```sh
ID=A3; APP=music
# 05 global checks 1, 3, 4, 6 with ID=A3 (no PRs, no toys)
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
assert "### Listening" in card, "no listening result"
print("card ok", len(cited), "ids")
PY
```

Plus: the held-out winner meets section 8 including listening, or the card says plainly that nothing beat the default; a revamp pass changed nothing.

## 12. Likely asks for Mikkel

- Two blind listening sessions of about 20 minutes each (stage 4 and a sentinel). When? (yes/no, time)
- Is the piano concept behind the current Music3 selection the right first concept, and which whole-mix concept should be second? (choice)
- Should YuE2 rather than Music3 be primary, given its published concept sliders? (choice)
- May A3 use the music3 Studio worker for renders, or only direct `music3-sample` calls? (choice)

## 13. Stop conditions

Beyond [00](00-goal-loop-contract.md):

- **GPU contention.** Six Layer-2 agents share two GPUs that also drive the display; A6 is CPU-only and A2 takes both GPUs per run. Hold at most one lease at a time, release between runs, check free memory first. If a wait exceeds 2 hours, do CPU work (ledger filter, proxy and `lm_score` re-scoring from saved clips, which is cached by content hash, card writing) and journal the wait. If waits exceed run time for a whole day, ask for a schedule. If the display freezes, stop GPU work. Never kill a process you did not start.
- **Waiting on a listener.** Stage 4 cannot pass without the session. Prepare it, put the ask in `asks:`, and continue with the secondary transfer or card writing; do not substitute proxy results for listening.
- **Proxy disagrees with ears.** If a listening session shows the proxy ordering reversed (as the protocol warns can happen), stop adopting on the proxy, record it as a finding, and ask before choosing a new screening score.
