# A4. Speech recipes

> Workstream ID: `A4`. Layer 2 (best combination per application). Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md) · [inventory.tsv](inventory.tsv).
> Snapshot 2026-12-01, `main` at `9c43637`. Product facts were read from `voxcpm2-particle-sliders` at `c117ec8`; re-read its README, `backends/voxcpm2-native/README.md`, `docs/` evidence files and `MEMORY.md` every iteration.

## 1. Goal

Find the combination of admissible techniques that produces the best finished speech sliders: a clear intended change in delivery while the words stay intelligible and the speaker stays the same person, measured natively on GPU on rendered waveforms, and write it down as a recipe card. "Best" means it beats today's product default on a pre-registered finished-audio score across at least 3 training seeds on held-out utterances and speakers, with no loss of intelligibility or speaker identity, OFF exact and strength monotone. Speech is the weakest application today (the measured Sleepy effects are small), so building a trustworthy score is part of the work. If nothing beats the default, the card says so and lists what was tried. The ParticleGAN formulation is fixed; every candidate lives outside the boundary in [01](01-admissibility.md).

## 2. Owns

- This repo: `docs/research/recipes/speech.md`, `docs/research/ledger/A4.jsonl`, `docs/research/receipts/A4/`, `docs/research/journal/A4.md`.
- Branch here: `goal/A4-ledger`, one draft PR ([02](02-research-ledger.md)).
- PRs: none.
- Product repos: branches `research/goal-A4-<slug>` in `voxcpm2-particle-sliders` (primary) and `sophon-particle-sliders` (secondary). Write only under `research/goal-A4/` and `docs/research/goal-A4/` there.

## 3. Non-goals

- No change inside the ParticleGAN boundary, no per-prompt formulation, no steering-vector route ([01](01-admissibility.md)). VoxCPM2's experimental S-PSR path edits the acoustic conditioning with a fitted direction at zero RAW strength; as a slider route that is `blocked_steering`. Do not extend it.
- No edits to shipped core code; file needs as `asks:` for Mikkel (00, Shipped code).
- No music or audiovisual recipes (A3, A2). No voice cloning of real people beyond the product's bundled reference speakers.
- No publishing, no default changes.

## 4. Products in scope

| Product | Repo (HyperGAN/) | Native strength site | Status, notes | Role |
| --- | --- | --- | --- | --- |
| VoxCPM2 | voxcpm2-particle-sliders | Acoustic patch positions through native end-of-speech or the fixed patch limit | Native waveform backend: core 0.15.2 at `b1f780de`, ParticleGAN 0.11.1, mono 48 kHz. 60 GiB training, 10 GiB fixed-waveform inference. CUDA needs controller-owned admission. Sleepy G 0.012 and G 0.001 both scored 0.0 at 32 updates; Sleepy RAW64 with a shifted early patch profile gave a small pacing gain (+0.030 versus +0.025 constant, 4 utterances). | **Primary** |
| Sophon | sophon-particle-sliders | Native speech generation stage; input-only controls at their native input site | Calculated 2 GPUs at 56/66 GiB and a very large host-RAM profile in [docs/memory-requirements.md](../memory-requirements.md); scheduled entry points `sophon_speech.scheduled_audio.render` and `sophon_particle_sliders.scheduled_text.render` ([docs/strength-schedules.md](../strength-schedules.md)). README not read for this brief (not verified). | **Secondary** |

Why VoxCPM2 primary: it is the only speech product with a native training backend, exact FULL continuation, per-patch strength through native EOS, and saved per-case evidence to compare against; it fits on one GPU. Why Sophon secondary: a different architecture (a large speech generation stage with input-site controls rather than a DiT acoustic decoder over patches). Its calculated host-RAM profile is very large, so attempt one short Sophon run under the two-GPU lease (`gpu0.lock` then `gpu1.lock`, [03](03-validation-harness.md)) while no other agent holds a lease (03 courtesy rule); record "secondary infeasible" only if that attempt fails (receipt kept), and then use a second VoxCPM2 concept as the transfer test instead.

## 5. Baseline

1. Read VoxCPM2 `README.md`, `backends/voxcpm2-native/README.md`, `docs/voxcpm2-native95-learning-rates.md` and the `docs/sleepy-raw64-*.json` evidence files.
2. Record the current best measured setting: Sleepy RAW64, its rates and budget (from the evidence files), the shifted early profile `[0.75]*6 + [0.80]*6 + [0.70]*6 + [0.75]` through `eos_patch_schedule`, the teacher cache fingerprint, RAW sha256, and the pacing metric definition (log active speech seconds, ON minus OFF, cases qualify only when transcript word counts match).
3. Add a second concept that is not pacing (a timbre or delivery treatment that a listener can name), with matched teacher pairs that hold the words and speaker fixed within each pair ([docs/vibe.md](../vibe.md) section 1).
4. Reproduce the Sleepy default once at 3 training seeds. Compute `sd_base`. Expect it to be comparable to the measured effect; the thresholds below depend on it.
5. Measure OFF-to-OFF variation on two render seeds for every metric in section 8, so "within noise" has a number.

## 6. Candidate pool

```sh
git fetch -q origin main '+refs/heads/goal/*:refs/remotes/origin/goal/*'
for b in origin/main $(git branch -r --list 'origin/goal/*-ledger'); do
  git ls-tree -r --name-only "$b" -- docs/research/ledger | grep '\.jsonl$' |
    while read -r f; do git show "$b:$f" | sed "s|^|$b\t|"; done
done > /tmp/A4-ledgers.tsv
python - speech /tmp/A4-ledgers.tsv <<'PY'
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

Starting list, **pending ledger**. No open PR targets speech directly:

| Seat | PR [owner] | Idea for speech sliders |
| --- | --- | --- |
| collection | #408 [R1] | Spend teacher budget where the student is at its frontier. |
| collection | #251 [W1], #270 [R2] | Audit best-of-N retention; pool-size-aware admission threshold. |
| collection | #313 [R5] | Diversify teacher pairs across speakers and utterances. |
| collection | #331 [R5] | The teacher's channel content is a curation variable (what the reference audio carries). |
| targets | #254 [R7] | Deflate speaker-identity drift from the target, not the loss (variant). |
| architecture | #250 [R5] | Rank as a transfer dial for intended and unintended content (speaker leakage). |
| architecture | #253 [W1] | Scoped initialization's first gradient. |
| gate | #323 [R5] | Traits cross modalities; audit text-side behavior for leakage. |
| judge | #260, #259 [R2] | Bidirectional anchors and symmetric scales for judged audio. |
| merge | #282, #311 [R6] | Receiver-anchored composition check; averaging scale default. |
| strength | #224, #238 [R7] | Strength chosen against a damage budget; robustness off-distribution. |

Product knobs in the pool: rank and adapted modules (DiT-only versus LM plus DiT), update budget (32, 64, 128), rates, fixed-patch `frame_gains` versus native-EOS `eos_patch_schedule` profiles, activation-gated strength (`eos_patch_gate` with CFP or CLABS gates a trained RAW).

## 7. Combination search

Fixed for every arm: VoxCPM2 eager cached sampler through native EOS, 10 Euler steps, prefix at most 256 positions, baseline rates unless an LR arm, matched scoped-init seed, update budget from section 5, RAW, `ema_decay=None`.

- **Stage 0, ledger filter.** As above. Read `R6-rules.json` and `R7-rules.json` under `docs/research/synthesis/`; a layer, init or routing rule below `adopt` may be tested but not placed in Recommended recipe.
- **Stage 1, CPU toy screen.** Promoted toys for the seat; the backend's tiny native AudioVAE check may confirm an arm runs. Neither adopts or rejects.
- **Stage 2, one factor at a time.** Development panel per concept: 8 utterances × 2 reference speakers = 16 clips, one render seed. Seeds 1 and 2; advance at half the threshold with no seed below baseline by more than the threshold; then seed 3.
- **Stage 3, small factorial.** Up to 4 survivors; full 2^3 or 2^(4-1) resolution IV, 3 seeds.
- **Stage 4, held-out confirmation.** Winner, each component alone, baseline, 3 seeds, on 8 fresh utterances × 2 speakers not used before, fixed in `research/goal-A4/panels/` before stage 2. Strength and patch profile searched per saved RAW on the development panel ([docs/vibe.md](../vibe.md) section 3), then frozen. Then one blind 2AFC listening check.
- **Interaction check.** From stage 4: additive if `W >= 0.8 * sum(c_i)`, overlap if `max(c_i) <= W < 0.8 * sum(c_i)`, interfere if `W < max(c_i)`.
- **Secondary.** Stage 4 winner versus Sophon's default at 3 seeds if Sophon fits; else a second VoxCPM2 concept.

Budget: at most 48 native training runs and 1 listening session. Change with a journal note before the run.

## 8. Metrics and thresholds

What exists in VoxCPM2: independent speech integrity (a transcript check with a 0.80 threshold and a matched word-count rule), and the pacing metric for Sleepy (log active speech seconds). Whisper is already used in core (`scripts/blindspot_whisper.py`) and can supply word error rate.

What is missing, to build under `research/goal-A4/score/` and freeze before stage 2:

- **Speaker preservation:** cosine similarity of a speaker-verification embedding between ON and OFF of the same utterance and seed. Calibrate on OFF versus OFF (same speaker, two seeds) and OFF versus a different bundled speaker; the pass line is the midpoint, or 0.85 if that is lower.
- **Effect judgment for non-pacing concepts:** a 2AFC listening check (pattern from `scratchpad/listening_protocol.md`) at stage 4, and a frozen DSP proxy for screening. Do not depend on an audio-capable Jev unless you verify one exists and calibrate it on 12 labeled pairs.
- **Naturalness:** none exists; record it as missing rather than invent one.

Pre-registered rules:

- **Adopt (stages 2 and 3):** effect mean (pacing gain or the concept proxy) at least `max(0.01, sd_base)` above baseline, ordering on at least 2 of 3 seeds, integrity passing on every clip that baseline passes, word error rate not above baseline by more than 0.02 absolute, speaker similarity not below baseline by more than 0.02 and above the calibrated line on every clip.
- **Confirm (stage 4):** the same on held-out utterances and speakers, then the listener picks the intended direction on at least 10 of 12 trials per side.
- **OFF exactness:** strength 0 on every patch reproduces the base waveform byte for byte on the same seed and native RNG scope (the backend records `effective_frame_strengths`); if not bit-exact, within OFF-to-OFF variation.
- **Monotonicity:** effect at 0, s*/2, s* non-decreasing on at least 2 of 3 seeds.
- Cases that fail integrity in OFF are excluded from every arm and reported; they are not zero.

## 9. Validation commands

```sh
ID=A4; APP=speech; PROD=$HOME/goal-clones/A4/voxcpm2-particle-sliders   # on research/goal-A4-<slug>
test -d $PROD || git clone https://github.com/HyperGAN/voxcpm2-particle-sliders $PROD   # 00 Isolation: never $HOME/src
# <arm>: unique per stage and product, for example s2-voxcpm2-rank8, s4-sophon-baseline; it is also the ledger id suffix
ARM=<arm>; SEED=<seed>; SLUG=$ARM-s$SEED
OUT=$HOME/runs/A4/$SLUG; LOG=/tmp/A4-$SLUG.log; REC=docs/research/receipts/A4/native-$SLUG.json
CMD="python $PROD/research/goal-A4/run_arm.py --arm $ARM --seed $SEED --out $OUT"  # wraps voxcpm2-native train, render, eos_patch_schedule <from backend README>
nvidia-smi --query-gpu=index,memory.free --format=csv
L=$HOME/.cache/particle-sliders; mkdir -p "$L"; t0=$(date +%s); start=$(date -u +%FT%TZ)
flock "$L/gpu0.lock" env CUDA_VISIBLE_DEVICES=0 timeout 7200 bash -c "$CMD" > "$LOG" 2>&1; rc=$?; t1=$(date +%s)
mkdir -p docs/research/receipts/A4
python - "$REC" "$LOG" "$rc" "$t0" "$t1" "$start" "$CMD" "$PROD" "$OUT" "$ARM" "$SEED" <<'PY'
import hashlib, json, subprocess, sys, platform
rec, log, rc, t0, t1, start, cmd, prod, out, arm, seed = sys.argv[1:]
sys.path.insert(0, f"{prod}/research/goal-A4"); from parse_run import parse   # committed parser
head = lambda p: subprocess.check_output(["git", "-C", p, "rev-parse", "HEAD"], text=True).strip()
data = open(log, "rb").read()
p = parse(prod, out if rc == "0" else None)   # pins always; run outputs only when measured
receipt = {"workstream": "A4", "pr": None, "pr_head_sha": None, "test_file": None, "junit": None,
  "kind": "native", "command": cmd, "repo_sha": head("."),
  "product_repo": "HyperGAN/voxcpm2-particle-sliders", "product_commit": head(prod),
  "core_commit": p["core_commit"], "particlegan": p["particlegan"],
  "teacher_cache_sha256": p.get("teacher_cache_sha256"), "raw_sha256": p.get("raw_sha256"),
  "arm": arm, "training_seeds": [int(seed)], "seeds": [int(seed)],
  "score": p.get("score", {"name": "effect", "per_seed": [], "off": [], "on": []}),
  "patch_profile": p.get("patch_profile"), "clip_sha256": p.get("clip_sha256"), "metrics": p.get("metrics", {}),
  "exit_code": int(rc), "wall_seconds": int(t1) - int(t0), "started_at": start,
  "env": {"host": platform.node(), "device": "cuda:0"}, "gpus": [0],
  "log_sha256": hashlib.sha256(data).hexdigest(),
  "log_tail": data.decode(errors="replace").splitlines()[-40:], "notes": "lease wait and run time"}
assert "<" not in json.dumps({k: v for k, v in receipt.items() if k != "log_tail"}), "placeholder left"
json.dump(receipt, open(rec, "w"), indent=1)
PY
```

`parse_run.py` is a parser you commit under `research/goal-A4/` in the product repo; never type values by hand. `parse(prod, out)` returns `core_commit` and `particlegan` from the product's pin, and, when `out` is given, the cache and RAW sha256, the patch profile, each clip's sha256, `score` (03 native form) and per-clip `metrics` (effect, integrity, WER, speaker similarity). A fresh clone has no environment: build it there from the product README. Either GPU may be used (set `gpus` to match); pick the shorter queue. Do not commit WAV files; record their sha256. Each native arm gets one ledger line in `A4.jsonl`: `id` `A4-native-<arm>` (`<arm>` as in `ARM`, so ids stay unique across stages and products), `pr` null, `disposition` `record`, `pr_action` `none`, `head_sha` the product commit, per-seed `reproduced.values`, one receipt path, `seat` and `admissibility` from the source entry, extra field `sources` with source ledger ids. Run the [03](03-validation-harness.md) formulation guard before each push here.

## 10. Recipe card format

`docs/research/recipes/speech.md`, these headings in order: `## Scope`, `## Baseline` (section 5 record, per-seed values, `sd_base`, OFF-to-OFF variation), `## Recommended recipe` (seat, setting, ledger ids, product flag or config), `## Native receipts` (arm, seed, effect, integrity, WER, speaker similarity, patch profile, RAW sha256, receipt path), `## Interaction check` (component gains, winner gain, and one line `verdict: additive`, `verdict: overlap`, `verdict: interfere` or `verdict: n/a (no winner)`, the last only when Recommended recipe says "nothing beat the default"), `## OFF and strength` (OFF evidence, monotonicity, released profile on the same RAW), `## Secondary and transfer`, `## Tried and rejected`, `## Open questions`. Add `### Scorer` under Scope (speaker embedding model and its calibration, proxy definitions, frozen commit) and `### Listening` under Native receipts. Label every row development or held-out.

## 11. Done check

```sh
ID=A4; APP=speech
# 05 global checks 1, 3, 4, 6 with ID=A4 (no PRs, no toys)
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
assert "### Scorer" in card and "### Listening" in card, "scorer or listening missing"
print("card ok", len(cited), "ids")
PY
```

Plus: the held-out winner meets section 8 including the listening check, or the card says plainly that nothing beat the default; a revamp pass changed nothing.

## 12. Likely asks for Mikkel

- Which speech concepts matter beyond Sleepy pacing? (choice of one or two)
- Which speaker-verification model may A4 install in the product's research environment? (choice)
- One 2AFC listening session of about 15 minutes at stage 4. When? (yes/no, time)
- Which controller supplies VoxCPM2's CUDA admission on the host? (where)

## 13. Stop conditions

Beyond [00](00-goal-loop-contract.md):

- **GPU contention.** Six Layer-2 agents share two GPUs that also drive the display; A6 is CPU-only and A2 takes both GPUs per run. VoxCPM2 training is calculated at 60 GiB, so check free memory before taking a lease and do not start if the other agent on that GPU leaves less. Hold at most one lease, release between runs. If a wait exceeds 2 hours, do CPU work (scorer calibration from saved WAVs, ledger filter, card) and journal it. If waits exceed run time for a whole day, ask for a schedule. If the display freezes, stop GPU work. Never kill a process you did not start.
- **Scorer not trustworthy.** If the speaker-similarity line cannot separate same-speaker from different-speaker clips on at least 14 of 16 calibration pairs, stop comparisons and ask which embedding to use.
- **No effect anywhere.** If the baseline and every stage 2 arm stay within OFF-to-OFF variation, stop after stage 2, write the card as "nothing beat the default; no arm produced a measurable effect", and list the arms.
- **Waiting on a listener.** Prepare the session, ask, and continue with the secondary or the card; do not substitute proxies for listening at stage 4.
