# R6. Merging and composition

> Workstream ID: `R6`. Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md).

## Goal

This cluster asks one question for sliders: when two or more trained sliders are
combined into one adapter, which rule keeps each slider's own effect, keeps them
from leaking into each other, and leaves OFF exact? The ten open PRs study
receiver-side interference, TIES, DARE, the composition scale (gamma), label-free
scale picking (LoRAccord), data-metric overlap (F-TSV), per-layer regrouping (BRR)
and consolidation by distillation versus merging. Every one of them names
`native_lora.py` as its landing place, but since #361 the production merge is
`packages/particle-slider-merging/` behind `particle-slider merge`. "Cleaned up"
means: every PR re-run and recorded, every claim mapped onto the real merge seat,
the rules that matter re-measured **through the shipped merge code** on CPU
fixtures, a named native check for each rule, and a short synthesis that Layer 2
and the sliders.ntcai.xyz merging UI can rely on. R6 owns the measured merge
rules. The app's merging UI handoff (`255BITS/sliders.ntcai.xyz`, `docs/handoff/`)
owns how they are exposed.

## Owns

- PRs: #282, #307, #308, #311, #324, #341, #342, #348, #402, #403.
- Paths: `research/toys/R6/`, `docs/research/ledger/R6.jsonl`, `docs/research/receipts/R6/`, `docs/research/journal/R6.md`, `docs/research/synthesis/R6.md`, `docs/research/synthesis/R6-rules.json`.
- Branch: `goal/R6-ledger` (one draft PR against main).

## Non-goals

- No edits to shipped code outside owned paths: not `packages/particle-slider-merging/`, not `native_lora.py`, `peft_scaling.py`, `distillation.py`, `execution/merge.py` or `MERGING.md`. A rule that implies a code change becomes a `rework_to_core` entry plus an `asks:` line for Mikkel with a patch sketch in prose (02; 00 "Shipped code").
- No change inside the ParticleGAN boundary (01). Merging is outside it; consolidation by distillation touches training only through collection and initialization.
- No product-repo work. Reading a product's merge provider and running its released CLI unchanged under the GPU lease is allowed; commits are not (Layer 2 does that).
- No merging UI decisions (defaults shown, sliders, copy). Hand the rule; the app set decides presentation.
- No PRs owned by another workstream. #242 (first-order translation, R7) is #282's parent: read it, do not act on it.
- No building the on-policy consolidation loop. That is R1's seat (`distillation.py` has only `fit_routed_down`).

## Snapshot (2026-12-01)

- 10 PRs, all based on `develop`, listed 2026-11-22 (#282) to 2026-11-30 (#402, #403). Paper-watch cycles named in bodies: 16 (#282), 32 and 33 (#341, #342, #348), 42 salvage and 45 (#402, #403).
- One added test file each under `packages/particle-sliders-core/tests/`, 382 to 565 lines, 4,633 lines in all. Torch only (numpy in all but #341 and #403).
- None imports shipped code (`particle_sliders` or `particle_slider_merging`). All import `particlegan` only inside an EMPF skip gate; no toy trains through ParticleGAN.
- PR heads pin core 0.14.2 with `particlegan==0.9.5`, but every body reports its run on pop-os with particlegan 0.10.1. Under 0.9.5 the gate skips. Main pins 0.12.0.
- Seeds: #282, #307, #308, #311, #324 use 3 seeds (below 00's 5). #341, #342, #348, #402, #403 use 5.
- Landing files named in "How Particle Sliders would use this": `native_lora.py` 10 of 10, `distillation.py` 3 (#324, #342, #348), `peft_scaling.py` 1 (#402). `particle_slider_merging` 0 of 10.
- What production actually does today (main `9c43637`):
  - `particle_slider_merging/lora.py` (`merge`): SDXL, Pony, Illustrious, Krea2. Concatenates every source's factors, so the output is the exact signed sum `sum_i w_i * gain_i * B_i A_i`, verified by `_verify`.
  - `particle_slider_merging/solver.py` (`fit_branch`, `retention`): compressed routed fit used by the Anima provider, fitted to the signed ensemble on native activations; reports held-out `retention`.
  - `union.py` and `routed_union.py`: exact native unions that replay each source at its signed weight.
  - `native.py` (`open_raw_union`) and `image_projections.py` (`render_union_pair`): native replay and matched OFF/ON renders of a saved union.
  - `task.py` (`merge`, `main`) and core `execution/merge.py`, `execution/merge_probe.py`, `execution/cli.py`: the `particle-slider merge` command and provider discovery (#361).
  - Rack strengths are user-chosen. Strength 1 on every source is the plain sum, which these toys call gamma = k.
- OFF exactness is already asserted on CPU for routed unions (`packages/particle-slider-merging/tests/test_projection_union.py`, scale 0 equals the host bit for bit).

## Chain map

```
#242 (R7) -> #282 -> #307 -> #308 -> #311 -> #402
             #282, #307 -> #324 -> #342
             #282, #307, #324 -> #341 -> #403
             #341 x #342 -> #348
```

Candidate supersessions (verify by reading both toys, per 02):

- #307 by #311: #311 re-runs #307's plain, avg, ties and rand_trim arms and reports matching numbers. #307's trim_only and sign_only arms exist only in #307, and #308's DARE arms only in #308. Likely partial: keep #307 and #308 as `ledger_only` unless #311's file contains every arm.
- #342 by #348: #348 carries #342's uniform merge-init arm and budgets. #348's own claim did not reproduce, so #342's claim may still need its own entry.
- #403 does not supersede #341. They measure different costs (data-metric overlap versus partner-shift coherence).

## Starting classification (to verify, not verdicts)

| PR | Claim (own words, <= 15 words) | PR-claimed verdict | Seat | Admissibility | Proposed disposition |
|---|---|---|---|---|---|
| #282 | First-order interference forecast works only when anchored at the receiver checkpoint | proven (asserted margins) | merge | admissible | promote_toy (rewritten on `fit_branch`) |
| #307 | TIES beats plain sum, but never plain averaging; random trim matches it | negative for TIES | merge | admissible | ledger_only |
| #308 | DARE rescale is unbiased for one delta and adds nothing to composition | partial | merge | admissible | ledger_only |
| #311 | Interior best scale exists, median gamma 1; delta statistics cannot predict it | proven plus measured negative | merge | admissible | promote_toy (on `lora.merge`) |
| #324 | Averaging recovers 0.25 to 0.42 of specialists; consolidation about 0.99 | partial | collection | admissible ? | ledger_only, `requests:` to R1 |
| #341 | Fresh per-layer partners cut shift coherence and protect the worst task | partial | merge | admissible ? (no grouped composition in production) | ledger_only |
| #342 | Uniform merge as consolidation init gives a small head start | partial | architecture | admissible ? | ledger_only, `requests:` to R1 |
| #348 | Better grouped merges do not make better consolidation inits | not reproduced | architecture | admissible ? | ledger_only or superseded |
| #402 | Agreement on each adapter's own unlabeled inputs picks the merge scale | proven | merge | admissible | promote_toy, then rework_to_core |
| #403 | Data-metric overlap predicts merge interference where Euclidean overlap fails | proven | merge | admissible | promote_toy, then rework_to_core |

`?` marks a judgment call. #324, #342 and #348 are about a consolidation loop that
does not exist; whether their seat is R6's `merge` or R1's `collection` and
`architecture` is for W2 to settle if R1 asks.

## Work units, in order

1. **Re-run all ten** at head and on main (03). Head venv: the PR head's own core plus `particlegan==0.10.1`, because that is what each body ran. Record a skip as `not_run` with the skip reason, never as a pass. The 3-seed toys (#282, #307, #308, #311, #324) earn at most `partial` until a widened run, receipt `<PR>-main-5seed.json` (03), holds the same ordering.
2. **Resolve chains.** Read #307, #308 and #311 side by side and #342 with #348; set `chain.superseded_by` only where every arm and the conclusion are contained.
3. **Map every claim to the real seat.** For each entry, `notes` names which provider path the rule bears on: `lora.merge` (exact sum), `solver.fit_branch` (compressed fit), or `union`/`routed_union` (exact replay). A rule about per-coordinate edits (TIES trim, DARE drop) has no seat in an exact union; say so.
4. **Audit receiver anchoring of the compressed fit.** #282 says composition must be read at the adapted checkpoint. `fit_branch` fits each projection on "native down projections". Read the Anima merge provider in its product repo (read only) and record whether those activations come from the base host or from the host with the other sources installed. If base: write the CPU fixture in unit 5d before proposing anything.
5. **Promote at most four toys, each calling shipped code** (04 rule 9):
   - a. `test_merge_scale.py` (#311 with #307 and #308 arms as controls): sources are LoRA factors on a small tanh MLP host saved with diffusers keys; every arm is produced by `particle_slider_merging.lora.merge` with per-source strengths `gamma / k`; factors are loaded back into the host and read at the receiver.
   - b. `test_agreement_scale_pick.py` (#402): the same fixture; the gamma grid is produced by `lora.merge`; agreement is scored on each adapter's own unlabeled inputs.
   - c. `test_data_metric_overlap.py` (#403): overlap computed from the source factors; interference measured on the `lora.merge` output.
   - d. `test_receiver_anchor_fit.py` (#282): two stacked projections; `solver.fit_branch` fitted on base-host activations versus adapted-host activations; `solver.retention` read on adapted-host held-out activations.
6. **Native check for each rule that passes unit 5** (definition below). Run it yourself under the GPU lease where a merge provider is installed, or file it in `requests:` to A1 (image) or A5 (text) with the pre-registered thresholds.
7. **Write the synthesis** `docs/research/synthesis/R6.md` and `R6-rules.json` (one object per rule: `id` in the form `R6.rule-<k>` so it is never read as a ledger id, `rule`, `seat`, `provider`, `status` in `toy | solver | native-1 | native | rejected`, `ledger_ids`, `solver_receipt`, `native_receipts`). A receipt written by another workstream is cited as `{"receipt": "<branch>:<path>"}` and checked with `git cat-file -e <branch>:<path>`. Until those ledgers are on main the rule stays at `solver` or `native-1`; `native` is set in a follow-up PR once they are.
8. **Assemble the close list** for Mikkel, grouped by disposition, in the ledger PR description.

## Validation

**Unit 1 (re-run).** The commands in 03, with `N` set to each PR. Pass: exit 0, junit
`failures == 0`, `errors == 0` **and** `skipped == 0`; on-main metrics identical across
two runs. Each toy finished in under 30 s on pop-os, so a run over 300 s on CPU is a
finding. Head venv (throwaway; never pip install into the main venv for a head run):

```sh
python -m venv /tmp/R6-venv-head-$N
/tmp/R6-venv-head-$N/bin/pip install -q --no-deps "../wt-$N/packages/particle-sliders-core"
/tmp/R6-venv-head-$N/bin/pip install -q "particlegan==0.10.1" numpy torch pytest
/tmp/R6-venv-head-$N/bin/python -c "import particlegan; assert particlegan.__version__ == '0.10.1'"
# run 03's at-head pytest with /tmp/R6-venv-head-$N/bin/python; record that version in the receipt
```

**Units 4 and 5 (solver fixtures, CPU).** Make sure the merge companion is
main's copy, then run the promoted toys:

```sh
python -m pip install -e ./packages/particle-slider-merging --no-deps
python -c "import particle_slider_merging, pathlib; p = pathlib.Path(particle_slider_merging.__file__).resolve(); assert 'packages/particle-slider-merging' in str(p), p"
export RESEARCH_METRICS_DIR=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' python -m pytest -q -s research/toys/R6 -p no:cacheprovider
CUDA_VISIBLE_DEVICES='' python -m pytest -q packages/particle-slider-merging/tests   # shipped tests stay green
```

Pre-registered thresholds. Write them into the ledger before the first run. If the re-run
supports the opposite ordering, record that verdict; do not move the threshold.

| Toy | Sanity arm (must pass) | Claim | Control (must not show the effect) |
|---|---|---|---|
| 5a scale | merged `B @ A` equals `sum_i w_i * gain_i * B_i A_i` within 1e-6 (as `test_lora_merge.py`) | at the receiver, gamma = 1 (strength `1/k` each) beats gamma = k (strength 1 each) on per-source loss retention on >= 4 of 5 seeds and on the mean; TIES-style and DARE-style arms do not beat gamma = 1 by > 0.02 on the mean | norm-matched random factors retain < 0.1 of any source's gain |
| 5b agreement | at gamma = 1 the merge equals 5a's gamma = 1 merge bit for bit | agreement pick within 0.03 retained gain of the labeled oracle on >= 4 of 5 seeds, and its mean >= constant gamma = 1 mean + 0.02 | unlabeled inputs shuffled across adapters: mean not above constant gamma = 1 + 0.01 |
| 5c overlap | Euclidean-orthogonal, data-overlapping pair shows interference >= 0.5 | Spearman(data-metric overlap, measured interference) >= 0.9 on >= 4 of 5 seeds and >= Euclidean Spearman + 0.3 on the mean | overlap from a mismatched covariance: Spearman <= 0.3 |
| 5d anchor | one projection, no depth: base-anchored and adapted-anchored fits identical (difference <= 1e-6) | two stacked projections: adapted-anchored `retention` >= base-anchored + 0.02 on >= 4 of 5 seeds | sources that do not touch the lower projection: difference <= 0.005 |

Each promoted file meets 04 in full: under 120 s on one core, five fixed seeds,
`RESEARCH_METRICS_DIR` output, two identical CPU runs, and the mutation check (set the
planted mechanism to zero; the test must fail).

**Unit 6 (native merge check, GPU).** Run once for every rule with status `solver`.
It is valid only with all of 03's native evidence fields. Use at least 3 component
pairs from released RAWs on one image product with an installed provider (Anima uses
`fit_branch`; Krea2 uses `lora.merge`) and 4 render seeds per pair. Score with the
product scorer or `particle_sliders/alpha_tune_jev.py`, chosen before the run.
Jev/NanoGPT scoring (including a product command that runs Jev) is a new paid
call (00): put the call count and cost estimate in `asks:` and wait for the yes.
Otherwise use a non-paid product scorer or file the run to the A workstream.

- **OFF exact:** for each merged artifact, `render_union_pair` (or the product's equivalent) OFF image sha256 equals the base render with no adapter at the same prompt and seed. Any mismatch stops the unit and goes to `asks:` for Mikkel as a shipped-code bug, with the receipt.
- **Own concept:** merged slider M on A's eval prompts keeps >= 0.8 of A-alone's gain over OFF (same for B), on the mean and on >= 2 of 3 pairs.
- **Cross concept:** M on B's prompts shows <= 0.2 of A-alone's gain on A's concept judge (same for A's prompts and B's judge).
- **Rule versus default:** the rule's minimum per-component retention beats the current default (strength 1 on every source) on >= 2 of 3 pairs and on the mean. If not, the status becomes `rejected` and the synthesis says the default stands.
- **Second modality:** a rule may be written as `native` only after a second product of a different modality (text, music or speech) passes the same check. One modality gives status `native-1`.

## Done check

```sh
ID=R6
# 05 global checks 1 to 6, with ID=R6
CUDA_VISIBLE_DEVICES='' python -m pytest -q packages/particle-slider-merging/tests
# every promoted toy calls the shipped merge code, or its docstring says why
shopt -s nullglob
for f in research/toys/R6/test_*.py; do [ -e "$f" ] || continue; grep -q "particle_slider_merging" "$f" \
  || grep -q "SHIPPED-CODE-EXEMPT:" "$f" || { echo "no shipped code: $f"; false; }; done
# rules file: every rule cites ledger ids that exist, and native status needs receipts
python - <<'PY'
import json, os, subprocess
have = lambda p: subprocess.run(["git", "cat-file", "-e", p]).returncode == 0 if ":" in p else os.path.exists(p)
ids = {json.loads(l)["id"] for l in open("docs/research/ledger/R6.jsonl")}
rules = json.load(open("docs/research/synthesis/R6-rules.json"))
for r in rules:
    assert set(r["ledger_ids"]) <= ids, r["id"]
    if r["status"] in ("solver", "native-1", "native"):
        assert os.path.exists(r["solver_receipt"]), r["id"]
    if r["status"] == "native":
        mods = {n["modality"] for n in r["native_receipts"]}
        assert len(mods) >= 2 and all(have(n["receipt"]) for n in r["native_receipts"]), r["id"]
print("rules ok", len(rules))
PY
grep -q "R6-" docs/research/synthesis/R6.md || { echo "synthesis cites no ledger ids"; exit 1; }
# by eye: every rule in R6.md states its status and its native check result or "native pending"
```

## Hands to Layer 2

The synthesis gives each application brief:

- **All (A1 to A6):** the composition scale rule (gamma default and whether to suggest `1/k` strengths), its status (`toy`, `solver`, `native-1`, `native`), and the exact native check above to repeat on that product.
- **A1 image:** which provider path each rule was confirmed on (`lora.merge` for Krea2 and SDXL-family; `fit_branch` for Anima), and the receiver-anchor finding for the compressed fit.
- **A2 to A6:** whether the agreement pick (#402) is usable without labels on that modality (it needs a few unlabeled prompts per source), and the data-metric overlap readout as a pre-merge warning.
- **sliders.ntcai.xyz merging UI:** the measured default strengths, the warning condition (overlap or agreement), and that TIES, DARE and regrouping were measured and are not recommended. The UI set decides how to show them.
- **Open questions:** consolidation (#324, #342, #348) waits on R1's on-policy loop; BRR (#341) has no seat until composition is grouped per layer.

## Likely asks for Mikkel

- If the native check confirms it, may the merge default move from strength 1 on every source to averaging-equivalent strengths (`1/k`)? (yes / no / keep 1 and only warn)
- Should the merge receipt's `scores` gain an agreement score and a data-metric overlap readout? (yes / no)
- Unit 6 native checks scored by Jev or NanoGPT are new paid calls: approve N calls at about $X (count and estimate in `asks:`)? (yes / no)
- Close #341 (BRR) as ledger-only, since production never composes per-layer groups? (yes / no)
- Treat consolidation (#324, #342, #348) as R1 input and close the PRs once their entries exist? (yes / no)

## Stop conditions

- A rule cannot be expressed through `lora.merge`, `fit_branch` or the exact unions without editing the merge package: record it with seat `merge`, disposition `ledger_only` or `rework_to_core` with an `asks:` line for Mikkel, and move on. Never patch the package on R6's branch.
- A native OFF render is not bit-identical (or within the product's stated tolerance): stop native work on that provider, record it, and escalate in `asks:`.
- A gamma or agreement rule only holds when the pick is redone per prompt: that is per-slider strength, which is allowed, but the synthesis must say the pick needs unlabeled inputs per source and cannot be a fixed constant.
