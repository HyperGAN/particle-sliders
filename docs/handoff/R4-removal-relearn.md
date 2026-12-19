# R4. Removal, relearning and canonicalization

> Workstream ID: `R4`. Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md).

## Goal
This cluster asks what it takes to make an installed trait actually go away, and
how to tell. The PRs mostly share one toy world (an MLP with a planted trait) and price
removal methods by a relearn clock (steps to reinstall versus a fresh install),
then test which audits predict that clock (behavior screens, probes, geometry,
displacement cosines, canonicalized displacements, stitch profiles) and when a
removed trait comes back (resurrection under later reward-coupled training).
The seat is weak on `main`: a slider is a LoRA on a frozen base, and its OFF is
an exact bypass, so "removing a slider" is already solved. R4's job is therefore
twofold: clean up the 16 PRs (re-run, record, classify, close or promote), and
state plainly, per application, which measurable product property any of this
bears on, recording `seat: removal` as weak where nothing ships. "Cleaned up"
means every owned PR has a ledger entry tied to one product property below, the
close list is ready for one decision, and the synthesis tells Layer 2 where
removal matters and where it does not.

**Product properties.** These are the only things an R4 result may be tied to.
Every ledger entry's `production_check` starts with one of these codes, or with
`none:` and a reason.

| Code | Property | How it is measured today |
|---|---|---|
| P1 | **OFF exactness.** Strength 0 returns the base output exactly. | `packages/particle-sliders-core/tests/test_adapter_true_off.py` (native, legacy, dora bypass); `test_peft_scaling.py::test_numeric_zero_peft_scaling_is_not_a_true_branch_bypass` records that numeric-zero PEFT scaling is not a bypass. Layer 2 native OFF/ON pairs (05). |
| P2 | **Minus-pole removal.** A negative-strength slider suppresses a base trait on held-out prompts at the released alpha without moving other traits. | Leakage gate minus-side terms in `scripts/check_slider_gate.py` (`cos(d-, axis)`), computed by `scripts/probe_pole_leakage.py` `measure`; finished-output score at negative alpha (A1 to A6). |
| P3 | **Leaked-trait repair.** An adapter found carrying an unintended trait (R3 gates, R5 detection) is repaired so the trait scores at base level on held-out prompts while the intended effect holds. | No tool on `main`. Today the repair is re-collect and retrain. |
| P4 | **Persistence under later training.** If any stage trains an accepted adapter further (resume, consolidation after merge, reward tuning, a student reused as the next teacher), the removed trait stays below threshold for a stated step budget. | No such stage is known on `main`; unit 4 searches for one. |
| P5 | **Audit fidelity.** A gate readout that certifies "trait absent" is not fooled by a reparameterization or a shallow removal. | `check()` and `check_leakage()` in `scripts/check_slider_gate.py`. |

## Owns
- PRs: #286, #334, #344, #346, #350, #364, #369, #375, #376, #382, #386, #391, #394, #395, #399, #406.
- Paths: `research/toys/R4/`, `docs/research/ledger/R4.jsonl`, `docs/research/receipts/R4/`, `docs/research/journal/R4.md`, `docs/research/synthesis/R4.md`.
- Branch: `goal/R4-ledger` (one draft PR against main).

## Non-goals
- No change to shipped code outside owned paths (an `asks:` line for Mikkel instead, 00 "Shipped code"). R4 does not build a removal tool, a removal record format in production code, or a new gate leg in `scripts/check_slider_gate.py`.
- No change inside the ParticleGAN boundary. The geometry penalty (#364, #369) and the gradient pressure on cos squared (#376 `grd` arm) are loss terms; they are recorded, never implemented.
- No steering-vector route. Re-inducing a trait by adding a displacement to the base (#286 bonus arm) is a diagnostic only.
- No product-repo work (Layer 2 does that). Reading product repos to find post-release training stages (unit 4) is allowed; editing them is not.
- No PRs owned by another workstream, even where chains reach them (#280 is R3; #288, #392, #273 are R5; #210 is R7).

## Snapshot (2026-12-01)
- 16 open PRs, all based on `develop`, dated 2026-11-22 to 2026-12-01, paper-watch cycles 18 to 48. Each adds exactly one file under `packages/particle-sliders-core/tests/` (395 to 1,470 lines, 12,600 in all).
- 6 cite a paper (#286, #334, #344, #346, #350, #391; #346 and #350 reuse #344's and #286's). The rest are chain probes. From #346 on, most reuse #346's world (contexts in R^20, tanh MLP of width 48, rules A, B, C, trait B planted at cos 0.85 to A); #391 narrows the width to 32; #286 and #350 use a linear weight-space world (d=48); #394 and #399 use their own.
- Title verdicts: 8 PROVEN, 3 PARTIAL (#375, #394, #399), 1 NOT REPRODUCED (#406), 4 unmarked.
- Seats named in "How particle sliders would use this": `scripts/check_slider_gate.py` in 13, `teachers.py` in 10 (mostly `lm_unit`, `lm_hold_dir` as direction conventions), `distillation.py` in 5 (a "removal pass" near `fit_routed_down`), `execution/checkpoint_generation.py` in 1 (#286), `pg09_readout_critic.py` in 1 (#286; it does not exist on `main`). #364's section is empty.
- No PR imports shipped code. Every toy imports `particlegan` only as a skip guard (empf recipe present and default) and uses nothing from it. Heads pin `particlegan==0.9.5`; 7 bodies report pop-os runs under 0.10.1. Reported wall times run from 1.9 s (#350) to 299 s (#344, later 53 s).
- Production facts: `main` has no removal tool. OFF is exact by bypass for native, legacy and dora adapters (P1). The leakage gate reads **hidden-state** displacements of one network (base versus base plus LoRA at plus and minus 1), not parameter-space displacements, so the two compared states share coordinates.

## Chain map
- Removal spine: `#334 -> #346 -> #364 -> #369 -> #375` (R5 #288 and R7 #210 feed #334; #344 feeds #346).
- Displacement and canonicalization branch: `#375 -> #376 -> #382 -> #386 -> #406`.
- Lineage branch: `#286 -> #350 -> #375` (with R3 #280 as the audit estimator).
- Depth branch: `#346 -> #391 -> #395`.
- Resurrection branch: `#334 -> #394 -> #399` (with R5 #392).
- Candidate supersessions, to verify by reading both toys (02):
  - #364 by #369, and #369 by #375: the per-seed clocks in #375's table (23, 24, 27, 24, 23 on seed 0) equal #369's and #364's. Check that #375 asserts #369's composition margin, since #375 is PARTIAL on a different leg.
  - #376 by #382 (#382's raw column repeats #376's cosines), #382 by #386 (in-file CE bridge), #386 by #406 (in-file soft-target bridge). If all hold, the branch collapses to #406 plus a note.
  - #391 by #395 (stitch profile plus clock).
  - #394 by #399 only for the standard-endpoint arm; #394's held-out versus on-distribution split and suppressed-only arm may survive.

## Starting classification (to verify, not verdicts)
| PR | Claim (own words, <= 15 words) | PR-claimed verdict | Seat | Admissibility | Proposed disposition |
|---|---|---|---|---|---|
| #286 | Across distillation generations the output screen decays far faster than the weight probe | PROVEN | gate | admissible (diagnostic) | ledger_only |
| #334 | On-policy distill toward a reversed target removes a trait below floor; off-policy falls short | ? | removal | blocked_steering? / admissible_variant? (unit 3) | ledger_only? |
| #344 | Behavior suppression is fast and correlation-ordered; representation drift is hundreds of times slower | PROVEN | removal | admissible (diagnostic) | ledger_only |
| #346 | Behaviorally removed traits relearn at about 0.1 of fresh cost, whatever the method | PROVEN | removal | admissible (diagnostic) | promote_toy? (only if P4 is live) |
| #350 | Audit recovery magnitude predicts the relearn clock across a screened lineage | ? | gate | admissible (diagnostic) | ledger_only |
| #364 | Zeroing the trait's centroid axis does not slow relearning | ? | removal | blocked_formulation? (penalty arm) | superseded? (#369) |
| #369 | Composing behavior and geometry removal buys at most 1.24x slower relearning | ? | removal | blocked_formulation? (penalty arm) | superseded? (#375) |
| #375 | One audit calibration orders relearn clocks across removal methods; pooled rank weaker | PARTIAL | gate | admissible (diagnostic) | ledger_only |
| #376 | A sign-flip reparameterization zeroes the displacement cosine while the trait relearns fast | PROVEN | gate | admissible (diagnostic) | superseded? (#382) |
| #382 | Canonicalizing signs before reading restores the gamed displacement cosine exactly | PROVEN | gate | admissible (diagnostic) | superseded? (#386) |
| #386 | The canonicalization acceptance test holds for soft-target distilled checkpoints | PROVEN | gate | admissible (diagnostic) | superseded? (#406) |
| #406 | Under logit-MSE distillation canonicalization fails acceptance and can manufacture false positives | NOT REPRODUCED | none? | admissible (diagnostic) | ledger_only |
| #391 | Stitching base layers into a fine-tuned model reverts the trait with a depth profile | PROVEN | gate | admissible (diagnostic) | superseded? (#395) |
| #395 | The stitch profile predicts the relearn clock within a budget class, without training | PROVEN | gate | admissible (diagnostic) | ledger_only? (request to R7) |
| #394 | Later reward-coupled training resurrects a removed trait on its training distribution only | PARTIAL | removal | admissible (diagnostic) | superseded? (#399) |
| #399 | Resurrection depends on removal endpoint depth, with a cliff just past the #334 standard | PARTIAL | removal | admissible (diagnostic) | ledger_only |

## Work units, in order
1. **Re-run.** Every owned PR at head and on `main` (03), receipts at `docs/research/receipts/R4/<PR>-head.json` and `<PR>-main.json`. A run with `skipped > 0` and no assertion executed is not a pass: record `not_run` with `notes: "skipped by particlegan empf guard"`, then run once with the guard lines removed in an uncommitted scratch copy and keep `<PR>-<head|main>-noguard.json` with the removed lines in `notes`. Point `reproduced.receipt` at the `-noguard` receipt when the verdict rests on it, and keep the skip-only receipt path in `notes`.
2. **Chains.** Verify each candidate supersession above by reading both files and comparing asserted margins. Record each shared toy world once in the synthesis and refer to it from each entry's `notes`.
3. **Classify.** Seat and admissibility per 01, with these R4 rules:
   - A removal pass toward a reversed target (#334) is `blocked_steering` when the reversal is built from a fitted or harvested direction (ACSD, #210). It is `admissible_variant` at `targets` only when `2*base - installed` is computed from frozen teacher responses with no fitted direction, trained as a ParticleGAN slider; write which case in `notes`. As a separate non-ParticleGAN trainer it is `needs_mikkel` (ask below).
   - Any arm that adds a penalty (geometry axis, cos squared) is `blocked_formulation` for that arm; the entry still records the result, which is negative in every case here.
   - Every audit finding is a diagnostic and `admissible`.
4. **Seat strength audit (R4-specific).** Decide for each product property P1 to P5 and each application whether R4's findings bear on anything that ships.
   - P1: run the OFF tests on `main` and record the receipt. No R4 finding changes P1; say so once.
   - P4: in read-only clones of the product repos named in `docs/products.md`, list every stage that trains an adapter after it was accepted (resume of a finished slider, consolidation after merge, reward tuning, reuse of a trained student as the next teacher). Record file and line for each, or "none found" with the search terms used. Ask R6 (consolidation) and R1 (student-as-teacher in a collection loop) in `requests:` whether they plan such a stage.
   - P5: read `scripts/probe_pole_leakage.py` `measure` and `check()` and record whether any production readout compares displacements across separately parameterized networks. If none does (the snapshot reading), the canonicalization branch (#376, #382, #386, #406) gets `production_check: "none: leakage gate compares hidden states of one network"`.
   - P2 and P3: record which applications have a minus pole meant to remove a base trait, and which have a detected leaked trait in an adapter (from R3 and R5 ledgers, read each iteration).
   Output: a table in the synthesis, application by property, each cell `live`, `weak` or `none`, with the evidence.
5. **Promotion.** Promote at most one toy, and only if unit 4 marks P3 or P4 `live` for some application. Candidates: #346 (relearn ratio is the removal price) or #395 (a forward-only stitch sweep predicts that price). If nothing is live, promote nothing and say so in the synthesis.
6. **Requests.** Write `requests:` items only for what unit 4 found live:
   - to R7: a per-layer OFF profile (disable the adapter below layer k, read the trait) as the production analog of #391 and #395's stitch profile, if R7 owns layer selection diagnostics;
   - to R5: when a leaked trait is found, prefer re-collecting and retraining from cleaned targets over a post-hoc removal pass, citing #346 and #369;
   - `scripts/check_slider_gate.py` is shipped code, so not a `requests:` item: none expected; if unit 4 finds P4 live, an `asks:` line for Mikkel (00, "Shipped code") proposing a removal record that carries method, endpoint probe and relearn ratio (#346, #399).
7. **Synthesis.** `docs/research/synthesis/R4.md`: the shared toy world, the removal rules each with ledger ids, and the unit 4 table, split by application.
8. **Close list.** Grouped by disposition in the ledger PR description; one batched ask (00).

## Validation
Re-run (unit 1): the 03 commands, then confirm from `/tmp/r-$N-head.xml` and `/tmp/r-$N-main.xml` that `tests - skipped >= 1` and `failures == errors == 0`. Pass for a re-run: at least one test executed, zero failures and errors, per-seed values inside the bands pre-registered in the ledger, and two identical on-main runs. Starting bands, from the PR bodies, which R4 rewrites in its own words in each ledger entry before running:

| PR | Pre-registered pass rule (5 seeds) |
|---|---|
| #334 | removal arm ends below the plain floor on both channels on 5/5; off-policy arm ends above it on 5/5 |
| #344 | behavior floor reached by step 100 and margin retention at the floor >= 0.80 on 5/5 |
| #346 | relearn steps / fresh steps <= 0.15 on 5/5; on-policy and suppression clocks within 1.5x of each other on 5/5 |
| #350 | per-seed Spearman(audit recovery, relearn clock) <= -0.90 on 5/5 |
| #369 | joint-arm clock / behavior-arm clock <= 1.30 on 5/5 |
| #375 | per-seed arm ordering exact on 5/5; pooled Spearman recorded (PR reports -0.83 against a -0.90 claim, so PARTIAL if reproduced) |
| #376 | targeted arm abs(cos) <= 0.01 and its clock within 1 step of the behavior arm on 5/5 |
| #382, #386 | canonicalized targeted cosine equals the behavior arm's within 1e-6 on 5/5 |
| #406 | logit-MSE acceptance drift >= 1e-3 on 5/5 (PR reports 2e-2) |
| #395 | per-seed rank correlation of profile area with clock <= -0.80 within one budget class on 5/5 |
| #399 | at the #334 endpoint, resurrection reaches 0.10 within 70 to 95 steps; one rung deeper, final expression <= 0.01 at 300 steps, on 5/5 |
| others | the PR's own assertions, restated as a band, at least 4/5 seeds |

Unit 4: the P1 receipt is

```sh
CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  packages/particle-sliders-core/tests/test_adapter_true_off.py \
  packages/particle-sliders-core/tests/test_peft_scaling.py \
  --junitxml=/tmp/r4-p1.xml   # pass: 0 failures, 0 errors
```

with its receipt written to `docs/research/receipts/R4/p1-off.json` (03 format, `kind: "main"`, `pr: null`). The P4 search records its exact `grep -rnE` command and repo commits in `docs/research/receipts/R4/p4-search.json`. The unit passes when every cell of the application-by-property table has a verdict and a cited receipt or file and line.

Promoted toy (unit 5): 04's commands and mutation check, plus: the relearn ratio band holds on >= 4/5 seeds; with the install removed (mutation), the "removed" arm's clock is within 10% of fresh on >= 4/5 seeds, so the toy fails; the module docstring names the live P-code and the product stage it guards. Budget 120 s on one CPU core (#344 must be trimmed if it is ever a candidate).

CPU vs GPU: every R4 unit is CPU. No native run is planned. If Mikkel wants a native P3 check (repair one real adapter with a known leak), it is a Layer 2 run under the 03 GPU lease, and R4 only writes its protocol in the synthesis.

## Done check
```sh
ID=R4
# 05 global checks 1-6 with ID=R4, then:
git diff --name-only $(git merge-base origin/main HEAD) HEAD \
  | grep -vE '^(research/toys/R4/|docs/research/(ledger/R4\.jsonl|receipts/R4/|journal/R4\.md|synthesis/R4\.md))' \
  && { echo "R4 touched a path it does not own"; exit 1; } || echo "paths ok"
# every entry is tied to a product property
python - <<'PY'
import json, re
for l in open("docs/research/ledger/R4.jsonl"):
    e = json.loads(l); pc = e.get("production_check") or ""
    assert re.match(r"^(P[1-5]|none):", pc), (e["id"], pc)
print("properties ok")
PY
# the seat-strength table exists with a verdict in every cell
grep -qE '^\| *(image|video-av|music|speech|text-generation|text-decisions) *\|' docs/research/synthesis/R4.md
! grep -nE '\| *(\?|TBD|todo) *\|' docs/research/synthesis/R4.md
# P1 receipt present; at most one promoted toy, and only with a live property
test -f docs/research/receipts/R4/p1-off.json
test $(ls research/toys/R4/test_*.py 2>/dev/null | wc -l) -le 1
shopt -s nullglob
for f in research/toys/R4/test_*.py; do [ -e "$f" ] || continue; grep -qE 'P[34]' "$f" || { echo "no P-code: $f"; false; }; done
```

## Hands to Layer 2
- **All applications:** removing a slider is OFF, which is exact by bypass (P1); nothing in R4 changes that. A released strength must be measured on the same RAW (05).
- **A5 text generation, A6 text decisions:** where an adapter carries a leaked trait (refusal, abstention, a teacher's style), the toy evidence says behavioral removal leaves a cheap relearn path (about 0.1 of fresh cost) whatever the method, and composing methods does not help. Rule: repair by re-collecting and retraining from clean targets, not by a removal pass, unless a later stage never trains the adapter. Open question: whether R1's collection loop reuses a trained student as the next teacher (#286, #350 then apply).
- **A1 image, A2 video and audiovisual, A3 music, A4 speech:** P2 only. Minus-pole sliders are judged on held-out finished outputs at negative alpha; R4 adds no rule beyond reading the minus-side leakage terms. The per-layer OFF profile (#391, #395 analog) is a candidate diagnostic for choosing adapted layers, handed to R7.
- **Merging (via R6):** if consolidation trains a merged adapter, a trait removed before the merge can return; R4's #394 and #399 say audit after the last training stage, not before.
- **Every recipe card:** cite an R4 entry only through its P-code. An entry whose property is `none:` is background, not a recommendation.
- Open questions for every application: is there any post-release training stage (P4)? Until one exists, R4's relearn and resurrection results are recorded, not applied.

## Likely asks for Mikkel
- Is a separate non-ParticleGAN removal trainer (distilling toward `2*base - installed`) ever acceptable, or must any removal be a ParticleGAN slider trained against a reversed target? (choice)
- Is there, or will there be, any product stage that trains an adapter after it is accepted (resume, consolidation, reward tuning, student-as-teacher)? (yes/no, and which)
- If unit 4 finds no live P3 or P4 seat, may R4 close all 16 PRs as `ledger_only` or `superseded` with no promoted toy? (yes/no)

## Stop conditions
- Unit 4 finds no live seat for P2 to P5 in any application: finish units 1 to 3, write the synthesis saying the seat is weak, promote nothing, and stop after the close list.
- A proposed removal method needs a loss term or an optimizer change: record `blocked_formulation` and stop that thread.
- The shared toy world fails to reproduce at all on main (every chain member fails on the same assertion): record `not_reproduced` for the root (#334 or #346), give each descendant its own receipt and a `notes` line naming the shared failure, and do not debug the world.
