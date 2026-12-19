# R7. Adapter geometry, strength and direction findings

> Workstream ID: `R7`. Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md).

## Goal

This cluster is mostly activation-steering research: how to extract a clean
direction, which layer to read it from, how strong to push, and what a fine-tune
"is" geometrically. Sliders are trained LoRA adapters, not steering vectors
(Mikkel, 2026-10-26), so the question R7 answers is narrower: **which of these
findings change how a trained adapter is targeted, shaped, initialized, given its
teacher targets, set in strength, or audited**, and which are steering-route
results to record and close. "Cleaned up" means every PR re-run and recorded, each
claim split into its route part and its admissible part with 01's vocabulary, at
most four toys promoted onto shipped code, any layer-selection or initialization
rule held as a candidate until it is confirmed natively on two products of
different modality, and a short synthesis for Layer 2.

**Relation to steering code already on main.** #269 shipped `adaptive_steering.py`
and `prompt_steering.py`; `textsliders/reward_sliders/` (Music3 reward-derived
directions, `fit_direction`) also steers. R7 does not extend any of them as a
slider route (01). The admissible analogue of "where and how strongly to
intervene" is the strength of a trained adapter over positions and steps:
`native_lora.LoRANetwork.set_seq_gain` (#212, `tests/test_native_lora_token_budget.py`),
`strength_schedule.py`, `alpha_tune.py`, `alpha_search.py`. #209's PSR token
coefficients (`tests/test_psr_token_coefficients.py`) are on main as tested
research; treat them as a reference, not a seat to grow.

## Owns

- PRs: #210, #213, #214, #215, #216, #221, #222, #224, #231, #232, #233, #234, #237, #238, #241, #242, #243, #248, #254, #256, #272, #279, #283, #330, #332.
- Paths: `research/toys/R7/`, `docs/research/ledger/R7.jsonl`, `docs/research/receipts/R7/`, `docs/research/journal/R7.md`, `docs/research/synthesis/R7.md`, `docs/research/synthesis/R7-rules.json`.
- Branch: `goal/R7-ledger` (one draft PR against main).

## Non-goals

- No edits to shipped code outside owned paths: not `native_lora.py`, `routed_projection.py`, `initialization.py`, `strength_schedule.py`, `alpha_tune.py`, `teachers.py`, `docs/strength-schedules.md`. Implied changes go to `asks:` for Mikkel (02, `rework_to_core`; 00 "Shipped code").
- No edits to `adaptive_steering.py`, `prompt_steering.py` or `textsliders/reward_sliders/`, including tests, and no new steering code in toys beyond what a re-run needs.
- No change inside the ParticleGAN boundary. Update projection (CurvDelta), auxiliary margins (ASH) and corridor penalties are `blocked_formulation` unless a target, architecture or strength variant exists (01).
- No product-repo work. Native confirmations are protocols R7 writes and Layer 2 runs, or runs R7 does with released product CLIs unchanged under the GPU lease.
- No PRs owned by another workstream. #242's child #282 is R6's; #235 and #220 are W1's; #278 is R5's.

## Snapshot (2026-12-01)

- 25 PRs. 20 based on `main`, all listed 2026-11-21 (#210 to #256). 5 based on `develop`: #272 (2026-11-21), #279 and #283 (2026-11-22), #330 and #332 (2026-11-25). Cycles named in bodies: 2 (#214), 5 (#237), 7 (#241), 15 and 16 (#283), 17 (#279), 28 (#330).
- One added test file each, 162 to 362 lines, 6,790 lines in all. Torch only; all but #213, #214, #215 and #332 also import numpy.
- None imports shipped code. All import `particlegan` only inside an EMPF skip gate. #242 also skips unless particlegan is exactly 0.10.1, so it skips both at its head pin (0.9.5) and on main (0.12.0).
- Bodies report runs on pop-os with particlegan 0.10.1. Seeds: 3 in most toys; 4 in #224; 5 in #279, #330, #332.
- Files named in "How particle sliders would use this": `textsliders/reward_sliders/directions.py` 11 (#231, #232, #233, #234, #237, #243, #254, #256, #272, #283, #330); `teachers.py` 7 (#213, #216, #231, #232, #237, #254, #332); `lifecycle.py` 6 (#215, #234, #238, #242, #256, #283); `distillation.py` 4 (#213, #241, #242, #248); `textsliders/calibrate_scale.py` 4 (#214, #224, #238, #256); `native_lora.py` 3 (#242, #248, #254); `textsliders/distribution_probe.py` 3 (#224, #238, #256); `textsliders/train_lm_slider_music3.py` 3 (#214, #248, #279).
- No body names `initialization.py`, `routed_projection.py`, `strength_schedule.py` or `alpha_tune.py`, though those are the seats where admissible versions would land.
- `teachers.py` already transforms LM teacher targets by subtraction and guards (`lm_hold_dir`, `lm_pair_odd_sub_e`, `lm_faithful_sub_e`, `lm_blend_guard`). That is the `targets` seat for the direction-cleaning family.

## Chain map

```
#209 (merged) -> #213, #214, #215, #216        #210 -> #213, #216
#216 -> #222 -> #272                            #231, #237 -> #272 -> #330 <- #238 <- #212 (merged)
#232, #237, #243 -> #254 -> #332 <- #248        #235 (W1) -> #224
#278 (R5) -> #283                               #242 -> #282 (R6)
```

Candidate supersessions (verify by reading both toys):

- #330 by #272: #330 reports INSEP separability 0.96-correlated with #272's coherence and slightly weaker. Superseded only if #330's toy contains #272's coherence arm.
- #279 by an R7 target-deflation toy built from #254: same goal (keep a trait out), but #279's mechanism is a loss term. Not superseded by #254 itself.
- #232, #237, #243 are siblings (centering, sharp removal, CCS), not supersessions. One combined target-side toy may cover all three as arms.

## Starting classification (to verify, not verdicts)

| PR | Claim (own words, <= 15 words) | PR-claimed verdict | Seat | Admissibility | Proposed disposition |
|---|---|---|---|---|---|
| #210 | Steered self-teacher from a budget-contrast direction distills a better student | reproduced (3 seeds) | targets | blocked_steering | ledger_only |
| #213 | Internalizing a steering shift: full-state reconstruction beats projection maximizing and imitation | reproduced | targets | blocked_steering ? | ledger_only |
| #214 | A margin auxiliary loss improves a learned steering signal | reproduced | none | blocked_formulation | ledger_only |
| #215 | Cross-cause abstention leakage tracks the shared direction component | reproduced | gate | admissible ? (diagnostic on a trained slider) | ledger_only |
| #216 | Leave-one-out filtered contrast pairs separate otherwise collinear behaviors | reproduced | collection | admissible ? | ledger_only (reassign R1 ?) |
| #221 | Displacement extent and separability rank layers oppositely; separability can pick dead layers | reproduced | architecture | admissible ? | promote_toy, native candidate |
| #222 | Pooled direction fails clustered behaviors; per-cluster local directions recover them | reproduced | architecture | admissible_variant ? (routed particles, not local vectors) | ledger_only |
| #224 | Budgeted strength choice beats fixed strength; protected probes miss untested damage | reproduced (4 seeds) | strength | admissible | promote_toy, rework_to_core |
| #231 | Best probing direction is not the best steering direction | reproduced | none | blocked_steering ? | ledger_only |
| #232 | Projecting out the shared mean mode cleans a harvested direction | reproduced | targets | admissible_variant ? | ledger_only (arm in deflation toy) |
| #233 | Attribution-weighted token pooling beats a uniform contrast direction | reproduced | targets | blocked_steering ? | ledger_only |
| #234 | A decodable failure is not fixable by one fixed direction at tolerable cost | reproduced | gate | admissible ? (diagnostic) | ledger_only |
| #237 | Removing a small sharp subspace restores clean behavior change | reproduced | targets | admissible_variant ? | ledger_only (arm in deflation toy) |
| #238 | Calibration-time robustness score ranks behavior survival under dynamics shift | reproduced (3 seeds) | gate | admissible ? (diagnostic) | ledger_only |
| #241 | Full-target regression avoids the noise amplification of sampled-label distillation | reproduced | targets | blocked_steering ? | ledger_only |
| #242 | A weight edit's mean effect equals its first-order activation displacement | reproduced | gate | admissible (reads a trained adapter) | promote_toy |
| #243 | Contrastive covariance suppresses a planted topic confound in a direction | reproduced | targets | admissible_variant ? | ledger_only (arm in deflation toy) |
| #248 | Projecting updates onto low-curvature directions preserves capability at matched gain | reproduced | architecture | blocked_formulation (variant: fixed low-curvature adapter basis ?) | ledger_only |
| #254 | Diagnose then deflate the nuisance during learning cuts leakage about 55% | reproduced, re-scoped | targets | admissible_variant | promote_toy (target-side) |
| #256 | Much of an RL fine-tune's gain is a constant shift | reproduced | none | blocked_steering (as route) | ledger_only |
| #272 | Coherence of paired differences predicts how well a contrast direction works | proven | gate | admissible ? (teacher-pair diagnostic) | ledger_only |
| #279 | A probe-space corridor penalty suppresses trait drift during training | proven | none | blocked_formulation | ledger_only or superseded |
| #283 | Fine-tuning reweights existing components before adding new structure | proven | architecture | admissible ? (diagnostic) | ledger_only |
| #330 | Separability is a near-duplicate cross-check of pair coherence | proven, redundant | gate | admissible ? | superseded (by #272 ?) |
| #332 | Fisher-priced example admission beats alignment-only selection | proven | collection | admissible | ledger_only (reassign R1 ?) |

`?` marks a judgment call. "Diagnostic" entries are admissible only when the
measurement runs on a trained adapter or on its teacher pairs, never as a step in
building a direction to apply at inference.

## Work units, in order

1. **Re-run all 25** at head and on main (03). Head venv: the head's own core plus `particlegan==0.10.1`. A skip is `not_run` with the reason. For #242, and any toy whose EMPF gate skips on 0.12.0, add one `main-noguard` run in which only the version or recipe check is removed; the one-line diff goes in the receipt `notes`.
2. **Admissibility first.** Before promoting anything, write every entry's `seat`, `admissibility` and 02's `route` field, one of `steering | diagnostic | targets | architecture | strength | collection`. Split mixed claims: the route part decides admissibility, and an admissible remainder goes in `variant`.
3. **Resolve chains:** #330 against #272; #279 against the deflation toy; #213 and #216 against #209 on main.
4. **Map "where to intervene" findings to strength.** For each claim about positions, steps or tokens, check whether it can be written as a gain envelope on a trained adapter (`set_seq_gain`, `strength_schedule.py`). If it can, the seat is `strength`; if not, the claim is about a steering route.
5. **Promote at most four toys, each calling shipped code** (04 rule 9):
   - a. `test_layer_selection.py` (#221): a tiny host whose candidate layers are wrapped by `native_lora.LoRANetwork` through an explicit target plan (as `tests/test_explicit_lora_targets.py` does); adapters fit at each layer by a plain torch learner.
   - b. `test_strength_frontier.py` (#224): strength picked on a behavior and capability grid with `alpha_search.search_alpha` where its API fits, else a docstring line says why.
   - c. `test_adapter_displacement.py` (#242): first-order displacement of a `native_lora.LoRAModule` delta versus its realized effect, swept with `apply_continuous_lora_scale`.
   - d. `test_target_deflation.py` (#254 with #232, #237, #243 as arms): the nuisance is removed from teacher **targets** before fitting, using `teachers.lm_pair_odd_sub_e` or `lm_hold_dir` where the shapes allow.
6. **Native protocol for every `architecture` rule** (layer selection, initialization, routing): write it in the synthesis with arms, products and thresholds (below). Run it yourself under the GPU lease with released product CLIs, or file it in `requests:` to the two A-workstreams it names. A receipt written by another workstream is cited as `{"receipt": "<branch>:<path>"}` and checked with `git cat-file -e <branch>:<path>`. Until those ledgers are on main the rule stays at `native-1` or `candidate`; `adopt` is set in a follow-up PR once they are.
7. **Write the synthesis** `docs/research/synthesis/R7.md` and `R7-rules.json` (one object per rule: `id` in the form `R7.rule-<k>` so it is never read as a ledger id, `kind` in `layer | init | routing | targets | strength | diagnostic`, `status` in `toy | candidate | native-1 | adopt | rejected`, `ledger_ids`, `native_receipts` as `[{receipt, product, modality}]`).
8. **Assemble the close list**, with all `blocked_steering` and `blocked_formulation` entries in one batch.

## Validation

**Unit 1 (re-run).** 03's commands. Pass: exit 0, junit `failures == errors == skipped == 0`,
identical on-main metrics on two runs. Head venv (throwaway; never pip install into the main venv for a head run):

```sh
python -m venv /tmp/R7-venv-head-$N
/tmp/R7-venv-head-$N/bin/pip install -q --no-deps "../wt-$N/packages/particle-sliders-core"
/tmp/R7-venv-head-$N/bin/pip install -q "particlegan==0.10.1" numpy torch pytest
# run 03's at-head pytest with /tmp/R7-venv-head-$N/bin/python; record its particlegan version in the receipt
```

Toys that assert on 3 or 4 seeds keep their verdict as `partial` at best until a
5-seed run (seeds extended in a copy, not in the PR; receipt `<PR>-main-5seed.json`, 03) holds the same ordering.

**Unit 2 (admissibility).** Valid when the check in *Done check* passes and every
entry with `route` `steering` is `blocked_steering`.

**Unit 5 (promoted toys, CPU).**

```sh
export RESEARCH_METRICS_DIR=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' python -m pytest -q -s research/toys/R7 -p no:cacheprovider
CUDA_VISIBLE_DEVICES='' python -m pytest -q packages/particle-sliders-core/tests/test_native_lora_token_budget.py \
  packages/particle-sliders-core/tests/test_explicit_lora_targets.py packages/particle-sliders-core/tests/test_strength_schedule.py
```

Pre-registered thresholds, written into the ledger before the first run:

| Toy | Sanity arm | Claim | Control |
|---|---|---|---|
| 5a layers | the planted best layer's adapter reaches >= 0.9 of the target gain | the displacement-extent pick reaches >= 0.9 of the best layer's realized gain on >= 4 of 5 seeds; the separability pick is lower by >= 0.3 on the mean | low-variation world: both criteria pick the same layer on >= 4 of 5 seeds |
| 5b strength | at strength 0 the output equals the host exactly | the frontier pick beats the fixed default by >= 0.1 gain on >= 4 of 5 seeds with protected loss <= budget; untested-capability loss at the pick exceeds the budget on >= 4 of 5 seeds (asserted as the warning) | random-direction adapter of matched norm: gain <= 0.2 |
| 5c displacement | at scale 0 the displacement is exactly 0 | relative first-order error <= 0.1 at scale <= 0.25 on 5 of 5 seeds, and grows with scale on >= 4 of 5; two adapters' predicted displacements add within 0.15 at scale 0.25 | a different adapter's prediction: cosine with the realized displacement <= 0.2 |
| 5d deflation | with no nuisance planted, deflated and plain targets give the same adapter within 1e-6 | nuisance leakage <= 0.5 of plain on >= 4 of 5 seeds with intended gain >= 0.9 of plain | deflating a random direction: leakage within 0.1 of plain |

Each promoted file meets 04 in full, including the mutation check.

**Unit 6 (native confirmation, GPU).** Required before any `layer`, `init` or
`routing` rule may reach status `adopt`. Layer 2 may not adopt such a rule before then.

- Two products of **different modality** from [docs/products.md](../products.md): one image product (for example Anima or Krea2) and one of text, music or speech (for example Glimmer, Qwen3.5 or Music3).
- Arms per product: rule-chosen layers (or init), the product's current default targets (or init), and random layers at the same count. Adapter parameter count matched across arms. ParticleGAN recipe and learning rate unchanged.
- At least 3 training seeds per arm, held-out cases not used to choose layers, all of 03's native evidence fields, and a finished-output score fixed before the run. Jev/NanoGPT scoring (including a product command that runs Jev) is a new paid call (00): put the call count and cost estimate in `asks:` and wait for the yes. Otherwise use a non-paid product scorer or file the run to the A workstream.
- Adopt only if, on **both** products, the rule arm beats the default on the mean and on >= 2 of 3 seeds, beats the random-layer arm on the mean, and OFF stays exact. One product passing gives `native-1`. A failure on either gives `rejected` for that modality, recorded with its receipt.
- `targets` and `strength` rules need one native product run (`native-1`) to be handed to Layer 2 as candidates. Diagnostics need none, but the synthesis must say they are unconfirmed.

## Done check

```sh
ID=R7
# 05 global checks 1 to 6, with ID=R7
B=$(git merge-base origin/main HEAD)
git diff --name-only $B HEAD | grep -E 'adaptive_steering|prompt_steering|reward_sliders/' \
  && { echo "steering code touched"; exit 1; }
python - <<'PY'
import json, os, subprocess
have = lambda p: subprocess.run(["git", "cat-file", "-e", p]).returncode == 0 if ":" in p else os.path.exists(p)
led = [json.loads(l) for l in open("docs/research/ledger/R7.jsonl")]
routes = {"steering", "diagnostic", "targets", "architecture", "strength", "collection"}
for e in led:
    r = e.get("route")
    assert r in routes, (e["id"], "route field missing or not an R7 route")
    if r == "steering":
        assert e["admissibility"] == "blocked_steering", e["id"]
ids = {e["id"] for e in led}
for rule in json.load(open("docs/research/synthesis/R7-rules.json")):
    assert set(rule["ledger_ids"]) <= ids, rule["id"]
    if rule["kind"] in ("layer", "init", "routing") and rule["status"] == "adopt":
        n = rule["native_receipts"]
        assert len({x["modality"] for x in n}) >= 2, (rule["id"], "needs two modalities")
        assert all(have(x["receipt"]) for x in n), rule["id"]
print("R7 ok", len(led))
PY
```

## Hands to Layer 2

- **All (A1 to A6):** the list of R7 rules with status, each with the native protocol above. Nothing with status `toy` or `candidate` belongs in a recipe card's recommendation; it may appear only as "untested".
- **Layer selection and init (#221, #283):** a candidate rule and the two-modality protocol. A1 plus one of A3, A4, A5 run it.
- **Strength (#224, #238):** a strength pick under an explicit capability budget, and the warning that protected probes do not certify untested capabilities. Every application should add one held-out capability probe when tuning alpha.
- **Targets (#254, #232, #237, #243):** whether target-side nuisance deflation through `teachers.py` reduced leakage at matched gain, mainly for A5 and A6 multi-axis text sliders.
- **Diagnostics (#215, #234, #242, #272):** readouts on a trained adapter or its teacher pairs that a recipe may report beside its score. They gate nothing until confirmed.
- **Open questions:** which `blocked_steering` claims Mikkel wants revisited, if any (none by default).

## Likely asks for Mikkel

- Do target-side cleanups of teacher targets (centering, sharp removal, CCS, EDITORS deflation) count as `targets` and so fair game, not as a steering route? (yes / no)
- `textsliders/reward_sliders/` steers with harvested directions. Keep it as a place for diagnostics, or freeze it and record-and-close every PR that only improves its direction harvest? (keep / freeze)
- Close every `blocked_steering` and `blocked_formulation` R7 PR as ledger-only in one batch? (yes / no)
- Should a capability-budgeted strength pick (#224) be proposed to Mikkel as an `alpha_tune` option (00, Shipped code)? (yes / no)
- Unit 6 native runs scored by Jev or NanoGPT are new paid calls: approve N calls at about $X (count and estimate in `asks:`)? (yes / no)

## Stop conditions

- A unit would apply a direction at inference in place of the adapter, or train an adapter to reproduce a steering vector: record `blocked_steering` and stop that unit. Re-running the PR's own toy is the only exception.
- A layer, init or routing rule fails native confirmation on one modality: mark it `rejected` for that modality. Do not retune it per product to rescue it.
- A finding is reachable only through a loss term or update projection, and no target, architecture or strength variant can be written in one sentence: `blocked_formulation`, no variant toy.
