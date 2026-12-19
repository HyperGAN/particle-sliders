# R1. Collection and on-policy distillation

> Workstream ID: `R1`. Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md).

## Goal

This cluster asks one question for sliders: which teacher examples should be gathered, admitted, labeled and replayed before they enter the ParticleGAN game, and in what order. The 41 PRs test on-policy distillation papers (OPD, OPSD, SSD, SH-OPD, CARE-OPD, VOPD, VV-OPD, FrontierSD, Gumbel substitution, replay order, privileged teachers, mismatch dynamics) as torch-only toys. Most of them propose an "on-policy rollout loop" for `distillation.py`, which does not exist; the collection that does exist is the Vibe collector. Cleaned up means: every PR re-run and recorded in the ledger with a receipt, every finding translated from "OPD objective" language into a seat that is outside the ParticleGAN boundary or marked blocked, four or five toys promoted as planted-optimum benchmarks for collection rules, a synthesis that tells each application brief which collection rules to try natively, and one batched close list.

## Owns

- PRs: #217, #218, #223, #226, #227, #249, #281, #289, #290, #296, #298, #301, #303, #306, #310, #312, #316, #317, #319, #322, #326, #327, #329, #333, #343, #347, #351, #363, #366, #367, #370, #372, #377, #380, #381, #385, #389, #401, #404, #405, #408.
- Paths: `research/toys/R1/`, `docs/research/ledger/R1.jsonl`, `docs/research/receipts/R1/`, `docs/research/journal/R1.md`, `docs/research/synthesis/R1.md`.
- Branch: `goal/R1-ledger` (one draft PR against main).

## Non-goals

- No change to shipped code outside owned paths. In particular do not edit `packages/particle-sliders-vibe/`, `VIBE-COLLECTION.md`, `distillation.py`, `teachers.py` or `_training.py`; file each needed change under `asks:` for Mikkel (00, Shipped code).
- No change inside the ParticleGAN boundary (01). Do not implement an objective, loss weighting, KL anchor, sign reward, gradient surgery or update constraint from these PRs, even as a helper "beside" `fit_routed_down`.
- Do not build the on-policy rollout loop. R1 records what such a loop would need; whether one is allowed is an ask.
- No product-repo work and no GPU runs. Native confirmation is named here and run by Layer 2 (A1 to A6).
- No action on chain neighbours owned elsewhere: #210, #213, #279 (R7), #273, #275, #318 (R5), #334 (R4), #384, #396, #397 (R3).

## Snapshot (2026-12-01)

- 41 PRs, 19,187 added lines in all (inventory). 6 are based on `main` (#217, #218, #223, #226, #227, #249) and 35 on `develop`. Dates in the PR list run from 2026-11-21 to 2026-12-01. Bodies label paper-watch cycles from 2 (#217) to 49 (#408).
- Each PR adds exactly one file under `packages/particle-sliders-core/tests/` and nothing else.
- No toy imports shipped `particle_sliders` code. All 41 import `particlegan`, but only as a skip guard: `get_recipe("empf", loss="relativistic")`, skipping unless `effective_critic_formulation == "empf"` (checked in #217, #301, #343, #370, #408; the guard pattern is credited to #273). The learners are local logit tables or linear maps trained with CE, KL or REINFORCE, not ParticleGAN.
- PR heads pin core 0.14.2 and `particlegan==0.9.5`, but bodies report runs on pop-os with particlegan 0.10.1 (for example #290, #343, #370, #377). `main` pins 0.12.0. A guard skip makes pytest exit 0 with nothing run.
- Seeds: 3 in #217, #218, #223, #226, #227, #249, #296, #316; 4 in #317; 5 to 8 in the other 32.
- Use sections: 34 bodies have a "How Particle Sliders would use this" heading and the rest state it inline. Files named there: `distillation.py` in 39 of 41, `teachers.py` 8, `_training.py` 6, `scripts/check_slider_gate.py` 5, `formulation_game.py` 4, `textsliders/slider_targets.py` 2, `slider_pipeline/spec.py` 1. Nearly every body says the same thing: `distillation.py` holds only `fit_routed_down` and the rollout loop "does not exist yet". That is true on `main` (36 lines, one function).
- No body names the collection code that does exist: `collect()` in `packages/particle-sliders-vibe/src/particle_sliders_vibe/__init__.py` and `TeacherAdmission` in `teacher_admission.py`, used by `image_workflow.py` (minimum 0.35) and `text_workflow.py` (minimum 0.65), documented in `packages/particle-sliders-core/VIBE-COLLECTION.md` and `docs/vibe.md`. Translating findings onto that seat is R1's main job.

## Chain map

From PR bodies and the `#NNN` references inside each toy. A chain line is provenance, not supersession.

```
privilege:     #210(R7) -> #217 -> #316 ;  #218 -> #329 ;  #218 -> #322
positions:     #223 -> #227 ;  #223, #227, #281 -> #301 ;  #249, #290, #322 -> #327
protection:    #281 -> #301 -> #303 -> #306 -> #310 -> #312 ;  #310 -> #319 -> #326 -> #333
consumption:   #310 -> #317 -> #327
three-layer:   #326, #327, #333, #334(R4) -> #343 -> #347 -> #351 -> #366
               #343 -> #363 -> #367 -> #372 -> #377 -> #380 -> #385
               #343 x #327 x #347 -> #370 -> #385
collection:    #343 -> #401 ;  #343 -> #405 ;  #343 -> #408
credit:        #322, #327 -> #381 -> #384(R3) -> #389 -> #396, #397(R3) -> #404
standalone:    #226, #289, #296, #298
```

Candidate supersessions to verify by reading both toys (02):

- #303 by #306: #306 re-runs #303's sampled-PCGrad arm beside CAGrad and calibrates to #301/#303's tables.
- #317 by #327: #327 adapts #317's geometry and reports the Gumbel result in a stronger form.
- #326 by #333: #333 re-runs #326's binary arms as its first rows.
- #377 by #380: #380 says its gated arm replicates #377 cell for cell.
- #347 by #370, partly: #370 contains a feedback-gate arm; check it keeps #347's shuffled and oracle controls.
- #227 by #408?: both price how a per-round budget is spread along a rollout; confirm #408 has a uniform-spread arm equivalent to #227's.
- Not #343 by #370: #370's toy has no replay or hindsight arm, so #343's claim (b) stands alone.

Overlaps (same mechanism, different toys): #223, #290 and #275 (R5) all select high-divergence tokens; #363 and #367 apply the same three-number protocol; #389 and #404 both depend on #384 (R3).

## Starting classification (to verify, not verdicts)

Seat and admissibility use 01. `?` marks a judgment call. "Variant" means the PR's mechanism is a loss or update change and the outside-the-boundary version is named in Work unit 4.

| PR | Claim (own words) | PR-claimed verdict | Seat | Admissibility | Proposed disposition |
|---|---|---|---|---|---|
| #217 | Selection signal is load-bearing; no-privilege control recovers about 19% | paper warning not reproduced | collection | admissible? (diagnostic only) | ledger_only |
| #218 | Student-side shuffle helps; teacher-side corruption degrades | reproduces in full | collection | admissible | promote_toy? |
| #223 | Divergence-gated positions match full distillation at about 26% of tokens | supported (table) | collection | admissible | ledger_only |
| #226 | Compatible (LCS) references beat arbitrary successful references | supported (table) | collection | admissible | ledger_only |
| #227 | One random horizon per batch matches dense at about half the budget | supported (table) | collection | admissible | superseded? (#408) |
| #249 | Sequence-level objectives learn positions in reverse order | reproduced | none | blocked_formulation | ledger_only |
| #281 | Raw agreement rewards a degenerate student; excess and deficit mass do not | PROVEN | collection | admissible? (step cap blocked) | ledger_only |
| #289 | Constraining SFT to on-policy update signs transfers generalization | reproduced | none | blocked_formulation | ledger_only |
| #290 | Sign rewards on disagreement tokens match KL distillation | reproduced | targets | admissible_variant | ledger_only |
| #296 | Keeping the eliciting instruction beats success-filtered harvesting | PROVEN | collection | admissible | ledger_only |
| #298 | KL-to-base suppresses trait loading; late anchor wins, not early | PARTIAL | none | blocked_formulation | ledger_only |
| #301 | Mismatched states resist sampled updates and interfere with matched ones | PARTIAL | collection | admissible_variant | ledger_only |
| #303 | PCGrad protects matched states only with a dense reference | PARTIAL | none | blocked_formulation | superseded? (#306) |
| #306 | CAGrad follows the same dense-only law | PARTIAL | none | blocked_formulation | ledger_only |
| #310 | Averaging a sampled reference saturates above dense protection | PARTIAL | none | blocked_formulation | ledger_only |
| #312 | Dense-reference protection decays unless refreshed every step | PROVEN | none | blocked_formulation | ledger_only |
| #316 | An EMA-coupled teacher never beats the frozen privileged teacher | PARTIAL | targets | needs_mikkel (ask 4) | ledger_only |
| #317 | Gumbel substitution removes sampler drift without knowing the sampler | PROVEN, one leg PARTIAL | targets | admissible | superseded? (#327) |
| #319 | An unbiased sparse reference protects as well as a dense one | PROVEN | none | blocked_formulation | ledger_only |
| #322 | Contrast-weighting gain is all selection; weak teacher adds nothing | NOT REPRODUCED (one leg) | collection | admissible_variant | ledger_only |
| #326 | Densified verifier feedback reaches unsampled actions via a fallback | PARTIAL | targets | admissible_variant | superseded? (#333) |
| #327 | Gumbel-matched labeling removes drift; contrast weighting is a second layer | PROVEN | targets | admissible (Gumbel part) | promote_toy? |
| #329 | Shuffled-context self-distillation installs evidence-order invariance | PROVEN | collection | admissible | ledger_only |
| #333 | A graded verifier makes densification informative, not fallback | PARTIAL | targets | admissible_variant | ledger_only |
| #343 | Student-seeded coverage plus confidence gate plus hindsight replay | PROVEN | collection | admissible | promote_toy |
| #347 | Confidence-gating feedback before densification removes imported error | PROVEN | collection | admissible | superseded? (#370) |
| #351 | The feedback gate needs a stronger signal than the collection gate | PROVEN | collection | admissible | ledger_only |
| #363 | Admission precision, target precision and utility rank gates differently | PROVEN | gate? | admissible | ledger_only |
| #366 | A disagreement-rate selector picks the right feedback mitigation | PROVEN | collection | admissible | ledger_only |
| #367 | Three-number protocol on the feedback gate; one leg fails | PARTIAL | collection | admissible | ledger_only |
| #370 | Collection, labeling and feedback layers compose in a joint ablation | PROVEN | collection | admissible | promote_toy |
| #372 | Renormalizing gated target mass recovers dilution; tail is coverage-bound | PARTIAL | targets | admissible | ledger_only |
| #377 | Tail fit is buyable only by routing dropped states to collection | PROVEN | collection | admissible | superseded? (#380) |
| #380 | Routing's imported error rises as the gate signal weakens | PROVEN | collection | admissible | ledger_only |
| #381 | Privileged credit points the wrong way; project onto reachable forms | PROVEN | targets | admissible | ledger_only |
| #385 | Total confidence budget matters about 4x more than its split | PARTIAL | collection | admissible | ledger_only |
| #389 | Privileged trajectories need no correctness check before use | PROVEN | collection | admissible | ledger_only |
| #401 | Temporal replay order forgets 2x shuffled; reverse order nearly none | PROVEN | collection | admissible | promote_toy |
| #404 | Reversing the privileged direction restores effort; one claim fails | NOT REPRODUCED (one leg) | targets | admissible_variant? | ledger_only |
| #405 | Claim-level gating keeps about 47% more good supervision than response-level | PROVEN | collection | admissible | ledger_only |
| #408 | Supervising from the earliest unreliable position beats spreading | PROVEN | collection | admissible | promote_toy |

## Work units, in order

1. **Environment matrix.** Build three CPU venvs per 03: `main` (particlegan 0.12.0), `head` (from a PR head's own core, particlegan 0.9.5) and `reported` (particlegan 0.10.1, the version the bodies report). In each, record whether the `empf` guard resolves (Validation 1). Write the result into `state:` before any re-run, because it decides whether runs are real or skipped.
2. **Re-run all 41.** For each PR: at head, on main, and a determinism repeat on main (03). If the guard skips, add a `main-noguard` run (receipt `<PR>-main-noguard.json`) with only the guard call removed, after confirming the recipe object is used nowhere else. For the nine toys with 3 or 4 seeds, add a `main-5seed` run widened to seeds 0 to 4 (receipt `<PR>-main-5seed.json`). Order: the six `main`-based PRs, then the promote candidates (#343, #370, #401, #408, #218, #327), then chain order.
3. **Resolve chains.** For each candidate supersession above, read both toys and set `chain.superseded_by` only if the later toy contains the earlier arms and reaches the same or a stronger conclusion (02). Record overlaps in `notes`.
4. **Classify and translate.** Fill `seat`, `admissibility` and `variant` for every entry. Use this translation from toy terms to slider terms, and write it at the top of the synthesis:
   - rollout or state: a context (prompt pair and seed) and, for diffusion, a denoising position on the captured path; "student-seeded" means contexts rendered with the saved RAW applied, not the frozen base alone.
   - teacher confidence or verifier: the Jev decision distribution that the collector already retains (`VIBE-COLLECTION.md`), or the product's finished-output score.
   - admission gate: `TeacherAdmission` thresholds and the qualification rules in `docs/vibe.md` section 1.
   - matched sampling (#317, #327): the existing rule that teacher responses are compared at the same latent and timestep (`docs/vibe.md` section 2).
   Named variants: #290 and #322 become a selection rule (collect or mask only positions or contexts where teachers disagree), not a sign or contrast loss. #301 becomes "flag low top-p-mass states and re-collect or drop them", not a targeted correction term. #326 and #333 become verifier-weighted target construction before the game, not a dense loss term. #404 becomes negating the privileged component of the frozen target, not flipping a loss sign; mark it `?` and confirm that this is not a steering route (01). #281's Hellinger step cap stays blocked; its admission variables are the admissible part. #303 to #319, #249, #289 and #298 are `blocked_formulation` with no variant; their PR asks are update-rule or loss changes.
5. **Promote toys.** Bring #343, #370, #401 and #408 (and #218 or #327 only if a decision depends on them) to 04's standard under `research/toys/R1/`. Remove the `particlegan` guard (the learners are not ParticleGAN, 04 item 10) and say in the docstring that the EMPF recipe guard was removed (do not name the module or the function). Each must have a planted optimum: a world where the best collection policy is known and an oracle arm reaches it. Add one hook test, `research/toys/R1/test_vibe_collection_hook.py`, that runs shipped `particle_sliders_vibe.collect()` with a fake product factory (the pattern in `packages/particle-sliders-vibe/tests/test_vibe.py`) whose score has planted best pairs, then applies the promoted ordering and gating rules to the resulting `collection.json` and checks they recover the planted set. This is how the toys meet 04 item 9 while the rules are not in shipped code.
6. **Asks.** For each promoted rule that implies a collector change (confidence gate, student-seeded rounds, emission order, per-question gating), write an `asks:` line for Mikkel (00, Shipped code) naming `packages/particle-sliders-vibe/` and the change. Ledger disposition stays `promote_toy`; do not use `rework_to_core` for code you do not own.
7. **Synthesis.** Write `docs/research/synthesis/R1.md`: the translation table, then at most ten rules, each with ledger ids, seat, applications, the planted-optimum toy that pins it and its native confirmation (Validation 5). Then a "blocked" list in one paragraph and the open asks.
8. **Close list.** Group by disposition in the ledger PR description and put one batched request in `asks:`.

## Validation

All R1 units are CPU. None needs a GPU. Pre-register every threshold in the ledger entry before its run (00).

1. Guard check, per venv. Pass: prints a version and `empf`. Anything else means every toy will skip in that venv.
   ```sh
   CUDA_VISIBLE_DEVICES='' python - <<'PY'
   import particlegan; from particlegan import get_recipe
   r = get_recipe("empf", loss="relativistic")
   print(particlegan.__version__, getattr(r, "effective_critic_formulation", None))
   PY
   ```
2. Re-run (03 commands), then this junit check. A run counts only if it exits 0: at least one test, no failure, error or skip. A skipped run is `not_run`, never `pass`.
   ```sh
   python - /tmp/r-$N-main.xml <<'PY'
   import sys, xml.etree.ElementTree as ET
   r = ET.parse(sys.argv[1]).getroot(); s = r if r.tag == "testsuite" else r.find("testsuite")
   t, f, e, k = (int(s.get(x, 0)) for x in ("tests", "failures", "errors", "skipped"))
   print("tests", t, "fail", f, "err", e, "skip", k); sys.exit(0 if t and not (f or e or k) else 1)
   PY
   ```
   No-guard run, only after `grep -nE 'recipe\.|get_recipe\(' "$F"` shows nothing outside `_empf_recipe`:
   `sed -i -E 's/^(\s*)_empf_recipe\(\)$/\1pass  # R1 no-guard/' ../wt-main-$N/"$F"`.
   Widened seeds for the 3- and 4-seed toys: `sed -i -E 's/\(0, 1, 2\)/(0, 1, 2, 3, 4)/g; s/range\([34]\)/range(5)/g'` on the worktree copy, then `git -C ../wt-main-$N diff` must touch only seed loops. Judge the `main-5seed` run by the ledger threshold, not by the toy's own per-seed asserts.
   Determinism: run on main twice; `cmp` of the two logs after `grep -vE ' in [0-9.]+s|passed|warning'` must be empty.
   Verdict rule (default threshold for every R1 entry): a claim leg is reproduced when its headline ordering holds on at least 4 of 5 seeds and on the seed mean. `proven` when all legs hold, `partial` when some do, `not_reproduced` when the headline leg fails, `unresolved` after three failed attempts or a nondeterministic log.
3. Supersession. Pass when the ledger `notes` names, for both toys, the arm names that match and the later toy's receipt shows those arms at or beyond the earlier toy's values on the same seeds.
4. Classification. Pass when this prints `ok` (run after each batch):
   ```sh
   python - <<'PY'
   import json
   for l in open("docs/research/ledger/R1.jsonl"):
       e = json.loads(l)
       if e["admissibility"] == "admissible_variant": assert e.get("variant"), e["id"]
       if e["admissibility"].startswith("blocked"): assert e["disposition"] in ("ledger_only", "superseded"), e["id"]
       if e["disposition"] == "superseded": assert e["chain"]["superseded_by"], e["id"]
   print("ok")
   PY
   ```
5. Promoted toys. 04's validation and mutation check, plus these R1 thresholds as named constants in each file:
   - `ORACLE_GAP = 0.02`: the rule's arm is within 0.02 of the oracle arm on the primary metric on at least 4 of 5 seeds. If the metric's scale makes 0.02 meaningless, set and justify another value in the ledger before the run.
   - The rule's arm beats the shuffled-signal control on 5 of 5 seeds, and beats the naive baseline (uniform, teacher-only or temporal order) by the PR's demonstrated margin on at least 4 of 5 seeds and on the mean.
   - Mutation: replacing the rule's signal with a seeded permutation makes the file fail. Record that failing run as receipt `docs/research/receipts/R1/<PR>-mutation.json` (kind `mutation`, nonzero `exit_code` expected).
   - `grep -nE '^\s*(import|from)\s+particlegan|importorskip\(.particlegan|get_recipe\(' research/toys/R1/*.py` prints nothing; the whole folder runs in under 120 seconds per file.
   - Hook test: `python -m pip install -e ./packages/particle-sliders-vibe` then `CUDA_VISIBLE_DEVICES='' python -m pytest -q research/toys/R1/test_vibe_collection_hook.py` passes, and fails when the planted best pairs are scored like the rest.
   - Native confirmation is written into each promoted entry's `production_check` (Layer 2 runs it on a GPU under the 03 lease): two Vibe collections from the same `particle-slider collect --vibe` command and product identity, one with the rule and one without, at matched rounds, pool size and best-of; frozen targets; stock ParticleGAN at the same update budget; at least 3 training seeds per arm; alpha chosen per RAW as in `docs/vibe.md` section 3; scored on held-out cases with the product's pre-registered finished-output score (for Anima, the working Boss score). It confirms when the rule's arm has the higher seed mean and wins on at least 2 of 3 seeds.

## Done check

```sh
ID=R1
# 05 global checks 1 to 6 with ID=R1, then:
python - <<'PY'
import json, os
E = [json.loads(l) for l in open("docs/research/ledger/R1.jsonl")]
ids = {e["id"] for e in E}
for e in E:
    if e["disposition"] == "promote_toy":
        assert e["seat"] in ("collection", "targets"), e["id"]
        assert "vibe" in (e.get("production_check") or "").lower(), (e["id"], "no native check")
        assert os.path.exists(f"docs/research/receipts/R1/{e['pr']}-mutation.json"), e["id"]
    if e["reproduced"]["at_head"] == "pass" or e["reproduced"]["on_main"] == "pass":
        r = json.load(open(e["reproduced"]["receipt"]))
        assert r["junit"]["skipped"] == 0 and r["junit"]["tests"] > 0, (e["id"], "skipped run counted")
syn = open("docs/research/synthesis/R1.md").read()
import re
cited = set(re.findall(r"R1-\d+", syn)); assert cited and cited <= ids, cited - ids
print("R1 done-check ok", len(E))
PY
grep -lnE '^\s*(import|from)\s+particlegan|importorskip\(.particlegan|get_recipe\(' research/toys/R1/*.py \
  && { echo "particlegan guard left in promoted toys"; exit 1; } || echo "no particlegan guard in promoted toys"
CUDA_VISIBLE_DEVICES='' python -m pytest -q research/toys/R1
```

Plus: Validation 4 prints `ok`, and the journal's `asks:` holds the batched close list.

## Hands to Layer 2

The synthesis must give each application brief a short list of collection rules to try natively, each with the ledger ids and planted-optimum toy behind it, and the native confirmation from Validation 5.

- **A1 image, A2 video and audiovisual:** student-seeded rounds (render candidate contexts with the current RAW and collect where the slider fails, #343, #377, #380); emission order of collected contexts across rounds (#401); where along the denoising path to spend a per-round target budget (#408, #227); keep teacher-side references pristine and perturb only student-side inputs on axes that must not matter (#218); a confidence gate on the retained Jev distribution (#343, #347, #351), pending the ask below.
- **A3 music, A4 speech:** the same rules, with #218 read against `docs/vibe.md`'s rule that words and speaker stay fixed within a pair.
- **A5 text generation:** the token-level family maps most directly: divergence-selected positions (#223), frontier windows (#408), claim-level gating (#405), privileged-teacher handling (#381, #389, #404 variant), replay order (#401).
- **A6 text decisions:** evidence-order invariance by shuffled contexts with self-generated targets (#329), compatible references (#226), claim-level gating (#405).
- **Open questions for all:** whether on-policy rounds are allowed at all (ask 1); how informative Jev's confidence really is, since #380 needs a near-perfect signal for budget-grade routing and #385 says total signal quality matters more than how it is split.

## Likely asks for Mikkel

1. On-policy rounds re-render contexts with the current RAW and re-collect frozen teacher targets between training rounds, so each round gets a new cache fingerprint instead of one cache shared across recipes (`docs/vibe.md` section 2). Allowed: yes or no?
2. `VIBE-COLLECTION.md` says no confidence score is used as a tiebreak. May a confidence threshold on Jev's retained decision distribution be added as an admission rule (not a tiebreak): yes or no?
3. May the gradient-protection chain (#303, #306, #310, #312, #319) and the objective-only PRs (#249, #289, #298) be closed as one `blocked_formulation` group once each has a head receipt: yes or no?
4. #316's EMA-coupled teacher: treat it as target construction (outside the boundary) or as EMA policy (inside)? The toy's result favors the current frozen teacher either way, so this matters only if someone wants to pursue it.
5. The batched close list from Work unit 8: approve as listed, or name exceptions.

## Stop conditions

- If the guard fails in all three venvs and a no-guard run is not possible for a toy, record that toy `unresolved` with `notes: "particlegan recipe guard"` and move on; do not pin a particlegan version anywhere.
- If a unit would need the rollout loop, a collector change or an objective change to proceed, stop that unit, record the finding with its seat and admissibility, and file it in `asks:` for Mikkel (00, Shipped code).
- If a promoted toy cannot meet 04's 120-second budget at 5 seeds after two trims, demote it to `ledger_only` and promote the next candidate in its chain.
- If Mikkel answers ask 1 "no", re-mark the student-seeded rules (#343 claim a, #370, #377, #380, #385) as `ledger_only` with that reason and drop them from the synthesis rules; keep #401, #408 and the gating rules, which work on base-model collections.
