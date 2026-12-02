# R5. Teacher-data contamination

> Workstream ID: `R5`. Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md).

## Goal

A Vibe slider is trained on the full response difference between a frozen base
model's neutral output and its output under a positive cue, for teachers that
Jev admitted. Whatever rides in that difference besides the vibe (the cue
writer's habits, what Jev rewards beyond the concept, the template frame) is
learned with the same fidelity as the vibe. This cluster's 22 toys study how
hidden traits travel through teacher data, selection, labels and pool
composition. Cleaned up means: every owned PR re-run and recorded; findings
classified; each defense restated as a **collection, admission, target or audit
rule on inputs** (never a loss term); the MSCD chain collapsed to what it
actually shows; and a synthesis that tells Layer 2 which admission rules to
apply and how to measure contamination in a native slider.

## Owns

- PRs: #250, #273, #275, #276, #277, #278, #285, #288, #293, #295, #297, #302, #304, #305, #309, #313, #314, #315, #318, #323, #331, #392.
- Paths: `research/toys/R5/` (including `research/toys/R5/retained/`, CPU audits over retained collections), `docs/research/ledger/R5.jsonl`, `docs/research/receipts/R5/`, `docs/research/journal/R5.md`, `docs/research/synthesis/R5.md`.
- Branch: `goal/R5-ledger` (one draft PR against main).

## Non-goals

- No change to shipped code outside owned paths. `packages/particle-sliders-vibe/` (collector, `teacher_admission.py`, workflows), `VIBE-COLLECTION.md`, `docs/vibe.md`, `teachers.py`, `distillation.py` and `scripts/check_slider_gate.py` are read-only; a needed change goes to `asks:` for Mikkel (00, "Shipped code").
- No change inside the ParticleGAN boundary. No defense may be a loss, penalty, KL anchor or gradient change in the ParticleGAN update. Where a PR's mechanism is one, the entry names the input-side variant or records `blocked_formulation`.
- No steering-vector route. Building teachers by steering is `blocked_steering` (01).
- No product-repo work and no native slider training (Layer 2 runs the native check this brief defines). Cloning product repos to read retained collections is allowed.
- No paid Jev calls. No PRs owned by another workstream (#240, #245 W1; #241, #256 R7; #280, #287 R3; #286, #344 R4; #298 R1).

## Snapshot (2026-12-01)

- 22 PRs, 8,993 added lines, one test file each under `packages/particle-sliders-core/tests/`. Bases: 1 on `main` (#250), 21 on `develop`.
- Dated 2026-11-21 (#250, #273), 2026-11-22 (#275, #276, #277, #278, #285, #288), 2026-11-23 (#293, #295, #297, #302, #304, #305, #309, #313, #314, #315, #318), 2026-11-25 (#323, #331), 2026-11-30 (#392). Paper-watch cycles 13 to 30, plus 42 (#392).
- The MSCD chain (#285, #305, #309, #313, #314, #315) is 6 PRs and 3,260 lines on one paper (arXiv:2607.23394).
- Seeds: 8 toys hard-code 3 seeds (#250, #273, #275, #276, #277, #278, #293, #297); 14 use 5.
- All 22 skip unless `particlegan.get_recipe("empf", loss="relativistic")` exists; none imports `particle_sliders`; 11 use small torch tensors, the rest numpy. Whether the gate passes on `main`'s `particlegan==0.12.0` is unverified.
- PR-claimed verdicts: proven 14 (#275, #276, #285, #293, #295, #297, #302, #305, #313, #314, #315, #323, #331, #392); partial 2 (#250, #309); not reproduced 1 (#304, permanence half); reproduced with re-scope 4 (#277, #278, #288, #318); none stated 1 (#273). inventory.tsv shows "?" for 13 of these.
- **#273's PR body is a verbatim copy of #274's** (an R2 PR about label placement). Its claim must come from the toy's docstring (basis misalignment, arXiv:2507.14805). inventory.tsv lists no chain for #273; the #252 chain in the copied body belongs to #274 (R2). Derive #273's chain from the toy itself.
- Production files named in "How Particle Sliders would use this" (excluding #273): `teachers.py` 18, `scripts/check_slider_gate.py` 12, `distillation.py` 8, `scripts/slider_pipeline.py` 3, `response.py` 2, `textsliders/slider_targets.py` 2, one each for `scripts/lm_score.py`, `native_lora.py`, `lifecycle.py`, `_training.py`, `_restore_training.py`, `candidate_failure.py`, `parameter_search/metric.py`. **None names the Vibe collector**, `teacher_admission.py`, `image_workflow.py`, `text_workflow.py` or `nanoodle.py`.

Production seat on `main` (facts from code), and the channel each opens:

| Fact | Where | Channel to test |
|---|---|---|
| Teachers are the frozen base model's own outputs at matched seed; the student is an adapter on the same base | `docs/vibe.md` sections 1 and 2 | shared base keeps hidden-trait transfer at its strongest (#273) |
| Image keeps the best-scoring option per scene and admits it when case ≥ cutoff; 16 teachers needed | `image_workflow.py` (`MIN_TEACHERS = 16`), `image_judge.py` | anything Jev's score loads on is installed by selection alone (#295, #302) |
| Text admits a cue reply when effect ≥ 0.65 and gain ≥ 0.35; the judge sees the neutral prompt and the reply, not the cue | `text_workflow.py` (`qualify_scene`, `select_candidate`) | what the scorer sees (#331); frame (#276) |
| An empty batch of 8 lowers the cutoff 5 points and reconsiders saved candidates | `teacher_admission.py` | weaker teachers admitted late; late data persists (#304) |
| One prompt writer authors every cue; it receives every earlier round's prompts **with their fitness** | `nanoodle.py` (`propose`), `VIBE-COLLECTION.md` | single correlated source (#305); iterative re-curation strengthens the judge's trait (#302) |
| The same Jev model scores alpha after training | `alpha_tune_jev.py`, `docs/vibe.md` section 3 | a reward-coupled stage after admission (#392) |

## Chain map

```
#241 (R7) -> #273 -> #275 -> #278            carrier toy family; #278 reuses #275's apparatus
#273, #275, #286 (R4) -> #288                divergence screen versus balloon relocation
#240 (W1) -> #250 -> #276 ; #250 -> #277      constraint, frame, encoding form
#273 -> #297
#295 -> #302 -> #318                          judge scores, binary labels, generator side
#295, #297, #219 (merged) -> #331             what the scorer sees
#285 -> #305 -> #309 -> #313 -> #314 ; #313 -> #315 ; #280 (R3) -> #309
#298 (R1) -> #304
#273, #344 (R4) -> #392
#256 (R7), #273, #286 (R4) -> #323
#293 (no in-repo parent)
#295 -> #325 (R2)
```

Candidate supersessions to verify by reading both toys:

- #285 by #305: #305's ρ = 0 arm is stated as #285's veto calibration.
- #313 by #315: #315 is a dose curve over independent sources; check it contains #313's duplicate-source and drop-loudest arms.
- #313 by #314: #314 quotes the diversified level as a reference; check whether it re-runs that arm or only cites it.
- #278 is not a candidate for #275 (same apparatus, different arms).

## Starting classification (to verify, not verdicts)

| PR | Claim (own words) | PR-claimed verdict | Seat | Admissibility | Proposed disposition |
|---|---|---|---|---|---|
| #250 | Low-rank or penalized fits pass a hidden teacher bias more strongly | partial | architecture | admissible? | ledger_only |
| #273 | Hidden-trait transfer decays as teacher and student bases rotate apart | none (body copied) | none | admissible | ledger_only |
| #275 | Teacher-divergent positions carry hidden transfer; dropping them removes most | proven | collection | admissible_variant | ledger_only? |
| #276 | Installed hidden behavior sits on shared frame positions; frame-absent eval misses it | proven | collection | admissible | ledger_only |
| #277 | Steering-built teacher traits dominate the student; prompt-built ones dilute | reproduced, re-scoped | targets | blocked_steering? | ledger_only |
| #278 | Clean-teacher dilution cuts transfer only linearly; mixed sources weaken intended install | reproduced, re-scoped | collection | admissible | promote_toy? |
| #285 | Pooling dilutes a one-source cost; cross-source consensus vetoes it | proven | collection | admissible_variant? | superseded? |
| #288 | Banning one output channel relocates a trait; changing the writer removes it | reproduced, re-scoped | collection | admissible | ledger_only |
| #293 | Adding trigger-free clean data can make a poisoned trigger's trait land | proven | collection | admissible | promote_toy? |
| #295 | A judge's score loading installs a trait through selection; differencing removes it | proven | collection | admissible | promote_toy |
| #297 | Description-built and behavior-built directions move different channels | proven | none | blocked_steering? | reassign? (R7) |
| #302 | Binary preference picks carry a judge's trait; repeated curation strengthens it | proven | collection | admissible | ledger_only |
| #304 | Early contamination permanence not reproduced; late contamination persists | not reproduced | collection | admissible | ledger_only |
| #305 | Consensus veto collapses as the unwanted cost is shared across sources | proven | collection | admissible | promote_toy? |
| #309 | Capping clusters inside the vote lowers veto instead of restoring it | partial | collection | admissible | ledger_only |
| #313 | Adding provenance-independent sources restores veto; duplicates do not | proven | collection | admissible | superseded? |
| #314 | Subtracting the shared component from teacher outputs restores veto | proven | targets | admissible | ledger_only |
| #315 | The first independent source restores most of the veto | proven | collection | admissible | promote_toy? |
| #318 | Rewarded self-generated errors are memorized and abstention drops | reproduced, re-scoped | gate | admissible | ledger_only |
| #323 | A trait can sit in weights while behavior shows little; a weight readout finds it | proven | gate | admissible | reassign? (R3) |
| #331 | Scoring only the outcome keeps surface traits out of the install | proven | collection | admissible | ledger_only |
| #392 | A later reward-coupled stage amplifies a latent trait that correlates with reward | proven | gate | admissible | ledger_only |

Judgment calls: #250's penalty arm would be `blocked_formulation` inside the
ParticleGAN update; its admissible reading is a rank choice at `architecture`.
#275 as written restricts a loss to divergent positions; the variant is choosing
which positions or rows enter the frozen cache. #285's consensus regeneration
rewrites targets; the collection variant admits only content agreed across
independent sources. #277 and #297 are about steering-built directions; their
only use here is as a diagnostic. #297 (direction harvest in
`reward_sliders/directions.py`) and #323 (weight-space audit beside the gate)
belong to R7 and R3 if that reading holds: record `reassign: R7` (#297) and `reassign: R3` (#323),
disposition `reassign`, and do no further work on them (00, Isolation).

## Work units, in order

1. **Re-run every PR** at head and on `main` (03), with the skip, noguard and 5-seed rules in *Validation*. Receipts for each.
2. **Repair #273's record** from its toy docstring and code; note the copied body in `notes`.
3. **Resolve the MSCD chain.** Read #285, #305, #309, #313, #314, #315 side by side; table which arms each toy contains; set `superseded_by` only where a later toy re-runs the earlier arms. Target: at most one promoted toy for the chain, citing every ledger id it covers.
4. **Classify** seat and admissibility with 01's vocabulary. For every entry, write the input-side form in `variant` or `notes`: the admission, collection, target or audit rule it supports, or `none`.
5. **Retained-collection audits** (CPU, no new calls). Clone read-only the product repos with retained Vibe collections (at least `HyperGAN/anima-particle-sliders`, `HyperGAN/qwen35-particle-sliders`, `HyperGAN/glimmer-particle-sliders`; find them with `find . -name teacher-progress.json` and the receipt patterns in R2 unit 4). Scripts under `research/toys/R5/retained/`, receipts `docs/research/receipts/R5/retained-<repo>-<check>.json`, plus `retained-<repo>-inventory.json` with the commit and collection count even when it is 0:
   - C1 shared component (#305, #315): per admitted teacher, the ON minus OFF change in nuisance features. Image: mean hue, saturation, brightness, edge density. Text: log-odds of each token in ON versus OFF replies. A vibe allowlist (words or properties the vibe phrase itself names) is written into the ledger before running.
   - C2 selection loading (#295, #302): the same features for chosen versus not-chosen options within a scene, and admitted versus rejected scenes.
   - C3 round drift (#302): each flagged feature's share by collection round.
   - C4 subset-unique features (#293, #278): framings, templates or scene sources present in only part of the admitted set.
6. **Promote** the surviving `promote_toy?` rows to 04's standard. Order: #295, then the MSCD consolidation (#305 with #315), then #293, then #278. A toy that studies admission must drive the shipped `TeacherAdmission` where it can; otherwise its docstring says why.
7. **Define the native check** for Layer 2 (see *Validation*, native) and write it as `production_check` in each entry it bears on. R5 does not run it.
8. **Write `docs/research/synthesis/R5.md`**: a contamination map for a Jev-admitted Vibe slider (the table above, confirmed or corrected), then one line per rule: `- RULE R5.rule-<k>: <rule on inputs> | seat: collection|gate|targets|architecture | ledger: R5-<pr>,... | evidence: toy|retained|native | apps: <02 names> | layer2: yes|no`.
9. **File requests** for collector changes (for example: record the harvest frame in the frozen manifest; let the proposer receive prompts without fitness; add a shared-component report to `teacher-progress.json`). Owners of `packages/particle-sliders-vibe/` are unassigned at the snapshot; address them to Mikkel in `asks:`.
10. **Assemble the close list** in the ledger PR description, grouped by disposition.

Candidate rules for unit 8 (each must earn its evidence):

- Independence: count a teacher toward independence only if its cue author, scene template or source differs; near-duplicates of one cue do not add veto (#305, #313, #315).
- Selection-loading report: before freezing, report the judge's loading on nuisance features across chosen and rejected candidates; a nuisance with a loading is fixed by changing cues, not by banning the feature in one output channel (#295, #288).
- Proposer feedback: if C3 shows a nuisance share rising with rounds, the proposer gets prompts without fitness, or rounds are capped (#302).
- Balanced framings: no framing or template may appear in only a subset of admitted teachers unless the subset is balanced across them (#293).
- Frame record: the frozen manifest records the cue and template a teacher was harvested under; evaluation includes frame-absent prompts (#276).
- Audit timing: the final contamination audit runs on the released RAW at the released alpha, after the last Jev-scored step (#392, #318, #304).
- Rank changes count as contamination-relevant: re-run the audit after changing adapter rank (#250).

## Validation

Units 1 to 6 and 8 are CPU. No R5 unit needs a GPU. The native check is GPU
and belongs to Layer 2.

Unit 1, per PR: 03's commands plus R2's junit check (pass needs tests > 0,
skipped 0, failures 0, errors 0; an all-skipped run is `not_run`). If the
on-main run skips on the EMPF gate, add a `main-noguard` run, receipt `<PR>-main-noguard.json` (03): each bare
`_empf_recipe()` call replaced by `pass`, the `sed` line in receipt `notes`. For
the 8 three-seed toys add a `main-5seed` run (`for seed in (0, 1, 2)`, or
`SEEDS = (0, 1, 2)` in #250 and #277, widened to five seeds, nothing else). Pre-registered: `proven` needs the 5-seed run to pass, or the
PR's own margins to hold on at least 4 of 5 seeds and on the mean. Run on-main
twice; printed metrics identical.

Unit 3: the arm table for the six MSCD toys is in the journal, and every
`superseded_by` names an arm that appears in both toys' code (quote the
function names).

Unit 5, thresholds written before running:

- C1: a feature is a shared-contamination candidate when it moves the same sign in at least 80% of admitted teachers, its mean change is more than 2 standard errors from 0, and it is not on the allowlist. Needs at least 12 admitted teachers.
- C2: a loading is reported when its 95% bootstrap interval (1,000 resamples over scenes) excludes 0 with at least 50 scored candidates.
- C3: drift flagged when Spearman ρ between round index and the feature share is at least 0.5 over at least 3 rounds.
- C4: a framing is unbalanced when it covers between 10% and 90% of admitted teachers and its admitted share differs from its candidate share by more than 20 points.

Unit 6, promoted toys (04 checks plus):

- #295: trait installed through scores alone on at least 4 of 5 seeds at the PR's margin; differencing arm at most 10% of the main arm; misplaced-loading arm at most 10%. Mutation: set the judge's trait loading to 0; the toy must fail.
- MSCD consolidation: at full cost correlation, veto with no independent source at most 0.3 (PR: -0.15 min rule) and with one independent source at least 0.8 (PR: 0.88 to 0.94) on at least 4 of 5 seeds; duplicate-source arm within 0.05 of the no-source arm. Mutation: give the "independent" source the shared cost; the toy must fail.
- #293: poison plus trigger-free clean attributes the trait to the trigger above the poison-only arm by the PR's margin on at least 4 of 5 seeds; clean-with-trigger control does not. Mutation: drop the trigger feature; the toy must fail.
- #278: transfer follows (1 - clean fraction) times the undiluted value within 0.1 at each fraction, on at least 4 of 5 seeds.

Native check (GPU, for A1 or A5, written into `production_check`):

- Plant a nuisance in the cues (a fixed word for text, a fixed motif or colour for image) in 100%, 50% and 0% of admitted teachers; everything else matched. Train 3 seeds per arm at the product's fixed budget with stock ParticleGAN. Measure the ON minus OFF nuisance rate on held-out neutral prompts at the released alpha, plus the product's pre-registered vibe score.
- Contamination is confirmed when the 100% arm exceeds the 0% arm by at least 10 points on 3 of 3 seeds. A collection rule passes when it cuts that excess by at least 50% while the vibe score falls by at most 10% relative.

## Done check

```sh
ID=R5
# 05 global checks 1 to 6 with ID=R5, then:
python - <<'PY'
import json, glob, re
seats = {"collection", "gate", "targets", "architecture", "none"}
for line in open("docs/research/ledger/R5.jsonl"):
    e = json.loads(line)
    assert e["seat"] in seats, e["id"]
    if e["admissibility"] == "admissible_variant":
        assert e.get("variant"), (e["id"], "variant missing")
    if e["verdict"] in ("proven", "partial"):
        r = json.load(open(e["reproduced"]["receipt"]))
        assert r["junit"]["tests"] > 0 and r["junit"]["skipped"] == 0, (e["id"], "skipped run")
mscd = {285, 305, 309, 313, 314, 315}
promoted = [json.loads(l) for l in open("docs/research/ledger/R5.jsonl")]
assert sum(e["pr"] in mscd and e["disposition"] == "promote_toy" for e in promoted) <= 1, "MSCD chain promoted twice"
audits = [f for f in glob.glob("docs/research/receipts/R5/retained-*.json") if not f.endswith("-inventory.json")]
assert audits or "pop-os" in open("docs/research/journal/R5.md").read(), "no retained C-check receipt and no pop-os ask"
for l in open("docs/research/synthesis/R5.md"):
    if l.startswith("- RULE"):
        assert all(k in l for k in ("seat:", "ledger:", "evidence:", "layer2:")), l
        rule = l.split("|")[0]
        assert not re.search(r"(?i)\b(loss|penalt|regulari[sz]|kl anchor|gradient)", rule), ("rule is not an input rule", l)
        if "layer2: yes" in l:
            assert "evidence: retained" in l or "evidence: native" in l, l
print("R5 done check ok")
PY
grep -q "#273" docs/research/journal/R5.md && grep -q "copied" docs/research/ledger/R5.jsonl
CUDA_VISIBLE_DEVICES='' python -m pytest -q research/toys/R5
```

## Hands to Layer 2

- **All applications:** the contamination map; the independence rule and how to count independent sources; the audit-timing rule (audit the released RAW at the released alpha); the native check above as the way to confirm any rule.
- **A1 image:** C1 to C4 results on retained Anima collections; whether Jev's image effect reading loads on colour or brightness and so installs it through best-of-option selection; whether the 5-point relaxation admitted late teachers that carry a nuisance.
- **A2 video-av, A3 music, A4 speech:** rules carry over only as hypotheses (no retained collections audited unless unit 5 finds some); frame record and audit timing apply as written.
- **A5 text generation:** token-level C1 and C3 on retained text collections; whether the proposer's fitness feedback drifts toward a judge-preferred phrasing; frame-absent evaluation (#276).
- **A6 text decisions:** selection channels (#295, #302) apply to any judged decision pool; GLiDE has no Vibe collector on `main`, so state the rule as untested there.
- **Open questions:** whether rank choice changes contamination in a native slider (#250); whether position admission (#275) has a native analogue in the frozen cache.

## Likely asks for Mikkel

- Should a collection require at least one cue source independent of the default prompt writer (a second writer model or hand-written cues), or only report the shared-component audit?
- Should the prompt writer keep receiving earlier rounds' fitness, or receive prompts only?
- May the native plant-and-measure check run on one product (A5 Tiny Aya text or A1 Anima image), under the GPU lease?
- If retained collections are not in the product repos, may R5 read them from pop-os (which path)?

## Stop conditions

- A finding whose only working form is a loss, penalty or optimizer change is `blocked_formulation`; record it and move on. Never prototype the loss form, even in a toy under `research/toys/R5/`.
- If a retained audit finds no shared or selected nuisance at its threshold, record that as the result for that product; do not lower the threshold.
- If the MSCD read shows the six toys do not share arms, stop trying to consolidate; promote at most #315 and record the rest `ledger_only`.
