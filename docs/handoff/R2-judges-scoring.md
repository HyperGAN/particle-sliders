# R2. Judges, scoring and selection

> Workstream ID: `R2`. Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md).

## Goal

Sliders are chosen by a judge three times: which teachers are admitted, which
alpha wins, which recipe tops the board. This cluster asks how much of a Jev
reading is the concept and how much is presentation (option order, anchor
direction, scale shape, labels, surface features, outside text, pool size,
quantization). Cleaned up means: every owned PR re-run and recorded, each
finding classified at the `judge`, `gate` or `export` seat, the toys that pin a
real judging rule promoted, and a synthesis that tells Layer 2 which judge
rules hold **on retained real Jev judgments**, not only on a synthetic judge.

## Owns

- PRs: #252, #255, #259, #260, #270, #271, #274, #294, #299, #300, #325, #328.
- Paths: `research/toys/R2/` (including `research/toys/R2/retained/`, the CPU audit scripts over retained judgments), `docs/research/ledger/R2.jsonl`, `docs/research/receipts/R2/`, `docs/research/journal/R2.md`, `docs/research/synthesis/R2.md`.
- Branch: `goal/R2-ledger` (one draft PR against main).

## Non-goals

- No change to shipped code outside owned paths. The Vibe scoring path (`image_judge.py`, `image_score.py`, `image_questions.py`, `text_workflow.py`, `nanoodle.py`, `teacher_admission.py`, `alpha_tune_jev.py`, `VIBE-COLLECTION.md`, `docs/vibe.md`) is read-only to R2; file `asks:` for Mikkel instead (00, Shipped code).
- No change inside the ParticleGAN boundary. Judges sit wholly outside it; nothing here may become a loss term.
- No product-repo work (Layer 2 does that). Cloning product repos to **read** retained judgments is allowed.
- No new paid Jev calls (NanoGPT) without Mikkel's yes (see *Likely asks*).
- No PRs owned by another workstream. #251 (W1) and #219 (merged) are context, not R2's.

## Snapshot (2026-12-01)

- 12 PRs, 3,898 added lines, one test file each under `packages/particle-sliders-core/tests/`. Bases: 4 on `main` (#252, #255, #259, #260), 8 on `develop`.
- Dated 2026-11-21 (#252, #255, #259, #260, #270, #271, #274), 2026-11-23 (#294, #299, #300), 2026-11-25 (#325, #328). Paper-watch cycles named in bodies: 8 or 9 (#255; bodies disagree), 11 (#259, #260), 12 (#270), 20 (#299), 28 (#325), 29 (#328).
- Seeds: 9 toys hard-code 3 seeds (`for seed in (0, 1, 2)`, or `SEEDS = (0, 1, 2)` in #270); #300, #325, #328 use 5. 00 asks for at least 5.
- 11 of 12 toys are numpy-only and skip unless `particlegan.get_recipe("empf", loss="relativistic")` exists; #328 trains a small torch MLP and only `importorskip`s particlegan. None imports `particle_sliders`. Whether the EMPF gate passes on `main`'s `particlegan==0.12.0` is unverified; a skip is not a pass.
- PR-claimed verdicts: all 12 bodies claim proven or reproduced (several with written re-scopes). inventory.tsv's heuristic column shows only #299 as PROVEN.
- Production files named in "How Particle Sliders would use this": `teachers.py` 10, `scripts/check_slider_gate.py` 10, `scripts/slider_pipeline.py` 9, `scripts/lm_score.py` 8, `textsliders/slider_targets.py` 1, `parameter_search/metric.py` 1. **None names the Vibe scoring path**, and #255, #259, #260, #270, #271, #274 state that no Jev call site exists in-repo. That is stale on `main`: Jev is called by `Reader.decide` in `packages/particle-sliders-vibe/src/particle_sliders_vibe/image_judge.py`, `JevJudge._decide` in `packages/particle-sliders-core/src/particle_sliders/alpha_tune_jev.py` and the score workflow in `particle_sliders_vibe/nanoodle.py`. Every seat claim must be re-mapped.

What the production seat does today (read these before classifying):

- Image admission (`image_workflow.py`, `image_judge.py`, `image_questions.py`): `effect` is a `noul` reading in [0, 1] on OFF and ON separately; `pair` asks "Image 1 is the original. Image 2 is an edit" in that fixed order; `broken_drawing` is a 5-anchor score on native tiles (`image_score.py`). Case = (ON effect − OFF effect) × quality. Each scene keeps its best option (best of K), admitted when case ≥ the cutoff.
- Text admission (`text_workflow.py`, `TextJudge`): `effect` is a 5-anchor score from "Absent" to "Unmistakable throughout"; the judge reads the model's own reply as quoted data; admission needs effect ≥ cutoff (0.65) and gain ≥ 0.35.
- Cutoff policy (`teacher_admission.py`): image starts at 0.35, text at 0.65; a batch of 8 measured attempts with zero admissions lowers the cutoff by 5 points and reconsiders saved scores, so the effective pool grows as the cutoff falls.
- Alpha and leaderboard: `alpha_tune_jev.py` and product scorers (`docs/vibe.md` section 3). Anima averages its design-repetition pair reading over both image orders.
- Merged #219 binds each score request to one typed question with frozen ordered anchors and says to put conventions "in that question or those anchors". Open #251 (W1) audits retained Vibe scores before and after best-of-N selection.
- Retained judgments exist as receipt files: `Reader` writes `readings/<sha256>.json` holding `binding` (model, state, questions, endpoint, image hashes), `status`, `body`, `body_sha256`; `JevJudge` writes `<sha256>.json` holding `request`, `status`, `response`, `response_sha256`; image runs keep `teacher-progress.json` (attempts, kept teachers, cutoff changes).

## Chain map

```
#219 (merged) -> #252 -> #274          state the convention, then carry it in the anchor labels
#219 (merged) -> #294 ; #299            surface manipulation (image) and outside text (text), siblings
#255 (option order) ~ #260 (anchor direction) -> #271 (paired-intervention audit)
#260 -> #325 <- #295 (R5)               HUB-J uses bidirectional averaging as a control arm
#300 -> #328                            margin-window flips, then a probe set for exports
#251 (W1) ~ #270, #300                  selection-stage recalibration, pool size, selection churn
```

Candidate supersessions to verify by reading both toys (02 rule):

- #252 by #274: does #274's toy contain #252's arms A to D, or only the placement arms? Likely complementary, not superseded.
- #260 by #325: #325 contains bidirectional averaging but not floor normalization. Likely not superseded.
- #255 flip arm by #271: #271's option-order intervention may cover #255's order-flip result, not its ECE result.

## Starting classification (to verify, not verdicts)

| PR | Claim (own words) | PR-claimed verdict | Seat | Admissibility | Proposed disposition |
|---|---|---|---|---|---|
| #252 | Typed-scorer errors concentrate where the label hides a convention | proven (3 seeds) | judge | admissible | ledger_only |
| #255 | Order-averaging plus a 100-label Platt map halves ECE; overconfident where base mostly fails | proven, re-scoped | judge | admissible | promote_toy? |
| #259 | Narrow and shifted score scales distort readings most; coarse steps add a floor | reproduced, re-scoped | judge | admissible | ledger_only |
| #260 | Reversed anchors shift scores beyond the repeat floor; averaging both directions cancels it | reproduced | judge | admissible | ledger_only? |
| #270 | A fixed reject threshold loosens as candidate pool size grows; a size-aware one holds | reproduced | gate | admissible | promote_toy? |
| #271 | Unchanged decisions still move in probability under presentation changes | reproduced | judge | admissible | ledger_only |
| #274 | Typed judges follow option labels over definitions, so conventions belong in labels | proven, partial magnitude | judge | admissible | promote_toy? |
| #294 | One shared surface change flips about a third of a pool's selections | proven | judge | admissible | ledger_only |
| #299 | Re-scoring without outside text blocks fact-free flips at one extra query | proven | judge | admissible | ledger_only |
| #300 | Quantizing a scorer flips small-margin pairs; selection churn far exceeds accuracy change | proven | judge | admissible | promote_toy? |
| #325 | Bias factors found from judge-reference disagreement can be measured and regressed out | reproduced | judge | admissible? | ledger_only |
| #328 | The 200 smallest-margin probes catch exports that flip decisions | proven | export | admissible | reassign? (R3) |

`admissible?` on #325: correcting decisions needs a trusted reference scorer;
if no retained reference exists for a modality, the entry stays a diagnostic.
`reassign?` on #328: its seat is export release, nearer R3's gates than R2's
judges; record `"reassign": "R3"` and leave it alone (00, Isolation); W2 routes it.

## Work units, in order

1. **Re-run every PR** at head and on `main` (03), with the skip and seed rules in *Validation*. Write receipts, including `main-noguard` and `main-5seed` runs where needed (`<PR>-main-noguard.json`, `<PR>-main-5seed.json`).
2. **Re-map seats to the Vibe path.** For each entry, replace the PR's LM-era landing points with the actual call site on `main` (list above) or `none`. Write it in `notes` as `call site: <path on main>` or `call site: none`.
3. **Resolve verdicts and chains.** Read the paired toys named in *Chain map*; set `chain.superseded_by` only from the code.
4. **Locate retained real judgments.** Clone, read-only, the product repos that run Vibe or Jev scoring: at least `HyperGAN/anima-particle-sliders` (image), `HyperGAN/qwen35-particle-sliders` and `HyperGAN/glimmer-particle-sliders` (text vibe), `HyperGAN/glide-particle-sliders` (text decisions). W1's #251 work audits retained Anima and Qwen3.5 scores; reuse its file list when it exists. Find receipts with `grep -rl --include='*.json' -e '"body_sha256"' -e '"response_sha256"'` and admission state with `find . -name teacher-progress.json`. Record per repo in `docs/research/receipts/R2/retained-<repo>-inventory.json`: commit, count of receipts, which questions they bind. Write it even when the count is 0. If none are in git, put the pop-os run-directory question in `asks:` and continue with the other units.
5. **Retained-judgment audits** (CPU, no new calls), one script each under `research/toys/R2/retained/`, receipt `docs/research/receipts/R2/retained-<repo>-<check>.json`:
   - J1 order (#255, #271): pairs of receipts with the same state and questions and the same two images in swapped order (Anima repetition pairs). Mean |order gap|, and the share whose decision crosses 0.5 or the admission cutoff.
   - J2 topology (#259): group receipts by question digest; list every leaderboard, alpha search and admission run that mixes digests.
   - J3 margin window (#300): share of admitted teachers whose case lies within δ of the cutoff in force, δ = J1 median order gap (0.05 if J1 has no pairs).
   - J4 pool size (#270): use OFF readings as the null; estimate P(max of K nulls ≥ cutoff) for each K and cutoff actually seen in `teacher-progress.json`, including after relaxations.
   - J5 bias factors (#325, #294): regress ON effect readings on surface features computable from the stored output (PNG byte size, mean saturation, brightness; reply length for text) beside a product reference score where one is retained (Anima working Boss components).
6. **Classify admissibility and seat** with 01's vocabulary. Every R2 finding is outside the boundary; the real question is whether it has a production seat or is `none`.
7. **Promote** the `promote_toy?` rows that survive units 1 to 5, to 04's standard. #270's promoted toy must drive the shipped `TeacherAdmission` class (pure Python, no torch). #255 and #300 have no shipped calibration or churn code; their docstrings say so.
8. **Write `docs/research/synthesis/R2.md`.** One line per rule: `- RULE R2.rule-<k>: <rule> | ledger: R2-<pr>,... | evidence: toy|retained|probe|native | apps: <02 names> | layer2: yes|no`. A rule may say `layer2: yes` only with `retained`, `probe` or `native` evidence that passed its threshold.
9. **File asks** for shipped-code changes the evidence supports (for example order-averaging the `pair` question, a size-aware relaxation in `teacher_admission.py`, conventions in anchors in `VIBE-COLLECTION.md`). Shipped code is owned by nobody here, so each goes to Mikkel in `asks:` (00, Shipped code).
10. **Assemble the close list** in the ledger PR description, grouped by disposition.

## Validation

All units are CPU. No unit needs a GPU. Unit 5 needs network only to clone.

Unit 1, per PR (03 commands, then):

```sh
python - "$LOG_XML" <<'PY'
import sys, xml.etree.ElementTree as ET
r = ET.parse(sys.argv[1]).getroot(); s = r if r.tag == "testsuite" else r.find("testsuite")
t, sk, f, e = (int(s.get(k, 0)) for k in ("tests", "skipped", "failures", "errors"))
print(t, sk, f, e); sys.exit(0 if t > 0 and sk == 0 and f == 0 and e == 0 else 1)
PY
```

- Pass = pytest exit 0 **and** the check above exits 0. A run with every test skipped is `not_run`, never `pass`.
- If the on-main run skips on the EMPF gate, also run `main-noguard`: in the copied file replace each bare `_empf_recipe()` call with `pass` (one `sed`, shown in the receipt `notes`), nothing else.
- For the 9 three-seed toys, also run `main-5seed`: widen the seed tuple (`for seed in (0, 1, 2)` or `SEEDS = (0, 1, 2)`) to `(0, 1, 2, 3, 4)`, nothing else. Pre-registered rule: `proven` needs the 5-seed run to pass, or the printed per-seed metrics to meet the PR's own margins on at least 4 of 5 seeds and on the mean. 3-seed pass with at most 3 of 5 is `partial`.
- Determinism: run the on-main command twice; printed metrics identical.

Unit 5, retained-judgment thresholds (written into the ledger before running):

- J1: order-averaging becomes a `layer2: yes` rule for a question when, on at least 50 swapped pairs, mean |order gap| ≥ 0.05 or crossing rate ≥ 5%, and the 95% bootstrap interval (1,000 resamples) of the mean gap excludes 0. Otherwise the rule is recorded as "no measured order effect on <model, question>".
- J2: pass when no ranked comparison mixes question digests. Any mix is a finding with the run named.
- J3: report the share; flag a collection as fragile when more than 20% of admitted teachers sit inside the window.
- J4: the size-aware rule is `layer2: yes` when the estimated null false-accept rate rises by at least 2× between the smallest and largest K seen at a fixed cutoff, or after relaxation exceeds 5%.
- J5: a factor is reported only if its coefficient's 95% interval excludes 0 with n ≥ 100 outputs. A correction is `layer2: yes` only if, against a retained reference, it raises Spearman ρ by at least 0.02 and does not lower it on any product.

Calibration claims (#255; any rule that turns a Jev reading into a probability, including GLiDE's two-choice readout):

- Needs at least 100 held-out labelled real items, 10 equal-mass bins fixed from a separate reference split before fitting.
- Pass: ECE(calibrated) ≤ 0.65 × ECE(raw) and ≤ 0.07, and the bootstrap upper 95% bound of ECE(calibrated) is below the ECE(raw) point estimate.
- Report signed overconfidence on the low-base-rate slice (items whose OFF reading is at or below the admission neutral bound); above +0.05 means the rule ships with that warning.
- Without such labels the calibration rule stays `evidence: toy`, `layer2: no`.

Rank claims (#260 averaging, #325 correction): Spearman ρ to the reference must not fall by more than 0.02 on any product, n ≥ 50.

Fresh-probe checks (#260 reversed anchors, #274 relabelled anchors, #294 surface perturbation, #299 strip-and-rescore on text replies) run only after Mikkel's yes, at most the call budget he names, through `Reader.decide` or `JevJudge._decide` so receipts are kept. Thresholds: #260 floor-normalized excess (reversal disagreement minus repeat disagreement) above 0.05 on a 0 to 1 scale with n ≥ 50; #274 decision change between definition-only and label-carried convention above 10% of items; #294 and #299 decision flip rate above 5%.

Unit 7, promoted toys (04 checks plus):

- #255: full/raw ECE ratio < 0.65 on both pools on at least 4 of 5 seeds and the mean; overconfidence on the mostly-fail slice > +0.05. Mutation: set the order bias and temperature distortion to none; the gain assertion must fail.
- #270: false-accept of the fixed threshold rises with K on at least 4 of 5 seeds; size-aware threshold within ±0.02 of target at every K. Mutation: make the null score a single draw instead of the max of K; the test must fail.
- #274: label-carried convention beats definition-carried on at least 4 of 5 seeds by the PR's margin; neutral-label control shows no gap.
- #300: in-window to out-of-window flip ratio ≥ 10 on all 5 seeds; selection churn ≥ 3× answer churn. Mutation: quantization step 0; no flips.

## Done check

```sh
ID=R2
# 05 global checks 1 to 6 with ID=R2, then:
python - <<'PY'
import json, glob, os, re
for line in open("docs/research/ledger/R2.jsonl"):
    e = json.loads(line)
    if e["verdict"] in ("proven", "partial"):
        r = json.load(open(e["reproduced"]["receipt"]))
        assert r["junit"]["tests"] > 0 and r["junit"]["skipped"] == 0, (e["id"], "skipped run")
    assert e["seat"] in ("judge", "gate", "export", "none"), e["id"]
    m = re.search(r"call site: (\S+)", e.get("notes") or "")
    assert m and (m.group(1) == "none" or os.path.exists(m.group(1))), (e["id"], "call site not re-mapped")
audits = [f for f in glob.glob("docs/research/receipts/R2/retained-*.json") if not f.endswith("-inventory.json")]
assert audits or "pop-os" in open("docs/research/journal/R2.md").read(), "no retained audit and no pop-os ask"
for l in open("docs/research/synthesis/R2.md"):
    if l.startswith("- RULE"):
        assert "ledger:" in l and "evidence:" in l and "layer2:" in l, l
        if "layer2: yes" in l:
            assert any(k in l for k in ("evidence: retained", "evidence: probe", "evidence: native")), l
print("R2 done check ok")
PY
CUDA_VISIBLE_DEVICES='' python -m pytest -q research/toys/R2
```

## Hands to Layer 2

The synthesis gives each application its judge rules, each tagged with
evidence and the retained receipts it rests on.

- **A1 image:** whether the `pair` question needs both orders (J1); conventions in anchor labels, not question prose (#274 on top of #219); admission margin-window share (J3); whether the cutoff relaxation must depend on pool size (J4); surface-factor loadings of the image effect reading (J5, #294).
- **A2 video-av, A3 music, A4 speech:** topology and direction rules (#259, #260) apply to any Jev modality judge; state that no retained judgments were audited for these modalities unless unit 4 finds some.
- **A5 text generation:** `TextJudge` reads the model's own reply, so outside-text manipulation (#299) and probability movement under presentation (#271) are open questions; 5-anchor topology must stay fixed within a comparison (#259).
- **A6 text decisions (GLiDE):** two-choice readout, so option-order averaging and calibration (#255) with the calibration threshold in Validation (ECE(calibrated) at most 0.65 times ECE(raw) and at most 0.07); selection churn, not accuracy, to certify a quantized or exported GLiDE scorer (#300, #328).
- **All:** any change of judge model string (`typesafe/jev-1.14` in `image_judge.py` and `alpha_tune_jev.py`) is a measurement change: re-baseline and report selection churn on retained pools.

## Likely asks for Mikkel

- May R2 spend NanoGPT Jev calls on fresh probes (reversed anchors, relabelled anchors, order swaps, surface perturbations)? Yes with a cap of N calls, or no.
- Will you label about 100 OFF/ON items for one product so calibration can be checked on real data, or should calibration rules stay toy-only?
- If retained `readings/` and receipt directories are not in the product repos, may R2 read them from pop-os (which path)?
- #328: keep in R2 or move to R3?
- If J4 shows the null false-accept rate rising with pool size, should the 5-point relaxation in `teacher_admission.py` become pool-size aware (a shipped-code change, 00)?

## Stop conditions

- A judge rule that has no retained judgments and no approved probe budget stops at `evidence: toy`, `layer2: no`. That is a result, not a blocker.
- If a retained audit contradicts a toy (the toy's effect is absent or reversed on real judgments with n at its threshold), stop promoting that toy, record both, and do not re-tune the toy to match.
- Never write to a product repo's receipt directories, never delete or rewrite a receipt, and never make an uncached Jev call without the yes above.
