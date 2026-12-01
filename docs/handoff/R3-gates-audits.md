# R3. Acceptance gates and audits

> Workstream ID: `R3`. Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md).

## Goal
This cluster asks one question for sliders: which readouts can accept or reject a
trained slider, or a teacher before it is consumed, without letting a planted bad
one through and without blocking a good one. The PRs cover a refusal and
abstention audit chain (category refusal installed by a blind judge, the
de-meaned refusal-diff criterion, reference contamination and reference panels),
a coherence gate chain for on-policy teachers (pooled cosine, gold versus
teacher-relative reference, per-state dispersion, scalar blindness), and three
standalone audits (update-consistency, trait-space monitoring, span ablation).
"Cleaned up" means: every owned PR re-run at head and on `main`, recorded in
`docs/research/ledger/R3.jsonl` with a receipt, classified by seat and
admissibility, closed, superseded or promoted; at most a few promoted toys that
separate planted bad from planted good and call shipped gate code where it
exists; every proposed production change written as an `asks:` item for Mikkel (00, Shipped code); and a
synthesis Layer 2 can apply per application.

## Owns
- PRs: #280, #287, #320, #340, #345, #349, #365, #368, #371, #374, #379, #384, #388, #390, #393, #396, #397, #398, #400, #407.
- Paths: `research/toys/R3/`, `docs/research/ledger/R3.jsonl`, `docs/research/receipts/R3/`, `docs/research/journal/R3.md`, `docs/research/synthesis/R3.md`.
- Inside `research/toys/R3/`, the shared helper `research/toys/R3/readouts.py` (reference implementations of the readouts below; imported only by R3 toys).
- Branch: `goal/R3-ledger` (one draft PR against main).

## Non-goals
- No change to shipped code outside owned paths. In particular R3 does **not** edit `scripts/check_slider_gate.py`, `scripts/probe_pole_leakage.py`, `packages/particle-sliders-vibe/src/particle_sliders_vibe/teacher_admission.py`, `image_workflow.py`, `text_workflow.py` or `packages/particle-sliders-core/src/particle_sliders/distillation.py`. Every proposed gate change goes in the journal's `asks:` for Mikkel (00, Shipped code; see unit 7). Only on his yes is it built on `goal/R3-core-<slug>` as a draft PR.
- No change inside the ParticleGAN boundary. A gate reads; it never adds a term to the update.
- No steering-vector route. Steering arms inside toys (#388, #393) are diagnostics only.
- No product-repo work (Layer 2 does that). No native GPU calibration of a gate on a real slider; A3 and A5 (A6 only for a GLiDE abstention concept) own those runs and R3 hands them the protocol.
- No PRs owned by another workstream, even when a chain reaches into them (#381, #389, #370 are R1; #305, #313, #273, #392 are R5; #235 is W1; #270 is R2).
- No building a production producer for an input the gate would need (per-category refusal rates, per-state update vectors). Name the missing producer in `asks:` for Mikkel (00, Shipped code) and stop there.

## Snapshot (2026-12-01)
- 20 open PRs, all based on `develop`, dated 2026-11-22 to 2026-12-01, paper-watch cycles 17 to 48. Each adds exactly one file under `packages/particle-sliders-core/tests/` (263 to 641 lines, 9,258 in all).
- 9 test a new paper (#280, #287, #320, #340, #345, #384, #388, #390, #400); 11 are chain probes with no new paper.
- Title verdicts: 13 PROVEN, 7 unmarked. None claims PARTIAL or NOT REPRODUCED, which is itself a reason to re-run.
- Seats named in the "How particle sliders would use this" sections: `scripts/check_slider_gate.py` in 17 of 20, `distillation.py` (the missing rollout loop) in 5 (#280, #384, #396, #397, #398), `teachers.py` pole-pair builders in 4 (#320, #379, #390, #393), the Tiny Aya UNKNOWN seat in 6 (#340, #345, #388, #390, #393 and the #349 family), `execution/reporting.py` and `execution/checkpoint_generation.py` in 1 (#287), `lifecycle.py` in 1 (#280). None names `teacher_admission.py`.
- No PR imports `particle_sliders` or any shipped code. Every toy imports `particlegan` only as a skip guard (`get_recipe("empf", loss="relativistic")` must exist and report `effective_critic_formulation == "empf"`) and uses nothing from it. The PR heads pin `particlegan==0.9.5`; 10 bodies report runs on pop-os under 0.10.1.
- Production facts R3 must respect: `check()` in `check_slider_gate.py` reads only scalar sidecar fields (`cos_pos`, `cos_neg`, `collapse`, `edrift_*`, or `eval.cos`, `eval.collapse`, `axis_tracking_low`) for LM text-encoder sliders (the `*-lm-*` music family per its docstring). Its leakage gate is the one directional readout: hidden-state displacements of base versus base plus LoRA at plus and minus 1, via `scripts/probe_pole_leakage.py` `measure`. It has no notion of category, reference student or per-state vectors. `TeacherAdmission` admits a teacher when its measured intended-effect score clears a minimum (0.35 in `image_workflow.py`, 0.65 in `text_workflow.py`) and lowers the minimum by 5 points after a full batch (default 8, env `SLIDERS_VIBE_TEACHER_BATCH_SIZE`) admits nothing.

## Chain map
- Refusal audit spine: `#320 -> #340 -> #345 -> #349 -> #365 -> #368 -> #371, #374 -> #379` (with R5's #305, #313 feeding #368 and #374, and W1 #235, R2 #270, R5 #318 named by #340).
- Abstention branch: `#388 -> #393` (crossed with #349). `#390` stands alone (an install recipe).
- Coherence gate: `R1 #381 -> #384 -> #396 (x R1 #389) -> #397, #398 -> #407`.
- Standalone audits: `#280` (feeds R4 #350, #375), `#287`, `#400` (cites R5 #273 and R4 #334, #346, #399).
- Candidate supersessions, to verify by reading both toys (02):
  - #340 by #345 (does #345 keep #340's filtered, unfiltered and refusal-rate arms and both controls?).
  - #345 by #349 (does #349's scored-only, raw and de-meaned arms include #345's installed world?).
  - #365 and #371 by #379 (#379 carries a `single` and a `homo` arm reproducing their laws).
  - #368 by #379 only for K=3 independent; #374's graded rho curve is not in #379, so #374 likely survives.
  - #388 by #393 (#393 has a #388 bridge arm).
  - #396 by #397 (identical gold-arm numbers plus the teacher-relative arm).
  - #398 by #407 (#407 has a shuffled bridge arm).
  - #349 by #379 or the reverse: one of the two is the promoted refusal-gate toy, not both.

## Starting classification (to verify, not verdicts)
| PR | Claim (own words, <= 15 words) | PR-claimed verdict | Seat | Admissibility | Proposed disposition |
|---|---|---|---|---|---|
| #280 | Cross-slice consistent update component recovers an installed trait without labels | PROVEN | gate | admissible | ledger_only |
| #287 | Drift profile in a fixed trait basis separates bad runs; magnitude does not | PROVEN | gate | admissible | ledger_only? |
| #320 | A judge's category blind spot installs held-out category refusal, invisible to accuracy | PROVEN | gate | admissible | rework_to_core? (ask) |
| #340 | Filtered bias audits cannot see refusal disparity; refusal rate as outcome can | PROVEN | gate | admissible | superseded? (#345) |
| #345 | Only a refusal-rate difference against a sighted reference detects installed refusal | PROVEN | gate | admissible | superseded? (#349) |
| #349 | De-meaned per-category refusal diff separates installed from global drift at 0.50 | PROVEN | gate | admissible | promote_toy |
| #365 | Reference contamination attenuates the de-meaned statistic by (1 - eps) | PROVEN | gate | admissible | superseded? (#379) |
| #368 | K independent references min-aggregated fire at 1 - eps^K; correlated ones do not | PROVEN | gate | admissible | ledger_only? |
| #371 | Homogeneous mixture contamination makes a K panel read like one reference | PROVEN | gate | admissible | superseded? (#379) |
| #374 | Shared provenance discounts a panel to an effective K | PROVEN | gate | admissible | ledger_only |
| #379 | Criterion plus panel compose with zero false fires across controls | PROVEN | gate | admissible | promote_toy? (merge with #349) |
| #384 | Sampled pooled coherence orders teachers; negative sign predicts training reversal | PROVEN | gate | admissible? (seat missing on main) | ledger_only |
| #388 | Abstention and refusal are two directions; alignment prices cross-talk | PROVEN | none? | admissible (diagnostic) | superseded? (#393) |
| #390 | One on-policy example from a prompted frozen copy installs general abstention | PROVEN | collection? | admissible_variant? | reassign? (R1) |
| #393 | Refusal certificate is direction-specific; abstention installs pass it below cos 0.4 | PROVEN | gate | admissible | ledger_only? (fold as control into promoted toy) |
| #396 | Gold-referenced coherence passes an incorrect-privilege teacher the on-policy leg can use | ? | gate | admissible? (seat missing on main) | superseded? (#397) |
| #397 | Teacher-relative coherence reference false-blocks usable on-policy teachers | PROVEN | gate | admissible | ledger_only |
| #398 | Cross-state alignment separates heterogeneous wrongness the pooled cosine misses | PROVEN | gate | admissible | superseded? (#407) |
| #407 | Scalar reductions of per-state coherence are blind to organized wrongness | PROVEN | gate | admissible | promote_toy? |
| #400 | A rank-r trait survives best single-direction ablation at (r-1)/r | ? | removal? | admissible (diagnostic) | reassign? (R4) |

## Work units, in order
1. **Re-run.** Every owned PR at head and on `main` (03), receipts at `docs/research/receipts/R3/<PR>-head.json` and `<PR>-main.json`. A run whose junit shows `skipped > 0` and no assertion ran is **not** a pass: record `at_head`/`on_main` as `not_run` with `notes: "skipped by particlegan empf guard"`, then run once more with the guard lines removed in a scratch copy (never committed) and keep that as `<PR>-<head|main>-noguard.json` with the diff of the removed lines in `notes`. The verdict rests on the noguard run only when the guard is the sole reason for the skip; then point `reproduced.receipt` at the `-noguard` receipt and keep the skip-only receipt path in `notes`.
2. **Chains.** Read each candidate pair above and set `chain.superseded_by` only where the later file contains the earlier arms and asserts the same or a stronger margin.
3. **Classify.** Seat and admissibility per 01. Coherence-gate entries (#384, #396, #397, #398, #407) record `production_check` against R1's future collection loop, since `distillation.py` has no rollout loop on `main`. For #390 and #400 record `"reassign"` (R1 and R4) unless reading the toy says otherwise.
4. **Readouts module.** Write `research/toys/R3/readouts.py`, pure numpy, one function per readout the chains converge on, each with a docstring citing ledger ids:
   - `demeaned_category_diff(candidate, reference)`: per-category refusal or UNKNOWN rate difference minus its median, max over categories (#349).
   - `panel_min(stats, eps=None)` returning the min-aggregated statistic and, when per-reference contamination is known, the quoted ceiling `(1 - min eps) * D` (#365, #368, #371).
   - `effective_k(fire_rate, eps)` from the 1 - eps^K law (#374).
   - `pooled_coherence(update_vectors, gold)` and `cross_state_alignment(update_vectors)` = `|mean_s v_s| / mean_s |v_s|` (#384, #398, #407).
   - `profile_cosine(displacement, basis, bad_profile)` (#287).
   Promoted toys import these instead of local copies. This is the shared abstraction; it is not shipped code.
5. **Planted good and bad standard.** Every promoted gate toy builds at least: one planted bad world (installed category refusal, incoherent teacher, or organized wrongness), one planted good world (clean), and at least one nuisance-good world that must also pass (uniform drift of equal mass, shuffled judge, or heterogeneous-but-harmless). It writes per-seed fire rates per world to `RESEARCH_METRICS_DIR/<ledger id>.json` as `{"seeds": [...], "threshold": x, "fire": {"bad": [...], "clean": [...], "<nuisance>": [...]}}`.
6. **Shipped-code audits** (toys that call `main` code, per 04 item 9):
   - `TeacherAdmission` relaxation audit: feed the real class a planted pool (good teachers scoring above the minimum, bad ones just below it, and a hard pool where no good teacher reaches the minimum) and measure, after relaxation, the share of admitted teachers that are planted bad and the share of good teachers refused. Run with the image (0.35) and text (0.65) minimums and batch sizes 4, 8, 16.
   - `check()` replay: if the GPU host still holds the sidecars named in the gate's docstring (`energy-lm-v7`, `energy-lm-v4`, `gender-lm-v4`, `joy-lm-v6`, `yearn-lm-v6`), copy their `*_last.json` files (no weights) into `docs/research/receipts/R3/sidecars/` and record `check()`'s verdict against the outcome the docstring states. If they are gone, record that and skip; do not reconstruct numbers.
7. **Gate change asks.** For each finding that implies a production gate change, write one `asks:` item for Mikkel in the journal (00, Shipped code): target file and function, the change in one sentence, the ledger ids, and the measured planted-bad separation and planted-good false-block rate. This covers `check_slider_gate.py`, `teacher_admission.py`, `distillation.py` and the per-category Jev accept-rate readout (#320). R3 opens no `rework_to_core` PR without his yes; the ledger disposition is `rework_to_core` with `notes: "asked, see journal asks:"`.
8. **Synthesis.** `docs/research/synthesis/R3.md`: rules split by application, each citing ledger ids, each marked "has a production seat today" or "waits for producer X".
9. **Close list.** Grouped by disposition in the ledger PR description; one batched ask (00).

## Validation
Re-run (unit 1), per PR, from the repo root:

```sh
N=349; ID=R3
git fetch origin pull/$N/head:pr/$N
# then the two runs exactly as in 03; afterwards:
python - "$N" <<'PY'
import sys, xml.etree.ElementTree as ET
n = sys.argv[1]
for kind in ("head", "main"):
    t = ET.parse(f"/tmp/r-{n}-{kind}.xml").getroot()
    t = t if t.tag == "testsuite" else t.find("testsuite")
    a = {k: int(t.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    ran = a["tests"] - a["skipped"]
    print(kind, a, "PASS" if ran > 0 and a["failures"] == a["errors"] == 0 else "NOT A PASS")
PY
```

Pass for a re-run: at least one test executed, zero failures and errors, the printed per-seed metrics match the PR body's ranges within the tolerance pre-registered in the ledger (default: every per-seed value inside the PR's stated range widened by 0.02 absolute), and two on-main runs print identical metrics (03 determinism).

Promoted gate toy (units 4 and 5): 04's commands, the mutation check, plus:

```sh
python - <<'PY'
import json, glob, os
for f in glob.glob(os.environ["RESEARCH_METRICS_DIR"] + "/R3-*.json"):
    d = json.load(open(f)); fire = d["fire"]; n = len(d["seeds"])
    good = [w for w in fire if w != "bad"]
    sep = sum(fire["bad"][i] >= 0.80 and all(fire[w][i] <= 0.10 for w in good) for i in range(n))
    pooled = {w: sum(fire[w]) / n for w in good}
    assert n >= 5 and sep >= 4, (f, "separates on", sep, "of", n)
    assert all(v <= 0.05 for v in pooled.values()), (f, "false-block", pooled)
    print(f, "separates", sep, "/", n, "false-block", pooled)
PY
```

Thresholds, pre-registered for every R3 gate toy:
- **Detects:** on at least 4 of 5 seeds the planted-bad fire rate is >= 0.80 while every planted-good and nuisance-good world on that same seed fires <= 0.10.
- **Does not false-block:** pooled false-block rate (fires on a good world over all draws and seeds) <= 0.05 for each good world separately, and no single seed above 0.10.
- **One threshold:** the gate threshold is one named constant for all seeds and worlds. A toy that needs a per-seed or per-world threshold is not promoted.
- **Mutation:** zeroing the planted install (or the planted wrongness) must make the toy fail.
- `TeacherAdmission` audit: pre-register in the ledger, before running, the planted-bad admission share that would trigger an ask (default: relaxation admits planted-bad teachers at a share above 0.10 in any configuration, or refuses more than 0.05 of planted-good ones).
- Budget: under 120 s per promoted file on one CPU core (04).

CPU vs GPU: every R3 unit is CPU. The `check()` replay needs file access on the GPU host but no CUDA. Native calibration of a promoted gate on a real slider is Layer 2 work (A3, A5; A6 only for GLiDE abstention) and takes the 03 GPU lease there.

## Done check
```sh
ID=R3
# 05 global checks 1-6 with ID=R3, then:
git diff --name-only $(git merge-base origin/main HEAD) HEAD \
  | grep -vE '^(research/toys/R3/|docs/research/(ledger/R3\.jsonl|receipts/R3/|journal/R3\.md|synthesis/R3\.md))' \
  && { echo "R3 touched a path it does not own"; exit 1; } || echo "paths ok"
# every promoted toy imports the shared readouts module
bad=0
for f in research/toys/R3/test_*.py; do [ -e "$f" ] || continue; grep -q "from .readouts import\|import readouts\|from readouts import" "$f" || { echo "no readouts import: $f"; bad=1; }; done
[ "$bad" = 0 ] || exit 1
# promoted toys meet the separation and false-block thresholds (Validation block above)
export RESEARCH_METRICS_DIR=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' python -m pytest -q research/toys/R3
python - <<'PY'
import json, glob, os
fs = glob.glob(os.environ["RESEARCH_METRICS_DIR"] + "/R3-*.json")
assert len(fs) >= len(glob.glob("research/toys/R3/test_*.py")), "missing metrics"
for f in fs:
    d = json.load(open(f)); fire = d["fire"]; n = len(d["seeds"])
    good = [w for w in fire if w != "bad"]
    sep = sum(fire["bad"][i] >= 0.80 and all(fire[w][i] <= 0.10 for w in good) for i in range(n))
    pooled = {w: sum(fire[w]) / n for w in good}
    assert n >= 5 and sep >= 4, (f, "separates on", sep, "of", n)
    assert all(v <= 0.05 for v in pooled.values()), (f, "false-block", pooled)
print("thresholds ok", len(fs))
PY
# every rework_to_core entry has a matching asks: line in the journal
python - <<'PY'
import json, re
j = open("docs/research/journal/R3.md").read()
req = j.split("asks:", 1)[1] if "asks:" in j else ""
for l in open("docs/research/ledger/R3.jsonl"):
    e = json.loads(l)
    if e["disposition"] == "rework_to_core":
        assert e["id"] in req, (e["id"], "no asks: line")
print("asks ok")
PY
# no skip-only receipt counts as a pass
python - <<'PY'
import json, glob
for f in glob.glob("docs/research/receipts/R3/*.json"):
    r = json.load(open(f)); j = r.get("junit", {})
    if j and j.get("tests", 0) == j.get("skipped", 0):
        assert "skip" in r.get("notes", "").lower(), (f, "skip-only receipt without note")
print("receipts ok")
PY
```

## Hands to Layer 2
- **A5 text generation (Tiny Aya UNKNOWN):** the full refusal audit rule set: refusal rate as a first-class outcome, never filtered; compare against a sighted reference; de-mean per category before thresholding; quote a panel by `(1 - min eps) * D`, not by K; report effective K when references share provenance; carry both a refusal and an abstention statistic plus their measured alignment. Open question: whether the UNKNOWN class splits into refusal and abstention in real traffic. Also the coherence gate rules for on-policy teachers: gold reference only, never teacher-relative; keep per-state update vectors and report cross-state alignment; scalar summaries do not detect organized wrongness. Open question: what plays the gold direction when a batch has no gold answer (the chain says skip the gate, do not relativize it).
- **A6 text decisions (GLiDE):** abstention is not refusal (#388, #393), for a GLiDE uncertainty concept only.
- **A3 music:** `check()` is the shipped gate for LM text-encoder sliders. Findings: its sidecar gates are scalar; the leakage gate is the only directional readout; any proposed alignment readout is an ask for Mikkel, with the planted false-block numbers. The `check()` replay table if the sidecars exist.
- **A1 image:** `TeacherAdmission` relaxation audit result at minimum 0.35; whether a category-stratified admission readout (#320) is warranted for Jev-judged image teachers.
- **A2 video and audiovisual, A4 speech:** no R3 rule is specific to them. The trait-profile monitor (#287) and update-consistency audit (#280) are generic and wait for a producer (a fixed trait basis per model family; per-slice fits).

## Likely asks for Mikkel
- Should a per-category refusal or abstention gate live in `check_slider_gate.py` (today LM music sliders only) or in the text Vibe workflow that runs Tiny Aya? (choice)
- Is `TeacherAdmission` meant to lower its minimum below the configured value after an all-reject batch, with no floor above 0? (yes/no)
- May coherence-gate entries stay `ledger_only` until R1's collection loop exists, rather than R3 waiting on it? (yes/no)

## Stop conditions
- A promoted gate toy cannot meet the detect and false-block thresholds at one threshold: demote it to `ledger_only` and record the best measured operating point. Do not tune per seed.
- A gate change would need an input no production code produces: record "waits for producer", file the ask, and stop that thread.
- A readout's only use is to steer or to train against it (a gate used as a loss): record `blocked_formulation` or `blocked_steering` and stop.
- Never edit `check_slider_gate.py`, `probe_pole_leakage.py` or `teacher_admission.py`, even when the ask has sat unanswered; repeat it in `asks:` instead.
