# W1. Paper-test PRs that were reworked to test shipped code

> Workstream ID: `W1`. Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [05](05-definition-of-done.md).

## Goal

Twelve open PRs started as paper tests and were reworked into small tests of
code that ships in the core (the same pattern as merged #209 and #212). Unlike
the raw toys, these are candidates to **merge**. W1 brings each one to a
mergeable state on current `main`, proves it tests shipped behaviour, and
hands Mikkel one merge list. One of them (#244) fixes a real bug.

## Owns

- PRs #220, #225, #228, #229, #230, #235, #240, #244, #245, #246, #251, #253.
- Replacement branches `goal/W1-<pr>` (one per PR that needs a rebase) and the draft PRs opened from them.
- Branch `goal/W1-ledger` (ledger, receipts, journal; one draft PR), separate from the `goal/W1-<pr>` replacements.
- `docs/research/ledger/W1.jsonl`, `docs/research/receipts/W1/`, `docs/research/journal/W1.md`.
- The files those twelve PRs add or modify, **only** as the PR itself changes them (listed below). This is 00's "Shipped code" exception: W1 may carry each PR's existing diff, unchanged, onto `goal/W1-<pr>`. For #251 that means only the parts `main` lacks, with no new code, and only after Mikkel's yes. W1 does not widen any PR.

## Non-goals

- No new behaviour beyond what each PR already does. If a PR's fix should be larger, put it in `asks:` for Mikkel (00, "Shipped code"), do not grow the PR.
- No change inside the ParticleGAN boundary (01). Run the formulation guard (03) on every branch.
- Not the raw toy PRs; those belong to R1 to R7.

## Snapshot (2026-12-01)

All twelve target `main`, 109 to 116 commits behind it. Each branch keeps the
original paper experiment in its history and removes it in later commits, so
the net diff is small. `git merge-tree` against `main`:

| PR | Net change | Merge with main | Shipped code exercised |
|---|---|---|---|
| #244 | `native_lora.py` (+2), new `tests/test_depth_aware_steering.py` | clean | **Bug fix**: native LoRA aliased a caller's float32 gain envelope, reproducing NaN output. The network now owns a snapshot. |
| #229 | `tests/test_response_lifecycle.py` (modified, +36) | clean | Full response resume rejects changed captured teacher tensors. |
| #230 | `tests/test_peft_scaling.py` (modified, +26) | clean | Fused PEFT export applies a named slider exactly once. |
| #240 | new `tests/test_routed_distillation_export.py` | clean | Routed ridge fit round-trips through RAW native LoRA export. |
| #253 | new `tests/test_native_lora_initialization_geometry.py` | clean | Scoped initialization and native LoRA first gradient. |
| #225 | new `tests/test_input_dependent_steering.py` | clean | Input-dependent destinations through the routed particle projection. |
| #228 | new `tests/test_hidden_state_reelicitation.py` | clean | Native causal prefix conditioning with a matched continuation. |
| #245 | new `tests/test_probe_transfer_rotation.py` | clean | Routed distillation under a known hidden-basis rotation. |
| #220 | new `tests/test_discourse_complementary_correction.py` | clean | Guarded nuisance removal through the shipped endpoint teacher. |
| #235 | new `docs/research/tiny-aya-grounding-abstention.md` | clean | Docs only. |
| #246 | new `docs/research/native-distillation-protocol.md` | clean | Docs only. |
| #251 | 16 files: `VIBE-COLLECTION.md`, `session_cli.py`, a `particle-sliders-vibe` add-on, receipt audit | **conflict** | Audits retained Vibe scores before and after best-of-N. `main` has since gained `packages/particle-sliders-vibe/` and its own `VIBE-COLLECTION.md` (#208, #352 to #362), so much of #251 may be superseded. |

Paths above are under `packages/particle-sliders-core/` unless they start with `docs/`.

## Work units, in order

1. **#244 first.** It changes `native_lora.py`, which other tests and every product use.
   - Reproduce the bug on `main`: copy only the new test onto the plain `main` worktree and run it with the `main` venv below (never the merge venv). Expected: it fails (NaN or aliasing assertion). If it passes on `main`, the bug is already fixed another way; record that and treat #244 as test-only.
   - Run the full core suite on the PR merged into `main` (below). Pass: no new failures versus `main` alone.
2. **The eight clean test PRs** (#229, #230, #240, #253, #225, #228, #245, #220), one at a time:
   - Run the PR's test on the merge result. Pass: the test passes.
   - **Mutation check** ([04](04-toy-benchmark-standard.md)): revert the shipped behaviour the test claims to guard (or, if the test guards an existing contract, break that contract with a one-line local edit) and confirm the test fails. A test that still passes is recorded `ledger_only` and its PR goes to the close list instead of the merge list.
   - Confirm it imports shipped modules: `grep -E "^(from|import) particle_sliders" <test>`.
   - Runtime: the test file finishes in under 60 s on CPU.
3. **Docs PRs #235 and #246.** Check each claim against the code or receipts it cites. Check every relative link resolves on `main`. They land under `docs/research/`, whose index W2 owns; add a `requests: W2` line to list them there.
4. **#251.** Compare it with `main` file by file. Keep only the parts `main` lacks (likely the offline receipt audit and its tests). If anything remains, list those parts in `asks:`; only after Mikkel's yes, build `goal/W1-251` from `main` with just those parts, unchanged and with no new code, re-run its 27 tests, and open a draft replacement PR. If nothing remains, record `superseded`.
5. **Rebase policy.** For a clean PR, merge as is with a squash merge so the removed paper experiment does not enter `main`'s history. For a conflicting one, the replacement branch from `main` is the merge candidate and the original goes on the close list.
6. **One ask.** Send Mikkel the merge list (ordered: #244, then the test PRs, then docs, then #251's replacement) and the close list in one message (00).

```sh
# Merge-result test run for PR N (CPU). Each tree gets its own venv: tests
# import the installed package, so a shared venv makes the baseline test PR code.
N=244
git fetch origin pull/$N/head:pr/$N
git worktree add -f ../w1-$N origin/main && cd ../w1-$N
git merge --no-edit --no-ff pr/$N
python -m venv /tmp/w1-venv-$N
/tmp/w1-venv-$N/bin/python -m pip install -e './packages/particle-sliders-core[test,serialization]' -q
/tmp/w1-venv-$N/bin/python -c "import particle_sliders; print(particle_sliders.__file__)"   # must be under ../w1-$N; record in receipt env
CUDA_VISIBLE_DEVICES='' /tmp/w1-venv-$N/bin/python -m pytest -q packages/particle-sliders-core/tests \
  -p no:cacheprovider --junitxml=/tmp/w1-$N.xml | tail -5
# Baseline: a plain origin/main worktree (../w1-main) with its own venv
# /tmp/w1-venv-main (pip install -e from ../w1-main), the same import-path
# print (must be under ../w1-main; record it), then the same pytest command.
```

## Validation

| Unit | Pass rule |
|---|---|
| #244 | New test fails on `main` without the fix and passes with it; full suite has no new failures. |
| Test PRs | Test passes on the merge result, fails under the mutation, imports shipped code, under 60 s. |
| Docs PRs | Every link resolves; every numeric claim matches its cited receipt or is removed. |
| #251 | Replacement has no file that duplicates `main`; its tests pass; `git merge-tree` with `main` is clean. |
| all | Formulation guard prints `GUARD OK` on each branch. |

Receipts go to `docs/research/receipts/W1/<pr>-merge.json` (03 schema,
`kind: "main"`). No GPU work.

## Done check

05's global checks with `ID=W1`, plus:

```sh
for n in 220 225 228 229 230 235 240 244 245 246 251 253; do
  gh api repos/HyperGAN/particle-sliders/pulls/$n --jq "[.number,.state,.merged_at] | @tsv"
done
# Each is merged, closed with a ledger link, or open as a draft with an entry whose pr_action_approved is null (waiting on Mikkel).
```

## Hands to other workstreams

- R7 reads W1's entries for #225, #244, #253 (adapter architecture) and #240, #245 (routed export).
- R1 reads #220, #228, #229, #246 (teachers, responses, distillation protocol).
- R2 and A6 read #251's audit result (selection miscalibration on retained Anima and Qwen3.5 scores).
- A5 reads #235 (Tiny Aya abstention benchmark).

## Likely asks for Mikkel

- "Merge #244 (native LoRA NaN fix) first, then these N test PRs, squash-merged?"
- "Build #251's replacement on `goal/W1-251` from only these parts `main` lacks (no new code)?"
- "Close #251 in favour of the replacement draft?"

## Stop conditions

00's conditions. Also stop on #244 if the bug does not reproduce on `main` and
the fix changes behaviour anyway; ask before proceeding.
