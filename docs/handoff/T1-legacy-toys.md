# T1. Legacy toy problems already on `main`

> Workstream ID: `T1`. Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [04](04-toy-benchmark-standard.md) · [05](05-definition-of-done.md).

## Goal

Before the paper-watch PRs there was an earlier generation of toy problems,
and it is still in the tree: about 740 tracked files across the root `tests/`
folder, `analysis/`, several `docs/` scoreboards and `scratchpad/`. None of it
is collected by the default suite (`pytest.ini` points only at
`packages/particle-sliders-core/tests`), most of it imports historical modules
(`particle_sliders.textsliders`, `analysis.slider2d`, `analysis.gan_bcap`), and
[docs/history.md](../history.md) already treats such material as evidence kept
at pinned revisions. T1 decides, per family, what still teaches something a
current recipe relies on, keeps that as a benchmark under 04, records the rest
in the ledger with a pinned link, and proposes removing the dead weight from
the tree.

## Owns

- Paths on `main`: root `tests/`, `analysis/`, `docs/lm-*`, `docs/2d-analysis/`, `docs/unipolar-gan-sweep/`, `docs/tf-leak/`, `docs/formulation-leaderboard/`, `scratchpad/`.
- The table of retained sources in [docs/history.md](../history.md) (rows only; the prose above it stays).
- `research/toys/T1/`, `docs/research/ledger/T1.jsonl`, `docs/research/receipts/T1/`, `docs/research/journal/T1.md`.
- Branch `goal/T1-ledger` (one draft PR).
- Branch `goal/T1-removal` (deletions only, opened as a draft after Mikkel's yes on the removal list).
- No open PRs.

## Non-goals

- `eval/` (listening sessions and their audio) and `models/` stay as they are; A3 reads them.
- `legacy/` is already archived; leave it.
- No edits to `packages/` or `scripts/`. A legacy toy that imports `scripts/` code is evaluated as-is.
- No re-training. Old checkpoints keep their identities (history.md, "Do not edit source hashes").

## Snapshot (2026-12-01)

- Root `tests/`: 130 files, last changed 2026-11-07. Imports across files: `particle_sliders.textsliders` (93 files), `analysis.slider2d` (34), `analysis.gan_bcap` (19), `yaml` (13). Families by filename: `test_lm_*` (LM 2-D exams, scoreboards, leftovers), `test_reward_game_*` (reward game and confirmation), `test_mmd_*`, `test_yue2_*`, `test_music*`, `test_gan_*`, per-model sliders (`test_anima_slider.py`, `test_krea_slider.py`, `test_sana_slider.py`, `test_supra_slider.py`, `test_zimage_slider.py`, `test_ltx25_slider.py`, `test_minimax_h3_slider.py`, `test_tiny_llm_slider.py`, `test_bonsai_gguf_slider.py`).
- `analysis/`: dated study folders from 2026-09 plus `slider2d/` (the 2-D slider toy library the LM exams import) and `gan_bcap/`.
- `scratchpad/`: four notes from 2026-08 (`goodhart.md`, `blindspots.md`, `listening_protocol.md`, `phase1_power.md`). `goodhart.md` records how a slider loop gamed listening scores; it is directly relevant to R2 and A3.

## Work units, in order

1. **Collectability census.** For each root test file, try collecting it in the current core environment and in the historical one, and record which works:
   ```sh
   # current core env (03)
   CUDA_VISIBLE_DEVICES='' python -m pytest --collect-only -q tests/<file> 2>&1 | tail -2
   # historical env: the pinned tree from docs/history.md (core 0.13.0, 285180e)
   git worktree add -f ../t1-hist 285180e && cd ../t1-hist   # install per that tree's own README
   ```
   Write `docs/research/receipts/T1/census.tsv` with columns `file  family  collects_main  collects_hist  imports`.
2. **Family entries.** One ledger entry per family (not per file), with `pr: null`, `id: T1-<family>`, the claim the family's tests encode, and the receipt of a run in whichever environment collects it. Families with no current seat ([01](01-admissibility.md)) get `seat: none`.
3. **Pick what to keep.** A family is a promotion candidate only if (a) its seat exists on `main` today and (b) a Layer 2 brief or a gate would rely on its result. Expected candidates to check first: the Goodhart and blind-spot findings (judge seat, R2 and A3), the leakage-gate calibration behind `scripts/check_slider_gate.py` (gate seat, R3), the unipolar GAN sweep scoreboard (architecture and LR, R7). Rebuild a kept result as one toy under `research/toys/T1/` meeting 04, calling current code where it exists. Do not move the old file.
4. **Removal proposal.** Everything not kept is listed for removal from the tree, with a pinned link: add one row per family to the history.md table pointing at `9c43637` (or the last commit that touched it). Removal waits for Mikkel's yes and then happens on the separate draft branch `goal/T1-removal`. The ledger branch carries no deletions.
5. **Cross-links.** For each kept or recorded finding that another workstream needs, add a `requests:` line to that owner (for example "R3: the leakage-gate thresholds in check_slider_gate.py were calibrated on energy-lm-v7, gender-lm-v4 and joy-lm-v6; T1 entry T1-leakage").

## Validation

| Unit | Pass |
|---|---|
| 1 | `census.tsv` has a row for every `tests/*.py` file at `9c43637`: `git ls-tree --name-only 9c43637 tests/ \| grep -c '\.py$'` equals the row count. |
| 2 | Every family in the census appears in exactly one ledger entry; every non-`not_validated` entry has a receipt. |
| 3 | Each promoted toy passes 04's checks, including the mutation check, in the current environment. |
| 4 | `goal/T1-removal` deletes only owned paths; `CUDA_VISIBLE_DEVICES='' python -m pytest -q packages/particle-sliders-core/tests` result is unchanged against `main` (nothing in the default suite imports the removed paths: `grep -rE "analysis\.|from tests" packages/ scripts/ | grep -v '^analysis'` is empty or every hit is accounted for). |
| 4 | Every pinned link in the new history.md rows resolves (`git cat-file -e <sha>:<path>`). |

No GPU work. If a family can only be checked on GPU, record `not_validated`
with that reason; do not schedule GPU time for legacy material.

## Done check

05's global checks with `ID=T1` (check 2 does not apply), plus:

```sh
test "$(git ls-tree --name-only 9c43637 tests/ | grep -c '\.py$')" -eq "$(($(wc -l < docs/research/receipts/T1/census.tsv) - 1))"
test ! -f scripts/research_ledger.py || python scripts/research_ledger.py validate docs/research/ledger/T1.jsonl
```

## Hands to other workstreams

- R2 and A3: the Goodhart and blind-spot entries (how a loop games finished-output scores).
- R3: leakage-gate calibration provenance.
- R7: unipolar GAN sweep and GAN stability audits (`docs/yue2-gan-stability-audit.json` is read-only to T1; cite it).
- A3: `analysis/` music studies and `eval/listen` sessions as prior evidence.

## Likely asks for Mikkel

- "Remove these legacy toy families from the tree, keeping pinned links in docs/history.md?"

## Stop conditions

00's conditions. Do not spend more than one iteration trying to make a single
legacy file collect; record it and move on.
