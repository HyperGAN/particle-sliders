# Research handoff: open paper-test PRs, toy problems and per-application recipes

These documents are briefs for agents that run a `/goal` loop: each agent owns
one workstream, checks the state of the repository against its brief, does the
next piece of work, validates it, writes it down, and repeats until its
definition of done holds. The workstreams run **in parallel**. They are isolated
by file ownership, PR ownership and branch naming, and they share a small set of
contracts instead of shared code.

Snapshot: 2026-12-01, `main` at `9c43637`, 164 open PRs. The paper-watch loop is
still opening roughly ten PRs a day, so every brief treats the inventory as a
starting list, not a closed set (see [W2](W2-intake.md)).

The app-side handoff set for sliders.ntcai.xyz (training UI, merging UI, UX
review, user flows) lives in `255BITS/sliders.ntcai.xyz` under `docs/handoff/`
(draft PR #67 there). This set covers the library and research side only. Where
the two meet (merge semantics, Vibe scoring, strength selection), this set owns
the measured recipe and the app set owns how it is exposed.

## Read first (shared contracts)

| Doc | What it fixes |
|---|---|
| [00-goal-loop-contract.md](00-goal-loop-contract.md) | The loop every agent runs, permissions, isolation rules, journal, stop and escalation conditions. |
| [01-admissibility.md](01-admissibility.md) | Which findings may land where. The ParticleGAN formulation filter. Landing-seat vocabulary. |
| [02-research-ledger.md](02-research-ledger.md) | The findings ledger schema and PR disposition vocabulary. One ledger file per workstream. |
| [03-validation-harness.md](03-validation-harness.md) | Environments, how to re-run a toy at a PR head and on current `main`, receipts, GPU lease, formulation guard. |
| [04-toy-benchmark-standard.md](04-toy-benchmark-standard.md) | What a toy must have to be kept as a benchmark, where it lives, its budget. |
| [05-definition-of-done.md](05-definition-of-done.md) | Global and per-layer done checks. |
| [inventory.tsv](inventory.tsv) | Every open PR on 2026-12-01, assigned to exactly one owning workstream. Its `verdict` and `chains` columns were parsed from titles and bodies and are hints only; owners re-derive both. |

## Workstreams

Layer 1 is cleanup. Layer 2 finds the best combination per application and
reads Layer 1's ledgers. Layer 2 can start immediately on the ledger entries
that exist and must re-read ledgers every iteration.

| ID | Doc | Owns (PRs from inventory) | Writes |
|---|---|---|---|
| W0 | [Repository base](W0-repo-base.md) | #373, #335; the `develop` and `anima/pg012-engine` branches | `docs/research/ledger/W0.jsonl`; branch operations on `develop` and `anima/pg012-engine` |
| W1 | [PRs that touch shipped code](W1-shipped-code-prs.md) | 12 PRs | rebased replacement branches, `docs/research/ledger/W1.jsonl` |
| W2 | [Intake contract for new paper tests](W2-intake.md) | every PR opened after 2026-12-01 08:21Z until routed, except PRs whose head ref starts with `goal/` (or product `research/goal-`), which belong to the ID in their branch name | `docs/research/README.md`, `docs/research/intake/`, ledger index and `scripts/research_ledger.py`, `research/incoming/`, `research/tools/`, `research/README.md`, PR template, ledger CI, the `research` marker line in `pytest.ini`, `docs/research/ledger/W2.jsonl` |
| R1 | [Collection and on-policy distillation](R1-collection-distillation.md) | 41 PRs | `research/toys/R1/`, `docs/research/ledger/R1.jsonl` |
| R2 | [Judges, scoring and selection](R2-judges-scoring.md) | 12 PRs | `research/toys/R2/`, `docs/research/ledger/R2.jsonl` |
| R3 | [Acceptance gates and audits](R3-gates-audits.md) | 20 PRs | `research/toys/R3/`, `docs/research/ledger/R3.jsonl` |
| R4 | [Removal, relearning and canonicalization](R4-removal-relearn.md) | 16 PRs | `research/toys/R4/`, `docs/research/ledger/R4.jsonl` |
| R5 | [Teacher-data contamination](R5-contamination.md) | 22 PRs | `research/toys/R5/`, `docs/research/ledger/R5.jsonl` |
| R6 | [Merging and composition](R6-merging.md) | 10 PRs | `research/toys/R6/`, `docs/research/ledger/R6.jsonl` |
| R7 | [Adapter geometry, strength and direction findings](R7-adapter-geometry.md) | 25 PRs | `research/toys/R7/`, `docs/research/ledger/R7.jsonl` |
| T1 | [Legacy toy problems on main](T1-legacy-toys.md) | none (paths on `main`) | root `tests/`, `analysis/`, `docs/lm-*` and other legacy scoreboards, `scratchpad/`, history.md table rows, `research/toys/T1/`, `docs/research/ledger/T1.jsonl` |
| A1 | [Image recipes](A1-image.md) | #321, #378, #383, #387 | `docs/research/recipes/image.md`, `research/toys/A1/`, `docs/research/ledger/A1.jsonl`, product-repo branches `research/goal-A1-*` |
| A2 | [Video and audiovisual recipes](A2-video-av.md) | none | `docs/research/recipes/video-av.md`, `docs/research/ledger/A2.jsonl`, product-repo branches `research/goal-A2-*` |
| A3 | [Music recipes](A3-music.md) | none | `docs/research/recipes/music.md`, `docs/research/ledger/A3.jsonl`, product-repo branches `research/goal-A3-*` |
| A4 | [Speech recipes](A4-speech.md) | none | `docs/research/recipes/speech.md`, `docs/research/ledger/A4.jsonl`, product-repo branches `research/goal-A4-*` |
| A5 | [Text generation recipes](A5-text-generation.md) | none | `docs/research/recipes/text-generation.md`, `docs/research/ledger/A5.jsonl`, product-repo branches `research/goal-A5-*` |
| A6 | [Text decision recipes](A6-text-decisions.md) | none | `docs/research/recipes/text-decisions.md`, `docs/research/ledger/A6.jsonl`, product-repo branches `research/goal-A6-*` |

Every workstream also owns `docs/research/journal/<ID>.md` and
`docs/research/receipts/<ID>/`. PRs opened after the snapshot are assigned by
W2 in `docs/research/intake/routing.tsv`; a routed PR is owned exactly like an
inventory PR. A PR whose head ref starts with `goal/` (or product
`research/goal-`) belongs to the ID in its branch name; W2 never routes or
contract-checks it.

Each brief names its owned files exactly. A file not listed in any brief belongs
to nobody: read it, do not edit it. Shipped code (`packages/`, `scripts/`,
product default branches, including `check_slider_gate.py`,
`teacher_admission.py`, `distillation.py` and the Vibe collector) is owned by
nobody here; a change there goes to Mikkel as an ask (00, "Shipped code"),
never to `requests:` and never to W1. Exception: W1 may carry the existing diffs
of its 12 inventory PRs, unchanged, onto `goal/W1-<pr>` replacement branches
opened as drafts; for #251 only the parts `main` lacks, with no new code.
Merging still needs Mikkel's yes.
Every R brief and T1 also writes `docs/research/synthesis/<ID>.md`.

## Order of landing

Agents work in parallel; only **merges** are ordered.

0. Mikkel merges this `docs/handoff/` set to `main` before any agent starts. After that, `docs/handoff/` is read-only to every workstream. Checks that read `inventory.tsv` read `git show origin/main:docs/handoff/inventory.tsv` and fail with "handoff set not on main" if it is absent.
1. W0: `develop` is resolved (#373 lands so `develop`'s tree equals `main`'s, or `develop` is retired) and #335 is closed or merged. Until then nothing in this set merges.
2. W2's intake contract (so new PRs stop adding to the backlog).
3. W1's replacement PRs, one at a time, each green on `main`.
4. R1 to R7 and T1 ledger and toy PRs. They touch disjoint paths, so any order works; land each as its own PR.
5. A1 to A6 recipe cards. A card may only cite ledger entries already on `main`.

Nothing merges or closes without Mikkel's explicit yes (00, "Permissions").

## Hard rules (from Mikkel, apply to every brief)

- Never change the ParticleGAN formulation or loss. No gradient clipping, no Adam-eps tweaks, no added loss or penalty terms inside the ParticleGAN update. Stability fixes are architecture or learning rate only.
- Architectures and everything around the game, including inputs, are fair game.
- One formulation for every prompt. Do not vary the formulation per prompt or per slider.
- GAN losses need not decrease. Judge runs on averages over seeds, not single curves or single checkpoints.
- No steering vectors as a slider route. Steering-direction research is recorded, not shipped (see 01).
- SD3 and SD1.5 are retired. The Stable Diffusion product is a retired scaffold.
- Reviews are advisory and do not block GPU runs. GPU attempts are always allowed on the local GPUs.
