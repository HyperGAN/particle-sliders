# W0. Repository base: `develop`, #373 and #335

> Workstream ID: `W0`. Runs a `/goal` loop under [00-goal-loop-contract.md](00-goal-loop-contract.md).
> Shared contracts: [01](01-admissibility.md) · [02](02-research-ledger.md) · [03](03-validation-harness.md) · [05](05-definition-of-done.md).

## Goal

Give every other workstream one current base. Today 120 of the 164 open PRs
target `develop`, which is a strict ancestor of `main`, 132 commits behind, and
still pins core 0.14.2 with `particlegan==0.9.5`. Two open PRs decide what
happens to it: #373 (draft, base `develop`, head `main`: "Train 0: sync
develop onto main") and #335 (draft, base `main`: "Adopt the ParticleGAN 0.12.0
release in the shared core"). W0 resolves both, safely, and then states the
branch policy every later PR follows.

This brief is small and should finish first. It changes no files on `main`.

## Owns

- PRs #373 and #335.
- Branch operations on `develop` and `anima/pg012-engine` (only with Mikkel's yes).
- `docs/research/ledger/W0.jsonl`, `docs/research/journal/W0.md`, `docs/research/receipts/W0/`.
- Branch: `goal/W0-ledger` (one draft PR, ledger and journal only).

## Non-goals

- No change to the `particlegan` pin or core version on `main` (main already carries `particlegan==0.12.0`, core 0.15.5).
- No action on any other PR. In particular, W0 never retargets, closes or rebases the other 119 `develop`-based PRs; R1 to R7 own 115 and A1 owns 4 (#321, #378, #383, #387).
- ~~No ParticleGAN upgrade beyond 0.12.0. #373's body records Mikkel's 2026-11-29 ruling, relayed from Martyn, that the family holds at 0.12; 0.13 and 0.14 are out of scope.~~ **SUPERSEDED 2026-12-08 by Mikkel's direct order: the family upgrades to the latest ParticleGAN, 0.17.0, everywhere (0.16.2 was the intermediate target earlier the same evening; nothing lands on 0.16.2 as a final state). The 0.12 hold no longer applies.**

## Snapshot (2026-12-01)

| Fact | Value | How to re-check |
|---|---|---|
| `main` | `9c43637` | `git rev-parse origin/main` |
| `develop` | `61878ca`, 2026-11-10 | `git rev-parse origin/develop` |
| `develop` vs `main` | 132 behind, 0 ahead | `git rev-list --count origin/develop..origin/main` and the reverse |
| #373 head | `main` itself | `gh api repos/HyperGAN/particle-sliders/pulls/373 --jq .head.ref` |
| #335 head | `cc642ac` on `anima/pg012-engine`, one commit, conflicts with `main` | `git merge-tree --write-tree origin/main pr/335` exits non-zero |
| #335 content | core 0.15.2 to 0.15.3 and `particlegan` 0.11.1 to 0.12.0, both already superseded on `main` | `git diff $(git merge-base origin/main pr/335) pr/335 -- packages/particle-sliders-core/pyproject.toml` |
| `cc642ac` pinned elsewhere | The 2026-11-25 triage found `anima-particle-sliders` main pinning core at `cc642ac`. Re-verify. | unit 2 below |

## Hazards

- **Deleting `develop` closes every PR that targets it.** GitHub closes open PRs whose base branch is deleted. Never delete `develop` until every R workstream's and A1's ledger has an entry for each of its `develop`-based PRs (05, check 2).
- **Deleting `anima/pg012-engine` can break a product install** if any product still pins `cc642ac` by commit through a git URL. Closing #335 is safe; deleting its branch is not, until no product pins it.

## Work units, in order

1. **Re-verify the snapshot.** Run every command in the table. If `develop` has moved or `main` is no longer a descendant of `develop`, stop and record it; the fast-forward plan below no longer applies. Once #373 has merged, ignore the single #373 merge commit on `develop` whose tree equals `main` (`git diff --quiet origin/main origin/develop`); it is not a move.
2. **Find pins of `cc642ac`.** For each product repo listed in [docs/products.md](../products.md), shallow-clone and search for the full SHA and for `pg012-engine`:
   ```sh
   git fetch origin pull/335/head:pr/335; mkdir -p docs/research/receipts/W0
   SHA=$(git rev-parse pr/335)
   for r in $(grep -oE 'github.com/HyperGAN/[A-Za-z0-9._-]+' docs/products.md | sort -u | cut -d/ -f3); do
     d=$(mktemp -d); git clone -q --depth 1 "https://github.com/HyperGAN/$r" "$d" 2>/dev/null || { echo "$r CLONE_FAIL"; continue; }
     hits=$(grep -rIl -e "$SHA" -e "${SHA:0:7}" -e "pg012-engine" "$d" 2>/dev/null | sed "s|$d/||" | tr '\n' ' ')
     echo "$r ${hits:-none}"; rm -rf "$d"
   done | tee docs/research/receipts/W0/cc642ac-pins.txt
   ```
   Record one ledger entry for #335 with the list.
3. **Prepare the #373 decision.** Confirm #373 would fast-forward `develop` to `main` (`git merge-base --is-ancestor origin/develop origin/main`). Check that the 119 other `develop`-based PRs still add only their own files after the base moves, by sampling ten (at least one of A1's four) with `git merge-tree --write-tree origin/main pr/<N>`. Record conflicts if any.
4. **Ask once, with both decisions on one list** (00, "Permissions"):
   - "Merge #373 so `develop` has the same tree as `main`? This changes no code on `main`; the 119 other PRs that target `develop` then diff against current code." 
   - "Close #335 as superseded by `main` (0.15.5, `particlegan==0.12.0`)? Keep its branch while `<repos from unit 2>` pin `cc642ac`."
   - Policy for new work: "After this, should new PRs target `main` only, with `develop` deleted once the R ledgers cover its PRs?"
5. **Act on the yes.** Merge #373 with a merge commit (it is a fast-forward in content). Close #335 with a one-line comment linking the W0 ledger entry. Do not delete either branch unless the answer says so and the hazards above are cleared.
6. **Publish the branch policy** as a ledger entry (`id: W0-policy`, `pr: null`) and in the W0 draft PR description, so W2's intake contract can cite it: base branch for new PRs, and the condition for deleting `develop`.

## Validation

| Unit | Command | Pass |
|---|---|---|
| 1 | table commands | values recorded in the journal; any change stops the plan |
| 2 | pin scan | every product listed with `none`, a file list, or `CLONE_FAIL` (a clone failure counts as unknown, not none) |
| 3 | `git merge-base --is-ancestor origin/develop origin/main; echo $?` | `0` |
| 5 | `git merge-base --is-ancestor origin/main origin/develop && git diff --quiet origin/main origin/develop; echo $?` at the time of merge | `0` |
| 5 | `gh api repos/HyperGAN/particle-sliders/pulls/335 --jq .state` | `closed` |
| all | no file on `main` changed by W0: `git diff --stat <main before> origin/main -- . ':!docs/research'` shows only other workstreams' merges | true |

No GPU work.

## Done check

```sh
gh api repos/HyperGAN/particle-sliders/pulls/373 --jq '[.state, .merged_at] | @tsv'   # closed + merged_at, or W0 ledger records "declined"
gh api repos/HyperGAN/particle-sliders/pulls/335 --jq .state                          # closed, or ledger records "declined"
test -s docs/research/receipts/W0/cc642ac-pins.txt
! grep -q CLONE_FAIL docs/research/receipts/W0/cc642ac-pins.txt || grep -q CLONE_FAIL docs/research/journal/W0.md   # a failed clone is named in the journal (asks:)
```

plus 05's global checks with `ID=W0` (check 2 applies to #373 and #335).

## Hands to other workstreams

- R1 to R7 and T1: the base for re-runs on current code is `main` regardless of the outcome; after #373 lands, `develop` has the same tree as `main`.
- W2: the branch policy entry (base branch, `develop` deletion condition).

## Likely asks for Mikkel

The three lines in unit 4, sent together.

## Stop conditions

Stop when both PRs are resolved or declined and the policy entry exists. If
`develop` has commits not on `main` at unit 1 (other than the single #373
merge commit whose tree equals `main`), stop and ask what they are before
anything else.
