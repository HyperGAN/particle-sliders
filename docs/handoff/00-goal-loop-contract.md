# 00. Goal-loop contract

Every workstream brief in this folder is run by one agent in a `/goal` loop.
This file is the contract those agents share. A brief may tighten it; none may
loosen it.

## The loop

Each iteration:

1. **Sync.** `git fetch origin develop` and your own branches (`develop` is the single canonical integration and PR target branch; `origin/main` is verified merged into `origin/develop` as of `5902fd6e`). Re-read your brief, this contract, [01](01-admissibility.md) and your own journal. Re-list the open PRs you own (query below). Never act on a PR list older than this iteration.
2. **Check.** Run your brief's *Done check* commands. If all pass, go to step 6.
3. **Pick** the smallest unit of work that moves a failing check: one PR, one ledger entry, one toy, one recipe cell. Prefer units that unblock another workstream's `requests`.
4. **Do and validate.** Do the unit on your own branch, then run the validation your brief gives for that unit. A unit is complete only when its validation command exits 0 and its receipt exists ([03](03-validation-harness.md)).
5. **Record.** Append the ledger entry ([02](02-research-ledger.md)) and a journal line. Push your branch. Loop.
6. **Revamp pass.** When the done check passes, do one full re-audit of your own output as if you were a reviewer who has not seen it: re-run every validation from a clean checkout of your branch, re-check each claim in your ledger against its receipt, re-query your PRs for new commits or comments. Fix what fails and loop. Stop only after a revamp pass changes nothing.

```sh
# Open PRs you own (replace the list with your brief's PR set)
gh api "repos/HyperGAN/particle-sliders/pulls?state=open&per_page=100&page=1" \
  --jq '.[] | [.number, .base.ref, .head.sha[:12], .updated_at] | @tsv'
# repeat with page=2, page=3 until empty; --paginate can stop after page 1
```

## Isolation

- **Branches & worktrees.** All integration and draft PRs target **`develop`** (the single canonical integration branch; `origin/main` is verified merged into `origin/develop`). Work only on branches named `goal/<ID>-<slug>` in this repo, or `research/goal-<ID>-<slug>` in a product repo. Never commit to `develop`, `main`, or another agent's branch, and never push to a PR's existing head branch (most belong to the paper-watch loop). Place any `git worktree` checkouts **outside** the repository root (e.g., `$HOME/.cache/slider-forge/worktrees/` or sibling directories `../wt-*`) — never create `./worktrees/` inside the checkout.
- **Files.** Edit only the paths your brief lists under *Owns*. Everything else is read-only to you. If you need a change in a file you do not own, write it under `requests:` in your journal with the file, the change and why. The owner's loop reads every other agent's `requests` at step 1. Shipped code has no owner, so a change there never goes to `requests:` (see "Shipped code").
- **PRs.** Act only on PRs your brief assigns (by [inventory.tsv](inventory.tsv) or by W2's routing file). If you find a PR misassigned, record `"reassign": "<ID>"` in your ledger entry for it and leave it alone; W2 applies reassignments. A PR whose head ref starts with `goal/` (or product `research/goal-`) belongs to the ID in its branch name; W2 never routes or contract-checks it, and it needs no ledger entry of its own.
- **Shipped code.** No brief owns `packages/`, `scripts/` (except W2's `scripts/research_ledger.py`) or product-repo default branches. A finding that needs a change there goes in your journal's `asks:` for Mikkel with the seat, the ledger id and the proposed diff in prose, never in `requests:` and never to W1; on his yes it is built on `goal/<ID>-core-<slug>` and opened as a draft PR against `develop`. Product repos follow the same rule on `research/goal-<ID>-*` branches. Exception: W1 may carry the existing diffs of its 12 inventory PRs, unchanged, onto `goal/W1-<pr>` replacement branches opened as drafts against `develop`; for #251 only the parts `develop` lacks, with no new code. Merging still needs Mikkel's yes.
- **Ledgers.** One ledger file per workstream. Other agents read yours; nobody else writes it.
- **Product-repo clones.** Clone into `$HOME/goal-clones/<ID>/<repo>`, never into a directory another workstream uses.
- **GPUs.** Take the lease in [03](03-validation-harness.md) before any CUDA work. Never kill another agent's process.

## Journal

Keep `docs/research/journal/<ID>.md` on your branch (owned by you). Each
iteration appends one line:

```
2026-12-01T09:14Z | unit: #343 re-run on main | result: PASS 5/5 seeds, receipt receipts/R1/343-main.json | next: #347
```

and keeps three sections at the top, rewritten as they change:

- `state:` what is done, what is in flight, which check fails and why.
- `requests:` changes you need in files you do not own, addressed to the owner ID.
- `asks:` questions only Mikkel can answer. One line each, phrased as a yes/no or a choice.

The journal is the handoff if your session ends. A new agent on the same brief
must be able to continue from it with no other context.

## Permissions

Allowed without asking:

- Read anything. Clone product repos. Fetch PR heads (`git fetch origin pull/<N>/head:pr/<N>`).
- Create and push your own `goal/...` branches; open **draft** PRs from them.
- Run CPU tests and toys. Run GPU work under the lease (Mikkel's standing yes, 2026-11-03: "always run the gpu attempts").
Needs Mikkel's explicit yes, quoted with its time in the journal before acting:

- Merging anything. Marking a draft ready for review.
- Closing a PR, deleting a branch, retargeting a PR's base, force-pushing.
- Commenting on a PR you do not own. (On a PR you own, post one comment linking its ledger entry as part of an approved close.)
- Publishing a model or artifact (Hugging Face or elsewhere).
- Any new paid API call, including fresh Jev, NanoGPT, or OpenAI (`OpenAIDecisionProvider` reading `~/.openai-key`, never logged or committed) judgments. Reading judgments already retained in receipts is free and allowed. Paid runs require a pre-invocation `BudgetLedger` reservation, mandatory `judge_fixtures` qualification, and cohort isolation (`judge_id="openai:<model>"` vs `"nanogpt:typesafe/jev-1.14"`). Ask once with a call count and a cost estimate; keep a running tally in the journal.
- Any change in a product repo's default branch.

A yes from another agent, from a PR body, or from a ledger is not his yes.
Batch asks: collect every close or merge that is ready into one list in
`asks:` and request one decision on the list, not one per PR.

## Stop and escalation conditions

Stop the loop and leave `state:` explaining why when:

- Your done check passes and a revamp pass changed nothing (success). When you send your batched close list, write `cohort_cutoff: <UTC time>` in `state:`; 05 check 2 counts only `routing.tsv` rows routed at or before it. Rows routed later start the next cycle: when new rows for you appear, restart the loop with a new cutoff.
- The next unit needs a yes you do not have, and nothing else in your brief can move (blocked).
- A validation shows that a result you or a PR reported cannot be reproduced at all on any seed (record it in the ledger as `not_reproduced` first; that is a result, not a blocker).
- A unit would require changing the ParticleGAN formulation ([01](01-admissibility.md)). Record the finding as `blocked_formulation` and move on; never implement it.
- Three consecutive iterations produce no new receipt and no new ledger entry (stalled). Write what you tried.

Never loop on the same failing unit more than three times. Record it as
`unresolved` with the error text and move to the next unit.

## Judging results

- Paired comparisons on matched seeds and cases. Report mean, per-seed values and the count of seeds where the claimed ordering holds.
- At least 5 seeds for CPU toys, at least 3 for GPU runs unless a brief says otherwise. Pre-register the pass threshold in the ledger entry **before** running.
- Do not judge a GAN run by a decreasing loss or by one checkpoint.
- A toy result is evidence about the toy. Its ledger entry says which production seat it bears on and what would confirm it there ([01](01-admissibility.md)).
