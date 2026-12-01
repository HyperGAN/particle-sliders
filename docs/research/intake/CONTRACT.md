# Submit a paper test

Open one pull request against `develop` for one claim. The branch policy for this batch is to retain `develop`. The [W0 policy entry](https://github.com/HyperGAN/particle-sliders/blob/331e606e163e5ae13560fb176bb06ed201d1957a/docs/research/ledger/W0.jsonl) records the decision and the conditions for any future retirement.

Start the PR body with four lines giving the claim in one sentence, verdict, landing seat and admissibility. Put the evidence and discussion below. [Paper-test PR template](../../../.github/PULL_REQUEST_TEMPLATE/paper-test.md).

Add one directory, `research/incoming/YYYYMMDD-slug/`, with a real calendar date and a lowercase hyphenated slug. All changes in the PR must be additions in this directory. Use these files:

| File | Contents |
|---|---|
| `test_<slug>.py` | Replace slug hyphens with underscores. Put the claim and incoming ID in the module docstring and register `pytestmark = pytest.mark.research`. |
| `entry.json` | One [ledger object](../../handoff/02-research-ledger.md) with ID `incoming-YYYYMMDD-slug`, workstream `incoming`, and null `pr` and `head_sha`. Give the author's [seat and admissibility](../../handoff/01-admissibility.md), plus the threshold, per-seed results and receipt of the author's run. Use `pr_action: "none"` for the incoming form. |
| `receipt*.json` | The [run receipt](../../handoff/03-validation-harness.md#receipt) beside the entry. Use its filename or repository-relative path in the entry. Record CPU versions, seed list, command, elapsed time, test counts, metrics and log digest. |

Follow items 1–8 and 10 of the [toy standard](../../handoff/04-toy-benchmark-standard.md#what-a-promoted-toy-must-have). Plant a mechanism with a known answer, assert the answer, and assert a negative control. Pre-register named thresholds at the top of the test and in the entry. Test paired ordering on at least five fixed seeds. The whole file must run in under 120 seconds on one CPU core. Write the per-seed values to `$RESEARCH_METRICS_DIR/<incoming-id>.json` when that variable is set. Two CPU runs must produce identical metrics. Zero or reverse the mechanism locally and verify that at least one assertion fails. If the test uses ParticleGAN, use the released recipe unchanged, including its optimizer, gradient handling, penalties and weight-EMA policy.

From the repository root run `python scripts/research_ledger.py validate research/incoming/YYYYMMDD-slug/entry.json` and `CUDA_VISIBLE_DEVICES='' python -m pytest -q research/incoming/YYYYMMDD-slug/`. Incoming directories sit outside the default pytest collection.

## Routing and review

W2 reviews the base, directory, added files, PR opening lines, ledger, formulation boundary and, for eligible submissions, the repeat and mutation checks. W2 records the outcome at the reviewed head and assigns one workstream in [routing.tsv](routing.tsv). That owner evaluates the scientific finding. A failed intake check leaves the original PR open. Inventory reassignments append another routing row, with the last row determining the owner.

Central `goal/<ID>-*` and product `research/goal-<ID>-*` PRs belong to their workstream and are exempt. The original handoff #411 and its integration PR #413 are coordination documents.

W2 inspects unfamiliar branches, including maintenance branches. For a confirmed non-paper PR, record the reviewed head, target, changed files and reason in the [non-paper review log](../receipts/W2/non-paper.json). A new commit or a new target returns the PR to the intake queue.

## Run a routing pass

Fetch the base and the workstreams' `goal/*-ledger` refs, then run `python research/tools/routing_pass.py`. During this batch use `--inventory-ref abffb064f9263393e908577e3cdc576916cfff4e` for the handoff snapshot. The command paginates open PRs, compares live heads, bases and opening fields with intake receipts, and reads each owner's ledger. Review its proposed transfers and apply them with `--apply-reassignments`. For a simultaneous workstream with a verified local commit, `--owner-ref ID=REF` pins its source for the pass.

For each new paper or changed head, fetch its PR head and base. Run `python research/tools/check_intake.py NUMBER --target develop` and keep its output with the reviewed SHA. Inspect the opening fields against the entry, run the ledger validator at the PR checkout, and run the eligible toy twice with the mutation check as described above. Rewrite `W2-NUMBER` on recheck. Commit routing, evidence, journal and regenerated index on W2's branch and submit updates through a develop-targeted PR. Record the UTC time of each four-hour pass in the W2 journal.
