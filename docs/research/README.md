# Research findings

Read the [ledger index](ledger/README.md) to find findings by workstream, verdict and landing seat. Each row comes from the owner's JSONL file under `ledger/`. The entry's `reproduced` fields distinguish runs at the PR head from runs on the recorded main revision. Follow the receipt paths for commands, environments and results. The W2 ledger measures submission compliance.

See [the intake contract](intake/CONTRACT.md) to submit a new toy and [the routing log](intake/routing.tsv) for its owner. Journals record progress, requests and owner decisions. Synthesis files connect findings across experiments, and application recipe cards cite the measurements behind a product recommendation.

Run `python scripts/research_ledger.py validate` at the repository root. After integrating ledger or journal changes, run `python scripts/research_ledger.py render` to regenerate the index.

During parallel replays, use `python scripts/research_ledger.py validate --in-flight` to check partial ledgers. The renderer includes these records with their recorded verdict. The default validator and CI enforce the completion rule that every source PR has a final action.
