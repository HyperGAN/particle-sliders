# Research findings

Start with the [ranked leaderboard roadmap](leaderboards.md) for existing results, proposed comparisons and promotion criteria.

Read the [ledger index](ledger/README.md) to find findings by workstream, verdict and landing seat. Each row comes from the owner's JSONL file under `ledger/`. The entry's `reproduced` fields distinguish runs at the PR head from runs on the recorded main revision. Follow the receipt paths for commands, environments and results. The W2 ledger measures submission compliance.

See [the intake contract](intake/CONTRACT.md) to submit a new toy and [the routing log](intake/routing.tsv) for its owner. Journals record progress, requests and owner decisions. Synthesis files connect findings across experiments, and application recipe cards cite the measurements behind a product recommendation.

Run `python scripts/research_ledger.py validate` at the repository root. After integrating ledger or journal changes, run `python scripts/research_ledger.py render` to regenerate the index.

During parallel replays, use `python scripts/research_ledger.py validate --in-flight` to check partial ledgers. The renderer includes these records with their recorded verdict. The default validator and CI enforce the completion rule that every source PR has a final action.

## Audits and protocols

- Compare ways to choose matched teachers, measure first-try success on two CPU toys and check whether the rule transfers to saved Anima examples. [Teacher construction](teacher-construction.md)
- See which extra renders improve a first fit, when a fast toy predicts the gain, and what transfers to a frozen image generator. [Teacher collection and training](teacher-generation.md)
- See which judges agree with human edit preferences and how they transfer to Anima. [Judge accuracy](judge-accuracy.md)
- Compare correct abstentions on missing evidence with unnecessary abstentions on answerable or altered prompts at two strengths of the same RAW adapter. [Tiny Aya paired abstention](tiny-aya-grounding-abstention.md)
- Plan matched native teacher and student runs for measuring token overlap and rollout effects. [Native distillation comparisons](native-distillation-protocol.md)
