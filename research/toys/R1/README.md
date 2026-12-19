# Collection benchmarks

| Ledger | Benchmark | Collection decision |
| --- | --- | --- |
| R1-343 | `test_student_seeded_replay.py` | Admit reliable labels from student failures, then allocate replay to high-impact repairs. |
| R1-370 | `test_matched_collection_feedback.py` | Collect tail contexts, preserve sampling correspondence and gate feedback sources. |
| R1-401 | `test_replay_order.py` | Emit later rounds first when round-correlated drift threatens retention. |
| R1-408 | `test_frontier_budget.py` | Spend a fixed position budget at the earliest unreliable prerequisite. |

The four paired benchmarks write their five-seed measurements to `RESEARCH_METRICS_DIR` when set. The Vibe hook runs the shipped collector against a deterministic fake product, then reads the same frozen pair judgments and round numbers an external consumer would receive.

For a historical receipt, check out its `pr_head_sha` for a head replay, or copy only `test_file` from that revision onto its upstream `repo_sha` for a main replay. Install the core from the checkout into a private environment with the ParticleGAN version in `env`. Each receipt records the executed pytest arguments. Substitute local scratch directories for the absolute worktree, venv, metrics and XML paths. Point `PYTHONPATH` at this benchmark directory to load `replay_observer`. It records the return values of the original seed experiments before pytest exits. Compare the resulting observations hash as well as the junit counts. For widened runs replace only the recorded seed loops with `range(5)` and verify the source hash. A wall-clock change can change the raw pytest log hash across runs.
