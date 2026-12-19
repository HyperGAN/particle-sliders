# Agent Guidelines

For core build, packaging, and test rules, see [docs/development.md](docs/development.md).
For research workstream contracts and validation rules, see [docs/handoff/README.md](docs/handoff/README.md) and [docs/handoff/03-validation-harness.md](docs/handoff/03-validation-harness.md).
For calculated memory budgets, see [MEMORY.md](MEMORY.md).

- Keep git worktrees outside the repository root (CI forbids an in-repo `./worktrees` directory).
- Keep local controller, test, and validation commands CPU-only (`CUDA_VISIBLE_DEVICES=""`) unless an explicit local GPU lease is authorized.

## Colab GPU Concurrency & Allocation

Colab ([ops/colab_runner.py](ops/colab_runner.py) / `colab` CLI) is the default GPU execution backend. Follow these empirically verified guidelines when launching and scaling Colab workers:

- **Plan & CU expiry:** Google AI Ultra bundles **~2,000 CU/month**; CU balances roll over, and **each CU batch expires 90 days after issuance** (background execution up to 24h). Google does not publish a fixed concurrent runtime/GPU cap—limits are dynamic and vary with regional load, GPU tier, and recent usage velocity. Paid plans buy a CU pool, not reserved GPUs.
  - Prefer **`H100`** (`~18 CU/hr`, 80 GB), **`G4`** (**NVIDIA RTX PRO 6000 Blackwell 96 GB**, `~7–11 CU/hr`), or **`A100`** (`~5.3–6.8 CU/hr`, 40 GB) over **`L4`** (`~2.73 CU/hr`, 24 GB) whenever available (especially off-peak) so CU is used productively before expiry.
  - Use `colab usage` (`GET /tun/m/ccu-info`) as the source of truth for live balance, active rate, and active assignments (hardcoded rate estimates in `ops/colab_runner.py` can lag live Colab pricing). For per-batch grant and 90-day expiry dates, check Colab Web UI (**Runtime → View resources**) or Google One billing history.
- **Mix GPU tiers (grab what's available):** Requesting **2× of the same tier** (`L4 + L4`, `A100 + A100`, `H100 + H100`) consistently fails with instant HTTP 412 (`Allocation refused` / `TooManyAssignmentsError`). To run concurrent Colab GPUs, **pair distinct tiers** (e.g., `H100 + L4`, `A100 + L4`, `G4 + L4`) instead of requesting two instances of the same tier. Under heavy regional load or sustained rolling usage velocity, Colab may still dynamically gate the account to 1 active GPU across all tiers.
- **HTTP 503 vs HTTP 412 & anti-abuse retry discipline:**
  - **HTTP 503** (~30s/try): transient regional GPU pool exhaustion or backend timeout for that accelerator.
  - **HTTP 412** (`Allocation refused`, `<1s` instant, mapped to `TooManyAssignmentsError`): account-level or per-tier concurrency guardrail.
  - **Never hammer `POST /tun/m/assign` with rapid retry loops**—automated rapid retries risk triggering Colab anti-abuse throttling or denylists.
  - When probing for an additional GPU, probe only distinct available tiers (skipping tiers already held) with **1 attempt per tier** (`boot_retries=1`, `COLAB_CLI_ASSIGN_RETRIES=0`, zero inner retries on HTTP 412) and a polite **8–10 minute backoff** between probes.
- **Session & storage hygiene:**
  - Always launch each worker with an isolated per-worker `--config <run_dir>/<worker>.colab.json`, local teardown handlers, and an armed VM-side watchdog (see [ops/colab_runner.py](ops/colab_runner.py), calling `POST http://$TBE_RUNTIME_ADDR/unassign` on wall-clock, idle-grace, or log-stall limits) so crashed or disconnected sessions never leak CU or leave zombie assignments occupying concurrency slots.
  - Keep `--run-dir`, `--cas-root`, `TMPDIR`, worktrees, checkpoints, and caches on **`/nvme`** (never on `/` or `~`, where disk space is constrained).
  - Set `CUDA_VISIBLE_DEVICES=""` locally for controller, evaluation, and validation commands so local workstation GPUs stay untouched.
