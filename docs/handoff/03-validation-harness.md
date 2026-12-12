# 03. Validation harness

How every workstream proves a unit of work. The harness is a set of commands
and a receipt format, not shared code, so no workstream waits on another to
start.

## Environments

**CPU (all Layer 1 work, most toys).** Use a Linux machine with Python 3.11+.
The example below targets `develop`. For a `main` or PR-head reproduction,
use the source and ParticleGAN version recorded for that revision.

```sh
python -m venv .venv && . .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'particlegan==0.18.0' -e './packages/particle-sliders-core[test,serialization]' numpy
python -c "from importlib.metadata import version; print(version('torch'), version('particlegan'))"
```

Run with `CUDA_VISIBLE_DEVICES=''` so a CPU result can never silently use a GPU.
Do not put `packages/particle-sliders-core/src` on `PYTHONPATH`
([docs/development.md](../development.md)).

**Older toy environments.** PRs based on `develop` were written against core
0.14.2 and `particlegan==0.9.5`, and many PR bodies report runs on 0.10.1.
Record all three in the receipt where they differ (head pin, version the body
reports, the version installed from `main`). Record a failing run against the
version pinned by `main` as `reproduced.on_main = fail`. Keep the result for
`develop` separate. To reproduce at the PR head, build a throwaway venv from
the PR head's own `packages/particle-sliders-core` installed with `--no-deps`,
plus `particlegan==<version the PR body reports>` (usually 0.10.1, since the
0.9.5 pin makes the EMPF guard skip), and record both in the receipt.

**Skips are not passes.** Many toys import `particlegan` only for a guard that
skips the test when a recipe does not resolve. A run counts only if the junit
shows `skipped == 0` and `tests >= 1`. If the only reason a toy skips is that
guard (a recipe check or an exact-version check), you may re-run once with just the guard removed (a local edit, not
committed) and say so in the receipt (`"guard_removed": true`), named `<PR>-main-noguard.json` or
`<PR>-head-noguard.json`. A skip-only run is recorded as `not_run`, never
`pass` or `fail`.

**Widening seeds.** A toy with fewer than 5 seeds may be re-run with its seed
list widened to 5 or more (local edit, recorded in the receipt as
`"seeds_widened_from": <n>`), named `<PR>-main-5seed.json`.

**Retained audits.** A CPU audit over judgments or collections a product
already wrote (Jev readings, `teacher-progress.json`) uses `kind: "retained"`
and names the product repo, commit and files it read. W1's #251 receipt audit is
the reference reader for Vibe receipts once it lands; until then, record which
parser you used. Judge the widened run by the threshold
pre-registered in the ledger entry, not by the toy's own asserts.

**GPU (Layer 2 native runs, any toy that needs CUDA).** The local GPU host
(receipts in the open PRs name it `pop-os`). Product environments come from
each product repo's README; keep conflicting native dependencies in separate
environments ([docs/products.md](../products.md)).

## Re-running a paper-test toy

Every raw paper-test PR adds one file under `packages/particle-sliders-core/tests/`.
Run it twice: at the PR head (does the claim reproduce as written?) and on
current `develop` (does it still hold with today's core and ParticleGAN?).

```sh
ID=<ID>; N=343
git fetch origin pull/$N/head:pr/$N
F=$(git diff --name-only --diff-filter=A $(git merge-base origin/develop pr/$N) pr/$N \
     | grep '/tests/test_' | head -1)

# 1. at head, in a throwaway venv built from the PR head's core (never pip install into the main venv for a head run)
git worktree add -f ../wt-$N pr/$N
python -m venv /tmp/$ID-venv-head-$N \
  && /tmp/$ID-venv-head-$N/bin/pip install -q --no-deps ../wt-$N/packages/particle-sliders-core \
  && /tmp/$ID-venv-head-$N/bin/pip install -q 'particlegan==<body version>' numpy torch pytest
/tmp/$ID-venv-head-$N/bin/python -c 'from importlib.metadata import version; print(version("particlegan"))'
( cd ../wt-$N && CUDA_VISIBLE_DEVICES='' timeout 1800 /tmp/$ID-venv-head-$N/bin/python -m pytest -q -s "$F" \
    -p no:cacheprovider --junitxml=/tmp/$ID-r-$N-head.xml ) > /tmp/$ID-r-$N-head.log 2>&1; echo "exit $?"

# 2. on develop (file copied onto a clean develop worktree, nothing else from the PR)
git worktree add -f ../wt-develop-$N origin/develop
git show pr/$N:"$F" > ../wt-develop-$N/"$F"
( cd ../wt-develop-$N && CUDA_VISIBLE_DEVICES='' timeout 1800 python -m pytest -q -s "$F" \
    -p no:cacheprovider --junitxml=/tmp/$ID-r-$N-develop.xml ) > /tmp/$ID-r-$N-develop.log 2>&1; echo "exit $?"
```

`-s` keeps the toy's printed metrics in the log. Parse the numbers you need
for the ledger from the log; do not copy them from the PR body.

**Determinism check.** Run the on-develop command twice. On CPU the printed
metrics must be identical. If they are not, the toy is nondeterministic: record
`unresolved` with both logs, unless your brief says otherwise.

**Budget.** A toy that does not finish in 30 minutes on CPU is recorded
`unresolved` with `notes: "timeout 1800s"`. Do not raise the timeout without
writing why in the journal.

## Receipt

One JSON file per run at `docs/research/receipts/<ID>/<PR>-<head|main>.json`
(variants `<PR>-<head|main>-noguard.json`, `<PR>-main-5seed.json`,
`<PR or toy>-mutation.json`; native receipts are `native-<slug>.json`, below):

```json
{
  "workstream": "R1",
  "pr": 343,
  "kind": "head | main | native | mutation | retained",
  "command": "exact command line",
  "repo_sha": "commit the run executed",
  "pr_head_sha": "head SHA of the PR at run time",
  "test_file": "path",
  "env": {"python": "3.11.9", "torch": "2.13.0", "particlegan": "0.18.0", "device": "cpu", "host": "hostname"},
  "seeds": [0, 1, 2, 3, 4],
  "exit_code": 0,
  "wall_seconds": 212.4,
  "junit": {"tests": 3, "failures": 0, "errors": 0, "skipped": 0},
  "metrics": {"name": [per-seed values]},
  "log_sha256": "sha256 of the full log",
  "log_tail": "last 40 lines of the log",
  "started_at": "2026-12-01T09:00:00Z"
}
```

**Native receipts** (Layer 2, `kind: "native"`) are named
`docs/research/receipts/<ID>/native-<slug>.json`, set `pr`, `pr_head_sha`,
`test_file` and `junit` to null, and add:

```json
{
  "product_repo": "255BITS/anima-slider", "product_commit": "40-char sha",
  "core_commit": "sha the product pins", "particlegan": "version the product pins",
  "teacher_cache_sha256": "...", "raw_sha256": "...",
  "arm": "baseline | <combination slug>", "training_seeds": [0, 1, 2],
  "score": {"name": "pre-registered score", "per_seed": [], "off": [], "on": []},
  "gpus": [0]
}
```

A receipt is valid only if `exit_code`, `junit` (when not null) and `log_sha256` match a log
that someone else can regenerate with `command` at `repo_sha`. Do not commit
full logs; commit the receipt.

## GPU lease

**Default compute policy (Decision #5, 2026-12-11):** Local workstation GPUs are
left untouched by default (`local_gpus_enabled=False`, forcing CPU-only
`CUDA_VISIBLE_DEVICES=""` for local `slider-forge` execution) so other host
experiments are never preempted. The **two Colab GPUs** (`backend="colab"`,
`max_workers=2`, mirroring `ParticleGAN:ops/colab_forge.py`) are the default GPU
execution backend; the local `gpu0.lock -> gpu1.lock` lease protocol below is
**opt-in only** when explicitly authorized.

Both GPUs on the host also drive the display, and native CUDA can stall it.
Take an exclusive lease per GPU and hold it only for the run:

```sh
mkdir -p "$HOME/.cache/particle-sliders"
flock "$HOME/.cache/particle-sliders/gpu0.lock" \
  env CUDA_VISIBLE_DEVICES=0 timeout 7200 <command>
```

- One process per GPU at a time. Two-hour ceiling per lease, then release and requeue.
- A job that needs both GPUs takes `gpu0.lock` then `gpu1.lock`, always in that order (nest the two `flock` calls), so two agents cannot deadlock.
- CPU courtesy: CPU-only workstreams run with `nice -n 10` and leave the host RAM a GPU job needs ([docs/memory-requirements.md](../memory-requirements.md)) while someone else holds a GPU lease (`flock -n` on the lock files tells you).
- Record the lease wait and run time in the receipt `notes`.
- Never kill or `nvidia-smi --gpu-reset` a process you did not start.

## Formulation guard

Run before pushing any branch that changes code. It must print `GUARD OK` (also
enforced in CI via `particle-sliders-forge validate --strict` and `engine.py`
`boundary_mode="strict"`).

```sh
BASE=$(git merge-base origin/develop HEAD)
CHANGED=$(git diff --name-only $BASE HEAD)
echo "$CHANGED" | grep -E 'particle_sliders/(formulation|formulation_game|bispf_game|endpoint_game|engine|optimizer_policy|grad_regularizers|recipe)\.py$|engine_release\.json|locked_provenance\.json|bispf_provenance\.json' \
  && { echo "GUARD STOP: ParticleGAN boundary file changed"; exit 1; }
git diff $BASE HEAD -- packages/particle-sliders-core/pyproject.toml | grep -E '^[+-].*particlegan' \
  && { echo "GUARD STOP: particlegan pin changed"; exit 1; }
git diff $BASE HEAD -- ':(glob)packages/*/src/**/*.py' | grep -E '^\+.*(clip_grad|max_norm|PCGrad|CAGrad|eps *=|ema_decay *= *[0-9])' \
  && { echo "GUARD STOP: optimizer or gradient change"; exit 1; }
echo "GUARD OK"
```

The guard catches the obvious cases only. The ledger's `admissibility` field
([01](01-admissibility.md)) is the real check. W0 is the only workstream that
may touch the `particlegan` pin, and only by landing or closing #335.

## Native validation for Layer 2 (GPU, or CPU for CPU-only products)

A native run is valid evidence when it has:

- the product repo, its commit, and the core commit it pins;
- the frozen teacher cache fingerprint and the RAW adapter's sha256;
- matched OFF and ON outputs on the same prompts and seeds;
- the finished-output score defined **before** the run ([docs/vibe.md](../vibe.md), section 3);
- at least 3 training seeds per arm on GPU, 5 on CPU, and the per-seed scores.

Use the ParticleGAN and core versions the product repo pins, and record them;
do not change a product's pin as part of research. Before pushing a
`research/goal-*` branch in a product repo, run the same guard greps over that
repo's own source and pin file.

Score finished outputs with the product's own scorer (for example Anima's
working Boss score) or the shared Jev path (`particle_sliders/alpha_tune_jev.py`).
Use the same saved RAW for every alpha probe.
