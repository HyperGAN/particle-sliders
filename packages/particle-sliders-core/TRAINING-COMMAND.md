# One training command, separate native environments

Fresh paired training uses [Export v2](EXPORT-V2.md) for the delivered adapter.

Use the shared command after following the [product repository](../../docs/products.md)'s setup and installing its training profile:

```sh
particle-slider train --config path/to/recipe.json
particle-slider train --config path/to/recipe.json --runner modal
```

A raw native recipe finds `training_profile.json` next to itself. An explicit
`--profile /path/to/training_profile.json` overrides that lookup. Products may
also ship a short `./train --config recipe.json` wrapper. The recipe remains
owned and validated by its product. Training does not run inference, LR search,
publication or sharing. Internal teacher forwards and native rollout collection
can be necessary training steps.

The Modal command requires an independently installed private executor and an
explicitly configured remote image profile. The public package contains no Modal
SDK or account configuration. `submitted` means queued work, not completed
training. The private executor decides whether a remote profile is available.

## Preview and validate

```sh
particle-slider plan --config recipe.json
particle-slider train --config recipe.json --check
particle-slider profiles
```

`plan` resolves finite JSON, product profile, inputs, placement and budgets. It
imports no Torch or product model code, allocates no accelerator and does not
create a run. `--check` invokes the selected product's declared validation
operation in its isolated interpreter. Check support is explicit; it must not
load model weights or allocate a GPU. A successful check does not establish
native model quality. Profiles without a check operation can still be planned.

Profiles describe `native`, `fixture`, `source_only`, or `blocked` evidence.
`source_only` is experimental execution, not an approval barrier. The actual
product factory enforces supported operations and prerequisites. `blocked`
profiles refuse before output creation or worker launch, with their concrete
reason. A fixture is never reported as native training.

## Compatible configuration

The historical exact `{"backend": ..., "cohort": ..., "options": ...}`
SessionConfig and its original CLI behavior remain supported. It is not mutated
to contain executor options. Explicit new executor/profile flags select the new
isolated driver. The versioned envelope is optional:

```json
{
  "schema": "particle-slider-train-v1",
  "profile": "training_profile.json",
  "training": {"steps": 128, "neutral": "...", "positive": "..."},
  "execution": {"runner": "local"},
  "output": {"root": "runs/my-concept", "checkpoint_every": 32}
}
```

The `training` object above illustrates a native product recipe. For a session
profile it is the unchanged SessionConfig object. Total steps must be explicit;
`stop-after` is an optional session checkpoint boundary within that fixed budget,
not a new training horizon. A stopped run reports `checkpointed`, not completed.
Defaults create a fresh timestamped directory beside the config. Explicit
`--out` selects an exact fresh directory; nonempty outputs are never overwritten.

```sh
particle-slider train --config recipe.json --out runs/experiment-1
particle-slider train --config recipe.json --resume /path/to/full-checkpoint
particle-slider train --config recipe.json --runtime-python /path/to/product-venv/bin/python
```

`--runtime-python` selects an existing compatible interpreter; it does not install
or repin dependencies. Each product preserves its own core, PG, native library,
model and data identity. The standalone session driver imports that interpreter's
installed `particle_sliders.lifecycle` or `response`; it does not prepend the new
core source. Both current `train(on_step=...)` and earlier `train(stop_after=...)`
APIs use the same native public update implementation. Product wrappers remain
responsible for their native child-process cleanup and GPU leases.

## Product adoption

Place a dependency-free JSON descriptor at the product root:

```json
{
  "schema": "particle-slider-profile-v1",
  "name": "example-native",
  "product": "example-particle-sliders",
  "config_kind": "native",
  "status": "source_only",
  "command": ["{python}", "tools/train_concept.py"],
  "runtime": {"python": "python3"},
  "target_steps_path": "steps",
  "default_checkpoint_every": 32,
  "capabilities": {"resume": true, "periodic_checkpoint": true, "check": true}
}
```

`command` is argv, never shell text. Its working directory is the profile's
directory unless `runtime.cwd` overrides it. Native workers receive `--config`,
`--output`, `--checkpoint-every`, optional `--resume`, and `--check` when requested.
They retain their own trainer and checkpoint format. A completed worker writes
`result.json` with `status`, `completed_steps`, `checkpoint` and `adapter` paths;
both artifacts must exist. It may write `progress.json` with phase/status and
completed steps. Checkpoint directories expose a completion marker
`checkpoints/step-*/checkpoint.json` or `manifest.json` after all state is durable.
Native workers must handle termination and stop/reap their own descendant groups.
Native artifact selection and export format belong to that worker by default;
the controller does not label its output as raw or a particular export version. Explicit
`--selection`, `--export-format` and `--export-policy` overrides require matching boolean profile
capabilities, are forwarded as worker arguments, and must be confirmed in the
worker result. An unsupported override fails before launch. A fixed native
device must match its profile; a flexible native `--device` override similarly
requires capability `device: true` and worker argument support. Session device
overrides update the actual `options.device` before the recipe is hashed;
changing only execution metadata later is rejected.

For shared lifecycle products replace native `command` with
`"config_kind":"session", "interface":"image", "backend":"example"`.
Use `interface:"response"` for numerical text/audio responses. Do not invent an
image renderer or waveform output for those profiles. Session checkpoint/export
formats and exact source/cohort resume checks remain native to the selected core.

Optional installed discovery uses entrypoint group
`particle_sliders.training_profiles`; entries return a JSON descriptor from a
stdlib-only module. File profiles avoid co-installing conflicting native products.

## Results and inputs

A controller run writes `request.json`, canonical `training.json`, `train.log`,
`progress.json`, `result.json` and the product's `artifacts/` directory. Session
workers checkpoint every requested interval after successful updates, retaining
raw model weights, optimizer, RNG and step state through the native checkpoint API.
A resumed session already at the requested step exports its saved state without
another update. The session worker publishes its terminal status after export
and native cleanup succeed. It reports `checkpointed` at an intermediate
stopping point and `completed` at the recipe's final step.
Shared session packets retain only a disabled EMA envelope.
Final completion requires the requested update count and readable checkpoint and
adapter paths; deeper format validation remains product-owned. Failures and
cancellation preserve earlier checkpoints and record a terminal state. Linux
workers are bound to the controller lifetime; normal cancellation stops/reaps
only the owned worker group. Native wrappers must also own their descendants.

`result.json` and the final `progress.json` record one terminal status:
`completed` (full target), `checkpointed` (`--stop-after` reached), `failed`, or
`cancelled`. Ctrl-C and SIGTERM to a local controller both cancel: the worker is
reaped and `worker_reaped` is recorded. For SIGTERM the CLI prints one line and
exits 143; Ctrl-C still propagates `KeyboardInterrupt`. SIGTERM is converted only while the controller
runs in the main thread with the default disposition; an embedding
application's own handler is left in place. SIGKILL or a power loss leaves no
receipt; `progress.json` then keeps its last running state with the worker
`pid` and exact `controller_identity`/`worker_identity` (host, boot, PID,
start stamp, or `null` when unreadable) so liveness can be proven rather than
guessed from a reusable PID.

Declare portable files explicitly with `input_files` entries containing `name`
and `local_path`, referring to them in training as `input://name`. Resolution
records sizes/SHA256; execution verifies them again before mapping to paths.
Local paths, output directories and GPU indices are transport. The semantic hash
covers the recipe, product descriptor and input content identities. Runtime
identity is what the profile explicitly declares beyond placement python/cwd/
device; this hash is not a substitute for product-native source/model checks.
Large model directories are not implicitly uploaded or scanned. Remote profiles
must declare their own model cache and staging policy.

Third-party runners register `particle_sliders.runners` with an object exposing
`submit(request)`, `status(handle)`, `logs(handle)`, `cancel(handle)`, and
`fetch(handle, destination)`. The worker API is
`execute_resolved_request(request, on_checkpoint=None, on_progress=None)` and runs
the frozen request directly without redispatching to its remote executor.


## HyperGAN develop reporting

Configure a reporting runtime once at
`${XDG_CONFIG_HOME:-~/.config}/particle-slider/reporting.json` or through
`PARTICLE_SLIDER_REPORTING_CONFIG`. New profile-based training commands then
start the real pinned HyperGAN observer automatically. Per-run
`--reporting-config FILE`, an envelope `reporting` object, or profile `reporting`
settings can override the host default; `--no-reporting` opts out. Existing
legacy SessionConfig dispatch is unchanged.

The observer runs separately with CUDA hidden. Its pinned runtime is checked
before the model starts, and the controller waits for readiness. Reporting
configuration has its own recorded hash and does not alter the training recipe
or checkpoint identity. Failures stop only the owned job; if native training
already completed, its completed steps and artifacts remain explicit in the
failure receipt. See [HYPERGAN-REPORTING.md](HYPERGAN-REPORTING.md) for setup,
recorded metrics and attaching to an existing run.

## Session artifact selection

Fresh image and response sessions default to `--export-policy paired-up-v2`.
At the requested stop, including a positive `--stop-after`, the worker saves
the full training checkpoint first. It then fits the paired output projections
on frozen training responses and writes the selected inference files in one
temporary calibration context. A gate can retain the original weights. The
manifest records the outcome, the full checkpoint digest and the delivered
file digests. Each paired export also has a `.export-v2.json` receipt. Use the
delivered adapter and its receipt for strength search and distillation.

`--export-policy raw` skips calibration. The equivalent request field is
`output.export_policy`. The default on resume follows the policy recorded
in `checkpoint.json` beside `training.pt`. Older unmarked checkpoints retain
raw delivery. A pinned worker without the calibration module warns and keeps
its old default. An explicit or resumed paired policy requires module support.
Calibration errors leave the training checkpoint available for a retry.

For the exact SessionConfig route, `--export-format v1` retains `adapter.pt`.
Use `--export-format v2` for `adapter-v2.pt`, or `both` for both.
`--selection raw` selects live training weights for either delivery policy.
The v2 file format requires a product `InferenceSpec` before training starts.
`training.pt` remains the full source/cohort-bound resume checkpoint.

```sh
particle-slider train --config local-session.json --out new-run \
  --export-format both --selection raw
particle-slider infer --artifact new-run/adapter-v2.pt --runtime local-native.json \
  --mode response --strength .5 --out response.pt
```

The runtime JSON belongs to the product and contains no training configuration.
See [native inference](NATIVE-INFERENCE.md) for loading and capability rules.
