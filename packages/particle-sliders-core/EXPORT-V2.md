# Export v2 for fresh slider training

The GAN still trains the adapter. Save its unmodified FULL checkpoint, then
calibrate the output projections once while writing the teacher. Reload that
file for strength search, previews and distillation. The student learns from
the delivered adapter at its selected operating strength. A resumed optimizer
continues from FULL, never from the calibrated weights.

| Setting | Meaning |
| --- | --- |
| `--export-policy paired-up-v2` | Default for a fresh run in a supporting runtime. Fit one static correction from the model's own training rows. |
| `--export-policy raw` | Deliver the fitted weights unchanged. |
| `--selection raw` | Use the game's live parameters. EMA remains disabled for both policies. |
| `--export-format v1`, `v2`, `both` | Choose the file format independently of the export policy. Both writers share the same fitted weights. |
| `report.alpha` | Solver mixing coefficient between two calibration kernels. It is never the playback dial. |
| Serving strength | An independent measurement on the reloaded file. A dial of zero continues to bypass the adapter. |

## Product integration

Use the built core wheel. Product code owns the pairing of training examples,
native forward and file format. For a session use `save_checkpoint` and
`deliver_native` in `particle_sliders.execution.session_worker`, or use the
following sequence for a product writer.

```python
from hashlib import file_digest
from particle_sliders.export_v2 import export_weights, write_receipt, verify_receipt

session.checkpoint(full_path)
with open(full_path, "rb") as stream:
    parent = file_digest(stream, "sha256").hexdigest()

with export_weights(session.game, groups=prompt_ids,
                    observation=session.binding.observation) as proof:
    session.export_inference(adapter_path, selection="raw")

record = write_receipt(adapter_path, dict(proof, training_sha256=parent))
assert verify_receipt(adapter_path) == record
```

Supply one group per training row or a function of `(index, prepared_row)`.
Group every timestep, sign and repeated observation of the same prompt
together. When a host does not expose the game interface, pass
`CalibrationExample` objects and a module containing only the adapter to
`example_weights`. The prediction callback must run a differentiable, matched
native forward. Preserve any native state outside the adapter with the
product's observation context. Make copies of weights inside the block if the
writer is deferred. Tensor views follow restoration.

The default samples up to 32 rows spaced across the ordered training cache.
For three or more distinct groups it holds out every fourth group counting
backwards for nonlinear damping. The rest feed grouped cross-validation. Two
groups use cross-validation only. A single group has no cross-validation
estimate and uses the solver's middle grid entries. Neither model selection
prompts nor test prompts belong in this calibration set. A product can provide
an explicit disjoint validation set to `example_weights`.

The paired objective keeps positive response along the desired direction
and tries to remove three quarters of the perpendicular component. It fits
a mixture of per-site scales and column-space updates by ridge regression.
The default gate requires a 2 percent improvement over a null correction
when cross-validation is available. Nonlinear damping requires at least
95 percent of positive response on the validation groups and less
perpendicular error. These are response-space checks. They do not establish
perceptual improvement or replace a measured strength search. No timing
schedule, rank change or new inference step is introduced.

## Reuse and recovery

* Write the SHA-256 receipt beside the adapter as `<path>.export-v2.json`
  after the file is final. Keep that record in the fit manifest and compare
  both before consuming the file. The digest detects a mismatched file.
  A sidecar alone cannot authenticate a publisher or prove the lineage.
* `calibrated` means a nonzero correction was delivered. `identity` records
  a solver decision to keep the fitted weights. `raw` explicitly skips
  calibration. A broken forward, invalid site, bad report, stale hash or
  failed writer is an error. A failed fit never turns into a raw delivery.
* A selected operating strength and the exact teacher digest travel together.
  Preserve any product-specific guidance. Check the same digest and recorded
  strength on the student before reuse. Never run the solver again on an
  already delivered teacher.
* Unmarked historical checkpoints retain the original path. Keep their
  original pinned runtime when replaying a source-bound checkpoint. A
  calibrated delivery does not alter the native FULL schema, optimizer,
  scheduler, adversarial objective, or adapter format.
* Calibration adds two reverse probes per selected fitting row and a native
  validation forward per held row per damping candidate, including the
  baseline. Budget for adapter snapshots, FP64 bases, gradient projections
  and a small response kernel. A host should pass only its owned adapter
  parameters and avoid materializing full-model snapshots.
