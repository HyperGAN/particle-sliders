# Merge slider adapters

Run `particle-slider merge --list` to see the installed model IDs. Specify every
input and its signed rack strength in order. The output path must be new.

```sh
particle-slider merge --model anima-2b \
  --slider moonlit.safetensors 1 --slider dusk.safetensors 0.8 \
  --options anima-scene.json --out moonlit-dusk.safetensors

particle-slider merge --model sdxl-1.0 \
  --slider first.safetensors 1 --slider second.safetensors -0.5 \
  --out blend.safetensors
```

The command writes one adapter and prints a JSON receipt on stdout. The receipt
identifies the model, ordered source digests and strengths, method, any measured
scores, exact output size and SHA-256. Native progress goes to stderr. Strength
one on the saved adapter plays the specified mix. Each family's normal slider
control governs its usable strength range. Zero entries in the input rack are
inactive. At least two active contributions are needed.

The model provider determines the file format and qualification. Anima uses the
compressed independent-router fit on native activations. Standard SDXL, Pony,
Illustrious v0 and Krea2 LoRA providers compose additive factors and check the
reloaded projections. Products using an exact native union keep independently
routed branches, schedules and source alphas. Exact union storage deduplicates
identical file payloads. Size can grow with the sum of distinct source files.
An empty scores object means the method returned no empirical retention scores.
Use a product reader that supports the format emitted by its provider.

## Isolated product environments

Point the controller at a product interpreter with its merge provider installed.
Its native model loader, source pins and hardware requirements remain in effect.

```sh
particle-slider merge --runtime-python /path/to/product/bin/python --list
particle-slider merge --runtime-python /path/to/product/bin/python \
  --model anima-2b --slider a.safetensors 1 --slider b.safetensors -0.5 \
  --out blend.safetensors --options scene.json
```

The controller reads an optional `$XDG_CONFIG_HOME/particle-sliders/merge-models.json`
(default `~/.config/particle-sliders/merge-models.json`). Set
`PARTICLE_SLIDER_MERGE_CONFIG` to choose another file.

```json
{
  "models": {
    "anima-2b": {
      "python": "/path/to/anima/bin/python",
      "options": {"model_dir": "/models/anima", "seed": 42}
    }
  }
}
```

Explicit `--runtime-python` overrides the configured interpreter. Fields in
`--options` override the corresponding top-level configured options.
`--list` checks that each registered provider is importable and callable in its runtime. Missing
registrations and import errors appear under `unavailable`. Each interpreter has a
90-second discovery deadline, including the callable check for older releases.
Model weights load during a job.

The current core installs the merge companion. In historical product environments
keep the pinned core and install the compatible `particle-slider-merging` wheel
plus the product merge provider. The same task is directly available there as
`python -m particle_slider_merging.task --list` or
`python -m particle_slider_merging.task --model ...`. For an offline installation,
install the reviewed core and companion wheels from the release into the matching
runtime using `pip install --no-deps` after installing their dependencies, then
run `pip check`.

## Adding a product

Register a callable under the `particle_sliders.merge_backends` Python
entry-point group. The key is the precise native model ID, including a version
where needed. The provider takes a plain mapping with schema
`particle-slider-merge-v1`, `model`, `sources`, `options`, and `output`.
Each source has an absolute `path`, numeric `weight` and file `sha256`. Read
the source through the product's native validation. Write the model's single
adapter to the fresh `output` path and return a dictionary with a `method`
string and a `scores` dictionary. The core checks the final safetensors archive,
checks source integrity, and atomically publishes the adapter. CLI and application
callers share `particle_slider_merging.task.merge(model, sources, output, options=...)`,
where sources contains `(path, signed_strength)` pairs.

For independently additive native projections, `particle_slider_merging.union.write_union`
can preserve the exact original files, with an optional validator returning
the native cohort identity and an optional function enumerating sibling sidecars.
`open_rack` unfolds a mix of ordinary and saved native unions into local paths
and signed weights within a context manager. The product attaches those contributions
to a single frozen host. It owns model identity checks, native scheduling, cleanup
and finished-output qualification. Where a product implements the core native
inference session, set `merge.open_inference` to its opener so that
`particle-slider infer --artifact blend.safetensors ...` uses its union reader.
