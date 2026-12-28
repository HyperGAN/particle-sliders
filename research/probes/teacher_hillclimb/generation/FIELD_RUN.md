# Reproduce the field comparison

Use [the registered method](FIELD_PLAN.md) to interpret [the results](FIELD.md).
The [separate visual check](FIELD_VOTES.md) starts only after the strength
and held-out panel for each fit have been chosen.

## Check the public tables

For a small checkout and a replay with the released wheel, use
[the CPU quick start](RELEASE_REPLAY.md#reproduce-on-cpu).
For the full checkout, use [the lightweight environment](README.md#recalculate-from-the-public-data)
from the repository root. This path uses no network, model weights or original
images. It recomputes the majorities on training pairs, checks the exported
identities and paired groups, chooses strengths on the four development
subjects, scores every held-out pair and unmasks the visual ballots.
The final table crosses the preferences with success on the same subjects.

```sh
p=research/probes/teacher_hillclimb/generation
m=research.probes.teacher_hillclimb.generation
python -m "$m.field_readout"
python -m "$m.field_votes"
chart=$(mktemp -d)
python -m "$m.field_chart" "$chart"
cmp "$chart/field-review.svg" "$p/results/field-review.svg"
python -m pytest -q "$p/test_field_readout.py" "$p/test_field_votes.py"
```

See the [16-pair lists](results/field-menu.json), [capture digest](results/field-capture.json),
[fit receipts](results/field-fits.json), [individual outcomes](results/field-scores.csv),
[paired results](results/field.json), [ballots](results/field-votes.csv) and
[visual results](results/field-votes.json). The public receipts do not
contain model weights or the rendered images. Keep those files private.

## Fit the released training loop

This experimental host runs on CPU. It needs a local SD-Turbo snapshot.
Set `turbo` and `model` as in [the generator setup](README.md#repeat-the-local-generator-experiment).
Use that separate environment to capture the original fields. We used
CPython 3.12 and one CPU thread. No paid judge or GPU required.

For the fit, create a new environment using [the Vibe 0.5.0 wheel](https://github.com/HyperGAN/illustrious-xl-particle-sliders/releases/tag/v0.2.0),
Core and ParticleGAN 0.20.1, and the same Diffusers revision as Anima.
Keep the temporary directory through the final evaluation.

```sh
set -eu
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
p=research/probes/teacher_hillclimb/generation
m=research.probes.teacher_hillclimb.generation
work=$(mktemp -d)
uv venv --python 3.12 "$work/venv"
py="$work/venv/bin/python"
uv pip install --python "$py" --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  'torch==2.13.0+cpu' 'torchvision==0.28.0+cpu' 'numpy==2.4.6' 'pillow==13.0.0' 'safetensors==0.8.0' \
  'transformers==5.15.0' 'huggingface-hub==1.33.0' 'accelerate==1.16.0' 'particlegan==0.20.1' \
  'particle-sliders-vibe @ https://github.com/HyperGAN/illustrious-xl-particle-sliders/releases/download/v0.2.0/particle_sliders_vibe-0.5.0-py3-none-any.whl#sha256=0b67242a8531474894986ebb26c0c659f1971a9089955f7b8c6b8a6f4fc5d4fd' \
  'particle-sliders-core[joint2] @ git+https://github.com/HyperGAN/particle-sliders.git@8648327d94919549e57a06978dad1c800f3995f9#subdirectory=packages/particle-sliders-core' \
  'diffusers @ git+https://github.com/huggingface/diffusers.git@d5baa4fb548294f47dbca49890abd4b291204c60'
uv pip check --python "$py"
"$py" -m "$m.field_menu" > "$work/menu.json"
cmp "$p/results/field-menu.json" "$work/menu.json"
```

The menu uses stored binary answers and the released reviewer. We keep
all original and replacement teachers, including the same neutral when two
treatments share a scene. Use the original render cache if available.
Generating it from scratch pays for 200 renders. Capturing new features
requires rerunning the same 200 with hooks on the U-Net and VAE. The GPU
and internet are unnecessary once weights and dependencies are present.

```sh
export HF_HUB_OFFLINE=1
cache="$work/images"
"$turbo" - "$model" "$cache" "$work/menu.json" <<'PY'
import json, sys
from pathlib import Path
from research.probes.teacher_hillclimb.generation import render
model, cache, menu = map(Path, sys.argv[1:])
render.verify_model(model)
render.collect(model, cache, json.loads(menu.read_text())["jobs"])
PY
"$turbo" -m "$m.field_capture" "$model" "$cache" "$work/states" "$work/capture.json"
cmp "$p/results/field-capture.json" "$work/capture.json"
"$py" -m "$m.field_zero" "$model" "$cache" "$work/states" "$work/no-edit" "$work/zero.json"
cmp "$p/results/field-zero.json" "$work/zero.json"

for stage in train measure
do
  "$py" -m "$m.field_transfer" "$stage" "$model" "$cache" "$work/states" "$work/fits" "$work/decoded"
done
```

The original diffusion pipeline and the standalone decoder use different
Diffusers revisions. The extra [zero-strength check](results/field-zero.json)
compares all 36 neutral decodes before clipping and as displayed. It
never changes the strength decision or the neutral references.

For a quick check on one arm, append `--cell first-silver --arm before`
to each training and measurement command. `select` ends after the four
development strengths. `measure` reopens the completed fit, verifies
the chosen strength and adds the test subjects. The first sepia comparison
shares one fit. Different hardware or dependency versions can change
floating-point results and exact hashes. Investigate any mismatch before
comparing the results.

All 11 exports kept the trained weights. After a full rerun, compare
the 19 tensors per fit with the last training checkpoint. Use only
the checkpoints you created in the previous step.

```sh
"$py" - "$work/fits" <<'PY'
from pathlib import Path
import sys
from safetensors.torch import load_file
import torch

folders = sorted(Path(sys.argv[1]).glob("*/fit"))
assert len(folders) == 11
for folder in folders:
    trained = torch.load(folder / "FULL448.pt", map_location="cpu", weights_only=True)["adapter"]
    exported = load_file(folder / "RAW448.safetensors")
    assert set(exported) == set(trained) and exported
    assert all(t.dtype == trained[k].dtype and torch.equal(t, trained[k]) for k, t in exported.items())
    print(folder.parent.name, len(exported), "unchanged tensors")
PY
```

## Recheck pixels and collect a new panel

A complete run has 11 fits, 176 development images and 352 test outputs.
Use a temporary copy of the public data to keep the published results
unchanged. `field_readout` checks every private RGB file, render receipt
and grade before reconstructing the public summaries.

```sh
cp -R "$p/results" "$work/tables"
"$py" -m "$m.field_readout" --source "$work/tables" --collect "$work/decoded" "$cache"
for file in field-fits.json field-scores.csv field.json
do
  cmp "$p/results/$file" "$work/tables/$file"
done
"$py" -m "$m.field_votes" --source "$work/tables" --prepare "$work/decoded" "$cache" "$work/cards"
```

Give each of three readers a separate folder in `cards`. Apply the
[comparison rubric](FIELD_VOTES.md). Each reader should fill only
`choice` in their copy of `ratings.csv`, using `middle`, `right` or `tie`.
Keep row order. Unmask only after all three finish. The collector
refuses to overwrite the earlier ballots, so use a fresh copy of the
menu for new judgments.

```sh
mkdir "$work/new-readings"
cp "$work/menu.json" "$work/new-readings/field-menu.json"
"$py" -m "$m.field_votes" --source "$work/new-readings" --collect "$work/cards"
```
