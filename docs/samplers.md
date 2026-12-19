# Sampling and merging with particle sliders

`particle_sliders.sampling` is the one sample + merge core for every slider
model. The standalone samplers, the ComfyUI nodes, agents (CLI, HTTP, MCP) and
sliders.ntcai.xyz's own workers all go through it, so a slider renders the same
everywhere.

## Use it

```bash
pip install "particle-sliders-core" "<your model's product package>"
export PARTICLE_SLIDERS_TOKEN=sldr_…        # from your sliders.ntcai.xyz account

particle-slider-sampler list                 # installed models, their options and outputs
particle-slider-sampler catalog --model anima-2b
particle-slider-sampler sample anima-2b --prompt "a fox in snow" --seed 7 \
    --slider sl_0123…:0.8 --slider ./smile.safetensors:-0.5
particle-slider-sampler merge anima-2b sl_aaa…:1 sl_bbb…:0.5 --output fox-smile.safetensors
particle-slider-sampler serve --port 8919     # JSON over HTTP
particle-slider-sampler mcp                   # stdio MCP server for agents
```

Every command prints JSON. A sample returns a `particle-slider-sample-result-v1`
receipt: output path and sha256, the resolved rack (each slider's content hash,
strength, alpha and final dose) and any merge receipt.

A slider reference is a platform id (`sl_…`, optionally `@artifact_id`), a
local file, or `sha256:<hex>` for a cached download, with an optional
`:strength` (default 1.0).

### MCP

```json
{"mcpServers": {"particle-sliders": {"command": "particle-slider-sampler", "args": ["mcp"]}}}
```

Tools: `list_samplers`, `describe_sampler`, `list_sliders`, `sample`,
`merge_sliders`, `unload`.

### ComfyUI

Install the core and your model's product package into ComfyUI's Python, then
copy `packages/particle-sliders-core/comfyui` into `custom_nodes`. Nodes:

- **Particle Slider** adds one slider at a strength to a rack.
- **Particle Slider Merge** writes the rack as one exact union file.
- **Particle Slider Apply** patches a ComfyUI `MODEL` (products with a
  `comfy_attach` hook).
- **Particle Slider Sample** renders through the product's own sampler, for
  models ComfyUI cannot host natively.

## The rules every surface shares

1. **Dose.** `effective_dose = strength × alpha`, with alpha read from each
   adapter's own metadata (`particle_sliders.calibration`). Strength 1.0 is the
   searched best. An adapter without `alpha_detail` serves at alpha 1.0 with an
   `UncalibratedWarning`.
2. **Rack.** Repeated sliders (same bytes) add their strengths; strength 0 is
   exactly the base model.
3. **Exact merge (default).** A merge is a lossless
   `particle-slider-native-union-v1` file holding the original adapters and
   their weights. Rendering it expands back to the same rack, each leaf with its
   own alpha, so a merge samples exactly like the rack it came from. It works
   for every adapter family, joint2 Anima included, with no fitted solver.
4. **Native merge.** Products whose runtime loads only one adapter declare
   `composition="merge"` and a native merge backend. Each leaf's alpha is
   applied to its weight before fitting, and the merged file serves at
   alpha 1.0. A product whose merge backend applies alpha itself (vibe
   `text_merge`) sets `merge_applies_alpha = True`, so alpha is applied once.
   Merge commands default to the model's first declared merge mode.

## Add a model

Implement `Sampler` in the model's product package and register it:

```python
from particle_sliders.sampling import Sampler, SamplerInfo

class MySampler(Sampler):
    info = SamplerInfo(model="my-model", name="My Model", modality="image",
                       outputs=("png",), options={"steps": {"type": "integer", "default": 8}},
                       comfyui="plugin", links={"code": "https://github.com/…"})

    def render(self, request, rack, output):
        # rack: tuple of RackLeaf(path, sha256, strength, alpha, calibrated, label); use leaf.dose
        ...write exactly one file at `output`...
        return {}  # extra receipt fields

    def validate_adapter(self, path, model):
        return {...native cohort identity...}  # exact unions refuse mixed cohorts
```

```toml
[project.entry-points."particle_sliders.samplers"]
my-model = "my_model_sliders.sampler:MySampler"
```

Construction must be cheap; load weights on the first `render`. Optional hooks:
`merge_provider()`, `adapter_companions(path)`, `comfy_attach(model, rack)`,
`unload()`, `health()`. `particle_sliders.sampling.testing.ToySampler` is a
complete CPU example.
