# Fresh-training formulation by model

Mikkel selected `anima-2b-v2` for fresh training on 2026-12-06, starting with Qwen, Inkling, Anima, MOSS, Krea and YuE2. This is a training recipe. Each model keeps its own base weights, response coordinates and checkpoint identity.

## Recipe

The generator attaches a routed rank-16 branch to each supported attention Q, K, V and output projection. All branches share one 256 × 4 particle bank. Each branch has router width 16, MLP width 96 and alpha 8. A zero-initialized up projection makes the initial adapter contribution zero. Alpha scales the branch by 8/16. The user’s dial strength is calibrated separately. [Reference generator](https://github.com/HyperGAN/anima-particle-sliders/blob/be538338b27cd9e384ccc078d7bf1fe03293fe08/lumen_studio/comparison.py) · [Anima projection sites and export format](https://github.com/HyperGAN/anima-particle-sliders/blob/be538338b27cd9e384ccc078d7bf1fe03293fe08/lumen_studio/particles.py)

The critic takes the target and neutral response together as its condition. At each native position, a single shared encoder scores the noisy candidate paired with the neutral and subtracts its score for the target paired with that same neutral. It averages over positions. The encoder has two width-128 GELU hidden layers and spectral normalization on all three linear layers. The stock `ConditionalParticleGAN` uses `unified_v17`, sigma 0.15 and response scale 1, with common noise on real and fake. Fresh training uses RAW weights and disables weight EMA. [Reference critic](https://github.com/HyperGAN/anima-particle-sliders/blob/be538338b27cd9e384ccc078d7bf1fe03293fe08/lumen_studio/comparison.py) · [Reference profile](https://github.com/HyperGAN/anima-particle-sliders/blob/be538338b27cd9e384ccc078d7bf1fe03293fe08/lumen_studio/paired_profile.py)

Native ports can reuse the shared generator, critic and stock game. The shared game validates the response and condition layouts and records the formulation, RAW/FULL state and noise law. The shared Vibe text trainer constructs the paired game on native attention layers. Each image or music product must also provide its own matching game constructor and native response mapping. [Shared core and reference-weight parity](https://github.com/HyperGAN/particle-sliders/pull/607) · [Vibe integration](https://github.com/HyperGAN/particle-sliders/pull/606) · [Vibe dependency pin](https://github.com/HyperGAN/particle-sliders/pull/610)

## Transfer evidence

Studio’s job admission change records the selected formulation for 15 ordinary enabled targets and preserves two named comparison controls. It requires the matching worker and product package when the job executes. [Studio admission and worker dispatch](https://github.com/255BITS/sliders.ntcai.xyz/pull/361)

The tables cover the 17 enabled Studio IDs, 17 staged IDs, and the native product paths listed below. Enabled means Studio lists the target. Staged means the catalog contains a disabled target whose standalone product can have its own training support. A source link in the implementation column identifies a fresh training entry point. A fit entry identifies the execution and data used. A matched-output result records what changing the slider did on held-out examples. A dash means this inventory has no linked evidence at that level. [Studio catalog at the scope revision](https://github.com/255BITS/sliders.ntcai.xyz/blob/c184a3f53d8cd84a54d1db321dc9cc4056e12f49/models.json) · [Native product guide](../products.md)

### First six model families

| Product and training route | Studio ID | Catalog | Implementation | Fresh fit | Held-out effect |
| --- | --- | --- | --- | --- | --- |
| [Qwen4 text](https://github.com/HyperGAN/qwen4-particle-slider) | `qwen-4-35b-a3b` | Enabled | [All ten indexed-attention layers’ Q/K/V/O, 40 sites](https://github.com/HyperGAN/qwen4-particle-slider/commit/408002e9e0f22a7db662101757fa882b3f5381c7) | [Two CPU updates on a reduced 40-layer Qwen4, FULL continuation and RAW replay](https://github.com/HyperGAN/qwen4-particle-slider/blob/408002e9e0f22a7db662101757fa882b3f5381c7/tests/test_vibe.py) | — |
| [Qwen3.5 text](https://github.com/HyperGAN/qwen35-particle-sliders) | `qwen-3.5` | Staged | — | — | — |
| [Qwen Image](https://github.com/HyperGAN/qwen-image-particle-sliders) | `qwen-image` | Staged | [All blocks’ Q/K/V/O and native spatial velocity on main](https://github.com/HyperGAN/qwen-image-particle-sliders/commit/c816ebacb0e67c0e2a6aae1b0d49670746264f76) | [Two CPU updates on reduced QwenImage21Transformer2DModel, FULL/RAW reload](https://github.com/HyperGAN/qwen-image-particle-sliders/blob/c816ebacb0e67c0e2a6aae1b0d49670746264f76/tests/test_cycle28.py) | — |
| [Inkling 2 Mini](https://github.com/HyperGAN/inkling-particle-slider) | `inkling-2-mini` | Enabled | [Native text Vibe and archived response identity](https://github.com/HyperGAN/inkling-particle-slider/pull/10) | — | — |
| [Anima Turbo, standard](https://github.com/HyperGAN/anima-particle-sliders) | `anima-2b` | Enabled | [Default on native main](https://github.com/HyperGAN/anima-particle-sliders/blob/6c8378d4740e77621d1525ec1370e143bd0939bc/lumen_studio/paired_profile.py) | [Two-update CPU fixture, resumed RAW equals the paired reference fixture](https://github.com/HyperGAN/anima-particle-sliders/blob/6c8378d4740e77621d1525ec1370e143bd0939bc/tests/test_default_training.py) | — |
| [Anima Turbo, paired reference](https://github.com/HyperGAN/anima-particle-sliders) | `anima-2b-v2` | Enabled | [Anima paired profile](https://github.com/HyperGAN/anima-particle-sliders/blob/be538338b27cd9e384ccc078d7bf1fe03293fe08/lumen_studio/paired_profile.py) | [448 Studio updates, RAW `4ffeca3e`](https://github.com/HyperGAN/particle-sliders/blob/e66c42b305cf86e3a6325bd4dce93d65e8da91dc/docs/formulation-leaderboard/anima-real-prismatic-scalar-rate-comparison.json) | [Prismatic motion echoes](https://github.com/HyperGAN/particle-sliders/blob/e66c42b305cf86e3a6325bd4dce93d65e8da91dc/docs/formulation-leaderboard/anima-prismatic-motion-echoes-blind-effect-reading.json) |
| [Anima non-Turbo](https://github.com/HyperGAN/anima-particle-sliders) | `anima-2b-non-turbo` | Enabled | [Default on native main](https://github.com/HyperGAN/anima-particle-sliders/blob/6c8378d4740e77621d1525ec1370e143bd0939bc/research/vibe-regime/regime.py) | — | — |
| [MOSS Image](https://github.com/HyperGAN/moss-image-sliders) | `moss-image` | Enabled | [Denoiser Q/K/V/O and paired BCHW velocity](https://github.com/HyperGAN/moss-image-sliders/pull/20) | [Two CPU updates on a tiny MOSS transformer, exact FULL and signed RAW replay](https://github.com/HyperGAN/moss-image-sliders/blob/30d09e16cb20519275b51e424300edb04659bc0a/tests/test_paired.py) | — |
| [Krea2](https://github.com/HyperGAN/krea2-particle-sliders) | `krea-2` | Enabled | — | — | — |
| [YuE2 3B](https://github.com/HyperGAN/yue2-particle-sliders) | `yue2-3b` | Enabled | [All 28 layers’ Q/K/V/O, last-token AR response](https://github.com/HyperGAN/yue2-particle-sliders/pull/38) · [Vibe](https://github.com/HyperGAN/yue2-particle-sliders/pull/39) | [Two CPU updates on a small YuE2 AR, exact FULL resume and RAW replay](https://github.com/HyperGAN/yue2-particle-sliders/blob/b701699ebbb470efa9015e5e6eebe73789eaae6a/tests/test_anima_v2.py) | — |

Studio trained the Prismatic reference with batch 2, seed 1, G learning rate 0.00075, D learning rate 0.009 and particle-bank learning rate 0.03. On Prismatic, the paired reference gained 54.50 effect points across 24 scenes at its calibrated strength of 2.09375. A reader who did not know which recipe produced each triplet saw clear cyan-and-magenta trails on one of 16 untouched confirmation scenes. The 4× caption challenger led the reference by 2.25 points, with a paired interval of −11.17 to +16.75. Studio marked the reference’s overall qualification unmeasured. [Native gains and qualification](https://github.com/HyperGAN/particle-sliders/blob/e66c42b305cf86e3a6325bd4dce93d65e8da91dc/docs/formulation-leaderboard/anima-real-prismatic-scalar-rate-comparison.json) · [Image readings](https://github.com/HyperGAN/particle-sliders/blob/e66c42b305cf86e3a6325bd4dce93d65e8da91dc/docs/formulation-leaderboard/anima-prismatic-motion-echoes-blind-effect-reading.json)

Qwen4 exposes 10 indexed-attention blocks in a 40-layer decoder. The new Qwen4 adapter binds their 40 projections and scores the last-token hidden vector. YuE2 and Music3 also use one native response vector per training row. Image models with native grids supply multiple positions per row. [Qwen4 placement](https://github.com/HyperGAN/qwen4-particle-slider/blob/408002e9e0f22a7db662101757fa882b3f5381c7/README.md) · [YuE2 response](https://github.com/HyperGAN/yue2-particle-sliders/pull/38) · [Music3 response](https://github.com/HyperGAN/music3-particle-sliders/pull/40)

On the full MOSS checkpoint at `fc5de0d5`, the previous Afterimage adapter reopened on CPU and reproduced its OFF path exactly. All 168 new projection sites initialized to zero edit. [MOSS pretrained compatibility check](https://github.com/HyperGAN/moss-image-sliders/pull/20)

### Other enabled Studio trainers

| Product and training route | Studio ID | Catalog | Implementation | Fresh fit | Held-out effect |
| --- | --- | --- | --- | --- | --- |
| [SDXL 1.0](https://github.com/HyperGAN/particle-sliders) | `sdxl-1.0` | Enabled | [Studio U-Net Q/K/V/O and native epsilon](https://github.com/255BITS/sliders.ntcai.xyz/pull/358) | [Two CPU fixture updates, FULL and RAW reload](https://github.com/255BITS/sliders.ntcai.xyz/blob/15c730e438fe6eb7a37b000c4fe73c21ca5a6868/tests/test_native_paired_sdxl.py) | — |
| [Illustrious XL, Studio](https://github.com/HyperGAN/particle-sliders) | `illustrious-xl` | Enabled | [Same Studio U-Net route as SDXL](https://github.com/255BITS/sliders.ntcai.xyz/pull/358) | — | — |
| [Pony XL](https://github.com/HyperGAN/particle-sliders) | `pony-xl` | Enabled | [Same Studio U-Net route as SDXL](https://github.com/255BITS/sliders.ntcai.xyz/pull/358) | — | — |
| [MiniMax H3 Image](https://github.com/HyperGAN/minimax-h3-image-particle-sliders) | `h3-image` | Enabled | [Studio native PDD and 208 FP4 targets](https://github.com/255BITS/sliders.ntcai.xyz/pull/358) | — | — |
| [MiniMax Music 3](https://github.com/HyperGAN/music3-particle-sliders) | `minimax-music3` | Enabled | [All 36 layers’ Q/K/V/O, audio-start response](https://github.com/HyperGAN/music3-particle-sliders/pull/40) · [Vibe](https://github.com/HyperGAN/music3-particle-sliders/pull/41) | [Two CPU updates on a small Qwen3 LM, exact FULL resume and RAW replay](https://github.com/HyperGAN/music3-particle-sliders/blob/6d370ee402f891530e41e4113ad1bcbd3db7722f/tests/test_anima_v2.py) | — |
| [Glimmer](https://github.com/HyperGAN/glimmer-particle-sliders) | `glimmer-30b` | Enabled | [Vibe integration](https://github.com/HyperGAN/glimmer-particle-sliders/pull/29) | [Two CPU updates on a small randomly initialized native decoder, exact RAW replay](https://github.com/HyperGAN/glimmer-particle-sliders/blob/18802b3cd370c55812c07324303b0b8bca064ad6/vibe/tests/test_paired_training.py) | — |
| [Tiny Aya](https://github.com/HyperGAN/tiny-aya-particle-sliders) | `tiny-aya` | Enabled | [Vibe integration](https://github.com/HyperGAN/tiny-aya-particle-sliders/pull/40) | [Two CPU updates on a small randomly initialized native decoder, exact RAW replay](https://github.com/HyperGAN/tiny-aya-particle-sliders/blob/cee5acac608636dffa11f47b7eb2fdaf4fd2621e/vibe/tests/test_paired_training.py) | — |

### Staged Studio targets with native product entries

| Product and training route | Studio ID | Catalog | Implementation | Fresh fit | Held-out effect |
| --- | --- | --- | --- | --- | --- |
| [P-H3 Image](https://github.com/HyperGAN/p-h3-image-particle-sliders) | `p-h3-image` | Staged | — | — | — |
| [MiniMax H3 audiovisual](https://github.com/HyperGAN/minimax-h3-particle-sliders) | `minimax-h3` | Staged | [Staged native BF16 entry refuses a fresh wide-vector fit before model loading](https://github.com/HyperGAN/minimax-h3-particle-sliders/blob/c7af8d696a3e9fd3683f3b6efb614aad5544b697/native/src/minimax_h3_native/contracts.py) | — | — |
| [Supra](https://github.com/HyperGAN/supra-particle-sliders) | `supra-2` | Staged | — | — | — |
| [Ming Image](https://github.com/HyperGAN/ming-particle-sliders) | `ming-image` | Staged | — | — | — |
| [Iris Image](https://github.com/HyperGAN/iris-particle-sliders) | `iris-image` | Staged | — | — | — |
| [Z-Image Turbo](https://github.com/HyperGAN/zimage-particle-sliders) | `z-image-turbo` | Staged | — | — | — |
| [FLUX.1](https://github.com/HyperGAN/flux-particle-sliders) | `flux-1-dev` | Staged | — | — | — |
| [FLUX.2 Klein](https://github.com/HyperGAN/klein-particle-sliders) | `flux-2-klein` | Staged | — | — | — |
| [LTX 2.5](https://github.com/HyperGAN/ltx25-particle-sliders) | `ltx-2.5` | Staged | — | — | — |
| [Meta Glimmer](https://github.com/HyperGAN/meta-glimmer-particle-slider) | `meta-glimmer-30b` | Staged | [Historical route pins the Glimmer Vibe worker](https://github.com/HyperGAN/meta-glimmer-particle-slider/pull/25) | — | — |
| [GLiDE](https://github.com/HyperGAN/glide-particle-sliders) | `glide-llm` | Staged | [One native decision readout, one scoring position](https://github.com/HyperGAN/glide-particle-sliders/pull/21) | [Two CPU fixture updates, changed decision vector, exact RAW reload](https://github.com/HyperGAN/glide-particle-sliders/blob/b51d0292d0de4fcb858925d46c63808058bf6382/tests/test_binding.py) | — |
| [Arete](https://github.com/HyperGAN/arete-particle-sliders) | `arete-llm` | Staged | — | — | — |
| [Ripple](https://github.com/HyperGAN/ripple-particle-sliders) | `ripple-llm` | Staged | — | — | — |
| [Sophon](https://github.com/HyperGAN/sophon-particle-sliders) | `sophon-v1` | Staged | — | — | — |
| [VoxCPM2](https://github.com/HyperGAN/voxcpm2-particle-sliders) | `voxcpm-2` | Staged | — | — | — |

Qwen3.5 and Qwen Image appear under the first six families. The Meta Glimmer distribution directs fresh training to Glimmer. The original Meta interface remains part of the historical count. [Meta Glimmer manifest](https://github.com/HyperGAN/meta-glimmer-particle-slider/blob/a01e0c7dbb926e832c598b0fec37e1c322341f61/pyproject.toml)

The November 27 workspace inventory names FLUX.1 schnell for the standalone FLUX project. Studio retains the ID `flux-1-dev`. A checkpoint receipt must identify the specific base used.

### Additional native training paths

| Product and route | Implementation | Fresh fit | Held-out effect |
| --- | --- | --- | --- |
| [Illustrious XL, standalone phrase trainer](https://github.com/HyperGAN/illustrious-xl-particle-sliders) | [All native U-Net attention projections](https://github.com/HyperGAN/illustrious-xl-particle-sliders/pull/6) | [Two-update CPU fixture, strict RAW load and continuation](https://github.com/HyperGAN/illustrious-xl-particle-sliders/blob/d6efcf1b405ced80860970dcdc6185491ff62b46/tests/test_training.py) | — |
| [Nova Reality AM](https://github.com/HyperGAN/nova-particle-sliders) | [Reality v3 Vibe default on main](https://github.com/HyperGAN/nova-particle-sliders/blob/c9856656c55c0d414ea74e463e995bf123d22796/src/nova_sliders/vibe.py) | [Shared Tiny Nova fixture, two CPU updates, exact FULL and RAW replay](https://github.com/HyperGAN/nova-particle-sliders/blob/c9856656c55c0d414ea74e463e995bf123d22796/tests/test_paired.py) | — |
| [Nova Orange AM](https://github.com/HyperGAN/nova-particle-sliders) | [Orange v6 Vibe default on main](https://github.com/HyperGAN/nova-particle-sliders/blob/c9856656c55c0d414ea74e463e995bf123d22796/src/nova_sliders/vibe.py) | [Same Tiny Nova fixture, separate Orange route assertion](https://github.com/HyperGAN/nova-particle-sliders/blob/c9856656c55c0d414ea74e463e995bf123d22796/tests/test_paired.py) | — |
| [Gemma 4](https://github.com/HyperGAN/gemma-4-particle-sliders) | — | — | — |

### Controls, infrastructure and prior inventory

Studio’s two remaining enabled IDs are named comparison controls. `anima-2b-gmix` selects the gmix baseline. `anima-2b-paired-candidate` selects an explicit challenger recipe. Existing RAW or FULL files identify the profile that created them. [Studio target routing](https://github.com/255BITS/sliders.ntcai.xyz/blob/c184a3f53d8cd84a54d1db321dc9cc4056e12f49/src/worker/anima.rs)

The November 27 workspace roster counted 28 trainable interfaces on 27 base models, two infrastructure projects, one retired Stable Diffusion scaffold and three deleted repositories. Its two Glimmer interfaces share a base model. The Studio catalog also includes Qwen4 text and the SDXL and Pony trainers. The native product guide includes Gemma 4 and describes DeLoop Inkling separately as a three-step-to-one-step CPU distillation experiment. [Product guide](../products.md) · [Historical memory inventory](../memory-requirements.md)

The infrastructure projects are `particle-sliders` and `particle-slider-runner`. The retired records are `sd-particle-sliders`, `cascade-particle-sliders`, `tinyqwen-particle-sliders` and `Fibo-particle-slider`. Studio’s SDXL-family training entry points live in shared core. The historical inventories retain the recipes and evidence for their original checkpoints.
