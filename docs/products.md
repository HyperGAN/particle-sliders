# Product repositories

Use the product's README for model installation, local weights, prompts, recipes,
training, rendering and supported slider strengths. Core supplies common
interfaces; the product decides which ones it implements and which source pins
it supports. Keep conflicting native dependencies in separate environments.

For the current training recipe and each model’s implementation and fit evidence, see the [fresh-training formulation inventory](inventory/anima-2b-v2.md).

Use the [shared `--vibe` instructions](vibe.md) when documenting a product’s route from matched teachers to a released RAW adapter and tuned strength.
Use the [saved workflow transitions](vibe.md#resume-from-saved-evidence) to
identify what the product can resume, from a judged treatment through verified
replay of the published adapter.

For multi-step generation, use the
[scheduled strength guide](strength-schedules.md) to qualify the product's
native denoising, generation-token or refinement stages. Find the exact API
or flag in the [product entry points](strength-schedules.md#product-entry-points). Check the product
guide for the schedule and RAW profile that have been measured together.

| Modality | Product | Where to test strength |
| --- | --- | --- |
| Image | [Anima](https://github.com/HyperGAN/anima-particle-sliders) | Denoising intervals. Use early for the measured Candlelit RAW256 profile. |
| Image | [Illustrious XL](https://github.com/HyperGAN/illustrious-xl-particle-sliders) | Native image denoising. The standalone phrase trainer uses the shared image Vibe workflow. |
| Image | [Nova Reality AM and Orange AM](https://github.com/HyperGAN/nova-particle-sliders) | Native flow intervals for each model. Orange AM V6 implements the shared image Vibe workflow. |
| Image | [Supra](https://github.com/HyperGAN/supra-particle-sliders) | Denoising intervals. |
| Image | [Krea2](https://github.com/HyperGAN/krea2-particle-sliders) | Denoising intervals. |
| Image/RGBA | [Ming](https://github.com/HyperGAN/ming-particle-sliders) | Native image or layer generation stage carrying the adapter. |
| Image | [Iris](https://github.com/HyperGAN/iris-particle-sliders) | Denoising intervals. |
| Image/RGBA | [Qwen Image](https://github.com/HyperGAN/qwen-image-particle-sliders) | Denoising intervals in the selected image or layer workflow. |
| Image | [Z-Image](https://github.com/HyperGAN/zimage-particle-sliders) | Denoising intervals. |
| Image | [P-H3 Image](https://github.com/HyperGAN/p-h3-image-particle-sliders) | Native image denoising intervals. |
| Image | [MiniMax H3 Image](https://github.com/HyperGAN/minimax-h3-image-particle-sliders) | Native PDD solver intervals. |
| Image | [MOSS](https://github.com/HyperGAN/moss-image-sliders) | Denoising intervals. |
| Image | [FLUX](https://github.com/HyperGAN/flux-particle-sliders) | Native packed flow intervals. |
| Image | [Klein](https://github.com/HyperGAN/klein-particle-sliders) | Native flow intervals. |
| Image | [Stable Diffusion](https://github.com/HyperGAN/sd-particle-sliders) | Retired scaffold without a native renderer. |
| Video/audio | [LTX 2.5](https://github.com/HyperGAN/ltx25-particle-sliders) | Joint native denoising intervals. Preserve current video/audio routing. |
| Video/audio | [MiniMax H3](https://github.com/HyperGAN/minimax-h3-particle-sliders) | Native audiovisual flow intervals. |
| Music | [Music3](https://github.com/HyperGAN/music3-particle-sliders) | Prefill and semantic audio frames before the original acoustic decoder. The music Vibe workflow judges finished audio and fits the native prefill response. |
| Music | [YuE2](https://github.com/HyperGAN/yue2-particle-sliders) | Causal music-generation positions where the adapter is attached. The music Vibe workflow fits on histories from the judged native audio pairs. |
| Speech | [Sophon](https://github.com/HyperGAN/sophon-particle-sliders) | Native speech generation stage carrying the slider. Check input-only controls at their native input site. |
| Speech | [VoxCPM2](https://github.com/HyperGAN/voxcpm2-particle-sliders) | Acoustic patch positions through native end-of-speech or the fixed patch limit. |
| Text | [Muse Glimmer 1.5 30B](https://github.com/HyperGAN/muse-glimmer-particle-sliders) | Greedy answer generation with the text Vibe plugin. Compare [uncued answers](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/research/RESULTS.md) at fixed strengths. |
| Text | [Glimmer](https://github.com/HyperGAN/glimmer-particle-sliders) | Causal language-generation positions. |
| Text | [Meta Glimmer](https://github.com/HyperGAN/meta-glimmer-particle-slider) | Causal language-generation positions. |
| Text | [Qwen3.5](https://github.com/HyperGAN/qwen35-particle-sliders) | Causal generation positions. |
| Text | [Qwen4-35B-A3B](https://github.com/HyperGAN/qwen4-particle-slider) | Native causal generation with the final text layer’s attention adapter. Uses the shared text Vibe workflow. Full-checkpoint GPU fitting and held-out quality remain unverified. |
| Text | [Ripple](https://github.com/HyperGAN/ripple-particle-sliders) | Causal generation positions. |
| Text | [Arete](https://github.com/HyperGAN/arete-particle-sliders) | Causal generation positions. |
| Text | [Tiny Aya](https://github.com/HyperGAN/tiny-aya-particle-sliders) | Causal generation positions. |
| Text | [Gemma 4](https://github.com/HyperGAN/gemma-4-particle-sliders) | Causal generation positions. |
| Text | [Inkling 2 Mini](https://github.com/HyperGAN/inkling-particle-slider) | Fixed refinement passes when the adapted component runs on multiple passes. |
| Text decisions | [GLiDE](https://github.com/HyperGAN/glide-particle-sliders) | Scalar for one-shot choice scoring. |

Meta Glimmer provides a separately maintained interface around Glimmer.
The MOSS and Meta Glimmer names
are exceptions to the usual `*-particle-sliders` naming pattern.

The [DeLoop Inkling experiment](https://github.com/HyperGAN/deloop-inkling-particle-slider) verifies three-step teacher to one-step distillation and a held-out strength sweep with a CPU toy model. Inkling 2 Mini is the declared native target.

A repository link is a route to its current documentation, not a claim of native
training or generation support. Check the product's capabilities and source
cohort before using a shared-core example. Historical integrations retained in
this repository are [reproduction material](history.md), not the usage entry point.
