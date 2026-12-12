# ParticleGAN 0.17.0 load verification

This page records the 0.17.0 rollout. For fresh fits on `develop`, see the [ParticleGAN 0.18.0 installation and verification guide](particlegan-0.18.0.md).

Use the corresponding product revision for ParticleGAN 0.17.0. The published wheel SHA-256 is `5d52129818c3ebca9a89b74721da794176b29aa06a7e7e54dfe605c969b8924d`. ParticleGAN's library default is `unified_v19`. The paired slider routes explicitly request their established `unified_v17` recipe, and named comparison routes keep their recorded profiles. [PyPI wheel](https://pypi.org/project/particlegan/0.17.0/) · [Release source](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.17.0)

At the time of these checks, product installations used shared core `123a1c9f7d37f85d3098b4735a225f8c3a0e6a26` and, where needed, Vibe `c26049ec4531f12ab84e59520372dac684d16800`. The separate develop line used core `45eeee0af5ca6ada81558f6a6b21cec8e2f7a722` and Vibe `113ee7aa62834071e30c79cca23d53a1772e003c`. Both dependency closures were checked against the published wheel. [Shared main](https://github.com/HyperGAN/particle-sliders/pull/655) · [Shared develop](https://github.com/HyperGAN/particle-sliders/pull/654)

For a source-bound FULL checkpoint, reinstall the environment identified by its original source lock. Compatible portable RAW formats continue to load from their original metadata. The December 6 rollout records the software and files observed on that date. [Historical rollout receipt](studio-demo-cycle28-rollout-2026-12-06.json)

## Studio

The catalog covers 17 enabled and 17 staged targets. The Studio preflight checked eight configured paired workers and four attached text interpreters against the published 0.17.0 wheel in isolated processes. All five Anima entries passed their joint or comparison source checks and reopened RAW from step-zero CPU fixtures. The running demo still uses its previous worker configuration. [Studio develop](https://github.com/255BITS/sliders.ntcai.xyz/pull/417) · [Studio main](https://github.com/255BITS/sliders.ntcai.xyz/pull/418) · [Curated branch](https://github.com/255BITS/sliders.ntcai.xyz/pull/416)

YuE2 rendered a short MP3 from an adapter reopened through Studio. The Anima rack loader reproduced the adapter response of three archived Turbo RAW exports on all 224 projections. Fourteen archived adapters across text, image and audio were decoded with finite tensors in the 0.17.0 environment. [YuE2 native worker](https://github.com/HyperGAN/yue2-particle-sliders/pull/41) · [Anima archive replay](https://github.com/HyperGAN/anima-particle-sliders/pull/179)

## Native products

The verification column describes the strongest load or replay check recorded for each migrated route. Reduced fixtures use the native model class or adapter path with smaller weights. Pretrained checks identify where the original weights were opened.

| Product | Verification | Migration |
| --- | --- | --- |
| Anima | Zero-update FULL and RAW reopen for native field, joint and Cycle 28. Published Bad Intent RAW ran all 224 Comfy branches. | [#179](https://github.com/HyperGAN/anima-particle-sliders/pull/179) |
| Arete | Reduced native FULL and signed RAW replay at zero updates | [#23](https://github.com/HyperGAN/arete-particle-sliders/pull/23) |
| FLUX.1 | Reduced native FULL and RAW replay, including three slider strengths | [#30](https://github.com/HyperGAN/flux-particle-sliders/pull/30) |
| Gemma 4 | Reduced native FULL and signed RAW replay at zero updates | [#8](https://github.com/HyperGAN/gemma-4-particle-sliders/pull/8) |
| GLiDE | Pretrained response and RAW replay at zero updates. Both paired and archive CI passed. | [#23](https://github.com/HyperGAN/glide-particle-sliders/pull/23) |
| Glimmer | Reduced native forward and signed RAW replay, including archived RAW | [#31](https://github.com/HyperGAN/glimmer-particle-sliders/pull/31) · [#32](https://github.com/HyperGAN/glimmer-particle-sliders/pull/32) |
| Illustrious XL standalone | Pretrained CUDA load and denoise, paired game construction and RAW/merge fixture | [#7](https://github.com/HyperGAN/illustrious-xl-particle-sliders/pull/7) |
| Inkling 2 Mini | Product load fixtures, optional merge install and Studio text API preflight | [#14](https://github.com/HyperGAN/inkling-particle-slider/pull/14) · [#15](https://github.com/HyperGAN/inkling-particle-slider/pull/15) |
| Iris | Reduced native FULL and registry RAW reopen at zero updates. Archived HNDL installation also passed. | [#29](https://github.com/HyperGAN/iris-particle-sliders/pull/29) · [#30](https://github.com/HyperGAN/iris-particle-sliders/pull/30) |
| Krea2 | Exact core source closure and reduced native FULL/RAW replay | [#43](https://github.com/HyperGAN/krea2-particle-sliders/pull/43) |
| Klein | Reduced native FULL and RAW replay, including three slider strengths | [#31](https://github.com/HyperGAN/klein-particle-sliders/pull/31) |
| LTX 2.5 | Reduced native FULL and RAW replay, including three slider strengths | [#22](https://github.com/HyperGAN/ltx25-particle-sliders/pull/22) |
| Meta Glimmer | Reduced native forward and RAW replay through the migrated Glimmer worker | [#26](https://github.com/HyperGAN/meta-glimmer-particle-slider/pull/26) |
| MiniMax H3 Image | Standalone installation, source planner and projection/merge fixtures | [#17](https://github.com/HyperGAN/minimax-h3-image-particle-sliders/pull/17) |
| MiniMax H3 audiovisual | Reduced native RAW replay and both provider geometry source admissions | [#18](https://github.com/HyperGAN/minimax-h3-particle-sliders/pull/18) |
| MiniMax Music 3 | Pretrained frozen 36-layer CUDA load and native prefill. Reduced native RAW replay also passed. | [#43](https://github.com/HyperGAN/music3-particle-sliders/pull/43) |
| Ming | Reduced native FULL reopen and RAW replay through the product CLI | [#33](https://github.com/HyperGAN/ming-particle-sliders/pull/33) |
| MOSS Image | Paired game opens at step zero. Current and archived RAW load. | [#22](https://github.com/HyperGAN/moss-image-sliders/pull/22) |
| Nova Reality AM and Orange AM | Both pretrained checkpoints loaded all 40 blocks and rendered at 512 × 512 on CUDA | [#11](https://github.com/HyperGAN/nova-particle-sliders/pull/11) |
| P-H3 Image | Reduced native FULL reopen and RAW forward at zero updates | [#23](https://github.com/HyperGAN/p-h3-image-particle-sliders/pull/23) |
| Qwen Image | Reduced native RAW replay through the product CLI and signed RAW merge | [#38](https://github.com/HyperGAN/qwen-image-particle-sliders/pull/38) |
| Qwen3.5 | Native RAW load and replay, including the reviewed 0.16.2 source | [#13](https://github.com/HyperGAN/qwen35-particle-sliders/pull/13) |
| Qwen4 | Product bind and RAW replay for 0.16.0, 0.16.2 and 0.17.0. Studio text API preflight passed. | [#9](https://github.com/HyperGAN/qwen4-particle-slider/pull/9) |
| Ripple | Reduced native FULL and signed RAW replay at zero updates | [#14](https://github.com/HyperGAN/ripple-particle-sliders/pull/14) |
| Sophon | Reduced native FULL and signed RAW replay at zero updates | [#19](https://github.com/HyperGAN/sophon-particle-sliders/pull/19) |
| Supra | Reduced native FULL and registry RAW reopen at zero updates | [#44](https://github.com/HyperGAN/supra-particle-sliders/pull/44) |
| Tiny Aya | Reduced native forward and signed RAW replay, including archived RAW | [#42](https://github.com/HyperGAN/tiny-aya-particle-sliders/pull/42) · [#43](https://github.com/HyperGAN/tiny-aya-particle-sliders/pull/43) |
| VoxCPM2 | Pretrained model and AudioVAE opened on CPU. All 192 sites attached and rendered a 48 kHz waveform. The native CLI replayed a fixture RAW exactly. | [#32](https://github.com/HyperGAN/voxcpm2-particle-sliders/pull/32) |
| YuE2 3B | Pretrained CUDA load at 112 attention sites, exact zero-update RAW replay and an MP3 through the Studio waveform worker | [#41](https://github.com/HyperGAN/yue2-particle-sliders/pull/41) |
| Z-Image | Reduced native FULL and registry RAW reopen at zero updates | [#30](https://github.com/HyperGAN/zimage-particle-sliders/pull/30) |

The remote runner loads the execution plugin and passes each native job to its configured product environment. Its CLI discovery and 66 runner tests passed alongside the new shared core. The separate DeLoop experiment uses PyTorch directly and lists ParticleGAN 0.17.0 as its planned native dependency. [Runner](https://github.com/HyperGAN/particle-slider-runner) · [DeLoop plan](https://github.com/HyperGAN/deloop-inkling-particle-slider/pull/5)
