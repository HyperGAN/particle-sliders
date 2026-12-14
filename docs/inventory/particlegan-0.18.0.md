# ParticleGAN 0.18.0 on `develop`

Use **ParticleGAN 0.18.0** and **`unified_v20`** for fresh paired fits. Install the product from its `develop` checkout in a clean environment. Each product specifies its own native dependencies. Keep the original environment for an existing training run.

[ParticleGAN release](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.18.0) · [PyPI wheel](https://pypi.org/project/particlegan/0.18.0/) · [Engine compatibility](../../packages/particle-sliders-core/COMPATIBILITY.md)

## What changed

The shared engine prepares the upstream critic for the real and generated responses together, clears the per-step state even on failure and uses the upstream generator backward pass with the optional particle prior. Products that supply their own loops, including Gemma 4, follow that same order. The generator architecture and the optimizer recipe are separate choices. The Joint2 architecture remains `particle-joint2-r16-v1`. Named BISPF and EMPF comparisons retain their own objectives.

| Component | Reviewed source |
| --- | --- |
| ParticleGAN | [v0.18.0](https://github.com/HyperGAN/ParticleGAN/commit/9d0ce9697bd0f67b844e6a60e60f5a118d3b3dc9) |
| HyperGAN | [Component and training APIs at `ea6e227f`](https://github.com/HyperGAN/HyperGAN/commit/ea6e227fbe63b26b0129390d2589ea6ab1316ee7) |
| Shared core | [0.18.0 at `9700a8ef`](https://github.com/HyperGAN/particle-sliders/tree/9700a8efb031fb0f52380578ab9a4ec8e9c1393a/packages/particle-sliders-core) |
| Vibe | [0.4.0 at `47a1aa4e`](https://github.com/HyperGAN/particle-sliders/tree/47a1aa4e13d781f34193daa7e833f49bc0087003/packages/particle-sliders-vibe) |

### HyperGAN 2.6.0 and ParticleGAN 0.18.1 update on 2026-12-14

Fresh `develop` installations use [core 0.18.1 at `9e3a8986`](https://github.com/HyperGAN/particle-sliders/tree/9e3a89867cf98109c0cc8e8ef7800449697bfdd9/packages/particle-sliders-core), [HyperGAN 2.6.0 at `872f00cf`](https://github.com/HyperGAN/HyperGAN/commit/872f00cf5535280c3eb54c18cd1ba1f2b01f1922) (identical source tree to tag [`v2.6.0`](https://github.com/HyperGAN/HyperGAN/releases/tag/v2.6.0)), and [ParticleGAN `v0.18.1`](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.18.1) ([`03ab6ad13`](https://github.com/HyperGAN/ParticleGAN/commit/03ab6ad137bbc519f9ebe3217d55690718a15888), wheel SHA-256 `6376c5f4698f4a7979edca83673beae8c64060eb024c1145489747b0e6128385`). The core's component API, `joint2` extra (`hypergan[train]`, requiring HNDL `>=0.19.1,<1` and ParticleGAN `>=0.18.1,<0.19`) and reporting sidecar all use HyperGAN `872f00cf`. Archived 0.18.0 RAW weights remain readable alongside 0.18.1 under `unified_v20`.

### Anima quality-first training on 2026-12-14

For fresh Anima runs using [accepted worker update goals](https://github.com/HyperGAN/HyperGAN/pull/516), install [core 8bacfe28](https://github.com/HyperGAN/particle-sliders/tree/8bacfe28b16e4d49e7ef513d513efd8b486c27bf/packages/particle-sliders-core) with [HyperGAN 22950606](https://github.com/HyperGAN/HyperGAN/commit/229506068cce72f02fdf284e753b8cb552acccfd). The core's component API, Joint2 training extra and reporting sidecar use the same HyperGAN revision. Its training extra requires HNDL 0.19.0 or later below 1.0. Keep the paired core and HyperGAN versions above for products still using that installation.

### HyperGAN update on 2026-12-11

The original source pins above include [FoldliteDB 0.6.0](https://github.com/HyperGAN/HyperGAN/pull/510). Use the Git revisions even where a published wheel has the same version. Core selects HyperGAN's `components` extra and validates the reporting sidecar against that source. For Anima Joint2, the [native training lock](https://github.com/HyperGAN/anima-particle-sliders/blob/8963abbdc5efd3dadb65f69d3b1d1c0c4f4440f5/configs/anima/requirements-joint.lock) selects `hypergan[train]`. The [runner](https://github.com/HyperGAN/particle-slider-runner/pull/12) can observe that session without installing the training stack in its controller.

Install each product in its own environment. If the product also depends on Anima, synchronize that dependency with the core pin. Illustrious and Nova both require the current Anima revision to avoid asking pip for two sources of core 0.18.0. Keep historical packages, HNDL study archives and release receipts on their recorded revisions.

The [wheel requirement](../../packages/particle-sliders-core/requirements-engine.txt) checks SHA-256 `6376c5f4698f4a7979edca83673beae8c64060eb024c1145489747b0e6128385` for ParticleGAN 0.18.1. For a standalone core check, run these commands from the repository root in a clean Python 3.11+ environment.

```sh
python -m pip install --no-deps --require-hashes -r packages/particle-sliders-core/requirements-engine.txt
python -m pip install './packages/particle-sliders-core[joint2,serialization]'
python -m pip check
python -c 'from importlib.metadata import version; from particle_sliders.joint2 import geometry; print(version("particlegan"), geometry()["preset"])'
```

The last command should print `0.18.1 unified_v20`. The core's `joint2` extra selects HyperGAN's `train` dependencies. HyperGAN's own `joint2` extra pins the earlier 0.17.0 control.

## Loading existing files

- **Resume a FULL checkpoint** with its recorded product, core, ParticleGAN sources and configuration. A newer training install changes the source signature. Keep the previous environment or start a fresh fit.
- **Load portable RAW weights** with a reader that supports their exact format. Joint2 readers can recognize 0.17.0 with `unified_v17`. Cycle28 readers also recognize 0.16.2 with `unified_v17`. The 0.18.0 and 0.18.1 stamps require `unified_v20`. Formats without a separate release field still need a complete known geometry.
- **Replay a source-bound export** with its recorded loader unless the product provides a verified migration. Base model, projection, shape and source checks still apply. See the [0.17.0 inventory](particlegan-0.17.0.md) for the previous environments.

## Verification by repository

The CPU counts describe the original Python 3.12 migration to ParticleGAN 0.18.0. The last column links the subsequent HyperGAN updates for the shared packages and 34 active products. Meta Glimmer is a historical integration. Current Glimmer training lives in `glimmer-particle-sliders`. The table counts tests across the listed product and its tested optional packages, excluding nested subtests and repeated runs of the same suite. Some checks require a separate installation, a checkpoint or a GPU. A skip in the default environment can still pass in another profile. These results establish software behavior on the tested inputs. They do not measure GPU capacity or model quality.

| Repository | Original CPU checks | ParticleGAN migration | HyperGAN update |
| --- | --- | --- | --- |
| [particle-sliders](https://github.com/HyperGAN/particle-sliders/tree/develop) | 1,134 core and 158 Vibe tests passed, 61 skipped | [#674](https://github.com/HyperGAN/particle-sliders/pull/674) | [#676](https://github.com/HyperGAN/particle-sliders/pull/676) |
| [ace-particle-sliders](https://github.com/HyperGAN/ace-particle-sliders/tree/develop) | 7 passed | [#2](https://github.com/HyperGAN/ace-particle-sliders/pull/2) | [#3](https://github.com/HyperGAN/ace-particle-sliders/pull/3) |
| [anima-particle-sliders](https://github.com/HyperGAN/anima-particle-sliders/tree/develop) | 248 passed | [#190](https://github.com/HyperGAN/anima-particle-sliders/pull/190) | [#191](https://github.com/HyperGAN/anima-particle-sliders/pull/191) |
| [arete-particle-sliders](https://github.com/HyperGAN/arete-particle-sliders/tree/develop) | 75 passed, 11 skipped | [#29](https://github.com/HyperGAN/arete-particle-sliders/pull/29) | [#30](https://github.com/HyperGAN/arete-particle-sliders/pull/30) |
| [deloop-inkling-particle-slider](https://github.com/HyperGAN/deloop-inkling-particle-slider/tree/develop) | 9 passed | [#7](https://github.com/HyperGAN/deloop-inkling-particle-slider/pull/7) | [#8](https://github.com/HyperGAN/deloop-inkling-particle-slider/pull/8) |
| [flux-particle-sliders](https://github.com/HyperGAN/flux-particle-sliders/tree/develop) | 108 passed | [#37](https://github.com/HyperGAN/flux-particle-sliders/pull/37) | [#38](https://github.com/HyperGAN/flux-particle-sliders/pull/38) |
| [gemma-4-particle-sliders](https://github.com/HyperGAN/gemma-4-particle-sliders/tree/develop) | 464 passed, 26 skipped | [#14](https://github.com/HyperGAN/gemma-4-particle-sliders/pull/14) · [#15](https://github.com/HyperGAN/gemma-4-particle-sliders/pull/15) | [#16](https://github.com/HyperGAN/gemma-4-particle-sliders/pull/16) |
| [glide-particle-sliders](https://github.com/HyperGAN/glide-particle-sliders/tree/develop) | 68 passed | [#29](https://github.com/HyperGAN/glide-particle-sliders/pull/29) · [#30](https://github.com/HyperGAN/glide-particle-sliders/pull/30) | [#31](https://github.com/HyperGAN/glide-particle-sliders/pull/31) |
| [glimmer-particle-sliders](https://github.com/HyperGAN/glimmer-particle-sliders/tree/develop) | 204 passed | [#37](https://github.com/HyperGAN/glimmer-particle-sliders/pull/37) | [#38](https://github.com/HyperGAN/glimmer-particle-sliders/pull/38) |
| [hermes-4.3-particle-slider](https://github.com/HyperGAN/hermes-4.3-particle-slider/tree/develop) | 6 passed | [#1](https://github.com/HyperGAN/hermes-4.3-particle-slider/pull/1) | [#2](https://github.com/HyperGAN/hermes-4.3-particle-slider/pull/2) |
| [illustrious-xl-particle-sliders](https://github.com/HyperGAN/illustrious-xl-particle-sliders/tree/develop) | 8 passed | [#15](https://github.com/HyperGAN/illustrious-xl-particle-sliders/pull/15) | [#16](https://github.com/HyperGAN/illustrious-xl-particle-sliders/pull/16) |
| [inkling-particle-slider](https://github.com/HyperGAN/inkling-particle-slider/tree/develop) | 29 passed, 3 skipped, 1 expected failure | [#21](https://github.com/HyperGAN/inkling-particle-slider/pull/21) | [#22](https://github.com/HyperGAN/inkling-particle-slider/pull/22) |
| [iris-particle-sliders](https://github.com/HyperGAN/iris-particle-sliders/tree/develop) | 247 passed, 7 skipped | [#36](https://github.com/HyperGAN/iris-particle-sliders/pull/36) | [#37](https://github.com/HyperGAN/iris-particle-sliders/pull/37) |
| [klein-particle-sliders](https://github.com/HyperGAN/klein-particle-sliders/tree/develop) | 68 passed | [#38](https://github.com/HyperGAN/klein-particle-sliders/pull/38) | [#39](https://github.com/HyperGAN/klein-particle-sliders/pull/39) |
| [krea2-particle-sliders](https://github.com/HyperGAN/krea2-particle-sliders/tree/develop) | 224 passed, 3 skipped | [#51](https://github.com/HyperGAN/krea2-particle-sliders/pull/51) · [#52](https://github.com/HyperGAN/krea2-particle-sliders/pull/52) · [#53](https://github.com/HyperGAN/krea2-particle-sliders/pull/53) | [#54](https://github.com/HyperGAN/krea2-particle-sliders/pull/54) |
| [ltx25-particle-sliders](https://github.com/HyperGAN/ltx25-particle-sliders/tree/develop) | 62 passed, 1 skipped | [#29](https://github.com/HyperGAN/ltx25-particle-sliders/pull/29) | [#30](https://github.com/HyperGAN/ltx25-particle-sliders/pull/30) |
| [meta-glimmer-particle-slider](https://github.com/HyperGAN/meta-glimmer-particle-slider/tree/develop) | 41 passed, 37 skipped | [#29](https://github.com/HyperGAN/meta-glimmer-particle-slider/pull/29) | Historical |
| [ming-particle-sliders](https://github.com/HyperGAN/ming-particle-sliders/tree/develop) | 168 passed, 47 skipped | [#39](https://github.com/HyperGAN/ming-particle-sliders/pull/39) · [#40](https://github.com/HyperGAN/ming-particle-sliders/pull/40) · [#41](https://github.com/HyperGAN/ming-particle-sliders/pull/41) | [#42](https://github.com/HyperGAN/ming-particle-sliders/pull/42) |
| [minimax-h3-image-particle-sliders](https://github.com/HyperGAN/minimax-h3-image-particle-sliders/tree/develop) | 68 passed | [#21](https://github.com/HyperGAN/minimax-h3-image-particle-sliders/pull/21) | [#22](https://github.com/HyperGAN/minimax-h3-image-particle-sliders/pull/22) |
| [minimax-h3-particle-sliders](https://github.com/HyperGAN/minimax-h3-particle-sliders/tree/develop) | 169 passed, 1 skipped | [#23](https://github.com/HyperGAN/minimax-h3-particle-sliders/pull/23) | [#24](https://github.com/HyperGAN/minimax-h3-particle-sliders/pull/24) |
| [moss-image-sliders](https://github.com/HyperGAN/moss-image-sliders/tree/develop) | 58 passed, 92 skipped | [#27](https://github.com/HyperGAN/moss-image-sliders/pull/27) | [#29](https://github.com/HyperGAN/moss-image-sliders/pull/29) |
| [music3-particle-sliders](https://github.com/HyperGAN/music3-particle-sliders/tree/develop) | 184 passed, 1 skipped | [#49](https://github.com/HyperGAN/music3-particle-sliders/pull/49) · [#50](https://github.com/HyperGAN/music3-particle-sliders/pull/50) · [#51](https://github.com/HyperGAN/music3-particle-sliders/pull/51) · [#52](https://github.com/HyperGAN/music3-particle-sliders/pull/52) | [#53](https://github.com/HyperGAN/music3-particle-sliders/pull/53) |
| [network-of-theseus-particle-sliders](https://github.com/HyperGAN/network-of-theseus-particle-sliders/tree/develop) | Ran all three Stage 1 comparison arms on the toy model | [#1](https://github.com/HyperGAN/network-of-theseus-particle-sliders/pull/1) | [#2](https://github.com/HyperGAN/network-of-theseus-particle-sliders/pull/2) |
| [nova-particle-sliders](https://github.com/HyperGAN/nova-particle-sliders/tree/develop) | 45 passed | [#19](https://github.com/HyperGAN/nova-particle-sliders/pull/19) | [#20](https://github.com/HyperGAN/nova-particle-sliders/pull/20) |
| [p-h3-image-particle-sliders](https://github.com/HyperGAN/p-h3-image-particle-sliders/tree/develop) | 51 passed | [#29](https://github.com/HyperGAN/p-h3-image-particle-sliders/pull/29) | [#30](https://github.com/HyperGAN/p-h3-image-particle-sliders/pull/30) |
| [qwen-image-particle-sliders](https://github.com/HyperGAN/qwen-image-particle-sliders/tree/develop) | 239 passed, 9 skipped | [#45](https://github.com/HyperGAN/qwen-image-particle-sliders/pull/45) · [#46](https://github.com/HyperGAN/qwen-image-particle-sliders/pull/46) | [#47](https://github.com/HyperGAN/qwen-image-particle-sliders/pull/47) |
| [qwen35-particle-sliders](https://github.com/HyperGAN/qwen35-particle-sliders/tree/develop) | 42 passed | [#19](https://github.com/HyperGAN/qwen35-particle-sliders/pull/19) | [#20](https://github.com/HyperGAN/qwen35-particle-sliders/pull/20) |
| [qwen4-particle-slider](https://github.com/HyperGAN/qwen4-particle-slider/tree/develop) | 32 passed, 1 skipped | [#15](https://github.com/HyperGAN/qwen4-particle-slider/pull/15) | [#16](https://github.com/HyperGAN/qwen4-particle-slider/pull/16) |
| [ripple-particle-sliders](https://github.com/HyperGAN/ripple-particle-sliders/tree/develop) | 80 passed, 7 skipped | [#19](https://github.com/HyperGAN/ripple-particle-sliders/pull/19) · [#20](https://github.com/HyperGAN/ripple-particle-sliders/pull/20) | [#21](https://github.com/HyperGAN/ripple-particle-sliders/pull/21) |
| [sd-particle-sliders](https://github.com/HyperGAN/sd-particle-sliders/tree/develop) | Checked core, engine sources, image penalty and steering imports | [#10](https://github.com/HyperGAN/sd-particle-sliders/pull/10) | [#11](https://github.com/HyperGAN/sd-particle-sliders/pull/11) |
| [sophon-particle-sliders](https://github.com/HyperGAN/sophon-particle-sliders/tree/develop) | 60 passed | [#25](https://github.com/HyperGAN/sophon-particle-sliders/pull/25) | [#26](https://github.com/HyperGAN/sophon-particle-sliders/pull/26) |
| [supra-particle-sliders](https://github.com/HyperGAN/supra-particle-sliders/tree/develop) | 156 passed, 20 skipped | [#50](https://github.com/HyperGAN/supra-particle-sliders/pull/50) · [#51](https://github.com/HyperGAN/supra-particle-sliders/pull/51) · [#52](https://github.com/HyperGAN/supra-particle-sliders/pull/52) | [#53](https://github.com/HyperGAN/supra-particle-sliders/pull/53) |
| [tiny-aya-particle-sliders](https://github.com/HyperGAN/tiny-aya-particle-sliders/tree/develop) | 106 passed | [#48](https://github.com/HyperGAN/tiny-aya-particle-sliders/pull/48) | [#50](https://github.com/HyperGAN/tiny-aya-particle-sliders/pull/50) |
| [voxcpm2-particle-sliders](https://github.com/HyperGAN/voxcpm2-particle-sliders/tree/develop) | 25 passed | [#38](https://github.com/HyperGAN/voxcpm2-particle-sliders/pull/38) | [#39](https://github.com/HyperGAN/voxcpm2-particle-sliders/pull/39) |
| [yue2-particle-sliders](https://github.com/HyperGAN/yue2-particle-sliders/tree/develop) | 124 passed, 8 skipped | [#49](https://github.com/HyperGAN/yue2-particle-sliders/pull/49) · [#50](https://github.com/HyperGAN/yue2-particle-sliders/pull/50) · [#51](https://github.com/HyperGAN/yue2-particle-sliders/pull/51) · [#52](https://github.com/HyperGAN/yue2-particle-sliders/pull/52) | [#53](https://github.com/HyperGAN/yue2-particle-sliders/pull/53) |
| [zimage-particle-sliders](https://github.com/HyperGAN/zimage-particle-sliders/tree/develop) | 134 passed, 5 skipped | [#38](https://github.com/HyperGAN/zimage-particle-sliders/pull/38) | [#39](https://github.com/HyperGAN/zimage-particle-sliders/pull/39) |

## Additional checks

- **Portable RAW inference.** The earlier product installations wrote ten adapters using reduced models. The updated readers reproduced the earlier outputs exactly without changing the files. Qwen Image covered one 0.16.2 cycle28 file, two 0.17.0 cycle28 files from different revisions and one 0.17.0 Joint2 file. Krea 2, Gemma 4 and Ming each covered both paired profiles from 0.17.0.
- **Training and resume.** In four Iris wheel configurations the final state of a five-step fit matched the result of two steps followed by a three-step FULL resume in a new process. The fits used a single software environment per comparison.
- **Installation.** Music3’s standard and Torch 2.13 candidate wheels had identical product files and nine matching entry points. Krea 2 rejected changed ParticleGAN code in the standard, scoped and HNDL paths. Several products also ran their steering and dose tests with the original pinned helper wheels.
- **Pretrained Music3 response.** On CPU, the updated Torch 2.13 installation ran all 36 frozen decoder blocks on the [reference input](https://github.com/HyperGAN/music3-particle-sliders/tree/develop/native-torch213). The final BF16 tensor matched the published SHA-256 digest. This check covers the frozen model on one input.
- **Archived MOSS checks.** Of the 92 MOSS skips in the main environment, 91 required the separate HNDL installation and passed there. The remaining skip covers an optional UI dependency.
- **Limits.** Inkling’s expected failure covers signed unions of adapter-owned Joint2 shared networks. Its individual slider tests run separately. SD and Network of Theseus used the targeted checks shown above.
