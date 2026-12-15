# ParticleGAN 0.18.1 for new paired fits

Use **ParticleGAN 0.18.1** with **`unified_v20`**. Start with the product's installation instructions and a clean environment. Check the [product revisions](#product-revisions) below if your checkout still requests 0.18.0. For an existing training run, keep its original environment.

The [upstream patch](https://github.com/HyperGAN/ParticleGAN/blob/03ab6ad137bbc519f9ebe3217d55690718a15888/CHANGELOG.md) reuses critic evaluations for high-dimensional penalties, expands CUDA BF16 support for transformer and wide linear layers, and avoids unnecessary work in attention and layer normalization. The preset stays the same. The precision and order of floating-point operations can change.

## Verify the shared engine

Run these commands from the repository root in a clean Python 3.11+ environment with a suitable PyTorch 2.13–2.x build. The [hash requirement](../../packages/particle-sliders-core/requirements-engine.txt) selects the [0.18.1 wheel](https://pypi.org/project/particlegan/0.18.1/) before installing the training extras.

```sh
python -m pip install --no-deps --require-hashes -r packages/particle-sliders-core/requirements-engine.txt
python -m pip install 'particle-sliders-core[joint2,serialization] @ git+https://github.com/HyperGAN/particle-sliders.git@9e3a89867cf98109c0cc8e8ef7800449697bfdd9#subdirectory=packages/particle-sliders-core'
python -m pip check
python -c 'from importlib.metadata import version; from particle_sliders.joint2 import geometry; print(version("particlegan"), geometry()["preset"])'
```

Expect `0.18.1 unified_v20`. Use the product's own lock for native or archived HNDL profiles. Core's `joint2` extra installs `hypergan[train]`, which requires HNDL `>=0.19.1,<1`. Keep older HNDL profiles in separate environments.

| Component | Tested source | Availability |
| --- | --- | --- |
| [ParticleGAN 0.18.1](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.18.1) | [`03ab6ad1`](https://github.com/HyperGAN/ParticleGAN/commit/03ab6ad137bbc519f9ebe3217d55690718a15888) · wheel SHA-256 `6376c5f4698f4a7979edca83673beae8c64060eb024c1145489747b0e6128385` | Published wheel |
| HyperGAN 2.6.0 | [`872f00cf`](https://github.com/HyperGAN/HyperGAN/commit/872f00cf5535280c3eb54c18cd1ba1f2b01f1922) | Same source tree as [v2.6.0](https://github.com/HyperGAN/HyperGAN/releases/tag/v2.6.0) |
| Shared core 0.18.1 | [`9e3a8986`](https://github.com/HyperGAN/particle-sliders/tree/9e3a89867cf98109c0cc8e8ef7800449697bfdd9/packages/particle-sliders-core) | On `develop` · install from Git |
| Vibe 0.4.0 | [`173af95a`](https://github.com/HyperGAN/particle-sliders/tree/173af95a179139a791229c451ffcbcc7a5fff4aa/packages/particle-sliders-vibe) | On `develop` · install from Git |

## Open an existing file

- **FULL checkpoint** — Resume with the original product, core, engine and configuration. A matching preset alone does not establish resume compatibility.
- **Portable RAW weights** — Use the product's reader. Valid v20 exports can carry either 0.18.0 or 0.18.1. Earlier v17 formats still require their recorded version and geometry. See [engine compatibility](../../packages/particle-sliders-core/COMPATIBILITY.md).
- **Source-bound exports** — Keep the recorded loader and source revision unless the product documents a migration. Preserve the original hashes. The [0.18.0 inventory](particlegan-0.18.0.md) records the previous installation and its checks.

## Product revisions

The table records the 34 products, Runner and Meta Glimmer as checked on 2026-12-15 17:02 UTC. **Pending** means the PR was open. Use only the linked commit to reproduce that test. For the current status, open the PR. **Merged** means the change reached `develop`. Package publication and deployment are separate steps.

For a fresh Anima fit, use the [Joint2 lock](https://github.com/HyperGAN/anima-particle-sliders/blob/138b3ca3b226085a69145e8c5ea33e089d7aa397/configs/anima/requirements-joint.lock) with core `9e3a8986` and HyperGAN `872f00cf`. The Illustrious and Nova changes use that same Anima commit to keep the core pins consistent. Runner covers the controller. Meta Glimmer points current installations at Glimmer and leaves the historical package intact.

| Product or integration | Tested commit | Status at verification |
| --- | --- | --- |
| [ace-particle-sliders #22](https://github.com/HyperGAN/ace-particle-sliders/pull/22) | [`c9ccb36c`](https://github.com/HyperGAN/ace-particle-sliders/commit/c9ccb36ce1675b494cc6746ae188acb39833ad4b) | Pending |
| [anima-particle-sliders #204](https://github.com/HyperGAN/anima-particle-sliders/pull/204) | [`138b3ca3`](https://github.com/HyperGAN/anima-particle-sliders/commit/138b3ca3b226085a69145e8c5ea33e089d7aa397) | Merged |
| [arete-particle-sliders #31](https://github.com/HyperGAN/arete-particle-sliders/pull/31) | [`5ca9b378`](https://github.com/HyperGAN/arete-particle-sliders/commit/5ca9b378dbaab8f12a17bce9fc51ef534599cb8f) | Pending |
| [deloop-inkling-particle-slider #9](https://github.com/HyperGAN/deloop-inkling-particle-slider/pull/9) | [`9d9ff66d`](https://github.com/HyperGAN/deloop-inkling-particle-slider/commit/9d9ff66d479957cc0f4c53f387570d0789c6ff25) | Pending |
| [flux-particle-sliders #39](https://github.com/HyperGAN/flux-particle-sliders/pull/39) | [`a609bcf7`](https://github.com/HyperGAN/flux-particle-sliders/commit/a609bcf77b2c8c4a76827414c62861b07163c51d) | Pending |
| [gemma-4-particle-sliders #17](https://github.com/HyperGAN/gemma-4-particle-sliders/pull/17) | [`50dfde31`](https://github.com/HyperGAN/gemma-4-particle-sliders/commit/50dfde310ae44c37316f4307ea8b54e29b1646e7) | Pending |
| [glide-particle-sliders #34](https://github.com/HyperGAN/glide-particle-sliders/pull/34) | [`b31bea04`](https://github.com/HyperGAN/glide-particle-sliders/commit/b31bea04399240ef8b3a713e7dcf826f8b3aca9b) | Pending |
| [glimmer-particle-sliders #44](https://github.com/HyperGAN/glimmer-particle-sliders/pull/44) | [`1432eb72`](https://github.com/HyperGAN/glimmer-particle-sliders/commit/1432eb72e06b422dd1b25530858dc3d5b0f78737) | Pending |
| [hermes-4.3-particle-slider #3](https://github.com/HyperGAN/hermes-4.3-particle-slider/pull/3) | [`6d822299`](https://github.com/HyperGAN/hermes-4.3-particle-slider/commit/6d82229958111d52f86367b0ee0c9142df318a6b) | Pending |
| [illustrious-xl-particle-sliders #18](https://github.com/HyperGAN/illustrious-xl-particle-sliders/pull/18) | [`dbf6c700`](https://github.com/HyperGAN/illustrious-xl-particle-sliders/commit/dbf6c7002c4c576b32a9a4ed92ada7aa2aaa28ad) | Pending |
| [inkling-particle-slider #28](https://github.com/HyperGAN/inkling-particle-slider/pull/28) | [`2757db1f`](https://github.com/HyperGAN/inkling-particle-slider/commit/2757db1f8ec0d3607ebd60638c39fcf99f6a5229) | Pending |
| [iris-particle-sliders #38](https://github.com/HyperGAN/iris-particle-sliders/pull/38) | [`f3e0665c`](https://github.com/HyperGAN/iris-particle-sliders/commit/f3e0665cfd33bf6132078ea272bb170d1af88213) | Pending |
| [klein-particle-sliders #42](https://github.com/HyperGAN/klein-particle-sliders/pull/42) | [`56133169`](https://github.com/HyperGAN/klein-particle-sliders/commit/5613316951c429f0cccee419c7ae19fb3fbf35e5) | Pending |
| [krea2-particle-sliders #58](https://github.com/HyperGAN/krea2-particle-sliders/pull/58) | [`132cc25d`](https://github.com/HyperGAN/krea2-particle-sliders/commit/132cc25ded47ded8e6c46f4ebaec857415a05d02) | Pending |
| [ltx25-particle-sliders #31](https://github.com/HyperGAN/ltx25-particle-sliders/pull/31) | [`eae18b3d`](https://github.com/HyperGAN/ltx25-particle-sliders/commit/eae18b3d6504e6a80c5633c82a12293f57d97ba5) | Pending |
| [meta-glimmer-particle-slider #30](https://github.com/HyperGAN/meta-glimmer-particle-slider/pull/30) | [`2aa7dcd7`](https://github.com/HyperGAN/meta-glimmer-particle-slider/commit/2aa7dcd74e1e2ac8716dad75996ce8fb59776f3e) | Pending |
| [ming-particle-sliders #43](https://github.com/HyperGAN/ming-particle-sliders/pull/43) | [`2a8f21ed`](https://github.com/HyperGAN/ming-particle-sliders/commit/2a8f21edee24c8c8eef06529b497dcbd63551f52) | Pending |
| [minimax-h3-image-particle-sliders #25](https://github.com/HyperGAN/minimax-h3-image-particle-sliders/pull/25) | [`17eef41d`](https://github.com/HyperGAN/minimax-h3-image-particle-sliders/commit/17eef41dad0870da7183d9bf27950013a65ad0ff) | Pending |
| [minimax-h3-particle-sliders #25](https://github.com/HyperGAN/minimax-h3-particle-sliders/pull/25) | [`0ee2db39`](https://github.com/HyperGAN/minimax-h3-particle-sliders/commit/0ee2db3939374b574b28e0620299649f55659ffa) | Pending |
| [moss-image-sliders #35](https://github.com/HyperGAN/moss-image-sliders/pull/35) | [`1147e6f3`](https://github.com/HyperGAN/moss-image-sliders/commit/1147e6f3b570e14ac5723aa0826105ea5c61402a) | Pending |
| [music3-particle-sliders #61](https://github.com/HyperGAN/music3-particle-sliders/pull/61) | [`e5b450c6`](https://github.com/HyperGAN/music3-particle-sliders/commit/e5b450c6a442e9398f078988f49e838fdfd8aa0e) | Pending |
| [network-of-theseus-particle-sliders #3](https://github.com/HyperGAN/network-of-theseus-particle-sliders/pull/3) | [`b14ea880`](https://github.com/HyperGAN/network-of-theseus-particle-sliders/commit/b14ea880bab61e4d484c993fe0af8b44fe653484) | Pending |
| [nova-particle-sliders #21](https://github.com/HyperGAN/nova-particle-sliders/pull/21) | [`2f90eb3c`](https://github.com/HyperGAN/nova-particle-sliders/commit/2f90eb3cf019cf763b4262b4cbaabd798009aa98) | Pending |
| [p-h3-image-particle-sliders #31](https://github.com/HyperGAN/p-h3-image-particle-sliders/pull/31) | [`68a1f8b4`](https://github.com/HyperGAN/p-h3-image-particle-sliders/commit/68a1f8b481e9957dc8984b40259a5cb0c8c52b5b) | Pending |
| [particle-slider-runner #24](https://github.com/HyperGAN/particle-slider-runner/pull/24) | [`a8a6fdae`](https://github.com/HyperGAN/particle-slider-runner/commit/a8a6fdaea3ea085911cf83ab6a247768d87e5a4c) | Pending |
| [qwen-image-particle-sliders #49](https://github.com/HyperGAN/qwen-image-particle-sliders/pull/49) | [`d2a68d27`](https://github.com/HyperGAN/qwen-image-particle-sliders/commit/d2a68d270cc98fe86766b805f1aed839b2c29a7f) | Pending |
| [qwen35-particle-sliders #21](https://github.com/HyperGAN/qwen35-particle-sliders/pull/21) | [`06b402b9`](https://github.com/HyperGAN/qwen35-particle-sliders/commit/06b402b9fb19c61bc6acb2b0d1e57007fc879d4a) | Pending |
| [qwen4-particle-slider #21](https://github.com/HyperGAN/qwen4-particle-slider/pull/21) | [`935d2816`](https://github.com/HyperGAN/qwen4-particle-slider/commit/935d2816ffd178ac32096350f1318be69823879c) | Pending |
| [ripple-particle-sliders #22](https://github.com/HyperGAN/ripple-particle-sliders/pull/22) | [`e90ec24c`](https://github.com/HyperGAN/ripple-particle-sliders/commit/e90ec24c334072459e55f3d72b554ff8634be815) | Pending |
| [sd-particle-sliders #12](https://github.com/HyperGAN/sd-particle-sliders/pull/12) | [`af1c1473`](https://github.com/HyperGAN/sd-particle-sliders/commit/af1c147383abb5d35dfeccec0721f00dc097ce6f) | Pending |
| [sophon-particle-sliders #27](https://github.com/HyperGAN/sophon-particle-sliders/pull/27) | [`aa280631`](https://github.com/HyperGAN/sophon-particle-sliders/commit/aa280631bfaec028d2b5f1322954d9d0a5c682bd) | Pending |
| [supra-particle-sliders #54](https://github.com/HyperGAN/supra-particle-sliders/pull/54) | [`1bf44d81`](https://github.com/HyperGAN/supra-particle-sliders/commit/1bf44d81158548d10460843c9e9dfb13c05941d4) | Pending |
| [tiny-aya-particle-sliders #56](https://github.com/HyperGAN/tiny-aya-particle-sliders/pull/56) | [`fc978598`](https://github.com/HyperGAN/tiny-aya-particle-sliders/commit/fc9785980e4d077c0fff74435961d7ce57fb9145) | Pending |
| [voxcpm2-particle-sliders #40](https://github.com/HyperGAN/voxcpm2-particle-sliders/pull/40) | [`af3d9988`](https://github.com/HyperGAN/voxcpm2-particle-sliders/commit/af3d9988da49ac304eaa308e08749e53b4e10658) | Pending |
| [yue2-particle-sliders #63](https://github.com/HyperGAN/yue2-particle-sliders/pull/63) | [`3f068479`](https://github.com/HyperGAN/yue2-particle-sliders/commit/3f06847978966df64eb90e7bdae68008c0cfa2c4) | Pending |
| [zimage-particle-sliders #41](https://github.com/HyperGAN/zimage-particle-sliders/pull/41) | [`dbe06ebc`](https://github.com/HyperGAN/zimage-particle-sliders/commit/dbe06ebcc9664a882e7c842b70b579e78aa22987) | Pending |
