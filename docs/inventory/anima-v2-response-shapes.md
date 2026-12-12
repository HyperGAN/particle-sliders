# Native response shapes in the Anima V2 game

These measurements cover the earlier `unified_v17` profile. See the [0.18.0 migration](particlegan-0.18.0.md) for fresh fits with `unified_v20`.

The `unified_v17` recipe in ParticleGAN 0.17.0 switches its image-domain critic penalty to a different probe above 8,192 values **per example**. Its large probe supports both packed rank-three and ordinary rank-four tensors. A rank-five spatial field such as `[batch, channels, frames, height, width]` reaches a four-axis unpack and raises `ValueError`. The explicit continuous-vector penalty takes a different branch. The dispatch and probe source files are identical in 0.16.2 and 0.17.0. [0.17.0 penalty dispatch](https://github.com/HyperGAN/ParticleGAN/blob/v0.17.0/particlegan/_unified_v17/penalty.py) · [0.17.0 probe implementation](https://github.com/HyperGAN/ParticleGAN/blob/v0.17.0/particlegan/_t2_critic/penalty.py)

## Whole-update CPU checks

These original checks ran on ParticleGAN 0.16.2. Each case used a real cycle28 branch and bank, shared paired encoder, matched condition rows, stock penalty, backward pass and optimizer update. Both losses were finite and the initially zero up projection changed in every completed case. These tests use synthetic data and a small generator. [Original tests](https://github.com/HyperGAN/particle-sliders/blob/049a4a3586b34bbeea4fb7f174c4af5f660d7c18/packages/particle-sliders-core/tests/test_anima_v2_large_responses.py)

| Shape, including singleton example batch | Values per row | Domain | Result |
| --- | ---: | --- | --- |
| `[1, 8256]` | 8,256 | Explicit continuous vector | Completed |
| `[1, 129, 64]` | 8,256 | Packed tokens, auto | Completed |
| `[1, 4, 65, 32]` | 8,320 | Image field, auto | Completed |
| `[1, 4, 2, 32, 32]` | 8,192 | Video field, auto | Completed at threshold |
| `[1, 4, 2, 33, 32]` | 8,448 | Direct video field, auto | Reproduced the four-axis unpack failure |
| `[1, 4, 66, 32]` | 8,448 | Same elements with frame × height, auto | Completed |

The unmodified release files have SHA-256 `02300f1a33b5c398c82cad61a57e27b8178772b68e69bcd0ba1b579a044bfcdc` for `_unified_v17/penalty.py` and `252f29244db0b5bd1a8af2891e91bb081032221d8c00e13120b6c3611938f22e` for `_t2_critic/penalty.py`. The latter explicitly uses a flat deterministic probe for tensors of rank below four. For 4-D fields it builds a separable probe over channels × height and width.

## Product routes

These are the response shapes presented to the optimizer. Several products restore the native model tensor before a forward or a render. Adapter placement, generator weights and model inference keep their native coordinates. The [formulation inventory](anima-2b-v2.md) records each product's source, pretrained or fixture fit, and held-out effect evidence.

| Products | Response at the game | Scope of the shape check |
| --- | --- | --- |
| Qwen4 text, Qwen3.5, Inkling, Glimmer, Meta Glimmer, Tiny Aya, Arete, Ripple, Gemma 4 | `[B,D]` last-token or decision response | Explicit continuous vector. Prefix length does not increase the number of critic positions. |
| GLiDE | One matched decision vector `[B,D]` | Explicit continuous vector. |
| YuE2, Music3 | `[B,2048]` and `[B,4096]` | One native autoregressive hidden state per matched row. |
| Sophon, VoxCPM2 | `[B,5120]` acoustic response and `[B,T]` mono waveform | Explicit continuous vectors. One pretrained VoxCPM2 CPU update reproduced the one-frame, 7,680-sample waveform exactly after RAW reload at strengths 0 and 1. At the normal four-frame length, VoxCPM2 completed two updates and exact FULL/RAW replay over all 30,720 waveform samples on a smaller native network. [Pretrained one-frame receipt](https://github.com/HyperGAN/voxcpm2-particle-sliders/blob/00789a17d40d7949459e185a9fd7ed9237e77b65/docs/paired-native-waveform-smoke.json) · [Four-frame native test](https://github.com/HyperGAN/voxcpm2-particle-sliders/blob/232772150652183974b45acdf57179575f08f0ae/backends/voxcpm2-native/tests/test_paired_waveform.py) |
| MiniMax H3 audiovisual, P-H3 Image | Full paired native outputs in one `[B,D]` packet | Explicit continuous vectors. Each product restores the native modality-specific row/channel geometry inside its paired encoder. H3 audiovisual's 480p response has 1,398,528 values. |
| SDXL 1.0, Illustrious XL (Studio and standalone), Pony XL, H3 Image | `[B,C,H,W]` epsilon or velocity | Observed pretrained Studio rows `[1,4,32,32]` and `[1,24,16,16]` respectively for the SDXL family and H3 Image. The same four-axis layout supports the >8,192 branch. |
| MOSS Image, Iris, Supra | `[B,C,H,W]` | The pretrained MOSS proof used `[1,128,16,16]` (32,768 values). Iris uses RGB and the staged Supra trainer uses `[1,4,32,32]`. |
| Z-Image and FLUX.2 Klein | `[B,C,H,W]` | Each product completed two stock updates and FULL/RAW replay at 10,368 values. [Z-Image receipt](https://github.com/HyperGAN/zimage-particle-sliders/blob/064192838e6f4d9c36db445de3fa0d0c1ad6246c/docs/anima-v2-transfer.json) · [Klein receipt](https://github.com/HyperGAN/klein-particle-sliders/blob/0148456d7ca116a80ddc951f961a86853256bab5/docs/anima-v2-transfer.json) |
| FLUX.1 and the packed Krea2 Studio image host | `[B,N,C]` | FLUX.1 passed two stock updates and FULL/RAW replay at 9,216 values. Krea's packed Studio host passed its stock regression at 8,196 values. Krea2's separate native product trainer uses a different field boundary, described below. [FLUX.1 receipt](https://github.com/HyperGAN/flux-particle-sliders/blob/d98b8917e14e144fc0dbf78415381fe4fc5ab022/native-candidate/docs/anima-v2-transfer.json) · [Studio Krea regression](https://github.com/255BITS/sliders.ntcai.xyz/pull/371) |
| Anima Turbo, explicit paired target and non-Turbo | `[B,C,H,W]` | The product squeezes its single frame on matched rows and generator evaluations. [Anima binding](https://github.com/HyperGAN/anima-particle-sliders/blob/80e7af3c/lumen_studio_scoped/training.py) |
| Nova Reality AM and Orange AM | `[B,C,H,W]` from the native single-frame Cosmos field | [Native Nova boundary correction](https://github.com/HyperGAN/nova-particle-sliders/pull/8) |
| Qwen Image 2.1 | `[B,C,H,W]` from the native single-frame field | A stock update processed 9,248 coordinates on the native 544² path. The archived five-axis FULL resumed with all 145 tensors identical. The current registry's FULL continuation and native RAW render also matched exactly. [Qwen Image native checks](https://github.com/HyperGAN/qwen-image-particle-sliders/pull/37) |
| Krea2 native product trainer | `[B,C,H,W]` from the native single-frame field | The released Studio prompt-pair command on pretrained Krea2 12B completed two 256² stock updates over `[1,16,32,32]` (16,384 values). All 2,305 RAW tensors matched FULL. [Pretrained large-field receipt](https://github.com/HyperGAN/krea2-particle-sliders/blob/5a4fdd419fb766e8a4f4b2d563c306165aed588e/evidence/anima-v2-studio-krea2-256.json). The legacy source reproduced FULL step 1→2 bit for bit. The current loader reproduced the archived 32² fixture RAW at four strengths. [Krea native product boundary and archive regression](https://github.com/HyperGAN/krea2-particle-sliders/pull/41) |
| LTX 2.5 | `[B,C,T×H,W]` over the full native `[B,C,T,H,W]` video | `[1,128,3,16,24]` retained all 147,456 coordinates in `[1,128,48,24]`. Pointwise scores and gradients matched. Two updates, FULL restoration, RAW inference and signed merging passed. [LTX product checks and archive routing](https://github.com/HyperGAN/ltx25-particle-sliders/pull/21) |
| Ming Image | `[B,C,T×H,W]` over ordered native frames | `[1,16,2,18,18]` retained all 10,368 coordinates in `[1,16,36,18]`. Two stock updates, exact FULL replay, native RAW and archived RAW reopening passed. [Ming receipt and baseline suite limitations](https://github.com/HyperGAN/ming-particle-sliders/blob/e41b06a7aec12b31c127ab6e68c3f84f52126eb2/docs/paired-large-field.json) |

Native Krea2 and Qwen Image previously forwarded `[B,C,1,H,W]` directly. The pretrained Krea2 proof recorded `[1,16,1,16,16]` (4,096 values) at 128². Ming and LTX allowed `[B,C,T,H,W]` directly. Small smoke tests on these paths exercised the lower branch of the penalty. [Krea2 pretrained receipt](https://github.com/HyperGAN/krea2-particle-sliders/blob/2cfd7ee616e5fdf856ad830b353a8be9d54fc04a/evidence/anima-v2-pretrained-krea2-smoke.json) · [Qwen Image original binding](https://github.com/HyperGAN/qwen-image-particle-sliders/pull/36) · [Ming original binding](https://github.com/HyperGAN/ming-particle-sliders/pull/30) · [LTX original binding](https://github.com/HyperGAN/ltx25-particle-sliders/pull/20)
