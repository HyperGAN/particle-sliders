# Native response shapes in the Anima V2 game

ParticleGAN 0.16.2 `unified_v17` switches its image-domain critic penalty to a different probe above 8,192 values **per example**. Its large probe supports both packed rank-three and ordinary rank-four tensors. A rank-five spatial field such as `[batch, channels, frames, height, width]` reaches a four-axis unpack and raises `ValueError`. The explicit continuous-vector penalty takes a different branch. [Release penalty dispatch](https://github.com/HyperGAN/ParticleGAN/blob/c2f5e76396d0922876b60303d7551302af892bc9/particlegan/_unified_v17/penalty.py) · [Release probe implementation](https://github.com/HyperGAN/ParticleGAN/blob/c2f5e76396d0922876b60303d7551302af892bc9/particlegan/_t2_critic/penalty.py)

## Whole-update CPU checks

Each case used a real cycle28 branch and bank, shared paired encoder, matched condition rows, stock penalty, backward pass and optimizer update. Both losses were finite and the initially zero up projection changed in every completed case. These tests use synthetic data and a small generator. [Reproducible tests](../../packages/particle-sliders-core/tests/test_anima_v2_large_responses.py)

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
| Sophon, VoxCPM2 | `[B,5120]` acoustic response and `[B,T]` mono waveform | Explicit continuous vectors. The normal four-frame VoxCPM2 configuration has 30,720 waveform values. The critic interprets waveform sites inside its forward. |
| MiniMax H3 audiovisual, P-H3 Image | Full paired native outputs in one `[B,D]` packet | Explicit continuous vectors. Each product restores the native modality-specific row/channel geometry inside its paired encoder. H3 audiovisual's 480p response has 1,398,528 values. |
| SDXL 1.0, Illustrious XL (Studio and standalone), Pony XL, H3 Image | `[B,C,H,W]` epsilon or velocity | Observed pretrained Studio rows `[1,4,32,32]` and `[1,24,16,16]` respectively for the SDXL family and H3 Image. The same four-axis layout supports the >8,192 branch. |
| MOSS Image, Iris, Supra, Z-Image, FLUX.2 Klein | `[B,C,H,W]` | The pretrained MOSS proof used `[1,128,16,16]` (32,768 values). Iris uses RGB and the staged Supra trainer uses `[1,4,32,32]`. |
| Krea2, FLUX.1 | Krea's native trainer unpacks to `[B,C,H,W]`; its shared image host and FLUX.1 use packed `[B,N,C]` fields | Both forms pass the whole-update checks above. |
| Anima Turbo, explicit paired target and non-Turbo | `[B,C,H,W]` | The product squeezes its single frame on matched rows and generator evaluations. [Anima binding](https://github.com/HyperGAN/anima-particle-sliders/blob/80e7af3c/lumen_studio_scoped/training.py) |
| Nova Reality AM and Orange AM | `[B,C,H,W]` from the native single-frame Cosmos field | [Native Nova boundary correction](https://github.com/HyperGAN/nova-particle-sliders/pull/8) |

Qwen Image, Ming and LTX also expose native five-dimensional fields. Qwen Image's earlier product game forwarded `[B,C,1,H,W]` directly; Ming and LTX allowed `[B,C,T,H,W]` directly. Their small historical smoke tests exercised the lower branch of the penalty. [Qwen Image original binding](https://github.com/HyperGAN/qwen-image-particle-sliders/pull/36) · [Ming original binding](https://github.com/HyperGAN/ming-particle-sliders/pull/30) · [LTX original binding](https://github.com/HyperGAN/ltx25-particle-sliders/pull/20)
