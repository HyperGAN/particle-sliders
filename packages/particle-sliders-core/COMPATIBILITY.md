# ParticleGAN compatibility

Core 0.16.0 runs on the published `particlegan==0.18.0` wheel. The shared
engine is `particle_sliders.engine` (`ConditionalParticleGAN`,
`validate_engine_domain`, `engine_options`). Its `engine_release.json` manifest
binds the installed ParticleGAN Python files to wheel SHA-256
`78d6c4ae71745f9da769792e64e91bab45648ea361ac895608db2e5fe930d9b8` and
release commit `9d0ce9697bd0f67b844e6a60e60f5a118d3b3dc9`. The shared engine
records the installed version and source digest in its checkpoint signature. After
installing PyTorch and NumPy, install the verified wheel with
`pip install --no-deps --require-hashes -r requirements-engine.txt`.

## Continuous features

Use `response_domain="continuous_vector", penalty_input_domain="continuous"`
for native continuous features, including widths 170, 1024, 2048 and larger.
This uses the released upstream domain declaration; no response is reshaped or
reinterpreted as categorical. The default `auto` setting retains its width gates.
Image/field responses continue using `auto`. Old unreleased continuous overlays
are not aliases for this release.

The shared engine calls `get_recipe()` for fresh runs. ParticleGAN 0.18.0 rejects
bare/partial `Recipe(...)`; the existing optimizer-profile helper passes complete
recipe fields through dataclass replacement. Public losses, penalties, prior
regularizers and optimizer mathematics remain upstream.

## ParticleGAN 0.18.0

Fresh conditional training explicitly uses Unified v17 and its stock optimizer
profile. ParticleGAN 0.18.0 also provides its new upstream default, Unified v20. The host supplies native paired responses and a routed bank
when the product owns one. Session configuration keeps `ema_decay=None` and
the upstream recipe receives its numeric disable value. Explicit BISPF and EMPF
presets remain available for their named comparisons.
[ParticleGAN release](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.18.0)

## Checkpoints and earlier core lines

Core 0.16.0 is a fresh training cohort. The engine checkpoint schema is
`conditional-engine-v1` (adapter export: `conditional-engine-adapter-v1`), and
the signature binds the source hash of `particle_sliders.engine`. Resume and
load adapter exports with their original core source and ParticleGAN pins,
including packets from the earlier BISPF-only core 0.15.2 revision. The package
version alone does not match source identity. Reuse earlier cached responses
with their original package/source pins. Historical release manifests, receipts
and scientific results remain in the repository history and in their original
pinned core commits.

Training-state source/version/domain checks and transactional restore remain in
place. CPU tests cover actual updates, exact split continuation, inference export,
wide-vector declaration, and rejection of mismatched checkpoint identities.
These tests do not establish improvement on a pretrained model. Products adopt
this source explicitly and evaluate fresh runs separately.
