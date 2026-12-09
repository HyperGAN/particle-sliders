# ParticleGAN compatibility

Core 0.15.5 uses the published `particlegan==0.17.0` wheel as its reference release. The shared
engine is `particle_sliders.engine` (`ConditionalParticleGAN`,
`validate_engine_domain`, `engine_options`). Its `engine_release.json` manifest
records the reference wheel's Python file hashes, wheel SHA-256
`5d52129818c3ebca9a89b74721da794176b29aa06a7e7e54dfe605c969b8924d` and
release commit `9a6610f08368666829ea677263e5192aaf67aeca`. The engine records
the installed version, declared source profile and installed file hashes. After
installing PyTorch and NumPy, install the verified wheel with
`pip install --no-deps --require-hashes -r requirements-engine.txt`.

## Continuous features

Use `response_domain="continuous_vector", penalty_input_domain="continuous"`
for native continuous features, including widths 170, 1024, 2048 and larger.
This uses the released upstream domain declaration; no response is reshaped or
reinterpreted as categorical. The default `auto` setting retains its width gates.
Image/field responses continue using `auto`. Old unreleased continuous overlays
are not aliases for this release.

The shared engine calls `get_recipe()` with an explicit preset for fresh runs. ParticleGAN 0.17.0 rejects
bare/partial `Recipe(...)`; the existing optimizer-profile helper passes complete
recipe fields through dataclass replacement. Public losses, penalties, prior
regularizers and optimizer mathematics remain upstream.

## ParticleGAN 0.17.0

Upstream selects Unified v19 when a caller omits the recipe. The shared
`particlegan_get_recipe` wrapper retains Unified v17 for model families unless
the caller selects a trainer. The conditional slider engine defaults to
`bispf_optimized`. Select `preset="empf", optimizer_dense_profile="recipe"`
to use stock EMPF. [ParticleGAN release](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.17.0)

## Checkpoints and earlier core lines

Core 0.15.x is a fresh training cohort. The engine checkpoint schema is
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
