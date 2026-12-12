# HyperGAN training compatibility

The shared core depends on the pinned `hypergan[components]` API for
initialization, recipe resolution, optimizer construction and numerical
backend provenance. HyperGAN owns the ParticleGAN dependency. The independent
legacy HNDL readout remains available with the core’s `hndl` extra.

For the Joint2 pilot, install `python -m pip install '.[joint2]'` in a fresh
environment from this package directory. That extra selects the same HyperGAN
commit with its Joint2 profile, which pins HNDL 0.16.0 and ParticleGAN 0.17.0.
Use a separate environment for the older HNDL 0.8.2 readout or for HyperGAN’s
current `train` extra. Tests compare the numerical behavior against the
upstream implementation directly. Production code calls HyperGAN.

The shared
engine is `particle_sliders.engine` (`ConditionalParticleGAN`,
`validate_engine_domain`, `engine_options`). Its `engine_release.json` manifest
binds the installed ParticleGAN Python files to wheel SHA-256
`5d52129818c3ebca9a89b74721da794176b29aa06a7e7e54dfe605c969b8924d` and
release commit `9a6610f08368666829ea677263e5192aaf67aeca`. The shared engine
records the installed version, backend source digest and HyperGAN backend
implementation digest in its checkpoint signature. The historical
`requirements-engine.txt` records the reference wheel hash for reproduction.

## Continuous features

Use `response_domain="continuous_vector", penalty_input_domain="continuous"`
for native continuous features, including widths 170, 1024, 2048 and larger.
This uses the released upstream domain declaration; no response is reshaped or
reinterpreted as categorical. The default `auto` setting retains its width gates.
Image/field responses continue using `auto`. Old unreleased continuous overlays
are not aliases for this release.

The shared engine calls `hypergan.backend.recipe()` for fresh runs. ParticleGAN 0.17.0 rejects
bare/partial `Recipe(...)`; the existing optimizer-profile helper passes complete
recipe fields through dataclass replacement. Public losses, penalties, prior
regularizers and optimizer mathematics remain upstream.

## ParticleGAN 0.17.0

Fresh conditional training explicitly uses Unified v17 and its stock optimizer
profile. ParticleGAN 0.17.0 also provides its new upstream default, Unified v19. The host supplies native paired responses and a routed bank
when the product owns one. Session configuration keeps `ema_decay=None` and
the upstream recipe receives its numeric disable value. Explicit BISPF and EMPF
presets remain available for their named comparisons.
[ParticleGAN release](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.17.0)

## Checkpoints and earlier core lines

This revision is a fresh training cohort. The engine checkpoint schema is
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
