# HyperGAN training compatibility

The shared core depends on the pinned `hypergan[components]` API for
initialization, recipe resolution, optimizer construction and numerical
backend provenance. HyperGAN owns the ParticleGAN dependency. The independent
legacy HNDL readout remains available with the core’s `hndl` extra.

For the Joint2 pilot, install `python -m pip install '.[joint2]'` in a fresh
environment from this package directory. That extra selects the same HyperGAN
commit with its `train` profile and TLS support. The HyperGAN `joint2` extra
reproduces the 0.17.0 control and is incompatible with this training environment.
Use a separate environment for the older HNDL 0.8.2 readout.
The base `components` dependency also permits the historical trainer. When
upgrading in place, run `python -m pip install -r requirements-engine.txt` to
select the reviewed wheel. Tests compare numerical behavior with upstream.
Production code calls HyperGAN.

The shared engine is `particle_sliders.engine` (`ConditionalParticleGAN`,
`validate_engine_domain`, `engine_options`). Its `engine_release.json` manifest
records the reference ParticleGAN Python files, wheel SHA-256
`19b914fd7066ae3cf2ca5bcc744d7e46928d3176a82669483aeb43d899a0079b` and
release commit `fc2311d7768d25500ad33c591963eb34fa4ad49e`. The shared engine
records the installed version, backend source digest and HyperGAN backend
implementation digest in its checkpoint signature.

## Continuous features

Use `response_domain="continuous_vector", penalty_input_domain="continuous"`
for native continuous features, including widths 170, 1024, 2048 and larger.
This uses the released upstream domain declaration; no response is reshaped or
reinterpreted as categorical. The default `auto` setting retains its width gates.
Image/field responses continue using `auto`. Old unreleased continuous overlays
are not aliases for this release.

The shared engine calls `hypergan.backend.recipe()` for fresh runs. ParticleGAN 0.20.1 rejects
bare/partial `Recipe(...)`; the existing optimizer-profile helper passes complete
recipe fields through dataclass replacement. Public losses, penalties, prior
regularizers and optimizer mathematics remain upstream.

## ParticleGAN 0.20.1

Fresh conditional training explicitly uses Unified v22 and its stock optimizer
profile from ParticleGAN 0.20.1. The host supplies native paired responses and a routed bank
when the product owns one. Session configuration keeps `ema_decay=None` and
the upstream recipe receives its numeric disable value. Explicit BISPF and EMPF
presets remain available for their named comparisons.
[ParticleGAN release](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.20.1)

Paired RAW readers check both the recorded release and the complete geometry.
For Joint2, 0.17.0 selects Unified v17. Cycle28 also accepts its 0.16.2 v17
files. 0.18.0 and 0.18.1 files must carry v20, 0.19.0 and 0.19.1 files must carry v21,
and both 0.20.0 and 0.20.1 files must carry v22.
These checks never convert a FULL.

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
