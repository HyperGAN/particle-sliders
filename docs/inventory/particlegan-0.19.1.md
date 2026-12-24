# ParticleGAN 0.19.1 rollout archive

For fresh paired fits on `develop`, see the [ParticleGAN 0.20.0 installation and verification guide](particlegan-0.20.0.md). The 0.19.1 rollout used **ParticleGAN 0.19.1** and **Unified v21**. Keep the original environment for an existing training run.
The [prior implementation](https://github.com/HyperGAN/ParticleGAN/blob/1391eca6a39564977f554a5855e14d64332d0349/particlegan/_unified_v21/prior.py)
retries the Burg calculation in double precision on CPU and CUDA if the
single-precision Cholesky factorization fails. It rebuilds the matrix from
the original inputs and keeps the same regularization. A second failure
reaches the caller.

## Verify a checkout

Use an isolated Python 3.11+ environment. From the repository root, install
the exact [wheel](../../packages/particle-sliders-core/requirements-engine.txt)
and the two packages from the same checkout.

```sh
python -m pip install --no-deps --require-hashes -r packages/particle-sliders-core/requirements-engine.txt
python -m pip install './packages/particle-sliders-core[joint2,serialization]' ./packages/particle-sliders-vibe
python -m pip check
python - <<'PY'
from importlib.metadata import version
from particle_sliders import engine, joint2

assert version("particle-sliders-core") == version("particlegan") == engine.PG_VERSION == "0.19.1"
assert joint2.geometry()["preset"] == engine.DEFAULT_PRESET == "unified_v21"
assert engine.training_backend.sources_sha256() == engine.PG_SOURCES_SHA256
print(engine.PG_SOURCE_COMMIT, engine.PG_WHEEL_SHA256)
PY
```

Check the printed values against the [release manifest](../../packages/particle-sliders-core/src/particle_sliders/engine_release.json).
Products with their own environment locks must also verify the installed
core and provider in the worker that performs the fit.

## Existing work

Start fresh optimizer runs in separate directories. FULL checkpoints and
cached targets retain their original source identity. A 0.19.0 RAW can
still use its v21 geometry for playback. The loader keeps the v20 and v17
geometry checks for older releases. See [compatibility](../../packages/particle-sliders-core/COMPATIBILITY.md)
and the [0.19.0 inventory](particlegan-0.19.0.md).

The selected architecture and learning rates are unchanged. Existing
measurements retain their original engine stamps. The Forge
[resettlement plan](../../research/evidence/resettlement-plan.json)
identifies comparisons that need a new run before they can support
claims about this version.
