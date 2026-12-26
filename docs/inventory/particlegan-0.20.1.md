# ParticleGAN 0.20.1 for new paired fits

Use **ParticleGAN 0.20.1** with **`unified_v22`**. Start with the product's installation instructions and a clean environment. For an existing training run, keep its original environment.

The [upstream patch](https://github.com/HyperGAN/ParticleGAN/blob/fc2311d7768d25500ad33c591963eb34fa4ad49e/CHANGELOG.md) keeps `unified_v22` as the default Five-Laws formulation (with backward-compatible default behavior and preserved `unified_v21` / `unified_v20` explicit controls) while adding four upstream improvements:
- GPU-native `laguerre_hard_commitment` in `charts.py` and `loss.py`, removing the NumPy dependency and CUDA D2H round-trip in favor of device-native PyTorch Born-Infeld cost, log-domain Sinkhorn, zero-sync Hamilton quotas, and Triton/pure-PyTorch CUDA greedy-quota kernels.
- Exact `O(B_r^2)` MST `_minimax_persistence_max` and smooth `k_nn` horizon (`horizon_k_mode="smooth_1nn"`) in `loss.py`, staying bit-exact for `B_r <= 256`.
- Conditional multimodal / discrete support, Dual-Bank and Primal-Bank hardening, and four opt-in pure-adversarial primitives re-exported from `particlegan._unified_v22` (`conditional_primitives.py`).
- `particlegan_forge` ergonomics & scientific guardrails (`FamilyModuleConfig`, atomic multi-GPU `run --no-compile`, and empirical train-split Bayes sanity controls).

## Verify the shared engine

Run these commands from the repository root in a clean Python 3.11+ environment with a suitable PyTorch 2.13–2.x build. The [hash requirement](../../packages/particle-sliders-core/requirements-engine.txt) selects the [0.20.1 wheel](https://pypi.org/project/particlegan/0.20.1/) before installing the training extras.

```sh
python -m pip install --no-deps --require-hashes -r packages/particle-sliders-core/requirements-engine.txt
python -m pip install 'particle-sliders-core[joint2,serialization] @ git+https://github.com/HyperGAN/particle-sliders.git@34a7273c172cf4d6c3863c7e17137f876519c755#subdirectory=packages/particle-sliders-core'
python -m pip check
python - <<'PY'
from importlib.metadata import version
from particle_sliders import engine, joint2

assert version("particle-sliders-core") == version("particlegan") == engine.PG_VERSION == "0.20.1"
assert joint2.geometry()["preset"] == engine.DEFAULT_PRESET == "unified_v22"
assert engine.training_backend.sources_sha256() == engine.PG_SOURCES_SHA256
print(engine.PG_SOURCE_COMMIT, engine.PG_WHEEL_SHA256)
PY
```

Expect `0.20.1` / `unified_v22` and commit `fc2311d7768d25500ad33c591963eb34fa4ad49e` with wheel SHA-256 `19b914fd7066ae3cf2ca5bcc744d7e46928d3176a82669483aeb43d899a0079b`. Use the product's own lock for native or archived HNDL profiles. Core's `joint2` extra installs `hypergan[train]`, which requires HNDL `>=0.19.1,<1` and `foldlitedb>=0.6.0,<0.7`. Keep older HNDL profiles in separate environments.

| Component | Tested source | Availability |
| --- | --- | --- |
| [ParticleGAN 0.20.1](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.20.1) | [`fc2311d7`](https://github.com/HyperGAN/ParticleGAN/commit/fc2311d7768d25500ad33c591963eb34fa4ad49e) · wheel SHA-256 `19b914fd7066ae3cf2ca5bcc744d7e46928d3176a82669483aeb43d899a0079b` · sources SHA-256 `ff5d32d2b453a3f8f743f27f5e05051a62c99f3d9eeaba62f5b417b91048ebd0` | Published wheel |
| HyperGAN 2.10.1 | [`c667a8eb`](https://github.com/HyperGAN/HyperGAN/commit/c667a8eb5d4be43484be6c519d378f53c1d8f1ac) · reporting source SHA-256 `a0bd2dff40f3c403ed8bf98baf95cb6d0642533e4cda4155f221e1e222ebfb21` | Same source tree as [v2.10.1](https://github.com/HyperGAN/HyperGAN/releases/tag/v2.10.1) |
| Shared core 0.20.1 | [`34a7273c`](https://github.com/HyperGAN/particle-sliders/tree/34a7273c172cf4d6c3863c7e17137f876519c755/packages/particle-sliders-core) | On `develop` · install from Git |

## Open an existing file

- **FULL checkpoint** — Resume with the original product, core, engine and configuration. A matching preset alone does not establish resume compatibility.
- **Portable RAW weights** — Use the product's reader. Valid v22 exports carry `0.20.0` or `0.20.1` with `unified_v22`. Earlier v21 exports (`0.19.0`, `0.19.1`) require `unified_v21`, v20 exports (`0.18.0`, `0.18.1`) require `unified_v20`, and earlier v17 formats (`0.16.2`, `0.17.0`) still require their recorded version and geometry. See [engine compatibility](../../packages/particle-sliders-core/COMPATIBILITY.md).
- **A/B settlement controls** — Explicit `preset="unified_v21"` and `preset="unified_v20"` remain runnable under `boundary_mode="upstream_settlement"` on ParticleGAN 0.20.1 for matched A/B divergence controls against `unified_v22`.
- **Resettlement & historical measurements** — The selected architecture and learning rates are unchanged. Existing measurements retain their original engine stamps. The Forge [resettlement plan](../../research/evidence/resettlement-plan.json) identifies comparisons that need a new run before they can support claims about this version. The [0.20.0 inventory](particlegan-0.20.0.md) records the previous installation.
