# ParticleGAN 0.20.0 rollout archive

For fresh paired fits on `develop`, see the [ParticleGAN 0.20.1 installation and verification guide](particlegan-0.20.1.md). The 0.20.0 rollout used **ParticleGAN 0.20.0** with **`unified_v22`**. For an existing training run, keep its original environment.

The [upstream release](https://github.com/HyperGAN/ParticleGAN/blob/a331118b525893459d79a3f982e73575f871f0ec/CHANGELOG.md) promotes `unified_v22` as the default Five-Laws formulation (while preserving `unified_v21` and `unified_v20` byte-for-byte for explicit selection) and closes 3D `[B, L, D]` sequence, Transformer, and high-cardinality discrete-fiber gaps:
- 3D `[B, L, D]` sequence-tensor, `Conv1d`, and per-expert 3D MoE `[E, out, in]` Polar Newton-Schulz parity across `critic.py`, `penalty.py`, `optimizer.py`, `loss.py`, `obs_metric.py`, `prior.py`, and `fibers.py`.
- Discrete conditioning and bank stability fixes (singleton discrete-stratum guarding, real-permutation-invariant `unmasked_marginal_energy_loss`, zero-`eigh` Cholesky QDWH bank eigensplit/inv-sqrt, and vectorized `O(1)` host-sync discrete fiber strata).
- High-D attention scale equivariance and critic capacity (`span_scale_sq` normalized slope, Zero-Jensen Linear EBI scoped strictly to high-D non-image attention critics, generalized `_compute_critic_cap`, and attention-aware `fwAD` probe budgeting).
- Field and precision hardening (`torch.cdist(..., compute_mode="donot_use_mm_for_euclid_dist")` in `prior.py`, opt-in `_fwad_path_is_attn_free`, and `_CHART_COUNT_FLOOR = 2**-26` in `charts.py`).

## Verify the shared engine

Run these commands from the repository root in a clean Python 3.11+ environment with a suitable PyTorch 2.13–2.x build. The [hash requirement](../../packages/particle-sliders-core/requirements-engine.txt) selects the [0.20.0 wheel](https://pypi.org/project/particlegan/0.20.0/) before installing the training extras.

```sh
python -m pip install --no-deps --require-hashes -r packages/particle-sliders-core/requirements-engine.txt
python -m pip install 'particle-sliders-core[joint2,serialization] @ git+https://github.com/HyperGAN/particle-sliders.git@2ce2b835e326b48d1316dfcc4a9b628a7d84e82c#subdirectory=packages/particle-sliders-core'
python -m pip check
python - <<'PY'
from importlib.metadata import version
from particle_sliders import engine, joint2

assert version("particle-sliders-core") == version("particlegan") == engine.PG_VERSION == "0.20.0"
assert joint2.geometry()["preset"] == engine.DEFAULT_PRESET == "unified_v22"
assert engine.training_backend.sources_sha256() == engine.PG_SOURCES_SHA256
print(engine.PG_SOURCE_COMMIT, engine.PG_WHEEL_SHA256)
PY
```

Expect `0.20.0` / `unified_v22` and commit `a331118b525893459d79a3f982e73575f871f0ec` with wheel SHA-256 `c2e29cb04b49ab490e63295887d2a75a1d2890f36d6224fecb8c8bce8018d344`. Use the product's own lock for native or archived HNDL profiles. Core's `joint2` extra installs `hypergan[train]`, which requires HNDL `>=0.19.1,<1` and `foldlitedb>=0.6.0,<0.7`. Keep older HNDL profiles in separate environments.

| Component | Tested source | Availability |
| --- | --- | --- |
| [ParticleGAN 0.20.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.20.0) | [`a331118b`](https://github.com/HyperGAN/ParticleGAN/commit/a331118b525893459d79a3f982e73575f871f0ec) · wheel SHA-256 `c2e29cb04b49ab490e63295887d2a75a1d2890f36d6224fecb8c8bce8018d344` · sources SHA-256 `44ffe805c6a7b5d06c4613bfc8c124b3dba47bb4574e5268e2c5a770d78b14d4` | Published wheel |
| HyperGAN 2.10.0 | [`8eba0e15`](https://github.com/HyperGAN/HyperGAN/commit/8eba0e15a5c0865b8d8fdf603ef35edb8756f279) · reporting source SHA-256 `40cdee5ed0a944944155a76adbab4e773577bd310611bc9ed8f7cd85f8e9472c` | Same source tree as [v2.10.0](https://github.com/HyperGAN/HyperGAN/releases/tag/v2.10.0) |
| Shared core 0.20.0 | [`2ce2b835`](https://github.com/HyperGAN/particle-sliders/tree/2ce2b835e326b48d1316dfcc4a9b628a7d84e82c/packages/particle-sliders-core) | On `develop` · install from Git |

## Open an existing file

- **FULL checkpoint** — Resume with the original product, core, engine and configuration. A matching preset alone does not establish resume compatibility.
- **Portable RAW weights** — Use the product's reader. Valid v22 exports carry `0.20.0` with `unified_v22`. Earlier v21 exports (`0.19.0`, `0.19.1`) require `unified_v21`, v20 exports (`0.18.0`, `0.18.1`) require `unified_v20`, and earlier v17 formats (`0.16.2`, `0.17.0`) still require their recorded version and geometry. See [engine compatibility](../../packages/particle-sliders-core/COMPATIBILITY.md).
- **A/B settlement controls** — Explicit `preset="unified_v21"` and `preset="unified_v20"` remain runnable under `boundary_mode="upstream_settlement"` on ParticleGAN 0.20.0 for matched A/B divergence controls against `unified_v22`.
- **Resettlement & historical measurements** — The selected architecture and learning rates are unchanged. Existing measurements retain their original engine stamps. The Forge [resettlement plan](../../research/evidence/resettlement-plan.json) identifies comparisons that need a new run before they can support claims about this version. The [0.19.1 inventory](particlegan-0.19.1.md) records the previous installation.
