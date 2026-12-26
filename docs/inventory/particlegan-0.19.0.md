# ParticleGAN 0.19.0 rollout archive

For fresh paired fits on `develop`, see the [ParticleGAN 0.20.1 installation and verification guide](particlegan-0.20.1.md). The 0.19.0 rollout used **ParticleGAN 0.19.0** with **`unified_v21`**. For an existing training run, keep its original environment.

The [upstream release](https://github.com/HyperGAN/ParticleGAN/blob/da0ae7bd4eb186fb7d7a91a0857103f9884c8ae8/CHANGELOG.md) promotes `unified_v21` as the default Five-Laws formulation (while preserving `unified_v20` byte-for-byte for explicit selection) and directly closes PR #748 slider-adapter coverage Gaps 1–5:
- High-D Empirical-Bayes Dual/Ring CondFiber Bank (up to 8192D) and carrier-chord lockdown removal, preventing false `step_scale = 0.15` critic lockdown on high-SNR residual conditional fibers and eliminating `B = 2` bipolar `z`-splitting.
- Law 2.3/2.4 continuous-conditioned ADA (`observe_margin_and_scale`, `p_mem`, `ema_rt`, Stage-2 R1) and small-batch (`B < 6`) ETC / spatial contrast rings with 2-arg `D(x, c)` cross-fiber guards.
- Law 4 conditional and leaf-submodule hook-injected adapter secant trust (`ema_func_gain`, `allow_multi_input=True`, `_g_submod_probes`), multi-stratum thermal cooling with pooling-invariance guard, and BF16 Part-B FP32 probe protection.
- PR #749 continuous-conditioned margin/scale observation fix for `unified_v20` when `cond_ot` is inactive.

## Verify the shared engine

Run these commands from the repository root in a clean Python 3.11+ environment with a suitable PyTorch 2.13–2.x build. The [hash requirement](../../packages/particle-sliders-core/requirements-engine.txt) selects the [0.19.0 wheel](https://pypi.org/project/particlegan/0.19.0/) before installing the training extras.

```sh
python -m pip install --no-deps --require-hashes -r packages/particle-sliders-core/requirements-engine.txt
python -m pip install 'particle-sliders-core[joint2,serialization] @ git+https://github.com/HyperGAN/particle-sliders.git@28882070ae98ee1e7fcc08dcb24cea540ba64964#subdirectory=packages/particle-sliders-core'
python -m pip check
python -c 'from importlib.metadata import version; from particle_sliders.joint2 import geometry; print(version("particlegan"), geometry()["preset"])'
```

Expect `0.19.0 unified_v21`. Use the product's own lock for native or archived HNDL profiles. Core's `joint2` extra installs `hypergan[train]`, which requires HNDL `>=0.19.1,<1`. Keep older HNDL profiles in separate environments.

| Component | Tested source | Availability |
| --- | --- | --- |
| [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0) | [`da0ae7bd`](https://github.com/HyperGAN/ParticleGAN/commit/da0ae7bd4eb186fb7d7a91a0857103f9884c8ae8) · wheel SHA-256 `c2e5b72b48c23f96ed63e1dff03a1dbc17fe6a707843c09b1b2050c4cb0727a4` · sources SHA-256 `8f382f0f574869186eb63b4462223addc323d7008eab9923e342aa58d66a0039` | Published wheel |
| HyperGAN 2.8.0 | [`7eb783bb`](https://github.com/HyperGAN/HyperGAN/commit/7eb783bbb8ee7c4ef83732328edc923f4fac8015) | Same source tree as [v2.8.0](https://github.com/HyperGAN/HyperGAN/releases/tag/v2.8.0) |
| Shared core 0.19.0 | [`28882070`](https://github.com/HyperGAN/particle-sliders/tree/28882070ae98ee1e7fcc08dcb24cea540ba64964/packages/particle-sliders-core) | On `develop` · install from Git |

## Open an existing file

- **FULL checkpoint** — Resume with the original product, core, engine and configuration. A matching preset alone does not establish resume compatibility.
- **Portable RAW weights** — Use the product's reader. Valid v21 exports carry `0.19.0` with `unified_v21`. Earlier v20 exports (`0.18.0`, `0.18.1`) require `unified_v20`, and earlier v17 formats (`0.16.2`, `0.17.0`) still require their recorded version and geometry. See [engine compatibility](../../packages/particle-sliders-core/COMPATIBILITY.md).
- **A/B settlement controls** — Explicit `preset="unified_v20"` remains runnable under `boundary_mode="upstream_settlement"` on ParticleGAN 0.19.0 for matched A/B divergence controls against `unified_v21`.
- **Source-bound exports** — Keep the recorded loader and source revision unless the product documents a migration. Preserve the original hashes. The [0.18.1 inventory](particlegan-0.18.1.md) records the previous installation and its product merges.
