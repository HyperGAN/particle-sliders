# Paired response leaderboard

Does a frozen network plus a shared adapter reproduce each held-out input’s own target? Paired MSE measures response error. Pair ID is the fraction of positions whose output is closer to its own target than to any of seven rivals chosen by neutral-state distance. Each seed trains on 256 sequences and evaluates 128 held-out sequences of 12 positions each.

## Matched seeds

| Generator and critic | Seeds | Paired MSE ↓ | Pair ID ↑ |
|---|---:|---:|---:|
| Cycle28 with per-position gmix | 9 | 0.1131 ± 0.0049 | 0.9077 |
| Cycle28 with paired MLP and spectral normalization | 9 | 0.1160 ± 0.0066 | 0.9343 |
| Cycle28 with paired MLP and spectral normalization | 3 | 0.1117 ± 0.0071 | 0.9360 |
| Cycle28 with per-position gmix | 3 | 0.1121 ± 0.0054 | 0.9069 |
| Cycle28 with paired MLP, normalization disabled | 3 | 0.3670 ± 0.0516 | 0.6204 |

MSE is the mean ± sample standard deviation across seeds. The three-seed block uses 20261204 through 20261206. The nine-seed block extends it through 20261212. At nine seeds, the pointwise critic has the lower mean error and the paired critic has the higher mean pair ID. The normalized replay of the first seed is excluded from both means. [Per-seed measurements and run hashes](formulation-leaderboard/paired-form-results.json)

## What was trained

Both generators use rank 16, a shared 256 × 4 particle bank, branch width 96 and alpha 8. The paired critic uses one shared per-position MLP with two width-128 GELU hidden layers. It averages the learned scores for the candidate paired with the neutral and subtracts the mean score for the target paired with the same neutral. The stock engine supplies the same noise to both branches, with sigma 0.15 and response scale 1. Each run used 3,000 updates, batch 32 and the unified_v17 recipe in ParticleGAN 0.16.2. [Anima implementation](https://github.com/HyperGAN/anima-particle-sliders/blob/b567df096957076c79369fec1547f2ed2f1902c0/lumen_studio/comparison.py)

The normalization check used the same toy, seeds, initialized weights and RNG state. Disabling spectral normalization on all three linear layers increased paired MSE and reduced pair ID on each of the three matched seeds.

## Bad Intent on Anima Turbo v1.1

The Studio comparison uses the same selected teachers, held-out scenes, batch size, seed, update budget and learning-rate screen in both arms. GPU 0 uses the pooled rank-8 gmix baseline. GPU 1 uses the paired rank-16 combination with spectral normalization. The transfer test uses Studio’s finished-image evaluation. [Studio experiment profile](https://github.com/255BITS/sliders.ntcai.xyz/blob/e662ecc4c1a6f3df7da08223b27574ee04119270/README.md#compare-the-paired-cycle28-generator-with-the-gmix-baseline)

Both arms entered fitting on December 5, 2026. The held-out image ranking is pending.
