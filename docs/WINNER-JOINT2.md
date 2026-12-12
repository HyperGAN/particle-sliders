# The joint2 winner: how it works and why

Stamp `particle-joint2-r16-v1`. Replaces `particle-joint-1600-v1` (the single-pass soft-min critic shipped Dec 8). Source: the leaderboard lane's handoff of 2026-12-09.

## In one paragraph

A slider is a small trainable adapter on a frozen model, trained so that the neutral prompt at strength 1 reproduces the frozen target response. Training is a GAN: a critic looks at the candidate response next to the target, and the adapter learns to make them indistinguishable. The winner changes two things. The critic compares candidate and target with an antisymmetric score that is exactly zero when they match, and it averages over positions. The generator routes every adapted projection through one shared mixing network instead of one per projection. Fresh training uses the stock ParticleGAN 0.18.0 game with the `unified_v20` preset.

## The critic (plain form, "joint2")

At every position the critic builds a triplet: candidate, target and neutral. One small network J reads the triplet and outputs a number. It has width 128, two GELU hidden layers and fixed spectral norm on every layer.

The score runs J twice, the second time with candidate and target swapped:

`score = 0.5 * ( mean over positions of J(c, t, n)  -  mean over positions of J(t, c, n) )`

Three consequences follow by construction:
- **Exact zero at a match.** When the candidate equals the target both terms are identical, so the score is 0. The old stamp had to learn where "matched" sits; this one cannot get it wrong.
- **Odd under swap.** Swapping candidate and target flips the sign. The critic can only express "which side is better", never a bias toward one slot.
- **Mean pooling.** Every position counts equally. Soft-min pooling, which focused on the worst positions, no longer helps under 0.17.0.

The two passes must see identical weights. Stock spectral norm updates its internal state on every call, so the second pass would see slightly different weights and the exact zero would break. The core keeps its stateless `_FixedSpectralLinear` for this reason.

## The critic (memory form, "joint-memvis")

Some sliders carry a memory channel. There the response is the augmented [y, m_hat], laid out as extra positions (12 response plus 12 memory in the toy). The critic runs J once over all positions and takes one plain mean. It is not antisymmetrized, has no soft-min and has no separate memory pool.

The plain and memory forms are deliberately different. That is what the evidence settled, so they are not unified. The one requirement is that the critic sees the memory: a blind critic leaves memory error at about 1.33, while a visible one reaches 0.0126.

## The generator ("shared-net", rank 16, f384)

Each adapted projection keeps its own rank-16 down and up projections, with up initialized to zero, and its own small router into one shared [256, 4] particle bank. All projections share one mixing MLP of width 384 that turns [h, z] back into a rank-16 update. Sharing the expensive part lets the net be wide (384) without multiplying it by the number of projections.

Rank stays 16 by Mikkel's call on Dec 9. Rank 24 scored better in the toy (0.0613 against 0.0693) at 17.4M parameters and remains available.

## The game around it (unchanged)

- Fresh games use ParticleGAN 0.18.0 and `unified_v20`. The architecture results below used 0.17.0 and `unified_v17` and have not been regraded.
- Relativistic logistic losses, the b_cap gradient penalty and the particle prior, all stock.
- Sigma fixed at 0.15, response scale 1, RAW weights with no EMA.
- The training pool is the original backbone states only. MSE, KL and cosine are diagnostics, never objectives.

## Why it wins

All numbers are paired MSE on the frozen paired toy (lower is better), re-settled under ParticleGAN 0.17.0.

| Construction | Paired MSE | Note |
|---|---|---|
| joint-memvis (memory form) | **0.1038** (n=6) | memory 0.0126; better than joint2 on all six seeds |
| joint2 (plain form) | 0.1073 to 0.1080 | reproduces its pre-upgrade number |
| single-pass + mean | 0.1164 | antisymmetry is load-bearing |
| comparator + soft-min | 0.1203 | pooling does not stack on the comparator |
| joint-softmin (shipped Dec 8) | 0.1421 | collapsed under 0.17.0 |
| joint-softmin-memvis | 0.1414 | collapsed under 0.17.0 |
| global flattened view | 0.3786 | per-position structure is load-bearing |

The soft-min advantage that crowned the Dec 8 stamp belonged to the 0.16.2 era. Under 0.17.0 the mean-pooled comparator is the stable winner. The generator geometry comes from the architecture toy (A-v11, 0.0693) and is the only geometry with real-model evidence: it is the kvothe challenger's geometry, which beat the incumbent on the frozen fleet panel at every strength.

## What changed against the shipped stamp

| | Shipped (`particle-joint-1600-v1`) | Winner (`particle-joint2-r16-v1`) |
|---|---|---|
| Pooling | soft-min, T = 0.5 | plain mean |
| Plain form | single pass, learned zero | antisymmetrized, exact zero |
| Memory form | inside the soft-min pool | single-pass mean over all positions |
| Generator | gmix record values | shared-net rank 16 / f384, bank [256, 4] |
| Library | ParticleGAN 0.16.2 | ParticleGAN 0.17.0, unified_v17 |

## Limits of this port

- The reference toy code (`code/toy_paired_lb.py`) was not reachable from the cloud, so the port follows the spec's text. The critic formulas are stated exactly in the spec.
- "Shared-net" is read as a per-projection down, router and up with one shared width-384 mixing MLP. That reading matches the spec's 11,701,728-parameter count arithmetically (the count splits into whole rank-16 projections only when routers are per-projection), but the 100-branch Anima layout itself was not available to confirm it.
- No model was retrained. This changes code and stamps only.
