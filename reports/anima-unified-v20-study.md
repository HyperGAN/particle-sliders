# Anima Raw ParticleGAN `unified_v20` Slider Study — Living Report

**Last Updated:** 2026-12-15T06:47:38Z  
**Base Branch:** `origin/develop` (`particlegan==0.18.1`, `unified_v20`, RAW weights, `ema_decay=None`)  
**Base Model & Sampler:** `circlestone-labs/Anima:turbo-v1.1`, `512×512`, Euler 10 steps, CFG 1.0, shift 3.0  
**Checkpoints Evaluated:** `t ∈ {64, 128, 256, 448, 768, 1024, 1536, 2048}` (4.5× overtraining, constant LR)

---

## 1. Live Status & Executive Findings

- **Campaign Progress:** `0` completed evaluation receipt(s) (`0/9` planned primary configs completed).
- **OpenAI Decision API Budget (`psf-budget-ledger-v1`):** `$0.0000` spent / `$20.00` hard cap (`0` paid calls).
- **Current Leader:** _Pending first completed run (Wave 1: `A_baseline_joint2` vs `B_raw_v20_minimal`)._
- **Overtraining Monotonicity Verdict:** _Pending evaluation._

> [!NOTE]
> This report is compiled deterministically from `reports/anima-unified-v20-study/runs/*.json` via `research/anima_raw_v20/update_report.py`. Raw full-resolution PNGs, checkpoints (`.safetensors`), and OpenAI call receipts stay off-git under `/nvme/dev/hypergan/runs/anima-unified-v20-study/` and are referenced by SHA-256.

---

## 2. Experiment Matrix & Frozen Provenance

| Wave | Config ID | Concept | Status | Formulation / Knobs | Prior | Teacher Cache SHA | GPU | Wall (min) | Purpose |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | `A_baseline_joint2` | `candlelit` | queued | Joint2Game (softmax router, sigma=0.15, 20-iter SN antisym critic) | Table [256, 4] (dense softmax) | — | — | — | Current origin/develop Anima baseline |
| 1 | `B_raw_v20_minimal` | `candlelit` | queued | RawV20Game (zero special cases, plain norm-less critic, sigma=0) | particles, N=256, z=4, sigma_rel=0.0 | — | — | — | Simplest zero-special-cases raw unified_v20 baseline |
| 2 | `C_raw_v20_N2048` | `candlelit` | queued | RawV20Game (plain norm-less critic) | particles, N=2048, z=4, sigma_rel=0.0 | — | — | — | Knob 1: 8x more particles (sparse row updates) |
| 2 | `D_raw_v20_mog` | `candlelit` | queued | RawV20Game (plain norm-less critic) | mog, N=400, z=4, sigma_rel=0.025 | — | — | — | Knob 2: native ParticleGAN MoG prior |
| 3 | `E_raw_v20_z32` | `candlelit` | queued | RawV20Game (plain norm-less critic) | particles, N=256, z=32, sigma_rel=0.0 | — | — | — | Knob 3: 8x larger latent z_dim |
| 3 | `F_raw_v20_mog_z32` | `candlelit` | queued | RawV20Game (plain norm-less critic) | mog, N=400, z=32, sigma_rel=0.025 | — | — | — | Combo 1: MoG + larger z_dim |
| 4 | `G_raw_v20_mog_N2048_z32` | `candlelit` | queued | RawV20Game (plain norm-less critic) | mog, N=2048, z=32, sigma_rel=0.025 | — | — | — | Combo 2: MoG + more particles + larger z_dim |
| 4 | `H1_raw_v20_noprior` | `candlelit` | queued | RawV20Game (plain norm-less critic, deterministic LoRA) | none (ablation control) | — | — | — | Control ablation: isolates direct-prior vs norm-less critic |
| 4 | `H2_raw_v20_sigma015` | `candlelit` | queued | RawV20Game (plain norm-less critic, noise_sigma=0.15) | particles, N=256, z=4, noise_sigma=0.15 | — | — | — | Control ablation: isolates noise-residual injection |

---

## 3. Main Leaderboard

**Primary Metric:** `CaseScore(c, s) = 100 * max(0, E_on - E_off) * Q`, where `Q = min(1 - A_overcook, max(0, 1 - max(0, A_overcook - A_off)/0.35), matched_scene, identity_preserved, background_preserved, 1[struct=pass])`. Calibrated `α*` is selected exclusively on the 4-case `search` split (zero heldout leakage) and frozen for the 8-case `heldout` split.

### 3.1 Calibrated Operating Point (`α*` Frozen From `search`)

_No completed evaluation runs yet. Leaderboard rows will populate automatically as runs finish._

### 3.2 Fixed Unit Scale (`s = 1.0`)

_No completed evaluation runs yet. Leaderboard rows will populate automatically as runs finish._

---

## 4. Trajectory & Overtraining Plots

_Plots (`trajectory_composite.png`, `trajectory_components.png`, `scale_monotonicity.png`, `pareto_effect_quality.png`) will appear here automatically after the first evaluated run._

---

## 5. Per-Checkpoint Detailed Trajectory Tables & Tier J0 Diagnostics

_Per-checkpoint trajectory breakdowns will populate once runs are evaluated._

---

## 6. Tier J2 Blinded Pairwise Head-to-Head & Native 256×256 Tile Audit

_Tier J2 confirmatory `gpt-4.1` order-swapped pairwise and 256×256 native tile audits run on finalists after primary screening._

---

## 7. Visual Sample Grids (Compact 256px JPEG Contact Sheets)

_Compact 256px JPEG contact sheets (<120 KB each) for overtraining filmstrips, scale sweeps, and head-to-head comparisons will populate once Colab renders are downloaded._

---

## 8. Run Log & Observations

- _Initialized living report scaffold. Ready for pre-flight sanity probe and Wave 1 (`A_baseline_joint2`, `B_raw_v20_minimal`)._
