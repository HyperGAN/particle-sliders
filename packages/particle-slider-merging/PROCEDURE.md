# Champion Procedures v4.2 & v4.3 — Particle Slider Merging

**Lane:** Particle Slider Merging Leaderboard (`slider_seat` / `merge`)
**Production Default Solver:** `particle_slider_merging.solver.fit_branch` (`DEFAULT_PROCEDURE = "v43"` → `particle_slider_merging.v43.fit_branch_v43`; backwards-compatible `method="v42"` preserved in `particle_slider_merging.v42`).

> **Evidence Rule:** A claim without a result file on disk (`packages/particle-slider-merging/results/iter*.json`) does not exist. All leaderboard standings, ledger rows, and Forge readouts are compiled strictly from verified, finite JSON artifacts with recorded SHA-256 digests.

---

## 1. Target Adapter Architecture (Real Anima 224-Branch `routed-v1` / `alpha-v2`)

Real-weight validation targets full 224-branch Anima routed particle sliders (`anima-turbo-routed-particles-v1` / `alpha-v2`):

- **Base model:** `circlestone-labs/Anima` (Turbo v1.1, rev `f973fc41ec7545364ac9776c2440285f43ff2a30`) + tokenizers (`circlestone-labs/Anima-Base-v1.0-Diffusers`, rev `073c3a9db359c31ad0e8aa268d15775473c2176c`), 10-step Euler denoising, CFG 1.0, shift 3.0.
- **224 attention linear targets:** `transformer_blocks.{0..27}.{attn1,attn2}.{to_q,to_k,to_v,to_out.0}` (`28 × 2 × 4 = 224`), grouped into seven 32-branch ranges: `0–31`, `32–63`, `64–95`, `96–127`, `128–159`, `160–191`, and **hardest range `192–223`** (final 4 blocks `24–27`).
- **Per-branch geometry:** `rank = 8`, `particles = (128, 4)`, `router: 8 → 16 → 16 → 16 → 4` (`LeakyReLU(0.2)`), `net: 12 → 48 → 48 → 48 → 8` (`LeakyReLU(0.2)`), `D_out = 2048` across all 224 branches, `D_in = 2048` (168 branches) or `1024` (56 `attn2.{to_k,to_v}` branches).
- **Exact forward pass:**
  ```text
  u     = x.float() @ W_d.T
  w     = softmax((router(u) @ P.T) / sqrt(4))
  z     = w @ P
  delta = (net([u, z]) @ W_u.T) * (alpha / 8.0) * strength
  ```
- **Real checkpoint pool (32 public `routed-v1` checkpoints on Hugging Face):**
  - Primary 6 distinct concepts (`ntc-ai/anima-particle-sliders`): `moonlit`, **`dusk` *(canary)***, `candlelit`, `bad-intent`, `afterimage`, `final-form`.
  - Additional 26 distinct trained checkpoints (`ntc-ai/anima-final-boss-research`): `soft-floor45-raw192`, `strong-boss-45-mix35-raw192`, and 24 `vibe12/<variant>/RAW000192.safetensors` checkpoints for full **N=10** real-weight batteries.

---

## 2. The 7 Mandatory Stages of Procedure v4.2 (`iter210`)

1. **Block-union (never weight-average):**
   Combine $N$ routed particle sliders as independent `CompactBlock` sub-branches inside one `CompactBranch` feeding a shared low-rank projection (`reduce` → `up`), never averaging weights across sliders. Each block $j \in \{0,\dots,N-1\}$ remains independently addressable so per-slider strength rescaling `forward(x, strengths=...)` works end-to-end without refitting.
2. **Attention-mass-weighted particle clustering:**
   Measure empirical softmax routing mass across each source's particle cloud on calibration down-projections (`attention_mass`) and cluster the union codebook via deterministic weighted Lloyd iterations (`weighted_centers`).
3. **Gradient-importance hidden pruning:**
   Score each hidden unit in the 3-layer `LeakyReLU(0.2)` feature MLP via first-order Taylor saliency $|a \odot \nabla_a \|W_u h\|_F^2|$ (`important_units`) and prune to the branch's hidden width budget.
4. **Per-source $W_d$ rank factorisation:**
   Factor each source's down projection independently via SVD (`W_d ≈ expand @ down`, rank `budget.down`). Never share a single $W_d$ basis across sliders.
5. **Per-branch anchored ridge / TSVD refit:**
   Fit the shared output projection to minimize ensemble reconstruction error **plus** per-branch anchor losses pinning every individual block $j$'s output to its true target $T_j$:
   $$\min_{W}\; \frac{\|F W - \sum_{j=1}^{N} T_j\|_F^2}{\|\sum_{j=1}^{N} T_j\|_F^2 + \varepsilon} + \lambda_{\text{anchor}} \sum_{j=1}^{N} \frac{\|F_j W_j - T_j\|_F^2}{\|T_j\|_F^2 + \varepsilon} + \lambda_{\text{ridge}} \|W - W_{\text{prior}}\|_F^2$$
   - **Target-energy normalization is mandatory** so weak/canary sliders (such as **Dusk**) are never sacrificed to optimize a high-energy partner ("mirage merge").
   - **Ridge / TSVD conditioning is mandatory** — plain unconditioned least-squares (`pinv` / plain LS) explodes under collinear probes (observed down to `-28.6`).
6. **Scalar alpha check:**
   Verify/select a **single scalar** $\alpha$ checking both ensemble and worst-branch retention via FP64 moments (`retention(moments, alpha)`). Vector alpha is permanently killed.
7. **Worst-first repair + optional scaled FP8 storage:**
   - **Worst-first repair:** Iteratively upgrade the lowest-retaining branches across all 224 branches along a configurable budget ladder (`compact → medium → gentle → high → exact_union`) up to a `floor_target` (e.g. `0.98`) under an explicit `repair_cap` / size budget, specifically closing the hardest range (`192–223`).
   - **Scaled FP8 storage (optional):** Quantize tensors to `torch.float8_e4m3fn` paired with explicit FP32 scale factors (`quantize_scaled_fp8` / `dequantize_scaled_fp8`) and verify round-trip retention. **Unscaled FP8 is permanently killed.**

---

## 2.5 Procedure v4.3 (`iter215`, Production Default in `particle_slider_merging.v43`)

Procedure v4.3 is a strict, zero-killed-family extension of Procedure v4.2 shipped directly in `particle_slider_merging/v43.py` (and wired as the default in `particle_slider_merging.solver.fit_branch` and `merging.candidate.DefaultCandidate`):

- **Small-$N$ ($N \le 3$ or `exact_union=True`) — Exact Procedure v4.2 + `per_row` Scaled FP8 Delegation:**
  - `fit_branch_v43` delegates directly to `fit_branch_v42` (0.0000 regression on $N=2$ held/audit, $N=3$ held/audit, strength rescaling, and standalone opposing-sign $N=3$ triple crossings).
  - `roundtrip_branch_v43` delegates directly to standard `per_row` scaled FP8 (`roundtrip_branch_scaled_fp8` + `per_row` codebook).
  - `fp8_guarded_repair_score_v43` returns pure FP32 `worst_score` immediately (pure v4.2 repair, zero overhead).
- **Large-$N$ ($N \ge 4$) — Minimax Ridge-CV + Leak-Free 3-Way FP8 Gate + OOF Exact Full-Space `G_U` FP8 Repair Guard:**
  1. **3-fold leak-free strided-Gram ridge CV + 2-pass minimax anchoring + activation-covariance-weighted `up`-SVD (`fit_branch_v43`):**
     Summarizes block features and QR targets on `x_train` into 3 strided fold Gram matrices, selects ridge across `(3e-4, 1e-3, 3e-3, 1e-2, 3e-2)` with a conservative `ridge >= 1e-3` tie-break within `tol=1e-3` (guarding unseen audit draws), boosts lagging sliders via 2-pass minimax residual weighting, and factors `up`/`reduce` in the activation-covariance metric before strictly scalar `alpha` verification.
  2. **Leak-free 3-way `x_train`-only scaled FP8 gate (`roundtrip_branch_v43`):**
     Selects per branch strictly on `x_train` among (a) unfitted `per_row` scaled FP8, (b) `group_32_pure` scaled FP8 with lossless diagonal `up`/`reduce` equilibration, and (c) `group_32_refit` (2-stage post-quantization anchored ridge compensation gated on a 20% out-of-fold inner-val slice + 5% activation jitter + relative-move trust region).
  3. **OOF + 5% jitter exact full-space `G_U` FP8-guarded worst-first repair (`fp8_guarded_repair_score_v43`):**
     Splits `x_train` deterministically 80/20 (`x_fit`/`x_oof`), fits `roundtrip_branch_v43` only on `x_fit`, and evaluates mathematically exact full-`d_out`-space retention via `G_U = up_q^T up_q` (capturing 100% of orthogonal `up.weight` FP8 quantization noise) on `x_oof` and 5% jitter (`min(oof, oof_jitter)`). Branches below `fp8_floor` (default `0.955`) are upgraded by 1 rung by `worst_first_repair`; passing branches finalize once on full `x_train` and populate `fp8_cache`.

---

## 3. Frozen Metrics & Success Bars

Retention for predicted delta $\hat{y}$ against ground-truth delta $y$ at scalar gain $\alpha$ is defined identically across toy and real weights via FP64 moments:

$$\text{retention}(\hat{y}, y; \alpha) = 1 - \frac{\|\alpha \hat{y} - y\|_F^2}{\|y\|_F^2}$$

### 3.1 CPU Toy Benchmark (`merging/v7.py`)
- **Frozen metrics:** `per_slider_retention_mean`, `per_slider_retention_worst`, `cross_interference`, `unrelated_drift`, `merged_size_vs_single`, `merged_size_vs_summed`, `oracle_gap`.
- **Fresh-seed discipline:** Tune hyperparameters **only** on dev seed sets; validate untouched fresh seed sets and multi-seed-set replication (up to 17 seed sets).
- **Success bar (at $N=4$ on untouched fresh seeds):**
  - `per_slider_retention_mean >= 0.90`
  - `per_slider_retention_worst >= 0.80`
  - `merged_size_vs_single <= 2.0x`
  - Beats killed naive weight-averaging mean by `>= +0.20`
  - Validated on real 224-branch Anima weights.
- **Reference Board (cofounder baseline targets):**
  - Ensemble-sum (uncompressed upper bound): `~0.976–0.984`
  - Jointly trained oracle (same size): `0.950` ($N=2$) / `0.917` ($N=4$)
  - Naive weight averaging **(KILLED)**: `0.354` ($N=2$) / `0.164` ($N=3$) / `0.086` ($N=4$) / `0.043` ($N=6$)
  - v7 $N=6$ reference on 17th seed set: `0.890` mean / `0.863` worst.

### 3.2 Real Anima 224-Branch Battery (`merging/c15.py` + `merging/iter210_v42_assembled.py`)
- **Frozen metrics across all 224 branches and all 7 ranges (`0–31` .. `192–223`):**
  - `ensemble_retention` (mean, min, p05, `<0.90` count, `<0.98` count)
  - `block_contribution_retention` per slider (explicitly tracking **Dusk** canary!)
  - `size_vs_summed_singles` and `size_vs_single`
  - **Strength rescaling:** end-to-end `(0.5, 1.5)`, `(1.5, 0.5)`, `(0.5, 1.5, 1.0)`, `(1.5, 0.5, 1.5)`
  - **Full $N=10$ battery:** base vs worst-first repair (all ranges incl. hardest `192–223`), scaled FP8 vs unscaled FP8 control, triple crossings, incremental merge-in, unseen audit draws, repair-cap frontier sweep, and activation shift/scale stress.
- **Promotion gates (`export_leaderboard.py:select_anima_champion`):**
  - Only `verdict in {"KEEP", "PASS"}` candidates clearing **all** Gate 1 non-regression floors vs `iter210` (`N=2`/`N=3`/`N=10` FP32, sFP8, audit, rescaling, triple crossings, size) **and** achieving a material Gate 2 win are promoted over `iter210`.

---

## 4. Killed Families (Never Re-Enter)

Every production entry point (`particle_slider_merging.{solver,v42,v43,fp8}`, `merging/candidate.py`, `merging/export_leaderboard.py`) enforces a hard veto against re-entering any killed family:

| Family ID | Description | Why Killed |
| :--- | :--- | :--- |
| `weight_averaging` | Naive, permutation-aligned, TIES, DARE, Fisher, RegMean weight averaging | Collapses routed particle adapters sharply with $N$ (`0.354 → 0.043` on toy; collapses Dusk canary on real weights). |
| `global_only_mirage_refit` | Global sum-only refit without per-branch anchor terms ("mirage merge") | Achieves deceptively high ensemble sum retention while destroying individual slider contributions and strength rescaling. |
| `shared_wd_basis` | Shared $W_d$ basis across sliders | Couples independent slider down-projections; per-source $W_d$ SVD is mandatory. |
| `weighted_refit` | Weighted refit without energy-normalized per-branch anchoring | Underperforms target-energy-normalized per-branch anchored ridge refit. |
| `extended_affine_refit` | Extended affine refit | Overfits calibration probes and degrades held-out / rescaled retention. |
| `plain_ls_refit` | Unregularized LS / `pinv` refit without ridge or TSVD conditioning | Numerically unstable on collinear/rank-deficient activations (explodes to `-28.6`). |
| `vector_alpha` | Per-coordinate / per-channel alpha rescaling | Breaks scalar strength monotonicity and overfits calibration probes. |
| `unscaled_fp8` | Raw cast to FP8 without FP32 scale factors | Destroys dynamic range and collapses per-branch contributions. |

---

## 5. Entry Protocol & Leaderboard Export

1. **Implement a one-change iteration** in `packages/particle-slider-merging/merging/iter<N>_<slug>.py` building on `merging/candidate.py`.
2. **Run CPU toy validation** (`merging/v7.py`, dev + untouched fresh seeds) and **Colab GPU real-weight validation** (`merging/iter210_v42_assembled.py` or iteration script), saving deterministic finite JSON to `packages/particle-slider-merging/results/iter<N>_<slug>.json`.
3. **Export leaderboard, ledger, and Forge evidence:**
   ```bash
   CUDA_VISIBLE_DEVICES="" python3 packages/particle-slider-merging/merging/export_leaderboard.py \
     --results-dir packages/particle-slider-merging/results \
     --emit-forge-evidence \
     --compile-forge
   ```
4. **Verify all CI gates locally (CPU-only):**
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONPATH=packages/particle-sliders-forge/src:. python3 -m particle_sliders_forge validate --strict --bloat-check
   CUDA_VISIBLE_DEVICES="" PYTHONPATH=packages/particle-sliders-forge/src:. python3 -m particle_sliders_forge alignment --require-witness --check-files
   CUDA_VISIBLE_DEVICES="" PYTHONPATH=packages/particle-sliders-forge/src:. python3 -m particle_sliders_forge compile --check
   CUDA_VISIBLE_DEVICES="" python3 scripts/research_ledger.py validate --check-readme
   ```

---

## 6. Verified Measured Summary (On-Disk Artifacts)

Live full standings and SHA-256 receipts are compiled into [LEADERBOARD.md](LEADERBOARD.md), [LEDGER.md](LEDGER.md), and `research/leaderboards/slider_seat-merge.{json,md}`.

### 6.1 CPU Toy Harness (`merging/v7.py`, Untouched Fresh & 17-Seed Replication)

| Iteration | Procedure | Result File (SHA-256) | Fresh `N=4` Mean / Worst (Size) | 17-Seed `N=4` Mean / Worst | 17-Seed `N=6` Mean / Worst | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `iter000` | Procedure v4.2 | `results/iter000_v7_toy.json` (`e9296105d01f`) | `0.9362` / `0.8911` (`1.96x`) | `0.9404` / `0.9071` | `0.9239` / `0.8454` | **BASELINE** |
| `iter215` | Procedure v4.3 | `results/iter215_v7_toy.json` (`efb36278a5f6`) | `0.9384` / `0.8932` (`1.96x`) | `0.9420` / `0.9089` | `0.9253` / `0.8471` | **KEEP** |

- `iter215` matches `v4.2` bit-for-bit at `N=2` (`0.9788`/`0.9706`) and `N=3` (`0.9493`/`0.9260`) with `100% per_row` FP8, clears the `N=4` success bar (`naive = 0.0088`), and improves both FP32 and sFP8 across `N=4, 6, 8` on fresh and 17-seed replication.

### 6.2 Real 224-Branch Anima GPU Battery (`merging/iter210_v42_assembled.py`)

| Iteration | Procedure | Result File (SHA-256) | `N=2` Ens / Dusk / sFP8 / Audit | `N=3` Ens / sFP8 / Rescale | `N=10` Base → Rep (Count, Size) | `N=10` sFP8 (MB) / Audit / Audit+sFP8 / `192–223` sFP8 | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `iter210` | Procedure v4.2 | `results/iter210_v42_anima_real.json` (`b5bedebccdad`) | `0.9974` / `0.9965` / `0.9721` / `0.9754` | `0.9980` / `0.9701` / `0.9750` | `0.1082` → `0.9800` (`129`, `0.611x`) | `0.9218` (`55.25 MB`) / `0.9730` / `0.9258` / `0.9218` | **BASELINE** |
| `iter214` | v4.3-guarded | `results/iter214_v43_guarded_anima_real.json` (`f2485b142d1a`) | `0.9975` / `0.9965` / `0.9183` / `0.9681` | `0.9981` / `0.9519` / `0.9681` | `0.5319` → `0.9801` (`76`, `0.539x`) | `0.9143` (`52.62 MB`) / `0.9727` / `0.9131` / `0.9501` | **REFINE** |
| `iter215` | **Procedure v4.3** *(Shipped Default)* | `results/iter215_v43_champion_anima_real.json` (`e1797f3d8b76`) | **`0.9974` / `0.9965` / `0.9721` / `0.9754`** *(+0.0000 exact)* | **`0.9980` / `0.9701` / `0.9750`** *(+0.0000 exact)* | **`0.5319` → `0.9801` (`79`, `0.544x`)** | **`0.9563` (`53.10 MB`) / `0.9727` / `0.9510` / `0.9631`** | **KEEP (CHAMPION)** |

- **Procedure v4.3 (`iter215`) is the shipped production default** across `particle_slider_merging.solver.fit_branch`, `particle_slider_merging.v43`, `merging.candidate.DefaultCandidate`, and `research/selections/defaults.json`:
  - Clears **10/10 Gate 1 non-regression checks** (0.0000 exact match to `v4.2` on `N=2`, `N=3`, and rescaling) and delivers **3/5 Gate 2 material wins** over `iter210`: **`+0.0345`** N=10 scaled-FP8 min (`0.9218 → 0.9563`, hardest `192–223` `+0.0413` to `0.9631`, `audit+sFP8` `+0.0252` to `0.9510`), **`-50` repairs (`-38.8%`)**, **`-0.0667x` summed size (`-10.9%`)**, and **`-2.15 MB` FP8** (`55.25 → 53.10 MB`).
  - The OOF exact full-space `G_U` guard surgically upgraded literally the exact 4 branches `<0.955` (`b112`, `b121`, `b123`, `b216`) with zero false positives across all 224 branches.
