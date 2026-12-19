# Champion Procedure v4.2 — Particle Slider Merging

**Lane:** Particle Slider Merging Leaderboard (`slider_seat` / `merge`)
**Status:** Initial v4.2 specification & entry contract *(measured numbers populated automatically by `merging/export_leaderboard.py` once CPU toy and Colab GPU real-Anima `results/iter*.json` artifacts land)*.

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

## 2. The 7 Mandatory Stages of Procedure v4.2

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
  - **Full $N=10$ battery:** base v4.2 vs worst-first repair (all ranges incl. hardest `192–223`), scaled FP8 vs unscaled FP8 control, triple crossings, incremental merge-in, unseen audit draws, repair-cap frontier sweep, and activation shift/scale stress.
- **Reference targets (cofounder real-weight benchmarks):**
  - `Moonlit + Dusk + third`: `~0.985` ensemble, `0.91–0.92` min branch, `0.982–0.985` per-slider contrib, `~0.69x` summed singles; strength rescaling `x0.5/x1.5` at `0.992+`.
  - $N=10$ battery with worst-first repair & scaled FP8: min branch closing at `~0.9817`.

---

## 4. Killed Families (Never Re-Enter)

Every candidate in `merging/candidate.py` and `merging/export_leaderboard.py` enforces a hard veto against re-entering any killed family:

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

## 6. Measured Champion Summary

> _Pending real `results/iter*.json` artifacts from CPU toy (`merging/v7.py`) and Colab GPU real-Anima (`merging/iter210_v42_assembled.py`) runs. Once generated, `merging/export_leaderboard.py` writes the live standings to `LEADERBOARD.md`, updates `LEDGER.md`, and compiles `research/leaderboards/slider_seat-merge.{json,md}`._
