# Sampling-invariant slider isolation

`particle_sliders.isolation` and `particle_sliders.isolation_eval` provide
model-independent, sampling-invariant primitives for isolating a slider's
intended edit while keeping unrelated content intact, together with a
pure-Python evaluation scorer that prevents un-matched dial and timing
artifacts.

Both modules live strictly outside the locked ParticleGAN formulation
(`UPSTREAM_LOCKED`) and preserve the shared core's constant-dial inference
contract across image/video diffusion and flow models, causal language models,
and audio/music generators.

## 1. Core boundary and sampling-invariance contract

Every product built on `particle-sliders-core` exports a static RAW adapter
(`particle-sliders-native-inference-v2`, `selection="raw"`, `ema_decay=None`)
applied at inference through additive forward hooks with a constant scalar dial
and exact base bypass at `strength == 0` ([SHARED-CORE-BOUNDARY.md](SHARED-CORE-BOUNDARY.md),
[NATIVE-INFERENCE.md](NATIVE-INFERENCE.md)).

Isolation aligns directly with the repository's Isolation objective (PR #730):

> Minimize unintended change at equal visible effect. Beat an ordinary strength
> sweep and preserve each protected attribute. Allow intended changes such as
> cropping for Close-up.

To satisfy that goal without tying the core to any one network or sampler:

| Seat / mechanism | Admissible in shared core? | Inference / sampling impact |
|---|---|---|
| **`targets` seat** — pre-training residual anchoring (`anchor_target_residuals`) & multi-context counterfactual restoration (`cross_context_*`, `multi_context_adjust`), composable with `teachers.py:lm_faithful_guard_e` | Yes (`slider_seat`) | **Zero.** Standard ParticleGAN training, static RAW export, unchanged constant dial. |
| **`export` seat** — post-hoc non-timed output-matrix calibration (`PairedUpCalibrator`, `calibrated_export`, `apply_calibration`) | Yes (`slider_seat`) | **Zero.** Edits existing `up` / `lora_up` / `lora_B` tensors in place (or reversibly); identical `InferenceSpec`, exact OFF bypass, unchanged constant dial. |
| **Evaluation (`isolation_eval.py`)** — two-stage effect-gated, strength-matched multi-metric scorer with strict category separation | Yes (pure Python stdlib + FP64) | **Zero.** Read-only analysis over generic named effect probes and drift metrics. |
| **Opt-in product strength schedules** (`strength_schedule.py`, `docs/strength-schedules.md`) | Product-owned opt-in only, compared against constant fallback | Changes sampling; must never be mixed into fixed-weight leaderboards. |
| **Runtime activation/step hooks & clock-baked MLP rewrites** (`timing_rule.py`, `universal/auto/reader.py`, `clock_gate.py`, `carrier/*`, `relay/*`) | **No** (`blocked_steering` / host-coupled) | Coupled to diffusion step observability or host-specific module layouts (e.g. Anima Turbo's 10-step shift-3 clock and 56 text K/V projections); breaks structural/early-sensitive edits (*Close-up*, *Candlelit* PR #261) and non-diffusion modalities. |
| **Extra training loss penalties, gradient surgery, EMA, or checkpoint-tail averaging** (`concept/finish/stream.py`) | **No** (`UPSTREAM_LOCKED` / `weight_policy.py`) | Forbidden by `engine.py:UPSTREAM_LOCKED_OVERRIDE_KEYS` and raw-only weight policy (`ema_decay=None`). |

No extra user inputs (masks, protected-feature lists, extra prompts, or manual
per-slider runtime toggles) are introduced. The same rule applies across
concepts and retains meaningful dial control across zero (exact OFF), negative,
weak, strong, and stacked sliders.

---

## 2. Findings from the frozen `research/slider-isolation-lab` audit

Re-analyzing the frozen measurements from `origin/research/slider-isolation-lab`
(`c97e33db`: 95 catalog entries = 85 tested variants + 10 controls over 12 fixed
development scenes per concept on Anima Turbo `fur` and `glass`) quantifies the
exact measurement pathologies flagged in that branch's README:

1. **Clock-baked methods colonized the `weights` category.** Splitting the 85
   non-control variants by actual mechanism yields:
   - **`weights-pure` (30):** 29 genuinely timing-free weight methods + 1
     clock-off compression control (`carrier-plain`).
   - **`weights-clock-baked` (40):** static-weight approximations that bake or
     distill Anima Turbo's 10-step late schedule (`[0,0,0,1.7×7]` or
     `[0,0,0,1.55×4,1.7×3]`) into Joint2's mixing MLP or silence/cancel Anima's
     56 time-invariant text K/V projections. These accounted for 11/12 top
     *Fluffy* and 10/11 top *Stained Glass* fixed-weight entries.
   - **`timing` (11)** and **`combined` (4):** explicit or activation-inferred
     runtime step multipliers during sampling.
2. **Two orthogonal drift factors exist across the six recorded distances.**
   - **Coarse layout (`gram`, `edge`, `low`):** mutually collinear
     (`r = +0.97` to `+0.99`, raw and strength-matched on both concepts). Late
     diffusion gating suppresses these directly (`M_low 0.30–0.41`,
     `M_gram 0.51–0.61`).
   - **Whole-image / semantic identity (`cls`, `clip`):** strongly correlated
     with each other (`r = +0.87` *Fluffy*, `+0.91` *Glass* matched), but only
     weakly coupled to `M_gram` on *Fluffy* (`r = +0.65` with `M_cls`, `+0.30`
     with `M_clip`). `patch` bridges both factors (`rho = +0.93` pooled visual
     scene) and stays `+0.12` to `+0.18` higher than `M_gram` for `timing` /
     `combined` on *Glass*.
   - As a group, the 40 `weights-clock-baked` variants reduce *Fluffy* `M_gram`
     to `0.930` while **worsening** `M_cls` (`1.050`) and `M_clip` (`1.164`) —
     `69.5%` of *Fluffy* `weights` wins worsen `cls`. Headline co-winner
     `relay-mute-140` reaches `M_gram = 0.869` while degrading `M_cls` to
     `1.371 [1.039, 2.133]` (statistically worse than ordinary) and `M_clip` to
     `1.41`; `relay-fit-140` hits `M_cls = 1.081`, `M_clip = 1.23`;
     `polish-paired` hits `M_cls = 1.06`, `M_clip = 1.09`.
3. **Un-matched `gram`-only `Wins` inverted visual preferences.** Against the
   branch's Qwen3-VL-4B-Instruct visual judgments (`n = 6` per task, `n = 12`
   pooled):
   - Old `Wins` correlated **`r = -0.835` (`rho = -0.83`)** with *Glass* visual
     subject preservation and **`r = -0.01`** with *Fluffy* visual effect.
   - `delay3` (*Keep framing*) won `gram < gram_raw` almost automatically, yet
     trailed `raw` on both CLIP probes on 6/12 *Fluffy* seeds (`medD = -0.136`,
     with a single outlier `lynx-1` pulling mean Effect from `0.92` to `1.05`),
     explaining its `2–6` visual fur loss.
   - Two-stage scoring fixes both failures: `medD > 0` achieves
     **12/12 (100%)** sign agreement with Qwen3-VL visual effect across both
     tasks, and conservative head-matched drift `M_cons_head(gram, cls)` flips
     *Glass* visual subject correlation from **`r = -0.84` to `r = +0.79`**
     (`rho = +0.87` pooled preservation) while flagging
     `surg-paired-push-wait3`'s *Glass* subject drop (`cons_head = 0.954`).
4. **Under the fixed scorer, `surg-paired` is #1 among all 30 `weights-pure`
   methods — and `n = 12` is underpowered for certification.**
   - `surg-paired` is the **only** timing-free method beating the ordinary
     curve across all 6 strength-matched distances on both tasks (*Fluffy*:
     `M_gram = 0.931`, `M_cls = 0.796 [0.681, 0.921]` statistically `< 1.0`,
     `M_patch = 0.95`, `M_clip = 0.94`, `M_edge = 0.96`, `M_low = 0.98`;
     *Glass*: `M_gram = 0.901`, `M_cls = 0.856`, `M_patch = 0.92`,
     `M_clip = 0.93`, `M_edge = 0.90`, `M_low = 0.78`; `worst M_gc = 0.931`),
     and holds `gram 0.94 / 0.89`, `cls 0.83 / 0.84` against real `dial119` /
     `dial104` renders. Its low `2/12` and `3/12` headline `Wins` were an
     artifact of comparing a `1.39×` effect slider against un-matched `1.0×`
     raw.
   - Why other timing-free families stalled on `slider-isolation-lab` points to
     concrete engineering bottlenecks rather than a dead end:
     `surgery/anima.py` fit `57,344` parameters from 30 rows across 6 prompts
     (`cv_relative_mse = 0.831` on *Fluffy*, saturating `largest_step = 2.0`),
     `paired/anima.py` ran `cross.py` with `controls = 1` and pixel-wise
     `local = 1.0` (injecting single-partner spatial noise on localized fur),
     and `modal/anima.py` hooked with `prepend=True` (measuring upstream
     residual gaps rather than layer contributions).
   - Across 20,000 paired bootstrap draws (`seed=33312`) on `n = 12`, only
     **`52.4%` (10,475 / 19,999 valid draws)** of *Fluffy* resamples keep the
     7-dial ordinary curve strictly monotone (`95.2%` / `19,039 / 20,000` on
     *Glass*), and `0/30` `weights-pure` arms reach `CI95_hi(M_gc) < 1.0` on
     both concepts — reinforcing the need for a larger held-out confirmation
     panel (Section 6).

---

## 3. Intent-vs-nuisance signal hypothesis and mechanism specifications

A frozen paired training example `(neutral, target)` can leak unintended change
at three distinct stages. `particle_sliders.isolation` addresses each stage
with a separate, composable, sampling-invariant primitive:

1. **Small-amplitude collateral drift in `target - neutral`** (e.g. subtle
   background tinting, sign/text wobble, or low-amplitude identity shifts
   outside the main edit region) is separated by per-position residual energy
   against the lower-bulk quantile (`anchor_target_residuals`, `targets` seat).
2. **Prompt-context washout in `target - neutral`** (where adding a concept
   phrase attenuates or rotates the neutral prompt's own scene/subject contrast
   at the same state) is separated by same-state counterfactual contrasts
   against $K \ge 3$ partner prompts (`cross_context_*` /
   `multi_context_adjust`, `targets` seat).
3. **Post-training adapter spillover** (directions in the trained adapter's
   response residual $r = \hat{y} - n$ orthogonal to the cleaned paired edit
   $d = t - n$) is separated via linearized output-matrix Jacobian projection
   (`PairedUpCalibrator` / `calibrated_export`, `export` seat).

These compose cleanly with `particle_sliders.teachers.lm_faithful_guard_e`
(explicit orthogonal leak-axis deflation with blend guard) whenever a known
nuisance direction is also declared.

### 3.1 `targets` seat: `anchor_target_residuals`

```python
from particle_sliders.isolation import anchor_target_residuals

cleaned_target = anchor_target_residuals(
    target, neutral,
    quantile=0.55,
    scale=0.25,
    channel_axis=1,
    min_norm=1e-8,
)
```

- **Shapes & domains:** Accepts 2D `[B, C]`, 3D `[B, C, P]` or `[B, P, C]`,
  4D `[B, C, H, W]`, and 5D `[B, C, F, H, W]` via arbitrary `channel_axis`.
  Norms are computed in FP32 and the output preserves exact input shape, dtype,
  and device (CPU or CUDA).
- **Equations:** Move `channel_axis` to the last axis and flatten non-batch
  spatial/token axes to `[B, P, C]`. For 2D inputs (`P = 1`) or
  `quantile <= 0`, return `target.clone()` unchanged. Otherwise compute
  per-position residual energy $e_{b,p} = \|T_{b,p} - N_{b,p}\|_2$ in FP32 and
  row quantile $q_b = \operatorname{Quantile}_{\text{quantile}}(e_b)$. For rows
  with $q_b \le \text{min\_norm}$ (clean teachers where most positions are
  invariant), return the row bit-exact unchanged. Otherwise apply firm deadzone
  shrinkage with lower cutoff $l_b = (1 + \text{scale})\,q_b$ and upper cutoff
  $u_b = (1 + 3 \cdot \text{scale})\,q_b$:
  $$w_{b,p} = \operatorname{clamp}\!\left(\frac{e_{b,p} - l_b}{u_b - l_b},\; 0,\; 1\right), \qquad T^{\text{clean}}_{b,p} = N_{b,p} + w_{b,p}\,(T_{b,p} - N_{b,p}),$$
  pinning residuals below $l_b$ to $N$ while leaving residuals above $u_b$
  completely unattenuated.
- **Falsifiable failure prediction:** Cannot separate collateral drift whose
  per-position residual norm equals or exceeds the intended concept edit norm,
  and is a deliberate no-op on single-position 2D `[B, C]` vectors.

### 3.2 `targets` seat: counterfactual cross-context restoration

```python
from particle_sliders.isolation import (
    CrossContextRule,
    cross_context_delta,
    cross_context_correction,
    symmetric_pair_correction,
    multi_context_adjust,
)
```

- **Inputs:** Same-state frozen responses $(n, p)$ for prompt $c$ and one or
  more partner pairs $(n'_k, p'_k)$ for prompts $c'_k$ evaluated at the exact
  same latent/timestep (diffusion/flow) or aligned prefix/history (LLM/audio).
  Supports 2D, 3D (`channel_axis=1` or `-1`), 4D, and 5D tensors on CPU or
  CUDA.
- **Rule parameters:** `CrossContextRule(amount=1.0, radial=0.75,
  interaction=0.0, local=0.25, guard=0.25, cap=0.6875, min_scale=1e-8)`.
- **Equations (per partner, reshaped to `[B, T, C]` with channels last):**
  - Paired edit and half-contrasts:
    $$d = p - n, \qquad a = \tfrac{1}{2}(n - n'), \qquad b = \tfrac{1}{2}(p - p').$$
  - Position-pooled inner products with `local` $\in [0, 1]$:
    $$\operatorname{pool}(v) = (1 - \text{local})\,\bar{v} + \text{local}\,v, \qquad \text{aa} = \operatorname{pool}(\langle a, a \rangle),\; \text{bb} = \operatorname{pool}(\langle b, b \rangle),\; \text{ab} = \operatorname{pool}(\langle a, b \rangle).$$
  - Axial dilution recovery (`along_a`) and rotation-safe radial length
    recovery (`along_b`):
    $$\text{along\_a} = \frac{\max(0, \text{aa} - \text{ab})}{\text{aa} + \varepsilon} a, \qquad \text{along\_b} = \max\!\left(0, \sqrt{\frac{\text{aa} + \varepsilon}{\text{bb} + \varepsilon}} - 1\right) b$$
    $$\text{loss} = \operatorname{lerp}\!\big(\operatorname{lerp}(\text{along\_a}, \text{along\_b}, \text{radial}),\; a - b,\; \text{interaction}\big).$$
  - Intentional-erasure guard and edit-norm cap:
    $$\text{slope} = \frac{\max(0, \text{ab})}{\text{aa} + \varepsilon}, \qquad \text{trust} = \frac{\text{slope}^4}{\text{slope}^4 + \text{guard}^4}, \qquad \text{loss} \leftarrow \text{amount} \cdot \text{trust} \cdot \text{loss}$$
    $$\Delta = \min\!\left(1,\; \text{cap}\,\sqrt{\frac{\sum_\tau \|d_\tau\|^2}{\sum_\tau \|\text{loss}_\tau\|^2 + \varepsilon}}\right) \text{loss}, \qquad p_{\text{clean}} = p + \Delta.$$
- **Multi-partner averaging (`multi_context_adjust`):** Averages $\Delta$ over
  $K \ge 1$ partner prompts (recommended $K \ge 3$ with moderate `local = 0.25`)
  instead of $K = 1$ with pixel-wise `local = 1.0`, suppressing single-partner
  spatial noise that degraded *Fluffy* (`M_gram = 1.16` in `paired`).
- **Exact algebraic invariants:**
  1. Null edit ($p = n$) $\implies \Delta = 0$.
  2. Identical partner ($(n', p') = (n, p)$) $\implies \Delta = 0$.
  3. Pure context-independent edit ($p - n = p' - n'$) $\implies \Delta = 0$.
  4. Complete erasure ($p = p'$) $\implies \text{trust} = 0 \implies \Delta = 0$.
  5. Exact recovery of linear attenuation $p = (1 - f)n + c$ when
     `radial=0, guard=0, cap=2`.
  6. `symmetric_pair_correction` enforces exact zero-mean shift
     ($\Delta_0 + \Delta_1 = 0$).
- **Falsifiable failure prediction:** Cannot remove *context-independent shared
  drift* added identically across all prompts (where $a = b \implies \Delta = 0$),
  degrades localized edits if run with $K = 1$ and `local = 1.0`, and can
  under-correct if a concept alters context strongly enough to drop `slope`
  below `guard`.

### 3.3 `export` seat: non-timed output-Jacobian calibration

```python
from particle_sliders.isolation import (
    CalibrationConfig,
    CalibrationExample,
    PairedUpCalibrator,
    calibrated_export,
    apply_calibration,
    extract_up_sites,
)

with calibrated_export(adapter, examples, validation=val_examples, config=CalibrationConfig()) as report:
    # Export standard static RAW artifact; weights revert automatically on exit.
    export_raw(adapter, path)
```

- **What changes vs stays untouched:**
  - **Changes:** Only the existing output projection weights (`up.weight` on
    `SharedNetBranch`/`SharedNetAttentionAdapter`/`SharedNetProjection`/
    `routed_mixer.Branch`, `lora_up.weight` on `LoRANetwork`/`LoRAModule`
    including `Linear`/`1×1 Conv1d`/`1×1 Conv2d` of heterogeneous ranks and
    `TinyParticleProjection`, `lora_B` on PEFT `LoraLayer`, or explicit
    non-aliased floating `params`).
  - **Untouched:** Frozen base model, `down` projections, routers,
    `SharedMixingNet`, particle bank, tensor shapes/dtypes, `InferenceSpec` /
    `INFERENCE_V2` schema, exact `strength == 0` OFF bypass, and constant-dial
    forward pass.
- **Key stability upgrades over `isolation/paired_export/`:**
  1. **Adapter- and rank-agnostic discovery (`extract_up_sites`):** supports
     arbitrary ranks, heterogeneous LoRA/Conv layers, and CPU or CUDA devices;
     rejects storage-aliased parameters.
  2. **QR-orthonormal column basis (`basis="qr_normalized"` default, plus
     `"right_mul"` ablation):** avoids ill-conditioned right-multiplication
     $U M$ when $U$ has small singular values, projecting updates in an
     orthonormal column basis $Q$ of $U$.
  3. **Group-K-fold cross-validation + CV null-fallback gate:** fits branch
     scales and within-branch corrections on grouped prompts over `(alphas,
     ridges)` and returns exact identity (`fallback="identity"`) whenever
     `cv_relative_mse >= 1.0 - min_cv_improvement` (default `0.02`).
  4. **Per-branch operator-norm trust clamp + global RMS trust clamp:** bounds
     each branch's relative operator-norm move (`max_branch_op=1.0`) before the
     global RMS cap (`max_rms=0.5`), preventing a single underdetermined branch
     from exploding.
  5. **Optional nonlinear validation damping:** evaluates `damp_candidates =
     (0.0, 0.25, 0.5, 0.75, 1.0)` on held-out nonlinear forward calls,
     enforcing `min_gain_ratio=0.95` before committing.
  6. **Transactional rollback:** `calibrated_export` always restores original
     weights in `finally`; `apply_calibration` commits in place and rolls back
     on any exception.
- **Falsifiable failure prediction:** Collapses cleanly to identity via the CV
  null-fallback gate when calibration prompt count is too small or too
  heterogeneous for linear residual directions to transfer across prompt
  groups, and cannot remove framing/subject drift already present inside
  `target - neutral` unless targets are cleaned first in the `targets` seat.

### 3.4 Pure-Python strength-matched evaluation: `particle_sliders.isolation_eval`

```python
from particle_sliders.isolation_eval import (
    ArmCategory,
    EvalConfig,
    score_concept,
    score_suite,
    rank_leaderboard,
    score_lab_dump,
)
```

Implemented in **100% Python stdlib + FP64** (zero `torch`, `numpy`, or GPU
dependencies), accepting arbitrary named `effect_probes` and `drift_metrics`:

1. **Strict `ArmCategory` taxonomy:** `weights-pure`, `weights-clock-baked`,
   `timing`, `combined`, `control`. Only `weights-pure` is eligible for core
   sampling-invariant ranking; timed and clock-baked arms live in separate
   tables.
2. **Fixed-knot piecewise-linear dial matcher (`match_ordinary_curve`):**
   Evaluates segments on half-open `[0, 1)` for `idx < D - 2` and closed
   `[0, 1]` for `idx == D - 2`, eliminating exact-knot duplication (e.g.
   `report.py:109` marking `strength == 1.0` as 2 brackets) while still
   flagging genuine non-monotonic multi-brackets, and interpolates **all**
   declared `drift_metrics`.
3. **Outlier-resistant multi-probe effect gate (`passes_effect_gate`):**
   Requires `mean_strength >= 0.95`, `min_probe_ratio >= 0.90`,
   `positive_on_all >= ref_positive_on_all`, `trimmed_strength >= 0.95` (drop
   min/max paired seed delta when `n >= 4`), and `lost_frac <= 1/12` (seeds
   with `eff_raw > 0.5` dropping below `0.5 * eff_raw`), while always reporting
   `median_effect_delta` (with optional strict `require_positive_median_delta`).
4. **Strength-matched multi-metric preservation & worst-concept floor:**
   Computes per-metric matched drift ratios, `matched_worst_drift = max_d M_d`,
   and conservative per-probe `conservative_head_drift = max_{p,d} M_{p,d}`,
   then aggregates across concepts by worst-concept floor (`max` over concepts)
   requiring the effect gate to pass on **every** concept.
5. **Prompt-grouped paired bootstrap CIs (`seed=33312`, `draws=20000`):**
   Resamples by prompt `"group"` (keeping repeated seeds of a prompt together),
   reports `valid_resamples`, `bracketed_resamples`, and
   `monotone_dial_resamples`, and awards `verified_beat` only when the effect
   gate passes and `CI95_hi(matched_worst_drift) < 1.0` on every concept.
6. **Fixed secondary dominance counts (`joint_counts_v2`):** Requires
   `all(cand_eff > 0)`, `all(cand_eff >= raw_eff)`, and
   `all(cand_drift < raw_drift)` across all primary `drift_metrics`, screened
   against every supplied ordinary dial.
7. **Direct `slider-isolation-lab` replay helper (`score_lab_dump` / CLI):**
   Scores frozen `fur.json`, `glass.json`, and `methods.json` dumps directly
   through `python -m particle_sliders.isolation_eval`.

---

## 4. Cost accounting and cross-modality assumptions

### Separate cost accounting

| Mechanism | Training cost | Calibration cost | Extra artifact storage | Peak extra RAM/VRAM | Inference runtime overhead | Extra model calls at inference |
|---|---|---|---|---|---|---|
| `anchor_target_residuals` | 0 extra forwards (one vectorized norm + quantile per cached target tensor) | 0 | **0 bytes** | One target-sized FP32 buffer | **0** | **0** |
| `multi_context_adjust` ($K$ partners) | $K$ frozen teacher forwards per state (or 0 extra forwards when reusing a shared-state partner batch) | 0 | **0 bytes** | $O(K \times \text{response size})$ | **0** | **0** |
| `PairedUpCalibrator` / `calibrated_export` | 0 | 1 differentiable forward + 2 VJP backward passes per calibration example + small ridge solve over $(B, r)$ | **0 bytes** (same `up` shapes/dtypes) | $O(\text{examples} \times \sum_j r_j^2)$ small projected Jacobian matrices | **0** | **0** |
| `isolation_eval` | 0 | 0 | 0 | Pure Python lists (<50 MiB) | **0** (`0.64s`/concept at 20k draws; `1.9s` at 2k / `18.0s` at 20k for 92 methods × 2 concepts) | **0** |

### Cross-modality assumptions (recheck per product — never infer from Fluffy + Glass alone)

| Modality / product family | Native response shape | What transfers directly | Assumptions product owner must verify |
|---|---|---|---|
| **Image / video diffusion & flow** (Anima, Flux, Illustrious XL, Supra, Krea2, Ming, Iris, Qwen Image, Z-Image, LTX 2.5, MiniMax H3) | 4D `[B, C, H, W]` or 5D `[B, C, F, H, W]` (`continuous_field`) | All 3 primitives + `isolation_eval` | Neutral, positive, and partner prompts share the exact noisy latent and timestep (and CFG branch policy). Test both texture/style and framing/early-sensitive concepts (*Close-up*, *Candlelit*). |
| **Causal LLMs** (Glimmer, Qwen3.5, Qwen4, Tiny Aya, Gemma 4, Inkling 2 Mini) | 2D `[B, D]` (`continuous_vector`) or 3D `[B, T, D]` (`continuous_packed`) | `cross_context_*`, `PairedUpCalibrator` (all ranks/LoRA/SharedNet), `isolation_eval` (e.g. target logit/rubric probe + KL/neutral-probe drift) | `anchor_target_residuals` is a no-op on 2D `[B, D]` single-position readouts and applies only to multi-token 3D `[B, T, D]` responses. Partner prompts must align at the same answer/continuation position with causal KV semantics preserved. |
| **Audio / music & speech** (YuE2, Music3, Sophon, VoxCPM2) | 2D `[B, D]` or 3D `[B, T, D]` | `cross_context_*`, `PairedUpCalibrator`, `isolation_eval` (e.g. CLAP/concept probe + speaker/lyric/chroma drift) | Neutral and treated pairs must share lyrics/speaker/semantic history; verify calibration on the stage that actually owns the adapter (semantic LM vs acoustic decoder). |

---

## 5. Verification results (synthetic CPU & frozen-data replay)

> **Explicit evidence boundary:** Every training/calibration number below is from
> **synthetic CPU** benchmarks (no pretrained image/audio/LLM rendering host),
> and every `fur`/`glass` number is a **pure-Python replay** of the frozen
> measurements published on `origin/research/slider-isolation-lab` (`c97e33db`).
> Synthetic probes can falsify a broken mechanism before GPU spend; they earn
> **no real-image leaderboard rank** without native renders.

### 5.1 Synthetic CPU multi-compartment & context-washout probe (`research/probes/core/test_isolation_primitives.py`)

Strictly **synthetic** 4-compartment + broad context-washout + shared
collateral-drift CPU benchmark running stock `Joint2Game` +
`SharedNetAttentionAdapter` (`particlegan==0.20.0`, `boundary_mode="strict"`,
`ema_decay=None`, `PRESET="unified_v22"`, `seed=20261225`, `steps=32`, zero
oracle targets exposed to training or calibration, constant scalar-dial
inference). `MATCH_COL` is exact constant-dial strength-matched collateral MSE
at scalar `DIAL*` matching `ordinary`'s concept norm (`0.7917`):

| Arm | `CONCEPT_SSE` | `CONCEPT_NR` | `ID_MSE` | `SIGN_MSE` | `BG_MSE` | `COLLAT_MSE` (raw) | `MATCH_COL` (`DIAL*`) | `CONTRAST` | `OFF_ERR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ordinary` | `0.2374` | `0.7917` | `0.06682` | `0.16778` | `0.05607` | `0.09689` | `0.09689` (`1.000`) | `0.8437` | `0.0` |
| `paired_export_v2` | **`0.2307`** | `0.7596` | `0.05136` | `0.14582` | `0.04107` | `0.07942` (`-18.0%`) | `0.08511` (`1.029`, `-12.2%`) | `0.8645` | `0.0` |
| `cross_K1_local1` | `0.2541` | `0.8184` | `0.03027` | `0.14944` | `0.02218` | `0.06730` (`-30.5%`) | `0.06346` (`0.977`, `-34.5%`) | `0.9521` | `0.0` |
| `cross_K3` | `0.3059` | `0.8932` | `0.03611` | `0.15673` | `0.02803` | `0.07362` (`-24.0%`) | `0.05981` (`0.921`, `-38.3%`) | `0.9370` | `0.0` |
| `anchor_only` | `0.3067` | `0.8934` | `0.02116` | `0.14117` | `0.00629` | `0.05621` (`-42.0%`) | `0.04556` (`0.919`, `-53.0%`) | `1.0107` | `0.0` |
| **`composed`** | `0.2538` | **`0.8517`** | `0.02271` | **`0.12328`** | `0.00705` | **`0.05101`** (`-47.4%`) | **`0.04506`** (`0.951`, **`-53.5%`**) | **`1.0107`** | `0.0` |

- `paired_export_v2` (post-hoc calibration on `ordinary` weights, zero
  retraining; probe config `min_gain_ratio=0.92`, `min_cv_improvement=0.01`):
  `alpha=0.75`, `ridge=0.1`, `cv_relative_mse=0.1165`,
  `fallback=None`, `damp_scale=0.25`, `validation_orth_ratio=0.8809`,
  `validation_gain_ratio=0.9294`.
- `composed` (`cross_K3 + anchor + paired_export_v2`): `alpha=0.50`,
  `ridge=0.1`, `cv_relative_mse=0.2590`, `fallback=None`, `damp_scale=0.25`,
  `validation_orth_ratio=0.9203`, `validation_gain_ratio=0.9578`.
- Target-level multi-partner cleanup (`K=3` vs `K=1`): `cross_K3` target
  collateral MSE `0.05285` vs `cross_K1_local1` `0.05996` (`-11.9%`; identity
  compartment `0.01525` vs `0.02759`).
- Exact `strength == 0` OFF parity holds (`OFF_ERR = 0.0`) on every arm,
  including with nonfinite (`NaN`/`±Inf`) values injected into calibrated `up`
  weights.

### 5.2 Frozen `slider-isolation-lab` replay through `particle_sliders.isolation_eval`

Replaying the frozen `fur.json`, `glass.json`, and `methods.json` measurements
from `origin/research/slider-isolation-lab` (`c97e33db`) directly through
`score_lab_dump` (pure Python stdlib + FP64, `bootstrap_draws=20000`,
`bootstrap_seed=33312`, `drift_metrics=("gram", "cls")`, CPU-only):

- **Exact category split:** `weights-pure: 30`, `weights-clock-baked: 40`,
  `timing: 11`, `combined: 4`, `control: 7` (92 evaluated entries).
- **Exact-knot fix verified:** `where-gain` on `fur` resolves cleanly to `1`
  bracket (`M_gram = 1.000`, `M_cls = 1.000`, `matched_worst_drift = 1.000`)
  instead of `—`.
- **Bootstrap dial-monotonicity diagnostic:** `fur`
  `monotone_dial_resamples = 10,475 / 19,999 (52.4%)` vs `glass`
  `19,039 / 20,000 (95.2%)`.
- **Visual-effect sign check (12/12 exact sign agreement with Qwen3-VL):**
  `fur` `medD`: `delay3 -0.136`, `surg-paired-wait3 -0.003`, `h1 -0.157`
  (all `< 0`, matching `2–6` visual losses) vs `learn-high-x103 +0.171`,
  `surg-paired +0.391`, `surg-paired-push-wait3 +0.481` (all `> 0`);
  `glass` `medD`: `h1 -0.072` (sole visual loser `3–4`) vs `delay3 +0.038`,
  `surg-paired-wait3 +0.058`, `surg-paired +0.091`, `learn-high-x103 +0.096`,
  `surg-paired-push-wait3 +0.134`.

| Category (`n`) | Pass Gate / Strict Med / Verified | Top / Notable Arms (`method_id`) | Status | `worst M_gc` | `cons_head` | `worst CI95_hi` | `Eff (f/g)` | `medD (f/g)` | `M_g (f/g)` | `M_c (f/g)` | `W2/A2 (f; g)` |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`weights-pure` (30)** | 13 / 5 / **0** | **`surg-paired`** (#1) | `PASS*` | **`0.931`** | **`0.934`** | `1.077` | `1.39/1.13` | `+0.39/+0.09` | `0.931/0.901` | **`0.796`/0.856** | `1/1; 2/2` |
| | | `surg-paired-push` (#2) | `PASS*` | `0.953` | `0.954` | `1.035` | `1.52/1.47` | `+0.44/+0.29` | `0.935/0.953` | **`0.858`/0.909** | `0/0; 1/1` |
| | | `pair-fixed` (#3) | `PASS*` | `0.992` | `1.009` | `1.144` | `1.05/1.01` | `+0.04/+0.02` | `0.977/0.989` | `0.950/0.992` | `1/1; 2/2` |
| `weights-clock-baked` (40) | 10 / 9 / **0** | `cancel-60` (#1) | `PASS*` | `0.917` | `0.935` | `1.142` | `1.05/1.34` | `+0.19/+0.27` | `0.850/0.815` | `0.917/0.781` | `2/1; 3/3` |
| | | `polish-hybrid` (#3) | `PASS*` | `0.966` | `0.991` | `1.315` | `1.15/1.04` | `+0.23/+0.15` | `0.863/0.827` | `0.966/0.932` | `1/1; 1/1` |
| | | `relay-fit-140` (demoted) | `PASS*` | `1.081` | `1.151` | `1.284` | `1.43/1.81` | `+0.48/+0.83` | `0.841/0.886` | `1.081/0.858` | `0/0; 1/1` |
| | | `relay-mute-140` (rejected) | `FAIL` | `1.371` | `1.531` | `2.133` | `1.06/1.51` | `+0.19/+0.40` | `0.869/0.757` | **`1.371`/0.936** | `0/0; 3/3` |
| `timing` (11) | 6 / 2 / 4 | `delay3` (fails strict med) | `VER` | `0.710` | `0.745` | `0.936` | `1.05/1.08` | `-0.14/+0.04` | `0.414/0.524` | `0.626/0.710` | `5/5; 2/2` |
| | | `loud200` | `VER*` | `0.744` | `0.811` | `0.957` | `1.24/1.36` | `+0.17/+0.34` | `0.460/0.547` | `0.659/0.744` | `2/2; 4/4` |
| | | `h1` (rejected) | `FAIL` | `0.656` | `0.668` | `0.910` | `0.97/0.89` | `-0.16/-0.07` | `0.408/0.517` | `0.626/0.656` | `4/4; 0/0` |
| `combined` (4) | 2 / 1 / **0** | `surg-paired-wait3` | `PASS` | `0.794` | `0.894` | `1.093` | `1.14/1.13` | `-0.00/+0.06` | `0.503/0.554` | `0.633/0.794` | `2/2; 3/3` |
| | | `surg-paired-push-wait3` | `PASS*` | `0.822` | `0.954` | `1.109` | `1.45/1.27` | `+0.48/+0.13` | `0.531/0.536` | `0.691/0.822` | `2/2; 4/4` |
| `control` (7) | 4 / 4 / **0** | `dial090` (rejected) | `FAIL` | `1.000` | `1.000` | `1.247` | `0.96/0.72` | `-0.08/-0.24` | `1.000/1.000` | `1.000/1.000` | `2/2; 0/0` |

*Pure-stdlib bootstrap CIs (`seed=33312`, `20,000` draws): `surg-paired` `fur
M_cls = 0.796 [0.681, 0.921]` and `surg-paired-push` `fur M_cls = 0.858 [0.725,
0.986]` are statistically `< 1.0`, while `relay-mute-140` `fur M_cls = 1.371
[1.039, 2.133]` is statistically worse than ordinary. `PASS*` / `VER*` denotes
passing strict `medD >= 0` on both concepts; `VER` denotes `verified_beat`
(`CI95_hi < 1.0` on both concepts).*

---

## 6. Concrete next experiment for native confirmation

To validate these sampling-invariant primitives on real native renders without
overfitting to two late-stage textures, run the following confirmation protocol
on the external product hosts:

### A. Anima Turbo 4-concept held-out confirmation (`HyperGAN/anima-particle-sliders`)

1. **Concepts (4):**
   - `Fluffy` (localized surface texture)
   - `Stained Glass` (global material/style)
   - `Close-up` (framing/layout — verifies intended layout changes are allowed)
   - `Candlelit` (lighting — early-sensitive concept from PR #261)
2. **Panel & seeds:** Locked **24 fresh prompts × 2 seeds/prompt** per concept,
   prompt-grouped bootstrap (`group = prompt_id`), across **≥3 training seeds**
   per arm (matching PR #730's bar), with a full **7-dial ordinary sweep**
   (`0.50, 0.75, 0.90, 1.00, 1.10, 1.25, 1.50`) plus exact strength-matched
   ordinary renders for finalist arms.
3. **5 arms (same training budget; constant dial at inference except timed control):**
   1. `ordinary` — stock RAW `particle-joint2-r16-v1` + 7-dial ordinary sweep.
   2. `delay3` — *Keep framing* `[0,0,0,1.7×7]` timed reference (expected to
      reduce *Fluffy*/*Glass* `gram` while failing *Close-up* and *Candlelit*).
   3. `targets-clean` — `multi_context_adjust` ($K \ge 3$, `local=0.25`) +
      `anchor_target_residuals` applied to frozen targets before stock
      ParticleGAN training.
   4. `paired-export-v2` — `calibrated_export` (`basis="qr_normalized"`,
      per-branch + RMS trust clamps, CV null-fallback, nonlinear validation
      damping) fitted on ≥24–32 calibration prompts.
   5. `composed` — `targets-clean` followed by `paired-export-v2` (directly
      tests whether cleaning teacher framing drift first lifts the ceiling that
      capped `surg-paired` vs `dial119`/`dial104`).
4. **Evaluation & dial sanity checks:**
   - Score with `particle_sliders.isolation_eval` (`drift_metrics=("gram",
     "cls", "patch")`, `worst_concept_drift`, `conservative_head_drift`,
     `monotone_dial_resamples`, `verified_beat`).
   - Run **strength-matched**, order-swapped Qwen3-VL / human A/B ballots (never
     comparing a `1.4×` candidate against un-matched `1.0×` raw).
   - Verify dial controls on every finalist: `0.0` (exact OFF parity), `-1.0`,
     `0.5`, `1.0`, `1.5`, and a 2-slider stack (e.g. `Fluffy + Close-up`).

### B. One non-diffusion transfer check (proving network independence)

Run the identical `targets-clean` + `paired-export-v2` pipeline with zero
sampler changes on **Glimmer / Qwen3.5** (causal LLM) or **YuE2 / Music3**
(audio via `ARLastHiddenResponseAdapter`), scoring with
`particle_sliders.isolation_eval` on native effect probes and neutral-probe
drift (complementing PR #731's DECANT drift readout), and verifying exact OFF
and dial monotonicity.
