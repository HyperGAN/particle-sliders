# Handoff — Alpha calibration: the searched alpha belongs in the artifact

**Date:** 2026-12-10 · **From:** Mikkel (directive) via Nova · **Home:** HyperGAN/particle-sliders (core) — shared, cross-model
**Status:** Spec for implementation. The kvothe evidence below is verified from primary records; nothing here is a guess.

## The problem (verified, 2026-12-10)

A slider fit *searches* its alpha — and then throws the answer away.

The kvothe challenger fit (Studio job `3debd70e`, pop-os, records in `…/1/fit/`):

- `strengths.json` — a dose–response sweep inside the fit: alpha {0.75, 0.875, 1.0, 1.0625, 1.25, 1.34375, 1.625, 2.1875}, gain rising the whole way (0.17 → 0.64).
- `result.json` / `publication.json` / ranking — the run's searched **alpha = 3.03125**, ranking gain 0.676, intact on the ranking set; a separate confirmation set failed intactness at that alpha (2/4 pairs) — a mixed confirmation.
- The same artifact measures **gain 0.27 at strength 1.0 vs 0.68 at 3.03125**.

But the searched value never reaches the artifact or any serving path:

- The `trained.safetensors` embedded metadata (`text_vibe`) carries geometry (`alpha=8` — the adapter's internal gain, a *different* quantity), `response_scale=1.0`, identity, initialization — **no searched-alpha field**.
- The GGUF converter copies weights verbatim and writes `particle_slider.default_strength = 1.0` from a CLI default, justified only as "the formulation panel's primary strength."
- The llama.cpp fork treats strength as a raw multiplier; the bug hunt already logged (C1) that the sidecar's `default_strength` is dead metadata — omit the flag and the dose is silently wrong.

**Consequence, live:** the :8300 seat shipped kvothe at strength 1.0 — roughly a third of the searched dose — and "didn't sound like kvothe." It took an evening of by-ear A/B restarts (1.0 → 1/1 → 2/2) to land where the fit's own search already pointed. Every slider, every model, every runtime currently repeats this.

## The directive (Mikkel, 2026-12-10)

> "Theres an alpha field in the safetensors it needs to set and distilled needs to match that target. This should work across models and be shared in particle-sliders."

## Spec

### 1. The field — set by the fit, carried by the artifact

The artifact's embedded metadata gains a top-level **`alpha`** field, written by the fit pipeline when the alpha search completes, next to (and distinct from) `geometry.alpha`:

```json
"alpha": 3.03125,
"alpha_detail": {
  "method": "fit-sweep+ranking",
  "gain": 0.67625,
  "intact": true,
  "confirmation": "mixed",
  "sweep": [[0.75, 0.17125], [1.0, 0.27125], [2.1875, 0.6425]]
}
```

Rules:

- **Required** for new artifacts. A fit that runs no search records `"alpha": 1.0, "method": "none"` explicitly — absence of the field in a *legacy* artifact means raw/uncalibrated (see §4), never a silent assumption for new ones.
- `geometry.alpha` (the internal adapter gain, e.g. 8 with rank 16) is untouched and keeps its meaning. The new field is the *serving* alpha: the searched dose at which the slider is at its best.
- The confirmation outcome travels with the number (`passed` / `failed` / `mixed`). A searched alpha with a failed confirmation is still recorded — with its flag — because it is the search's answer; serving defaults may discount it, but the record must not be lost.

### 2. Serving semantics — strength 1.0 means the searched best

Every runtime applies:

```
effective_dose = strength × alpha        (alpha from the artifact; 1.0 if legacy-absent)
```

- Strength 1.0 = the searched best, on every model, in every runtime (llama.cpp fork, Studio serving, anima sampler, merge tooling).
- The GGUF converter writes the artifact's alpha into the sidecar (e.g. `particle_slider.alpha_searched`) and the fork uses it as the base multiplier — this also fixes bug-hunt C1: explicit strength flags become *relative to* the calibrated point, and the no-flag default is the calibrated 1.0, not a silent raw 1.0.
- Do **not** fold the alpha into the weights at publish. The raw artifact stays the training record; calibration is metadata + runtime arithmetic, so the same artifact can be re-based if a search is re-run.

### 3. Distilled sliders match the target

Distillation inherits the calibration target:

- A distilled artifact is trained against its source slider rendered **at the source's calibrated dose** (source at strength 1.0 = source alpha applied) — never against the source at raw 1.0.
- The distilled artifact records its own `alpha` (from its own search, if one runs), and its acceptance test is behavioral: **at strength 1.0, the distilled slider must reproduce the source slider's calibrated effect** (paired-panel comparison within the fit's usual tolerance), not merely carry a copied number.
- If a distilled form's 1.0 cannot reach the target effect, that is a failed distillation and is reported as such — not shipped with a compensating hand-tuned default.

### 4. Cross-model, shared in core

- The field, its schema, and the serving rule live in **HyperGAN/particle-sliders core** (format spec + fit writer + runtime reader helpers), model-agnostic. Per-model bindings (Qwen4, Anima, GLiDE, Inkling, audio, …) only consume it. No per-model special cases, no per-runtime reinterpretations.
- Legacy artifacts without the field: `alpha := 1.0` (today's raw behavior) **and** tooling warns loudly on load/convert/serve that the artifact is uncalibrated. Uncalibrated must be visible, never silent.

## Acceptance tests

1. **Round-trip:** an artifact with recorded alpha A, served at strength 1.0, reproduces the fit's measured gain at A on the frozen panel (within tolerance). Kvothe is the reference case: served-at-1.0 gain ≈ 0.68, not 0.27.
2. **Distillation match:** a distilled kvothe at 1.0 matches the source at its calibrated point on the paired panel.
3. **Legacy path:** a pre-field artifact loads with the loud uncalibrated warning and behaves exactly as today at every strength.
4. **C1 regression:** a sidecar served with no explicit strength flag applies the calibrated dose.

## Implementation checklist

- [ ] Core: format spec + `alpha` / `alpha_detail` schema; fit-side writer (search result → artifact metadata); runtime reader helper (`effective_dose`).
- [ ] Studio fit pipeline (sliders.ntcai.xyz): emit the field from the existing sweep/ranking step — the search already runs; this is wiring, not new science.
- [ ] GGUF converter (llama-particle): carry the field into sidecar metadata; regression test against the kvothe artifact.
- [ ] llama.cpp fork: base multiplier from sidecar metadata; fix C1.
- [ ] Anima sampler + merge tooling: honor the same rule (strength relative to calibrated 1.0); distillation path: teacher-at-calibrated-dose + behavioral acceptance.
- [ ] Backfill (optional, per artifact): kvothe's alpha (3.03125, confirmation `mixed`) can be stamped into its records from the existing fit files without retraining.

## Open questions (implementer's call, flag if they bite)

- Whether serving defaults should discount a `mixed`/`failed`-confirmation alpha (e.g. serve at the highest *confirmed-intact* sweep point instead) — the record is mandatory either way; the discount policy can start as "serve the recorded alpha, surface the flag."
- Whether the sweep grid itself standardizes across models (the alpha-search lane's panel-sigmoid + ×1.5-margin method is the candidate when it graduates from toys).
