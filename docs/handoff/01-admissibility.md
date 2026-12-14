# 01. Admissibility: where a finding may land

Most open PRs end in a section called "How particle sliders would use this".
Many of those suggestions are sound research and still cannot ship, because
they would change the ParticleGAN game or route a slider through a steering
vector. Every ledger entry ([02](02-research-ledger.md)) must classify its
finding with this file before anything is built from it.

## The ParticleGAN boundary

The shared core trains a slider by a paired residual game
([docs/math.md](../math.md), [CONDITIONAL-ENGINE-CONTRACT.md](../../packages/particle-sliders-core/CONDITIONAL-ENGINE-CONTRACT.md)).
ParticleGAN (exact pin `particlegan==0.18.0`) supplies the adversarial loss, the
critic penalty, the optimizer rules and the particle regularizer. The response
error builds the game; there is no separately minimized MSE.

**Inside the boundary (`UPSTREAM_LOCKED` — never change):** the ParticleGAN
adversarial loss, `b_cap` critic gradient penalty, particle regularizer
(including `regularizer.l2_alpha`), optimizer family/class and its
hyperparameters other than the learning rate, gradient processing (clipping,
surgery, projection, scaling), EMA policy (`ema_decay=None` is required), and
any extra loss or penalty term added to the generator or critic objective. This
holds even when a PR measured a gain from such a change.

**Outside the boundary (fair game):**
- **`core_architecture`** (formally ratified 2026-12-11, closing the former
  `needs_mikkel` open item): generator adapter architecture (rank, routing,
  shared mixing net, particle bank shape, which layers or projections are
  adapted, initialization) **and critic network topology** (`critic.form`,
  `critic.pooling`, stateless spectral normalization) — while keeping
  ParticleGAN's adversarial loss, `b_cap` gradient penalty, regularizer,
  optimizer family, and `ema_decay=None` strictly `UPSTREAM_LOCKED`.
- **`slider_seat`:** learning rate and schedule, update budget, inputs and
  conditioning, how teacher targets are constructed and transformed (masks,
  blends, rescaling, projections of the target before it enters the game),
  which examples are collected and in what order, judges and scoring,
  acceptance gates, merging, export, inference strength and schedules.

When a finding's mechanism is a loss term, ask whether the same effect can be
reached outside the boundary (for example, deflating a nuisance subspace from
the **target** instead of penalizing it in the loss). If it can, the
outside-the-boundary version is the candidate and the ledger says so. If it
cannot, the finding is `blocked_formulation`.

**One formulation for every prompt.** A finding that only helps when the
formulation or its settings change per prompt or per slider is
`blocked_formulation` too. Per-slider choices are allowed only outside the
boundary (targets, collection, alpha, schedule, layers).

## Steering vectors

Mikkel's direction (2026-10-26): LoRA sliders are the route, not steering
vectors. A finding about steering directions is admissible only as:

- a **diagnostic** (reading a trained adapter's displacement, choosing layers, auditing leakage), or
- a change to **adapter architecture or targets** that keeps the slider a trained adapter.

"Apply a direction at inference instead of the adapter" and "distill a
steering vector into the weights as the training objective" are
`blocked_steering`. The core's `adaptive_steering.py` and `prompt_steering.py`
exist; do not extend them as a slider route.

## Landing seats

Use exactly one seat per entry. Canonical integration branch is `develop` (initial seat paths below were inventoried on `9c43637` and remain verified on `develop`); verify they still exist when you cite them.

| Seat | Meaning | Main code today |
|---|---|---|
| `collection` | Which teacher examples are gathered, admitted, ordered, replayed | `packages/particle-sliders-vibe/`, `packages/particle-sliders-core/VIBE-COLLECTION.md`, `particle_sliders/distillation.py` (collection loop does not exist yet), `teachers.py`, `teacher_admission.py` (see tie-break below) |
| `targets` | Transforming a frozen teacher response before it enters the game | `teachers.py`, product `adapters/` target code, `RESPONSE-SESSIONS.md` |
| `architecture` | Adapter shape, layers, routing, particles, initialization, and critic topology (`critic.form`, `critic.pooling`, stateless spectral norm; ratified under `core_architecture`) | `native_lora.py`, `routed_projection.py`, `routed_mixer.py`, `joint2.py`, `joint2_game.py`, `initialization.py`, `SCOPED-INITIALIZATION.md` |
| `lr_budget` | Learning rate, schedule, update count. In `parameter_search/`, only the roles `generator_lr`, `critic_lr` and `particle_lr` belong here. Searching or zeroing a `regularizer`-role parameter is `blocked_formulation`, and a `particle_setting` parameter is `architecture`. | `LEARNING-RATE-CONTRACT.md`, `EVALUATION-AND-LR-SEARCH.md`, `parameter_search/` |
| `judge` | Finished-output scoring, Jev rubrics, selection and calibration | `particle_sliders_vibe/image_judge.py`, `image_score.py`, `alpha_tune_jev.py`, `text_workflow.py` (`TextJudge`), the score path in `nanoodle.py` |
| `gate` | Accept or reject a trained slider or a teacher | `scripts/check_slider_gate.py` (LM text-encoder sliders only; no per-category or per-state concept), `particle_sliders_vibe/teacher_admission.py` |
| `merge` | Combining adapters | `packages/particle-slider-merging/` (`lora.py` exact signed sum, `solver.py` compressed fit, `union.py`, `routed_union.py`), `MERGING.md`, `execution/merge.py`. Core installs the merge package from a git pin; re-check it matches `develop` before citing. |
| `strength` | Alpha and schedule at inference, export scaling | `alpha_tune.py`, `strength_schedule.py`, `peft_scaling.py`, `docs/strength-schedules.md` |
| `export` | RAW, PEFT and fused artifacts, replay identity | `native_lora.py`, `peft_scaling.py`, `NATIVE-INFERENCE.md` |
| `removal` | Turning a slider's effect off or removing an installed trait | OFF exactness tests; no removal tool on `develop` |
| `none` | Interesting, no seat. Record and close. | |

Tie-break for teacher admission: a rule that decides **which teacher examples
enter the cache** (`collect()`, `TeacherAdmission`) is `collection`. A rule that
accepts or rejects a **finished slider or a whole teacher** after the fact is
`gate`. `teacher_admission.py` appears in both rows because it serves both;
the finding's decision point picks the seat.

A PR that says it "lands in `check_slider_gate.py`" but needs categories,
states or a non-LM product has no seat there today: record the seat as `gate`
with `variant` naming what the gate would need, and file the ask (00, "Shipped code").

## Status vocabulary for admissibility

- `admissible`: lands outside the boundary at the named seat.
- `admissible_variant`: the PR's version is inside the boundary; the entry names an outside-the-boundary variant that a toy or native run must still confirm.
- `blocked_formulation`: needs a change inside the boundary or per-prompt formulation.
- `blocked_steering`: needs a steering-vector route.
- `needs_mikkel`: the boundary call is genuinely unclear. Put the one-line question in your journal `asks:`. Do not build it meanwhile.

Examples from the open set (the owning agent re-checks these, they are not verdicts):

- #214 ASH margin: proposes one more auxiliary loss term in the LM trainer. As written, `blocked_formulation`.
- #303, #306 gradient surgery (PCGrad, CAGrad): optimizer-side, `blocked_formulation`.
- #254 EDITORS diagnose-then-deflate: a target-side deflation variant is plausible, `admissible_variant` at `targets` if the entry shows it.
- #408 FrontierSD: a collection-budget rule, `admissible` at `collection`.
- #256 "RL gains are mostly a constant steering vector": `blocked_steering` as a route; may be a `none` or a diagnostic.
