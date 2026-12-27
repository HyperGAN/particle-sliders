# From a vibe to a released slider

Use this template when writing the `--vibe` instructions for a `*-particle-sliders` product. The deliverable is a saved RAW adapter with a measured strength and matched examples showing what it does. Collection chooses what to teach, ParticleGAN learns the native response, and alpha selection chooses how strongly to apply the saved adapter. The product owns its renderer, teacher fields and finished-output rubric. [Collection interface](../packages/particle-sliders-core/VIBE-COLLECTION.md) · [Product entry points](products.md)

## Resume from saved evidence

Anima Turbo and non-Turbo share the transitions below. They prepare different native samplers. Keep the model revision, conditioning, seed, actual sampler steps and effective gains together in each replay. A strength or schedule measured on one checkpoint needs its own qualification on another. [Prepared Anima sampler replay](https://github.com/HyperGAN/anima-particle-sliders/pull/64) · [Anima recovery](https://github.com/HyperGAN/anima-particle-sliders/pull/67)

| Transition | Evidence the next stage uses | What a retry does |
| --- | --- | --- |
| Proposed treatment → rendered treatment | Exact native request and the bytes it produced | Reuse the completed output. Resume the pending request with its original inputs. |
| Rendered treatment → measured decision → admitted teacher | Finished OFF/ON outputs, judge and rubric, decision, exact winning treatment and seed | Complete missing readings. Append a measured attempt and apply its decision once. Freeze the treatment that actually won. |
| Admitted teachers → frozen targets | Ordered, matched conditions and their captured responses, with model and data identity | Load the same ordered data. A new fit on those targets has a fresh optimizer and records its own recipe and seed. |
| Fitting → committed checkpoint | Step, training state, optimizer and RNG for FULL, plus identified RAW weights for evaluation | Resume optimizer work from FULL. Evaluate a saved historical RAW at its recorded step. A stopped fit can be checkpointed with work left in its fixed budget. |
| RAW → development screen → held-out verdict | Checkpoint hash, native sampler and applied gains, named cases, and paired outputs with their readings | Finish missing observations on the same cases. Keep conclusive decisions and use the setting reserved before held-out scoring. |
| Held-out verdict → released adapter → verified replay | RAW, qualification and exact sampling settings, followed by files and checksums for the published release | Finish packaging from saved measurements. Reload the artifact through its native sampler and check a reference output. |

Choose the native matched condition for the product. Diffusion pairs share their conditioning context and noise or solver state. Text pairs share a task and the appropriate prompt or continuation positions. Music and speech pairs share the input context such as lyrics or speaker and utterance. Video pairs share scene, seed and coupled sampler inputs. Preserve application stages that the adapter does not steer when rendering the finished comparison. For a single adapted readout, compare OFF and scalar ON.

## 1. Collect matched teachers

Describe the intended change in the user's language. Say what should carry it and what should remain recognizable. For a character edit, change the character in a fixed scene. For a whole-frame style, let the whole frame change. For a voice treatment, vary speakers and utterances while holding the words and speaker fixed within each pair.

Generate an ordinary prompt and several treatments for each context. Render them with the frozen model at the same seed and native settings. Ask a judge that directly reads the model's finished output how clearly it conveys the concept. Use the image decision model for Anima and the [audio reader](../packages/particle-sliders-vibe/README.md#train-and-replay-a-music-vibe) for music. Retain pairs with a low enough neutral rating, a high enough positive rating and a visible or audible gain. Compare successful treatments across contexts for repeated designs when variety is part of the intended effect. Keep the prompts, seeds, native outputs, rubric, raw judgments and selection decisions. Aim for at least 12 distinct qualified contexts for a comparison like Anima's. Report the actual count if fewer qualify.

For live native collections, keep the accepted teachers and generate fresh scenes or contexts until the collection reaches its target. When a batch of eight measured scene attempts admits zero teachers, lower the current effect cutoff by five percentage points and reconsider the saved scores. Count only measured attempts. Keep the integrity, matched-context and positive-gain checks at every cutoff. Record each cutoff change with the teacher decisions.

[Music](../packages/particle-sliders-vibe/README.md#train-and-replay-a-music-vibe) also lowers the effect cutoff when the total falls behind the target pace, even if the last batch produced some pairs. The default review point is 48 scenes for 12 teachers. Keep the teachers already selected and retry the saved comparisons before generating more scenes. Continue collecting until the target is met.

**Anima example.** For Final Boss, the neutral must score at most 0.35 and the positive at least 0.75. Three collections supplied 14 qualified pairs. Two repeated a design already retained, leaving 12. In one pair, a man holding a coffee mug in a greenhouse scored 0.01. Giving that same man an iron crown, a black armored coat and broad shoulders scored 0.927. [Anima collection instructions](https://github.com/HyperGAN/anima-particle-sliders/blob/main/VIBE.md) · [Frozen teacher binding](https://github.com/HyperGAN/anima-particle-sliders/blob/main/research/final-boss-vibe12/anima-final-boss-vibe12-20261124/freeze.py)

### Paired teacher review

In Vibe 0.5.0, enable [paired review](../packages/particle-sliders-vibe/README.md#paired-teacher-review-in-vibe-050)
when several treatments compete to teach the same visual change. It is
optional because the extra judgments cost money and the evidence concerns
training examples. Improvement on finished Anima or Illustrious XL sliders
has yet to be measured.

The judge sees OFF and ON together. It checks for a readable original
without the clear effect, a clear edit, the same subject and shot unless
the request says otherwise, and no serious defects. The collector keeps
an existing choice unless the judge scores that pair at most 0.25 and
an eligible replacement at least 0.75. Strong alternatives are checked
first. Uncertain answers favor the original. A failed request pauses
selection. Review never needs to render another teacher.

| Workflow | Enable on a new run | Alternatives |
| --- | --- | --- |
| Illustrious XL 0.2.0 image CLI | `--vibe "…" --review-teachers` | Existing qualifying pairs, including other scenes |
| Anima 0.6.0 written-scene phrase trainer | `ANIMA_REGIME_REVIEW_TEACHERS=1` | Existing qualifying pairs, including other scenes |
| Anima 0.6.0 `anima-vibe-train` | `--review-teachers` | Only treatments already admitted for that scene and seed |

In the shared image CLI, review sees the attempts recorded when the
collector reaches 16 teachers. Results from later jobs in the last batch
stay outside that pool. A challenger can fall below the adaptive admission
score. It must still show positive gain, intact structure on both sides,
OFF ≤0.5 and quality including scene match ≥0.5. A scene can supply only
one teacher. The Anima trainers apply their own gates.

#### What improved in the archive?

Five archived Anima requests supplied 80 slots. A selector checked 166
of 236 eligible pairs and changed eight choices. Two separate panels of
three AI readers evaluated the same choices. A pair counted only if at
least two readers independently approved the entire comparison.

| Pool in the replay | Slots | Changed | Useful on panel 1 | Useful on panel 2 |
| --- | ---: | ---: | ---: | ---: |
| All passing pairs | 80 | 8 | 30 → 35 | 20 → 24 |
| Same scene only | 80 | 3 | 30 → 32 | 20 → 21 |
| Same scene and both ON scores ≥0.75 | 54 | 0 | 27 → 27 | 17 → 17 |

Four net gains on each panel came from stained-glass sunlight. Each
panel also found one useful original that was lost. The last two rows
are exploratory restrictions on historical data. The last row drops
26 slots and does not reproduce today's packaged trainer. Readers
shared a model family. Live judges can return less decisive scores.
Keep the held-out ranking and confirmation panels separate from review.

## 2. Freeze the targets and train comparable adapters

Freeze the selected prompt pairs, seeds, base-model identity, sampler and teacher responses. Share this source cache across training recipes. A recipe that changes a target should record the transformation, its parameters and the derived cache fingerprint. For diffusion, compare the teacher's neutral and positive predictions at the **same latent and timestep** on each captured path. For another architecture, document its native response and the matched condition in which it was captured. [Shared response sessions](../packages/particle-sliders-core/RESPONSE-SESSIONS.md)

**Anima example.** Twelve scenes × two trajectories × ten denoising positions gave 240 fields. The late-cues recipe used the usual Boss-minus-neutral edit at positions 1–7. At positions 8–10 it blended 65% of that edit with 35% of the stronger cue’s edit, evaluated at the same state. A soft foreground mask weighted the subject at 1.0 and the background at 0.45. Each field was rescaled to the original edit norm. Stock ParticleGAN trained the adapter for 192 updates at batch size 2 with the base model frozen and `ema_decay=None`. [Target implementation](https://github.com/HyperGAN/anima-particle-sliders/blob/main/research/final-boss-vibe12/anima-final-boss-vibe12-20261124/adapters/spatial_stock.py) · [Training recipe and fields](https://github.com/HyperGAN/anima-particle-sliders/blob/main/docs/final-boss-raw192/README.md)

Compare recipes at the same update budget, with matched initialization and native evaluation cases. Use raw weights throughout and save the RAW artifact's hash. Start a new product from its own trained rates and supported budget. Keep the stock ParticleGAN update when experimenting with teacher construction. [Training lifecycle](../packages/particle-sliders-core/TRAINING-COMMAND.md) · [Learning-rate selection](../packages/particle-sliders-core/EVALUATION-AND-LR-SEARCH.md)

## 3. Find the best measured alpha for each saved RAW

Choose the finished-output score before the search and use it for both tuning and the leaderboard. Specify what counts as effect, what an actual defect looks or sounds like, and whether repeating the same solution across contexts is undesirable. Judge OFF and ON on matched prompts and seeds. For a concept like Final Boss, a clean output with zero concept gain earns zero. Score deliberate changes according to the concept. Record missing judgments as unmeasured.

For an image concept, start with these three Jev questions and calibrate their rating anchors on examples from the product. Ask the first on OFF and ON individually, the second on the finished ON, and the third on pairs of ON outputs from different contexts.

| Measurement | Reusable question |
| --- | --- |
| Concept strength | How clearly does the [intended subject or region] convey [concept]? |
| Accidental damage | What visible rendering accident would need repair for this to read as an intentional finished work? |
| Repetition, when relevant | How much does the same underlying [design or treatment] repeat across these two [subjects or contexts]? |

Use the **same saved RAW** for every probe and keep the matched renders, judgments and resolved gains. For native multi-step qualifications that compare schedules, evaluate constant, early and late strength on the sampler's own steps. Where the product supports it, start at α 1 and probe 0.75 and 1.25 on a small search panel. Compare finalists and relevant earlier settings on a common development panel. Use scalar strength on a single application. Name the product's search entry point and objective. The shared `alpha-tune <slider-definition>` command uses the profiles and cases in the slider definition. [Native schedule guide](strength-schedules.md) · [Shared alpha-tune implementation](../packages/particle-sliders-core/src/particle_sliders/alpha_tune.py)

An image host with `compare_schedules` enabled supplies the native interval widths in execution order. The image workflow measures constant, early, and late schedules on the same search cases, freezes the winning gains before held-out scoring, and saves the effective per-step strengths in `use.json`. A host can set `max_alpha` to bound the search to the strengths its sampler can apply.

For fresh runs with `effect_only` enabled, the strength score is the equal-case mean of judged effect ON minus OFF. Structural failure remains a separate decision. The teacher collection retains its matched-scene and teacher admission checks.

Anima's unattended Final Boss, 1990s Anime and Visually Appealing Character studies freeze each recipe's rates and RAW first, then search one constant alpha applied to all ten denoising steps. For 1990s Anime and Visually Appealing Character, select alpha by the mean matched gain in the intended effect. [Anima study protocol](https://github.com/HyperGAN/anima-particle-sliders/blob/main/VIBE.md#rate-and-checkpoint-selection)

**Anima Final Boss.** Choose alpha and rank the board by the **working Boss score**. The goal is one intact final boss in the original scene. Once the character reads as a final boss, greater intensity earns no extra credit. Record signed Boss gain as a diagnostic and leave likeness to the original person out of the score.

1. Score each character as `effect × quality × (1 − scene recolored)`. Effect rises from zero at the higher of the OFF Boss reading and 0.25 to full credit at 0.75. An OFF already at or above 0.75 has zero available gain. For quality, take the minimum of the tile-based drawing integrity relative to OFF and the two whole-image readings for a single figure and a head connected to the body. The paired recolor reading discounts an edit in proportion to how much it washes the surroundings in one color. A broken drawing, split figure or missing head should earn zero. Keep the qualified structural verdict alongside the score. [Working Boss definition](https://github.com/HyperGAN/anima-particle-sliders/blob/main/docs/post-training/README.md#what-on-should-mean) · [Per-image formula](https://github.com/HyperGAN/anima-particle-sliders/blob/main/lumen_studio/study/working_score.py)
2. For each pair of ON images, average Jev's design-repetition readings in both image orders. For character scores `a` and `b` and mean repetition `r`, the pair earns `(a + b − r × min(a, b)) / 2`. Average all pairs in the panel. [Pair formula](https://github.com/HyperGAN/anima-particle-sliders/blob/main/lumen_studio/study/design_score.py)
3. On the working Boss board, each frozen RAW has its own alpha search on four characters. Select the highest measured working Boss score, breaking exact ties toward the lower alpha. Freeze that setting before scoring the eight held-out characters. Rank by their 28-pair mean, reported on a 0–100 scale. [Working Boss search](https://github.com/HyperGAN/anima-particle-sliders/blob/main/research/post-training/working_search.py) · [Leaderboard with samples](https://github.com/HyperGAN/anima-particle-sliders/blob/main/docs/post-training/README.md#every-trained-recipe)

## 4. Publish the winner and show its samples

Rank one best measured setting per training recipe on the same cases, at the same update count. Show matched OFF and ON samples in each leaderboard entry and label the released default on its exact row. Publishing the winner should select its RAW, training-target fingerprint, alpha, schedule, and resolved per-step gains together. Link the source, judge evidence and pinned artifacts. Load the default through the normal replay path and verify a reference output against the scored sample. Identify which scores are development measurements and which, if any, used fresh confirmation cases.

For music, the final checkpoint's development comparison sets the 1× default. The trainer saves fresh OFF and ON songs without sending them to the judge. It checks the exported slider by reproducing the first ON song byte for byte at 1×. The [music workflow](../packages/particle-sliders-vibe/README.md#train-and-replay-a-music-vibe) records the comparison gain separately from those unscored samples.

**Historical Anima release.** The timed late-cues RAW192 release used the earlier **distinct Boss score**. Across 27 search probes and five full-panel comparisons, early α 1.15625 scored **28.84/100** on eight development characters. Early α 1.0 scored 26.39 and early α 1.25 scored 28.27. “Late cues” describes teacher construction during training. “Early strength” describes adapter application at inference. Its ten gains were approximately 1.7344 for seven steps, 1.1177 for one and 0.5781 for two. Keep those replays and failed trials with their original metric. [Historical search path](https://github.com/HyperGAN/anima-particle-sliders/blob/6b32f5715a86ec530171dcdc55d3cca23cb7ca24/docs/final-boss-raw192/vibe12/alpha-tuning/late-cues/search.json) · [Historical release manifest](https://github.com/HyperGAN/anima-particle-sliders/blob/6b32f5715a86ec530171dcdc55d3cca23cb7ca24/docs/final-boss-raw192/default.json)

## What to put in a product's VIBE.md

| Section | Fill in for this product |
| --- | --- |
| Collect | Actual command, concept and scope, matched generation settings, judge questions, qualification and diversity rules, retained context count, manifest path. |
| Train | Native response and stage, cache and derivation, training entry point, fixed comparison budget, and saved RAW identity. |
| Tune | Search command or worker, supported alpha range and profiles, exact score, search and development case lists, measured path, winning alpha and resolved gains. |
| Use the default | Leaderboard row with matched samples, release manifest, artifact revision and hash, replay command and verified reference. |
