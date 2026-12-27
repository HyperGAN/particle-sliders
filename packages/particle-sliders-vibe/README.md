# Particle Sliders Vibe

Persistent best-of-N training-data curation with model-specific workflows.
Keep successful prompts, generate replacements for weaker ones, and retain
every finished output and judgment as data accumulates.

The base collector installs without Torch or a particular core version.
It can coexist with a product's pinned Particle Sliders training runtime.
The separate `particle_sliders_vibe` namespace leaves that core's source closure
unchanged. Install `[nanoodle]` for the workflow adapters.

Use `particle-slider-vibe --vibe ... --workflow product.module:factory --out ...`,
or `particle-slider collect` in a core version with collection dispatch.
Full protocol, persistence and scoring details are in
[VIBE-COLLECTION.md](https://github.com/HyperGAN/particle-sliders/blob/main/packages/particle-sliders-core/VIBE-COLLECTION.md).
Anima supplies the first product renderer and frozen-target manifest handoff. The [shared `--vibe` instructions](https://github.com/HyperGAN/particle-sliders/blob/main/docs/vibe.md) take a qualified collection through training, alpha selection and release.

The collector stores its provider request namespace in `request-scope.json`. Keep
this file with the collection when resuming or moving it. Each fresh collection
has its own request IDs, including when two collections use the same settings.
The `request_id` in each call receipt identifies the provider request. When an
older collection resumes, recorded calls keep their original IDs and completed
rounds keep their original identity.

If the proposer returns an invalid batch, the collector saves a failed receipt
and stops. Running the same command again requests a replacement batch under a
fresh ID. Completed renders and scores are reused. A pending provider call still
requires reconciliation before `--retry-pending` retries its original ID.

## Paired teacher review in Vibe 0.5.0

Use this when one image scores well for the requested effect but makes a
poor training example. A stained-glass window can be obvious in an edit
while the person and the light on their face have barely changed. Review
asks a judge to look at the starting image and its edit together before
the trainer freezes either trajectory.

On an image product that uses this package's native image CLI, add
`--review-teachers` to a fresh run. For example, with Illustrious XL 0.2.0,

```sh
illustrious-xl-particle-sliders --model ./models/illustrious \
  --vibe "stained glass sunlight falling across the subject" \
  --output ./sunlight-reviewed --review-teachers --measure
```

Use the product's installer and model. The standalone collection command
`particle-slider-vibe` has a different interface. Anima 0.6.0 offers
its own [phrase trainer](https://github.com/HyperGAN/anima-particle-sliders/blob/v0.6.0/research/vibe-regime/README.md#review-teachers-before-training)
and [same-scene study](https://github.com/HyperGAN/anima-particle-sliders/blob/v0.6.0/VIBE.md#review-eligible-teacher-pairs).

* Review is off by default. It adds judge calls on saved pairs, with no
  additional teacher renders. Both images go to the configured judge.
  A replacement requires an original score ≤0.25 and an alternative
  ≥0.75. Only measured alternatives that pass the product's integrity,
  matching and positive-gain checks can enter. A lower individual effect
  score is acceptable if the pair shows the change more clearly.
* Open `teachers.html` in the run directory. The gallery marks replacements
  and shows the scores that decided them. `teacher-review.json` records
  the answers and final choices. The trainer takes the selected positive,
  explicit cue, seed and original together. It keeps 16 distinct scenes.
* Repeat the command in the same directory to resume. The review setting
  follows the saved run. Use the same judge and, for budgeted OpenAI runs,
  the original ledger and limits. The image CLI accepts `--budget-usd` and
  `--budget-ledger` only with `--judge-provider openai` and no injected
  provider. These limits apply to the provider's own cost accounting.
* An unanswered comparison pauses selection. If the provider cannot
  retry, append `--finish-review-early` to freeze the supported changes.
  This decision is final for that directory. Unanswered pairs cannot
  justify a swap. Pending charges stay reserved. Training and evaluation
  can still cost money. Reconcile interrupted provider requests separately.

[How the review works and what improved](https://github.com/HyperGAN/particle-sliders/blob/vibe-v0.5.0/docs/vibe.md#paired-teacher-review)

The Nanoodle adapter now reports a consistent validation error for
malformed scores across graph versions. Its source fingerprint changed.
Finish in-progress collections pinned to that adapter with their original
build. Start new reviewed runs in new directories.

## Export V2 and serving strength

Fresh native image, text and music fits apply `paired-up-v2` at the final
training update. The correction uses only frozen training examples. Timesteps
from one image teacher, offsets from one text prompt and histories from one
song stay in the same group. Earlier snapshots and optimizer recovery files
keep their original training weights. Existing fits resume their recorded
policy, including older runs without a correction.

The engine still selects live RAW weights with EMA disabled. Export V2
adjusts their output projections before strength search. An `identity` result
means the calibration gate retained the original weights. The search measures
the exported candidate and chooses its serving alpha. Image sliders carry that
setting in `slider/use.json`. Text and native music sliders include the setting
in the delivered file so a public strength of one applies the selected dose once.

Keep the adjacent `.export-v2.json` files with the run. Each binds the
correction report to its adapter's SHA-256. Stamping serving metadata
changes the file digest while preserving the fitted tensors. The final
result records the delivered adapter's receipt under `export_v2`. Text
distillation verifies both copies and loads the replayed slider as teacher.

## Train an image vibe

Image products that implement a native `VibeHost` can call `image_cli.entry` to train a
visual effect from a phrase. A prompt writer authors three matched treatments for each
teaching scene and separate neutral scenes for training checks and held-out evaluation.
Use `NANOGPT_API_KEY` for the default writer and judges, or pass the job's TrainingReader
as `provider` to the entry point. The run records successful prompt batches and image
judgments. Open `teachers.html` to see each scene, candidate and structural verdict.

The trainer collects sixteen intact, positive-gain pairs, authoring new scenes as needed.
It freezes the full scene on both sampler trajectories. At each training checkpoint,
one intact steered render clears the structural screen. Measured failures at every
tested strength stop that fit. An inconclusive screen can be retried from the saved checkpoint.
After 448 updates it calibrates the final RAW against matched, vibe-neutral baselines.
Image hosts with `training_formulation="anima-2b-v2"` supply native cycle28
branches and a paired critic. The engine reads each target and neutral together
from the frozen rows. Resuming a fit uses its saved formulation.
By default, publication requires positive gain and intact structure on separate ranking
and confirmation panels. The run saves `qualification-selection.json` with its RAW and selected
strength before held-out evaluation. Each panel reserves its ordered scenes, effective
seeds and OFF renders before generating ON. The panel receipt names pending readings
and fully measured inconclusive cases. A retry fills in pending readings on the same
renders and reuses completed ones. Use `--measure` to print the qualification summary.
Studio can opt into `image_workflow.evaluate(..., advisory_final=True)`. It keeps
the best measured, structurally intact strength even when the gain is flat or
negative. The result and `slider/use.json` record each review as passed, weak,
failed or unmeasured. A missing neutral control on a held-out panel leaves that
review unmeasured. The search still needs an intact setting and a valid control.
The same checks on the RAW, matched samples and saved decisions apply on resume.

Earlier character-specific runs keep their original artifacts. Resuming their
directory writes this protocol under `scene-v2/`.

## Train and replay a music vibe

Install the native product, its Vibe and merge dependencies, the pinned
checkpoint and waveform decoder. Put FFmpeg on PATH and set
`NANOGPT_API_KEY`. The writer receives the brief. The judge receives lyrics
and stereo audio. Select the installed product and give it one description.

| Model | Product command | Local weights |
| --- | --- | --- |
| `ace-music-v1-flash` | [`ace-vibe-train`](https://github.com/HyperGAN/ace-particle-sliders) | `--model-dir` |
| `yue2-3b` | [`yue2-vibe-train`](https://github.com/HyperGAN/yue2-particle-sliders) | `--cache-dir` |
| `yue2-ftw-4.6b` | [`yue2-ftw-vibe-train`](https://github.com/HyperGAN/yue2-particle-sliders) | `--cache-dir` |
| `minimax-music3` | [`music3-vibe-train`](https://github.com/HyperGAN/music3-particle-sliders) | `--model-dir` |

Each shortcut accepts `--vibe TEXT --out DIR` and the local weights option.
The shared command also accepts a JSON file of native loader options.

```sh
particle-music-vibe train --model minimax-music3 --options music3.json \
  --vibe 'Intimate piano with clearly articulated notes' --out runs/intimate-piano
particle-music-vibe replay --model minimax-music3 --options music3.json \
  --outcome runs/intimate-piano/outcome.json --out reference.mp3
```

The writer proposes new lyrics, a neutral caption and three treatments for each
teaching song. The native sampler holds the lyrics, seed and duration fixed. It listens to a 12-second excerpt by default. Adjust
the duration with `--seconds` for effects that take longer to become audible.
Gemini 4 Argon judges the actual stereo excerpts for audible effect, severe
damage and contradictory lyrics, then compares eligible treatments with their
matched baseline. The winning caption, seed, audio hashes and readings bind the
native responses. YuE2 uses the selected semantic histories. Music3 uses
the audio-start prefill. ACE contrasts the two planned captions on matched
native DiT trajectories. All four fresh runs use `particle-joint2-r16-v1`
on ParticleGAN 0.20.1 with Unified v22. Intermediate checkpoints support
recovery. The trainer compares strengths on the final requested update.

The private Studio ACE planner opts into `ordered-audio-json-v2` for new runs.
It retains the measured lyric differences for inspection. It uses the musical
effect, continuity and audio defects to choose pairs. Lyrics do not affect
strength eligibility or raise listening warnings. The run records its rubric
in `spec.json`, and the listening request keys bind the exact questions.
The default rubric remains `ordered-audio-json-v1` for other hosts.

The trainer compares playback strengths 0.25, 0.5, 0.75 and 1 against the same
unmodified development songs. Each strength qualifies independently. Among
intact, measured results, the largest mean gain wins, with ties
going to the lower strength. Zero and negative gains remain eligible. If
0.5 wins, playing `slider.safetensors` at 1× applies that 0.5 setting.

After choosing the default, the trainer saves fresh OFF and ON MP3s with
matched lyrics and seed. These are listening samples for you. Neither take
goes to the judge. The native sampler replays the first ON song through the
exported slider at 1× and verifies that the bytes match before release.
`leaderboard.md` links the samples. `outcome.json` records the selected strength,
its `development_gain`, the RAW checkpoint and the audio files. New runs mark
`confirmation.json` with `"scored": false` and omit `confirmation_gain`.
Completed reviews from older runs keep their original scores.
[Shared vibe protocol](../../docs/vibe.md)

Rerun the same command and output directory to reuse its writer, render and
judgment receipts and resume the last FULL checkpoint. An explicit provider
failure can be retried with the same request ID. A failed HTTP 200 music
receipt only permits this when the transport recorded a confirmed temporary
service error without an answer. Older failed HTTP 200 receipts could be
refusals and remain blocked. An interrupted provider call
with an unknown outcome stays pending until reconciled. After reconciling it,
pass `--retry-pending`.

When the song writer or audio judge returns malformed JSON, the trainer
requests another answer for the same input. Each confirmed bad answer keeps
its receipt and the replacement uses a new request ID. The native CLI waits
5, 10, 20 seconds and so on, up to five minutes between attempts. The limit
is 12 distinct proposals per input across restarts. A host may stop earlier
on its own deadline or spending limit. Other validation errors retain the
original limits of three writer proposals and two listening proposals.
Refusals and content filters remain final.

On a linked teacher recovery, the trainer first checks the three saved
responses for a complete batch with a recognized stray word after the
last scene. It validates all four scenes and records the source and scene
hashes in `writer-repairs/`. An existing valid answer takes precedence.
The trainer never repairs scores or fills in missing song data.

Music training keeps looking for all 12 pairs by default. The initial effect
cutoff is 75%. Every eight scenes, the trainer lowers it by five percentage
points if the batch found no pairs or if the total is behind pace. For example,
one pair after eight songs is behind pace for 12 pairs in 48 songs. Each change
rechecks earlier recordings using their saved comparisons. Accepted pairs keep
their order. A teacher still needs intact audio, an original at or below 35%,
a stronger variation and at least 60% on both comparison questions.

`--review-after` sets the pace for a new run. The old spelling
`--max-attempts` still works. At the review point (48 scenes by default), the
trainer tries lower cutoffs in five-point steps if saved pairs can fill the set.
Otherwise it keeps collecting and reviewing batches, even at a zero cutoff.
Longer searches can incur additional rendering and provider costs. Evaluation
also requests more songs if there are too few intact neutral originals. All
strengths use the same development originals.

Hosts that need the original fixed budget can pass `allow_extensions=False`
to `MusicVibeRun` or `music_cli.train` on each invocation. This keeps the
original batch rule, stops at `max_attempts` and uses only the original
evaluation banks. It preserves existing request keys and rejects an extended
search record. The host controls any separate limit on provider sends.

`teacher-search.json` records the `paced-music-effect-v1` schedule and cutoff
changes. Resuming an unfinished older collection replays its original decisions
before applying the new rule. The journal keeps the previous count, cutoff and
digest. Completed selections retain their original order and digest.

## Train and sample a text vibe

Install the `text` extra in a CUDA environment. For Glimmer, install both
`text` and `glimmer`. Set `CUDA_VISIBLE_DEVICES` to one GPU UUID and provide
`NANOGPT_API_KEY` for Jev to score the teacher and evaluation replies.
Generation from a saved slider needs only the local runtime and snapshot.
The text extra pins PyTorch 2.13.0. Install its CUDA build for your driver
first when using a platform-specific wheel index.

```sh
particle-text-vibe --model tiny-aya --snapshot "$AYA_SNAPSHOT" \
  --vibe "playful explanations with an unexpected rhyme" --out ./rhyming-aya
particle-text-vibe --model tiny-aya --snapshot "$AYA_SNAPSHOT" \
  --adapter ./rhyming-aya/slider.safetensors --prompt "Explain why leaves change color."
```

Use `--model glimmer` for Muse Glimmer 30B. The supported snapshot revisions
are `af89d219b53ed9b13b8a4645f9c8028973510324` for Tiny Aya Global and
`a4e59da52a7bc87ae7251dd5545c0dd437c44b68` for Muse Glimmer. Supply the
local Hugging Face snapshot directory named for that revision. Tiny Aya uses
BF16 and Glimmer uses NF4 with BF16 compute. Glimmer generates in the ATEM
user channel. Both use greedy decoding.

Local text jobs reserve 2 GiB of available host memory by default. Set
`PARTICLE_TEXT_HOST_RESERVE_GIB` to change that reserve. Admission also requires
8 GiB available for loading Tiny Aya or Inkling, or 16 GiB for Glimmer, above
the configured reserve.

The trainer compares three prompt treatments per context and retries missing
contexts with a new task. Fresh runs leave answer length open and give teaching,
strength selection and replay up to 4,096 generated tokens within the model's
context window. A reply that hits the limit before stopping cannot be used
for scoring. For a verbosity slider, try a phrase such as “detailed,
well-structured answers with useful explanations and examples.”

The trainer requires 16 qualifying contexts. For each kept pair it freezes
both final-layer hidden responses at matched continuation positions, including
positions near where the shorter and longer responses end. Fresh
`particle-joint2-r16-v1` text fits use rank-16 routed attention branches,
a shared 256 × 4 particle bank, one width-384 mixing network and alpha 8.
Each row carries its target and neutral hidden vector into the stock
ParticleGAN 0.20.1 Unified v22 update. The Joint2 critic scores the two
orderings of the candidate and target with a shared encoder at sigma 0.15.
New DOWN matrices and the bank receive scoped initialization.
The backbone stays frozen and all UP matrices start at zero. Tiny Aya takes 448 updates on a 1,024-step
optimizer schedule with seed 1 and generator, critic and particle rates of
0.00075, 0.009 and 0.03. Glimmer uses 32 updates on a 128-step schedule with
seed 7 and rates of 0.001, 0.018 and 0.03. Both use batch two and disable
model-weight EMA. These rates are starting settings for the new formulation.
In earlier ParticleGAN 0.12.0 EMPF rhyme trials, three longer Glimmer candidates
stopped for broken replies at updates 448, 224 and 336 respectively. Each quarter of the update budget saves RAW weights and
records the integrity of a generated reply at strength one. The final RAW goes through calibration even if that diagnostic reply breaks.

A text host can set `observe_teacher_openings = True` when a shared first word
hides an important difference in the next few words. When freezing new
complete replies, this takes the first zero through eight tokens of the
instructed answer, the first four neutral tokens and both final histories.
Both conditions receive exactly the same continuation at each observation.
Short replies can yield duplicate histories, which are counted once per pair.
The stop tokens are excluded. The default policy, legacy short replies and
previously frozen targets retain their original positions. Measure effect
and breakage across strengths before opting in. The [Glimmer 1.5 experiment](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/a6f11d8/research/RESULTS.md#the-first-nine-decisions-on-the-road)
found a stronger effect and a narrower usable range.

Use `--teacher-source PRIOR_RUN` with the same phrase and a new `--out` directory
to continue an interrupted Glimmer, Tiny Aya or Inkling teacher search. The
trainer checks the saved model identity, reply token budget and judge rubric.
It carries forward accepted pairs in their original order and retries missing
judgments on saved replies before filling the remaining teaching contexts.

Use `--frozen-source PRIOR_RUN` with the same phrase and base revision to train a
fresh candidate on identical teaching data. Its manifest binds the teacher
manifest and targets by SHA-256. Set `--g-lr` to test a generator rate with the other rates fixed.
The optional `--d-lr`, `--steps`, `--horizon`, and `--seed` flags reproduce
a specific training recipe.

After the fit commits `fit-complete.json`, use the same model, snapshot,
phrase and judge with `--resume-fit --out RUN` to finish the saved run.
Use `--fit-source RUN --out NEW_RUN` to finish from the same evidence in a
new directory. Both paths verify the final RAW, the frozen targets and the
recorded fit settings before using them. The trainer retains the ordered
evaluation cases, retries missing readings on the saved replies and restores
the published result from the verified adapter after an interrupted export.
Earlier runs with frozen targets can still supply `--frozen-source` for a
fresh fit.

The run directory contains the teacher verdicts, frozen targets, RAW weights,
strength leaderboard and matched calibration replies. Calibration compares
constant, early and late token schedules on a separate panel, with adaptive strength selection for each schedule. The numeric
strength and schedule travel in the exported adapter. By default the trainer
requires intact replies and positive style gain on the calibration panel.
With `text_workflow.train_vibe(..., advisory_final=True)`, Studio can keep
the best intact setting when the measured gain is flat or negative.
Both modes require exact token replay after reloading the export.
`result.json` and the adapter calibration record the signed gain.

After qualification, text training also fits a regular LoRA to the native
ParticleGAN activations. The `distillation` directory contains the PEFT
adapter, its config and a receipt with held-out projection error. The
regular weights include the selected teacher strength. Load them at strength
one with the same base runtime recorded in the receipt. Use an explicitly
loaded base for a local or packed snapshot.

For an earlier completed run, build the regular adapter from its saved fit
without requesting new teaching prompts or judgments.

```sh
particle-text-distill --model tiny-aya --snapshot "$AYA_SNAPSHOT" --run ./rhyming-aya
```


In those ParticleGAN 0.12.0 trials for “answer in short, clearly rhyming couplets,”
both models qualified 24
teaching contexts and froze 72 response rows. Each used four development
prompts and four separate held-out prompts. The final Tiny Aya adapter
measured +0.593 mean held-out effect at strength 1.5 with the early schedule.
The Glimmer adapter measured +0.053 at constant strength 2.0. Three of its
four held-out replies changed very little on the rhyme score. Both exports
reproduced the first held-out reply token for token after reload.


### Inkling 2 Mini

Install the Inkling product’s separate `vibe` environment to use `inkling-vibe`.
A NanoGPT language model writes neutral tasks, three different ways to express
the phrase, and stronger training instructions for the 24 contexts. The initial
plan is saved before GPU admission. A prompt-only retry reuses completed batches
from `prompt-rewrites/`. Set `INKLING_PROMPT_MODEL` to override Gemini Flash.
Inkling generates matched replies and Jev scores the original phrase. The winning
treatment’s stronger instruction supplies the positive target for stock Unified v22
training on the final attention block. Inkling runs 448 updates on a 1,024-step
optimizer schedule and uses the final RAW for Anima’s constant-strength search and verifies the full scalar trace before
judging the reserved setting on separate held-out prompts. An intact, positive
held-out gain and token replay are required for a successful run.

### Pretrained text completion backends

A backend can supply `TextBackend.completion` with a `ContinuationPrompts`
collection. Its task templates are unfinished passages with a topic placeholder.
The writer proposes neutral prefixes and three worked examples about other
subjects. The model sees an example only when collecting a styled teacher.
Ranking, its replacements and confirmation have their own reserved prefixes.
Resumed collection and frozen refits exclude them from training.

When the requested form needs different subject matter or a different answer
cue, set `TextBackend.select_completion` to a function of the vibe. Return the
default collection for ordinary requests. A specialized collection can supply
its own topics and a versioned `CompletionWriter`. Its `prepare_scene` function
turns validated author output into one neutral prefix and three pairs of
worked examples. The prompt receipt saves both the authored rows and the
actual inputs shown in Studio. Change the writer version whenever the format
changes. The teacher journal records that version so a resumed search cannot
mix examples from different formats.

When collection stops partway through the first round, a continuation
checks the writer, task, inputs, hashes and prepared examples against the
saved plan. It keeps earlier decisions and uses the remaining topics
without calling the writer again. If there is no complete matching plan,
the writer prepares another round for the missing topics.

The model can return a rejection reason from
`teacher_rejection(prompt, cue, reply)` when a continuation copies a hidden
example. The trainer retains the reply and reason, skips the judge call and
tries another example. The judge sees only the neutral prefix and continuation.

Override `TextModel.completion_stop(prompt_length)` to return a Transformers
stopping criterion for the end of one passage. The judge reads the continuation
against the exact prefix. If the token budget expires first, the reading stays
unmeasured. The trainer can try another teacher or a reserve control. Existing
chat plugins can leave both hooks unset.

### Merge text sliders

Install the text runtime and the core merge command. Select the model used to
train both exports. The weights below are the same signed strengths that the
runtime receives when sampling a rack.

```sh
particle-slider merge --model tiny-aya --slider first.safetensors 1 --slider second.safetensors -0.5 --out blend.safetensors
particle-text-vibe --model tiny-aya --snapshot "$MODEL_SNAPSHOT" --prompt "Name three colors in a garden." --adapter blend.safetensors --strength 1
```

The text-vibe provider supports Tiny Aya, Glimmer (`glimmer` or
`glimmer-30b`) and Inkling 2 Mini (`inkling-2-mini`). A saved union retains
each source's router, native tensor values and early, late or constant token
schedule. The outer strength scales the entire blend. Reusing a saved union
as a source preserves its signed contributions. Sources in one union must share
their training release, native targets and base identity. Older routed,
`anima-2b-v2` and Joint2 RAWs retain their training release and geometry.
The reader rejects version and preset mismatches. The writer deduplicates
identical tensors and applies lossless compression, including bytewise
differences where adjacent blocks share initialization. Size depends on the
source weights. The receipt measures serialized ensemble and individual
source deltas on CPU probes for every target at token positions 0, 4 and 8.


### Native teacher admission

The native image, text and music trainers keep collecting distinct contexts until
the teacher target is met. A batch with zero admissions lowers the intended-effect
cutoff by five percentage points and reuses measured candidates. The native
quality and gain checks apply at every cutoff. Set
`SLIDERS_VIBE_TEACHER_BATCH_SIZE` to change the default of eight measured
attempts. Teacher receipts record cutoff changes.

For long demonstrations, set `CompletionWriter.batch_size` to the number of
topics that fit in one writer response. The default is three. Set
`example_words` and `example_chars` to bound each example separately.
Neutral prompts keep the same limits. A backend can set `TextBackend.reply_tokens` so CLI
recovery accepts its saved budget. Other backends keep their existing limit.
A model can supply `completion_options(prompt, cue, input_length)` for
format-specific generation settings such as chunking a long prefix.
