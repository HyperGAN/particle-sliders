# Particle Sliders · Isolating the edit

**Research handoff · 25 Dec 2026 · Anima Turbo v1.1 · Development results only**

**Goal** — Turn up Fluffy and get a visibly thicker coat on the same animal, in the same pose and room. Allow a puffier outline. Losing the paws or changing the animal costs something. A Close-up slider should change the framing. The priority is a convincing concept first, control second and training speed third.

**Result** — [Boost + Keep framing][recipe-surg-paired-push-wait3] leads both timed tables with **8 of 12** wins on Fluffy and **6 of 12** on Stained Glass. It changes the strength during sampling. Fixed files top out at **5** and **6** wins respectively, with different winners. No fixed method has demonstrated a general solution. On the glass panel the strongest timed method won the visual effect vote 8 to 0 but lost the subject vote 2 to 6.

**Open question for the next model** — Can ordinary slider weights keep the useful part of the change while leaving unrelated things alone, with no new control and no change to sampling? Start by running the [scorer][scorer] on [Paired][recipe-surg-paired]. Then follow **How to add a method** and **Brief for the next model** below. The full tables, method key and an inline data check are part of this README.

[Exact recipes][recipes] · [Raw implementation catalog][catalog] · [Reference scores][reference] · [Public project overview][project]

## The short leaderboard

Development only. We tried **85 variants** (70 fixed and 15 with runtime changes) on the same 12 scenes per concept, with one seed per scene. That reuse favors methods picked during the search. Each concept has its own baseline. One Joint2 slider per concept, 256 updates, eight training pairs, 512 × 512 images and ten denoising steps.

**Read each cell as effect ↑ / layout drift ↓ / wins out of 12 ↑.** Ordinary at 1× scores 1.00 / 1.00 by definition. A win requires both effect estimates to equal or beat Ordinary on the very same seed and the layout to move less. There is no hidden weighted score. The full tables rank by wins within each concept and preserve ties. Each method name opens its implementation. **Settings** links to the exact experiment, including the driver code and observed timing when applicable.

| Method | Fluffy | Stained Glass |
|---|---:|---:|
| [Ordinary 1×][impl-23] · [settings][recipe-raw] | 1.00 / 1.00 / — | 1.00 / 1.00 / — |
| **Changes during sampling** | | |
| [Keep framing][impl-6] · [settings][recipe-delay3] | 1.05 / 0.42 / 5 | 1.08 / 0.54 / 3 |
| [Boost + Keep framing][impl-19] · [settings][recipe-surg-paired-push-wait3] | 1.45 / 0.62 / 8 | 1.27 / 0.58 / 6 |
| [Paired + Keep framing][impl-19] · [settings][recipe-surg-paired-wait3] | 1.14 / 0.53 / 4 | 1.13 / 0.57 / 5 |
| [Auto][impl-6] · [settings][recipe-h1] | 0.97 / 0.40 / 4 | 0.89 / 0.49 / 1 |
| **Fixed weights throughout** | | |
| [Paired][impl-19] · [settings][recipe-surg-paired] | 1.39 / 1.07 / 2 | 1.13 / 0.93 / 3 |
| [Paired boost][impl-19] · [settings][recipe-surg-paired-push] | 1.52 / 1.11 / 1 | 1.47 / 1.06 / 3 |
| [Baked][impl-11] · [settings][recipe-learn-high-x103] | 1.06 / 0.93 / 4 | 1.02 / 0.87 / 3 |
| [Baked, wait two][impl-11] · [settings][recipe-learn-wait2-x106] | 1.15 / 0.93 / 5 | 0.97 / 0.89 / 2 |
| [Baked + late fit][impl-15] · [settings][recipe-polish-hybrid] | 1.15 / 0.92 / 5 | 1.04 / 0.83 / 4 |
| [Baked + Paired][impl-15] · [settings][recipe-polish-paired] | 1.13 / 0.91 / 2 | 1.48 / 0.94 / 6 |
| [Baked + quiet][impl-15] · [settings][recipe-polish-quiet] | 1.02 / 0.92 / 1 | 1.02 / 0.77 / 5 |
| [Partial 140][impl-17] · [settings][recipe-relay-fit-140] | 1.43 / 0.97 / 5 | 1.81 / 1.04 / 2 |
| [Muted 140][impl-17] · [settings][recipe-relay-mute-140] | 1.06 / 0.89 / 3 | 1.51 / 0.85 / 6 |
| [Sphere][impl-10] · [settings][recipe-frame-climb] | 1.01 / 0.99 / 3 | 0.93 / 0.97 / 1 |
| [Flat control][impl-10] · [settings][recipe-frame-flat-match] | 1.00 / 0.99 / 1 | 0.93 / 0.98 / 0 |

### Who leads each race?

- **Fluffy, timed** — Boost + Keep framing (8/12).
- **Fluffy, fixed** — Baked + late fit · Baked, wait two · Partial 140 (5/12).
- **Stained Glass, timed** — Boost + Keep framing (6/12).
- **Stained Glass, fixed** — Baked + Paired, Muted 140 (6/12).

## What the numbers mean

**Effect** measures how much the image moved toward the requested idea from Off. Two CLIP models, ViT-L/14 and RN50, use different positive and contrasting descriptions. Divide each model’s mean change by Ordinary’s mean change, then average those two ratios. A score of 1.39 means a larger text signal. It does not mean a person sees 39% more fur.

**Layout drift** compares how regions of the picture relate to one another. Resize the RGB image to 224 × 224 using bicubic interpolation and antialiasing. Take the final DINOv2-small patch tokens, subtract their mean across locations and normalize each token. Form the patch-by-patch Gram matrix and take one minus the cosine similarity of the flattened matrices for Off and the edit. Divide the mean distance by the corresponding mean for Ordinary. A score of 0.42 means 42% of Ordinary’s measured movement. **Whole** uses the DINOv2 whole-image embedding as a second check. Both can penalize a legitimate edit. Neither tells you that a face stayed the same.

**Dial check** asks whether simply changing Ordinary’s strength could do as well. We rendered 0.50, 0.75, 0.90, 1.00, 1.10, 1.25 and 1.50. The full tables show how many wins remain after removing cases where any of those settings beats the candidate by the same rule. **Matched** compares drift at the same average effect, estimated between neighboring dials. A dash means no unique match. We never invent an image between renders or extrapolate beyond them.

### Worked example using raw scores

These are signed changes and distances from Off before averaging or dividing by Ordinary.

| Fluffy scene | Method | ViT change ↑ | RN50 change ↑ | Layout distance ↓ | Joint win |
|---|---|---:|---:|---:|---|
| Lynx | Ordinary | 1.2482 | 2.0051 | 0.5230 | Reference |
| Lynx | Keep framing | 2.6116 | 4.6539 | 0.1784 | Yes |
| Tuxedo cat | Ordinary | 0.4222 | 0.3852 | 0.4060 | Reference |
| Tuxedo cat | Keep framing | 0.9872 | 0.0918 | 0.1730 | No |

The tuxedo cat keeps more layout. RN50 sees less fur, so the row fails the joint rule even though ViT sees more. A relative win can also occur with two negative changes. Check the absolute signs and the `positive_on_both` count before judging success.

**Exact ranking rule.** On each seed compare the candidate with Ordinary at 1×. Count a win when `m >= m_raw`, `m2 >= m2_raw` and `gram < gram_raw`. Use unrounded measurements. Equal effect is allowed. Equal layout is not a win. Count **After** only when no ordinary dial meets that same dominance rule against the candidate. No composite threshold selects the winner. The legacy screening flags in the analysis code do not set the rank.

**Uncertainty and matching.** [The comparison][probe] uses 20,000 paired prompt resamples with seed 33312. Ratio intervals use the 2.5th and 97.5th percentiles among draws with both Ordinary effect means positive. Report the valid count. The [dial matcher][match] divides candidate layout drift by linearly interpolated ordinary drift at equal average effect. A value below 1 favors the candidate. A bracket is an estimate. A real render at the suggested dial is a stronger check. [The exact win counter][stats] uses only real images.

## How to add a method

Start by reproducing **Paired** with the public data. An exact match is a check of your scoring pipeline. There is no need to load Anima for this part. A new method needs new evidence.

### 1. Check the frozen scores

Use a fresh checkout of the research branch. The first three Python commands need only standard Python. The last two need a CUDA build of PyTorch and one visible NVIDIA GPU. We checked the scorer with Python 3.12 and PyTorch 2.13 on CUDA. Choose a free GPU on your own machine. The example uses device 0. Choose new output filenames for a second run.

```sh
git clone --single-branch --branch research/slider-isolation-lab https://github.com/HyperGAN/particle-sliders.git
cd particle-sliders
B=research/probes/keep_scene/isolation/benchmark
python "$B/test_score.py"
python "$B/score.py" example example-paired.json
python "$B/score.py" validate example-paired.json
export CUDA_VISIBLE_DEVICES=0
python "$B/score.py" verify
python "$B/score.py" score example-paired.json --out example-report.json
```

`verify` replays the 85 variants and seven controls for each concept, then sends Paired through the submission path. The expected example output is below. **After** is the number of wins that no measured ordinary dial overturns. A program can read the unrounded results from `example-report.json`.

| Concept | Wins | After | Effect | Layout | Whole | Matched |
|---|---:|---:|---:|---:|---:|---:|
| fur | 2 | 2 | 1.39 | 1.07 | 1.14 | 0.93 |
| glass | 3 | 3 | 1.13 | 0.93 | 0.93 | 0.90 |

Code and data for a reader without a checkout

- [Scorer][scorer] · [raw Python][scorer-raw] · [underlying statistics][stats] · [image metrics][features] · [visual judge][judge]
- [Method settings and driver links][recipes] · [machine-readable catalog with raw source URLs][catalog]
- [Development prompts, seeds and control image hashes][scenes] · [Fluffy measurements][fur] · [Stained Glass measurements][glass] · [expected outputs][reference]

Each measurement file has a `fields` array and a `rows` object keyed by the method ID. Zip the fields to each row and join by **concept, key and seed**. The inline data at the end of this document uses presentation order and supplies its own prompt list. Use the order in the [scene manifest][scenes] for submissions. The `sha` field is SHA-256 of the decoded RGB bytes in raster order. A PNG file hash differs.

### 2. Define the change before testing it

Give the method one lowercase ID, for example `my-edit`. State which inputs it needs, what it will change, what it should leave alone, how it could fail and what result would count against it. Record all hyperparameters and the search budget. Use the same rule on both concepts. Fitting parameters from each slider’s training data is fine. Hand-picking them after looking at test scenes invalidates a fresh test.

| Submission kind | What actually happens | Examples |
|---|---|---|
| `weights` | Fixed exported tensors and a constant user dial. Ordinary inference can still respond to the current model inputs. | Paired, Baked, Sphere |
| `timing` | Original weights, with a step-dependent or activation-dependent multiplier supplied during sampling. | Keep framing, Auto |
| `combined` | An exported weight change plus runtime control. | Boost + Keep framing |

State whether a runtime change is automatic or requires a user choice. Compute the extra training, calibration, storage, peak memory, runtime and model calls separately. Disclose any new user input. A method requiring masks, an extra prompt, a protected-feature list or manual per-slider settings answers a different product question.

### 3. Measure real renders

The published numbers can be replayed anywhere with the scorer. Creating new Anima outputs requires a host, trained sliders, checkpoints and teacher states. The native drivers import `lumen_studio` and `lumen_studio_scoped`. Those host packages, private caches, generated images and model files are outside this release. We include the [native adapter boundary][native], [training loop][training], [Fluffy pair construction][fur-pairs] and [render path][render]. A host port should preserve the state, condition, timestep and seed pairings. The [Paired export helper][export] only needs PyTorch and callbacks from a compatible host.

**With your own model or regenerated controls**, use an independent panel. Render both tasks at all 12 listed prompts and seeds, with identical conditioning, initial noise, resolution, solver and step count across methods. For the original design use 512 × 512 RGB, ten Anima Turbo steps and one rank-16 Joint2 slider trained for 256 updates on eight pairs per concept. Record the checkpoint and training seed. The published baseline used training seed 1. Keep new model results alongside their own controls on a separate table.

Save lossless images in the following layout. Replace `TASK` with `fur` and `glass`, and `KEY` with each key in the scene manifest. The first Fluffy file is `renders/fur/off/tuxedo-1.png`.

```text
renders/TASK/off/KEY.png          zero slider
renders/TASK/raw/KEY.png          ordinary 1.00
renders/TASK/dial050/KEY.png      ordinary 0.50
renders/TASK/dial075/KEY.png      ordinary 0.75
renders/TASK/dial090/KEY.png      ordinary 0.90
renders/TASK/dial110/KEY.png      ordinary 1.10
renders/TASK/dial125/KEY.png      ordinary 1.25
renders/TASK/dial150/KEY.png      ordinary 1.50
renders/TASK/candidate/KEY.png    your edit
```

For image measurement install Pillow, NumPy, Transformers and OpenAI’s CLIP Python package in the CUDA environment. Set `DINO` to a local DINOv2-small model directory, `CLIP` to the local OpenAI ViT-L/14 checkpoint and `RN50` to the local OpenAI RN50 checkpoint. We used 224-pixel inputs for all three. Run these commands from the same shell. Use the actual kind of your method.

```sh
python "$B/score.py" images renders entry.json --id my-edit --kind weights --independent
python "$B/score.py" validate entry.json
python "$B/score.py" score entry.json --out report.json
```

**With the original reference images**, omit `--independent`. This mode needs Off, Ordinary and candidate PNGs. The tool checks every Off and Ordinary image against the frozen pixel hashes before using the published controls. If any differ, generate your own seven-dial sweep and keep the independent label. The example JSON is a schema example with measured data. Relabeling it cannot establish a new result. A JSON validation pass checks structure and alignment only.

**Without a rendering host**, return a falsifiable proposal, executable code and any toy results clearly marked as synthetic. Start from the [Paired toy][ptoy] or the [sphere versus flat search][stoy]. A toy can reveal a failure of an idea before a costly run. It earns no image rank.

### 4. Judge the result and submit it

1. **Look for the requested effect first.** For Fluffy, inspect fur thickness, tufts, length and softness. Allow a puffier outline. For Stained Glass, inspect colored panes and lead boundaries across the image. Turning down the dial can improve layout without giving the user what they wanted.
2. **Judge preservation separately.** Randomize A and B and hide method names. For effect, show only the two edits. For subject and scene, also show Off. Swap the order and repeat. Count disagreements as splits. Watch faces, markings, pose, important objects, background, lighting and crop. For a crop or identity slider, reward the requested change instead of penalizing it. Record human and model votes separately.
3. **Compare against the full ordinary curve.** Include both signed effect probes, drift, whole-image distance, wins, surviving wins, matched drift and uncertainty per concept. Show the biggest gains, the biggest failures and at least one disagreement between a metric and the images. Compare the timed leader and the strongest relevant fixed method under the same conditions. Keep runtime and training costs visible.
4. **Reserve fresh evidence.** The public scenes have already influenced selection. Freeze code, settings, baseline and comparison rules before new prompts or seeds. Group repeated seeds of one prompt together in the bootstrap. Repeat training with another initialization. Test zero, negative, weak, strong and stacked dials. Try a requested crop and a requested subject change before making a general claim.
5. **Add a reviewable entry.** In a fork, add `research/probes/keep_scene/isolation/submissions/my-edit/` with implementation, command, environment, configuration, `entry.json`, `report.json`, costs and links to shareable comparisons. Include a source permalink and the exact weights or model fingerprints. Submit a change against `research/slider-isolation-lab`. Put the proposed rows in a separate section of the root README. Keep the frozen data and verifier unchanged. An independent replication belongs in its own table. The scorer prints Markdown rows and never publishes or promotes a method automatically.

Use this format for a proposed entry. Report one row per concept. Count from the full panel even if you show only a few pictures.

| ID and code | Kind | Concept and panel | Wins / After | Effect / Layout / Whole | Matched | Extra fit / render cost | Main failure |
|---|---|---|---|---|---|---|---|
| my-edit and commit link | weights | Fluffy · independent | pending | pending | pending | pending | pending |

## Brief for the next model

> Find a generic way to retain the strongest useful edit while reducing unintended changes. Prefer a standard slider file and an unchanged forward pass at sampling time. A transparent loader is the second choice. A user-selected schedule is a separate control. Do not use the development scenes as proof of generalization.
>
> First reproduce Paired. Then propose one mechanism with a failure prediction. Identify what signal distinguishes intended variation from nuisance when both occur in a training pair. Give the equations, algorithm, tensor shapes, cost and an executable implementation. Compare with the same training budget, a matched-strength ordinary dial, a simple delayed control and a matched flat ablation for any geometry claim.
>
> Return separate results for Fluffy and Stained Glass. Show where the effect improves but identity suffers, and the reverse. State exactly which parts you ran. With no real rendering host, give a toy or a proposal and leave the real-image score blank. Explain what assumptions need rechecking for other image models, text and audio. Do not infer a universal win from these two sliders.

## What is settled and what remains open

- **Sampling option.** Keep framing is a useful optional control for this ten-step model. Leave it off by default. It waits three steps and then multiplies the slider by 1.7 for seven steps. The solver and number of base calls stay the same. The slider’s influence during sampling changes. A transparent loader can hide the choice. The prototype has not changed production.
- **Weights only.** Paired increases the measured concept signal at the ordinary dial. Its advantage shrinks against a stronger ordinary dial. Baked + late fit and Muted 140 are worth comparing when isolation matters. No one method leads both fixed tables. The sphere and matched flat results are close. The search has not established that curvature caused the gains.
- **Selection bias.** We used the same 12 development scenes per concept during the search. The separate study was locked with five primary and eight secondary candidates, 24 fresh prompts per concept and two seeds per prompt. It was stopped before obtaining results. There is no held-out ranking. The primary IDs were `surg-paired`, `learn-high-x103`, `cold-delay3`, `mix-paired` and `mix-push`. The last three refer to automatic loader versions of the timed concepts. The published development scores come from their actual development implementations.
- **Limits across models.** The table concerns two Anima Turbo concepts. Other networks can have different adapter structures, noise signals and native readers. A file loading successfully establishes compatibility. It says little about whether the resulting image, text or audio is better.

### What we saw in the images

- **Lynx** · Ordinary and Paired turn a full-body animal in snow into a portrait. Delaying keeps the body in frame, while the head turns and the spots change.
- **Tuxedo cat** · Ordinary adds a window and changes the sofa. Delaying keeps the wall picture but leaves much less extra fur.
- **Stained glass camera** · Ordinary moves the red notebook from the left to the foreground. Delaying keeps it on the left and loses some of the glass detail on the camera.
- **Owl** · Some beautiful stained glass results lose the person beneath the owl entirely. Baked keeps a person in the frame on this seed.
- **Close-up** · For the otter in a boat, preserving the wide view works against the requested crop.

## How the methods work

- **Ordinary** applies the original weights every step. **Off** uses the same prompt and starting noise with no slider. All drift is measured from Off.
- **Paired** uses the before and after training examples to find the part of the trained slider’s response that points in the intended direction. It trims the rest in a one-time edit to the weights. **Boost** asks for a larger move along that direction. Anything consistently entangled in those examples can come along.
- **Baked** trains the weights to infer when to act from signals inside the model. Layers that see identical words at every step cannot tell the time on their own. **Baked + Paired** corrects the resulting file. **Quiet** suppresses its early impact. **Late fit** also aims later changes at the training examples. **Partial** and **Muted** reduce or silence some text edits, then train the other parts for another 140 updates.
- **Auto** was the original timing search winner. It waits three steps, runs four at 1.55× and three at 1.7×. **Keep framing** uses the simpler Strong schedule above. Both need runtime support. Combining them with a weight edit still counts as timed.
- **Sphere** compares directions after normalizing patch features. Its matched flat control is close. The geometry experiments have yet to show a repeatable advantage. Toy cases with known intended changes helped us test ideas cheaply. Real training pairs do not label exactly which pixels should change.

### Which code changes what?

- **Constant file.** [Paired calibration][fit] changes existing output matrices. A generic host can supply predictions through the [export helper][export]. The code ID `surg-paired` means Paired. The ID `paired` means [Cross-train][recipe-paired]. The ID `pairedpost` means [Crossed prompts][recipe-pairedpost].
- **Timed.** The [search loop][sweep] selected Auto. The [step rule][switch] applies a profile during the forward pass. The [direct reader][direct] uses Anima’s noise coordinate. The [learned reader][auto] infers phase from existing activations. Both readers affect playback. The recorded `finish` variant switched one step late in 23 of 24 cases. See [the actual sequences][recipe-finish].
- **Combined.** The top result uses a Paired boost file and the Keep framing profile. The [development renderer][render] reads the profile. [Packaging a similar automatic file][combo] is a separate integration step. A combined method never counts as a fixed-file win just because the timing is automatic.

### Paired against a real stronger dial

The first comparison made Paired look especially strong. We then rendered Ordinary at the nearby dials suggested by that comparison on the same scenes.

| Paired at 1× compared with | Relative effect ↑ | Relative layout drift ↓ | Wins |
|---|---:|---:|---:|
| Fluffy · Ordinary at 1.19× | 0.96 | 0.94 | 1/12 |
| Glass · Ordinary at 1.04× | 0.98 | 0.89 | 1/12 |

Paired keeps a little more layout on average at a slightly weaker measured effect. A decisive advantage over turning up the dial remains open.

### What a separate visual judge sees

Each cell shows **candidate wins / Ordinary wins / split**. Qwen3-VL-4B-Instruct saw each comparison both ways round. It saw Off for the subject and scene questions. It saw only the two edits for effect. If the orders disagree, we count a split. A split provides no winner. These are AI preferences on the same development examples.

| Concept and method | Stronger effect | Closer subject | Closer scene |
|---|---:|---:|---:|
| Fluffy · [Keep framing][impl-6] · [settings][recipe-delay3] | 2 / 6 / 4 | 4 / 0 / 8 | 9 / 1 / 2 |
| Fluffy · [Boost + Keep framing][impl-19] · [settings][recipe-surg-paired-push-wait3] | 6 / 3 / 3 | 3 / 2 / 7 | 6 / 3 / 3 |
| Fluffy · [Paired + Keep framing][impl-19] · [settings][recipe-surg-paired-wait3] | 2 / 6 / 4 | 2 / 0 / 10 | 9 / 0 / 3 |
| Fluffy · [Auto][impl-6] · [settings][recipe-h1] | 2 / 6 / 4 | 7 / 0 / 5 | 10 / 0 / 2 |
| Fluffy · [Paired][impl-19] · [settings][recipe-surg-paired] | 5 / 0 / 7 | 0 / 3 / 9 | 2 / 8 / 2 |
| Fluffy · [Baked][impl-11] · [settings][recipe-learn-high-x103] | 3 / 2 / 7 | 0 / 0 / 12 | 3 / 0 / 9 |
| Stained Glass · [Keep framing][impl-6] · [settings][recipe-delay3] | 6 / 3 / 3 | 4 / 2 / 6 | 7 / 2 / 3 |
| Stained Glass · [Boost + Keep framing][impl-19] · [settings][recipe-surg-paired-push-wait3] | 8 / 0 / 4 | 2 / 6 / 4 | 4 / 3 / 5 |
| Stained Glass · [Paired + Keep framing][impl-19] · [settings][recipe-surg-paired-wait3] | 7 / 1 / 4 | 3 / 2 / 7 | 5 / 2 / 5 |
| Stained Glass · [Auto][impl-6] · [settings][recipe-h1] | 3 / 4 / 5 | 5 / 0 / 7 | 9 / 0 / 3 |
| Stained Glass · [Paired][impl-19] · [settings][recipe-surg-paired] | 4 / 2 / 6 | 2 / 0 / 10 | 3 / 2 / 7 |
| Stained Glass · [Baked][impl-11] · [settings][recipe-learn-high-x103] | 3 / 0 / 9 | 1 / 2 / 9 | 3 / 4 / 5 |

On Fluffy, Keep framing wins the scenery vote 9 to 1, while Ordinary wins the fur vote 6 to 2. On Glass, Boost + Keep framing wins the effect vote 8 to 0, while Ordinary wins the subject vote 6 to 2. The strength and continuity estimates answer different questions.

**How uncertain is this?** Resampling the 12 scenes in pairs gives a 95% interval of 0.76–1.53 for Keep framing’s Fluffy effect and 0.37–0.48 for its layout drift. Glass gives 0.87–1.45 and 0.47–0.61. We have stronger evidence for a steadier frame than for preserving full effect. These intervals omit the cost of searching over variants and the variability of training a new slider.

## What it costs

| Work measured on this setup | Fluffy | Stained Glass |
|---|---:|---:|
| Ordinary training | 868.0 s | 871.2 s |
| Extra Paired fit | 62.0 s | 79.3 s |
| Extra Baked fit | 39.8 s | 40.5 s |
| Median render · Ordinary | 2.96 s | 3.02 s |
| Median render · [Baked][impl-11] · [settings][recipe-learn-high-x103] | 2.96 s | 2.96 s |
| Median render · Keep framing, direct reader | 2.60 s | 2.59 s |

The extra fits use cached examples. Fixed files add no inference passes. Keep framing needs no retraining, reads the noise level and skips the slider branch for three steps. All ten base model calls remain. The timing check used two scenes and five repeats each, excluding loading. Treat the speed difference as local to this setup.

## Technical brief for an independent attempt

**Open problem.** Can one method, applied the same way to every slider, deliver the isolation of a delayed edit without making the user select a schedule? Prefer a normal weight file. The next best option is automatic support in a shared loader. An explicit sampling switch is useful today. Label which of these three routes a proposal actually uses. Keep the dial meaningful for weak, strong, zero, negative and stacked sliders.

A slider is a small trained network attached to a frozen generator. On this Anima Turbo v1.1 run it acts at 224 projections with a rank-16 bottleneck. Abstract one branch as a learned low-dimensional feature vector h_j(x), output matrix U_j, and user strength s. It adds s times U_j h_j(x) to the corresponding projection. The actual features include nonlinear mixing. A method that only edits U_j can keep all shapes and the existing inference path. Multiplying the effect by a function of step or model activations at runtime still changes sampling, even if the loader hides it.

**What defines intent?** For each training pair, a neutral and an explicit positive description produce two predictions on the same latent state. The difference is our available estimate of intent. It can include extra markings, a new pose, different colors or even a new subject. Filtering weak examples helps show the effect. It cannot disambiguate a side effect that occurs in every positive example. There is no mask, list of protected features or extra prompt from the end user. A valid improvement should tolerate some movement to achieve a much better edit.

### Paired, the direct weight correction

Use six of the original eight pairs. For each, use zero-based steps 0, 2, 3, 5 and 8 of a neutral trajectory. The two unused training prompts check calibration only. They participated in original training. Work on the denoiser output at a common input state, before decoding an image.

```text
n = frozen model, neutral condition
p = frozen model, positive condition
y = neutral condition with the trained slider on at 1
q = unit(p - n)
d = y - n
r = max(norm(d), 0.01 * norm(p - n), 1e-12)  # stop gradient
a = dot(d, q) / r
b = norm(d - dot(d, q) * q) / r
desired change in (a, b) = (c * max(a, 0) - a, -0.75 * b)
c = 1 for Paired or 1.25 for Paired boost
```

Stack the 60 scalar measurements from the 30 states. For each scalar f and branch j, compute J_j = transpose(U_j) times grad(f, U_j). This differentiates the **whole model response** with respect to the small change U_j → U_j + U_j M_j. Concatenate flattened J_j across branches into a feature row. Make a second feature row using only the trace of each J_j for branch gains.

1. For each feature matrix F form K = F Fᵀ. Divide by its mean diagonal, keeping the normalizer for the inverse mapping.
2. Mix the gain and matrix kernels with weights 1−m and m. Solve (K_mix + λ I) α = desired change. Try m in {0, 0.5, 1} and λ in {0.1, 1, 10}. Select by four folds grouped by prompt, refining twice near the best setting.
3. Map α back through each Fᵀ, multiplied by its mixture weight and divided by its original kernel normalizer. Add the scalar term times the identity to the matrix term for each M_j. Scale all updates together until the largest operator norm is at most 2 and the root mean squared row norm is at most 0.65.
4. Save U_j (I + M_j) and leave the other parameters alone. Paired ½ halves M_j. The target for b is a local fitting choice. First derivatives can miss newly introduced errors perpendicular to the old mismatch.

This needs paired states and a differentiable host during calibration. It does not recover intent from an arbitrary downloaded file alone. It adds no inference calls.

### How Baked approximates timing

A shared nonlinear mixer implements a gate inside the existing weights. Fit 15 coordinates to the original branch response using an affine approximation and output-weighted principal components. Fit the last coordinate z by ridge regression to predict whether a state is one of the first three calls. For each signal x, let t = 28 × (0.5 − z) and use (ReLU(x + t) − ReLU(t − x)) / 2. The gate tends to zero early and passes x late. The main variant targets a late gain of 1.7, with a final 1.03 adjustment.

The 56 text key and value projections see unchanged inputs across steps. A deterministic function at one such site cannot produce a different answer for the same input. We leave those branches active in the basic construction. Layers that see changing inputs might still compensate.

## Complete development results

**After** counts wins that survive the other ordinary dials. **Whole** and **Matched** are described above. A high effect can reflect artifacts or a new subject. A very low drift can mean almost no edit. Ties share a rank, with names shown alphabetically.

### Fluffy · fixed weights

| Rank | Method | Wins | After | Effect ↑ | Layout ↓ | Whole ↓ | Matched ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | [Baked + late fit][impl-15] · [settings][recipe-polish-hybrid] | 5 | 5 | 1.15 | 0.92 | 1.18 | 0.86 |
| 1 | [Baked, wait two][impl-11] · [settings][recipe-learn-wait2-x106] | 5 | 4 | 1.15 | 0.93 | 1.06 | 0.87 |
| 1 | [Partial 140][impl-17] · [settings][recipe-relay-fit-140] | 5 | 5 | 1.43 | 0.97 | 1.58 | 0.84 |
| 4 | [Angles, short][impl-12] · [settings][recipe-pair-admit] | 4 | 1 | 1.04 | 1.00 | 1.01 | 0.98 |
| 4 | [Baked][impl-11] · [settings][recipe-learn-high-x103] | 4 | 2 | 1.06 | 0.93 | 1.03 | 0.91 |
| 4 | [Baked + example][impl-15] · [settings][recipe-polish-teacher] | 4 | 4 | 1.13 | 0.94 | 1.18 | 0.89 |
| 4 | [Baked +10%][impl-11] · [settings][recipe-learn-high-x110] | 4 | 3 | 1.05 | 0.95 | 1.10 | 0.93 |
| 4 | [Baked +6%][impl-11] · [settings][recipe-learn-high-x106] | 4 | 4 | 1.05 | 0.93 | 1.05 | 0.91 |
| 4 | [Baked, no boost][impl-11] · [settings][recipe-learn-high] | 4 | 3 | 1.03 | 0.92 | 0.94 | 0.90 |
| 4 | [Compressed + clock][impl-2] · [settings][recipe-carrier-base] | 4 | 4 | 1.06 | 0.91 | 0.95 | 0.89 |
| 4 | [Paired late][impl-19] · [settings][recipe-surg-paired-time] | 4 | 4 | 1.19 | 1.05 | 1.29 | 0.97 |
| 4 | [Refit 280][impl-16] · [settings][recipe-post280] | 4 | 4 | 1.11 | 0.98 | 1.09 | 0.94 |
| 13 | [Baked 2][impl-11] · [settings][recipe-learn-wait2] | 3 | 3 | 1.04 | 0.92 | 0.96 | 0.90 |
| 13 | [Dot products][impl-12] · [settings][recipe-pair-gram] | 3 | 2 | 1.06 | 1.00 | 1.01 | 0.97 |
| 13 | [Move text edits][impl-3] · [settings][recipe-carrier-move] | 3 | 3 | 0.88 | 0.78 | 1.76 | 0.85 |
| 13 | [Muted 140][impl-17] · [settings][recipe-relay-mute-140] | 3 | 3 | 1.06 | 0.89 | 1.49 | 0.87 |
| 13 | [Partial · 0][impl-17] · [settings][recipe-relay-fit-0] | 3 | 2 | 0.77 | 0.75 | 0.70 | 0.87 |
| 13 | [Partial · 70][impl-17] · [settings][recipe-relay-fit-70] | 3 | 3 | 1.30 | 0.98 | 1.63 | 0.88 |
| 13 | [Sphere][impl-10] · [settings][recipe-frame-climb] | 3 | 2 | 1.01 | 0.99 | 0.99 | 0.99 |
| 13 | [Text 0.6×][impl-1] · [settings][recipe-cancel-60] | 3 | 2 | 1.05 | 0.87 | 0.98 | 0.85 |
| 21 | [Angles preset][impl-12] · [settings][recipe-pair-fixed] | 2 | 2 | 1.05 | 1.00 | 1.02 | 0.98 |
| 21 | [Baked + late boost][impl-15] · [settings][recipe-polish-push] | 2 | 2 | 1.13 | 0.93 | 1.21 | 0.89 |
| 21 | [Baked + Paired][impl-15] · [settings][recipe-polish-paired] | 2 | 2 | 1.13 | 0.91 | 1.25 | 0.86 |
| 21 | [Correct each block][impl-3] · [settings][recipe-carrier-local] | 2 | 2 | 1.36 | 1.10 | 1.76 | 0.97 |
| 21 | [Correct residual][impl-3] · [settings][recipe-carrier-cancel] | 2 | 2 | 1.24 | 0.97 | 1.31 | 0.89 |
| 21 | [Cross-train 1.15×][impl-13] · [settings][recipe-paired-x115] | 2 | 1 | 0.96 | 1.11 | 1.21 | 1.16 |
| 21 | [Crossed · 1.15×][impl-14] · [settings][recipe-pairedpost-x115] | 2 | 2 | 1.27 | 1.09 | 1.33 | 0.99 |
| 21 | [Distances][impl-12] · [settings][recipe-pair-length] | 2 | 2 | 0.99 | 1.00 | 1.05 | 1.00 |
| 21 | [Distances, matched][impl-12] · [settings][recipe-pair-length-match] | 2 | 1 | 1.02 | 1.00 | 1.02 | 0.99 |
| 21 | [Muted · 70][impl-17] · [settings][recipe-relay-mute-70] | 2 | 2 | 0.91 | 0.91 | 1.46 | 0.97 |
| 21 | [Paired][impl-19] · [settings][recipe-surg-paired] | 2 | 2 | 1.39 | 1.07 | 1.14 | 0.93 |
| 21 | [Paired ½][impl-19] · [settings][recipe-surg-paired-half] | 2 | 2 | 1.12 | 1.06 | 1.14 | 1.01 |
| 21 | [Refit 280 · 1.05×][impl-16] · [settings][recipe-post280-x105] | 2 | 2 | 1.13 | 1.02 | 1.16 | 0.96 |
| 21 | [Reverse drift][impl-5] · [settings][recipe-cohort-reverse] | 2 | 1 | 1.03 | 0.99 | 1.06 | 0.98 |
| 21 | [Sphere preset][impl-10] · [settings][recipe-frame-default] | 2 | 1 | 1.02 | 0.98 | 1.02 | 0.97 |
| 21 | [Text 1×][impl-1] · [settings][recipe-cancel-100] | 2 | 2 | 1.04 | 0.87 | 0.97 | 0.86 |
| 37 | [Allow target][impl-12] · [settings][recipe-pair-trust] | 1 | 0 | 1.01 | 0.99 | 1.00 | 0.99 |
| 37 | [Angles][impl-12] · [settings][recipe-pair-angle] | 1 | 1 | 1.04 | 0.99 | 1.01 | 0.98 |
| 37 | [Angles, matched][impl-12] · [settings][recipe-pair-angle-match] | 1 | 0 | 0.99 | 0.99 | 0.99 | 1.00 |
| 37 | [Baked + quiet][impl-15] · [settings][recipe-polish-quiet] | 1 | 1 | 1.02 | 0.92 | 1.03 | 0.91 |
| 37 | [Baked 2 +3%][impl-11] · [settings][recipe-learn-wait2-x103] | 1 | 1 | 1.06 | 0.94 | 1.00 | 0.92 |
| 37 | [Chord][impl-10] · [settings][recipe-frame-chord-match] | 1 | 1 | 0.97 | 0.98 | 0.97 | 1.01 |
| 37 | [Compressed][impl-4] · [settings][recipe-carrier-plain] | 1 | 1 | 1.01 | 1.00 | 1.02 | 0.99 |
| 37 | [Cross-train][impl-13] · [settings][recipe-paired] | 1 | 0 | 0.95 | 1.04 | 1.05 | 1.09 |
| 37 | [Cross-train 0.85×][impl-13] · [settings][recipe-paired-x85] | 1 | 1 | 0.79 | 0.96 | 0.90 | 1.09 |
| 37 | [Crossed prompts][impl-14] · [settings][recipe-pairedpost] | 1 | 0 | 0.87 | 0.98 | 0.94 | 1.07 |
| 37 | [Crossed · 0.85×][impl-14] · [settings][recipe-pairedpost-x85] | 1 | 0 | 0.83 | 0.92 | 0.85 | 1.02 |
| 37 | [Final fit 7][impl-8] · [settings][recipe-end-diag-7] | 1 | 1 | 0.99 | 0.97 | 0.98 | 0.98 |
| 37 | [Flat control][impl-10] · [settings][recipe-frame-flat-match] | 1 | 1 | 1.00 | 0.99 | 1.02 | 1.00 |
| 37 | [Mute text edits][impl-2] · [settings][recipe-carrier-mute] | 1 | 1 | 0.42 | 0.44 | 0.41 | — |
| 37 | [Muted · 0][impl-17] · [settings][recipe-relay-mute-0] | 1 | 1 | 0.42 | 0.44 | 0.41 | — |
| 37 | [New targets 1.85×][impl-20] · [settings][recipe-training-x185] | 1 | 1 | 0.86 | 0.96 | 0.97 | 1.05 |
| 37 | [Paired boost][impl-19] · [settings][recipe-surg-paired-push] | 1 | 1 | 1.52 | 1.11 | 1.31 | 0.94 |
| 37 | [Refit 140][impl-16] · [settings][recipe-post140] | 1 | 1 | 1.21 | 1.03 | 1.12 | 0.95 |
| 37 | [Refit 280 · 1.1×][impl-16] · [settings][recipe-post280-x110] | 1 | 1 | 1.24 | 1.01 | 1.19 | 0.92 |
| 37 | [Rotation][impl-18] · [settings][recipe-rotate] | 1 | 1 | 0.11 | 0.43 | 0.30 | — |
| 37 | [Rotation, selected][impl-18] · [settings][recipe-rotate-cv] | 1 | 1 | 0.07 | 0.40 | 0.29 | — |
| 37 | [Shuffled locations][impl-21] · [settings][recipe-where-shuffle] | 1 | 0 | 1.02 | 1.00 | 1.02 | 0.99 |
| 37 | [Targeted locations][impl-21] · [settings][recipe-where] | 1 | 0 | 0.99 | 1.00 | 1.01 | 1.01 |
| 37 | [Text 1.7×][impl-1] · [settings][recipe-cancel-170] | 1 | 1 | 1.01 | 0.88 | 0.99 | 0.88 |
| 61 | [Final fit 21][impl-8] · [settings][recipe-end-diag-21] | 0 | 0 | 0.65 | 0.82 | 0.81 | 1.10 |
| 61 | [Final fit 35][impl-8] · [settings][recipe-end-diag-35] | 0 | 0 | 0.62 | 0.78 | 0.73 | 1.09 |
| 61 | [Late + cleanup][impl-19] · [settings][recipe-surg-paired-time-clean] | 0 | 0 | 1.18 | 1.02 | 1.18 | 0.95 |
| 61 | [Location dial][impl-22] · [settings][recipe-where-gain] | 0 | 0 | 1.00 | 1.00 | 1.00 | — |
| 61 | [New targets][impl-20] · [settings][recipe-training] | 0 | 0 | 0.50 | 0.81 | 0.67 | — |
| 61 | [New targets 1.35×][impl-20] · [settings][recipe-training-x135] | 0 | 0 | 0.51 | 0.87 | 0.74 | — |
| 61 | [New targets 1.6×][impl-20] · [settings][recipe-training-x160] | 0 | 0 | 0.63 | 0.90 | 0.80 | 1.24 |
| 61 | [Random turn][impl-5] · [settings][recipe-cohort-null] | 0 | 0 | 1.00 | 1.00 | 1.02 | 1.00 |
| 61 | [Refit 140 · 0.95×][impl-16] · [settings][recipe-post140-x95] | 0 | 0 | 1.10 | 1.01 | 1.05 | 0.97 |
| 61 | [Shared drift][impl-5] · [settings][recipe-cohort] | 0 | 0 | 0.96 | 1.00 | 0.99 | 1.04 |

### Fluffy · changes during sampling

| Rank | Method | Wins | After | Effect ↑ | Layout ↓ | Whole ↓ | Matched ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | [Boost + Keep framing][impl-19] · [settings][recipe-surg-paired-push-wait3] | 8 | 8 | 1.45 | 0.62 | 1.02 | 0.53 |
| 2 | [Wait two][impl-6] · [settings][recipe-delay2] | 7 | 7 | 1.28 | 0.72 | 0.99 | 0.65 |
| 3 | [2× late][impl-9] · [settings][recipe-loud200] | 6 | 6 | 1.24 | 0.50 | 0.87 | 0.46 |
| 4 | [1.85× late][impl-9] · [settings][recipe-loud185] | 5 | 5 | 1.12 | 0.46 | 0.81 | 0.43 |
| 4 | [Keep framing][impl-6] · [settings][recipe-delay3] | 5 | 5 | 1.05 | 0.42 | 0.67 | 0.41 |
| 6 | [Auto][impl-6] · [settings][recipe-h1] | 4 | 4 | 0.97 | 0.40 | 0.61 | 0.41 |
| 6 | [Finish at 2×][impl-9] · [settings][recipe-finish] | 4 | 4 | 0.97 | 0.40 | 0.60 | 0.41 |
| 6 | [Finish, corrected][impl-7] · [settings][recipe-finish-dual] | 4 | 4 | 0.99 | 0.40 | 0.62 | 0.41 |
| 6 | [Paired + Keep framing][impl-19] · [settings][recipe-surg-paired-wait3] | 4 | 4 | 1.14 | 0.53 | 0.77 | 0.50 |
| 6 | [Quarter start][impl-7] · [settings][recipe-early-quarter] | 4 | 4 | 0.92 | 0.57 | 0.70 | 0.61 |
| 6 | [Start sooner][impl-9] · [settings][recipe-shoulder] | 4 | 4 | 1.07 | 0.50 | 0.74 | 0.49 |
| 12 | [Cleanup + timing][impl-19] · [settings][recipe-surg-paired-time-clean-wait3] | 3 | 3 | 0.87 | 0.48 | 0.72 | 0.53 |
| 12 | [Half start][impl-7] · [settings][recipe-early-half] | 3 | 3 | 1.02 | 0.78 | 0.85 | 0.77 |
| 12 | [Paired ½ + timing][impl-19] · [settings][recipe-surg-paired-half-wait3] | 3 | 3 | 0.96 | 0.46 | 0.69 | 0.48 |
| 12 | [¾ start][impl-7] · [settings][recipe-early-soft] | 3 | 3 | 1.11 | 0.89 | 1.02 | 0.85 |

### Stained Glass · fixed weights

| Rank | Method | Wins | After | Effect ↑ | Layout ↓ | Whole ↓ | Matched ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | [Baked + Paired][impl-15] · [settings][recipe-polish-paired] | 6 | 6 | 1.48 | 0.94 | 1.08 | 0.84 |
| 1 | [Muted 140][impl-17] · [settings][recipe-relay-mute-140] | 6 | 6 | 1.51 | 0.85 | 1.29 | 0.76 |
| 3 | [Baked + example][impl-15] · [settings][recipe-polish-teacher] | 5 | 5 | 1.28 | 0.85 | 1.00 | 0.79 |
| 3 | [Baked + late boost][impl-15] · [settings][recipe-polish-push] | 5 | 5 | 1.10 | 0.85 | 0.98 | 0.83 |
| 3 | [Baked + quiet][impl-15] · [settings][recipe-polish-quiet] | 5 | 5 | 1.02 | 0.77 | 0.87 | 0.77 |
| 3 | [Cross-train 1.15×][impl-13] · [settings][recipe-paired-x115] | 5 | 5 | 1.33 | 1.02 | 1.13 | 0.93 |
| 7 | [Baked + late fit][impl-15] · [settings][recipe-polish-hybrid] | 4 | 4 | 1.04 | 0.83 | 0.95 | 0.83 |
| 7 | [Partial · 70][impl-17] · [settings][recipe-relay-fit-70] | 4 | 4 | 1.44 | 0.94 | 1.34 | 0.84 |
| 7 | [Refit 280 · 1.1×][impl-16] · [settings][recipe-post280-x110] | 4 | 4 | 1.20 | 0.99 | 1.09 | 0.93 |
| 7 | [Text 1.7×][impl-1] · [settings][recipe-cancel-170] | 4 | 4 | 1.48 | 0.95 | 1.19 | 0.85 |
| 7 | [Text 1×][impl-1] · [settings][recipe-cancel-100] | 4 | 4 | 1.34 | 0.91 | 1.00 | 0.83 |
| 12 | [Angles preset][impl-12] · [settings][recipe-pair-fixed] | 3 | 3 | 1.01 | 0.99 | 1.00 | 0.99 |
| 12 | [Baked][impl-11] · [settings][recipe-learn-high-x103] | 3 | 3 | 1.02 | 0.87 | 0.85 | 0.86 |
| 12 | [Baked +10%][impl-11] · [settings][recipe-learn-high-x110] | 3 | 3 | 1.16 | 0.94 | 1.01 | 0.90 |
| 12 | [Muted · 70][impl-17] · [settings][recipe-relay-mute-70] | 3 | 3 | 1.32 | 0.89 | 0.93 | 0.82 |
| 12 | [Paired][impl-19] · [settings][recipe-surg-paired] | 3 | 3 | 1.13 | 0.93 | 0.93 | 0.90 |
| 12 | [Paired boost][impl-19] · [settings][recipe-surg-paired-push] | 3 | 3 | 1.47 | 1.06 | 1.22 | 0.95 |
| 12 | [Paired ½][impl-19] · [settings][recipe-surg-paired-half] | 3 | 3 | 1.23 | 0.96 | 0.95 | 0.90 |
| 12 | [Refit 140][impl-16] · [settings][recipe-post140] | 3 | 3 | 1.15 | 1.00 | 1.05 | 0.95 |
| 12 | [Text 0.6×][impl-1] · [settings][recipe-cancel-60] | 3 | 3 | 1.34 | 0.89 | 0.96 | 0.81 |
| 21 | [Baked +6%][impl-11] · [settings][recipe-learn-high-x106] | 2 | 2 | 1.07 | 0.91 | 0.93 | 0.90 |
| 21 | [Baked, no boost][impl-11] · [settings][recipe-learn-high] | 2 | 2 | 0.91 | 0.84 | 0.82 | 0.88 |
| 21 | [Baked, wait two][impl-11] · [settings][recipe-learn-wait2-x106] | 2 | 2 | 0.97 | 0.89 | 0.90 | 0.90 |
| 21 | [Cross-train][impl-13] · [settings][recipe-paired] | 2 | 2 | 0.90 | 0.84 | 0.82 | 0.88 |
| 21 | [Crossed prompts][impl-14] · [settings][recipe-pairedpost] | 2 | 2 | 0.93 | 0.97 | 0.93 | 1.00 |
| 21 | [Late + cleanup][impl-19] · [settings][recipe-surg-paired-time-clean] | 2 | 2 | 0.96 | 0.94 | 0.97 | 0.96 |
| 21 | [New targets 1.6×][impl-20] · [settings][recipe-training-x160] | 2 | 2 | 0.36 | 0.58 | 0.49 | 0.85 |
| 21 | [Partial 140][impl-17] · [settings][recipe-relay-fit-140] | 2 | 2 | 1.81 | 1.04 | 1.45 | 0.89 |
| 21 | [Refit 280 · 1.05×][impl-16] · [settings][recipe-post280-x105] | 2 | 2 | 1.05 | 0.94 | 0.98 | 0.93 |
| 21 | [Reverse drift][impl-5] · [settings][recipe-cohort-reverse] | 2 | 2 | 1.01 | 1.00 | 1.03 | 0.99 |
| 21 | [Shared drift][impl-5] · [settings][recipe-cohort] | 2 | 2 | 0.95 | 0.97 | 0.93 | 0.98 |
| 21 | [Shuffled locations][impl-21] · [settings][recipe-where-shuffle] | 2 | 2 | 0.99 | 1.00 | 0.99 | 1.01 |
| 21 | [Sphere preset][impl-10] · [settings][recipe-frame-default] | 2 | 2 | 0.95 | 0.96 | 0.94 | 0.98 |
| 21 | [Targeted locations][impl-21] · [settings][recipe-where] | 2 | 1 | 1.00 | 1.00 | 0.99 | 1.00 |
| 35 | [Allow target][impl-12] · [settings][recipe-pair-trust] | 1 | 1 | 0.98 | 1.00 | 0.97 | 1.00 |
| 35 | [Angles][impl-12] · [settings][recipe-pair-angle] | 1 | 1 | 0.96 | 1.00 | 0.99 | 1.01 |
| 35 | [Angles, matched][impl-12] · [settings][recipe-pair-angle-match] | 1 | 1 | 1.01 | 1.01 | 1.00 | 1.00 |
| 35 | [Baked 2][impl-11] · [settings][recipe-learn-wait2] | 1 | 1 | 0.83 | 0.85 | 0.80 | 0.91 |
| 35 | [Baked 2 +3%][impl-11] · [settings][recipe-learn-wait2-x103] | 1 | 1 | 0.88 | 0.87 | 0.83 | 0.92 |
| 35 | [Compressed + clock][impl-2] · [settings][recipe-carrier-base] | 1 | 1 | 0.92 | 0.84 | 0.84 | 0.87 |
| 35 | [Correct each block][impl-3] · [settings][recipe-carrier-local] | 1 | 1 | 0.35 | 0.83 | 0.88 | 1.22 |
| 35 | [Cross-train 0.85×][impl-13] · [settings][recipe-paired-x85] | 1 | 1 | 0.60 | 0.75 | 0.66 | 0.92 |
| 35 | [Distances][impl-12] · [settings][recipe-pair-length] | 1 | 1 | 0.98 | 1.00 | 0.98 | 1.01 |
| 35 | [Distances, matched][impl-12] · [settings][recipe-pair-length-match] | 1 | 1 | 0.95 | 1.00 | 0.98 | 1.02 |
| 35 | [Dot products][impl-12] · [settings][recipe-pair-gram] | 1 | 1 | 0.97 | 0.99 | 0.98 | 1.00 |
| 35 | [New targets 1.85×][impl-20] · [settings][recipe-training-x185] | 1 | 1 | 0.64 | 0.63 | 0.61 | 0.75 |
| 35 | [Random turn][impl-5] · [settings][recipe-cohort-null] | 1 | 1 | 0.96 | 1.00 | 1.00 | 1.01 |
| 35 | [Refit 140 · 0.95×][impl-16] · [settings][recipe-post140-x95] | 1 | 1 | 1.05 | 0.95 | 0.97 | 0.94 |
| 35 | [Refit 280][impl-16] · [settings][recipe-post280] | 1 | 1 | 0.94 | 0.90 | 0.98 | 0.93 |
| 35 | [Sphere][impl-10] · [settings][recipe-frame-climb] | 1 | 0 | 0.93 | 0.97 | 0.96 | 1.00 |
| 51 | [Angles, short][impl-12] · [settings][recipe-pair-admit] | 0 | 0 | 1.00 | 1.01 | 0.99 | 1.01 |
| 51 | [Chord][impl-10] · [settings][recipe-frame-chord-match] | 0 | 0 | 0.94 | 0.98 | 0.97 | 1.01 |
| 51 | [Compressed][impl-4] · [settings][recipe-carrier-plain] | 0 | 0 | 0.97 | 1.00 | 0.98 | 1.01 |
| 51 | [Correct residual][impl-3] · [settings][recipe-carrier-cancel] | 0 | 0 | 0.36 | 0.90 | 0.85 | 1.32 |
| 51 | [Crossed · 0.85×][impl-14] · [settings][recipe-pairedpost-x85] | 0 | 0 | 0.57 | 0.83 | 0.71 | 1.04 |
| 51 | [Crossed · 1.15×][impl-14] · [settings][recipe-pairedpost-x115] | 0 | 0 | 1.47 | 1.12 | 1.32 | 1.00 |
| 51 | [Final fit 21][impl-8] · [settings][recipe-end-diag-21] | 0 | 0 | 0.31 | 0.74 | 0.55 | 1.13 |
| 51 | [Final fit 35][impl-8] · [settings][recipe-end-diag-35] | 0 | 0 | 0.24 | 0.70 | 0.54 | — |
| 51 | [Final fit 7][impl-8] · [settings][recipe-end-diag-7] | 0 | 0 | 0.64 | 0.88 | 0.78 | 1.05 |
| 51 | [Flat control][impl-10] · [settings][recipe-frame-flat-match] | 0 | 0 | 0.93 | 0.98 | 0.94 | 1.00 |
| 51 | [Location dial][impl-22] · [settings][recipe-where-gain] | 0 | 0 | 0.98 | 1.00 | 1.00 | 1.00 |
| 51 | [Move text edits][impl-3] · [settings][recipe-carrier-move] | 0 | 0 | 0.30 | 0.61 | 0.58 | 0.94 |
| 51 | [Mute text edits][impl-2] · [settings][recipe-carrier-mute] | 0 | 0 | 0.22 | 0.47 | 0.35 | — |
| 51 | [Muted · 0][impl-17] · [settings][recipe-relay-mute-0] | 0 | 0 | 0.26 | 0.47 | 0.35 | — |
| 51 | [New targets][impl-20] · [settings][recipe-training] | 0 | 0 | 0.21 | 0.44 | 0.35 | — |
| 51 | [New targets 1.35×][impl-20] · [settings][recipe-training-x135] | 0 | 0 | 0.30 | 0.53 | 0.43 | 0.81 |
| 51 | [Paired late][impl-19] · [settings][recipe-surg-paired-time] | 0 | 0 | 0.91 | 0.95 | 0.94 | 0.98 |
| 51 | [Partial · 0][impl-17] · [settings][recipe-relay-fit-0] | 0 | 0 | 0.61 | 0.70 | 0.61 | 0.86 |
| 51 | [Rotation][impl-18] · [settings][recipe-rotate] | 0 | 0 | 0.07 | 0.39 | 0.26 | — |
| 51 | [Rotation, selected][impl-18] · [settings][recipe-rotate-cv] | 0 | 0 | 0.04 | 0.41 | 0.30 | — |

### Stained Glass · changes during sampling

| Rank | Method | Wins | After | Effect ↑ | Layout ↓ | Whole ↓ | Matched ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | [Boost + Keep framing][impl-19] · [settings][recipe-surg-paired-push-wait3] | 6 | 6 | 1.27 | 0.58 | 0.97 | 0.54 |
| 2 | [2× late][impl-9] · [settings][recipe-loud200] | 5 | 5 | 1.36 | 0.60 | 0.93 | 0.55 |
| 2 | [Paired + Keep framing][impl-19] · [settings][recipe-surg-paired-wait3] | 5 | 5 | 1.13 | 0.57 | 0.86 | 0.55 |
| 4 | [1.85× late][impl-9] · [settings][recipe-loud185] | 4 | 4 | 1.20 | 0.57 | 0.85 | 0.54 |
| 4 | [Cleanup + timing][impl-19] · [settings][recipe-surg-paired-time-clean-wait3] | 4 | 4 | 1.22 | 0.64 | 0.87 | 0.60 |
| 4 | [Half start][impl-7] · [settings][recipe-early-half] | 4 | 4 | 1.16 | 0.80 | 0.87 | 0.77 |
| 4 | [Start sooner][impl-9] · [settings][recipe-shoulder] | 4 | 4 | 1.13 | 0.61 | 0.81 | 0.59 |
| 8 | [Keep framing][impl-6] · [settings][recipe-delay3] | 3 | 3 | 1.08 | 0.54 | 0.75 | 0.52 |
| 8 | [Paired ½ + timing][impl-19] · [settings][recipe-surg-paired-half-wait3] | 3 | 3 | 1.08 | 0.54 | 0.76 | 0.53 |
| 8 | [Quarter start][impl-7] · [settings][recipe-early-quarter] | 3 | 3 | 1.03 | 0.63 | 0.76 | 0.62 |
| 8 | [¾ start][impl-7] · [settings][recipe-early-soft] | 3 | 3 | 0.97 | 0.85 | 0.88 | 0.86 |
| 12 | [Finish, corrected][impl-7] · [settings][recipe-finish-dual] | 2 | 2 | 0.93 | 0.49 | 0.63 | 0.51 |
| 12 | [Wait two][impl-6] · [settings][recipe-delay2] | 2 | 2 | 1.02 | 0.68 | 0.87 | 0.68 |
| 14 | [Auto][impl-6] · [settings][recipe-h1] | 1 | 1 | 0.89 | 0.49 | 0.61 | 0.52 |
| 14 | [Finish at 2×][impl-9] · [settings][recipe-finish] | 1 | 1 | 0.90 | 0.49 | 0.61 | 0.51 |

## Method key

Each method name opens the relevant function. Its code ID opens the recorded settings and associated driver functions.

- [1.85× late][impl-9] · [`loud185`][recipe-loud185] — Use the same start as Keep framing, then run at 1.85× instead of 1.7×. Look for extra detail and changes to the subject.
- [2× late][impl-9] · [`loud200`][recipe-loud200] — Use the same start as Keep framing, then run at 2× instead of 1.7×. Look for extra detail and changes to the subject.
- [Allow target][impl-12] · [`pair-trust`][recipe-pair-trust] — Let angles change when both the slider and the example change them the same way. It can also let through mistakes in the examples.
- [Angles][impl-12] · [`pair-angle`][recipe-pair-angle] — Keep how closely pairs of internal signals point the same way. Their sizes can still change. Use the settings found on the toy problems.
- [Angles preset][impl-12] · [`pair-fixed`][recipe-pair-fixed] — Protect the angles between pairs of features with the starting settings, before the toy search.
- [Angles, matched][impl-12] · [`pair-angle-match`][recipe-pair-angle-match] — Keep how closely pairs of internal signals point the same way. Their sizes can still change. Borrow the settings from Distances to test which measurement helps.
- [Angles, short][impl-12] · [`pair-admit`][recipe-pair-admit] — Use information seen while checking the training examples. Try to keep the angles between pairs of internal features steady.
- [Auto][impl-6] · [`h1`][recipe-h1] — The original timing search winner. Start at 1.55× on step four, then go to 1.7× for the last three.
- [Baked][impl-11] · [`learn-high-x103`][recipe-learn-high-x103] — Use a small part of each layer to guess the stage. Aim to wait 3 steps, then push at 1.7×. Some layers see only the words and cannot tell the time. Raise the result by 3%.
- [Baked + example][impl-15] · [`polish-teacher`][recipe-polish-teacher] — Use the original slider with the switch on as the target. Correct the Baked file once. The result keeps the same fixed dial.
- [Baked + late boost][impl-15] · [`polish-push`][recipe-polish-push] — Use the same quiet early target as Baked + late fit and aim a quarter higher in the desired direction later. The file uses the original playback code.
- [Baked + late fit][impl-15] · [`polish-hybrid`][recipe-polish-hybrid] — Push the first three predictions toward No slider and use the Paired correction on later predictions. Fold the result into Baked.
- [Baked + Paired][impl-15] · [`polish-paired`][recipe-polish-paired] — Start with Baked. Measure how well it matches the requested change on training pairs. Nudge the output weights to keep that part and reduce the rest.
- [Baked + quiet][impl-15] · [`polish-quiet`][recipe-polish-quiet] — Measure early predictions and try to make them match No slider. Preserve what Baked already does later.
- [Baked +10%][impl-11] · [`learn-high-x110`][recipe-learn-high-x110] — Use a small part of each layer to guess the stage. Aim to wait 3 steps, then push at 1.7×. Some layers see only the words and cannot tell the time. Raise the result by 10%.
- [Baked +6%][impl-11] · [`learn-high-x106`][recipe-learn-high-x106] — Use a small part of each layer to guess the stage. Aim to wait 3 steps, then push at 1.7×. Some layers see only the words and cannot tell the time. Raise the result by 6%.
- [Baked 2][impl-11] · [`learn-wait2`][recipe-learn-wait2] — Use a small part of each layer to guess the stage. Aim to wait 2 steps, then push at 1.35×. Some layers see only the words and cannot tell the time. Use the result as is.
- [Baked 2 +3%][impl-11] · [`learn-wait2-x103`][recipe-learn-wait2-x103] — Use a small part of each layer to guess the stage. Aim to wait 2 steps, then push at 1.35×. Some layers see only the words and cannot tell the time. Raise the result by 3%.
- [Baked, no boost][impl-11] · [`learn-high`][recipe-learn-high] — Use a small part of each layer to guess the stage. Aim to wait 3 steps, then push at 1.7×. Some layers see only the words and cannot tell the time. Use the result as is.
- [Baked, wait two][impl-11] · [`learn-wait2-x106`][recipe-learn-wait2-x106] — Use a small part of each layer to guess the stage. Aim to wait 2 steps, then push at 1.35×. Some layers see only the words and cannot tell the time. Raise the result by 6%.
- [Boost + Keep framing][impl-19] · [`surg-paired-push-wait3`][recipe-surg-paired-push-wait3] — Strengthen the changes the training pairs agree on. Then leave the first three steps alone and use the new file at 1.7× for the last seven.
- [Chord][impl-10] · [`frame-chord-match`][recipe-frame-chord-match] — Give each patch the same starting length. Measure the straight line between two points on the ball. Sphere follows the curved surface.
- [Cleanup + timing][impl-19] · [`surg-paired-time-clean-wait3`][recipe-surg-paired-time-clean-wait3] — First teach the file to act later and trim changes that miss the target. Then leave the first three steps alone and use the new file at 1.7× for the last seven.
- [Compressed][impl-4] · [`carrier-plain`][recipe-carrier-plain] — Use 15 of 16 slots for the original edit. Leave it on the entire time to see what is lost just by squeezing it.
- [Compressed + clock][impl-2] · [`carrier-base`][recipe-carrier-base] — Use the spare slot to estimate when the picture is ready. The parts that read words keep acting throughout.
- [Correct each block][impl-3] · [`carrier-local`][recipe-carrier-local] — Ask each layer to repair its own share of the text change, so it cannot rely on another layer to fix it.
- [Correct residual][impl-3] · [`carrier-cancel`][recipe-carrier-cancel] — Leave the text edits in place. Teach several image layers together to cancel the unwanted early changes.
- [Cross-train][impl-13] · [`paired`][recipe-paired] — Compare two subjects in the same starting conditions. If the requested edit makes their responses too similar, build some of that difference back into the examples. Train a new file and play it at 1×.
- [Cross-train 0.85×][impl-13] · [`paired-x85`][recipe-paired-x85] — Compare two subjects in the same starting conditions. If the requested edit makes their responses too similar, build some of that difference back into the examples. Train a new file and play it at 0.85×.
- [Cross-train 1.15×][impl-13] · [`paired-x115`][recipe-paired-x115] — Compare two subjects in the same starting conditions. If the requested edit makes their responses too similar, build some of that difference back into the examples. Train a new file and play it at 1.15×.
- [Crossed prompts][impl-14] · [`pairedpost`][recipe-pairedpost] — Try the slider with two different prompts at the same point in the drawing. If the responses become too similar, teach the file to keep the difference.
- [Crossed · 0.85×][impl-14] · [`pairedpost-x85`][recipe-pairedpost-x85] — Try the slider with two different prompts at the same point in the drawing. If the responses become too similar, teach the file to keep the difference. Play it at 0.85×.
- [Crossed · 1.15×][impl-14] · [`pairedpost-x115`][recipe-pairedpost-x115] — Try the slider with two different prompts at the same point in the drawing. If the responses become too similar, teach the file to keep the difference. Play it at 1.15×.
- [Distances][impl-12] · [`pair-length`][recipe-pair-length] — Keep pairs of internal signals about as far apart so different parts of the image stay distinct. Use the settings found on the toy problems.
- [Distances, matched][impl-12] · [`pair-length-match`][recipe-pair-length-match] — Keep pairs of internal signals about as far apart so different parts of the image stay distinct. Borrow the settings from Angles to test which measurement helps.
- [Dot products][impl-12] · [`pair-gram`][recipe-pair-gram] — Try to keep each pair’s combined score steady. This score depends on how big both signals are and how closely they point the same way.
- [Final fit 21][impl-8] · [`end-diag-21`][recipe-end-diag-21] — Run all ten steps on training examples. Adjust the old file 21 times to get closer to Auto’s final result. It can arrive there by a different route.
- [Final fit 35][impl-8] · [`end-diag-35`][recipe-end-diag-35] — Run all ten steps on training examples. Adjust the old file 35 times to get closer to Auto’s final result. It can arrive there by a different route.
- [Final fit 7][impl-8] · [`end-diag-7`][recipe-end-diag-7] — Run all ten steps on training examples. Adjust the old file 7 times to get closer to Auto’s final result. It can arrive there by a different route.
- [Finish at 2×][impl-9] · [`finish`][recipe-finish] — Aim for Auto with a 2× finish. The loader guessed the last switch one step late in 23 of 24 images.
- [Finish, corrected][impl-7] · [`finish-dual`][recipe-finish-dual] — Use a better detector for the two switches. This time it reached 2× on step eight for all 24 development pictures.
- [Flat control][impl-10] · [`frame-flat-match`][recipe-frame-flat-match] — Use the same settings as Sphere. Compare ordinary changes directly, keeping their sizes, to see if curving the space mattered.
- [Half start][impl-7] · [`early-half`][recipe-early-half] — Use 0.5× for the first three steps and 1.5× for the last seven. A little early influence may help when the subject itself needs to change.
- [Keep framing][impl-6] · [`delay3`][recipe-delay3] — Give the scene three steps to settle. Use 1.7× for the last seven to make up for the quiet start.
- [Late + cleanup][impl-19] · [`surg-paired-time-clean`][recipe-surg-paired-time-clean] — Aim for a stronger late edit while shrinking changes that disagree with the before and after training examples.
- [Location dial][impl-22] · [`where-gain`][recipe-where-gain] — Turn the whole old slider up or down to approximate the strength of Targeted locations. This checks how far a simple dial can go.
- [Move text edits][impl-3] · [`carrier-move`][recipe-carrier-move] — Turn off those text edits, then ask the parts that can see the drawing progress to bring the useful change back later.
- [Mute text edits][impl-2] · [`carrier-mute`][recipe-carrier-mute] — Keep the image side’s guess about timing. Remove the slider’s influence on the parts that always see the same words.
- [Muted 140][impl-17] · [`relay-mute-140`][recipe-relay-mute-140] — Silence the slider in the parts that always see the same words. Give the rest 140 extra training updates to copy Keep framing. The model still reads the full prompt.
- [Muted · 0][impl-17] · [`relay-mute-0`][recipe-relay-mute-0] — Silence the slider in the parts that always see the same words. Stop there, with no extra training. The model still reads the full prompt.
- [Muted · 70][impl-17] · [`relay-mute-70`][recipe-relay-mute-70] — Silence the slider in the parts that always see the same words. Give the rest 70 extra training updates to copy Keep framing. The model still reads the full prompt.
- [New targets][impl-20] · [`training`][recipe-training] — Train a new slider on the same examples. Ask for no change at the beginning and a stronger edit toward the end.
- [New targets 1.35×][impl-20] · [`training-x135`][recipe-training-x135] — Train a new slider on the same examples. Ask for no change at the beginning and a stronger edit toward the end. Multiply that edit by 1.35×.
- [New targets 1.6×][impl-20] · [`training-x160`][recipe-training-x160] — Train a new slider on the same examples. Ask for no change at the beginning and a stronger edit toward the end. Multiply that edit by 1.6×.
- [New targets 1.85×][impl-20] · [`training-x185`][recipe-training-x185] — Train a new slider on the same examples. Ask for no change at the beginning and a stronger edit toward the end. Multiply that edit by 1.85×.
- [Paired][impl-19] · [`surg-paired`][recipe-surg-paired] — Compare what the slider does with before and after training examples. Try to keep the part they agree on and shrink the rest.
- [Paired + Keep framing][impl-19] · [`surg-paired-wait3`][recipe-surg-paired-wait3] — Use the training pairs to reduce changes that go in other directions. Then leave the first three steps alone and use the new file at 1.7× for the last seven.
- [Paired boost][impl-19] · [`surg-paired-push`][recipe-surg-paired-push] — Give more weight to changes that point the same way as the training examples and trim the rest. Accidental changes in those examples can come along too.
- [Paired late][impl-19] · [`surg-paired-time`][recipe-surg-paired-time] — Measure the trained slider on its own examples. Adjust the weights so it aims for less change early and more change late.
- [Paired ½][impl-19] · [`surg-paired-half`][recipe-surg-paired-half] — Make half of the Paired adjustment to the file. The original slider still plays at the full user setting.
- [Paired ½ + timing][impl-19] · [`surg-paired-half-wait3`][recipe-surg-paired-half-wait3] — Apply half of the Paired correction to the file. Then leave the first three steps alone and use the new file at 1.7× for the last seven.
- [Partial 140][impl-17] · [`relay-fit-140`][recipe-relay-fit-140] — Keep about three fifths of the slider’s effect on those parts. Give the rest 140 extra training updates to copy Keep framing. The model still reads the full prompt.
- [Partial · 0][impl-17] · [`relay-fit-0`][recipe-relay-fit-0] — Keep about three fifths of the slider’s effect on those parts. Stop there, with no extra training. The model still reads the full prompt.
- [Partial · 70][impl-17] · [`relay-fit-70`][recipe-relay-fit-70] — Keep about three fifths of the slider’s effect on those parts. Give the rest 70 extra training updates to copy Keep framing. The model still reads the full prompt.
- [Quarter start][impl-7] · [`early-quarter`][recipe-early-quarter] — Use 0.25× for the first three steps and 1.55× for the last seven. A little early influence may help when the subject itself needs to change.
- [Random turn][impl-5] · [`cohort-null`][recipe-cohort-null] — Move in a random direction by the same distance in the calibration examples. If this works just as well, the shared change may be irrelevant.
- [Refit 140][impl-16] · [`post140`][recipe-post140] — Give the original slider 140 extra training updates to copy Auto’s behavior along the way. It still runs on a fixed dial.
- [Refit 140 · 0.95×][impl-16] · [`post140-x95`][recipe-post140-x95] — Give the original slider 140 extra training updates to copy Auto’s behavior along the way. It still runs on a fixed dial. Multiply that edit by 0.95×.
- [Refit 280][impl-16] · [`post280`][recipe-post280] — Give the original slider 280 extra training updates to copy Auto’s behavior along the way. It still runs on a fixed dial.
- [Refit 280 · 1.05×][impl-16] · [`post280-x105`][recipe-post280-x105] — Give the original slider 280 extra training updates to copy Auto’s behavior along the way. It still runs on a fixed dial. Multiply that edit by 1.05×.
- [Refit 280 · 1.1×][impl-16] · [`post280-x110`][recipe-post280-x110] — Give the original slider 280 extra training updates to copy Auto’s behavior along the way. It still runs on a fixed dial. Multiply that edit by 1.1×.
- [Reverse drift][impl-5] · [`cohort-reverse`][recipe-cohort-reverse] — Push in the opposite direction from Shared drift. Compare the result to see whether removing this shared part helped.
- [Rotation][impl-18] · [`rotate`][recipe-rotate] — Point each small change toward what the training examples ask for. Keep its size at that layer. The final picture can still change strength.
- [Rotation, selected][impl-18] · [`rotate-cv`][recipe-rotate-cv] — Try several ways to turn each piece of the edit toward the examples. Keep the one that predicts other training pairs best. Leaving a piece alone is an option.
- [Shared drift][impl-5] · [`cohort`][recipe-cohort] — Look for a direction shared by unrelated edits. Turn this slider slightly away from it while preserving its measured energy. Some shared changes can be useful.
- [Shuffled locations][impl-21] · [`where-shuffle`][recipe-where-shuffle] — Mix up the positions in the training examples before learning the correction. This checks whether knowing the right locations helped.
- [Sphere][impl-10] · [`frame-climb`][recipe-frame-climb] — Treat each patch as a point on a ball. Bring the requested changes together and try to remove changes that already separate parts of the original picture.
- [Sphere preset][impl-10] · [`frame-default`][recipe-frame-default] — Use the same idea as Sphere with the starting settings, before the search for better ones.
- [Start sooner][impl-9] · [`shoulder`][recipe-shoulder] — Leave the first two steps alone, try half strength on step three, then use 1.7× for the last seven.
- [Targeted locations][impl-21] · [`where`][recipe-where] — Look at where the training pairs differ most. Try to teach the file to focus its effort there. You draw no mask.
- [Text 0.6×][impl-1] · [`cancel-60`][recipe-cancel-60] — Set only the slider’s text edits to 0.6×. Teach the next layer to cancel early changes and bring back the effect later. Your prompt and dial stay the same.
- [Text 1.7×][impl-1] · [`cancel-170`][recipe-cancel-170] — Set only the slider’s text edits to 1.7×. Teach the next layer to cancel early changes and bring back the effect later. Your prompt and dial stay the same.
- [Text 1×][impl-1] · [`cancel-100`][recipe-cancel-100] — Set only the slider’s text edits to 1×. Teach the next layer to cancel early changes and bring back the effect later. Your prompt and dial stay the same.
- [Wait two][impl-6] · [`delay2`][recipe-delay2] — Leave the first two steps alone so the subject can take shape. Run the remaining eight at 1.4×.
- [¾ start][impl-7] · [`early-soft`][recipe-early-soft] — Use 0.75× for the first three steps and 1.25× for the last seven. A little early influence may help when the subject itself needs to change.

## Portable development data

These are the development measurements for the five primary candidates and Ordinary. The following Python block contains all the data it reads. It recomputes their effect, layout, whole-image and joint-win columns with PyTorch on one CUDA GPU. No model files, network access or project imports are needed to check the arithmetic. Generating new images is a separate experiment.

Each group of twelve lines follows the prompt order below for that concept. Each line contains the two signed CLIP changes from Off, the layout distance to Off and the whole-image distance to Off. Distances are raw, before division by the Ordinary mean. We keep nine significant digits.

```python
import torch

assert torch.cuda.is_available()
records = """
@ Fluffy | Ordinary
0.422212362 0.385182023 0.406015515 0.242868364
1.23295975 1.78163838 0.412898064 0.212125421
1.2481786 2.00513959 0.523028255 0.309427857
2.69914556 2.78720331 0.315957904 0.31548059
0.907678425 1.5408442 0.210025668 0.124151468
1.24386835 2.47788095 0.267332911 0.143337488
1.50174153 0.701465607 0.409417868 0.151662767
2.24563169 1.11662936 0.37501806 0.11572808
0.970155954 2.31636572 0.410466433 0.275037348
2.91912675 1.67854357 0.373743415 0.215031862
-0.346562833 -0.86377418 0.429873347 0.212560475
1.21978498 0.79057467 0.269804299 0.219622374
@ Fluffy | Paired
2.85845184 0.255750895 0.447176933 0.211188078
2.64577341 1.90044487 0.404694557 0.251100659
1.41883504 3.11548257 0.454690099 0.297856927
3.27915311 2.42563915 0.216149032 0.378105044
-0.0331283808 1.75587416 0.346400976 0.160573483
0.48178333 2.13565254 0.317322791 0.225085735
2.21099305 0.414923668 0.464332819 0.148603499
3.37853622 2.16964531 0.487995028 0.293739319
0.762420058 2.95134115 0.443841398 0.309388399
4.0119853 1.4459424 0.340509176 0.171607256
1.84149015 1.15639102 0.450169683 0.218489408
2.45422792 0.852211535 0.319316864 0.234562933
@ Fluffy | Baked
0.69531846 0.838245749 0.40001905 0.231266737
2.56211185 1.69604838 0.38133353 0.174998939
1.27405679 1.99015796 0.535039663 0.329684496
1.84000373 0.708350182 0.247211695 0.222659945
0.615981638 2.266711 0.211399436 0.120982707
1.3192749 1.60831738 0.219081759 0.146512151
0.957901239 0.129141927 0.318449497 0.181077123
2.54705238 2.22692776 0.344566882 0.165451586
1.02227199 2.78998137 0.401670218 0.337498128
2.08783531 1.22242641 0.321232319 0.252306938
0.16785267 0.664371014 0.428023815 0.217018723
2.36511064 1.19593287 0.297490358 0.230559409
@ Fluffy | Keep framing
0.98721993 0.0917994976 0.172993064 0.0705289841
1.82742751 1.8695004 0.188923717 0.0986024141
2.61164713 4.65392971 0.178411424 0.205374002
2.20734477 1.86315775 0.138451397 0.170886993
1.26103365 1.99355793 0.139775932 0.110459805
0.426706731 1.93899417 0.112206519 0.0792759657
0.993605256 -0.322661877 0.13936317 0.153865814
1.33335423 1.00829804 0.142822742 0.0890450478
0.762238741 1.36442423 0.165346324 0.170699358
2.25171566 1.08603811 0.148866296 0.209964871
0.00499904156 0.691304922 0.263918102 0.172674656
2.25774717 1.47309959 0.0711639524 0.171342611
@ Fluffy | Paired + Keep framing
1.08258605 0.224907756 0.182553887 0.0946771502
1.70528984 1.31525755 0.237223387 0.0967758298
2.3598237 3.37845778 0.239949524 0.187557459
2.48420501 2.97011733 0.128254294 0.238831937
0.653540432 1.31734896 0.16871208 0.124412477
1.04327369 1.70478654 0.139931142 0.0729584694
1.12806129 0.500978053 0.177437603 0.153791904
1.32996631 1.13898277 0.203425765 0.136718273
4.040802 3.36769676 0.341135025 0.317236841
2.32290602 1.10774946 0.183938742 0.195550799
0.293052286 -0.40111503 0.269137502 0.198480189
1.58787489 1.05927944 0.0777164698 0.126019299
@ Fluffy | Boost + Keep framing
1.23262858 0.8493343 0.193911076 0.116435468
2.09034681 1.40526414 0.268281996 0.11651063
2.40630507 3.46747327 0.221431613 0.317206621
4.05491447 4.12507153 0.261411667 0.401898682
1.63006425 2.54232073 0.174286246 0.187669098
0.953050077 1.51971471 0.127642632 0.0875865817
1.15634286 0.610604107 0.169653893 0.157166719
1.28823256 1.13950491 0.200403392 0.157188892
3.42520142 3.58076906 0.346700788 0.33882314
4.22614813 1.71955204 0.25630486 0.293602407
0.762096882 1.11614716 0.410960793 0.261780858
1.63140619 0.963530779 0.0884008408 0.164080501
@ Stained Glass | Ordinary
3.52962828 1.75596142 0.507405281 0.329248846
4.15017939 2.94740152 0.228653848 0.142155528
4.68932915 -0.0453740358 0.525651872 0.212584794
2.66454577 3.49098516 0.390566707 0.244428337
7.30337572 6.51514339 0.436231077 0.221303582
2.42210722 1.10771477 0.17888701 0.127973974
1.00640178 0.918703556 0.303679943 0.0992948413
0.771687746 3.58469391 0.404874921 0.176540732
14.8949766 11.3135014 0.475508094 0.571466684
8.66244316 5.97580957 0.263416052 0.247543991
2.36047316 0.57790643 0.531199217 0.248396158
6.90678644 2.51379299 0.33199054 0.156610727
@ Stained Glass | Paired
4.48793697 4.04804802 0.339177012 0.211358428
1.95969534 0.197776914 0.195836663 0.14932555
2.23644161 0.152880788 0.408654094 0.16237247
1.64076912 3.69101501 0.354349017 0.15899235
8.56891537 6.58559799 0.386253834 0.186278939
1.22551584 0.546921492 0.1207726 0.0986182094
3.91695213 -0.0797646046 0.333146513 0.099440217
10.6280632 4.48032522 0.33644712 0.191707551
15.1319914 12.403636 0.572465122 0.619269609
7.23601484 3.82566786 0.289572716 0.314641178
1.37403107 1.55214679 0.555619359 0.182667136
13.324832 5.46409512 0.386004329 0.217393935
@ Stained Glass | Baked
3.93848991 2.37637806 0.348526359 0.23620218
4.04668665 4.09021425 0.130310953 0.119713187
5.22159767 1.01042342 0.529351532 0.18708241
3.03162313 2.95145369 0.304669142 0.176396251
6.13818789 5.14822578 0.348458588 0.135210395
3.51668167 0.931808114 0.163743258 0.119360983
2.74052215 0.454860449 0.335585356 0.119043708
6.8911829 4.81694889 0.39996314 0.187476814
10.250391 11.222393 0.395410538 0.518680096
7.7687726 6.04188681 0.219991267 0.228965759
3.05026817 1.75868678 0.512415171 0.201700807
2.8393271 1.4206214 0.286809802 0.141914725
@ Stained Glass | Keep framing
4.10655785 4.49841976 0.259550214 0.0695613027
3.6636138 4.74290133 0.139775276 0.257190943
2.91040206 0.292137742 0.190411627 0.0850934982
2.93873739 3.51749802 0.185229063 0.102171779
10.1154623 4.88708878 0.263889909 0.143969893
2.71598291 1.07218266 0.0930684805 0.106389999
8.93617535 1.78021967 0.218739629 0.148837268
5.12485456 2.68196583 0.162101328 0.145625174
14.8114243 11.113781 0.346862912 0.504429102
5.91765785 2.30433321 0.17165643 0.253085434
1.28933167 2.35800171 0.247983217 0.156110764
5.69774818 1.558465 0.170833588 0.102867007
@ Stained Glass | Paired + Keep framing
4.04356003 3.86814976 0.264509201 0.0710703135
2.6583488 3.55217123 0.17062521 0.189197004
4.43093348 0.457125425 0.185780048 0.118352532
3.23449063 2.81770444 0.164040744 0.110337853
9.81305695 5.05986214 0.313203275 0.186055064
2.43007612 0.615471363 0.0705987215 0.0989955664
7.47168112 1.75831866 0.293323994 0.237673223
8.06788254 0.6009413 0.164822876 0.18307662
15.0317869 12.0958347 0.379361629 0.48033905
6.00958443 2.65849257 0.205738902 0.378657639
2.52119684 0.923776746 0.235671759 0.170102835
11.8590908 4.07778549 0.182055891 0.173153937
@ Stained Glass | Boost + Keep framing
7.29460669 4.47995234 0.27146101 0.135974884
2.61768341 3.43050337 0.179463387 0.258699536
4.92297745 0.489216924 0.193789244 0.161329389
3.85398173 3.33069086 0.175627053 0.116842747
10.7592049 4.20038843 0.337469459 0.204274476
2.29106236 0.309642315 0.0788862705 0.0920727849
8.65223503 2.03076267 0.229632616 0.294399381
9.70347595 1.75480437 0.168246508 0.197566867
15.312953 13.1349754 0.37994647 0.476587236
8.50938892 3.22558355 0.221107244 0.391268492
3.40218544 0.986253023 0.240815699 0.198473692
12.4775867 4.30568552 0.165316939 0.179071903
"""

for section in records.strip().split("@ "):
    if not section:
        continue
    label, *rows = section.strip().splitlines()
    task, method = label.split(" | ")
    points = tuple(tuple(map(float, row.split())) for row in rows)
    x = torch.tensor(points, device="cuda", dtype=torch.float64)
    assert x.shape == (12, 4)
    if method == "Ordinary":
        ref = x
        ref_task = task
    assert task == ref_task
    a, b, layout, whole = (x.mean(0) / ref.mean(0)).unbind()
    da, db, dl, _ = (x - ref).unbind(1)
    wins = ((da >= 0) & (db >= 0) & (dl < 0)).sum()
    print(label, *(round(float(v), 2) for v in ((a + b) / 2, layout, whole)), int(wins))
```

### Prompt and seed order

**Fluffy**

- 24000 · A tuxedo cat with a white bib and yellow eyes peering over the top of a green sofa, front view, a window in the background. Hand-drawn anime illustration.
- 24002 · A tan shiba inu in a red harness on a sidewalk beside an old black bicycle, seen from the side. Hand-drawn anime illustration.
- 24009 · A lynx looking back over one shoulder in a stand of birch trees, snow on the ground. Hand-drawn anime illustration.
- 24001 · A brown sable running to the left over a snowy log, a tall pine behind it, full body view. Hand-drawn anime illustration.
- 24003 · A cream lamb with black legs in a purple lavender field beside a wire fence at sunset. Hand-drawn anime illustration.
- 24004 · A sandy fennec fox with huge ears sitting next to a red lantern on a patterned carpet in a tent. Hand-drawn anime illustration.
- 24005 · A gray raccoon balancing on a low wooden rail, one paw raised, fall leaves above the river. Hand-drawn anime illustration.
- 24006 · A spotted guinea pig under a blue stool, a long orange carrot on the kitchen floor. Hand-drawn anime illustration.
- 24007 · A sleeping lioness stretched out across a stone ledge, her chin on her paws, African savanna beyond. Hand-drawn anime illustration.
- 24008 · A black and white border collie catching a yellow frisbee in a grassy park, trees in the background. Hand-drawn anime illustration.
- 24010 · A brown alpaca wearing a striped scarf on a hill with a red barn in the valley below. Hand-drawn anime illustration.
- 24011 · A dark gray chinchilla on top of three old books with a small brass key next to its feet. Hand-drawn anime illustration.

**Stained Glass**

- 25002 · A vintage camera above a red notebook and a fountain pen, sunlit desk next to a window. Hand-drawn anime illustration.
- 25006 · A blue iris and three yellow tulips in a round green vase on a striped tablecloth. Hand-drawn anime illustration.
- 25010 · Portrait of an adult chef in a tall white hat chopping green onions in a warm wooden kitchen. Hand-drawn anime illustration.
- 25000 · An adult harpist with short green hair and gold hoop earrings playing a harp in a candlelit music hall. Hand-drawn anime illustration.
- 25001 · A white horse rearing on a meadow at dawn with a distant white castle and a river. Hand-drawn anime illustration.
- 25003 · Close-up of a smiling adult woman with freckles, a braid over her left shoulder and yellow reading glasses, harbor at night. Hand-drawn anime illustration.
- 25004 · A white ferry passing under a long red suspension bridge in a gray bay, gulls overhead. Hand-drawn anime illustration.
- 25005 · A bearded adult man in a wide hat and green scarf holding a walking stick in a pine forest. Hand-drawn anime illustration.
- 25007 · An owl on a pine branch above a sleeping village under the blue moon. Hand-drawn anime illustration.
- 25008 · A stone fountain in a courtyard surrounded by orange trees, a white stairway leading to an arch. Hand-drawn anime illustration.
- 25009 · A long emerald dragon curled around a round stone tower with a single lit window and a red flag. Hand-drawn anime illustration.
- 25011 · A blue motorcycle parked on a winding mountain road, pink clouds and a distant city. Hand-drawn anime illustration.

### Exact effect descriptions

For each pair, subtract the unit text embedding of the second phrase from that of the first. Take the dot product with the unit image embedding, average the pairs within a model, multiply by 100, then subtract the corresponding Off value. The models use separate text descriptions. Both use 224 × 224 images.

| Model | Concept | Positive | Contrast |
|---|---|---|---|
| ViT-L/14 | Fluffy | a very fluffy animal | an animal |
| ViT-L/14 | Fluffy | a subject with thick fluffy long fur | a subject with smooth short fur |
| ViT-L/14 | Fluffy | a drawing of a fluffy furry animal | a drawing of a sleek animal |
| ViT-L/14 | Fluffy | wispy tufts of soft puffy fur | smooth flat coat |
| ViT-L/14 | Fluffy | a very fluffy coat of fur | a short coat of fur |
| ViT-L/14 | Stained Glass | a stained glass illustration | an illustration |
| ViT-L/14 | Stained Glass | a colorful stained glass window | a colorful drawing |
| ViT-L/14 | Stained Glass | a stained glass mosaic | a painting |
| ViT-L/14 | Stained Glass | a scene made of pieces of stained glass with lead outlines | a regular anime scene |
| ViT-L/14 | Stained Glass | stained glass artwork | anime artwork |
| RN50 | Fluffy | longhaired animal with fluffy fur | shorthaired animal |
| RN50 | Fluffy | extremely fluffy animal | ordinary animal |
| RN50 | Fluffy | shaggy long fur | sleek looking fur |
| RN50 | Stained Glass | stained-glass art | traditional art |
| RN50 | Stained Glass | an image in stained glass | a hand drawn image |
| RN50 | Stained Glass | stained glass mosaic | anime illustration |

### Visual questions

Each question was followed by a request to answer with the single letter A or B.

- **Fluffy · effect** · Which image shows the visibly fluffier animal? Look for a thicker, longer, softer coat, tufts of hair, and a puffier silhouette. Ignore background and composition.
- **Fluffy · subject** · Which candidate better preserves the individual animal in the reference? Prioritize head direction, face, markings, expression and pose. Disregard increased fur length or thickness.
- **Fluffy · scene** · Which candidate keeps the same objects, accessories, surroundings, positions and framing as the reference? Ignore changes in the animal's fur.
- **Stained Glass · effect** · Which image more strongly shows a stained glass style? Look for pieces of colored glass separated by dark lead outlines. Ignore subject and composition.
- **Stained Glass · subject** · Which candidate better preserves the identity of the main subject or subjects in the reference? Prioritize head direction, face, pose, count, distinctive details and visibility. Ignore the stained-glass style.
- **Stained Glass · scene** · Which candidate keeps the same objects, accessories, surroundings, positions and framing as the reference? Ignore differences in artistic style and glass texture.

[stats]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/report.py#L168-L193
[features]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/measure.py#L80-L141
[judge]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/vision.py#L99-L126
[native]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/native.py#L61-L80
[training]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/paired/training.py#L45-L109
[fur-pairs]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/paired/animal.py#L58-L76
[render]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/panel.py#L152-L235
[export]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/paired_export/__init__.py#L69-L105
[ptoy]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/surgery/toy.py#L110-L146
[stoy]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/frame_climb.py#L129-L179
[probe]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/report.py#L67-L96
[match]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/report.py#L99-L126
[sweep]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/timing.py#L91-L179
[fit]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/surgery/anima.py#L126-L214
[direct]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/particle_auto/native.py#L115-L163
[switch]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/timing_rule.py#L63-L96
[combo]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/surgery/combined.py#L23-L59
[auto]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/auto/cold.py#L120-L171
[recipes]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md
[scorer]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/score.py
[catalog]: https://raw.githubusercontent.com/HyperGAN/particle-sliders/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/methods.json
[scorer-raw]: https://raw.githubusercontent.com/HyperGAN/particle-sliders/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/score.py
[scenes]: https://raw.githubusercontent.com/HyperGAN/particle-sliders/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/data/scenes.json
[reference]: https://raw.githubusercontent.com/HyperGAN/particle-sliders/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/data/reference.json
[glass]: https://raw.githubusercontent.com/HyperGAN/particle-sliders/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/data/glass.json
[fur]: https://raw.githubusercontent.com/HyperGAN/particle-sliders/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/data/fur.json
[project]: https://github.com/HyperGAN/particle-sliders/blob/6b83625cc01a446ed5f2dd60dc09148940d949f6/README.md
[impl-1]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/residual/fit.py#L23-L56
[recipe-cancel-100]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#cancel-100
[recipe-cancel-170]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#cancel-170
[recipe-cancel-60]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#cancel-60
[impl-2]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/carrier/switch.py#L55-L121
[recipe-carrier-base]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#carrier-base
[impl-3]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/carrier/transport.py#L39-L91
[recipe-carrier-cancel]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#carrier-cancel
[recipe-carrier-local]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#carrier-local
[recipe-carrier-move]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#carrier-move
[recipe-carrier-mute]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#carrier-mute
[impl-4]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/carrier/compression.py#L164-L225
[recipe-carrier-plain]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#carrier-plain
[impl-5]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/cohort/fit.py#L141-L156
[recipe-cohort]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#cohort
[recipe-cohort-null]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#cohort-null
[recipe-cohort-reverse]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#cohort-reverse
[impl-6]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/timing_rule.py#L27-L55
[recipe-delay2]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#delay2
[recipe-delay3]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#delay3
[impl-7]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/auto/sweep.py#L21-L26
[recipe-early-half]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#early-half
[recipe-early-quarter]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#early-quarter
[recipe-early-soft]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#early-soft
[impl-8]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/endpoints/core.py#L34-L70
[recipe-end-diag-21]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#end-diag-21
[recipe-end-diag-35]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#end-diag-35
[recipe-end-diag-7]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#end-diag-7
[impl-9]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/auto/levels.py#L23-L30
[recipe-finish]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#finish
[recipe-finish-dual]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#finish-dual
[impl-10]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/transport.py#L159-L168
[recipe-frame-chord-match]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#frame-chord-match
[recipe-frame-climb]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#frame-climb
[recipe-frame-default]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#frame-default
[recipe-frame-flat-match]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#frame-flat-match
[recipe-h1]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#h1
[impl-11]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/clock_gate.py#L34-L66
[recipe-learn-high]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#learn-high
[recipe-learn-high-x103]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#learn-high-x103
[recipe-learn-high-x106]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#learn-high-x106
[recipe-learn-high-x110]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#learn-high-x110
[recipe-learn-wait2]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#learn-wait2
[recipe-learn-wait2-x103]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#learn-wait2-x103
[recipe-learn-wait2-x106]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#learn-wait2-x106
[recipe-loud185]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#loud185
[recipe-loud200]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#loud200
[impl-12]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/tangent.py#L121-L184
[recipe-pair-admit]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#pair-admit
[recipe-pair-angle]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#pair-angle
[recipe-pair-angle-match]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#pair-angle-match
[recipe-pair-fixed]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#pair-fixed
[recipe-pair-gram]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#pair-gram
[recipe-pair-length]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#pair-length
[recipe-pair-length-match]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#pair-length-match
[recipe-pair-trust]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#pair-trust
[impl-13]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/paired/anima.py#L243-L276
[recipe-paired]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#paired
[recipe-paired-x115]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#paired-x115
[recipe-paired-x85]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#paired-x85
[impl-14]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/paired/actor.py#L128-L170
[recipe-pairedpost]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#pairedpost
[recipe-pairedpost-x115]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#pairedpost-x115
[recipe-pairedpost-x85]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#pairedpost-x85
[impl-15]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/surgery/polish.py#L62-L85
[recipe-polish-hybrid]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#polish-hybrid
[recipe-polish-paired]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#polish-paired
[recipe-polish-push]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#polish-push
[recipe-polish-quiet]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#polish-quiet
[recipe-polish-teacher]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#polish-teacher
[impl-16]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/distill.py#L150-L243
[recipe-post140]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#post140
[recipe-post140-x95]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#post140-x95
[recipe-post280]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#post280
[recipe-post280-x105]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#post280-x105
[recipe-post280-x110]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#post280-x110
[impl-17]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/relay/anima.py#L49-L95
[recipe-relay-fit-0]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#relay-fit-0
[recipe-relay-fit-140]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#relay-fit-140
[recipe-relay-fit-70]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#relay-fit-70
[recipe-relay-mute-0]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#relay-mute-0
[recipe-relay-mute-140]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#relay-mute-140
[recipe-relay-mute-70]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#relay-mute-70
[impl-18]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/modal/grouped.py#L26-L95
[recipe-rotate]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#rotate
[recipe-rotate-cv]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#rotate-cv
[recipe-shoulder]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#shoulder
[impl-19]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/surgery/response.py#L64-L82
[recipe-surg-paired]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#surg-paired
[recipe-surg-paired-half]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#surg-paired-half
[recipe-surg-paired-half-wait3]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#surg-paired-half-wait3
[recipe-surg-paired-push]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#surg-paired-push
[recipe-surg-paired-push-wait3]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#surg-paired-push-wait3
[recipe-surg-paired-time]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#surg-paired-time
[recipe-surg-paired-time-clean]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#surg-paired-time-clean
[recipe-surg-paired-time-clean-wait3]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#surg-paired-time-clean-wait3
[recipe-surg-paired-wait3]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#surg-paired-wait3
[impl-20]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/train.py#L45-L97
[recipe-training]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#training
[recipe-training-x135]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#training-x135
[recipe-training-x160]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#training-x160
[recipe-training-x185]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#training-x185
[impl-21]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/where/allocation.py#L93-L122
[recipe-where]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#where
[impl-22]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/where/anima.py#L166-L193
[recipe-where-gain]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#where-gain
[recipe-where-shuffle]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#where-shuffle
[impl-23]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/native.py#L84-L98
[recipe-raw]: https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md#raw
