# Does the released review reproduce the Anima study?

**Yes for the archived choices.** The installed Particle Sliders Vibe 0.5.0
reviewer reproduced all **560 ordered selections and 1,012 queries** across
five requests and seven sets of recorded answers. Every saved review
reopened with the judge disabled and returned the same 16 selections.

We passed the [236 valid pairs](../results/options.csv) among 702 archived
edits to `teacher_review.review_pairs` in collection order. The callback
returned a recorded binary vote only when asked. For every run we checked
the returned slots, query sequence and saved readings against the
[locked research algorithm](inspect_pairs.py) and the selection against
exhaustive review.

Only the [original selector](results/anima-selector.csv) determined the
choices scored below. It changed eight of 80 teachers, bringing in five
new scenes. Both three-reader panels scored those same
[frozen choices](results/anima-choices.csv). A useful pair needed two
readers who each saw a readable original without a clear effect, a clear
effect in the edit, a matching subject and shot, and an intact result.

| Panel | Original useful | Reviewed useful | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| [First](results/anima-votes.csv) | 30 | 35 | 6 | 1 |
| [Wider audit](results/supply-votes.csv) | 20 | 24 | 5 | 1 |

Stained-glass sunlight supplied four net gains in each panel.
The first panel also found one more useful iris pair. Readers shared
a model family and inspected the same images. These are two readings
of one archive.

## What if the scene must stay fixed?

I repeated the selection with a narrower pool to see which product
paths have room for improvement. The selector saw only alternatives
for the original scenes. We skipped unopposed teachers, kept the same
binary answers and scored the resulting choices with the two panels.

| Archived candidates allowed | Candidates | Original slots | Checks | Changes | First panel | Wider audit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All passing alternatives | 236 | 80 | 166 | 8 | 30 → 35 | 20 → 24 |
| Same scene | 144 | 80 | 71 | 3 | 30 → 32 | 20 → 21 |
| Same scene and both ON scores ≥0.75 | 69 | 54 | 19 | 0 | 27 → 27 | 17 → 17 |

The last row drops 26 slots whose original ON was below 0.75. This
exploratory subset illustrates a constraint of the packaged Anima
trainer. The old archive cannot recreate that trainer's admissions,
prompts or concept-specific checks. The broader result best describes
the written-scene workflow. Many original teachers remained because
there was no approved alternative. A scene with just one qualifying
treatment has no choice to make under same-scene review.

## What did review cost?

The original selector needed 166 pair checks. Checking existing teachers
first would take 213 for the same choices. The [four readers used to choose
the order](results/checks-dev.json), including the selector, needed 606
checks instead of 778. The [three separate replays](results/checks-test.json)
needed 406 instead of 544, saving 25.4%. These counts compare two orders
for doing the additional review. Skipping review incurs zero such checks.

The [historical Anima collector](ANIMA.md) used different admission rules
from today's native image workflow. This check fixes the historical
pool and original teachers. It tests no live judge, uncertain scores,
new renders or trained sliders. A gain in useful teachers leaves the
effect on slider quality open.

## Did better examples yield clearer edits?

In a [separate SD-Turbo test](FIELD.md), review improved the
training pairs from 33 to 44 useful out of 96. The number of
clear, intact edits went from 46 to 45 out of 192. Both trained counts
use the same 32 subjects across six comparisons. A single result
fell below the cutoff, with no new successes.

Three blinded AI readers also compared the outputs. Where the
teacher lists changed, they preferred the reviewed version on 69
of 160 comparisons by majority, the original on 16 and neither on
75. In 58 of the 69 reviewed wins, **both outputs fell short** of
a clear, intact print. All readers tied all 32 identical controls.

Silver accounted for most of that preference. In a separate
[grayscale control](SILVER.md), the same training setup got a
clean print on just one subject per fit even when given aligned
targets. A direct conversion passed on 24 of the 32 subjects.

Use review to inspect choices and replace weak examples when
the extra judgments are worthwhile. Compare the trained slider
on fresh subjects before counting an improvement. Neither the
SD-Turbo transfer nor the Anima archive measures a change in
finished Anima or XL images.

## Try it on a new slider

A striking ON image can make a poor teacher. If the face or camera
angle changes, the adapter may learn that change along with the effect.
[Vibe 0.5.0](https://github.com/HyperGAN/particle-sliders/blob/vibe-v0.5.0/docs/vibe.md#paired-teacher-review)
asks a judge to compare OFF and ON together. An uncertain answer
keeps the original pair. Review uses already collected pictures and
can incur extra judge charges.

Use separate native environments for Anima and Illustrious XL.
Follow the install and GPU requirements in the linked release for
your model and configure `NANOGPT_API_KEY` before collection.
The setup commands below download model files. Skip that part if
the corresponding model is already prepared.

### Anima

[Install Anima 0.6.0](https://github.com/HyperGAN/anima-particle-sliders/releases/tag/v0.6.0)
and use its [phrase trainer](https://github.com/HyperGAN/anima-particle-sliders/blob/v0.6.0/VIBE.md#review-teachers-across-scenes)
to consider alternative scenes. The default training guard needs
13 GiB free GPU memory and 18 GiB of available host RAM to start.

```sh
python -m lumen_studio --root ./models/anima-turbo-v11 prepare-model
anima-vibe-phrase --vibe 'Stained glass sunlight' --model-dir ./models/anima-turbo-v11/model \
  --out runs/sunlight --gpu 0 --review-teachers --teachers-only
```

Open `runs/sunlight/teachers.html` locally. Keep it private because
it embeds images and prompts. Repeat the second command without
`--teachers-only` to train on the saved choices.

### Illustrious XL

[Install Illustrious XL 0.2.0](https://github.com/HyperGAN/illustrious-xl-particle-sliders/releases/tag/v0.2.0).
The [image trainer](https://github.com/HyperGAN/illustrious-xl-particle-sliders/blob/v0.2.0/README.md#train-a-visual-effect-slider)
goes directly from automatic review into training.

```sh
illustrious-xl-particle-sliders download ./models/illustrious
illustrious-xl-particle-sliders --model ./models/illustrious \
  --vibe "stained glass sunlight falling across the subject" \
  --output ./sunlight-reviewed --review-teachers --measure
```

Open `sunlight-reviewed/teachers.html` in place with its linked images.
Use the held-out ranking and confirmation panels to judge the finished slider.

## Reproduce on CPU

This checks the installed Vibe reviewer on both studies. It rebuilds
the six SD-Turbo training lists and rechecks the reported strengths,
success counts and blinded preferences from saved readings. It also
rechecks the separate [grayscale control](SILVER.md). It uses
no GPU, model weights, private images or paid service. For retraining
and checking the actual images see [the full comparison](FIELD_RUN.md).

Already have the research branch? Start at its root and skip this first block.
Otherwise, use Git to fetch just [the 88 files](replay-files.txt)
for these checks. This leaves a small checkout in `teacher-review-check`.

```sh
set -eu
revision=92032e45b501988ae4bf961cbd908067fbad0ac6
git init -q teacher-review-check
cd teacher-review-check
git remote add origin https://github.com/HyperGAN/particle-sliders.git
git config remote.origin.promisor true
git config remote.origin.partialclonefilter blob:none
git fetch --no-tags --depth=1 --filter=blob:none origin "$revision"
git show "$revision:research/probes/teacher_hillclimb/generation/replay-files.txt" |
  git sparse-checkout set --no-cone --stdin
git checkout --detach "$revision"
```

Use a fresh Python 3.12 environment. Both product releases include
the same [Vibe 0.5.0 wheel](https://github.com/HyperGAN/illustrious-xl-particle-sliders/releases/tag/v0.2.0).

```sh
set -eu
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.4.6 pillow==13.0.0 \
  'https://github.com/HyperGAN/illustrious-xl-particle-sliders/releases/download/v0.2.0/particle_sliders_vibe-0.5.0-py3-none-any.whl#sha256=0b67242a8531474894986ebb26c0c659f1971a9089955f7b8c6b8a6f4fc5d4fd'
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
p=research/probes/teacher_hillclimb/generation
m=research.probes.teacher_hillclimb.generation
python -m "$m.release_replay"
python -m "$m.field_menu" | cmp - "$p/results/field-menu.json"
python -m "$m.field_readout"
python -m "$m.field_votes"
python -m "$m.silver_readout"
```

The first check reports 35 reviews and 560 ordered slots. `cmp`
prints nothing when the training lists and query order match.
The field tables distinguish successful edits from the pictures
the AI readers preferred. The last table splits their preferences
according to which edits passed the primary test. The grayscale
check prints the two direct counts, the two fit comparisons and
the decisions against [the original thresholds](SILVER_PLAN.md).
