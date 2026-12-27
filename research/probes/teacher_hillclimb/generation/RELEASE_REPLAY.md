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

## Try it on a new slider

Use the review option on a fresh collection when a convincing ON image
can still be a bad teacher. An ON that changes the person's face, light
source or camera angle can teach that change along with the requested
effect. Inspect the OFF and ON together. Keep the original when the
comparison is uncertain.

| Product | Starting point | Scope |
| --- | --- | --- |
| [Anima 0.6.0](https://github.com/HyperGAN/anima-particle-sliders/releases/tag/v0.6.0) | [`anima-vibe-phrase --review-teachers --teachers-only`](https://github.com/HyperGAN/anima-particle-sliders/blob/v0.6.0/VIBE.md#review-teachers-across-scenes) | Compare the private gallery before fitting. The phrase trainer can bring in a different scene. Repeat without `--teachers-only` to fit. |
| [Illustrious XL 0.2.0](https://github.com/HyperGAN/illustrious-xl-particle-sliders/releases/tag/v0.2.0) | [`--vibe 'stained glass sunlight' --review-teachers --measure`](https://github.com/HyperGAN/illustrious-xl-particle-sliders/blob/v0.2.0/README.md#run) | Inspect the pairs and check the trained slider on the held-out panels. |
| [Vibe 0.5.0](https://github.com/HyperGAN/particle-sliders/tree/vibe-v0.5.0/packages/particle-sliders-vibe) | [Paired review](https://github.com/HyperGAN/particle-sliders/blob/vibe-v0.5.0/docs/vibe.md#paired-teacher-review) | Reuse the reviewer in compatible image hosts. The installation guide for the host supplies its training dependencies. |

Use separate native environments for Anima and XL. Review runs on
already collected pictures and may incur additional judge charges.
Keep `teachers.html` private because it contains prompts and images.
Choosing better teaching examples is a step toward better sliders.
Measuring the trained image still matters.

## Reproduce on CPU

Use a fresh Python 3.12 environment at the root of this research checkout.
The [Vibe 0.5.0 wheel](https://github.com/HyperGAN/illustrious-xl-particle-sliders/releases/tag/v0.2.0)
is the same in both product releases. This check uses only public tables
and temporary review receipts. It needs no GPU, model or paid service.

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m pip install numpy==2.4.6 pillow==13.0.0 \
  'https://github.com/HyperGAN/illustrious-xl-particle-sliders/releases/download/v0.2.0/particle_sliders_vibe-0.5.0-py3-none-any.whl#sha256=0b67242a8531474894986ebb26c0c659f1971a9089955f7b8c6b8a6f4fc5d4fd'
python -m research.probes.teacher_hillclimb.generation.release_replay
```
