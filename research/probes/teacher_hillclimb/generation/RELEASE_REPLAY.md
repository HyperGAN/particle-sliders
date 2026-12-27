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

## Reproduce on CPU

From the repository root, use the installed Vibe 0.5.0 wheel and the
[research dependencies](README.md#recalculate-from-the-public-data).
The script needs only public data and uses temporary directories for
review receipts.

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m research.probes.teacher_hillclimb.generation.release_replay
```
