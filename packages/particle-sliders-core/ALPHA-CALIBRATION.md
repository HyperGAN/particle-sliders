# Alpha calibration: the searched alpha lives in the artifact

A slider fit searches the dose at which the slider is best. The answer is part
of the artifact, and every runtime serves it at strength 1.0.

## Selecting one constant strength

`particle_sliders.scalar_search.search_constant(score)` starts at 1.0 and
refines around the strongest measured score. The default maximum is 5.0
and tolerance is 1/32. Return a finite number for a measured score and
`None` for an ineligible observation. Measure OFF separately at zero.

To find the lowest tested dose meeting a threshold even when the response
rises and falls, supply a grid. The search visits each distinct strength in
ascending order once. All points must be positive and within the maximum.

```python
from particle_sliders.scalar_search import search_constant, select_constant, verify_search

grid = [.25, .5, .75, 1., 1.25]
trials = search_constant(score, grid=grid)
alpha = select_constant(trials, target=.6)
verify_search(list(trials.items()), alpha, grid=grid, target=.6)
```

Without a target, selection maximizes the signed score and breaks ties
toward the lower strength. Selection returns `None` if no measurement
qualifies. Keep the ordered pairs at full precision and replay them with
the same search options. Replay checks the probe order and selection.
The caller verifies the underlying measurements and held-out results.

### Looking for a stronger peak

Set `hillclimb=True` when a stronger effect can reappear beyond an early
decline. Two rounds of the adaptive walk precede range checks at quarter
steps through 2, then 2.5 and 3. The spacing doubles every three probes
above 3. The search includes the exact maximum and refines both sides of
the current leader until the neighboring strengths are within tolerance
or the search reaches a boundary. This samples peaks and can miss a narrow
one between probes.

```python
options = dict(hillclimb=True, maximum=3., tolerance=1/128)
trials = search_constant(score, **options)
alpha = select_constant(trials, minimum_score=0.)
verify_search(list(trials.items()), alpha, minimum_score=0., **options)
```

Negative scores guide the climb. `minimum_score=0.` selects the best
nonnegative measurement, including zero, or returns `None` if all fail.
Use either a score floor or a target. A fixed grid and hillclimbing are
separate search modes.

## The field

The slider family's embedded metadata record (`text_vibe`, `text_distillation`,
`anima`, `audio_slider`, ...) carries two top-level keys:

```json
"alpha": 3.03125,
"alpha_detail": {
  "format": "alpha-calibration-v1",
  "method": "fit-sweep+ranking",
  "gain": 0.67625,
  "intact": true,
  "confirmation": "mixed",
  "sweep": [[0.75, 0.17125], [1.0, 0.27125], [2.1875, 0.6425]]
}
```

- `alpha` is the serving alpha: the searched dose. It is distinct from
  `geometry.alpha`, the adapter's internal gain, which keeps its meaning.
- `confirmation` is `passed`, `failed`, `mixed` or `not-run`. A searched alpha
  is recorded whatever its confirmation says; the flag travels with it.
- A fit that runs no search writes `alpha: 1.0` with `method: "none"`
  (`calibration.uncalibrated()`).
- Methods may add their own keys to `alpha_detail` (for example `schedule`,
  `source_alpha`, `confirmation_gain`).

## The serving rule

```
effective_dose = strength * alpha
```

Strength is relative to the calibrated point in every runtime: the llama.cpp
fork, Studio, the Anima sampler and merge tooling. The alpha is never folded
into the weights. `calibration.stamp` writes a new file whose tensor bytes are
identical and whose header differs only in the metadata record.

## Legacy artifacts

An artifact counts as calibrated only when it carries `alpha_detail`. Older
text exports already hold a bare top-level `alpha` that runtimes multiplied by
hand, so treating that number as calibrated would double the dose. Anything
without `alpha_detail` loads at alpha 1.0, exactly as today, and
`read_calibration` logs and warns `UNCALIBRATED SLIDER` on load, convert and
serve. Internal loads that search the alpha pass `warn=False`.

## API (`particle_sliders.calibration`, no third-party imports)

| Call | Use |
| --- | --- |
| `calibrate(alpha, method=..., gain=..., intact=..., confirmation=..., sweep=...)` | fit-side writer: validated fields to merge into the record |
| `read_calibration(record)` / `load_calibration(path)` | runtime reader: `Calibration(alpha, detail)` with `.dose(strength)` |
| `effective_dose(strength, alpha)` | the serving rule |
| `stamp(source, destination, fields)` | metadata-only calibrated copy |
| `text_fit_calibration(fit_dir)` | rebuild fields from a text fit's records (backfill) |

## Backfill without retraining

```
python -m particle_sliders.calibration inspect slider.safetensors
python -m particle_sliders.calibration stamp slider.safetensors slider.calibrated.safetensors \
    --from-text-fit path/to/fit [--confirmation mixed]
```

`--from-text-fit` reads `result.json` (alpha, ranking gain and intactness),
`strengths.json` (the sweep for the winning schedule) and the confirmation
record when present. Pass `--confirmation` when the confirmation lives
elsewhere. Then point the runtime at the stamped copy and serve it at 1.0.
