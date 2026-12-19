# 04. Toy benchmark standard

A toy problem earns a permanent place in the repository only when it pins a
decision that production code or a recipe relies on. Everything else is
recorded in the ledger and its PR is closed. 150 open PRs each add one
torch-only test of about 470 lines (70k lines in all), and none of them imports
shipped code; landing them as-is would make the default suite slower without
testing the library.

## Where promoted toys live

```
research/
  toys/
    <ID>/                      # owned by workstream <ID>
      test_<slug>.py
      README.md                # one line per toy: claim, ledger id, seat
```

`research/` is outside `pytest.ini`'s `testpaths`, so the default suite and
packaging checks never collect it. Run a workstream's toys explicitly:

```sh
CUDA_VISIBLE_DEVICES='' python -m pytest -q research/toys/<ID>
```

Each promoted file starts with `pytestmark = pytest.mark.research`. W2
registers the marker; until then pytest prints an unknown-marker warning, which
is acceptable.

## What a promoted toy must have

1. **One claim**, stated in its module docstring in one sentence, with its ledger id.
2. **A planted mechanism with a known answer.** The toy constructs the effect it measures, and at least one assertion checks the toy reproduces that known answer (a sanity arm), so a broken toy fails instead of passing vacuously.
3. **Controls.** At least one arm that must *not* show the effect (shuffled, null or no-privilege control) and an assertion on it.
4. **Seeds.** At least 5 seeds, fixed in the file. The assertion is on the paired ordering across seeds (for example "arm B beats arm A on at least 4 of 5 seeds and on the mean"), never on one seed.
5. **Pre-registered thresholds** as named constants at the top of the file, equal to the ledger entry's `threshold`.
6. **Budget.** Under 120 seconds on one CPU core for the whole file. Trim rounds or dimensions to fit, then re-run at full size once and keep that receipt as the reference.
7. **Metrics out.** When the environment variable `RESEARCH_METRICS_DIR` is set, write `<ledger id>.json` there with the per-seed values the assertions used.
8. **Deterministic on CPU.** Two runs print identical metrics.
9. **Shipped code where it exists.** If the seat ([01](01-admissibility.md)) has code on `main` (`check_slider_gate.py`, `particle_slider_merging`, `teachers.py`, `native_lora.py`), the toy calls that code instead of a local copy. If it cannot, the docstring says why.
10. **No formulation change inside the toy's ParticleGAN usage.** A toy may build its own non-ParticleGAN learner to study collection or gating, but if it imports `particlegan` it uses the released recipe unchanged.

## Validation of a promoted toy

```sh
# from a clean checkout of your ledger branch
export RESEARCH_METRICS_DIR=$(mktemp -d)
T=$(mktemp)
CUDA_VISIBLE_DEVICES='' /usr/bin/time -v python -m pytest -q research/toys/<ID>/test_<slug>.py 2>&1 | tee "$T"
grep -E "Elapsed|passed|failed" "$T"
python - <<'PY'
import json, os, glob
for f in glob.glob(os.environ["RESEARCH_METRICS_DIR"] + "/*.json"):
    d = json.load(open(f)); assert d, f; print(f, sorted(d))
PY
# mutation check: invert the planted effect and confirm the toy FAILS
```

The **mutation check** is required: flip the sign or zero the planted
mechanism (a one-line local edit, not committed) and confirm the test fails. A
toy that passes with its mechanism removed is not a benchmark. Record the
mutation run as `docs/research/receipts/<ID>/<PR or toy>-mutation.json`
(03 schema, `kind: "mutation"`); its junit must show at least one failure.

## Existing toy families on main

T1 owns these. They follow older conventions and are not held to this standard
until T1 promotes or archives them: root `tests/` (130 files, last changed
2026-11-07, not in `testpaths`), `analysis/` (dated studies), `docs/lm-*`,
`docs/2d-analysis`, `docs/unipolar-gan-sweep`, `scratchpad/`.
