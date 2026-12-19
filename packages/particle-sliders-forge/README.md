# `particle-sliders-forge`

Pure Python (>=3.11) stdlib-core, plugin-first automated research framework for `particle-sliders`.

## Architecture

- **Theories -> Capabilities × Seats × Boundary -> Gate-Bound Probes -> Artifact DAG -> Single-Ingestion Compiler -> Cohort Leaderboards & Recall**.
- Canonical integration branch: `develop`.
- Machine-checked ownership boundary (`FieldOwner`: `UPSTREAM_LOCKED`, `CORE_ARCHITECTURE`, `SLIDER_SEAT`, `PRODUCT_TASK`) verified at import time and via AST/JSON scanning.
- Judges: `nanogpt:typesafe/jev-1.14` and local `openai:<model>` (reading `~/.openai-key`, never logging/committing secrets), fixture-qualified and cohort-separated via `judge_id`.
- External CAS: local NVMe CAS (`$SLIDER_FORGE_CAS/sha256/<ab>/<hash>`) + opt-in private Hugging Face Dataset mirror with fail-closed `MISSING` hydration and SHA-256 + byte-size verification.

## CLI Quickstart

```bash
python -m particle_sliders_forge validate --strict --bloat-check
python -m particle_sliders_forge alignment --require-witness
python -m particle_sliders_forge compile --check
python -m particle_sliders_forge recall --query joint2
```
