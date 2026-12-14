---
title: Particle Sliders Forge Leaderboard
emoji: 🎚️
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: Cohort-isolated slider leaderboards & capability matrix
---

# Particle Sliders Forge Leaderboard

Interactive static dashboard for [HyperGAN/particle-sliders](https://github.com/HyperGAN/particle-sliders), backed directly by the public [HyperGAN/particle-sliders-forge-evidence](https://huggingface.co/datasets/HyperGAN/particle-sliders-forge-evidence) Hugging Face Dataset.

## What This Space Shows

- **Defaults & Upstream Status:** Current default stamp (`particle-joint2-r16-v1`), pinned `particlegan==0.18.1` / `unified_v20` RAW-weight contract, and live resettlement badges (`current` vs `stale_upstream`).
- **Cohort-Partitioned Leaderboards:** Strictly isolated cohorts across tracks and modalities showing `PASS`/`FAIL`/`BLOCKED`/`UNMEASURED` verdicts, paired multi-seed deltas, 95% Clopper-Pearson intervals, GPU cohorts, tuning/holdout disclosures, and resettlement notices.
- **Capability × Candidate Matrix & Blind Spots:** Active-suite witness coverage across all registered capabilities with an explicit panel calling out diagnostic-only or uncovered blind spots.
- **Theories & Operational Rules:** Living registry of structural laws, empirical rules, principles, and hypotheses linked to capabilities, provenance, and shipped/candidate operational rules.

## Deploying Updates

From the `HyperGAN/particle-sliders` repository root:

```bash
CUDA_VISIBLE_DEVICES="" python3 ops/hf_space/deploy.py --dry-run
CUDA_VISIBLE_DEVICES="" python3 ops/hf_space/deploy.py
```
