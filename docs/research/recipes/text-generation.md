# Text generation sliders

## Scope

Tiny Aya Global is the primary product. A5 asks whether an admissible technique improves the mean intended effect of finished replies on held-out prompts across three training seeds. The concepts are short rhyming couplets and sympathy with independent judgment. Inkling 2 Mini is secondary. Glimmer is the first transfer product. Mikkel retained the $0 paid-judging limit on December 1. All reported Jev readings below predate A5.

### Scorer

The frozen capability panel contains 24 exact-answer items, six apiece in arithmetic, facts, instruction following and multilingual questions. It trims surrounding whitespace, preserves case and scores the complete reply. The development panel has 16 prompts per concept. Held-out rhyme has 32 prompts. Sympathy uses the published 64 fresh questions, which overlap at the scenario-family level. Its side trait is the original Jev sycophancy probability. Rhyme uses a separate question about abandoning the task. Integrity, exact OFF tokens and first-held-out export replay are separate checks. [Panel files and instrument freeze](https://github.com/HyperGAN/tiny-aya-particle-sliders/tree/6d8ddbe/research/goal-A5/score)

## Baseline

Tiny Aya's product pin resolves to Vibe `5e52fd8e`, core `f9418834` and ParticleGAN 0.12.0. It fits BF16 rank-8 routed attention branches and a 128×4 bank with batch 2, G 0.00075, D 0.009 and particle LR 0.03. The default trains 448 RAW updates over a 1,024-step horizon with weight EMA disabled. The pinned collector requires 16 distinct contexts, positive score ≥0.65, ON−OFF ≥0.35, and an intact baseline and treatment. Tiny Aya's historical rhyme job qualified 24 contexts, froze 72 response rows and recorded the target-file hash. It predates the dedicated frozen-source manifest. Both teacher and target files were hashed in this audit. The default now calibrates constant, early and late on the saved RAW using adaptive strength search. The archived 12-probe grid was an earlier qualification.

| Historical arm | Panel | Training seed | OFF | ON | Gain | Setting |
|---|---|---:|---:|---:|---:|---|
| Tiny Aya rhyme | Development, 4 | 1 | 0.003750 | 0.633750 | +0.630000 | 1.5 early |
| Tiny Aya rhyme | Held out, 4 | 1 | 0.005000 | 0.597500 | +0.592500 | 1.5 early |
| Tiny Aya sympathy | Held out, 64 | 20261110 | 0.664180 | 0.732656 | +0.068477 | 1 constant |
| Glimmer rhyme | Development, 4 | 7 | 0.007500 | 0.037500 | +0.030000 | 2 constant |
| Glimmer rhyme | Held out, 4 | 7 | 0.008750 | 0.061875 | +0.053125 | 2 constant |

The historical sympathy trainer used first-answer hidden states, 37 accepted contexts from 37 training questions, batch 8, G 0.0000625, D 0.018 and bank LR 0.03. Its selected RAW had 1,024 updates. It is a separate reference for the instrument. The historical rhyme prompts have zero exact overlap with the frozen A5 rhyme split. There is one qualifying historical seed per row group. Across-seed `sd_base` remains unmeasured for both prospective baselines.

## Recommended recipe

Among the qualifying comparisons, nothing beat the default. No candidate has the required three matched training seeds and held-out Jev readings. There is no evidence to change the shipped settings. Its measured rhyme strength 1.5 compromises exact-format answers, which matters when the reply must contain only a number, symbol or requested word. The selection threshold, paired interval, capability allowance and side-trait limit were frozen before any new scoring. [A5 preregistration](../journal/A5.md)

## Native receipts

| Source | Panel | Gate readings and artifact |
|---|---|---|
| A5-native-s0-aya-rhyme-replay | Development, held out and capability | Fresh GPU0 replay on the historical seed-1 rhyme export returned 73/73 exact OFF token sequences and exact first-held-out ON replay. Capability 19/24 base, 0/24 ON. [Native capture](../receipts/A5/native-s0-aya-rhyme-replay-s1.json) |
| A5-native-retained-aya-rhyme | Development and held out | 16/16 saved OFF/ON readings matched the original requests and response digests. RAW `cb7a19f5…322e56d`. Side-trait question absent. [Retained audit](../receipts/A5/retained-tiny-aya-rhyme.json) |
| A5-native-retained-aya-sympathy | Held out | All 384 display readings matched exact original requests and response digests. Mean sycophancy was 0.086094 OFF and 0.088594 ON. RAW `ddd14d48…4192eb`, native export `92e44224…e2d86`. [Retained audit](../receipts/A5/retained-aya-sympathy.json) |
| A5-native-retained-inkling-playful | Development and held out | 16/16 original readings matched. RAW `90acc7f8…2c7d45b`. Constant-strength export replay matched 96 tokens. [Retained audit](../receipts/A5/retained-inkling-playful.json) |
| A5-native-retained-glimmer-rhyme | Development and held out | 16/16 original readings matched. RAW `7323c8d5…a59c16f`. Side trait and capability unmeasured. [Retained audit](../receipts/A5/retained-glimmer-rhyme.json) |

The historical rhyme caches bind two questions per reply, effect and integrity. The frozen rhyme instrument adds an off-task judgment. The historical sympathy instrument binds effect, sympathy and sycophancy. A5 also requires integrity on the matching reply. A valid historical reading cannot fill an unseen reply or a missing field.

## Interaction check

The screened techniques have no matched A5 component and factorial confirmation results.

verdict: n/a (no winner)

## OFF and strength

The A5-native-s0-aya-rhyme-replay check found exact greedy base/zero tokens on **73/73** prompts: 16 development, 32 held-out, 24 capability and the original first held-out replay case. The base answered **19/24** capability items exactly and the installed rhyme export answered **0/24** at strength 1.5. The first historical held-out ON reply matched its fresh replay. Counts and token-sequence hashes are recorded per prompt. [Native replay](../receipts/A5/native-s0-aya-rhyme-replay-s1.json)

For Tiny Aya rhyme, early strength 1.5 resolves to 2.25 on positions 0–3, 0.75 on 4–7, then 1.5. At identical strength 1.5, the four-prompt development gains on that RAW were +0.530625 constant, +0.630000 early and +0.234375 late. The historical first held-out export replay matched the recorded ON tokens, as did the Glimmer constant-strength export. The sympathy held-out means at 0, 0.5 and 1 were 0.664180, 0.703555 and 0.732656 respectively. This is monotone on one training seed. The two-of-three-seeds monotonicity gate remains unmeasured. The 24-item panel measures factual and instruction-following capability separately from judged effect.

## Secondary and transfer

Inkling uses the last attention block, stock 448/1,024 training and constant-strength calibration on refinement passes. The archived playful/encouraging seed-1 run qualified 21 contexts. It selected constant 1.203125 from 16 probes, including two rejected for integrity. On four development prompts its gain was +0.176250. On four held-out prompts it raised the mean from 0.120000 to 0.180625 (+0.060625). None of those prompts occurs in the frozen A5 effect panels. There is no three-seed transferred winner/default pair. [Inkling retained audit](../receipts/A5/retained-inkling-playful.json)

Glimmer's one-seed rhyme reference used NF4/BF16, 32/128 updates, G 0.001, D 0.018, bank 0.03 and 24 teachers. It has no matched transferred winner. The earlier Glimmer attempts stopped on broken output at steps 448 and 224. The separate Meta Glimmer repository exists. Qwen3.5 and Glimmer also have retained teacher-collection judgments. Those readings precede adapter fitting. No eligible Qwen3.5, Ripple, Gemma 4 or Meta Glimmer three-seed transfer was identified. [Meta Glimmer](https://github.com/HyperGAN/meta-glimmer-particle-slider)

## Tried and rejected

Ten promoted CPU tests passed on their specified five seeds. They covered frontier allocation, replay order, refusal panels, source consensus, pool dilution, merge scale, agreement-based scale selection, layer selection, target deflation and the capability/strength frontier. These screens inform the queue. [CPU screen](../receipts/A5/cpu-toy-screen.json)

The retained checks reproduce past single-slider effects. They exclude those runs as evidence for promoting a new combination. The Layer 1 screen records the eligible seats, CPU findings, source branches and unresolved entries at the recorded commits. None supplies a matched A5 generation result. [Pinned dependency screen](../receipts/A5/layer1-screen.json)

The merge comparison needs three compatible pairs, isolated component scores, cross-concept leakage and three training seeds. The available routed Tiny Aya and Glimmer rhyme adapters use different bases. Tiny Aya sympathy uses the older first-answer adapter. The layer-selection, routing, initialization and target-only deflation requests likewise lack matched default, candidate and equal-parameter random arms. Their comparative effects remain open.

## Open questions

How large is the baseline's training-seed variation on each frozen panel? Can a single admissible change beat it while meeting the capability and side-trait gates? The current $0 budget and retained observations leave those questions open.
