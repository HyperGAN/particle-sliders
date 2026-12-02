# Video sliders with the soundtrack preserved

## Scope

As of 1 December 2026, there is no qualified new recipe for smile or chiaroscuro. The primary product is LTX 2.5 at `4afeef0573e68655cb50f12df6b1834ea120ee21`; the secondary product is MiniMax H3 AV at `3c4b0d7cdac759b3743bdcd9cdcd69f029518048`. The edit changes the image. The soundtrack must stay within the variation observed between two OFF renders of the same prompt. [LTX source](https://github.com/HyperGAN/ltx25-particle-sliders/tree/4afeef0573e68655cb50f12df6b1834ea120ee21) · [H3 AV source](https://github.com/HyperGAN/minimax-h3-particle-sliders/tree/3c4b0d7cdac759b3743bdcd9cdcd69f029518048)

## Scorer

The frozen LTX research code and panels are at `f893552067e8ba811e5dbc01137c2eecf5b7cd0c`. Each concept has six development and six held-out prompts, split evenly between people and scenes. Measure concept strength on frames 1, 9 and 17. Average matched ON minus OFF across frames, then across prompts, then across training seeds. Read frame damage, temporal continuity, normalized Whisper transcript equality on speech prompts, stereo level differences and soundtrack character separately. Compare the signed effect to baseline only after the required checks pass. [Scorer, panels and replay instructions](https://github.com/HyperGAN/ltx25-particle-sliders/tree/f893552067e8ba811e5dbc01137c2eecf5b7cd0c/research/goal-A2)

For calibration we extracted six archived native clips with previously passing whole-video and stereo checks, verified their bytes, and prepared a good and a deliberately broken example per clip per modality. The 24 blinded inputs cover two Warm Sunset render seeds. Verified input preparation does not establish how a judge would answer. Temporal and audio separation are **unmeasured** on all six pairs. The required threshold is five of six strict orderings per instrument. The exact input digests had no matches in the four checked retained LTX record areas. Mikkel capped paid judging at $0. [Calibration inputs](../receipts/A2/calibration-inputs.json) · [Retained lookup](../receipts/A2/calibration-cache.json)

## Baseline

The registered baseline uses the current product’s rank-4, alpha-4 adapters on the last four text-encoder attention layers and video connectors. It retains native audio routing. Use the frozen product cache for the concept, scoped initialization, RAW, explicit `ema_decay=None`, batch 2 and constant strength 1. The target budget is 32 updates under horizon 128 at 768×512, 17 frames, 24 fps on the eight-interval joint sampler. G is 0.012 and actual D is 0.018000000000000002. This G is one of two historically tied starting rates. [LTX training API](https://github.com/HyperGAN/ltx25-particle-sliders/blob/4afeef0573e68655cb50f12df6b1834ea120ee21/backends/ltx25-native/README.md)

| Panel | Concept | Training seeds | Finished effect per seed | Baseline sample SD |
| --- | --- | --- | --- | --- |
| Development | Smile | 1, 2, 3 planned | Unmeasured on all three | Unmeasured |
| Development | Chiaroscuro | 1, 2, 3 planned | Unmeasured on all three | Unmeasured |
| Held-out | Both | 1, 2, 3 planned | Panel frozen, no renders | Development SD unavailable |

The installed native source check passed. The exact model revision and recorded lock are present. All 32 listed files (70,924,396,798 bytes) match the lock’s lengths. This check hashes the lock and checks sizes, while the backend performs full weight verification on model admission. The product pins core 0.15.2 at `ec1161f5d74481be3540cb0dfa63d0e8f8b54e90` and ParticleGAN 0.11.1. The retained two-GPU training owner binds the historical native95 backend, PG 0.10.1 and its old cohort. No compatible live grant or frozen current smile/chiaroscuro cache was identified. The published API exposes a native runtime, while the earlier readiness document describes an earlier admission state. Source checking alone establishes neither a successful current update nor GPU fit. [Source check](../receipts/A2/current-source.json) · [Snapshot and runner inspection](../receipts/A2/snapshot-owner.json)

The RAW32 Warm Sunset rates came from an older native ConvNd cohort. At the same D, G 0.001 and G 0.012 both gained +0.0882352941 over the same OFF (0.4117647059 → 0.5) on one render case. The instrument was a provisional 17-frame Warm Sunset observer. Its target, checkpoint format and score differ from the A2 baseline. [Arithmetic replay](../receipts/A2/warm-sunset.json)

## Recommended recipe

Within the available evidence, **nothing beat the default**. No fresh held-out comparison could run. Keep the existing product default. No layer, merge, rank, strength schedule or transfer has earned a recommendation for smile or chiaroscuro.

## Native receipts

| Panel | Product / arm | Training seed | Effect / frame damage / temporal damage / audio preservation | Strength / RAW |
| --- | --- | --- | --- | --- |
| Development feasibility | LTX baseline, 1-update request | 1 requested | No scored outputs | Neither a resolved strength nor a committed RAW |
| Held-out | LTX and H3 | None executed | All unmeasured | None |

The actual installed console refused the one-update request before reading a config, importing Torch, creating a cache or writing a RAW. The bounded host inventory found 45 constructor matches across 11 unique historical implementations. [Owner inventory](../receipts/A2/owner-inventory.json)

A2 withdrew its unacquired two-GPU lease request to give A3 its turn; under the missing-runner stop condition, no GPU execution followed. [Console refusal](../receipts/A2/shipped-refusal.json) · [Lease record](../receipts/A2/lease-yield.json)

The GPU estimates for the LTX BF16 training split are 48/80 GiB, and sampling is 48/48 GiB. Each installed card has 49,140 MiB total. A read-only query at 15:57 UTC showed 39,721 and 39,909 MiB free. [Host snapshot](../receipts/A2/capacity-snapshot.json) A size estimate and an admission refusal cannot establish an allocator peak or OOM. [LTX memory profile](https://github.com/HyperGAN/ltx25-particle-sliders/blob/4afeef0573e68655cb50f12df6b1834ea120ee21/MEMORY.md)

## Interaction check

verdict: n/a (no winner)

The candidate components did not reach individual or combined measurements on the held-out panels.

## OFF and strength

Native OFF versus an independent same-seed base replay, strength monotonicity at zero/half/full, and resolved gains for a released A2 RAW are all unmeasured. Development adoption requires a gain of at least max(0.05, baseline SD); held-out confirmation requires max(0.04, baseline SD). The ordering must hold on two of three seeds. Allow at most +0.05 mean accidental frame or temporal damage and require audio to pass on every previously passing clip.

On historical held-out seed 2307, early-heavy increased the stereo-channel RMS levels by +0.302 and +0.355 dB relative to matched OFF. Constant changed them by +0.484 and +0.444 dB. These same-clip level differences cannot establish soundtrack character or the permitted variation from a second same-prompt OFF seed. [Decoded audio results](../receipts/A2/retained-audio.json)

The retained eight-interval Warm Sunset RAW3 result used the original adapter. Across render seeds 7 (development) and 2307 (historical held-out), early, constant and late gains were +0.001971, +0.001096 and +0.000341. Early led on both. Its applied strengths were 1 on intervals 1–6, 0.8281787076724305 on 7 and 1/3 on 8 at nominal 2/3. Seed 19 remains unresolved. None of those rows is a new training seed or an observation on either A2 concept. [Original schedule evidence](https://github.com/HyperGAN/ltx25-particle-sliders/blob/4afeef0573e68655cb50f12df6b1834ea120ee21/backends/ltx25-native/docs/warm-sunset-raw3-two-case-scheduled-strength.json)

## Secondary and transfer

H3's published BF16 default plans 96/96 GiB GPU and 80 GiB host for training, with 48/52 GiB GPU at 5 s / 480p for sampling. Fresh H3 work requires its separate FP4 or smaller derivative. The local FP4 AV training profile plans 72/72 GiB GPU and 48 GiB host and has its own receipts. A2 transfer is conditional on a primary held-out winner. There is no winner to transfer. No H3 job, buffer change, audio-routing change or resumed update belongs to this comparison. [H3 memory profile](https://github.com/HyperGAN/minimax-h3-particle-sliders/blob/3c4b0d7cdac759b3743bdcd9cdcd69f029518048/MEMORY.md)

## Tried and rejected

The LTX synthetic preview exercised training, FULL resume, RAW response inference and packaging on CPU. A separate central-core screen passed 21 promoted tests across 7 workstreams. No A2 stage-2 arm ran. [Preview](../receipts/A2/preview-software.json) · [Layer 1 toy screen](../receipts/A2/layers.json)

The score software uses deliberate test readings to verify its acceptance rules. Neither supplies a finished-video quality score. Candidate filtering and any provisional Layer 1 toy results are recorded against their exact commits. They provide no audiovisual production qualification. [A2 journal](../journal/A2.md)

## Open questions

Which current-cohort runner and frozen concept cache should supply the LTX study? The $0 cap remains in force. Stage 2 also requires legitimately available readings for the frozen instruments and a passing temporal and audio calibration.
