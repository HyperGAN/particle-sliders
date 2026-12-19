# Speech slider qualification

## Scope

VoxCPM2 Sleepy changes delivery while preserving the spoken words and speaker. The second concept is whispered delivery. The original eager cached sampler emits mono 48 kHz audio to native EOS with 10 Euler steps and CFG 2.0. Sophon's original two-device speech path is the transfer target.

### Scorer

Pacing is the natural log of active seconds. The instrument measures 20 ms blocks above −30 dB relative to their 90th-percentile nonzero power. Compare matched ON minus OFF only at equal ASR word count. Integrity uses ordered word coverage ≥0.80. WER uses word-level edit distance divided by reference words. Equal word counts do not guarantee a correct transcription.

The frozen whispered-delivery proxy is one minus median normalized frame periodicity over active speech in the 90–400 Hz lag range. Stage 4 requires listening. WavLM Base Plus SV is pinned at `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e`. On the 16 preregistered development calibration pairs, mean cosine was 0.95455 for the same speaker and 0.39450 for different speakers. The midpoint, 0.67452, was below the 0.85 cap and classified all 16 pairs correctly. The required count was 14. Calibration uses the bundled reference and one independently designed voice. Naturalness is unmeasured. [Scoring and panels](https://github.com/HyperGAN/voxcpm2-particle-sliders/tree/c355cd9870eb650fd4831d2fd1686e512118e517/research/goal-A4)

## Baseline

The Sleepy timing reference is one DiT-only, rank-8 RAW at update 64 of a 256-update horizon, seed 7, G 0.012, D 0.009000000000000001 and bank 0.03. Its original core is `52102e88c89056d7da44bf5df1b7d3ac28fe3ea9` with ParticleGAN 0.10.1. Its frozen cache SHA-256 is `db2ff2bda521f8d21a1695edf71b4ea3c73c19cb4994a78c2612468f671c0696`. Its RAW SHA-256 is `2f43ce750c03503a90a01423aa850d9b3c97edd6ca5e8ae515170546d655903e`. The current product uses core `b1f780decc516808cfd3019d5e5b674457161f86` and ParticleGAN 0.11.1. The historical eight learning-rate settings and the older RAW32 zero tie retain their original budgets and cohorts.

The original four-utterance confirmation supplies A4 development evidence. It used one reference voice. The mean shifted-profile gain was +0.030016. On these four utterances, a second OFF render seed changed pacing by +0.07326 on average (mean absolute change 0.09231), the whisper proxy by −0.00284 (mean absolute change 0.04205) and WER by +0.02083. All sixteen fresh transcripts passed the 0.80 integrity line. These four observations are development evidence from one historical training seed. [A4-native-s0-vox-asr](../receipts/A4/native-s0-vox-asr-s7.json)

Across all three current Sleepy training seeds, the 32 OFF streams from the two render seeds had identical PCM between trained adapters. This gives one shared estimate of render variation, with 15 eligible clips and 13 equal-word-count pairs. Changing the render seed from 431 to 1431 gave the following signed means and mean absolute changes. Speaker change uses cosine relative to self-similarity 1. The bundled speaker's seventh utterance failed reference OFF integrity and is excluded throughout. [OFF comparisons](../receipts/A4/off-variation-sleepy-s2.json)

| Measure | Pairs | Signed mean | Mean absolute change |
|---|---:|---:|---:|
| Log active seconds | 13 | +0.00044 | 0.07345 |
| Whispered-delivery proxy | 13 | +0.06700 | 0.11669 |
| Word error rate | 15 | −0.00545 | 0.05636 |
| Speaker cosine | 15 | −0.03894 | 0.03894 |
| Ordered word coverage | 15 | +0.01212 | 0.04970 |

### Current Sleepy development baseline

Three independently initialized rank-8 Sleepy adapters completed 64 updates each on the same frozen two-pair cache. The mean across training seeds was +0.02754 log active seconds. The sample standard deviation was 0.01140, giving an adoption margin of 0.01140 and a two-seed advancement margin of 0.00570. Each seed's baseline uses its own eligible, equal-word-count pairs. The strength columns use cases matched at all three strength levels. [Three-seed analysis](../receipts/A4/current-sleepy-screen.json)

| Training seed | Shifted baseline | Matched pairs | Zero / half / full pacing | Monotone |
|---:|---:|---:|---|---|
| 1 | +0.04057 | 14 | -0.00105 / +0.01183 / +0.04057 | Yes |
| 2 | +0.02264 | 13 | -0.00113 / +0.03050 / +0.02264 | No |
| 3 | +0.01942 | 15 | -0.00105 / +0.01842 / +0.01655 | No |

On seeds 1 and 2, mean paired gain over the shifted schedule was -0.01044 for half strength and -0.00193 for constant strength. Neither reached the advancement margin. The first two seeds split on strength ordering, so seed 3 also measured half strength. Full shifted strength was monotone on 1/3 training seeds. [Seed 3 waveform verification](../receipts/A4/off-variation-sleepy-s3.json)

### Whispered-delivery development screen

Two independent RAW64 adapters trained on the matched whispered targets. Each entry gives the signed mean proxy change from OFF and its equal-word-count pair count. The last column gives the mean absolute change between OFF render seeds. The per-arm analysis also compared each effect and its OFF variation using exactly the same cases. All tested profiles stayed within that variation at both training seeds. [Whispered comparison and case lists](../receipts/A4/current-whispered-screen.json)

| Training seed | Shifted | Half shifted | Constant | OFF variation |
|---:|---:|---:|---:|---:|
| 1 | -0.01129 (14) | +0.00101 (15) | -0.00560 (14) | 0.11669 (13) |
| 2 | +0.01094 (13) | -0.01353 (14) | +0.00336 (13) | 0.11669 (13) |

Against the shifted baseline, the two-seed mean paired gains were -0.00558 for half strength and -0.00094 for constant strength. Both fell below 0.005, half the minimum adoption margin. Independently, every tested profile's own ON−OFF change met the registered no-effect stop. No third whispered training seed was required, so its three-seed baseline SD is unmeasured. The 0.01140 SD above belongs to Sleepy. [Public decision scorer](https://github.com/HyperGAN/voxcpm2-particle-sliders/blob/9c1f932f6f4ad16205091ee5bbf99a10a8d2676c/research/goal-A4/score/whisper_screen.py)

## Recommended recipe

On the two measured development voices, **nothing beat the default**. No tested profile produced a pacing or whispered-delivery effect beyond its matched OFF-render variation. The screen ended after Stage 2. Retain the existing setting for the historical Sleepy RAW64 replay. Pass `[0.75]*6 + [0.80]*6 + [0.70]*6 + [0.75]` to `eos_patch_schedule`. The final value repeats to native EOS. [Original replay setting](https://github.com/HyperGAN/voxcpm2-particle-sliders/blob/c117ec870f1b9d4faa06c22b6be6d59483ce977c/docs/sleepy-raw64-shifted-six-native-eos.json)

## Native receipts

Clean checkouts reproduced the 20 checkpoint checks, 24 development arm receipts and both selection decisions from the saved outputs. [Clean re-audit](../receipts/A4/final-clean-audit.json)

The first table reports development measurements on the historical seed-7 RAW64. Each mean gives four utterances equal weight. All 16 WAVs, native sidecars, archived independent ASR firsts, adapter and cache passed SHA-256 verification. The shared OFF mean WER was 0. The WavLM column gives matched ON/OFF cosine for the four historical utterances. The separate eight-utterance, two-voice development run completed all 48 planned WAVs. [A4-native-s0-vox-voices-cuda](../receipts/A4/native-s0-vox-voices-cuda-s7.json) [A4-native-s0-vox-retained-raw64-timing](../receipts/A4/retained-s0-vox-raw64.json)

| Split | Patch profile | Mean pacing gain | Speech integrity | Mean WER | Mean speaker cosine |
|---|---|---:|---|---:|---:|
| Development | Constant 0.75 | +0.024655 | 4/4 | 0 | 0.97836 |
| Development | Shifted early | +0.030016 | 4/4 | 0.020833 | 0.97937 |
| Development | Shifted late | +0.029391 | 4/4 | 0 | 0.98099 |
| Development | Half shifted early | +0.038075 | 4/4 | 0 | 0.98540 |
| Development | Zero on every patch | 0 | 4/4 | 0 | 1.00000 |
| Development | Second OFF render seed | +0.073263 | 4/4 | 0.020833 | 0.95762 |
| Development | Whispered teacher with slider OFF | +0.072586 | 4/4 | 0.041667 | 0.93858 |

The same-seed whispered teacher decreased average speaker cosine by 0.01904 relative to the second-seed OFF comparison. All four teacher pairs exceeded the separately calibrated speaker line of 0.67452. Their minimum cosine was 0.93055. [A4-native-s0-vox-speaker](../receipts/A4/native-s0-vox-speaker-s7.json)

Two historical training seeds have RAW64 results on the same earlier development utterances at constant strength 1.0. Mean pacing gain was +0.01563 at seed 7 and zero at seed 11723, with identical OFF audio. The sample SD of 0.01105 describes those two unit-strength results. The current three-seed shifted baseline has a separately measured SD of 0.01140. [A4-native-s0-vox-retained-unit64-two-seeds](../receipts/A4/retained-s0-vox-unit64-two-seeds.json)

On the registered **two-voice development panel**, OFF passed on 15 of 16 cases. The bundled speaker on utterance 7 missed the integrity threshold and was excluded across all arms. The shifted profile preserved integrity on the 15 eligible cases and had mean pacing change −0.00630, mean WER 0.07771 versus 0.09104 for OFF, and mean speaker cosine 0.98662 (minimum 0.94594). All 15 cosines exceeded the calibrated line. Changing only the OFF render seed yielded mean pacing −0.00021 over 13 equal-word-count pairs, with mean absolute change 0.07410. The old four-utterance pacing gain did not repeat on this broader development panel. This is one training seed. [A4-native-s0-vox-development-score](../receipts/A4/native-s0-vox-development-score-s7.json)

Shifted early beat constant on two utterances, tied on one and fell on one. Its +0.005361 aggregate advantage is smaller than the minimum +0.01 required by A4. Its WER increase over constant also exceeds 0.02 absolute. Stage 2 compares candidates to shifted early. None of these rows qualifies a replacement. The legacy two-prompt clock/window panel excluded the clock across all arms because OFF missed the transcript threshold. The surviving window case tied across the three profiles.

The initial current-pin training attempt stopped at the 47 GiB host-memory floor before its first update. With the 62 GiB host entry restored, the next attempt completed FULL1 and RAW1 at 11,552 MiB peak GPU use. Its exact continuation supplied Sleepy seed 1. [Stopped probe](../receipts/A4/native-s0-vox-current-one-update-r1.json) · [Verified update 1](../receipts/A4/native-s0-vox-current-one-update-r2.json)

### Current training quarters

Each development quarter uses two fixed text/speaker pairs. Both receive OFF and shifted ON at render seed 431. Pacing uses matches with equal transcript word counts. Training and inference use raw weights, with each quarter export verified against its FULL checkpoint. Speaker similarity is measured on the full development panel at update 64.

| Seed | Update | Integrity | Paired pacing | ON WER | Peak training GPU / host RSS | RAW SHA-256 | Receipt |
|---:|---:|---:|---:|---:|---|---|---|
| 1 | 16 | 4/4 | +0.01734 | 0.09091 | 11,386 MiB / 11.02 GiB | `19cd71a88976` | [Quarter 16](../receipts/A4/native-s0-vox-current-s1-q16.json) |
| 1 | 32 | 4/4 | +0.01734 | 0.04545 | 11,386 MiB / 10.23 GiB | `966643ace50a` | [Quarter 32](../receipts/A4/native-s0-vox-current-s1-q32.json) |
| 1 | 48 | 4/4 | +0.02453 | 0.04545 | 11,388 MiB / 10.46 GiB | `6a4da168470a` | [Quarter 48](../receipts/A4/native-s0-vox-current-s1-q48.json) |
| 1 | 64 | 4/4 | +0.07890 | 0.04545 | 11,388 MiB / 10.58 GiB | `3448cc189e3c` | [Quarter 64](../receipts/A4/native-s0-vox-current-s1-q64.json) |
| 2 | 16 | 4/4 | +0.01734 | 0.09091 | 11,386 MiB / 10.63 GiB | `9809eca8449c` | [Quarter 16](../receipts/A4/native-s0-vox-current-s2-q16.json) |
| 2 | 32 | 4/4 | +0.01734 | 0.04545 | 11,386 MiB / 10.96 GiB | `ce96fe00ac34` | [Quarter 32](../receipts/A4/native-s0-vox-current-s2-q32.json) |
| 2 | 48 | 4/4 | +0.07890 | 0.09091 | 11,386 MiB / 10.50 GiB | `83a876f73e67` | [Quarter 48](../receipts/A4/native-s0-vox-current-s2-q48.json) |
| 2 | 64 | 4/4 | +0.08213 | 0.09091 | 11,386 MiB / 10.26 GiB | `0d9004fc3948` | [Quarter 64](../receipts/A4/native-s0-vox-current-s2-q64.json) |
| 3 | 16 | 4/4 | +0.02095 | 0.09091 | 11,386 MiB / 10.91 GiB | `58710b4cdc0b` | [Quarter 16](../receipts/A4/native-s0-vox-current-s3-q16.json) |
| 3 | 32 | 4/4 | +0.01756 | 0.09091 | 11,386 MiB / 10.82 GiB | `12406d0adc04` | [Quarter 32](../receipts/A4/native-s0-vox-current-s3-q32.json) |
| 3 | 48 | 4/4 | +0.01756 | 0.09091 | 11,388 MiB / 10.76 GiB | `fb53348b780e` | [Quarter 48](../receipts/A4/native-s0-vox-current-s3-q48.json) |
| 3 | 64 | 4/4 | -0.01403 | 0.09091 | 11,388 MiB / 10.05 GiB | `0129bb5537a8` | [Quarter 64](../receipts/A4/native-s0-vox-current-s3-q64.json) |

### Current RAW64 development

Each trained RAW uses the same 16 development cases. Mean pacing is the signed change from OFF over eligible, equal-word-count pairs. Integrity, WER and speaker cosine use the common baseline-eligible cases.

| Seed | Arm | Mean pacing | Matched pairs | Integrity | WER | Speaker cosine | Receipt |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | early | +0.04057 | 14 | 15/15 | 0.09165 | 0.97883 | [Evidence](../receipts/A4/native-s2-vox-sleepy-early-s1.json) |
| 1 | half | +0.01183 | 14 | 15/15 | 0.09104 | 0.98170 | [Evidence](../receipts/A4/native-s2-vox-sleepy-half-s1.json) |
| 1 | constant | +0.03494 | 14 | 14/15 | 0.09226 | 0.97889 | [Evidence](../receipts/A4/native-s2-vox-sleepy-constant-s1.json) |
| 1 | zero | -0.00098 | 15 | 15/15 | 0.09104 | 0.99954 | [Evidence](../receipts/A4/native-s2-vox-sleepy-zero-s1.json) |
| 1 | second-off | +0.00044 | 13 | 14/15 | 0.08559 | 0.96106 | [Evidence](../receipts/A4/native-s2-vox-sleepy-second-off-s1.json) |
| 2 | early | +0.02264 | 13 | 14/15 | 0.07044 | 0.98449 | [Evidence](../receipts/A4/native-s2-vox-sleepy-early-s2.json) |
| 2 | half | +0.02285 | 15 | 15/15 | 0.06498 | 0.97842 | [Evidence](../receipts/A4/native-s2-vox-sleepy-half-s2.json) |
| 2 | constant | +0.02441 | 13 | 14/15 | 0.06438 | 0.98578 | [Evidence](../receipts/A4/native-s2-vox-sleepy-constant-s2.json) |
| 2 | zero | -0.00098 | 15 | 15/15 | 0.09104 | 0.99954 | [Evidence](../receipts/A4/native-s2-vox-sleepy-zero-s2.json) |
| 2 | second-off | +0.00044 | 13 | 14/15 | 0.08559 | 0.96106 | [Evidence](../receipts/A4/native-s2-vox-sleepy-second-off-s2.json) |
| 3 | early | +0.01942 | 15 | 15/15 | 0.07771 | 0.98418 | [Evidence](../receipts/A4/native-s2-vox-sleepy-early-s3.json) |
| 3 | half | +0.01842 | 14 | 15/15 | 0.09771 | 0.99032 | [Evidence](../receipts/A4/native-s2-vox-sleepy-half-s3.json) |
| 3 | zero | -0.00098 | 15 | 15/15 | 0.09104 | 0.99954 | [Evidence](../receipts/A4/native-s2-vox-sleepy-zero-s3.json) |
| 3 | second-off | +0.00044 | 13 | 14/15 | 0.08559 | 0.96106 | [Evidence](../receipts/A4/native-s2-vox-sleepy-second-off-s3.json) |

### Whispered delivery training quarters

Two host-memory stops interrupted seed 1 between its update-32 and update-48 checks. The first attempt sealed FULL43, and its continuation sealed FULL44 before the second stop. Each retry preserved the interrupted claim, authenticated the model and all 873 optimizer-state counts, and resumed from the last saved FULL. Updates 45–48 completed in the third attempt. [FULL43 and first guard](../receipts/A4/native-s2-vox-whispered-host-stop-s1-43.json) · [FULL44 and second guard](../receipts/A4/native-s2-vox-whispered-host-stop-s1-44.json)

Both fixed development sentinels receive OFF and shifted ON. The delivery proxy is one minus median normalized periodicity over active speech frames.

| Seed | Update | Integrity | Paired whisper proxy | ON WER | Peak training GPU / host RSS | RAW SHA-256 | Receipt |
|---:|---:|---:|---:|---:|---|---|---|
| 1 | 16 | 4/4 | -0.00596 | 0.04545 | 11,388 MiB / 10.53 GiB | `94348ab6446c` | [Quarter 16](../receipts/A4/native-s0-vox-whispered-s1-q16.json) |
| 1 | 32 | 4/4 | +0.00559 | 0.09091 | 11,388 MiB / 10.87 GiB | `3e6db0d9546e` | [Quarter 32](../receipts/A4/native-s0-vox-whispered-s1-q32.json) |
| 1 | 48 | 4/4 | +0.00295 | 0.09091 | 11,388 MiB / 10.12 GiB | `b935561eabaf` | [Quarter 48](../receipts/A4/native-s0-vox-whispered-s1-q48.json) |
| 1 | 64 | 4/4 | -0.00905 | 0.09091 | 11,388 MiB / 10.47 GiB | `acc32789a22f` | [Quarter 64](../receipts/A4/native-s0-vox-whispered-s1-q64.json) |
| 2 | 16 | 4/4 | +0.01899 | 0.09091 | 11,388 MiB / 10.62 GiB | `c5d6f89a3816` | [Quarter 16](../receipts/A4/native-s0-vox-whispered-s2-q16.json) |
| 2 | 32 | 4/4 | -0.02570 | 0.09091 | 11,388 MiB / 10.39 GiB | `5bf31a16e310` | [Quarter 32](../receipts/A4/native-s0-vox-whispered-s2-q32.json) |
| 2 | 48 | 4/4 | -0.02226 | 0.09091 | 11,388 MiB / 10.23 GiB | `93c3effaa568` | [Quarter 48](../receipts/A4/native-s0-vox-whispered-s2-q48.json) |
| 2 | 64 | 4/4 | +0.04868 | 0.09091 | 11,388 MiB / 10.07 GiB | `87225fbb2f36` | [Quarter 64](../receipts/A4/native-s0-vox-whispered-s2-q64.json) |

### Whispered delivery RAW64 development

Each trained RAW uses the same 16 development cases. Mean whisper proxy is the signed change from OFF over eligible, equal-word-count pairs. Integrity, WER and speaker cosine use the common baseline-eligible cases.

| Seed | Arm | Mean whisper proxy | Matched pairs | Integrity | WER | Speaker cosine | Receipt |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | early | -0.01129 | 14 | 15/15 | 0.09710 | 0.98258 | [Evidence](../receipts/A4/native-s2-vox-whispered-early-s1.json) |
| 1 | half | +0.00101 | 15 | 15/15 | 0.09104 | 0.99301 | [Evidence](../receipts/A4/native-s2-vox-whispered-half-s1.json) |
| 1 | constant | -0.00560 | 14 | 15/15 | 0.09710 | 0.98456 | [Evidence](../receipts/A4/native-s2-vox-whispered-constant-s1.json) |
| 1 | zero | -0.00001 | 15 | 15/15 | 0.09104 | 0.99954 | [Evidence](../receipts/A4/native-s2-vox-whispered-zero-s1.json) |
| 1 | second-off | +0.06700 | 13 | 14/15 | 0.08559 | 0.96106 | [Evidence](../receipts/A4/native-s2-vox-whispered-second-off-s1.json) |
| 2 | early | +0.01094 | 13 | 13/15 | 0.11650 | 0.97967 | [Evidence](../receipts/A4/native-s2-vox-whispered-early-s2.json) |
| 2 | half | -0.01353 | 14 | 14/15 | 0.11044 | 0.98075 | [Evidence](../receipts/A4/native-s2-vox-whispered-half-s2.json) |
| 2 | constant | +0.00336 | 13 | 13/15 | 0.11650 | 0.97786 | [Evidence](../receipts/A4/native-s2-vox-whispered-constant-s2.json) |
| 2 | zero | -0.00001 | 15 | 15/15 | 0.09104 | 0.99954 | [Evidence](../receipts/A4/native-s2-vox-whispered-zero-s2.json) |
| 2 | second-off | +0.06700 | 13 | 14/15 | 0.08559 | 0.96106 | [Evidence](../receipts/A4/native-s2-vox-whispered-second-off-s2.json) |

### Listening

The frozen protocol requires 24 randomized comparisons, balanced by side, with at least 10 correct choices among the 12 trials on each side. The development stop left the held-out utterances and voices untouched. Listener preference and naturalness remain unmeasured.

## Interaction check

No candidate advanced to the factorial or held-out comparison. Component and interaction gains on held-out speech remain unmeasured.

verdict: n/a (no winner)

## OFF and strength

On current RAW64 at seed 1, all-zero gains reproduced 15 of 16 OFF waveforms sample for sample. The bundled voice on utterance 1 had the same 21 patches and unchanged WER. Its waveform RMSE against its matched OFF was 0.06608, compared with 0.09881 between the two OFF seeds. All 16 zero-strength results were within their own matched OFF-to-OFF RMSE. Over 14 common equal-word-count cases, mean pacing was non-decreasing at zero, half and full shifted strength. [Current OFF waveform measurements](../receipts/A4/off-waveform-sleepy-s1.json)

The mismatching OFF was reused from the update-64 check. It was the first generation after opening the model, and the same first-call PCM recurred at updates 16, 32, 48 and 64. The new scheduled-zero clip was the second generation in its session and exactly matched the earlier unscheduled OFF for that utterance and speaker, generated eighth in its session. Across the full panel, current scheduled zero matched all 16 earlier unscheduled OFF streams. The two current calls used the same RAW, text, reference, seed 431, native implementation and 21 patches. The saved outputs establish a difference by execution context. The internal cause remains unmeasured. [Generation order and PCM hashes](../receipts/A4/off-execution-order-sleepy-s1.json)

Seed 2 repeated the same waveform result. Fifteen zero-strength streams matched their current OFF, and all sixteen matched the earlier unscheduled OFF. The one current difference again occurred on the bundled voice's first utterance and lay within that utterance's OFF-seed waveform variation. On 13 common clips, mean pacing changes at zero, half and full strength were −0.00113, +0.03050 and +0.02264. Half exceeded full, so the first two training seeds give opposite monotonicity outcomes. [Seed 2 waveforms and execution order](../receipts/A4/off-variation-sleepy-s2.json)

On whispered-delivery seed 1, changing the training target preserved all 32 development OFF streams from the Sleepy comparison. Fifteen scheduled-zero clips reproduced their current OFF exactly, and all 16 stayed within matched OFF-seed waveform variation. At zero, half and full shifted strength, mean proxy changes on the 14 common pairs were −0.00001, +0.00054 and −0.01129. [Whispered seed 1 waveform comparison](../receipts/A4/off-variation-whispered-s1.json)

The original per-patch sidecars bind the two shifted schedules and constant to the same RAW. On the four development utterances, a new all-zero schedule reproduced every sample in the archived native OFF streams. The WAV containers differ only in the four-byte PEAK timestamp field. Sixteen fresh outputs reached native EOS, including the all-zero schedule, second-seed OFF, half strength and whispered stock-voice controls. [A4-native-s0-vox-controls](../receipts/A4/native-s0-vox-controls-s7.json) At zero, half and full strength the mean pacing changes were 0, +0.03808 and +0.03002. The aggregate ordering therefore failed the monotonicity check for this one trained RAW. The original full-strength effect also fell inside the observed absolute OFF seed variation. The whispered teacher increased the periodicity-based proxy on all four development utterances, with mean +0.17929 and mean WER increase +0.04167. Its instruction names the delivery, and its same-seed controls hold the speaker reference and words fixed. These are teacher measurements. [ASR, WAV hashes and per-case scores](../receipts/A4/native-s0-vox-asr-s7.json)

All five independently trained Sleepy and whispered adapters reproduced the same 32 OFF PCM streams across both render seeds. The repeated outputs share one render-variation measurement per metric. [Whispered seed 2 OFF comparison](../receipts/A4/off-variation-whispered-s2.json)

## Secondary and transfer

Sophon requires its 32/32 physical placement and a live execution owner. Its captured RAW32 laughter comparison used a single utterance and an unqualified trait observer. At an actual A4 admission under ordered leases on both cards, free memory was 46,563 and 39,909 MiB. The mandatory weights alone require at least 34,915 and 35,959 MiB. Keeping the live free floor of 5,120 MiB left GPU1 short by 1,170 MiB before any workspace or KV cache. Sophon was infeasible in this window. No waveform was generated. VoxCPM2 whispered delivery supplied the alternate development concept. The development screen yielded no winner for a Stage 4 transfer comparison. Two native training rows fix the utterance, noise seed and bundled speaker within each neutral/whisper pair. The positive instruction is ‘whispered, breathy voice’. [Matched teacher registration](https://github.com/HyperGAN/voxcpm2-particle-sliders/blob/a5e2d9a3e8a3f4c2c05ed2b646fe6215d5f8e07e/research/goal-A4/panels/whisper-targets.json) [A4-native-s0-sophon-twogpu](../receipts/A4/native-s0-sophon-twogpu.json)

The captured caches confirm the intended pairing. For both training sentences, the Sleepy and whispered cohorts used identical noise tensors, neutral prefixes, neutral 30,720-sample waveforms and frozen conditions. Their positive targets had different waveform bytes. The two whispered pairs used the same speaker reference as their respective neutral examples. [Matched native teacher hashes](../receipts/A4/whispered-frozen-teachers.json)

## Tried and rejected

The closing source review found 91 admissible speech or general entries across the research branches. The reviewed merge, strength and layer rules contained no adopted rule for the speech recommendation. The frozen candidate registration and its later source review remain available for comparison. [Source review](../receipts/A4/final-layer1-screen.json)

Five-seed CPU screens reproduced the synthetic strength frontier and target-deflation results. The strength toy missed an unmeasured protected direction. The target toy evaluated removing a prescribed nuisance direction from a synthetic teacher. Neither treatment has qualified on held-out speech. [Toy measurements](../receipts/A4/s1-promoted-toys.json)

The archived constant and reversed schedules fell below the shifted reference on the four-utterance mean. The native cached-prefix CFP and CLABS gates had negative signed pacing gain against OFF in their own four-utterance study. Fitted S-PSR editing at RAW strength zero is outside A4's trained-slider route. [Product comparison](https://github.com/HyperGAN/voxcpm2-particle-sliders/blob/c117ec870f1b9d4faa06c22b6be6d59483ce977c/docs/sleepy-raw64-cached-prefix-heldout.json)

## Open questions

The development panel used one bundled voice and one independently designed synthetic voice. Speech on the two reserved voices, real-world generalization and perceptual naturalness remain unmeasured. The three designed voice references were frozen before the development screen. [Voice provenance](https://github.com/HyperGAN/voxcpm2-particle-sliders/blob/d1bfb837c741ca3645420d9f558412abc3af5a3c/research/goal-A4/panels/realized-speakers.json)

The original cause of the first-generation OFF discrepancy remains open. Every matched zero-strength waveform met the measured OFF-seed error bound. [Generation order and native hashes](../receipts/A4/off-execution-order-sleepy-s1.json)
