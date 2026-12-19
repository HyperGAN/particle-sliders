## Scope

Music3 Crisp Piano and whole-mix brightness. The development and held-out panels contain eight sung captions per concept each. Training seeds are 1, 2 and 3. YuE2 is the secondary transfer product. Fresh A3 training uses RAW weights and explicit `ema_decay=None`.

## Baseline

The documented Crisp Piano selection is cell6, G 1e-6, D 0.018000000000000002 and bank 0.029999999999999995, batch two and 32 updates on a 128-update horizon. Its original session used seed 7 and ParticleGAN 0.9.5. Music3 main pins core 0.15.2 and ParticleGAN 0.11.1. A change of cohort requires its own native measurements. [Released rate decision](https://github.com/HyperGAN/music3-particle-sliders/blob/c6b57616186cc4f9d324f264cd6ac79e482d86d6/LEARNING-RATES.md)

| Panel | Caption | Render seed | Piano gain, constant 1 minus OFF |
| --- | --- | ---: | ---: |
| Historical development | dev0 | 27101 | +0.279365 |
| Historical development | dev0 | 27103 | +0.065866 |
| Historical development | dev1 | 27101 | −0.017876 |
| Historical development | dev1 | 27103 | +0.030124 |

The equal-case mean is **+0.08936980775216061**. The instrument separates a piano estimate with HTDemucs 6-source and measures each local 20%–90% attack rise. Leakage from other instruments can move this score. The four cases share one trained adapter. Fresh training-seed results are listed below. Applied to these same piano clips, the preregistered whole-mix brightness proxy changed by −0.036884, −0.017650, −0.002295 and +0.219081, respectively. The +0.040563 average is driven by the fourth case. This quantifies brightness spillover from Crisp Piano on the old panel. [Diagnostic receipt](../receipts/A3/retained-brightness.json)

### Current default development panels

| Concept | Training seed | Mean OFF | Mean ON | Mean gain | LM pass | Exact waveform OFF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Crisp Piano | [1](../receipts/A3/native-s0-music3-piano-s1-development.json) | 0.656042 | 0.666437 | +0.010394 | 2/8 | 8/8 |
| Crisp Piano | [2](../receipts/A3/native-s0-music3-piano-s2-development.json) | 0.656042 | 0.831881 | +0.175839 | 2/8 | 8/8 |
| Crisp Piano | [3](../receipts/A3/native-s0-music3-piano-s3-development.json) | 0.656042 | 0.900579 | +0.244536 | 0/8 | 8/8 |
| Whole-mix brightness | [1](../receipts/A3/native-s0-music3-brightness-s1-development.json) | 0.036834 | 0.052940 | +0.016106 | 1/8 | 8/8 |
| Whole-mix brightness | [2](../receipts/A3/native-s0-music3-brightness-s2-development.json) | 0.036834 | 0.028503 | -0.008331 | 3/8 | 8/8 |
| Whole-mix brightness | [3](../receipts/A3/native-s0-music3-brightness-s3-development.json) | 0.036834 | 0.031444 | -0.005389 | 0/8 | 8/8 |

Across the three training seeds, the mean gain was +0.143590 for piano (sample SD 0.120356) and +0.000795 for brightness (sample SD 0.013341). That brightness gain is 0.080 percentage points of total spectral power. Of 48 baseline comparisons across 16 distinct captions, eight passed the frozen checks. All 48 attached-zero waveforms and MP3s matched the detached originals exactly.

## Recommended recipe

For the tested Music3 strength settings, **nothing beat the default**. Keep the existing cell6 recipe and stock constant strength 1. On both first-stage training seeds, the best qualifying setting improved over the same-RAW default by 0.000000 for each concept. The required improvements were +0.060178 for Crisp Piano and +0.010000 for brightness. No setting advanced to the factorial or held-out stages. Neither third-seed baseline had an eligible caption for a paired comparison. [Piano decision](../receipts/A3/development-strength-piano.json) · [Brightness decision](../receipts/A3/development-strength-brightness.json)

## Native receipts

| Panel | Arm | Training seed | Strength | Finished proxy | LM veto |
| --- | --- | ---: | --- | --- | --- |
| Historical development | A3-native-retained-music3-cell6 | 7 | constant 0, 1 | +0.089370 | Unmeasured |
| A3 development | Crisp Piano current default | 1 | constant 0, 1 | +0.010394 | 2/8 pass |
| A3 development | Crisp Piano current default | 2 | constant 0, 1 | +0.175839 | 2/8 pass |
| A3 development | Crisp Piano current default | 3 | constant 0, 1 | +0.244536 | 0/8 pass |
| A3 development | Whole-mix brightness current default | 1 | constant 0, 1 | +0.016106 | 1/8 pass |
| A3 development | Whole-mix brightness current default | 2 | constant 0, 1 | -0.008331 | 3/8 pass |
| A3 development | Whole-mix brightness current default | 3 | constant 0, 1 | -0.005389 | 0/8 pass |
| A3 development | A3-native-s2-music3-piano-strength | 1, 2 | positive stock grid and nominal-half timing | 0 gain over default on each seed | All tested alternatives vetoed |
| A3 development | A3-native-s2-music3-brightness-strength | 1, 2 | positive stock grid and nominal-half timing | 0 gain over default on each seed | All tested alternatives vetoed |
| A3 held-out | New recipe vs default | No survivor | — | Unmeasured | Unmeasured |

Selected historical RAW SHA-256 `c5dfba5b751a3047c9dac8156408c6df5d41e353889eea40d108738f377da00e`. A clean replay through the pinned separator and descriptor returned exactly 0.6034013605442177 on the first historical OFF WAV. [Instrument replay](../receipts/A3/piano-instrument-replay.json)

The original teacher tensor fingerprint is `2855fa3cb16bd6e507a5df5c1c84f8eae2537d136f685373828e64a75767bd6d`. The [retained audit](../receipts/A3/retained-piano.json) binds every selected OFF and ON waveform and all eight rate means. The frozen LM scorer skipped all four historical ladders for missing matched positive-caption reference clips. It exited zero and wrote zero verdicts. [LM coverage](../receipts/A3/retained-lm.json)

The current GPU0 collector completed both registered piano training rows. Each contains a neutral and a target hidden response with 4,096 values. A host-floor stop interrupted cache finalization. Recovery verified every pretrained parameter and sealed the rows in a cache accepted by the product’s restricted reader. Seed 1 completed 32/32 updates. The [training receipt](../receipts/A3/native-s0-music3-piano-s1-training.json) identifies RAW32 and every quarter checkpoint. [Collection receipt](../receipts/A3/native-s0-music3-piano-s1-attempt5.json)

The separate whole-mix brightness teacher cache contains both registered training-only caption pairs. Each neutral and positive response has 4,096 FP32 values. The restricted loader reproduced all four tensors exactly from the sealed cache. [Brightness teacher evidence](../receipts/A3/native-s0-music3-brightness-cache.json)

### Trained RAW32 adapters

All six registered baselines completed 32 updates. The released loader matched the scoped owner at hidden-response strengths 0, 0.5 and 1. The linked receipts identify the complete checkpoints, frozen cache and released adapter.

| Concept | Training seed | RAW32 SHA-256 | Evidence |
| --- | ---: | --- | --- |
| Piano | 1 | `5c049ded7f9d767e1537152cb7847d54eee76a0a247be34f19275ba972ce0b7d` | [Native checks](../receipts/A3/native-s0-music3-piano-s1-export.json) |
| Piano | 2 | `427abdc3f5333a1edaa0176e6f6a3aace91795bf041d2617c472f3f21b0ba1d3` | [Native checks](../receipts/A3/native-s0-music3-piano-s2-training-export.json) |
| Piano | 3 | `8363aa6c016331b6679c67712e5fa155155466850e3d58a825f7b6fc05e962bf` | [Native checks](../receipts/A3/native-s0-music3-piano-s3-training-export.json) |
| Brightness | 1 | `20b4f6f4bd6a06418ba7fe69a43388606b4eb350112e47ce150bd187651bad21` | [Native checks](../receipts/A3/native-s0-music3-brightness-s1-training-export.json) |
| Brightness | 2 | `02c39db679fb2f162acdd3849606adf3ae40ce74968535164802e57bbb45e904` | [Native checks](../receipts/A3/native-s0-music3-brightness-s2-training-export.json) |
| Brightness | 3 | `076e49534c84eb0d2d2ef40abee62fc15c1bd00eecf0e189beeabacbc0299a1c` | [Native checks](../receipts/A3/native-s0-music3-brightness-s3-training-export.json) |

On the first new caption, the separated-piano score rose from 0.837868 to 0.941383. Both clips contained 440,832 stereo frames at 44.1 kHz. The attached-zero WAV and MP3 exactly matched the independently rendered detached base. Whisper recovered zero requested lyric words at OFF, ON and the positive-caption reference. The frozen scorer failed lyric hold and same-song continuity. This case stays in baseline reporting and is ineligible for candidate comparisons. [Four-render case receipt](../receipts/A3/native-s0-music3-piano-s1-dev1.json)

Across the eight piano seed-1 captions, the proxy increased on three, decreased on three and gave zero gain on two. The second caption lost all requested words at strength 1 after full lyric recall on the detached reference and at OFF. The sixth improved lyric recall but failed same-song continuity. The third and eighth captions passed the complete frozen check, with gains of +0.073167 and 0.000000. The other six remain in the baseline mean and are excluded from candidate comparisons. All cases requested 10 seconds. The native sampler ended earlier on two captions. On the third, OFF and ON ran for 3.796 and 3.750 seconds. On the sixth, they ran for 6.792 and 7.872 seconds. The descriptor measured each complete decoded waveform. The remaining six pairs ran for 9.996 seconds. All eight attached-zero WAVs and MP3s exactly matched their independently rendered detached bases. [Per-caption results](../receipts/A3/native-s0-music3-piano-s1-development.json)

Piano seed 2 gained +0.175839 across all eight captions. The two largest gains, +0.862812 and +0.557672, both failed the lyric check. The second and sixth captions passed, with gains of −0.063767 and +0.023803. Their mean was −0.019982. All eight attached-zero waveforms again matched the detached originals. [Seed 2 development evidence](../receipts/A3/native-s0-music3-piano-s2-development.json)

Piano seed 3 had the largest eight-caption gain, +0.244536. Every caption failed the frozen lyric or same-song check. Across the three training seeds, four of 24 ladders qualified for candidate comparisons, and every zero-strength waveform matched its detached original. The eligible captions differed between seeds 1 and 2. Seed 3 has no eligible caption on which to measure a paired improvement. [Seed 3 development evidence](../receipts/A3/native-s0-music3-piano-s3-development.json)

For whole-mix brightness seed 1, the high-frequency power fraction rose from 3.68% to 5.29% on average. The only two captions that became brighter both failed the lyric and same-song checks. The third caption was the only one to pass and became 0.99 percentage points less bright. Each attached-zero WAV and MP3 matched its detached original. [Brightness seed 1 evidence](../receipts/A3/native-s0-music3-brightness-s1-development.json)

On brightness seed 2 the high-frequency power fraction fell from 3.68% to 2.85% across all eight captions. Three passed the frozen checks. Their changes were +3.89, +0.31 and −6.80 percentage points. All eight OFF waveforms matched their detached originals. [Brightness seed 2 evidence](../receipts/A3/native-s0-music3-brightness-s2-development.json)

Brightness seed 3 averaged −0.005389, and all eight captions failed the frozen checks. As with piano, seed 3 has no eligible brightness comparison. The observed two-seed advancement thresholds are +0.060178 for piano and +0.010000 for brightness. [Brightness seed 3 evidence](../receipts/A3/native-s0-music3-brightness-s3-development.json)

### Listening

No candidate qualified for listening. There were zero direction trials, zero damage assessments and zero recipe-preference trials. The registered thresholds were 10/12 direction choices in each presentation order, at most one more damage flag than the baseline, and 15/20 recipe preferences.

## Interaction check

verdict: n/a (no winner)

Both first-stage strength searches stopped at zero gain over default. The factorial had no surviving component to combine.

## OFF and strength

Historical development used matched constant 0 and 1. One shared OFF WAV per case is present. A detached-base repeat, a half-strength rung and a timed schedule on this cell6 RAW remain unmeasured. ARM-to-ARM reuse of the same OFF WAV gives no independent waveform-equality test. On a separate historical RAW64 cohort the equal-dose constant/early/late comparison remains incomplete. Its archived constant-1 score uses a different bank and is excluded from the RAW32 result.

On current piano seed 1, the first caption to pass the baseline veto was piano-dev-3. Its independent detached repeat and scheduled zero both reproduced the original waveform exactly. Each registered lower stock constant failed the same-song check. Strength 0.5 also failed lyric hold. At 0.5, piano intensity exceeded the strength-1 value, so the 0, 0.5, 1 sequence was nonmonotone on this caption. Strength 1 passed both eligible captions and is the only positive stock setting left on this RAW.

| Seed 1, piano-dev-3 | Gain vs OFF | Frozen veto |
| --- | ---: | --- |
| Constant 0.25 | −0.213681 | FAIL |
| Constant 0.5 | +0.085639 | FAIL |
| Constant 0.75 | −0.064021 | FAIL |
| Constant 1 | +0.073167 | PASS |
| Zero-prefill, constant 0.5 on cached steps | +0.030763 | FAIL |
| Zero-prefill, alternating 1 and 0 on cached steps | −0.036584 | FAIL |

The cached-constant and alternating runs ended at different native steps. The applied strengths summed to 70.5 and 72.0 respectively, including a zero prefill. Both failed same-song continuity. A matched-dose schedule effect remains unmeasured on this caption. [Waveforms, checks and applied gains](../receipts/A3/native-s2-music3-strength-sentinel-s1.json)

On the second eligible caption, cached constant 0.5 produced +0.935147 and failed lyric hold. Alternating 1/0 produced 0.000000 and failed same-song continuity. The two runs applied total gains of 125 and 104. This exhausts the seed-1 eligible captions. Neither timed comparison delivered equal realized dose, and the frozen veto rejected every half-strength output on both captions. [Second caption and traces](../receipts/A3/native-s2-music3-strength-s1-dev8.json)

Piano seed 2 gave the same stock choice. All three lower settings failed same-song continuity on its first eligible caption. Both half-strength paths failed on both eligible captions. On the second and sixth captions the cached and alternating totals were 98.5 versus 125, and 69 versus 125, respectively. Across the four eligible piano comparisons from seeds 1 and 2, there was no equal-dose timing estimate. Constant strength 1 was the only qualifying positive setting on each RAW, giving zero gain over the default on both seeds. The two-seed advancement threshold was +0.060178. [Seed 2 strength evidence](../receipts/A3/native-s2-music3-piano-strength-s2.json)

On brightness seed 1, all three lower stock settings failed the frozen checks on the single eligible caption. This caption did provide an equal-dose timing comparison. With zero prefill, both paths applied 125 units across 250 cached predictions. The alternating schedule raised high-frequency power by 3.97 percentage points over OFF, while constant 0.5 lowered it by 1.35 points. The difference was +5.32 points at equal dose. Both outputs failed same-song continuity. Constant strength 1 remained the only qualifying stock setting. [Brightness seed 1 strength and applied gains](../receipts/A3/native-s2-music3-brightness-strength-s1.json)

On brightness seed 2 the first eligible caption ruled out all three lower stock strengths and both scheduled paths. That timing pair had unequal totals, 84.5 and 125. The next eligible caption supplied the registered equal-dose follow-up. Both paths applied 125 units over 250 cached predictions. Alternating minus cached-constant high-frequency power was +1.69 percentage points, and both failed same-song continuity. With the timing question measured and both paths already disqualified, the third eligible caption required no alternate render. [Brightness seed 2 strength and traces](../receipts/A3/native-s2-music3-brightness-strength-s2.json)

In total, 12 lower-stock outputs and 14 half-strength outputs from seven timing pairs reached finished native audio. All 26 failed at least one frozen check. Two brightness pairs realized equal timing budgets. None of the four piano pairs did. On the first eligible caption of each of the four RAWs tested at intermediate strengths, the 0, 0.5, 1 proxy sequence was nonmonotone. Three-seed monotonicity on a qualifying alternative remains unmeasured. [Piano screen](../receipts/A3/development-strength-piano.json) · [Brightness screen](../receipts/A3/development-strength-brightness.json)

## Secondary and transfer

YuE2 main `b636ecd4fd909a7e0b06a77549706d21a7a5a3eb` also pins core 0.15.2 / PG0.11.1. Its published examples include Metal, Female and House, with a calculated 92 GiB full-length pipeline budget. I verified all 16 archived YuE2 FLACs across three rates and recomputed its historical four-case Crisp Piano comparison. Cell1 G1e-5 RAW64 led at +0.014078 on training seed 7. That session had weight EMA configured at 0.9 and exported RAW weights. It belongs to the historical comparison. The development screen produced no winner for a new YuE2 transfer. [YuE2 audit](../receipts/A3/retained-yue2.json) [YuE2 product](https://github.com/HyperGAN/yue2-particle-sliders/blob/b636ecd4fd909a7e0b06a77549706d21a7a5a3eb/README.md)

## Tried and rejected

The historical eight-rate bank contains 35 WAVs and one recorded native zero outcome. Keeping that outcome and every negative case reproduces cell6 in first place. The closest historical rate was cell5 at +0.053464. No new candidate was rejected by listening. The strength-search toy passed on five seeds and its sign-reversed control failed. Its held-out response is a linear fixture. The updated producer screen includes 101 music-relevant entries and 16 merge or strength rules. Four rules have solver evidence, seven have toy evidence, three remain candidates and two were rejected. The rejected strength rule has native GLIDE text evidence. No producer rule reached adoption for music. [Development screen](../receipts/A3/candidate-screen-development.json) [Earlier screen and controls](../receipts/A3/candidate-screen-refresh.json)

The legacy LM trainer's five retained sidecar verdicts do not measure the two prospective Music3 concepts.

### What reached native audio

The fresh one-factor tests changed **sampling strength on saved RAW32 adapters**. The stock sampler used constant strengths 0, 0.25, 0.5, 0.75 and 1. A separate timing test held prefill at zero and compared constant 0.5 on cached predictions with alternating 1 and 0. We recorded the actual length and sum of both traces before interpreting a timing difference. Every candidate used the same original decoder, caption, render seed and adapter as its comparator. A lower stock strength stopped on its first disqualifying caption. A passing setting required every baseline-eligible caption for that RAW.

The 101 upstream ledger entries were screened for admissibility and relevance. The index identifies each proposal, branch, revision and producer verdict. A final branch recheck found the same external entries and verdicts. [Candidate index](../receipts/A3/candidate-screen-development.json) · [Final branch and seat counts](../receipts/A3/candidate-screen-final.json)

| Upstream seats | Entries | A3 evidence and remaining scope |
| --- | ---: | --- |
| Collection, targets, architecture, LR and budget | 33 + 12 + 10 + 1 | The fresh runs used fixed teachers, target construction, rank-8 initialization, rates and update budget. Alternative training recipes remain unmeasured on these panels. The eight-rate historical audit used a different seed and ParticleGAN version. |
| Gate, judge, removal | 21 + 11 + 1 | The previously frozen lyric and same-song checks ran on finished audio. Alternative gates, judges and removal methods remain unmeasured. |
| Merge, export | 7 + 3 | All six single adapters passed loader equivalence. Comparative effects of rack merging or alternate exports remain unmeasured. |
| Strength | 2 | A strength-frontier toy was rerun on five CPU seeds. A YuE2 strength entry was screened and historical YuE2 audio was audited. The native Music3 measurements above test the product's stock and timed settings. Neither upstream proposal has a confirmed three-seed Music3 effect. |

Within each concept the strength arms reused the same frozen teacher cache, rank and adapted layers. Activation-dependent steering remains unmeasured. The registered search advances surviving settings to a factorial and sends a winner to held-out audio, blind listening and YuE2 transfer. The first two seeds must gain at least half the full development threshold on average, with neither seed more than the full threshold below its baseline. A missing eligible caption supplies no paired improvement. All three training seeds are required for adoption.

## Open questions

The sparse baseline certificate leaves a three-seed paired strength estimate unavailable. The two equal-dose brightness gains occurred on outputs that failed same-song continuity. Whether either timing effect carries through to an acceptable song or a listener preference remains open. Alternative training recipes listed above have no native comparison in this cohort. [Research journal](../journal/A3.md)
