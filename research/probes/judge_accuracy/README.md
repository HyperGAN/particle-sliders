# Judge accuracy probe

[Findings](../../../docs/research/judge-accuracy.md) · [Leaderboard roadmap](../../../docs/research/leaderboards.md) · [Study design and changes](PROTOCOL.md) · [Measurements and attribution](results/)

This is an offline research probe. It makes no provider calls and writes no product defaults. The public human comparison and the retrospective Anima AI comparison answer different questions. Keep their scores separate.

## Replay without images

Run from the repository root. The replay used Python 3.12.16, NumPy 2.4.6, Pillow 13.0.0 and pytest 9.2.0. NumPy is enough for the three study modes. Pillow is needed for preparing review packets and running the complete test suite.

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
probe=research.probes.judge_accuracy
data=research/probes/judge_accuracy/results
out=$(mktemp -d)
python -m "$probe.study" develop "$data/editreward.csv" "$out"
cmp "$data/selection.json" "$out/selection.json"
python -m "$probe.study" test "$data/editreward.csv" "$out" --lock "$data/selection.json"
python -m "$probe.study" native "$data/native.csv" "$out"
python -m "$probe.transfer" --audit "$out"
python -m "$probe.wording" "$out"
python -m pytest -q -p no:cacheprovider research/probes/judge_accuracy
```

The human test verifies the CSV digest and repeats development to check the [pre-test selection](https://github.com/HyperGAN/particle-sliders/commit/24e73ec35de08ec2bfdab7224e59f07089ac2097). Human development reads only folds 0–4. Fold −1 is excluded from every fit. The output directory receives predictions, summaries and complete search traces, including rejected candidates. The native command also runs a leave-one-vibe-out comparison, cutoff tuning and the exploratory probability checks. The transfer command fits only on human development rows. The wording command replaces just six text-derived values per sunlight edit using the pre-existing short name.

The human test has now been opened. Replays verify the calculations. Future designs need fresh confirmation cases. Keep new scenes, generator revisions and new vibes identifiable.

## What the search varies

- **Inputs.** Literal SigLIP2 text similarity change is always present. On Anima we also include the change in the archived Studio score. Optional evidence includes CLIP, change direction, source similarity, DINOv2 patch preservation, pixel and edge changes, image detail and generic quality contrasts. The prompt arms can also use a target description and a contrasting description of a likely mistake.
- **Fit.** Regress the sign of the reference difference on the difference in standardized evidence. Each informative request has total weight one. Separate shrinkage terms can adjust the feature weights by generator configuration and by request category, or by vibe within Anima. Unknown categories receive no local term. No score depends on recipe ID, strength or the order of the alternatives.
- **Search.** Start with a shared rule, then start each adaptation at its winning feature set. Consider every single-family addition or removal and each permitted change of penalty or interaction strength. Accept only improved cross-validated agreement, with top choice breaking ties. The exact grids and tie conventions are in [ranking.py](ranking.py) and [climb.py](climb.py).
- **Reference.** The public overall rating is the sum of instruction following and visual quality for all 1,308 edits. [panels.py](panels.py) and [evidence.py](evidence.py) check that ordering the sum reproduces every recorded comparison. For Anima, absent, partial and clear are ordinal levels. The separate clear decision uses the absolute Studio ON score. A calibration probability is meaningful only for its own question and dataset.
- **Limits.** The rubric is deterministic English text processing. The study used exact named anchors before a comma and otherwise retained the instruction through a generic rule. For example, the longer archived Stained-glass sunlight request used the lighting rule, while the standalone name below returns a specific window contrast. Allowed changes and protections are guidance for a future reader. The numeric search used text features and category interactions.

Inspect a proposed question card offline. The generator is context for grouping scores. The reviewer sees the original request without machine hints.

```sh
python -m research.probes.judge_accuracy.rubrics --generator anima --vibe "Stained-glass sunlight"
```

For an exploratory application to scalar inputs, use `python -m research.probes.judge_accuracy.transfer --score candidates.csv`. Include the `panel`, `item`, `model`, `kind` and feature columns in [the numeric input format](results/editreward.csv). Labels and Studio scores are unnecessary. Each returned score is for ordering alternatives within a request. The [transfer failure](../../../docs/research/judge-accuracy.md#the-anima-test) precludes using this as an Anima gate.

## Collect same-model votes

Use an approved local directory outside the checkout. Each manifest entry represents one source scene and one generator revision. Use a separate entry for every model and request. Give each judge a stable versioned name, use higher scores for preferred edits and freeze the scores before collecting votes. The full set of judges must match within each model and request. Supply static, metadata-free PNGs with paths relative to the JSON manifest. This example shows the schema with illustrative scores.

```json
[
  {
    "id": "scene-14-light",
    "group": "scene-14",
    "model": "generator@revision",
    "request": "Stained-glass sunlight",
    "source": "off.png",
    "edits": {
      "recipe-a": {"file": "a.png", "scores": {"studio-v1": 0.72, "rubric-v1": 0.88}},
      "recipe-b": {"file": "b.png", "scores": {"studio-v1": 0.81, "rubric-v1": 0.58}}
    }
  }
]
```

```sh
python -m research.probes.judge_accuracy.ballots prepare --manifest "$MANIFEST" \
  --salt panel-01 "$PRIVATE_DIR/panel-01"
python -m research.probes.judge_accuracy.ballots score "$PRIVATE_DIR/panel-01/key.json" \
  "$VOTE_A" "$VOTE_B" "$VOTE_C"
```

1. Set `MANIFEST` to the manifest path and `PRIVATE_DIR` to a private parent directory. The output must be new. The salt deterministically shuffles pairings and side assignment before voting. Use the same salt with `--reverse` and another output directory for a separate order audit.
2. The reviewer opens `review/index.html` from the **review folder only**. Keep the sibling `key.json` private. The folder contains the unmodified source and edit images and the literal requests. Handle it with the same access restrictions as the originals. No network access is required. The page can save and resume partial votes.
3. Use a different pseudonymous code for each independent reviewer. Set the vote variables to completed JSON files from the same packet. Score reversed packets separately. Require a strict majority for each decision. The report shows agreement on ordered votes and counts reference ties, disagreements, unreadable cases and tied predictions. The scorer rejects incomplete submissions and duplicate reviewer codes. Report the actual number of independent reviewers. This is a descriptive report by model, request, question and judge. It does not choose a deployment.
4. For the local Anima archive, substitute `--native "$CACHE" --pairs 3` for `--manifest "$MANIFEST"` after the native assembly below. This pairs the six edits per scene without replacement. The resulting 168 comparisons cover all 336 ON images. The scores come from Studio, literal matching, the two human selections and the two native held-out fits. This packet is for development. We have no new human votes from it.

## Rebuild scalar inputs

Rebuilding from pixels is optional. The public inputs are the seven [EditReward-Bench shards](https://huggingface.co/datasets/TIGER-Lab/EditReward-Bench/tree/fb9aef9a4972d075e10f3dbedc9f967031da90c3) under `2pair`, `3pair` and `4pair`. Set `EDITREWARD_ROOT` to their parent. [The digest list](editreward.sha256) binds every shard. Anima additionally needs the original private Studio jobs, matched inputs and render directories under `ANIMA_RUNS`. Those are unnecessary for the numeric replay.

Use a private scratch path for `CACHE`. The optional raw assembly used PyArrow 23.0.1 and the replay environment. The encoder environment used Python 3.12.16, PyTorch 2.13.0, torchvision 0.28.0, Transformers 5.15.0, tokenizers 0.22.2, Pillow 13.0.0 and NumPy 2.5.2. Point `ENCODER_PYTHON` to that interpreter and the three checkpoint variables to local directories matching [the recorded SHA-256 values](encoder-files.json). We verified the three weight files against their published snapshots. No code or weights are fetched by the probe.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
probe=research.probes.judge_accuracy
python -m "$probe.panels" editreward "$EDITREWARD_ROOT" "$CACHE"
# For native reproduction, use this line and set corpus=native below
# python -m "$probe.panels" native "$ANIMA_RUNS" "$CACHE"
corpus=editreward
for name in siglip clip dino
do
  case "$name" in
    siglip) weights=$SIGLIP ;;
    clip) weights=$CLIP ;;
    dino) weights=$DINO ;;
  esac
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$ENCODER_PYTHON" -m "$probe.encode" "$CACHE" "$corpus" "$name" "$weights"
  if [ "$name" != dino ]; then
    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 "$ENCODER_PYTHON" -m "$probe.text_features" "$CACHE" "$corpus" "$name" "$weights"
  fi
done
python -m "$probe.evidence" "$CACHE" "$corpus" "$CACHE/$corpus.csv"
```

The cache contains original bytes and text. Do not commit it. Raw floating-point readings can vary by library build or processor. A changed CSV must be tracked as a separate experiment. The fixed inputs in [results](results/) are the basis for the recorded study.

To regenerate the exploratory [sunlight wording comparison](../../../docs/research/judge-accuracy.md#does-a-more-specific-rubric-fix-sunlight), keep the native cache and add text features for the short name. The full literal request, reference ratings, fitted rules and image embeddings stay fixed.

```sh
printf '%s\n' '{"contrast":{"request":"Stained-glass sunlight"}}' > "$CACHE/wording.json"
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 "$ENCODER_PYTHON" -m "$probe.text_features" "$CACHE" wording siglip "$SIGLIP"
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 "$ENCODER_PYTHON" -m "$probe.text_features" "$CACHE" wording clip "$CLIP"
python -m "$probe.wording" "$CACHE" --cache "$CACHE"
```
