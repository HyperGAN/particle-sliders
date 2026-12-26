# When should an image judge adapt?

Study 1 · 25 December 2026 · image editing · offline research

This records the comparison before fitting a challenger. The native reports and a preview of the public data have already been read. The native readings are retrospective. Keep the final public comparison out of model selection and disclose any changes here.

## Question

Given the source, requested change and two competing outputs, which output would a blinded reader prefer? Test two independent choices. First, should the evidence weights depend on the generator that made the image? Second, should the judge translate the request into specific visible evidence, likely false positives and permission to change particular features? Keep the reader model distinct from the generator being evaluated.

## Two separate experiments

- **Human edit preferences.** Use [EditReward-Bench](https://huggingface.co/datasets/TIGER-Lab/EditReward-Bench/tree/fb9aef9a4972d075e10f3dbedc9f967031da90c3) for joint instruction following and visual quality. Bind all seven shards by SHA-256. Recover 431 requests, 1,308 alternatives and 1,471 pairwise comparisons. Assign the same group to all requests connected by shared source bytes, output bytes or normalized instruction. Hash the group's minimum request ID with the fixed prefix `judge-v1/` and reserve remainder 0 modulo 3. Use the other groups for development with five inner folds. This is a split of a public benchmark for research. Its numbers are not official benchmark results.
- **Anima effect.** Bind all 336 ON images to 56 matched OFF images using the four existing blinded Anima confirmation audits. Compare the six half/full recipe outputs for each scene on the ordinal scale absent < partial < clear. The reference is one AI reader who saw dose order. The task is effect recognition only. Keep the existing Studio score as the control. Use four outer folds of four render seeds, with the same seed held out across all vibes. Search on the other three folds. Report out-of-fold scores and an additional leave-one-vibe-out stress test. These are diagnostics for Anima, with no claim of human validation.

## Search and scoring

Compare the unmodified reader with a fitted shared rule, generator-specific weights, prompt-specific evidence and both adaptations. The generic reader already sees the literal request. Generator variants differing only by seed share calibration. Permit feature interactions with generator, never a generator-only bonus. Report a same-generator slice. Anima has a single generator, so those arms collapse. Keep an unseen generator on shared weights.

Use local frozen image/text features, source preservation and visual-quality signals. Restrict prompt rewriting to the instruction and a frozen vocabulary. No reading notes, strength, edited image, recipe name or benchmark outcome enters the rewrite. Study fit uses pairwise ridge regression with equal weight per informative request. Hill-climb by adding or removing one feature family or changing regularization. Use grouped out-of-fold development agreement to accept a step. Record the path, candidate counts, controls and all unsuccessful variants. Choose the public-test challenger using development alone.

**Primary metric.** Average agreement on strictly ordered reference pairs within each request, then weight informative requests equally. A prediction tie earns half. Reference ties provide no direction. Report them, flat panels and missing cases. **Secondary measures** include the share of top choices in the reference's best set, sensitivity to swapping alternatives, sample counts and subgroup results. Give tied predictions the fraction of their tied set that is correct. Report the two datasets separately. Use 10,000 paired bootstrap resamples of source groups or native seeds for 95% intervals.

**Decision.** Compare the selected challenger against literal SigLIP2 on the reserved human requests. Require at least +2 percentage points, a positive lower paired bound, and no drop greater than 2 points in top-choice agreement to recommend further testing. Compare adaptations against the fitted shared rule separately. Treat those ablations and native results as exploratory. A research lead needs new, blinded, within-generator human labels on actual sliders before replacing a production reader. No new paid calls, image uploads or changes to training.

### Additional diagnostic declared after a development check

A smoke test of one native training fold found high agreement on strictly ordered pairs. Test a second decision on the same retrospective data. Can we predict whether the requested effect is **clear**, with partial and absent both counting as negative? Keep this separate from the ranking experiment. Compare the Studio cutoff of 0.75, a shared cutoff, and per-vibe cutoffs shrunk toward it. Choose thresholds on training seeds only by balanced accuracy, break ties toward 0.75, and select shrinkage from 0, 0.25, 0.5, 0.75 and 1 using inner folds. Report false accepts and missed clear edits alongside balanced accuracy. No production threshold changes.

### Exploratory follow-up after the threshold comparison

Threshold tuning recovered more of the 65 clear Anima edits but increased false accepts. Evaluate whether mapping evidence to a probability of clear can reduce both errors. Keep the same seed groups and AI reference, which have now been examined. Use nested cross-validation to select regularization by mean squared probability error (Brier score) and compare four logistic calibrators at probability 0.5. Use the Studio rating alone, rating with per-vibe slopes and bias, rating with frozen prompt evidence, and all three. Pool unfamiliar vibes back to the global model. Use no generator bonus or training metadata. Compare errors against the existing 0.75 rule. This follow-up cannot promote a judge.

### Sparse-vibe follow-up after inspecting per-vibe failures

The pooled accuracy gain from adding a vibe-specific intercept and slope hid zero recall on the four clear Prismatic outputs. Test two safeguards on this already-explored panel with the same model. First, require support from at least five distinct training scenes containing a clear edit and five containing a negative. Second, also require lower total error and no loss of balanced accuracy versus the control in that vibe's inner-fold predictions. Fall back to Studio at 0.75 otherwise. A new request with no calibration panel also falls back. Treat both as new hypotheses for a fresh test. Keep the failing result visible.

### Human diagnostic breakdown specified before the human search

Keep the single joint-preference comparison above as primary. The human benchmark also gives separate instruction-following and visual-quality scores. Check the same frozen joint winner against each dimension. Run the same search on development scores for each dimension separately and lock those two selections at the same time. Report their reserved results as secondary, including ties. Do not substitute a secondary result for the primary decision. Count score-order reversals by rescoring candidate rows in reverse order. This tests the scalar ranking code only. It cannot check the original human or AI readers for order bias.

### Cross-check after opening both studies

Can the public human preference rules rank unseen Anima outputs without using Studio or fitting on Anima? Apply all frozen rules from the overall and instruction-following searches to the same 56 native scenes. Use the human development split for fitting, the Anima generator as unseen and the request category returned by the original rubric. Compare with literal SigLIP2 and Studio. These are different reference questions and the native labels have been examined, so this is an exploratory transfer check only. Do not use it to change the locked selections.

### Wording check prompted by the transfer failure

The full Stained-glass sunlight instruction uses a space after its short name, while the three other Anima requests use a comma. Only the first missed the named target and foil in the frozen parser. On the 12 already examined sunlight scenes, retain the full literal request, original image features, original request category, fitted human rules and all labels. Substitute only the existing named target and foil. Compare the original and revised instruction and overall rankings with Studio, literal SigLIP2, and simple target and target-minus-foil similarities. Measure top choices and ordered-pair agreement. Do not change the original study, modify the wording in response to scores or promote the new parser from this diagnostic.
