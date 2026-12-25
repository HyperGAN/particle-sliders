# Paired weight calibration

A research helper for the owner of a **single trained Joint2 adapter**. It reuses the native paired teacher states and edits the existing rank-16 output matrices for export. Ordinary inference uses exactly the same parameters, shapes, dial and forward code. There is no access to a sampler or a prompt at playback. No application has been patched.

The owner needs the training states, a frozen CUDA backbone with the original adapter attached and a differentiable prediction function. A downloaded file alone does not supply that information. Reserve a private native instance for this operation. The host is responsible for input validation, verifying the training cache and model identity, selecting the gain, serializing the derivative and testing the native reload. Keep the original and its resume checkpoints.

```python
from paired_export import Example, corrected


def matched_rows(owner):
    for r in owner.training_pairs:
        yield Example(
            group=r.prompt_id,
            neutral=r.neutral,
            target=r.positive,
            predict=lambda r=r: owner.predict_at(r),
        )


with corrected(owner.adapter, matched_rows(owner)) as report:
    owner.write_research_copy(new_path, report)
```

The owner and its methods above illustrate the host interface. Choose the native paired response for each model. All three states must be floating CUDA tensors on the same device, the same shape and at one identical input. Leave gradient tracking available in the prediction. Do not carry a mutable generation cache across examples. Forward two independent requests serially. The call restores the original output matrices on exit, including when the writer raises. Load the child in a clean instance to recalibrate and check it.

The fitter expects CUDA float32 up matrices on one visible GPU. It supports Joint2 branches sharing one mixer, in a native list or a named adapter dictionary. It has no file reader, user interface or dependency on a catalog. Apply it before merging and before any LoRA approximation. Only PyTorch is needed for this helper. Native readers, writers, owners and model files remain part of the host.

## What the fitter learns

For each training state, measure the signed projection of the slider response onto the explicit paired edit and the length of the remainder. Differentiate those two scalars with respect to every output matrix. A small solve chooses a mixture of branch gains and within-branch corrections using groups of training prompts. It tries to keep the positive component and shrink the remainder. The estimate is local. The positive example can itself change the wrong detail. Neither an improvement in these two quantities nor a file that loads establishes better isolation on new samples.

Cost per example is one differentiable prediction and two reverse passes. The fitter also retains a small matrix per branch for each derivative. A copy costs no new inference operations. This is separate from the learned playback switch in the Anima Turbo kit.

## Response supplied by each owner

| Host | Matched state | Response |
|---|---|---|
| Anima Turbo and regular | Same latent, conditioning and noise level | Native prediction, including the correct guidance path |
| SDXL and Illustrious XL | Same noisy latent and guided pair | Positive-path prediction with the other path fixed as in the product |
| Ideogram | Same packed image state and time | Image part of the prediction. Only synthetic integration was checked |
| Glimmer, Muse and Qwen | Same token history and template | Paired hidden response at the answer position |
| YuE2 3B and FTW | Same semantic history | Paired hidden response of the semantic model |

Use native product calibration, metadata, identity checks and zero/stacked dial tests for each file. Older Cycle28 and routed files require their own integrations. Do not infer support from a matching rank alone. There is no automatic evidence that this procedure improves a particular trained slider.
