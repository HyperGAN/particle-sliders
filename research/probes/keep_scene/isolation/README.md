# Slider isolation experiments

[Open the main research README with the leaderboard, metrics, scoring commands and submission guide](https://github.com/HyperGAN/particle-sliders/blob/research/slider-isolation-lab/README.md)

[Browse the exact settings and code for every variant](https://github.com/HyperGAN/particle-sliders/blob/9ae86d8f99e47e245e91b9202e6e803abfb84eff/research/probes/keep_scene/isolation/benchmark/RECIPES.md)

The goal is to increase the requested change while keeping unrelated details of the scene. These are research implementations. Nothing here changes the default Particle Sliders behavior.

## Starting points

* **Paired** adjusts the output matrices of an already trained adapter using paired teacher predictions. The optimizer is in `universal/surgery/response.py`. Its host-facing implementation in `paired_export` needs PyTorch, CUDA, the original model and training states. The folder includes a short usage guide. `universal/paired` is a different, crossed-prompt experiment.
* **Keep framing** changes the slider strength during sampling. See `timing_rule.py` for the ten-step rule and `particle_auto/native.py` for applying it to native Anima Turbo files using the model's noise value. The latter includes the source for a legacy detector path. Its two optional fitted detector files are separate model data.
* **Baked** tries to infer phase from the existing features and encodes the result into fixed matrices. See `clock_gate.py` and `edit.py`. The refinements in `universal/surgery/polish.py` start from that export.
* **Sphere** fits transported tangent directions in `universal/geometry/transport.py`. `universal/geometry/admit.py` exports the sphere, chord and flat comparisons.
* **Scoring** starts in `measure.py` and `report.py`. `native.py` includes both a constant-dial control and an explicit timing reference.

Run package modules from the root of the checkout. The synthetic solvers use PyTorch on CUDA and can be studied without an image model. The Anima experiment drivers use a host that supplies the runtime, adapter, original training cache and model checkpoints. Imports named `lumen_studio` and `lumen_studio_scoped` identify that boundary. The experiment sources do not include a Studio installation, model weights, or private training and test files. A raw weights download alone cannot supply paired predictions. The native code checks model and export identity before use.

The method names describe what we tested. A working implementation does not establish an improvement on other models, or guarantee that a scene or identity will be preserved.
