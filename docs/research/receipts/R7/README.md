# Replaying the R7 evidence

The ledger's `reproduced` block describes the historical test. Its `adapter_threshold` and the `*-adapter.json` measurements describe a separate, fitted-adapter benchmark. Each historical receipt records the executed file hash, source head, environment, timing, complete JUnit counts and an abbreviated log. The identical-metrics check compares the two stored numeric series and JUnit counts. The full log hash can differ between repeats because pytest prints elapsed time.

## Historical test

1. Read the PR head, test path and scientific base from its receipt. Check out the PR head in a disposable worktree. For main runs use clean `d15f2aeea85d0f5f3c2d63043b98b4271feacf74` and copy only the historical test from the named PR head.
2. Install the chosen checkout's core wheel in an isolated Python 3.11 environment. Use `--no-deps` for the wheel and explicitly install the ParticleGAN version in the receipt. Head runs use the original authors' 0.10.1. Twenty-five PRs have identical core sources (`b0471b668f016fecb24fc37ce7257de1d28d5592`) and package metadata (`f428803516b83c88880506bb1495a8d3ea088ab1`), with a declared 0.9.5 pin. #256 has its own core (`33f179cc27650e839fb3976d30d13667abd498f5`) and already pins 0.10.1. The isolated main environment uses 0.12.0.
3. Apply the exact unified diff in a variant receipt's `notes` to the disposable copy. Five-seed widens only the seed loop or constant. #242 additionally bypasses its exact-version check. All its main variants keep the named EMPF recipe check. Its unedited main receipt records three skips.
4. Run the recorded pytest command. Change the absolute paths for the Python executable, observer directory and JUnit output to your local paths. `PYTHONPATH` points only to this **receipts directory**, so pytest can load `observe.py` from the ledger checkout. The source tests usually print no metrics. The observer samples scalar values at named assertions without changing a test threshold, input or arm. The empty CUDA mask and thread limits apply to every run.

The batch executor preloads the chosen environment's numerical libraries and forks a fresh child for each pytest invocation. Tests run serially with a 1,800-second ceiling. The standalone command in the receipt can be run without the executor. The original source SHA and executed copy SHA are identical on unedited runs.

When the original assertion loop exits early, some per-seed metrics have not yet been observed. The JUnit failure still determines the source verdict. A successful narrower test never overwrites a failed five-seed result. For #215 the representative per-seed leakage metric is at shared fraction 0.8; the full source test also checks three other fractions and its controls.

## Fitted adapters

The four benchmark sources live under `research/toys/R7/`. Each positive receipt records the actual branch commit and five paired rows. The corresponding mutation receipt records the exact source substitution and expected assertion failure. The layer benchmark fits up factors per target plan. The strength search uses a fingerprinted saved adapter. The displacement benchmark uses the two fitted factors and a fixed nonlinear host. The deflation benchmark fits to frozen targets and measures ON/OFF slopes on fresh inputs. They share the production helpers named in the tests and use ordinary torch learners on CPU.
