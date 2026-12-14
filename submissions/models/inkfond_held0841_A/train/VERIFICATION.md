# Verification, 7 December 2026

**The reconstructed training run produced the submitted safetensors file byte for byte.** Its SHA-256 is
`0d595490692be9b3d0f3a512e5d96f3784e8ce43e5b0ed91ba1020315f07dc6f`, size 272,770,952 bytes. The two PHerc1447 volumes,
their ink labels and validity masks also matched the original files byte for byte when rebuilt from public inputs.

Rebuilding both surfaces from the cached public files took about 24 s on an Intel Xeon Gold 5220R, with approximately 1.1 GB
peak process RSS. On the main GPU run the full training process, including input checks and model setup,
took about 8 min 43 s and reached 3.8 GB RSS.

## Training

| Check | November run | Reproduction |
|---|---:|---:|
| Successful updates / attempts | 1500 / 1500 | 1500 / 1500 |
| First sampled loss (update 50) | 0.6076383888721466 | 0.6076383888721466 |
| Last sampled loss (update 1500) | 0.6086997091770172 | 0.6086997091770172 |
| Maximum logit difference on reloading final state | 0 | 0 |
| Training time, including export and reload, seconds | 596.05 | 489.96 |
| Peak GPU memory reserved by PyTorch, MiB | 1000 | 1000 |

All 30 sampled losses, gradient norms and learning rates matched exactly. Comparing all 508 serialized tensors
(68,175,426 entries including state aliases) gave zero maximum absolute error and zero RMS error.
The rerun patch-schedule digest was `3f3e060c59b2f289dee0c5d8876a3f716ef193dcfc2a16e31b3190d8564b265e`. The
November trainer saved no corresponding digest. [Curve comparison](reference/curve.csv) · [Rerun record](reference/rerun.json)

Both runs used an NVIDIA RTX A6000. The verification used GPU 1, driver 595.99.02, CPython 3.14.7,
torch 2.13.0+cu130 and cuDNN 9.20. The original Python 3.14.7 build reports Clang 22.1.3 and the
verification build reports GCC 11.4.0. All 92 package versions in `reproduce/requirements.txt` were checked.
The architecture came from villa `ccb431818fa68059138f2c964ae299fc474ff116` through the repository's
`readerv3.py`. A separate full run with CPython 3.14.8 and the same package pins produced the same file
in 491.77 seconds. The source text of the November trainer was reconstructed. These results establish
numerical identity for the recorded run and the configurations tested here.

## Held-out predictions

The three fine-tuned probability arrays matched the November maps at every pixel. The same check passed for
three freshly generated base Reader maps. Timings for the three surfaces totalled 230.1 s for the
fine-tuned model and 214.9 s for the base model, including input checks and map export in each surface
timing. The historical fine-tuned evaluation took 287.4 s.

| Surface | Complete map pixels | Evaluated pixels (+ / −) | Pearson r on evaluated pixels | Agreement at 0.5 | AP | ROC AUC | Negative activation at 80% recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0841_w00 | 20,087,200 | 25,340 / 832,810 | 1.000000 | 100.00% | 0.199825 | 0.874202 | 0.169448 |
| 0841_ag144 | 21,900,800 | 19,925 / 840,439 | 1.000000 | 100.00% | 0.142891 | 0.814432 | 0.336003 |
| 0841_ag174 | 18,424,000 | 18,368 / 798,554 | 1.000000 | 100.00% | 0.127519 | 0.823573 | 0.271958 |

The historical and reproduced macro values are shown below. The blend averages the two models' probabilities.

| Model | AP | ROC AUC | Negative activation at 80% recall |
|---|---:|---:|---:|
| base | 0.176787 | 0.858426 | 0.219386 |
| fine | 0.156745 | 0.837402 | 0.259136 |
| blend | 0.174565 | 0.853023 | 0.225855 |

The largest absolute scoring difference from the original point estimates was 1.1e-16, from floating-point
summation of tied-score rank statistics. Pixel counts, positive-score thresholds and all paired bootstrap
interval endpoints matched. The held-out AP of the fine-tune was below that of the base Reader on all three
surfaces. All six NPZ files also matched their historical file hashes. The full-array checksums cover
the decoded native float16 values. [Map checksums](reference/full-maps.csv) · [Map agreement](reference/maps.csv)
· [Metric comparison](reference/fresh-metrics.csv) · [Evaluation commands](HELDOUT.md)

## Submission 05 inference

The repository inference entry point was also run with the regenerated weights on the complete X5c submission
window, rendered anew from the submitted mesh and public CT. Metrics below compare with the probability arrays
stored with submission 05, on common finite pixels, before image display. [Commands](SUBMISSION05.md)

| Depth order | Common finite pixels | Pixels with differing support | Pearson r | Agreement at 0.5 | Mean absolute difference | Maximum absolute difference |
|---|---:|---:|---:|---:|---:|---:|
| read | 7,375,551 | 0 | 0.96796559 | 97.1034% | 0.02278701 | 0.2368164 |
| reversed | 7,375,551 | 0 | 0.86828268 | 96.0942% | 0.02711194 | 0.2041016 |

The X5c masks matched exactly. The submitted inference log records 284 tiles per depth order and the
repository entry point evaluated 269 per order on the newly rendered stack. The reference stack and per-tile
predictions from November are unavailable in the submission package. The tile counts establish a difference
in the inference computation. This comparison does not isolate a single cause for the residuals. The weight
file itself is identical.
