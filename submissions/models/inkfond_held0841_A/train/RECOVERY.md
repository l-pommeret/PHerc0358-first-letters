# Reconstruction of held0841, arm A

The reference is the run made on 9 November 2026, 21:26:01–21:35:57 CET. The dated study protocol describes
full fine-tuning, the split, budget, learning-rate endpoints, smoothing, sampling and augmentation. The run plan
identifies the two raw arrays in order, their patch counts, the base checkpoint hash and seed. The completion
record gives 1,500 updates, 596.05 seconds, the exported weight hash and zero logit error after strict reload.
The curve records the loss and pre-clipping gradient norm of every fiftieth attempt, and its learning rate. All
30 recorded update counts equal their attempt counts. The first loss is 0.6076383888721466.

The November run predates source hashing. The dated source snapshot available for comparison is the later phase-C snapshot
(23:02 CET). The plan for arm B already has code hashes. Neither set of hashes identifies the text executed for A.
The reconstruction follows the A path in the surviving trainer, checked against the protocol, recorded inputs,
curve, final state and evaluation. [Contemporaneous plan and completion fields](reference/original-run.json) · [Reference curve](reference/original-curve.json)

## Arm A

- Initialise the 17-plane Reader V3 architecture and its `model` state from the public checkpoint, step 19999.
  Use the uncompiled villa model in evaluation mode with gradients enabled on all parameters. Start a fresh
  AdamW optimizer. There is no checkpoint selection on PHerc0841.
- Seed PyTorch and NumPy's `default_rng` with 3581109. For each of two microtiles, draw one of the two surfaces
  uniformly, then an index uniformly in its origin list. On even-numbered updates (counted from zero) use a
  positive origin then a negative origin, reversing the sequence on odd updates.
- Draw a centre uniformly from 10 through 14 (zero-based), take the 17 planes centred there, then draw a
  quarter-turn (0, 1, 2 or 3) and a horizontal flip. Apply both transforms to CT, label and validity together.
  The two microtiles have independent surface, location and augmentation draws.
- Normalise each entire CT microtile. Start in float32, compute NumPy's default linear 1st and 99th percentiles,
  clip, subtract the median and divide by 1.4826 times the median absolute deviation. If the scale is below
  1e-6, use the largest of the clipped standard deviation, half the percentile span and 1. Cast the result to
  float32 before transferring it to the GPU. This last cast is present in the successful procedure. A preceding
  attempt stopped at the first convolution with a float64 input.
- With CUDA fp16 autocast, obtain logits, convert to float32 and bilinearly interpolate if necessary
  (`align_corners=False`). Exclude a 16-pixel rim from the validity mask. Where more than 32 valid pixels remain,
  average BCE-with-logits against `0.25 + 0.5 * (label / 255)`, including the soft stroke-edge values. Otherwise
  the microtile contributes a differentiable zero. Backpropagate half the loss from each microtile.
- Use AdamW with weight decay 3e-5, default betas (0.9, 0.999) and epsilon 1e-8. At successful-update index
  u = 0,…,1499, set lr = 1e-6 + 4.5e-6 × (1 + cos(πu/1499)). Use the CUDA gradient scaler with its PyTorch
  defaults, unscale, clip global gradient norm to 1, step and update the scaler. Advance u only if the
  scale has not decreased. A skipped step consumes new random draws on retry. The saved curve contains
  the mean of the two losses from each logged attempt.
- Save the final complete state as contiguous CPU tensors in safetensors. Reload strictly and compare logits
  on the final microtile. Training and held-out inference use TF32 allowances for cuDNN and CUDA matmul,
  with the cuDNN benchmark disabled. No deterministic-algorithms override was set in the original run.

## Later edits and their effect on A

| Surviving study code | Choice in the packaged trainer |
|---|---|
| Additional folds, native sources and controls | Fix the surface order to w058, w060. The extra source draws, relaxed coverage, fallback when no negatives exist, hard-negative weighting and shifted labels belong to other arms or folds. None of their random draws is made for A. |
| Frozen teacher and stronger augmentations | The teacher, unlabelled-pixel loss, zoom, blur, noise, gain and offset branches apply to B/D/C/CD. Arm A uses supervised BCE alone. The extra arms named in the original plan's loss string describe conditional behaviour. |
| Eligibility gates | The gate checks D and CD. Arm A proceeds directly. |
| Fast normalization and inference | The later code switches on a parity marker. That marker was written at 22:50, after A training and its 21:56–22:00 evaluation. Use the original NumPy percentiles and MAD for both. Held-out inference uses single tiles and two views. The submission inference entry point has its own resampling, normalization, four views and output encoding. |
| Run metadata and files | The original plan has no code hashes, and the original completion record has no patch-schedule digest. The packaged script also records a schedule digest. Updating a digest reads the RNG state without advancing it. Paths, resource logging and filesystem checks have been moved out of the computation. |
| Lossless storage | The training run memory-mapped NPY. The study subsequently compressed those files into NPZ. The review ZIPs restore the original complete NPY and PNG bytes before sampling. The reader validates all three file hashes per surface. |
| Model loader and export name | The repository's `readerv3.py` invokes the same uncompiled villa checkpoint configuration. Training uses its underlying model with the study's patch preparation and forward function. The output uses the name of the review release weight. |

The [rerun source hashes](reference/code-SHA256SUMS) identify the distributed scripts, repository loader and requirements used for verification. The historical protocol and records establish the configuration. The rerun checks its numerical consequences.
[Verification results](VERIFICATION.md)
