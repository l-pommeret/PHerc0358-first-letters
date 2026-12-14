# Held-out PHerc0841 evaluation

The commands below use the `MODEL`, `T`, `WORK`, `VILLA_SRC` and GPU selection from the
[training instructions](../README.md#reproduce-the-fine-tune). The three ZIPs are the native CT and human
reference masks used for evaluation. All came from the held-out scroll. The scripts do not use them during training.

```bash
ASSETS="$WORK/assets"
mkdir -p "$ASSETS"
gh release download review-assets-v1 --pattern 'inkfond_0841_*.zip' --dir "$ASSETS"
for name in 0841_w00 0841_ag144 0841_ag174; do
    (cd "$ASSETS" && grep -F "  inkfond_${name}.zip" "$T/asset-SHA256SUMS" | sha256sum -c -)
    python -m zipfile -e "$ASSETS/inkfond_${name}.zip" "$WORK/data/$name"
done
python "$T/heldout.py" --data "$WORK/data" --base "$WORK/reader-v3.pth" --out "$WORK/base-maps"
python "$T/heldout.py" --data "$WORK/data" --base "$WORK/reader-v3.pth" \
    --weights "$WORK/run/inkfond_held0841_A.safetensors" --out "$WORK/rerun-maps"
python "$T/score.py" --data "$WORK/data" --base-maps "$WORK/base-maps" \
    --fine-maps "$WORK/rerun-maps" --out "$WORK/metrics.json"
```

For a direct comparison between two checkpoints, download the original release weight as in the
[model README](../README.md#weights), then run the same inference on it.

```bash
python "$T/heldout.py" --data "$WORK/data" --base "$WORK/reader-v3.pth" \
    --weights "$MODEL/inkfond_held0841_A.safetensors" --out "$WORK/original-maps"
python "$T/compare.py" --data "$WORK/data" --original-weights "$MODEL/inkfond_held0841_A.safetensors" \
    --rerun-weights "$WORK/run/inkfond_held0841_A.safetensors" \
    --original-curve "$T/reference/original-curve.json" --rerun-curve "$WORK/run/curve.json" \
    --original-maps "$WORK/original-maps" --rerun-maps "$WORK/rerun-maps" --out "$WORK/comparisons"
```

The November PHerc0841 evaluation used native CT planes 6–22 inclusive, with centre 14. Tiles were 384 × 384
at stride 192, including the last origin at the edge. All-zero tiles were skipped. Each tile was normalized
using the training routine. The model averaged probabilities from the identity and horizontal mirror views.
A separable Hann window, clipped to a minimum of 0.001 in each axis, blended the tiles in float32. Each
surface map was then saved as float16 under the NPZ key `prediction`. The submission inference command for
PHerc0358 uses different spatial and depth resampling, mirror views and output encoding.

Scores use every fourth pixel in both axes starting at (0,0), within the provided validity mask **and** the
nonzero full-depth CT support eroded with a 65 × 65 square. Positive ink has grayscale label > 127.
AP and ROC AUC use all distinct saved probabilities on this support. The activation of annotated negatives
at 80% recall is the fraction at or above the 20th percentile of positive scores, including ties. The macro
row gives the unweighted mean of the three surface scores. The blend is the arithmetic mean of the two
float16 maps after conversion to float32.

For paired differences from the base model, resample 512 × 512 native-pixel blocks 999 times with
replacement, sharing each draw across models. Retain blocks with at least 128 evaluated pixels, accumulate
2048 probability bins, and report 2.5% and 97.5% quantiles. The RNG starts at 3581210 and continues across
the three surfaces in the listed order. The intervals describe spatial variation within these surfaces.
[Historical scores and intervals](reference/original-metrics.json) · [Rerun results](VERIFICATION.md)
