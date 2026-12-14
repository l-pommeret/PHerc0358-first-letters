# Inference on the submission 05 window

Run from the repository root with the variables and regenerated checkpoint from the
[training instructions](../README.md#reproduce-the-fine-tune). This uses the submitted X5c mesh and the public
PHerc0358 scan. The window is fixed by the inference log under submission 05, in zero-based full-chart pixels.
Keep about 4 GB of additional disk space for the chart, CT chunks, stack and maps.

```bash
S05="$PWD/submissions/05_2026-11-14_X5c_inkfond"
export CT_CACHE="$WORK/ct-cache-0358"
python reproduce/src/mesh2chart.py "$S05/PHerc0358_siteB_X5c.tifxyz" "$WORK/chart.npz"
python - "$WORK/chart.npz" "$WORK/window.npz" <<'PY'
import sys
import numpy as np
with np.load(sys.argv[1]) as chart:
    y, x = slice(700, 3360), slice(1180, 4460)
    np.savez(sys.argv[2], P=chart["P"][:, y, x], N=chart["N"][:, y, x], valid=chart["valid"][y, x])
PY
python reproduce/src/render_stack.py "$WORK/window.npz" "$WORK/window-stack.npy" --half 12 --fetch-only --fetch-threads 6
python reproduce/src/render_stack.py "$WORK/window.npz" "$WORK/window-stack.npy" --half 12 --proc 3
python "$MODEL/infer_inkfond_held0841_A.py" "$WORK/window-stack.npy" "$WORK/sub05" \
    --base "$WORK/reader-v3.pth" --weights "$WORK/run/inkfond_held0841_A.safetensors" \
    --device cuda --faces read,reversed --batch 8
```

The stack has shape (25, 2660, 3280), dtype uint8 and SHA-256
`61b154b20311b6122bada0c62481e95ef675d77a785a00eefe445f8db278ce29`. Each output NPZ contains a
2660 × 3280 float16 probability map under `array`. For comparison with the saved submission probabilities,
use their common finite pixels in the recorded window.

```bash
python - "$S05/extra/regen/inputs" "$WORK" <<'PY'
from pathlib import Path
import sys
import numpy as np
ref, out = map(Path, sys.argv[1:])
for face in ("read", "reversed"):
    with np.load(ref / f"inkfond_held0841_A_{face}.npz") as a, np.load(out / f"sub05_{face}.npz") as b:
        x, y = a["array"], b["array"]
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask].astype(np.float64), y[mask].astype(np.float64)
    print(face, len(x), np.corrcoef(x, y)[0, 1], np.mean((x >= .5) == (y >= .5)), np.abs(x - y).max())
PY
```

[Measured comparison](VERIFICATION.md)
