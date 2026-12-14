"""Compare two complete Reader states, training curves and native PHerc0841 probability maps."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from inputs import HELD, read_surface, sha256
from score import read_map, support_mask


def table(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def weights(ref, new, out):
    rows = []
    count = unequal = 0
    energy = sq = peak = 0.
    with safe_open(ref, framework="numpy") as a, safe_open(new, framework="numpy") as b:
        if set(a.keys()) != set(b.keys()):
            raise ValueError("Weight keys differ")
        for key in sorted(a.keys()):
            x, y = a.get_tensor(key), b.get_tensor(key)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(key)
            x = x.astype(np.float64).ravel()
            delta = y.ravel() - x
            diff = int(np.count_nonzero(delta))
            max_abs = float(np.abs(delta).max())
            sum_sq = float(delta @ delta)
            sq += sum_sq
            energy += float(x @ x)
            peak = max(peak, max_abs)
            count += x.size
            unequal += diff
            rows.append(dict(key=key, values=x.size, unequal=diff, max_abs=max_abs,
                             rmse=float(np.sqrt(sum_sq / x.size))))
    table(out / "tensors.csv", rows)
    return dict(original_sha256=sha256(ref), rerun_sha256=sha256(new), tensors=len(rows),
                tensors_exact=sum(row["unequal"] == 0 for row in rows), serialized_values=count,
                unequal_values=unequal, max_abs=peak, rmse=float(np.sqrt(sq / count)),
                relative_l2=float(np.sqrt(sq / energy)))


def curves(ref, new, out):
    a, b = [json.loads(p.read_text()) for p in (ref, new)]
    if [r["attempts"] for r in a] != [r["attempts"] for r in b]:
        raise ValueError("Different recorded attempts")
    rows = []
    for x, y in zip(a, b):
        row = dict(attempt=x["attempts"], original_update=x["updates"], rerun_update=y["updates"])
        for key in ("lr", "loss", "grad_norm"):
            row["original_" + key] = x[key]
            row["rerun_" + key] = y[key]
            row["delta_" + key] = y[key] - x[key]
        rows.append(row)
    table(out / "curve.csv", rows)
    diff = np.array([r["delta_loss"] for r in rows])
    return dict(rows=len(rows), exact=int((diff == 0).sum()), max_abs=float(np.abs(diff).max()),
                rmse=float(np.sqrt((diff ** 2).mean())), mean_abs=float(np.abs(diff).mean()))


def agreement(a, b, support):
    # Accumulate in double precision, without expanding an entire map into double arrays.
    count = unequal = disagree = 0
    abs_sum = sq = sx = sy = sxx = syy = sxy = peak = 0.
    for y in range(0, a.shape[0], 128):
        sl = np.s_[y:y + 128]
        xval, yval = [p[sl][support[sl]].astype(np.float64) for p in (a, b)]
        if xval.size == 0:
            continue
        d = yval - xval
        count += d.size
        unequal += np.count_nonzero(d)
        disagree += np.count_nonzero((xval >= .5) != (yval >= .5))
        abs_sum += np.abs(d).sum()
        peak = max(peak, np.abs(d).max())
        sq += d @ d
        sx += xval.sum()
        sy += yval.sum()
        sxx += xval @ xval
        syy += yval @ yval
        sxy += xval @ yval
    correlation = (sxy - sx * sy / count) / np.sqrt((sxx - sx**2 / count) * (syy - sy**2 / count))
    return dict(pixels=count, unequal=int(unequal), pearson=float(correlation), mae=float(abs_sum/count),
                rmse=float(np.sqrt(sq/count)), max_abs=float(peak), agree_at_0_5=float(1 - disagree/count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original-weights", "rerun-weights", "original-curve", "rerun-curve",
                "original-maps", "rerun-maps", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(weights=weights(args.original_weights, args.rerun_weights, args.out),
                  curve=curves(args.original_curve, args.rerun_curve, args.out))
    rows = []
    for name in HELD:
        raw, _, valid = read_surface(args.data, name)
        a, b = read_map(args.original_maps, name), read_map(args.rerun_maps, name)
        for mask_name, x, y, mask in [
            ("measured CT", a, b, raw.max(0) > 0),
            ("evaluation", a[::4, ::4], b[::4, ::4], support_mask(raw, valid)),
        ]:
            rows.append(dict(surface=name, support=mask_name, **agreement(x, y, mask)))
    table(args.out / "maps.csv", rows)
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
