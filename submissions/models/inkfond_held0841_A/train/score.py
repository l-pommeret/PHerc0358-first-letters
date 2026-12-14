"""Score PHerc0841 probability maps with the support and bootstrap of the original evaluation."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from inputs import HELD, read_surface

METRICS = ("ap", "auc", "negative_activation80")


def rank_metrics(pos, neg):
    tp = pos[::-1].cumsum()
    fp = neg[::-1].cumsum()
    recall = tp / tp[-1]
    fpr = fp / fp[-1]
    precision = tp / np.maximum(tp + fp, 1)
    ap = np.sum(np.diff(np.r_[0, recall]) * precision)
    auc = np.trapezoid(np.r_[0, recall], np.r_[0, fpr])
    return ap, auc, fpr[np.searchsorted(recall, .8)]


def exact_metrics(y, p):
    # All distinct probabilities, with ties grouped. Equivalent to AP and ROC AUC.
    _, rank = np.unique(p, return_inverse=True)
    pos = np.bincount(rank[y], minlength=rank.max() + 1)
    neg = np.bincount(rank[~y], minlength=len(pos))
    ap, auc, _ = rank_metrics(pos, neg)
    threshold = float(np.quantile(p[y], .2))
    return dict(ap=float(ap), auc=float(auc), threshold80=threshold,
                negative_activation80=float((p[~y] >= threshold).mean()),
                positive=int(y.sum()), negative=int((~y).sum()))


def support_mask(raw, valid):
    support = (raw.max(0) > 0).astype(np.uint8)
    support = cv2.erode(support, np.ones((65, 65), np.uint8)) > 0
    return valid[::4, ::4] & support[::4, ::4]


def bootstrap(labels, valid, models, rng):
    blocks, origins = [], []
    for y in range(0, labels.shape[0], 128):
        for x in range(0, labels.shape[1], 128):
            area = np.s_[y:y + 128, x:x + 128]
            mask = valid[area]
            if mask.sum() < 128:
                continue
            classes = labels[area][mask]
            counts = []
            for pred in models.values():
                scores = pred[area][mask]
                counts.append([np.histogram(scores[group], bins=2048, range=(0, 1))[0]
                               for group in (classes, ~classes)])
            blocks.append(counts)
            origins.append([y * 4, x * 4])
    blocks = np.array(blocks)
    differences = []
    for _ in range(999):
        sample = blocks[rng.integers(len(blocks), size=len(blocks))].sum(0)
        if (sample.sum(axis=-1) == 0).any():
            continue
        vals = np.array([rank_metrics(pos, neg) for pos, neg in sample])
        differences.append(vals[1:] - vals[0])
    bounds = np.quantile(differences, [.025, .975], axis=0)
    ci = {key: {metric: bounds[:, j, i].tolist() for i, metric in enumerate(METRICS)}
          for j, key in enumerate(("fine", "blend"))}
    return ci, origins


def read_map(folder, name):
    with np.load(folder / (name + ".npz")) as f:
        return f["prediction"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base-maps", type=Path, required=True)
    parser.add_argument("--fine-maps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    rows = []
    rng = np.random.default_rng(3581210)
    for name in HELD:
        raw, lab, valid = read_surface(args.data, name)
        valid = support_mask(raw, valid)
        labels = lab[::4, ::4] > .5
        base = read_map(args.base_maps, name)[::4, ::4].astype(np.float32)
        fine = read_map(args.fine_maps, name)[::4, ::4].astype(np.float32)
        models = dict(base=base, fine=fine, blend=.5 * base + .5 * fine)
        metrics = {k: exact_metrics(labels[valid], pred[valid]) for k, pred in models.items()}
        ci, origins = bootstrap(labels, valid, models, rng)
        rows.append(dict(name=name, metrics=metrics, paired_difference95=ci, blocks=len(origins),
                         block_origins=origins, pixels_evaluated=int(valid.sum())))
    macro = {k: {m: float(np.mean([r["metrics"][k][m] for r in rows])) for m in METRICS}
             for k in ("base", "fine", "blend")}
    args.out.write_text(json.dumps(dict(rows=rows, macro=macro), indent=2) + "\n")
    print(json.dumps(macro), flush=True)


if __name__ == "__main__":
    main()
