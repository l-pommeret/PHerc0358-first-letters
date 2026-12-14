"""Historical patch normalization and uncompiled Reader V3 forward."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inputs import BASE_SHA, check


def configure_cuda():
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.26)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def load_reader(base):
    check(base, BASE_SHA)
    # ReaderV3 sets up the pinned villa source path and checkpoint configuration.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "reproduce/src"))
    from readerv3 import ReaderV3
    return ReaderV3(base, device="cuda", amp="fp16").model


def normalize(raw):
    a = np.array(raw, dtype=np.float32, copy=True)
    lo, hi = np.percentile(a, [1, 99])
    a = np.clip(a, lo, hi)
    med = np.median(a)
    scale = 1.4826 * np.median(np.abs(a - med))
    if scale < 1e-6:
        scale = max(float(a.std()), float((hi - lo) / 2), 1.)
    return np.asarray((a - med) / scale, dtype=np.float32)


def forward(model, x):
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(x)
    if logits.shape[-2:] != x.shape[-2:]:
        logits = F.interpolate(logits.float(), size=x.shape[-2:],
                               mode="bilinear", align_corners=False)
    return logits.float()
