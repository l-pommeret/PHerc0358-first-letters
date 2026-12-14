"""Generate historical PHerc0841 evaluation maps, one per held-out surface."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from inputs import HELD, SURFACES, read_surface, sha256
from reader import configure_cuda, forward, load_reader, normalize


@torch.inference_mode()
def predict(model, raw, center):
    p, stride = 384, 192
    height, width = raw.shape[-2:]
    ys = list(range(0, height - p, stride)) + [height - p]
    xs = list(range(0, width - p, stride)) + [width - p]
    num = np.zeros((height, width), dtype=np.float32)
    den = np.zeros_like(num)
    window = np.hanning(p).astype(np.float32).clip(.001)
    weight = window[:, None] * window[None, :]
    for y in ys:
        for x in xs:
            area = np.s_[y:y + p, x:x + p]
            patch = raw[center - 8:center + 9, area[0], area[1]]
            if patch.max() == 0:
                continue
            image = torch.from_numpy(normalize(patch)).cuda()[None, None]
            prob = (forward(model, image).sigmoid() +
                    forward(model, image.flip([-1])).sigmoid().flip([-1])) / 2
            num[area] += prob[0, 0].cpu().numpy() * weight
            den[area] += weight
    return (num / np.maximum(den, 1e-10)).astype(np.float16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="omit for the unmodified Reader V3 baseline")
    parser.add_argument("--out", type=Path, required=True, help="new directory for this model")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    configure_cuda()
    model = load_reader(args.base)
    if args.weights:
        model.load_state_dict(load_file(str(args.weights)), strict=True)
    for name in HELD:
        start = time.monotonic()
        raw, _, _ = read_surface(args.data, name)
        prediction = predict(model, raw, SURFACES[name]["center"])
        path = args.out / (name + ".npz")
        np.savez_compressed(path, prediction=prediction)
        print(name, sha256(path), f"{time.monotonic() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
