"""Reproduce the 1,500-update PHerc1447 Reader V3 fine-tune."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from inputs import TRAIN, patch_origins, read_surface, sha256
from reader import configure_cuda, forward, load_reader, normalize

STEPS = 1500
SEED = 3581109


def training_patch(dataset, origins, polarity, rng):
    j = int(rng.integers(len(dataset)))
    raw, label, valid = dataset[j]
    points = origins[j][polarity]
    y, x = points[int(rng.integers(len(points)))]
    center = 12 + int(rng.integers(-2, 3))
    area = np.s_[y:y + 256, x:x + 256]
    ct = raw[center - 8:center + 9, area[0], area[1]].copy()
    target, mask = label[area].copy(), valid[area].copy()
    rot = int(rng.integers(4))
    ct = np.rot90(ct, rot, (1, 2))
    target, mask = np.rot90(target, rot), np.rot90(mask, rot)
    flip = bool(rng.integers(2))
    if flip:
        ct, target, mask = ct[:, :, ::-1], target[:, ::-1], mask[:, ::-1]
    trace = dict(j=j, y=y, x=x, c=center, rot=rot, flip=flip, rng=rng.bit_generator.state)
    return normalize(ct), target, mask, trace


def gpu_tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array)).cuda()[None, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new run directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    configure_cuda()
    cv2.setNumThreads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dataset = [read_surface(args.data, name) for name in TRAIN]
    origins = [patch_origins(label, valid) for _, label, valid in dataset]
    counts = [[len(pos), len(neg)] for pos, neg in origins]
    if counts != [[690, 72], [560, 21]]:
        raise ValueError(f"Unexpected patch origin counts: {counts}")
    model = load_reader(args.base).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=3e-5)
    scaler = torch.amp.GradScaler("cuda")
    schedule = hashlib.sha256()
    history = []
    updates = attempts = 0
    start = time.monotonic()
    while updates < STEPS:
        attempts += 1
        if attempts >= STEPS + 200:
            raise RuntimeError("Too many skipped updates")
        lr = 1e-6 + .5 * 9e-6 * (1 + math.cos(math.pi * updates / (STEPS - 1)))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        losses = []
        for micro in range(2):
            ct, target, valid, trace = training_patch(dataset, origins, (updates + micro) % 2, rng)
            schedule.update(json.dumps(trace, sort_keys=True).encode())
            x = gpu_tensor(ct)
            logits = forward(model, x)
            target, mask = gpu_tensor(target), gpu_tensor(valid).clone()
            mask[:, :, :16] = False
            mask[:, :, -16:] = False
            mask[:, :, :, :16] = False
            mask[:, :, :, -16:] = False
            if mask.sum() > 32:
                loss = F.binary_cross_entropy_with_logits(
                    logits[mask], .25 + .5 * target[mask], reduction="none").mean()
            else:
                loss = logits.sum() * 0
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at attempt {attempts}")
            scaler.scale(loss / 2).backward()
            losses.append(float(loss.detach()))
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        previous = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= previous:
            updates += 1
        if attempts % 50 == 0:
            row = dict(updates=updates, attempts=attempts, loss=float(np.mean(losses)),
                       lr=lr, grad_norm=float(norm), seconds=time.monotonic() - start)
            history.append(row)
            (args.out / "curve.json").write_text(json.dumps(history, indent=2) + "\n")
            print(json.dumps(row), flush=True)
    path = args.out / "inkfond_held0841_A.safetensors"
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(path))
    with torch.no_grad():
        before = forward(model, x)
        model.load_state_dict(load_file(str(path)), strict=True)
        error = float((forward(model, x) - before).abs().max())
    if error != 0:
        raise RuntimeError(f"Weight reload changed logits: {error}")
    result = dict(updates=updates, attempts=attempts, seconds=time.monotonic() - start,
                  seed=SEED, surfaces=TRAIN, origins=counts, base_sha256=sha256(args.base),
                  input_ct_schedule_sha256=schedule.hexdigest(), sha256=sha256(path),
                  tensors=len(state), reload_max_logit_error=error, gpu=torch.cuda.get_device_name(),
                  peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(), torch=torch.__version__)
    (args.out / "done.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
