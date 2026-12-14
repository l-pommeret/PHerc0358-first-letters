"""Input identities, grayscale masks and the arm-A patch grid."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SURFACES = json.loads((HERE / "surfaces.json").read_text())
TRAIN = ("1447_w058", "1447_w060")
HELD = ("0841_w00", "0841_ag144", "0841_ag174")
BASE_SHA = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    digest = sha256(path)
    if digest != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {digest}")
    return digest


def read_surface(data, name):
    record = SURFACES[name]
    folder = Path(data) / name
    for filename, key in [("raw.npy", "raw_sha"), ("label.png", "label_sha"),
                          ("valid.png", "valid_sha")]:
        check(folder / filename, record[key])
    raw = np.load(folder / "raw.npy", mmap_mode="r")
    label = cv2.imread(str(folder / "label.png"), cv2.IMREAD_GRAYSCALE)
    valid = cv2.imread(str(folder / "valid.png"), cv2.IMREAD_GRAYSCALE) > 0
    return raw, label.astype(np.float32) / 255, valid


def patch_origins(label, valid):
    h, w = valid.shape
    pos, neg = [], []
    for y in range(0, h - 255, 64):
        for x in range(0, w - 255, 64):
            area = np.s_[y:y + 256, x:x + 256]
            mask = valid[area]
            if mask.mean() < .8:
                continue
            count = ((label[area] > .5) & mask).sum()
            if count > 256:
                pos.append((y, x))
            elif count < 16:
                neg.append((y, x))
    return pos, neg
