"""Rebuild the two PHerc1447 inputs from the published winding renders."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import urlopen

import cv2
import numpy as np
import tifffile

from inputs import HERE, SURFACES, check

RELEASE = ("https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/"
           "resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317/")
PUBLIC = {path: digest for digest, path in
          (line.split() for line in (HERE / "public-SHA256SUMS").read_text().splitlines())}


def source(root, key, download):
    path = root / key
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                    try:
                        with urlopen(RELEASE + key, timeout=90) as response:
                            shutil.copyfileobj(response, tmp)
                        tmp.flush()
                        check(tmp.name, PUBLIC[key])
                        os.replace(tmp.name, path)
                    finally:
                        Path(tmp.name).unlink(missing_ok=True)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    check(path, PUBLIC[key])
    return path


def prepare(winding, args):
    name = "1447_" + winding
    record = SURFACES[name]
    dest = args.out / name
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        folder = Path(temp) / name
        folder.mkdir()
        stack = np.lib.format.open_memmap(folder / "raw.npy", mode="w+", dtype=np.uint8,
                                          shape=tuple(record["shape"]), version=(1, 0))
        illuminated = np.zeros(stack.shape[1:], bool)
        for k in range(24):
            path = source(args.source, f"{winding}/layers/{23-k:02d}.tif", args.download)
            plane = tifffile.imread(path, maxworkers=2)
            if plane.dtype != np.uint8 or plane.shape != illuminated.shape:
                raise ValueError(f"Unexpected TIFF {path}: {plane.shape}, {plane.dtype}")
            stack[k] = plane
            illuminated |= plane > 0
        stack.flush()
        del stack
        masks = []
        for label in ("inklabels", "mask"):
            path = source(args.source, f"{winding}/labels/{label}.png", args.download)
            masks.append(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
        ink, certainty = masks
        valid = ((certainty > 0) & illuminated).astype(np.uint8) * 255
        for filename, image in [("label.png", ink), ("valid.png", valid)]:
            if not cv2.imwrite(str(folder / filename), image):
                raise OSError(filename)
        for filename, key in [("raw.npy", "raw_sha"), ("label.png", "label_sha"),
                              ("valid.png", "valid_sha")]:
            digest = check(folder / filename, record[key])
            print(f"{digest}  {name}/{filename}", flush=True)
        folder.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="published dataset root or download cache")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="download missing source files at the pinned revision")
    parser.add_argument("--surface", choices=["w058", "w060", "both"], default="both")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    for winding in (["w058", "w060"] if args.surface == "both" else [args.surface]):
        prepare(winding, args)


if __name__ == "__main__":
    main()
