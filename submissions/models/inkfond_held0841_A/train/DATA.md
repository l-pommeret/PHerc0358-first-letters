# Source data

## PHerc1447 training surfaces

Both windings come from the public dataset `YoussefMoNader/ink-8um-pherc1447-surfaces`, revision
`7e4d918712a8d8642a6fdeee45b80217c1e98317`. The two ink PNGs and the two certainty masks are part of that
release. The fine-tuning team used them as supplied. The ZIP assets redistribute the CT planes in reversed order,
the grayscale ink labels and a derived validity mask. No private label file is required. The source dataset credits the Vesuvius Challenge scan
and is licensed under CC BY-NC 4.0. [Dataset card at this revision](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/blob/7e4d918712a8d8642a6fdeee45b80217c1e98317/README.md)
· [License](https://creativecommons.org/licenses/by-nc/4.0/)

| Input | Identity and use |
|---|---|
| CT | PHerc1447, ESRF BM18, 116 keV, 1.2 m, native 8.640 µm. Masked Zarr `20250521151220-8.640um-1.2m-116keV-masked.zarr`, level 0. [Acquisition metadata](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/metadata.json) |
| Meshes | `w058/tifxyz/` and `w060/tifxyz/`. Each has `x.tif`, `y.tif`, `z.tif` and `meta.json`. XYZ coordinates are in native voxels. Grid density is one vertex per four raster pixels in each direction. [w058 geometry](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317/w058/tifxyz) · [w060 geometry](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317/w060/tifxyz) |
| Renders | Each winding has 24 single-plane, uint8 TIFFs, `layers/00.tif` to `layers/23.tif`. Public plane number k samples normal offset k − 11.5 native voxels. The publisher describes fitting a spiral in z = 11000–14500, exporting, flattening, refining and manually editing each winding in VC3D. The published renders retain the UV coordinates used for drawing the labels. |
| Labels | `labels/inklabels.png` and `labels/mask.png` on each render grid. The study describes human-refined outlines based on V8 predictions, with antialiased edges. The certainty mask selects the annotated region. A negative is an annotation within this region. [w058 labels](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317/w058/labels) · [w060 labels](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317/w060/labels) |

The scan is a collection of chunks. The SHA-256 of its `metadata.json` is
`eed2a01b2903e28c1ce2b8cde180fd5a0dfa970b488e8aeb10695878fdf1f0b4`.
The SHA-256 of its [level-0 array descriptor](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/.zarray) is
`55afda2ebb68ddb376a33f87d8d624683162e9cef3bc7d36fc5fb92eb1b9fb60`. These hashes identify metadata files.
The study recorded no digest of the complete scan. It read the publisher's renders directly and did no new
meshing, interpolation or volume quantization. The release supplies the author's rendered TIFFs at the exact stage used for training. Its card describes the VC3D operations without recording a renderer binary or command line. The SHA-256 of each of the 48 rendered planes, four source
label/mask PNGs and eight geometry files is in [public-SHA256SUMS](public-SHA256SUMS). These values come from the
[publisher's checksum file](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/blob/7e4d918712a8d8642a6fdeee45b80217c1e98317/SHA256SUMS).

### From published render to training patch

1. Read the TIFFs unchanged and store planes 23 through 0 in a C-order uint8 array `raw.npy`, with shape
   (24, H, W). The reference hashes cover the complete NPY file, including its header.
2. Read both source PNGs with OpenCV in grayscale. Preserve the ink values in `label.png`. Write `valid.png` as
   255 exactly where the certainty mask is positive and at least one of the 24 CT planes is nonzero, and 0 elsewhere.
3. Enumerate 256 × 256 patch origins every 64 pixels in row-major order. Keep tiles with at least 80% valid
   pixels. Count valid pixels with label/255 > 0.5. More than 256 ink pixels gives a positive origin and fewer
   than 16 gives a negative origin. Discard intermediate counts. The training loss uses the original soft labels.

| Winding | Shape (H × W) | Positive / negative pixels inside validity | Positive / negative origins | SHA-256 of raw.npy |
|---|---:|---:|---:|---|
| w058 | 4512 × 8184 | 935905 / 2924110 | 690 / 72 | `2bf042d693ce405adf56bebd000b2778a1714eb416dd8533cdb61fa41942b8b5` |
| w060 | 4536 × 8488 | 841460 / 2389625 | 560 / 21 | `fec864685ae8f96c82421495c1a33923eb29a9034429445da68e81d989f06bab` |

[surfaces.json](surfaces.json) gives all prepared file hashes. Each ZIP contains exactly `raw.npy`, `label.png`
and `valid.png`. The ordered [patch origin lists](reference/patch-origins.csv) give zero-based row and column coordinates, as reconstructed from these masks. The volumes in the ZIPs come from the lossless archives made after the study. A separate
preparation from both public TIFF series and their public PNGs reproduced all six files byte for byte.

The two training ZIPs are directly usable after extraction. [Archive SHA-256 values](asset-SHA256SUMS)

| Release file | Bytes | Contents |
|---|---:|---|
| `inkfond_1447_w058.zip` | 584930640 | w058 training stack, label, validity |
| `inkfond_1447_w060.zip` | 601586700 | w060 training stack, label, validity |

## PHerc0841 evaluation surfaces

The three optional `inkfond_0841_*.zip` assets contain the arrays used for the held-out comparison. Each
uses 28 planes from the public 9.366 µm, 113 keV surface volume, in ascending stored order (zero-based centre
index 14). The public segment IDs and individual surface-volume URLs are in [surfaces.json](surfaces.json).
The organiser's ink labels and validation regions are in each segment's
`ink-labels/2.403um-volume-20260319124803/20260918/{inklabels,validation}.zarr`.
For ag144 and ag174 the study resized ink with area interpolation and the validation mask with nearest neighbour.
For w00 it used the available masks already on the native grid. Validity requires a positive validation mask,
nonzero CT and complete depth-chunk coverage at that XY location. The optional ZIPs preserve the exact masks
and stacks used in November, including the missing-chunk exclusions. The three surfaces can overlap physically.
[PHerc0841 w00 ink labels](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/ink-labels/2.403um-volume-20260319124803/20260918/inklabels.zarr/zarr.json)
