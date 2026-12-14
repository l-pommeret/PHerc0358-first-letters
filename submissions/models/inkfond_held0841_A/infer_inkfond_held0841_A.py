"""infer_inkfond_held0841_A.py -- run the ink model inkfond_held0841_A on a CT stack rendered along a mesh.

Usage
  VILLA_SRC=<villa>/vesuvius/src python infer_inkfond_held0841_A.py STACK.npy OUT_PREFIX \
      --weights inkfond_held0841_A.safetensors --base reader-v3.pth [--faces read,reversed] [--device cuda|cpu]

STACK.npy  (D, H, W) uint8 CT stack sampled along the mesh normals, one pixel = one voxel = 9.362 um, plane index
           increasing INTO the papyrus, plane D // 2 = the surface (D >= 17; the submissions used D = 23 or 25).
OUT_PREFIX writes OUT_PREFIX_<face>.npz with a float16 'array' (H, W) in [0, 1], NaN where plane D // 2 is 0.

What it does (the computation of submission 05 and of the composite of submission 06):
  1. 17 planes are resampled at 8.64 um around the surface (linear in depth, offsets -7.38 ... +7.38 voxels) and each
     plane is resized in its own plane by 9.362 / 8.64 (bilinear), because the model was last trained on a scan at 8.64 um;
  2. the model is Reader V3 (public, MIT; its checkpoint gives the architecture and the pre-processing) whose
     parameters are replaced by those of inkfond_held0841_A.safetensors (strict check: no unexpected key; the only
     missing keys are the '.all_modules.' aliases of the same tensors);
  3. 'read' feeds the planes from the deepest to the surface (the order in which Reader V3 reads this scroll),
     'reversed' feeds the opposite order (control);
  4. villa's robust normalisation, 384-px tiles, overlap 0.5, Hann blending, mean of the four mirror flips
     (fp16 on GPU, fp32 on CPU), via ReaderV3 of reproduce/src/readerv3.py;
  5. the map is resized back to (H, W) (bilinear).
"""
import argparse, os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', '..', 'reproduce', 'src')))
import numpy as np, cv2, torch
from safetensors.torch import load_file

NATIVE_UM, TARGET_UM, DEPTH = 9.362, 8.64, 17


def resample(full, depth=DEPTH, target=TARGET_UM):
    """Same maths as the original run: planes at c + (k - depth // 2) * target / native, then in-plane resize."""
    c = full.shape[0] // 2
    z = (np.arange(depth) - depth // 2) * target / NATIVE_UM + c
    lo = np.floor(z).astype(int); fr = z - lo
    assert lo.min() >= 0 and lo.max() + 1 < full.shape[0], 'stack too thin for 17 planes at 8.64 um'
    h, w = full.shape[1:]; nh, nw = round(h * NATIVE_UM / target), round(w * NATIVE_UM / target)
    win = np.empty((depth, nh, nw), np.uint8)
    for k in range(depth):
        q = full[lo[k]].astype(np.float32) * (1 - fr[k]) + full[lo[k] + 1].astype(np.float32) * fr[k]
        win[k] = np.clip(cv2.resize(q, (nw, nh), interpolation=cv2.INTER_LINEAR) + .5, 0, 255).astype(np.uint8)
    return win, z - c


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stack'); ap.add_argument('out_prefix')
    ap.add_argument('--weights', required=True, help='inkfond_held0841_A.safetensors (release asset of this repository)')
    ap.add_argument('--base', required=True, help='public Reader V3 checkpoint reader-v3.pth (architecture and pre-processing)')
    ap.add_argument('--faces', default='read,reversed')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--batch', type=int, default=4)
    a = ap.parse_args()
    from readerv3 import ReaderV3
    full = np.load(a.stack, mmap_mode='r'); D, H, W = full.shape
    valid = np.asarray(full[D // 2]) > 0
    win, offsets = resample(full)
    print('stack', full.shape, '-> model input', win.shape, 'offsets', np.round(offsets, 2).tolist(), flush=True)
    m = ReaderV3(a.base, amp='fp16' if a.device.startswith('cuda') else 'fp32', device=a.device)
    state = load_file(a.weights)
    res = m.model.load_state_dict(state, strict=False)
    assert not res.unexpected_keys and all('.all_modules.' in k for k in res.missing_keys), res
    assert m.cfg.input_depth == DEPTH and m.cfg.patch_size == 384, (m.cfg.input_depth, m.cfg.patch_size)
    for face in a.faces.split(','):
        t0 = time.time()
        vol = np.ascontiguousarray(win[::-1] if face == 'read' else win)
        mp, nt = m.predict((vol, vol), overlap=.5, batch=a.batch, tta='mirror4')
        mp = cv2.resize(mp.astype(np.float32) / 255, (W, H), interpolation=cv2.INTER_LINEAR)
        mp[~valid] = np.nan
        np.savez_compressed(f'{a.out_prefix}_{face}.npz', array=mp.astype(np.float16))
        print('MAP_DONE', face, nt, 'tiles', round(time.time() - t0, 1), 's', 'mean', round(float(np.nanmean(mp)), 4), flush=True)


if __name__ == '__main__':
    main()
