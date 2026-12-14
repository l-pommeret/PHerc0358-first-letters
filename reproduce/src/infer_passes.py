"""infer_passes.py STACK.npy OUTDIR TAG WEIGHTS --centre C [--passes ...]
Frozen Reader V3 on a (D, H, W) uint8 stack whose index increases into the papyrus, 17 planes centred on plane C + offset.
A pass is face:offset[:r90][:shuffle]
  face 'reverse' feeds the planes from the deepest to the surface (the order of the submitted image), 'forward' the
  reversed depth order (control); offset shifts the 17-plane window by that many voxels; r90 rotates the input by 90
  degrees in its plane (and the output back); shuffle permutes the 17 planes at random (fixed seed 358, control).
Writes OUTDIR/TAG_rv3_o<off>_<face>[_shuffle][_r90].npz (float16 'array' in [0, 1], NaN outside the mesh).
(Same computation as method/scripts/final_X5/infer_stack.py: batch 4, overlap 0.5, four mirror test-time flips, fp16.)"""
import os, sys, argparse, time, gc
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ[k] = '2'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch

PASSES_X5 = ('reverse:0,forward:0,reverse:-2,reverse:2,reverse:0:r90,reverse:0:shuffle,'
             'forward:-2,forward:2,forward:0:r90')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stack'); ap.add_argument('out'); ap.add_argument('tag'); ap.add_argument('weights')
    ap.add_argument('--centre', type=int, required=True); ap.add_argument('--passes', default=PASSES_X5)
    ap.add_argument('--batch', type=int, default=4); ap.add_argument('--tta', default='mirror4')
    ap.add_argument('--gpu-mem-gib', type=float, default=float(os.environ.get('GPU_MEM_GIB', '9.5')))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from readerv3 import ReaderV3
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    full = np.load(a.stack, mmap_mode='r'); D, H, W = full.shape
    m = ReaderV3(a.weights, amp='fp16'); depth = m.cfg.input_depth; p = m.cfg.patch_size
    print('Reader V3: input depth', depth, 'patch', p, 'GPU', torch.cuda.get_device_name(0), flush=True)
    for spec in a.passes.split(','):
        parts = spec.split(':'); face, off = parts[0], int(parts[1]); rot90 = 'r90' in parts[2:]; shuffle = 'shuffle' in parts[2:]
        tag = f"{a.tag}_rv3_o{off:+03d}_{face}" + ('_shuffle' if shuffle else '') + ('_r90' if rot90 else '')
        if os.path.exists(f"{a.out}/{tag}.npz"): print('exists', tag, flush=True); continue
        s = a.centre + off - depth // 2
        assert s >= 0 and s + depth <= D, (s, depth, D)
        win = np.asarray(full[s:s + depth]); valid = np.asarray(full[a.centre]) > 0
        if rot90: win = np.ascontiguousarray(np.rot90(win, 1, (1, 2)))
        ph, pw = max(0, p - win.shape[1]), max(0, p - win.shape[2])
        if ph or pw: win = np.pad(win, ((0, 0), (0, ph), (0, pw)))
        t0 = time.time(); w2 = win if face == 'forward' else win[::-1]
        perm = np.random.default_rng(358).permutation(depth) if shuffle else np.arange(depth)
        w2 = np.ascontiguousarray(w2[perm])
        mp, nt = m.predict((w2, w2), overlap=.5, batch=a.batch, tta=a.tta)
        mp = mp.astype(np.float32) / 255.
        if rot90: mp = np.rot90(mp[:win.shape[1] - ph, :win.shape[2] - pw], -1)
        else: mp = mp[:H, :W]
        mp = np.ascontiguousarray(mp); mp[~valid] = np.nan
        np.savez_compressed(f"{a.out}/{tag}.tmp.npz", array=mp.astype(np.float16)); os.replace(f"{a.out}/{tag}.tmp.npz", f"{a.out}/{tag}.npz")
        fr = float(np.nanmean(mp[valid] > 0.5))
        print('MAP_DONE', tag, nt, 'patches', round(time.time() - t0, 1), 's  frac>0.5', round(fr, 4), 'peakGiB', round(torch.cuda.max_memory_reserved() / 2**30, 2), flush=True)
        del win, w2, mp; gc.collect()
    del m; gc.collect(); torch.cuda.empty_cache()
    print('INFER_DONE', a.tag, flush=True)


if __name__ == '__main__':
    main()
