#!/usr/bin/env python3
"""infer_stack.py STACK.npy OUTDIR TAG --centre C [--models rv3,tube] [--faces reverse,forward] [--shuffle] [--offsets 0]
Frozen readers on a (D,H,W) uint8 stack whose index increases into the papyrus. 'reverse' feeds decreasing index.
Writes OUTDIR/TAG_<model>_o<off>_<face>[_shuffle].npz (float16 'array', nan outside valid)."""
import os, sys, argparse, json, time, fcntl, gc
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ[k] = '2'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
T = '/dev/shm/pommeret_fable0358_deroule'; os.makedirs(T + '/tmp', exist_ok=True); os.makedirs(T + '/cache', exist_ok=True)
os.environ['XDG_CACHE_HOME'] = T + '/cache'; os.environ['TMPDIR'] = T + '/tmp'; os.environ['MPLCONFIGDIR'] = T + '/cache'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, psutil
MODEL = {
 'rv3': '/people/pommeret/vesuvius/models/reader-v3/reader-v3.pth',
 'rectina': '/people/pommeret/vesuvius/prix_data/prix13_sol/models/evilaliv3__rectina/m2/ckpt_020000.pth',
 'trace': '/people/pommeret/vesuvius/prix_data/prix2_sol/models/v3B_best.pth',
 'u3d': '/people/pommeret/vesuvius/v4/ckpt/cp/u3d256_s42_26000.pth',
 'tube': '/people/pommeret/vesuvius/v4/ckpt/cp/tube384r28_12000.pth',
}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stack'); ap.add_argument('out'); ap.add_argument('tag')
    ap.add_argument('--centre', type=int, required=True); ap.add_argument('--models', default='rv3')
    ap.add_argument('--faces', default='reverse'); ap.add_argument('--shuffle', action='store_true'); ap.add_argument('--offsets', default='0')
    ap.add_argument('--batch', type=int, default=4); ap.add_argument('--tta', default='mirror4'); ap.add_argument('--rot90', action='store_true'); ap.add_argument('--stride', type=int, default=0); ap.add_argument('--suffix', default='')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    assert os.path.realpath(a.out).startswith(('/dev/shm/pommeret_fable0358_deroule', '/dev/shm/pommeret_fable0358_deroule'))
    from fastink_local import VillaFast
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(9.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    if psutil.virtual_memory().available < 65 * 2**30: raise RuntimeError('MemAvailable < 65 GiB')
    full = np.load(a.stack, mmap_mode='r'); D, H, W = full.shape
    for name in a.models.split(','):
        m = VillaFast(MODEL[name], amp='fp16', compile=None); depth = m.cfg.input_depth; p = m.cfg.patch_size; print('MODEL', name, 'depth', depth, 'patch', p, flush=True)
        for off in map(int, a.offsets.split(',')):
            s = a.centre + off - depth // 2
            assert s >= 0 and s + depth <= D, (s, depth, D)
            win = np.asarray(full[s:s + depth]); valid = np.asarray(full[a.centre]) > 0
            if a.rot90: win = np.ascontiguousarray(np.rot90(win, 1, (1, 2)))
            ph, pw = max(0, p - win.shape[1]), max(0, p - win.shape[2])
            if ph or pw: win = np.pad(win, ((0, 0), (0, ph), (0, pw)))
            for face in a.faces.split(','):
                tag = f"{a.tag}_{name}_o{off:+03d}_{face}" + ('_shuffle' if a.shuffle else '') + ('_r90' if a.rot90 else '') + a.suffix
                if os.path.exists(f"{a.out}/{tag}.npz"): continue
                t0 = time.time(); w2 = win if face == 'forward' else win[::-1]
                perm = np.random.default_rng(358).permutation(depth) if a.shuffle else np.arange(depth)
                w2 = np.ascontiguousarray(w2[perm])
                mp, nt = m.predict(None, 0, window=(w2, w2), overlap=.5, stride=(a.stride or None), batch=a.batch, tta=a.tta)
                mp = mp.astype(np.float32) / 255.
                if a.rot90: mp = np.rot90(mp[:W if not ph else mp.shape[0], :], -1) if False else np.rot90(mp[:win.shape[1]-ph, :win.shape[2]-pw], -1)
                else: mp = mp[:H, :W]
                mp = np.ascontiguousarray(mp); mp[~valid] = np.nan
                np.savez_compressed(f"{a.out}/{tag}.tmp.npz", array=mp.astype(np.float16)); os.replace(f"{a.out}/{tag}.tmp.npz", f"{a.out}/{tag}.npz")
                fr = float(np.nanmean(mp[valid] > 0.5))
                print('MAP_DONE', tag, nt, round(time.time() - t0, 1), 'frac>0.5', round(fr, 4), 'peakGiB', round(torch.cuda.max_memory_reserved() / 2**30, 2), flush=True)
        del m; gc.collect(); torch.cuda.empty_cache()
    print('INFER_DONE', a.tag, flush=True)
if __name__ == '__main__':
    with open(T + '/gpu.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX); main()
