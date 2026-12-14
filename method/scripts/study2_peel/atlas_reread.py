#!/usr/bin/env python3
"""atlas_reread.py : re-read retained exposed-face atlas stacks (25 planes, plane 12 = interface) after automatic fibre alignment.
For each stack: fibre angle (order-4 estimator) -> rigid rotation -> Reader V3 (reverse) -> map + stroke statistics."""
import os, sys, json, time, glob, fcntl
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']: os.environ[k] = '2'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
T = '/dev/shm/pommeret_fable0358_2'; os.makedirs(T + '/tmp', exist_ok=True); os.makedirs(T + '/cache', exist_ok=True)
os.environ['XDG_CACHE_HOME'] = T + '/cache'; os.environ['TMPDIR'] = T + '/tmp'; os.environ['MPLCONFIGDIR'] = T + '/cache'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, zarr, torch, cv2, psutil
from scipy import ndimage as ndi
from PIL import Image
from fibangle import est
OUT = '/workdir/pommeret/ink0306/prix_out/fable0358_2/atlas_aligned/'
def stroke_stats(mp, valid):
    lab, n = ndi.label((mp > 0.5) & valid); res = dict(ncomp=0, ink_mm2=0.0, stroke_mm2=0.0, nstroke=0)
    if n == 0: return res
    sl = ndi.find_objects(lab)
    for i, s in enumerate(sl, 1):
        m = lab[s] == i; a = int(m.sum())
        if a < 2500: continue                      # < 0.22 mm2
        r = float(ndi.distance_transform_edt(np.pad(m, 1)).max()); S = a / (np.pi * r * r)
        res['ncomp'] += 1; res['ink_mm2'] += a * 9.362e-3 ** 2
        if S > 2.2 and r < 70: res['nstroke'] += 1; res['stroke_mm2'] += a * 9.362e-3 ** 2
    return res
def main():
    from fastink_local import VillaFast
    torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(10 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    m = VillaFast('/people/pommeret/vesuvius/models/reader-v3/reader-v3.pth', amp='fp16', compile=None); p = m.cfg.patch_size
    stacks = sorted(glob.glob('/workdir/pommeret/ink0306/prix_out/fable0358/faces/*/c*.zarr')) + sorted(glob.glob('/workdir/pommeret/ink0306/prix_out/coeur0358_sol/faces/*/c*.zarr'))
    rows = []; t00 = time.time()
    for k, sp in enumerate(stacks):
        name = sp.split('/')[-2] + '_' + os.path.basename(sp)[:-5] + ('_coeur' if 'coeur0358' in sp else '')
        try:
            if psutil.virtual_memory().available < 65 * 2**30: raise RuntimeError('MemAvailable < 65 GiB')
            st = np.asarray(zarr.open(sp, mode='r')[:])
            if st.shape[0] != 25 or st.shape[1] * st.shape[2] < 250 * 250: continue
            valid0 = st[12] > 0
            if valid0.sum() < 60000: continue
            ang, coh = est(st[13], valid0)
            H, W = st.shape[1:]
            if abs(ang) > 2.0:
                c = ((W - 1) / 2, (H - 1) / 2); M = cv2.getRotationMatrix2D(c, ang, 1.0); cs, sn = abs(M[0, 0]), abs(M[0, 1]); W2 = int(H * sn + W * cs) + 2; H2 = int(H * cs + W * sn) + 2
                M[0, 2] += W2 / 2 - c[0]; M[1, 2] += H2 / 2 - c[1]
                vr = cv2.warpAffine(valid0.astype(np.uint8) * 255, M, (W2, H2), flags=cv2.INTER_LINEAR) > 250
                win = np.stack([cv2.warpAffine(st[j], M, (W2, H2), flags=cv2.INTER_LINEAR) for j in range(4, 21)]); win[:, ~vr] = 0
            else:
                vr = valid0; win = st[4:21].copy()
            ph, pw = max(0, p - win.shape[1]), max(0, p - win.shape[2])
            if ph or pw: win = np.pad(win, ((0, 0), (0, ph), (0, pw)))
            w2 = np.ascontiguousarray(win[::-1])
            mp, nt = m.predict(None, 0, window=(w2, w2), overlap=.5, batch=4, tta='mirror4')
            mp = mp[:vr.shape[0], :vr.shape[1]].astype(np.float32) / 255.; mp[~vr] = 0
            fr = float((mp[vr] > 0.5).mean()); ss = stroke_stats(mp, vr)
            old = sp[:-5].rsplit('/', 1); oldp = f"{old[0]}/ink/{old[1]}_rv3_c12_reverse.png"; fr_old = None
            if os.path.exists(oldp):
                o = np.asarray(Image.open(oldp)); fr_old = float((o[valid0] > 127).mean()) if o.shape == valid0.shape else None
            img = (255 * (1 - np.clip((mp - .2) / .5, 0, 1))).astype(np.uint8); img[~vr] = 205
            Image.fromarray(img).save(OUT + name + '.png')
            rows.append(dict(name=name, stack=sp, angle=round(ang, 2), coherence=round(coh, 3), shape=list(vr.shape), valid_mm2=round(float(vr.sum() * 9.362e-3 ** 2), 1), frac=round(fr, 4), frac_unaligned=None if fr_old is None else round(fr_old, 4), **{a: round(b, 2) if isinstance(b, float) else b for a, b in ss.items()}))
            if k % 20 == 0: print('PROGRESS', k, len(stacks), name, rows[-1]['angle'], rows[-1]['frac'], rows[-1]['frac_unaligned'], rows[-1]['stroke_mm2'], round(time.time() - t00), flush=True)
        except Exception as e:
            print('ERR', name, repr(e)[:200], flush=True)
        if k % 40 == 0: json.dump(rows, open(OUT + 'summary.json', 'w'), indent=0)
    json.dump(rows, open(OUT + 'summary.json', 'w'), indent=0); print('REREAD_DONE', len(rows), round(time.time() - t00), flush=True)
if __name__ == '__main__':
    with open(T + '/gpu.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX); main()
