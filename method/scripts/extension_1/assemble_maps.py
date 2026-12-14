"""assemble_maps.py OUT_PREFIX MODE T=TAG B=TAG R=TAG L=TAG : global canvas (chart coordinates of X5b, y -1500..5200, x -1600..7000) assembled from the four
directional windows, at the level of the MAPS (each window is rendered and read for itself; the old chart keeps the maps of fable0358_x5b where it has them).
 MODE = cert  : new pixels kept only where certify.py says `linked` (keep/TAG_cert.npz) ;
 MODE = explo : every followed pixel is kept (exploration, lamella not certified).
A new pixel is taken from the window whose sector contains it (sectors cut along the diagonals leaving the corners of the rectangle y 1450..2700, x 2000..4000).
Writes OUT_PREFIX_geo.npz : valid, status (1 old chart ; 2 new, linked, near the old chart or ordered return test passed ; 5 filled hole of such a part ; 6 new, linked, far, return test unclear or not run ; 7 new, linked, far, return test FAILS ; 3 exploration), src (window), expo, ct (uint8, CT 1-2 voxels under the face), P (float32)
and OUT_PREFIX_<map>.npz for every map suffix found for all windows."""
import sys, os
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lib import *
Y0, Y1, X0, X1 = -1500, 5200, -1600, 7000; H, W = Y1 - Y0, X1 - X0
out, mode = sys.argv[1], sys.argv[2]; wins = dict(a.split('=') for a in sys.argv[3:]); code = dict(T=1, B=2, R=3, L=4)
XM = '/workdir/pommeret/ink0306/prix_out/fable0358_x5b/sauve_shm/maps/XK_'
SUF = {'rv3_o+00_reverse': 'rv3_o+00_reverse', 'rv3_o+00_forward': 'rv3_o+00_forward', 'rv3_o+00_reverse_shuffle': 'rv3_o+00_reverse_shuffle', 'rv3_o-02_reverse': 'rv3_o-02_reverse', 'rv3_o+02_reverse': 'rv3_o+02_reverse',
       'rv3_o+00_reverse_r90': 'rv3_o+00_reverse_r90', 'rv3_o-04_reverse': 'rv3_o-04_reverse', 'rv3_o+04_reverse': 'rv3_o+04_reverse', 'tube_o+00_reverse': 'tube_o+00_reverse', 'tube_o+00_forward': 'tube_o+00_forward',
       'u3d_o+00_reverse': 'u3d_o+00_reverse', 'u3d_o+00_forward': 'u3d_o+00_forward', 'trace_o+00_reverse': 'trace_o+00_reverse', 'trace_o+00_forward': 'trace_o+00_forward', 'cons_rv3tta': 'cons_rv3tta'}
yy, xx = np.meshgrid(np.arange(Y0, Y1, dtype=np.float32), np.arange(X0, X1, dtype=np.float32), indexing='ij')
big = np.stack([1450 - yy, yy - 2700, xx - 4000, 2000 - xx]); sect = (np.argmax(big, axis=0) + 1).astype(np.uint8); sect[big.max(0) < 0] = 0; del yy, xx, big
g = np.load(f'{T0}/keep/XK_meshchart.npz'); h0, w0 = g['valid'].shape; core = (slice(-Y0, -Y0 + h0), slice(-X0, -X0 + w0))
valid = np.zeros((H, W), bool); status = np.zeros((H, W), np.uint8); src = np.zeros((H, W), np.uint8); expo = np.full((H, W), 255, np.uint8); ct = np.zeros((H, W), np.uint8); P = np.full((3, H, W), np.nan, np.float32)
valid[core] = g['valid']; status[core][g['valid']] = 1; P[(slice(None),) + core] = np.where(g['valid'], g['P'], np.nan)
if os.path.exists(f'{T0}/keep/XK_ct.npy'):       # the old chart rendered once for itself (same code): CT under the face and exposure everywhere on it
    ct[core] = np.where(g['valid'], np.load(f'{T0}/keep/XK_ct.npy'), 0); expo[core] = np.where(g['valid'], np.load(f'{T0}/keep/XK_expo.npz')['cls'], 255)
BT = {}
bf = '/workdir/pommeret/ink0306/prix_out/fable0358_deroule/private/bt_grid.jsonl'
if mode == 'cert' and os.path.exists(bf):
    import json
    for l in open(bf):
        d = json.loads(l); BT[d['name']] = d['verdict']
sel = {}
for k, tag in wins.items():
    c = np.load(f'{T0}/keep/{tag}_chart.npz'); y0, y1, x0, x1 = [int(t) for t in c['win']]; sl = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0)); V = c['valid']; newp = V & ((c['it'] > 0) | c['filled'])
    e = np.load(f'{T0}/keep/{tag}_expo.npz')['cls']; cp = np.load(f'{T0}/keep/{tag}_ct.npy')
    if mode == 'cert':
        lk = np.load(f'{T0}/keep/{tag}_cert.npz')['linked']; lk = ndi.binary_closing(lk | (V & (c['it'] == 0) & ~c['filled']), iterations=3) & V     # filled holes inside the linked part go with it
        take = newp & lk
    else: take = newp
    insec = (sect[sl] == code[k]) | (sect[sl] == 0); m = take & insec & ~valid[sl]
    lev = np.full(V.shape, 2 if mode == 'cert' else 3, np.uint8)
    if mode == 'cert':      # level of the linked pixels: 2 = near the old chart (< 200 px) or in a cell whose ordered return test passes ; 6 = far, return test unclear / no arrival / not run ; 7 = far, return test fails
        oldc = V & (c['it'] == 0) & ~c['filled']; dist = ndi.distance_transform_edt(~oldc); far = dist >= 200; lev[far] = 6
        yy_, xx_ = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing='ij'); cy = (np.floor(yy_ / 300) * 300).astype(int); cx = (np.floor(xx_ / 300) * 300).astype(int)
        for name, v in BT.items():
            w_, a_, b_ = name[1:].split('_')
            if w_ != tag: continue
            cell = far & (cy == int(a_)) & (cx == int(b_)); lev[cell] = 2 if v == 'PASS' else (7 if v == 'FAIL' else 6)
        del yy_, xx_, cy, cx
    valid[sl] |= m; st = status[sl]; st[m] = np.where(c['filled'][m] & (lev[m] == 2), 5, lev[m]); sr = src[sl]; sr[m] = code[k]
    for i in range(3): P[i][sl][m] = c['P'][i][m]
    # exposure and CT: for the old chart too (taken from the first window that renders it), since x5b did not keep them
    oldm = V & (c['it'] == 0) & ~c['filled'] & (status[sl] == 1) & (expo[sl] == 255); ex = expo[sl]; ex[m | oldm] = e[m | oldm]; cc = ct[sl]; cc[m | oldm] = cp[m | oldm]
    sel[k] = (sl, m, oldm, tag); print(k, tag, 'new mm2 %.1f' % (m.sum() * MM2), 'old rendered here %.1f' % (oldm.sum() * MM2), flush=True)
np.savez_compressed(out + '_geo.npz', valid=valid, status=status, src=src, expo=expo, ct=ct, P=P, win=np.array([Y0, Y1, X0, X1]))
print('global', mode, 'old %.1f mm2' % ((status == 1).sum() * MM2), 'new %.1f mm2' % ((status >= 2).sum() * MM2), 'old chart without exposure/CT %.1f mm2' % (((status == 1) & (expo == 255)).sum() * MM2))
for suf, xs in SUF.items():
    fns = {k: f'{T0}/maps/{tag}_{suf}.npz' for k, tag in wins.items()}
    if not any(os.path.exists(f) for f in fns.values()): continue
    if not all(os.path.exists(f) for f in fns.values()) and not suf.startswith(('tube', 'u3d', 'trace')): continue       # the other readers may be run on some windows only
    M = np.full((H, W), np.nan, np.float16)
    if os.path.exists(XM + xs + '.npz'): a = np.load(XM + xs + '.npz')['array']; M[core] = a[:h0, :w0]
    for k, (sl, m, oldm, tag) in sel.items():
        if not os.path.exists(fns[k]): continue
        a = np.load(fns[k])['array']; mm = M[sl]; mm[m] = a[m]
        need = oldm & ~np.isfinite(mm); mm[need] = a[need]        # old chart: the map of fable0358_x5b when it exists, else this window's
    M[~valid] = np.nan; np.savez_compressed(f'{out}_{suf}.npz', array=M); print('map', suf, 'frac>0.5 new %.4f' % np.nanmean(M[status >= 2].astype(np.float32) > 0.5), flush=True)
