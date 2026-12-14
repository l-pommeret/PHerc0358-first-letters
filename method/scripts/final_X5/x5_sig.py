"""x5_sig.py TAG [K=200] : model-free CT signature under the signs and under the marks of the grafted places (test of sigtest.py, fable0358_flanc):
D_up = mean CT of planes 10-11 (1-2 voxels on the air side of the interface) inside the mark minus in a ring around it ; D_at = same for planes 12-13.
Null: the same mask moved K times (within 450 px) onto papyrus with no reader response (consensus < 0.35) and a measured interface on at least half of it.
z = (D - mean null) / std null.  The mask comes from the reader (threshold given per item): not independent evidence of ink, only a test of resemblance with the
letters already read blind (brighter just above the interface, darker at it).  Writes private/TAG_signature.json."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from xlib import *
TAG = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 200; rng = np.random.default_rng(358)
a = np.nan_to_num(L(TAG + '_cons_rv3tta')); D = np.load(B + 'keep/%s_derived.npz' % TAG); S = D['measured']; valid = np.load(B + 'keep/%s_meshchart.npz' % TAG)['valid']; H, W = valid.shape; a = a[:H, :W]
st = np.load(B + 'keep/%s_stack.npy' % TAG, mmap_mode='r'); up = (np.asarray(st[10]).astype(np.float32) + np.asarray(st[11])) / 2; at = (np.asarray(st[12]).astype(np.float32) + np.asarray(st[13])) / 2; blank = (a < 0.35) & valid
sz = json.load(open(B + 'private/%s_signs_zone.json' % TAG)); gr = json.load(open(B + 'private/%s_grafts.json' % TAG))
items = [dict(name='sign %d' % s['n'], box=s['box05'], thr=0.5) for s in sz['signs']] + [dict(name='graft mark %d (core %.2f mm2)' % (i + 1, m['core_mm2']), box=m['halo_box_yx'][:2] + m['halo_box_yx'][2:], thr=0.42) for i, m in enumerate(gr['marks'])]
items += [dict(name=n_, box=b_, thr=0.42) for n_, b_ in json.load(open(B + 'private/%s_extra_boxes.json' % TAG)).items()] if os.path.exists(B + 'private/%s_extra_boxes.json' % TAG) else []
def stat(m, ring, sl):
    s = S[sl]; mi = m & s; ri = ring & s
    if mi.sum() < 0.3 * m.sum() or ri.sum() < 200: return None
    return float(up[sl][mi].mean() - up[sl][ri].mean()), float(at[sl][mi].mean() - at[sl][ri].mean())
res = []
for r in items:
    y0, y1, x0, x1 = r['box']; p = 48; y0p, x0p = max(0, y0 - p), max(0, x0 - p); sl = (slice(y0p, min(H, y1 + p)), slice(x0p, min(W, x1 + p)))
    m = np.zeros((sl[0].stop - sl[0].start, sl[1].stop - sl[1].start), bool); m[y0 - y0p:y1 - y0p, x0 - x0p:x1 - x0p] = a[y0:y1, x0:x1] > r['thr']
    if m.sum() < 150: res.append(dict(r, note='mask too small')); continue
    ring = ndi.binary_dilation(m, iterations=40) & ~ndi.binary_dilation(m, iterations=8); d = stat(m, ring & (a[sl] < r['thr']), sl); nulls = []
    if d is None: res.append(dict(r, mask_px=int(m.sum()), measured=round(float(S[sl][m].mean()), 2), note='interface measured on less than 30 % of the mark')); print(res[-1]); continue
    hh, ww = m.shape; tries = 0
    while len(nulls) < K and tries < 60 * K:
        tries += 1; dy, dx = rng.integers(-450, 451, 2); yy, xx = y0p + dy, x0p + dx
        if yy < 0 or xx < 0 or yy + hh > H or xx + ww > W or (abs(dy) < hh and abs(dx) < ww): continue
        sl2 = (slice(yy, yy + hh), slice(xx, xx + ww))
        if blank[sl2][m].mean() < 0.97 or S[sl2][m].mean() < 0.5: continue
        e = stat(m, ring, sl2)
        if e is not None: nulls.append(e)
    o = dict(r, mask_px=int(m.sum()), measured=round(float(S[sl][m].mean()), 2), D_up=round(d[0], 2), D_at=round(d[1], 2), n_null=len(nulls))
    if len(nulls) >= 30: nu = np.array(nulls); o.update(z_up=round(float((d[0] - nu[:, 0].mean()) / nu[:, 0].std()), 1), z_at=round(float((d[1] - nu[:, 1].mean()) / nu[:, 1].std()), 1))
    res.append(o); print(o, flush=True)
json.dump(res, open(B + 'private/%s_signature.json' % TAG, 'w'), indent=1); print('SIG_DONE')
