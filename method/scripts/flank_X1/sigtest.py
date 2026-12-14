"""sigtest.py NAME [K=300] : model-free CT signature under each mark of private/signs_NAME.json.
D_up = mean CT of planes 10-11 (1-2 voxels on the air side of the interface) inside the mark minus in a ring around it ; D_at = same for planes 12-13 (at / just under
the interface). Null: the same mask moved at K random offsets (within 450 px) onto papyrus of the same surface with no reader response (consensus < 0.35), measured
interface >= 60 %. z = (D - mean null) / std null. The mask comes from the reader, so this is not independent evidence of ink: it says whether the CT under a mark
has the signature found under the letters already read blind (brighter just above the interface, darker at it)."""
import sys, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
N = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 300; rng = np.random.default_rng(358)
a = np.nan_to_num(np.load('maps/%s_cons_rv3tta.npz' % N)['array'].astype(np.float32)); g = np.load('keep/%s_geom.npz' % N); S = g['support']; st = np.load('keep/%s_stack.npy' % N, mmap_mode='r')
up = (np.asarray(st[10]).astype(np.float32) + np.asarray(st[11])) / 2; at = (np.asarray(st[12]).astype(np.float32) + np.asarray(st[13])) / 2; blank = (a < 0.35) & g["valid"]; H, W = a.shape
rows = json.load(open('private/signs_%s.json' % N))
def stat(m, ring, sl):
    s = S[sl]; mi = m & s; ri = ring & s
    if mi.sum() < 0.3 * m.sum() or ri.sum() < 200: return None
    return float(up[sl][mi].mean() - up[sl][ri].mean()), float(at[sl][mi].mean() - at[sl][ri].mean())
for r in rows:
    y0, y1, x0, x1 = r['box']; p = 48; y0p, x0p = max(0, y0 - p), max(0, x0 - p); sl = (slice(y0p, min(H, y1 + p)), slice(x0p, min(W, x1 + p))); lab, _ = ndi.label(a[sl] > 0.5)
    cnt = np.bincount(lab[y0 - y0p:y1 - y0p, x0 - x0p:x1 - x0p].ravel()); cnt[0] = 0; m = lab == cnt.argmax(); ring = ndi.binary_dilation(m, iterations=40) & ~ndi.binary_dilation(m, iterations=8)
    d = stat(m, ring & (a[sl] < 0.5), sl); nulls = []
    if d is None: continue
    hh, ww = m.shape; tries = 0
    while len(nulls) < K and tries < 40 * K:
        tries += 1; dy, dx = rng.integers(-450, 451, 2); yy, xx = y0p + dy, x0p + dx
        if yy < 0 or xx < 0 or yy + hh > H or xx + ww > W or (abs(dy) < hh and abs(dx) < ww): continue
        sl2 = (slice(yy, yy + hh), slice(xx, xx + ww))
        if blank[sl2][m].mean() < 0.97 or S[sl2][m].mean() < 0.5: continue
        e = stat(m, ring, sl2)
        if e is not None: nulls.append(e)
    r['D_up'] = round(d[0], 2); r['D_at'] = round(d[1], 2); r['n_null'] = len(nulls)
    if len(nulls) >= 30:
        nu = np.array(nulls); r['z_up'] = round(float((d[0] - nu[:, 0].mean()) / nu[:, 0].std()), 1); r['z_at'] = round(float((d[1] - nu[:, 1].mean()) / nu[:, 1].std()), 1); r['null_up_sd'] = round(float(nu[:, 0].std()), 2); r['null_at_sd'] = round(float(nu[:, 1].std()), 2)
    print(r['n'], r['box'], r['src'], 'D_up %.2f z %s | D_at %.2f z %s | nulls %d' % (d[0], r.get('z_up'), d[1], r.get('z_at'), len(nulls)), flush=True)
json.dump(rows, open('private/signs_%s.json' % N, 'w'), indent=1)
