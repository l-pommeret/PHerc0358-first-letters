"""c6_dip_sides.py BLOCK_ID : the layer-transport test of c5_dip.py for one block, split by the side from which the layering is carried into the block
(from the left, from the right, from above = north, from below = south).  Same field, same start rule (ring pixels where the followed face is on the mesh, start 2 voxels under it)."""
import sys, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
blocks = json.load(open('private/deviation_blocks_100.json')); bi = int(sys.argv[1]); b = blocks[bi]
T = np.load('keep/A_thick.npy', mmap_mode='r'); nd, H, W = T.shape; C = nd // 2; D = np.load('keep/DEV_100.npz'); hc = D['hc'].astype(np.float32); lab = D['lab']
def dipfield(S, axis):
    gz = ndi.gaussian_filter1d(S, 1.0, axis=0, order=1); gz = ndi.gaussian_filter(gz, (0, 1.0, 1.0)); gt = ndi.gaussian_filter1d(ndi.gaussian_filter(S, (1.0, 0, 0)), 1.0, axis=axis, order=1)
    sg = (2.5, 3.0, 3.0); return (-ndi.gaussian_filter(gt * gz, sg) / np.maximum(ndi.gaussian_filter(gz * gz, sg), 1e-3)).astype(np.float32)
def integrate(s, z0, idx):
    z = z0; out = []
    for a, c in zip(idx[:-1], idx[1:]):
        k = int(np.clip(round(z + C), 0, nd - 1)); z = z + float(np.clip(s[k, a], -1.5, 1.5)) * (c - a); out.append(z)
        if abs(z) > C - 4: break
    return out
y0, y1, x0, x1 = max(0, b['y0'] - 200), min(H, b['y1'] + 200), max(0, b['x0'] - 200), min(W, b['x1'] + 200); S = np.asarray(T[:, y0:y1, x0:x1]).astype(np.float32); h = hc[y0:y1, x0:x1]
sub = lab[b['y0']:b['y1'], b['x0']:b['x1']]; k = int(np.bincount(sub[sub > 0]).argmax()); blk = lab[y0:y1, x0:x1] == k; sx = dipfield(S, 2); sy = dipfield(S, 1); onm = np.isfinite(h) & (np.abs(h) < 1.5) & ~ndi.binary_dilation(blk, iterations=12); hh, ww = h.shape; res = {}
for name, axis, direction in (('from the left (west)', 'x', 1), ('from the right (east)', 'x', -1), ('from above (north)', 'y', 1), ('from below (south)', 'y', -1)):
    zb = []
    rng = range(0, hh, 4) if axis == 'x' else range(0, ww, 4)
    for i in rng:
        line_b = np.nonzero(blk[i] if axis == 'x' else blk[:, i])[0]
        if len(line_b) == 0: continue
        edge = line_b.min() if direction == 1 else line_b.max(); st = edge - direction * 40; n = ww if axis == 'x' else hh
        if st < 0 or st >= n: continue
        if not (onm[i, st] if axis == 'x' else onm[st, i]): continue
        idx = np.arange(st, np.clip(st + direction * 160, 0, n - 1), direction)
        if len(idx) < 2: continue
        zz = integrate(sx[:, i, :] if axis == 'x' else sy[:, :, i], float(h[i, st] if axis == 'x' else h[st, i]) + 2.0, idx)
        for j, z in zip(idx[1:], zz):
            inb = blk[i, j] if axis == 'x' else blk[j, i]; hv = h[i, j] if axis == 'x' else h[j, i]
            if inb and np.isfinite(hv) and abs(hv) > 4: zb.append((z - 2.0, hv))
    zb = np.array(zb).reshape(-1, 2)
    if len(zb) > 20: res[name] = dict(lines_px=int(len(zb)), arrival_depth_q25_50_75=[round(float(v), 1) for v in np.percentile(zb[:, 0], [25, 50, 75])], followed_face_there_q50=round(float(np.median(zb[:, 1])), 1), within3_of_followed_face=round(float((np.abs(zb[:, 0] - zb[:, 1]) < 3).mean()), 2), within3_of_mesh=round(float((np.abs(zb[:, 0]) < 3).mean()), 2))
    else: res[name] = dict(lines_px=int(len(zb)))
    print(name, res[name])
json.dump(res, open('private/dip_by_side_block%d.json' % bi, 'w'), indent=1)
