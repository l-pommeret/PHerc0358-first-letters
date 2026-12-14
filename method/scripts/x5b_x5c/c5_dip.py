"""c5_dip.py BLOCKS.json OUT.json [ids...] : layer-transport test across the border of each block (the measure of fable0358_charniere, applied locally).
In the slab straightened on X5, the dip of the CT layering (structure tensor, least squares: s = -J_xz / J_zz, Gaussian 2.5 voxels in depth and 3 px laterally)
is integrated along chart rows (both directions) and chart columns (both directions), from pixels of the ring where the face followed from the signs is on the
mesh (|h| < 1.5), starting AT that face + 2 voxels (inside the lamella), into the block.  No interface, no mesh, no ink: only the orientation of the layers.
For every block pixel reached within 120 px of the start: arrival depth z.  It is compared with the mesh (0) and with the followed face of the block (h + 2).
Control: the same integration between two ring pixels (arrival must be at the followed face there)."""
import sys, json, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
blocks = json.load(open(sys.argv[1])); OUT = sys.argv[2]; ids = [int(a) for a in sys.argv[3:]]
T = np.load('keep/A_thick.npy', mmap_mode='r'); nd, H, W = T.shape; C = nd // 2
D = np.load('keep/DEV_100.npz'); hc = D['hc'].astype(np.float32); lab = D['lab']; res = []
def dipfield(S, axis):
    """S (nd, h, w) float ; returns slope dz/dt of the layers along `axis` (1 = y, 2 = x)."""
    gz = ndi.gaussian_filter1d(S, 1.0, axis=0, order=1); gz = ndi.gaussian_filter(gz, (0, 1.0, 1.0)); gt = ndi.gaussian_filter1d(ndi.gaussian_filter(S, (1.0, 0, 0)), 1.0, axis=axis, order=1)
    sg = (2.5, 3.0, 3.0); Jtz = ndi.gaussian_filter(gt * gz, sg); Jzz = ndi.gaussian_filter(gz * gz, sg); return (-Jtz / np.maximum(Jzz, 1e-3)).astype(np.float32)
def integrate(s, z0, idx):
    """s (nd, n) slope field along one line ; start depth z0 (relative to centre) at index idx[0] ; walk along idx. Returns z at each step."""
    z = z0; out = []
    for a, b in zip(idx[:-1], idx[1:]):
        k = int(np.clip(round(z + C), 0, nd - 1)); sl = float(np.clip(s[k, a], -1.5, 1.5)); z = z + sl * (b - a); out.append(z)
        if abs(z) > C - 4: break
    return out
for bi in ids:
    b = blocks[bi]; y0, y1, x0, x1 = max(0, b['y0'] - 200), min(H, b['y1'] + 200), max(0, b['x0'] - 200), min(W, b['x1'] + 200)
    S = np.asarray(T[:, y0:y1, x0:x1]).astype(np.float32); h = hc[y0:y1, x0:x1]; sub = lab[b['y0']:b['y1'], b['x0']:b['x1']]; k = int(np.bincount(sub[sub > 0]).argmax()); blk = lab[y0:y1, x0:x1] == k
    sx = dipfield(S, 2); sy = dipfield(S, 1); onm = np.isfinite(h) & (np.abs(h) < 1.5) & ~ndi.binary_dilation(blk, iterations=12); hh, ww = h.shape
    zb = []; zc = []       # arrivals in the block (z, h there), control arrivals in the ring (z, h there)
    for i in range(0, hh, 6):
        for direction in (1, -1):
            row_b = np.nonzero(blk[i])[0]
            if len(row_b) == 0: continue
            edge = row_b.min() if direction == 1 else row_b.max(); st = edge - direction * 40
            if st < 0 or st >= ww or not onm[i, st]: continue
            idx = np.arange(st, np.clip(st + direction * 160, 0, ww - 1), direction); zz = integrate(sx[:, i, :], float(h[i, st]) + 2.0, idx)
            for j, z in zip(idx[1:], zz):
                if blk[i, j] and np.isfinite(h[i, j]): zb.append((z, h[i, j] + 2.0))
        # control on the same row: 100 px inside the ring only
        cand = np.nonzero(onm[i])[0]
        for st in cand[::150]:
            idx = np.arange(st, min(ww - 1, st + 100)); 
            if len(idx) < 2 or blk[i, idx].any() or not onm[i, idx[-1]]: continue
            zz = integrate(sx[:, i, :], float(h[i, st]) + 2.0, idx)
            if len(zz) > 0 and len(zz) == len(idx) - 1: zc.append((zz[-1], h[i, idx[-1]] + 2.0))
    for j in range(0, ww, 6):
        for direction in (1, -1):
            col_b = np.nonzero(blk[:, j])[0]
            if len(col_b) == 0: continue
            edge = col_b.min() if direction == 1 else col_b.max(); st = edge - direction * 40
            if st < 0 or st >= hh or not onm[st, j]: continue
            idx = np.arange(st, np.clip(st + direction * 160, 0, hh - 1), direction); zz = integrate(sy[:, :, j], float(h[st, j]) + 2.0, idx)
            for i, z in zip(idx[1:], zz):
                if blk[i, j] and np.isfinite(h[i, j]): zb.append((z, h[i, j] + 2.0))
        cand = np.nonzero(onm[:, j])[0]
        for st in cand[::150]:
            idx = np.arange(st, min(hh - 1, st + 100))
            if len(idx) < 2 or blk[idx, j].any() or not onm[idx[-1], j]: continue
            zz = integrate(sy[:, :, j], float(h[st, j]) + 2.0, idx)
            if len(zz) > 0 and len(zz) == len(idx) - 1: zc.append((zz[-1], h[idx[-1], j] + 2.0))
    zb = np.array(zb).reshape(-1, 2); zc = np.array(zc).reshape(-1, 2)
    r = dict(block=bi, bbox=[b['y0'], b['y1'], b['x0'], b['x1']], h_block=b['h_q10_50_90'][1], arrivals=int(len(zb)), controls=int(len(zc)))
    if len(zb) > 20:
        d1 = np.abs(zb[:, 0] - zb[:, 1]); d0 = np.abs(zb[:, 0] - 2.0); far = np.abs(zb[:, 1] - 2.0) > 4          # only where the two hypotheses differ by more than 4 voxels
        r.update(arrival_minus_followed_q25_50_75=[round(float(v), 1) for v in np.percentile((zb[:, 0] - zb[:, 1])[far], [25, 50, 75])] if far.sum() > 10 else None,
                 arrival_depth_q25_50_75=[round(float(v), 1) for v in np.percentile(zb[far, 0] - 2.0, [25, 50, 75])] if far.sum() > 10 else None,
                 frac_within3_of_followed_face=round(float((d1[far] < 3).mean()), 2) if far.sum() > 10 else None, frac_within3_of_mesh=round(float((d0[far] < 3).mean()), 2) if far.sum() > 10 else None, n_far=int(far.sum()))
    if len(zc) > 5: r.update(control_within2p5=round(float((np.abs(zc[:, 0] - zc[:, 1]) < 2.5).mean()), 2), control_beyond5=round(float((np.abs(zc[:, 0] - zc[:, 1]) > 5).mean()), 2))
    res.append(r); print(json.dumps(r), flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
