"""c11_twosided.py [TAG=100] [TOL=0.7] : fourth CT test, block by block: is the followed face of the block reached from OPPOSITE sides?
For each block of private/deviation_blocks_100.json: ring = pixels 20 to 150 px around the block where the 12 seeds agree (spread < 1) and the followed face is on the mesh (|h| < 1).
The ring is cut in four sectors seen from the centre of the block's box (west, east, north, south; sector = larger of |dx|/half-width and |dy|/half-height).  From each sector alone
(seeds: every 8th ring pixel of the sector, at the consensus depth), the air->papyrus face is followed (tracklib.track, same rule as everywhere) inside that sector and the block only:
every path into the block enters through that side.  A side CONFIRMS if it reaches at least half of the block pixels that the whole-chart following reached and if at least 80 % of
its arrivals are within 1.5 voxels of the whole-chart consensus.  A side CONTRADICTS if it reaches at least 30 % of the block and at least 50 % of its arrivals are within 1.5 voxels of the MESH.
T4 = two opposite sides confirm (west and east, or north and south) and no side contradicts.   CT only.  -> private/blocks_twosided_<TAG>.json"""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
import tracklib
TAG = sys.argv[1] if len(sys.argv) > 1 else '100'; TOL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
blocks = json.load(open('private/deviation_blocks_100.json')); F_ = np.load('keep/A%s_faces.npz' % TAG); UP = F_['up']; K, H, W = UP.shape
D_ = np.load('keep/DEV_100.npz'); hc = D_['hc'].astype(np.float32); spread = D_['spread'].astype(np.float32); lab = D_['lab']; res = []
for bi, b in enumerate(blocks):
    y0, y1, x0, x1 = max(0, b['y0'] - 200), min(H, b['y1'] + 200), max(0, b['x0'] - 200), min(W, b['x1'] + 200)
    up = UP[:, y0:y1, x0:x1].astype(np.float32); h = hc[y0:y1, x0:x1]; sp = spread[y0:y1, x0:x1]
    sub = lab[b['y0']:b['y1'], b['x0']:b['x1']]; k = int(np.bincount(sub[sub > 0]).argmax()); blk = lab[y0:y1, x0:x1] == k; dist = ndi.distance_transform_edt(~blk)
    ring = (dist > 20) & (dist < 150) & np.isfinite(h) & (np.abs(h) < 1.0) & (sp < 1.0); inb = blk & np.isfinite(h)
    cy, cx = (b['y0'] + b['y1']) / 2 - y0, (b['x0'] + b['x1']) / 2 - x0; hy, hx = (b['y1'] - b['y0']) / 2, (b['x1'] - b['x0']) / 2
    yy, xx = np.mgrid[0:h.shape[0], 0:h.shape[1]]; u = (xx - cx) / hx; v = (yy - cy) / hy
    sect = np.where(np.abs(u) >= np.abs(v), np.where(u < 0, 0, 1), np.where(v < 0, 2, 3)); r = dict(block=bi, mm2=b['mm2'], h_block=b['h_q10_50_90'][1], sides={})
    for si, name in enumerate(('west', 'east', 'north', 'south')):
        rs = ring & (sect == si); ys, xs = np.nonzero(rs)
        if len(ys) < 300: r['sides'][name] = dict(ring_px=int(len(ys))); continue
        seeds = [(int(a), int(c), float(h[a, c])) for a, c in zip(ys[::8], xs[::8])]; allow = (blk | ndi.binary_dilation(blk, iterations=4)) | ((sect == si) & (dist < 160))
        ht, _ = tracklib.track(up, seeds, TOL, allow=allow); got = inb & np.isfinite(ht)
        d = dict(ring_px=int(len(ys)), reached=round(float(got.sum() / max(1, inb.sum())), 2))
        if got.sum() > 30: d.update(same_as_consensus=round(float((np.abs(ht - h)[got] < 1.5).mean()), 2), at_mesh_level=round(float((np.abs(ht[got]) < 1.5).mean()), 2), arrival_q25_50_75=[round(float(x), 1) for x in np.percentile(ht[got], [25, 50, 75])])
        d['confirms'] = bool(d['reached'] >= 0.5 and d.get('same_as_consensus', 0) >= 0.8); d['contradicts'] = bool(d['reached'] >= 0.3 and d.get('at_mesh_level', 0) >= 0.5); r['sides'][name] = d
    c = {n: r['sides'][n].get('confirms', False) for n in r['sides']}; r['confirming_sides'] = [n for n in c if c[n]]; r['contradicting_sides'] = [n for n in r['sides'] if r['sides'][n].get('contradicts', False)]
    r['T4_two_opposite_sides'] = bool(((c['west'] and c['east']) or (c['north'] and c['south'])) and not r['contradicting_sides']); res.append(r)
    print(bi, b['mm2'], 'h=%+.1f' % r['h_block'], 'T4' if r['T4_two_opposite_sides'] else '--', 'confirm', r['confirming_sides'], 'contradict', r['contradicting_sides'], {n: (r['sides'][n].get('reached'), r['sides'][n].get('same_as_consensus'), r['sides'][n].get('at_mesh_level')) for n in r['sides']}, flush=True)
json.dump(res, open('private/blocks_twosided_%s%s.json' % (TAG, '' if TOL == 0.7 else '_tol%02d' % int(TOL * 10)), 'w'), indent=1); print('TWOSIDED_DONE', sum(r['T4_two_opposite_sides'] for r in res))
