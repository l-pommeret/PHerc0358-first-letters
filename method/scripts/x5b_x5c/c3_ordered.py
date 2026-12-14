"""c3_ordered.py TRFILE BLOCKS.json OUT.json [TAG] : ordered following test, block by block (the test of fable0358_feuille2 / fable0358_signe6, automated).
For each block where the face followed from the signs is more than 3 voxels from the X5 mesh:
  ring  = pixels around the block (20 to 150 px) where all seeds agree and the followed face is on the mesh (|h| < 1) ;
  F     = the face of the mesh, followed again from ONE ring pixel into the block (must give the block depth again) ;
  U, D  = the first air->papyrus face above / below F at that ring pixel, followed into the block the same way ;
  R     = reverse: the passage nearest to the mesh level INSIDE the block (if there is one within 1.5 voxel), followed outwards ; its arrival depth in the ring.
Verdict 'ordered': U and/or D arrive in the block with the same spacing to F as in the ring (within 3 voxels): the whole stack is displaced, the followed face is the
same lamella and X5 is on another one (or on none) in the block.  CT only."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
import tracklib
TR = np.load(sys.argv[1]); blocks = json.load(open(sys.argv[2])); OUT = sys.argv[3]; TAG = sys.argv[4] if len(sys.argv) > 4 else '100'; TOL = float(os.environ.get('TOL', 0.7))
F_ = np.load('keep/A%s_faces.npz' % TAG); UP = F_['up']; DN = F_['dn']; K, H, W = UP.shape
D_ = np.load('keep/DEV_%s.npz' % TAG if not os.environ.get('DEV') else os.environ['DEV']); hc = D_['hc'].astype(np.float32); spread = D_['spread'].astype(np.float32); lab = D_['lab']
MM2 = 9.362e-3 ** 2; res = []
def med(a): return None if a.size == 0 else round(float(np.median(a)), 1)
for bi, b in enumerate(blocks):
    if os.environ.get('ZONEONLY') and b['in_zone'] < 0.3 and not b['touches_signs']: continue
    y0, y1, x0, x1 = max(0, b['y0'] - 260), min(H, b['y1'] + 260), max(0, b['x0'] - 260), min(W, b['x1'] + 260)
    up = UP[:, y0:y1, x0:x1].astype(np.float32); dn = DN[:, y0:y1, x0:x1].astype(np.float32); h = hc[y0:y1, x0:x1]; sp = spread[y0:y1, x0:x1]
    def tg(ht, m):
        g_, t_ = tracklib.gap_thick(np.where(m, ht, np.nan), up, dn); mm = m & np.isfinite(ht)
        return dict(thickness_q25_50_75=[round(float(v), 1) for v in np.percentile(t_[mm], [25, 50, 75])], air_above_q25_50_75=[round(float(v), 1) for v in np.percentile(g_[mm], [25, 50, 75])]) if mm.sum() > 30 else None
    blk = np.zeros(h.shape, bool); sub = lab[b['y0']:b['y1'], b['x0']:b['x1']]; ids = np.bincount(sub[sub > 0]); k = int(ids.argmax()); blk = lab[y0:y1, x0:x1] == k
    dist = ndi.distance_transform_edt(~blk); ring = (dist > 20) & (dist < 150) & np.isfinite(h) & (np.abs(h) < 1.0) & (sp < 1.0)
    r = dict(block=bi, bbox=[b['y0'], b['y1'], b['x0'], b['x1']], mm2=b['mm2'], h_block=b['h_q10_50_90'][1], in_zone=b['in_zone'], signs=b['touches_signs'], ring_px=int(ring.sum()))
    if ring.sum() < 500: r['verdict'] = 'no ring'; res.append(r); print(r, flush=True); continue
    U0 = np.where(np.isfinite(up), up, 1e9); kk = np.abs(U0 - h[None]).argmin(0)      # index of the passage of F in each column
    def nb_face(shift):
        idx = np.clip(kk + shift, 0, K - 1); v = np.take_along_axis(U0, idx[None], 0)[0]; v[(kk + shift < 0) | (kk + shift >= K) | (v > 1e8)] = np.nan; return v
    fu = nb_face(-1); fd = nb_face(+1); out = {}
    for name, f, lo_, hi_ in (('U', fu, -30, -5), ('D', fd, 5, 30)):
        okr = ring & np.isfinite(f) & (f - h > lo_) & (f - h < hi_)
        if okr.sum() < 200: out[name] = None; continue
        off = np.median((f - h)[okr]); cand = okr & (np.abs((f - h) - off) < 1.5); ys, xs = np.nonzero(cand); j = np.argmin(dist[ys, xs]); sd = (int(ys[j]), int(xs[j]), float(f[ys[j], xs[j]]))
        ht, _ = tracklib.track(up, [sd], TOL); inb = blk & np.isfinite(ht); inr = ring & np.isfinite(ht)
        out[name] = dict(ring_body=tg(ht, inr), block_body=tg(ht, inb), seed=[sd[0] + y0, sd[1] + x0, round(sd[2], 1)], ring_offset=round(float(off), 1), ring_arrival=med((ht - h)[inr]), block_reached=round(float(inb.sum() / blk.sum()), 2), block_arrival_rel_mesh=med(ht[inb]), block_spacing_to_F=med((ht - h)[inb]))
    ys, xs = np.nonzero(ring); j = np.argmin(dist[ys, xs]); sd = (int(ys[j]), int(xs[j]), float(h[ys[j], xs[j]])); hf, _ = tracklib.track(up, [sd], TOL); inb = blk & np.isfinite(hf)
    out['F'] = dict(ring_body=tg(hf, ring & np.isfinite(hf)), block_body=tg(hf, inb), seed=[sd[0] + y0, sd[1] + x0, round(sd[2], 1)], block_reached=round(float(inb.sum() / blk.sum()), 2), block_arrival=med(hf[inb]), same_as_consensus=round(float((np.abs(hf - h)[inb] < 1.5).mean()), 2) if inb.any() else None)
    # reverse: the passage nearest to the mesh level inside the block
    near0 = np.take_along_axis(U0, np.abs(U0).argmin(0)[None], 0)[0]; okb = blk & (np.abs(near0) < 1.5) & (np.abs(near0 - h) > 3)
    out['mesh_level_face_in_block'] = round(float(okb.sum() / blk.sum()), 2)
    if okb.sum() > 50:
        e = ndi.distance_transform_edt(okb); j = np.unravel_index(e.argmax(), e.shape); sd = (int(j[0]), int(j[1]), float(near0[j])); hr, _ = tracklib.track(up, [sd], TOL); inr = ring & np.isfinite(hr)
        out['R'] = dict(block_body=tg(hr, blk & np.isfinite(hr) & (np.abs(hr) < 1.5)), seed=[sd[0] + y0, sd[1] + x0, round(sd[2], 1)], ring_reached=round(float(inr.sum() / ring.sum()), 2), ring_arrival=med(hr[inr]), ring_arrival_q25_75=[round(float(v), 1) for v in np.percentile(hr[inr], [25, 75])] if inr.any() else None,
                        block_same_as_mesh=round(float((np.abs(hr)[blk & np.isfinite(hr)] < 1.5).mean()), 2) if (blk & np.isfinite(hr)).any() else None)
    else: out['R'] = None
    r.update(out)
    ordered = [n for n in ('U', 'D') if out.get(n) and out[n]['block_reached'] >= 0.2 and abs(out[n]['block_spacing_to_F'] - out[n]['ring_offset']) < 3.0]
    disord = [n for n in ('U', 'D') if out.get(n) and out[n]['block_reached'] >= 0.2 and abs(out[n]['block_spacing_to_F'] - out[n]['ring_offset']) >= 3.0]
    rev = out['R']; rev_off = rev is not None and rev['ring_reached'] > 0.05 and abs(rev['ring_arrival']) > 3; rev_on = rev is not None and rev['ring_reached'] > 0.05 and abs(rev['ring_arrival']) <= 3
    r['ordered'] = ordered; r['disordered'] = disord
    r['verdict'] = ('A: stack displaced as a whole, X5 off the face' if ordered and not disord and not rev_on else 'B: both faces connect to the face of the signs (bevel)' if rev_on and not ordered else 'C: neighbours do not keep their spacing' if disord and not ordered else 'D: mixed / not decided')
    res.append(r); print(json.dumps(r), flush=True)
json.dump(res, open(OUT, 'w'), indent=1); print('ORDERED_DONE', len(res))
