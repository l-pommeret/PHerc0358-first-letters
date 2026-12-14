import sys, numpy as np
sys.dont_write_bytecode = True
T = '/dev/shm/pommeret_fable0358_2/'
peel = np.load(T + 'Bp_peel.npz'); hs = peel['heights']; g = np.load(T + 'S1_geom.npz'); h1 = g['hs'][::2, ::2]; dist = g['dist'][::2, ::2]
A = np.load(T + 'surfink_Bp_thick_reverse.npy', mmap_mode='r')
rows = []
for i in range(1, len(hs)):
    h = hs[i].astype(np.float32); f = np.isfinite(h)
    d = (h - h1[:h.shape[0], :h.shape[1]])[f]; dd = dist[:h.shape[0], :h.shape[1]][f]
    near = dd < 150
    if near.sum() < 500: continue
    ys, xs = np.nonzero(f); v = np.asarray(A[i]).astype(np.float32)[f]
    rows.append((i + 1, int(f.sum()), float(np.median(d[near])), float(np.percentile(d[near], 10)), float(np.percentile(d[near], 90)), int(ys.mean()) * 2, int(xs.mean()) * 2, float(np.nanmean(v > .5)), float(np.median(dd))))
rows.sort(key=lambda r: abs(r[2]))
for r in rows[:25]: print('surf %3d px %6d  dh med %6.1f  p10 %6.1f p90 %6.1f  centre(y,x) %5d %5d  ink %.3f  med dist to S1 %.0f' % r)
