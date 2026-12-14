"""c1_vccheck.py VC_DIR STACK.npy x0 y0 OUT.json : slices rendered by the official tool vc_render_tifxyz (remote public volume + the tifxyz alone) against the planes of
our stack over the same crop: best-matching plane of our stack for each official slice, correlation, mean absolute difference, per region (flank side / W5 side)."""
import sys, json, glob, numpy as np, tifffile
d, stp, x0, y0, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
st = np.load(stp, mmap_mode='r'); fs = sorted(glob.glob(d + '/*.tif')); res = dict(tool='vc_render_tifxyz (VC3D AppImage 66cb7c4), remote public volume, crop x %d y %d' % (x0, y0), slices={})
lab = np.load('keep/X6_labels.npz')['src'].copy(); g_ = np.load('keep/X6_geom.npz'); lab[g_['graft']] = 5; lab[g_['graft4']] = 6    # 5 = grafted plate, 6 = grafted bottom of the fold at row 4
for f in fs:
    a = tifffile.imread(f).astype(np.float32); h, w = a.shape; best = None
    for k in range(st.shape[0]):
        b = np.asarray(st[k, y0:y0 + h, x0:x0 + w]).astype(np.float32); m = (b > 1) & (a > 0)
        c = np.corrcoef(a[m], b[m])[0, 1]
        if best is None or c > best[1]: best = (k, float(c), float(np.abs(a[m] - b[m]).mean()), int(m.sum()))
    k = best[0]; b = np.asarray(st[k, y0:y0 + h, x0:x0 + w]).astype(np.float32); m = (b > 1) & (a > 0); s = lab[y0:y0 + h, x0:x0 + w]
    reg = {n: round(float(np.corrcoef(a[m & (s == v)], b[m & (s == v)])[0, 1]), 4) for n, v in (('W5', 1), ('flank', 2), ('grafted plate', 5), ('grafted row-4 band', 6)) if (m & (s == v)).sum() > 1000}
    res['slices'][f.split('/')[-1]] = dict(my_plane=k, corr=round(best[1], 4), mean_abs_diff=round(best[2], 2), pixels=best[3], corr_by_side=reg, official_valid_px=int((a > 0).sum()), my_valid_px=int((b > 1).sum()))
    print(f.split('/')[-1], res['slices'][f.split('/')[-1]])
json.dump(res, open(out, 'w'), indent=1)
