"""v_warp.py NEW_geom.npz OUT.png y0,y1,x0,x1 [scale] : quick look. Ink consensus of X1 (left) and CT 1-2 voxels under the surface (right), both warped to the new chart."""
import sys, numpy as np, cv2
sys.dont_write_bytecode = True
F = '/workdir/pommeret/ink0306/prix_out/fable0358_flanc/'
g = np.load(sys.argv[1]); out = sys.argv[2]; y0, y1, x0, x1 = map(int, sys.argv[3].split(',')); sc = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
sx = np.nan_to_num(g['srcx'][y0:y1, x0:x1], nan=-10); sy = np.nan_to_num(g['srcy'][y0:y1, x0:x1], nan=-10); v = g['valid'][y0:y1, x0:x1]; src = g['src'][y0:y1, x0:x1]
ink = np.nan_to_num(np.load(F + 'maps/X1_cons_rv3tta.npz')['array'].astype(np.float32)); st = np.load(F + 'keep/X1_stack.npy', mmap_mode='r'); ct = np.asarray(st[13:15]).astype(np.float32).mean(0)
wi = cv2.remap(ink, sx, sy, cv2.INTER_LINEAR); wc = cv2.remap(ct, sx, sy, cv2.INTER_LINEAR)
a = 1 - np.clip((wi - 0.2) / 0.5, 0, 1); A = np.stack([a, a, a], -1); A[~v] = (0.8, 0.85, 0.95)
lo, hi = np.percentile(wc[v], [1, 99.5]); c = np.clip((wc - lo) / (hi - lo), 0, 1); C = np.stack([c, c, c], -1); C[~v] = (0.8, 0.85, 0.95)
e = cv2.morphologyEx((src == 2).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0; C[e] = (0.2, 1, 0.2)
for im in (A, C):
    for yy in range(0, y1 - y0, 200): im[yy, ::8] = (1, 0.6, 0)
img = np.concatenate([A, C], 1); img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); cv2.imwrite(out, (img[..., ::-1] * 255).astype(np.uint8)); print(out, img.shape)
