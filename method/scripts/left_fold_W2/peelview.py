"""peelview.py CHART.npz PEEL.npz OUT_PREFIX [half] : 3D positions of peeled surface 1 (stride grid) + height picture."""
import sys, numpy as np, cv2
sys.dont_write_bytecode = True
g = np.load(sys.argv[1]); pe = np.load(sys.argv[2]); out = sys.argv[3]; half = int(sys.argv[4]) if len(sys.argv) > 4 else 56
s = int(pe['stride']); h = pe['heights'][0].astype(np.float32); P = g['P'][:, ::s, ::s]; N = g['N'][:, ::s, ::s].astype(np.float32)
hh = h[:P.shape[1], :P.shape[2]]; m = np.isfinite(hh); Q = P - np.where(m, hh - half, 0)[None] * N
np.savez_compressed(out + '_surf.npz', Q=Q.astype(np.float32), valid=m, h=hh)
im = np.zeros(m.shape + (3,), np.uint8); v = np.clip((hh - half) * 4 + 128, 0, 255); im[..., 0] = np.where(m, 255 - v, 0); im[..., 2] = np.where(m, v, 0); im[..., 1] = np.where(m, 90, 0)
gv = g['valid'][::s, ::s]; im[(~m) & gv] = (40, 40, 40)
smin = int(g['smin']); x0 = (-smin) // s; cv2.line(im, (x0, 0), (x0, im.shape[0] - 1), (255, 255, 255), 1)
cv2.imwrite(out + '_height.png', im)
print('support px', int(m.sum()), 'mm2', m.sum() * (s * 9.362e-3) ** 2, 'left of s=0:', int(m[:, :x0].sum()) * (s * 9.362e-3) ** 2, 'mm2; leftmost col per row band:')
for r in range(0, m.shape[0], 50):
    c = np.nonzero(m[r:r + 50].any(0))[0]; print('  off', r * s + int(g['off0']), 's min', (c.min() * s + smin) if len(c) else None, 's max', (c.max() * s + smin) if len(c) else None)
