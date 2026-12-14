"""limbview.py PEEL.npz META.npz FRAME.npz OUT_PREFIX [sid] : height map picture of a peeled limb surface and its 3D points (zyx)."""
import sys, numpy as np, cv2
sys.dont_write_bytecode = True
p = np.load(sys.argv[1]); m = np.load(sys.argv[2]); f = np.load(sys.argv[3]); out = sys.argv[4]; sid = int(sys.argv[5]) if len(sys.argv) > 5 else 1
s = int(p['stride']); h = p['heights'][sid - 1].astype(np.float32); A0, A1, B0, B1, C0, C1 = m['box']; ahi = int(m['a_hi'])
ok = np.isfinite(h); print('surface', sid, 'px', int(ok.sum()), 'mm2', round(ok.sum() * s * s * 9.362e-3 ** 2, 1))
ci, bi = np.nonzero(ok); c = ci * s + C0; b = bi * s + B0; a = ahi - h[ok]
print('c range', c.min(), c.max(), 'b range', b.min(), b.max(), 'a range', a.min(), a.max())
P = f['o'][None] + c[:, None] * f['tc'][None] + a[:, None] * f['tr'][None] + b[:, None] * f['n'][None]; np.savez(out + '_pts.npz', P=P.astype(np.float32), c=c, b=b, a=a)
im = np.zeros(h.shape + (3,), np.uint8); v = ((a + 900) / 750 * 255).clip(0, 255).astype(np.uint8); im[ok] = cv2.applyColorMap(v[:, None], cv2.COLORMAP_JET)[:, 0]
for cc in range(-400, 1001, 100): y = (cc - C0) // s; cv2.line(im, (0, y), (8, y), (255, 255, 255), 1); cv2.putText(im, str(cc), (10, y + 4), cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1)
for bb in range(-200, 901, 100): x = (bb - B0) // s; cv2.line(im, (x, 0), (x, 8), (255, 255, 255), 1); cv2.putText(im, str(bb), (x + 2, 18), cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1)
cv2.imwrite(out + '_height.png', im)
