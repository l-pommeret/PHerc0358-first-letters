"""stateview.py STATE.npz FRAME.npz OUT_PREFIX [OLD_STATE.npz] : picture of a limb state (a colour-coded, seam pixels darker ; red = differs from old by > 3) and 3-D points."""
import sys, numpy as np, cv2
sys.dont_write_bytecode = True
s = np.load(sys.argv[1]); f = np.load(sys.argv[2]); out = sys.argv[3]; A = s['A']; S = s['S']; cls = s['cls']; c0, c1, b0, b1 = map(int, s['grid'])
v = ((A + 950) / 800 * 255).clip(0, 255); v[~S] = 0; im = cv2.applyColorMap(v.astype(np.uint8), cv2.COLORMAP_JET); im[~S] = 0; im[S & (cls == 2)] = im[S & (cls == 2)] // 2
if len(sys.argv) > 4:
    o = np.load(sys.argv[4]); d = np.abs(A - o['A']); bad = S & o['S'] & (d > 3); im[bad] = (255, 255, 255); print('differs > 3 on', bad.sum() * 9.362e-3 ** 2, 'mm2')
for cc in range(c0 - c0 % 100 + 100, c1, 100): y = cc - c0; cv2.line(im, (0, y), (16, y), (255, 255, 255), 1); cv2.putText(im, str(cc), (20, y + 5), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
for bb in range(b0 - b0 % 100 + 100, b1, 100): x = bb - b0; cv2.line(im, (x, 0), (x, 16), (255, 255, 255), 1); cv2.putText(im, str(bb), (x + 2, 34), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
cv2.imwrite(out + '_state.png', cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
ys, xs = np.nonzero(S); c = (ys + c0).astype(np.float64); b = (xs + b0).astype(np.float64); a = A[S].astype(np.float64)
P = f['o'][None] + c[:, None] * f['tc'][None] + a[:, None] * f['tr'][None] + b[:, None] * f['n'][None]
np.savez(out + '_pts.npz', P=P[cls[S] == 1].astype(np.float32), Pseam=P[cls[S] == 2].astype(np.float32)); print('air', (cls[S] == 1).sum(), 'seam', (cls[S] == 2).sum())
