"""geomdiag.py GEOM.npz STACK.npy OUT_PREFIX : metric audit of a chart (stretch / shear from the 3D position field Q, smoothed) and
fibre-angle field of the interface plane, block by block. To separate 'flattening distortion' from 'the sheet itself is bent'."""
import sys, numpy as np, json
sys.dont_write_bytecode = True
sys.path.insert(0, '/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts')
from flib import *
g = np.load(sys.argv[1]); st = np.load(sys.argv[2], mmap_mode='r'); out = sys.argv[3]
Q = g['Q'].astype(np.float32); V = g['valid']; S = g['support']; H, W = V.shape
ds = 8; Vs = erode(V, 10)
Qs = np.stack([nconv(Q[i], V, 16)[::ds, ::ds] for i in range(3)]); v8 = Vs[::ds, ::ds]
dr = np.gradient(Qs, axis=1) / ds; dc = np.gradient(Qs, axis=2) / ds
lr = np.linalg.norm(dr, axis=0); lc = np.linalg.norm(dc, axis=0); cosang = (dr * dc).sum(0) / np.maximum(lr * lc, 1e-6); shear = np.degrees(np.arcsin(np.clip(cosang, -1, 1)))
# fibre angle: order-2 moments of gradient restricted to near-horizontal structures (|angle| < 35 deg): direction of the 'horizontal' fibre family
a = np.asarray(st[13]).astype(np.float32); gq = gb(a, 2.0); gx = cv2.Sobel(gq, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(gq, cv2.CV_32F, 0, 1, ksize=3)
th = np.arctan2(gy, gx); w = np.hypot(gx, gy); w = np.minimum(w, np.percentile(w[Vs][::13], 99))
c4 = gb(w * np.cos(4 * th), 60); s4 = gb(w * np.sin(4 * th), 60); n4 = gb(w, 60)
ang4 = np.degrees(np.arctan2(s4, c4)) / 4; coh = np.hypot(c4, s4) / np.maximum(n4, 1e-6)       # weave angle modulo 90, in (-22.5, 22.5]... (-45,45]
np.savez_compressed(out + '_geomdiag.npz', lr=lr.astype(np.float32), lc=lc.astype(np.float32), shear=shear.astype(np.float32), v8=v8, ang4=ang4[::ds, ::ds].astype(np.float32), coh=coh[::ds, ::ds].astype(np.float32), Qs=Qs)
B = 400; rows = []
for r0 in range(0, H, B):
    line = []
    for c0 in range(0, W, B):
        m = v8[r0 // ds:(r0 + B) // ds, c0 // ds:(c0 + B) // ds]
        if m.mean() < 0.4: line.append('      .       '); continue
        sl = (slice(r0 // ds, (r0 + B) // ds), slice(c0 // ds, (c0 + B) // ds))
        line.append('%5.2f/%5.2f/%+4.0f' % (np.median(lr[sl][m]), np.median(lc[sl][m]), np.median(shear[sl][m])))
    rows.append(' | '.join(line))
print('stretch rows / stretch cols / shear(deg) per 400-px block'); print('\n'.join(rows))
rows = []
for r0 in range(0, H, B):
    line = []
    for c0 in range(0, W, B):
        m = v8[r0 // ds:(r0 + B) // ds, c0 // ds:(c0 + B) // ds]
        if m.mean() < 0.4: line.append('     .    '); continue
        sl = (slice(r0 // ds, (r0 + B) // ds), slice(c0 // ds, (c0 + B) // ds)); A = ang4[::ds, ::ds][sl][m]; Cc = coh[::ds, ::ds][sl][m]
        line.append('%+5.1f(%.2f)' % (np.degrees(np.angle(np.mean(np.exp(1j * np.radians(4 * A))))) / 4, np.median(Cc)))
    rows.append(' | '.join(line))
print('weave angle of gradient (deg, mod 90; fibre direction = same value) and coherence per block'); print('\n'.join(rows))
