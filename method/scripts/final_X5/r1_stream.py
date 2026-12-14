"""r1_stream.py OUT.png c1,c2,... : test for the bottom of the fold at row 4. In each section c = const, a streamline of the layer orientation of the CT
(2-D structure tensor in the plane (a, b), gradients at sigma 1.5, tensor at sigma 5 in-plane and 3 along c) is started at the foot of the flank (RB12)
and followed to the right; it is compared with where the lower limb of X3 (W5) begins.  CT only."""
import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
PO = '/workdir/pommeret/ink0306/prix_out/'; K = '/dev/shm/pommeret_fable0358_x5/keep/'
fv = np.load(PO + 'fable0358_avantbeta/keep/FV.npy', mmap_mode='r'); A0, A1, B0, B1, C0, C1 = -1000, 200, -250, 950, -450, 1050
cs = [int(x) for x in sys.argv[2].split(',')]; wa0, wa1, wb0, wb1 = -1000, -350, -250, 60
s = np.load(PO + 'fable0358_flanc/keep/RB12.npz'); RA = s['A']; RS = s['S']; rc0, rc1, rb0, rb1 = s['grid']
abc = np.load(K + 'X3_abc.npy', mmap_mode='r'); lab = np.load(K + 'X3_lab.npz'); mv = np.load(K + 'X3_meshvalid.npy'); sub = (slice(2400, 3700), slice(1500, 3300)); a3 = np.asarray(abc[0][sub]); b3 = np.asarray(abc[1][sub]); c3 = np.asarray(abc[2][sub]); s1 = (lab['src'][sub] == 1) & mv[sub]; sp = lab['support'][sub]
def orient(cc):
    vol = np.asarray(fv[cc - 4 - C0:cc + 5 - C0, wb0 - B0:wb1 - B0, wa0 - A0:wa1 - A0]).astype(np.float32); g = ndi.gaussian_filter(vol, (1.0, 1.5, 1.5)); gb = np.gradient(g, axis=1); ga = np.gradient(g, axis=2)
    Jaa = ndi.gaussian_filter(ga * ga, (3, 5, 5))[4]; Jbb = ndi.gaussian_filter(gb * gb, (3, 5, 5))[4]; Jab = ndi.gaussian_filter(ga * gb, (3, 5, 5))[4]
    th = 0.5 * np.arctan2(2 * Jab, Jaa - Jbb) + np.pi / 2          # direction of least variation = along the layers
    coh = np.hypot(Jaa - Jbb, 2 * Jab) / np.maximum(Jaa + Jbb, 1e-6); return vol[4], np.cos(th), np.sin(th), coh
def stream(ca, sa, p, d0, n=420):
    pts = [p]; d = d0
    for _ in range(n):
        ia = p[0] - wa0; ib = p[1] - wb0
        if not (2 <= ia < wa1 - wa0 - 3 and 2 <= ib < wb1 - wb0 - 3): break
        ta = ndi.map_coordinates(ca, [[ib], [ia]], order=1)[0]; tb = ndi.map_coordinates(sa, [[ib], [ia]], order=1)[0]; t = np.array([ta, tb]); t /= max(np.linalg.norm(t), 1e-6)
        if t @ d < 0: t = -t
        d = 0.7 * d + 0.3 * t; d /= np.linalg.norm(d); p = p + d; pts.append(p)
    return np.array(pts)
n = len(cs); ncol = min(n, 3); nrow = (n + ncol - 1) // ncol; fig, ax = plt.subplots(nrow, ncol, figsize=(13 * ncol, 13 * nrow * (wb1 - wb0) / (wa1 - wa0) + 0.4), squeeze=False)
for k, cc in enumerate(cs):
    img, ca, sa, coh = orient(cc); x = ax[k // ncol, k % ncol]; x.imshow(img, cmap='gray', vmin=40, vmax=200, extent=(wa0, wa1, wb0, wb1), origin='lower', interpolation='nearest')
    row = RA[cc - rc0]; rs = RS[cc - rc0]; bb = np.arange(rb0, rb1); idx = np.nonzero(rs & (bb < 300))[0]; x.plot(row[idx], bb[idx], '.', ms=1.2, color='cyan')
    sel = (np.abs(c3 - cc) < 0.6) & s1; x.plot(a3[sel & sp], b3[sel & sp], '.', ms=1.5, color='red'); x.plot(a3[sel & ~sp], b3[sel & ~sp], '.', ms=1.5, color='orange')
    j0 = idx[0]; foot = np.array([row[j0], bb[j0]], float); up = np.array([row[idx[12]], bb[idx[12]]], float); d0 = foot - up; d0 /= np.linalg.norm(d0)
    for off, col in ((0, 'yellow'), (-3, 'lime'), (-6, 'magenta')):                      # start on the face, then 3 and 6 voxels inside the lamella (normal = d0 turned towards -a ... inside the papyrus)
        nrm = np.array([d0[1], -d0[0]]);  nrm = nrm if nrm[0] < 0 else -nrm; pts = stream(ca, sa, foot + off * (-nrm) * 0 + off * nrm * -1 * 0 + (-off) * nrm, d0); x.plot(pts[:, 0], pts[:, 1], '-', lw=0.8, color=col)
    wst = np.nonzero(sel)[0]
    x.set_xlim(wa0, wa1); x.set_ylim(wb0, wb1); x.set_title('c = %d : flank RB12 (cyan), W5 of X3 (red measured, orange not), streamlines from the foot (yellow: face, lime / magenta: 3 / 6 voxels inside)' % cc, fontsize=8)
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=75); plt.close()
