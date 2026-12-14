"""e3_patchsec.py OUT.png c1,c2,.. [a0,a1,b0,b1] : CT sections with the hinge model of s1_patch.py (colour = label) over the X3 surface (thin white)."""
import sys, numpy as np
sys.dont_write_bytecode = True
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
PO = '/workdir/pommeret/ink0306/prix_out/'; K = '/dev/shm/pommeret_fable0358_x5/keep/'
fv = np.load(PO + 'fable0358_avantbeta/keep/FV.npy', mmap_mode='r'); A0, A1, B0, B1, C0, C1 = -1000, 200, -250, 950, -450, 1050
cs = [int(x) for x in sys.argv[2].split(',')]; win = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [-750, 100, -120, 480]
p = np.load(K + (sys.argv[4] if len(sys.argv) > 4 else 'patch.npz')); PA, PB, LB = p['PA'], p['PB'], p['LB']; CLO, CHI, SFL, SRI = p['box']
abc = np.load(K + 'X3_abc.npy', mmap_mode='r'); sub = (slice(1100, 3700), slice(1100, 3300)); a = np.asarray(abc[0][sub]); b = np.asarray(abc[1][sub]); c = np.asarray(abc[2][sub])
n = len(cs); ncol = min(n, 3); nrow = (n + ncol - 1) // ncol; fig, ax = plt.subplots(nrow, ncol, figsize=(11 * ncol, 11 * nrow * (win[3] - win[2]) / (win[1] - win[0]) + 0.5), squeeze=False); col = {0: 'white', 1: 'red', 2: 'orange', 3: 'cyan', 4: 'dodgerblue', 5: 'magenta'}
for k, cc in enumerate(cs):
    x = ax[k // ncol, k % ncol]; cf = min(max(cc, C0), C1 - 1); img = np.asarray(fv[cf - C0, win[2] - B0:win[3] - B0, win[0] - A0:win[1] - A0]); x.imshow(img, cmap='gray', vmin=40, vmax=200, extent=(win[0], win[1], win[2], win[3]), origin='lower', interpolation='nearest')
    sel = (np.abs(c - cc) < 0.6) & np.isfinite(a); x.plot(a[sel] - 5, b[sel], '.', ms=0.8, color='yellow')
    i = cc - CLO
    for l, cl in col.items():
        mm = (LB[i] == l) & np.isfinite(PA[i]); x.plot(PA[i][mm], PB[i][mm], '.', ms=1.5, color=cl)
    x.set_xlim(win[0], win[1]); x.set_ylim(win[2], win[3]); x.set_title('c = %d : model (red/orange floor measured/not, cyan/blue flank air/joint, magenta flank filled, white arc) ; X3 in yellow shifted -5 in a' % cc, fontsize=8)
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=70); plt.close()
