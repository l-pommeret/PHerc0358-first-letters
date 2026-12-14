"""e2_sections.py OUT.png c1,c2,... [a0,a1,b0,b1] : CT sections at constant c in the fold frame (a to the right, b up), with the X3 surface
(red W5 / green flank, yellow where the final mesh has a hole) and the flank state RB2 (cyan measured at air, blue joint)."""
import sys, numpy as np
sys.dont_write_bytecode = True
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
PO = '/workdir/pommeret/ink0306/prix_out/'; K = '/dev/shm/pommeret_fable0358_x5/keep/'
fv = np.load(PO + 'fable0358_avantbeta/keep/FV.npy', mmap_mode='r'); A0, A1, B0, B1, C0, C1 = -1000, 200, -250, 950, -450, 1050
cs = [int(x) for x in sys.argv[2].split(',')]; win = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [-750, 200, -150, 500]
abc = np.load(K + 'X3_abc.npy', mmap_mode='r'); lab = np.load(K + 'X3_lab.npz'); src = lab['src']; mv = np.load(K + 'X3_meshvalid.npy'); sup = lab['support']
state = sys.argv[4] if len(sys.argv) > 4 else 'RB2'
s = np.load(PO + 'fable0358_flanc/keep/%s.npz' % state); RA = s['A']; RS = s['S']; Rc = s['cls']; rc0, rc1, rb0, rb1 = s['grid']
sub = (slice(1100, 3700), slice(1100, 3300)); a = np.asarray(abc[0][sub]); b = np.asarray(abc[1][sub]); c = np.asarray(abc[2][sub]); sr = src[sub]; m_ = mv[sub]; sp = sup[sub]
n = len(cs); ncol = min(n, 3); nrow = (n + ncol - 1) // ncol; fig, ax = plt.subplots(nrow, ncol, figsize=(11 * ncol, 11 * nrow * (win[3] - win[2]) / (win[1] - win[0]) + 0.5), squeeze=False)
for k, cc in enumerate(cs):
    x = ax[k // ncol, k % ncol]; img = np.asarray(fv[cc - C0, win[2] - B0:win[3] - B0, win[0] - A0:win[1] - A0]); x.imshow(img, cmap='gray', vmin=40, vmax=200, extent=(win[0], win[1], win[2], win[3]), origin='lower', interpolation='nearest')
    sel = np.abs(c - cc) < 0.6
    for msk, col in (((sr == 1) & m_, 'red'), ((sr == 2) & m_, 'lime'), (~m_ & sp, 'yellow'), (~m_ & ~sp, 'magenta')):
        mm = sel & msk & np.isfinite(a); x.plot(a[mm], b[mm], '.', ms=1.2, color=col)
    row = RA[cc - rc0]; rs = RS[cc - rc0]; rk = Rc[cc - rc0]; bb = np.arange(rb0, rb1)
    x.plot(row[rs & (rk == 1)] + 6, bb[rs & (rk == 1)], '.', ms=1.2, color='cyan'); x.plot(row[rs & (rk != 1)] + 6, bb[rs & (rk != 1)], '.', ms=1.2, color='dodgerblue')
    x.set_xlim(win[0], win[1]); x.set_ylim(win[2], win[3]); x.set_title('c = %d (X3: red W5, green flank, yellow/magenta = hole measured/not ; %s shifted +6 in a: cyan air, blue joint)' % (cc, state), fontsize=9)
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=70); plt.close()
