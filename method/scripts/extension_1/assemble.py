"""assemble.py OUT_state.npz T=states/T_last.npz[:CERT.npz] B=... R=... L=... : merge the directional windows on one global canvas (chart coordinates of X5b).
X5b keeps its pixels.  A new pixel is taken from the window whose sector contains it (sectors cut along the diagonals that leave the corners of the
core rectangle y 1450..2700, x 2000..4000), so that no place of the canvas mixes two windows."""
from lib import *
Y0, Y1, X0, X1 = -1500, 5200, -1600, 7000
out = sys.argv[1]; wins = dict(a.split('=') for a in sys.argv[2:])
H, W = Y1 - Y0, X1 - X0; P = np.full((3, H, W), np.nan, np.float32); S = np.zeros((H, W), bool); cls = np.zeros((H, W), np.uint8); it = np.zeros((H, W), np.int16); src = np.zeros((H, W), np.uint8)
g = np.load(f'{T0}/keep/XK_meshchart.npz'); h0, w0 = g['valid'].shape
P[:, -Y0:-Y0 + h0, -X0:-X0 + w0] = g['P']; S[-Y0:-Y0 + h0, -X0:-X0 + w0] = g['valid']; P[:, ~S] = np.nan
yy, xx = np.meshgrid(np.arange(Y0, Y1, dtype=np.float32), np.arange(X0, X1, dtype=np.float32), indexing='ij')
dT = 1450 - yy; dB = yy - 2700; dL = 2000 - xx; dR = xx - 4000
sect = np.zeros((H, W), np.uint8)   # 1 T, 2 B, 3 R, 4 L
big = np.stack([dT, dB, dR, dL]); sect = (np.argmax(big, axis=0) + 1).astype(np.uint8); sect[big.max(0) < 0] = 0
code = dict(T=1, B=2, R=3, L=4); sgn = -1.0
for k, fn in wins.items():
    fn, _, cf = fn.partition(':'); s = np.load(fn); y0, y1, x0, x1 = s['win']; sgn = float(s['sgn']); sl = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0))
    okc = np.load(cf)['linked'] if cf else np.ones(s['S'].shape, bool)        # STATE:CERT -> only the pixels linked to the old chart without tear
    new = s['S'] & (s['it'] > 0) & (sect[sl] == code[k]) & ~S[sl] & okc
    for c in range(3): P[c][sl][new] = s['P'][c][new]
    S[sl][new] = True; cls[sl][new] = s['cls'][new]; it[sl][new] = s['it'][new]; src[sl][new] = code[k]
    # interior holes of X5b filled by this window (sector 0) : first window that has them
    new0 = s['S'] & (s['it'] > 0) & (sect[sl] == 0) & ~S[sl] & okc
    for c in range(3): P[c][sl][new0] = s['P'][c][new0]
    S[sl][new0] = True; cls[sl][new0] = s['cls'][new0]; it[sl][new0] = s['it'][new0]; src[sl][new0] = code[k]
    print(k, 'new mm2 in its sector %.1f' % (new.sum() * MM2), 'holes of the core %.1f' % (new0.sum() * MM2), 'air %.1f joint %.1f' % ((new & (s['cls'] == 1)).sum() * MM2, (new & (s['cls'] == 2)).sum() * MM2))
np.savez(out, P=P, S=S, cls=cls, it=it, src=src, win=np.array([Y0, Y1, X0, X1]), roi=np.ones((1, 1), bool), sgn=sgn, n=int(it.max()))
print('global canvas', (H, W), 'X5b mm2 %.1f' % ((S & (it == 0)).sum() * MM2), 'new mm2 %.1f' % ((S & (it > 0)).sum() * MM2))
