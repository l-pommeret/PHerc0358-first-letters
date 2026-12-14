import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
T = '/dev/shm/pommeret_fable0358_2/'; M = '/workdir/pommeret/ink0306/prix_out/fable0358_2/maps/'
f = np.load(T + 'S1_crackle.npy'); g = np.load(T + 'S1_geom.npz'); S = g['support']
rv3 = np.nan_to_num(np.load(M + 'S1_rv3_o+00_reverse.npz')['array'].astype(np.float32))
Sc = ndi.binary_erosion(ndi.binary_closing(S, iterations=3), iterations=12)
ds = 4; f = f[::ds, ::ds]; r = rv3[::ds, ::ds]; m = Sc[::ds, ::ds]
def corr(a, b, mm): return float(np.corrcoef(a[mm], b[mm])[0, 1])
r0 = corr(f, r, m); rng = np.random.default_rng(0); null = []
H, W = f.shape
for _ in range(300):
    dy = rng.integers(80, H - 80); dx = rng.integers(80, W - 80)
    rs = np.roll(np.roll(r, dy, 0), dx, 1); ms = np.roll(np.roll(m, dy, 0), dx, 1) & m
    if ms.sum() < 0.2 * m.sum(): continue
    null.append(corr(f, rs, ms))
null = np.array(null); print('r', round(r0, 3), 'null mean', round(null.mean(), 3), 'sd', round(null.std(), 3), 'z', round((r0 - null.mean()) / null.std(), 1), 'max null', round(null.max(), 3), 'n', len(null))
ink = (r > .5) & m; bg = (r < .3) & m
print('texture energy ink/bg ratio', float(f[ink].mean() / f[bg].mean()), 'n ink', int(ink.sum()))
