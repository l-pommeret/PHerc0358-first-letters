import sys, numpy as np, glob
sys.dont_write_bytecode = True
from PIL import Image
S = '/workdir/pommeret/ink0306/prix_out/siteb0358_sol/ink/B_patch/'; M = '/workdir/pommeret/ink0306/prix_out/fable0358_2/maps/'
O = '/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'
fs = [S + 'rv3_d+00_a-0.05_reverse.npz', S + 'rv3_d+04_a-0.05_reverse.npz', S + 'rv3_d-04_a-0.05_reverse.npz', S + 'rv3_d+00_a89.95_reverse.npz',
      S + 'rv3_d+04_a89.95_reverse.npz', S + 'rv3_d-04_a89.95_reverse.npz', M + 'Bp_s4_rv3_o+00_reverse.npz', M + 'Bp_s10_rv3_o+00_reverse.npz']
A = np.stack([np.nan_to_num(np.load(f)['array'].astype(np.float32)) for f in fs])
valid = np.load(S + 'valid.npz')['array']
mean = A.mean(0); mn = A.min(0); sd = A.std(0)
print('pairwise corr', np.round(np.corrcoef(A[:, valid][:, ::50]), 2))
def tone(a, lo, hi):
    t = (255 * (1 - np.clip((a - lo) / (hi - lo), 0, 1))).astype(np.uint8); t[~valid] = 200; return t
for name, a, lo, hi in [('mean_std', mean, .25, .75), ('mean_soft', mean, .12, .55), ('min', mn, .15, .6)]:
    im = Image.fromarray(tone(a, lo, hi)); im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(O + f'cons0_{name}.png')
np.save('/dev/shm/pommeret_fable0358_2/cons0_mean.npy', mean)
