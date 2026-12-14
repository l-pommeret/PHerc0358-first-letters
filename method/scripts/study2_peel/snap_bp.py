import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/people/pommeret/vesuvius/agents/fable0358_2/scripts')
from snaplib import *
from PIL import Image
T = '/dev/shm/pommeret_fable0358_2/'; O = '/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'
S = '/workdir/pommeret/ink0306/prix_out/siteb0358_sol/'
st = np.load(T + 'Bp_stack.npy'); valid = np.load(S + 'ink/B_patch/valid.npz')['array']
h, found, prior = track(st, valid, 20)
print('found frac', found[valid].mean(), 'h quantiles', np.nanpercentile(h[valid], [1, 5, 25, 50, 75, 95, 99]))
print('|h-20|>4 frac', (np.abs(h[valid] - 20) > 4).mean(), '>8', (np.abs(h[valid] - 20) > 8).mean())
np.savez_compressed(T + 'Bp_snap.npz', h=h, found=found, prior=prior)
out = recentre(st, h, 12); out[:, ~valid] = 0
np.save(T + 'Bp_snapstack.npy', out)
img = np.clip(128 + (h - 20) * 10, 0, 255).astype(np.uint8); img[~valid] = 0
Image.fromarray(img[::2, ::2]).save(O + 'Bp_h.png')
Image.fromarray((found * 255).astype(np.uint8)[::2, ::2]).save(O + 'Bp_found.png')
Image.fromarray(out[12][::2, ::2]).save(O + 'Bp_snap_ct12.png')
Image.fromarray(out[14][::2, ::2]).save(O + 'Bp_snap_ct14.png')
# cross-section check
rows = [1100, 1500, 1800]
secs = []
for r in rows:
    secs.append(np.repeat(st[:, r, :], 4, 0)); secs.append(np.full((4, st.shape[2]), 255, np.uint8))
    secs.append(np.repeat(out[:, r, :], 4, 0)); secs.append(np.full((8, st.shape[2]), 255, np.uint8))
sec = np.vstack(secs)
Image.fromarray(sec[:, 400:2200]).save(O + 'Bp_snap_xsec.png')
