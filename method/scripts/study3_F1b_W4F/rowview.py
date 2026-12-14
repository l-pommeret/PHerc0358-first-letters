"""rowview.py NAME [scale] : consensus of the 4 Reader V3 passes of a flattened row band + overview image (reader map above, CT interface plane below)."""
import sys, numpy as np, cv2
sys.dont_write_bytecode = True
nm = sys.argv[1]; sc = float(sys.argv[2]) if len(sys.argv) > 2 else .5
M = '/workdir/pommeret/ink0306/prix_out/fable0358_3/maps/'; T = '/dev/shm/pommeret_fable0358_3/'
a = [np.load(M + f'{nm}_rv3_o{o}_reverse{r}.npz')['array'].astype(np.float32) for o, r in (('+00', ''), ('-02', ''), ('+02', ''), ('+00', '_r90'))]
with np.errstate(all='ignore'): cons = np.nanmean(np.stack(a), 0)
np.savez_compressed(M + f'{nm}_cons_rv3tta.npz', array=cons.astype(np.float16)); v = np.isfinite(cons)
t = (255 * (1 - np.clip((np.nan_to_num(cons) - .2) / .5, 0, 1))).astype(np.uint8); t[~v] = 215
st = np.load(T + f'{nm}_stack.npy', mmap_mode='r'); p = np.clip((np.asarray(st[12]).astype(np.float32) - 60) / 130 * 255, 0, 255).astype(np.uint8)
cv2.imwrite(T + f'{nm}_rv3.png', cv2.resize(np.concatenate([t, p], 0), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)); print(nm, t.shape, 'frac>0.5', float((np.nan_to_num(cons)[v] > .5).mean()))
