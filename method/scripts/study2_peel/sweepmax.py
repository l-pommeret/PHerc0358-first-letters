import sys, numpy as np
sys.dont_write_bytecode = True
from PIL import Image
M = '/workdir/pommeret/ink0306/prix_out/fable0358_2/maps/'; O = '/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'; T = '/dev/shm/pommeret_fable0358_2/'
tag = sys.argv[1]; offs = list(map(int, sys.argv[2].split(',')))
for face in ('reverse', 'forward'):
    A = np.stack([np.load(f'{M}{tag}_rv3_o{o:+03d}_{face}.npz')['array'].astype(np.float32) for o in offs])
    valid = np.isfinite(A[0]); A = np.nan_to_num(A)
    mx = A.max(0); am = A.argmax(0)
    np.save(T + f'{tag}_sweep_{face}.npy', A.astype(np.float16))
    t = (255 * (1 - np.clip((mx - .25) / .5, 0, 1))).astype(np.uint8); t[~valid] = 200
    Image.fromarray(t[::2, ::2]).save(O + f'{tag}_max_{face}.png')
    if face == 'reverse':
        # colour by argmax depth where max>0.4
        import colorsys
        col = np.full(mx.shape + (3,), 255, np.uint8)
        for i, o in enumerate(offs):
            c = np.array(colorsys.hsv_to_rgb(0.75 * i / (len(offs) - 1), 1, 0.9)) * 255
            m = (am == i) & (mx > 0.45); col[m] = c.astype(np.uint8)
        col[~valid] = 200
        Image.fromarray(col[::2, ::2]).save(O + f'{tag}_argmax.png')
    print(face, 'max>0.5 frac', float((mx[valid] > .5).mean()))
