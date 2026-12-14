"""q0_stack.py : the 25-plane stack of the whole chart of X5b, rendered from the mesh X5b alone.
keep/XK_meshchart.npz (s7_mesh2chart.py on the tifxyz) gives P, N, valid.  Where P, N and valid are those of the chart of X5 (bit for bit), the planes are copied from the stack
of X5 (same code, same inputs: checked on a control band) ; elsewhere (the corrected / re-flattened region and a collar) they are rendered by render_par.py.  -> keep/XK_stack.npy"""
import numpy as np, sys, subprocess, os
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
PY = '/people/pommeret/vesuvius/venv-ink-leguin/bin/python'; S = os.path.dirname(os.path.abspath(__file__))
BC = os.environ.get('BASE_CHART', '/dev/shm/pommeret_fable0358_x5/keep/XJ_meshchart.npz'); BS = os.environ.get('BASE_STACK', '/dev/shm/pommeret_fable0358_x5/keep/XJ_stack.npy')      # reference chart and stack (X5 by default ; X5b for the variant X5c)
k = np.load('keep/XK_meshchart.npz'); j = np.load(BC); v = k['valid']; H, W = v.shape
diff = (k['valid'] != j['valid']) | (np.abs(k['P'] - j['P']).max(0) > 0) | (np.abs(k['N'].astype(np.float32) - j['N'].astype(np.float32)).max(0) > 0)
print('chart differs from the reference chart %s (position, normal or validity) on %.2f mm2' % (BC, diff.sum() * 9.362e-3 ** 2))
ys, xs = np.nonzero(diff); y0, y1, x0, x1 = max(0, ys.min() - 16), min(H, ys.max() + 17), max(0, xs.min() - 16), min(W, xs.max() + 17); print('window to render', y0, y1, x0, x1)
ctl = np.zeros((H, W), bool); ctl[y0:y1, x0:x1] = True; rend = v & ctl      # the whole window is rendered: its unchanged pixels are the control
np.savez('keep/XKw_chart.npz', P=k['P'][:, y0:y1, x0:x1], N=k['N'][:, y0:y1, x0:x1].astype(np.float32), valid=rend[y0:y1, x0:x1])
subprocess.run([PY, S + '/render_par.py', 'keep/XKw_chart.npz', 'keep/XKw_stack.npy', '--half', '12', '--proc', '6'], check=True, stdout=subprocess.DEVNULL)
Xs = np.load(BS, mmap_mode='r'); Wn = np.load('keep/XKw_stack.npy', mmap_mode='r'); out = np.lib.format.open_memmap('keep/XK_stack.npy', mode='w+', dtype='u1', shape=(25, H, W)); same = diff[y0:y1, x0:x1] == False
for i in range(25):
    pl = np.asarray(Xs[i]).copy(); w = np.asarray(Wn[i]).copy(); vv = rend[y0:y1, x0:x1]; w[~vv] = 0; w[(w == 0) & vv] = 1
    if i in (0, 12, 24): print('plane %d: control (pixels of the window whose chart is that of X5): identical to the stack of X5 on %.5f' % (i, (w[same & vv] == pl[y0:y1, x0:x1][same & vv]).mean()))
    sub = pl[y0:y1, x0:x1]; d = diff[y0:y1, x0:x1]; sub[d] = w[d]; pl[~v] = 0; pl[(pl == 0) & v] = 1; out[i] = pl
out.flush(); np.save('keep/XK_changed_mask.npy', diff); print('STACK_DONE', out.shape)
