"""x1_explo_stack.py : EXPLORATION (not the mesh X5b). Stack of the whole chart of X5 in which every candidate block given to d0_correction.py (run in this directory) is read on the
followed face: the pixels whose position or normal changes are rendered along the normals of the corrected surface; every other pixel is the stack of X5, bit for bit.
No re-flattening (reading variant only).  -> keep/XE_stack.npy, keep/XE_changed.npy"""
import numpy as np, sys, subprocess, os
sys.dont_write_bytecode = True
PY = '/people/pommeret/vesuvius/venv-ink-leguin/bin/python'; S = os.path.dirname(os.path.abspath(__file__))
C = np.load('keep/COR.npz'); v = C['valid']; ch = C['changed'] | (C['bay'] & v); H, W = v.shape
np.savez('keep/XEw_chart.npz', P=C['P'], N=C['N'], valid=ch)
subprocess.run([PY, S + '/render_par.py', 'keep/XEw_chart.npz', 'keep/XEw_stack.npy', '--half', '12', '--proc', '6'], check=True, stdout=subprocess.DEVNULL)
Xs = np.load('/dev/shm/pommeret_fable0358_x5/keep/XJ_stack.npy', mmap_mode='r'); Wn = np.load('keep/XEw_stack.npy', mmap_mode='r'); out = np.lib.format.open_memmap('keep/XE_stack.npy', mode='w+', dtype='u1', shape=(25, H, W))
for i in range(25):
    pl = np.asarray(Xs[i]).copy(); w = np.asarray(Wn[i]); pl[ch] = np.maximum(w[ch], 1); pl[~v] = 0; out[i] = pl
out.flush(); np.save('keep/XE_changed.npy', ch); os.remove('keep/XEw_stack.npy'); os.remove('keep/XEw_chart.npz'); print('EXPLO_STACK_DONE changed %.2f mm2' % (ch.sum() * 9.362e-3 ** 2))
