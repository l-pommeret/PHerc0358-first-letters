"""limbstack.py FV.npy OUT.npy a_hi,a_lo : stack for the limb chart (rows = c, cols = b), plane k <-> a = a_hi - k (air side first, index increasing
into the papyrus for a face whose air is on the +a side)."""
import sys, numpy as np
sys.dont_write_bytecode = True
fv = np.load(sys.argv[1], mmap_mode='r'); fr = np.load(sys.argv[1].replace('.npy', '_frame.npz')); A0, A1, B0, B1, C0, C1 = map(int, fr["box"]); ahi, alo = map(int, sys.argv[3].split(','))
D = ahi - alo + 1; out = np.lib.format.open_memmap(sys.argv[2], mode='w+', dtype='u1', shape=(D, C1 - C0, B1 - B0))
for k0 in range(0, D, 50):
    ks = np.arange(k0, min(D, k0 + 50)); ai = (ahi - ks) - A0; out[ks] = np.ascontiguousarray(np.asarray(fv[:, :, ai[-1]:ai[0] + 1])[:, :, ::-1].transpose(2, 0, 1))
out.flush(); np.savez(sys.argv[2].replace('.npy', '_meta.npz'), a_hi=ahi, a_lo=alo, box=fr['box']); print('LIMBSTACK_DONE', out.shape)
