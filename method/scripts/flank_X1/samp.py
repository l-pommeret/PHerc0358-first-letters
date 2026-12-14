"""samp.py : CT sampling at arbitrary native points (zyx). Pre-loaded native blocks of earlier studies first (memmap), then the public
chunk caches / download on demand (ct.load) for points outside them. Read-only on other studies' data."""
import os, sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
from vol import Vol
import ct
PO = '/workdir/pommeret/ink0306/prix_out/'
PRE = [PO + 'fable0358_gauche/keep/volU.npy', PO + 'fable0358_gauche/keep/volD.npy', PO + 'fable0358_avantbeta/keep/volE.npy']
_v = None
def vols():
    global _v
    if _v is None: _v = [Vol(p) for p in PRE if os.path.exists(p)]
    return _v
def sample(pts, order=1, ondemand=True, cell=160):
    pts = np.asarray(pts, np.float32); out = np.zeros(pts.shape[:-1], np.float32); done = np.zeros(pts.shape[:-1], bool)
    for V in vols():
        m = ~done & np.all((pts >= V.o + 1) & (pts < V.o + np.array(V.a.shape) - 2), axis=-1)
        if m.any(): out[m] = V.sample(pts[m], order=order); done |= m
    if ondemand and not done.all():
        rem = np.nonzero(~done.reshape(-1))[0]; p = pts.reshape(-1, 3)[rem]; ok = np.all(p > 2, axis=1) & (p[:, 0] < 14740) & (p[:, 1] < 8000) & (p[:, 2] < 8000); rem = rem[ok]; p = p[ok]
        if len(p):
            key = np.floor(p / cell).astype(np.int64); kk = (key[:, 0] * 4096 + key[:, 1]) * 4096 + key[:, 2]; order_ = np.argsort(kk); kk = kk[order_]; st = np.r_[0, np.nonzero(np.diff(kk))[0] + 1, len(kk)]
            o1 = out.reshape(-1); d1 = done.reshape(-1)
            for i in range(len(st) - 1):
                idx = order_[st[i]:st[i + 1]]; q = p[idx]; lo = np.floor(q.min(0)).astype(int) - 2; hi = np.ceil(q.max(0)).astype(int) + 3
                blk = ct.load(lo, hi, quiet=True)
                o1[rem[idx]] = ndi.map_coordinates(blk, (q - lo).T, order=order, mode='constant', cval=0, prefilter=False, output=np.float32); d1[rem[idx]] = True
    return out, done
