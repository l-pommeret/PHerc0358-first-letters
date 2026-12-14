"""ctio.py : read-only access to the public PHerc0358 CT volume (level 0, raw 128^3 uint8 chunks) and to the tifxyz meshes.

Chunks already downloaded by the studies are read from their caches (never written); missing chunks are downloaded
from the public bucket into our own cache (VIDEO_WORK/ct_cache). Same chunk logic as repro/scripts/*/ct.py."""
import os, sys, gzip, json, time, urllib.request, urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BASE = ('https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/'
        '20250821151737-9.362um-1.2m-113keV-masked.zarr')
CH = 128
WORK = Path(os.environ.get('VIDEO_WORK', str(Path.home() / '.cache' / 'pherc0358_video')))
OWN = WORK / 'ct_cache' / '0'
PO = Path('/workdir/pommeret/ink0306/prix_out')
ROOTS = [OWN] + [PO / s / 'ct_cache' / '0' for s in (
    'fable0358_x5', 'fable0358_flanc2', 'fable0358_flanc3', 'fable0358_finale', 'fable0358_flanc', 'fable0358_avantbeta',
    'fable0358_gauche', 'fable0358_contact', 'fable0358_2', 'fable0358_plaque', 'etude0358_3_sol', 'siteb0358_sol',
    'coeur0358_sol', 'siteb2_0358_sol')] + [
    PO / 'fable0358' / 'ct_L0.zarr', Path('/people/pommeret/vesuvius/prix_data/prix2_sol/ct_native.zarr/0'),
    Path('/people/pommeret/vesuvius/prix_data/prix2_sol/ct.zarr/0'), Path('/people/pommeret/vesuvius/prix_data/prix12_astra/ct.zarr/0'),
    Path('/people/pommeret/vesuvius/prix_data/prix11_sol/ct_union.zarr/0')]
STATS = {'cached': 0, 'downloaded': 0, 'empty': 0}
_MEM = {}


def _guard():
    try:
        import psutil
        if psutil.virtual_memory().available < 62 * 2**30: raise RuntimeError('available RAM < 62 GiB: stop')
        if psutil.Process().memory_info().rss > 22 * 2**30: raise RuntimeError('RSS > 22 GiB: stop')
    except ImportError:
        pass


def _keypath(k):
    rel = Path(*map(str, k))
    for root in ROOTS:
        p = root / rel
        if p.exists() and p.stat().st_size == CH**3: return p
        c = Path(str(p) + '.gz')
        if c.exists(): return c
        if Path(str(p) + '.empty').exists(): return None
    return False


def _ensure(k):
    p = _keypath(k)
    if p is not False: STATS['cached'] += 1; return p
    tgt = OWN / Path(*map(str, k)); tgt.parent.mkdir(parents=True, exist_ok=True)
    for it in range(4):
        try:
            with urllib.request.urlopen(BASE + '/0/' + '/'.join(map(str, k)), timeout=90) as r: dat = r.read()
            if len(dat) != CH**3: raise IOError('bad size')
            tmp = Path(str(tgt) + f'.{os.getpid()}.tmp'); tmp.write_bytes(dat); os.replace(tmp, tgt); STATS['downloaded'] += 1; return tgt
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): Path(str(tgt) + '.empty').touch(); STATS['empty'] += 1; return None
            if it == 3: raise
        except Exception:
            if it == 3: raise
        time.sleep(1 + it)


def chunk(k):
    if k in _MEM: return _MEM[k]
    if min(k) < 0: return None
    p = _ensure(k)
    a = None if p is None else (np.frombuffer(gzip.decompress(p.read_bytes()), dtype='u1') if p.suffix == '.gz'
                                else np.fromfile(p, dtype='u1')).reshape((CH,) * 3)
    if len(_MEM) > 3000: _MEM.clear()
    _MEM[k] = a
    return a


def load(lo, hi):
    """lo, hi: zyx voxel corners (hi exclusive) -> uint8 block."""
    _guard(); lo = np.asarray(lo, int); hi = np.asarray(hi, int); v = np.zeros(hi - lo, 'u1')
    keys = [(z, y, x) for z in range(lo[0] // CH, (hi[0] - 1) // CH + 1) for y in range(lo[1] // CH, (hi[1] - 1) // CH + 1)
            for x in range(lo[2] // CH, (hi[2] - 1) // CH + 1)]
    def one(k):
        a = chunk(k)
        if a is None: return
        s = np.asarray(k) * CH; l = np.maximum(lo, s); h = np.minimum(hi, s + CH)
        v[tuple(slice(i, j) for i, j in zip(l - lo, h - lo))] = a[tuple(slice(i, j) for i, j in zip(l - s, h - s))]
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, keys))
    return v


def sample(pts, order=1, pad=2, maxbox=900):
    """trilinear CT values at points pts (3, ...) in zyx voxels. Works by tiles of the point set to bound memory."""
    from scipy import ndimage as ndi
    pts = np.asarray(pts, np.float32); shp = pts.shape[1:]; q = pts.reshape(3, -1); out = np.zeros(q.shape[1], np.float32)
    ok = np.all(np.isfinite(q), 0)
    idx = np.nonzero(ok)[0]
    if not len(idx): return out.reshape(shp)
    # sort points by coarse cell so each tile has a compact bounding box
    cell = (q[:, idx] // 256).astype(np.int64); key = (cell[0] * 4096 + cell[1]) * 4096 + cell[2]
    order_ = np.argsort(key, kind='stable'); idx = idx[order_]; key = key[order_]
    bounds = np.r_[0, np.nonzero(np.diff(key))[0] + 1, len(key)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        ii = idx[a:b]; p = q[:, ii]
        lo = np.floor(p.min(1)).astype(int) - pad; hi = np.ceil(p.max(1)).astype(int) + pad + 1
        blk = load(lo, hi).astype(np.float32)
        out[ii] = ndi.map_coordinates(blk, p - lo[:, None], order=order, mode='nearest', prefilter=False)
    return out.reshape(shp)


def read_tifxyz(d):
    """-> P (3, h, w) zyx float32 with NaN where invalid, step (voxels between nodes), meta."""
    import tifffile
    d = Path(d); meta = json.load(open(d / 'meta.json'))
    P = np.stack([tifffile.imread(d / (n + '.tif')) for n in 'zyx']).astype(np.float32)
    bad = np.any(P < 0, 0); P[:, bad] = np.nan
    return P, 1.0 / float(meta['scale'][0]), meta


def normals(P, sigma=1.0):
    """unit normals (3, h, w) of a grid surface P (3, h, w) zyx, NaN where undefined."""
    from scipy import ndimage as ndi
    Q = np.nan_to_num(P)
    dr = np.gradient(Q, axis=1); dc = np.gradient(Q, axis=2)
    if sigma: dr = np.stack([ndi.gaussian_filter(v, sigma) for v in dr]); dc = np.stack([ndi.gaussian_filter(v, sigma) for v in dc])
    N = np.cross(dr, dc, axis=0); N /= np.maximum(np.linalg.norm(N, axis=0), 1e-8)
    N[:, ~np.all(np.isfinite(P), 0)] = np.nan
    return N.astype(np.float32)


L4_SHAPE = (922, 487, 487)


def _l4_local():
    """optional local copy of the whole level-4 volume (npy, shape 922 x 487 x 487), given by the environment variable L4_NPY."""
    p = os.environ.get('L4_NPY', '')
    if p and Path(p).exists():
        a = np.load(p, mmap_mode='r')
        if a.shape == L4_SHAPE: return a
    return None


def _l4_chunk(k):
    """one raw 128^3 chunk of level 4 (16x), cached in VIDEO_WORK/ct_cache_l4."""
    tgt = WORK / 'ct_cache_l4' / Path(*map(str, k))
    if tgt.exists(): return np.fromfile(tgt, dtype='u1').reshape((CH,) * 3)
    try:
        with urllib.request.urlopen(BASE + '/4/' + '/'.join(map(str, k)), timeout=90) as r: dat = r.read()
    except urllib.error.HTTPError:
        return np.zeros((CH,) * 3, 'u1')
    tgt.parent.mkdir(parents=True, exist_ok=True); tgt.write_bytes(dat)
    return np.frombuffer(dat, 'u1').reshape((CH,) * 3)


def level4_slice_z(z0):
    """axial slice of the level-4 volume at native z0 (local copy if L4_NPY is set, else public bucket)."""
    k = int(round(z0 / 16)); a = _l4_local()
    if a is not None: return np.array(a[k])
    out = np.zeros(L4_SHAPE[1:], 'u1')
    for y in range(4):
        for x in range(4):
            blk = _l4_chunk((k // CH, y, x))[k % CH]; h = min(CH, L4_SHAPE[1] - y * CH); w = min(CH, L4_SHAPE[2] - x * CH)
            out[y * CH:y * CH + h, x * CH:x * CH + w] = blk[:h, :w]
    return out


def level4_slice_y(y0):
    """vertical slice (z, x) of the level-4 volume at native y0."""
    k = int(round(y0 / 16)); a = _l4_local()
    if a is not None: return np.array(a[:, k, :])
    out = np.zeros((L4_SHAPE[0], L4_SHAPE[2]), 'u1')
    for z in range((L4_SHAPE[0] + CH - 1) // CH):
        for x in range(4):
            blk = _l4_chunk((z, k // CH, x))[:, k % CH, :]; h = min(CH, L4_SHAPE[0] - z * CH); w = min(CH, L4_SHAPE[2] - x * CH)
            out[z * CH:z * CH + h, x * CH:x * CH + w] = blk[:h, :w]
    return out
