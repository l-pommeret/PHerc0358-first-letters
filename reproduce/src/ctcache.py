"""Native CT access for volume 20250821151737 of PHerc0358 (level 0, zarr v2, raw uint8 chunks of 128^3, no compressor).

Chunks are read from the public bucket and kept in a local cache ($CT_CACHE, default ./ct_cache), one file per chunk,
laid out as in the zarr store (<cache>/0/<z>/<y>/<x>).  Chunks that the bucket does not hold (HTTP 403/404: outside the
scanned, masked volume) are recorded as empty and read as zeros, which is also the zarr fill value."""
import os, sys, time, urllib.request, urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.dont_write_bytecode = True
BASE = os.environ.get('CT_URL', 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/'
                                 '20250821151737-9.362um-1.2m-113keV-masked.zarr')
CH = 128
CACHE = Path(os.environ.get('CT_CACHE', 'ct_cache')) / '0'
STATS = {'existing': 0, 'downloaded': 0, 'empty': 0}


def keypath(k):
    p = CACHE / Path(*map(str, k))
    if p.exists() and p.stat().st_size == CH ** 3: return p
    if Path(str(p) + '.empty').exists(): return None
    return False


def ensure(k):
    """Return the cached path of chunk k = (z, y, x), downloading it if needed; None if the chunk is empty."""
    p = keypath(k)
    if p is not False: STATS['existing'] += 1; return p
    tgt = CACHE / Path(*map(str, k)); tgt.parent.mkdir(parents=True, exist_ok=True)
    for it in range(6):
        try:
            with urllib.request.urlopen(BASE + '/0/' + '/'.join(map(str, k)), timeout=120) as r: dat = r.read()
            if len(dat) != CH ** 3: raise IOError('bad chunk size %d for %s' % (len(dat), k))
            tmp = Path(str(tgt) + f'.{os.getpid()}.tmp'); tmp.write_bytes(dat); os.replace(tmp, tgt); STATS['downloaded'] += 1; return tgt
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): Path(str(tgt) + '.empty').touch(); STATS['empty'] += 1; return None
            if it == 5: raise
        except Exception:
            if it == 5: raise
        time.sleep(2 * (it + 1))


def load(lo, hi, quiet=False):
    """lo, hi in zyx voxel coordinates (hi exclusive). Returns a uint8 array (zeros outside the stored volume)."""
    lo = np.asarray(lo, dtype=int); hi = np.asarray(hi, dtype=int)
    v = np.zeros(hi - lo, dtype='u1')
    keys = [(z, y, x) for z in range(lo[0] // CH, (hi[0] - 1) // CH + 1) for y in range(lo[1] // CH, (hi[1] - 1) // CH + 1) for x in range(lo[2] // CH, (hi[2] - 1) // CH + 1)]
    t = time.time()
    def one(k):
        if min(k) < 0: return
        p = ensure(k)
        if p is None: return
        a = np.fromfile(p, dtype='u1').reshape((CH,) * 3)
        start = np.asarray(k) * CH; l = np.maximum(lo, start); h = np.minimum(hi, start + CH)
        v[tuple(slice(i, j) for i, j in zip(l - lo, h - lo))] = a[tuple(slice(i, j) for i, j in zip(l - start, h - start))]
    with ThreadPoolExecutor(int(os.environ.get('CT_THREADS', '4'))) as ex: list(ex.map(one, keys))
    if not quiet: print('CT', lo.tolist(), hi.tolist(), STATS, '%.1fs' % (time.time() - t), flush=True)
    return v
