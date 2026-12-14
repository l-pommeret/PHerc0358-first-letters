"""Native CT access (level 0, 128^3 raw uint8 chunks). Read-only reuse of earlier caches; missing public chunks go to our own cache."""
import os, sys, gzip, time, urllib.request, urllib.error
sys.dont_write_bytecode = True
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, psutil, shutil
BASE = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr'
CH = 128
OWN = Path('/dev/shm/pommeret_fable0358_geom/ct_cache/0')
ROOTS = [OWN, Path('/dev/shm/pommeret_fable0358_rang2b/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_3/ct_cache/0'), Path('/dev/shm/pommeret_fable0358_x5/cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_etendre/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_zoneh/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_zoneh2/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_nhm/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_flanc2/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_flanc3/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_finale/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_flanc/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_avantbeta/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_gauche/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_contact/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/fable0358_2/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/etude0358_3_sol/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/siteb0358_sol/ct_cache/0'), Path('/workdir/pommeret/ink0306/prix_out/coeur0358_sol/ct_cache/0'),
         Path('/workdir/pommeret/ink0306/prix_out/fable0358/ct_L0.zarr'), Path('/workdir/pommeret/ink0306/prix_out/siteb2_0358_sol/ct_cache/0'),
         Path('/people/pommeret/vesuvius/prix_data/prix2_sol/ct_native.zarr/0'), Path('/people/pommeret/vesuvius/prix_data/prix2_sol/ct.zarr/0'),
         Path('/people/pommeret/vesuvius/prix_data/prix12_astra/ct.zarr/0'), Path('/people/pommeret/vesuvius/prix_data/prix11_sol/ct_union.zarr/0')]
STATS = {'existing': 0, 'downloaded': 0, 'empty': 0}
def guard():
    if psutil.virtual_memory().available < 64 * 2**30: raise RuntimeError('RAM available < 64 GiB')
    if psutil.Process().memory_info().rss > 24 * 2**30: raise RuntimeError('RSS > 28 GiB')
    if shutil.disk_usage('/dev/shm').free < 8 * 2**30: raise RuntimeError("shm free < 6 GiB")
def keypath(k):
    rel = Path(*map(str, k))
    for root in ROOTS:
        p = root / rel
        if p.exists() and p.stat().st_size == CH**3: return p
        c = Path(str(p) + '.gz')
        if c.exists(): return c
        if Path(str(p) + '.empty').exists(): return None
    return False
def ensure(k):
    p = keypath(k)
    if p is not False: STATS['existing'] += 1; return p
    tgt = OWN / Path(*map(str, k)); tgt.parent.mkdir(parents=True, exist_ok=True)
    for it in range(4):
        try:
            with urllib.request.urlopen(BASE + '/0/' + '/'.join(map(str, k)), timeout=90) as r: dat = r.read()
            if len(dat) != CH**3: raise IOError('bad size')
            tgz = Path(str(tgt) + '.gz'); tmp = Path(str(tgt) + f'.{os.getpid()}.tmp'); tmp.write_bytes(gzip.compress(dat, 1)); os.replace(tmp, tgz); STATS['downloaded'] += 1; return tgz
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): Path(str(tgt) + '.empty').touch(); STATS['empty'] += 1; return None
            if it == 3: raise
        except Exception:
            if it == 3: raise
        time.sleep(1 + it)
def load(lo, hi, quiet=False):
    """lo, hi in zyx voxel coordinates (hi exclusive). Returns uint8 array."""
    guard(); lo = np.asarray(lo, dtype=int); hi = np.asarray(hi, dtype=int)
    v = np.zeros(hi - lo, dtype='u1')
    keys = [(z, y, x) for z in range(lo[0] // CH, (hi[0] - 1) // CH + 1) for y in range(lo[1] // CH, (hi[1] - 1) // CH + 1) for x in range(lo[2] // CH, (hi[2] - 1) // CH + 1)]
    t = time.time()
    def one(k):
        if min(k) < 0: return
        p = ensure(k)
        if p is None: return
        a = (np.frombuffer(gzip.decompress(p.read_bytes()), dtype='u1') if p.suffix == '.gz' else np.fromfile(p, dtype='u1')).reshape((CH,) * 3)
        start = np.asarray(k) * CH; l = np.maximum(lo, start); h = np.minimum(hi, start + CH)
        v[tuple(slice(i, j) for i, j in zip(l - lo, h - lo))] = a[tuple(slice(i, j) for i, j in zip(l - start, h - start))]
    with ThreadPoolExecutor(int(os.environ.get('CT_THREADS','4'))) as ex: list(ex.map(one, keys))
    if not quiet: print('CT', lo.tolist(), hi.tolist(), STATS, '%.1fs' % (time.time() - t), flush=True)
    return v
