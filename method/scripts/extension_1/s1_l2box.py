"""s1_l2box.py : level-2 (37.4 um) box of the public CT around site B, kept in /dev/shm as npy (for overview sections only)."""
import sys, os, time, urllib.request, urllib.error
sys.dont_write_bytecode = True
import numpy as np
from concurrent.futures import ThreadPoolExecutor
BASE = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr/2'
lo = np.array([1950, 575, 200]); hi = np.array([2975, 1575, 1350]); CH = 128
v = np.zeros(hi - lo, np.uint8)
keys = [(z, y, x) for z in range(lo[0] // CH, (hi[0] - 1) // CH + 1) for y in range(lo[1] // CH, (hi[1] - 1) // CH + 1) for x in range(lo[2] // CH, (hi[2] - 1) // CH + 1)]
def one(k):
    for it in range(4):
        try:
            with urllib.request.urlopen(BASE + '/' + '/'.join(map(str, k)), timeout=90) as r: dat = r.read()
            a = np.frombuffer(dat, np.uint8).reshape(CH, CH, CH); break
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return
            if it == 3: raise
        except Exception:
            if it == 3: raise
            time.sleep(1 + it)
    start = np.array(k) * CH; l = np.maximum(lo, start); h = np.minimum(hi, start + CH)
    v[tuple(slice(i, j) for i, j in zip(l - lo, h - lo))] = a[tuple(slice(i, j) for i, j in zip(l - start, h - start))]
t = time.time()
with ThreadPoolExecutor(12) as ex: list(ex.map(one, keys))
np.save('/dev/shm/pommeret_fable0358_deroule/L2box.npy', v); np.save('/dev/shm/pommeret_fable0358_deroule/L2box_lo.npy', lo)
print('done', v.shape, len(keys), 'chunks', round(time.time() - t), 's', 'mean', v.mean())
