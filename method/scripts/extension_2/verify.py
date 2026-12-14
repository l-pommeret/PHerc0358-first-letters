"""verify.py TAG : level of every new pixel of a window, from the classes of the follower and the ordered return tests (CT only).
 lev 2 = locked on a measured face (air or joint) and VERIFIED: nearer than 200 px to X5b, or in a 300-px cell whose return test passes
         (verdict on the LOCKED air faces of the arrival: >= 70 % within 2 voxels of X5b and |median| < 2, at least 0.3 mm2) ;
 lev 3 = carried by the layering (no face measured: contact) inside the verified part (gaps of at most 30 px between verified pixels) ;
 lev 6 = locked, far, return test unclear / no arrival / not run ;  lev 7 = locked, far, return test FAILS (arrives on another lamella) ;
 lev 4 = carried by the layering elsewhere (not a measurement).
Writes keep/TAG_ver.npz (lev) and prints the areas."""
import sys, json; sys.dont_write_bytecode = True
from pile import *
tag = sys.argv[1]; s = np.load(f'{T0}/keep/{tag}_state.npz'); S = s['S']; it = s['it']; cls = s['cls']; win = s['win']; H, W = S.shape
def verdict(r):
    if r['verdict'] in ('NOARRIVAL', 'NOSEED'): return r['verdict']
    a = r.get('locked_arrival_mm2') or 0
    if a < 0.3: return 'NOARRIVAL'
    f = r['locked_frac_within2']; m = r['locked_median']
    return 'PASS' if (f >= 0.7 and abs(m) < 2) else ('FAIL' if (abs(m) >= 5 or f < 0.3) else 'AMBIGUOUS')
BT = {}
fn = f'/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/rt_{tag}_shift.jsonl'
if os.path.exists(fn):
    for l in open(fn):
        r = json.loads(l)
        if r['shift'] == 0: BT[r['name']] = verdict(r)
fn2 = f'/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/rt_{tag}_level2.jsonl'; L2 = {}
if os.path.exists(fn2) and '--nolevel2' not in sys.argv:
    for l in open(fn2):
        r = json.loads(l); L2[r['name']] = verdict(r)
    for k_, v_ in L2.items():
        if BT.get(k_) == 'NOARRIVAL' and v_ != 'NOARRIVAL': BT[k_] = v_ + '2'
old = S & (it == 0); new = S & (it > 0); locked = new & ((cls == 2) | (cls == 3)); dist = ndi.distance_transform_edt(~old); far = dist >= 200
lev = np.zeros((H, W), np.uint8); lev[new] = 4; lev[locked & ~far] = 2; lev[locked & far] = 6
yy, xx = np.meshgrid(np.arange(win[0], win[1]), np.arange(win[2], win[3]), indexing='ij'); cy = (np.floor(yy / 300) * 300).astype(int); cx = (np.floor(xx / 300) * 300).astype(int)
for name, v in BT.items():
    w_, a_, b_ = name[1:].split('_'); cell = locked & far & (cy == int(a_)) & (cx == int(b_)); lev[cell] = 2 if v in ('PASS', 'PASS2') else (7 if v in ('FAIL', 'FAIL2') else 6)
ver = (lev == 2) | old; br = ndi.binary_closing(ver, iterations=15) & (lev == 4); lev[br] = 3
np.savez_compressed(f'{T0}/keep/{tag}_ver.npz', lev=lev)
print('verify', tag, {v: sum(1 for x in BT.values() if x == v) for v in ('PASS', 'FAIL', 'AMBIGUOUS', 'NOARRIVAL', 'PASS2', 'FAIL2', 'AMBIGUOUS2')}, '| mm2: verified locked %.1f (air %.1f, joint %.1f) ; verified bridge under contact %.1f ; far unclear %.1f ; far FAIL %.1f ; carried elsewhere %.1f' % ((lev == 2).sum() * MM2, ((lev == 2) & (cls == 2)).sum() * MM2, ((lev == 2) & (cls == 3)).sum() * MM2, (lev == 3).sum() * MM2, (lev == 6).sum() * MM2, (lev == 7).sum() * MM2, (lev == 4).sum() * MM2))
