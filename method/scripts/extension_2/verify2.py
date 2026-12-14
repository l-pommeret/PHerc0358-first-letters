"""verify2.py TAG2 : level of every new pixel of the SECOND-PASS surface of a window (CT only).
 lev 2 = locked on a measured face (air or joint) and SUPPORTED: it is an anchor (a face whose ordered return test passed), or it lies nearer than 200 px
         to X5b or to an anchor ;
 lev 3 = carried by the layering (contact, no face measured) inside the supported part (gaps of at most 30 px) ;
 lev 6 = locked on a measured face, farther than 200 px from X5b and from every anchor : not supported ;
 lev 4 = carried by the layering elsewhere (not a measurement).
Writes keep/TAG2_ver.npz (lev, anc) and prints the areas."""
import sys; sys.dont_write_bytecode = True
from pile import *
tag = sys.argv[1]; s = np.load(f'{T0}/keep/{tag}_state.npz'); S = s['S']; it = s['it']; cls = s['cls']; H, W = S.shape; A = np.load(f'{T0}/keep/A_{tag}.npz'); an = A['anc']
yy, xx = np.meshgrid(np.arange(H) // 2, np.arange(W) // 2, indexing='ij'); anc = an[np.clip(yy, 0, an.shape[0] - 1), np.clip(xx, 0, an.shape[1] - 1)] * (S & (it > 0)); del yy, xx
old = S & (it == 0); new = S & (it > 0); locked = new & ((cls == 2) | (cls == 3)); near = ndi.distance_transform_edt(~(old | (anc > 0))) < 200
lev = np.zeros((H, W), np.uint8); lev[new] = 4; lev[locked & near] = 2; lev[locked & ~near] = 6
ver = (lev == 2) | old; br = ndi.binary_closing(ver, iterations=15) & (lev == 4); lev[br] = 3
np.savez_compressed(f'{T0}/keep/{tag}_ver.npz', lev=lev, anc=anc.astype(np.uint8))
nx = ndi.distance_transform_edt(~old) < 200
print('verify2', tag, '| mm2: supported locked %.1f (air %.1f, joint %.1f ; of which anchors %.1f ; near X5b %.1f ; near an anchor only %.1f) ; supported bridge under contact %.1f ; locked not supported %.1f ; carried elsewhere %.1f' % (
    (lev == 2).sum() * MM2, ((lev == 2) & (cls == 2)).sum() * MM2, ((lev == 2) & (cls == 3)).sum() * MM2, ((lev == 2) & (anc > 0)).sum() * MM2, ((lev == 2) & nx & (anc == 0)).sum() * MM2, ((lev == 2) & ~nx & (anc == 0)).sum() * MM2, (lev == 3).sum() * MM2, (lev == 6).sum() * MM2, (lev == 4).sum() * MM2))
