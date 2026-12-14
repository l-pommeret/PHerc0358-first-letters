"""certify.py STATE.npz OUT.npz [--corr 15] [--jump 5] : tears and corridor connectivity of a followed surface.
 tear   : two nodes 2 px apart on the canvas whose 3-D positions are more than `jump` voxels apart (two fronts met on different faces, or a step) ;
 linked : pixels reached from the old chart (it == 0) through corridors at least 2*corr px wide that contain no tear and no hole
          (erosion by corr px, components touching the old chart, geodesic dilation back).  CT only.
Writes tear, linked (bool, canvas) and prints the areas."""
from lib import *
import argparse, cv2
ap = argparse.ArgumentParser(); ap.add_argument('state'); ap.add_argument('out'); ap.add_argument('--corr', type=int, default=15); ap.add_argument('--jump', type=float, default=5.0); ap.add_argument('--jpg', default=''); a = ap.parse_args()
s = np.load(a.state); P = s['P']; S = s['S']; it = s['it']; H, W = S.shape
tear = np.zeros((H, W), bool)
for ax in (1, 2):
    sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3; sl0[ax] = slice(0, -2); sl1[ax] = slice(2, None)
    d = np.linalg.norm(P[tuple(sl1)] - P[tuple(sl0)], axis=0); both = S[tuple(sl0[1:])] & S[tuple(sl1[1:])]; bad = both & (d > a.jump)
    t0 = np.zeros((H, W), bool); t0[tuple(sl0[1:])] |= bad; t0[tuple(sl1[1:])] |= bad; tear |= t0
tear = ndi.binary_dilation(tear, iterations=2) & S
clean = S & ~tear; core = clean & (it == 0)
er = ndi.binary_erosion(clean, iterations=a.corr); lab, n = ndi.label(er); ids = np.unique(lab[core & er]); ids = ids[ids > 0]; seed = np.isin(lab, ids)
linked = ndi.binary_dilation(seed, iterations=a.corr + 2, mask=clean)
new = S & (it > 0)
print('certify %s : new %.1f mm2 ; tears %.2f mm2 ; new linked to the old chart through corridors >= %d px without tear: %.1f mm2 (%.0f %%)' % (os.path.basename(a.state), new.sum() * MM2, (tear & new).sum() * MM2, 2 * a.corr, (linked & new).sum() * MM2, 100 * (linked & new).sum() / max(new.sum(), 1)))
np.savez_compressed(a.out, tear=tear, linked=linked)
if a.jpg:
    img = np.full((H, W, 3), 100, np.uint8); img[S & (it == 0)] = (215, 215, 215); img[new & linked] = (90, 190, 90); img[new & ~linked] = (80, 140, 230); img[tear] = (0, 0, 220)
    cv2.imwrite(a.jpg, img[::3, ::3], [cv2.IMWRITE_JPEG_QUALITY, 85])
