"""s0_sections.py : long plane CT sections through X5b along a chart row / column, extended beyond the mesh, to see where the sheet goes."""
from lib import *
import ct, cv2, sys
P = load_tifxyz(X5B); f = np.isfinite(P[0])
# normals of the mesh (towards air): from meta of earlier studies the air side is such that stack index increases into papyrus; compute from cross product
Pz = np.where(f, P, 0)
w = ndi.gaussian_filter(f.astype(np.float32), 3); Q = np.stack([ndi.gaussian_filter(Pz[c], 3) / np.maximum(w, 1e-6) for c in range(3)]); Q[:, ~f] = np.nan
dy = np.stack([np.gradient(Q[c], axis=0) for c in range(3)]); dx = np.stack([np.gradient(Q[c], axis=1) for c in range(3)])
Nn = np.cross(dy, dx, axis=0); Nn /= np.linalg.norm(Nn, axis=0, keepdims=True) + 1e-9
def section(kind, pos, ext=1400, halfv=350, name=None):
    if kind == 'row':
        i = pos // 4; pts = P[:, i, :]; nn = Nn[:, i, :]; tang = dx[:, i, :]
    else:
        j = pos // 4; pts = P[:, :, j]; nn = Nn[:, :, j]; tang = dy[:, :, j]
    m = np.isfinite(pts[0]) & np.isfinite(nn[0]); idx = np.nonzero(m)[0]; pp = pts[:, m]
    # restrict to the lower-limb part for the plane definition: use the longest central half
    c = pp.mean(1); 
    # principal direction of the row within the mesh, and mean normal
    uu, s, vt = np.linalg.svd((pp - c[:, None]).T, full_matrices=False); u = vt[0]
    if u @ (pp[:, -1] - pp[:, 0]) < 0: u = -u
    nm = nn[:, m].mean(1); nm -= (nm @ u) * u; nm /= np.linalg.norm(nm)
    v = -nm   # image down = into papyrus ; air side up
    t = (pp - c[:, None]).T @ u; t0, t1 = t.min() - ext, t.max() + ext
    O = c + t0 * u - halfv * v; nu = int(t1 - t0); nv = 2 * halfv
    img = plane_section(O, u, v, nu, nv)
    a, b, ii, jj = project_mesh(P, O, u, v, thick=1.5)
    rgb = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for A, B in zip(a, b):
        if 0 <= A < nv and 0 <= B < nu: rgb[int(A), int(B)] = (0, 0, 255)
    np.savez(f'{T0}/tmp/sec_{name}.npz', O=O, u=u, v=v, nu=nu, nv=nv)
    cv2.imwrite(f'{T0}/tmp/sec_{name}.png', rgb); cv2.imwrite(f'{T0}/tmp/sec_{name}_raw.png', np.clip(img, 0, 255).astype(np.uint8))
    print(name, 'O', O, 'u', u, 'v', v, img.shape, ct.STATS, flush=True)
for spec in sys.argv[1:]:
    kind, pos = spec.split(':'); section(kind, int(pos), name=f'{kind}{pos}')
