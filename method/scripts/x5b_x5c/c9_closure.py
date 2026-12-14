"""c9_closure.py : closure test. After the correction, is the mesh X5b on a measured air->papyrus interface in the corrected parts?
For each corrected block (and the bay): a slab of +-24 voxels is rendered along the normals of X5b (chart computed from the mesh alone) on the block and 60 px around ;
the CT passages air->papyrus are extracted as everywhere (threshold 100, lateral Gaussian 1 px) ; for each pixel of the corrected part: distance from the mesh to the nearest passage,
air above it.  The same numbers on X5 at the same 3-D places come from the whole-chart slab of X5 (keep/A_thick.npy -> keep/A100_faces.npz).  -> private/closure_corrected_blocks.json"""
import numpy as np, json, sys, os, subprocess
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
PY = '/people/pommeret/vesuvius/venv-ink-leguin/bin/python'; S = os.path.dirname(os.path.abspath(__file__)); MM2 = 9.362e-3 ** 2
k = np.load('keep/XK_meshchart.npz'); g = np.load('keep/X5b_geom.npz'); hs = g['hs']; bay = g['bay']; V = k['valid']; sx = g['srcx']; sy = g['srcy']
cor = ((np.abs(hs) > 2) | bay) & V; lab, n = ndi.label(ndi.binary_dilation(cor, iterations=20)); F0 = np.load('keep/A100_faces.npz'); up0 = F0['up']; dn0 = F0['dn']; res = []
def stats(up, dn, m):
    U = np.where(np.isfinite(up), up.astype(np.float32), 1e9); j = np.abs(U).argmin(0); f = np.take_along_axis(U, j[None], 0)[0]; D = np.where(np.isfinite(dn), dn.astype(np.float32), -1e9); ab = np.where(D < f[None] - 1e-3, D, -1e9).max(0); gap = np.where(ab > -1e8, f - ab, 99.0)
    on = np.abs(f) < 1.5; return dict(px=int(m.sum()), mm2=round(float(m.sum() * MM2), 2), interface_within_1p5_voxels=round(float(on[m].mean()), 3), within_3=round(float((np.abs(f) < 3)[m].mean()), 3), exposed_at_least_4_voxels_of_air=round(float((on & (gap >= 4))[m].mean()), 3), nearest_interface_depth_q10_50_90=[round(float(x), 1) for x in np.percentile(np.where(np.abs(f) < 1e8, f, 64)[m], [10, 50, 90])])
for i, sl in enumerate(ndi.find_objects(lab)):
    m = (lab[sl] == i + 1) & cor[sl]; y0, y1, x0, x1 = max(0, sl[0].start - 40), min(V.shape[0], sl[0].stop + 40), max(0, sl[1].start - 40), min(V.shape[1], sl[1].stop + 40)
    np.savez('keep/CL_chart.npz', P=k['P'][:, y0:y1, x0:x1], N=k['N'][:, y0:y1, x0:x1].astype(np.float32), valid=V[y0:y1, x0:x1])
    subprocess.run([PY, S + '/render_par.py', 'keep/CL_chart.npz', 'keep/CL_slab.npy', '--half', '24', '--proc', '6'], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([PY, S + '/b1_faces_nb.py', 'keep/CL_slab.npy', 'keep/CL', '100'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    F = np.load('keep/CL_faces.npz'); mm = np.zeros((y1 - y0, x1 - x0), bool); mm[sl[0].start - y0:sl[0].stop - y0, sl[1].start - x0:sl[1].stop - x0] = m
    new = stats(F['up'], F['dn'], mm)
    # X5 at the same 3-D places: source pixels of the block in the chart of X5 (bay pixels have no X5 surface)
    yy, xx = np.nonzero(mm); iy = np.clip(np.round(sy[yy + y0, xx + x0]).astype(int), 0, V.shape[0] - 1); ix = np.clip(np.round(sx[yy + y0, xx + x0]).astype(int), 0, V.shape[1] - 1); x5v = np.load('keep/A_chart.npz')['valid'][iy, ix]
    a0, a1, c0, c1 = iy.min(), iy.max() + 1, ix.min(), ix.max() + 1; m0 = np.zeros((a1 - a0, c1 - c0), bool); m0[iy[x5v] - a0, ix[x5v] - c0] = True; old = stats(up0[:, a0:a1, c0:c1], dn0[:, a0:a1, c0:c1], m0) if m0.any() else None
    r = dict(part=i + 1, bbox_y0_y1_x0_x1=[int(sl[0].start + 20), int(sl[0].stop - 20), int(sl[1].start + 20), int(sl[1].stop - 20)], bay_share=round(float(bay[sl][m].mean()), 2), X5b=new, X5_same_places=old); res.append(r); print(json.dumps(r), flush=True)
for f in ('keep/CL_chart.npz', 'keep/CL_slab.npy', 'keep/CL_faces.npz'):
    if os.path.exists(f): os.remove(f)
json.dump(res, open('private/closure_corrected_blocks.json', 'w'), indent=1)
