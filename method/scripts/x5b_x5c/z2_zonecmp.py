"""z2_zonecmp.py : the polygon of the zone of X5 (same chart vertices) measured on X5b, next to the polygon recomputed on X5b by the same rules (x_zone.py). -> private/zone_comparison_X5_X5b.json ; and the holes left in the zone of X5b."""
import sys, json, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/people/pommeret/vesuvius/agents/fable0358_x5b/scripts')
from metriclib import polygon_mask, cells, summary, cellmask
from scipy import ndimage as ndi
k = np.load('keep/XK_meshchart.npz'); P = k['P'].astype(np.float32); V = k['valid']; H, W = V.shape; MM = 9.362e-3
A = np.load('keep/XK_areamap.npy'); zo = json.load(open('/dev/shm/pommeret_fable0358_x5/private/XJ_signs_zone.json'))['zone']; zn = json.load(open('private/XK_signs_zone.json'))['zone']
pm = polygon_mask((H, W), np.array(zo['vertices_yx'])); M = np.load('keep/XK_masks.npz'); edt = ndi.distance_transform_edt(pm)
r = dict(X5_polygon_measured_on_X5b=dict(area3d_cm2=round(float(A[pm].sum() * MM ** 2 / 100), 4), nominal_cm2=round(float(pm.sum() * MM ** 2 / 100), 4), on_mesh_fraction=round(float(V[pm].mean()), 5), pixels_without_surface=int((pm & ~V).sum()),
       signs_whole_inside={str(n): bool(pm[M['soft%d' % n]].all()) for n in range(1, 15)}, min_distance_sign_to_outline_mm={str(n): round(float(edt[M['soft%d' % n]].min() * MM), 2) for n in range(1, 15)}, metric_cells_8px=summary(cells(P, V, 8, 2.0), cellmask(pm & V, 8))),
       X5_polygon_on_X5=dict(area3d_cm2=zo['area3d_cm2'], on_mesh_fraction=zo['on_mesh_fraction'], pixels_without_surface=zo['pixels_without_surface'], frac_outside_10pct=zo['metric_cells_8px']['frac_outside_10pct'], frac_outside_20pct=zo['metric_cells_8px']['frac_outside_20pct'], vertices_yx=zo['vertices_yx']),
       X5b_recomputed_polygon=dict(area3d_cm2=zn['area3d_cm2'], on_mesh_fraction=zn['on_mesh_fraction'], pixels_without_surface=zn['pixels_without_surface'], frac_outside_10pct=zn['metric_cells_8px']['frac_outside_10pct'], frac_outside_20pct=zn['metric_cells_8px']['frac_outside_20pct'], vertices_yx=zn['vertices_yx']))
pmn = polygon_mask((H, W), np.array(zn['vertices_yx'])); lab, n = ndi.label(pmn & ~V); holes = []
for i, sl in enumerate(ndi.find_objects(lab)):
    a = (lab[sl] == i + 1).sum() * MM ** 2
    if a > 0.03: holes.append(dict(y0=int(sl[0].start), y1=int(sl[0].stop), x0=int(sl[1].start), x1=int(sl[1].stop), mm2=round(float(a), 2)))
r['holes_left_in_the_zone_of_X5b'] = holes; json.dump(r, open('private/zone_comparison_X5_X5b.json', 'w'), indent=1)
print(json.dumps({k_: {kk: vv for kk, vv in v.items() if kk not in ('metric_cells_8px', 'vertices_yx')} for k_, v in r.items() if k_ != 'holes_left_in_the_zone_of_X5b'})); print(holes)
