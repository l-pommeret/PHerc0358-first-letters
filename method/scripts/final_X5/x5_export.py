"""x5_export.py TAG NAME OUTDIR : light copies for the report folder (quota): the maps of the final mesh cut to the window of the examination image plus a margin,
stored as uint8 (value = round(255 x response), 0 where there is no surface) with the window origin; the consensus at full resolution, the other maps every second pixel, and the masks (mesh, measured interface, air gap >= 3 voxels,
the two grafts, zone).  The full float16 maps, the stack and the per-pixel geometry are not kept (they are recomputed from the mesh by the scripts)."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
B = '/dev/shm/pommeret_fable0358_x5/'; TAG, NAME, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
img = json.load(open(B + 'examen/%s.json' % NAME)); y0, y1, x0, x1 = img['window_chart_px_y0_y1_x0_x1']; M = 60; v = np.load(B + 'keep/%s_meshchart.npz' % TAG)['valid']; H, W = v.shape
y0, y1, x0, x1 = max(0, y0 - M), min(H, y1 + M), max(0, x0 - M), min(W, x1 + M); win = (slice(y0, y1), slice(x0, x1)); org = np.array([y0, y1, x0, x1])
names = {'cons_rv3tta': 'ReaderV3_consensus', 'rv3_o+00_reverse': 'ReaderV3_single_pass', 'min5_rv3': 'ReaderV3_min_over_5_depths', 'tube_o+00_reverse': 'tube384', 'u3d_o+00_reverse': 'u3d256', 'trace_o+00_reverse': 'TRACE', 
         'rv3_o+00_forward': 'CONTROL_ReaderV3_reversed_order', 'cons_rv3tta_FORWARD': 'CONTROL_ReaderV3_reversed_order_mean_of_4', 'rv3_o+00_reverse_shuffle': 'CONTROL_ReaderV3_shuffled_planes',
         'u3d_o+00_forward': 'CONTROL_u3d256_reversed_order'}
out = {}
for t, n in names.items():
    p = B + 'maps/%s_%s.npz' % (TAG, t)
    if not os.path.exists(p): print('missing', t); continue
    a = np.load(p)['array'].astype(np.float32)[:H, :W][win]; u = np.where(np.isfinite(a) & v[win], np.clip(np.round(255 * a), 0, 255), 0).astype(np.uint8)
    out[n if t == 'cons_rv3tta' else n + '__half_resolution'] = u if t == 'cons_rv3tta' else u[::2, ::2]          # the consensus at 1 px/voxel, the other maps every second pixel (quota)
np.savez_compressed(OUT + '/%s_maps_uint8_window.npz' % NAME, window_y0_y1_x0_x1=org, **out)
D = np.load(B + 'keep/%s_derived.npz' % TAG); K = np.load(B + 'keep/%s_masks.npz' % TAG)
h2 = lambda a_: a_[win][::2, ::2]
np.savez_compressed(OUT + '/%s_masks_window_half_resolution.npz' % NAME, window_y0_y1_x0_x1=org, mesh=h2(v), measured_interface=h2(D['measured']), air_gap_voxels=h2(D['air_gap']), exposed_air_gap_ge_3=h2(D['exposed']),
                    graft_plate=h2(D['graft']), former_plate=h2(D['plate']), graft_row4=h2(D['graft4']), band_row4=h2(D['band4']), zone=h2(K['zone']), src=h2(K['src']))
print({f: os.path.getsize(OUT + '/' + f) // 1024 for f in os.listdir(OUT)})
