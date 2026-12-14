#!/bin/bash
# vccheck.sh : the official tool vc_render_tifxyz (VC3D, remote public volume) on the exported mesh ALONE, 5 slices on a crop that holds the plate of the signs
# right of row 1 (chart y 700-1500, x 5500-6500), compared with the planes rendered by this study from its own chart (same place).
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/dev/shm/pommeret_fable0358_geom/scripts; cd /dev/shm/pommeret_fable0358_geom
M=surfaces/PHerc0358_siteB_X5b_geom_soutenu.tifxyz
read CX CY <<< $($PY -c "
import json, re; m=json.load(open('$M/meta.json')); s=m['node_ij_to_X5b_chart_px']; t=re.findall(r'[ij] \\+ (-?[0-9]+)', s); print(5500-int(t[1]), 700-int(t[0]))")
V=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr
export VC3D_RAM_CACHE=1; rm -rf vcout; mkdir -p tmp
timeout 900 /people/pommeret/vesuvius/agents/fable0358_x5b/scripts/vc_render_tifxyz -v $V --scale 1 -g 0 -s $M -n 5 --slice-step 1 --crop-x $CX --crop-y $CY --crop-width 1000 --crop-height 800 --tif-output vcout --pyramid 0 --timeout 8 > tmp/vc.log 2>&1; echo VC_DONE $? crop $CX $CY
$PY - <<PYEOF
import numpy as np, tifffile, glob, json, subprocess, sys
sys.path.insert(0, '$S')
c = np.load('keep/R2_chart.npz'); w = c['win']; sl = (slice(700 - w[0], 1500 - w[0]), slice(5500 - w[2], 6500 - w[2]))
np.savez('keep/vcc_chart.npz', P=c['P'][(slice(None),) + sl], N=c['N'][(slice(None),) + sl], valid=c['valid'][sl], win=np.array([700, 1500, 5500, 6500]))
subprocess.run(['$PY', '$S/render_par.py', 'keep/vcc_chart.npz', 'keep/vcc_stack.npy', '--half', '4', '--proc', '6'], capture_output=True)
st = np.load('keep/vcc_stack.npy').astype(np.float32); fs = sorted(glob.glob('vcout/*.tif')); vc = np.stack([tifffile.imread(f) for f in fs]).astype(np.float32); print('vc slices', vc.shape, 'mine', st.shape)
g = np.load('keep/Gc_geo.npz'); Y0, X0 = int(g['win'][0]), int(g['win'][2]); keep = np.isin(g['status'][700 - Y0:1500 - Y0, 5500 - X0:6500 - X0], (1, 2, 3, 5)); v = c['valid'][sl] & keep & (vc[2][:800, :1000] > 0)
res = []
for i in range(vc.shape[0]):
    best = max(((float(np.corrcoef(vc[i][:800, :1000][v], st[k][v])[0, 1]), k - 4) for k in range(st.shape[0])), key=lambda t: t[0]); res.append(dict(vc_slice=i, best_matching_plane_of_this_study=best[1], correlation=round(best[0], 3)))
print(res); json.dump(dict(crop_chart_y0_y1_x0_x1=[700, 1500, 5500, 6500], compared_px=int(v.sum()), slices=res), open('/workdir/pommeret/ink0306/prix_out/fable0358_geom/private/vc_render_check_geom.json', 'w'), indent=1)
PYEOF
rm -f keep/vcc_stack.npy
