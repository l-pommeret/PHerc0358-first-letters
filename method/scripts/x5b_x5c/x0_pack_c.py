"""x0_pack_c.py : light copies of the results of X5c to /workdir/pommeret/ink0306/prix_out/fable0358_x5b/ (next to those of X5b; every file of X5c carries X5c in its name)."""
import numpy as np, os, sys, shutil, glob, json
sys.dont_write_bytecode = True
B = '/dev/shm/pommeret_fable0358_x5b/'; C = B + 'x5c/'; O = '/workdir/pommeret/ink0306/prix_out/fable0358_x5b/'
for d in ('surfaces', 'examen/controls', 'examen/readers', 'maps', 'private', 'planches', 'evidence', 'logs', 'specs'): os.makedirs(O + d, exist_ok=True)
u8 = lambda a: np.where(np.isfinite(a), np.clip(np.round(np.nan_to_num(a.astype(np.float32)) * 255), 0, 255), 0).astype(np.uint8); L = lambda p: np.load(p)['array']
shutil.copytree(C + 'surfaces/PHerc0358_siteB_X5c.tifxyz', O + 'surfaces/PHerc0358_siteB_X5c.tifxyz', dirs_exist_ok=True)
for sub in ('', 'controls/', 'readers/'):
    for f in glob.glob(C + 'examen/' + sub + 'PHerc0358_siteB_X5c*'): shutil.copy(f, O + 'examen/' + sub)
for f in glob.glob(C + 'specs/*.json'): shutil.copy(f, O + 'specs/')
for d in ('planches', 'evidence'):
    for f in glob.glob(C + d + '/*'): shutil.copy(f, O + d + '/')
for f in glob.glob(C + 'private/*.json'):
    n = os.path.basename(f)
    if n in ('deviation_blocks_100.json', 'signdef_X5.json'): continue
    shutil.copy(f, O + 'private/' + (n if 'X5c' in n else 'X5c_' + n))
for f in glob.glob(C + 'logs/*.log'):
    if os.path.getsize(f) < 3e6: shutil.copy(f, O + 'logs/x5c_' + os.path.basename(f))
v = np.load(C + 'keep/XK_meshchart.npz')['valid']; out = dict(valid=v)
for f in sorted(glob.glob(C + 'maps/XK_*.npz')): out[os.path.basename(f)[3:-4].replace('+', 'p').replace('-', 'm')] = u8(L(f))
np.savez_compressed(O + 'maps/PHerc0358_X5c_reader_maps_whole_chart_uint8.npz', **out); out = {}
for f in sorted(glob.glob(C + 'maps/M13*.npz')) + sorted(glob.glob(C + 'maps/VC25_*.npz')): out[os.path.basename(f)[:-4].replace('+', 'p').replace('-', 'm')] = u8(L(f))
np.savez_compressed(O + 'maps/PHerc0358_X5c_mark_row2_left_window_y1300-1720_x1560-2160_depth_scan_and_official_tool_stack_uint8.npz', **out)
Cc = np.load(C + 'keep/COR_hs.npz'); g = np.load(C + 'keep/X5b_geom.npz'); H, W = g['valid'].shape; xx = np.arange(W, dtype=np.float32)[None]; yy = np.arange(H, dtype=np.float32)[:, None]
np.savez_compressed(O + 'maps/PHerc0358_X5c_correction_and_reflattening.npz', shift_along_normal_in_X5_chart=Cc['hs'].astype(np.float16), weight=Cc['w'].astype(np.float16), corrected_block_label=Cc['blab'], bay_in_X5_chart=Cc['bay'], source_dx=(g['srcx'] - xx).astype(np.float16), source_dy=(g['srcy'] - yy).astype(np.float16),
                    shift_at_X5c_pixel=g['hs'].astype(np.float16), moved=g['moved'], reflattened_nodes=g['Rn'], held_nodes=g['pin'], new_part_nodes=np.load(C + 'keep/X5c_newpart_nodes.npy'), chart_differs_from_X5b=np.load(C + 'keep/XK_changed_vs_X5b.npy'))
M = np.load(C + 'keep/XK_masks.npz'); np.savez_compressed(O + 'maps/PHerc0358_X5c_masks.npz', **{k: M[k] for k in M.files})
if os.path.exists(B + 'keep/H6_cmp.npz'): z = np.load(B + 'keep/H6_cmp.npz'); np.savez_compressed(O + 'maps/PHerc0358_X5b_sign6_edge_of_hole_test_window_y1940-2700_x1380-2080.npz', **{k: z[k] for k in z.files})
T = np.load(B + 'private/blocks_twosided_100.json') if False else None
txt = open(O + 'maps/LISEZ_MOI.txt').read().split('\n--- X5c ---')[0]
open(O + 'maps/LISEZ_MOI.txt', 'w').write(txt.rstrip('\n') + '\n\n--- X5c ---\n'
"PHerc0358_X5c_reader_maps_whole_chart_uint8.npz : toute la carte de X5c, mêmes noms de cartes que pour X5b ; pile rendue depuis le maillage X5c seul (identique à celle de X5b hors des parties nouvelles).\n"
"PHerc0358_X5c_mark_row2_left_window_..._uint8.npz : fenêtre de la marque du début de la rangée 2 ; M13_* = Reader V3 de -16 à +16 voxels autour de X5c, ses témoins et trois autres lecteurs ; M13b_* = la même fenêtre sur X5b (-16 à +16 ; o-12 = niveau du sommet de la crête vu de l'ancienne surface) ; VC25_* = pile de 25 plans rendue par vc_render_tifxyz sur X5c puis lue.\n"
"PHerc0358_X5c_correction_and_reflattening.npz, PHerc0358_X5c_masks.npz : comme pour X5b ; new_part_nodes = nœuds des parties nouvelles (les autres nœuds sont ceux de X5b au bit près).\n"
"PHerc0358_X5b_sign6_edge_of_hole_test_....npz : test du bord de trou au signe 6 sur X5b : `void` = lecture de X5b tel quel (moyenne de 3 passes), `filled` = la même avec les trous et une bande de 70 px au-delà du bord remplis par le CT réel, `fill` = pixels remplis.\n")
print('PACK_C_DONE'); os.system('du -sh --exclude=sauve_shm ' + O)
