"""x0_pack.py : light copies of the results to /workdir/pommeret/ink0306/prix_out/fable0358_x5b/ (maps as uint8 = 255 x response, compressed; nothing heavy)."""
import numpy as np, os, sys, shutil, glob, json
sys.dont_write_bytecode = True
B = '/dev/shm/pommeret_fable0358_x5b/'; O = '/workdir/pommeret/ink0306/prix_out/fable0358_x5b/'
for d in ('surfaces', 'examen', 'maps', 'private', 'neutral', 'planches', 'evidence', 'logs', 'specs'): os.makedirs(O + d, exist_ok=True)
u8 = lambda a: np.where(np.isfinite(a), np.clip(np.round(np.nan_to_num(a.astype(np.float32)) * 255), 0, 255), 0).astype(np.uint8)
L = lambda p: np.load(p)['array']
# mesh, images
shutil.copytree(B + 'surfaces/PHerc0358_siteB_X5b.tifxyz', O + 'surfaces/PHerc0358_siteB_X5b.tifxyz', dirs_exist_ok=True)
shutil.copytree(B + 'examen', O + 'examen', dirs_exist_ok=True); shutil.copytree(B + 'specs', O + 'specs', dirs_exist_ok=True)
for d in ('planches', 'evidence', 'neutral'):
    if os.path.isdir(B + d): shutil.copytree(B + d, O + d, dirs_exist_ok=True)
for f in glob.glob(B + 'private/*'): shutil.copy(f, O + 'private/')
for f in glob.glob(B + 'logs/*.log'):
    if os.path.getsize(f) < 3e6: shutil.copy(f, O + 'logs/')
# maps of X5b, whole chart
v = np.load(B + 'keep/XK_meshchart.npz')['valid']; out = dict(valid=v)
for f in sorted(glob.glob(B + 'maps/XK_*.npz')): out[os.path.basename(f)[3:-4].replace('+', 'p').replace('-', 'm')] = u8(L(f))
np.savez_compressed(O + 'maps/PHerc0358_X5b_reader_maps_whole_chart_uint8.npz', **out)
out = {}
for f in sorted(glob.glob(B + 'maps/S6_*.npz')) + sorted(glob.glob(B + 'maps/VC25_*.npz')): out[os.path.basename(f)[:-4].replace('+', 'p').replace('-', 'm')] = u8(L(f))
np.savez_compressed(O + 'maps/PHerc0358_X5b_sign6_window_y1940-2700_x1380-2080_depth_scan_and_official_tool_stack_uint8.npz', **out)
if os.path.isdir(B + 'explo/maps'):
    out = dict(changed=np.load(B + 'explo/keep/XE_changed.npy'))
    for f in sorted(glob.glob(B + 'explo/maps/XE_*.npz')): out[os.path.basename(f)[3:-4].replace('+', 'p').replace('-', 'm')] = u8(L(f))
    np.savez_compressed(O + 'maps/PHerc0358_EXPLORATION_candidate_blocks_read_on_followed_face_whole_chart_uint8.npz', **out); shutil.copy(B + 'explo/private/correction_blocks.json', O + 'private/exploration_blocks_geometry.json')
# geometry of the test and of the correction
D = np.load(B + 'keep/DEV_100.npz'); Ds = np.load(B + 'keep/DEV_100s.npz'); D8 = np.load(B + 'keep/DEV_85.npz'); C = np.load(B + 'keep/COR_hs.npz')
np.savez_compressed(O + 'maps/PHerc0358_followed_face_depth_relative_to_X5_whole_chart.npz', depth_thr100_tol07=D['hc'], spread_thr100_tol07=D['spread'], seeds_reaching=D['n'], block_labels=D['lab'], depth_thr100_tol05=Ds['hc'], depth_thr85_tol07=D8['hc'])
T = np.load(B + 'keep/TR100_t07.npz'); np.savez_compressed(O + 'maps/PHerc0358_followed_face_per_seed_thr100_tol07.npz', **{k: T[k] for k in T.files})
g = np.load(B + 'keep/X5b_geom.npz'); H, W = g['valid'].shape; xx = np.arange(W, dtype=np.float32)[None]; yy = np.arange(H, dtype=np.float32)[:, None]
np.savez_compressed(O + 'maps/PHerc0358_X5b_correction_and_reflattening.npz', shift_along_normal_in_X5_chart=C['hs'].astype(np.float16), weight=C['w'].astype(np.float16), corrected_block_label=C['blab'], bay_in_X5_chart=C['bay'], source_dx=(g['srcx'] - xx).astype(np.float16), source_dy=(g['srcy'] - yy).astype(np.float16),
                    shift_at_X5b_pixel=g['hs'].astype(np.float16), bay_in_X5b_chart=g['bay'], moved=g['moved'], reflattened_nodes=g['Rn'], held_nodes=g['pin'], chart_differs_from_X5=np.load(B + 'keep/XK_changed_mask.npy'))
M = np.load(B + 'keep/XK_masks.npz'); np.savez_compressed(O + 'maps/PHerc0358_X5b_masks.npz', **{k: M[k] for k in M.files})
open(O + 'maps/LISEZ_MOI.txt', 'w').write(
"Cartes de l'étude fable0358_x5b (12 novembre 2026). 1 px = 1 voxel = 9,362 µm. Valeurs uint8 = 255 x réponse du lecteur (0 hors surface ; `valid` donne la surface).\n"
"Noms : rv3_o<prof>_reverse = Reader V3 dans l'ordre lu (p = +, m = -) ; _forward = TÉMOIN, ordre des plans inversé ; _reverse_shuffle = TÉMOIN, plans mélangés ; _r90 = entrée tournée de 90° ;\n"
"cons_rv3tta = moyenne de 0, -2, +2 et r90 (la carte de l'image) ; cons_rv3tta_FORWARD = la même moyenne en ordre inversé (témoin) ; min5_rv3 = minimum de -4 à +4 ; tube / u3d / trace = autres lecteurs gelés ; geo4 = moyenne géométrique de quatre lecteurs.\n\n"
"PHerc0358_X5b_reader_maps_whole_chart_uint8.npz : toute la carte de X5b (3881 x 5413 px), pile rendue depuis le maillage X5b seul.\n"
"PHerc0358_X5b_sign6_window_..._uint8.npz : fenêtre du signe 6 ; S6_* = Reader V3 de -16 à +16 voxels autour de X5b et ses témoins ; VC25_* = pile de 25 plans rendue par l'outil officiel vc_render_tifxyz puis lue.\n"
"PHerc0358_X5b_masks.npz : zone (octogone recalculé), marques des signes (hard = > 0,5 ; soft = halo > 0,42), interface mesurée (support), branche (src : 1 branche basse, 2 flanc).\n"
"PHerc0358_followed_face_depth_relative_to_X5_whole_chart.npz : repère de la carte de X5. Profondeur (voxels, positif = sous le maillage) de la face air -> papyrus suivie depuis les douze signes (médiane de 12 graines), écart entre graines, nombre de graines, étiquettes des 71 blocs ; variantes tolérance 0,5 et seuil 85.\n"
"PHerc0358_followed_face_per_seed_thr100_tol07.npz : la même face, graine par graine (h_s01 ... h_s12), et la position des graines.\n"
"PHerc0358_X5b_correction_and_reflattening.npz : écart appliqué le long de la normale (repère de X5), poids, blocs corrigés, baie ; puis, dans le repère de X5b : pixel source dans la carte de X5 (dx, dy), nœuds ré-aplanis et nœuds tenus.\n"
"PHerc0358_EXPLORATION_..._uint8.npz : VARIANTE D'EXPLORATION, PAS X5b : X5 lue sur la face suivie dans dix-neuf blocs candidats (dont quinze non corrigés dans X5b), sans ré-aplanissement ; `changed` = pixels concernés. À ne pas citer comme une lecture de la surface de la soumission.\n")
print('PACK_DONE'); os.system('du -sh ' + O + '*')
