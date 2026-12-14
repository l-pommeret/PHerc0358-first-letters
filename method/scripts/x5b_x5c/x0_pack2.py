"""x0_pack2.py : second light copy to /workdir/pommeret/ink0306/prix_out/fable0358_x5b/ : what the resumption added for X5b and for the explorations (tables, logs, neutral set, plates, figures,
maps of exploration no. 2).  The maps of X5b themselves were copied by x0_pack.py."""
import numpy as np, os, sys, shutil, glob
sys.dont_write_bytecode = True
B = '/dev/shm/pommeret_fable0358_x5b/'; O = '/workdir/pommeret/ink0306/prix_out/fable0358_x5b/'
u8 = lambda a: np.where(np.isfinite(a), np.clip(np.round(np.nan_to_num(a.astype(np.float32)) * 255), 0, 255), 0).astype(np.uint8); L = lambda p: np.load(p)['array']
for d in ('planches', 'evidence'):
    for f in glob.glob(B + d + '/*'): shutil.copy(f, O + d + '/')
for f in glob.glob(O + 'neutral/*.png'): os.remove(f)
for f in glob.glob(B + 'neutral/*'): shutil.copy(f, O + 'neutral/')
for f in glob.glob(B + 'private/*'): shutil.copy(f, O + 'private/')
for f in glob.glob(B + 'logs/*.log'):
    if os.path.getsize(f) < 3e6: shutil.copy(f, O + 'logs/')
if os.path.isdir(B + 'explo2/maps'):
    out = dict(changed=np.load(B + 'explo2/keep/XE_changed.npy'))
    for f in sorted(glob.glob(B + 'explo2/maps/XE_*.npz')): out[os.path.basename(f)[3:-4].replace('+', 'p').replace('-', 'm')] = u8(L(f))
    np.savez_compressed(O + 'maps/PHerc0358_EXPLORATION2_all_71_blocks_read_on_followed_face_whole_chart_uint8.npz', **out)
    C = np.load(B + 'explo2/keep/COR_hs.npz'); np.savez_compressed(O + 'maps/PHerc0358_EXPLORATION2_shift_applied.npz', shift_along_normal_in_X5_chart=C['hs'].astype(np.float16), block_label=C['blab'])
    for f in glob.glob(B + 'explo2/logs/*.log'): shutil.copy(f, O + 'logs/explo2_' + os.path.basename(f))
txt = open(O + 'maps/LISEZ_MOI.txt').read()
if 'EXPLORATION2' not in txt:
    i = txt.find('\n--- X5c ---'); add = ("PHerc0358_EXPLORATION2_all_71_blocks_..._uint8.npz : VARIANTE D'EXPLORATION n° 2, NI X5b NI X5c : X5 lue sur la face suivie dans les 71 blocs où elle s'écarte du maillage de plus de 3 voxels (sans ré-aplanissement) ; "
          "`changed` = pixels concernés ; PHerc0358_EXPLORATION2_shift_applied.npz = écart appliqué. Dans plusieurs de ces blocs la face suivie est celle d'un autre feuillet : à ne pas citer comme une lecture de F1.\n")
    txt = (txt + add) if i < 0 else (txt[:i].rstrip('\n') + '\n' + add + txt[i:]); open(O + 'maps/LISEZ_MOI.txt', 'w').write(txt)
print('PACK2_DONE'); os.system('du -sh --exclude=sauve_shm ' + O)
