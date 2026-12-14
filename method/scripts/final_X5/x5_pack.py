"""x5_pack.py : copies the deliverables of the study from the working base (/dev/shm) to the report folder (/people, quota: less than 50 MB in all).
Mesh, examination image (PNG) and its JSON, control images (JPEG), neutral set (PNG as built), private tables, plates (PNG), evidence figures (JPEG), light maps.
Prints the size of each part; nothing is written if the total would exceed the budget given as argument (MB)."""
import sys, os, shutil, glob, hashlib
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
B = '/dev/shm/pommeret_fable0358_x5/'; D = '/people/pommeret/vesuvius/agents/fable0358_x5/'; N = 'PHerc0358_siteB_X5'; budget = float(sys.argv[1]) if len(sys.argv) > 1 else 49.0; dry = '--dry' in sys.argv
plan = []          # (source, destination, mode)  mode: copy | jpegNN | tree
plan.append((B + 'surfaces/%s.tifxyz' % N, D + 'surfaces/%s.tifxyz' % N, 'tree'))
plan.append((B + 'examen/%s.png' % N, D + 'examen/%s.png' % N, 'copy')); plan.append((B + 'examen/%s.json' % N, D + 'examen/%s.json' % N, 'copy'))
for f in sorted(glob.glob(B + 'examen/controls/%s__*.png' % N)): plan.append((f, D + 'examen/controls/' + os.path.basename(f)[:-4] + '.jpg', 'jpeg88'))
for f in sorted(glob.glob(B + 'neutral/*')): plan.append((f, D + 'neutral/' + os.path.basename(f), 'copy'))
for f in sorted(glob.glob(B + 'private/*')): plan.append((f, D + 'private/' + os.path.basename(f), 'copy'))
for f in sorted(glob.glob(B + 'planches/*.png')): plan.append((f, D + 'planches/' + os.path.basename(f)[:-4] + '.jpg', 'jpeg93'))          # JPEG quality 93, full size (a reduced palette gave visible steps in the greys)
for f in sorted(glob.glob(B + 'evidence/*.png')): plan.append((f, D + 'evidence/' + os.path.basename(f)[:-4] + '.jpg', 'jpeg74'))   # JPEG, reduced to 2200 px wide at most
for f in sorted(glob.glob(B + 'export/*')): plan.append((f, D + 'maps/' + os.path.basename(f), 'copy'))
tmp = B + 'tmp/pack/'; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp); sizes = {}; staged = []
for src, dst, mode in plan:
    rel = os.path.relpath(dst, D); st = tmp + rel; os.makedirs(os.path.dirname(st), exist_ok=True)
    if mode == 'tree': shutil.copytree(src, st)
    elif mode == 'copy': shutil.copy2(src, st)
    elif mode == 'pal': Image.open(src).convert('RGB').quantize(64, dither=Image.Dither.NONE).save(st, optimize=True)
    else:
        im_ = Image.open(src).convert('RGB')
        if 'evidence' in dst and im_.width > 2200: im_ = im_.resize((2200, int(im_.height * 2200 / im_.width)), Image.LANCZOS)
        im_.save(st, quality=int(mode[4:]), optimize=True)
    sz = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(st) for f in fs) if os.path.isdir(st) else os.path.getsize(st); sizes[rel.split('/')[0]] = sizes.get(rel.split('/')[0], 0) + sz; staged.append((st, dst))
keep = sum(os.path.getsize(os.path.join(r, f)) for d_ in ('scripts',) for r, _, fs in os.walk(D + d_) for f in fs) + (os.path.getsize(D + 'FINAL.md') if os.path.exists(D + 'FINAL.md') else 0)
tot = sum(sizes.values()) + keep; print({k: round(v / 2 ** 20, 2) for k, v in sizes.items()}, 'scripts + report %.2f MB' % (keep / 2 ** 20), '| total %.2f MB (budget %.1f)' % (tot / 2 ** 20, budget))
if tot / 2 ** 20 > budget or dry: print('NOT COPIED' if not dry else 'dry run'); sys.exit(1 if not dry else 0)
for st, dst in staged:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isdir(st): shutil.rmtree(dst, ignore_errors=True); shutil.copytree(st, dst)
    else: shutil.copy2(st, dst)
with open(D + 'SHA256SUMS', 'w') as f:
    for r, _, fs in sorted(os.walk(D)):
        for x in sorted(fs):
            p = os.path.join(r, x)
            if x != 'SHA256SUMS' and '/scripts/' not in p: f.write('%s  %s\n' % (hashlib.sha256(open(p, 'rb').read()).hexdigest(), os.path.relpath(p, D)))
print('PACK_DONE')
