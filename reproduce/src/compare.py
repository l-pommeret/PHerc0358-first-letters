"""compare.py OUT_REPORT.md PAIRS... : pixel-by-pixel comparison of reproduced images with the submitted ones.
Each pair is REPRODUCED.png=SUBMITTED.png; the JSON written next to each image (numbers printed on it) is compared too."""
import sys, os, json, hashlib
import numpy as np
from PIL import Image
sys.dont_write_bytecode = True


def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def jdiff(a, b, path=''):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b: out.append('%s/%s: only in %s' % (path, k, 'reproduced' if k in a else 'submitted'))
            else: out += jdiff(a[k], b[k], path + '/' + k)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)): out += jdiff(x, y, '%s[%d]' % (path, i))
    elif a != b: out.append('%s: reproduced %r, submitted %r' % (path, a, b))
    return out


rep, lines, allsame = sys.argv[1], [], True
lines.append('| Image | PNG file | Pixels | Differing pixels | Max abs. difference | JSON |')
lines.append('|---|---|---|---|---|---|')
details = []
for pair in sys.argv[2:]:
    r, s = pair.split('=')
    name = os.path.basename(s)
    if not os.path.exists(r): lines.append('| %s | missing | | | | |' % name); allsame = False; continue
    a = np.asarray(Image.open(r).convert('RGB')).astype(np.int16); b = np.asarray(Image.open(s).convert('RGB')).astype(np.int16)
    same_file = sha(r) == sha(s)
    if a.shape != b.shape:
        lines.append('| %s | %s | shapes %s vs %s | | | |' % (name, 'identical' if same_file else 'different', a.shape, b.shape)); allsame = False; continue
    d = np.abs(a - b).max(-1); nd = int((d > 0).sum())
    jr, js = os.path.splitext(r)[0] + '.json', os.path.splitext(s)[0] + '.json'
    jd = jdiff(json.load(open(jr)), json.load(open(js))) if os.path.exists(jr) and os.path.exists(js) else ['missing JSON']
    lines.append('| %s | %s | %d × %d | %d (%.4f %%) | %d | %s |' % (name, 'byte-identical' if same_file else 'different bytes', a.shape[1], a.shape[0], nd, 100.0 * nd / d.size, int(d.max()),
                                                               'identical' if not jd else '%d difference(s)' % len(jd)))
    if nd:
        ys, xs = np.nonzero(d); bb = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)); ga, gb = a[bb].mean(-1).ravel(), b[bb].mean(-1).ravel(); rho = float(np.corrcoef(ga, gb)[0, 1])
        details.append('- %s: differing pixels inside rows %d–%d, columns %d–%d of the image; %d pixels (%.2f %% of the image) differ by more than 8 grey levels; '
                       'correlation of the grey levels of the two images inside that rectangle %.4f.' % (name, ys.min(), ys.max(), xs.min(), xs.max(), int((d > 8).sum()), 100.0 * (d > 8).mean(), rho))
        Image.fromarray(np.where(d > 0, 255, 0).astype(np.uint8)).save(os.path.splitext(r)[0] + '__diff_mask.png')
    for x in jd[:20]: details.append('- %s JSON %s' % (name, x))
    allsame &= (nd == 0 and not jd)
txt = '# Comparison of the reproduced images with the submitted ones\n\n' + '\n'.join(lines) + '\n\n' + ('\n'.join(details) + '\n\n' if details else '') + \
      ('RESULT: every reproduced image is pixel-identical to the submitted one, and every JSON is identical.\n' if allsame else 'RESULT: differences found (see above).\n')
open(rep, 'w').write(txt); print(txt)
