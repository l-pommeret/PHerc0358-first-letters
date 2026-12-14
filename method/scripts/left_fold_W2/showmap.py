"""showmap.py NAME [model_tag] [--luc] [--crop y0,y1,x0,x1] [--scale f] : CT interface plane + reader map (reverse / forward) of stack keep/NAME."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else 'rv3_o+00'
st = np.load('keep/%s_stack.npy' % name, mmap_mode='r'); g = np.load('keep/%s_geom.npz' % name); sup = g['support']; valid = g['valid']
sc = float(sys.argv[sys.argv.index('--scale') + 1]) if '--scale' in sys.argv else 0.5
H, W = valid.shape; y0, y1, x0, x1 = (map(int, sys.argv[sys.argv.index('--crop') + 1].split(',')) if '--crop' in sys.argv else (0, H, 0, W))
ct = np.clip((np.asarray(st[12, y0:y1, x0:x1]).astype(np.float32) - 60) * 2.2, 0, 255).astype(np.uint8)
def lm(face):
    p = 'maps/%s_%s_%s.npz' % (name, tag, face)
    if not os.path.exists(p): return np.zeros(ct.shape, np.uint8)
    return (np.clip(np.nan_to_num(np.load(p)['array'].astype(np.float32))[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
rev = lm('reverse'); fwd = lm('forward')
ctc = cv2.cvtColor(ct, cv2.COLOR_GRAY2BGR); revc = cv2.cvtColor(rev, cv2.COLOR_GRAY2BGR); fwdc = cv2.cvtColor(fwd, cv2.COLOR_GRAY2BGR)
supc = cv2.cvtColor((sup[y0:y1, x0:x1] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
if '--luc' in sys.argv:
    from chartlib import Chart, luc_strokes
    C = Chart(g['Q'], valid)
    for nm, pts in luc_strokes():
        y, x, d = C.locate(pts); ok = d < 8
        for im in (ctc, revc):
            for i in range(len(y) - 1):
                if ok[i] and ok[i + 1]: cv2.line(im, (int(x[i] - x0), int(y[i] - y0)), (int(x[i + 1] - x0), int(y[i + 1] - y0)), (0, 165, 255), 2)
out = np.vstack([np.hstack([ctc, revc]), np.hstack([supc, fwdc])]); out = cv2.resize(out, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
sfx = ('_luc' if '--luc' in sys.argv else '') + ('_crop' if '--crop' in sys.argv else '')
cv2.imwrite('view/%s_%s%s.png' % (name, tag, sfx), out); print('view/%s_%s%s.png' % (name, tag, sfx), out.shape)
