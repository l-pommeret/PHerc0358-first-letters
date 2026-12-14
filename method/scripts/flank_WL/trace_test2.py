"""trace_test2.py FRAME.npz OUT_PREFIX c1,c2,... [a_start] [zoom] : trace sections with the contour follower and draw them."""
import sys, os, numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace2d import Section, Contours, trace2, KG
f = dict(np.load(sys.argv[1])); out = sys.argv[2]; cs = list(map(float, sys.argv[3].split(','))); a_start = float(sys.argv[4]) if len(sys.argv) > 4 else -300; z = float(sys.argv[5]) if len(sys.argv) > 5 else 2
BOX = (-1100, 100, -300, 800)
g = np.load(KG + 'Wv2_geom.npz'); Q = g['Q']; valid = g['valid']; sup = g['support']; ys, xs = np.nonzero(sup); P = Q[:, ys, xs].T.astype(np.float64)
A = (P - f['o']) @ f['tr']; B = (P - f['o']) @ f['n']; C = (P - f['o']) @ f['tc']
for c in cs:
    S = Section(f, c, BOX); CT = Contours(S)
    m = (np.abs(C - c) < 1.5) & (np.abs(A - a_start) < 30)
    if m.sum() < 5: print('c', c, 'no anchor'); continue
    j = np.argsort(np.abs(A[m] - a_start))[:5]; p0 = (float(np.median(A[m][j])), float(np.median(B[m][j])))
    line, flag, ev = trace2(S, CT, p0, (-1, 0), air=-1.0)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    print('c', c, 'anchor', np.round(p0, 1), 'len', round(L[-1]), 'air %.2f seam %.2f free %.2f' % ((flag == 2).mean(), (flag == 1).mean(), (flag == 0).mean()), 'end', line[-1].round(0), 'events', [(e[0], int(L[min(e[1], len(L) - 1)])) for e in ev if e[0] != 'snap'][:40], flush=True)
    np.savez(out + '_c%+05d.npz' % c, line=line, flag=flag)
    a0, a1 = max(BOX[0], line[:, 0].min() - 60), min(BOX[1], line[:, 0].max() + 60); b0, b1 = max(BOX[2], line[:, 1].min() - 60), min(BOX[3], line[:, 1].max() + 60)
    im = S.im[int(b0 - BOX[2]):int(b1 - BOX[2]), int(a0 - BOX[0]):int(a1 - BOX[0])][::-1]
    im8 = np.clip((im - 40) * 1.6, 0, 255).astype(np.uint8); im8 = cv2.resize(im8, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC); rgb = cv2.cvtColor(im8, cv2.COLOR_GRAY2BGR)
    col = {2: (0, 255, 255), 1: (0, 255, 0), 0: (0, 0, 255)}
    for (a, b), fl in zip(line, flag):
        x = int(round((a - a0) * z)); y = int(round((b1 - 1 - b) * z))
        if 0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]: rgb[y, x] = col[int(fl)]
    for l in range(0, int(L[-1]), 100):
        i = np.searchsorted(L, l); a, b = line[i]; x = int(round((a - a0) * z)); y = int(round((b1 - 1 - b) * z)); cv2.putText(rgb, str(l), (x + 6, y), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 200, 0), 1)
    cv2.putText(rgb, 'c %d  a %d..%d b %d..%d' % (c, a0, a1, b0, b1), (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    cv2.imwrite(out + '_c%+05d.png' % c, rgb)
