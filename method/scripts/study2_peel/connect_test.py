import sys, numpy as np
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
g = np.load(sys.argv[1]); S = g['support']
marks = dict(A=(1800, 2330), I=(1800, 2030), Y=(1160, 2200), N=(1150, 1190), loop=(1120, 780), slash=(1000, 500), C=(1110, 1710), U=(520, 2330), dot3=(1760, 980), tri4=(2340, 1700), LamDel=(1760, 1840), dotR=(1190, 2890), dots4=(2380, 2140))
if len(sys.argv) > 2:
    import json; marks = {k: tuple(v) for k, v in json.load(open(sys.argv[2])).items()}
Sc0 = ndi.binary_closing(S, iterations=2)
for r in (0, 4, 8, 12, 16, 24, 32):
    E = ndi.binary_erosion(Sc0, iterations=r) if r else Sc0
    lab, n = ndi.label(E, structure=np.ones((3, 3), bool))
    res = {}
    for k, (y, x) in marks.items():
        win = lab[max(0, y - 60):y + 60, max(0, x - 60):x + 60]; ids = np.unique(win[win > 0]); res[k] = set(ids.tolist())
    ref = res['A']
    same = [k for k in res if res[k] & ref]
    print('erosion', r, 'px (%.0f um)' % (r * 9.362), 'components', n, 'main area mm2', round((lab == (list(ref)[0] if ref else -1)).sum() * 9.362e-3 ** 2, 1), 'connected to A:', same, flush=True)
