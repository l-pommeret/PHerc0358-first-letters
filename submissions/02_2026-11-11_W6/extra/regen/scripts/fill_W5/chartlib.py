"""Helpers: map native XYZ points into a chart (nearest chart pixel), Luc's strokes, F1 marks."""
import json, numpy as np
from scipy.spatial import cKDTree
LUC = '/people/pommeret/vesuvius/agents_data/remarques_luc/F1_traits_luc_xyz.json'
MARKS = {'N_r2': (2531, 3792, 9210), 'Y_r2': (3099, 3346, 9903), 'I_r3': (2500, 3349, 10164), 'A_r3': (2715, 3368, 10350), 'I_r3_left': (2233, 4126, 9727), 'arch_r2': (2424, 4134, 9047),
         'bar_r1': (3308, 3580, 9310), 'HN_r1': (3659, 3442, 9542), 'frag_r2': (2838, 3531, 9497), 'I_r4': (2162, 4059, 10328), 'NM_r4': (2200, 3400, 10710), 'pt_r4': (2135, 4362, 10254)}
class Chart:
    def __init__(self, Q, valid, st=4):
        self.st = st; v = valid[::st, ::st]; self.ys, self.xs = np.nonzero(v); self.tree = cKDTree(Q[:, ::st, ::st][:, v].T)
    def locate(self, xyz):
        """xyz: (...,3) native XYZ -> (y, x, dist) in chart pixels."""
        p = np.asarray(xyz, np.float64)[..., ::-1]; d, j = self.tree.query(p); return self.ys[j] * self.st, self.xs[j] * self.st, d
def luc_strokes():
    return [(t['lecture_luc'], np.array(t['xyz_voxels'])) for t in json.load(open(LUC)) if t['xyz_voxels']]
