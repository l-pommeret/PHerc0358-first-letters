"""g2_labels.py : keep/X3_labels.npz (src, kind, source-chart coordinates) from keep/X3_geom.npz, for the zone / evidence scripts."""
import numpy as np
g = np.load('keep/X3_geom.npz'); np.savez_compressed('keep/X3_labels.npz', src=g['src'], kind=g['kind'], srcx=g['srcx'], srcy=g['srcy'], pad=g['pad'])
