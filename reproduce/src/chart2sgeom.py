"""chart2sgeom.py CHART.npz OUT_geom.npz : geometry file read by make_submission_image_v1.py (Q = 3D position of every chart pixel,
valid), taken here from the chart computed from the mesh alone by mesh2chart.py."""
import sys, numpy as np
g = np.load(sys.argv[1]); np.savez_compressed(sys.argv[2], Q=g['P'], valid=g['valid'])
