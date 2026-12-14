"""a0_chart.py : the whole X5 chart (positions, normals, validity at 1 px/voxel, from the mesh alone: keep/XJ_meshchart.npz of fable0358_x5) -> keep/A_chart.npz"""
import numpy as np, sys
sys.dont_write_bytecode = True
g = np.load('/dev/shm/pommeret_fable0358_x5/keep/XJ_meshchart.npz'); v = g['valid']
np.savez('keep/A_chart.npz', P=g['P'], N=g['N'].astype(np.float32), valid=v); print('valid px', int(v.sum()), v.shape)
