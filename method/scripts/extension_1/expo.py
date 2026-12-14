"""expo.py TAG : exposure of the face from the 25-plane stack keep/TAG_stack.npy (plane 12 = surface, index increasing into the papyrus).
 air    = number of planes among the 8 above the surface (planes 4..11) darker than 92 (air) ;
 found  = an air->papyrus or joint->papyrus rise is found within +-2 planes of the surface (profile minimum just above, >= 6 grey levels under the body) ;
 classes: 3 = open (>= 3 voxels of air), 2 = thin air (1-2 voxels), 1 = contact with a visible joint, 0 = contact, nothing measured.
Writes keep/TAG_expo.npz (air uint8, cls uint8)."""
from lib import *
tag = sys.argv[1]; st = np.load(f'{T0}/keep/{tag}_stack.npy', mmap_mode='r'); D, H, W = st.shape; c = D // 2
G = np.stack([ndi.uniform_filter(np.asarray(st[k]).astype(np.float32), 3) for k in range(c - 8, c + 6)])     # planes c-8 .. c+5
air = (G[:8] < 92).sum(0).astype(np.uint8)
body = G[9:14].max(0); above = G[4:9].min(0); joint = (body - above) >= 6
cls = np.zeros((H, W), np.uint8); cls[joint] = 1; cls[air >= 1] = 2; cls[air >= 3] = 3; valid = np.asarray(st[c]) > 0; cls[~valid] = 255
np.savez_compressed(f'{T0}/keep/{tag}_expo.npz', air=air, cls=cls)
v = valid.sum(); print('exposure', tag, 'open %.1f%% thin %.1f%% joint %.1f%% contact %.1f%%' % tuple(100 * (cls[valid] == k).mean() for k in (3, 2, 1, 0)))
