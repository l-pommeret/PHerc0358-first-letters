import sys, numpy as np, zarr
sys.dont_write_bytecode=True
from PIL import Image
S='/workdir/pommeret/ink0306/prix_out/siteb0358_sol/'
O='/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'
z=zarr.open(S+'renders/B_patch_flat.zarr',mode='r')
print(z.shape,z.dtype)
st=np.asarray(z[:])   # 41 x H x W uint8
valid=np.load(S+'ink/B_patch/valid.npz')['array']
np.save('/dev/shm/pommeret_fable0358_2/Bp_stack.npy',st)
# plane profile
prof=[float(st[k][valid].mean()) for k in range(41)]
print('mean profile',np.round(prof,1))
# air gap: count of planes among 0..19 with value<90 (contiguous from plane 19 backwards)
air=(st[:20]<90)
gap=np.zeros(st.shape[1:],np.int16); alive=np.ones(st.shape[1:],bool)
for k in range(19,-1,-1):
    alive&=air[k]; gap+=alive
print('gap hist',np.bincount(gap[valid].ravel(),minlength=21)/valid.sum())
# first-air distance: number of planes before 20 until first air voxel (contact thickness)
firstair=np.full(st.shape[1:],20,np.int16)
for k in range(0,20):
    firstair[air[k]]=19-k
img=np.clip(gap*12,0,255).astype(np.uint8); img[~valid]=128
Image.fromarray(img[::2,::2]).save(O+'Bp_gap.png')
img=np.clip(255-firstair*12,0,255).astype(np.uint8); img[~valid]=128
Image.fromarray(img[::2,::2]).save(O+'Bp_firstair.png')
for k in (16,19,20,21,23,26):
    Image.fromarray(st[k][::2,::2]).save(O+f'Bp_ct{k:02d}.png')
