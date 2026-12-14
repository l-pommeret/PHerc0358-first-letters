import sys, numpy as np
sys.dont_write_bytecode=True
from PIL import Image
O='/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'
st=np.load('/dev/shm/pommeret_fable0358_2/Bp_stack.npy',mmap_mode='r')
S='/workdir/pommeret/ink0306/prix_out/siteb0358_sol/'
ink=np.load(S+'ink/B_patch/rv3_d+00_a-0.05_reverse.npz')['array'].astype(np.float32)
rows=[int(a) for a in sys.argv[1:]]
out=[]
for r in rows:
    sec=np.asarray(st[:,r,:])            # 41 x W
    sec=np.repeat(sec,6,axis=0)          # stretch depth x6
    bar=(255*(1-np.clip((ink[r]-0.25)/0.5,0,1))).astype(np.uint8)
    bar=np.repeat(bar[None],14,axis=0)
    out.append(np.vstack([bar,sec,np.full((6,sec.shape[1]),255,np.uint8)]))
img=np.vstack(out)
Image.fromarray(img[:, :1700]).save(O+'xsec_left.png')
Image.fromarray(img[:, 1500:3289]).save(O+'xsec_right.png')
