import sys, numpy as np
sys.dont_write_bytecode=True
from PIL import Image
S='/workdir/pommeret/ink0306/prix_out/siteb0358_sol/'
O='/workdir/pommeret/ink0306/prix_out/fable0358_2/view/'
d=S+'ink/B_patch/'
valid=np.load(d+'valid.npz')['array']
def tone(a, lo=0.25, hi=0.75):
    a=np.clip((a.astype(np.float32)-lo)/(hi-lo),0,1)
    return (255*(1-a)).astype(np.uint8)
def save(name, n, ds=2):
    a=np.load(d+n+'.npz')['array'].astype(np.float32)
    img=tone(a); img[~valid]=200
    Image.fromarray(img).resize((img.shape[1]//ds,img.shape[0]//ds),Image.LANCZOS).save(O+name+'.png')
save('Bp_rv3','rv3_d+00_a-0.05_reverse')
save('Bp_rv3_fwd','rv3_d+00_a-0.05_forward')
save('Bp_rv3_shuf','rv3_d+00_a-0.05_reverse_shuffle')
save('Bp_tube','tube_d+00_a-0.05_reverse')
save('Bp_u3d','u3d_d+00_a-0.05_reverse')
save('Bp_trace','trace_d+00_a-0.05_reverse')
save('Bp_rv3_90','rv3_d+00_a89.95_reverse')
