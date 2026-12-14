# mk_encre_imgs.py : base images for the "encre manquée" annotation page on the F1 core of the geom chart (crop x 2400-5800, y 1700-4700; 1 px = 1 voxel)
# layers: composite (m2+m4+inkfond A), each model, CT mean +1..+3 and +4..+6, composite reversed control; ink overlay; support mask (soutenu / non soutenu / hors surface)
import json, os, sys, numpy as np, tifffile
from PIL import Image
O='/workdir/pommeret/ink0306/prix_out/deroule_inkfond/'; T='/dev/shm/pommeret_deroule_inkfond'; out=sys.argv[1]; q=int(sys.argv[2]) if len(sys.argv)>2 else 80
os.makedirs(out,exist_ok=True); y0,y1,x0,x1=1700,4700,2400,5800; sizes={}
def save(name,a,png=False):
    p=os.path.join(out,name+('.png' if png else '.webp'))
    (Image.fromarray(a).save(p,optimize=True) if png else Image.fromarray(a).save(p,'WEBP',quality=q,method=6)); sizes[name]=os.path.getsize(p)
def inkgray(X,ref=None):   # dark = ink, like the shared images
    if ref is None:
        v=np.isfinite(X); p50,p995=np.percentile(X[v],[50,99.5]); X=(X-p50)/(p995-p50)
    t=255*(1-np.clip(np.nan_to_num(X,nan=0),0,1)); return (t+.5).astype(np.uint8)
C=np.load(O+'composite_m2_m4_inkfondA_geom_read.npz')['array'][y0:y1,x0:x1].astype(np.float32)
Cr=np.load(O+'composite_m2_m4_inkfondA_geom_reversed.npz')['array'][y0:y1,x0:x1].astype(np.float32)
save('comp',inkgray(C,1)); save('tem',inkgray(Cr,1))
save('ink',(255*np.clip(np.nan_to_num(C,nan=0),0,1)+.5).astype(np.uint8))
for k,f in [('m2','rectina_m2_geom_read.npz'),('m4','rectina_m4_geom_read.npz'),('inkA','inkfond_held0841_A_geom_read.npz'),('rv3','reader_v3_geom_read.npz')]:
    A=np.load(O+f)['array'].astype(np.float32); v=np.isfinite(A); p50,p995=np.percentile(A[v],[50,99.5])
    save(k,inkgray((A[y0:y1,x0:x1]-p50)/(p995-p50),1))
stk=np.load(T+'/stack.npy',mmap_mode='r'); c=stk.shape[0]//2
for k,pl in (('ct13',(1,2,3)),('ct46',(4,5,6)),('ct0',(0,))):
    a=np.mean([np.asarray(stk[c+i,y0:y1,x0:x1],np.float32) for i in pl],0); save(k,np.clip(a+.5,0,255).astype(np.uint8))
valid=np.isfinite(C)
Ss='/workdir/pommeret/ink0306/prix_out/fable0358_geom/surfaces/PHerc0358_siteB_X5b_geom_soutenu.tifxyz'
sv=np.all(np.stack([tifffile.imread(f'{Ss}/{n}.tif') for n in 'zyx'])>0,axis=0); Hc,Wc=np.load(T+'/chart.npz',mmap_mode='r')['valid'].shape
sup=np.zeros((Hc,Wc),bool); up=np.kron(sv,np.ones((4,4),bool))[:Hc,:Wc]; sup[:up.shape[0],:up.shape[1]]=up; sup=sup[y0:y1,x0:x1]
m=np.zeros(valid.shape,np.uint8); m[valid]=128; m[valid&sup]=255; save('support',m,png=True)
meta=dict(shape_hw=[y1-y0,x1-x0],crop_geom_x0_y0=[x0,y0],voxel_um=9.362,ct_planes=dict(ct0='surface',ct13='+1..+3',ct46='+4..+6'),
  composite='mean of Rectina m2, Rectina m4, inkfond A maps, each normalised (median->0, p99.5->1)',quality=q,sizes=sizes)
json.dump(meta,open(os.path.join(out,'meta.json'),'w'),indent=1); print(json.dumps(sizes),sum(sizes.values())/1e6)
