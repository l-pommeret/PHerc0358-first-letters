# r4_strips.py : row 4 of F1 (geom chart) model by model at full resolution, same tone rule per map (median -> white, p99.5 of its read -> black), plus reversed controls and CT +2; no stroke drawn
import numpy as np, sys
from PIL import Image, ImageDraw, ImageFont
O='/workdir/pommeret/ink0306/prix_out/deroule_inkfond/'; T='/dev/shm/pommeret_deroule_inkfond'
y0,y1,x0,x1=[int(v) for v in sys.argv[1:5]]; sc=float(sys.argv[5]); tag=sys.argv[6]
M=[('Rectina m4','rectina_m4_geom_%s.npz'),('Rectina m2','rectina_m2_geom_%s.npz'),('Rectina m3','rectina_m3_geom_%s.npz'),('Rectina m1','rectina_m1_geom_%s.npz'),('Reader V3','reader_v3_geom_%s.npz'),('inkfond A','inkfond_held0841_A_geom_%s.npz')]
def F(s):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',s)
    except Exception: return ImageFont.load_default()
def tone(X,ref):
    v=np.isfinite(ref); p50,p995=np.percentile(ref[v],[50,99.5])
    t=255*(1-np.clip((np.nan_to_num(X,nan=p50)-p50)/(p995-p50),0,1)); a=np.stack([t,t,t],-1).astype(np.uint8); a[~np.isfinite(X)]=(215,215,215); return a
rows=[]
for n,f in M:
    R=np.load(O+f%'read')['array'].astype(np.float32); V=np.load(O+f%'reversed')['array'].astype(np.float32)
    rows.append((n,tone(R[y0:y1,x0:x1],R))); rows.append((n+' — TÉMOIN ordre inversé',tone(V[y0:y1,x0:x1],R)))
stk=np.load(T+'/stack.npy',mmap_mode='r'); c=stk.shape[0]//2; ct=np.mean([np.asarray(stk[c+k,y0:y1,x0:x1],np.float32) for k in (1,2,3)],0)
lo,hi=np.percentile(ct,[1,99.5]); g=(255*np.clip((ct-lo)/(hi-lo),0,1)).astype(np.uint8); rows.append(('CT, 1 à 3 voxels sous la face',np.stack([g,g,g],-1)))
h,w=int((y1-y0)*sc),int((x1-x0)*sc); W=Image.new('RGB',(w+40,len(rows)*(h+44)+90),(255,255,255)); d=ImageDraw.Draw(W)
for i,(n,a) in enumerate(rows):
    y=10+i*(h+44); d.text((20,y),n,fill=(0,0,0),font=F(22)); W.paste(Image.fromarray(a).resize((w,h),Image.LANCZOS),(20,y+30))
L=int(1068*sc); d.line([20,W.height-40,20+L,W.height-40],fill=(0,0,0),width=6); d.text((30+L,W.height-58),'1 cm   PHerc0358 F1, rangée 4, surface geom ; aucun trait dessiné',fill=(0,0,0),font=F(22))
W.save(O+f'rangee4_{tag}.jpg',quality=90); print(W.size)
