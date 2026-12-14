# d5_composite.py : composite of Rectina m2 + Rectina m4 + inkfond A on the geom chart (each map normalised by its own read: median -> 0, p99.5 -> 1; composite = mean), same for the reversed controls; full-res images of the F1 core (all rows), grey and on papyrus; no stroke drawn
import numpy as np
from PIL import Image, ImageDraw, ImageFont
O='/workdir/pommeret/ink0306/prix_out/deroule_inkfond/'; T='/dev/shm/pommeret_deroule_inkfond'
y0,y1,x0,x1=1700,4700,2400,5800
M=[('rectina_m2','rectina_m2_geom_%s.npz'),('rectina_m4','rectina_m4_geom_%s.npz'),('inkfond_A','inkfond_held0841_A_geom_%s.npz')]
C={'read':[], 'reversed':[]}; info={}
for n,f in M:
    R=np.load(O+f%'read')['array'].astype(np.float32); v=np.isfinite(R); p50,p995=np.percentile(R[v],[50,99.5]); info[n]=(float(p50),float(p995))
    for face in C:
        X=R if face=='read' else np.load(O+f%'reversed')['array'].astype(np.float32)
        C[face].append(np.clip((X-p50)/(p995-p50),-0.5,1.5))
comp={k:np.mean(v,0) for k,v in C.items()}
for k in comp: np.savez_compressed(O+f'composite_m2_m4_inkfondA_geom_{k}.npz',array=comp[k].astype(np.float16))
stk=np.load(T+'/stack.npy',mmap_mode='r'); c=stk.shape[0]//2
ct=np.mean([np.asarray(stk[c+k,y0:y1,x0:x1],np.float32) for k in (1,2,3)],0); vv=np.isfinite(comp['read'][y0:y1,x0:x1]); lo,hi=np.percentile(ct[vv],[1,99.5]); g=np.clip((ct-lo)/(hi-lo),0,1)
def F(s,b=True):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf'%('-Bold' if b else ''),s)
    except Exception: return ImageFont.load_default()
def gray(X):
    t=255*(1-np.clip(np.nan_to_num(X,nan=0),0,1)); a=np.stack([t,t,t],-1); a[~np.isfinite(X)]=(225,225,225); return a
def pap(X):
    dark=np.array([96,68,40],np.float32); light=np.array([236,214,172],np.float32); base=dark+(light-dark)*g[...,None]**0.9
    al=np.clip(np.nan_to_num(X,nan=0),0,1)**0.85; out=base*(1-0.93*al[...,None])+np.array([22,16,12],np.float32)*0.93*al[...,None]; out[~np.isfinite(X)]=(250,248,244); return out
def finish(body,name,cap):
    h,w=body.shape[:2]; img=Image.fromarray(body.astype(np.uint8))
    Wd=Image.new('RGB',(w+120,h+200),(255,255,255)); Wd.paste(img,(60,60)); d=ImageDraw.Draw(Wd)
    d.line([60,h+100,60+1068,h+100],fill=(0,0,0),width=10); d.text((60+1068+25,h+78),'1 cm',fill=(0,0,0),font=F(40))
    d.text((60,h+140),'PHerc0358, site B, feuille F1 (surface geom). Composite de trois modèles gelés, jamais entraînés sur 0358 : Rectina m2, Rectina m4, inkfond A (moyenne des cartes normalisées). '+cap,fill=(30,30,30),font=F(24,False))
    Wd.save(O+name+'.jpg',quality=92); Wd.resize((Wd.width//2,Wd.height//2),Image.LANCZOS).save(O+name+'_50pc.jpg',quality=90)
r=comp['read'][y0:y1,x0:x1]; v=comp['reversed'][y0:y1,x0:x1]
finish(gray(r),'composite_F1_gris','1 px = 1 voxel (9,362 µm). Aucun trait dessiné.')
finish(pap(r),'composite_F1_sur_papyrus','Encre posée sur le CT 1–3 voxels sous la face. 1 px = 1 voxel. Aucun trait dessiné.')
finish(gray(v),'composite_F1_TEMOIN_ordre_inverse','TÉMOIN : mêmes modèles, plans en ordre inversé, même normalisation.')
print('ok',info)
