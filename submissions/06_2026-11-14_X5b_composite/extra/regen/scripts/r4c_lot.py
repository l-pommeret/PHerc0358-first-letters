# r4c_lot.py : centred windows on the middle of row 4 (team's N at geom x~3440, round sign at x~3940), 5 maps read + reversed, rows 2-3 distractors
import numpy as np, json, os, random
from PIL import Image, ImageDraw
O='/workdir/pommeret/ink0306/prix_out/deroule_inkfond/'; P='/workdir/pommeret/ink0306/prix_out/rangee4_centre/'
N=P+'neutral/'; Pv=P+'private/'; os.makedirs(N,exist_ok=True); os.makedirs(Pv,exist_ok=True)
M=[('composite','composite_m2_m4_inkfondA_geom_%s.npz'),('rectina_m4','rectina_m4_geom_%s.npz'),('rectina_m2','rectina_m2_geom_%s.npz'),('reader_v3','reader_v3_geom_%s.npz'),('inkfond_A','inkfond_held0841_A_geom_%s.npz')]
W=[('r4_N_centre',3900,2890),('r4_rond_centre',3900,3390)]; Hh,Ww=700,1100
D=[('r2_milieu',2750,3450),('r3_droite',3350,4500)]   # distractors / positives (rows 2-3), read only, two models
def img(X,ref):
    v=np.isfinite(ref); p50,p995=np.percentile(ref[v],[50,99.5])
    t=255*(1-np.clip((np.nan_to_num(X,nan=p50)-p50)/(p995-p50),0,1)); a=np.stack([t,t,t],-1).astype(np.uint8); a[~np.isfinite(X)]=(200,200,200)
    im=Image.new('RGB',(Ww,Hh+40),(255,255,255)); im.paste(Image.fromarray(a),(0,0)); d=ImageDraw.Draw(im); d.rectangle([16,Hh+14,16+1068,Hh+24],fill=(0,0,0)); return im
items=[]
for m,f in M:
    R=np.load(O+f%'read')['array'].astype(np.float32); V=np.load(O+f%'reversed')['array'].astype(np.float32)
    for w,y,x in W:
        items.append(dict(model=m,face='read',win=w,y0=y,x0=x,im=img(R[y:y+Hh,x:x+Ww],R)))
        items.append(dict(model=m,face='reversed_control',win=w,y0=y,x0=x,im=img(V[y:y+Hh,x:x+Ww],R)))
    if m in ('rectina_m4','composite'):
        for w,y,x in D: items.append(dict(model=m,face='read',win=w,y0=y,x0=x,im=img(R[y:y+Hh,x:x+Ww],R)))
rng=random.Random(int.from_bytes(os.urandom(8),'little')); rng.shuffle(items); key=[]
for it in items:
    n='%08x.png'%rng.getrandbits(32); it.pop('im').save(N+n); it['file']=n; key.append(it)
json.dump(dict(chart='geom chart (fable0358_geom tout), 1 px = 1 voxel, bar 1068 px = 1 cm',items=key),open(Pv+'neutral_key_PRIVATE.json','w'),indent=1)
open(N+'LISEZ_MOI.txt','w').write('Lot de relecture à l aveugle. Images anonymes et mélangées, dont des témoins. Barre : 1 cm. Gris uniforme : hors surface. Aucun trait ajouté.\n')
print(len(key),'images')
