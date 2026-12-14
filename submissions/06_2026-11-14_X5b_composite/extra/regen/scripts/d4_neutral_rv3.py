# d4_neutral.py : neutral tiles of the geom chart for blind reading: inkfond A read + reversed control, 1100 px tiles (step 900), 1 cm bar = 1068 px at view scale
import numpy as np, json, os, random
from PIL import Image, ImageDraw
O='/workdir/pommeret/ink0306/prix_out/deroule_inkfond/'; N='/workdir/pommeret/ink0306/prix_out/fable0358_geomR3/neutral/'; Pv='/workdir/pommeret/ink0306/prix_out/fable0358_geomR3/private/'
os.makedirs(N,exist_ok=True); os.makedirs(Pv,exist_ok=True)
A=np.load(O+'reader_v3_geom_read.npz')['array'].astype(np.float32); R=np.load(O+'reader_v3_geom_reversed.npz')['array'].astype(np.float32)
v=np.isfinite(A); p50,p995=np.percentile(A[v],[50,99.5]); H,W=A.shape; S=1100; st=900
def img(X):
    t=255*(1-np.clip((np.nan_to_num(X,nan=p50)-p50)/(p995-p50),0,1)); a=np.stack([t,t,t],-1).astype(np.uint8); a[~np.isfinite(X)]=(200,200,200)
    im=Image.new('RGB',(S,S+40),(255,255,255)); im.paste(Image.fromarray(a),(0,0)); d=ImageDraw.Draw(im); d.rectangle([16,S+14,16+1068,S+24],fill=(0,0,0)); return im
items=[]
for y in range(0,H-S//2,st):
    for x in range(0,W-S//2,st):
        y0,x0=min(y,H-S),min(x,W-S); va=v[y0:y0+S,x0:x0+S].mean()
        if va<0.3: continue
        for face,X in (('read',A),('reversed_control',R)):
            items.append(dict(face=face,y0=int(y0),x0=int(x0),valid=float(va),X=X[y0:y0+S,x0:x0+S]))
rng=random.Random(20261115); rng.shuffle(items); corr=[]
for i,it in enumerate(items,1):
    n=f'g{i:03d}.png'; img(it['X']).save(N+n)
    corr.append(dict(name=n,face=it['face'],window_geom_chart_y0_x0_size=[it['y0'],it['x0'],S],valid=it['valid'],
      role='candidate (Reader V3 read)' if it['face']=='read' else 'procedure control (reversed plane order, must be empty)'))
json.dump(dict(chart='geom chart of fable0358_geom tout ; X5c chart = geom - (1376,1204) ; zone A in X5c chart',tone=[float(p50),float(p995)],items=corr),open(Pv+'neutral_correspondance_PRIVATE.json','w'),indent=1)
print('tiles',len(items))
