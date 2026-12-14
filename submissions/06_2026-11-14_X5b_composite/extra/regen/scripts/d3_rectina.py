# d3_rectina.py : side-by-side maps on the F1 core (zone A + rows 0-1) of the geom chart: Reader V3, inkfond A, Rectina m1-m4 (read), and their reversed-order controls; same tone rule per map (median -> white, p99.5 -> black)
import numpy as np, os
from PIL import Image, ImageDraw, ImageFont
O='/workdir/pommeret/ink0306/prix_out/deroule_inkfond/'
y0,y1,x0,x1=1700,4700,2400,5800; sc=0.30
M=[('Reader V3','reader_v3_geom_%s.npz'),('inkfond A','inkfond_held0841_A_geom_%s.npz')]+[('Rectina '+m,'rectina_'+m+'_geom_%s.npz') for m in ('m1','m2','m3','m4')]
def F(s):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',s)
    except Exception: return ImageFont.load_default()
def tile(X,ref):
    v=np.isfinite(ref); p50,p995=np.percentile(ref[v],[50,99.5])
    t=255*(1-np.clip((np.nan_to_num(X,nan=p50)-p50)/(p995-p50),0,1)); a=np.stack([t,t,t],-1).astype(np.uint8); a[~np.isfinite(X)]=(215,215,215)
    im=Image.fromarray(a[y0:y1,x0:x1]); return im.resize((int(im.width*sc),int(im.height*sc)),Image.LANCZOS)
for face in ('read','reversed'):
    tiles=[]
    for name,f in M:
        p=O+f%'read'
        if not os.path.exists(p): continue
        R=np.load(p)['array'].astype(np.float32); X=R if face=='read' else np.load(O+f%'reversed')['array'].astype(np.float32)
        tiles.append((name,tile(X,R)))
    w,h=tiles[0][1].size; cols=3; rows=(len(tiles)+cols-1)//cols
    W=Image.new('RGB',(cols*(w+20)+20,rows*(h+60)+110),(255,255,255)); d=ImageDraw.Draw(W)
    for i,(n,t) in enumerate(tiles):
        cx,cy=20+(i%cols)*(w+20),50+(i//cols)*(h+60); W.paste(t,(cx,cy)); d.text((cx,cy-38),n+('' if face=='read' else ' — TÉMOIN ordre inversé'),fill=(0,0,0),font=F(26))
    L=int(1068*sc); d.line([20,W.height-45,20+L,W.height-45],fill=(0,0,0),width=6); d.text((30+L,W.height-62),'1 cm   PHerc0358 F1, surface geom ; ton de chaque carte : médiane → blanc, centile 99,5 de sa lecture → noir ; aucun trait dessiné',fill=(0,0,0),font=F(22))
    W.save(O+f'rectina_comparaison_{face}.jpg',quality=88); print('saved',face,W.size)
