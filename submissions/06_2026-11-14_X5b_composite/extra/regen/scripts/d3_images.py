# d3_images.py : clean images of inkfond A on the geom chart (no stroke drawn): adapted tone, papyrus composite, reversed control; support outline variant
import numpy as np, tifffile, json
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
T='/dev/shm/pommeret_deroule_inkfond'; O='/workdir/pommeret/ink0306/prix_out/deroule_inkfond/'
A=np.load(O+'inkfond_held0841_A_geom_read.npz')['array'].astype(np.float32); R=np.load(O+'inkfond_held0841_A_geom_reversed.npz')['array'].astype(np.float32)
v=np.isfinite(A); p50,p995=np.percentile(A[v],[50,99.5])
stk=np.load(T+'/stack.npy',mmap_mode='r'); c=stk.shape[0]//2
ct=np.mean([np.asarray(stk[c+k],np.float32) for k in (1,2,3)],0); lo,hi=np.percentile(ct[v],[1,99.5]); g=np.clip((ct-lo)/(hi-lo),0,1)
# supported part of the geom surface (same node grid): nodes valid in the "soutenu" mesh
Ss='/workdir/pommeret/ink0306/prix_out/fable0358_geom/surfaces/PHerc0358_siteB_X5b_geom_soutenu.tifxyz'
sv=np.all(np.stack([tifffile.imread(f'{Ss}/{n}.tif') for n in 'zyx'])>0,axis=0)
H,W=A.shape; sup=np.zeros((H,W),bool); up=np.kron(sv,np.ones((4,4),bool))[:H,:W]; sup[:up.shape[0],:up.shape[1]]=up
def F(s,b=False):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf'%('-Bold' if b else ''),s)
    except Exception: return ImageFont.load_default()
def gray(X):
    t=255*(1-np.clip((np.nan_to_num(X,nan=p50)-p50)/(p995-p50),0,1)); im=np.stack([t,t,t],-1); im[~np.isfinite(X)]=(228,231,236); return im
def pap(X):
    dark=np.array([96,68,40],np.float32); light=np.array([236,214,172],np.float32); base=dark+(light-dark)*g[...,None]**0.9
    al=np.clip((np.nan_to_num(X,nan=p50)-p50)/(p995-p50),0,1)**0.85; out=base*(1-0.93*al[...,None])+np.array([22,16,12],np.float32)*0.93*al[...,None]
    out[~np.isfinite(X)]=(250,248,244); return out
def finish(body,name,cap,outline=False):
    h,w=body.shape[:2]; img=Image.fromarray(body.astype(np.uint8))
    if outline:
        e=sup^ndi.binary_erosion(sup,iterations=6); arr=np.array(img); arr[e]=(0,150,70); img=Image.fromarray(arr)
    Wd=Image.new('RGB',(w+120,h+210),(255,255,255)); Wd.paste(img,(60,60)); d=ImageDraw.Draw(Wd)
    d.line([60,h+100,60+1069,h+100],fill=(0,0,0),width=10); d.text((60+1069+25,h+75),'1 cm',fill=(0,0,0),font=F(40,True))
    d.text((60,h+145),'PHerc0358, site B : surface « geom » (fable0358_geom, 27,7 cm², dont 15,7 soutenus). Modèle inkfond_held0841_A (Reader V3 affiné sur 1447, aucun 0358). '+cap+' 1 px = 1 voxel. Aucun trait dessiné.',fill=(30,30,30),font=F(30))
    Wd.save(O+name+'.jpg',quality=92); Wd.resize((Wd.width*35//100,Wd.height*35//100),Image.LANCZOS).save(O+name+'_35pc.jpg',quality=90)
finish(gray(A),'geom_inkfondA_encre','Ton : médiane %.2f → blanc, centile 99,5 %.2f → noir.'%(p50,p995))
finish(pap(A),'geom_inkfondA_encre_sur_papyrus','Encre posée sur le CT 1–3 voxels sous la face.')
finish(pap(A),'geom_inkfondA_encre_sur_papyrus_partie_soutenue','Contour vert : partie soutenue (15,7 cm²).',outline=True)
finish(gray(R),'geom_inkfondA_TEMOIN_ordre_inverse','TÉMOIN : plans en ordre inversé, même ton.')
print('IMAGES_DONE',p50,p995)
