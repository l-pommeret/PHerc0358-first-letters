# belle_image.py : clean image of PHerc0358 site B, sheet F1, rows 1-4 (no stroke drawn), two renderings
import numpy as np, os, json
from PIL import Image, ImageDraw, ImageFont
P='/workdir/pommeret/ink0306/prix_out/fable0358_x5b/maps/'; O='/workdir/pommeret/ink0306/prix_out/belle_image/'; os.makedirs(O,exist_ok=True)
z=np.load(P+'PHerc0358_X5c_reader_maps_whole_chart_uint8.npz'); valid=z['valid']; a=z['cons_rv3tta'].astype(np.float32)/255.
stk=np.load('/dev/shm/pommeret_fable0358_x5b/keep/XK_stack.npy',mmap_mode='r'); c=stk.shape[0]//2
zb=np.load(P+'PHerc0358_X5b_reader_maps_whole_chart_uint8.npz'); vb=zb['valid']
y0,y1,x0,x1=700,3360,1180,4460
v=valid[y0:y1,x0:x1]&vb[y0:y1,x0:x1]; A=a[y0:y1,x0:x1]
ct=np.mean([np.asarray(stk[c+k,y0:y1,x0:x1],np.float32) for k in (1,2,3)],0)
lo,hi=np.percentile(ct[v],[1,99.5]); g=np.clip((ct-lo)/(hi-lo),0,1)
dark=np.array([96,68,40],np.float32); light=np.array([236,214,172],np.float32)
base=dark+(light-dark)*g[...,None]**0.9
al=np.clip((A-0.30)/(0.66-0.30),0,1)**0.85; ink=np.array([22,16,12],np.float32)
pap=base*(1-0.93*al[...,None])+ink*0.93*al[...,None]
bg=np.array([250,248,244],np.float32); pap[~v]=bg
t=255*(1-np.clip((A-0.2)/0.5,0,1)); gry=np.stack([t,t,t],-1); gry[~valid[y0:y1,x0:x1]]=np.array([228,231,236])
def font(s,b=False):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf'%('-Bold' if b else ''),s)
    except Exception: return ImageFont.load_default()
def finish(body,name,line2):
    h,w=body.shape[:2]; im=Image.new('RGB',(w+120,h+190),(255,255,255)); im.paste(Image.fromarray(body.astype(np.uint8)),(60,60)); d=ImageDraw.Draw(im)
    d.line([60,h+95,60+1069,h+95],fill=(0,0,0),width=8); d.text((60+1069+25,h+75),'1 cm',fill=(0,0,0),font=font(34,True))
    d.text((60,h+125),'PHerc0358, site B, feuille F1 (surface X5c), rangées 1 à 4. 1 px = 1 voxel = 9,362 µm. Aucun trait dessiné. '+line2,fill=(40,40,40),font=font(26))
    im.save(O+name+'.png'); im.save(O+name+'.jpg',quality=93)
    s=im.resize((im.width*6//10,im.height*6//10),Image.LANCZOS); s.save(O+name+'_60pc.jpg',quality=90)
finish(pap,'PHerc0358_siteB_F1_rangees_1_a_4_encre_sur_papyrus','Encre : Reader V3 gelé (moyenne de 4 passes) ; fond : CT 1–3 voxels sous la face (X5b, identique à X5c hors deux crêtes du début de la rangée 2).')
finish(gry,'PHerc0358_siteB_F1_rangees_1_a_4_encre_seule','Encre : Reader V3 gelé (moyenne de 4 passes), ton linéaire 0,20 (blanc) à 0,70 (noir).')
json.dump(dict(window_chart_y0_y1_x0_x1=[y0,y1,x0,x1],map='X5c cons_rv3tta',ct='XK_stack X5b planes c+1..c+3',bar_px=1069),open(O+'LISEZ_MOI.json','w'),indent=1)
print('ok', h:=y1-y0, x1-x0, float(v.mean()))
