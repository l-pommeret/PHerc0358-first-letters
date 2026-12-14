# style_priyank.py : F1 rendered like Priyank Aranke's PHerc 211 figure (ink probability in a jet colour ramp laid over the CT surface texture,
# green 4 cm^2 rectangle, 1 cm bar, reading below; no stroke drawn on the ink). Model = his released weights (studio-softloss-20261023), frozen.
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.cm as cm
from PIL import Image, ImageDraw, ImageFont
O='/workdir/pommeret/ink0306/prix_out/priyank_F1/'
valid=np.load('/dev/shm/pommeret_deroule_inkfond/chart.npz')['valid'][1700:4700,2400:5800]
s=np.load(O+'surface_mid.npy'); lo,hi=np.percentile(s[valid],[1,99.5]); g=np.clip((s-lo)/(hi-lo),0,1)
SERIF='/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'; SANS='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; SB='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
F=lambda p,n: ImageFont.truetype(p,n)
L=[('Δ',2450,930,1),('Α',2830,930,0),('Ι',3060,930,0),
   ('Λ',248,1490,1),('Ο',666,1490,0),('Γ',1062,1490,0),('Ο',1348,1490,0),('Ν',1744,1490,0),('Ο',2272,1490,0),('Υ',2800,1490,0),
   ('Ι',230,2190,1),('Η',520,2190,0),('Δ',1060,2190,1),('Ι',1530,2190,0),('Κ',2100,2190,0),('Α',2390,2190,0),('Ι',2585,2190,0),('Α',2860,2190,0),
   ('Γ',380,2830,0),('Ι',1815,2830,1),('Ψ',2888,2830,0)]
ROWS=[[('Δ',1),('Α',0),('Ι',0)],[('Λ',1),('Ο',0),('Γ',0),('Ο',0),('Ν',0),('Ο',0),('Υ',0)],
      [('Ι',1),('Η',0),('Δ',1),('Ι',0),('…',None),('Κ',0),('Α',0),('Ι',0),('Α',0)],[('Γ',0),('…',None),('Ι',1),('Ψ',0)]]
RECT=(100,1000,3090,2500)   # 2990 x 1500 px = 28.0 x 14.0 mm = 3.93 cm^2 (rows 2-3)
def page(p,title,out,labels=False,reading=True,rect=True):
    jet=cm.jet(np.clip(p,0,1))[...,:3]; a=0.5
    rgb=(1-a)*np.repeat(g[...,None],3,-1)+a*jet; rgb[~valid]=0.08
    body=Image.fromarray((255*rgb).astype(np.uint8)); H,W=p.shape; top=90; bottom=(700 if reading else 200)
    S=Image.new('RGB',(W+120,H+top+bottom),(255,255,255)); S.paste(body,(60,top)); d=ImageDraw.Draw(S)
    d.text((60,20),title,fill=(0,0,0),font=F(SB,50))
    if rect: d.rectangle([60+RECT[0],top+RECT[1],60+RECT[2],top+RECT[3]],outline=(40,220,40),width=10)
    if labels:
        fL=F(SB,92)
        for ch,x,y,unc in L:
            X=x+60; Y=y+top; bb=d.textbbox((0,0),ch,font=fL); w,h=bb[2]-bb[0],bb[3]-bb[1]
            d.rounded_rectangle([X-w/2-22,Y-14,X+w/2+22,Y+h+52],radius=18,fill=(255,255,255),outline=(120,120,120),width=3)
            d.text((X-w/2-bb[0],Y-bb[1]),ch,fill=(150,20,20) if unc else (0,0,0),font=fL)
            if unc: d.ellipse([X-11,Y+h+66,X+11,Y+h+88],fill=(150,20,20))
    yb=H+top+50; d.line([60,yb,60+1068,yb],fill=(0,0,0),width=10); d.text((60+1068/2-60,yb+15),'1 cm',fill=(0,0,0),font=F(SB,44))
    if reading:
        fR=F(SERIF,120); x=60; y=yb+110
        for r,row in enumerate(ROWS):
            for ch,unc in row:
                bb=d.textbbox((0,0),ch,font=fR); w=bb[2]-bb[0]
                d.text((x-bb[0],y),ch,fill=(0,0,0),font=fR)
                if unc: d.ellipse([x+w/2-11,y+160,x+w/2+11,y+182],fill=(0,0,0))
                x+=w+18
            if r<len(ROWS)-1:
                bb=d.textbbox((0,0),'/',font=fR); d.text((x+30,y),'/',fill=(120,120,120),font=fR); x+=bb[2]-bb[0]+90
        d.text((60,y+230),'Modèle publié de Priyank Aranke (studio-softloss-20261023, prix PHerc 211), gelé, jamais entraîné sur 0358 ; 16 plans du CT à 9,36 µm. Rectangle vert : 28 × 14 mm = 3,9 cm² (rangées 2–3).',fill=(0,0,0),font=F(SANS,34))
        d.text((60,y+275),'Lecture du 14/11 (point souscrit : lettre incertaine). Aucun trait dessiné sur l\'encre.',fill=(0,0,0),font=F(SANS,34))
    S.save(O+out+'.jpg',quality=92); t=S.copy(); t.thumbnail((2000,2000)); t.save(O+out+'_2000.jpg',quality=90); print(out,S.size)
pr=np.load(O+'ink_read.npy'); pv=np.load(O+'ink_reversed.npy')
page(pr,'PHerc0358 F1 — encre détectée par le modèle de Priyank Aranke (PHerc 211)','F1_style_priyank')
page(pr,'PHerc0358 F1 — modèle de Priyank Aranke, avec la lecture sous les lettres','F1_style_priyank_lettres',labels=True,reading=False,rect=False)
page(pv,'Témoin : même modèle, ordre des couches inversé (l\'encre doit disparaître)','F1_style_priyank_temoin_inverse',reading=False,rect=False)
