# q_rectina.py : specificity proxy per model on the F1 core crop of the geom chart: share of reversed-control pixels above the read map's p99 / p99.5 thresholds (lower = cleaner), and read/control p99.5 gap
import numpy as np, json
O='/workdir/pommeret/ink0306/prix_out/deroule_inkfond/'
y0,y1,x0,x1=1700,4700,2400,5800
M=[('Reader V3','reader_v3_geom_%s.npz'),('inkfond A','inkfond_held0841_A_geom_%s.npz')]+[('Rectina '+m,'rectina_'+m+'_geom_%s.npz') for m in ('m1','m2','m3','m4')]
out={}
for n,f in M:
    A=np.load(O+f%'read')['array'][y0:y1,x0:x1].astype(np.float32); R=np.load(O+f%'reversed')['array'][y0:y1,x0:x1].astype(np.float32)
    v=np.isfinite(A)&np.isfinite(R); a,r=A[v],R[v]
    t99,t995=np.percentile(a,[99,99.5]); out[n]=dict(fp_at_p99=float((r>t99).mean()/0.01),fp_at_p995=float((r>t995).mean()/0.005),read_p995=float(t995),ctrl_p995=float(np.percentile(r,99.5)),corr_with_rv3=None)
    out[n]['_a']=a
rv=out['Reader V3']['_a']
for n in out: out[n]['corr_with_rv3']=float(np.corrcoef(out[n].pop('_a'),rv)[0,1])
for n,d in out.items(): print(f"{n:12s} témoin>seuil99 {d['fp_at_p99']:.3f}  témoin>seuil99.5 {d['fp_at_p995']:.3f}  p99.5 lu {d['read_p995']:.3f} / témoin {d['ctrl_p995']:.3f}  corr. RV3 {d['corr_with_rv3']:.3f}")
json.dump(out,open(O+'rectina_specificite.json','w'),indent=1)
