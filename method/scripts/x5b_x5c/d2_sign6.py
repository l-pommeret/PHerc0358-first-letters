"""d2_sign6.py : sign 6 on X5b, part by part (boxes of fable0358_signe6, carried into the chart of X5b through the source coordinates of the re-flattening):
area above 0.5 on X5 and on X5b, strict reading (minimum from -4 to +4), other frozen readers, the stack of the official tool read by Reader V3, response by depth (-16 .. +16),
controls (reversed plane order at 5 depths, permuted planes at 3 depths, other readers reversed).  -> private/sign6_on_X5b_parts_table.json"""
import numpy as np, json
import scipy.ndimage as ndi
MM2=9.362e-3**2; a,b,c,d=1940,2700,1380,2080
L=lambda t: np.nan_to_num(np.load('maps/%s.npz'%t)['array'].astype(np.float32),nan=0)
g=np.load('keep/X5b_geom.npz'); sx=g['srcx'][a:b,c:d]; sy=g['srcy'][a:b,c:d]
parts=dict(lobe=(2130,2262,1590,1722), jonction=(2160,2240,1722,1780), bras_droit=(2140,2222,1780,1900), hampe=(2222,2395,1722,1815), pied=(2262,2400,1590,1700))
offs=list(range(-16,17,2)); R=np.stack([L('S6_rv3_o%+03d_reverse'%o) for o in offs]); F={o:L('S6_rv3_o%+03d_forward'%o) for o in (-8,-4,0,4,8)}; Sh={o:L('S6_rv3_o%+03d_reverse_shuffle'%o) for o in (-4,0,4)}
cons=L('XK_cons_rv3tta')[a:b,c:d]; x5=np.nan_to_num(np.load('/dev/shm/pommeret_fable0358_x5/maps/XJ_cons_rv3tta.npz')['array'].astype(np.float32),nan=0)[a:b,c:d]
tube=L('XK_tube_o+00_reverse')[a:b,c:d]; u3d=L('XK_u3d_o+00_reverse')[a:b,c:d]; tr=L('XK_trace_o+00_reverse')[a:b,c:d]; tubef=L('XK_tube_o+00_forward')[a:b,c:d]; u3df=L('XK_u3d_o+00_forward')[a:b,c:d]; trf=L('XK_trace_o+00_forward')[a:b,c:d]
strict=R[[offs.index(o) for o in (-4,-2,0,2,4)]].min(0)
pad=lambda m: np.pad(m, ((0, (b-a)-m.shape[0]), (0, (d-c)-m.shape[1])))
vc=pad(L('VC25_rv3_o+00_reverse')); vcc=pad(np.mean([L('VC25_rv3_o+00_reverse'),L('VC25_rv3_o-02_reverse'),L('VC25_rv3_o+02_reverse'),L('VC25_rv3_o+00_reverse_r90')],0)); vcf=pad(L('VC25_rv3_o+00_forward')); vcs=pad(L('VC25_rv3_o+00_reverse_shuffle')); vcmin=pad(np.min([L('VC25_rv3_o%+03d_reverse'%o) for o in (-4,-2,0,2,4)],0))
out={}; mysingle=R[offs.index(0)]; hh,ww=L('VC25_rv3_o+00_reverse').shape
out['official_stack_vs_mine']=dict(corr=round(float(np.corrcoef(vc[:hh,:ww].ravel(),mysingle[:hh,:ww].ravel())[0,1]),4), dice=round(float(2*((vc[:hh,:ww]>0.5)&(mysingle[:hh,:ww]>0.5)).sum()/((vc[:hh,:ww]>0.5).sum()+(mysingle[:hh,:ww]>0.5).sum())),3)); print(out['official_stack_vs_mine'])
for n,(p0,p1,q0,q1) in parts.items():
    m=(sy>=p0)&(sy<p1)&(sx>=q0)&(sx<q1); mk=m&(cons>0.5); prof=[float(R[i][mk].mean()) for i in range(len(offs))] if mk.any() else []
    row=dict(area_gt05_mm2=dict(X5=round(float(((x5>0.5)[p0-a:p1-a,q0-c:q1-c]).sum()*MM2),2), X5b=round(float((m&(cons>0.5)).sum()*MM2),2), strict_min_m4_p4=round(float((m&(strict>0.5)).sum()*MM2),2), tube384=round(float((m&(tube>0.5)).sum()*MM2),2), u3d256=round(float((m&(u3d>0.5)).sum()*MM2),2), TRACE=round(float((m&(tr>0.5)).sum()*MM2),2), official_stack=round(float((m&(vcc>0.5)).sum()*MM2),2), official_stack_strict=round(float((m&(vcmin>0.5)).sum()*MM2),2)),
             max_X5b=round(float(cons[m].max()),2), mean_response_in_mark_by_depth={str(o): round(p,2) for o,p in zip(offs,prof)},
             controls_area_gt05_mm2=dict(reversed={str(o): round(float((m&(F[o]>0.5)).sum()*MM2),2) for o in F}, permuted={str(o): round(float((m&(Sh[o]>0.5)).sum()*MM2),2) for o in Sh}, tube384_reversed=round(float((m&(tubef>0.5)).sum()*MM2),2), u3d256_reversed=round(float((m&(u3df>0.5)).sum()*MM2),2), TRACE_reversed=round(float((m&(trf>0.5)).sum()*MM2),2), official_stack_reversed=round(float((m&(vcf>0.5)).sum()*MM2),2), official_stack_permuted=round(float((m&(vcs>0.5)).sum()*MM2),2)),
             controls_max=dict(reversed=round(float(max(F[o][m].max() for o in F)),2), permuted=round(float(max(Sh[o][m].max() for o in Sh)),2)))
    out[n]=row; print(n, json.dumps(row))
l,nn=ndi.label(cons>0.5); k=l[2300-a, 1790-c]; mk=l==k; prof=[float(R[i][mk].mean()) for i in range(len(offs))]
out['whole_mark']=dict(mm2=round(float(mk.sum()*MM2),2), bbox_y0_y1_x0_x1=[int(np.nonzero(mk)[0].min()+a), int(np.nonzero(mk)[0].max()+a), int(np.nonzero(mk)[1].min()+c), int(np.nonzero(mk)[1].max()+c)], strict_mm2=round(float((mk&(strict>0.5)).sum()*MM2),2), by_depth=dict(zip(map(str,offs),[round(p,2) for p in prof])),
                       reversed_gt05_mm2={str(o): round(float((mk&(F[o]>0.5)).sum()*MM2),2) for o in F}, permuted_gt05_mm2={str(o): round(float((mk&(Sh[o]>0.5)).sum()*MM2),2) for o in Sh}, tube384_mm2=round(float((mk&(tube>0.5)).sum()*MM2),2), u3d256_mm2=round(float((mk&(u3d>0.5)).sum()*MM2),2), TRACE_mm2=round(float((mk&(tr>0.5)).sum()*MM2),2), official_stack_mm2=round(float((mk&(vcc>0.5)).sum()*MM2),2))
print('whole mark', json.dumps(out['whole_mark'])); json.dump(out, open('private/sign6_on_X5b_parts_table.json','w'), indent=1)
