import numpy as np, cv2, sys
sys.dont_write_bytecode=True
K='/workdir/pommeret/ink0306/prix_out/fable0358_2/'
st=np.load(K+'keep/F1_stack.npy',mmap_mode='r'); g=np.load(K+'keep/F1_geom.npz')
Q=g['Q']; valid=g['valid']; sup=g['support']; hs=g['hs']
m=np.nan_to_num(np.load(K+'maps/F1_rv3_o+00_reverse.npz')['array'].astype(np.float32))
y0,y1,x0,x1=1150,2250,0,1300
ct=np.asarray(st[12,y0:y1,x0:x1]).astype(np.float32); ct=np.clip((ct-60)*2.2,0,255).astype(np.uint8)
mm=(m[y0:y1,x0:x1]*255).astype(np.uint8); s=sup[y0:y1,x0:x1].astype(np.uint8)*255
# local stretch: |dQ/dx|, |dQ/dy|
Qs=Q[:,y0:y1,x0:x1]; lx=np.linalg.norm(Qs[:,:,8:]-Qs[:,:,:-8],axis=0)/8; ly=np.linalg.norm(Qs[:,8:,:]-Qs[:,:-8,:],axis=0)/8
lxi=np.zeros(ct.shape,np.uint8); lxi[:,4:-4]=np.clip(lx*127,0,255); lyi=np.zeros(ct.shape,np.uint8); lyi[4:-4,:]=np.clip(ly*127,0,255)
top=np.hstack([ct,mm]); bot=np.hstack([s,lxi]); out=np.vstack([top,bot]); cv2.imwrite('view/F1_left_ct_rv3_sup_stretch.png',cv2.resize(out,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA))
v=valid[y0:y1,x0:x1]
print('stretch x in valid left region pct', np.percentile(lx[v[:,4:-4]],[1,5,25,50,75,95,99]).round(2))
for x in [50,150,250,350,450,600,800]:
    print(x, 'valid frac', v[:,x].mean().round(2), 'sup frac', sup[y0:y1,x].mean().round(2), 'lx med', np.median(lx[:,max(x-4,0)][v[:,x]]).round(2) if v[:,x].any() else None)
