import numpy as np, cv2, sys
sys.dont_write_bytecode=True
K='/workdir/pommeret/ink0306/prix_out/fable0358_2/'
st=np.load(K+'keep/F1_stack.npy',mmap_mode='r'); g=np.load(K+'keep/F1_geom.npz')
Q=g['Q']; N=g['N'].astype(np.float32); valid=g['valid']; sup=g['support']
print('stack',st.shape)
m=np.load(K+'maps/F1_rv3_o+00_reverse.npz')['array'].astype(np.float32)
ct=np.asarray(st[12]).astype(np.float32)
a=cv2.resize(ct,None,fx=.4,fy=.4,interpolation=cv2.INTER_AREA)
b=cv2.resize(np.nan_to_num(m)*255,None,fx=.4,fy=.4,interpolation=cv2.INTER_AREA)
s=cv2.resize(sup.astype(np.uint8)*255,None,fx=.4,fy=.4,interpolation=cv2.INTER_AREA)
cv2.imwrite('view/F1_ct12.png',np.clip((a-60)*2.2,0,255).astype(np.uint8))
cv2.imwrite('view/F1_rv3.png',b.astype(np.uint8)); cv2.imwrite('view/F1_sup.png',s)
# 3D info
ys,xs=np.nonzero(valid)
for (y,x) in [(1600,400),(1700,580),(1700,1000),(1800,2100),(2400,2200),(2400,830),(500,500),(3000,500),(1700,100),(1000,200)]:
    print((y,x),'valid',valid[y,x],'sup',sup[y,x],'Qzyx',Q[:,y,x].round(0),'N',N[:,y,x].round(2))
# rows direction in 3D : d/dx of Q
print('dQ/dx mean (zyx)', np.nanmean((Q[:,1000:3000,2000]-Q[:,1000:3000,1000])/1000,axis=1))
print('dQ/dy mean (zyx)', np.nanmean((Q[:,2500,800:2500]-Q[:,1500,800:2500])/1000,axis=1))
