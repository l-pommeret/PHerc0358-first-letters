"""sec.py OUT.png y1,y2,... x0 x1 [k0 k1] : depth sections of the W2 slab along map rows (air side up), depth magnified 4x"""
import numpy as np, cv2, sys
R='/workdir/pommeret/ink0306/prix_out/fable0358_contact/'
st=np.load(R+(sys.argv[6] if len(sys.argv)>6 else 'keep/W2_thick56.npy'),mmap_mode='r')
ys=[int(v) for v in sys.argv[2].split(',')]; x0,x1=int(sys.argv[3]),int(sys.argv[4]); k0,k1=(int(v) for v in sys.argv[5].split(',')) if len(sys.argv)>5 else (26,76)
C=st.shape[0]//2
rows=[]
for y in ys:
    a=np.asarray(st[k0:k1,y,x0:x1]).astype(np.uint8)
    a=cv2.resize(a,None,fx=1,fy=4,interpolation=cv2.INTER_NEAREST); a=cv2.cvtColor(a,cv2.COLOR_GRAY2BGR)
    yy=(C-k0)*4; a[yy:yy+1,::8]=(0,255,255)
    cv2.putText(a,'y=%d'%y,(5,14),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,0),1)
    rows.append(a); rows.append(np.full((4,a.shape[1],3),255,np.uint8))
cv2.imwrite(sys.argv[1],np.vstack(rows))
