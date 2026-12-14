"""secc.py OUT.png STACK.npy x1,x2,... y0 y1 [geom] : depth sections along map COLUMNS (air side up), depth x4; marks rows where pixels are 'new'"""
import numpy as np, cv2, sys
st=np.load(sys.argv[2],mmap_mode='r'); xs=[int(v) for v in sys.argv[3].split(',')]; y0,y1=int(sys.argv[4]),int(sys.argv[5]); C=st.shape[0]//2
new=np.load(sys.argv[6])['new'] if len(sys.argv)>6 else None
rows=[]
for x in xs:
    a=np.asarray(st[:,y0:y1,x]).astype(np.uint8); a=cv2.resize(a,None,fx=1,fy=4,interpolation=cv2.INTER_NEAREST); a=cv2.cvtColor(a,cv2.COLOR_GRAY2BGR)
    a[C*4,::6]=(0,255,255)
    if new is not None:
        nn=new[y0:y1,x]; a[-3:,nn]=(0,0,255)
    cv2.putText(a,'x=%d'%x,(5,14),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,0),1); rows.append(a); rows.append(np.full((4,a.shape[1],3),255,np.uint8))
cv2.imwrite(sys.argv[1],np.vstack(rows))
