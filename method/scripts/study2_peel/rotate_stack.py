"""rotate_stack.py STACK.npy S_geom.npz T_geom.npz ANGLE_DEG OUT_PREFIX : rigid in-plane rotation of a surface stack and of its 3D
position field (so that the fibre weave is axis-aligned for the readers); crops to the valid bounding box."""
import sys, numpy as np, cv2
sys.dont_write_bytecode = True
st = np.load(sys.argv[1], mmap_mode='r'); sg = np.load(sys.argv[2]); tg = np.load(sys.argv[3]); ang = float(sys.argv[4]); out = sys.argv[5]; half = 48
D, H, W = st.shape; valid = sg['valid']; support = sg['support']; hs = sg['hs']
P = tg['P'].astype(np.float32); N = tg['N'].astype(np.float32); Q = P - (hs - half)[None] * N; del P, N
c = ((W - 1) / 2, (H - 1) / 2); M = cv2.getRotationMatrix2D(c, ang, 1.0)
cos, sin = abs(M[0, 0]), abs(M[0, 1]); W2 = int(H * sin + W * cos) + 2; H2 = int(H * cos + W * sin) + 2
M[0, 2] += W2 / 2 - c[0]; M[1, 2] += H2 / 2 - c[1]
vr = cv2.warpAffine(valid.astype(np.uint8) * 255, M, (W2, H2), flags=cv2.INTER_LINEAR) > 250
sr = cv2.warpAffine(support.astype(np.uint8) * 255, M, (W2, H2), flags=cv2.INTER_NEAREST) > 127
ys, xs = np.nonzero(vr); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
outst = np.zeros((D, y1 - y0, x1 - x0), np.uint8)
for k in range(D):
    r = cv2.warpAffine(np.asarray(st[k]), M, (W2, H2), flags=cv2.INTER_LINEAR)[y0:y1, x0:x1]; r[~vr[y0:y1, x0:x1]] = 0; r[(r == 0) & vr[y0:y1, x0:x1]] = 1; outst[k] = r
np.save(out + '_stack.npy', outst)
Qr = np.stack([cv2.warpAffine(Q[i], M, (W2, H2), flags=cv2.INTER_LINEAR)[y0:y1, x0:x1] for i in range(3)])
np.savez_compressed(out + '_geom.npz', Q=Qr.astype(np.float32), valid=vr[y0:y1, x0:x1], support=sr[y0:y1, x0:x1], M=M, crop=np.array([y0, y1, x0, x1]), angle=ang, src_shape=np.array([H, W]))
print('rotated', outst.shape, 'valid px', int(vr.sum()), 'support px', int(sr.sum()))
