"""fibangle.py STACK.npy [plane] : angle (degrees, modulo 90) to give to rotate_stack.py so that the fibre weave of the interface
plane becomes axis-aligned. Order-4 symmetric gradient-orientation moment; self-test by rotating the image by a known angle."""
import sys, numpy as np, cv2
sys.dont_write_bytecode = True
from scipy import ndimage as ndi
def est(img, mask):
    g = ndi.gaussian_filter(img.astype(np.float32), 2.0); gy = ndi.sobel(g, 0); gx = ndi.sobel(g, 1)
    m = ndi.binary_erosion(mask, iterations=12); w = np.hypot(gx, gy)[m]; th = np.arctan2(gy[m], gx[m])
    w = np.minimum(w, np.percentile(w, 99)); m4 = (w * np.exp(4j * th)).sum() / w.sum()
    return float(np.degrees(np.angle(m4)) / 4), float(abs(m4))
def rot(img, ang):
    H, W = img.shape; M = cv2.getRotationMatrix2D(((W - 1) / 2, (H - 1) / 2), ang, 1.0); return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR)
if __name__ == '__main__':
    st = np.load(sys.argv[1], mmap_mode='r'); k = int(sys.argv[2]) if len(sys.argv) > 2 else st.shape[0] // 2 + 1
    img = np.asarray(st[k]); mask = img > 0
    a0, c0 = est(img, mask); print('estimate on stack', round(a0, 2), 'coherence', round(c0, 3))
    for a in (10, 25, -30):
        ar, cr = est(rot(img, a), rot(mask.astype(np.uint8), a) > 0); d = ((ar - a0 + 45) % 90) - 45
        print('  self-test: image rotated by', a, '-> estimate changes by', round(d, 2))
    print('ALIGN_ANGLE (to pass to rotate_stack.py, modulo 90):', round(a0, 2), '(valid if self-test change = -rotation; else use the opposite sign)')
