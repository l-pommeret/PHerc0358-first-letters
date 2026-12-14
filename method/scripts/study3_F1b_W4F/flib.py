"""Fast helpers (cv2, multi-threaded) shared by the study scripts."""
import numpy as np, cv2
cv2.setNumThreads(6)
def gb(a, s):
    return cv2.GaussianBlur(np.ascontiguousarray(a, dtype=np.float32), (0, 0), s, borderType=cv2.BORDER_REFLECT)
def erode(m, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); return cv2.erode(m.astype(np.uint8), k) > 0
def dilate(m, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); return cv2.dilate(m.astype(np.uint8), k) > 0
def nconv(h, m, s):
    return gb(np.where(m, h, 0), s) / np.maximum(gb(m.astype(np.float32), s), 1e-4)
def offaxis(a, sd=1.0):
    """|g|^2 sin^2(2 theta) and |g|^2 of the fine-scale gradient of plane a (float32)."""
    g = gb(a, sd); gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    e = gx * gx + gy * gy; return 4 * gx * gx * gy * gy / (e + 1.0), e
def n8(a, lo, hi): return (255 * np.clip((np.asarray(a, dtype=np.float32) - lo) / (hi - lo), 0, 1)).astype(np.uint8)
def corr(a, b, m, step=3):
    return float(np.corrcoef(a[m][::step], b[m][::step])[0, 1])
