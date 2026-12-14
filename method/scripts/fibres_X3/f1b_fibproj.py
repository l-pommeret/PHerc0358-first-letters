"""f1b_fibproj.py STACK.npy INKMAP.npz OUT.npz [block=320] [step=80] [EXCLUDE.npy] [--selftest] : direction field of the HORIZONTAL fibre family by PROJECTION.
For each block (isotropic Gaussian window, sigma = block/4) and each trial direction t in [-25, +25] deg (step 0.5), the band-passed CT (planes 1-2 and 3-4 voxels
under the interface) is summed along the lines of direction t; the score is the variance of that transverse profile.  Long straight fibres give a sharp profile
when t is their direction.  The estimate is the maximum of the score (parabolic refinement); its weight is the contrast of the peak.  With an isotropic window
the score of a rotated image is the same curve shifted by the rotation: the estimator follows a rotation exactly (checked by --selftest), which a windowed
mean of gradient directions does not.  Pixels of the ink map above 0.42 (dilated 6 px) and of EXCLUDE are left out: no stroke of writing steers the geometry.
Angles: degrees, 0 = +x of the chart, negative = rising to the right (y down)."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'
from scipy import ndimage as ndi
from multiprocessing import Pool
TH = np.arange(-25, 25.01, 0.5); CT_, ST_ = np.cos(np.radians(TH)), np.sin(np.radians(TH))
def bandpass(img, valid, lo=1.5, hi=10.0):
    v = valid.astype(np.float32); a = np.where(valid, img, 0).astype(np.float32)
    return np.where(valid, ndi.gaussian_filter(a, lo) / np.maximum(ndi.gaussian_filter(v, lo), 1e-3) - ndi.gaussian_filter(a, hi) / np.maximum(ndi.gaussian_filter(v, hi), 1e-3), 0).astype(np.float32)
def block_angle(hs, m, B):
    """hs: list of band-passed images (B x B), m: bool mask. Returns angle, weight (peak contrast), coverage."""
    yy, xx = np.mgrid[0:B, 0:B].astype(np.float32); yy -= (B - 1) / 2; xx -= (B - 1) / 2; w = np.exp(-(yy ** 2 + xx ** 2) / (2 * (B / 4.0) ** 2)) * m; cov = float(w.sum() / np.exp(-(yy ** 2 + xx ** 2) / (2 * (B / 4.0) ** 2)).sum())
    if cov < 0.35: return np.nan, 0.0, cov
    sel = w > 1e-3; ys, xs, ws = yy[sel], xx[sel], w[sel]; S = np.zeros(len(TH)); nb = int(B * 1.5)
    for h in hs:
        hv = h[sel] * ws
        for i in range(len(TH)):
            k = np.round(ys * CT_[i] - xs * ST_[i] + nb / 2).astype(np.int64); sw = np.bincount(k, ws, minlength=nb); sh = np.bincount(k, hv, minlength=nb); ok = sw > 0.02 * sw.max(); p = sh[ok] / sw[ok]
            S[i] += (sw[ok] * p ** 2).sum() / sw[ok].sum()
    i = int(np.argmax(S)); base = np.median(S); spread = np.median(np.abs(S - base)) + 1e-9
    if i == 0 or i == len(TH) - 1: return float(TH[i]), 0.0, cov
    d = 0.5 * (S[i - 1] - S[i + 1]) / (S[i - 1] - 2 * S[i] + S[i + 1]); return float(TH[i] + 0.5 * d), float(min((S[i] - base) / (8 * spread), 1.0) * cov), cov
def init(stack_path, inkp, exclp):
    global HS, M
    st = np.load(stack_path, mmap_mode='r'); valid = np.asarray(st[12]) > 0; H, W = valid.shape; ink = np.nan_to_num(np.load(inkp)['array'].astype(np.float32))[:H, :W]; M = ndi.binary_erosion(valid, iterations=6) & ~ndi.binary_dilation(ink > 0.42, iterations=6)
    if exclp: M &= ~ndi.binary_dilation(np.load(exclp)[:H, :W], iterations=8)
    HS = [bandpass(np.asarray(st[a:b + 1]).astype(np.float32).mean(0), valid) for a, b in ((13, 14), (15, 16))]
def work(args):
    y, x, B = args; return block_angle([h[y:y + B, x:x + B] for h in HS], M[y:y + B, x:x + B], B)
if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]; stack, inkp, out = args[:3]; B = int(args[3]) if len(args) > 3 else 320; S_ = int(args[4]) if len(args) > 4 else 80; exclp = args[5] if len(args) > 5 else ''
    init(stack, inkp, exclp); H, W = M.shape
    if '--selftest' in sys.argv:
        import cv2
        for name, (yc, xc) in {'flank row 4': (2820, 1450), 'flank row 3': (2250, 1570), 'flank, 3-4 interline near the hinge': (2480, 1650), 'W5 near the hinge': (2450, 2250), 'W5': (2575, 3200)}.items():
            P = B; sl = (slice(yc - P, yc + P), slice(xc - P, xc + P)); line = []
            for a in (0, -8, -4, 4, 8):
                R = cv2.getRotationMatrix2D((P - 0.5, P - 0.5), a, 1.0); hr = [cv2.warpAffine(h[sl], R, (2 * P, 2 * P), flags=cv2.INTER_LINEAR) for h in HS]; mr = cv2.warpAffine(M[sl].astype(np.uint8), R, (2 * P, 2 * P), flags=cv2.INTER_NEAREST) > 0
                c = (slice(P - B // 2, P + B // 2), slice(P - B // 2, P + B // 2)); r = block_angle([h[c] for h in hr], mr[c], B); line.append((a, r[0], r[1]))
            print('%-36s' % name, ' | '.join('rot %+d -> %+6.2f (expected %+6.2f, w %.2f)' % (a, r, line[0][1] - a, w) for a, r, w in line))
        sys.exit()
    ys = np.arange(0, H - B + 1, S_); xs = np.arange(0, W - B + 1, S_); jobs = [(y, x, B) for y in ys for x in xs]
    with Pool(6, initializer=init, initargs=(stack, inkp, exclp)) as pool: res = pool.map(work, jobs, chunksize=16)
    A = np.array([r[0] for r in res], np.float32).reshape(len(ys), len(xs)); Wt = np.array([r[1] for r in res], np.float32).reshape(len(ys), len(xs))
    np.savez_compressed(out, angle=A, weight=Wt, ys=ys + B // 2, xs=xs + B // 2, block=B, step=S_); ok = np.isfinite(A) & (Wt > 0.2)
    print('fibre field by projection', A.shape, 'blocks', int(np.isfinite(A).sum()), 'with weight > 0.2:', int(ok.sum()), 'angle pct 5/25/50/75/95', np.percentile(A[ok], [5, 25, 50, 75, 95]).round(2))
