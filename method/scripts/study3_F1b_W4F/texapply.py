"""texapply.py MODEL.pt OUT_DIR NAME=STACK[:angle|auto] ... : apply the local texture classifier to other surface stacks (25 planes, plane 12 =
interface; .npy or .zarr). Optional rigid rotation to axis-align the fibre weave (angle in degrees, or 'auto' = order-4 estimator).
Writes OUT_DIR/NAME_tex.npy (float16, nan outside valid) and NAME_p12.npy (the rotated interface plane, for display)."""
import os, sys, fcntl
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '4'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
import numpy as np, torch, cv2
sys.path.insert(0, '/workdir/pommeret/ink0306/prix_out/fable0358_3/scripts')
from texlib import net
from flib import gb
T = '/dev/shm/pommeret_fable0358_3'
def est(img, mask):
    g = gb(img, 2.0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3); gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    m = cv2.erode(mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0; w = np.hypot(gx, gy)[m]; th = np.arctan2(gy[m], gx[m])
    w = np.minimum(w, np.percentile(w, 99)); m4 = (w * np.exp(4j * th)).sum() / w.sum(); return float(np.degrees(np.angle(m4)) / 4), float(abs(m4))
def load(p):
    if p.endswith('.zarr'):
        import zarr; return np.asarray(zarr.open(p, mode='r')[:])
    return np.load(p, mmap_mode='r')
def main():
    ck = torch.load(sys.argv[1], map_location='cuda'); m = net(8, ck['dil']).cuda(); m.load_state_dict(ck['state']); m.eval(); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    for spec in sys.argv[3:]:
        name, rest = spec.split('=', 1); ang = None
        if ':' in rest: rest, ang = rest.rsplit(':', 1)
        st = load(rest); C = 12; X = np.stack([np.asarray(st[C + d]) for d in range(-4, 4)]); valid = X[4] > 0; H, W = valid.shape
        if ang is not None:
            ang = est(X[5], valid)[0] if ang == 'auto' else float(ang)
            if abs(ang) > 1.0:
                c = ((W - 1) / 2, (H - 1) / 2); M = cv2.getRotationMatrix2D(c, ang, 1.0); cs, sn = abs(M[0, 0]), abs(M[0, 1]); W2 = int(H * sn + W * cs) + 2; H2 = int(H * cs + W * sn) + 2
                M[0, 2] += W2 / 2 - c[0]; M[1, 2] += H2 / 2 - c[1]
                vr = cv2.warpAffine(valid.astype(np.uint8) * 255, M, (W2, H2), flags=cv2.INTER_LINEAR) > 250
                X = np.stack([cv2.warpAffine(X[j], M, (W2, H2), flags=cv2.INTER_LINEAR) for j in range(8)]); X[:, ~vr] = 0; valid = vr; H, W = valid.shape
                np.save(f'{out}/{name}_M.npy', M)
        pred = np.zeros((H, W), np.float32); B = 1536
        with torch.no_grad():
            for r0 in range(0, H, B):
                for c0 in range(0, W, B):
                    pr0, pr1, pc0, pc1 = max(0, r0 - 32), min(H, r0 + B + 32), max(0, c0 - 32), min(W, c0 + B + 32)
                    xin = torch.from_numpy(np.ascontiguousarray(X[:, pr0:pr1, pc0:pc1])).cuda().float()[None] / 255.; acc = 0
                    for k in range(4):
                        for fl in (False, True):
                            xi = torch.rot90(xin, k, (2, 3)); xi = xi.flip(3) if fl else xi; o = torch.sigmoid(m(xi)); o = o.flip(3) if fl else o; acc = acc + torch.rot90(o, -k, (2, 3))
                    o = (acc / 8)[0, 0].cpu().numpy(); r1 = min(H, r0 + B); c1 = min(W, c0 + B); pred[r0:r1, c0:c1] = o[r0 - pr0:r0 - pr0 + r1 - r0, c0 - pc0:c0 - pc0 + c1 - c0]
        pred[~valid] = np.nan; np.save(f'{out}/{name}_tex.npy', pred.astype(np.float16)); np.save(f'{out}/{name}_p12.npy', X[4])
        print('APPLIED', name, pred.shape, 'angle', ang, 'mean', float(np.nanmean(pred)), 'frac>0.5', float(np.nanmean(pred > .5)), flush=True)
if __name__ == '__main__':
    with open(T + '/gpu.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX); main()
