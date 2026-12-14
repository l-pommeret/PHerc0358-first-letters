"""texnet.py STACK.npy Se.npy LABEL.npy OUT_PREFIX [--centre 12] [--folds rows|cols] [--shift dy,dx] [--iters 2500]
Local texture classifier with a 27-px receptive field (0.25 mm: smaller than a stroke width, so it cannot learn letter shapes).
Weak labels = a reader map; spatial K-fold: every pixel is predicted by a network that never saw its band.
--shift : control, labels translated (wrap-around) before training; evaluation is always against the true labels."""
import os, sys, argparse, time, fcntl
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '4'
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('stack'); ap.add_argument('se'); ap.add_argument('label'); ap.add_argument('out')
ap.add_argument('--centre', type=int, default=12); ap.add_argument('--folds', default='rows'); ap.add_argument('--shift', default='0,0'); ap.add_argument('--iters', type=int, default=2500)
ap.add_argument('--bounds', default=''); ap.add_argument('--dil', default='1,1,2,4,4,1'); ap.add_argument('--width', type=int, default=32); ap.add_argument('--patch', type=int, default=192); ap.add_argument('--gpu', default='1'); ap.add_argument('--planes', default='-4,4'); ap.add_argument('--apply', default='')
a = ap.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
T = '/dev/shm/pommeret_fable0358_3'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texlib import net as _net
DIL = tuple(map(int, a.dil.split(','))); RF = 1 + 2 * sum(DIL)
def net(cin): return _net(cin, DIL, a.width)
def auc(score, lab):
    o = np.argsort(score); r = np.empty(len(o)); r[o] = np.arange(len(o)); n1 = lab.sum(); n0 = len(lab) - n1
    return float((r[lab].sum() - n1 * (n1 - 1) / 2) / max(n1 * n0, 1))
def main():
    st = np.load(a.stack, mmap_mode='r'); Se = np.load(a.se); lab = np.nan_to_num(np.load(a.label).astype(np.float32)); C = a.centre
    p0, p1 = map(int, a.planes.split(',')); X = np.stack([np.asarray(st[C + d]) for d in range(p0, p1)]); cin = X.shape[0]; H, W = Se.shape
    y = np.clip((lab - 0.3) / 0.4, 0, 1); dy, dx = map(int, a.shift.split(','))
    ytrain = np.roll(y, (dy, dx), (0, 1)) if (dy or dx) else y
    ax = 0 if a.folds == 'rows' else 1
    if a.bounds: b = list(map(int, a.bounds.split(',')))
    else:
        cum = np.cumsum(Se.sum(1 - ax)); b = [0] + [int(np.searchsorted(cum, cum[-1] * q)) for q in (.25, .5, .75)] + [Se.shape[ax]]
    print('fold bounds', a.folds, b, 'RF', RF, flush=True)
    dev = 'cuda'; pred = np.zeros((H, W), np.float32); Xt = torch.from_numpy(X)
    for f in range(len(b) - 1):
        torch.manual_seed(358 + f); rng = np.random.default_rng(358 + f); m = net(cin).to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.iters)
        tr = Se.copy(); sl = [slice(None), slice(None)]; sl[ax] = slice(max(0, b[f] - RF - 13), min(Se.shape[ax], b[f + 1] + RF + 13)); tr[tuple(sl)] = False   # 40-px guard band
        ys, xs = np.nonzero(tr[::16, ::16]); ys = ys * 16; xs = xs * 16; P = a.patch; t0 = time.time()
        for it in range(a.iters):
            idx = rng.integers(0, len(ys), 12); xb = []; yb = []; mb = []
            for i in idx:
                r0 = int(np.clip(ys[i] - P // 2 + rng.integers(-24, 24), 0, H - P)); c0 = int(np.clip(xs[i] - P // 2 + rng.integers(-24, 24), 0, W - P))
                k = int(rng.integers(0, 4)); fl = bool(rng.integers(0, 2))
                xx = X[:, r0:r0 + P, c0:c0 + P]; yy = ytrain[r0:r0 + P, c0:c0 + P]; mm = tr[r0:r0 + P, c0:c0 + P]
                xx = np.rot90(xx, k, (1, 2)); yy = np.rot90(yy, k); mm = np.rot90(mm, k)
                if fl: xx = xx[:, :, ::-1]; yy = yy[:, ::-1]; mm = mm[:, ::-1]
                xb.append(np.ascontiguousarray(xx)); yb.append(np.ascontiguousarray(yy)); mb.append(np.ascontiguousarray(mm))
            xb = torch.from_numpy(np.stack(xb)).to(dev).float() / 255.; yb = torch.from_numpy(np.stack(yb)).to(dev); mb = torch.from_numpy(np.stack(mb)).to(dev).float()
            g = 1 + 0.2 * (torch.rand(len(idx), 1, 1, 1, device=dev) - .5); o = 0.06 * (torch.rand(len(idx), 1, 1, 1, device=dev) - .5); xb = xb * g + o
            lo = m(xb)[:, 0]; w = mb * (1 + 4 * yb)
            loss = (F.binary_cross_entropy_with_logits(lo, yb, reduction='none') * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if it % 500 == 0 or it == a.iters - 1: print('fold', f, 'it', it, 'loss %.4f' % loss.item(), 't %.0f' % (time.time() - t0), flush=True)
        m.eval(); torch.save(m.state_dict(), f'{a.out}_fold{f}.pt')
        with torch.no_grad():
            sl = [slice(0, H), slice(0, W)]; sl[ax] = slice(b[f], b[f + 1]); r0, r1 = sl[0].start, sl[0].stop; c0, c1 = sl[1].start, sl[1].stop
            pr0, pr1, pc0, pc1 = max(0, r0 - RF), min(H, r1 + RF), max(0, c0 - RF), min(W, c1 + RF); acc = 0
            xin = Xt[:, pr0:pr1, pc0:pc1].to(dev).float()[None] / 255.
            for k in range(4):
                for fl in (False, True):
                    xi = torch.rot90(xin, k, (2, 3)); xi = xi.flip(3) if fl else xi; o = torch.sigmoid(m(xi))
                    o = o.flip(3) if fl else o; acc = acc + torch.rot90(o, -k, (2, 3))
            o = (acc / 8)[0, 0].cpu().numpy(); pred[r0:r1, c0:c1] = o[r0 - pr0:r0 - pr0 + (r1 - r0), c0 - pc0:c0 - pc0 + (c1 - c0)]
        te = Se.copy(); te2 = np.zeros_like(Se); te2[r0:r1, c0:c1] = True; te &= te2
        s = pred[te][::3]; l = lab[te][::3]
        print('FOLD', f, 'held-out px', int(te.sum()), 'AUC(>0.5 vs <0.35) %.4f' % auc(s[(l > .5) | (l < .35)], (l > .5)[(l > .5) | (l < .35)]), 'corr %.3f' % np.corrcoef(s, l)[0, 1], flush=True)
        del m; torch.cuda.empty_cache()
    np.save(a.out + '_cv.npy', pred.astype(np.float16))
    s = pred[Se][::3]; l = lab[Se][::3]; k = (l > .5) | (l < .35)
    print('ALL held-out AUC %.4f' % auc(s[k], (l > .5)[k]), 'corr %.3f' % np.corrcoef(s, l)[0, 1], 'peakGiB %.2f' % (torch.cuda.max_memory_reserved() / 2**30), flush=True)
if __name__ == '__main__':
    with open(T + '/gpu.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX); main()
