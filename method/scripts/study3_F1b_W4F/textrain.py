"""textrain.py STACK.npy Se.npy LABEL.npy OUT.pt [--iters 3000] [--dil 1,1,2,4,4,1] : the local texture classifier of texnet.py trained on the
whole exposed support of one surface (for application to OTHER surfaces only; on its own surface use the cross-validated map)."""
import os, sys, argparse, time, fcntl
sys.dont_write_bytecode = True
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '4'
ap = argparse.ArgumentParser(); ap.add_argument('stack'); ap.add_argument('se'); ap.add_argument('label'); ap.add_argument('out')
ap.add_argument('--centre', type=int, default=12); ap.add_argument('--iters', type=int, default=3000); ap.add_argument('--gpu', default='1'); ap.add_argument('--dil', default='1,1,2,4,4,1'); ap.add_argument('--seed', type=int, default=358)
a = ap.parse_args(); os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
T = '/dev/shm/pommeret_fable0358_3'
def net(cin, dil=(1, 1, 2, 4, 4, 1)):
    L = []; c = cin
    for d in dil:
        L += [nn.Conv2d(c, 32, 3, padding=d, dilation=d), nn.BatchNorm2d(32), nn.ReLU(inplace=True)]; c = 32
    L += [nn.Conv2d(32, 1, 1)]; return nn.Sequential(*L)
def main():
    st = np.load(a.stack, mmap_mode='r'); Se = np.load(a.se); lab = np.nan_to_num(np.load(a.label).astype(np.float32)); C = a.centre
    X = np.stack([np.asarray(st[C + d]) for d in range(-4, 4)]); H, W = Se.shape; y = np.clip((lab - 0.3) / 0.4, 0, 1); dil = tuple(map(int, a.dil.split(',')))
    dev = 'cuda'; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); m = net(8, dil).to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.iters); ys, xs = np.nonzero(Se[::16, ::16]); ys = ys * 16; xs = xs * 16; P = 192; t0 = time.time()
    for it in range(a.iters):
        idx = rng.integers(0, len(ys), 12); xb = []; yb = []; mb = []
        for i in idx:
            r0 = int(np.clip(ys[i] - P // 2 + rng.integers(-24, 24), 0, H - P)); c0 = int(np.clip(xs[i] - P // 2 + rng.integers(-24, 24), 0, W - P)); k = int(rng.integers(0, 4)); fl = bool(rng.integers(0, 2))
            xx = np.rot90(X[:, r0:r0 + P, c0:c0 + P], k, (1, 2)); yy = np.rot90(y[r0:r0 + P, c0:c0 + P], k); mm = np.rot90(Se[r0:r0 + P, c0:c0 + P], k)
            if fl: xx = xx[:, :, ::-1]; yy = yy[:, ::-1]; mm = mm[:, ::-1]
            xb.append(np.ascontiguousarray(xx)); yb.append(np.ascontiguousarray(yy)); mb.append(np.ascontiguousarray(mm))
        xb = torch.from_numpy(np.stack(xb)).to(dev).float() / 255.; yb = torch.from_numpy(np.stack(yb)).to(dev); mb = torch.from_numpy(np.stack(mb)).to(dev).float()
        g = 1 + 0.2 * (torch.rand(len(idx), 1, 1, 1, device=dev) - .5); o = 0.06 * (torch.rand(len(idx), 1, 1, 1, device=dev) - .5); xb = xb * g + o
        lo = m(xb)[:, 0]; w = mb * (1 + 4 * yb); loss = (F.binary_cross_entropy_with_logits(lo, yb, reduction='none') * w).sum() / w.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 500 == 0 or it == a.iters - 1: print('it', it, 'loss %.4f' % loss.item(), 't %.0f' % (time.time() - t0), flush=True)
    torch.save({'state': m.state_dict(), 'dil': dil}, a.out); print('saved', a.out, flush=True)
if __name__ == '__main__':
    with open(T + '/gpu.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX); main()
