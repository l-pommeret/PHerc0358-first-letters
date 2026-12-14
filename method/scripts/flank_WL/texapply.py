"""texapply.py STACK.npy MODEL.pt OUT.npy [centre=12] : apply a frozen local CT-texture classifier (trained by fable0358_lettres on the five sure
letters of W2 only ; field 0.57 mm ; planes -4..+3 around the interface) to another stack with the same convention. One GPU process at a time (lock)."""
import os, sys, fcntl, subprocess
sys.dont_write_bytecode = True
g = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip().split('\n')
os.environ['CUDA_VISIBLE_DEVICES'] = min(g, key=lambda l: int(l.split(',')[1])).split(',')[0].strip()
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texlib import net
T = '/dev/shm/pommeret_fable0358_avantbeta'
def main():
    st = np.load(sys.argv[1], mmap_mode='r'); C = int(sys.argv[4]) if len(sys.argv) > 4 else 12; X = np.stack([np.asarray(st[C + d]) for d in range(-4, 4)]); H, W = X.shape[1:]
    ck = torch.load(sys.argv[2], map_location='cpu'); DIL = tuple(ck['dil']); RF = 1 + 2 * sum(DIL); m = net(8, DIL, 32); m.load_state_dict(ck['state']); m = m.cuda().eval()
    torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    Xt = torch.from_numpy(X); pred = np.zeros((H, W), np.float32); B = 1024
    with torch.no_grad():
        for r0 in range(0, H, B):
            for c0 in range(0, W, B):
                pr0, pr1, pc0, pc1 = max(0, r0 - RF), min(H, r0 + B + RF), max(0, c0 - RF), min(W, c0 + B + RF); xin = Xt[:, pr0:pr1, pc0:pc1].cuda().float()[None] / 255.; acc = 0
                for k in range(4):
                    for fl in (False, True):
                        xi = torch.rot90(xin, k, (2, 3)); xi = xi.flip(3) if fl else xi; o = torch.sigmoid(m(xi)); o = o.flip(3) if fl else o; acc = acc + torch.rot90(o, -k, (2, 3))
                o = (acc / 8)[0, 0].cpu().numpy(); r1 = min(H, r0 + B); c1 = min(W, c0 + B); pred[r0:r1, c0:c1] = o[r0 - pr0:r0 - pr0 + r1 - r0, c0 - pc0:c0 - pc0 + c1 - c0]
    pred[np.asarray(st[C]) == 0] = np.nan; np.save(sys.argv[3], pred.astype(np.float16)); print('TEX_DONE', sys.argv[3], 'frac>0.5', float(np.nanmean(pred > 0.5)), 'peakGiB %.2f' % (torch.cuda.max_memory_reserved() / 2**30))
with open(T + '/gpu.lock', 'a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX); main()
