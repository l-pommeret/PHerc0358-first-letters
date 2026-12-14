"""btgrid.py : list of the ordered-return tests to run: cells of 300 x 300 px (chart coordinates) that contain at least 1.5 mm2 of certified new surface lying
more than 200 px from the old chart.  One line per job: NAME STATE CERT y0,y1,x0,x1 ROI"""
from lib import *
for w in ('T2', 'B2', 'R2', 'L2'):
    s = np.load(f'{T0}/states/{w}_last.npz'); S = s['S']; it = s['it']; win = s['win']; lk = np.load(f'{T0}/keep/{w}_cert.npz')['linked'] & S & (it > 0)
    d = ndi.distance_transform_edt(~(S & (it == 0))); far = lk & (d >= 200); H, W = S.shape
    for cy in range(int(np.floor(win[0] / 300)) * 300, win[1], 300):
        for cx in range(int(np.floor(win[2] / 300)) * 300, win[3], 300):
            a0, a1, b0, b1 = max(cy - win[0], 0), min(cy + 300 - win[0], H), max(cx - win[2], 0), min(cx + 300 - win[2], W)
            if a1 <= a0 or b1 <= b0: continue
            if far[a0:a1, b0:b1].sum() * MM2 >= 1.5:
                yc, xc = cy + 150, cx + 150
                print(f'G{w}_{cy}_{cx} states/{w}_last.npz keep/{w}_cert.npz {cy},{cy + 300},{cx},{cx + 300} ((yy-({yc}))**2+(xx-({xc}))**2<800**2)')
