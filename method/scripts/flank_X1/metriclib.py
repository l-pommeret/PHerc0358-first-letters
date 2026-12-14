"""metriclib.py : metric audit of a chart given by its 3D position field Q (zyx voxels, 1 chart px nominally = 1 voxel).
All lengths are measured on the 3D positions; nothing depends on ink."""
import numpy as np
from scipy import ndimage as ndi
UM = 9.362  # voxel size of volume 20250821151737 (micrometres)


def smooth_q(Q, valid, sig):
    """normalised-convolution smoothing of Q inside valid (no bleeding of invalid pixels)."""
    if sig <= 0: return Q.astype(np.float32)
    w = ndi.gaussian_filter(valid.astype(np.float32), sig)
    return np.stack([ndi.gaussian_filter(np.where(valid, Q[i], 0).astype(np.float32), sig) / np.maximum(w, 1e-4) for i in range(3)])


def cells(Q, valid, st=8, sig=2.0):
    """per-cell (st x st px) metric: stretch along rows (dy) and columns (dx), shear, singular values, area factor.
    Returns dict of arrays on the decimated grid + cell validity."""
    Qs = smooth_q(Q, valid, sig)
    G = Qs[:, ::st, ::st]; V = valid[::st, ::st]
    ey = (G[:, 1:, :-1] - G[:, :-1, :-1]) / st      # d/dy (down)
    ex = (G[:, :-1, 1:] - G[:, :-1, :-1]) / st      # d/dx (right)
    vc = V[1:, :-1] & V[:-1, :-1] & V[:-1, 1:] & V[1:, 1:]
    ly = np.linalg.norm(ey, axis=0); lx = np.linalg.norm(ex, axis=0)
    dot = (ey * ex).sum(0)
    # first fundamental form -> singular values of the map chart -> 3D
    E, F, Gm = lx ** 2, dot, ly ** 2
    tr = E + Gm; det = np.maximum(E * Gm - F ** 2, 0)
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    s1 = np.sqrt(np.maximum(tr / 2 + disc, 0)); s2 = np.sqrt(np.maximum(tr / 2 - disc, 0))
    area = np.sqrt(det)
    shear = np.degrees(np.arcsin(np.clip(np.abs(dot) / np.maximum(lx * ly, 1e-9), 0, 1)))
    return dict(ly=ly, lx=lx, s1=s1, s2=s2, area=area, shear=shear, valid=vc, st=st)


def summary(c, mask=None):
    """mask: boolean on the cell grid (same shape as c['valid']); returns a dict of audit numbers."""
    m = c['valid'] if mask is None else (c['valid'] & mask)
    if m.sum() == 0: return dict(cells=0)
    q = lambda a, p: [round(float(v), 4) for v in np.percentile(a[m], p)]
    out20 = (np.abs(c['lx'] - 1) > .2) | (np.abs(c['ly'] - 1) > .2)
    out10 = (np.abs(c['lx'] - 1) > .1) | (np.abs(c['ly'] - 1) > .1)
    out05 = (np.abs(c['lx'] - 1) > .05) | (np.abs(c['ly'] - 1) > .05)
    return dict(cells=int(m.sum()), nominal_mm2=round(float(m.sum() * (c['st'] * UM / 1000) ** 2), 3),
                area3d_mm2=round(float(c['area'][m].sum() * (c['st'] * UM / 1000) ** 2), 3),
                stretch_along_rows_q1_5_50_95_99=q(c['lx'], [1, 5, 50, 95, 99]), stretch_along_columns_q1_5_50_95_99=q(c['ly'], [1, 5, 50, 95, 99]),
                sigma_max_q50_95_99_max=q(c['s1'], [50, 95, 99, 100]), sigma_min_q0_1_5_50=q(c['s2'], [0, 1, 5, 50]),
                area_factor_q1_5_50_95_99=q(c['area'], [1, 5, 50, 95, 99]), shear_deg_q50_90_99=q(c['shear'], [50, 90, 99]),
                frac_outside_20pct=round(float(out20[m].mean()), 5), frac_outside_10pct=round(float(out10[m].mean()), 5), frac_outside_5pct=round(float(out05[m].mean()), 5))


def cellmask(mask_px, st=8):
    """pixel mask -> cell mask (cell kept if its four corners are in the mask)."""
    V = mask_px[::st, ::st]
    return V[1:, :-1] & V[:-1, :-1] & V[:-1, 1:] & V[1:, 1:]


def polygon_mask(shape, poly_yx):
    """boolean raster of a polygon given as [(y, x), ...] in chart pixels."""
    from PIL import Image, ImageDraw
    im = Image.new('1', (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for y, x in poly_yx], fill=1, outline=1)
    return np.array(im, bool)


def area3d_px(Q, valid, mask_px, sig=2.0):
    """3D area (mm2) of the part of the chart inside mask_px, summed pixel by pixel (cross product of central differences)."""
    Qs = smooth_q(Q, valid, sig)
    dy = np.gradient(Qs, axis=1); dx = np.gradient(Qs, axis=2)
    a = np.linalg.norm(np.cross(dx, dy, axisa=0, axisb=0, axisc=0), axis=0)
    m = mask_px & valid
    return float(a[m].sum() * (UM / 1000) ** 2), float(m.sum() * (UM / 1000) ** 2)


def path_mm(Q, p0, p1, n=400):
    """3D length (mm) of the straight chart segment p0 -> p1 ((y, x) pixels), measured on the surface."""
    ys = np.linspace(p0[0], p1[0], n); xs = np.linspace(p0[1], p1[1], n)
    pts = np.stack([ndi.map_coordinates(Q[i], [ys, xs], order=1) for i in range(3)], 1)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() * UM / 1000)


def area_map(Q, valid, sig=2.0):
    """per-pixel 3D area element (in px^2 = voxel^2 units; 1.0 = isometric). Pixels without surface are given the nominal value 1.0,
    so that an area summed over a region that leaves the mesh is never under-estimated."""
    Qs = smooth_q(Q, valid, sig)
    dy = np.gradient(Qs, axis=1); dx = np.gradient(Qs, axis=2)
    a = np.linalg.norm(np.cross(dx, dy, axisa=0, axisb=0, axisc=0), axis=0).astype(np.float32)
    # one-sided differences next to the border of the valid domain are unreliable: use the median of the valid interior there
    inner = ndi.binary_erosion(valid, iterations=3)
    a[valid & ~inner] = np.median(a[inner]); a[~valid] = 1.0
    return a
