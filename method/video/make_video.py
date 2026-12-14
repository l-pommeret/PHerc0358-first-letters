"""make_video.py : renders the demonstration video of the PHerc0358 submission (version 2, mesh PHerc0358_siteB_X5) from the
arrays computed by prep_data.py (public CT + the study's own intermediates) and from the submitted files in soumission/final/.

  python prep_data.py                 # once: CT sections, slab + peel re-run, stack, maps (cache in VIDEO_WORK/cache)
  python make_video.py [--out FILE] [--only SEG] [--stills DIR]

1920x1080, 30 fps, H.264 (ffmpeg, libx264). No stroke is drawn and no letter is labelled anywhere in the video."""
import os, sys, json, argparse, subprocess, time, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy import ndimage as ndi
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
Image.MAX_IMAGE_PIXELS = None
WORK = Path(os.environ.get('VIDEO_WORK', str(Path.home() / '.cache' / 'pherc0358_video'))); CACHE = WORK / 'cache'
REPO = HERE.parent.parent; FINAL = REPO / 'soumission' / 'final'; VALID = REPO / 'soumission' / 'validation'
JS = json.load(open(FINAL / 'PHerc0358_siteB_X5.json'))
W, H, FPS = 1920, 1080, 30
BG = (18, 18, 20); FG = (235, 235, 235); DIM = (150, 150, 155); ACC = (255, 200, 60)
HUMAN = (235, 120, 30); AUTO = (40, 160, 150)
PART = {0: (230, 220, 110), 1: (80, 150, 255), 2: (255, 150, 40), 3: (255, 55, 55), 4: (40, 230, 230)}
FD = '/usr/share/fonts/truetype/dejavu/'
def F(size, bold=False, mono=False):
    return ImageFont.truetype(FD + ('DejaVuSansMono.ttf' if mono else 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), size)
FT, FS, FC, FB, FM = F(40, True), F(25), F(27), F(22, True), F(20, mono=True)

CHAPTERS = []   # (title, n_frames) filled by build()


# ------------------------------------------------------------------------------------------------------------- drawing helpers
def ease(t): t = min(max(t, 0.0), 1.0); return t * t * (3 - 2 * t)


def to_img(a, lo=None, hi=None):
    a = np.asarray(a, np.float32)
    if lo is None: lo, hi = np.percentile(a[a > 0], [0.5, 99.7]) if (a > 0).any() else (0, 1)
    return Image.fromarray(np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8))


def fit(im, bw, bh, resample=Image.LANCZOS):
    s = min(bw / im.width, bh / im.height); return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), resample), s


def wrap(draw, text, font, width):
    out = []
    for para in text.split('\n'):
        line = ''
        for w_ in para.split(' '):
            t = (line + ' ' + w_).strip()
            if draw.textlength(t, font=font) <= width: line = t
            else: out.append(line); line = w_
        out.append(line)
    return out


class Frame:
    """one 1920x1080 frame with the common furniture: chapter title, badge, caption, chapter bar."""
    def __init__(self, chap, title, caption='', badge=None, badge_text='', alpha_cap=1.0):
        self.im = Image.new('RGB', (W, H), BG); self.d = ImageDraw.Draw(self.im)
        self.chap, self.title, self.caption, self.badge, self.badge_text, self.alpha_cap = chap, title, caption, badge, badge_text, alpha_cap

    def finish(self, gframe):
        d = self.d
        if self.title:
            d.text((40, 22), self.title, font=FT, fill=FG)
        if self.badge:
            col = HUMAN if self.badge == 'human' else AUTO; lab = 'HUMAN INPUT' if self.badge == 'human' else 'AUTOMATIC (scripted)'
            tw = d.textlength(lab, font=FB); x1 = W - 40; x0 = x1 - tw - 28
            d.rounded_rectangle((x0, 24, x1, 62), 8, fill=col); d.text((x0 + 14, 31), lab, font=FB, fill=(255, 255, 255))
            if self.badge_text:
                lines = wrap(d, self.badge_text, FS, 560)
                for k, l in enumerate(lines): d.text((x1 - d.textlength(l, font=FS), 70 + 30 * k), l, font=FS, fill=col)
        if self.caption:
            lines = wrap(d, self.caption, FC, W - 120)[:4]
            y0 = H - 40 - 38 * len(lines)
            ov = Image.new('RGBA', (W, H), (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
            od.rectangle((0, y0 - 14, W, H - 26), fill=(0, 0, 0, int(200 * self.alpha_cap)))
            self.im.paste(Image.alpha_composite(self.im.convert('RGBA'), ov).convert('RGB'))
            d = self.d = ImageDraw.Draw(self.im)
            c = tuple(int(BG[i] + (FG[i] - BG[i]) * self.alpha_cap) for i in range(3))
            for k, l in enumerate(lines): d.text((60, y0 + 38 * k), l, font=FC, fill=c)
        # chapter bar
        tot = sum(n for _, n in CHAPTERS); x = 0; y = H - 14
        for k, (t, n) in enumerate(CHAPTERS):
            w_ = W * n / tot; col = (70, 70, 75) if k != self.chap else (120, 120, 125)
            d.rectangle((x + 1, y, x + w_ - 1, H), fill=col); x += w_
        d.rectangle((0, y, W * gframe / max(tot, 1), y + 3), fill=ACC)
        return self.im


def scalebar(d, x, y, L, label='1 mm'):
    d.rectangle((x - 6, y - 6, x + L + 86, y + 30), fill=(0, 0, 0)); d.line((x, y + 12, x + L, y + 12), fill=FG, width=5)
    d.text((x + L + 10, y), label, font=FS, fill=FG)


def dots(d, xs, ys, col, r=1.6, ox=0, oy=0, s=1.0):
    for x, y in zip(xs, ys):
        X, Y = ox + x * s, oy + y * s; d.ellipse((X - r, Y - r, X + r, Y + r), fill=col)


def pill(d, x, y, text, col):
    tw = d.textlength(text, font=FB); d.rounded_rectangle((x, y, x + tw + 32, y + 40), 8, fill=col); d.text((x + 16, y + 8), text, font=FB, fill=(255, 255, 255))
    return tw + 32


def text_block(d, x, y, lines, font=FS, fill=FG, dy=34):
    for k, l in enumerate(lines): d.text((x, y + dy * k), l, font=font, fill=fill)


# ------------------------------------------------------------------------------------------------------------- data
def L(name): return np.load(CACHE / (name + '.npz'))


# ------------------------------------------------------------------------------------------------------------- segments
def seg_title(n):
    for f in range(n):
        fr = Frame(0, '', badge=None); d = fr.d; a = ease(f / 20)
        c = tuple(int(BG[i] + (FG[i] - BG[i]) * a) for i in range(3))
        d.text((120, 180), 'PHerc0358, site B', font=F(64, True), fill=c)
        d.text((120, 270), 'How the surface and the image were obtained', font=F(44), fill=c)
        lines = ['First Letters Prize submission, version 2 (mesh PHerc0358_siteB_X5; version 1: mesh W2).',
                 'Volume 20250821151737 (9.362 µm, 113 keV); coordinates are native XYZ voxels, level 0.',
                 'Every picture in this video is computed by soumission/video/make_video.py from the public CT',
                 'and from the study\'s own intermediates (meshes, slabs, maps). Nothing is drawn by hand;',
                 'no letter is labelled anywhere in the video.']
        text_block(d, 120, 370, lines, F(28), c, 44)
        bw = pill(d, 120, 640, 'HUMAN INPUT', HUMAN)
        d.text((120 + bw + 20, 646), 'a choice made by a person (region, seeds, following the fold, model bounds, windows)', font=F(26), fill=c)
        bw = pill(d, 120, 700, 'AUTOMATIC (scripted)', AUTO)
        d.text((120 + bw + 20, 706), 'a step run by the scripts of soumission/repro/scripts/', font=F(26), fill=c)
        d.text((120, 800), 'Written instructions: soumission/repro/METHOD.md.', font=F(24), fill=DIM)
        yield fr


def seg_region(n, chap):
    o = L('overview'); ax = o['ax']; cor = o['cor']; pts = o['pts16']; nat = o['native']; ylo, yhi, xlo, xhi = o['box']
    z0, y0, x0 = 9900, 4100, 2600
    A = to_img(ax, 0, 200).convert('RGB'); C = to_img(cor, 0, 200).convert('RGB')
    Ai, sa = fit(A, 780, 780); Ci, sc = fit(C, 480, 780)
    nat_im = to_img(nat, 0, 230).convert('RGB'); Ni, sn = fit(nat_im, 1100, 800)
    # X5 footprint on the level-4 views
    def footprint(base, s, xs, ys, col):
        im = base.copy(); dd = ImageDraw.Draw(im)
        for x, y in zip(xs[::3], ys[::3]): dd.point((x * s, y * s), fill=col)
        return im
    Ai2 = footprint(Ai, sa, pts[2], pts[1], (255, 200, 60)); Ci2 = footprint(Ci, sc, pts[2], pts[0], (255, 200, 60))
    n1, n2 = int(n * 0.36), int(n * 0.66)
    trl = o['tr_l']; tx = o['tr_x'] - xlo; ty = o['tr_y'] - ylo; wx = o['w2_x'] - xlo; wy = o['w2_y'] - ylo
    mk = (tx >= 0) & (tx < xhi - xlo) & (ty >= 0) & (ty < yhi - ylo); mw = (wx >= 0) & (wx < xhi - xlo) & (wy >= 0) & (wy < yhi - ylo)
    order = np.argsort(tx[mk])
    for f in range(n):
        if f < n1:
            cap = ('The whole scroll at level 4 (16 voxels per pixel): axial slice z = 9900 (left) and vertical slice y = 4100 (right). '
                   'Yellow: footprint of the final mesh X5, in the crumpled core ("site B", around XYZ (2600, 4100, 9900)).')
            fr = Frame(chap, '1. The region: site B in the crumpled core', cap, 'human', 'choice of the region (site B), from earlier surveys of the core')
            ox, oy = 120, 130; fr.im.paste(Ai2 if f > 15 else Ai, (ox, oy)); fr.im.paste(Ci2 if f > 15 else Ci, (1060, 120))
            d = fr.d; bx, by = x0 * sa / 16 + ox, y0 * sa / 16 + oy; r = 40 + 10 * math.sin(f / 6)
            d.ellipse((bx - r, by - r, bx + r, by + r), outline=ACC, width=3)
            d.text((ox, oy + Ai.height + 6), 'axial z = 9900', font=FS, fill=DIM); d.text((1060, 120 + Ci.height + 6), 'vertical y = 4100 (z downwards)', font=FS, fill=DIM)
            zz = z0 * sc / 16 + 120; d.line((1060, zz, 1060 + Ci.width, zz), fill=(120, 120, 120), width=1)
        else:
            k = f - n1; t = ease(k / 25)
            if f < n2:
                cap = ('Native resolution (1 voxel = 9.362 µm), the same slice z = 9900, %d × %d voxels around site B: '
                       'the papyrus is a stack of thin lamellae separated by air.' % (xhi - xlo, yhi - ylo))
            else:
                cap = ('The face followed in this study crosses this slice along the coloured line (mesh X5: blue = lower limb of the fold, '
                       'orange = flank, red / cyan = the two grafted parts). White dots: the version-1 mesh W2.')
            fr = Frame(chap, '1. The region: site B in the crumpled core', cap, 'human', 'choice of the region (site B), from earlier surveys of the core')
            im = Ni
            if t < 1:
                # zoom from the level-4 crop into the native slice
                cx, cy = (xlo + xhi) / 2 / 16, (ylo + yhi) / 2 / 16; hw, hh = (xhi - xlo) / 32, (yhi - ylo) / 32
                crop = A.crop((int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh))).resize(Ni.size, Image.BICUBIC)
                im = Image.blend(crop, Ni, t)
            px, py = (W - im.width) // 2, 110; fr.im.paste(im, (px, py))
            if f >= n2:
                p = min(1.0, (f - n2) / 40); m = order[:int(len(order) * p)]
                xs, ys, ls = tx[mk][m], ty[mk][m], trl[mk][m]
                for lv in (0, 1, 2, 3, 4):
                    s_ = ls == lv
                    dots(fr.d, xs[s_][::2], ys[s_][::2], PART[lv], 1.3, px, py, sn)
                if p >= 1: dots(fr.d, wx[mw][::3], wy[mw][::3], (255, 255, 255), 0.9, px, py, sn)
            scalebar(fr.d, px + 12, py + 12, 107 * sn)
        yield fr


def seg_peel(n, chap):
    p = L('peel'); secs = p['secs']; rows = p['rows']; cr = p['cr']; gen = p['gen']; tex = p['tex'].astype(np.float32)
    mp = p['mesh_plane'].astype(np.float32); Hm = p['Hm'].astype(np.float32); seed = p['seed_px']; sxyz = p['seed_xyz']
    area = float((gen >= 0).sum()) * 4 * 9.362e-3 ** 2; G = int(gen.max())
    ri = 1; sec = secs[:, ri, :].astype(np.float32); rowy = rows[ri]
    SW, SH = 1840, 97 * 3
    secim = to_img(sec, 0, 220).convert('RGB').resize((SW, SH), Image.BICUBIC); sxs = SW / sec.shape[1]; sys_ = SH / sec.shape[0]
    crow = cr[cr[:, 0] == rowy]
    # height of the grown face along this row (stride 2)
    hrow = Hm[rowy // 2, :]; grow_row = gen[rowy // 2, :]
    plan_bg = np.where(mp > 0, mp * 0.45, 0)
    n1, n2, n3 = int(n * 0.14), int(n * 0.26), int(n * 0.36)
    seedtxt = 'seed: pixel (%d, %d) of the slab chart, plane 48 = XYZ (%d, %d, %d)' % (2760, 2860, round(sxyz[2]), round(sxyz[1]), round(sxyz[0]))
    for f in range(n):
        if f < n1:
            cap = ('A ±48-voxel slab is resampled along the normals of a coarse mesh of the region (B_long, built earlier from the CT alone). '
                   'Below: one row of the slab; each column crosses the lamellae (97 planes, shown ×3 in height).')
            fr = Frame(chap, '2. Seeds and peeling: one face, followed at the air', cap, 'auto'); fr.im.paste(secim, (40, 150))
        elif f < n2:
            cap = ('Every air → papyrus interface is detected (crossings.py: threshold 100 after lateral smoothing σ = 1.5, '
                   'at least two air voxels below 92 just before). Green dots. No ink information is used, here or later in the geometry.')
            fr = Frame(chap, '2. Seeds and peeling: one face, followed at the air', cap, 'auto'); fr.im.paste(secim, (40, 150))
            for x, k in zip(crow[:, 1], crow[:, 2]):
                X, Y = 40 + x * sxs, 150 + k * sys_; fr.d.ellipse((X - 1.6, Y - 1.6, X + 1.6, Y + 1.6), fill=(60, 230, 90))
        else:
            if f < n3:
                cap = 'A person places one seed on the face to follow. ' + seedtxt + '.'
                g = -1
            else:
                g = int(G * ease((f - n3) / max(1, (n - n3) * 0.8)))
                cap = ('peel.py grows one height-continuous face from the seed: a pixel joins when one interface lies within 2 voxels of the mean height '
                       'of its acquired neighbours (re-run here on the real slab with the same code). Step %d / %d, %.1f mm².'
                       % (g, G, float(((gen >= 0) & (gen <= g)).sum()) * 4 * 9.362e-3 ** 2))
            fr = Frame(chap, '2. Seeds and peeling: one face, followed at the air', cap, 'human' if f < n3 + 20 else 'auto',
                       'seed point' if f < n3 + 20 else '')
            # section with crossings and the grown face on this row
            fr.im.paste(secim, (40, 110)); d = fr.d
            for x, k in zip(crow[::2, 1], crow[::2, 2]):
                X, Y = 40 + x * sxs, 110 + k * sys_; d.point((X, Y), fill=(60, 160, 80))
            if g >= 0:
                acq = (grow_row >= 0) & (grow_row <= g)
                xs = np.nonzero(acq)[0] * 2; ks = hrow[acq]
                for x, k in zip(xs, ks):
                    X, Y = 40 + x * sxs, 110 + k * sys_; d.rectangle((X - 1.5, Y - 1.5, X + 1.5, Y + 1.5), fill=ACC)
            # plan view
            PW = 540; sc = PW / plan_bg.shape[1]
            vis = plan_bg.copy()
            if g >= 0:
                m = (gen >= 0) & (gen <= g); vis[m] = tex[m]
            pim = to_img(vis, 0, 220).convert('RGB')
            if g >= 0:
                arr = np.asarray(pim).copy(); fm = (gen >= max(0, g - 6)) & (gen <= g); arr[fm] = (255, 200, 60); pim = Image.fromarray(arr)
            pim = pim.resize((PW, PW), Image.BILINEAR); px, py = 40, 110 + SH + 20; fr.im.paste(pim, (px, py))
            d.line((px, py + rowy / 2 * sc, px + PW, py + rowy / 2 * sc), fill=(120, 120, 130), width=1)
            sxp, syp = px + seed[1] / 2 * sc, py + seed[0] / 2 * sc; r = 9
            d.ellipse((sxp - r, syp - r, sxp + r, syp + r), outline=HUMAN, width=4)
            Xs, Ys = 40 + seed[1] * sxs, 110 + Hm[seed[0] // 2, seed[1] // 2] * sys_ if np.isfinite(Hm[seed[0] // 2, seed[1] // 2]) else 110 + 48 * sys_
            d.ellipse((Xs - r, Ys - r, Xs + r, Ys + r), outline=HUMAN, width=4)
            tx_ = px + PW + 40
            text_block(d, tx_, py + 10, ['Plan view of the slab (%.0f × %.0f mm), seen from the air:' % (1280 * 9.362e-3, 1280 * 9.362e-3),
                                         'dim = plane of the coarse mesh; bright = CT just under the grown face;',
                                         'yellow = growth front. Grey line: the row shown above.', '',
                                         'Final face from this seed: %.0f mm² in this 12 × 12 mm crop, %d growth steps.' % (area, G), '',
                                         'This is how face F1 of study 2 started. Every later face was grown the same way,',
                                         'each from seeds placed by hand: W2 (one seed on the guide chart of the left fold),',
                                         'the flank (X1), six seeds for the blister (P1/P2).'], FS, FG, 33)
        yield fr


def seg_sections(n, chap):
    s = L('sections'); imgs = s['imgs']; meta = s['meta']; ns = len(imgs)
    def tr(key, k):
        cnt = s['tr_%s_n' % key]; a = int(cnt[:k].sum()); return s['tr_' + key][a:a + cnt[k]]
    lab_chart = Image.open(CACHE / 'chart_parts.png').convert('RGB') if (CACHE / 'chart_parts.png').exists() else None
    SW, SH = 1330, int(1330 * imgs.shape[1] / imgs.shape[2]); sc = SW / imgs.shape[2]
    intro = int(n * 0.12); per = (n - intro) / ns
    has3 = [bool((tr('l', k) == 3).sum() > 5) for k in range(ns)]; has4 = [bool((tr('l', k) == 4).sum() > 5) for k in range(ns)]
    k_intro = int(np.argmin(np.abs(meta[:, 0] - 2520)))     # a section where the flank rises from the fold (shown first)
    for f in range(n):
        k0 = k_intro if f < intro else min(ns - 1, int((f - intro) / per))
        loc = 0 if f < intro else (f - intro) / per - k0
        # images cross-fade over the last 15 % of each step; the trace shown is always that of the nearer section
        k = k0 + 1 if (loc >= 0.925 and k0 + 1 < ns) else k0
        y = int(meta[k][0])
        if f < intro:
            cap = ('Sections across the left fold, perpendicular to the rows of the chart, one every 60 voxels (0.56 mm). '
                   'The coloured line is where the final mesh X5 cuts each section. No ink, no annotation.')
        elif not (has3[k] or has4[k]):
            cap = ('Blue: the lower limb (face W5 of the earlier studies). Orange: the flank, the face of the upper limb, followed at the air '
                   'in sections of a local fold frame. Small white dots on top: the version-1 mesh W2 (mostly within 2 voxels of X5 where both exist).')
        elif has3[k]:
            cap = ('Red: the blister under row 2: there the face lifts 20–40 voxels off the lamella below (which the earlier mesh X3 followed); '
                   'it was followed at the air with six seeds (P1/P2), then grafted into the chart.')
        else:
            cap = ('Cyan: bottom of the fold at row 4, joined by the layer lines of the CT structure tensor from the foot of the flank to the '
                   'lower limb (the reservation stated in ADDITIONAL_INFO § 5.7).')
        fr = Frame(chap, '3. Following the face through the left fold and up the flank', cap, 'human',
                   'following the sheet through the fold; bounds of the fold models')
        im = to_img(imgs[k0], 0, 225).convert('RGB').resize((SW, SH), Image.BILINEAR)
        if 0.85 < loc and k0 + 1 < ns:
            im2 = to_img(imgs[k0 + 1], 0, 225).convert('RGB').resize((SW, SH), Image.BILINEAR); im = Image.blend(im, im2, (loc - 0.85) / 0.15)
        ox, oy = 40, 110; fr.im.paste(im, (ox, oy)); d = fr.d
        if True:
            xs, ys, ls = tr('x', k), tr('y', k), tr('l', k)
            for x, y_, l in zip(xs, ys, ls):
                X, Y = ox + x * sc, oy + y_ * sc; d.ellipse((X - 2.2, Y - 2.2, X + 2.2, Y + 2.2), fill=PART[int(l)])
            wx, wy = tr('wx', k), tr('wy', k)
            for x, y_ in zip(wx[::3], wy[::3]): X, Y = ox + x * sc, oy + y_ * sc; d.ellipse((X - 0.9, Y - 0.9, X + 0.9, Y + 0.9), fill=(255, 255, 255))
        # side panel: chart of X5 coloured by part, with the current row
        px = ox + SW + 30
        if lab_chart is not None:
            py0 = oy + 75; ci, cs = fit(lab_chart, W - px - 30, 380); fr.im.paste(ci, (px, py0)); yy = py0 + y * cs / 4
            d.line((px, yy, px + ci.width, yy), fill=ACC, width=3)
            text_block(d, px, py0 + ci.height + 10, ['Chart of X5 (flattened),', 'parts coloured; yellow line:', 'the section shown.', '',
                                                    'chart row %d' % y, 'centre XYZ (%d, %d, %d)' % (meta[k][3], meta[k][2], meta[k][1]),
                                                    'section %d / %d' % (k + 1, ns), '%d × %d voxels' % (imgs.shape[2], imgs.shape[1])], FS, FG, 31)
        scalebar(d, ox + 14, oy + 14, 107 * sc)
        yield fr


def project(xyz, yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    x1 = cy * x + sy * z; z1 = -sy * x + cy * z
    y2 = cp * y - sp * z1; z2 = sp * y + cp * z1
    return x1, y2, z2


def splat(u, v, depth, col, w, h, r=2):
    img = np.zeros((h, w, 3), np.uint8); img[:] = BG
    o = np.argsort(-depth); u = u[o].astype(int); v = v[o].astype(int); c = col[o]
    for dy in range(r):
        for dx in range(r):
            uu, vv = u + dx, v + dy; ok = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h); img[vv[ok], uu[ok]] = c[ok]
    return img


def seg_flatten(n, chap):
    fl = L('flatten'); xyz = fl['xyz'].astype(np.float32); chart = fl['chart'].astype(np.float32); tex = fl['tex'].astype(np.float32); lab = fl['lab']
    g = np.clip((tex - 0.15) / (0.95 - 0.15), 0, 1); col = (np.stack([g, g, g], 1) * 235 + 10).astype(np.float32)
    tint = np.array([PART[int(l)] for l in range(5)], np.float32)[lab]; colt = 0.7 * col + 0.3 * tint
    nrm = fl['nrm'].astype(np.float32); N3 = np.stack([nrm[:, 2], nrm[:, 1], nrm[:, 0]], 1)
    # 3D in physical axes: x right, y down, z depth (zyx -> xyz)
    P3 = np.stack([xyz[:, 2], xyz[:, 1], xyz[:, 0]], 1); P3 -= P3.mean(0)
    C2 = np.stack([chart[:, 1], chart[:, 0], np.zeros(len(chart))], 1).astype(np.float32); C2 -= C2.mean(0)
    # orient the 3D cloud: principal axes so that it faces the viewer
    U, S, Vt = np.linalg.svd(P3[::20], full_matrices=False); R = Vt
    P3r = P3 @ R.T; N3r = N3 @ R.T
    # align the 3D view with the chart axes (best rotation chart -> 3D, Kabsch on the first two axes)
    M = C2[:, :2].T @ P3r[:, :2]; u_, s_, vt_ = np.linalg.svd(M); Rot = (u_ @ vt_).T
    P3r[:, :2] = P3r[:, :2] @ Rot; N3r[:, :2] = N3r[:, :2] @ Rot
    vw, vh = 1500, 820
    s3 = 0.80 * min(vw / np.ptp(P3r[:, 0]), vh / np.ptp(P3r[:, 1])); s2 = 0.95 * min(vw / np.ptp(C2[:, 0]), vh / np.ptp(C2[:, 1]))
    ct = L('ct_window')['ct'].astype(np.float32); cti = to_img(ct, 0.15, 0.95).convert('RGB')
    fib = Image.open(VALID / 'figures_X5' / 'PHerc0358_siteB_X5_fibre_directions_vs_rows.png').convert('RGB')
    n1, n2, n3 = int(n * 0.36), int(n * 0.55), int(n * 0.80)
    for f in range(n):
        if f < n2:
            if f < n1:
                t = 0.0; yaw = 1.1 * math.sin(2 * math.pi * f / n1 * 0.75); pitch = 0.45 + 0.25 * math.sin(math.pi * f / n1)
                cap = ('The final mesh X5 in 3D: 7.80 cm², 560 619 nodes (one every 4 voxels), textured with the CT 1–2 voxels under the face, '
                       'tinted by part (blue lower limb, orange flank, red / cyan grafts).')
            else:
                t = ease((f - n1) / (n2 - n1)); yaw = (1.1 * math.sin(2 * math.pi * 0.75)) * (1 - t); pitch = 0.45 * (1 - t)
                cap = ('Flattening: each 3-D node gets a 2-D chart position (as-rigid-as-possible on the 3-D triangles, distortion within ±10 % '
                       'on 98 % of the edges). One chart pixel = one voxel on the mesh.')
            Pm = (1 - t) * P3r + t * C2
            x, y, z = project(Pm, yaw, pitch)
            # Lambert shading of the 3-D shape (fades out as the surface becomes flat)
            nx, ny, nz = project(N3r, yaw, pitch); sh = 0.35 + 0.65 * np.abs(nz); sh = (1 - t) * sh + t
            cc = (1 - t) * colt + t * col
            scale = (1 - t) * s3 + t * s2
            img = splat(x * scale + vw / 2, y * scale + vh / 2, z, np.clip(cc * sh[:, None], 0, 255).astype(np.uint8), vw, vh, 3 if scale > 0.35 else 2)
            fr = Frame(chap, '4. Flattening: rows of writing and papyrus fibres horizontal', cap, 'auto')
            fr.im.paste(Image.fromarray(img), ((W - vw) // 2, 120))
        elif f < n3:
            cap = ('The flattening has one extra condition: the horizontal papyrus fibres, measured in the CT away from the ink, must be horizontal lines '
                   'of the chart on both limbs (f2x_fibflat.py). Here: CT under the face in the image window; thin lines are horizontal.')
            fr = Frame(chap, '4. Flattening: rows of writing and papyrus fibres horizontal', cap, 'human', 'settings of the fibre term, fixed before looking at the ink')
            t = ease((f - n2) / (n3 - n2) * 1.4)
            # zoom from the whole window to the fold (left part)
            full = (0, 0, cti.width, cti.height); zoom = (0, int(cti.height * 0.30), int(cti.width * 0.42), int(cti.height * 0.30) + int(cti.width * 0.42 * 0.56))
            box = tuple(int(full[i] + (zoom[i] - full[i]) * t) for i in range(4))
            sub = cti.crop(box).resize((1700, int(1700 * (box[3] - box[1]) / (box[2] - box[0]))), Image.LANCZOS)
            if sub.height > 800: sub = sub.resize((int(sub.width * 800 / sub.height), 800), Image.LANCZOS)
            dd = ImageDraw.Draw(sub)
            for yy in range(0, sub.height, 40): dd.line((0, yy, sub.width, yy), fill=(255, 200, 60), width=1)
            fr.im.paste(sub, ((W - sub.width) // 2, 125))
        else:
            cap = ('Re-measured on the final mesh (validation/figures_X5): the fibre directions peak at +0.7° on the lower limb and −1.5° '
                   'on the flank, relative to the rows; median −0.4° near the fold on both limbs.')
            fr = Frame(chap, '4. Flattening: rows of writing and papyrus fibres horizontal', cap, 'auto')
            fi, _ = fit(fib, 1600, 780); fr.im.paste(fi, ((W - fi.width) // 2, 130))
        yield fr


def seg_stack(n, chap):
    s = L('stack'); st = s['stack']; valid = s['valid']; npl = st.shape[0]
    ims = []
    for i in range(npl):
        a = st[i].astype(np.float32); a[~valid] = 0; ims.append(fit(to_img(a, 20, 230).convert('RGB'), 1450, 820)[0])
    n1 = int(n * 0.12)
    for f in range(n):
        if f < n1: k = npl // 2
        else:
            ph = (f - n1) / (n - n1); k = int(round((npl - 1) * (0.5 - 0.5 * math.cos(2 * math.pi * ph * 1.0))))
        cap = ('The CT is resampled on 17 planes parallel to the face, from 8 voxels on the air side (−8) to 8 voxels inside the papyrus (+8), '
               'one pixel per voxel along the mesh (resampled here from X5, shown at half resolution). Window: 29.0 × 18.5 mm.')
        fr = Frame(chap, '5. Rendering the stack of CT planes along the face', cap, 'auto' if f > 45 else 'human',
                   'image window (chart pixels %d–%d × %d–%d)' % tuple(JS['window_chart_px_y0_y1_x0_x1']) if f <= 45 else '')
        im = ims[k]; fr.im.paste(im, (40, 115)); d = fr.d
        # depth gauge
        gx = 40 + im.width + 60; gy0, gy1 = 170, 860
        d.line((gx, gy0, gx, gy1), fill=DIM, width=3)
        for i in range(npl):
            yy = gy0 + (gy1 - gy0) * i / (npl - 1); d.line((gx - 8, yy, gx + 8, yy), fill=DIM, width=2)
        yy = gy0 + (gy1 - gy0) * k / (npl - 1); d.ellipse((gx - 12, yy - 12, gx + 12, yy + 12), fill=ACC)
        d.text((gx + 24, gy0 - 14), '−8  (air side)', font=FS, fill=FG); d.text((gx + 24, gy1 - 14), '+8  (papyrus)', font=FS, fill=FG)
        d.text((gx + 24, (gy0 + gy1) / 2 - 14), ' 0  face (interface)', font=FS, fill=FG)
        d.text((gx - 20, gy1 + 34), 'shown: plane %+d' % (k - npl // 2), font=FB, fill=ACC)
        yield fr


def seg_reader(n, chap):
    s = L('stack'); st = s['stack']; valid = s['valid']
    def M(tag):
        a = s['map_' + tag].astype(np.float32); a = a[::2, ::2][:valid.shape[0], :valid.shape[1]]
        return a
    def tone(a):
        g = np.clip((a - 0.2) / 0.5, 0, 1); im = (255 * (1 - g)).astype(np.uint8); im[(a < 0) | ~valid] = 70
        return Image.fromarray(im).convert('RGB')
    passes = [('depth 0', 'XJ_rv3_o+00_reverse'), ('depth −2', 'XJ_rv3_o-02_reverse'), ('depth +2', 'XJ_rv3_o+02_reverse'),
              ('rotated 90°', 'XJ_rv3_o+00_reverse_r90')]
    pims = [tone(M(t)) for _, t in passes]; cons = tone(M('XJ_cons_rv3tta'))
    deck = [fit(to_img(np.where(valid, st[i].astype(np.float32), 0), 20, 230).convert('RGB'), 300, 200)[0] for i in range(0, 17, 2)]
    big, bs = fit(pims[0], 1120, 720)
    n1, n2 = int(n * 0.5), int(n * 0.75)
    th, tw = 64, 64
    for f in range(n):
        if f < n1:
            cap = ('Reader V3 (public model, MIT licence, huggingface.co/domenicor046/reader-v3, sha256 ea405417…) reads the 17 planes and returns, '
                   'for each pixel, the probability of ink on the face. Used frozen: no training, no tuning, never trained on PHerc0358.')
        elif f < n2:
            cap = ('Four passes: the stack centred at depth 0, −2 and +2 voxels, and the input rotated by 90° (the maps computed by x5_final.sh on the GPU, '
                   'read here from the study\'s files).')
        else:
            cap = ('The submitted map is the mean of the four passes, shown with a linear tone 0.20 (white) → 0.70 (black). '
                   'Grey: no surface. The ink response comes only from the CT planes and the frozen model.')
        fr = Frame(chap, '6. Ink prediction with the frozen public model Reader V3', cap, 'auto'); d = fr.d
        if f < n1:
            for i, im in enumerate(deck): fr.im.paste(im, (40 + 14 * i, 150 + 16 * i))
            d.text((40, 150 + 16 * len(deck) + 210), '17 CT planes (every 2nd shown)', font=FS, fill=DIM)
            bx = 480; d.rounded_rectangle((bx, 330, bx + 200, 470), 12, outline=ACC, width=3); text_block(d, bx + 22, 350, ['Reader V3', 'frozen', '(public)'], FB, ACC, 34)
            d.line((420, 400, bx - 10, 400), fill=ACC, width=4); d.line((bx + 210, 400, 730, 400), fill=ACC, width=4)
            d.polygon([(730, 390), (745, 400), (730, 410)], fill=ACC)
            # raster reveal of the single-pass map, tile by tile (display only: the model sees overlapping tiles)
            p = ease(f / (n1 * 0.9)); hh, ww = big.height, big.width; ntx = math.ceil(ww / tw); nty = math.ceil(hh / th); kk = int(p * ntx * nty)
            canvas = Image.new('RGB', big.size, (40, 40, 44)); mask = Image.new('L', big.size, 0); md = ImageDraw.Draw(mask)
            for q in range(kk):
                ty, tx = divmod(q, ntx); md.rectangle((tx * tw, ty * th, tx * tw + tw - 1, ty * th + th - 1), fill=255)
            canvas.paste(big, (0, 0), mask); fr.im.paste(canvas, (760, 140))
            if kk < ntx * nty:
                ty, tx = divmod(kk, ntx); d.rectangle((760 + tx * tw, 140 + ty * th, 760 + tx * tw + tw, 140 + ty * th + th), outline=ACC, width=2)
            d.text((760, 140 + big.height + 8), 'single pass (depth 0); revealed tile by tile for display only', font=FS, fill=DIM)
        elif f < n2:
            for i, ((name, _), im) in enumerate(zip(passes, pims)):
                ti, _ = fit(im, 880, 375); x = 80 + (i % 2) * 910; y = 105 + (i // 2) * 420
                fr.im.paste(ti, (x, y)); d.text((x, y + ti.height + 4), name, font=FS, fill=FG)
        else:
            ci, _ = fit(cons, 1500, 780); fr.im.paste(ci, ((W - ci.width) // 2, 110)); d.text(((W - ci.width) // 2, 110 + ci.height + 4), 'mean of the four passes', font=FS, fill=FG)
        yield fr


def seg_result(n, chap):
    sub = Image.open(FINAL / 'PHerc0358_siteB_X5.png').convert('RGB'); subi, ss = fit(sub, 1840, 800)
    pa = sub.crop((0, 0, 3330, 2724)); pai, _ = fit(pa, 1560, 820)
    s = L('stack'); valid = s['valid']
    def tone(tag, box):
        a = s['map_' + tag].astype(np.float32)[::2, ::2][:valid.shape[0], :valid.shape[1]]
        g = np.clip((a - 0.2) / 0.5, 0, 1); im = (255 * (1 - g)).astype(np.uint8); im[(a < 0) | ~valid] = 70
        return fit(Image.fromarray(im).convert('RGB'), *box)[0]
    # fractions above 0.5 in the outlined area: ADDITIONAL_INFO s. 5 (table), same maps as final/controls/
    ctl = [('submitted map, mean of 4 passes', 'XJ_cons_rv3tta', '9.9 %'), ('reversed depth order', 'XJ_rv3_o+00_forward', '0.10 %'),
           ('reversed order, mean of 4 passes', 'XJ_cons_rv3tta_FORWARD', '0.04 %'), ('permuted planes', 'XJ_rv3_o+00_reverse_shuffle', '0.08 %')]
    cims = [tone(t, (880, 385)) for _, t, _ in ctl]
    flick = [tone('XJ_cons_rv3tta', (1500, 800)), tone('XJ_rv3_o+00_forward', (1500, 800))]
    n1, n2, n3 = int(n * 0.22), int(n * 0.40), int(n * 0.75)
    for f in range(n):
        if f < n1:
            cap = ('The submitted image, final/PHerc0358_siteB_X5.png: panel A, Reader V3 (mean of 4 passes); panel B, the CT 1\u20132 voxels under the face '
                   'with panel A in red. Area of 3.947 cm\u00b2 measured in 3D; sign sizes measured on the mesh.')
            fr = Frame(chap, '7. The submitted image and its controls', cap, 'human', 'image window, outlined area and row frames (presentation choices)')
            fr.im.paste(subi, ((W - subi.width) // 2, 130))
        elif f < n2:
            cap = 'Panel A at higher magnification. Nothing is drawn, restored or completed: grey values are the model output.'
            fr = Frame(chap, '7. The submitted image and its controls', cap, 'auto'); fr.im.paste(pai, ((W - pai.width) // 2, 110))
        elif f < n3:
            cap = ('Controls, same mesh, window and tone (annotated versions in final/controls/): CT planes fed in reversed depth order, or randomly permuted. '
                   'Fraction of the outlined area above 0.5 (ADDITIONAL_INFO \u00a7 5). The marks need the physical depth order of the CT.')
            fr = Frame(chap, '7. The submitted image and its controls', cap, 'auto'); d = fr.d
            for i, ((name, _, frac), im) in enumerate(zip(ctl, cims)):
                x = 60 + (i % 2) * 920 + (880 - im.width) // 2; y = 95 + (i // 2) * 435; fr.im.paste(im, (x, y))
                d.text((x, y + im.height + 3), '%s \u2014 area above 0.5: %s' % (name, frac), font=FS, fill=ACC if i == 0 else FG)
        else:
            k = ((f - n3) // 36) % 2
            cap = ('Alternating: the submitted map (normal depth order)  \u2194  Reader V3 on the same planes in reversed depth order. '
                   'Same mesh, same window, same tone.')
            fr = Frame(chap, '7. The submitted image and its controls', cap, 'auto')
            fr.im.paste(flick[k], ((W - flick[k].width) // 2, 110))
            fr.d.text((40, 120), 'NORMAL ORDER' if k == 0 else 'REVERSED ORDER', font=FB, fill=ACC if k == 0 else (200, 200, 200))
        yield fr


def seg_summary(n, chap):
    hum = ['the region (site B, crumpled core), chosen from earlier surveys and manual traces on the raw CT',
           'seed points of each peeling (F1, W2 and the flank: one seed each; the blister P1/P2: six seeds)',
           'following the sheet through the fold at the left of rows 2–4 onto the flank; the local fold frame of the sections',
           'bounds of the cross-section models at the fold (s1_patch.py, s1b_patch4.py); settings of the fibre-conditioned',
           '    flattening and thresholds of the two metric clean-ups of the mesh, fixed before looking at the ink',
           'presentation: image window, which marks are numbered (sign search boxes), outlined area, row frames']
    aut = ['slab rendering, interface detection, peeling, meshing (render_thick, crossings, peel, ...)',
           'joining the limbs, grafts, harmonic placement, fibre-conditioned flattening (s2_graft, f2x_fibflat)',
           'snapping on the interface, export of the mesh, rendering of the 17-plane stack',
           'Reader V3 inference (frozen, public), controls, measurements (x5_final.sh, make_exam_image.py)']
    for f in range(n):
        fr = Frame(chap, '8. Where the human intervenes', 'Manual traces on the raw CT were used only to choose the region and in diagnostic figures: '
                   'they never enter the geometry, the ink prediction or the image. Written instructions: soumission/repro/METHOD.md.', None)
        d = fr.d; a = ease(f / 15)
        pill(d, 60, 120, 'HUMAN INPUT', HUMAN)
        for i, t in enumerate(hum): d.text((80, 180 + 46 * i), ('• ' + t) if not t.startswith('    ') else '   ' + t.strip(), font=F(27), fill=FG)
        pill(d, 60, 485, 'AUTOMATIC (scripted)', AUTO)
        for i, t in enumerate(aut): d.text((80, 545 + 44 * i), '• ' + t, font=F(27), fill=FG)
        d.text((80, 740), 'No ink map enters the geometry. No stroke is traced by hand.', font=F(30, True), fill=ACC)
        d.text((80, 795), 'Mesh: final/PHerc0358_siteB_X5.tifxyz   Image: final/PHerc0358_siteB_X5.png   Fingerprints: final/SHA256SUMS', font=F(24), fill=DIM)
        d.text((80, 830), 'This video: soumission/video/make_video.py (+ prep_data.py, ctio.py), see soumission/video/README.md', font=F(24), fill=DIM)
        yield fr


SEGMENTS = [('title', seg_title, 8), ('region', seg_region, 30), ('peel', seg_peel, 42), ('sections', seg_sections, 46),
            ('flatten', seg_flatten, 40), ('stack', seg_stack, 22), ('reader', seg_reader, 28), ('result', seg_result, 40), ('summary', seg_summary, 14)]


def chart_parts_png():
    """chart of X5 coloured by part (no ink), for the side panel of the sections."""
    out = CACHE / 'chart_parts.png'
    if out.exists(): return
    import ctio
    from prep_data import X5MESH, x5_labels
    P, step, meta = ctio.read_tifxyz(X5MESH); lab = x5_labels(P.shape[1:]); ok = np.all(np.isfinite(P), 0)
    rgb = np.zeros(lab.shape + (3,), np.uint8); rgb[:] = (45, 45, 50)
    for k, c in PART.items(): rgb[ok & (lab == k)] = c if k else (110, 110, 100)
    y0, y1, x0, x1 = JS['window_chart_px_y0_y1_x0_x1']; im = Image.fromarray(rgb); d = ImageDraw.Draw(im)
    d.rectangle((x0 // 4, y0 // 4, x1 // 4, y1 // 4), outline=(255, 255, 255), width=3)
    im.save(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(HERE / 'PHerc0358_siteB_X5_method_video.mp4'))
    ap.add_argument('--only', default=''); ap.add_argument('--stills', default=''); ap.add_argument('--crf', type=int, default=21)
    ap.add_argument('--scale', type=float, default=1.0, help='duration factor (for quick previews)')
    a = ap.parse_args()
    chart_parts_png()
    segs = [(nm, fn, max(2, int(dur * FPS * a.scale))) for nm, fn, dur in SEGMENTS]
    CHAPTERS.clear(); CHAPTERS.extend([(nm, nf) for nm, fn, nf in segs])
    if a.only: segs = [s for s in segs if s[0] in a.only.split(',')]
    stills = Path(a.stills) if a.stills else None
    if stills: stills.mkdir(parents=True, exist_ok=True)
    proc = None
    if not stills:
        proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
                                 '-c:v', 'libx264', '-preset', 'medium', '-crf', str(a.crf), '-pix_fmt', 'yuv420p', '-profile:v', 'high',
                                 '-movflags', '+faststart', '-threads', '8', a.out], stdin=subprocess.PIPE)
    g0 = {nm: sum(nf for _, nf in CHAPTERS[:i]) for i, (nm, nf) in enumerate(CHAPTERS)}
    t0 = time.time()
    for nm, fn, nf in segs:
        chap = [c[0] for c in CHAPTERS].index(nm); k = 0
        gen = fn(nf) if nm == 'title' else fn(nf, chap)
        for k, fr in enumerate(gen):
            im = fr.finish(g0[nm] + k)
            if stills:
                if k % max(1, nf // 6) == 0: im.save(stills / ('%s_%04d.png' % (nm, k)))
            else: proc.stdin.write(im.tobytes())
        print('segment', nm, k + 1, 'frames', '%.0fs' % (time.time() - t0), flush=True)
    if proc: proc.stdin.close(); proc.wait(); print('VIDEO', a.out, os.path.getsize(a.out) / 1e6, 'MB')


if __name__ == '__main__':
    main()
