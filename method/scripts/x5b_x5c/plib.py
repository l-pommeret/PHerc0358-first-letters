"""plib.py : plates without any drawn stroke. Panels are grey images of the data ; every legend, tick and scale bar is in the margins."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
UM = 9.362
def font(sz):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', sz)
    except Exception: return ImageFont.load_default()
def tone(a, lo=0.2, hi=0.7, bad=205):
    a = np.asarray(a, np.float32); t = (255 * (1 - np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1))).astype(np.uint8); t[~np.isfinite(a)] = bad; return t
def panel(img_u8, title, zoom=1.5, tick_left=None, tick_top=None, fs=17, resample=Image.BICUBIC):
    """img_u8 2-D uint8. Title above (may contain \n). tick_left / tick_top : lists of data rows / columns marked by a short dash in the margin (never on the data)."""
    h, w = img_u8.shape; W = int(round(w * zoom)); H = int(round(h * zoom)); nl = title.count('\n') + 1; top = 8 + nl * (fs + 5) + 8; left = 14
    im = Image.new('L', (W + left + 6, H + top + 8), 255); im.paste(Image.fromarray(img_u8).resize((W, H), resample), (left, top)); d = ImageDraw.Draw(im); d.multiline_text((left, 5), title, fill=0, font=font(fs), spacing=4)
    for r in (tick_left or []): y = top + int(round((r + 0.5) * zoom)); d.line((1, y, left - 4, y), fill=0, width=2); d.line((W + left + 1, y, W + left + 5, y), fill=0, width=2)
    for c in (tick_top or []): x = left + int(round((c + 0.5) * zoom)); d.line((x, top - 7, x, top - 2), fill=0, width=2)
    return im
def grid(rows, header, footer=None, pad=10, fs=22, bar_px=None, bar_label='1 mm'):
    """rows : list of lists of PIL panels. header : text at the top. bar_px : length of the scale bar in screen pixels."""
    widths = [sum(p.size[0] + pad for p in r) for r in rows]; W = max(widths) + pad; heights = [max(p.size[1] for p in r) for r in rows]
    nl = header.count('\n') + 1; top = 14 + nl * (fs + 7); fl = (footer.count('\n') + 1) * (fs + 3) + 16 if footer else 0; H = top + sum(h + pad for h in heights) + 46 + fl
    M = Image.new('L', (W, H), 255); d = ImageDraw.Draw(M); d.multiline_text((pad, 8), header, fill=0, font=font(fs), spacing=6); y = top
    for r, h in zip(rows, heights):
        x = pad
        for p in r: M.paste(p, (x, y)); x += p.size[0] + pad
        y += h + pad
    if bar_px: d.rectangle((pad + 14, y + 8, pad + 14 + bar_px, y + 14), fill=0); d.text((pad + 24 + bar_px, y), bar_label, fill=0, font=font(fs - 2))
    if footer: d.multiline_text((pad, y + 40), footer, fill=0, font=font(fs - 5), spacing=4)
    return M
