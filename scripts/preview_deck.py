"""Render a .pptx to PNGs from its own geometry, so layout can be eyeballed.

Not a faithful PowerPoint renderer -- it ignores effects, gradients and
autofit. It DOES wrap each run at its real point size inside its real box,
which is what catches overlap, overflow and collisions.
"""
import sys, os, glob
from pptx import Presentation
from pptx.util import Emu
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from PIL import Image, ImageDraw, ImageFont

SRC = sys.argv[1] if len(sys.argv) > 1 else "DynaCoalition Lightning Talk.pptx"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/preview"
DPI = 110
FDIR = "/usr/share/fonts/truetype/lato"
REG = f"{FDIR}/Lato-Regular.ttf" if os.path.exists(f"{FDIR}/Lato-Regular.ttf") else f"{FDIR}/Lato-Medium.ttf"
BOLD = f"{FDIR}/Lato-Bold.ttf"
os.makedirs(OUT, exist_ok=True)
_cache = {}

def font(pt, bold):
    k = (round(pt), bool(bold))
    if k not in _cache:
        path = BOLD if bold and os.path.exists(BOLD) else REG
        _cache[k] = ImageFont.truetype(path, max(6, int(round(pt * DPI / 72))))
    return _cache[k]

def px(emu): return int(Emu(emu).inches * DPI)

def rgb(c, default=(25, 25, 25)):
    try:
        if c and c.type is not None and c.rgb is not None:
            return tuple(bytes.fromhex(str(c.rgb)))
    except Exception:
        pass
    return default

def wrap(draw, text, fnt, maxw):
    out = []
    for hard in text.split("\n"):
        line = ""
        for word in hard.split(" "):
            t = (line + " " + word).strip()
            if draw.textlength(t, font=fnt) <= maxw or not line:
                line = t
            else:
                out.append(line); line = word
        out.append(line)
    return out

def draw_shape(img, draw, sh, warn):
    L, T, W, H = px(sh.left), px(sh.top), px(sh.width), px(sh.height)
    if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
        try:
            im = Image.open(sh.image.blob and __import__("io").BytesIO(sh.image.blob))
            im.seek(0) if getattr(im, "is_animated", False) else None
            im = im.convert("RGBA").resize((max(1, W), max(1, H)))
            img.paste(im, (L, T), im)
        except Exception as e:
            draw.rectangle([L, T, L + W, T + H], outline=(200, 0, 0), width=2)
            draw.text((L + 4, T + 4), f"[image {e}]", fill=(200, 0, 0), font=font(9, False))
        return
    if sh.has_table:
        tb = sh.table
        ch = H // max(1, len(tb.rows))
        x = L
        widths = [px(c.width) for c in tb.columns]
        for ci, cw in enumerate(widths):
            y = T
            for ri in range(len(tb.rows)):
                cell = tb.cell(ri, ci)
                draw.rectangle([x, y, x + cw, y + ch], outline=(205, 205, 205))
                p = cell.text_frame.paragraphs[0]
                r = p.runs[0] if p.runs else None
                pt = r.font.size.pt if (r and r.font.size) else 14
                f = font(pt, bool(r and r.font.bold))
                for i, ln in enumerate(wrap(draw, cell.text, f, cw - 14)):
                    draw.text((x + 7, y + 6 + i * int(pt * DPI / 72 * 1.25)), ln,
                              fill=(25, 25, 25), font=f)
                y += ch
            x += cw
        return
    if sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE or sh.has_text_frame:
        fill = None
        try:
            if sh.fill.type is not None and sh.fill.type == 1:
                fill = rgb(sh.fill.fore_color, None)
        except Exception:
            pass
        if fill:
            draw.rectangle([L, T, L + W, T + H], fill=fill)
    if not sh.has_text_frame or not sh.text_frame.text.strip():
        return
    y = T + 2
    for p in sh.text_frame.paragraphs:
        if not p.runs:
            continue
        r = p.runs[0]
        pt = r.font.size.pt if r.font.size else 14
        f = font(pt, bool(r.font.bold))
        col = rgb(r.font.color, (25, 25, 25))
        lh = int(pt * DPI / 72 * 1.25)
        txt = "".join(rr.text for rr in p.runs)
        for ln in wrap(draw, txt, f, max(10, W - 6)):
            w = draw.textlength(ln, font=f)
            x = L + (W - w) / 2 if p.alignment == PP_ALIGN.CENTER else \
                L + W - w if p.alignment == PP_ALIGN.RIGHT else L
            draw.text((x, y), ln, fill=col, font=f)
            y += lh
    if y > T + H + 4:
        warn.append((sh, y - (T + H)))
    return

prs = Presentation(SRC)
CW, CH = px(prs.slide_width), px(prs.slide_height)
for i, s in enumerate(prs.slides, 1):
    img = Image.new("RGB", (CW, CH), "white")
    d = ImageDraw.Draw(img)
    warn = []
    for sh in s.shapes:
        try:
            draw_shape(img, d, sh, warn)
        except Exception as e:
            print(f"  slide {i}: shape {sh.shape_id} failed: {e}")
    d.rectangle([0, 0, CW - 1, CH - 1], outline=(170, 170, 170))
    img.save(f"{OUT}/slide_{i:02d}.png")
    for sh, over in warn:
        print(f"  slide {i}: OVERFLOW {over}px below its box -> "
              f"'{sh.text_frame.text[:46]}'")
print("rendered", len(prs.slides._sldIdLst), "slides to", OUT)
