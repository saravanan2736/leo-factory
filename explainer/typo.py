"""Text for the Shorts. Letters are shaped with HarfBuzz (Tamil needs it: cairo alone puts the vowel signs in the
wrong place) and drawn as outlines, so they can be thick, outlined, coloured and animated.

  draw(c, text, x, y, size, ...)      text at x, vertically centred on y (capital letters are truly centred)
  sprite(text, size, ...)             the same text as a cached picture (for things that move every frame)
  width(text, size, style)            how wide it will be
  wrap(text, size, maxw, style)       split into lines
"""
import functools
import glob
import os
import sys

import cairo
import numpy as np
import uharfbuzz as hb
from scipy.ndimage import gaussian_filter

WIN = sys.platform == "win32"
LINUX_DIRS = ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts")]
# style → fonts to try, best first: (file name, face index, extra boldness as a part of the size)
FONTS = {
    "title": [("Montserrat-Black.otf", 0, 0), ("Montserrat-Black.ttf", 0, 0), ("seguibl.ttf", 0, 0),
              ("NotoSans-Black.ttf", 0, 0), ("NotoSans-Bold.ttf", 0, 0.03), ("DejaVuSans-Bold.ttf", 0, 0)],
    "bold": [("Montserrat-Bold.otf", 0, 0), ("Montserrat-Bold.ttf", 0, 0), ("segoeuib.ttf", 0, 0),
             ("NotoSans-Bold.ttf", 0, 0), ("DejaVuSans-Bold.ttf", 0, 0)],
    "text": [("Montserrat-SemiBold.otf", 0, 0), ("Montserrat-SemiBold.ttf", 0, 0), ("seguisb.ttf", 0, 0),
             ("NotoSans-Bold.ttf", 0, 0), ("DejaVuSans.ttf", 0, 0)],
    "tamil": [("NotoSansTamil-Black.ttf", 0, 0), ("NotoSansTamil-Bold.ttf", 0, 0.028), ("Nirmala.ttc", "Bold", 0.028),
              ("NirmalaB.ttf", 0, 0.028), ("NotoSansTamil-Regular.ttf", 0, 0.045)],
    "symbol": [("DejaVuSans-Bold.ttf", 0, 0), ("seguisym.ttf", 0, 0.02), ("DejaVuSans.ttf", 0, 0.02)],
}


@functools.lru_cache(None)
def _find(name):
    if WIN:
        p = "C:/Windows/Fonts/" + name
        return p if os.path.exists(p) else None
    for d in LINUX_DIRS:
        hits = glob.glob(f"{d}/**/{name}", recursive=True)
        if hits:
            return hits[0]
    return None


class Face:
    """One font file: shaping plus glyph outlines (cached)."""
    def __init__(self, path, index, extra):
        blob = hb.Blob.from_file_path(path)
        if isinstance(index, str):   # a font collection: pick the face by its style name
            want, index = index, 0
            for i in range(16):
                try:
                    f = hb.Face(blob, i)
                    if not f.glyph_count:
                        break
                    if (f.get_name(hb.OTNameIdPredefined.FONT_SUBFAMILY) or "") == want:
                        index = i
                        break
                except Exception:   # past the last face
                    break
        self.path, self.extra = path, extra
        self.face = hb.Face(blob, index)
        self.font = hb.Font(self.face)
        self.upem = self.face.upem
        self.glyphs = {}
        self.cap = self._cap()

    def _cap(self):
        g = self.font.get_nominal_glyph(ord("H"))
        e = self.font.get_glyph_extents(g) if g else None
        return (e.y_bearing / self.upem) if e and e.y_bearing else 0.7

    def has(self, ch):
        return bool(self.font.get_nominal_glyph(ord(ch)))

    def outline(self, gid):
        if gid not in self.glyphs:
            pen = _Pen(1 / self.upem)
            self.font.draw_glyph_with_pen(gid, pen)
            self.glyphs[gid] = pen.ops
        return self.glyphs[gid]


class _Pen:
    def __init__(self, k):
        self.k, self.ops, self.p = k, [], (0, 0)

    def _s(self, p):
        return p[0] * self.k, -p[1] * self.k

    def moveTo(self, p):
        self.p = self._s(p); self.ops.append(("M", *self.p))

    def lineTo(self, p):
        self.p = self._s(p); self.ops.append(("L", *self.p))

    def curveTo(self, a, b, d):
        a, b, d = self._s(a), self._s(b), self._s(d)
        self.ops.append(("C", *a, *b, *d)); self.p = d

    def qCurveTo(self, *pts):
        pts = [self._s(p) for p in pts]
        for i, q in enumerate(pts[:-1]):   # quadratic → cubic
            end = pts[-1] if i == len(pts) - 2 else ((q[0] + pts[i + 1][0]) / 2, (q[1] + pts[i + 1][1]) / 2)
            s = self.p
            self.ops.append(("C", s[0] + (q[0] - s[0]) * 2 / 3, s[1] + (q[1] - s[1]) * 2 / 3,
                             end[0] + (q[0] - end[0]) * 2 / 3, end[1] + (q[1] - end[1]) * 2 / 3, *end))
            self.p = end

    def closePath(self):
        self.ops.append(("Z",))

    endPath = closePath


@functools.lru_cache(None)
def face(style):
    for name, index, extra in FONTS[style]:
        p = _find(name)
        if p:
            return Face(p, index, extra)
    raise RuntimeError(f"no font found for {style!r}")


def _is_tamil(ch):
    return "\u0b80" <= ch <= "\u0bff" or ch in "\u200c\u200d"


def _runs(text, style):
    """[(face, text)] pieces, each drawn with one font."""
    lat, tam, sym = face(style), face("tamil"), face("symbol")
    out = []
    for ch in text:
        f = tam if _is_tamil(ch) else lat if (lat.has(ch) or ch == " ") else sym
        if out and out[-1][0] is f:
            out[-1][1] += ch
        else:
            out.append([f, ch])
    return out


@functools.lru_cache(4096)
def layout(text, style="title"):
    """((face, gid, x, y), ...), total width: for size 1."""
    x, items = 0.0, []
    for f, s in _runs(text, style):
        buf = hb.Buffer()
        buf.add_str(s)
        buf.guess_segment_properties()
        hb.shape(f.font, buf, {"kern": True, "liga": True})
        k = 1 / f.upem
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            items.append((f, info.codepoint, x + pos.x_offset * k, -pos.y_offset * k))
            x += pos.x_advance * k + (f.extra * 0.6 if pos.x_advance else 0)
    return tuple(items), x


def width(text, size, style="title"):
    return layout(text, style)[1] * size


def cap(size, style="title"):
    return face(style).cap * size


def _path(c, items, x, y, size):
    for f, gid, gx, gy in items:
        ox, oy = x + gx * size, y + gy * size
        for op in f.outline(gid):
            if op[0] == "M":
                c.move_to(ox + op[1] * size, oy + op[2] * size)
            elif op[0] == "L":
                c.line_to(ox + op[1] * size, oy + op[2] * size)
            elif op[0] == "C":
                c.curve_to(ox + op[1] * size, oy + op[2] * size, ox + op[3] * size, oy + op[4] * size,
                           ox + op[5] * size, oy + op[6] * size)
            else:
                c.close_path()


def draw(c, text, x, y, size, rgb=(1, 1, 1), a=1.0, style="title", align="center", maxw=None, outline=0.0,
         outline_rgb=(0, 0, 0), outline_a=1.0, shadow=0.0, grad=None):
    """Draw text with its capital letters vertically centred on y. outline and shadow are parts of the size.
    grad = second colour for a top-to-bottom gradient. Returns the width used."""
    if a <= 0 or not text:
        return 0.0
    items, w1 = layout(text, style)
    if maxw and w1 * size > maxw:
        size *= maxw / (w1 * size)
    w = w1 * size
    x0 = x - w / 2 if align == "center" else x - w if align == "right" else x
    base = y + cap(size, style) / 2
    extra = max((f.extra for f, *_ in items), default=0) * size
    c.save()
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    if shadow:
        c.new_path(); _path(c, items, x0, base + shadow * size, size)
        c.set_source_rgba(0, 0, 0, 0.35 * a); c.fill_preserve()
        c.set_line_width(outline * size * 2 + extra); c.stroke()
    c.new_path(); _path(c, items, x0, base, size)
    if outline:
        c.set_source_rgba(*outline_rgb, outline_a * a); c.set_line_width(outline * size * 2 + extra); c.stroke_preserve()
    if grad:
        g = cairo.LinearGradient(0, base - cap(size, style) * 1.05, 0, base)
        g.add_color_stop_rgba(0, *rgb, a); g.add_color_stop_rgba(1, *grad, a)
        c.set_source(g)
    else:
        c.set_source_rgba(*rgb, a)
    if extra:
        # Tamil letters get a little extra weight; Latin letters in the same line keep their own
        c.new_path(); _path(c, [i for i in items if i[0].extra], x0, base, size)
        c.set_line_width(extra); c.stroke_preserve(); c.fill()
        _path(c, [i for i in items if not i[0].extra], x0, base, size)
    c.fill()
    c.restore()
    return w


def wrap(text, size, maxw, style="title"):
    lines, cur = [], ""
    for word in str(text).split():
        t = (cur + " " + word).strip()
        if cur and width(t, size, style) > maxw:
            lines.append(cur); cur = word
        else:
            cur = t
    return lines + ([cur] if cur else [])


def fit_lines(text, size, maxw, max_lines=2, style="title", smallest=0.5):
    """Biggest size (≤ size) at which text fits in max_lines lines of maxw. Returns (size, lines)."""
    s = size
    while s > size * smallest:
        lines = wrap(text, s, maxw, style)
        if len(lines) <= max_lines and all(width(ln, s, style) <= maxw for ln in lines):
            return s, balance(lines, s, maxw, style)
        s *= 0.95
    lines = wrap(text, s, maxw, style)
    return min([s] + [s * maxw / width(ln, s, style) for ln in lines if width(ln, s, style) > maxw]), lines[:max_lines + 1]


def balance(lines, size, maxw, style):
    """Two lines of similar length look better than one long line and one short word."""
    if len(lines) != 2:
        return lines
    words = " ".join(lines).split()
    best = min(range(1, len(words)), key=lambda k: max(width(" ".join(words[:k]), size, style),
                                                       width(" ".join(words[k:]), size, style)))
    return [" ".join(words[:best]), " ".join(words[best:])]


# ------------------------------------------------------------------ pictures of text
def blur_alpha(surf, r):
    """Blur an ARGB32 surface (premultiplied, so all four channels can be blurred alike)."""
    surf.flush()
    w, h = surf.get_width(), surf.get_height()
    a = np.ndarray((h, w, 4), np.uint8, surf.get_data(), strides=(surf.get_stride(), 4, 1))
    a[:] = gaussian_filter(a.astype(np.float32), (r, r, 0)).clip(0, 255).astype(np.uint8)
    surf.mark_dirty()
    return surf


_SPRITES = {}
SCALE = 1.2   # sprites are drawn a little larger, so they stay sharp when they pop


def sprite(text, size, rgb=(1, 1, 1), style="title", outline=0.09, outline_rgb=(0, 0, 0), outline_a=1.0,
           shadow=0.06, blur=0.10, grad=None, glow=None):
    """(surface, width, padding): text drawn once, with outline and a soft shadow, to be painted many times."""
    key = (text, round(size, 1), rgb, style, outline, outline_rgb, outline_a, shadow, blur, grad, glow)
    if key not in _SPRITES:
        if len(_SPRITES) > 500:
            for k in list(_SPRITES)[:200]:
                _SPRITES.pop(k)
        s = size * SCALE
        w = width(text, s, style)
        pad = int(s * (outline + shadow + blur * 2.2) + 6 + s * 0.35)
        sw, sh = int(w + 2 * pad) + 2, int(s * 1.1 + 2 * pad) + 2
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, sw, sh)
        c = cairo.Context(surf)
        if shadow or glow:
            draw(c, text, sw / 2, sh / 2 + (0 if glow else shadow * s), s, glow or (0, 0, 0), 0.55 if not glow else 0.9,
                 style, outline=outline * 1.1, outline_rgb=glow or (0, 0, 0))
            blur_alpha(surf, max(1.0, blur * s))
        draw(c, text, sw / 2, sh / 2, s, rgb, 1.0, style, outline=outline, outline_rgb=outline_rgb,
             outline_a=outline_a, grad=grad)
        surf.flush()
        _SPRITES[key] = (surf, w / SCALE)
    return _SPRITES[key]


def paint(c, spr, x, y, scale=1.0, a=1.0, rot=0.0):
    """Paint a sprite centred on (x, y)."""
    if a <= 0 or scale <= 0.01:
        return
    surf = spr[0]
    k = scale / SCALE
    c.save()
    c.translate(x, y)
    if rot:
        c.rotate(rot)
    c.scale(k, k)
    c.set_source_surface(surf, -surf.get_width() / 2, -surf.get_height() / 2)
    c.get_source().set_filter(cairo.FILTER_BILINEAR)
    c.paint_with_alpha(min(1.0, a))
    c.restore()
