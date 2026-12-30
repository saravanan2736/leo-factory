"""Objects: computers, phones, chips, network, money, bank.

Two halves in one file:
  1. The printed pictures (screens, labels, circuit boards, notes, cards). They are drawn with pycairo and saved in tex/:
         "S:/Leo Factory/.venv/Scripts/python.exe" props_tech.py [names]          → tex/tech_<name>.png
  2. The 3D models (Blender's Python, through render.py), which use those pictures.
"""
import math
import os
import random
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAU = 2 * math.pi


def tex(name):
    return os.path.join(HERE, "tex", f"tech_{name}.png")


def key_rows(rows):
    """Rows of (label, width) → [(label, x, y, w, h)] in key units, y counted down from the top; None = gap."""
    out = []
    for y, row in rows:
        x = 0.0
        for q in row:
            t, w = q if isinstance(q, tuple) else (q, 1.0)
            if t is not None:
                out.append((t, x, y, w, 1.0))
            x += w
    return out


def laptop_keys():
    k = key_rows([(0, [("esc", 1.5), *[f"F{i}" for i in range(1, 13)], "PWR"]),
                  (1, ["~|`", "!|1", "@|2", "#|3", "$|4", "%|5", "^|6", "&|7", "*|8", "(|9", ")|0", "_|-", "+|=", ("delete", 1.5)]),
                  (2, [("tab", 1.5), *"QWERTYUIOP", "{|[", "}|]", "||\\"]), (3, [("caps lock", 1.75), *"ASDFGHJKL", ":|;", "\"|'", ("return", 1.75)]),
                  (4, [("shift", 2.25), *"ZXCVBNM", "<|,", ">|.", "?|/", ("shift", 2.25)]),
                  (5, ["fn", "ctrl", "opt", ("cmd", 1.25), (" ", 5.0), ("cmd", 1.25), "opt"])])
    return k + [("<", 11.5, 5.5, 1, 0.5), ("^", 12.5, 5, 1, 0.5), ("v", 12.5, 5.5, 1, 0.5), (">", 13.5, 5.5, 1, 0.5)]


def desk_keys():
    """Compact mechanical keyboard with a knob (75 percent layout)."""
    g = (None, 0.25)
    return key_rows([(0, ["Esc", g, *[f"F{i}" for i in range(1, 5)], g, *[f"F{i}" for i in range(5, 9)], g, *[f"F{i}" for i in range(9, 13)], g, "Del"]),
                     (1.25, ["~|`", "!|1", "@|2", "#|3", "$|4", "%|5", "^|6", "&|7", "*|8", "(|9", ")|0", "_|-", "+|=", ("Backspace", 2.0), g, "PgUp"]),
                     (2.25, [("Tab", 1.5), *"QWERTYUIOP", "{|[", "}|]", ("||\\", 1.5), g, "PgDn"]),
                     (3.25, [("Caps Lock", 1.75), *"ASDFGHJKL", ":|;", "\"|'", ("Enter", 2.25), g, "Home"]),
                     (4.25, [("Shift", 2.25), *"ZXCVBNM", "<|,", ">|.", "?|/", ("Shift", 1.75), g, "^", "End"]),
                     (5.25, [("Ctrl", 1.25), ("Win", 1.25), ("Alt", 1.25), (" ", 6.25), "Alt", "Fn", "Ctrl", g, "<", "v", ">"])])


# =====================================================================================================================
# 1. PICTURES (main venv: pycairo, scipy)
# =====================================================================================================================
PICS = {}


def pic(name, w, h):
    """Register a drawing function: fn(a) gets an Art of w x h pixels."""
    def deco(fn):
        PICS[name] = (fn, w, h)
        return fn
    return deco


def rgb(c):
    if isinstance(c, str):
        c = c.lstrip("#")
        return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return tuple(c)


def mix(a, b, k):
    a, b = rgb(a), rgb(b)
    return tuple(p + (q - p) * k for p, q in zip(a, b))


class Art:
    """A picture being drawn; x right, y down, in pixels."""
    def __init__(s, w, h, bg=None):
        import cairo
        s.cairo, s.w, s.h = cairo, w, h
        s.surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(w), int(h)); s.c = cairo.Context(s.surf)
        s.c.set_line_join(cairo.LINE_JOIN_ROUND); s.c.set_line_cap(cairo.LINE_CAP_ROUND)
        if bg is not None:
            s.rect(0, 0, w, h, bg)

    # -- paint
    def src(s, col, a=1.0):
        if isinstance(col, s.cairo.Pattern):
            s.c.set_source(col)
        else:
            s.c.set_source_rgba(*rgb(col), a)

    def done(s, col, a=1.0, line=0.0, keep=False):
        s.src(col, a)
        if line:
            s.c.set_line_width(line); (s.c.stroke_preserve if keep else s.c.stroke)()
        else:
            (s.c.fill_preserve if keep else s.c.fill)()

    def lin(s, x0, y0, x1, y1, *cols):
        g = s.cairo.LinearGradient(x0, y0, x1, y1)
        for i, q in enumerate(cols):
            q, a = q if isinstance(q, (tuple, list)) and len(q) == 2 else (q, 1.0)
            g.add_color_stop_rgba(i / max(1, len(cols) - 1), *rgb(q), a)
        return g

    def rad(s, x, y, r, *cols):
        g = s.cairo.RadialGradient(x, y, 0, x, y, r)
        for i, q in enumerate(cols):
            q, a = q if isinstance(q, (tuple, list)) and len(q) == 2 else (q, 1.0)
            g.add_color_stop_rgba(i / max(1, len(cols) - 1), *rgb(q), a)
        return g

    # -- shapes
    def path_rr(s, x, y, w, h, r):
        c = s.c; r = min(r, w / 2, h / 2); c.new_path()
        if r <= 0:
            c.rectangle(x, y, w, h); return
        c.arc(x + w - r, y + r, r, -math.pi / 2, 0); c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
        c.arc(x + r, y + h - r, r, math.pi / 2, math.pi); c.arc(x + r, y + r, r, math.pi, 1.5 * math.pi); c.close_path()

    def rect(s, x, y, w, h, col, a=1.0, r=0.0, line=0.0):
        s.path_rr(x, y, w, h, r); s.done(col, a, line)

    def squircle(s, x, y, w, col=None, a=1.0, p=5.0, line=0.0):
        """Rounded square of phone app icons; x, y = centre."""
        s.c.new_path()
        for i in range(120):
            t = TAU * i / 120
            cx, sy = math.cos(t), math.sin(t)
            s.c.line_to(x + w / 2 * math.copysign(abs(cx) ** (2 / p), cx), y + w / 2 * math.copysign(abs(sy) ** (2 / p), sy))
        s.c.close_path()
        if col is not None:
            s.done(col, a, line)

    def circle(s, x, y, r, col, a=1.0, line=0.0):
        s.c.new_path(); s.c.arc(x, y, r, 0, TAU); s.done(col, a, line)

    def arc(s, x, y, r, a0, a1, col, line, a=1.0, butt=False):
        """Angles in degrees, clockwise from 3 o'clock."""
        s.c.save(); s.c.new_path(); s.c.arc(x, y, r, math.radians(a0), math.radians(a1))
        if butt:
            s.c.set_line_cap(s.cairo.LINE_CAP_BUTT)
        s.done(col, a, line); s.c.restore()

    def poly(s, pts, col, a=1.0, line=0.0, close=True):
        s.c.new_path()
        for p in pts:
            s.c.line_to(*p)
        if close:
            s.c.close_path()
        s.done(col, a, line)

    def curve(s, pts, col, line, a=1.0, close=False, fill=False):
        """Smooth line through points."""
        c = s.c; n = len(pts); c.new_path(); c.move_to(*pts[0])
        for i in range(n if close else n - 1):
            q = (lambda k: pts[k % n]) if close else (lambda k: pts[max(0, min(n - 1, k))])
            p0, p1, p2, p3 = q(i - 1), q(i), q(i + 1), q(i + 2)
            c.curve_to(p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6, p2[0] - (p3[0] - p1[0]) / 6,
                       p2[1] - (p3[1] - p1[1]) / 6, *p2)
        s.done(col, a, 0 if fill else line)

    def text(s, t, x, y, size, col="#ffffff", style="ui", align="left", a=1.0, maxw=None):
        """Capital letters are vertically centred on y."""
        import typo
        return typo.draw(s.c, t, x, y, size, rgb(col), a, style, align, maxw)

    def tw(s, t, size, style="ui"):
        import typo
        return typo.width(t, size, style)

    # -- pictures
    def soft(s, fn, blur, dx=0.0, dy=0.0, a=0.35):
        """Soft shadow of what fn(art) draws."""
        import typo
        q = Art(s.w, s.h); fn(q); typo.blur_alpha(q.surf, blur)
        s.c.save(); s.c.set_source_rgba(0, 0, 0, a); s.c.mask_surface(q.surf, dx, dy); s.c.restore()

    def put(s, arr, x=0, y=0, a=1.0, w=None, h=None):
        """Paint a numpy picture (h, w, 3 or 4), values 0..1."""
        q = from_array(s.cairo, arr); s.c.save(); s.c.translate(x, y)
        if w:
            s.c.scale(w / arr.shape[1], (h or w * arr.shape[0] / arr.shape[1]) / arr.shape[0])
        s.c.set_source_surface(q, 0, 0); s.c.paint_with_alpha(a); s.c.restore()

    def array(s):
        """Straight (not premultiplied) RGBA, 0..1."""
        s.surf.flush()
        a = np.ndarray((s.surf.get_height(), s.surf.get_width(), 4), np.uint8, s.surf.get_data(), strides=(s.surf.get_stride(), 4, 1))
        a = a.astype(np.float32) / 255
        al = a[..., 3:]
        return np.concatenate([np.where(al > 0, a[..., 2::-1] / np.maximum(al, 1e-4), 0), al], 2).clip(0, 1)


def from_array(cairo, arr):
    h, w = arr.shape[:2]
    al = arr[..., 3:4] if arr.shape[2] == 4 else np.ones((h, w, 1), np.float32)
    out = np.concatenate([arr[..., 2::-1] * al, al], 2)
    buf = np.ascontiguousarray((out.clip(0, 1) * 255 + 0.5).astype(np.uint8))
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    d = np.ndarray((h, w, 4), np.uint8, surf.get_data(), strides=(surf.get_stride(), 4, 1)); d[:] = buf; surf.mark_dirty()
    return surf


def noise(w, h, cell, seed=0, octaves=4):
    """Smooth cloud noise 0..1."""
    from scipy.ndimage import zoom
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp, tot = 1.0, 0.0
    for o in range(octaves):
        c = max(2.0, cell / 2 ** o); gh, gw = int(h / c) + 3, int(w / c) + 3
        g = zoom(r.random((gh, gw)).astype(np.float32), c, order=1 if c > 40 and o > 2 else 3)
        out += amp * g[:h, :w]; tot += amp; amp *= 0.5
    return out / tot


def save(name, arr):
    from PIL import Image
    im = Image.fromarray((np.asarray(arr).clip(0, 1) * 255 + 0.5).astype(np.uint8))
    if im.mode == "RGBA" and np.asarray(im)[..., 3].min() == 255:
        im = im.convert("RGB")
    os.makedirs(os.path.dirname(tex(name)), exist_ok=True)
    im.save(tex(name), compress_level=8)
    print(f"tech_{name}.png {im.size} {im.mode} {os.path.getsize(tex(name)) // 1024} KB", flush=True)


def draw_pictures(names):
    sys.path.insert(0, os.path.dirname(HERE))
    import typo
    f = lambda *n: [(x, 0, 0) for x in n]   # noqa: E731
    typo.FONTS.update(ui=f("segoeui.ttf", "NotoSans-Regular.ttf", "DejaVuSans.ttf"), uisb=f("seguisb.ttf", "NotoSans-SemiBold.ttf", "DejaVuSans-Bold.ttf"),
                      uib=f("segoeuib.ttf", "NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf"), uil=f("segoeuil.ttf", "NotoSans-Light.ttf", "DejaVuSans.ttf"),
                      mono=f("consola.ttf", "DejaVuSansMono.ttf"), monob=f("consolab.ttf", "DejaVuSansMono-Bold.ttf"),
                      arial=f("arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"), arialb=f("arialbd.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
                      narrow=f("ARIALNB.TTF", "LiberationSansNarrow-Bold.ttf", "DejaVuSans-Bold.ttf"), black=f("ariblk.ttf", "seguibl.ttf", "NotoSans-Black.ttf"))
    for n in names or list(PICS):
        fn, w, h = PICS[n]
        a = Art(w, h)
        out = fn(a)
        save(n, a.array() if out is None else out)


# ------------------------------------------------------------------ phone screens
def glyph(a, kind, x, y, s, col="#ffffff"):
    """Simple solid symbol, s pixels big, centred on (x, y)."""
    c = a.c; c.save(); c.translate(x, y); c.scale(s, s); w = "#ffffff" if col is None else col
    if kind == "phone":
        c.rotate(math.radians(-45 + 180))
        c.new_path(); c.arc(0, 0.62, 0.72, math.radians(212), math.radians(328)); a.done(w, line=0.17)
        for q in (-1, 1):
            c.save(); c.translate(q * 0.50, 0.17); c.rotate(q * math.radians(32)); a.rect(-0.15, -0.17, 0.30, 0.36, w, r=0.08); c.restore()
    elif kind == "chat":
        a.rect(-0.46, -0.40, 0.92, 0.66, w, r=0.20); a.poly([(-0.26, 0.18), (-0.30, 0.46), (0.02, 0.22)], w)
    elif kind == "dots":
        for q in (-1, 0, 1):
            a.circle(q * 0.22, -0.07, 0.065, w)
    elif kind == "camera":
        a.rect(-0.48, -0.28, 0.96, 0.66, w, r=0.14); a.poly([(-0.20, -0.26), (-0.12, -0.42), (0.12, -0.42), (0.20, -0.26)], w)
    elif kind == "photo":
        a.poly([(-0.46, 0.34), (-0.14, -0.14), (0.06, 0.14), (0.18, -0.02), (0.46, 0.34)], w); a.circle(0.24, -0.26, 0.10, w)
    elif kind == "music":
        for q, yy in ((-0.24, 0.30), (0.28, 0.20)):
            c.save(); c.translate(q, yy); c.rotate(-0.35); c.scale(1.25, 0.95); a.circle(0, 0, 0.135, w); c.restore()
        a.poly([(-0.135, 0.28), (-0.135, -0.34), (0.385, -0.44), (0.385, 0.18), (0.305, 0.18), (0.305, -0.24), (-0.055, -0.17), (-0.055, 0.28)], w)
    elif kind == "pin":
        c.new_path(); c.arc(0, -0.12, 0.32, math.radians(150), math.radians(390)); c.curve_to(0.18, 0.22, 0.06, 0.34, 0, 0.50)
        c.curve_to(-0.06, 0.34, -0.18, 0.22, -0.277, 0.04); c.close_path(); a.done(w)
    elif kind == "mail":
        a.rect(-0.46, -0.32, 0.92, 0.64, w, r=0.09)
    elif kind == "gear":
        pts = []
        for i in range(8):
            for u, r in ((-0.30, 0.34), (-0.17, 0.47), (0.17, 0.47), (0.30, 0.34)):
                t = (i + u) * TAU / 8; pts.append((r * math.cos(t), r * math.sin(t)))
        c.set_fill_rule(a.cairo.FILL_RULE_EVEN_ODD); c.new_path()
        for p in pts:
            c.line_to(*p)
        c.close_path(); c.new_sub_path(); c.arc(0, 0, 0.155, 0, TAU); a.done(w)
    elif kind == "play":
        a.poly([(-0.24, -0.34), (0.36, 0), (-0.24, 0.34)], w); a.poly([(-0.24, -0.34), (0.36, 0), (-0.24, 0.34)], w, line=0.10)
    elif kind == "film":                # strip of film with its square holes
        c.push_group(); a.rect(-0.46, -0.36, 0.92, 0.72, w, r=0.08); c.set_operator(a.cairo.OPERATOR_CLEAR)
        for i in range(5):
            for q in (-1, 1):
                a.rect(-0.375 + i * 0.165, q * 0.265 - 0.045, 0.09, 0.09, w, r=0.02)
        for q in (-1, 1):
            a.rect(q * 0.205 - 0.165, -0.155, 0.33, 0.31, w, r=0.03)
        c.set_operator(a.cairo.OPERATOR_OVER); c.pop_group_to_source(); c.paint()
    elif kind == "bag":
        a.rect(-0.36, -0.16, 0.72, 0.58, w, r=0.10); a.arc(0, -0.14, 0.19, 180, 360, w, 0.075)
    elif kind == "globe":
        a.circle(0, 0, 0.42, w, line=0.065); a.poly([(-0.42, 0), (0.42, 0)], w, line=0.055, close=False)
        c.save(); c.scale(0.45, 1); a.circle(0, 0, 0.42, w, line=0.075); c.restore()
        for q in (-1, 1):
            a.arc(0, q * 0.62, 0.52, 270 - 43 if q > 0 else 90 - 43, 270 + 43 if q > 0 else 90 + 43, w, 0.05)
    elif kind == "person":
        a.circle(0, -0.18, 0.19, w); c.new_path(); c.arc(0, 0.46, 0.38, math.pi, TAU); c.close_path(); a.done(w)
    elif kind == "folder":
        a.poly([(-0.42, 0.28), (-0.42, -0.28), (-0.10, -0.28), (0.0, -0.18), (0.42, -0.18), (0.42, 0.28)], w)
        a.poly([(-0.42, 0.28), (-0.42, -0.28), (-0.10, -0.28), (0.0, -0.18), (0.42, -0.18), (0.42, 0.28)], w, line=0.08)
    elif kind == "heart":
        c.new_path(); c.move_to(0, 0.40); c.curve_to(-0.62, -0.02, -0.46, -0.44, -0.21, -0.40); c.curve_to(-0.08, -0.39, 0, -0.28, 0, -0.20)
        c.curve_to(0, -0.28, 0.08, -0.39, 0.21, -0.40); c.curve_to(0.46, -0.44, 0.62, -0.02, 0, 0.40); a.done(w)
    elif kind == "bolt":
        a.poly([(0.10, -0.50), (-0.28, 0.06), (-0.03, 0.06), (-0.10, 0.50), (0.28, -0.10), (0.03, -0.10)], w)
        a.poly([(0.10, -0.50), (-0.28, 0.06), (-0.03, 0.06), (-0.10, 0.50), (0.28, -0.10), (0.03, -0.10)], w, line=0.05)
    elif kind == "bars":
        for i, hh in enumerate((0.22, 0.48, 0.80, 0.56, 0.30)):
            a.rect(-0.40 + i * 0.18, -hh / 2, 0.09, hh, w, r=0.045)
    elif kind == "wifi":
        for r in (0.18, 0.37, 0.56):
            a.arc(0, 0.32, r, 225, 315, w, 0.10)
        a.circle(0, 0.32, 0.075, w)
    elif kind == "tick":
        a.poly([(-0.34, 0.02), (-0.10, 0.26), (0.36, -0.24)], w, line=0.13, close=False)
    elif kind == "bus":
        a.rect(-0.32, -0.42, 0.64, 0.74, w, r=0.12)
    c.restore()


def app_icon(a, kind, x, y, s, label=None, dark=True):
    """Phone home-screen icon: coloured tile with a symbol, soft shadow, label."""
    looks = {
        "phone": ("#5fdc7b", "#1fa648"), "chat": ("#4aa3ff", "#1a62e0"), "camera": ("#e9ebee", "#b9bfc7"), "photo": ("#5ab0f5", "#2467c9"),
        "music": ("#a06bff", "#5b2fd0"), "pin": ("#ffffff", "#e6eaee"), "mail": ("#53b4ff", "#1f74e8"), "calendar": ("#ffffff", "#eceff3"),
        "clock": ("#23262d", "#0d0f13"), "gear": ("#9aa3ae", "#5a636e"), "calc": ("#2d3138", "#15181c"), "notes": ("#ffe27a", "#f6bd2c"),
        "weather": ("#6cc4ff", "#2b7de0"), "play": ("#ff5148", "#c9170f"), "film": ("#2cc4b4", "#0b7f7c"), "bag": ("#ffa43a", "#ee6a10"), "pay": ("#7a5cff", "#4a25d8"),
        "globe": ("#38c6d9", "#1586b4"), "person": ("#ffb566", "#ee8322"), "folder": ("#ffd35c", "#eea31a"), "heart": ("#ffffff", "#f1edf1"),
        "bars": ("#33363d", "#16181d"), "bus": ("#36c98f", "#0c9560"), "bolt": ("#6f5bff", "#3b1fd0"), "wifi": ("#3ea2ff", "#155fd6")}
    top, bot = looks[kind]
    a.soft(lambda q: q.squircle(x, y, s, "#000000"), s * 0.06, 0, s * 0.045, 0.32)
    a.squircle(x, y, s, a.lin(0, y - s / 2, 0, y + s / 2, top, bot))
    g = s * 0.56
    if kind == "camera":
        glyph(a, "camera", x, y, s * 0.62, "#2b2f36"); a.circle(x, y + s * 0.03, s * 0.135, "#e9ebee"); a.circle(x, y + s * 0.03, s * 0.095, "#2b2f36")
        a.circle(x - s * 0.03, y, s * 0.025, "#7fb6ff")
    elif kind == "pin":
        a.c.save(); a.squircle(x, y, s); a.c.clip()
        a.rect(x - s / 2, y - s / 2, s, s, "#dfeee0"); a.poly([(x - s * 0.5, y + s * 0.10), (x + s * 0.5, y - s * 0.38)], "#ffffff", line=s * 0.13, close=False)
        a.poly([(x - s * 0.18, y - s * 0.5), (x + s * 0.16, y + s * 0.5)], "#ffd66b", line=s * 0.10, close=False)
        a.poly([(x + s * 0.1, y + s * 0.5), (x + s * 0.5, y + s * 0.1), (x + s * .5, y + s * .5)], "#8fc9f5"); a.c.restore()
        glyph(a, "pin", x, y - s * 0.03, s * 0.62, "#e23b32"); a.circle(x, y - s * 0.105, s * 0.075, "#ffffff")
    elif kind == "mail":
        glyph(a, "mail", x, y, s * 0.62); a.poly([(x - s * 0.25, y - s * 0.15), (x, y + s * 0.05), (x + s * 0.25, y - s * 0.15)], "#2f86ee", line=s * 0.035, close=False)
    elif kind == "calendar":
        a.c.save(); a.squircle(x, y, s); a.c.clip(); a.rect(x - s / 2, y - s / 2, s, s * 0.27, "#e5473d"); a.c.restore()
        a.text("WED", x, y - s * 0.355, s * 0.145, "#ffffff", "uib", "center"); a.text("23", x, y + s * 0.13, s * 0.50, "#22252a", "uil", "center")
    elif kind == "clock":
        a.circle(x, y, s * 0.39, "#f7f8fa")
        for i in range(12):
            t = TAU * i / 12; a.poly([(x + s * 0.33 * math.cos(t), y + s * 0.33 * math.sin(t)), (x + s * 0.36 * math.cos(t), y + s * 0.36 * math.sin(t))], "#4b5058", line=s * 0.018, close=False)
        a.poly([(x, y), (x - s * 0.16, y - s * 0.10)], "#1b1d21", line=s * 0.045, close=False); a.poly([(x, y), (x + s * 0.17, y - s * 0.22)], "#1b1d21", line=s * 0.032, close=False)
        a.circle(x, y, s * 0.03, "#ff8a1f")
    elif kind == "calc":
        for i in range(4):
            for j in range(4):
                q = "#ff9b2e" if i == 3 else "#565c66" if j else "#a4abb5"
                a.circle(x + (i - 1.5) * s * 0.19, y + (j - 1.5) * s * 0.19, s * 0.075, q)
    elif kind == "notes":
        a.rect(x - s * 0.27, y - s * 0.29, s * 0.54, s * 0.58, "#ffffff", r=s * 0.05)
        for i in range(4):
            a.rect(x - s * 0.20, y - s * 0.19 + i * s * 0.115, s * (0.40 if i < 3 else 0.24), s * 0.035, "#c9a53a", r=s * 0.017)
    elif kind == "weather":
        a.circle(x + s * 0.13, y - s * 0.12, s * 0.16, "#ffd548")
        for cx, cy, r in ((-0.16, 0.10, 0.13), (0.02, 0.03, 0.17), (0.18, 0.11, 0.12)):
            a.circle(x + s * cx, y + s * cy, s * r, "#ffffff")
        a.rect(x - s * 0.17, y + s * 0.08, s * 0.36, s * 0.15, "#ffffff", r=s * 0.07)
    elif kind == "pay":
        a.text("₹", x, y, s * 0.66, "#ffffff", "uib", "center")
    elif kind == "heart":
        glyph(a, "heart", x, y + s * 0.01, s * 0.60, "#ef3f5f")
    elif kind == "bus":
        glyph(a, "bus", x, y, s * 0.62); a.rect(x - s * 0.15, y - s * 0.20, s * 0.30, s * 0.18, "#16a36c", r=s * 0.03)
        for q in (-1, 1):
            a.circle(x + q * s * 0.11, y + s * 0.10, s * 0.035, "#16a36c"); a.rect(x + q * s * 0.125 - s * 0.03, y + s * 0.18, s * 0.06, s * 0.08, "#ffffff", r=s * 0.02)
    elif kind == "chat":
        glyph(a, "chat", x, y, s * 0.60); glyph(a, "dots", x, y, s * 0.60, "#2f7df0")
    else:
        glyph(a, kind, x, y, g)
    # light edge, as on a glossy tile
    a.squircle(x, y, s * 0.985, a.lin(0, y - s / 2, 0, y + s / 2, ("#ffffff", 0.45), ("#ffffff", 0.0), ("#ffffff", 0.10)), line=s * 0.014)
    if label:
        a.soft(lambda q: q.text(label, x, y + s * 0.68, s * 0.215, "#000000", "ui", "center"), 3, 0, 2, 0.5)
        a.text(label, x, y + s * 0.68, s * 0.215, "#ffffff", "ui", "center")


def dunes(w, h, seed=3, sky=("#0c1c46", "#3d3a86", "#b2598f", "#f59a6b"), sand=("#e98a5c", "#a9456a", "#5a2f74", "#231c4f"), n=6, y0=0.42, sun=1.0):
    """Wallpaper: smooth hills at dusk."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); u, v = x / w, y / h
    st = np.array([rgb(q) for q in sky], np.float32); p = np.clip(v / (y0 + 0.05), 0, 0.9999) * (len(st) - 1); i = p.astype(int); f = (p - i)[..., None]
    f = f * f * (3 - 2 * f); img = st[i] * (1 - f) + st[i + 1] * f
    d = np.hypot((u - 0.68) * w / h, v - y0 + 0.10); img += np.clip(1 - d / 0.05, 0, 1)[..., None] ** 0.35 * np.array([1.0, 0.86, 0.66]) * (d < 0.05)[..., None] * 0.9 * sun
    img += (np.exp(-(d / 0.16) ** 2) * 0.30)[..., None] * np.array([1.0, 0.62, 0.42], np.float32)
    r = random.Random(seed); sd = np.array([rgb(q) for q in sand], np.float32)
    for k in range(n):
        base = y0 + (1.02 - y0) * (k / n) ** 1.15
        amp = 0.018 + 0.030 * k / n + 0.02
        ph = [r.uniform(0, TAU) for _ in range(4)]
        crest = base - amp * (np.sin(u * TAU * r.uniform(0.45, 0.8) + ph[0]) + 0.45 * np.sin(u * TAU * r.uniform(1.1, 1.7) + ph[1])) - 0.03
        t = np.clip((v - crest) / (0.10 + 0.05 * k), 0, 1); q = k / (n - 1) * (len(sd) - 1); j = min(int(q), len(sd) - 2)
        col = sd[j] * (1 - (q - j)) + sd[j + 1] * (q - j)
        slope = np.gradient(crest, axis=1) * w; lit = np.clip(0.62 + slope * 1.5, 0.35, 1.25)
        sh = (col[None, None] * (lit * (1.18 - 0.62 * t))[..., None]); m = np.clip((v - crest) * h / 1.5, 0, 1)[..., None]
        img = img * (1 - m) + sh * m
    img += (noise(w, h, 2.2, 5, 1)[..., None] - 0.5) * 0.02
    return img.clip(0, 1)


def status_bar(a, k, col="#ffffff", time="10:24"):
    """Clock, signal, WiFi, battery along the top of a phone screen; k = scale."""
    y = 62 * k
    a.text(time, 92 * k, y, 44 * k, col, "uisb")
    x = a.w - 92 * k
    a.rect(x - 58 * k, y - 15 * k, 54 * k, 30 * k, col, 0.9, r=9 * k, line=3.2 * k); a.rect(x - 1 * k, y - 6 * k, 5 * k, 12 * k, col, 0.9, r=2 * k); a.rect(x - 52 * k, y - 9 * k, 34 * k, 18 * k, col, r=4 * k)
    glyph(a, "wifi", x - 96 * k, y - 1 * k, 36 * k, col)
    for i in range(4):
        a.rect(x - 172 * k + i * 11 * k, y + 14 * k - (9 + 7 * i) * k, 7.5 * k, (9 + 7 * i) * k, col, r=2 * k)


@pic("phone_home", 1080, 2300)
def p_phone_home(a):
    a.put(dunes(a.w, a.h, sun=0))
    status_bar(a, 1.0)
    a.text("10:24", a.w / 2, 330, 235, "#ffffff", "uil", "center")
    a.text("Wednesday, 23 December", a.w / 2, 495, 50, "#ffffff", "uisb", "center", 0.95)
    # weather card
    a.rect(70, 590, a.w - 140, 200, "#ffffff", 0.17, r=56); a.rect(70, 590, a.w - 140, 200, "#ffffff", 0.25, r=56, line=2)
    a.circle(180, 680, 44, "#ffd548")
    for cx, cy, r in ((190, 712, 30), (225, 698, 38), (262, 716, 28)):
        a.circle(cx, cy, r, "#ffffff")
    a.text("29°", 330, 690, 100, "#ffffff", "uil"); a.text("Chennai", 520, 662, 46, "#ffffff", "uisb"); a.text("Partly cloudy", 520, 724, 38, "#ffffff", "ui", a=0.85)
    for i, (t, d) in enumerate((("11", "30°"), ("12", "31°"), ("1", "31°"))):
        a.text(t, 805 + i * 78, 660, 32, "#ffffff", "ui", "center", 0.8); a.text(d, 805 + i * 78, 722, 36, "#ffffff", "uisb", "center")
    rows = [[("photo", "Gallery"), ("pin", "Maps"), ("film", "Videos"), ("calendar", "Calendar")], [("music", "Music"), ("pay", "Wallet"), ("bag", "Shop"), ("clock", "Clock")],
            [("notes", "Notes"), ("bus", "Travel"), ("calc", "Calculator"), ("gear", "Settings")], [("heart", "Health"), ("weather", "Weather"), ("folder", "Files"), ("bars", "Recorder")]]
    for j, row in enumerate(rows):
        for i, (kd, lb) in enumerate(row):
            app_icon(a, kd, 165 + i * 250, 935 + j * 262, 168, lb)
    for i in range(3):
        a.circle(a.w / 2 + (i - 1) * 34, 1940, 8, "#ffffff", 1.0 if i == 0 else 0.45)
    a.rect(50, 1988, a.w - 100, 236, "#ffffff", 0.20, r=80); a.rect(50, 1988, a.w - 100, 236, "#ffffff", 0.22, r=80, line=2)
    for i, kd in enumerate(("phone", "chat", "globe", "camera")):
        app_icon(a, kd, 165 + i * 250, 2106, 168)
    a.rect(a.w / 2 - 170, 2262, 340, 11, "#ffffff", 0.95, r=6)
    a.circle(a.w / 2, 62, 27, "#050608"); a.circle(a.w / 2, 62, 11, "#141a2c"); a.circle(a.w / 2 - 5, 57, 4, "#4a5f9a")


@pic("phone_pay", 1080, 2300)
def p_phone_pay(a):
    a.rect(0, 0, a.w, a.h, "#f3f6f5")
    a.rect(0, 0, a.w, 1130, a.lin(0, 0, a.w, 1130, "#0a7f49", "#13a862", "#22c277"))
    a.circle(a.w * 0.94, 170, 330, "#ffffff", 0.06); a.circle(-40, 980, 420, "#ffffff", 0.05)
    status_bar(a, 1.0)
    glyph(a, "bolt", 392, 205, 62); a.text("MinnalPay", 442, 205, 60, "#ffffff", "uib")
    a.circle(a.w / 2, 520, 215, "#ffffff", 0.13); a.circle(a.w / 2, 520, 172, "#ffffff", 0.20)
    a.soft(lambda q: q.circle(a.w / 2, 520, 132, "#000000"), 16, 0, 12, 0.28)
    a.circle(a.w / 2, 520, 134, "#ffffff"); glyph(a, "tick", a.w / 2, 516, 176, "#12a35f")
    a.text("₹500 Paid", a.w / 2, 842, 150, "#ffffff", "uib", "center")
    a.text("Payment successful", a.w / 2, 962, 54, "#ffffff", "uisb", "center", 0.92)
    a.soft(lambda q: q.rect(60, 1062, a.w - 120, 800, "#000000", r=54), 22, 0, 14, 0.20)
    a.rect(60, 1062, a.w - 120, 800, "#ffffff", r=54)
    a.circle(180, 1196, 62, "#ff9f3d"); a.text("A", 180, 1196, 66, "#ffffff", "uib", "center")
    a.text("Paid to", 276, 1166, 40, "#6b7580"); a.text("Anbu Stores", 276, 1224, 58, "#1c2228", "uisb")
    a.rect(110, 1304, a.w - 220, 3, "#e6ebe9")
    for i, (l_, r_) in enumerate((("Date", "23 Dec 2026, 10:24 am"), ("From", "Nila Bank  •• 3456"), ("Transaction ID", "M7 4120 8856 3391"), ("Note", "Groceries"))):
        y = 1378 + i * 96
        a.text(l_, 116, y, 42, "#6b7580"); a.text(r_, a.w - 116, y, 42, "#1c2228", "uisb", "right")
    a.rect(110, 1734, a.w - 220, 90, "#e8f7ef", r=30); a.text("You earned 5 reward points", a.w / 2, 1779, 40, "#0c8a4e", "uisb", "center")
    a.rect(60, 1950, 462, 146, "#ffffff", r=73); a.rect(60, 1950, 462, 146, "#0f9455", r=73, line=5); a.text("Share", 291, 2023, 54, "#0f9455", "uisb", "center")
    a.rect(558, 1950, 462, 146, "#0f9455", r=73); a.text("Done", 789, 2023, 54, "#ffffff", "uisb", "center")
    a.rect(a.w / 2 - 170, 2262, 340, 11, "#1c2228", 0.85, r=6)
    a.circle(a.w / 2, 62, 27, "#050608"); a.circle(a.w / 2, 62, 11, "#141a2c"); a.circle(a.w / 2 - 5, 57, 4, "#4a5f9a")


# invented shopping app; the products are pictures of our own 3D objects (tex/tech_app_items.png: ten squares of 460 px in a row)
APP_H = 3560                            # height of the page that scrolls behind the bars
APP_ITEMS = ("helmet", "speaker", "camera", "lamp", "keyboard", "mixer", "book", "mouse", "gift", "bicycle")


@pic("app", 1080, APP_H)
def p_app(a):
    from PIL import Image
    strip = np.asarray(Image.open(tex("app_items")).convert("RGBA"), np.float32) / 255
    e = np.clip(np.minimum(np.arange(460), 459 - np.arange(460)) / 70, 0, 1); e = np.minimum.outer(e, e); e = np.tile(e * e * (3 - 2 * e), (1, len(APP_ITEMS)))
    dark = np.clip(1.6 - strip[..., 3] * 2, 0, 1); strip[..., 3] *= 1 - (1 - e) * dark          # soft shadows fade out before the edge of the picture
    item = lambda n: strip[:, 460 * APP_ITEMS.index(n):460 * (APP_ITEMS.index(n) + 1)]   # noqa: E731
    ink, grey, teal = "#1d2329", "#77818b", "#0c7d78"
    a.rect(0, 0, a.w, a.h, "#f1f3f4")
    # offer of the day
    y = 372; a.rect(44, y, a.w - 88, 470, a.lin(0, y, a.w, y + 470, "#0a5c63", "#0f8a80", "#3fb08d"), r=44)
    a.c.save(); a.path_rr(44, y, a.w - 88, 470, 44); a.c.clip(); a.circle(830, y + 250, 300, "#ffffff", 0.08); a.circle(830, y + 250, 215, "#ffffff", 0.08); a.put(item("camera"), 560, y - 6, w=480); a.c.restore()
    a.text("புத்தாண்டு சலுகை", 92, y + 92, 50, "#ffffff", "tamil"); a.text("40% off", 88, y + 192, 118, "#ffffff", "uib"); a.text("Cameras and lenses", 92, y + 286, 40, "#ffffff", "ui", a=0.92)
    a.rect(92, y + 340, 236, 84, "#ffb23e", r=42); a.text("Shop now", 210, y + 382, 38, "#33240a", "uisb", "center")
    for i in range(4):
        a.rect(a.w / 2 - 66 + i * 32 + (16 if i else 0), y + 496, 32 if i == 0 else 14, 14, teal if i == 0 else "#c3cace", r=7)
    # round shortcuts
    y = 1010
    for i, (n, t) in enumerate((("keyboard", "Computers"), ("mixer", "Kitchen"), ("lamp", "Home"), ("book", "Books"), ("bicycle", "Sports"))):
        x = 132 + i * 204; a.circle(x, y, 82, "#ffffff"); a.c.save(); a.c.new_path(); a.c.arc(x, y, 82, 0, TAU); a.c.clip(); a.put(item(n), x - 72, y - 72, w=144); a.c.restore()
        a.text(t, x, y + 122, 33, ink, "uisb", "center")
    a.text("Popular today", 48, 1226, 52, ink, "uib"); a.text("See all", a.w - 48, 1228, 38, teal, "uisb", "right")
    # product cards, two in a row
    goods = (("helmet", "Full face helmet", "2,499", "3,200", "4.6"), ("speaker", "Wooden speaker", "5,990", "7,500", "4.8"), ("lamp", "Bedside lamp", "1,150", "1,600", "4.4"), ("keyboard", "Keyboard, 75%", "3,299", "4,100", "4.7"),
             ("mixer", "Mixer grinder", "2,850", "3,900", "4.5"), ("mouse", "Wired mouse", "449", "699", "4.3"), ("gift", "Gift box set", "799", "999", "4.6"), ("book", "How Things Work", "350", "500", "4.9"))
    for i, (n, t, now, was, star) in enumerate(goods):
        w, h = 478, 548; x, y = 44 + (i % 2) * (w + 36), 1284 + (i // 2) * (h + 34)
        a.soft(lambda q: q.rect(x, y, w, h, "#000000", r=36), 12, 0, 6, 0.10); a.rect(x, y, w, h, "#ffffff", r=36)
        a.rect(x + 14, y + 14, w - 28, 316, a.lin(0, y, 0, y + 330, "#eceff1", "#f8f9fa"), r=26); a.c.save(); a.path_rr(x + 14, y + 14, w - 28, 316, 26); a.c.clip(); a.put(item(n), x + w / 2 - 155, y + 16, w=310); a.c.restore()
        a.circle(x + w - 58, y + 58, 32, "#ffffff"); glyph(a, "heart", x + w - 58, y + 60, 36, "#e8506a" if i in (1, 4) else "#c4cbd1")
        a.text(t, x + 28, y + 372, 38, ink, "uisb"); a.rect(x + 28, y + 404, 84, 40, "#e3f3ef", r=12); a.text(star, x + 40, y + 424, 28, teal, "uib"); a.poly([(x + 96 + (12 if k % 2 == 0 else 5.2) * math.sin(TAU * k / 10), y + 425 - (12 if k % 2 == 0 else 5.2) * math.cos(TAU * k / 10)) for k in range(10)], teal)
        a.text("₹" + now, x + 26, y + 496, 52, ink, "uib"); wd = a.tw("₹" + now, 52, "uib"); a.text("₹" + was, x + 40 + wd, y + 500, 32, "#9aa3ab"); wo = a.tw("₹" + was, 32); a.rect(x + 40 + wd, y + 499, wo, 2.5, "#9aa3ab")
        a.circle(x + w - 60, y + 486, 38, teal); a.rect(x + w - 76, y + 483, 32, 6, "#ffffff", r=3); a.rect(x + w - 63, y + 470, 6, 32, "#ffffff", r=3)


@pic("app_bar", 1080, 2300)
def p_app_bar(a):
    """Fixed bars of the shopping app: name and search field above, menu below; see-through in between."""
    ink, grey, teal = "#1d2329", "#77818b", "#0c7d78"
    a.soft(lambda q: q.rect(0, 0, a.w, 336, "#000000"), 9, 0, 5, 0.12); a.rect(0, 0, a.w, 336, "#ffffff"); status_bar(a, 1.0, ink)
    a.circle(a.w / 2, 62, 27, "#050608"); a.circle(a.w / 2, 62, 11, "#141a2c"); a.circle(a.w / 2 - 5, 57, 4, "#4a5f9a")
    a.rect(48, 126, 70, 70, teal, r=20); glyph(a, "bag", 83, 158, 46); a.text("Angadi", 138, 162, 62, ink, "uib")
    glyph(a, "pin", 742, 160, 38, teal); a.text("Madurai", 772, 162, 38, ink, "uisb"); a.circle(988, 160, 42, "#ffd9a6"); glyph(a, "person", 988, 162, 48, "#a5642a")
    a.rect(44, 224, a.w - 88, 88, "#eef1f2", r=44); a.circle(100, 264, 17, grey, line=6); a.poly([(113, 278), (125, 291)], grey, line=7, close=False); a.text("Search for anything", 150, 268, 38, grey)
    y = 2076; a.soft(lambda q: q.rect(0, y, a.w, 260, "#000000"), 9, 0, -5, 0.12); a.rect(0, y, a.w, 224, "#ffffff")
    for i, t in enumerate(("Home", "Offers", "Cart", "Account")):
        x = 135 + i * 270; q = teal if i == 0 else grey
        if i == 0:
            a.poly([(x - 34, y + 62), (x, y + 32), (x + 34, y + 62)], q, line=9, close=False); a.rect(x - 24, y + 62, 48, 36, q, r=6)
        elif i == 1:
            c = a.c; c.save(); c.translate(x, y + 66); c.rotate(-0.7); a.rect(-34, -22, 68, 44, q, r=10); a.circle(20, 0, 7, "#ffffff"); c.restore()
        elif i == 2:
            glyph(a, "bag", x, y + 66, 72, q); a.circle(x + 32, y + 40, 21, "#ff8a1f"); a.text("2", x + 32, y + 40, 28, "#ffffff", "uib", "center")
        else:
            glyph(a, "person", x, y + 62, 72, q)
        a.text(t, x, y + 132, 31, q, "uisb", "center")
    a.rect(a.w / 2 - 170, 2262, 340, 11, ink, 0.85, r=6)


# ------------------------------------------------------------------ computer screens
CODE = '''import numpy as np
from sensors import Camera, Wheel

RATE = 50          # readings per second

class Robot:
    """Follows a line on the floor."""

    def __init__(self, camera, wheels):
        self.camera = camera
        self.left, self.right = wheels
        self.speed = 0.35
        self.error = 0.0

    def look(self):
        img = self.camera.read(gray=True)
        row = img[-40:].mean(axis=0)
        x = np.argmin(row) / row.size
        return 2 * x - 1

    def step(self):
        e = self.look()
        turn = 0.8 * e + 0.3 * (e - self.error)
        self.left.set(self.speed + turn)
        self.right.set(self.speed - turn)
        self.error = e

    def stop(self):
        for w in (self.left, self.right):
            w.set(0)

if __name__ == "__main__":
    bot = Robot(Camera(0), (Wheel(1), Wheel(2)))
    while bot.camera.on:
        bot.step()
    bot.stop()
    print("done")
'''


def code_lines(a, src, x, y, size, lead, maxw=1e9, first=1, num="#5b6472"):
    """Program text with editor colours."""
    pat = re.compile(r'(#.*$)|("""[\s\S]*?"""|"[^"]*")|\b(import|from|class|def|return|for|in|while|if|as|not|None|True|False)\b|\b(self|np)\b|\b(\d+\.?\d*)\b|\b(\w+)(?=\()|(\w+|\s+|[^\w\s])')
    cols = ("#6f8f6a", "#e6a06e", "#c98be8", "#6cb6ff", "#b9dd98", "#f0d98a", "#d8dee9")
    for i, ln in enumerate(src.split("\n")):
        yy = y + i * lead; a.text(str(first + i), x + size * 1.6, yy, size, num, "mono", "right"); xx = x + size * 2.6
        for m in pat.finditer(ln):
            t = m.group(0); k = next(j for j, g in enumerate(m.groups()) if g is not None)
            if t.strip():
                a.text(t, xx, yy, size, cols[k], "mono")
            xx += a.tw("0", size, "mono") * len(t)


def window(a, x, y, w, h, title, body="#ffffff", bar="#f2f4f7", ink="#3a424d", r=16):
    a.soft(lambda q: q.rect(x, y, w, h, "#000000", r=r), 22, 0, 16, 0.45)
    a.rect(x, y, w, h, body, r=r); a.c.save(); a.path_rr(x, y, w, h, r); a.c.clip(); a.rect(x, y, w, 44, bar); a.c.restore()
    for i, q in enumerate(("#f0625a", "#f3bd4f", "#5fc454")):
        a.circle(x + 26 + i * 25, y + 22, 7.5, q)
    a.text(title, x + w / 2, y + 22, 19, ink, "uisb", "center")


def line_chart(a, x, y, w, h, vals, col, fill=True, width=4, grid="#e4e9ef", dots=True):
    lo, hi = 0, max(vals) * 1.12
    for i in range(5):
        a.rect(x, y + h * i / 4 - 0.75, w, 1.5, grid)
    pts = [(x + w * i / (len(vals) - 1), y + h - h * (v - lo) / (hi - lo)) for i, v in enumerate(vals)]
    if fill:
        a.c.new_path(); a.c.move_to(x, y + h)
        for p in pts:
            a.c.line_to(*p)
        a.c.line_to(x + w, y + h); a.c.close_path(); a.done(a.lin(0, y, 0, y + h, (col, 0.32), (col, 0.02)))
    a.poly(pts, col, line=width, close=False)
    if dots:
        a.circle(*pts[-1], width * 2.0, "#ffffff"); a.circle(*pts[-1], width * 1.4, col)


def dashboard(a, x, y, w, h):
    """Clean statistics page inside a window."""
    a.rect(x, y, 74, h, "#1d2636")
    for i, kd in enumerate(("bolt", "globe", "folder", "person", "gear")):
        if i == 1:
            a.rect(x + 12, y + 20 + i * 72, 50, 50, "#2f6bff", r=13)
        glyph(a, kd, x + 37, y + 45 + i * 72, 26, "#ffffff" if i < 2 else "#8e9bb0")
    x0 = x + 74; a.rect(x0, y, w - 74, h, "#f6f8fb")
    x1, w1 = x0 + 26, w - 74 - 52
    a.text("Overview", x1, y + 40, 30, "#1b2431", "uib"); a.rect(x1 + w1 - 150, y + 22, 150, 38, "#ffffff", r=10); a.text("This week", x1 + w1 - 75, y + 41, 18, "#4c5768", "uisb", "center")
    cw = (w1 - 36) / 3
    for i, (t, v, d, q) in enumerate((("Visitors", "48,215", "+12.4%", "#16a36c"), ("Orders", "1,932", "+6.1%", "#16a36c"), ("Returns", "2.3%", "-0.8%", "#e0503f"))):
        cx = x1 + i * (cw + 18); a.rect(cx, y + 80, cw, 112, "#ffffff", r=14); a.text(t, cx + 18, y + 106, 17, "#6e7a8a", "uisb"); a.text(v, cx + 18, y + 144, 34, "#1b2431", "uib"); a.text(d, cx + 18, y + 174, 16, q, "uisb")
    hh = (h - 212 - 44) * 0.56
    a.rect(x1, y + 212, w1, hh, "#ffffff", r=14); a.text("Traffic", x1 + 20, y + 238, 19, "#1b2431", "uib")
    r = random.Random(4); v, vals = 40.0, []
    for i in range(34):
        v += r.uniform(-7, 9) + (0.6 if i > 10 else 0); v = max(18, v); vals.append(v)
    line_chart(a, x1 + 24, y + 264, w1 - 48, hh - 82, vals, "#2f6bff")
    for i, d in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")):
        a.text(d, x1 + 24 + (w1 - 48) * (i + 0.5) / 7, y + 212 + hh - 18, 14, "#8b96a5", "uisb", "center")
    yb = y + 212 + hh + 18; hb = h - (yb - y) - 26; wb = (w1 - 18) * 0.60
    a.rect(x1, yb, wb, hb, "#ffffff", r=14); a.text("Sales", x1 + 20, yb + 25, 19, "#1b2431", "uib")
    for i in range(12):
        q = (0.35 + 0.65 * abs(math.sin(i * 0.9 + 0.5))) * (hb - 74); bx = x1 + 24 + i * (wb - 48) / 12
        a.rect(bx, yb + hb - 18 - q, (wb - 48) / 12 * 0.58, q, "#2f6bff" if i != 8 else "#f08a2c", r=4)
    xd = x1 + wb + 18; wd = w1 - wb - 18; a.rect(xd, yb, wd, hb, "#ffffff", r=14); rr = min(wd, hb) * 0.30; cx, cy = xd + wd * 0.5, yb + hb * 0.54
    a0 = -90
    for f, q in ((0.46, "#2f6bff"), (0.28, "#25b7a0"), (0.16, "#f08a2c"), (0.10, "#d9dfe8")):
        a.arc(cx, cy, rr, a0 + 2, a0 + 360 * f - 2, q, rr * 0.42, butt=True); a0 += 360 * f
    a.text("46%", cx, cy, rr * 0.55, "#1b2431", "uib", "center"); a.text("Source", xd + 20, yb + 25, 19, "#1b2431", "uib")


def taskbar(a, h=62, dark=True):
    y = a.h - h; a.rect(0, y, a.w, h, "#11151d" if dark else "#f4f6f9", 0.78); a.rect(0, y, a.w, 1.5, "#ffffff", 0.14)
    kinds = ("globe", "folder", "mail", "calendar", "music", "photo", "chat", "gear", "notes"); s = h * 0.62
    for i, kd in enumerate(kinds):
        app_icon(a, kd, a.w / 2 + (i - (len(kinds) - 1) / 2) * s * 1.42, y + h / 2, s)
    a.text("10:24", a.w - 28, y + h * 0.33, h * 0.27, "#ffffff", "uisb", "right"); a.text("23-12-2026", a.w - 28, y + h * 0.69, h * 0.24, "#ffffff", "ui", "right", 0.9)
    glyph(a, "wifi", a.w - 150, y + h * 0.5, h * 0.32)


@pic("laptop", 1920, 1200)
def p_laptop(a):
    a.put(dunes(a.w, a.h, 11, ("#071a33", "#123f63", "#2f7f93", "#9fd0c4"), ("#3f9a97", "#1d6274", "#123f58", "#0a2138"), 5, 0.36))
    window(a, 56, 54, 860, 1000, "robot.py", "#1b2029", "#262c37", "#aab4c3")
    a.rect(56, 98, 860, 40, "#20262f"); a.rect(66, 98, 160, 40, "#1b2029"); a.text("robot.py", 90, 118, 18, "#d8dee9", "ui"); a.text("sensors.py", 250, 118, 18, "#7d8796", "ui")
    code_lines(a, CODE, 62, 166, 21, 25.2)
    window(a, 960, 110, 904, 900, "Dashboard"); a.c.save(); a.path_rr(960, 110, 904, 900, 16); a.c.clip(); dashboard(a, 960, 154, 904, 856); a.c.restore()
    taskbar(a, 74)


def mountains(w, h, seed=2):
    """Photo-like landscape: layers of ridges in morning haze."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); u, v = x / w, y / h
    st = np.array([rgb(q) for q in ("#2b5f9e", "#6fa6d0", "#e8c9a6", "#f3b983")], np.float32); p = np.clip(v / 0.60, 0, 0.9999) * 3; i = p.astype(int); f = (p - i)[..., None]
    img = st[i] * (1 - f) + st[i + 1] * f
    cl = noise(w, h, 340, 9, 6); band = np.clip((cl - 0.50) * 4.0, 0, 1) * np.clip(1 - v / 0.52, 0, 1) * 0.8
    img = img * (1 - band[..., None]) + np.array([1.0, 0.93, 0.87]) * band[..., None]
    r = np.random.default_rng(seed)
    n = 6; far, near = np.array(rgb("#c9a998"), np.float32), np.array(rgb("#0e2026"), np.float32)
    for k in range(n):
        q = k / (n - 1); xs = np.arange(w) / w; hgt = np.zeros(w); amp = 1.0
        for o in range(9):
            fr = (1.6 + k * 0.5) * 2 ** o; ph, g = r.uniform(0, 1), r.uniform(-1, 1, int(fr) + 4)
            t = xs * fr + ph; j = t.astype(int); s = t - j; s = s * s * (3 - 2 * s) if o < 2 else s; hgt += amp * (g[j] * (1 - s) + g[j + 1] * s); amp *= 0.52
        crest = 0.46 + 0.42 * q ** 1.1 - (0.115 - 0.03 * q) * hgt
        m = np.clip((v - crest[None]) * h / 1.4, 0, 1)
        rock = noise(w, h, 60 - 6 * k, 20 + k, 5); lightf = 0.86 + 0.50 * (rock - 0.5) * (0.4 + q) + 0.22 * np.gradient(crest)[None] * w * 0.12
        col = (far * (1 - q) ** 1.2 + near * (1 - (1 - q) ** 1.2)) * np.clip(lightf, 0.5, 1.4)[..., None]
        haze = np.clip((v - crest[None]) / 0.20, 0, 1) * (1 - q) * 0.55
        col = col * (1 - haze[..., None]) + np.array(rgb("#efcdb0")) * haze[..., None]
        img = img * (1 - m[..., None]) + col * m[..., None]
    return img.clip(0, 1)


@pic("monitor", 1920, 1080)
def p_monitor(a):
    a.put(mountains(a.w, a.h))
    window(a, 1010, 84, 830, 830, "Dashboard"); a.c.save(); a.path_rr(1010, 84, 830, 830, 16); a.c.clip(); dashboard(a, 1010, 128, 830, 786); a.c.restore()
    for i, (kd, lb) in enumerate((("folder", "Projects"), ("photo", "Photos"), ("music", "Music"), ("film", "Videos"))):
        app_icon(a, kd, 104, 112 + i * 158, 88, lb)
    taskbar(a, 66)


def legends(a, keys, u, colours, ink, small, style="uisb", pos="centre"):
    """Key legends: one cell of u x u pixels for every key unit."""
    a.rect(0, 0, a.w, a.h, "#0b0c0e")
    for t, x, y, w, h in keys:
        x0, y0, w0, h0 = x * u, y * u, w * u, h * u; cx, cy = x0 + w0 / 2, y0 + h0 / 2
        kind = "accent" if t in ("Esc", "Enter") else "mod" if len(t) > 1 and "|" not in t and not (t[0] == "F" and t[1:].isdigit()) or t in "<>^v" else "alpha"
        a.rect(x0, y0, w0, h0, colours[kind]); q = ink[kind]
        if t in ("<", ">", "^", "v"):
            r = {"<": 180, ">": 0, "^": 270, "v": 90}[t]; a.c.save(); a.c.translate(cx, cy); a.c.rotate(math.radians(r)); k = u * 0.10
            a.poly([(-k * 0.6, -k), (k, 0), (-k * 0.6, k)], q); a.c.restore()
        elif t == "PWR":
            a.arc(cx, cy, u * 0.13, -50, 230, q, u * 0.035); a.poly([(cx, cy - u * 0.19), (cx, cy - u * 0.05)], q, line=u * 0.035, close=False)
        elif t == "Win":
            for i in (0, 1):
                for j in (0, 1):
                    a.rect(cx - u * 0.115 + i * u * 0.125, cy - u * 0.115 + j * u * 0.125, u * 0.105, u * 0.105, q, r=u * 0.012)
        elif "|" in t:
            up, lo = ("|", "\\") if t.startswith("||") else t.split("|")
            if pos == "left":
                a.text(up, cx - u * 0.15, cy - u * 0.155, u * 0.27, q, style, "center"); a.text(lo, cx - u * 0.15, cy + u * 0.155, u * 0.27, q, style, "center")
            else:
                a.text(up, cx, cy - u * 0.17, u * 0.26, q, style, "center"); a.text(lo, cx, cy + u * 0.17, u * 0.26, q, style, "center")
        elif len(t) == 1:
            if pos == "left":
                a.text(t, cx - u * 0.13, cy - u * 0.12, u * 0.40, q, style, "center")
            else:
                a.text(t, cx, cy, u * 0.40, q, style, "center")
        elif pos == "left":
            a.text(t, x0 + u * 0.24, cy - u * 0.12, u * small, q, style, maxw=w0 - u * 0.44)
        else:
            left = x < 3; a.text(t, cx if w < 1.2 else x0 + u * 0.16 if left else x0 + w0 - u * 0.16, cy + (0 if w < 1.2 else u * 0.22), u * small, q, style, "center" if w < 1.2 else "left" if left else "right")


@pic("keys_laptop", 1856, 768)
def p_keys_laptop(a):
    legends(a, laptop_keys(), 128, dict(alpha="#17181b", mod="#17181b", accent="#17181b"), dict(alpha="#dfe5ee", mod="#dfe5ee", accent="#dfe5ee"), 0.19)


@pic("keys_desk", 2080, 800)
def p_keys_desk(a):
    legends(a, desk_keys(), 128, dict(alpha="#d8d4ca", mod="#4b5563", accent="#cf5f27"), dict(alpha="#2b3038", mod="#e6e8ea", accent="#fff3e8"), 0.215, "uisb", "left")


if __name__ == "__main__":
    draw_pictures(sys.argv[1:])
    raise SystemExit


# =====================================================================================================================
# 2. MODELS (Blender)
# =====================================================================================================================
import bpy  # noqa: E402

import kit as K  # noqa: E402
from kit import D, Euler, Matrix, Vector  # noqa: E402, F401
from props_registry import prop  # noqa: E402

UP = (math.pi / 2, 0, 0)     # stands a flat thing (x right, y up, facing +z) up, so that it faces the camera
R = math.radians


# ------------------------------------------------------------------ helpers
def tmat(name, col=None, data=None, rough=0.4, metal=0.0, coat=0.0, coat_rough=0.05, emis=0.0, bump=0.0, alpha=False, wear=0.0,
         rgb=(0.8, 0.8, 0.8), spec=0.5, sat=1.0, val=1.0, tile=False):
    """Material with a printed picture. data = second picture of measurements: red = bare metal, green = height, blue = roughness."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, rgb, metal, rough, coat, coat_rough, wear=wear, spec=spec)
    nt = m.node_tree; b = nt.nodes["Principled BSDF"].inputs; new, link = nt.nodes.new, nt.links.new

    def image(path, plain):
        t = new("ShaderNodeTexImage"); t.interpolation = "Cubic" if plain else "Linear"; t.extension = "REPEAT" if tile else "EXTEND"
        t.image = D.images.load(path, check_existing=True) if isinstance(path, str) else K.to_image(name, path)
        if not plain:
            t.image.colorspace_settings.name = "Non-Color"
        return t
    if col is not None:
        t = image(col, True); out = t.outputs[0]
        if sat != 1 or val != 1:
            h = new("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = sat; h.inputs["Value"].default_value = val
            link(out, h.inputs["Color"]); out = h.outputs[0]
        if emis:
            b["Base Color"].default_value = (0.002, 0.002, 0.003, 1); link(out, b["Emission Color"]); b["Emission Strength"].default_value = emis
        else:
            link(out, b["Base Color"])
        if alpha:
            link(t.outputs[1], b["Alpha"])
    if data is not None:
        t = image(data, False); sp = new("ShaderNodeSeparateColor"); link(t.outputs[0], sp.inputs[0])
        link(sp.outputs[0], b["Metallic"]); link(sp.outputs[2], b["Roughness"])
        if bump:
            bp = new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump; bp.inputs["Distance"].default_value = 0.004
            link(sp.outputs[1], bp.inputs["Height"]); link(bp.outputs[0], b["Normal"])
    return m


def face(w, h, m, loc=(0, 0, 0), rot=(0, 0, 0), r=0.0, parent=None, uv=(0, 0, 1, 1), n=8):
    """Flat picture with rounded corners, facing +z. uv = which part of the picture (x0, y0, x1, y1), y counted from the bottom."""
    pts = K.rrect_pts(w, h, r, n) if r else [(w / 2, h / 2), (-w / 2, h / 2), (-w / 2, -h / 2), (w / 2, -h / 2)]
    return flat(pts, m, loc, rot, parent, (-w / 2, -h / 2, w / 2, h / 2), uv)


def flat(pts, m, loc=(0, 0, 0), rot=(0, 0, 0), parent=None, box=None, uv=(0, 0, 1, 1)):
    """Flat outline facing +z; the picture covers the rectangle box (x0, y0, x1, y1)."""
    me = D.meshes.new("face"); me.from_pydata([(x, y, 0) for x, y in pts], [], [tuple(range(len(pts)))])
    if sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1])) < 0:
        me.flip_normals()
    x0, y0, x1, y1 = box or (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
    lay = me.uv_layers.new(name="uv")
    for lp in me.loops:
        x, y = pts[lp.vertex_index]
        lay.data[lp.index].uv = (uv[0] + (x - x0) / (x1 - x0) * (uv[2] - uv[0]), uv[1] + (y - y0) / (y1 - y0) * (uv[3] - uv[1]))
    me.update()
    o = D.objects.new("face", me); K.link(o, parent); o.location = loc; o.rotation_euler = rot
    if m:
        me.materials.append(m)
    return o


def boxes(items, m, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), bevel=0.0):
    """Many plain boxes in one mesh: items = [(x, y, z, sx, sy, sz), ...] (centres and sizes)."""
    it = np.asarray(items, np.float64).reshape(-1, 6); n = len(it)
    s = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]) / 2
    v = (it[:, None, :3] + s[None] * it[:, None, 3:]).reshape(-1, 3)
    f = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    f = (f[None] + 8 * np.arange(n)[:, None, None]).reshape(-1, 4)
    return raw_mesh(v, f, m, parent, loc, rot, bevel=bevel)


def raw_mesh(v, f, m, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), smooth=0, bevel=0.0, seg=2):
    """Mesh straight from numpy arrays of quads (fast for big meshes)."""
    me = D.meshes.new("raw"); v = np.asarray(v, np.float32); f = np.asarray(f, np.int32); n = len(f); k = f.shape[1]
    me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel()); me.loops.add(n * k); me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(n); me.polygons.foreach_set("loop_start", np.arange(0, n * k, k, dtype=np.int32)); me.update(calc_edges=True); me.validate()
    o = D.objects.new("raw", me); K.link(o, parent); o.location = loc; o.rotation_euler = rot
    return K._finish(o, m, smooth, bevel, seg)


def group(parent=None, loc=(0, 0, 0), rot=(0, 0, 0), scale=1.0):
    g = K.empty(loc, parent); g.rotation_euler = rot; g.scale = (scale,) * 3
    return g


def clone(objs, loc, rot=(0, 0, 0), parent=None):
    """The same parts again (shared meshes) in a new group."""
    g = group(parent, loc, rot)
    for o in objs:
        n = o.copy(); K.link(n, g)
    return g


def screw(r, loc=(0, 0, 0), rot=(0, 0, 0), m=None, parent=None, kind="cross"):
    """Pan-head screw facing +z, its rim on z = 0."""
    m = m or K.steel(); g = group(parent, loc, rot)
    K.lathe([(0.0, r * 0.52), (r * 0.45, r * 0.50), (r * 0.78, r * 0.40), (r * 0.96, r * 0.20), (r, 0.0)], m=m, seg=32, parent=g, smooth=70)
    dk = K.mat("screwhole", (0.01, 0.01, 0.012), 0.6, 0.5)
    if kind == "cross":
        for a in (0.4, 0.4 + math.pi / 2):
            K.box(r * 1.15, r * 0.24, r * 0.05, (0, 0, r * 0.505), dk, 0, rot=(0, 0, a), parent=g)
    else:
        K.cyl(r * 0.42, r * 0.05, (0, 0, r * 0.505), dk, verts=6, bevel=0, parent=g)
    return g


def dots_png(nx, ny, r, w=1024, stagger=True, rgb=(0.012, 0.012, 0.014)):
    """Picture of small round holes with see-through background (speaker grilles, vents)."""
    h = int(w * ny / nx); y, x = np.mgrid[0:h, 0:w].astype(np.float32); c = w / nx; row = np.floor(y / c)
    u = (x / c + (0.5 * (row % 2) if stagger else 0)) % 1 - 0.5; v = (y / c) % 1 - 0.5
    a = np.clip((r - np.hypot(u, v)) * c / 1.2 + 0.5, 0, 1)
    return np.dstack([np.full_like(a, rgb[0]), np.full_like(a, rgb[1]), np.full_like(a, rgb[2]), a])


# ------------------------------------------------------------------ phones
def phone_model(screen, power=1.5, back=(0.045, 0.060, 0.085), parent=None):
    """Smartphone 2.02 long, lying on its back: screen up (+z), top edge towards +y. The camera bump is on its right."""
    W, H, T, Rr = 0.985, 2.02, 0.112, 0.168
    g = group(parent)
    ti = K.mat("titan", (0.43, 0.42, 0.41), 1, 0.30, aniso=0.3, wear=0.05)
    K.rbox(W, H, T - 0.012, Rr, (0, 0, 0), ti, 0.026, parent=g, n=16)
    K.rbox(W - 0.020, H - 0.020, 0.012, Rr - 0.010, (0, 0, T / 2 - 0.004), K.black_glass(), 0.0058, parent=g, n=16)
    face(W - 0.068, H - 0.068, tmat("scr_" + screen, tex(screen), rough=0.07, emis=power, coat=0.6, coat_rough=0.02), (0, 0, T / 2 + 0.0024), r=Rr - 0.034, parent=g, n=16)
    K.rbox(0.20, 0.010, 0.002, 0.005, (0, H / 2 - 0.018, T / 2 + 0.0022), K.mat("slit", (0.03, 0.03, 0.035), 0.3, 0.6), 0, parent=g)
    bk = K.mat("phoneback", back, 0.35, 0.28, coat=0.5, coat_rough=0.12)
    K.rbox(W - 0.020, H - 0.020, 0.012, Rr - 0.010, (0, 0, -T / 2 + 0.004), bk, 0.0058, parent=g, n=16)
    # buttons, antenna gaps
    for y, ln in ((0.34, 0.24), (0.68, 0.16), (0.48 + 0.02, 0.0)):
        if ln:
            K.box(0.020, ln, 0.046, (W / 2 + 0.002, y, 0), ti, 0.008, parent=g)
    gap = K.mat("antenna", (0.20, 0.20, 0.20), 0, 0.45)
    for s in (-1, 1):
        for q in (-1, 1):
            K.box(0.003, 0.013, T - 0.060, (s * (W / 2 - 0.0008), q * (H / 2 - 0.235), 0), gap, 0, parent=g)
            K.box(0.013, 0.003, T - 0.060, (q * (W / 2 - 0.235), s * (H / 2 - 0.0008), 0), gap, 0, parent=g)
    # camera island on the back
    ix, iy, zb = W / 2 - 0.275, H / 2 - 0.285, -T / 2
    K.rbox(0.47, 0.47, 0.030, 0.125, (ix, iy, zb - 0.012), bk, 0.012, parent=g)
    for x, y in ((-0.105, 0.105), (-0.105, -0.105), (0.105, 0.0)):
        K.cyl(0.092, 0.050, (ix + x, iy + y, zb - 0.045), ti, bevel=0.010, parent=g); K.cyl(0.076, 0.004, (ix + x, iy + y, zb - 0.0705), K.black_glass(), bevel=0.001, parent=g)
    K.cyl(0.026, 0.006, (ix + 0.12, iy + 0.145, zb - 0.029), K.mat("flash", (0.95, 0.86, 0.62), 0, 0.3, coat=1), bevel=0.002, parent=g)
    # charging socket and speaker holes on the lower edge
    K.rbox(0.120, 0.034, 0.010, 0.017, (0, -H / 2 + 0.002, 0), K.mat("hole", (0.01, 0.01, 0.012), 0.2, 0.5), 0, (math.pi / 2, 0, 0), g)
    for s in (-1, 1):
        for i in range(5):
            K.cyl(0.0105, 0.010, (s * (0.17 + 0.036 * i), -H / 2 + 0.002, 0), K.mat("hole", (0.01, 0.01, 0.012), 0.2, 0.5), "Y", 0, 20, parent=g)
    return g


@prop("phone", swing=20, yaw=-27, tags="smartphone with home screen, metal frame", cam=dict(height=1.55))
def phone():
    phone_model("phone_home").rotation_euler = (R(83), 0, 0)


@prop("phone_pay", swing=18, yaw=-22, tags="smartphone, payment successful, 500 rupees paid", cam=dict(height=1.55))
def phone_pay():
    phone_model("phone_pay", 1.25).rotation_euler = (R(83), 0, 0)


@prop("app", swing=9, yaw=-24, tags="phone on a table with a shopping app open, page scrolling", cam=dict(dist=3.6, height=5.4, look=(0, 0, 0), fstop=1.6, focus=(0, -0.25, 0.1)), fit=0.96)
def app():
    p = phone_model("app", 1.18); p.location = (0, 0, 0)
    D.objects["key"].visible_glossy = D.objects["top"].visible_glossy = False       # no white patches over the page
    for n in ("rimL", "rimR"):                             # broad and weak, and no single very bright dots: else the thin metal edge gets a broken white line
        D.objects[n].data.energy *= 0.3; D.objects[n].data.size = 2.4
    bpy.context.scene.cycles.sample_clamp_direct = 1.5; bpy.context.scene.cycles.sample_clamp_indirect = 1.5
    # the page slides under the two fixed bars
    H = 2300; m = K.MATS["scr_app"]; nt = m.node_tree; t = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
    uv, mp = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeMapping"); nt.links.new(uv.outputs["UV"], mp.inputs[0]); nt.links.new(mp.outputs[0], t.inputs[0])
    mp.inputs["Scale"].default_value = (1, H / APP_H, 1)
    W_, H_ = 0.985 - 0.068, 2.02 - 0.068
    face(W_, H_, tmat("scr_app_bar", tex("app_bar"), rough=0.07, emis=1.18, alpha=True), (0, 0, 0.056 + 0.0032), r=0.134, parent=p, n=16)

    def anim(u):
        q = min(1, max(0, (u - 0.12) / 0.70)); q = q * q * (3 - 2 * q)
        top = 0 + 860 * q                                      # pixels scrolled
        mp.inputs["Location"].default_value[1] = 1 - (H + top) / APP_H
    return anim


# ------------------------------------------------------------------ computers
def key_mesh(w, h, rings, n=4, back=0.0):
    """One key: rings = [(inset, height, corner radius)] from the lower edge to the middle of the top."""
    vs, fs = [], []; m = 4 * (n + 1); top = rings[-1][1]
    for ins, z, r in rings:
        vs += [(x, y + back * z / top, z) for x, y in K.rrect_pts(w - 2 * ins, h - 2 * ins, r, n)]
    for a in range(len(rings) - 1):
        for k in range(m):
            fs.append((a * m + k, a * m + (k + 1) % m, (a + 1) * m + (k + 1) % m, (a + 1) * m + k))
    fs.append(tuple((len(rings) - 1) * m + k for k in range(m)))
    return vs, fs


def key_set(keys, u, rings, m, wu, hu, parent=None, z=0.0, join=False, back=0.0, gap=0.045):
    """All keys of a keyboard; legends come from a picture laid over the whole keyboard (wu x hu key units, centred on 0, 0)."""
    out, V, F, UV = [], [], [], []

    def make(vs, fs, uv, loc):
        me = D.meshes.new("keys"); me.from_pydata(vs, [], fs); lay = me.uv_layers.new(name="uv")
        for lp in me.loops:
            lay.data[lp.index].uv = uv[lp.vertex_index]
        o = D.objects.new("keys", me); K.link(o, parent); o.location = loc; out.append(o)
        K._finish(o, m, 50)
    for t, x, y, w, h in keys:
        cx, cy = (x + w / 2 - wu / 2) * u, (hu / 2 - y - h / 2) * u
        vs, fs = key_mesh((w - gap) * u, (h - gap) * u, rings, back=back)
        uv = [((vx + cx) / (wu * u) + 0.5, (vy - back * vz / rings[-1][1] + cy) / (hu * u) + 0.5) for vx, vy, vz in vs]
        if join:
            b = len(V); V += [(vx + cx, vy + cy, vz) for vx, vy, vz in vs]; F += [tuple(i + b for i in f) for f in fs]; UV += uv
        else:
            make(vs, fs, uv, (cx, cy, z))
    if join:
        make(V, F, UV, (0, 0, z))
    return out


def screen_glass(w, h, m_pic, parent, z, r=0.02, border=(0.03, 0.03, 0.03, 0.03), edge_r=0.05):
    """Black glass with a lit picture; border = left, right, top, bottom."""
    face(w, h, K.black_glass(), (0, 0, z), r=edge_r, parent=parent)
    l_, rr, t, b = border
    face(w - l_ - rr, h - t - b, m_pic, ((l_ - rr) / 2, (b - t) / 2, z + 0.0006), r=r, parent=parent)


@prop("screen", swing=18, yaw=-28, tags="open laptop with lit screen", cam=dict(dist=9, height=3.6, look=(0, 0, 0.6)), fit=0.94)
def laptop():
    W, DP, T = 2.0, 1.40, 0.060
    alu = K.mat("spacealu", (0.50, 0.51, 0.53), 1, 0.37, bump=(420, 0.05), wear=0.018)
    base = K.rbox(W, DP, T, 0.085, (0, 0, 0.014 + T / 2), alu, 0.014, n=10); top = 0.014 + T
    u = 0.1205; kw, kh = 14.5 * u, 6 * u; ky = 0.235
    K.cut(base, K.rbox(kw + 0.022, kh + 0.022, 0.030, 0.022, (0, ky, top), None, 0, n=4))
    face(kw + 0.022, kh + 0.022, K.mat("keywell", (0.012, 0.012, 0.014), 0, 0.6), (0, ky, top - 0.0145))
    g = group(None, (0, ky, top - 0.0145))
    key_set(laptop_keys(), u, [(0.0, 0.0, 0.012), (0.0, 0.0125, 0.012), (0.0022, 0.0150, 0.011), (0.012, 0.0146, 0.009)],
            tmat("laptopkeys", tex("keys_laptop"), rough=0.46, wear=0.06), 14.5, 6, g, join=True, gap=0.10)
    face(0.90, 0.50, K.mat("groove", (0.03, 0.03, 0.032), 0.4, 0.5), (0, -0.405, top + 0.0003), r=0.030)
    face(0.892, 0.492, K.mat("padalu", (0.52, 0.53, 0.55), 1, 0.31, wear=0.018), (0, -0.405, top + 0.0009), r=0.027)
    grille = tmat("grille", dots_png(7, 56, 0.24, 224), rough=0.7, alpha=True)
    for s in (-1, 1):
        face(0.082, 0.656, grille, (s * 0.934, ky, top + 0.0005))
        for y in (-0.55, 0.55):
            K.cyl(0.045, 0.016, (s * 0.84, y, 0.008), K.rubber(), bevel=0.004, verts=40)
    hole = K.mat("hole", (0.01, 0.01, 0.012), 0.2, 0.5)
    for y in (0.40, 0.26):
        K.rbox(0.062, 0.022, 0.010, 0.011, (W / 2 - 0.002, y, 0.044), hole, 0, (math.pi / 2, 0, math.pi / 2))
    K.cyl(0.013, 0.010, (W / 2 - 0.002, -0.10, 0.046), hole, "X", 0, 24)
    # lid
    LH = 1.335; lid = group(None, (0, DP / 2 - 0.040, top - 0.004), (R(90 - 20), 0, 0))
    K.cyl(0.026, W * 0.80, (0, 0, 0.004), K.mat("hinge", (0.03, 0.03, 0.033), 0.5, 0.45), "X", 0.004, 32, parent=lid)
    K.rbox(W, LH, 0.026, 0.085, (0, LH / 2 + 0.012, -0.012), alu, 0.011, parent=lid, n=10)
    p = group(lid, (0, LH / 2 + 0.012, 0)); face(W - 0.016, LH - 0.016, K.mat("lidgasket", (0.02, 0.02, 0.022), 0, 0.6), (0, 0, 0.0012), r=0.078, parent=p)
    screen_glass(W - 0.026, LH - 0.026, tmat("scr_laptop", tex("laptop"), rough=0.10, emis=1.5, spec=0.12), p, 0.0022, 0.016, (0.034, 0.034, 0.046, 0.058), 0.074)
    K.cyl(0.0065, 0.001, (0, LH / 2 - 0.034, 0.0030), K.mat("webcam", (0.02, 0.025, 0.05), 0.2, 0.1, coat=1), bevel=0, verts=24, parent=p)


@prop("monitor", swing=22, yaw=-24, tags="desktop monitor on a metal stand", cam=dict(dist=9, height=2.0, look=(0, 0, 0.8)))
def monitor():
    W, H = 2.06, 1.20; pl = K.mat("monplastic", (0.030, 0.031, 0.035), 0, 0.42, bump=(300, 0.10), wear=0.06)
    st = K.mat("standalu", (0.40, 0.41, 0.43), 1, 0.34, aniso=0.3, wear=0.05)
    g = group(None, (0, -0.10, 1.08), (R(90 - 4), 0, 0))
    K.rbox(W, H, 0.040, 0.022, (0, 0, -0.020), pl, 0.007, parent=g, n=6)
    pts = []
    for q, z in ((0.0, -0.036), (0.05, -0.075), (0.16, -0.115), (0.30, -0.130)):
        pts.append([(x, y - 0.05, z) for x, y in K.rrect_pts(1.55 - 2 * q, 0.86 - 2 * q, 0.10, 6)])
    K.loft(pts, pl, parent=g, smooth=50)
    face(W - 0.012, H - 0.012, K.mat("bezel", (0.012, 0.012, 0.014), 0, 0.38), (0, 0, 0.0004), r=0.018, parent=g)
    face(W - 0.044, (W - 0.044) * 1080 / 1920, tmat("scr_monitor", tex("monitor"), rough=0.34, emis=1.4, spec=0.18), (0, 0.006, 0.0010), r=0.003, parent=g)
    K.text("NILA", 0.034, 0.001, K.mat("logogrey", (0.45, 0.46, 0.48), 0.6, 0.4), (0, -H / 2 + 0.0155, 0.0012), (0, 0, 0), g)
    K.cyl(0.0045, 0.002, (W / 2 - 0.07, -H / 2 + 0.014, 0.0012), K.glow("powerled", (0.35, 0.75, 1.0), 9), bevel=0, verts=16, parent=g)
    # stand: neck with a cable hole, round-cornered base
    n = K.rbox(0.30, 1.04, 0.045, 0.03, (0, 0.10, 0.54), st, 0.010, (R(90 - 5), 0, 0)); K.cut(n, K.cyl(0.075, 0.4, (0, 0.10, 0.36), None, "Y", 0, 48))
    K.box(0.34, 0.12, 0.34, (0, 0.055, 1.02), pl, 0.03)
    K.rbox(0.92, 0.62, 0.026, 0.07, (0, 0.05, 0.013), st, 0.007)


@prop("keyboard", loop=True, frames=96, yaw=-30, swing=4, tags="mechanical keyboard, keys being pressed", cam=dict(dist=9, height=7.0, look=(0, 0, 0.1)), fit=0.92)
def keyboard():
    u = 0.1165; wu, hu = 16.25, 6.25; g = group(None, (0, 0, 0.16), (R(6), 0, 0))
    case = K.mat("kbcase", (0.050, 0.062, 0.085), 0.9, 0.38, bump=(420, 0.05), wear=0.05)
    pts = K.rrect_pts((wu + 0.80) * u, (hu + 0.80) * u, 0.05, 8); body = K.extrude(pts, 0.150, case, 0.014, (0, 0, -0.045), parent=g)
    K.cut(body, K.rbox((wu + 0.12) * u, (hu + 0.12) * u, 0.10, 0.02, (0, 0, 0.03), None, 0, n=4))
    face((wu + 0.12) * u, (hu + 0.12) * u, K.mat("kbplate", (0.05, 0.05, 0.055), 0.5, 0.5, emis=(1.0, 0.66, 0.36), power=6.0), (0, 0, -0.0195), parent=g)
    rings = [(0.0, 0.0, 0.09 * u), (0.055 * u, 0.22 * u, 0.10 * u), (0.135 * u, 0.41 * u, 0.12 * u), (0.150 * u, 0.435 * u, 0.12 * u), (0.170 * u, 0.446 * u, 0.12 * u),
             (0.200 * u, 0.446 * u, 0.12 * u), (0.27 * u, 0.434 * u, 0.10 * u), (0.36 * u, 0.424 * u, 0.06 * u)]
    keys = desk_keys(); km = tmat("deskkeys", tex("keys_desk"), rough=0.52, bump=0, wear=0.07)
    caps = key_set(keys, u, rings, km, wu, hu, g, 0.022, back=0.035 * u)
    sw = K.mat("switch", (0.02, 0.02, 0.022), 0, 0.4)
    boxes([((x + w / 2 - wu / 2) * u, (hu / 2 - y - h / 2) * u, 0.0, 0.72 * u, 0.72 * u, 0.05) for _, x, y, w, h in keys], sw, g)
    # knob
    kx, kyy = (15.75 - wu / 2) * u, (hu / 2 - 0.5) * u; al = K.mat("knob", (0.62, 0.40, 0.22), 1, 0.28, aniso=0.5, wear=0.05)
    K.cyl(0.43 * u, 0.055, (kx, kyy, 0.045), al, bevel=0.005, parent=g); K.cyl(0.36 * u, 0.006, (kx, kyy, 0.074), al, bevel=0.002, parent=g)
    n = K.box(0.0030, 0.0055, 0.046, (0, 0, 0), al, 0.0008, parent=g)
    for o in K.ring(n, 56, 0.43 * u, "Z", (kx, kyy, 0.045), parent=g):
        o["nofit"] = 1
    word = [("M", 0.02), ("I", 0.15), ("N", 0.27), ("N", 0.37), ("A", 0.50), ("L", 0.62), (" ", 0.75), ("Enter", 0.88)]
    idx = {t: i for i, (t, *_) in enumerate(keys)}; z0 = [o.location.z for o in caps]

    def anim(p):
        for t, *_ in keys:
            caps[idx[t]].location.z = z0[idx[t]]
        for t, at in word:
            d = (p - at) % 1.0
            if d < 0.10:
                caps[idx[t]].location.z = z0[idx[t]] - 0.20 * u * math.sin(math.pi * d / 0.10) ** 0.7
    return anim
