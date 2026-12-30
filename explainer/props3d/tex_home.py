"""Draws the printed pictures of props_house.py (panels, dials, labels) → tex/house_*.png

    "S:/Leo Factory/.venv/Scripts/python.exe" tex_home.py [names]
"""
import functools
import math
import random
import sys
from pathlib import Path

import cairo
import numpy as np
import uharfbuzz as hb
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import typo  # noqa: E402

FILES = {"din": "bahnschrift.ttf", "heavy": "seguibl.ttf", "segoe": "segoeuib.ttf", "georgia": "georgiab.ttf", "arial": "arialbd.ttf", "light": "segoeuisl.ttf",
         "sym": "seguisym.ttf", "tamil": "Nirmala.ttc"}
TAU = 2 * math.pi


@functools.lru_cache(None)
def face(name, bold=False):
    f = typo.Face("C:/Windows/Fonts/" + FILES[name], 0, 0)
    if name == "din":
        f.font.set_variations({"wght": 700 if bold else 400, "wdth": 100}); f.cap = f._cap()
    return f


class Pen:
    def __init__(s, w, h, bg=None, scale=1):
        s.w, s.h = w, h
        s.sf = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(w * scale), int(h * scale)); s.c = cairo.Context(s.sf); s.c.scale(scale, scale)
        s.c.set_antialias(cairo.ANTIALIAS_BEST)
        if bg:
            s.rect(0, 0, w, h, bg)

    def col(s, rgb, a=1):
        s.c.set_source_rgba(*rgb[:3], rgb[3] if len(rgb) == 4 else a)

    def rect(s, x, y, w, h, rgb, r=0, a=1, line=0):
        c = s.c; s.col(rgb, a); c.new_path()
        if r:
            r = min(r, w / 2, h / 2)
            c.arc(x + w - r, y + r, r, -TAU / 4, 0); c.arc(x + w - r, y + h - r, r, 0, TAU / 4)
            c.arc(x + r, y + h - r, r, TAU / 4, TAU / 2); c.arc(x + r, y + r, r, TAU / 2, TAU * 3 / 4); c.close_path()
        else:
            c.rectangle(x, y, w, h)
        if line:
            c.set_line_width(line); c.stroke()
        else:
            c.fill()

    def grad(s, x, y, w, h, stops, horiz=False):
        g = cairo.LinearGradient(x, y, x + w if horiz else x, y if horiz else y + h)
        for k, rgb in stops:
            g.add_color_stop_rgba(k, *(rgb if len(rgb) == 4 else (*rgb, 1)))
        c = s.c; c.new_path(); c.rectangle(x, y, w, h); c.set_source(g); c.fill()

    def circ(s, x, y, r, rgb, a=1, line=0):
        c = s.c; s.col(rgb, a); c.new_path(); c.arc(x, y, r, 0, TAU)
        if line:
            c.set_line_width(line); c.stroke()
        else:
            c.fill()

    def line(s, pts, rgb, w=2, a=1, close=False, fill=False, cap=True):
        c = s.c; s.col(rgb, a); c.new_path(); c.move_to(*pts[0])
        for p in pts[1:]:
            c.line_to(*p)
        if close:
            c.close_path()
        c.set_line_width(w); c.set_line_cap(cairo.LINE_CAP_ROUND if cap else cairo.LINE_CAP_BUTT); c.set_line_join(cairo.LINE_JOIN_ROUND)
        if fill:
            c.fill()
        else:
            c.stroke()

    def star(s, x, y, r, rgb):
        s.line([(x + (r if i % 2 == 0 else r * 0.42) * math.sin(TAU * i / 10), y - (r if i % 2 == 0 else r * 0.42) * math.cos(TAU * i / 10)) for i in range(10)], rgb, 1, 1, True, True)

    def text(s, t, x, y, size, rgb=(0, 0, 0), font="din", bold=False, al="c", a=1, rot=0, space=0, slant=0.0, sx=1.0):
        """y = middle of the capital letters."""
        f = face(font, bold); k = 1 / f.upem
        buf = hb.Buffer(); buf.add_str(t); buf.guess_segment_properties(); hb.shape(f.font, buf, {"kern": True})
        items, w = [], 0
        for i, q in zip(buf.glyph_infos, buf.glyph_positions):
            items.append((i.codepoint, w + q.x_offset * k * size)); w += q.x_advance * k * size + space
        w = (w - space) * sx
        c = s.c; c.save(); c.translate(x, y); c.rotate(rot); c.translate({"c": -w / 2, "l": 0, "r": -w}[al], f.cap * size / 2)
        c.transform(cairo.Matrix(sx, 0, -slant, 1, 0, 0)); c.new_path()
        for g, gx in items:
            for op in f.outline(g):
                v = [q * size + (gx if n % 2 == 0 else 0) for n, q in enumerate(op[1:])]
                (c.move_to if op[0] == "M" else c.line_to if op[0] == "L" else c.curve_to if op[0] == "C" else lambda *_: c.close_path())(*v)
        s.col(rgb, a); c.fill(); c.restore()
        return w

    def seg7(s, t, x, y, h, rgb, a=1):
        """Seven-segment digits, x = left, y = middle; returns the width."""
        on = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}
        w, k, x0 = h * 0.52, h * 0.115, x
        for ch in t:
            if ch in ":.":
                for q in ((-0.18, 0.18) if ch == ":" else (0.45,)):
                    s.circ(x + k * 0.8, y + q * h, k * 0.62, rgb, a)
                x += k * 2.6; continue
            if ch == " ":
                x += w * 0.7; continue
            H, V, g = h / 2, w, k * 0.62
            segs = {"a": (0, -H, V, -H), "g": (0, 0, V, 0), "d": (0, H, V, H), "f": (0, -H, 0, 0), "b": (V, -H, V, 0), "e": (0, 0, 0, H), "c": (V, 0, V, H)}
            for q in on[ch]:
                x1, y1, x2, y2 = segs[q]
                sk = 0.09
                p = [(x + X - Y * sk, y + Y) for X, Y in ((x1 + (g if x1 != x2 else 0), y1 + (g if y1 != y2 else 0)), (x2 - (g if x1 != x2 else 0), y2 - (g if y1 != y2 else 0)))]
                s.line(p, rgb, k, a)
            x += w + k * 2.6
        return x - x0

    def save(s, name):
        s.sf.flush()
        a = np.ndarray((s.sf.get_height(), s.sf.get_width(), 4), np.uint8, s.sf.get_data(), strides=(s.sf.get_stride(), 4, 1)).astype(np.float32)
        al = a[..., 3:] / 255
        rgb = np.where(al > 0, a[..., 2::-1] / np.maximum(al, 1e-4), a[..., 2::-1])
        # colour under see-through pixels = colour of the print, so its edges do not get a dark line
        if (al < 0.01).any() and (al > 0.5).any():
            rgb = np.where(al > 0.01, rgb, rgb[al[..., 0] > 0.5].mean(0))
        Image.fromarray(np.concatenate([rgb, a[..., 3:]], 2).clip(0, 255).astype(np.uint8), "RGBA").save(HERE / "tex" / f"house_{name}.png")


def microwave():
    p = Pen(460, 1150, (0.010, 0.011, 0.014))
    w = (0.80, 0.83, 0.87)
    p.rect(40, 60, 380, 170, (0.0, 0.02, 0.03), 14); p.rect(40, 60, 380, 170, (0.12, 0.14, 0.16), 14, line=3)
    p.seg7("2:45", 102, 145, 92, (0.35, 0.95, 1.0))
    for i, t in enumerate(("MICRO", "GRILL", "COMBI", "DEFROST", "TIMER", "CLOCK")):
        x, y = 130 + (i % 2) * 200, 300 + (i // 2) * 92
        p.rect(x - 86, y - 33, 172, 66, w, 12, 0.55, 3); p.text(t, x, y, 34, w, bold=True)
    for i, t in enumerate("1234567890"):
        x, y = (120 + (i % 3) * 110, 590 + (i // 3) * 92) if i < 9 else (230, 866)
        p.circ(x, y, 37, w, 0.35, 2.5); p.text(t, x, y, 48, w)
    p.rect(44, 940, 176, 96, (0.62, 0.10, 0.07), 16); p.text("STOP", 132, 988, 42, (0.95, 0.95, 0.95), bold=True)
    p.rect(240, 940, 176, 96, (0.10, 0.42, 0.22), 16); p.text("START", 328, 976, 40, (0.95, 0.95, 0.95), bold=True); p.text("+30 sec", 328, 1012, 25, (0.9, 0.95, 0.9))
    p.text("25 L  CONVECTION", 230, 1096, 27, w, a=0.7)
    p.save("microwave")


def ac():
    p = Pen(420, 220)
    p.seg7("24", 60, 110, 130, (0.75, 0.93, 1.0)); p.circ(262, 58, 13, (0.75, 0.93, 1.0), 1, 7); p.text("C", 312, 88, 86, (0.75, 0.93, 1.0))
    p.save("ac")
    p = Pen(500, 700, (0.95, 0.95, 0.94))
    p.grad(0, 0, 500, 330, [(0, (0.02, 0.33, 0.20)), (1, (0.04, 0.50, 0.28))])
    p.circ(250, 330, 200, (0.97, 0.97, 0.95)); p.circ(250, 330, 186, (0.04, 0.42, 0.25), 1, 6)
    for i in range(5):
        a = math.radians(-64 + 32 * i); p.star(250 + 142 * math.sin(a), 335 - 142 * math.cos(a), 36, (0.86, 0.10, 0.07))
    p.text("5", 250, 330, 190, (0.86, 0.10, 0.07), bold=True); p.text("STAR", 250, 445, 50, (0.1, 0.1, 0.1), bold=True)
    p.text("POWER SAVINGS GUIDE", 250, 58, 40, (1, 1, 1), bold=True)
    for i, (a, b) in enumerate((("Cooling capacity", "5100 W"), ("Units per year", "745"), ("ISEER", "5.20"))):
        p.text(a, 34, 566 + i * 46, 33, (0.12, 0.12, 0.12), al="l"); p.text(b, 466, 566 + i * 46, 34, (0.12, 0.12, 0.12), bold=True, al="r")
    p.save("star")


def clock():
    n = 1400; p = Pen(n, n); c = n / 2
    ink = (0.055, 0.058, 0.066)
    for i in range(60):
        a = TAU * i / 60; r1, r2, w = (600, 648, 15) if i % 5 == 0 else (628, 648, 5.5)
        p.line([(c + r1 * math.sin(a), c - r1 * math.cos(a)), (c + r2 * math.sin(a), c - r2 * math.cos(a))], ink, w, cap=False)
    for i in range(1, 13):
        a = TAU * i / 12; p.text(str(i), c + 492 * math.sin(a), c - 492 * math.cos(a), 178, ink, "din", True)
    p.text("QUARTZ", c, c + 235, 50, ink, "din", space=9, a=0.85)
    p.save("clock")


def thermometer():
    p = Pen(700, 2200)                                       # 100 px = 10 °C from y = 1700 (0 °C) up
    ink = (0.06, 0.065, 0.075)
    x = 350
    for t in range(-10, 111):
        y = 1580 - t * 12
        L, w = (100, 7) if t % 10 == 0 else (70, 5) if t % 5 == 0 else (44, 3)
        for s in (-1, 1):
            p.line([(x + s * 74, y), (x + s * (74 + L), y)], ink, w, cap=False)
        if t % 10 == 0:
            p.text(str(t), x + 188, y, 74, (0.70, 0.05, 0.04) if t >= 60 else (0.04, 0.16, 0.45) if t <= 0 else ink, bold=True, al="l")
            if t % 20 == 0:
                p.text(str(round(t * 1.8 + 32)), x - 188, y, 52, ink, al="r")
    p.text("°C", x + 230, 155, 110, ink, bold=True); p.text("°F", x - 230, 155, 86, ink)
    p.save("thermo")


def noise():
    """Cloud pattern that repeats in both directions, for steam and flames that run in a loop."""
    rng = np.random.default_rng(3); n = 512
    out = []
    for b in (1.75, 1.35):
        f = np.fft.fft2(rng.normal(size=(n, n))); k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]) * n
        k[0, 0] = 1; a = f / k ** b; a[k < 2.5] *= 0.35; a[0, 0] = 0
        v = np.fft.ifft2(a).real; v = (v - v.mean()) / v.std()
        out.append((0.5 + v * 0.19).clip(0, 1))
    a = np.stack([out[0], out[1], out[0]], 2)
    Image.fromarray((a * 255).astype(np.uint8)).save(HERE / "tex" / "house_noise.png")


def labels():
    p = Pen(900, 360, (0.93, 0.93, 0.90))                     # milk carton / packet band
    p.grad(0, 0, 900, 360, [(0, (0.06, 0.28, 0.66)), (0.55, (0.10, 0.40, 0.80)), (0.56, (0.95, 0.96, 0.97)), (1, (0.93, 0.94, 0.95))])
    p.text("பால்", 450, 100, 150, (1, 1, 1), "tamil"); p.text("FRESH MILK", 450, 285, 84, (0.05, 0.22, 0.58), bold=True)
    p.save("milk")
    p = Pen(900, 420, (0.97, 0.60, 0.06))
    p.circ(200, 210, 130, (0.95, 0.42, 0.02)); p.circ(200, 210, 112, (0.99, 0.72, 0.16))
    for i in range(9):
        a = TAU * i / 9; p.line([(200, 210), (200 + 108 * math.cos(a), 210 + 108 * math.sin(a))], (1, 0.9, 0.6), 7)
    p.text("ORANGE", 600, 150, 120, (1, 1, 1), bold=True); p.text("JUICE", 600, 275, 100, (0.35, 0.12, 0.0), bold=True)
    p.save("juice")


def ac_out():
    p = Pen(560, 200)
    p.text("INVERTER", 280, 70, 104, (0.06, 0.25, 0.52), bold=True, slant=0.2); p.text("1.5 TON   R32", 280, 158, 50, (0.18, 0.19, 0.21))
    p.save("acout")
    p = Pen(300, 300)
    p.line([(150, 25), (285, 268), (15, 268)], (0.95, 0.72, 0.03), 16, 1, True, True); p.line([(150, 25), (285, 268), (15, 268)], (0.05, 0.05, 0.05), 15, 1, True)
    p.line([(163, 88), (118, 178), (150, 178), (136, 244), (188, 150), (154, 150)], (0.05, 0.05, 0.05), 1, 1, True, True)
    p.save("shock")


def purifier():
    p = Pen(900, 260)
    p.text("RO + UV + UF", 450, 80, 120, (0.93, 0.95, 0.97), bold=True); p.text("WATER PURIFIER", 450, 195, 60, (0.62, 0.80, 0.93), space=8)
    p.save("purifier")
    for i, (a, b, rgb) in enumerate((("SEDIMENT", "FILTER", (0.05, 0.30, 0.62)), ("CARBON", "FILTER", (0.10, 0.10, 0.11)), ("RO", "MEMBRANE", (0.03, 0.42, 0.55)), ("UV", "LAMP", (0.36, 0.14, 0.58)))):
        p = Pen(260, 700, (0.95, 0.95, 0.94)); p.rect(0, 0, 260, 150, rgb); p.rect(0, 610, 260, 90, rgb)
        p.text(str(i + 1), 130, 75, 110, (1, 1, 1), bold=True)
        p.text(a, 100, 380, 82, rgb, bold=True, rot=-TAU / 4); p.text(b, 186, 380, 50, (0.2, 0.2, 0.22), rot=-TAU / 4)
        p.save(f"filter{i}")


def mixer():
    p = Pen(600, 600)
    ink = (0.90, 0.91, 0.92)
    for t, a in (("P", -58), ("0", 0), ("1", 45), ("2", 90), ("3", 135)):
        r = math.radians(a); p.text(t, 300 + 245 * math.sin(r), 300 - 245 * math.cos(r), 76, ink, bold=True)
        p.line([(300 + 178 * math.sin(r), 300 - 178 * math.cos(r)), (300 + 200 * math.sin(r), 300 - 200 * math.cos(r))], ink, 9)
    p.save("mixer")


def radio():
    p = Pen(1500, 330, (0.90, 0.83, 0.66))
    p.grad(0, 0, 1500, 330, [(0, (0.93, 0.86, 0.68)), (1, (0.82, 0.71, 0.50))])
    ink = (0.16, 0.09, 0.05); red = (0.62, 0.09, 0.05)
    p.text("FM", 70, 95, 64, red, bold=True); p.text("AM", 70, 235, 64, ink, bold=True); p.text("MHz", 1435, 95, 40, red); p.text("kHz", 1435, 235, 40, ink)
    p.line([(150, 165), (1370, 165)], ink, 4)
    for i, t in enumerate((88, 92, 96, 100, 104, 108)):
        x = 190 + i * 228; p.text(str(t), x, 78, 70, red, bold=True)
    for i, t in enumerate((530, 600, 800, 1000, 1300, 1600)):
        x = 190 + i * 228; p.text(str(t), x, 256, 60, ink, bold=True)
    for i in range(51):
        x = 190 + i * 22.8; L = 34 if i % 5 == 0 else 18; p.line([(x, 165 - L), (x, 165 + L)], ink, 4 if i % 5 == 0 else 2.5, cap=False)
    p.save("radio")


def remote():
    p = Pen(500, 1800)
    w = (0.88, 0.89, 0.90)
    t = lambda s, x, y, z=44, c=w: p.text(s, x, y, z, c, bold=True)   # noqa: E731
    c = p.c
    c.new_path(); c.arc(110, 130, 24, -TAU / 4 + 0.6, TAU * 3 / 4 - 0.6); p.col((1, 1, 1)); c.set_line_width(8); c.stroke(); p.line([(110, 98), (110, 128)], (1, 1, 1), 8)
    p.text("INPUT", 390, 130, 34, w, bold=True)
    for i in range(12):
        s = "123456789"[i] if i < 9 else ("LIST", "0", "BACK")[i - 9]
        t(s, 110 + 140 * (i % 3), 300 + 118 * (i // 3), 56 if len(s) == 1 else 30)
    t("+", 110, 790, 76); t("–", 110, 935, 76); t("VOL", 110, 862, 32); t("+", 390, 790, 76); t("–", 390, 935, 76); t("CH", 390, 862, 32)
    t("MUTE", 250, 790, 27); t("HOME", 250, 935, 27)
    t("OK", 250, 1190, 54)
    for x, y, d in ((250, 1062, 0), (250, 1318, 2), (122, 1190, 3), (378, 1190, 1)):
        a = TAU * d / 4
        q = [(0, -15), (17, 12), (-17, 12)]; p.line([(x + X * math.cos(a) - Y * math.sin(a), y + X * math.sin(a) + Y * math.cos(a)) for X, Y in q], w, 1, 1, True, True)
    p.save("remote")


def tv():
    Image.open(HERE / "tex" / "home_tv.jpg").convert("RGB").save(HERE / "tex" / "house_tv.jpg", quality=92)


if __name__ == "__main__":
    ALL = [microwave, ac, clock, thermometer, noise, labels, ac_out, purifier, mixer, radio, remote, tv]
    for f in ALL:
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1].split(","):
            f(); print(f.__name__)
