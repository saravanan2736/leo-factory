"""Printed pictures for props_money.py (notes, coin relief, cards, screens, dials, maps ...), drawn with pycairo.

    "S:/Leo Factory/.venv/Scripts/python.exe" tex_money.py [names]      → tex/mon_<name>.png

Everything is invented: no real currency, bank or brand. The QR code is real and says SCARF AND BOLTS.
"""
import math
import os
import random
import sys

import cairo
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import typo  # noqa: E402

TAU = 2 * math.pi
f = lambda *n: [(x, 0, 0) for x in n]   # noqa: E731
typo.FONTS.update(ui=f("segoeui.ttf", "NotoSans-Regular.ttf"), uisb=f("seguisb.ttf", "NotoSans-SemiBold.ttf", "NotoSans-Bold.ttf"),
                  uib=f("segoeuib.ttf", "NotoSans-Bold.ttf"), serif=f("georgiab.ttf", "NotoSerif-Bold.ttf", "NotoSans-Bold.ttf"),
                  serifr=f("georgia.ttf", "NotoSerif-Regular.ttf", "NotoSans-Regular.ttf"), monob=f("consolab.ttf", "DejaVuSansMono-Bold.ttf"),
                  arialb=f("arialbd.ttf", "LiberationSans-Bold.ttf", "NotoSans-Bold.ttf"), black=f("ariblk.ttf", "seguibl.ttf", "NotoSans-Black.ttf"),
                  narrow=f("ARIALNB.TTF", "arialbd.ttf", "NotoSans-Bold.ttf"), times=f("timesbd.ttf", "NotoSerif-Bold.ttf", "NotoSans-Bold.ttf"))
PICS = {}


def pic(name, w, h):
    def deco(fn):
        PICS[name] = (fn, w, h)
        return fn
    return deco


def rgb(c):
    if isinstance(c, str):
        c = c.lstrip("#")
        return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return tuple(c)


class Art:
    def __init__(self, w, h, bg=None):
        self.w, self.h = w, h
        self.s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h); self.c = cairo.Context(self.s)
        self.c.set_line_cap(cairo.LINE_CAP_ROUND); self.c.set_line_join(cairo.LINE_JOIN_ROUND)
        if bg:
            self.c.set_source_rgb(*rgb(bg)); self.c.paint()

    def col(self, c, a=1.0):
        self.c.set_source_rgba(*rgb(c), a)

    def grad(self, x0, y0, x1, y1, stops):
        g = cairo.LinearGradient(x0, y0, x1, y1)
        for p, c, *a in stops:
            g.add_color_stop_rgba(p, *rgb(c), a[0] if a else 1)
        self.c.set_source(g)

    def rr(self, x, y, w, h, r):
        c = self.c; r = min(r, w / 2, h / 2); c.new_path()
        for cx, cy, a in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)):
            c.arc(cx, cy, r, math.radians(a), math.radians(a + 90))
        c.close_path()

    def rect(self, x, y, w, h, col, r=0.0, a=1.0):
        self.rr(x, y, w, h, r) if r else (self.c.new_path(), self.c.rectangle(x, y, w, h))
        self.col(col, a); self.c.fill()

    def frame(self, x, y, w, h, col, lw, r=0.0, a=1.0):
        self.rr(x, y, w, h, r) if r else (self.c.new_path(), self.c.rectangle(x, y, w, h))
        self.col(col, a); self.c.set_line_width(lw); self.c.stroke()

    def circle(self, x, y, r, col, a=1.0, lw=0):
        self.c.new_path(); self.c.arc(x, y, r, 0, TAU); self.col(col, a)
        if lw:
            self.c.set_line_width(lw); self.c.stroke()
        else:
            self.c.fill()

    def line(self, pts, col, lw, a=1.0, close=False):
        self.c.new_path(); self.c.move_to(*pts[0]); [self.c.line_to(*p) for p in pts[1:]]
        if close:
            self.c.close_path()
        self.col(col, a); self.c.set_line_width(lw); self.c.stroke()

    def poly(self, pts, col, a=1.0):
        self.c.new_path(); self.c.move_to(*pts[0]); [self.c.line_to(*p) for p in pts[1:]]; self.c.close_path()
        self.col(col, a); self.c.fill()

    def t(self, s, x, y, size, col="#ffffff", style="uib", align="center", a=1.0, maxw=None):
        return typo.draw(self.c, s, x, y, size, rgb(col), a, style, align, maxw)

    def ring_text(self, s, x, y, r, size, col, style="arialb", mid=-90.0, inside=False, track=0.0):
        """Text on a circle, centred on the angle mid (degrees, clockwise from the right)."""
        ws = [typo.width(ch, size, style) + track for ch in s]
        k = -1 if inside else 1
        a = math.radians(mid) - k * sum(ws) / 2 / r
        for ch, w in zip(s, ws):
            b = a + k * w / 2 / r
            self.c.save(); self.c.translate(x + r * math.cos(b), y + r * math.sin(b)); self.c.rotate(b + k * math.pi / 2)
            self.t(ch, 0, 0, size, col, style); self.c.restore()
            a += k * w / r

    def array(self):
        self.s.flush()
        a = np.ndarray((self.h, self.w, 4), np.uint8, self.s.get_data(), strides=(self.s.get_stride(), 4, 1)).astype(np.float32) / 255
        al = a[..., 3:4]
        return np.concatenate([np.where(al > 0, a[..., 2::-1] / np.maximum(al, 1e-4), 0), al], 2).clip(0, 1)


def clouds(w, h, cell, seed=0, octaves=4):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0.0
    for o in range(octaves):
        c = max(2.0, cell / 2 ** o)
        g = zoom(r.random((int(h / c) + 3, int(w / c) + 3)).astype(np.float32), c, order=1)
        out += amp * g[:h, :w]; tot += amp; amp *= 0.5
    return out / tot


def save(name, a):
    p = os.path.join(HERE, "tex", f"mon_{name}.png")
    a = np.asarray(a)
    if a.ndim == 2:                      # height map, 16 bit
        Image.fromarray((a.clip(0, 1) * 65535 + 0.5).astype(np.uint16)).save(p)
    else:
        im = Image.fromarray((a.clip(0, 1) * 255 + 0.5).astype(np.uint8))
        if im.mode == "RGBA" and np.asarray(im)[..., 3].min() == 255:
            im = im.convert("RGB")
        im.save(p, compress_level=8)
    print(f"mon_{name}.png {a.shape[1]}x{a.shape[0]} {os.path.getsize(p) // 1024} KB", flush=True)


# ------------------------------------------------------------------ QR code (version 3, highest error correction)
def gf_tables():
    e, l_ = [0] * 512, [0] * 256; x = 1
    for i in range(255):
        e[i] = x; l_[x] = i; x <<= 1
        if x & 256:
            x ^= 0x11D
    for i in range(255, 512):
        e[i] = e[i - 255]
    return e, l_


EXP, LOG = gf_tables()


def rs(data, n):
    g = [1]
    for i in range(n):                   # generator polynomial
        q = [0] * (len(g) + 1)
        for j, c in enumerate(g):
            q[j] ^= c
            if c:
                q[j + 1] ^= EXP[LOG[c] + i]
        g = q
    r = list(data) + [0] * n
    for i in range(len(data)):
        c = r[i]
        if c:
            for j, gc in enumerate(g):
                if gc:
                    r[i + j] ^= EXP[LOG[gc] + LOG[c]]
    return r[len(data):]


AN = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"


def qr_matrix(text):
    """Version 3-H: 29 modules, 2 blocks of 13 data + 22 correction bytes. Returns a bool matrix (True = dark)."""
    n, nd, blocks, ec = 29, 26, 2, 22
    bits = "0010" + format(len(text), "09b")
    for i in range(0, len(text) - 1, 2):
        bits += format(AN.index(text[i]) * 45 + AN.index(text[i + 1]), "011b")
    if len(text) % 2:
        bits += format(AN.index(text[-1]), "06b")
    bits += "0" * min(4, nd * 8 - len(bits)); bits += "0" * (-len(bits) % 8)
    d = [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]
    while len(d) < nd:
        d += [236, 17][:nd - len(d)]
    B = [d[i * 13:(i + 1) * 13] for i in range(blocks)]; E = [rs(b, ec) for b in B]
    out = [b[i] for i in range(13) for b in B] + [b[i] for i in range(ec) for b in E]
    stream = "".join(format(x, "08b") for x in out) + "0" * 7
    M = np.zeros((n, n), int); F = np.zeros((n, n), bool)

    def finder(r, c):
        for i in range(-1, 8):
            for j in range(-1, 8):
                if 0 <= r + i < n and 0 <= c + j < n:
                    q = max(abs(i - 3), abs(j - 3)); M[r + i, c + j] = q in (0, 1, 3); F[r + i, c + j] = True
    finder(0, 0); finder(0, n - 7); finder(n - 7, 0)
    for i in range(-2, 3):
        for j in range(-2, 3):
            M[22 + i, 22 + j] = max(abs(i), abs(j)) != 1; F[22 + i, 22 + j] = True
    for i in range(8, n - 8):
        M[6, i] = M[i, 6] = i % 2 == 0; F[6, i] = F[i, 6] = True
    F[8, :9] = F[:9, 8] = True; F[8, n - 8:] = True; F[n - 8:, 8] = True; M[n - 8, 8] = 1
    k = 0; up = True; c = n - 1
    while c > 0:
        if c == 6:
            c -= 1
        for r in (range(n - 1, -1, -1) if up else range(n)):
            for q in (c, c - 1):
                if not F[r, q]:
                    M[r, q] = int(stream[k]); k += 1
        up = not up; c -= 2
    assert k == len(stream), (k, len(stream))
    R, Q = np.mgrid[0:n, 0:n]
    masks = [(R + Q) % 2 == 0, R % 2 == 0, Q % 3 == 0, (R + Q) % 3 == 0, (R // 2 + Q // 3) % 2 == 0, (R * Q) % 2 + (R * Q) % 3 == 0,
             ((R * Q) % 2 + (R * Q) % 3) % 2 == 0, ((R + Q) % 2 + (R * Q) % 3) % 2 == 0]

    def fmt(m):
        v = (0b10 << 3) | m; x = v << 10
        for i in range(4, -1, -1):
            if x >> (i + 10) & 1:
                x ^= 0b10100110111 << i
        return ((v << 10) | x) ^ 0b101010000010010

    def done(m):
        X = np.where(F, M, M ^ masks[m]); b = [fmt(m) >> (14 - i) & 1 for i in range(15)]
        a = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8), (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
        z = [(n - 1 - i, 8) for i in range(7)] + [(8, n - 8 + i) for i in range(8)]
        for i in range(15):
            X[a[i]] = X[z[i]] = b[i]
        return X

    def score(X):
        s = 0
        for L in (X, X.T):
            for row in L:
                t = "".join(map(str, row)); run = 1
                for i in range(1, n + 1):
                    if i < n and row[i] == row[i - 1]:
                        run += 1
                    else:
                        s += run - 2 if run >= 5 else 0; run = 1
                s += 40 * sum(t[i:i + 11] in ("10111010000", "00001011101") for i in range(n - 10))
        q = X[1:, 1:] + X[1:, :-1] + X[:-1, 1:] + X[:-1, :-1]
        return s + 3 * int(((q == 0) | (q == 4)).sum()) + 10 * int(abs(X.mean() * 100 - 50) // 5)
    return min((done(m) for m in range(8)), key=score).astype(bool)


def qr_read(X):
    """Independent check: read the matrix back (format, unmask, correction bytes) and return its text."""
    X = X.astype(int); n = 29
    f_ = [X[p] for p in [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8), (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]]
    known = {"001011010001001": 0, "001001110111110": 1, "001110011100111": 2, "001100111010000": 3, "000011101100010": 4,
             "000001001010101": 5, "000110100001100": 6, "000100000111011": 7}         # level H, from the standard's table
    m = known["".join(map(str, f_))]
    rule = [lambda r, c: (r + c) % 2, lambda r, c: r % 2, lambda r, c: c % 3, lambda r, c: (r + c) % 3, lambda r, c: (r // 2 + c // 3) % 2,
            lambda r, c: r * c % 2 + r * c % 3, lambda r, c: (r * c % 2 + r * c % 3) % 2, lambda r, c: ((r + c) % 2 + r * c % 3) % 2][m]

    def func(r, c):
        return (r < 9 and c < 9) or (r < 9 and c > 20) or (r > 20 and c < 9) or r == 6 or c == 6 or (20 <= r <= 24 and 20 <= c <= 24)
    bits = ""
    cols = [c for c in range(28, 6, -2)] + [5, 3, 1]
    for i, c in enumerate(cols):
        for r in (range(28, -1, -1) if i % 2 == 0 else range(29)):
            for q in (c, c - 1):
                if not func(r, q):
                    bits += str(X[r, q] ^ (rule(r, q) == 0))
    by = [int(bits[i:i + 8], 2) for i in range(0, 560, 8)]
    B = [by[i:26:2] + by[26 + i::2] for i in (0, 1)]
    for b in B:                            # all 22 syndromes must be zero
        for s in range(22):
            v = 0
            for x in b:
                v = (EXP[LOG[v] + s] if v else 0) ^ x
            assert v == 0
    s = "".join(format(x, "08b") for b in B for x in b[:13])
    assert s[:4] == "0010"
    ln = int(s[4:13], 2); p = 13; t = ""
    for _ in range(ln // 2):
        v = int(s[p:p + 11], 2); t += AN[v // 45] + AN[v % 45]; p += 11
    return t + (AN[int(s[p:p + 6], 2)] if ln % 2 else "")


@pic("qr", 1200, 1700)
def p_qr(a):
    c = a.c
    a.grad(0, 0, 0, 1700, [(0, "#0e6b54"), (1, "#0a4d3f")]); c.paint()
    c.save(); c.set_line_width(3)
    for i in range(26):
        a.circle(1160, 40, 90 + i * 46, "#ffffff", 0.045, 3)
    c.restore()
    a.t("NILA PAY", 600, 118, 104, "#ffffff", "black")
    a.t("ஸ்கேன் செய்து பணம் செலுத்துங்கள்", 600, 232, 56, "#ffd76a", "tamil", maxw=1060)
    a.rect(110, 312, 980, 1120, "#fbfaf6", 54)
    X = qr_matrix("SCARF AND BOLTS"); assert qr_read(X) == "SCARF AND BOLTS"
    m = 28; x0 = 600 - 29 * m / 2; y0 = 376
    c.set_antialias(cairo.ANTIALIAS_NONE)
    for r in range(29):
        for q in range(29):
            if X[r, q]:
                a.rect(int(x0 + q * m), y0 + r * m, m, m, "#14181c")
    c.set_antialias(cairo.ANTIALIAS_DEFAULT)
    a.t("ANBU STORES", 600, 1290, 78, "#14181c", "uib")
    a.t("UPI  ·  Card  ·  Wallet", 600, 1376, 44, "#5a646c", "uisb")
    a.t("SCAN & PAY", 600, 1520, 118, "#ffffff", "black")
    a.t("any payment app", 600, 1622, 46, "#bfe6d8", "uisb")


# ------------------------------------------------------------------ notes
def rosette(a, x, y, r, k, col, lw, al, n=14, amp=0.18, squash=1.0):
    for j in range(n):
        rr = r * (0.35 + 0.65 * j / (n - 1)); ph = j * 0.33
        a.line([(x + rr * (1 + amp * math.cos(k * t + ph)) * math.cos(t), y + squash * rr * (1 + amp * math.cos(k * t + ph)) * math.sin(t))
                for t in [TAU * i / 360 for i in range(360)]], col, lw, al, True)


@pic("note", 2000, 880)
def p_note(a):
    c = a.c; w, h = a.w, a.h
    a.grad(0, 0, w, 0, [(0, "#a9cdb6"), (0.35, "#dcd3a6"), (0.65, "#e6bd92"), (1, "#9ccabd")]); c.paint()
    for j in range(60):                    # soft wavy background lines
        y0 = -60 + j * 17
        a.line([(x, y0 + 26 * math.sin(x / 150 + j * 0.22) + 12 * math.sin(x / 47 - j * 0.4)) for x in range(0, w + 1, 10)],
               "#1f7d72" if j % 2 else "#c7752c", 1.7, 0.30)
    rosette(a, 1010, 430, 330, 12, "#0f6a63", 1.8, 0.50, 18)
    rosette(a, 1010, 430, 200, 8, "#b4541d", 1.6, 0.45, 12, 0.24)
    rosette(a, 500, 420, 330, 10, "#b4541d", 1.6, 0.5, 12)
    rosette(a, 1750, 250, 150, 10, "#0f6a63", 1.6, 0.5, 12)
    # picture: coconut palms, sun and a fishing boat in fine lines
    c.save(); c.translate(45, 25); c.save(); a.rr(1290, 200, 380, 470, 180); c.clip()
    a.grad(0, 200, 0, 680, [(0, "#f7c98b"), (0.55, "#f3e3bd"), (0.56, "#7fb7ab"), (1, "#2f7f78")]); c.paint()
    a.circle(1400, 400, 62, "#e7873a", 0.95)
    for i in range(26):
        yy = 470 + i * 8; a.line([(1290 + q * 10, yy + 2.5 * math.sin(q * 0.9 + i)) for q in range(39)], "#14524e", 1.8, 0.6)
    a.poly([(1350, 548), (1590, 540), (1540, 596), (1395, 598)], "#5b2c14"); a.line([(1470, 545), (1470, 370)], "#3a1c0e", 7)
    a.poly([(1478, 372), (1478, 535), (1580, 528)], "#fbf3e2"); a.poly([(1462, 395), (1462, 535), (1390, 530)], "#e9d4b0")
    for bx, by, lean in ((1625, 330, -46), (1650, 420, -20)):
        a.line([(bx + 25, 680), (bx + 10, 560), (bx, by)], "#3d2412", 15)
        for k in range(9):
            q = math.radians(200 + k * 21); p = [(bx + 100 * t * math.cos(q), by + 100 * t * math.sin(q) * 0.75 + 75 * t * t) for t in [i / 12 for i in range(13)]]
            a.line(p, "#1d5a37", 7)
            for i in range(2, 13):
                x_, y_ = p[i]; a.line([(x_, y_), (x_ - 5, y_ + 17)], "#1d5a37", 3.5); a.line([(x_, y_), (x_ + 7, y_ + 15)], "#2b7446", 3)
    c.restore(); a.frame(1290, 200, 380, 470, "#0b4a45", 7, 180); a.frame(1278, 188, 404, 494, "#b4541d", 3, 190); c.restore()
    # lettering
    a.t("₹100", 500, 420, 262, "#0b4a45", "black", maxw=600); a.t("ONE HUNDRED", 500, 590, 66, "#7d3410", "serif")
    a.t("SAMPLE NOTE", 470, 130, 96, "#0b4a45", "black", maxw=700); a.t("மாதிரி நோட்டு", 1500, 122, 66, "#7d3410", "tamil")
    a.t("NOT MONEY  ·  VIDEO USE ONLY", 480, 790, 40, "#0b4a45", "uib")
    a.t("100", 1810, 745, 118, "#7d3410", "black")
    a.t("S&B 000100", 330, 700, 56, "#8f1f1a", "monob")
    c.set_line_width(2)
    for i in range(5):
        a.frame(24 + i * 7, 24 + i * 7, w - 48 - i * 14, h - 48 - i * 14, "#0b4a45" if i % 2 == 0 else "#b4541d", 2.6, 18, 0.9)
    for s in (0, 1):                       # border of small loops
        yy = 60 if not s else h - 60
    out = a.array(); n = clouds(w, h, 9, 3, 3)[..., None]; big = clouds(w, h, 420, 5, 3)[..., None]
    out[..., :3] = out[..., :3] * (0.95 + 0.07 * n) * (0.95 + 0.08 * big)
    return out


@pic("band", 1100, 380)
def p_band(a):
    a.c.set_source_rgb(*rgb("#e6dcc4")); a.c.paint()
    a.rect(0, 0, 1100, 44, "#b3261e"); a.rect(0, 336, 1100, 44, "#b3261e")
    a.t("₹10,000", 550, 160, 176, "#8f1f1a", "black"); a.t("100 × 100  ·  SAMPLE", 550, 282, 62, "#2a2a2c", "uib")
    out = a.array(); out[..., :3] *= 0.94 + 0.09 * clouds(1100, 380, 12, 1, 3)[..., None]
    return out


# ------------------------------------------------------------------ coin relief (height maps)
def soft(mask, r):
    """Rounded relief: rises over r pixels from the edge of a shape."""
    d = distance_transform_edt(mask > 0.5) + (mask > 0.5) * -0.5
    k = np.clip(d / r, 0, 1)
    return np.sqrt(np.clip(1 - (1 - k) ** 2, 0, 1))


def coin_relief(front):
    n = 1536; R = n / 2; A = Art(n, n); c = A.c; W = "#ffffff"
    if front:
        A.t("10", R, R + 10, 620, W, "times"); A.t("RUPEES", R, R + 300, 112, W, "arialb")
        A.t("₹", R, R - 320, 150, W, "arialb")
    else:                                  # sun over waves
        for k in range(24):
            q = TAU * k / 24; r0, r1 = 178, 300 if k % 2 == 0 else 250
            A.poly([(R + r0 * math.cos(q - 0.075), R + r0 * math.sin(q - 0.075)), (R + r1 * math.cos(q), R + r1 * math.sin(q)),
                    (R + r0 * math.cos(q + 0.075), R + r0 * math.sin(q + 0.075))], W)
        A.circle(R, R, 158, W)
    for k in range(20):                    # leaves on the outer ring, left and right
        for s in (-1, 1):
            q = math.radians(90 + s * (24 + k * 6.6)); rr = R * (0.795 if k % 2 else 0.86)
            if k < 11:
                c.save(); c.translate(R + rr * math.cos(q), R + rr * math.sin(q)); c.rotate(q + s * math.radians(62 if k % 2 else 118)); c.scale(62, 23)
                c.new_path(); c.arc(0, 0, 1, 0, TAU); c.restore(); A.col(W); c.fill()
    A.ring_text("SAMPLE COIN" if front else "SCARF AND BOLTS", R, R, R * 0.825, 122, W, "arialb", -90, track=8)
    A.circle(R, R + R * 0.825, 20, W)
    for k in range(96):
        q = TAU * k / 96; A.circle(R + R * 0.93 * math.cos(q), R + R * 0.93 * math.sin(q), 9.5, W)
    m = A.array()[..., 3]
    y, x = np.mgrid[0:n, 0:n]; r = np.hypot(x - R + 0.5, y - R + 0.5) / R
    h = 0.70 * soft(m, 20)
    if not front:
        disc = r < 158 / R; h = np.where(disc, 0.35 + 0.4 * np.sqrt(np.clip(1 - (r * R / 158) ** 2, 0, 1)), h)
    h = np.maximum(h, 0.0)
    h -= 0.35 * np.exp(-((r - 0.690) / 0.0045) ** 2)          # joint between the two metals
    h = np.maximum(h, 1.0 * (1 / (1 + np.exp(-(r - 0.962) / 0.0035))))     # raised rim
    return gaussian_filter((h + 0.4) / 1.4, 2.4)


@pic("coin_a", 0, 0)
def p_coin_a(a):
    return coin_relief(True)


@pic("coin_b", 0, 0)
def p_coin_b(a):
    return coin_relief(False)


# ------------------------------------------------------------------ bank card
CW, CH = 2140, 1350            # 85.6 x 54 mm, 25 px per mm


def card_art(a, height=False):
    c = a.c
    W = "#ffffff"
    if not height:
        a.grad(0, 0, CW, CH, [(0, "#0c2a63"), (0.5, "#12347c"), (1, "#0a1c49")]); c.paint()
        for j in range(46):                # flowing lines like water under the moon
            y0 = 520 + j * 26
            a.line([(x, y0 + (90 + j * 2) * math.sin(x / 420 + j * 0.075) + 40 * math.sin(x / 190 - j * 0.05)) for x in range(-20, CW + 21, 20)],
                   "#4f9be8" if j % 3 else "#7fd0ff", 3.2, 0.10 + 0.30 * (j / 46))
        g = cairo.RadialGradient(CW - 330, 240, 40, CW - 330, 240, 760)
        g.add_color_stop_rgba(0, 1, 0.80, 0.45, 0.32); g.add_color_stop_rgba(1, 1, 0.7, 0.3, 0); c.set_source(g); c.paint()
    if not height:
        c.save(); a.circle(196, 190, 74, "#ffd27a"); a.circle(226, 168, 66, "#0e2c68"); c.restore()       # crescent: nila = moon
        a.t("NILA BANK", 310, 190, 122, W, "uib", "left"); a.t("DEBIT", CW - 130, 190, 96, W, "uisb", "right")
        for i, r in enumerate((52, 92, 132, 172)):       # contactless waves
            c.new_path(); c.arc(700, 610, r, -0.72, 0.72); a.col(W, 0.92); c.set_line_width(19); c.stroke()
        a.t("VALID THRU", 1150, 1045, 38, "#c9d8f4", "uisb", "right"); a.t("SAMPLE", CW - 130, 1180, 108, "#ffd27a", "black", "right")
        a.t("not a real card", CW - 130, 1262, 44, "#c9d8f4", "ui", "right")
    a.t("0000  1234  5678  9010", 130, 890, 150, "#e9eef6", "monob", "left", maxw=1760)
    a.t("12/99", 1185, 1045, 88, "#e9eef6", "monob", "left"); a.t("YOUR NAME HERE", 130, 1180, 88, "#e9eef6", "monob", "left")


@pic("card", CW, CH)
def p_card(a):
    card_art(a)


@pic("card_h", CW, CH)
def p_card_h(a):
    """red = metal foil, green = height, blue = roughness"""
    card_art(a, True); m = a.array()[..., 3]
    h = soft(m, 7); b = gaussian_filter(m, 2.0)
    return np.dstack([b * 0.85, gaussian_filter(h, 3.2), 0.34 - 0.10 * b])


# chip contact plate: 13.0 x 11.8 mm
@pic("chip", 1950, 1770)
def p_chip(a):
    """Gold contacts of a card chip. red = metal, green = height, blue = roughness; the colour is made in the material."""
    c = a.c; w, h = a.w, a.h; W = "#ffffff"
    a.rr(20, 20, w - 40, h - 40, 260); a.col(W); c.fill()
    c.set_operator(cairo.OPERATOR_CLEAR)
    c.set_line_width(34); X0, X1 = 640, w - 640; Y = [h * 0.30, h * 0.5, h * 0.70]

    def st(*p):
        c.new_path(); c.move_to(*p[0]); [c.line_to(*q) if len(q) == 2 else c.curve_to(*q) for q in p[1:]]; c.stroke()
    # middle pad: a tall rounded shape; the side pads run into it
    a.rr(X0, 440, X1 - X0, h - 880, 190); c.stroke()
    for s in (-1, 1):
        e = 0 if s < 0 else w; xx = X0 if s < 0 else X1
        for y in (Y[0] + 80, Y[2] - 80):
            st((e, y), (xx + (0 if s < 0 else 0), y))
        st((w / 2 + s * 0, 0), (w / 2 + s * 0, 300), (w / 2, 380, w / 2 + s * 40, 440, w / 2 + s * 90, 440)) if s < 0 else None
    st((w / 2, h), (w / 2, h - 440))
    st((e - w, h * 0.5), (X0, h * 0.5)); st((X1, h * 0.5), (w, h * 0.5))
    m = a.array()[..., 3]
    hh = gaussian_filter(soft(m, 22), 4.0)
    n = clouds(w, h, 300, 4, 5); fine = clouds(w, h, 7, 9, 2)
    rough = 0.20 + 0.12 * n + 0.05 * fine + (1 - m) * 0.5
    r = random.Random(4); S = Art(w, h)     # hair scratches from card readers, mostly along the slot direction
    for _ in range(170):
        x, y = r.uniform(0, w), r.uniform(0, h); q = r.gauss(0, 0.16); ln = r.uniform(80, 700)
        S.line([(x, y), (x + ln * math.cos(q), y + ln * math.sin(q))], W, r.uniform(0.8, 2.2), r.uniform(0.15, 0.7))
    s = S.array()[..., 3] * m
    return np.dstack([m, hh * 0.96 - 0.05 * s, np.clip(rough + 0.25 * s, 0, 1)])


# ------------------------------------------------------------------ cash machine
@pic("atm_screen", 1200, 900)
def p_atm_screen(a):
    a.grad(0, 0, 0, 900, [(0, "#0d3b86"), (1, "#0a2358")]); a.c.paint()
    a.rect(0, 0, 1200, 130, "#ffffff"); a.circle(80, 65, 38, "#e7a02c"); a.circle(96, 54, 33, "#ffffff")
    a.t("NILA BANK", 145, 66, 62, "#0d3b86", "uib", "left"); a.t("10:24", 1150, 66, 46, "#0d3b86", "uisb", "right")
    a.t("வணக்கம்", 600, 215, 84, "#ffffff", "tamil"); a.t("Please select a service", 600, 312, 50, "#bcd4ff", "uisb")
    for i, (s, col) in enumerate((("Cash withdrawal", "#1fa05a"), ("Balance", "#2a6fd6"), ("Fast cash ₹500", "#2a6fd6"), ("Mini statement", "#2a6fd6"), ("Change PIN", "#2a6fd6"), ("Cancel", "#c23a32"))):
        x = 40 + (i % 2) * 575; y = 390 + (i // 2) * 165
        a.rect(x, y, 545, 135, col, 22); a.rect(x + 4, y + 4, 537, 60, "#ffffff", 18, 0.10); a.t(s, x + 272, y + 68, 54, "#ffffff", "uisb", maxw=490)


@pic("atm_sign", 1600, 420)
def p_atm_sign(a):
    a.grad(0, 0, 0, 420, [(0, "#1552b8"), (1, "#0b3a8c")]); a.c.paint()
    a.t("ATM", 470, 212, 330, "#ffffff", "black"); a.rect(870, 70, 7, 280, "#ffffff", 0, 0.7)
    a.circle(1235, 130, 62, "#ffc246"); a.circle(1262, 112, 55, "#134eaf"); a.t("NILA BANK", 1235, 260, 104, "#ffffff", "uib", maxw=620); a.t("24 HOURS", 1235, 350, 56, "#ffd98a", "uisb")


@pic("atm_front", 1000, 520)
def p_atm_front(a):
    a.grad(0, 0, 1000, 520, [(0, "#1552b8"), (1, "#0a2c6e")]); a.c.paint()
    for j in range(16):
        a.line([(x, 200 + j * 24 + 50 * math.sin(x / 190 + j * 0.12)) for x in range(0, 1001, 20)], "#7fb8ff", 3, 0.25)
    a.circle(150, 120, 60, "#ffc246"); a.circle(176, 103, 53, "#1550b4"); a.t("NILA BANK", 250, 122, 104, "#ffffff", "uib", "left")
    a.t("Any time money", 100, 420, 62, "#dbe8ff", "uisb", "left")


# ------------------------------------------------------------------ city map
def map_art(a, scale=1.0, dark=False, route=True, seed=5):
    """Invented town map: river, parks, blocks, main roads and a blue route."""
    c = a.c; w, h = a.w, a.h; k = scale; r = random.Random(seed)
    land, block, road, main, edge, park, water = ("#eef0ec", "#e3e4e0", "#ffffff", "#ffd978", "#d9a93c", "#bfe3b4", "#9cd0f2")
    a.rect(0, 0, w, h, land)
    c.save(); c.translate(w / 2, h / 2); c.rotate(-0.16); D_ = int(max(w, h) * 0.85)
    g = 118 * k; cols = int(D_ / g) + 2
    for i in range(-cols, cols):
        for j in range(-cols, cols):
            x, y = i * g, j * g * 0.8
            q = r.random()
            if q < 0.09:
                a.rect(x + 7 * k, y + 7 * k, g - 14 * k, g * 0.8 - 14 * k, park, 8 * k)
                for _ in range(6):
                    a.circle(x + r.uniform(18, 100) * k, y + r.uniform(18, 76) * k, 7 * k, "#8cc98a", 0.8)
            else:
                xx = x + 8 * k
                while xx < x + g - 24 * k:                 # houses
                    bw = r.uniform(18, 40) * k
                    for yy in (y + 8 * k, y + g * 0.4 + 2 * k):
                        a.rect(xx, yy, min(bw, x + g - 8 * k - xx), g * 0.4 - 12 * k, "#dcdcd6" if r.random() < 0.7 else "#d2d4d8", 3 * k)
                    xx += bw + 4 * k
    for i in range(-cols, cols):
        a.line([(i * g, -D_), (i * g, D_)], "#cfd2cf", 13 * k); a.line([(-D_, i * g * 0.8), (D_, i * g * 0.8)], "#cfd2cf", 13 * k)
    for i in range(-cols, cols):
        a.line([(i * g, -D_), (i * g, D_)], road, 10 * k); a.line([(-D_, i * g * 0.8), (D_, i * g * 0.8)], road, 10 * k)
    riv = [(-D_ + t * 2 * D_ / 60, 330 * k + 90 * k * math.sin(t / 7.0) + (t - 30) * 9 * k) for t in range(61)]
    a.line(riv, "#83bfe6", 96 * k); a.line(riv, water, 86 * k)
    for p in ([(-2 * g, -D_), (-2 * g, D_)], [(2 * g, -D_), (2 * g, D_)], [(-D_, -1.6 * g), (D_, -1.6 * g)]):
        a.line(p, edge, 28 * k); a.line(p, main, 22 * k)
    c.restore()


def place(a, x, y, k=1.0):
    """The same turned grid as in map_art: (columns, rows) → pixels."""
    g = 118 * k; X, Y = x * g, y * g * 0.8; q = -0.16
    return a.w / 2 + X * math.cos(q) - Y * math.sin(q), a.h / 2 + X * math.sin(q) + Y * math.cos(q)


@pic("gps", 960, 2000)
def p_gps(a):
    k = 1.55; map_art(a, k)
    path = [place(a, *p, k) for p in ((-1, 9), (-1, 5), (-2, 5), (-2, 3), (1, 3), (1, 0))]
    a.line(path, "#0a3fa8", 44); a.line(path, "#2f7bff", 32); a.line(path, "#7fb2ff", 6, 0.8)
    a.circle(*path[-1], 26, "#ffffff")
    a.rect(36, 120, 888, 250, "#0c6b4a", 44); a.t("200 m", 300, 200, 92, "#ffffff", "uib", "left"); a.t("Turn right · Beach Road", 300, 300, 50, "#d2f1e3", "uisb", "left", maxw=590)
    a.line([(130, 310), (130, 230), (220, 230)], "#ffffff", 24); a.poly([(212, 176), (276, 230), (212, 284)], "#ffffff")
    a.t("10:24", 120, 62, 46, "#1b1f24", "uib")
    for i in range(4):
        a.rect(770 + i * 15, 72 - 10 - i * 7, 10, 10 + i * 7, "#1b1f24", 2)
    a.frame(842, 46, 60, 30, "#1b1f24", 4, 8); a.rect(848, 52, 40, 18, "#1b1f24", 4)
    a.rect(0, 1700, 960, 300, "#ffffff", 0); a.t("12 min", 60, 1790, 110, "#0c8a4d", "uib", "left"); a.t("5.4 km  ·  10:36", 60, 1900, 54, "#59626c", "uisb", "left")
    a.rect(690, 1750, 220, 130, "#d63a30", 65); a.t("Exit", 800, 1815, 60, "#ffffff", "uib"); a.rect(330, 1968, 300, 10, "#1b1f24", 5)


@pic("map", 1600, 1600)
def p_map(a):
    map_art(a, 1.5, seed=9)
    p = [place(a, *q, 1.5) for q in ((-4, 5), (-4, 3), (-2, 3), (-2, 0), (0, 0))]
    a.line(p, "#0a3fa8", 34); a.line(p, "#2f7bff", 24); a.circle(*p[0], 24, "#ffffff"); a.circle(*p[0], 15, "#2f7bff")
    out = a.array()                         # paper folds
    x = np.arange(1600) / 1600; sh = np.ones((1600, 1600), np.float32)
    for q in (0.25, 0.5, 0.75):
        s = 1 if q != 0.5 else -1
        d = x - q; f_ = -0.13 * np.exp(-(d / 0.0022) ** 2) + s * 0.05 * np.sign(d) * np.exp(-np.abs(d) / 0.06)
        sh += f_[None, :]
        if q == 0.5:
            sh += f_[:, None]
    out[..., :3] *= (sh * (0.97 + 0.05 * clouds(1600, 1600, 14, 2, 3)))[..., None]
    return out


# ------------------------------------------------------------------ dials, calendar, book, magnifier page
@pic("stopwatch", 1400, 1400)
def p_stopwatch(a):
    a.rect(0, 0, 1400, 1400, "#f4f3ee"); C_ = 700
    for i in range(300):
        q = TAU * i / 300; big = i % 25 == 0; mid = i % 5 == 0
        r0 = 540 if big else 575 if mid else 600
        a.line([(C_ + r0 * math.sin(q), C_ - r0 * math.cos(q)), (C_ + 640 * math.sin(q), C_ - 640 * math.cos(q))], "#17191c", 13 if big else 6 if mid else 2.6)
    for i in range(1, 13):
        q = TAU * i / 12; a.t(str(i * 5), C_ + 458 * math.sin(q), C_ - 458 * math.cos(q), 118, "#17191c", "arialb")
    a.circle(C_, 455, 150, "#e9e7df"); a.circle(C_, 455, 150, "#17191c", 1, 4)
    for i in range(30):
        q = TAU * i / 30; r0 = 112 if i % 5 == 0 else 128
        a.line([(C_ + r0 * math.sin(q), 455 - r0 * math.cos(q)), (C_ + 144 * math.sin(q), 455 - 144 * math.cos(q))], "#17191c", 5 if i % 5 == 0 else 2.5)
    for i in range(1, 4):
        q = TAU * i / 3; a.t(str(i * 10), C_ + 82 * math.sin(q), 455 - 82 * math.cos(q), 40, "#17191c", "arialb")
    a.t("SCARF & BOLTS", C_, 900, 46, "#17191c", "uisb"); a.t("1/5 SECOND", C_, 965, 32, "#b3261e", "uib")


@pic("gauge", 1400, 1400)
def p_gauge(a):
    a.rect(0, 0, 1400, 1400, "#f6f5f1"); C_ = 700; A0, SP = -135, 270      # 0..10 bar over 270 degrees
    P = lambda v, r: (C_ + r * math.sin(math.radians(A0 + SP * v / 10)), C_ - r * math.cos(math.radians(A0 + SP * v / 10)))   # noqa: E731
    for v0, v1, col in ((0, 6, "#2f9e57"), (6, 8, "#eab42c"), (8, 10, "#cf2f27")):
        a.c.new_path(); a.c.arc(C_, C_, 585, math.radians(A0 + SP * v0 / 10 - 90), math.radians(A0 + SP * v1 / 10 - 90)); a.col(col)
        a.c.set_line_cap(cairo.LINE_CAP_BUTT); a.c.set_line_width(52); a.c.stroke()
    for i in range(101):
        v = i / 10; big = i % 10 == 0; mid = i % 5 == 0
        a.line([P(v, 470 if big else 500 if mid else 522), P(v, 556)], "#15171a", 15 if big else 8 if mid else 4)
    for v in range(0, 11, 2):
        a.t(str(v), *P(v, 375), 128, "#15171a", "arialb")
    a.t("bar", C_, 505, 104, "#15171a", "uib"); a.t("PRESSURE", C_, 960, 62, "#15171a", "uisb"); a.t("CLASS 1.0", C_, 1040, 38, "#5a5f66", "uisb"); a.t("அழுத்தம்", C_, 1130, 66, "#15171a", "tamil")


@pic("calendar", 1600, 1200)
def p_calendar(a):
    a.rect(0, 0, 1600, 1200, "#fbfaf7"); a.grad(0, 0, 1600, 300, [(0, "#c8322a"), (1, "#a6201d")]); a.c.rectangle(0, 0, 1600, 300); a.c.fill()
    a.t("MARCH", 90, 178, 170, "#ffffff", "black", "left"); a.t("மார்ச்", 1510, 182, 104, "#ffd9c9", "tamil", "right")
    days = ["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"]; cw = 1480 / 7
    for i, d in enumerate(days):
        a.t(d, 60 + cw * (i + 0.5), 365, 56, "#c8322a" if i == 0 else "#3b4048", "uib")
    a.line([(70, 415), (1530, 415)], "#3b4048", 4)
    for n in range(31):
        i = n % 7; j = n // 7; x, y = 60 + cw * (i + 0.5), 490 + j * 147
        if n + 1 == 18:
            a.circle(x, y, 68, "#c8322a")
        a.t(str(n + 1), x, y, 96, "#ffffff" if n + 1 == 18 else "#c8322a" if i == 0 else "#22262c", "uib")
        if n + 1 in (5, 11, 27):
            a.circle(x, y + 58, 8, "#2a6fd6")


@pic("book", 1200, 1700)
def p_book(a):
    """Cover print: gold foil on cloth. Saved as a mask (white = foil)."""
    c = a.c; W = "#ffffff"
    a.frame(80, 80, 1040, 1540, W, 9, 26); a.frame(108, 108, 984, 1484, W, 4, 18)
    a.t("HOW", 600, 330, 210, W, "serif"); a.t("THINGS", 600, 540, 210, W, "serif", maxw=860); a.t("WORK", 600, 750, 210, W, "serif")
    for x, y, r, n in ((500, 1130, 190, 18), (748, 1258, 114, 11)):      # two gears
        p = []; m = r * 2 / n
        for i in range(n):
            for u, q in ((0.0, r - m * 0.6), (0.18, r - m * 0.6), (0.30, r + m * 0.45), (0.58, r + m * 0.45), (0.70, r - m * 0.6)):
                t = TAU * (i + u) / n; p.append((x + q * math.cos(t), y + q * math.sin(t)))
        a.line(p, W, 9, close=True); a.circle(x, y, r * 0.55, W, 1, 7); a.circle(x, y, r * 0.20, W)
        for k in range(5):
            t = TAU * k / 5 + 0.3; a.line([(x + r * 0.2 * math.cos(t), y + r * 0.2 * math.sin(t)), (x + r * 0.55 * math.cos(t), y + r * 0.55 * math.sin(t))], W, 11)
    a.t("SCARF AND BOLTS", 600, 1500, 62, W, "serif")


@pic("spine", 260, 1700)
def p_spine(a):
    c = a.c; W = "#ffffff"
    for y in (120, 150, 1550, 1580):
        a.rect(20, y, 220, 9, W)
    c.save(); c.translate(130, 850); c.rotate(math.pi / 2); a.t("HOW THINGS WORK", 0, 0, 104, W, "serif", maxw=1180); c.restore()


@pic("page", 1600, 1600)
def p_page(a):
    a.rect(0, 0, 1600, 1600, "#f3efe4")
    a.t("How things work", 110, 150, 120, "#1d1f22", "serif", "left"); a.line([(110, 245), (1490, 245)], "#1d1f22", 5)
    words = ("Small parts tell the whole story. Look at a screw and you see a slope wrapped around a rod; look at a gear and you see many levers that take "
             "turns. A lens bends light, so a tiny letter looks big. Every machine around us is made from a few simple ideas used again and again, and each "
             "one can be understood by looking closely and asking why it is there. ").split()
    y = 325; i = 0
    while y < 1530:
        ln = ""
        while typo.width(ln + " " + words[i % len(words)], 58, "serifr") < 1370:
            ln = (ln + " " + words[i % len(words)]).strip(); i += 1
        a.t(ln, 110, y, 58, "#232529", "serifr", "left"); y += 88
    out = a.array(); out[..., :3] *= 0.95 + 0.06 * clouds(1600, 1600, 10, 2, 3)[..., None]
    return out


@pic("shift", 700, 700)
def p_shift(a):
    W = "#ffffff"; xs = (170, 350, 530)
    for x in xs:
        a.line([(x, 215), (x, 485)], W, 20)
    a.line([(170, 350), (530, 350)], W, 20)
    for s, x, y in (("1", 170, 135), ("3", 350, 135), ("5", 530, 135), ("2", 170, 570), ("4", 350, 570), ("R", 530, 570)):
        a.t(s, x, y, 128, W, "arialb")


if __name__ == "__main__":
    # the Reed-Solomon code against the well known HELLO WORLD example (version 1-Q)
    assert rs([32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236], 13) == [168, 72, 22, 82, 217, 54, 156, 0, 46, 15, 180, 122, 16]
    for name in sys.argv[1:] or list(PICS):
        fn, w, h = PICS[name]
        A = Art(max(w, 1), max(h, 1)); out = fn(A)
        save(name, A.array() if out is None else out)
