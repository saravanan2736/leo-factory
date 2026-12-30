"""The look of the Shorts: the library of realistic 3D clips and places, camera, glass panels, titles, captions.
reel_scenes.py builds the scenes from these pieces and reel.py turns them into a video.

Frame: 1080 x 1920. Titles y 150-400, the object 420-1190 (it stands on the floor at FLOOR), captions 1230-1440.
Below 1480 YouTube covers the picture with the channel name and buttons.
"""
import functools
import io
import json
import math
import os
import random
import re
import zipfile
from collections import OrderedDict
from pathlib import Path

import cairo
import numpy as np
from PIL import Image

import typo as T

W, H = 1080, 1920
MID, FLOOR, CAP_Y = 540, 1170, 1335
TAU = 2 * math.pi
WHITE, INK = (1, 1, 1), (0.015, 0.02, 0.035)
RED, GREEN, YELLOW = (1.0, 0.25, 0.22), (0.25, 0.92, 0.50), (1.0, 0.80, 0.16)
CYAN, ORANGE, SOFT = (0.32, 0.84, 1.0), (1.0, 0.56, 0.16), (0.80, 0.86, 0.93)
LIB = Path(os.environ.get("REEL_LIB") or Path(__file__).resolve().parent / "library")

# colour mood of one Short: studio picture, accent, second colour
MOODS = {"blue": ("studio_blue", (0.30, 0.74, 1.0), (1.0, 0.74, 0.18)), "teal": ("studio_teal", (0.22, 0.92, 0.84), (1.0, 0.62, 0.22)),
         "violet": ("studio_violet", (0.76, 0.56, 1.0), (1.0, 0.72, 0.26)), "amber": ("studio_amber", (1.0, 0.66, 0.18), (0.40, 0.84, 1.0)),
         "red": ("studio_red", (1.0, 0.40, 0.34), (1.0, 0.80, 0.24)), "green": ("studio_green", (0.36, 0.94, 0.55), (1.0, 0.78, 0.24)),
         "steel": ("studio_steel", (1.0, 0.58, 0.18), (0.46, 0.80, 1.0)), "grey": ("studio_grey", (0.20, 0.58, 1.0), (1.0, 0.56, 0.14))}


# ------------------------------------------------------------------ maths
def clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def lerp(a, b, k):
    return a + (b - a) * k


def ramp(v, a, b):
    return clamp((v - a) / max(b - a, 1e-6))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def out(x, p=4):
    """Fast start, soft landing."""
    return 1 - (1 - clamp(x)) ** p


def spring(t, dur=0.55, over=0.08):
    """0 → 1 with one small, physical-looking overshoot."""
    if t <= 0:
        return 0.0
    x = t / dur
    return 1.0 if x >= 1.6 else 1 - math.exp(-5.2 * x) * math.cos(x * TAU * 0.62) * (1 if x < 0.4 else 1 + over)


def mix(a, b, k):
    return tuple(p + (q - p) * k for p, q in zip(a, b))


# ------------------------------------------------------------------ pictures
class Cache:
    """Decoded pictures, oldest thrown away first."""
    def __init__(self, mb):
        self.d, self.size, self.max = OrderedDict(), 0, mb * 1e6

    def get(self, key, make):
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key][0]
        s = make()
        n = s.get_stride() * s.get_height() if s else 0
        self.d[key] = (s, n); self.size += n
        while self.size > self.max and len(self.d) > 2:
            self.size -= self.d.popitem(last=False)[1][1]
        return s


CACHE = Cache(int(os.environ.get("REEL_CACHE_MB", 700)))


def to_surface(im):
    """PIL picture → cairo surface."""
    if im.mode != "RGBA":
        a = np.asarray(im.convert("RGB"))
        buf = np.empty((*a.shape[:2], 4), np.uint8); buf[..., :3] = a[..., ::-1]; buf[..., 3] = 255
    else:
        a = np.asarray(im)
        al = a[..., 3:4].astype(np.uint16)
        buf = np.empty(a.shape, np.uint8); buf[..., :3] = ((a[..., 2::-1].astype(np.uint16) * al + 127) // 255); buf[..., 3] = a[..., 3]
    h, w = buf.shape[:2]
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    d = np.ndarray((h, w, 4), np.uint8, s.get_data(), strides=(s.get_stride(), 4, 1)); d[:] = buf; s.mark_dirty()
    return s


class Clip:
    """One 3D object: numbered WebP pictures in a zip (or folder) plus info.json."""
    def __init__(self, path):
        self.path, self.zip = path, None
        self.info = json.loads(self._read("info.json"))
        i = self.info
        self.n, self.size, self.loop, self.ground = i["frames"], i["size"], i["loop"], i["ground"]
        self.add = i.get("blend") == "add"
        self.box = i.get("box") or [0.07, 0.07, 0.93, 0.93]
        self.fps = i.get("fps", 30)

    def _read(self, name):
        if self.path.is_dir():
            return (self.path / name).read_bytes()
        if self.zip is None:
            self.zip = zipfile.ZipFile(self.path)
        return self.zip.read(name)

    def index(self, t, rate=1.0, phase=0.0):
        """Which picture belongs to time t: mechanisms run round and round, the others turn gently left and right."""
        if self.n <= 1:
            return 0
        if self.loop:
            return int(t * self.fps * rate + phase * self.n) % self.n
        return int(round((0.5 + 0.5 * math.sin(t * TAU / 8.5 * rate + phase * TAU)) * (self.n - 1)))

    def surface(self, i, need):
        """Picture i, decoded no larger than needed for this many pixels on screen."""
        lv = 1
        while self.size / (lv * 2) >= need * 0.98 and lv < 4:
            lv *= 2

        def make():
            im = Image.open(io.BytesIO(self._read(f"{i:03d}.webp")))
            im = im.convert("RGB" if self.add else "RGBA")
            if lv > 1:
                im = im.resize((self.size // lv, self.size // lv), Image.BOX, reducing_gap=None)
            return to_surface(im)
        return CACHE.get((str(self.path), i, lv), make), lv


_CLIPS = {}
ALIAS = {"bolt": "lightning", "rain_cloud": "cloud_rain", "globe": "earth", "world": "earth", "money": "cash", "rupee": "coin", "upi": "phone_pay",
         "light": "bulb", "lamp": "bulb", "person": "user", "people": "user", "human": "user", "sound": "speaker", "boat": "ship",
         "aeroplane": "plane", "airplane": "plane", "flight": "plane", "motorbike": "bike", "motorcycle": "bike", "mobile": "phone",
         "smartphone": "phone", "computer": "screen", "laptop": "screen", "television": "tv", "electricity": "pylon", "power": "plug",
         "temperature": "thermometer", "cell_tower": "tower", "signal": "tower", "location": "gps", "map": "gps", "medicine": "pill",
         "germ": "virus", "bacteria": "virus", "ice_cube": "ice", "cold": "snow", "heat": "fire", "hot": "fire", "gas": "balls", "air": "wind",
         "river": "water", "sea": "ocean", "hill": "mountain", "bicycle": "bike", "petrol": "fuel", "diesel": "fuel", "time": "clock",
         "home": "house", "city": "house", "storm": "lightning", "vaccine": "syringe", "pressure_cooker": "cooker", "stove": "cooker",
         "water_purifier": "purifier", "ro": "purifier", "led_bulb": "led", "ups": "battery_full", "chipset": "board", "power_supply": "psu",
         "vrm": "board", "io": "board", "laptop_screen": "screen", "auto_rickshaw": "auto", "rickshaw": "auto", "switchboard": "switch",
         "cable": "fiber", "chip": "cpu", "processor": "cpu", "graphics": "gpu", "harddisk": "hdd", "hard_disk": "hdd", "cloud_server": "server",
         "wallet": "card", "atm_card": "card", "notes": "cash", "lungs": "heart", "cells": "blood", "seed": "plant", "leaf": "plant"}
# if an object is missing from the library, show the closest one
NEAR = {"rain": "cloud_rain", "cloud_rain": "cloud", "lightning": "cloud_rain", "ev": "car", "bus": "truck", "truck": "bus", "auto": "bike",
        "wheel": "brake", "motor": "gear", "engine": "gear", "wifi": "router", "router": "server", "internet": "server", "app": "phone",
        "phone_pay": "phone", "monitor": "screen", "screen": "phone", "tv": "screen", "radio": "speaker", "charger": "plug", "switch": "plug",
        "plug": "bulb", "led": "bulb", "battery_cut": "battery", "battery_full": "battery", "battery": "bulb", "tap": "pipe", "water": "drop",
        "drop": "water", "ice": "snow", "ocean": "water", "star": "sun", "planet": "moon", "cell": "blood", "blood": "heart", "antibody": "virus",
        "syringe": "pill", "plant": "tree", "cache": "cpu", "bios": "cpu", "cpu_die": "cpu", "cooler": "gpu", "psu": "board", "usb": "ssd",
        "printer": "screen", "mouse": "keyboard", "keyboard": "screen", "camera": "phone", "cash": "coin", "coin": "card", "atm": "card",
        "bank": "card", "qr": "phone", "card_chip": "card", "lock": "card", "user": "phone", "balls": "molecule", "crystal": "molecule",
        "dna": "molecule", "earth_cut": "earth", "transformer": "pylon", "pylon": "tower", "factory": "turbine", "turbine": "solar",
        "house": "bulb", "cooker": "food", "food": "water", "purifier": "tap", "ac_out": "ac", "thermometer": "fire", "fire": "sun",
        "wind": "turbine", "clock": "gear", "eye_cut": "eye", "ear_cut": "ear", "fiber": "router", "ethernet": "router", "server": "screen"}


def clip(kind, depth=0):
    """The library object for a name used in a script (closest match if it has not been made)."""
    k = re.sub(r"[^a-z0-9]+", "_", str(kind or "").strip().lower()).strip("_")
    k = ALIAS.get(k, k)
    if k not in _CLIPS:
        p = next((q for q in (LIB / "props" / f"{k}.zip", LIB / "props" / k) if q.exists()), None)
        _CLIPS[k] = Clip(p) if p else None
    if _CLIPS[k] is None and k.startswith("eng_") and k != "eng_run":
        return clip("eng_run", depth + 1)
    if _CLIPS[k] is None and depth < 6 and k in NEAR:
        return clip(NEAR[k], depth + 1)
    return _CLIPS[k]


def exact(kind):
    k = ALIAS.get(kind, kind)
    return (LIB / "props" / f"{k}.zip").exists() or (LIB / "props" / k).exists()


@functools.lru_cache(None)
def place(name):
    for n in (name, "studio_blue"):
        p = LIB / "bg" / f"{n}.webp"
        if p.exists():
            return to_surface(Image.open(p))
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1240, 2200); c = cairo.Context(s)
    g = cairo.LinearGradient(0, 0, 0, 2200); g.add_color_stop_rgb(0, 0.05, 0.10, 0.24); g.add_color_stop_rgb(1, 0.01, 0.02, 0.05)
    c.set_source(g); c.paint()
    return s


@functools.lru_cache(64)
def glow_sprite(rgb):
    n = 256
    y, x = np.mgrid[0:n, 0:n]; r = np.hypot(x - n / 2 + 0.5, y - n / 2 + 0.5) / (n / 2)
    v = np.clip(1 - r, 0, 1) ** 2.4
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, n, n)
    d = np.ndarray((n, n, 4), np.uint8, s.get_data(), strides=(s.get_stride(), 4, 1))
    for i, q in enumerate((rgb[2], rgb[1], rgb[0], 1.0)):
        d[..., i] = np.clip(v * q * 255, 0, 255)
    s.mark_dirty()
    return s


def glow(c, x, y, r, rgb, a=0.5, ry=None):
    """Soft light added to the picture."""
    if a <= 0.004 or r < 1:
        return
    s = glow_sprite(tuple(round(v, 2) for v in rgb))
    c.save(); c.set_operator(cairo.OPERATOR_ADD); c.translate(x, y); c.scale(r / 128, (ry or r) / 128)
    c.set_source_surface(s, -128, -128); c.get_source().set_filter(cairo.FILTER_BILINEAR); c.paint_with_alpha(min(1, a)); c.restore()


# ------------------------------------------------------------------ one object on the set
def prop(c, kind, x, y, size, t, a=1.0, rate=1.0, phase=0.0, dim=0.0, floor=True, bob=6.0, index=None, rot=0.0, reflect=0.0):
    """Paint an object so its longest side is size pixels. y = where its foot stands (things that stand) or its centre
    (things that fly, or floor=False). dim darkens it. Returns (left, top, right, bottom) of the object on screen."""
    k = clip(kind)
    if k is None or a <= 0.003:
        return (x - size / 2, y - size, x + size / 2, y)
    x0, y0, x1, y1 = (v * k.size for v in k.box)
    bw, bh = x1 - x0, y1 - y0
    s = size / max(bw, bh)
    surf, lv = k.surface(k.index(t, rate, phase) if index is None else index, k.size * s)
    stand = k.ground and floor
    if not stand:
        y += bob * math.sin(t * 1.5 + phase * 9)
    cx, cy = (x0 + x1) / 2, (y1 if stand else (y0 + y1) / 2)
    c.save(); c.translate(x, y)
    if rot:
        c.rotate(rot)
    c.scale(s * lv, s * lv)
    if reflect > 0 and stand:          # the shiny floor mirrors its foot
        c.save(); c.translate(0, (y1 - cy) / lv); c.scale(1, -1); c.translate(0, -(y1 - cy) / lv)
        c.set_source_surface(surf, -cx / lv, -cy / lv); c.get_source().set_filter(cairo.FILTER_BILINEAR)
        g = cairo.LinearGradient(0, -bh * 0.30 / lv, 0, 0); g.add_color_stop_rgba(0, 0, 0, 0, 0); g.add_color_stop_rgba(1, 0, 0, 0, reflect * a)
        c.mask(g); c.restore()
    if k.add:
        c.set_operator(cairo.OPERATOR_ADD)
    c.set_source_surface(surf, -cx / lv, -cy / lv); c.get_source().set_filter(cairo.FILTER_BILINEAR); c.paint_with_alpha(min(1, a))
    if dim > 0 and not k.add:
        c.set_source_rgba(0.0, 0.005, 0.02, min(1, dim) * a); c.mask_surface(surf, -cx / lv, -cy / lv)
    c.restore()
    return (x + (x0 - cx) * s, y + (y0 - cy) * s, x + (x1 - cx) * s, y + (y1 - cy) * s)


# ------------------------------------------------------------------ glass panels, arrows, lines
def rrect(c, x, y, w, h, r):
    r = max(0.0, min(r, w / 2, h / 2)); c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0); c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi); c.arc(x + r, y + r, r, math.pi, 1.5 * math.pi); c.close_path()


def panel(c, x, y, w, h, a=1.0, r=26, edge=None, tint=None, k=0.66):
    """Dark smoked glass with a bright upper edge."""
    if a <= 0:
        return
    rrect(c, x + 2, y + 10, w, h, r); c.set_source_rgba(0, 0, 0, 0.28 * a); c.fill()
    rrect(c, x, y, w, h, r)
    base = tint or (0.035, 0.05, 0.085)
    g = cairo.LinearGradient(x, y, x + w * 0.25, y + h)
    g.add_color_stop_rgba(0, *mix(base, WHITE, 0.10), (k + 0.02) * a); g.add_color_stop_rgba(0.5, *base, (k + 0.08) * a); g.add_color_stop_rgba(1, *mix(base, (0, 0, 0), 0.4), (k + 0.14) * a)
    c.set_source(g); c.fill_preserve()
    g = cairo.LinearGradient(0, y, 0, y + h); e = edge or WHITE
    g.add_color_stop_rgba(0, *e, (0.85 if edge else 0.42) * a); g.add_color_stop_rgba(0.45, *e, (0.40 if edge else 0.12) * a); g.add_color_stop_rgba(1, *e, (0.55 if edge else 0.16) * a)
    c.set_source(g); c.set_line_width(2.4); c.stroke()


def chip(c, text, x, y, w, a, accent, mark="dot", size=40, h=84, rgb=WHITE):
    """One fact in a glass bar: slides in and lights up."""
    if a <= 0:
        return
    k = out(a); xx = x - 60 * (1 - k)
    panel(c, xx, y - h / 2, w, h, min(1, a * 2.2), 22)
    rrect(c, xx, y - h / 2 + 14, 8, h - 28, 4); c.set_source_rgba(*accent, min(1, a * 2.2)); c.fill()
    cx = xx + 48
    if mark == "check":
        c.arc(cx, y, 19, 0, TAU); c.set_source_rgba(*accent, k); c.fill()
        c.move_to(cx - 9, y + 1); c.line_to(cx - 2, y + 8); c.line_to(cx + 10, y - 7); c.set_source_rgba(*INK, k); c.set_line_width(5); c.set_line_cap(cairo.LINE_CAP_ROUND); c.stroke()
    elif mark == "cross":
        c.arc(cx, y, 19, 0, TAU); c.set_source_rgba(*RED, k); c.fill()
        c.move_to(cx - 7, y - 7); c.line_to(cx + 7, y + 7); c.move_to(cx + 7, y - 7); c.line_to(cx - 7, y + 7); c.set_source_rgba(1, 1, 1, k); c.set_line_width(5); c.set_line_cap(cairo.LINE_CAP_ROUND); c.stroke()
    elif mark == "dot":
        glow(c, cx, y, 34, accent, 0.5 * k); c.arc(cx, y, 9, 0, TAU); c.set_source_rgba(*accent, k); c.fill()
    else:
        c.arc(cx, y, 24, 0, TAU); c.set_source_rgba(*accent, k); c.fill(); T.draw(c, str(mark), cx, y, 32, INK, k)
    T.draw(c, str(text), xx + 88, y, size, rgb, k, "bold", "left", maxw=w - 88 - 30)


def tag(c, text, x, y, a, accent, size=38, fill=False, maxw=900):
    """Label in a small glass pill, centred on (x, y)."""
    if a <= 0 or not text:
        return
    k = out(a); s = size * min(1, (maxw - 60) / max(1, T.width(str(text), size, "bold")))
    w, h = T.width(str(text), s, "bold") + 60, s * 1.85
    c.save(); c.translate(x, y); c.scale(0.86 + 0.14 * k, 0.86 + 0.14 * k)
    if fill:
        rrect(c, -w / 2 + 2, -h / 2 + 7, w, h, h / 2); c.set_source_rgba(0, 0, 0, 0.3 * k); c.fill()
        rrect(c, -w / 2, -h / 2, w, h, h / 2); g = cairo.LinearGradient(0, -h / 2, 0, h / 2)
        g.add_color_stop_rgba(0, *mix(accent, WHITE, 0.25), k); g.add_color_stop_rgba(1, *mix(accent, (0, 0, 0), 0.18), k); c.set_source(g); c.fill()
        T.draw(c, str(text), 0, 0, s, INK, k, "bold")
    else:
        panel(c, -w / 2, -h / 2, w, h, k, h / 2, accent); T.draw(c, str(text), 0, 0, s, WHITE, k, "bold")
    c.restore()


def beam(c, pts, rgb, a=1.0, w=5.0, core=True):
    """Glowing line."""
    if a <= 0 or len(pts) < 2:
        return
    c.save(); c.set_operator(cairo.OPERATOR_ADD); c.set_line_join(cairo.LINE_JOIN_ROUND); c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
    for k, al in ((5.2, 0.07), (3.0, 0.12), (1.7, 0.28)):
        c.set_source_rgba(*[v * al * a for v in rgb], 1); c.set_line_width(w * k); c.stroke_preserve()
    c.set_source_rgba(*[v * a for v in (mix(rgb, WHITE, 0.55) if core else rgb)], 1); c.set_line_width(w); c.stroke(); c.restore()


def arrow3d(c, x0, y0, x1, y1, rgb, a=1.0, w=44):
    """Thick arrow shaded like a glossy solid."""
    L = math.hypot(x1 - x0, y1 - y0)
    if L < w * 0.9 or a <= 0:
        return
    hd = min(w * 1.55, L * 0.6)
    c.save(); c.translate(x0, y0); c.rotate(math.atan2(y1 - y0, x1 - x0))

    def shape(o=0.0):
        c.move_to(0, -w * 0.30 + o); c.line_to(L - hd, -w * 0.30 + o); c.line_to(L - hd, -w * 0.86 + o); c.line_to(L, o); c.line_to(L - hd, w * 0.86 + o)
        c.line_to(L - hd, w * 0.30 + o); c.line_to(0, w * 0.30 + o); c.close_path()
    shape(10); c.set_source_rgba(0, 0, 0, 0.30 * a); c.set_line_join(cairo.LINE_JOIN_ROUND); c.set_line_width(8); c.fill_preserve(); c.stroke()
    shape(); g = cairo.LinearGradient(0, -w * 0.86, 0, w * 0.86)
    for k, m, q in ((0, WHITE, 0.45), (0.32, WHITE, 0.12), (0.5, rgb, 0), (0.78, (0, 0, 0), 0.32), (1, (0, 0, 0), 0.50)):
        g.add_color_stop_rgba(k, *mix(rgb, m, q), a)
    c.set_source(g); c.set_line_width(7); c.fill_preserve(); c.stroke()
    c.move_to(4, -w * 0.17); c.line_to(L - hd, -w * 0.17); c.set_source_rgba(1, 1, 1, 0.55 * a); c.set_line_width(3.5); c.set_line_cap(cairo.LINE_CAP_ROUND); c.stroke()
    c.restore()


def tube(c, pts, rgb, w, a=1.0):
    """Cable or pipe with a highlight along it."""
    c.save(); c.set_line_join(cairo.LINE_JOIN_ROUND); c.set_line_cap(cairo.LINE_CAP_ROUND)

    def path(dx, dy):
        c.move_to(pts[0][0] + dx, pts[0][1] + dy)
        for p in pts[1:]:
            c.line_to(p[0] + dx, p[1] + dy)
    path(3, 9); c.set_source_rgba(0, 0, 0, 0.35 * a); c.set_line_width(w * 1.1); c.stroke()
    for k, m, q, d in ((1.0, (0, 0, 0), 0.55, 0), (0.74, rgb, 0.0, -0.05), (0.42, WHITE, 0.22, -0.12), (0.14, WHITE, 0.75, -0.19)):
        path(d * w, d * w); c.set_source_rgba(*mix(rgb, m, q), a); c.set_line_width(w * k); c.stroke()
    c.restore()


def metal_text(c, s, x, y, size, a=1.0, maxw=None, rgb=None, t=0.0, style="title"):
    """Big number or word in brushed bright metal (or glowing colour), with a light sweeping over it."""
    if a <= 0:
        return
    top, bot = (mix(rgb, WHITE, 0.55), rgb) if rgb else ((1, 1, 1), (0.66, 0.73, 0.82))
    w = T.draw(c, s, x, y, size, top, a, style, maxw=maxw, outline=0.035, outline_rgb=INK, outline_a=0.75, shadow=0.05, grad=bot)
    k = (t * 0.42) % 1.7
    if k < 1:
        size = size * min(1, (maxw or 1e9) / max(1, T.width(s, size, style)))
        xs = x - w / 2 - 120 + (w + 240) * k
        c.save(); c.rectangle(xs - 60, y - size, 120, size * 2); c.clip()
        c.push_group(); T.draw(c, s, x, y, size, WHITE, a, style); g = c.pop_group()
        m = cairo.LinearGradient(xs - 60, 0, xs + 60, 20)
        for q, v in ((0, 0), (0.5, 0.85), (1, 0)):
            m.add_color_stop_rgba(q, 0, 0, 0, v)
        c.set_source(g); c.mask(m); c.restore()


# ------------------------------------------------------------------ which place suits which object
PLACES = {"space": "rocket satellite earth moon sun planet star earth_cut", "sky": "plane helicopter cloud wind turbine wind snow drop",
          "storm": "rain lightning cloud_rain", "sea": "ship ocean", "road": "car bus truck auto road scooter gps", "garage": "bike engine motor brake wheel fuel ev gear battery_full pipe tyre_cut",
          "kitchen": "fridge microwave cooker food tap water purifier mixer gas_stove", "living": "ac fan tv clock led bulb switch plug radio speaker lamp user remote charger",
          "city_night": "phone phone_pay bank card atm coin cash qr tower app shop router wifi internet transformer pylon", "server": "server cpu ram ssd hdd gpu psu board bios cache cooler fiber ethernet cpu_die monitor screen keyboard",
          "vessel": "heart blood virus cell antibody", "lab": "atom molecule magnet pill syringe eye ear brain eye_cut ear_cut dna crystal thermometer battery battery_cut balls ice",
          "field": "tree plant mountain house solar factory ground", "magma": "volcano fire"}
PLACE_OF = {k: p for p, ks in PLACES.items() for k in ks.split()}


def place_for(kind):
    k = ALIAS.get(kind, kind)
    if str(k).startswith("eng_") or k in ("tacho", "silencer"):
        return "garage"
    return PLACE_OF.get(k)


def backdrop(c, name, t, zoom=1.0, dx=0.0, dy=0.0, bright=1.0, seed=0):
    """The place behind the object, moving less than the object does (parallax), with dust floating in the light."""
    s = place(name)
    z = 1.0 + (zoom - 1.0) * 0.45
    c.save(); c.translate(W / 2 + dx * 0.35, H / 2 + dy * 0.35); c.scale(z, z)
    c.set_source_surface(s, -s.get_width() / 2, -s.get_height() / 2); c.get_source().set_filter(cairo.FILTER_BILINEAR); c.paint(); c.restore()
    if bright < 1:
        c.set_source_rgba(0, 0, 0.01, 1 - bright); c.paint()
    shade(c)
    if name == "space":
        return
    rnd = random.Random(31 + seed)
    for i in range(16):
        d = rnd.uniform(0.4, 1.6); sp = rnd.uniform(8, 26) * d
        x = (rnd.uniform(0, W) + 40 * math.sin(t * 0.25 * d + i) + dx * 0.6 * d) % (W + 80) - 40
        y = (rnd.uniform(0, H) - t * sp) % (H + 80) - 40
        glow(c, x, y, rnd.uniform(5, 13) * d, (1, 0.96, 0.88), 0.22 * (0.5 + 0.5 * math.sin(t * 0.9 + i * 2.1)))


# ------------------------------------------------------------------ words on top
STRONG = {"NOT", "NEVER", "WHY", "HOW", "NO", "MYTH", "SECRET", "FAKE", "WRONG", "STOP", "DANGER", "FREE", "ZERO", "DOESN'T", "DON'T", "ISN'T", "CAN'T"}
WEAK = {"DOES", "THE", "YOUR", "WITH", "FROM", "THAT", "THIS", "WHAT", "WHEN", "INTO", "MAKE", "MAKES", "ACTUALLY", "REALLY", "THEIR", "THERE", "WHERE", "HAVE", "ABOUT"}


def key_words(text):
    """The word of a title worth colouring: a number, else a strong word, else the longest that means something."""
    ws = [re.sub(r"[^\w'°%₹]", "", w).upper() for w in text.split()]
    if len(ws) < 2:
        return set()
    num = [i for i, w in enumerate(ws) if re.search(r"\d", w)]
    strong = [i for i, w in enumerate(ws) if w in STRONG]
    return {num[0] if num else strong[0] if strong else max(range(len(ws)), key=lambda k: 0 if ws[k] in WEAK else len(ws[k]))}


def title(c, text, lt, accent, left=9.0, y=262, size=104, max_lines=2):
    """Headline: words rise in one after another; leaves upwards just before the cut."""
    text = re.sub(r"(?<![\d.,])\d{5,}(?![\d.,])", lambda m: f"{int(m.group()):,}", str(text or "").strip())      # 5000000000 → 5,000,000,000
    if not text:
        return
    size, lines = T.fit_lines(text, size, 930, max_lines)
    hot = key_words(text); gap = size * 1.12; y0 = y - (len(lines) - 1) * gap / 2
    go = 1 - out(ramp(left, 0.0, 0.16), 2)                     # leaving
    i = 0
    for r, ln in enumerate(lines):
        ws = ln.split(); sp = T.width(" ", size) or size * 0.27
        widths = [T.width(w, size) for w in ws]; x = MID - (sum(widths) + sp * (len(ws) - 1)) / 2
        for w, wd in zip(ws, widths):
            a = ramp(lt, 0.03 + i * 0.055, 0.03 + i * 0.055 + 0.20); k = out(ramp(lt, 0.03 + i * 0.055, 0.03 + i * 0.055 + 0.38))
            spr = T.sprite(w, size, accent if i in hot else WHITE, outline=0.045, outline_rgb=INK, outline_a=0.7, shadow=0.045, blur=0.13)
            T.paint(c, spr, x + wd / 2, y0 + r * gap + 44 * (1 - k) - 60 * go, 1.0, a * (1 - go))
            x += wd + sp; i += 1


def caption_chunks(words):
    """Group words into short lines that are shown together: [(first, last)]."""
    out_, i = [], 0
    while i < len(words):
        j, w = i, 0.0
        while j < len(words):
            w += T.width(words[j][0] + " ", 74)
            if j > i and (w > 800 or j - i >= 4 or (words[j][1] - words[j - 1][2] > 0.16 and j - i >= 1)):
                break
            j += 1
            if re.search(r"[.!?…,:]['\")]*$", words[j - 1][0]):
                break
        out_.append((i, j - 1)); i = j
    # a single short word on its own joins its neighbour
    k = 1
    while k < len(out_):
        a, b = out_[k - 1], out_[k]
        joined = " ".join(w[0] for w in words[a[0]:b[1] + 1])
        if (b[0] == b[1] or a[0] == a[1]) and T.width(joined, 74) < 860 and not re.search(r"[.!?…]$", words[a[1]][0]):
            out_[k - 1:k + 1] = [(a[0], b[1])]
        else:
            k += 1
    return out_


def captions(c, words, chunks, lt, accent, y=CAP_Y):
    """The narration, a few words at a time; a coloured box glides to the word being spoken."""
    if not words:
        return
    n = next((i for i, (a, b) in enumerate(chunks) if lt < (words[chunks[i + 1][0]][1] - 0.04 if i + 1 < len(chunks) else 1e9)), len(chunks) - 1)
    a, b = chunks[n]
    start = words[a][1] - 0.04
    if lt < start - 0.02 and n == 0:
        return
    if lt > words[b][2] + 0.9:
        return
    ws = [re.sub(r"^[\"'(]+|[\"')]+$", "", w[0]) for w in words[a:b + 1]]
    size = 78.0
    lines = [ws]
    total = T.width(" ".join(ws), size)
    if total > 900:
        if total <= 1150:
            size *= 900 / total
        else:                                 # two lines
            best = min(range(1, len(ws)), key=lambda k: abs(T.width(" ".join(ws[:k]), size) - T.width(" ".join(ws[k:]), size))) if len(ws) > 1 else 1
            lines = [ws[:best], ws[best:]] if len(ws) > 1 else [ws]
            size *= min(1, 900 / max(T.width(" ".join(ln), size) for ln in lines if ln))
    sp = max(T.width(" ", size), size * 0.26); gap = size * 1.36; pos = []
    for r, ln in enumerate(lines):
        wd = [T.width(w, size) for w in ln]; x = MID - (sum(wd) + sp * (len(ln) - 1)) / 2; yy = y + (r - (len(lines) - 1) / 2) * gap
        for w, q in zip(ln, wd):
            pos.append((w, x + q / 2, yy, q)); x += q + sp
    k = out(ramp(lt, start, start + 0.16), 3); base = 0.90 + 0.10 * k
    cur = max((i for i in range(len(pos)) if lt >= words[a + i][1] - 0.03), default=0)
    c.save(); c.translate(MID, y); c.scale(base, base); c.translate(-MID, -y)
    # the box
    w, x, yy, q = pos[cur]; g = out(ramp(lt, words[a + cur][1] - 0.03, words[a + cur][1] + 0.09), 3)
    if cur and pos[cur - 1][2] == yy:
        x, q = lerp(pos[cur - 1][1], x, g), lerp(pos[cur - 1][3], q, g)
    bh = size * 1.26
    rrect(c, x - q / 2 - size * 0.20, yy - bh / 2 + 5, q + size * 0.40, bh, size * 0.24); c.set_source_rgba(0, 0, 0, 0.35 * k); c.fill()
    rrect(c, x - q / 2 - size * 0.20, yy - bh / 2, q + size * 0.40, bh, size * 0.24)
    lg = cairo.LinearGradient(0, yy - bh / 2, 0, yy + bh / 2); deep = mix(accent, (0, 0, 0), 0.42)
    lg.add_color_stop_rgba(0, *mix(accent, (0, 0, 0), 0.22), 0.96 * k); lg.add_color_stop_rgba(1, *deep, 0.96 * k); c.set_source(lg); c.fill()
    for i, (w, x, yy, q) in enumerate(pos):
        s = 1.0 + (0.05 * (1 - ramp(lt, words[a + i][1], words[a + i][1] + 0.18)) if i == cur else 0)
        spr = T.sprite(w, round(size), WHITE, outline=0.075, outline_rgb=(0.01, 0.012, 0.025), outline_a=0.92, shadow=0.04, blur=0.09)
        T.paint(c, spr, x, yy, s * size / round(size), k * (1.0 if i <= cur else 0.82))
    c.restore()


def shade(c, top=0.62, bottom=0.55):
    """Darker top and bottom so the words are easy to read."""
    for y0, y1, a in ((0, 560, top), (H, 1090, bottom)):      # reaches past the edges: the scene is drawn a little lower
        g = cairo.LinearGradient(0, y0, 0, y1); g.add_color_stop_rgba(0, 0.0, 0.005, 0.02, a); g.add_color_stop_rgba(0.45, 0.0, 0.005, 0.02, a * 0.62); g.add_color_stop_rgba(1, 0, 0.005, 0.02, 0)
        c.set_source(g); c.rectangle(0, -120 if y0 == 0 else y1, W, y1 + 120 if y0 == 0 else H + 120 - y1); c.fill()


def brand(c, a=0.9):
    x = MID - 148
    for k in range(6):
        b = math.pi / 3 * k; c.line_to(x + 14 * math.cos(b), 122 + 14 * math.sin(b))
    c.close_path(); c.set_source_rgba(1.0, 0.56, 0.16, a); c.fill(); c.arc(x, 122, 6, 0, TAU); c.set_source_rgba(*INK, a); c.fill()
    T.draw(c, "SCARF AND BOLTS", x + 28, 122, 26, WHITE, a * 0.86, "bold", "left", shadow=0.05)


def subscribe(c, lt, accent):
    """Red button that is pressed once, over the last words."""
    k = spring(lt, 0.5)
    if k <= 0:
        return
    press = ramp(lt, 0.78, 0.86) * (1 - ramp(lt, 0.92, 1.06)); done = ramp(lt, 0.92, 1.0); a = min(1, lt * 6)
    c.save(); c.translate(MID, 262); s = k * (1 - 0.07 * press); c.scale(s, s)
    w, h = 560, 124; red = mix((0.90, 0.07, 0.07), (0.20, 0.23, 0.28), done)
    rrect(c, -w / 2 + 2, -h / 2 + 12, w, h, h / 2); c.set_source_rgba(0, 0, 0, 0.4 * a); c.fill()
    rrect(c, -w / 2, -h / 2, w, h, h / 2); g = cairo.LinearGradient(0, -h / 2, 0, h / 2); g.add_color_stop_rgba(0, *mix(red, WHITE, 0.22), a); g.add_color_stop_rgba(0.5, *red, a); g.add_color_stop_rgba(1, *mix(red, (0, 0, 0), 0.25), a)
    c.set_source(g); c.fill_preserve(); c.set_source_rgba(1, 1, 1, 0.35 * a); c.set_line_width(2.5); c.stroke()
    T.draw(c, "SUBSCRIBED" if done > 0.5 else "SUBSCRIBE", -34, 0, 54, WHITE, a)
    sw = 0.28 * math.sin(lt * 26) * done * (1 - ramp(lt, 1.0, 1.9)); c.translate(212, -4); c.rotate(sw)      # bell
    c.move_to(-26, 18); c.curve_to(-17, 8, -20, -8, -15, -17); c.curve_to(-9, -29, 9, -29, 15, -17); c.curve_to(20, -8, 17, 8, 26, 18); c.close_path(); c.set_source_rgba(1, 1, 1, a); c.fill()
    c.arc(0, 23, 6.5, 0, math.pi); c.fill(); c.restore()
