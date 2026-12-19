"""Computer explainer (code-drawn, no AI pictures): a motherboard with live data pulses, CPU cores, bits,
clock waves, RAM cells, SSD/HDD, GPU cores, heat and power, all animated in pycairo.
Long video 1920x1080, or a vertical Short with --short.

Each segment of script.json has "scene" (see pc_writer.SCENES), "caption", "text" and the scene's fields.

    python pc.py <script.json> <voice_dir> <out.mp4> [--short id1,id2,...]
    python pc.py <script.json> <voice_dir> <out_dir> --frames seg:0.5 ... [--short ...]
"""
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import cairo

import engine_long as el
import engine_short as es
import pics
from engine_short import ACCENT, FPS, ball, ease, font, pop, rrect, soft_blob, text_center

WHITE, SOFT = (1, 1, 1), (0.75, 0.82, 0.9)
RED, GREEN, BLUE = (1.0, 0.3, 0.25), (0.3, 0.85, 0.45), (0.35, 0.7, 1.0)
CYAN, PURPLE, YELLOW = (0.3, 0.9, 1.0), (0.65, 0.5, 1.0), (1.0, 0.85, 0.3)
PCB, PCB2 = (0.04, 0.2, 0.15), (0.02, 0.11, 0.08)
COPPER = (0.85, 0.6, 0.3)
W, H = 1920, 1080
PORTRAIT = False


def set_portrait():
    global PORTRAIT, W, H
    el.set_portrait()
    pics.set_portrait()
    PORTRAIT, W, H = True, 1080, 1920


def clamp(v):
    return max(0.0, min(1.0, v))


def ramp(f, a, b):
    return clamp((f - a) / max(b - a, 1e-6))


def lerp(a, b, k):
    return a + (b - a) * k


# ------------------------------------------------------------------ layout boxes
def stage():
    """Where the main drawing goes: left of the info panel (long) or between caption and panel (Short)."""
    if PORTRAIT:
        x0, x1 = es.SAFE[0], es.SAFE[2]
        return (x0, 420, x1 - x0, 680)
    return (60, 200, 1160, 800)


def stage_full():
    """Main drawing without an info panel."""
    if PORTRAIT:
        x0, x1 = es.SAFE[0], es.SAFE[2]
        return (x0, 420, x1 - x0, 1080)
    return (80, 210, 1760, 780)


def panel_box():
    return (el.PX, el.PY, el.PW, el.PH)


def info_panel(c, x, title, facts, rgb=ACCENT, at=0.1):
    """Card with a title and bullet facts that pop in."""
    px, py, pw, ph = panel_box()
    a = ramp(x.frac, at - 0.06, at)
    el.card(c, px, py, pw, ph, a, rgb)
    if PORTRAIT:
        el.text_fit(c, title, px + pw / 2, py + 55, 46, pw - 60, WHITE, a)
        el.bullets(c, facts[:3], x.at(at + 0.05), px + 40, py + 140, start=0, step=0.9, size=34, gap=62)
    else:
        el.text_fit(c, title, px + pw / 2, py + 90, 52, pw - 60, WHITE, a)
        c.set_source_rgba(*rgb, a); rrect(c, px + pw / 2 - 60, py + 130, 120, 7, 3.5); c.fill()
        el.bullets(c, facts[:4], x.at(at + 0.05), px + 45, py + 240, start=0, step=0.9, size=38, gap=100)
    for i in range(len(facts[:4])):
        x.once(f"fact{i}", "pop", at_time=(at + 0.05) * x.dur + i * 0.9)


def fit(c, box, ww, wh, zoom=1.0, focus=None):
    """Transform so a world of ww x wh fills box (centered on focus, zoomed)."""
    bx, by, bw, bh = box
    s = min(bw / ww, bh / wh) * zoom
    fx, fy = focus or (ww / 2, wh / 2)
    c.translate(bx + bw / 2, by + bh / 2); c.scale(s, s); c.translate(-fx, -fy)
    return s


def glow_stroke(c, rgb, a, widths=((14, 0.12), (6, 0.35), (2.5, 0.95))):
    c.save(); c.set_operator(cairo.OPERATOR_ADD)
    for w_, k in widths:
        c.set_source_rgba(*rgb, k * a); c.set_line_width(w_); c.stroke_preserve()
    c.new_path(); c.restore()


def backdrop(c, t):
    """Dark studio background with a faint moving circuit grid."""
    es.studio_bg(c)
    c.save(); c.set_line_width(1.5)
    off = (t * 20) % 80
    c.set_source_rgba(0.3, 0.6, 0.8, 0.045)
    for xx in range(-80, W + 80, 80):
        c.move_to(xx + off, 0); c.line_to(xx + off, H)
    for yy in range(-80, H + 80, 80):
        c.move_to(0, yy + off); c.line_to(W, yy + off)
    c.stroke()
    rnd = random.Random(3)
    for _ in range(26):   # drifting bits
        x0, y0 = rnd.uniform(0, W), rnd.uniform(0, H)
        u = (t * rnd.uniform(0.02, 0.06) + rnd.random()) % 1
        text_center(c, rnd.choice("01"), x0, (y0 - u * H) % H, rnd.uniform(18, 34), CYAN, 0.08 * math.sin(u * math.pi), bold=False)
    c.restore()


# ------------------------------------------------------------------ the motherboard (world 1000 x 700)
BW, BH = 1000, 700
PARTS = {   # x, y, w, h of each part on the board
    "cpu": (360, 150, 180, 180),
    "ram": (610, 90, 130, 300),
    "gpu": (110, 500, 660, 120),
    "ssd": (140, 420, 280, 44),
    "chipset": (800, 470, 100, 100),
    "power": (920, 150, 40, 200),
    "vrm": (300, 110, 260, 30),
    "io": (20, 60, 60, 320),
    "bios": (820, 620, 60, 40),
}
TRACES = {   # copper paths between parts (for data pulses)
    ("cpu", "ram"): [(540, 200), (575, 200), (575, 160), (610, 160)],
    ("ram", "cpu"): [(610, 300), (575, 300), (575, 280), (540, 280)],
    ("cpu", "gpu"): [(450, 330), (450, 400), (440, 400), (440, 500)],
    ("ssd", "cpu"): [(420, 442), (470, 442), (470, 390), (420, 390), (420, 330)],
    ("cpu", "chipset"): [(540, 300), (780, 300), (780, 520), (800, 520)],
    ("chipset", "bios"): [(850, 570), (850, 620)],
    ("power", "cpu"): [(920, 250), (880, 250), (880, 60), (430, 60), (430, 110)],
    ("io", "cpu"): [(80, 220), (360, 220)],
}


def path_point(pts, u):
    seg = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    d = u * sum(seg)
    for i, L in enumerate(seg):
        if d <= L or i == len(seg) - 1:
            k = d / L if L else 0
            return (lerp(pts[i][0], pts[i + 1][0], k), lerp(pts[i][1], pts[i + 1][1], k))
        d -= L


def fan(c, x, y, r, t, speed=6.0, a=1.0):
    c.save(); c.translate(x, y)
    c.arc(0, 0, r, 0, 2 * math.pi); c.set_source_rgba(0.06, 0.07, 0.08, a); c.fill()
    c.rotate(t * speed)
    for k in range(7):
        c.save(); c.rotate(k * 2 * math.pi / 7)
        c.move_to(r * 0.2, 0); c.curve_to(r * 0.5, -r * 0.35, r * 0.85, -r * 0.2, r * 0.9, r * 0.1)
        c.curve_to(r * 0.6, r * 0.05, r * 0.35, r * 0.1, r * 0.2, 0)
        c.set_source_rgba(0.35, 0.38, 0.42, a); c.fill()
        c.restore()
    c.arc(0, 0, r * 0.22, 0, 2 * math.pi); c.set_source_rgba(0.15, 0.16, 0.18, a); c.fill()
    c.restore()
    if speed > 3:   # motion blur ring
        c.arc(x, y, r * 0.6, 0, 2 * math.pi); c.set_source_rgba(0.6, 0.65, 0.7, 0.08 * a); c.set_line_width(r * 0.6); c.stroke()


def draw_board(c, t, busy=1.0, lit=None):
    """Top-down motherboard with every part; data pulses race along the copper traces."""
    rrect(c, 8, 12, BW, BH, 26); c.set_source_rgba(0, 0, 0, 0.45); c.fill()
    rrect(c, 0, 0, BW, BH, 26)
    g = cairo.LinearGradient(0, 0, BW, BH); g.add_color_stop_rgb(0, *PCB); g.add_color_stop_rgb(1, *PCB2)
    c.set_source(g); c.fill()
    rnd = random.Random(11)   # fine background traces
    c.set_line_width(2)
    for _ in range(70):
        x0, y0 = rnd.uniform(20, BW - 20), rnd.uniform(20, BH - 20)
        c.move_to(x0, y0)
        dx = rnd.choice((-1, 1)) * rnd.uniform(40, 160)
        c.line_to(x0 + dx, y0); c.line_to(x0 + dx + rnd.uniform(-30, 30), y0 + rnd.uniform(-60, 60))
        c.set_source_rgba(0.2, 0.55, 0.4, 0.35); c.stroke()
    for (x0, y0) in ((30, 30), (BW - 30, 30), (30, BH - 30), (BW - 30, BH - 30)):
        c.arc(x0, y0, 10, 0, 2 * math.pi); c.set_source_rgba(0.75, 0.72, 0.6, 1); c.fill()
    for pts in TRACES.values():   # main copper traces
        c.move_to(*pts[0])
        for p in pts[1:]:
            c.line_to(*p)
        c.set_source_rgba(*COPPER, 0.55); c.set_line_width(5); c.stroke()
    # parts
    x, y, w, h = PARTS["io"]
    for k in range(5):
        rrect(c, x, y + k * 64, w, 52, 6); c.set_source_rgba(0.55, 0.58, 0.62, 1); c.fill()
        rrect(c, x + 12, y + k * 64 + 14, w - 24, 22, 3); c.set_source_rgba(0.1, 0.12, 0.15, 1); c.fill()
    x, y, w, h = PARTS["vrm"]
    for k in range(8):
        rrect(c, x + k * 33, y, 26, h, 4); c.set_source_rgba(0.18, 0.19, 0.21, 1); c.fill()
    draw_cpu_chip(c, t, *PARTS["cpu"])
    x, y, w, h = PARTS["ram"]
    for k in range(4):
        sx = x + k * 34
        rrect(c, sx, y, 22, h, 4); c.set_source_rgba(0.12, 0.13, 0.15, 1); c.fill()
        for j in range(8):
            rrect(c, sx + 4, y + 14 + j * 35, 14, 26, 2); c.set_source_rgba(0.05, 0.05, 0.06, 1); c.fill()
        c.set_source_rgba(*COPPER, 1); c.rectangle(sx + 2, y + h - 10, 18, 8); c.fill()
    x, y, w, h = PARTS["ssd"]
    rrect(c, x, y, w, h, 6); c.set_source_rgba(0.08, 0.3, 0.2, 1); c.fill()
    for k in range(3):
        rrect(c, x + 20 + k * 85, y + 7, 70, 30, 3); c.set_source_rgba(0.1, 0.1, 0.11, 1); c.fill()
    x, y, w, h = PARTS["gpu"]
    rrect(c, x, y, w, h, 14); c.set_source_rgba(0.1, 0.1, 0.12, 1); c.fill()
    rrect(c, x, y, w, h, 14); c.set_source_rgba(*ACCENT, 0.6); c.set_line_width(3); c.stroke()
    for k in range(2):
        fan(c, x + 180 + k * 300, y + h / 2, 50, t + k, 8 * busy)
    x, y, w, h = PARTS["chipset"]
    rrect(c, x, y, w, h, 10); c.set_source_rgba(0.35, 0.37, 0.4, 1); c.fill()
    c.set_source_rgba(0.2, 0.21, 0.23, 1); c.set_line_width(3)
    for k in range(6):
        c.move_to(x + 12 + k * 15, y + 10); c.line_to(x + 12 + k * 15, y + h - 10)
    c.stroke()
    x, y, w, h = PARTS["power"]
    rrect(c, x, y, w, h, 6); c.set_source_rgba(0.9, 0.9, 0.88, 1); c.fill()
    for k in range(12):
        c.rectangle(x + 8 + (k % 2) * 14, y + 10 + (k // 2) * 31, 10, 22); c.set_source_rgba(0.2, 0.2, 0.2, 1); c.fill()
    x, y, w, h = PARTS["bios"]
    rrect(c, x, y, w, h, 4); c.set_source_rgba(0.1, 0.1, 0.11, 1); c.fill()
    # data pulses
    c.save(); c.set_operator(cairo.OPERATOR_ADD)
    for k, (key, pts) in enumerate(TRACES.items()):
        rgb = YELLOW if key[0] == "power" else CYAN
        n = 3
        for j in range(n):
            u = (t * (0.35 + 0.1 * (k % 3)) * busy + j / n + k * 0.13) % 1
            px, py = path_point(pts, u)
            soft_blob(c, px, py, 16, rgb, 0.9 * busy)
    c.restore()
    if lit:   # highlight one part: dim the rest, glow outline
        x, y, w, h = (0, 0, BW, BH) if lit == "board" else PARTS[lit]
        c.push_group()
        c.set_source_rgba(0.01, 0.015, 0.02, 0.62); rrect(c, -40, -40, BW + 80, BH + 80, 30); c.fill()
        c.set_operator(cairo.OPERATOR_DEST_OUT)
        rrect(c, x - 12, y - 12, w + 24, h + 24, 16); c.set_source_rgba(0, 0, 0, 1); c.fill()
        c.pop_group_to_source(); c.paint()
        rrect(c, x - 12, y - 12, w + 24, h + 24, 16)
        glow_stroke(c, ACCENT, 0.8 + 0.2 * math.sin(t * 5))


def draw_cpu_chip(c, t, x, y, w, h, heat=0.0, a=1.0):
    c.save()
    rrect(c, x, y, w, h, 10); c.set_source_rgba(0.1, 0.35, 0.22, a); c.fill()
    c.set_source_rgba(*COPPER, a); c.set_line_width(2)
    for k in range(12):   # pins around the edge
        u = x + 12 + k * (w - 24) / 11
        c.move_to(u, y); c.line_to(u, y + 8); c.move_to(u, y + h); c.line_to(u, y + h - 8)
        v = y + 12 + k * (h - 24) / 11
        c.move_to(x, v); c.line_to(x + 8, v); c.move_to(x + w, v); c.line_to(x + w - 8, v)
    c.stroke()
    m = w * 0.14
    rrect(c, x + m, y + m, w - 2 * m, h - 2 * m, 8)
    g = cairo.LinearGradient(x, y, x + w, y + h)
    g.add_color_stop_rgba(0, 0.85, 0.87, 0.9, a); g.add_color_stop_rgba(1, 0.5, 0.52, 0.56, a)
    c.set_source(g); c.fill()
    if heat > 0:
        soft_blob(c, x + w / 2, y + h / 2, w * 0.7, (1, 0.35 + 0.2 * (1 - heat), 0.1), 0.75 * heat * a)
    text_center(c, "CPU", x + w / 2, y + h / 2, w * 0.2, (0.25, 0.27, 0.3), a)
    c.restore()


# ------------------------------------------------------------------ small drawings of parts (for flows, recaps)
NODES = ["keyboard", "mouse", "cpu", "ram", "ssd", "hdd", "gpu", "screen", "psu", "wifi", "internet", "bios",
         "speaker", "camera", "phone", "battery", "charger", "server", "router", "usb", "printer", "cloud", "user",
         "app", "cache", "board"]


def node_icon(c, kind, x, y, s, t, a=1.0, rgb=ACCENT):
    """A small animated drawing of one thing, centred at x, y, about s pixels wide."""
    c.save(); c.translate(x, y); k = s / 100; c.scale(k, k)
    c.set_line_width(5); c.set_line_cap(cairo.LINE_CAP_ROUND); c.set_line_join(cairo.LINE_JOIN_ROUND)
    fg = (0.85, 0.88, 0.92)

    def col(rgb_, aa=1.0):
        c.set_source_rgba(*rgb_, a * aa)
    if kind == "cpu":
        draw_cpu_chip(c, t, -45, -45, 90, 90, 0.3 + 0.2 * math.sin(t * 3), a)
    elif kind == "ram":
        rrect(c, -50, -22, 100, 44, 5); col((0.12, 0.13, 0.15)); c.fill()
        for j in range(5):
            on = math.sin(t * 6 + j) > 0
            rrect(c, -44 + j * 18, -14, 14, 22, 2); col(CYAN if on else (0.05, 0.05, 0.06)); c.fill()
        col(COPPER); c.rectangle(-46, 16, 92, 6); c.fill()
    elif kind == "ssd":
        rrect(c, -50, -18, 100, 36, 5); col((0.08, 0.3, 0.2)); c.fill()
        for j in range(3):
            rrect(c, -42 + j * 30, -10, 24, 20, 2); col(CYAN if int(t * 6) % 3 == j else (0.1, 0.1, 0.11)); c.fill()
    elif kind == "hdd":
        rrect(c, -40, -48, 80, 96, 8); col((0.55, 0.58, 0.62)); c.fill()
        c.arc(0, -6, 32, 0, 2 * math.pi); col((0.8, 0.82, 0.85)); c.fill()
        c.save(); c.rotate(t * 8); c.move_to(0, -6); c.line_to(30, -6); col((0.5, 0.52, 0.55)); c.stroke(); c.restore()
        c.move_to(30, 38); c.line_to(6 + 8 * math.sin(t * 3), -2); col((0.2, 0.2, 0.22)); c.set_line_width(6); c.stroke()
    elif kind == "gpu":
        rrect(c, -55, -26, 110, 52, 8); col((0.1, 0.1, 0.12)); c.fill()
        rrect(c, -55, -26, 110, 52, 8); col(ACCENT, 0.8); c.set_line_width(3); c.stroke()
        for j in (-1, 1):
            c.save(); c.translate(j * 26, 0); c.rotate(t * 8)
            for q in range(5):
                c.rotate(2 * math.pi / 5); c.move_to(0, 0); c.line_to(18, 4)
            col((0.6, 0.62, 0.66)); c.set_line_width(5); c.stroke(); c.restore()
    elif kind == "screen":
        rrect(c, -55, -40, 110, 70, 6); col((0.12, 0.13, 0.15)); c.fill()
        g = cairo.LinearGradient(-50, -35, 50, 25)
        g.add_color_stop_rgba(0, 0.2, 0.5, 1, a); g.add_color_stop_rgba(1, 0.9, 0.4, 0.8, a)
        rrect(c, -50, -35, 100, 60, 3); c.set_source(g); c.fill()
        c.arc(-20 + 40 * ((t * 0.3) % 1), -5, 8, 0, 2 * math.pi); col(YELLOW); c.fill()
        c.move_to(0, 30); c.line_to(0, 44); c.move_to(-22, 46); c.line_to(22, 46); col(fg); c.stroke()
    elif kind == "keyboard":
        rrect(c, -55, -22, 110, 44, 6); col((0.2, 0.22, 0.25)); c.fill()
        hit = int(t * 4) % 15
        for j in range(15):
            rrect(c, -50 + (j % 5) * 20, -18 + (j // 5) * 13, 16, 10, 2)
            col(ACCENT if j == hit else (0.55, 0.58, 0.62)); c.fill()
    elif kind == "mouse":
        rrect(c, -22, -38, 44, 76, 22); col((0.55, 0.58, 0.62)); c.fill()
        c.move_to(0, -38); c.line_to(0, -8); col((0.2, 0.2, 0.22)); c.stroke()
        c.arc(0, -22, 5, 0, 2 * math.pi); col(ACCENT if math.sin(t * 5) > 0 else (0.3, 0.3, 0.3)); c.fill()
    elif kind in ("psu", "charger", "battery"):
        if kind == "battery":
            rrect(c, -30, -45, 60, 90, 8); col(fg); c.stroke()
            c.rectangle(-12, -53, 24, 8); c.fill()
            lvl = (t * 0.25) % 1
            rrect(c, -22, 37 - 74 * lvl, 44, 74 * lvl, 4); col(GREEN); c.fill()
        else:
            rrect(c, -48, -36, 96, 72, 8); col((0.18, 0.19, 0.21)); c.fill()
            fan(c, 0, 0, 26, t, 7, a) if kind == "psu" else None
            if kind == "charger":
                c.move_to(-48, 0); c.line_to(-70, 0); col(fg); c.stroke()
            c.move_to(6, -20); c.line_to(-8, 4); c.line_to(4, 4); c.line_to(-6, 24); col(YELLOW); c.set_line_width(5); c.stroke()
    elif kind in ("wifi", "router"):
        if kind == "router":
            rrect(c, -50, 10, 100, 30, 6); col((0.2, 0.22, 0.25)); c.fill()
            for j in (-30, 30):
                c.move_to(j, 10); c.line_to(j, -15); col(fg); c.stroke()
        for j in range(3):
            ph = (t * 1.2 - j * 0.25) % 1
            c.arc(0, 10, 18 + j * 18, -math.pi * 0.8, -math.pi * 0.2); col(CYAN, 0.3 + 0.7 * ph); c.stroke()
    elif kind in ("internet", "cloud"):
        if kind == "internet":
            c.arc(0, 0, 44, 0, 2 * math.pi); col(BLUE); c.stroke()
            c.save(); c.scale(0.45 + 0.1 * math.sin(t * 2), 1); c.arc(0, 0, 44, 0, 2 * math.pi); c.restore(); col(BLUE); c.stroke()
            c.move_to(-44, 0); c.line_to(44, 0); c.stroke()
        else:
            for (cx_, cy_, r_) in ((-25, 8, 22), (0, -8, 30), (28, 8, 22)):
                c.arc(cx_, cy_, r_, 0, 2 * math.pi); col(fg); c.fill()
    elif kind == "bios":
        rrect(c, -30, -24, 60, 48, 4); col((0.1, 0.1, 0.11)); c.fill()
        for j in range(5):
            for sgn in (-1, 1):
                c.move_to(-24 + j * 12, sgn * 24); c.line_to(-24 + j * 12, sgn * 32)
        col(COPPER); c.set_line_width(3); c.stroke()
        text_center(c, "BIOS", 0, 0, 16, fg, a)
    elif kind == "speaker":
        c.move_to(-30, -15); c.line_to(-12, -15); c.line_to(8, -35); c.line_to(8, 35); c.line_to(-12, 15); c.line_to(-30, 15)
        c.close_path(); col(fg); c.fill()
        for j in range(2):
            c.arc(10, 0, 22 + j * 16 + 4 * math.sin(t * 8), -0.8, 0.8); col(CYAN); c.stroke()
    elif kind == "camera":
        rrect(c, -48, -28, 96, 60, 10); col((0.3, 0.32, 0.35)); c.fill()
        c.arc(0, 2, 20, 0, 2 * math.pi); col((0.05, 0.05, 0.06)); c.fill()
        c.arc(0, 2, 10 + 3 * math.sin(t * 3), 0, 2 * math.pi); col(BLUE); c.fill()
    elif kind == "phone":
        rrect(c, -28, -50, 56, 100, 10); col((0.12, 0.13, 0.15)); c.fill()
        rrect(c, -23, -42, 46, 80, 4); col(BLUE, 0.6 + 0.3 * math.sin(t * 2)); c.fill()
    elif kind == "server":
        for j in range(3):
            rrect(c, -45, -45 + j * 32, 90, 26, 4); col((0.2, 0.22, 0.25)); c.fill()
            c.arc(30, -32 + j * 32, 4, 0, 2 * math.pi); col(GREEN if math.sin(t * 7 + j * 2) > 0 else (0.1, 0.3, 0.15)); c.fill()
    elif kind == "usb":
        rrect(c, -20, -40, 40, 60, 6); col((0.2, 0.22, 0.25)); c.fill()
        rrect(c, -14, 20, 28, 24, 3); col((0.7, 0.72, 0.75)); c.fill()
    elif kind == "printer":
        rrect(c, -50, -15, 100, 40, 6); col((0.55, 0.58, 0.62)); c.fill()
        p = (t * 0.4) % 1
        c.rectangle(-30, 25, 60, 30 * p); col(WHITE); c.fill()
        c.rectangle(-30, -40, 60, 25); col(WHITE); c.fill()
    elif kind == "user":
        c.arc(0, -22, 20, 0, 2 * math.pi); col(fg); c.fill()
        c.arc(0, 40, 38, math.pi, 2 * math.pi); col(fg); c.fill()
    elif kind == "app":
        rrect(c, -40, -40, 80, 80, 18); col(PURPLE); c.fill()
        c.save(); c.rotate(t); c.rectangle(-12, -12, 24, 24); col(WHITE); c.fill(); c.restore()
    elif kind == "cache":
        for j in range(3):
            rrect(c, -40, -40 + j * 28, 80, 22, 4); col(PURPLE if int(t * 5) % 3 == j else (0.25, 0.2, 0.4)); c.fill()
    else:   # board
        rrect(c, -50, -38, 100, 76, 8); col(PCB); c.fill()
        c.rectangle(-14, -14, 28, 28); col((0.7, 0.72, 0.75)); c.fill()
        c.move_to(-50, 20); c.line_to(-14, 20); c.move_to(14, 0); c.line_to(50, 0); col(COPPER); c.set_line_width(3); c.stroke()
    c.restore()


# ------------------------------------------------------------------ scenes
class Ctx(el.Ctx):
    pass


def scene_hook(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    box = stage_full()
    z = lerp(0.9, 1.25, ease(frac))
    c.save(); fit(c, box, BW, BH, z, (BW / 2 + 60 * math.sin(t * 0.3), BH / 2)); draw_board(c, t * 1.5, 1.3); c.restore()
    c.set_source_rgba(0.01, 0.02, 0.03, 0.45); c.paint()
    k = pop(lt - 0.15, 0.3)
    big = x.seg.get("caption", "")
    if PORTRAIT:
        pics.text_block(c, big, W / 2, H * 0.42, 92, W - 160, WHITE, min(1, k))
        pics.text_block(c, x.seg.get("sub", ""), W / 2, H * 0.42 + 230, 46, W - 200, ACCENT, ramp(frac, 0.1, 0.2), bold=False)
    else:
        el.text_fit(c, big, W / 2, H * 0.45, 110 * (1.15 - 0.15 * min(k, 1)), W * 0.88, WHITE, min(1, k), shadow=True)
        el.text_fit(c, x.seg.get("sub", ""), W / 2, H * 0.45 + 110, 46, W * 0.8, ACCENT, ramp(frac, 0.1, 0.2), bold=False)
    x.once("hook", "riser", at_time=0)
    x.once("hit", "thump", at_time=0.2)


PART_INFO = {
    "cpu": ("CPU", ["The brain of the computer", "Runs every instruction", "Billions of steps a second"]),
    "ram": ("RAM", ["Short-term memory", "Very fast", "Forgets when power is off"]),
    "gpu": ("GPU", ["Draws every pixel", "Thousands of small cores", "Games, video, AI"]),
    "ssd": ("SSD STORAGE", ["Long-term memory", "Keeps files with power off", "No moving parts"]),
    "chipset": ("CHIPSET", ["The traffic police", "Connects USB, storage, network"]),
    "power": ("POWER CONNECTOR", ["24 wires from the PSU", "12 V, 5 V and 3.3 V"]),
    "vrm": ("VRM", ["Steps 12 V down to about 1 V", "Clean power for the CPU"]),
    "io": ("BACK PANEL PORTS", ["USB, network, audio, display"]),
    "bios": ("BIOS CHIP", ["First program at power on", "Checks and starts the PC"]),
    "board": ("MOTHERBOARD", ["Connects every part", "Copper roads for data and power"]),
}


def scene_part(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    name = x.seg.get("part", "cpu")
    title, facts = PART_INFO.get(name, PART_INFO["board"])
    px_, py_, pw_, ph_ = PARTS.get(name, (0, 0, BW, BH)) if name != "board" else (0, 0, BW, BH)
    zk = ease(ramp(frac, 0.0, 0.25))
    zoom = 1.0 if name == "board" else lerp(1.0, min(2.2, 0.75 * BW / max(pw_, ph_ * 1.4)), zk)
    focus = (lerp(BW / 2, px_ + pw_ / 2, zk), lerp(BH / 2, py_ + ph_ / 2, zk))
    c.save()
    box = stage()
    c.rectangle(*box); c.clip()
    fit(c, box, BW, BH, zoom, focus)
    draw_board(c, t, 1.0, lit=name if frac > 0.08 else None)
    c.restore()
    info_panel(c, x, x.seg.get("title") or title, x.seg.get("facts") or facts)
    x.once("light", "pop", 0.08)
    el.caption(c, x.seg["caption"], lt)


def scene_flow(c, x):
    """Data moving through a chain of parts."""
    t, lt, frac = x.t, x.lt, x.frac
    nodes = [n if n in NODES else "app" for n in (x.seg.get("nodes") or ["ssd", "ram", "cpu", "screen"])][:5]
    labels = x.seg.get("labels") or [n.upper() for n in nodes]
    n = len(nodes)
    bx, by, bw, bh = stage_full()
    if PORTRAIT:
        pts = [(bx + bw / 2, by + 90 + i * (bh - 180) / max(1, n - 1)) for i in range(n)]
        s = min(210, (bh - 180) / max(1, n - 1) * 0.62)
    else:
        pts = [(bx + 130 + i * (bw - 260) / max(1, n - 1), by + bh * 0.45) for i in range(n)]
        s = min(220, (bw - 260) / max(1, n - 1) * 0.55)
    show_u = ramp(frac, 0.02, 0.5)   # nodes appear one by one, then data keeps flowing
    for i in range(n - 1):
        a = clamp(show_u * n - i - 0.6)
        if a <= 0:
            continue
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        c.move_to(x0, y0); c.line_to(x1, y1)
        c.set_source_rgba(0.3, 0.6, 0.8, 0.35 * a); c.set_line_width(14); c.stroke()
        c.save(); c.set_operator(cairo.OPERATOR_ADD)
        for j in range(4):
            u = (t * 0.7 + j / 4) % 1
            soft_blob(c, lerp(x0, x1, u), lerp(y0, y1, u), 20, CYAN, 0.9 * a)
        c.restore()
    for i, (px_, py_) in enumerate(pts):
        a = pop(x.at(0.02 + i * 0.48 / n), 0.3)
        if a <= 0:
            continue
        x.once(f"n{i}", "pop", 0.02 + i * 0.48 / n)
        k = min(a, 1)
        el.card(c, px_ - s * 0.7, py_ - s * 0.62, s * 1.4, s * 1.24, k, ACCENT if i == int(t * 1.2) % n else None)
        node_icon(c, nodes[i], px_, py_ - s * (0.08 if not PORTRAIT else 0.16), s * 0.7, t, k)
        lab = labels[i] if i < len(labels) else ""
        if PORTRAIT:
            el.text_fit(c, lab, px_, py_ + s * 0.45, 32, s * 1.3, WHITE, k)
        else:
            el.text_fit(c, lab, px_, py_ + s * 0.85, 36, s * 1.5, WHITE, k)
    sub = x.seg.get("sub")
    if sub:
        el.text_fit(c, sub, W / 2, (by + bh - 40) if not PORTRAIT else by + bh + 60, 40, W * 0.85, SOFT, ramp(frac, 0.55, 0.62), bold=False)
    el.caption(c, x.seg["caption"], lt)


def scene_cpu_core(c, x):
    """Inside the CPU: cores eating instructions to a clock beat, with cache memory beside them."""
    t, lt, frac = x.t, x.lt, x.frac
    cores = max(1, min(16, int(x.seg.get("cores", 8) or 8)))
    box = stage()
    bx, by, bw, bh = box
    die = (bx + 40, by + 60, bw - 80, bh - 120)
    dx, dy, dw, dh = die
    rrect(c, dx, dy, dw, dh, 18); c.set_source_rgba(0.08, 0.1, 0.14, 1); c.fill()
    rrect(c, dx, dy, dw, dh, 18); c.set_source_rgba(*PURPLE, 0.7); c.set_line_width(3); c.stroke()
    cache_h = dh * 0.18
    rrect(c, dx + 20, dy + dh - cache_h - 20, dw - 40, cache_h, 10); c.set_source_rgba(0.25, 0.18, 0.45, 1); c.fill()
    text_center(c, "CACHE (fast memory inside the CPU)", dx + dw / 2, dy + dh - cache_h / 2 - 20, 26 if not PORTRAIT else 22, WHITE)
    cols = math.ceil(math.sqrt(cores * dw / (dh - cache_h)))
    rows = math.ceil(cores / cols)
    gw, gh = (dw - 40) / cols, (dh - cache_h - 60) / rows
    beat = (t * 2.0) % 1
    for i in range(cores):
        a = pop(x.at(0.03) - i * 0.06, 0.25)
        if a <= 0:
            continue
        cx_, cy_ = dx + 20 + (i % cols) * gw, dy + 20 + (i // cols) * gh
        busy = 0.5 + 0.5 * math.sin(t * 9 + i * 1.7)
        rrect(c, cx_ + 6, cy_ + 6, gw - 12, gh - 12, 10)
        c.set_source_rgba(0.12 + 0.25 * busy, 0.2 + 0.15 * busy, 0.35, min(1, a)); c.fill()
        rrect(c, cx_ + 6, cy_ + 6, gw - 12, gh - 12, 10)
        c.set_source_rgba(*CYAN, (0.3 + 0.7 * busy) * min(1, a)); c.set_line_width(2.5); c.stroke()
        text_center(c, f"CORE {i + 1}", cx_ + gw / 2, cy_ + gh / 2 - 10, min(26, gw * 0.16), WHITE, min(1, a))
        # instruction blocks flying in
        u = (t * 1.3 + i * 0.37) % 1
        bxp = cx_ + gw / 2 + (1 - u) * 40 * math.cos(i)
        c.save(); c.set_operator(cairo.OPERATOR_ADD)
        soft_blob(c, bxp, cy_ + gh / 2 + 20, 14, YELLOW, 0.8 * (1 - u) * min(1, a)); c.restore()
    # clock beat strip on top
    c.set_source_rgba(*ACCENT, 0.9); c.set_line_width(4)
    for i in range(41):
        u = i / 40
        level = 1 if ((u * 8 + t * 4) % 1) < 0.5 else 0
        yy = by + 25 - level * 26
        (c.move_to if i == 0 else c.line_to)(bx + 40 + u * (bw - 80), yy)
    c.stroke()
    soft_blob(c, bx + bw / 2, by + 15, 120, ACCENT, 0.15 * (1 - beat))
    info_panel(c, x, x.seg.get("title") or f"{cores} CORES", x.seg.get("facts") or
               [f"{x.seg.get('ghz', '3.5')} GHz clock", "Each core runs its own work", "Cache keeps data close"])
    el.caption(c, x.seg["caption"], lt)


def scene_binary(c, x):
    """8 switches making a byte: place values, the number, and the letter it stands for."""
    t, lt, frac = x.t, x.lt, x.frac
    word = str(x.seg.get("text_value") or x.seg.get("word") or "").strip()[:4]
    vals = [ord(ch) % 256 for ch in word] if word else [int(x.seg.get("number", 65) or 65) % 256]
    idx = min(len(vals) - 1, int(ramp(frac, 0.1, 0.95) * len(vals)))
    v = vals[idx]
    bx, by, bw, bh = stage_full()
    cell = min(bw / (9.2 if not PORTRAIT else 8.3), 170)
    x0 = W / 2 - cell * 4
    yy = by + bh * (0.3 if not PORTRAIT else 0.3)
    total = 0
    for i in range(8):
        bit = (v >> (7 - i)) & 1
        k = clamp(x.at(0.05) * 3 - i * 0.35 + idx * 0)    # switches flip one by one
        on = bit and k >= 1
        cx_ = x0 + i * cell + cell / 2
        rrect(c, cx_ - cell * 0.4, yy - cell * 0.6, cell * 0.8, cell * 1.2, 14)
        c.set_source_rgba(*(ACCENT if on else (0.12, 0.14, 0.18)), 1); c.fill()
        if on:
            soft_blob(c, cx_, yy, cell * 0.9, ACCENT, 0.35)
        text_center(c, "1" if on else "0", cx_, yy, cell * 0.6, WHITE if on else SOFT)
        text_center(c, str(2 ** (7 - i)), cx_, yy + cell * 0.95, cell * 0.24, YELLOW if on else (0.4, 0.45, 0.5), bold=False)
        if on:
            total += 2 ** (7 - i)
            x.once(f"b{idx}_{i}", "pop", at_time=lt)
    text_center(c, "place value", W / 2, yy + cell * 1.35, 26, SOFT, 1, bold=False)
    ny = yy + cell * (2.2 if not PORTRAIT else 2.3)
    text_center(c, f"= {total}", W / 2 - (cell * 1.6 if word else 0), ny, cell * 0.65, WHITE, ramp(frac, 0.15, 0.25), shadow=True)
    if word:
        text_center(c, f"→  \u201c{word[idx]}\u201d", W / 2 + cell * 1.6, ny, cell * 0.65, ACCENT, ramp(frac, 0.2, 0.3), shadow=True)
        text_center(c, "  ".join(word[:idx + 1]), W / 2, ny + cell * 0.95, cell * 0.4, SOFT, ramp(frac, 0.2, 0.3))
    el.caption(c, x.seg["caption"], lt, x.seg.get("sub"))


def scene_clock(c, x):
    """A clock wave racing faster and faster; tick counter climbing to the GHz figure."""
    t, lt, frac = x.t, x.lt, x.frac
    ghz = float(str(x.seg.get("ghz", 3.5)).replace("GHz", "").strip() or 3.5)
    bx, by, bw, bh = stage_full()
    speed = 1 + 30 * ease(ramp(frac, 0.1, 0.7))
    yy, amp = by + bh * (0.32 if not PORTRAIT else 0.25), 70
    c.set_source_rgba(*CYAN, 1); c.set_line_width(5)
    prev = None
    for i in range(401):
        u = i / 400
        level = 1 if ((u * 6 * speed / 6 + t * speed * 0.5) % 1) < 0.5 else 0
        px_, py_ = bx + u * bw, yy - level * amp
        if prev and prev[1] != py_:
            c.line_to(px_, prev[1])
        (c.move_to if prev is None else c.line_to)(px_, py_)
        prev = (px_, py_)
    c.stroke()
    text_center(c, "TICK", bx + 80, yy - amp - 30, 26, SOFT, 0.7, bold=False)
    k = ease(ramp(frac, 0.1, 0.7))
    shown = ghz * 1e9 * k
    text_center(c, f"{shown:,.0f}", W / 2, yy + 200, 120 if not PORTRAIT else 76, ACCENT, ramp(frac, 0.05, 0.1), shadow=True)
    text_center(c, "ticks every second", W / 2, yy + 300 if not PORTRAIT else yy + 280, 44, WHITE, ramp(frac, 0.1, 0.15), bold=False)
    text_center(c, f"{ghz:g} GHz = {ghz:g} billion ticks / second", W / 2, yy + 390 if not PORTRAIT else yy + 380,
                40, SOFT, ramp(frac, 0.7, 0.78), bold=False)
    x.once("riser", "riser", 0.1)
    el.caption(c, x.seg["caption"], lt)


def scene_bars(c, x):
    """Animated comparison bars with numbers counting up."""
    t, lt, frac = x.t, x.lt, x.frac
    items = [i for i in (x.seg.get("items") or []) if isinstance(i, dict)][:5] or [{"label": "A", "value": 1}]
    vals = [abs(float(str(i.get("value", 0)).replace(",", "") or 0)) for i in items]
    log = bool(x.seg.get("log")) or (max(vals) / max(min(v for v in vals if v > 0) if any(vals) else 1, 1e-9) > 200)
    mx = max(vals) or 1
    bx, by, bw, bh = stage_full()
    n = len(items)
    rowh = min(150 if not PORTRAIT else 210, (bh - 120) / n)
    lab_w = bw * (0.3 if not PORTRAIT else 0.0)
    cols = [CYAN, ACCENT, PURPLE, GREEN, YELLOW]
    for i, (it, v) in enumerate(zip(items, vals)):
        a = pop(x.at(0.05) - i * 0.4, 0.3)
        if a <= 0:
            continue
        x.once(f"bar{i}", "pop", at_time=0.05 * x.dur + i * 0.4)
        yy = by + 60 + i * rowh + (0 if not PORTRAIT else 0)
        frac_v = (math.log10(v + 1) / math.log10(mx + 1)) if log else v / mx
        grow = ease(clamp(x.at(0.05) - i * 0.4) / 1.2)
        if PORTRAIT:
            el.text_left(c, str(it.get("label", ""))[:20], bx, yy + 10, 38, WHITE, min(1, a))
            x0b, wmax, y0b = bx, bw - 20, yy + 40
        else:
            el.text_left(c, str(it.get("label", ""))[:24], bx, yy + rowh * 0.45, 40, WHITE, min(1, a))
            x0b, wmax, y0b = bx + lab_w, bw - lab_w - 220, yy + rowh * 0.15
        hb = rowh * 0.42
        rrect(c, x0b, y0b, wmax, hb, hb / 2); c.set_source_rgba(1, 1, 1, 0.06); c.fill()
        wv = max(hb, wmax * max(0.015, frac_v) * grow)
        rrect(c, x0b, y0b, wv, hb, hb / 2); c.set_source_rgba(*cols[i % 5], 0.9 * min(1, a)); c.fill()
        num = v * grow
        s = f"{num:,.0f}" if v >= 10 else f"{num:.1f}"
        unit = str(it.get("unit", ""))
        if PORTRAIT:   # number on the label line, right-aligned
            font(c, 38); tw = c.text_extents(f"{s} {unit}".strip()).x_advance
            el.text_left(c, f"{s} {unit}".strip(), bx + bw - tw, yy + 10, 38, cols[i % 5], min(1, a))
        else:
            el.text_left(c, f"{s} {unit}".strip(), x0b + wv + 18, y0b + hb * 0.72, 36, cols[i % 5], min(1, a))
    note = x.seg.get("note") or ("(scale squeezed so all bars fit)" if log else "")
    if note:
        el.text_fit(c, note, W / 2, by + bh - 10, 32, W * 0.85, SOFT, ramp(frac, 0.5, 0.6), bold=False)
    el.caption(c, x.seg["caption"], lt)


def hdd(c, cx_, cy_, r, t, a=1.0, seek=True):
    rrect(c, cx_ - r * 1.25, cy_ - r * 1.35, r * 2.5, r * 2.9, r * 0.12); c.set_source_rgba(0.45, 0.48, 0.52, a); c.fill()
    g = cairo.RadialGradient(cx_ - r * 0.3, cy_ - r * 0.3, r * 0.1, cx_, cy_, r)
    g.add_color_stop_rgba(0, 0.95, 0.96, 0.98, a); g.add_color_stop_rgba(1, 0.55, 0.58, 0.62, a)
    c.arc(cx_, cy_, r, 0, 2 * math.pi); c.set_source(g); c.fill()
    c.save(); c.translate(cx_, cy_); c.rotate(t * 12)
    for k in range(10):   # tracks with spinning data marks
        c.arc(0, 0, r * (0.35 + k * 0.06), k, k + 0.6); c.set_source_rgba(0.3, 0.35, 0.45, 0.5 * a); c.set_line_width(3); c.stroke()
    c.restore()
    c.arc(cx_, cy_, r * 0.18, 0, 2 * math.pi); c.set_source_rgba(0.3, 0.32, 0.35, a); c.fill()
    piv = (cx_ + r * 1.05, cy_ + r * 1.05)
    ang = math.radians(200 + (25 * math.sin(t * 2.2) if seek else 0))
    tip = (piv[0] + r * 1.3 * math.cos(ang), piv[1] + r * 1.3 * math.sin(ang))
    c.move_to(*piv); c.line_to(*tip); c.set_source_rgba(0.2, 0.22, 0.25, a); c.set_line_width(r * 0.09); c.stroke()
    c.arc(*piv, r * 0.13, 0, 2 * math.pi); c.fill()
    soft_blob(c, *tip, r * 0.15, ACCENT, 0.9 * a)


def nand(c, x0, y0, w, h, t, a=1.0):
    rrect(c, x0, y0, w, h, 16); c.set_source_rgba(0.06, 0.25, 0.17, a); c.fill()
    n, m = 8, 6
    cw, ch = (w - 40) / n, (h - 40) / m
    for i in range(n):
        for j in range(m):
            px_, py_ = x0 + 20 + i * cw, y0 + 20 + j * ch
            rrect(c, px_ + 4, py_ + 4, cw - 8, ch - 8, 6); c.set_source_rgba(0.1, 0.12, 0.14, a); c.fill()
            if (i * 7 + j * 3) % 5 < 3:   # trapped electrons = stored 1s
                for q in range(3):
                    ex = px_ + cw / 2 + (cw * 0.22) * math.cos(t * 3 + q * 2.1 + i)
                    ey = py_ + ch / 2 + (ch * 0.18) * math.sin(t * 3 + q * 2.1 + j)
                    c.arc(ex, ey, min(cw, ch) * 0.08, 0, 2 * math.pi); c.set_source_rgba(*CYAN, 0.9 * a); c.fill()
    k = int(t * 8) % (n * m)   # instant reads lighting cells
    i, j = k % n, k // n
    soft_blob(c, x0 + 20 + (i + 0.5) * cw, y0 + 20 + (j + 0.5) * ch, cw, YELLOW, 0.6 * a)


def scene_storage(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    mode = x.seg.get("mode", "both")
    bx, by, bw, bh = stage_full()
    halves = ["hdd", "ssd"] if mode == "both" else [mode]
    for i, kind in enumerate(halves):
        a = ramp(frac, 0.02 + i * 0.3, 0.1 + i * 0.3) if mode == "both" else 1.0
        if a <= 0:
            continue
        if len(halves) == 2:
            if PORTRAIT:
                box = (bx, by + i * bh / 2, bw, bh / 2 - 30)
            else:
                box = (bx + i * bw / 2 + 20, by, bw / 2 - 40, bh - 40)
        else:
            box = (bx, by, bw, bh - 40)
        r = min(box[2], box[3]) * 0.26
        cx_, cy_ = box[0] + box[2] / 2, box[1] + r * 1.45
        if kind == "hdd":
            hdd(c, cx_, cy_, r, t, a)
            title, sub, col = "HARD DISK (HDD)", "spinning platter + moving arm", RED
        else:
            nand(c, cx_ - r * 1.6, cy_ - r * 1.1, r * 3.2, r * 2.2, t, a)
            title, sub, col = "SSD", "electrons trapped in chips, no moving parts", GREEN
        ty = cy_ + r * 1.55 + 50
        text_center(c, title, cx_, ty, 44, col, a)
        el.text_fit(c, sub, cx_, ty + 50, 32, box[2] - 20, SOFT, a, bold=False)
        x.once(f"s{i}", "pop", 0.02 + i * 0.3)
    el.caption(c, x.seg["caption"], lt)


def scene_ram_cells(c, x):
    """RAM cells: tiny charge buckets written, leaking, refreshed, and all lost when power goes off."""
    t, lt, frac = x.t, x.lt, x.frac
    bx, by, bw, bh = stage_full()
    n, m = (16, 8) if not PORTRAIT else (8, 12)
    cw, ch = bw / n, (bh - 160) / m
    off = ramp(frac, 0.72, 0.8)
    sweep = (t * 0.8) % 1
    rnd = random.Random(1)
    for i in range(n):
        for j in range(m):
            px_, py_ = bx + i * cw, by + j * ch
            stored = rnd.random() < 0.55
            write = clamp(x.at(0.03) * 2.5 - (i + j * n) / (n * m) * 2)
            since = (sweep - i / n) % 1
            lvl = (1 - 0.45 * since) if stored else 0
            lvl *= write * (1 - off)
            rrect(c, px_ + 5, py_ + 5, cw - 10, ch - 10, 6); c.set_source_rgba(0.1, 0.12, 0.15, 1); c.fill()
            if lvl > 0:
                hh = (ch - 14) * lvl
                rrect(c, px_ + 7, py_ + ch - 7 - hh, cw - 14, hh, 4); c.set_source_rgba(*CYAN, 0.85); c.fill()
    if off < 1:
        sx = bx + sweep * bw
        c.save(); c.set_operator(cairo.OPERATOR_ADD)
        g = cairo.LinearGradient(sx - 60, 0, sx, 0)
        g.add_color_stop_rgba(0, *YELLOW, 0); g.add_color_stop_rgba(1, *YELLOW, 0.35 * (1 - off))
        c.set_source(g); c.rectangle(sx - 60, by, 60, m * ch); c.fill(); c.restore()
        text_center(c, "REFRESH", min(sx, bx + bw - 80), by - 25, 26, YELLOW, 0.8 * (1 - off))
    if off > 0:
        stamp_y = by + m * ch / 2
        el.stamp(c, "POWER OFF", W / 2, stamp_y, RED, pop(x.at(0.72), 0.3), -0.08, 0.8 if not PORTRAIT else 0.55)
        x.once("off", "thump", 0.72)
    el.text_fit(c, x.seg.get("sub", "Each cell holds a tiny charge = one bit"), W / 2, by + m * ch + 70, 40, W * 0.85,
                SOFT, ramp(frac, 0.1, 0.18), bold=False)
    el.caption(c, x.seg["caption"], lt)


def landscape_pixels(u, v):
    """A simple picture (sunset over hills) that the cores 'paint'."""
    hill = 0.62 + 0.08 * math.sin(u * 7) + 0.05 * math.sin(u * 13 + 1)
    if v > hill:
        return (0.1 + 0.15 * v, 0.35 + 0.2 * (1 - v), 0.18)
    d = math.hypot(u - 0.7, v - 0.4)
    if d < 0.1:
        return (1, 0.85, 0.4)
    return (0.95 - 0.5 * v, 0.45 + 0.1 * v, 0.35 + 0.5 * v)


def paint_grid(c, x0, y0, w, h, n, done, t):
    cw, ch = w / n, h / (n * 9 / 16)
    rows = int(n * 9 / 16)
    total = n * rows
    for k in range(total):
        i, j = k % n, k // n
        if k < done:
            c.set_source_rgb(*landscape_pixels((i + 0.5) / n, (j + 0.5) / rows))
        else:
            c.set_source_rgba(0.1, 0.12, 0.15, 1)
        c.rectangle(x0 + i * cw, y0 + j * ch, cw - 1, ch - 1); c.fill()


def scene_gpu_cores(c, x):
    """CPU: a few big cores paint pixels one by one. GPU: thousands of small cores paint all at once."""
    t, lt, frac = x.t, x.lt, x.frac
    bx, by, bw, bh = stage_full()
    for side in range(2):
        a = ramp(frac, 0.02 + side * 0.35, 0.08 + side * 0.35)
        if a <= 0:
            continue
        if PORTRAIT:
            box = (bx, by + side * bh / 2, bw, bh / 2 - 40)
        else:
            box = (bx + side * bw / 2 + 20, by, bw / 2 - 40, bh - 60)
        x0, y0, w, h = box
        title = "CPU: 8 BIG CORES" if side == 0 else "GPU: THOUSANDS OF SMALL CORES"
        col = BLUE if side == 0 else GREEN
        text_center(c, title, x0 + w / 2, y0 + 20, 34, col, a)
        pw, ph = w * 0.9, w * 0.9 * 9 / 16
        if ph > h - 150:
            ph = h - 150; pw = ph * 16 / 9
        gx, gy = x0 + (w - pw) / 2, y0 + 50
        n = 32
        rows = int(n * 9 / 16)
        loc = x.at(0.08 + side * 0.35)
        if side == 0:
            done = int(max(0, loc) * 18)
        else:
            done = int(n * rows * ease(clamp(loc / 1.2)))
        paint_grid(c, gx, gy, pw, ph, n, min(done, n * rows), t)
        # the cores
        cy0 = gy + ph + 25
        if side == 0:
            for k in range(8):
                rrect(c, gx + k * pw / 8 + 6, cy0, pw / 8 - 12, 50, 8)
                c.set_source_rgba(*col, (0.4 + 0.6 * (math.sin(t * 10 + k) > 0)) * a); c.fill()
        else:
            for k in range(160):
                i, j = k % 40, k // 40
                c.rectangle(gx + i * pw / 40 + 1, cy0 + j * 13, pw / 40 - 2, 10)
                c.set_source_rgba(*col, (0.35 + 0.65 * (math.sin(t * 14 + k * 0.7) > 0)) * a); c.fill()
        x.once(f"side{side}", "pop", 0.02 + side * 0.35)
    el.caption(c, x.seg["caption"], lt)


def scene_heat(c, x):
    """CPU heating up, heat flowing into the heatsink, the fan blowing it away, temperature gauge."""
    t, lt, frac = x.t, x.lt, x.frac
    box = stage()
    bx, by, bw, bh = box
    target = float(x.seg.get("temp", 70) or 70)
    fan_on = ramp(frac, 0.4, 0.5) if x.seg.get("fan", True) else 0
    heat = ease(ramp(frac, 0.05, 0.4)) * (1 - 0.35 * fan_on)
    cx_, cy_ = bx + bw * 0.42, by + bh * 0.66
    s = min(bw, bh) / 700
    # chip
    draw_cpu_chip(c, t, cx_ - 110 * s, cy_, 220 * s, 70 * s, heat)
    # heatsink fins
    for k in range(11):
        xx = cx_ - 200 * s + k * 40 * s
        g = cairo.LinearGradient(0, cy_ - 300 * s, 0, cy_)
        g.add_color_stop_rgba(0, 0.6, 0.62, 0.66, 1); g.add_color_stop_rgba(1, 0.8 + 0.2 * heat, 0.5, 0.4, 1)
        c.rectangle(xx, cy_ - 300 * s, 16 * s, 300 * s); c.set_source(g); c.fill()
    c.rectangle(cx_ - 210 * s, cy_ - 20 * s, 420 * s, 20 * s); c.set_source_rgba(0.75, 0.5, 0.35, 1); c.fill()
    # heat rising
    c.save(); c.set_operator(cairo.OPERATOR_ADD)
    rnd = random.Random(5)
    for i in range(30):
        u = (t * 0.5 + rnd.random()) % 1
        xx = cx_ + rnd.uniform(-190, 190) * s + fan_on * u * 300 * s
        yy = cy_ - u * 380 * s
        soft_blob(c, xx, yy, 22 * s, (1, 0.4 + 0.3 * u, 0.1), 0.5 * heat * (1 - u))
    c.restore()
    fan(c, cx_ - 330 * s, cy_ - 150 * s, 110 * s, t, 14 * fan_on, 1.0)
    if fan_on > 0:
        el.air_streaks(c, t, fan_on * 0.8, cy_ - 280 * s, cy_ - 20 * s) if not PORTRAIT else None
    # thermometer
    temp = 25 + (target - 25) * ease(ramp(frac, 0.05, 0.4)) - 0 * fan_on
    if fan_on > 0:
        temp = lerp(temp, max(35, target * 0.7), fan_on * ramp(frac, 0.5, 0.8))
    tx, ty = bx + bw - 90 * s - 40, by + 60
    th = bh - 160
    rrect(c, tx - 18, ty, 36, th, 18); c.set_source_rgba(1, 1, 1, 0.12); c.fill()
    lv = clamp((temp - 20) / 80)
    col = (lerp(0.3, 1, lv), lerp(0.7, 0.3, lv), lerp(1, 0.1, lv))
    rrect(c, tx - 12, ty + th * (1 - lv), 24, th * lv, 12); c.set_source_rgba(*col, 1); c.fill()
    c.arc(tx, ty + th + 20, 34, 0, 2 * math.pi); c.fill()
    text_center(c, f"{temp:.0f}°C", tx, ty - 30, 40, WHITE)
    info_panel(c, x, x.seg.get("title") or "HEAT", x.seg.get("facts") or
               ["Every switch makes a little heat", "Heatsink spreads it out", "Fan blows it away"], RED)
    x.once("fan", "whoosh", 0.4)
    el.caption(c, x.seg["caption"], lt)


def scene_power(c, x):
    """Wall AC (wavy) goes into the PSU and comes out as steady DC rails."""
    t, lt, frac = x.t, x.lt, x.frac
    bx, by, bw, bh = stage_full()
    if PORTRAIT:
        ac_box, psu_c, dc_y0 = (bx, by + 40, bw, 220), (bx + bw / 2, by + 440), by + 620
    else:
        ac_box, psu_c, dc_y0 = (bx, by + bh * 0.25, bw * 0.36, 260), (bx + bw * 0.5, by + bh * 0.4), None
    # AC wave
    a = ramp(frac, 0.02, 0.1)
    x0, y0, w, h = ac_box
    c.set_source_rgba(*YELLOW, a); c.set_line_width(5)
    for i in range(201):
        u = i / 200
        yy = y0 + h / 2 - h * 0.4 * math.sin(u * 4 * math.pi * 2 - t * 8)
        (c.move_to if i == 0 else c.line_to)(x0 + u * w, yy)
    c.stroke()
    text_center(c, "AC from the wall: 230 V, flips 50 times a second", x0 + w / 2, y0 + h + 30, 28, SOFT, a, bold=False) \
        if not PORTRAIT else el.text_fit(c, "Wall AC: 230 V, flips 50 times a second", x0 + w / 2, y0 + h + 20, 30, w, SOFT, a, bold=False)
    # PSU box
    b = ramp(frac, 0.15, 0.22)
    px_, py_ = psu_c
    s = 150 if not PORTRAIT else 130
    el.card(c, px_ - s, py_ - s * 0.8, 2 * s, 1.6 * s, b, ACCENT)
    fan(c, px_, py_ - 10, s * 0.5, t, 9, b)
    text_center(c, "PSU", px_, py_ + s * 0.62, 40, WHITE, b)
    # DC rails
    rails = [("12 V", "CPU, GPU", RED), ("5 V", "USB, drives", YELLOW), ("3.3 V", "RAM, chips", CYAN)]
    for i, (v, who, col) in enumerate(rails):
        k = ramp(frac, 0.3 + i * 0.1, 0.38 + i * 0.1)
        if k <= 0:
            continue
        if PORTRAIT:
            yy = dc_y0 + 60 + i * 120
            xs, xe = bx + 40, bx + bw - 40
        else:
            yy = by + bh * 0.2 + i * 150
            xs, xe = px_ + s + 20, bx + bw - 40
        c.move_to(xs, yy); c.line_to(xs + (xe - xs) * k, yy); c.set_source_rgba(*col, 1); c.set_line_width(8); c.stroke()
        c.save(); c.set_operator(cairo.OPERATOR_ADD)
        for j in range(5):
            u = (t * 0.6 + j / 5) % 1
            if u < k:
                soft_blob(c, xs + (xe - xs) * u, yy, 16, col, 0.8)
        c.restore()
        el.text_left(c, v, xs, yy - 22, 40, col, k)
        el.text_left(c, who, xs + 140, yy - 22, 32, SOFT, k, bold=False)
        x.once(f"r{i}", "pop", 0.3 + i * 0.1)
    el.caption(c, x.seg["caption"], lt)


def scene_stat(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    k = pop(lt, 0.3)
    yy = H * (0.38 if not PORTRAIT else 0.36)
    c.save(); c.set_operator(cairo.OPERATOR_ADD)
    soft_blob(c, W / 2, yy, 380 + 30 * math.sin(t * 3), ACCENT, 0.18)
    c.restore()
    el.text_fit(c, x.seg.get("stat", ""), W / 2, yy, 170 if not PORTRAIT else 130, W * 0.85, ACCENT, min(1, k), shadow=True)
    if PORTRAIT:
        pics.text_block(c, x.seg.get("sub", ""), W / 2, yy + 140, 44, W - 180, SOFT, ramp(frac, 0.05, 0.12), bold=False)
    else:
        el.text_fit(c, x.seg.get("sub", ""), W / 2, yy + 130, 44, W * 0.85, SOFT, ramp(frac, 0.05, 0.12), bold=False)
    for i, f in enumerate((x.seg.get("facts") or [])[:3]):
        a = pop(x.at(0.15) - i * 0.6)
        if a > 0:
            x.once(f"sf{i}", "pop", at_time=0.15 * x.dur + i * 0.6)
        el.text_fit(c, f, W / 2, yy + 250 + i * 70 + (60 if PORTRAIT else 0), 40, W * 0.85, WHITE, min(1, a))
    x.once("riser", "riser", 0.0)
    el.caption(c, x.seg["caption"], lt)


def scene_tip(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    node = x.seg.get("node") if x.seg.get("node") in NODES else "cpu"
    bx, by, bw, bh = stage()
    s = min(bw, bh) * 0.55
    bob = 10 * math.sin(t * 2)
    c.save(); c.set_operator(cairo.OPERATOR_ADD); soft_blob(c, bx + bw / 2, by + bh / 2, s, ACCENT, 0.12); c.restore()
    node_icon(c, node, bx + bw / 2, by + bh / 2 + bob, s, t)
    kind = x.seg.get("icon", "wrench")
    if kind in ("oil", "filter", "clock", "warn", "wrench"):
        el.icon(c, kind, bx + bw / 2 + s * 0.55, by + bh / 2 - s * 0.45, s * 0.35, RED if kind == "warn" else ACCENT)
    info_panel(c, x, x.seg.get("title") or "TIP", x.seg.get("facts") or [])
    el.caption(c, x.seg["caption"], lt)


def scene_myth(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    m = 1 - ramp(frac, 0.25, 0.3)
    if frac >= 0.25:
        bx, by, bw, bh = stage()
        node = x.seg.get("node") if x.seg.get("node") in NODES else "cpu"
        node_icon(c, node, bx + bw / 2, by + bh / 2, min(bw, bh) * 0.5, t)
        px_, py_, pw_, ph_ = panel_box()
        el.card(c, px_, py_, pw_, ph_, 1.0, GREEN)
        if PORTRAIT:
            el.stamp(c, "FACT", px_ + pw_ - 150, py_ + ph_ - 75, GREEN, pop(x.at(0.27), 0.3), 0.08, 0.55)
            el.bullets(c, x.seg.get("facts") or [], x.at(0.33), px_ + 40, py_ + 70, start=0, step=0.9, size=34, gap=60, mark=GREEN)
        else:
            el.stamp(c, "FACT", px_ + pw_ / 2, py_ + 110, GREEN, pop(x.at(0.27), 0.3), 0.08)
            el.bullets(c, x.seg.get("facts") or [], x.at(0.33), px_ + 50, py_ + 300, start=0, step=0.9, size=34, gap=80, mark=GREEN)
        x.once("fact", "thump", 0.27)
    if m > 0:
        c.push_group()
        c.set_source_rgb(0.04, 0.02, 0.025); c.paint()
        qx, dy, mw = (W / 2, 300, 860) if PORTRAIT else (W / 2, 0, 1700)
        el.stamp(c, "MYTH", qx, 380 + dy, RED, pop(lt - 0.15, 0.3))
        el.text_fit(c, "\u201c" + x.seg.get("myth", "") + "\u201d", qx, 620 + dy, 64, mw, WHITE, clamp(lt * 2 - 0.6))
        el.icon(c, "warn", qx, 800 + dy, 110, RED, clamp(lt * 2 - 1))
        c.pop_group_to_source(); c.paint_with_alpha(m)
        x.once("myth", "thump", at_time=0.15)
    el.caption(c, x.seg["caption"] if frac < 0.25 else x.seg.get("fact_caption", "THE FACT"),
               lt if frac < 0.25 else x.at(0.25))


def scene_recap(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    items = [i for i in (x.seg.get("items") or []) if isinstance(i, (list, tuple)) and len(i) >= 2][:4]
    n = max(1, len(items))
    bx, by, bw, bh = stage_full()
    for k, (node, line) in enumerate(items):
        a = min(1, pop(lt - 0.2 - k * 0.4, 0.3))
        if a <= 0:
            continue
        x.once(f"r{k}", "pop", at_time=0.2 + k * 0.4)
        if PORTRAIT:
            cw_, ch_ = bw, (bh - 40) / n - 20
            x0, y0 = bx, by + k * (ch_ + 20)
            el.card(c, x0, y0 + 30 * (1 - a), cw_, ch_, a, ACCENT)
            node_icon(c, node if node in NODES else "app", x0 + 120, y0 + ch_ / 2, min(150, ch_ * 0.7), t, a)
            pics.text_block(c, str(line), x0 + 240 + (cw_ - 260) / 2, y0 + ch_ / 2, 36, cw_ - 280, WHITE, a)
        else:
            cw_ = (bw - (n - 1) * 30) / n
            x0, y0, ch_ = bx + k * (cw_ + 30), by + 20, bh - 120
            el.card(c, x0, y0 + 40 * (1 - a), cw_, ch_, a, ACCENT)
            text_center(c, str(k + 1), x0 + cw_ / 2, y0 + 70, 56, ACCENT, a)
            node_icon(c, node if node in NODES else "app", x0 + cw_ / 2, y0 + ch_ * 0.42, min(220, cw_ * 0.6), t, a)
            pics.text_block(c, str(line), x0 + cw_ / 2, y0 + ch_ * 0.78, 38, cw_ - 50, WHITE, a)
    el.caption(c, x.seg["caption"], lt)


def scene_outro(c, x):
    if PORTRAIT:
        pics.text_block(c, x.seg.get("caption", ""), W / 2, H / 2, 70, W - 200, WHITE, min(1, x.lt / 0.4))
        return
    el.scene_outro(c, x)


SCENES = {"hook": scene_hook, "part": scene_part, "flow": scene_flow, "cpu_core": scene_cpu_core,
          "binary": scene_binary, "clock": scene_clock, "bars": scene_bars, "storage": scene_storage,
          "ram_cells": scene_ram_cells, "gpu_cores": scene_gpu_cores, "heat": scene_heat, "power": scene_power,
          "stat": scene_stat, "tip": scene_tip, "myth": scene_myth, "recap": scene_recap, "outro": scene_outro}


# ------------------------------------------------------------------ frames
XFADE = 0.3


def draw_seg(c, seg, lt, t, ev):
    x = Ctx(seg, lt, t, ev)
    backdrop(c, t)
    c.save()
    punch = max(0.0, 1 - lt / 0.25)
    if punch > 0 and seg["scene"] not in ("hook", "outro"):
        z = 1 + 0.03 * punch
        c.translate(W / 2, H / 2); c.scale(z, z); c.translate(-W / 2, -H / 2)
    SCENES.get(seg["scene"], scene_stat)(c, x)
    c.restore()


def draw_frame(c, tl, t, ev, quiet):
    seg, lt = tl.at(t)
    ev.t = t
    c.set_source_rgb(0, 0, 0); c.paint()
    draw_seg(c, seg, lt, t, ev)
    i = tl.segs.index(seg)
    if i > 0 and lt < XFADE:
        prev = tl.segs[i - 1]
        c.push_group()
        draw_seg(c, prev, prev["dur"], t, quiet)
        c.pop_group_to_source()
        c.paint_with_alpha(1 - lt / XFADE)
    el.brand(c)
    if PORTRAIT and t > tl.total - 2.3:
        a = clamp((t - (tl.total - 2.3)) / 0.25)
        c.set_source_rgba(0.01, 0.015, 0.025, 0.8 * a); c.paint()
        es.bolt_icon(c, es.MIDX, 760, 56, ACCENT, a)
        text_center(c, "FULL VIDEO", es.MIDX, 900, 84, WHITE, a, shadow=True)
        text_center(c, "on Scarf and Bolts", es.MIDX, 990, 46, SOFT, a, bold=False)
        el.text_fit(c, tl.title, es.MIDX, 1070, 40, 800, ACCENT, a)
        ev.once(("endtag", 0), "pop")
    es.finish(c, t)


def render(script_path, voice_dir, out_mp4, only=None):
    script, vd, tl = el.load(script_path, voice_dir, only)
    n = int(tl.total * FPS)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    c = cairo.Context(surf)
    ev, quiet = el.Events(), pics.Quiet()
    silent = out_mp4 + ".silent.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                           "-pix_fmt", "yuv420p", silent], stdin=subprocess.PIPE)
    prev = None
    for i in range(n):
        t = i / FPS
        seg, _ = tl.at(t)
        if seg is not prev and prev is not None:
            ev.t = t; ev.add("whoosh", -0.15)
        prev = seg
        draw_frame(c, tl, t, ev, quiet)
        surf.flush()
        ff.stdin.write(bytes(surf.get_data()))
        if i % (FPS * 20) == 0:
            print(f"  {t:6.1f}s / {tl.total:.1f}s", flush=True)
    ff.stdin.close(); ff.wait()
    pics.mix_audio(tl, vd, ev.list, out_mp4 + ".wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", silent, "-i", out_mp4 + ".wav", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4], check=True)
    Path(silent).unlink(); Path(out_mp4 + ".wav").unlink()
    print(f"{out_mp4}: {tl.total:.1f}s, {n} frames, {len(ev.list)} sound events")


def stills(script_path, voice_dir, out_dir, times, only=None):
    script, vd, tl = el.load(script_path, voice_dir, only)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    c = cairo.Context(surf)
    for k, s in enumerate(times):
        if ":" in s:
            sid, f = s.split(":")
            seg = next(x for x in tl.segs if x["id"] == sid)
            t = seg["start"] + float(f) * seg["dur"]
        else:
            t = float(s)
        draw_frame(c, tl, t, el.Events(), pics.Quiet())
        surf.flush()
        surf.write_to_png(str(out / f"{'P' if PORTRAIT else 'L'}{k:02d}_{s.replace(':', '_')}.png"))
    print("total", round(tl.total, 1), "s")


if __name__ == "__main__":
    args = sys.argv[1:]
    only = None
    if "--short" in args:
        i = args.index("--short")
        only = args[i + 1].split(",")
        del args[i:i + 2]
        set_portrait()
    if "--frames" in args:
        i = args.index("--frames")
        stills(*args[:3], args[i + 1:], only)
    else:
        render(*args[:3], only)
