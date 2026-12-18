"""Long explainer video (16:9, 1920x1080): "How a 4-stroke bike engine works".

Reuses the engine drawing from engine_short.py (same world coordinates) and adds the
long-form scenes: parts tour, number cards, history, flywheel, camshaft, throttle, cooling,
tips, myth vs fact, recap and end card.

    python engine_long.py <script.json> <voice_dir> <out.mp4>
    python engine_long.py <script.json> <voice_dir> <out_dir> --frames 3.5 40 120   (preview stills)
"""
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import cairo
import numpy as np

import audio
import engine_short as es
from engine_short import (ACCENT, ALU, BORE_L, BORE_R, CX, CY, DARK, EX_X, FPS, HEAD_Y, IN_X, LIFT, PHASE,
                          PHASES, PLUG_TIP, R, SR, STEEL, ball, cyl, ease, kf, pop, rrect, shade, snap,
                          soft_blob, text_center, font)

# ------------------------------------------------------------------ layout (16:9)
W, H = 1920, 1080
es.W, es.H = W, H
es.GRAIN, es._GRAIN_BUF = es._grain()
es.VIEW_TOP = 0
FOCUS = (690, 600)
es.FOCUS = FOCUS
K = 0.78                       # world → screen scale relative to the vertical Short
PANEL = (1270, 190, 600, 790)  # right-hand info panel: x, y, w, h
PX, PY, PW, PH = PANEL
PMX = PX + PW / 2
LX, RXE = 70, 1225             # label spots: left edge / right edge
L_TOP, L_MID, L_LOW, L_BOT = (LX, 300), (LX, 560), (LX, 780), (LX, 930)
R_TOP, R_MID, R_LOW, R_BOT = (RXE, 300), (RXE, 560), (RXE, 780), (RXE, 930)
WHITE = (1, 1, 1)
SOFT = (0.75, 0.82, 0.9)
RED = (1.0, 0.25, 0.2)
GREEN = (0.3, 0.85, 0.45)
BLUE = (0.35, 0.7, 1.0)


def C(wx, wy, z):
    """A camera in Short units → scaled for 16:9."""
    return (wx, wy, z * K)


WIDE = C(540, 930, 0.95)


PORTRAIT = False


def set_portrait():
    """Switch every layout constant to the vertical Short (1080x1920, Shorts safe zone)."""
    global PORTRAIT, W, H, FOCUS, K, WIDE, PANEL, PX, PY, PW, PH, PMX
    global L_TOP, L_MID, L_LOW, L_BOT, R_TOP, R_MID, R_LOW, R_BOT
    PORTRAIT = True
    W, H = 1080, 1920
    es.W, es.H = W, H
    es.GRAIN, es._GRAIN_BUF = es._grain()
    es.VIEW_TOP = 404
    FOCUS = (es.MIDX, 770)
    es.FOCUS = FOCUS
    K = 0.68
    WIDE = C(540, 930, 0.95)
    PANEL = (es.SAFE[0], 1125, es.SAFE[2] - es.SAFE[0], 350)
    PX, PY, PW, PH = PANEL
    PMX = PX + PW / 2
    x0, x1 = es.SAFE[0], es.SAFE[2]
    L_TOP, L_MID, L_LOW, L_BOT = (x0, 520), (x0, 720), (x0, 900), (x0, 1050)
    R_TOP, R_MID, R_LOW, R_BOT = (x1, 520), (x1, 720), (x1, 900), (x1, 1050)


def text_fit(c, s, x, y, size, maxw, rgb=(1, 1, 1), alpha=1.0, bold=True, shadow=False):
    font(c, size, bold)
    w = c.text_extents(s).x_advance
    text_center(c, s, x, y, size * min(1, maxw / max(w, 1)), rgb, alpha, bold, shadow=shadow)


def lerp(a, b, k):
    return a + (b - a) * k


def clamp01(x):
    return max(0.0, min(1.0, x))


def ramp(frac, a, b):
    return clamp01((frac - a) / max(b - a, 1e-6))


def fade_io(frac, dur, a=0.25):
    """Alpha that pops in and fades out at the very end of a segment."""
    return clamp01(frac * dur / a) * clamp01((1 - frac) * dur / 0.3)


# ------------------------------------------------------------------ shared overlays
def caption(c, s, lt, sub=None):
    if PORTRAIT:
        es.draw_caption(c, s, lt, sub)
        return
    k = pop(lt, 0.22)
    g = cairo.LinearGradient(0, 0, 0, 220)
    g.add_color_stop_rgba(0, 0.01, 0.02, 0.03, 0.85); g.add_color_stop_rgba(1, 0.01, 0.02, 0.03, 0)
    c.set_source(g); c.rectangle(0, 0, W, 220); c.fill()
    font(c, 64)
    e = c.text_extents(s)
    a = min(1, k * 1.5)
    x, y = 80 - 30 * (1 - min(k, 1)), 112
    c.set_source_rgba(0, 0, 0, 0.55 * a); c.move_to(x + 3, y + 4); es.show(c, s)
    c.set_source_rgba(1, 1, 1, a); c.move_to(x, y); es.show(c, s)
    c.set_source_rgba(*ACCENT, a)
    rrect(c, 80, 132, (e.x_advance * 0.25 + 60) * min(k, 1), 8, 4); c.fill()
    if sub:
        font(c, 32, bold=False)
        c.set_source_rgba(*SOFT, a); c.move_to(82, 180); es.show(c, sub)


def brand(c):
    if PORTRAIT:
        es.draw_brand(c)
        return
    font(c, 24); e = c.text_extents("SCARF AND BOLTS")
    x0 = W - 60 - e.x_advance
    es.bolt_icon(c, x0 - 22, 1036, 13, ACCENT, 0.8)
    c.set_source_rgba(1, 1, 1, 0.65)
    c.move_to(x0, 1044); es.show(c, "SCARF AND BOLTS")


def card(c, x, y, w, h, alpha=1.0, rgb=None, r=28):
    rrect(c, x + 4, y + 8, w, h, r); c.set_source_rgba(0, 0, 0, 0.35 * alpha); c.fill()
    rrect(c, x, y, w, h, r)
    g = cairo.LinearGradient(0, y, 0, y + h)
    g.add_color_stop_rgba(0, 0.09, 0.12, 0.17, 0.93 * alpha); g.add_color_stop_rgba(1, 0.035, 0.05, 0.075, 0.93 * alpha)
    c.set_source(g); c.fill_preserve()
    c.set_source_rgba(*(rgb or (0.4, 0.5, 0.62)), (0.9 if rgb else 0.35) * alpha); c.set_line_width(3); c.stroke()


def panel(c, alpha=1.0, rgb=None):
    card(c, PX, PY, PW, PH, alpha, rgb)


def text_left(c, s, x, y, size, rgb=WHITE, alpha=1.0, bold=True):
    font(c, size, bold)
    c.set_source_rgba(*rgb, alpha); c.move_to(x, y); es.show(c, s)


def bullets(c, items, lt, x, y, start=0.6, step=0.9, size=38, gap=70, rgb=WHITE, mark=ACCENT):
    """Lines that pop in one after another. Returns how many are visible."""
    shown = 0
    for i, s in enumerate(items):
        a = pop(lt - start - i * step, 0.25)
        if a <= 0:
            continue
        shown += 1
        k = min(a, 1)
        yy = y + i * gap
        c.set_source_rgba(*mark, k); c.arc(x + 12, yy - size * 0.33, 9, 0, 2 * math.pi); c.fill()
        text_left(c, s, x + 40 - 20 * (1 - k), yy, size, rgb, k, bold=False)
    return shown


def label(c, s, cam, anchor, spot, alpha, rgb=ACCENT):
    if alpha <= 0:
        return
    ax, ay = es.to_screen(cam, anchor)
    if -50 <= ax <= W + 50 and -50 <= ay <= H + 50:
        es.label(c, s, (ax, ay), spot, alpha, rgb)


def flash(c, lt, strength=0.1):
    if lt < 0.1:
        c.set_source_rgba(1, 1, 1, strength * (1 - lt / 0.1)); c.paint()


def count_text(v, fmt):
    return fmt.format(v)


# ------------------------------------------------------------------ the engine on stage
def engine(c, cam, phi, t, spark=0.0, burst=0.0, glow=0.0, wheel=0.0, stroke=None, shadow=True, shake=(0, 0)):
    c.save()
    if PORTRAIT:  # stage = between the caption and the info card
        c.rectangle(0, es.VIEW_TOP, W, PY - 12 - es.VIEW_TOP); c.clip()
    if shadow:
        es.soft_shadow(c, cam, es.engine_silhouette, (20, 30), 0.55, 10)
    c.save()
    es.cam_apply(c, cam, shake)
    pin = es.draw_engine(c, phi, t, spark, burst, glow, wheel, stroke)
    c.restore()
    c.restore()
    if PORTRAIT:
        es.view_edge(c)
    return pin


def spotlight(c, cam, shape, alpha, rgb=ACCENT, pulse=0.0):
    """Dim everything except one part, and outline it with a glow."""
    if alpha <= 0:
        return
    c.push_group()
    c.set_source_rgba(0.01, 0.015, 0.02, 0.66); c.paint()
    c.save(); es.cam_apply(c, cam); shape(c); c.restore()
    c.set_operator(cairo.OPERATOR_DEST_OUT); c.set_source_rgba(0, 0, 0, 1); c.fill()
    c.pop_group_to_source(); c.paint_with_alpha(alpha)
    c.save(); es.cam_apply(c, cam); shape(c); c.restore()
    c.save(); c.set_operator(cairo.OPERATOR_ADD)
    for w, a in ((14, 0.12), (6, 0.35), (2.5, 0.9)):
        c.set_source_rgba(*rgb, a * alpha * (0.75 + 0.25 * pulse)); c.set_line_width(w); c.stroke_preserve()
    c.new_path(); c.restore()


def piston_top(phi):
    return es.piston_pin_y(math.radians(phi % 360)) - 80


def shape_cylinder(c):
    es.wall_shape(c)
    c.rectangle(BORE_L - 1, HEAD_Y, BORE_R - BORE_L + 2, 420)


def shape_piston(phi):
    def f(c):
        rrect(c, BORE_L + 2, piston_top(phi) - 2, BORE_R - BORE_L - 4, 174, 10)
    return f


def shape_crank(phi):
    def f(c):
        th = math.radians(phi % 360)
        pin = es.piston_pin_y(th)
        cpx, cpy = es.crank_pin(th)
        dx, dy = cpx - CX, cpy - pin
        d = math.hypot(dx, dy); nx, ny = -dy / d, dx / d
        c.arc(CX, CY, 178, 0, 2 * math.pi); c.close_path()
        c.new_sub_path()
        c.move_to(CX + nx * 34, pin + ny * 34); c.line_to(cpx + nx * 50, cpy + ny * 50)
        c.line_to(cpx - nx * 50, cpy - ny * 50); c.line_to(CX - nx * 34, pin - ny * 34); c.close_path()
        c.new_sub_path(); c.arc(CX, pin, 36, 0, 2 * math.pi); c.close_path()
    return f


def shape_valves(c):
    for x in (IN_X, EX_X):
        rrect(c, x - 50, 425, 100, HEAD_Y + LIFT - 420, 12)


def shape_plug(c):
    rrect(c, 506, 394, 68, 316, 14)


# ------------------------------------------------------------------ cycle dial (panel)
def dial(c, phi, x, y, r, alpha=1.0, show_text=True):
    """720° cycle as a ring of 4 coloured quarters with a pointer."""
    pm = phi % 720
    base = -math.pi / 2
    for i, ph in enumerate(PHASES):
        a0 = base + i * math.pi / 2 + 0.03
        a1 = base + (i + 1) * math.pi / 2 - 0.03
        active = int(pm // 180) == i
        c.set_source_rgba(*PHASE[ph], (0.95 if active else 0.28) * alpha)
        c.set_line_width(46 if active else 34)
        c.new_path(); c.arc(x, y, r, a0, a1); c.stroke()
        am = (a0 + a1) / 2
        text_center(c, ph.upper(), x + (r + 62) * math.cos(am), y + (r + 62) * math.sin(am), 24,
                    PHASE[ph] if active else (0.6, 0.65, 0.7), alpha)
    a = base + pm / 720 * 2 * math.pi
    kx, ky = x + r * math.cos(a), y + r * math.sin(a)
    c.new_path(); c.arc(kx, ky, 22, 0, 2 * math.pi); c.set_source_rgba(1, 1, 1, alpha); c.fill()
    c.arc(kx, ky, 11, 0, 2 * math.pi); c.set_source_rgba(0.05, 0.07, 0.1, alpha); c.fill()
    if show_text:
        text_center(c, f"{int(pm)}°", x, y - 12, 48, WHITE, alpha)
        text_center(c, f"crank turn {1 + int(pm // 360)} of 2", x, y + 36, 24, SOFT, alpha, bold=False)


# ------------------------------------------------------------------ extra machine parts
CAM_Y, CAM_RB = 396, 30          # camshaft centres sit just above the valve stems
CRANK_SPR, CAM_SPR = 26, 52      # cam sprockets are twice as big → half speed


def cam_profile(c, x, y, ang, lift_max=LIFT, rb=CAM_RB):
    """Egg-shaped cam lobe; ang points the nose."""
    c.new_path()
    for i in range(73):
        a = 2 * math.pi * i / 72
        d = (a - ang + math.pi) % (2 * math.pi) - math.pi
        bump = lift_max * max(0, math.cos(d * 1.6)) ** 1.5 if abs(d) < math.pi / 3.2 else 0
        rr = rb + bump
        c.line_to(x + rr * math.cos(a), y + rr * math.sin(a))
    c.close_path()


def draw_camshafts(c, phi, alpha=1.0, chain_a=1.0):
    """Two overhead cams (one per valve) driven at half crank speed by a timing chain."""
    th = math.radians(phi)
    cam_th = th / 2
    c.push_group()
    # timing chain loop: crank sprocket ↔ two cam sprockets
    pts = []
    for i in range(0, 91, 6):   # crank sprocket bottom half (right → left)
        a = math.radians(i * 2)
        pts.append((CX + CRANK_SPR * math.cos(a), CY + CRANK_SPR * math.sin(a)))
    for i in range(0, 91, 6):   # left cam sprocket, left → top
        a = math.pi + math.radians(i)
        pts.append((IN_X + CAM_SPR * math.cos(a), CAM_Y + CAM_SPR * math.sin(a)))
    for i in range(0, 91, 6):   # right cam sprocket, top → right
        a = -math.pi / 2 + math.radians(i)
        pts.append((EX_X + CAM_SPR * math.cos(a), CAM_Y + CAM_SPR * math.sin(a)))
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
    c.close_path()
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.set_source_rgba(0.08, 0.08, 0.09, 0.9 * chain_a); c.set_line_width(13); c.stroke_preserve()
    c.set_source_rgba(0.8, 0.82, 0.86, chain_a); c.set_line_width(6)
    c.set_dash([9, 7], (-th * CRANK_SPR) % 16); c.stroke(); c.set_dash([])
    # sprockets
    for (x, y, r, rot) in ((CX, CY, CRANK_SPR, th), (IN_X, CAM_Y, CAM_SPR, cam_th), (EX_X, CAM_Y, CAM_SPR, cam_th)):
        n = max(8, int(r * 0.42))
        c.save(); c.translate(x, y); c.rotate(rot)
        for k in range(n):
            c.rotate(2 * math.pi / n); c.rectangle(-3.5, -r - 5, 7, 9)
        c.arc(0, 0, r, 0, 2 * math.pi)
        c.restore()
        c.set_source(ball(x, y, r + 5, (0.85, 0.6, 0.25))); c.fill()
        c.save(); c.translate(x, y); c.rotate(rot)
        c.set_source_rgba(1, 1, 1, 0.8); c.rectangle(-2, -r + 4, 4, r * 0.5); c.fill()  # timing mark
        c.restore()
    # lobes: nose pointing down (towards the valve) at that valve's peak lift
    for x, peak in ((IN_X, 90), (EX_X, 630)):
        ang = math.pi / 2 + (th - math.radians(peak)) / 2
        cam_profile(c, x, CAM_Y, ang)
        c.set_source(ball(x, CAM_Y, CAM_RB + LIFT, shade(STEEL, 1.05))); c.fill_preserve()
        c.set_source_rgba(0.1, 0.1, 0.12, 0.8); c.set_line_width(2.5); c.stroke()
        c.set_source(ball(x, CAM_Y, 12, DARK)); c.arc(x, CAM_Y, 12, 0, 2 * math.pi); c.fill()
    c.pop_group_to_source(); c.paint_with_alpha(alpha)


def flywheel_ring(c, phi, energy, alpha=1.0):
    th = math.radians(phi)
    c.push_group()
    c.arc(CX, CY, 232, 0, 2 * math.pi); c.arc_negative(CX, CY, 188, 2 * math.pi, 0)
    g = cairo.RadialGradient(CX - 60, CY - 80, 40, CX, CY, 240)
    g.add_color_stop_rgb(0, 0.85, 0.87, 0.9); g.add_color_stop_rgb(0.7, 0.45, 0.47, 0.5); g.add_color_stop_rgb(1, 0.2, 0.21, 0.23)
    c.set_source(g); c.fill()
    c.set_source_rgba(0, 0, 0, 0.5); c.set_line_width(5)
    for k in range(8):  # marks so the rotation is visible
        a = th + k * math.pi / 4
        c.move_to(CX + 192 * math.cos(a), CY + 192 * math.sin(a)); c.line_to(CX + 228 * math.cos(a), CY + 228 * math.sin(a))
    c.stroke()
    c.set_operator(cairo.OPERATOR_ADD)
    c.arc(CX, CY, 232, 0, 2 * math.pi); c.arc_negative(CX, CY, 188, 2 * math.pi, 0)
    c.set_source_rgba(1, 0.5, 0.12, 0.55 * energy); c.fill()
    c.pop_group_to_source(); c.paint_with_alpha(alpha)


def butterfly(c, opening, alpha=1.0):
    """Throttle valve in the intake tube: a disc on a spindle seen edge-on."""
    x, y = 230, 575
    a = math.radians(90 - 80 * opening)
    c.save(); c.translate(x, y); c.rotate(a)
    c.set_source(cyl(-6, 6, (0.85, 0.7, 0.35))); rrect(c, -6, -34, 12, 68, 5); c.fill()
    c.restore()
    c.set_source(ball(x, y, 9, STEEL)); c.arc(x, y, 9, 0, 2 * math.pi); c.fill()


def heat_overlay(c, phi, t, k):
    """Heat map: chamber white-hot → walls red → fins orange, carried away by air."""
    if k <= 0:
        return
    top = piston_top(phi)
    c.save(); c.set_operator(cairo.OPERATOR_ADD)
    soft_blob(c, CX, (HEAD_Y + top) / 2, 220, (1, 0.55, 0.15), 0.55 * k)
    soft_blob(c, CX, HEAD_Y + 20, 110, (1, 0.95, 0.7), 0.6 * k)
    for x0, sgn in ((BORE_L - 30, -1), (BORE_R + 30, 1)):
        g = cairo.LinearGradient(x0, 0, x0 + sgn * 70, 0)
        g.add_color_stop_rgba(0, 1, 0.3, 0.05, 0.6 * k); g.add_color_stop_rgba(1, 1, 0.5, 0.1, 0.15 * k)
        c.set_source(g)
        c.rectangle(min(x0, x0 + sgn * 70), HEAD_Y - 160, 70, 560); c.fill()
    c.restore()
    rnd = random.Random(4)
    for i in range(40):  # heat particles leaving the fins with the air
        side = -1 if i % 2 else 1
        y = rnd.uniform(560, 1080)
        u = (t * 0.45 + rnd.random()) % 1
        x0 = BORE_R + 40 if side > 0 else BORE_L - 40
        x = x0 + side * u * 260
        soft_blob(c, x, y - 40 * u, 18 + 20 * u, (1, 0.45 + 0.3 * u, 0.15), 0.6 * k * (1 - u))


def air_streaks(c, t, k, y0=480, y1=1120):
    if k <= 0:
        return
    rnd = random.Random(9)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    for _ in range(26):
        y = rnd.uniform(y0, y1)
        ln = rnd.uniform(90, 200)
        x = -300 + (t * 520 + rnd.uniform(0, 1700)) % 1700
        g = cairo.LinearGradient(x, 0, x + ln, 0)
        g.add_color_stop_rgba(0, 0.6, 0.85, 1.0, 0); g.add_color_stop_rgba(1, 0.6, 0.85, 1.0, 0.45 * k)
        c.set_source(g); c.set_line_width(rnd.uniform(2, 4)); c.move_to(x, y); c.line_to(x + ln, y); c.stroke()


# ------------------------------------------------------------------ icons
def icon(c, kind, x, y, s, rgb=ACCENT, alpha=1.0):
    c.save(); c.new_path(); c.translate(x, y); c.scale(s / 100, s / 100)
    c.set_line_width(7); c.set_line_cap(cairo.LINE_CAP_ROUND); c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.set_source_rgba(*rgb, alpha)
    if kind == "oil":  # oil can
        c.move_to(-60, -10); c.line_to(20, -10); c.line_to(30, 40); c.line_to(-60, 40); c.close_path(); c.fill()
        c.move_to(20, -5); c.line_to(80, -40); c.line_to(86, -32); c.line_to(32, 10); c.close_path(); c.fill()
        rrect(c, -40, -28, 30, 18, 5); c.fill()
        c.move_to(86, -24); c.curve_to(90, -12, 96, -4, 90, 4); c.curve_to(84, 0, 84, -14, 86, -24); c.fill()
    elif kind == "filter":  # pleated filter
        rrect(c, -70, -50, 140, 100, 12); c.stroke()
        c.move_to(-58, -40)
        for i in range(8):
            c.line_to(-58 + 14.5 * (i + 0.5), 40 if i % 2 == 0 else -40)
        c.line_to(58, -40); c.stroke()
    elif kind == "clock":
        c.arc(0, 0, 62, 0, 2 * math.pi); c.stroke()
        c.move_to(0, 0); c.line_to(0, -40); c.move_to(0, 0); c.line_to(28, 12); c.stroke()
        c.arc(0, 0, 6, 0, 2 * math.pi); c.fill()
    elif kind == "warn":
        c.move_to(0, -62); c.line_to(66, 52); c.line_to(-66, 52); c.close_path(); c.stroke()
        c.move_to(0, -20); c.line_to(0, 16); c.stroke(); c.arc(0, 34, 5, 0, 2 * math.pi); c.fill()
    elif kind == "wrench":
        c.set_line_width(18); c.move_to(-50, 50); c.line_to(25, -25); c.stroke()
        c.arc(38, -38, 30, 0, 2 * math.pi); c.fill()
        c.set_source_rgba(0.04, 0.05, 0.08, alpha); c.rectangle(30, -80, 18, 44); c.fill()
    c.restore()


def stamp(c, s, x, y, rgb, k, angle=-0.12, size=1.0):
    """Rubber stamp that slams in."""
    if k <= 0:
        return
    sc = (1 + 1.4 * (1 - min(k, 1)) ** 2) * size
    c.save(); c.translate(x, y); c.rotate(angle); c.scale(sc, sc)
    font(c, 96); e = c.text_extents(s)
    w, h = e.x_advance + 70, 140
    rrect(c, -w / 2, -h / 2, w, h, 18); c.set_source_rgba(*rgb, min(1, k)); c.set_line_width(10); c.stroke()
    text_center(c, s, 0, 0, 96, rgb, min(1, k))
    c.restore()


# ------------------------------------------------------------------ old engine (history)
def otto_engine(c, x, y, s, th, alpha):
    """A big 1870s stationary gas engine: horizontal cylinder, two huge flywheels."""
    c.save(); c.translate(x, y); c.scale(s, s)
    ink = (0.25, 0.18, 0.1)
    c.set_source_rgba(*ink, alpha); c.set_line_width(6)
    rrect(c, -330, 40, 520, 60, 10); c.fill()                    # bed
    rrect(c, -320, -60, 230, 110, 14); c.fill()                   # cylinder
    for k in range(6):
        c.rectangle(-300 + k * 36, -74, 14, 138); c.fill()       # ribs
    c.move_to(-90, -5); c.line_to(60 + 40 * math.cos(th), -5 + 40 * math.sin(th)); c.set_line_width(14); c.stroke()
    for fx in (100, 160):
        c.set_line_width(14); c.arc(fx, -5, 160, 0, 2 * math.pi); c.stroke()
        c.set_line_width(8)
        for k in range(6):
            a = th + k * math.pi / 3
            c.move_to(fx, -5); c.line_to(fx + 155 * math.cos(a), -5 + 155 * math.sin(a))
        c.stroke()
    c.restore()


# ------------------------------------------------------------------ scenes
class Ctx:
    """What a scene needs for one frame."""
    def __init__(self, seg, lt, t, ev):
        self.seg, self.lt, self.t, self.ev = seg, lt, t, ev
        self.dur = seg["dur"]
        self.frac = min(lt / self.dur, 1.0)

    def once(self, key, kind, at_frac=None, at_time=None):
        at = at_time if at_time is not None else at_frac * self.dur
        if self.lt >= at:
            self.ev.once((self.seg["id"], key), kind)

    def at(self, frac):
        """Seconds since a fraction of the segment (negative before it)."""
        return self.lt - frac * self.dur


class Events:
    def __init__(self):
        self.list, self.fired, self.t = [], set(), 0.0

    def add(self, kind, dt=0.0):
        self.list.append((self.t + dt, kind))

    def once(self, key, kind):
        if key not in self.fired:
            self.fired.add(key); self.add(kind)


def running(phi):
    return es.continuous(phi)


def scene_hook(c, x):
    t, lt = x.t, x.lt
    phi = lt * 1.4 * 720 + 180
    spark, burst = running(phi)
    fl = burst * (1 - burst) * 4
    es.speed_lines(c, t, 1)
    bcam = (560, 1010, 0.82)
    es.soft_shadow(c, bcam, es.bike_silhouette, (0, 30), 0.35, 14)
    c.save(); es.cam_apply(c, bcam); es.draw_bike(c, t, fl, 16); c.restore()
    rpm = 1800 + 4700 * min(1, lt / (x.dur * 0.75)) ** 1.6
    c.save(); c.translate(PMX + 60 - es.MIDX, 560 - 560); c.scale(1, 1)
    c.translate(es.MIDX, 560); c.scale(1.6, 1.6); c.translate(-es.MIDX, -560)
    es.draw_tacho(c, rpm, min(1, lt / 0.2)); c.restore()
    if fl > 0.5:
        c.set_source_rgba(1, 0.8, 0.5, 0.1 * fl); c.paint()
    caption(c, x.seg["caption"], lt, x.seg.get("sub", "at 6000 RPM  ·  single cylinder"))


def scene_intro(c, x, layer):
    t, lt, frac = x.t, x.lt, x.frac
    phi = lt * 0.35 * 720
    spark, burst = running(phi)
    zk = ease(min(1, frac / 0.5))
    a, b = (560, 1010, 0.82), (530, 1050, 2.8)
    bcam = (lerp(a[0], b[0], zk), lerp(a[1], b[1], zk), math.exp(lerp(math.log(a[2]), math.log(b[2]), zk)))
    es.speed_lines(c, t, 1 - zk)
    c.save(); es.cam_apply(c, bcam); es.draw_bike(c, t, 0, 16 * (1 - zk) + 2); c.restore()
    fade = ramp(frac, 0.38, 0.55)
    if fade > 0:
        lc = cairo.Context(layer)
        es.studio_bg(lc)
        cam = es.cam_at(frac, [(0, C(540, 960, 1.8)), (0.38, C(540, 960, 1.8)), (0.75, WIDE), (1, WIDE)], ease)
        engine(lc, cam, phi, t, spark, burst)
        layer.flush()
        c.set_source_surface(layer, 0, 0); c.paint_with_alpha(fade)
    if fade >= 1 and x.lt > 0:
        a = ramp(frac, 0.7, 0.8)
        if a > 0:
            panel(c, a)
            text_center(c, "Most commuter bikes", PMX, PY + 90, 34, SOFT, a, bold=False)
            for i, (big, small) in enumerate(x.seg.get("facts") or (("1", "cylinder"), ("AIR", "cooled"), ("4", "strokes"), ("PETROL", "fuel"))):
                k = pop(x.at(0.72) - i * 0.25)
                yy = PY + 210 + i * 140
                text_center(c, big, PMX, yy, 64, ACCENT, min(1, k), scale=0.8 + 0.2 * min(k, 1))
                text_center(c, small, PMX, yy + 50, 30, WHITE, min(1, k), bold=False)
                if k > 0:
                    x.once(f"fact{i}", "pop", at_time=0.72 * x.dur + i * 0.25)
    caption(c, x.seg["caption"], lt)


PARTS = {
    "cylinder": dict(title="CYLINDER", cam=C(540, 880, 1.0), shape=lambda phi: shape_cylinder,
                     labels=[(0.15, "Cylinder", lambda p: (BORE_L - 15, 980), L_MID),
                             (0.5, "Cooling fins", lambda p: (BORE_R + 80, 905), R_MID)],
                     facts=["Every explosion happens here", "Fins push the heat into the air"], rate=0.12),
    "piston": dict(title="PISTON", cam=None, shape=shape_piston,
                   labels=[(0.12, "Piston", lambda p: (BORE_L + 60, p + 40), L_MID),
                           (0.45, "Piston rings", lambda p: (BORE_R - 20, p - 80 + 32), R_TOP)],
                   facts=["Slides up and down", "Rings seal in the gas"], rate=0.1),
    "crank": dict(title="ROD + CRANK", cam=C(540, 1110, 1.1), shape=shape_crank,
                  labels=[(0.12, "Connecting rod", lambda p: None, L_MID),
                          (0.42, "Crankshaft", lambda p: (CX - 130, CY + 80), L_BOT)],
                  facts=["Rod links piston to crank", "Up-down  →  round"], rate=0.3),
    "valves": dict(title="VALVES", cam=C(540, 560, 1.55), shape=lambda phi: shape_valves,
                   labels=[(0.2, "Intake valve", lambda p: (IN_X - 44, HEAD_Y + 10), L_MID, PHASE["intake"]),
                           (0.55, "Exhaust valve", lambda p: (EX_X + 44, HEAD_Y + 10), R_MID, PHASE["exhaust"])],
                   facts=["Intake: fresh mixture IN", "Exhaust: burnt gas OUT"], rate=0.25),
    "plug": dict(title="SPARK PLUG", cam=C(540, 560, 1.9), shape=lambda phi: shape_plug,
                 labels=[(0.15, "Spark plug", lambda p: (556, 520), R_MID)],
                 facts=["Fires the mixture", "Thousands of volts", "Right on time, every cycle"], rate=0.0),
}
PART_ORDER = ["cylinder", "piston", "crank", "valves", "plug"]


def scene_part(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    name = x.seg["part"]
    p = PARTS[name]
    phi = 200 + lt * p["rate"] * 720
    spark = 0.0
    if name == "plug":
        phi = 330
        for k0 in (0.45, 0.7):
            if k0 <= frac < k0 + 0.06:
                spark = 0.6 + 0.4 * math.sin(lt * 40) ** 2
            x.once(f"spark{k0}", "spark", k0)
    pin = es.piston_pin_y(math.radians(phi % 360))
    if name == "piston":
        top = pin - 80
        close = ramp(frac, 0.4, 0.5) * (1 - ramp(frac, 0.85, 0.95))
        cam = (lerp(540, BORE_R - 60, close), lerp(900, top + 40, close), K * lerp(1.0, 2.4, snap(close)))
    else:
        cam = es.cam_at(min(1, frac / 0.08), [(0, WIDE), (1, p["cam"])])
    engine(c, cam, phi, t, spark)
    hl = ramp(frac, 0.05, 0.15)
    shape = p["shape"](phi)
    spotlight(c, cam, shape, hl, pulse=math.sin(t * 5))
    if name == "cylinder":  # heat shimmering off the fins
        c.save(); es.cam_apply(c, cam); c.set_operator(cairo.OPERATOR_ADD)
        for side in (-1, 1):
            for j in range(4):
                u = (t * 0.5 + j / 4) % 1
                x0 = (BORE_R + 100 if side > 0 else BORE_L - 100) + side * u * 140
                c.move_to(x0, 740)
                for yy in range(740, 1080, 12):
                    c.line_to(x0 + 10 * math.sin(yy / 30 + t * 6 + j), yy)
                c.set_source_rgba(1, 0.55, 0.2, 0.35 * (1 - u) * hl); c.set_line_width(4); c.stroke()
        c.restore()
    for lab in p["labels"]:
        f, s, anchor, spot = lab[:4]
        rgb = lab[4] if len(lab) > 4 else ACCENT
        a = pop(x.at(f), 0.25)
        if a > 0:
            x.once(s, "pop", f)
        pt = anchor(pin)
        if pt is None:  # rod middle
            th = math.radians(phi % 360)
            cpx, cpy = es.crank_pin(th)
            pt = ((CX + cpx) / 2, (pin + cpy) / 2)
        label(c, s, cam, pt, spot, a, rgb)
    pa = ramp(frac, 0.08, 0.16)
    panel(c, pa)
    i = PART_ORDER.index(name)
    text_center(c, f"PART {i + 1} / 5", PMX, PY + 80, 28, SOFT, pa)
    for j in range(5):
        c.set_source_rgba(*(ACCENT if j <= i else (0.3, 0.35, 0.4)), pa)
        rrect(c, PMX - 150 + j * 62, PY + 110, 54, 8, 4); c.fill()
    text_fit(c, x.seg.get("title", p["title"]), PMX, PY + 200, 50, PW - 60, WHITE, pa)
    bullets(c, x.seg.get("facts") or p["facts"], x.at(0.18), PX + 60, PY + 380, start=0, step=1.2, size=34, gap=80)
    caption(c, x.seg["caption"], lt)


def scene_cycle(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    phi = lt * 0.18 * 720
    spark, burst = running(phi)
    engine(c, WIDE, phi, t, spark, burst)
    pin = es.piston_pin_y(math.radians(phi % 360))
    a = ramp(frac, 0.35, 0.45)
    if a > 0:  # one stroke = top dead centre → bottom dead centre
        tdc, bdc = HEAD_Y + 2, HEAD_Y + 2 + 2 * R
        c.save(); es.cam_apply(c, WIDE)
        xa = BORE_R + 140
        c.set_source_rgba(*ACCENT, a); c.set_line_width(7)
        c.move_to(xa, tdc); c.line_to(xa, bdc); c.stroke()
        for yy, d in ((tdc, 1), (bdc, -1)):
            c.move_to(xa - 18, yy + 22 * d); c.line_to(xa, yy); c.line_to(xa + 18, yy + 22 * d); c.stroke()
            c.set_source_rgba(1, 1, 1, 0.6 * a); c.set_line_width(3); c.set_dash([10, 8])
            c.move_to(BORE_R + 10, yy); c.line_to(xa - 10, yy); c.stroke(); c.set_dash([])
            c.set_source_rgba(*ACCENT, a); c.set_line_width(7)
        c.restore()
        sx, sy0 = es.to_screen(WIDE, (BORE_R + 170, HEAD_Y))
        _, sy1 = es.to_screen(WIDE, (0, HEAD_Y + 2 * R))
        text_left(c, "TOP", sx, sy0 + 10, 30, WHITE, a)
        text_left(c, "BOTTOM", sx, sy1 + 10, 30, WHITE, a)
        text_left(c, "= 1 STROKE", sx, (sy0 + sy1) / 2 + 12, 40, ACCENT, a)
    pa = ramp(frac, 0.1, 0.2)
    if pa > 0:
        panel(c, pa)
        dial(c, phi, PMX, PY + PH / 2 - 10, 200, pa)
    caption(c, x.seg["caption"], lt)
    x.once("riser", "riser", 0.0)


STROKE_CAMS = {
    "intake": [(0, WIDE), (0.06, C(470, 660, 1.75)), (0.3, C(470, 660, 1.75)), (0.36, WIDE), (1, WIDE)],
    "compression": [(0, WIDE), (0.5, WIDE), (0.56, C(540, 770, 1.55)), (0.9, C(540, 770, 1.55)), (0.96, WIDE), (1, WIDE)],
    "power": [(0, C(540, 770, 1.55)), (0.06, C(540, 690, 2.1)), (0.3, C(540, 690, 2.1)), (0.37, WIDE), (1, WIDE)],
    "exhaust": [(0, WIDE), (0.06, C(640, 650, 1.65)), (0.3, C(640, 650, 1.65)), (0.37, WIDE), (1, WIDE)],
}
STROKE_KEYS = {  # the stroke plays slowly once, then the engine keeps cycling slowly through it again
    "intake": [(0, 0), (0.1, 0), (0.55, 180), (1, 180)],
    "compression": [(0, 180), (0.12, 180), (0.5, 360), (1, 360)],
    "power": [(0, 360), (0.3, 360), (0.42, 540), (1, 540)],
    "exhaust": [(0, 540), (0.12, 540), (0.55, 720), (1, 720)],
}
SPARK_AT, BANG_AT = 0.12, 0.3
STROKE_LABELS = {
    "intake": [(0.08, "Intake valve OPEN", lambda p: (IN_X - 30, HEAD_Y + 20), L_TOP, PHASE["intake"]),
               (0.2, "Air + Petrol", lambda p: (300, 575), L_MID, PHASE["intake"]),
               (0.4, "Piston  ↓", lambda p: (BORE_R, p - 20), R_LOW, ACCENT)],
    "compression": [(0.06, "Valves CLOSED", lambda p: (IN_X - 30, HEAD_Y - 4), L_TOP, ACCENT),
                    (0.25, "Piston  ↑", lambda p: (BORE_R, p - 20), R_LOW, ACCENT),
                    (0.5, "SQUEEZE!", lambda p: (600, (HEAD_Y + p - 80) / 2), R_TOP, PHASE["compression"])],
    "power": [(SPARK_AT, "SPARK!", lambda p: PLUG_TIP, R_TOP, PHASE["power"]),
              (BANG_AT, "BANG!", lambda p: (480, p - 110), L_TOP, PHASE["power"]),
              (0.4, "Piston pushed  ↓", lambda p: (BORE_R, p - 20), R_LOW, ACCENT)],
    "exhaust": [(0.08, "Exhaust valve OPEN", lambda p: (EX_X + 30, HEAD_Y + 20), L_TOP, PHASE["exhaust"]),
                (0.22, "Burnt gas OUT  →", lambda p: (850, 575), R_TOP, PHASE["exhaust"]),
                (0.45, "Piston  ↑", lambda p: (BORE_L, p - 20), L_LOW, ACCENT)],
}
STROKE_FACTS = {
    "intake": ["Piston moves DOWN", "Intake valve OPEN", "Mixture pulled in"],
    "compression": ["Both valves CLOSED", "Piston moves UP", "Mixture squeezed"],
    "power": ["Spark fires", "Pressure shoots up", "Piston forced DOWN"],
    "exhaust": ["Exhaust valve OPEN", "Piston moves UP", "Burnt gas pushed out"],
}


class StrokeState:
    prev_lift = (0.0, 0.0)
    prev_phi = None


def scene_stroke(c, x, st):
    t, lt, frac = x.t, x.lt, x.frac
    sc = x.seg["scene"]
    phi = kf(frac, STROKE_KEYS[sc])
    cam = es.cam_at(frac, STROKE_CAMS[sc])
    spark = burst = 0.0
    shake = 0.0
    if sc == "power":
        if SPARK_AT <= frac < BANG_AT + 0.03:
            spark = 0.6 + 0.4 * math.sin(lt * 40) ** 2
        if frac >= BANG_AT:
            burst = min(1, (frac - BANG_AT) / 0.15)
            shake = max(0, 1 - (frac - BANG_AT) / 0.06) * 18
        x.once("spark", "spark", SPARK_AT)
        x.once("bang", "bang", BANG_AT)
    if sc == "intake":
        x.once("suck", "suck", 0.12)
    li, le = es.valve_lift(phi)
    if st.prev_phi is not None:
        for now, before in ((li, st.prev_lift[0]), (le, st.prev_lift[1])):
            if (now > 2) != (before > 2):
                x.ev.add("valve")
    if sc == "exhaust" and le > 2:
        x.once("exhaust", "exhaust", 0.0)
    st.prev_lift, st.prev_phi = (li, le), phi
    rng = random.Random(int(t * FPS))
    sh = (rng.uniform(-0.5, 0.5) * shake, rng.uniform(-0.5, 0.5) * shake)
    pin = engine(c, cam, phi, t, spark, burst, stroke=sc, shake=sh)
    for f, s, anchor, spot, rgb in STROKE_LABELS[sc]:
        a = pop(x.at(f), 0.25)
        if a > 0:
            x.once(s, "pop", f)
        label(c, s, cam, anchor(pin), spot, a, rgb)
    panel(c, 1.0, PHASE[sc])
    dial(c, phi, PMX, PY + 250, 150, 1.0)
    bullets(c, x.seg.get("facts") or STROKE_FACTS[sc], x.at(0.1), PX + 60, PY + 560, start=0, step=1.0, size=34, gap=66, mark=PHASE[sc])
    if sc == "power" and burst > 0:
        c.set_source_rgba(1, 0.75, 0.4, 0.22 * max(0, 1 - burst * 2.5)); c.paint()
    caption(c, x.seg["caption"], lt)


def scene_stat(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    sid = x.seg["id"]
    kind = x.seg.get("stat_visual") or {"afr": "air_fuel", "cr": "compression"}.get(sid, "plain")
    if kind == "plain":
        k = pop(lt, 0.3)
        text_fit(c, x.seg.get("stat", ""), W / 2, H * 0.36, 170, W * 0.85, ACCENT, min(1, k), shadow=True)
        text_fit(c, x.seg.get("sub", ""), W / 2, H * 0.36 + 130, 44, W * 0.85, SOFT, ramp(frac, 0.05, 0.12), bold=False)
        facts = x.seg.get("facts") or []
        for i, f in enumerate(facts):
            a = pop(x.at(0.15) - i * 0.6)
            if a > 0:
                x.once(f"sf{i}", "pop", at_time=0.15 * x.dur + i * 0.6)
            text_fit(c, f, W / 2, H * 0.36 + 240 + i * 70, 40, W * 0.85, WHITE, min(1, a))
        x.once("riser", "riser", 0.0)
    elif kind == "air_fuel":
        k = ease(ramp(frac, 0.08, 0.55))
        v = 14.7 * k
        ny = 560 if PORTRAIT else 320                       # Shorts: below the caption
        text_center(c, f"{v:.1f} : 1", W / 2, ny, 150, WHITE, ramp(frac, 0, 0.06), shadow=True)
        text_fit(c, "kg of AIR  for  1 kg of PETROL", W / 2, ny + 110, 40, W * 0.8, SOFT, ramp(frac, 0.05, 0.12),
                 bold=False)
        # 15 air blocks (the last one 0.7 full) vs one petrol drop
        bx, by, s, gap = (W / 2 - (5 * 130 - 16) / 2, ny + 200, 114, 16) if PORTRAIT else (300, 560, 120, 18)
        for i in range(15):
            fill = clamp01(v - i)
            col, row = i % 5, i // 5
            x0, y0 = bx + col * (s + gap), by + row * (s + gap)
            rrect(c, x0, y0, s, s, 16); c.set_source_rgba(0.35, 0.7, 1.0, 0.18); c.fill()
            if fill > 0:
                c.save(); rrect(c, x0, y0, s, s, 16); c.clip()
                g = cairo.LinearGradient(0, y0, 0, y0 + s)
                g.add_color_stop_rgba(0, 0.55, 0.85, 1.0, 0.9); g.add_color_stop_rgba(1, 0.2, 0.5, 0.9, 0.9)
                c.set_source(g); c.rectangle(x0, y0 + s * (1 - fill), s, s * fill); c.fill()
                c.restore()
                if fill >= 1 and i < 14:
                    x.once(f"blk{i}", "pop", at_time=lt) if False else None
        text_center(c, "AIR", bx + 2.5 * (s + gap) - gap / 2, by + 3 * (s + gap) + 30, 40, BLUE, ramp(frac, 0.1, 0.2))
        da = ramp(frac, 0.55, 0.65)
        dx, dy = (W / 2, by + 3 * (s + gap) + 260) if PORTRAIT else (1480, 760)
        c.save(); c.translate(dx, dy); sc_ = (0.6 + 0.4 * pop(x.at(0.55))) * (0.55 if PORTRAIT else 1); c.scale(sc_, sc_)
        c.move_to(0, -150); c.curve_to(60, -60, 110, 0, 110, 50); c.curve_to(110, 120, 55, 160, 0, 160)
        c.curve_to(-55, 160, -110, 120, -110, 50); c.curve_to(-110, 0, -60, -60, 0, -150); c.close_path()
        g = cairo.RadialGradient(-30, 20, 10, 0, 40, 170)
        g.add_color_stop_rgba(0, 1, 0.85, 0.5, da); g.add_color_stop_rgba(1, 0.85, 0.4, 0.05, da)
        c.set_source(g); c.fill()
        c.restore()
        text_center(c, "PETROL", dx, dy + (150 if PORTRAIT else 230), 40, ACCENT, da)
        x.once("drop", "pop", 0.55)
    else:  # "compression": full cylinder vs squeezed
        k = ease(ramp(frac, 0.15, 0.6))
        v = 1 + 9 * k
        if PORTRAIT:   # two narrower cards side by side under the caption
            ny, cy0, cw, ch, sc, cards = 540, 660, 400, 560, 0.36, ((320, "BEFORE"), (760, "AFTER"))
        else:
            ny, cy0, cw, ch, sc, cards = 230, 330, 500, 650, 0.46, ((620, "BEFORE"), (1300, "AFTER"))
        text_center(c, f"≈ {v:.0f} : 1", W / 2, ny, 120, WHITE, ramp(frac, 0, 0.06), shadow=True)
        for i, (cxp, lab_) in enumerate(cards):
            phi = 180 if i == 0 else 180 + 180 * k
            card(c, cxp - cw / 2, cy0, cw, ch, 1.0, PHASE["compression"])
            c.save(); rrect(c, cxp - cw / 2 + 2, cy0 + 2, cw - 4, ch - 4, 26); c.clip()
            c.translate(cxp, cy0 + ch * 0.44); c.scale(sc, sc); c.translate(-540, -900)
            es.draw_engine(c, phi, t, stroke="compression")
            c.restore()
            text_center(c, lab_, cxp, cy0 + ch - 35, 38, PHASE["compression"])
        a = ramp(frac, 0.15, 0.25)
        ax0, ax1, ay = (cards[0][0] + cw / 2 - 10, cards[1][0] - cw / 2 + 10, cy0 + ch * 0.48)
        if not PORTRAIT:
            ax0, ax1, ay = 905, 1015, 640
        c.set_source_rgba(*ACCENT, a); c.set_line_width(10); c.set_line_cap(cairo.LINE_CAP_ROUND)
        c.move_to(ax0, ay); c.line_to(ax1, ay); c.stroke()
        c.move_to(ax1 - 30, ay - 25); c.line_to(ax1, ay); c.line_to(ax1 - 30, ay + 25); c.stroke()
        text_center(c, "squeezed into 1/10th", W / 2, cy0 + ch + 60 if PORTRAIT else 1035, 36, SOFT,
                    ramp(frac, 0.6, 0.7), bold=False)
        x.once("riser", "riser", 0.1)
    caption(c, x.seg["caption"], lt)


def scene_history(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    sep = 1 - ramp(frac, 0.62, 0.72)
    # sepia "old photo"
    if sep > 0:
        c.push_group()
        g = cairo.RadialGradient(W / 2, H / 2, 100, W / 2, H / 2, 1100)
        g.add_color_stop_rgb(0, 0.86, 0.76, 0.58); g.add_color_stop_rgb(1, 0.45, 0.35, 0.22)
        c.set_source(g); c.paint()
        otto_engine(c, 760, 640, 1.25, t * 1.6, 1.0)
        hs = x.seg
        text_center(c, str(hs.get("year", "1876")), 1520, 420, 150, (0.25, 0.18, 0.1), 1)
        text_fit(c, hs.get("who", "Nikolaus Otto"), 1520, 560, 52, 700, (0.25, 0.18, 0.1), clamp01(x.at(0.12) * 3))
        text_fit(c, hs.get("where", "Germany"), 1520, 630, 40, 700, (0.35, 0.26, 0.15), clamp01(x.at(0.18) * 3), bold=False)
        text_fit(c, hs.get("note", "first practical 4-stroke engine"), 1520, 720, 34, 700, (0.35, 0.26, 0.15), clamp01(x.at(0.25) * 3), bold=False)
        text_fit(c, hs.get("name", "“OTTO CYCLE”"), 1520, 840, 56, 700, (0.55, 0.2, 0.08), clamp01(x.at(0.38) * 3))
        c.set_source_rgba(0.2, 0.15, 0.08, 0.5); c.set_line_width(30); c.rectangle(15, 15, W - 30, H - 30); c.stroke()
        c.pop_group_to_source(); c.paint_with_alpha(sep)
        x.once("stamp", "thump", 0.04)
    if sep < 1:
        a = 1 - sep
        phi = lt * 0.4 * 720
        spark, burst = running(phi)
        cam = C(540, 930, 0.95)
        c.push_group()
        engine(c, cam, phi, t, spark, burst)
        panel(c)
        text_center(c, str(x.seg.get("year", "1876")), PMX - 140, PY + 220, 70, (0.86, 0.7, 0.45))
        text_center(c, "→", PMX, PY + 220, 70, ACCENT)
        text_center(c, "TODAY", PMX + 150, PY + 220, 64, WHITE)
        l1, l2 = x.seg.get("today", ["150 years,", "same idea"])
        text_fit(c, l1, PMX, PY + 400, 44, PW - 60, WHITE)
        text_fit(c, l2, PMX, PY + 470, 54, PW - 60, ACCENT)
        c.pop_group_to_source(); c.paint_with_alpha(a)
        x.once("whoosh2", "whoosh", 0.6)
    caption(c, x.seg["caption"], lt)


def scene_flywheel(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    q = 1 - ramp(frac, 0.26, 0.32)
    phi = 300 + lt * 0.3 * 720
    spark, burst = running(phi)
    pm = phi % 720
    energy = 0.3 + 0.7 * (pm - 360) / 180 if 360 <= pm < 540 else 1 - 0.7 * ((pm - 540) % 720) / 540
    cam = C(540, 1000, 0.92)
    engine(c, cam, phi, t, spark, burst)
    fa = ramp(frac, 0.3, 0.4)
    if fa > 0:
        c.save(); es.cam_apply(c, cam); flywheel_ring(c, phi, energy, fa); c.restore()
        a = pop(x.at(0.34))
        if a > 0:
            x.once("fw", "pop", 0.34)
        label(c, "Flywheel", cam, (CX + 160, CY + 150), R_BOT, a)
        if PORTRAIT:
            pm_power = 360 <= pm < 540
            card(c, PX, PY, PW, PH, fa)
            text_center(c, "STORED ENERGY", PMX, PY + 55, 34, SOFT, fa)
            bx, by, bw, bh = PX + 50, PY + 95, PW - 100, 66
            rrect(c, bx, by, bw, bh, 33); c.set_source_rgba(1, 1, 1, 0.08 * fa); c.fill()
            g = cairo.LinearGradient(bx, 0, bx + bw, 0)
            g.add_color_stop_rgba(0, 1, 0.75, 0.2, fa); g.add_color_stop_rgba(1, 1, 0.4, 0.05, fa)
            rrect(c, bx, by, max(66, bw * energy), bh, 33); c.set_source(g); c.fill()
            text_center(c, "POWER stroke: filling up" if pm_power else "Other strokes: using it", PMX, PY + 225, 44,
                        PHASE["power"] if pm_power else WHITE, fa)
            text_center(c, "→ smooth turning", PMX, PY + 292, 38, ACCENT, fa, bold=False)
            if 360 <= pm < 380:
                x.ev.once(("fwthump", int(phi // 720)), "thump")
    if fa > 0 and not PORTRAIT:
        panel(c, fa)
        dial(c, phi, PMX, PY + 220, 120, fa, show_text=False)
        text_center(c, "STORED ENERGY", PMX, PY + 450, 30, SOFT, fa)
        bx, by, bw, bh = PX + 70, PY + 490, PW - 140, 56
        rrect(c, bx, by, bw, bh, 28); c.set_source_rgba(1, 1, 1, 0.08 * fa); c.fill()
        g = cairo.LinearGradient(bx, 0, bx + bw, 0)
        g.add_color_stop_rgba(0, 1, 0.75, 0.2, fa); g.add_color_stop_rgba(1, 1, 0.4, 0.05, fa)
        rrect(c, bx, by, max(56, bw * energy), bh, 28); c.set_source(g); c.fill()
        is_power = 360 <= pm < 540
        text_center(c, "POWER stroke: filling up" if is_power else "Other strokes: using it", PMX, PY + 620, 32,
                    PHASE["power"] if is_power else WHITE, fa)
        text_center(c, "→ smooth turning", PMX, PY + 690, 32, ACCENT, fa, bold=False)
        if 360 <= pm < 380:
            x.ev.once(("fwthump", int(phi // 720)), "thump")
    if q > 0:  # the question card first
        c.set_source_rgba(0.01, 0.015, 0.025, 0.86 * q); c.paint()
        k = pop(lt, 0.3)
        qx, dy, mw = (es.MIDX, 330, 820) if PORTRAIT else (W / 2, 0, 1700)
        bx0 = qx - 410
        text_center(c, "?", qx, 360 + dy, 220, ACCENT, q * min(1, k), scale=0.6 + 0.4 * min(k, 1), shadow=True)
        text_fit(c, "4 strokes  ·  only 1 gives power", qx, 610 + dy, 60, mw, WHITE, q * clamp01(lt * 3 - 0.6))
        for i in range(4):
            col = PHASE[PHASES[i]]
            a2 = q * pop(lt - 0.8 - i * 0.2)
            rrect(c, bx0 + i * 210, 700 + dy, 190, 100, 24)
            c.set_source_rgba(*col, (0.95 if i == 2 else 0.25) * a2); c.fill()
            text_center(c, ["IN", "COMP", "POWER", "EX"][i], bx0 + 95 + i * 210, 750 + dy, 34,
                        (0.03, 0.05, 0.08) if i == 2 else WHITE, a2)
        text_fit(c, "So who moves the piston in the other 3?", qx, 880 + dy, 40, mw, SOFT, q * clamp01(x.at(0.15) * 3), bold=False)
        x.once("q", "pop", 0.0)
    caption(c, x.seg["caption"], lt)


def scene_camshaft(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    phi = lt * 0.22 * 720
    spark, burst = running(phi)
    cam = es.cam_at(frac, [(0, C(540, 470, 2.2)), (0.3, C(540, 470, 2.2)), (0.38, C(540, 830, 0.8)), (1, C(540, 830, 0.8))])
    engine(c, cam, phi, t, spark, burst)
    c.save()
    if PORTRAIT:
        c.rectangle(0, es.VIEW_TOP, W, PY - 12 - es.VIEW_TOP); c.clip()
    es.cam_apply(c, cam)
    draw_camshafts(c, phi, ramp(frac, 0.02, 0.1), ramp(frac, 0.3, 0.4))
    es.draw_spark_plug(c, spark)
    c.restore()
    labs = [(0.08, "Camshaft", (IN_X - 40, CAM_Y - 50), L_TOP),
            (0.16, "Cam lobe", (EX_X + 30, CAM_Y + 30), R_TOP),
            (0.4, "Timing chain", (CX - 60, (CAM_Y + CY) / 2 + 150), L_LOW)]
    for f, s, anchor, spot in labs:
        a = pop(x.at(f))
        if a > 0:
            x.once(s, "pop", f)
        label(c, s, cam, anchor, spot, a)
    pa = ramp(frac, 0.45, 0.55)
    if pa > 0 and PORTRAIT:
        card(c, PX, PY, PW, PH, pa)
        turns_crank = phi / 360
        for i, (nm, ang, r, n) in enumerate((("CRANKSHAFT", math.radians(phi), 42, turns_crank),
                                            ("CAMSHAFT", math.radians(phi) / 2, 84, turns_crank / 2))):
            xx, yy = PX + PW * (0.2 + 0.6 * i), PY + 115
            c.save(); c.translate(xx, yy); c.rotate(ang)
            teeth = 12 if i == 0 else 24
            for k in range(teeth):
                c.rotate(2 * math.pi / teeth); c.rectangle(-4, -r - 6, 8, 10)
            c.arc(0, 0, r, 0, 2 * math.pi)
            c.restore()
            c.set_source(ball(xx, yy, r + 6, (0.85, 0.6, 0.25) if i else STEEL)); c.fill()
            c.save(); c.translate(xx, yy); c.rotate(ang)
            c.set_source_rgba(1, 1, 1, pa); c.rectangle(-3, -r + 6, 6, r * 0.6); c.fill(); c.restore()
            text_center(c, nm, xx, PY + 240, 30, SOFT, pa)
            text_center(c, f"{n:.1f} turns", xx, PY + 295, 46, WHITE, pa)
        text_center(c, "2 : 1", PMX, PY + 140, 64, ACCENT, pa)
    if pa > 0 and not PORTRAIT:
        panel(c, pa)
        turns_crank = phi / 360
        for i, (nm, ang, r, n) in enumerate((("CRANKSHAFT", math.radians(phi), 70, turns_crank),
                                            ("CAMSHAFT", math.radians(phi) / 2, 110, turns_crank / 2))):
            yy = PY + 190 + i * 300
            xx = PX + 150
            c.save(); c.translate(xx, yy); c.rotate(ang)
            teeth = 12 if i == 0 else 24
            for k in range(teeth):
                c.rotate(2 * math.pi / teeth); c.rectangle(-4, -r - 6, 8, 10)
            c.arc(0, 0, r, 0, 2 * math.pi)
            c.restore()
            c.set_source(ball(xx, yy, r + 6, (0.85, 0.6, 0.25) if i else STEEL)); c.fill()
            c.save(); c.translate(xx, yy); c.rotate(ang)
            c.set_source_rgba(1, 1, 1, pa); c.rectangle(-3, -r + 6, 6, r * 0.6); c.fill(); c.restore()
            text_left(c, nm, PX + 300, yy - 20, 32, SOFT, pa)
            text_left(c, f"{n:.1f} turns", PX + 300, yy + 35, 46, WHITE, pa)
        text_center(c, "2 : 1", PMX, PY + 700, 64, ACCENT, pa)
    caption(c, x.seg["caption"], lt)


def scene_drive(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    phi = lt * 0.5 * 720
    spark, burst = running(phi)
    cam = es.cam_at(frac, [(0, WIDE), (0.07, C(CX, CY - 70, 1.35)), (0.3, C(CX, CY - 70, 1.35)), (0.42, C(720, 1150, 0.72)), (1, C(720, 1150, 0.72))])
    glow = 0.5 + 0.5 * math.sin(lt * 4) if frac < 0.35 else 0.0
    wheel = ramp(frac, 0.32, 0.42)
    engine(c, cam, phi, t, spark, burst, glow, wheel)
    for f, s, anchor, spot in ((0.06, "Crankshaft", (CX - 120, CY + 60), L_BOT), (0.45, "Chain  →  Wheel", (es.WHEEL[0], es.WHEEL[1] + 150), R_BOT)):
        a = pop(x.at(f))
        if a > 0:
            x.once(s, "pop", f)
        label(c, s, cam, anchor, spot, a)
    if (phi - 360) % 720 < 15:
        x.ev.once(("thump", int(phi // 720)), "thump")
    pa = ramp(frac, 0.1, 0.18)
    panel(c, pa)
    steps = ["CRANKSHAFT", "CLUTCH", "GEARBOX", "CHAIN", "REAR WHEEL"]
    for i, s in enumerate(steps):
        on = ramp(frac, 0.15 + i * 0.12, 0.2 + i * 0.12)
        yy = PY + 60 + i * 125
        rrect(c, PX + 90, yy, PW - 180, 90, 22)
        c.set_source_rgba(*ACCENT, (0.15 + 0.8 * on) * pa); c.fill()
        text_center(c, s, PMX, yy + 45, 36, (0.03, 0.05, 0.08) if on > 0.5 else WHITE, pa)
        if i < 4:
            text_center(c, "↓", PMX, yy + 108, 30, SOFT, pa)
        if on > 0:
            x.once(f"step{i}", "pop", 0.15 + i * 0.12)
    tag = ramp(frac, 0.8, 0.86)
    if tag > 0:
        card(c, PX + 40, PY + PH - 100, PW - 80, 76, tag, ACCENT, 20)
        text_center(c, "Clutch + gearbox: next videos", PMX, PY + PH - 62, 30, WHITE, tag)
    caption(c, x.seg["caption"], lt)


def throttle_amount(frac):
    return ease(ramp(frac, 0.22, 0.5))


def throttle_phi(lt, dur):
    """Crank angle with the engine speeding up (integral of the rate)."""
    r0, r1 = 0.3, 1.6   # cycles per second
    t0, t1 = 0.22 * dur, 0.5 * dur
    if lt <= t0:
        cyc = r0 * lt
    elif lt <= t1:
        u = lt - t0
        cyc = r0 * t0 + r0 * u + (r1 - r0) * u * u / (2 * (t1 - t0))
    else:
        cyc = r0 * t0 + (r0 + r1) / 2 * (t1 - t0) + r1 * (lt - t1)
    return cyc * 720


def scene_throttle(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    thr = throttle_amount(frac)
    phi = throttle_phi(lt, x.dur)
    spark, burst = running(phi)
    cam = es.cam_at(frac, [(0, WIDE), (0.1, C(330, 640, 1.6)), (0.5, C(330, 640, 1.6)), (0.6, WIDE), (1, WIDE)])
    engine(c, cam, phi, t, spark, burst)
    c.save(); es.cam_apply(c, cam); butterfly(c, thr); c.restore()
    for f, s, anchor, spot in ((0.12, "Throttle valve", (230, 545), L_TOP),
                               (0.35, "More air + petrol", (330, 590), L_LOW)):
        a = pop(x.at(f))
        if a > 0:
            x.once(s, "pop", f)
        label(c, s, cam, anchor, spot, a)
    panel(c)
    # grip twisting
    gy = PY + 170
    c.save()
    rrect(c, PX + 90, gy - 45, PW - 180, 90, 40)
    g = cairo.LinearGradient(0, gy - 45, 0, gy + 45)
    g.add_color_stop_rgb(0, 0.25, 0.25, 0.27); g.add_color_stop_rgb(0.4, 0.1, 0.1, 0.11); g.add_color_stop_rgb(1, 0.03, 0.03, 0.035)
    c.set_source(g); c.fill()
    c.set_source_rgba(1, 1, 1, 0.15); c.set_line_width(4)
    for k in range(14):
        yy = gy + 42 * math.sin(k * 0.45 - thr * 2.2)
        if abs(yy - gy) < 40:
            c.move_to(PX + 110 + k * 28, gy - 40); c.line_to(PX + 110 + k * 28, gy + 40)
    c.stroke()
    c.restore()
    c.set_source_rgba(*ACCENT, 1); c.set_line_width(7)
    c.arc(PMX, gy, 80, math.radians(200), math.radians(200 + 120 * max(thr, 0.05))); c.stroke()
    text_center(c, f"THROTTLE  {int(thr * 100)}%", PMX, gy + 100, 34, WHITE)
    rpm = 1500 + 5500 * thr
    c.save(); c.translate(PMX - es.MIDX, PY + 500 - 560)
    c.translate(es.MIDX, 560); c.scale(1.45, 1.45); c.translate(-es.MIDX, -560)
    es.draw_tacho(c, rpm); c.restore()
    x.once("rev", "riser", 0.2)
    if (phi - 360) % 720 < 25 * (1 + thr * 3):
        x.ev.once(("thump", int(phi // 720)), "thump") if thr < 0.3 else None
    caption(c, x.seg["caption"], lt)


def scene_cooling(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    phi = 380 + lt * 0.1 * 720
    cam = C(540, 900, 0.9)
    engine(c, cam, phi, t, 0, 0.6, stroke="power")
    k = ramp(frac, 0.05, 0.2)
    c.save(); es.cam_apply(c, cam); heat_overlay(c, phi, t, k); c.restore()
    air_streaks(c, t, ramp(frac, 0.35, 0.45), 250, 900)
    a = pop(x.at(0.12))
    label(c, "2000°C +", cam, (CX, HEAD_Y + 40), L_TOP, a, (1, 0.4, 0.1))
    if a > 0:
        x.once("hot", "pop", 0.12)
    a2 = pop(x.at(0.4))
    label(c, "Air takes the heat away", cam, (BORE_R + 90, 960), R_LOW, a2, BLUE)
    if a2 > 0:
        x.once("air", "whoosh", 0.4)
    rad = ramp(frac, 0.62, 0.7)
    panel(c, 1.0, (1, 0.4, 0.1) if rad < 0.5 else BLUE)
    if rad < 1:  # thermometer
        aa = 1 - rad
        tx, ty0, ty1 = PMX, PY + 110, PY + 600
        rrect(c, tx - 26, ty0, 52, ty1 - ty0, 26); c.set_source_rgba(1, 1, 1, 0.1 * aa); c.fill()
        lvl = ease(ramp(frac, 0.05, 0.3))
        g = cairo.LinearGradient(0, ty1, 0, ty0)
        g.add_color_stop_rgba(0, 1, 0.75, 0.2, aa); g.add_color_stop_rgba(1, 1, 0.2, 0.05, aa)
        rrect(c, tx - 18, ty1 - (ty1 - ty0 - 10) * lvl, 36, (ty1 - ty0 - 10) * lvl, 18); c.set_source(g); c.fill()
        c.set_source_rgba(1, 0.3, 0.05, aa); c.arc(tx, ty1 + 20, 46, 0, 2 * math.pi); c.fill()
        text_center(c, f"{int(2000 * lvl)}°C", PMX, PY + 720, 56, WHITE, aa)
    if rad > 0:  # liquid cooling: radiator with coolant loop and fan
        rx, ry, rw, rh = PX + 110, PY + 130, PW - 220, 330
        c.push_group()
        rrect(c, rx, ry, rw, rh, 14); c.set_source_rgb(0.12, 0.13, 0.15); c.fill()
        for i in range(16):
            xx = rx + 18 + i * (rw - 36) / 15
            c.set_source(cyl(xx - 6, xx + 6, (0.75, 0.6, 0.4))); c.rectangle(xx - 6, ry + 14, 12, rh - 28); c.fill()
        fan_a = t * 12
        c.set_source_rgba(0.6, 0.65, 0.7, 0.6)
        for k2 in range(5):
            a0 = fan_a + k2 * 2 * math.pi / 5
            c.move_to(PMX, ry + rh / 2); c.arc(PMX, ry + rh / 2, 130, a0, a0 + 0.5); c.close_path(); c.fill()
        for i in range(10):  # coolant: hot in at the top, cool out at the bottom
            u = (t * 0.4 + i / 10) % 1
            col = (1, 0.3 + 0.4 * u, 0.1 + 0.8 * u)
            soft_blob(c, rx - 30, ry + 20 + u * (rh - 40), 16, (col[0] * (1 - u), col[1] * (1 - u) + 0.6 * u, col[2]), 0.9)
        c.pop_group_to_source(); c.paint_with_alpha(rad)
        text_center(c, "BIG BIKES:", PMX, PY + 560, 34, SOFT, rad)
        text_center(c, "LIQUID COOLING", PMX, PY + 620, 48, BLUE, rad)
        text_center(c, "coolant + radiator", PMX, PY + 690, 34, WHITE, rad, bold=False)
        x.once("rad", "whoosh", 0.62)
    caption(c, x.seg["caption"], lt)


TIP_ICONS = [("oil", "ENGINE OIL", "on time"), ("filter", "AIR FILTER", "keep clean"), ("clock", "WARM-UP", "30 seconds")]


def scene_tips_title(c, x):
    lt = x.lt
    for i, (ic, title, sub) in enumerate(x.seg.get("tips") or TIP_ICONS):
        k = pop(lt - 0.2 - i * 0.35, 0.3)
        if k <= 0:
            continue
        x.once(f"tip{i}", "pop", at_time=0.2 + i * 0.35)
        cx_ = 480 + i * 480
        yy = 560 + 80 * (1 - min(k, 1))
        card(c, cx_ - 200, yy - 260, 400, 520, min(1, k), ACCENT)
        text_center(c, str(i + 1), cx_, yy - 180, 60, ACCENT, min(1, k))
        icon(c, ic, cx_, yy - 30, 120, WHITE, min(1, k))
        text_center(c, title, cx_, yy + 130, 42, WHITE, min(1, k))
        text_center(c, sub, cx_, yy + 185, 32, SOFT, min(1, k), bold=False)
    caption(c, x.seg["caption"], lt)


def scene_tip(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    kind = x.seg["icon"]
    if kind == "oil":
        phi = 200 + lt * 0.6 * 720
        cam = C(BORE_L + 40, 900, 1.9)
        engine(c, cam, phi, t)
        oil = ease(ramp(frac, 0.4, 0.65))
        top = piston_top(phi)
        c.save(); es.cam_apply(c, cam)
        rnd = random.Random(int(t * 12))
        if oil < 1:  # friction sparks where the piston rubs the wall
            c.set_operator(cairo.OPERATOR_ADD)
            for _ in range(10):
                yy = top + rnd.uniform(5, 60)
                xx = BORE_L + rnd.uniform(0, 8)
                soft_blob(c, xx, yy, rnd.uniform(8, 22), (1, 0.6, 0.2), 0.8 * (1 - oil))
                c.set_source_rgba(1, 0.9, 0.5, 0.9 * (1 - oil)); c.set_line_width(2)
                c.move_to(xx, yy); c.line_to(xx + rnd.uniform(10, 40), yy + rnd.uniform(-20, 20)); c.stroke()
            c.set_operator(cairo.OPERATOR_OVER)
        if oil > 0:  # golden oil film flowing down the wall
            yb = HEAD_Y + 420 * oil
            g = cairo.LinearGradient(BORE_L, 0, BORE_L + 14, 0)
            g.add_color_stop_rgba(0, 0.95, 0.7, 0.15, 0.85); g.add_color_stop_rgba(1, 0.95, 0.7, 0.15, 0.1)
            c.set_source(g); c.rectangle(BORE_L, HEAD_Y, 14, yb - HEAD_Y); c.fill()
            for j in range(6):
                u = (t * 0.6 + j / 6) % 1
                c.arc(BORE_L + 5, HEAD_Y + u * (yb - HEAD_Y), 4, 0, 2 * math.pi)
                c.set_source_rgba(1, 0.85, 0.4, 0.8); c.fill()
        c.restore()
        label(c, "Metal on metal" if oil < 0.5 else "Oil film", cam, (BORE_L + 4, top + 30), L_MID, 1, RED if oil < 0.5 else ACCENT)
        if oil > 0:
            x.once("oil", "whoosh", 0.4)
        panel(c, 1.0, ACCENT)
        icon(c, "oil", PMX, PY + 160, 130, ACCENT)
        bullets(c, x.seg.get("facts") or ["Less friction", "Less heat", "Longer engine life"], x.at(0.45), PX + 70, PY + 380, start=0, step=0.8, size=38)
        text_center(c, "Follow your service manual", PMX, PY + 700, 30, SOFT, ramp(frac, 0.7, 0.78), bold=False)
    elif kind == "filter":
        for i, (cx_, dirty, title, col) in enumerate(((560, 0.0, "CLEAN", GREEN), (1360, 1.0, "CHOKED", RED))):
            a = ramp(frac, 0.03 + i * 0.25, 0.1 + i * 0.25)
            if a <= 0:
                continue
            card(c, cx_ - 340, 250, 680, 620, a, col)
            fx, fy, fw, fh = cx_ - 60, 330, 120, 460
            rrect(c, fx, fy, fw, fh, 14); c.set_source_rgba(0.85, 0.82, 0.7, a); c.fill()
            c.set_source_rgba(0.5, 0.45, 0.35, a); c.set_line_width(3)
            for j in range(22):
                yy = fy + 10 + j * (fh - 20) / 21
                c.move_to(fx + 8, yy); c.line_to(fx + fw - 8, yy + (8 if j % 2 else -8))
            c.stroke()
            if dirty:
                rnd = random.Random(2)
                for _ in range(160):
                    c.arc(fx + rnd.uniform(5, fw - 5), fy + rnd.uniform(5, fh - 5), rnd.uniform(2, 6), 0, 2 * math.pi)
                    c.set_source_rgba(0.3, 0.2, 0.1, 0.8 * a); c.fill()
            rnd = random.Random(5 + i)
            n_pass = 30 if not dirty else 6
            for j in range(40):
                u = (t * 0.5 + rnd.random()) % 1
                yy = fy + rnd.uniform(20, fh - 20)
                passes = j < n_pass
                xx = cx_ - 300 + u * (600 if passes else 230)
                if not passes and u > 0.95:
                    continue
                c.arc(xx, yy, 7, 0, 2 * math.pi); c.set_source_rgba(0.55, 0.85, 1.0, 0.85 * a); c.fill()
            text_center(c, title, cx_, 830, 48, col, a)
            x.once(f"f{i}", "pop", 0.03 + i * 0.25)
        b = ramp(frac, 0.6, 0.68)
        if b > 0:
            card(c, 1360 - 300, 900, 600, 100, b, RED, 24)
            text_center(c, "Mileage ↓    Power ↓", 1360, 950, 42, WHITE, b)
            x.once("bad", "pop", 0.6)
    elif kind != "clock":  # any other tip: engine + big icon + points
        phi = lt * 0.3 * 720
        spark, burst = running(phi)
        engine(c, WIDE, phi, t, spark, burst)
        panel(c, 1.0, ACCENT)
        icon(c, kind, PMX, PY + 160, 130, ACCENT)
        bullets(c, x.seg.get("facts") or [], x.at(0.2), PX + 60, PY + 380, start=0, step=0.9, size=36, gap=72)
    else:  # warm-up
        phi = lt * 0.25 * 720
        spark, burst = running(phi)
        engine(c, WIDE, phi, t, spark, burst)
        warm = ease(ramp(frac, 0.25, 0.85))
        c.save(); c.set_operator(cairo.OPERATOR_OVERLAY if False else cairo.OPERATOR_OVER)
        col = (lerp(0.2, 1.0, warm), lerp(0.45, 0.45, warm), lerp(1.0, 0.1, warm))
        c.push_group()
        c.save(); es.cam_apply(c, WIDE); es.engine_silhouette(c); c.restore()
        c.set_source_rgba(*col, 0.22); c.fill()
        c.pop_group_to_source(); c.paint()
        c.restore()
        c.save(); es.cam_apply(c, WIDE)  # oil climbing from the sump
        lvl = warm
        for j in range(8):
            u = ((t * 0.5 + j / 8) % 1) * lvl
            for xx in (BORE_L - 15, BORE_R + 15):
                c.arc(xx, CY + 120 - u * (CY + 120 - HEAD_Y), 7, 0, 2 * math.pi)
                c.set_source_rgba(1, 0.8, 0.3, 0.8 * min(1, lvl * 3)); c.fill()
        c.restore()
        label(c, "COLD" if warm < 0.5 else "WARM", WIDE, (BORE_R + 60, 820), R_MID, 1, BLUE if warm < 0.5 else ACCENT)
        panel(c, 1.0, ACCENT)
        secs = 30 * warm
        tx, ty, r = PMX, PY + 300, 170
        c.set_source_rgba(1, 1, 1, 0.08); c.set_line_width(26); c.arc(tx, ty, r, 0, 2 * math.pi); c.stroke()
        c.set_source_rgba(*ACCENT, 1); c.set_line_width(26)
        c.arc(tx, ty, r, -math.pi / 2, -math.pi / 2 + 2 * math.pi * max(warm, 0.001)); c.stroke()
        text_center(c, f"{int(secs)}s", tx, ty, 90, WHITE)
        text_center(c, "idle first", PMX, PY + 560, 40, WHITE)
        text_center(c, "then ride gently", PMX, PY + 620, 34, SOFT, bold=False)
        text_center(c, "no full throttle when cold", PMX, PY + 700, 30, RED, ramp(frac, 0.1, 0.2), bold=False)
    caption(c, x.seg["caption"], lt)


def scene_myth(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    m = 1 - ramp(frac, 0.2, 0.25)
    plain = x.seg.get("myth_visual", "knock") != "knock"
    if frac >= 0.2 and plain:
        phi = lt * 0.3 * 720
        spark, burst = running(phi)
        engine(c, WIDE, phi, t, spark, burst)
        panel(c, 1.0, GREEN)
        if PORTRAIT:
            stamp(c, "FACT", PX + PW - 150, PY + PH - 75, GREEN, pop(x.at(0.22), 0.3), 0.08, 0.55)
            bullets(c, x.seg.get("facts") or [], x.at(0.3), PX + 40, PY + 70, start=0, step=0.9, size=34, gap=60, mark=GREEN)
        else:
            stamp(c, "FACT", PMX, PY + 110, GREEN, pop(x.at(0.22), 0.3), 0.08)
            bullets(c, x.seg.get("facts") or [], x.at(0.3), PX + 60, PY + 300, start=0, step=0.9, size=36, gap=74, mark=GREEN)
        x.once("fact", "thump", 0.22)
        if frac > 0.86 and x.seg.get("action"):
            a = ramp(frac, 0.86, 0.9)
            card(c, PX + 30, PY + PH - 120, PW - 60, 90, a, ACCENT, 22)
            icon(c, "wrench", PX + 90, PY + PH - 75, 50, ACCENT, a)
            text_left(c, x.seg["action"], PX + 140, PY + PH - 62, 36, WHITE, a)
    elif frac >= 0.2:
        phi = kf(ramp(frac, 0.22, 0.6), [(0, 352), (1, 392)])
        cam = C(540, 760, 1.6)
        sub = ramp(frac, 0.22, 0.6)
        engine(c, cam, phi, t, 0, 0.3 * sub, stroke="power")
        c.save(); es.cam_apply(c, cam); c.set_operator(cairo.OPERATOR_ADD)
        top = piston_top(phi)
        r1 = 30 + 260 * ease(clamp01(sub * 1.4))
        soft_blob(c, *PLUG_TIP, r1, (1, 0.6, 0.2), 0.5)               # normal flame front from the plug
        k2 = clamp01((sub - 0.35) / 0.25)
        if k2 > 0:                                                       # second, uncontrolled flame (knock)
            soft_blob(c, BORE_R - 40, top - 30, 40 + 140 * k2, (1, 0.15, 0.1), 0.8 * (1 - 0.4 * k2))
            if k2 > 0.8:
                soft_blob(c, (CX + BORE_R) / 2, top - 40, 120, (1, 1, 1), (k2 - 0.8) * 4)
        c.restore()
        if k2 > 0.8:
            x.once("knock", "valve", 0.22 + 0.38 * 0.6)
            for d in (0.08, 0.16):
                x.ev.once(((x.seg["id"], "knock", d), 0), "valve") if False else None
        dmg = ramp(frac, 0.58, 0.66)
        if dmg > 0:  # pitting on the piston crown
            c.save(); es.cam_apply(c, cam)
            rnd = random.Random(3)
            for _ in range(26):
                c.arc(rnd.uniform(BORE_R - 150, BORE_R - 15), top + rnd.uniform(1, 9), rnd.uniform(3, 9), 0, 2 * math.pi)
                c.set_source_rgba(0.1, 0.08, 0.07, 0.9 * dmg); c.fill()
            c.restore()
        a = pop(x.at(0.28))
        label(c, "Spark flame", cam, (PLUG_TIP[0], PLUG_TIP[1] + 30), L_TOP, a)
        a = pop(x.at(0.42))
        label(c, "Uncontrolled blast!", cam, (BORE_R - 40, top - 30), R_TOP, a, RED)
        a = pop(x.at(0.6))
        label(c, "Piston damage", cam, (BORE_R - 80, top + 5), R_LOW, a, RED)
        for f, s in ((0.28, "p1"), (0.42, "p2"), (0.6, "p3")):
            x.once(s, "pop", f)
        panel(c, 1.0, GREEN)
        x.once("fact", "thump", 0.22)
        if PORTRAIT:
            stamp(c, "FACT", PX + PW - 150, PY + PH - 75, GREEN, pop(x.at(0.22), 0.3), 0.08, 0.55)
            gx, gy, gw, gh = PX + 35, PY + 40, PW / 2 - 60, PH - 80
        else:
            stamp(c, "FACT", PMX, PY + 110, GREEN, pop(x.at(0.22), 0.3), 0.08)
            gx, gy, gw, gh = PX + 50, PY + 220, PW - 100, 230
        # pressure graph: smooth curve, then knock spikes
        c.set_source_rgba(1, 1, 1, 0.12); c.set_line_width(2)
        c.move_to(gx, gy + gh); c.line_to(gx + gw, gy + gh); c.move_to(gx, gy); c.line_to(gx, gy + gh); c.stroke()
        text_left(c, "pressure", gx + 10, gy + 20, 22, SOFT, 1, bold=False)
        prog = clamp01(sub * 1.2)
        c.set_source_rgba(*ACCENT, 1); c.set_line_width(4)
        for i in range(int(200 * prog) + 1):
            u = i / 200
            p_ = math.exp(-((u - 0.4) / 0.15) ** 2)
            if u > 0.42 and k2 > 0:
                p_ += 0.35 * math.sin(u * 160) * math.exp(-(u - 0.42) * 8)
            yy = gy + gh - p_ * gh * 0.8
            (c.move_to if i == 0 else c.line_to)(gx + u * gw, yy)
        c.stroke()
        if PORTRAIT:
            bullets(c, x.seg.get("causes") or ["Carbon deposits", "Overheating", "Wrong fuel"], x.at(0.68), PX + PW / 2, PY + 70, start=0, step=0.7, size=34, gap=56, mark=RED)
        else:
            bullets(c, x.seg.get("causes") or ["Carbon deposits", "Overheating", "Wrong fuel"], x.at(0.68), PX + 60, PY + 515, start=0, step=0.7, size=34, gap=54, mark=RED)
        if frac > 0.86:
            a = ramp(frac, 0.86, 0.9)
            card(c, PX + 30, PY + PH - 120, PW - 60, 90, a, ACCENT, 22)
            icon(c, "wrench", PX + 90, PY + PH - 75, 50, ACCENT, a)
            text_left(c, x.seg.get("action", "Show a mechanic"), PX + 140, PY + PH - 62, 38, WHITE, a)
            x.once("mech", "pop", 0.86)
    if m > 0:
        c.push_group()
        c.set_source_rgb(0.04, 0.02, 0.025); c.paint()
        qx, dy, mw = (es.MIDX, 300, 820) if PORTRAIT else (W / 2, 0, 1700)
        stamp(c, "MYTH", qx, 380 + dy, RED, pop(lt - 0.15, 0.3))
        text_fit(c, "“" + x.seg.get("myth", "Engine knocking is normal") + "”", qx, 620 + dy, 64, mw, WHITE, clamp01(lt * 2 - 0.6))
        icon(c, "warn", qx, 800 + dy, 110, RED, clamp01(lt * 2 - 1))
        c.pop_group_to_source(); c.paint_with_alpha(m)
        x.once("myth", "thump", at_time=0.15)
    caption(c, x.seg["caption"] if frac < 0.2 else x.seg.get("fact_caption", "FACT: KNOCKING DAMAGES"),
            lt if frac < 0.2 else x.at(0.2))


def scene_recap(c, x):
    t, lt = x.t, x.lt
    for k in range(4):
        a = min(1, pop(lt - 0.2 - k * 0.35, 0.3))
        if a <= 0:
            continue
        xx, y0, w, h = 120 + k * 430, 220, 390, 640
        loop = (t * 150) % 180
        phi = k * 180 + loop
        sp = 1.0 if k == 2 and loop < 20 else 0.0
        bu = min(1, loop / 50) if k == 2 else 0.0
        col = PHASE[PHASES[k]]
        card(c, xx, y0 + 40 * (1 - a), w, h, a, col)
        c.save(); rrect(c, xx + 2, y0 + 2, w - 4, h - 90, 26); c.clip()
        c.translate(xx + w / 2, y0 + 270); c.scale(0.48, 0.48); c.translate(-540, -930)
        es.draw_engine(c, phi, t, sp, bu, stroke=PHASES[k])
        c.restore()
        text_center(c, f"{k + 1}  {PHASES[k].upper()}", xx + w / 2, y0 + h - 45, 36, col, a, shadow=True)
        if k < 3:
            text_center(c, "→", xx + w + 20, y0 + h / 2, 40, SOFT, a)
    text_fit(c, x.seg.get("sub", "4 strokes  =  2 crankshaft turns  =  1 power stroke"), W / 2, 950, 44, W * 0.9, ACCENT,
                min(1, pop(lt - 1.8)), shadow=True)
    for i in range(4):
        x.once(f"r{i}", "pop", at_time=0.2 + i * 0.35)
    caption(c, x.seg["caption"], lt)


def scene_outro(c, x):
    t, lt, frac = x.t, x.lt, x.frac
    a = min(1, lt / 0.4)
    es.bolt_icon(c, W / 2, 250, 70 * (0.6 + 0.4 * pop(lt)), ACCENT, a)
    text_center(c, "SCARF AND BOLTS", W / 2, 400, 96, WHITE, a, shadow=True)
    text_center(c, "How machines really work", W / 2, 480, 44, SOFT, a, bold=False)
    k = pop(lt - 0.5)
    if k > 0:
        x.once("sub", "pop", at_time=0.5)
        s = 0.9 + 0.1 * min(k, 1) + 0.03 * math.sin(t * 6)
        c.save(); c.translate(W / 2, 600); c.scale(s, s)
        rrect(c, -230, -55, 460, 110, 55); c.set_source_rgba(0.9, 0.1, 0.1, min(1, k)); c.fill()
        text_center(c, "SUBSCRIBE", 0, 0, 52, WHITE, min(1, k))
        c.restore()
    text_center(c, "What should we explain next? Tell us in the comments", W / 2, 760, 42, WHITE, clamp01(lt - 1.2))
    for i, s in enumerate((x.seg.get("next") or ["CLUTCH", "GEARBOX", "ABS BRAKES", "CARBURETTOR"])[:4]):
        k2 = pop(lt - 1.6 - i * 0.25)
        if k2 <= 0:
            continue
        x.once(f"nx{i}", "pop", at_time=1.6 + i * 0.25)
        xx = 420 + i * 360
        rrect(c, xx - 160, 830, 320, 90, 45); c.set_source_rgba(*ACCENT, 0.18 * min(1, k2)); c.fill_preserve()
        c.set_source_rgba(*ACCENT, min(1, k2)); c.set_line_width(3); c.stroke()
        text_center(c, s, xx, 875, min(34, int(440 / max(1, len(s)))), WHITE, min(1, k2))   # shrink long topics to fit the chip


# ------------------------------------------------------------------ timeline
class Timeline:
    def __init__(self, script, timing, gap=0.35, tail=0.0):
        tm = {x["id"]: x for x in timing}
        self.segs, t = [], 0.2
        for seg in script["segments"]:
            v = tm[seg["id"]]
            d = v["seconds"] + gap + (3.5 if seg["scene"] == "outro" else 0)
            self.segs.append({**seg, "start": t, "dur": d, "voice": v["file"], "vlen": v["seconds"]})
            t += d
        self.segs[-1]["dur"] += tail
        self.total = t + tail + 0.3

    def at(self, t):
        for s in self.segs:
            if t < s["start"] + s["dur"]:
                return s, max(0.0, t - s["start"])
        s = self.segs[-1]
        return s, t - s["start"]


def draw_frame(c, layer, tl, t, ev, st):
    seg, lt = tl.at(t)
    ev.t = t
    x = Ctx(seg, lt, t, ev)
    sc = seg["scene"]
    es.studio_bg(c)
    c.save()
    punch = max(0.0, 1 - lt / 0.25)
    if punch > 0 and sc not in ("hook", "outro"):  # small punch-in on each cut
        z = 1 + 0.035 * punch
        c.translate(W / 2, H / 2); c.scale(z, z); c.translate(-W / 2, -H / 2)
    if sc == "hook":
        scene_hook(c, x)
    elif sc == "intro":
        scene_intro(c, x, layer)
    elif sc == "part":
        scene_part(c, x)
    elif sc == "cycle_title":
        scene_cycle(c, x)
    elif sc in STROKE_KEYS:
        scene_stroke(c, x, st)
    elif sc == "stat":
        scene_stat(c, x)
    elif sc == "history":
        scene_history(c, x)
    elif sc == "flywheel":
        scene_flywheel(c, x)
    elif sc == "camshaft":
        scene_camshaft(c, x)
    elif sc == "crank":
        scene_drive(c, x)
    elif sc == "throttle":
        scene_throttle(c, x)
    elif sc == "cooling":
        scene_cooling(c, x)
    elif sc == "tips_title":
        scene_tips_title(c, x)
    elif sc == "tip":
        scene_tip(c, x)
    elif sc == "myth":
        scene_myth(c, x)
    elif sc == "outro_recap":
        scene_recap(c, x)
    elif sc == "outro":
        scene_outro(c, x)
    c.restore()
    brand(c)
    if PORTRAIT and t > tl.total - 2.3:  # Shorts end tag pointing to the full video
        a = clamp01((t - (tl.total - 2.3)) / 0.25)
        c.set_source_rgba(0.01, 0.015, 0.025, 0.8 * a); c.paint()
        es.bolt_icon(c, es.MIDX, 760, 56, ACCENT, a)
        text_center(c, "FULL VIDEO", es.MIDX, 900, 84, WHITE, a, shadow=True)
        text_center(c, "on Scarf and Bolts", es.MIDX, 990, 46, SOFT, a, bold=False)
        text_fit(c, tl.title, es.MIDX, 1070, 40, 800, ACCENT, a)
        ev.once(("endtag", 0), "pop")
    if sc not in ("hook",):
        flash(c, lt, 0.09)
    es.finish(c, t)
    return seg


SFX_GAIN = {"whoosh": 0.6, "pop": 0.55, "valve": 0.8, "spark": 1.0, "bang": 1.0, "thump": 0.7,
            "suck": 0.9, "exhaust": 0.9, "riser": 0.5}


def mix_audio(tl, voice_dir, events, out_wav):
    n = int((tl.total + 1) * SR)
    voice, fx = np.zeros(n, np.float32), np.zeros(n, np.float32)

    def add(buf, a, t, g=1.0):
        s = max(0, int(t * SR)); e = min(n, s + len(a)); buf[s:e] += g * a[:e - s]

    for s in tl.segs:
        add(voice, es.read_wav(Path(voice_dir) / s["voice"]), s["start"] + 0.1)
    cache = {}
    for t, kind in events:
        if kind not in cache:
            cache[kind] = audio.sfx(kind).astype(np.float32)
        add(fx, cache[kind], t, SFX_GAIN.get(kind, 0.7))
    by_scene = {s["scene"]: s for s in tl.segs}
    if "hook" in by_scene:
        hook = by_scene["hook"]
        add(fx, audio.engine_rev(hook["dur"] + 0.3), hook["start"], 0.5)
    if "intro" in by_scene:
        intro = by_scene["intro"]
        add(fx, audio.engine_rev(intro["dur"] * 0.5, 3000, 1500) * np.linspace(1, 0, int(intro["dur"] * 0.5 * SR)),
            intro["start"], 0.3)
    if "throttle" in by_scene:
        s = by_scene["throttle"]
        rev = audio.engine_rev(s["dur"] * 0.78, 1500, 7000)
        rev *= np.minimum(1, np.linspace(0, 6, len(rev)))
        add(fx, rev, s["start"] + 0.22 * s["dur"], 0.3)
    music = audio.make_music(tl.total + 0.5)[:n]
    music = np.pad(music, (0, n - len(music)))
    music = audio.duck(music, voice, amount=0.75)
    mix = voice * 1.0 + fx * 0.8 + music * 0.26
    peak = np.abs(mix).max()
    if peak > 0.95:
        mix *= 0.95 / peak
    import wave
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())


def load(script_path, voice_dir, only=None):
    script = json.loads(Path(script_path).read_text(encoding="utf-8"))
    tail = 0.0
    if only:  # a Short cut from the long video: just these segments, a bit faster, end tag
        script = {**script, "segments": [s for s in script["segments"] if s["id"] in only],
                  "voice_speed": script.get("short_voice_speed", 1.08)}
        tail = 2.3
    vd, timing = es.prepare_voice(voice_dir, float(script.get("voice_speed", 1.0)))
    tl = Timeline(script, timing, gap=0.2 if only else 0.35, tail=tail)
    tl.title = script.get("short_title") or script.get("title", "").split("|")[-1].strip()
    return script, vd, tl


def render(script_path, voice_dir, out_mp4, only=None):
    script, vd, tl = load(script_path, voice_dir, only)
    n = int(tl.total * FPS)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    c = cairo.Context(surf)
    layer = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ev, st = Events(), StrokeState()
    silent = out_mp4 + ".silent.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                           "-pix_fmt", "yuv420p", silent], stdin=subprocess.PIPE)
    prev = None
    for i in range(n):
        t = i / FPS
        seg, _ = tl.at(t)
        if seg is not prev:
            if prev is not None:
                ev.t = t; ev.add("whoosh", -0.15)
            prev = seg
            st.prev_phi = None
        draw_frame(c, layer, tl, t, ev, st)
        surf.flush()
        ff.stdin.write(bytes(surf.get_data()))
        if i % (FPS * 20) == 0:
            print(f"  {t:6.1f}s / {tl.total:.1f}s", flush=True)
    ff.stdin.close(); ff.wait()
    mix_audio(tl, vd, ev.list, out_mp4 + ".wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", silent, "-i", out_mp4 + ".wav", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4], check=True)
    Path(silent).unlink(); Path(out_mp4 + ".wav").unlink()
    print(f"{out_mp4}: {tl.total:.1f}s, {n} frames, {len(ev.list)} sound events")
    (Path(out_mp4).with_suffix(".timeline.json")).write_text(json.dumps(
        [{"id": s["id"], "start": round(s["start"], 2), "dur": round(s["dur"], 2)} for s in tl.segs], indent=1))


def stills(script_path, voice_dir, out_dir, times, only=None):
    """Preview: a few frames as PNGs. Times are 'seconds' or 'segment_id:fraction'."""
    script, vd, tl = load(script_path, voice_dir, only)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    c = cairo.Context(surf)
    layer = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    for k, s in enumerate(times):
        if ":" in s:
            sid, f = s.split(":")
            seg = next(x for x in tl.segs if x["id"] == sid)
            t = seg["start"] + float(f) * seg["dur"]
        else:
            t = float(s)
        draw_frame(c, layer, tl, t, Events(), StrokeState())
        surf.flush()
        surf.write_to_png(str(out / f"{k:02d}_{s.replace(':', '_')}.png"))
    print("total", round(tl.total, 1), "s")


if __name__ == "__main__":
    args = sys.argv[1:]
    only = None
    if "--short" in args:  # --short flywheel,camshaft  → vertical Short of those segments
        i = args.index("--short")
        only = args[i + 1].split(",")
        del args[i:i + 2]
        set_portrait()
    if "--frames" in args:
        i = args.index("--frames")
        stills(*args[:3], args[i + 1:], only)
    else:
        render(*args[:3], only)
