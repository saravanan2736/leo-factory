"""General "how it works" explainer (code-drawn, no AI pictures) for any subject: science, space, vehicles,
money, phones, the home, the body, nature. Builds on pc.py (frames, captions, flow, bars, stat, myth, recap...)
and adds a big icon library and animated scenes: cycles, comparisons, waves, orbits, gears, forces, layers,
circuits, molecules, gauges and timelines.

    python world.py <script.json> <voice_dir> <out.mp4> [--short id1,id2,...]
    python world.py <script.json> <voice_dir> <out_dir> --frames seg:0.5 ... [--short ...]
"""
import math
import random
import sys

import cairo

import engine_long as el
import engine_short as es
import pc
import pics
from engine_short import ACCENT, ease, pop, rrect, soft_blob, text_center
from pc import BLUE, CYAN, GREEN, PURPLE, RED, SOFT, WHITE, YELLOW, clamp, lerp, ramp

ORANGE, GREY, DARK = (1.0, 0.55, 0.2), (0.55, 0.58, 0.62), (0.12, 0.13, 0.15)
FG = (0.85, 0.88, 0.92)

ICONS = ["sun", "moon", "earth", "planet", "star", "rocket", "satellite", "plane", "car", "bike", "train", "ship",
         "bus", "truck", "ev", "fuel", "water", "rain", "lightning", "fire", "snow", "wind", "tree", "magnet",
         "bulb", "plug", "tower", "gps", "coin", "card", "bank", "qr", "lock", "atom", "molecule", "eye", "ear",
         "heart", "brain", "food", "fridge", "fan", "ac", "microwave", "thermometer", "gear", "wheel", "house",
         "factory", "clock", "pill", "virus", "solar", "turbine", "engine", "brake", "road", "mountain", "ocean",
         "cloud_rain", "volcano", "bolt", "motor", "pipe", "tap", "radio", "tv", "battery_full"]
ALIASES = {"globe": "earth", "world": "earth", "money": "coin", "rupee": "coin", "upi": "qr", "light": "bulb",
           "lamp": "bulb", "person": "user", "people": "user", "human": "user", "sound": "speaker", "boat": "ship",
           "aeroplane": "plane", "airplane": "plane", "flight": "plane", "scooter": "bike", "motorbike": "bike",
           "mobile": "phone", "smartphone": "phone", "computer": "screen", "laptop": "screen", "television": "tv",
           "electricity": "lightning", "power": "plug", "temperature": "thermometer", "cell_tower": "tower",
           "signal": "tower", "location": "gps", "map": "gps", "medicine": "pill", "germ": "virus",
           "bacteria": "virus", "plant": "tree", "ice": "snow", "cold": "snow", "heat": "fire", "hot": "fire",
           "gas": "molecule", "air": "wind", "river": "water", "sea": "ocean", "hill": "mountain", "cycle": "bike",
           "bicycle": "bike", "petrol": "fuel", "diesel": "fuel", "time": "clock", "home": "house", "city": "house",
           "satellite_dish": "satellite", "storm": "lightning", "cloud": "cloud", "rain_cloud": "cloud_rain"}
PC_NODES = frozenset(pc.NODES)   # the computer drawings pc.py already has
ALL = set(PC_NODES) | set(ICONS)
_pc_icon = pc.node_icon


def kind_of(k):
    k = str(k or "").strip().lower().replace(" ", "_")
    k = ALIASES.get(k, k)
    return k if k in ALL else "app"


def node_icon(c, kind, x, y, s, t, a=1.0, rgb=ACCENT):
    kind = kind_of(kind)
    if kind in PC_NODES:
        return _pc_icon(c, kind, x, y, s, t, a, rgb)
    c.new_path(); c.save(); c.translate(x, y); k = s / 100; c.scale(k, k)
    c.set_line_width(5); c.set_line_cap(cairo.LINE_CAP_ROUND); c.set_line_join(cairo.LINE_JOIN_ROUND)

    def col(rgb_, aa=1.0):
        c.set_source_rgba(*rgb_, a * aa)

    def circ(cx_, cy_, r):
        c.new_sub_path(); c.arc(cx_, cy_, r, 0, 2 * math.pi)

    def poly(*pts):
        c.move_to(*pts[0])
        for p in pts[1:]:
            c.line_to(*p)
        c.close_path()

    def glow(cx_, cy_, r, rgb_, aa=0.5):
        c.save(); c.set_operator(cairo.OPERATOR_ADD); soft_blob(c, cx_, cy_, r, rgb_, aa * a); c.restore()

    def wheel(cx_, cy_, r, spin=True):
        circ(cx_, cy_, r); col((0.1, 0.1, 0.11)); c.fill()
        circ(cx_, cy_, r * 0.45); col(GREY); c.fill()
        if spin:
            c.save(); c.translate(cx_, cy_); c.rotate(t * 6)
            c.move_to(-r * 0.4, 0); c.line_to(r * 0.4, 0); col((0.3, 0.3, 0.32)); c.set_line_width(3); c.stroke()
            c.restore()

    if kind == "sun":
        glow(0, 0, 70, YELLOW, 0.5)
        c.save(); c.rotate(t * 0.5)
        for j in range(12):
            c.rotate(math.pi / 6); c.move_to(0, -44); c.line_to(0, -58 - 4 * math.sin(t * 4 + j))
        col(YELLOW); c.stroke(); c.restore()
        circ(0, 0, 36); col((1, 0.8, 0.25)); c.fill()
    elif kind == "moon":
        glow(0, 0, 55, (0.8, 0.85, 1), 0.25)
        circ(0, 0, 40); col((0.88, 0.9, 0.95)); c.fill()
        for (cx_, cy_, r) in ((-12, -10, 8), (14, 8, 6), (-4, 18, 5)):
            circ(cx_, cy_, r); col((0.7, 0.72, 0.78)); c.fill()
    elif kind == "earth":
        circ(0, 0, 44); col((0.15, 0.45, 0.9)); c.fill()
        c.save(); circ(0, 0, 44); c.clip()
        off = (t * 12) % 120
        for dx in (-120, 0):
            for (cx_, cy_, rx, ry) in ((-30, -15, 22, 14), (10, 10, 18, 22), (45, -20, 14, 10)):
                c.save(); c.translate(cx_ + off + dx, cy_); c.scale(rx, ry); circ(0, 0, 1); c.restore()
        col((0.25, 0.75, 0.35)); c.fill(); c.restore()
        circ(0, 0, 44); col((0.6, 0.85, 1), 0.6); c.set_line_width(3); c.stroke()
    elif kind == "planet":
        circ(0, 0, 32); col((0.95, 0.65, 0.35)); c.fill()
        c.save(); c.rotate(-0.35); c.scale(1, 0.28); circ(0, 0, 58); c.restore()
        col((0.95, 0.85, 0.6)); c.set_line_width(5); c.stroke()
    elif kind == "star":
        tw = 0.8 + 0.2 * math.sin(t * 5)
        glow(0, 0, 50 * tw, YELLOW, 0.4)
        poly(*[(math.cos(-math.pi / 2 + j * math.pi / 5) * (42 if j % 2 == 0 else 17) * tw,
                math.sin(-math.pi / 2 + j * math.pi / 5) * (42 if j % 2 == 0 else 17) * tw) for j in range(10)])
        col(YELLOW); c.fill()
    elif kind == "rocket":
        c.save(); c.translate(0, 3 * math.sin(t * 20))
        fl = 22 + 8 * math.sin(t * 25)
        glow(0, 42, 26, ORANGE, 0.7)
        poly((-10, 34), (0, 34 + fl), (10, 34)); col(ORANGE); c.fill()
        poly((0, -52), (16, -24), (16, 34), (-16, 34), (-16, -24)); col((0.92, 0.93, 0.95)); c.fill()
        poly((-16, 10), (-30, 38), (-16, 34)); poly((16, 10), (30, 38), (16, 34)); col(RED); c.fill()
        circ(0, -10, 7); col(BLUE); c.fill(); c.restore()
    elif kind == "satellite":
        c.save(); c.rotate(0.15 * math.sin(t))
        rrect(c, -14, -14, 28, 28, 4); col((0.8, 0.7, 0.3)); c.fill()
        for sg in (-1, 1):
            c.rectangle(sg * 18 if sg > 0 else -58, -10, 40, 20); col((0.2, 0.35, 0.75)); c.fill()
        c.move_to(0, -14); c.line_to(0, -30); col(FG); c.stroke()
        for j in range(2):
            ph = (t * 1.2 + j * 0.5) % 1
            c.arc(0, -30, 8 + ph * 24, -2.4, -0.7); col(CYAN, 1 - ph); c.stroke()
        c.restore()
    elif kind == "plane":
        c.save(); c.translate(0, 4 * math.sin(t * 2)); c.rotate(-0.05)
        poly((-50, -6), (40, -8), (54, 0), (40, 8), (-50, 6)); col((0.92, 0.93, 0.95)); c.fill()
        poly((-5, -6), (-25, -45), (-12, -45), (18, -6)); poly((-5, 6), (-25, 45), (-12, 45), (18, 6)); col(GREY); c.fill()
        poly((-50, -4), (-58, -28), (-46, -28), (-36, -4)); col(ACCENT); c.fill()
        c.restore()
    elif kind in ("car", "ev", "bus", "truck"):
        bob = 1.5 * math.sin(t * 9)
        c.save(); c.translate(0, bob)
        if kind == "bus":
            rrect(c, -55, -36, 110, 56, 8); col(YELLOW); c.fill()
            for j in range(4):
                rrect(c, -48 + j * 25, -28, 20, 18, 3); col((0.3, 0.6, 0.9)); c.fill()
        elif kind == "truck":
            rrect(c, -55, -38, 70, 56, 4); col(GREY); c.fill()
            rrect(c, 18, -22, 36, 40, 6); col(RED); c.fill()
            rrect(c, 28, -16, 20, 14, 3); col((0.3, 0.6, 0.9)); c.fill()
        else:
            body = GREEN if kind == "ev" else (0.9, 0.25, 0.25)
            poly((-55, 15), (-55, -5), (-30, -10), (-15, -30), (20, -30), (38, -10), (55, -6), (55, 15))
            col(body); c.fill()
            poly((-10, -25), (16, -25), (28, -11), (-22, -11)); col((0.6, 0.8, 0.95)); c.fill()
            if kind == "ev":
                c.move_to(4, -8); c.line_to(-4, 4); c.line_to(4, 4); c.line_to(-4, 14); col(YELLOW); c.set_line_width(4); c.stroke()
        c.restore()
        wheel(-32, 20, 15); wheel(32, 20, 15)
    elif kind == "bike":
        wheel(-34, 18, 22); wheel(34, 18, 22)
        c.move_to(-34, 18); c.line_to(-8, -12); c.line_to(22, -12); c.line_to(34, 18)
        c.move_to(-8, -12); c.line_to(2, 18); c.line_to(22, -12)
        col(RED); c.set_line_width(6); c.stroke()
        c.move_to(22, -12); c.line_to(26, -28); c.line_to(36, -30); col(FG); c.set_line_width(5); c.stroke()
        rrect(c, -20, -20, 24, 7, 3); col((0.15, 0.15, 0.16)); c.fill()
    elif kind == "train":
        rrect(c, -58, -36, 100, 56, 10); col(BLUE); c.fill()
        poly((42, -36), (58, -10), (58, 20), (42, 20)); col(BLUE); c.fill()
        for j in range(3):
            rrect(c, -50 + j * 30, -26, 22, 18, 3); col((0.8, 0.9, 1)); c.fill()
        c.rectangle(-58, 4, 116, 5); col(YELLOW); c.fill()
        for j in (-40, -10, 25):
            wheel(j, 26, 9)
        c.move_to(-60, 37); c.line_to(60, 37); col(GREY); c.set_line_width(4); c.stroke()
    elif kind == "ship":
        c.save(); c.translate(0, 4 * math.sin(t * 2)); c.rotate(0.04 * math.sin(t * 1.6))
        poly((-55, 0), (55, 0), (40, 26), (-42, 26)); col(RED); c.fill()
        rrect(c, -30, -26, 50, 26, 3); col((0.92, 0.93, 0.95)); c.fill()
        rrect(c, 2, -46, 14, 22, 2); col((0.25, 0.25, 0.27)); c.fill()
        c.restore()
        for j in range(3):
            c.move_to(-60, 30 + j * 8)
            for i in range(13):
                c.line_to(-60 + i * 10, 30 + j * 8 + 3 * math.sin(i + t * 4 + j))
        col(BLUE, 0.7); c.set_line_width(3); c.stroke()
    elif kind == "fuel":
        rrect(c, -30, -40, 50, 80, 6); col(RED); c.fill()
        rrect(c, -22, -32, 34, 24, 3); col((0.95, 0.95, 0.95)); c.fill()
        c.move_to(20, -20); c.line_to(36, -10); c.line_to(36, 30); col(FG); c.stroke()
        yy = 30 + ((t * 40) % 20)
        circ(36, yy, 4); col(YELLOW); c.fill()
    elif kind in ("water", "tap"):
        if kind == "tap":
            rrect(c, -45, -40, 60, 18, 6); rrect(c, -5, -40, 18, 40, 6); col(GREY); c.fill()
            for j in range(3):
                yy = ((t * 70 + j * 25) % 70)
                c.move_to(4, 4 + yy); c.curve_to(10, 14 + yy, -2, 14 + yy, 4, 4 + yy); col(BLUE); c.fill()
                circ(4, 12 + yy, 5); c.fill()
        else:
            c.move_to(0, -48); c.curve_to(30, -10, 36, 10, 36, 18); c.arc(0, 18, 36, 0, math.pi)
            c.curve_to(-36, 10, -30, -10, 0, -48); col((0.25, 0.6, 1)); c.fill()
            circ(-12, 14, 7); col(WHITE, 0.6); c.fill()
    elif kind in ("cloud_rain", "rain", "lightning", "cloud"):
        if kind in ("rain", "cloud_rain"):
            for j in range(7):
                u = (t * 1.5 + j * 0.37) % 1
                xx = -36 + j * 12
                c.move_to(xx, 10 + u * 45); c.line_to(xx - 4, 20 + u * 45); col(BLUE, 1 - u); c.stroke()
        if kind == "lightning":
            on = (t * 1.3) % 1 < 0.15
            poly((6, 0), (-12, 30), (2, 30), (-8, 58), (20, 20), (6, 20), (16, 0)); col(YELLOW, 1 if on else 0.6); c.fill()
            if on:
                glow(0, 30, 60, YELLOW, 0.4)
        for (cx_, cy_, r_) in ((-25, -8, 22), (0, -24, 30), (28, -8, 22)):
            circ(cx_, cy_, r_)
        c.rectangle(-25, -10, 53, 24)
        col((0.55, 0.6, 0.68) if kind != "cloud" else FG); c.fill()
    elif kind == "fire":
        for j, (rr, cc) in enumerate(((1.0, RED), (0.72, ORANGE), (0.42, YELLOW))):
            f = 1 + 0.08 * math.sin(t * 12 + j * 2)
            c.save(); c.translate(0, 40); c.scale(rr, rr * f)
            c.move_to(0, -95); c.curve_to(40, -50, 48, -20, 40, 0); c.arc(0, 0, 40, 0, math.pi)
            c.curve_to(-48, -20, -35, -45, -12, -60); c.curve_to(-8, -45, 0, -55, 0, -95); c.restore()
            col(cc); c.fill()
        glow(0, 10, 60, ORANGE, 0.3)
    elif kind == "snow":
        c.save(); c.rotate(t * 0.3)
        for j in range(6):
            c.rotate(math.pi / 3); c.move_to(0, 0); c.line_to(0, -44)
            c.move_to(0, -28); c.line_to(-10, -38); c.move_to(0, -28); c.line_to(10, -38)
        col((0.75, 0.9, 1)); c.set_line_width(5); c.stroke(); c.restore()
    elif kind == "wind":
        for j, (yy, ln) in enumerate(((-22, 70), (0, 90), (22, 60))):
            off = ((t * 60 + j * 30) % 40) - 20
            c.move_to(-50 + off, yy); c.line_to(-50 + off + ln - 20, yy)
            c.arc(-50 + off + ln - 20, yy - 10, 10, math.pi / 2, -math.pi / 2 * 1.0)
            col(CYAN, 0.9); c.stroke()
    elif kind == "tree":
        c.rectangle(-7, 0, 14, 48); col((0.5, 0.32, 0.18)); c.fill()
        sw = 3 * math.sin(t * 1.5)
        for (cx_, cy_, r_) in ((-20 + sw, -8, 24), (20 + sw, -8, 24), (sw, -30, 30)):
            circ(cx_, cy_, r_)
        col((0.2, 0.65, 0.3)); c.fill()
    elif kind == "magnet":
        c.arc(0, 0, 34, math.pi, 2 * math.pi); c.set_line_width(22); col(RED); c.stroke()
        c.move_to(-34, 0); c.line_to(-34, 30); col(RED); c.stroke()
        c.move_to(34, 0); c.line_to(34, 30); col(BLUE); c.stroke()
        c.set_line_width(22)
        c.move_to(-34, 30); c.line_to(-34, 44); c.move_to(34, 30); c.line_to(34, 44); col(GREY); c.stroke()
        c.set_line_width(2)
        for j in range(3):
            ph = (t * 0.6 + j / 3) % 1
            c.save(); c.translate(0, 40); c.scale(1, 0.6); c.arc(0, 0, 20 + 40 * ph, 0, math.pi); c.restore()
            col(CYAN, 1 - ph); c.stroke()
    elif kind == "bulb":
        on = 0.6 + 0.4 * math.sin(t * 3) ** 2
        glow(0, -12, 70 * on, YELLOW, 0.55)
        circ(0, -12, 30); col((1, 0.9, 0.5), on); c.fill()
        rrect(c, -14, 16, 28, 22, 4); col(GREY); c.fill()
        c.move_to(-8, -6); c.line_to(-3, -18); c.line_to(3, -6); c.line_to(8, -18); col(ORANGE); c.set_line_width(3); c.stroke()
    elif kind == "plug":
        rrect(c, -24, -20, 48, 44, 8); col(FG); c.fill()
        for j in (-10, 10):
            c.rectangle(j - 3, -38, 6, 18); col(GREY); c.fill()
        c.move_to(0, 24); c.curve_to(0, 44, 30, 40, 40, 52); col((0.15, 0.15, 0.16)); c.set_line_width(7); c.stroke()
    elif kind == "tower":
        c.move_to(-22, 50); c.line_to(0, -30); c.line_to(22, 50)
        c.move_to(-14, 20); c.line_to(14, 20); c.move_to(-8, 0); c.line_to(8, 0); col(GREY); c.stroke()
        circ(0, -34, 6); col(RED); c.fill()
        for j in range(3):
            ph = (t * 1.2 + j / 3) % 1
            for sg in (-1, 1):
                c.arc(0, -34, 14 + ph * 40, (-0.6 if sg > 0 else math.pi - 0.6) + 0.0, (0.6 if sg > 0 else math.pi + 0.6))
                col(CYAN, 1 - ph); c.set_line_width(4); c.stroke()
    elif kind == "gps":
        b = abs(math.sin(t * 3)) * 8
        c.save(); c.scale(1, 0.35); circ(0, 140, 24 + b); c.restore(); col(RED, 0.35); c.fill()
        c.move_to(0, 46 - b); c.curve_to(-40, 0 - b, -36, -48 - b, 0, -48 - b); c.curve_to(36, -48 - b, 40, 0 - b, 0, 46 - b)
        col(RED); c.fill()
        circ(0, -20 - b, 12); col(WHITE); c.fill()
    elif kind == "coin":
        sx = abs(math.cos(t * 2)) * 0.85 + 0.15
        c.save(); c.scale(sx, 1)
        circ(0, 0, 42); col((0.95, 0.75, 0.2)); c.fill()
        circ(0, 0, 32); col((0.8, 0.6, 0.1)); c.set_line_width(4); c.stroke()
        c.restore()
        if sx > 0.5:
            text_center(c, "₹", 0, 2, 44 * sx, (0.6, 0.42, 0.05), a)
    elif kind == "card":
        rrect(c, -50, -32, 100, 64, 8); col((0.2, 0.3, 0.6)); c.fill()
        rrect(c, -38, -14, 20, 16, 3); col((0.9, 0.75, 0.3)); c.fill()
        c.rectangle(-50, -26, 100, 8); col((0.1, 0.1, 0.12)); c.fill()
        c.rectangle(-38, 14, 60, 5); col(WHITE, 0.7); c.fill()
        sh = ((t * 0.6) % 1) * 160 - 80
        c.save(); rrect(c, -50, -32, 100, 64, 8); c.clip()
        g = cairo.LinearGradient(sh - 20, 0, sh + 20, 0)
        g.add_color_stop_rgba(0, 1, 1, 1, 0); g.add_color_stop_rgba(0.5, 1, 1, 1, 0.25 * a); g.add_color_stop_rgba(1, 1, 1, 1, 0)
        c.set_source(g); c.paint(); c.restore()
    elif kind == "bank":
        poly((-50, -18), (0, -46), (50, -18)); col(FG); c.fill()
        for j in range(4):
            c.rectangle(-38 + j * 24, -12, 10, 40); col(FG); c.fill()
        c.rectangle(-52, 30, 104, 10); col(FG); c.fill()
        text_center(c, "₹", 0, -26, 20, DARK, a)
    elif kind == "qr":
        rnd = random.Random(int(t * 2))
        rrect(c, -44, -44, 88, 88, 6); col(WHITE); c.fill()
        for i in range(7):
            for j in range(7):
                corner = (i < 2 and j < 2) or (i > 4 and j < 2) or (i < 2 and j > 4)
                if corner or rnd.random() < 0.45:
                    c.rectangle(-38 + i * 11, -38 + j * 11, 10, 10)
        col((0.05, 0.05, 0.06)); c.fill()
        yy = -40 + ((t * 50) % 80)
        c.move_to(-46, yy); c.line_to(46, yy); col(RED, 0.8); c.set_line_width(3); c.stroke()
    elif kind == "lock":
        op = 8 * max(0, math.sin(t * 1.5))
        c.arc(0, -12 - op, 20, math.pi, 2 * math.pi); c.line_to(20, -2 - op); c.move_to(-20, -12 - op); c.line_to(-20, 0)
        col(GREY); c.set_line_width(8); c.stroke()
        rrect(c, -32, -4, 64, 48, 8); col((0.95, 0.75, 0.2)); c.fill()
        circ(0, 16, 7); col(DARK); c.fill()
    elif kind in ("atom", "molecule"):
        if kind == "atom":
            for j in range(3):
                c.save(); c.rotate(j * math.pi / 3); c.scale(1, 0.35); circ(0, 0, 46); c.restore()
                col(CYAN, 0.6); c.set_line_width(3); c.stroke()
                ang = t * 3 + j * 2
                ex, ey = 46 * math.cos(ang), 46 * 0.35 * math.sin(ang)
                ca, sa = math.cos(j * math.pi / 3), math.sin(j * math.pi / 3)
                circ(ex * ca - ey * sa, ex * sa + ey * ca, 6); col(CYAN); c.fill()
            circ(0, 0, 11); col(RED); c.fill()
        else:
            c.save(); c.rotate(t * 0.6)
            for ang in (0, 2.1, 4.2):
                c.move_to(0, 0); c.line_to(36 * math.cos(ang), 36 * math.sin(ang))
            col(FG); c.set_line_width(6); c.stroke()
            for ang in (0, 2.1, 4.2):
                circ(36 * math.cos(ang), 36 * math.sin(ang), 14); col(WHITE); c.fill()
            circ(0, 0, 20); col(RED); c.fill(); c.restore()
    elif kind == "eye":
        c.move_to(-50, 0); c.curve_to(-20, -34, 20, -34, 50, 0); c.curve_to(20, 34, -20, 34, -50, 0); col(WHITE); c.fill()
        lx = 10 * math.sin(t * 1.2)
        circ(lx, 0, 18); col((0.3, 0.55, 0.3)); c.fill()
        circ(lx, 0, 8); col((0.02, 0.02, 0.03)); c.fill()
    elif kind == "ear":
        c.move_to(10, 44); c.curve_to(-30, 44, -34, -44, 4, -44); c.curve_to(40, -44, 34, 0, 14, 10)
        c.curve_to(4, 16, 4, 28, 10, 44); col((0.95, 0.75, 0.6)); c.fill()
        for j in range(2):
            ph = (t * 1.2 + j * 0.5) % 1
            c.arc(-30, 0, 20 + ph * 30, math.pi * 0.7, math.pi * 1.3); col(CYAN, 1 - ph); c.set_line_width(4); c.stroke()
    elif kind == "heart":
        b = 1 + 0.1 * max(0, math.sin(t * 7)) ** 8
        c.save(); c.scale(b, b)
        c.move_to(0, 40); c.curve_to(-60, 0, -40, -50, 0, -20); c.curve_to(40, -50, 60, 0, 0, 40); col(RED); c.fill()
        c.restore()
    elif kind == "brain":
        for (cx_, cy_, r_) in ((-20, -10, 24), (8, -20, 24), (26, 2, 22), (-4, 10, 24), (-26, 14, 16)):
            circ(cx_, cy_, r_)
        col((0.95, 0.6, 0.7)); c.fill()
        c.save(); c.set_operator(cairo.OPERATOR_ADD)
        for j in range(5):
            u = (t * 2 + j * 0.37) % 1
            soft_blob(c, -30 + 60 * u, -20 + 30 * math.sin(j + u * 6), 10, YELLOW, 0.7 * a)
        c.restore()
    elif kind == "food":
        c.save(); c.scale(1, 0.4); circ(0, 60, 50); c.restore(); col(FG); c.fill()
        c.arc(0, 4, 40, 0, math.pi); col((0.95, 0.95, 0.95)); c.fill()
        for j in range(3):
            ph = (t * 0.8 + j / 3) % 1
            c.move_to(-14 + j * 14, -6 - ph * 30); c.curve_to(-8 + j * 14, -16 - ph * 30, -20 + j * 14, -26 - ph * 30, -14 + j * 14, -36 - ph * 30)
            col(WHITE, 0.6 * (1 - ph)); c.set_line_width(3); c.stroke()
    elif kind == "fridge":
        rrect(c, -32, -50, 64, 100, 8); col((0.85, 0.88, 0.92)); c.fill()
        c.move_to(-32, -14); c.line_to(32, -14); col(GREY); c.set_line_width(3); c.stroke()
        c.move_to(22, -40); c.line_to(22, -24); c.move_to(22, -4); c.line_to(22, 20); c.set_line_width(5); c.stroke()
        for j in range(3):
            u = (t * 0.4 + j / 3) % 1
            c.save(); c.translate(-12, -36 + u * 60); c.rotate(t); c.move_to(-5, 0); c.line_to(5, 0); c.move_to(0, -5); c.line_to(0, 5)
            col(CYAN, 1 - u); c.set_line_width(2); c.stroke(); c.restore()
    elif kind in ("fan", "turbine"):
        if kind == "turbine":
            c.move_to(-4, 0); c.line_to(-8, 56); c.line_to(8, 56); c.line_to(4, 0); col(FG); c.fill()
        c.save(); c.rotate(t * (8 if kind == "fan" else 2.5))
        for j in range(3):
            c.rotate(2 * math.pi / 3)
            c.save(); c.scale(0.35, 1); circ(0, -26 if kind == "fan" else -30, 22 if kind == "fan" else 30); c.restore()
        col(CYAN if kind == "fan" else WHITE); c.fill(); c.restore()
        circ(0, 0, 9); col(GREY); c.fill()
        if kind == "fan":
            circ(0, 0, 52); col(GREY); c.set_line_width(4); c.stroke()
    elif kind == "ac":
        rrect(c, -55, -26, 110, 44, 10); col((0.92, 0.93, 0.95)); c.fill()
        c.move_to(-45, 10); c.line_to(45, 10); col(GREY); c.set_line_width(3); c.stroke()
        for j in range(4):
            u = (t * 0.8 + j / 4) % 1
            c.move_to(-36 + j * 24, 22 + u * 30); c.line_to(-40 + j * 24, 30 + u * 30); col(CYAN, 1 - u); c.set_line_width(4); c.stroke()
    elif kind == "microwave":
        rrect(c, -55, -36, 110, 72, 8); col((0.85, 0.86, 0.9)); c.fill()
        rrect(c, -46, -28, 70, 56, 4); col((0.15, 0.12, 0.08)); c.fill()
        glow(-11, 0, 30, ORANGE, 0.4 + 0.2 * math.sin(t * 6))
        c.save(); c.translate(-11, 12); c.scale(1, 0.3); c.rotate(t * 2); c.rectangle(-14, -14, 28, 28); c.restore(); col(YELLOW); c.fill()
        for j in range(3):
            circ(40, -18 + j * 14, 4); col(DARK); c.fill()
    elif kind == "thermometer":
        lv = 0.5 + 0.4 * math.sin(t * 1.5)
        rrect(c, -10, -50, 20, 80, 10); col(WHITE, 0.25); c.fill()
        rrect(c, -6, -46 + 76 * (1 - lv), 12, 76 * lv, 6); col(RED); c.fill()
        circ(0, 36, 16); col(RED); c.fill()
    elif kind == "gear":
        draw_gear(c, 0, 0, 40, 10, t * 1.5, GREY, a)
    elif kind == "wheel":
        wheel(0, 0, 44)
    elif kind == "house":
        poly((-46, -4), (0, -46), (46, -4)); col(RED); c.fill()
        c.rectangle(-36, -4, 72, 50); col((0.92, 0.85, 0.7)); c.fill()
        c.rectangle(-8, 18, 16, 28); col((0.45, 0.3, 0.2)); c.fill()
        c.rectangle(-28, 6, 14, 14); c.rectangle(14, 6, 14, 14); col(YELLOW, 0.6 + 0.4 * math.sin(t * 2)); c.fill()
    elif kind == "factory":
        poly((-50, 44), (-50, 0), (-25, -16), (-25, 0), (0, -16), (0, 0), (50, 0), (50, 44)); col(GREY); c.fill()
        c.rectangle(24, -40, 14, 40); col((0.45, 0.47, 0.5)); c.fill()
        for j in range(3):
            u = (t * 0.5 + j / 3) % 1
            circ(31 + u * 20, -46 - u * 40, 8 + u * 10); col(WHITE, 0.4 * (1 - u)); c.fill()
    elif kind == "clock":
        circ(0, 0, 44); col(WHITE); c.fill()
        circ(0, 0, 44); col(ACCENT); c.set_line_width(5); c.stroke()
        for ang, ln, w_ in ((t * 0.5, 24, 6), (t * 6, 36, 3)):
            c.move_to(0, 0); c.line_to(ln * math.sin(ang), -ln * math.cos(ang)); col(DARK); c.set_line_width(w_); c.stroke()
    elif kind == "pill":
        c.save(); c.rotate(-0.6 + 0.1 * math.sin(t * 2))
        rrect(c, -46, -18, 92, 36, 18); col(WHITE); c.fill()
        c.save(); rrect(c, -46, -18, 92, 36, 18); c.clip(); c.rectangle(0, -20, 50, 40); col(RED); c.fill(); c.restore()
        c.restore()
    elif kind == "virus":
        c.save(); c.rotate(t * 0.5)
        for j in range(10):
            c.rotate(math.pi / 5); c.move_to(0, -30); c.line_to(0, -44); col((0.4, 0.8, 0.4)); c.stroke()
            circ(0, -46, 6); c.fill()
        c.restore()
        circ(0, 0, 32); col((0.3, 0.7, 0.35)); c.fill()
    elif kind == "solar":
        c.save(); c.transform(cairo.Matrix(1, 0, -0.35, 0.7, 0, 0))
        for i in range(4):
            for j in range(3):
                c.rectangle(-44 + i * 22, -40 + j * 22, 20, 20)
        col((0.15, 0.3, 0.7)); c.fill(); c.restore()
        c.move_to(0, 20); c.line_to(0, 50); col(GREY); c.stroke()
        sh = ((t * 0.5) % 1)
        glow(-40 + 80 * sh, -10, 18, YELLOW, 0.4)
    elif kind in ("engine", "motor"):
        rrect(c, -40, -30, 80, 60, 8); col(GREY); c.fill()
        for j in range(4):
            c.rectangle(-34 + j * 18, -42, 12, 12); col((0.4, 0.42, 0.45)); c.fill()
        c.save(); c.translate(44, 0); c.rotate(t * 8); c.rectangle(-4, -14, 8, 28); col(ACCENT); c.fill(); c.restore()
        if kind == "motor":
            text_center(c, "M", 0, 0, 30, DARK, a)
    elif kind == "brake":
        c.save(); c.rotate(t * 2 * max(0, 1 - ((t * 0.3) % 1) * 1.5))
        circ(0, 0, 44); col((0.7, 0.72, 0.75)); c.fill()
        for j in range(6):
            c.rotate(math.pi / 3); circ(0, -30, 4); col(DARK); c.fill()
        c.restore()
        c.arc(0, 0, 50, -0.8, 0.8); col(RED); c.set_line_width(14); c.stroke()
    elif kind == "road":
        poly((-20, -46), (20, -46), (50, 46), (-50, 46)); col((0.25, 0.26, 0.28)); c.fill()
        for j in range(4):
            u = ((t * 0.8 + j / 4) % 1)
            y0 = -46 + u * 92
            c.move_to(0, y0); c.line_to(0, y0 + 10 + u * 10); col(YELLOW); c.set_line_width(3 + u * 4); c.stroke()
    elif kind == "mountain":
        poly((-55, 40), (-15, -36), (5, -6), (20, -26), (55, 40)); col((0.45, 0.5, 0.55)); c.fill()
        poly((-26, -14), (-15, -36), (-4, -14)); col(WHITE); c.fill()
    elif kind == "ocean":
        for j in range(4):
            c.move_to(-55, -20 + j * 16)
            for i in range(12):
                c.line_to(-55 + i * 10, -20 + j * 16 + 5 * math.sin(i * 0.9 + t * 3 + j))
            col(BLUE, 0.5 + j * 0.15); c.set_line_width(5); c.stroke()
    elif kind == "volcano":
        poly((-55, 44), (-14, -20), (14, -20), (55, 44)); col((0.45, 0.32, 0.25)); c.fill()
        for j in range(5):
            u = (t * 0.8 + j / 5) % 1
            circ(-10 + j * 5 + 20 * u * (j - 2) / 2, -24 - u * 40, 6 * (1 - u) + 2); col(ORANGE, 1 - u); c.fill()
        glow(0, -24, 30, ORANGE, 0.5)
    elif kind == "bolt":
        poly((8, -48), (-22, 6), (-2, 6), (-10, 48), (22, -8), (2, -8)); col(YELLOW); c.fill()
        glow(0, 0, 50, YELLOW, 0.3 + 0.2 * math.sin(t * 6))
    elif kind == "pipe":
        rrect(c, -55, -14, 110, 28, 6); col(GREY); c.fill()
        for j in range(4):
            u = (t * 0.6 + j / 4) % 1
            circ(-50 + u * 100, 0, 6); col(BLUE); c.fill()
    elif kind in ("radio", "tv"):
        rrect(c, -50, -32, 100, 64, 8); col((0.3, 0.25, 0.2) if kind == "radio" else DARK); c.fill()
        if kind == "radio":
            circ(-20, 4, 18); col((0.15, 0.12, 0.1)); c.fill()
            c.rectangle(8, -16, 32, 10); col(YELLOW); c.fill()
            c.move_to(30, -32); c.line_to(44, -50); col(FG); c.stroke()
        else:
            rnd = random.Random(int(t * 10))
            for i in range(10):
                c.rectangle(-44 + i * 9, -26, 9, 52); col((rnd.random() * 0.6 + 0.3, rnd.random() * 0.6 + 0.3, 0.8)); c.fill()
    elif kind == "battery_full":
        rrect(c, -30, -45, 60, 90, 8); col(FG); c.stroke()
        c.rectangle(-12, -53, 24, 8); c.fill()
        rrect(c, -22, -37, 44, 74, 4); col(GREEN); c.fill()
    else:
        _pc_icon(c, "app", 0, 0, 100, t, a, rgb)
    c.restore()


def draw_gear(c, x, y, r, teeth, ang, rgb, a=1.0, hole=True):
    c.save(); c.translate(x, y); c.rotate(ang)
    n = max(6, int(teeth))
    th = r * 0.16
    for i in range(n * 2):
        a0 = i * math.pi / n
        rr = r + (th if i % 2 == 0 else -th * 0.2)
        pts = [(rr * math.cos(a0 + d), rr * math.sin(a0 + d)) for d in (0.0, math.pi / n * 0.8)]
        (c.move_to if i == 0 else c.line_to)(*pts[0]); c.line_to(*pts[1])
    c.close_path(); c.set_source_rgba(*rgb, a); c.fill()
    if hole:
        c.arc(0, 0, r * 0.28, 0, 2 * math.pi); c.set_source_rgba(0.05, 0.06, 0.08, a); c.fill()
        c.arc(0, 0, r * 0.6, 0, 2 * math.pi); c.set_source_rgba(0, 0, 0, 0.18 * a); c.set_line_width(r * 0.06); c.stroke()
    c.restore()


# ------------------------------------------------------------------ helpers
def W():
    return pc.W


def H():
    return pc.H


def P():
    return pc.PORTRAIT


def arrow(c, x0, y0, x1, y1, rgb, a=1.0, w=10, head=26):
    ang = math.atan2(y1 - y0, x1 - x0)
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 2:
        return
    hx, hy = x1 - head * math.cos(ang), y1 - head * math.sin(ang)
    c.move_to(x0, y0); c.line_to(hx, hy); c.set_source_rgba(*rgb, a); c.set_line_width(w); c.stroke()
    c.move_to(x1, y1)
    c.line_to(hx + head * 0.6 * math.cos(ang + math.pi / 2), hy + head * 0.6 * math.sin(ang + math.pi / 2))
    c.line_to(hx + head * 0.6 * math.cos(ang - math.pi / 2), hy + head * 0.6 * math.sin(ang - math.pi / 2))
    c.close_path(); c.fill()


def label(c, s, x, y, size, maxw, rgb=WHITE, a=1.0, bold=True):
    el.text_fit(c, str(s or ""), x, y, size, maxw, rgb, a, bold=bold)


def sub_line(c, x, text, at=0.55):
    if not text:
        return
    bx, by, bw, bh = pc.stage_full()
    y = (by + bh - 20) if not P() else (by + bh + 70)
    if P():
        pics.text_block(c, text, W() / 2, y, 40, W() - 200, SOFT, ramp(x.frac, at, at + 0.07), bold=False)
    else:
        label(c, text, W() / 2, y, 40, W() * 0.85, SOFT, ramp(x.frac, at, at + 0.07), bold=False)


PALETTE = [CYAN, ACCENT, PURPLE, GREEN, YELLOW, RED]


# ------------------------------------------------------------------ scenes
def scene_hook(c, x):
    """Floating ring of drawings about the topic, slow zoom, big title."""
    t, lt, frac = x.t, x.lt, x.frac
    nodes = [kind_of(n) for n in (x.seg.get("nodes") or ["earth", "rocket", "bulb", "gear", "atom", "plane"])][:7]
    z = lerp(0.9, 1.15, ease(frac))
    cx_, cy_ = W() / 2, H() / 2
    n = len(nodes)
    for i, nd in enumerate(nodes):
        ang = i / n * 2 * math.pi + t * 0.15
        rx, ry = (W() * 0.36, H() * 0.3) if not P() else (W() * 0.36, H() * 0.3)
        px_, py_ = cx_ + rx * z * math.cos(ang), cy_ + ry * z * math.sin(ang)
        node_icon(c, nd, px_, py_, (190 if not P() else 170) * z, t, 0.9 * min(1, pop(lt - i * 0.08, 0.3)))
    c.set_source_rgba(0.01, 0.02, 0.03, 0.5); c.paint()
    k = pop(lt - 0.15, 0.3)
    big = x.seg.get("caption", "")
    if P():
        pics.text_block(c, big, W() / 2, H() * 0.42, 92, W() - 160, WHITE, min(1, k))
        pics.text_block(c, x.seg.get("sub", ""), W() / 2, H() * 0.42 + 230, 46, W() - 200, ACCENT, ramp(frac, 0.1, 0.2), bold=False)
    else:
        el.text_fit(c, big, W() / 2, H() * 0.45, 110 * (1.15 - 0.15 * min(k, 1)), W() * 0.88, WHITE, min(1, k), shadow=True)
        el.text_fit(c, x.seg.get("sub", ""), W() / 2, H() * 0.45 + 110, 46, W() * 0.8, ACCENT, ramp(frac, 0.1, 0.2), bold=False)
    x.once("hook", "riser", at_time=0)
    x.once("hit", "thump", at_time=0.2)


def scene_cycle(c, x):
    """3-6 steps around a loop, a glowing dot travelling round and lighting each step."""
    t, lt, frac = x.t, x.lt, x.frac
    steps = [s for s in (x.seg.get("steps") or []) if isinstance(s, dict)][:6] or [{"node": "app", "label": "STEP"}]
    n = len(steps)
    bx, by, bw, bh = pc.stage_full()
    cx_, cy_ = bx + bw / 2, by + bh / 2 - (50 if not P() else 40)
    rx, ry = (bw * 0.36, bh * 0.29) if not P() else (bw * 0.34, bh * 0.34)
    s = min(210, (rx + ry) * 2.6 / n * 0.5) if not P() else min(190, bw * 0.3)
    pts = [(cx_ + rx * math.cos(-math.pi / 2 + i / n * 2 * math.pi), cy_ + ry * math.sin(-math.pi / 2 + i / n * 2 * math.pi))
           for i in range(n)]
    show = ramp(frac, 0.02, 0.45)
    # loop track
    c.save(); c.translate(cx_, cy_); c.scale(rx, ry); c.arc(0, 0, 1, 0, 2 * math.pi); c.restore()
    c.set_source_rgba(0.3, 0.6, 0.8, 0.25 * ramp(frac, 0, 0.05)); c.set_line_width(10); c.stroke()
    for i in range(n):   # arrows between steps
        a = clamp(show * n - i - 0.5)
        if a <= 0:
            continue
        a0 = -math.pi / 2 + (i + 0.5) / n * 2 * math.pi
        ax, ay = cx_ + rx * math.cos(a0), cy_ + ry * math.sin(a0)
        tx, ty = -rx * math.sin(a0), ry * math.cos(a0)
        L = math.hypot(tx, ty)
        arrow(c, ax - tx / L * 20, ay - ty / L * 20, ax + tx / L * 20, ay + ty / L * 20, ACCENT, a, 8, 24)
    speed = 0.12 * (6 / n) ** 0.3
    u = (t * speed) % 1 if frac > 0.45 else show
    dx, dy = cx_ + rx * math.cos(-math.pi / 2 + u * 2 * math.pi), cy_ + ry * math.sin(-math.pi / 2 + u * 2 * math.pi)
    c.save(); c.set_operator(cairo.OPERATOR_ADD); soft_blob(c, dx, dy, 34, CYAN, 0.9); c.restore()
    active = int((u * n + 0.5) % n)
    for i, ((px_, py_), st) in enumerate(zip(pts, steps)):
        a = min(1, pop(x.at(0.02 + i * 0.43 / n), 0.3))
        if a <= 0:
            continue
        x.once(f"c{i}", "pop", 0.02 + i * 0.43 / n)
        el.card(c, px_ - s * 0.62, py_ - s * 0.6, s * 1.24, s * 1.2, a, ACCENT if i == active and frac > 0.45 else None)
        node_icon(c, st.get("node"), px_, py_ - s * 0.12, s * 0.62, t, a)
        label(c, st.get("label", ""), px_, py_ + s * 0.38, 30 if not P() else 28, s * 1.15, WHITE, a)
    if x.seg.get("center"):
        if P():
            pics.text_block(c, x.seg["center"], cx_, cy_, 44, rx * 1.1, ACCENT, ramp(frac, 0.4, 0.5))
        else:
            label(c, x.seg["center"], cx_, cy_, 48, rx * 1.0, ACCENT, ramp(frac, 0.4, 0.5))
    sub_line(c, x, x.seg.get("sub"))
    el.caption(c, x.seg["caption"], lt)


def scene_compare(c, x):
    """Two cards side by side (stacked in a Short) with VS, facts popping in turn, optional verdict."""
    t, lt, frac = x.t, x.lt, x.frac
    sides = [x.seg.get("left") or {}, x.seg.get("right") or {}]
    bx, by, bw, bh = pc.stage_full()
    cols = [CYAN, ACCENT]
    verdict = x.seg.get("verdict")
    for k, sd in enumerate(sides):
        if not isinstance(sd, dict):
            sd = {"title": str(sd)}
        a = min(1, pop(x.at(0.02 + k * 0.08), 0.3))
        if a <= 0:
            continue
        x.once(f"side{k}", "pop", 0.02 + k * 0.08)
        if P():
            ch = (bh - 80) / 2
            x0, y0, cw = bx, by + k * (ch + 80), bw
            el.card(c, x0, y0, cw, ch, a, cols[k])
            node_icon(c, sd.get("node"), x0 + 130, y0 + 130, 170, t, a)
            pics.text_block(c, sd.get("title", ""), x0 + 260 + (cw - 280) / 2, y0 + 120, 50, cw - 300, cols[k], a)
            for i, f in enumerate((sd.get("facts") or [])[:3]):
                fa = min(1, pop(x.at(0.15 + (i * 2 + k) * 0.06), 0.3))
                x.once(f"f{k}{i}", "pop", 0.15 + (i * 2 + k) * 0.06) if fa > 0 else None
                el.text_left(c, "• " + str(f), x0 + 40, y0 + 270 + i * 66, 34, WHITE, fa)
        else:
            cw = (bw - 160) / 2
            x0, y0, ch = bx + k * (cw + 160), by, bh - (90 if verdict else 20)
            el.card(c, x0, y0, cw, ch, a, cols[k])
            node_icon(c, sd.get("node"), x0 + cw / 2, y0 + 140, 190, t, a)
            label(c, sd.get("title", ""), x0 + cw / 2, y0 + 300, 54, cw - 60, cols[k], a)
            for i, f in enumerate((sd.get("facts") or [])[:4]):
                fa = min(1, pop(x.at(0.15 + (i * 2 + k) * 0.06), 0.3))
                x.once(f"f{k}{i}", "pop", 0.15 + (i * 2 + k) * 0.06) if fa > 0 else None
                label(c, str(f), x0 + cw / 2, y0 + 390 + i * 66, 36, cw - 70, WHITE, fa)
    va = pop(x.at(0.1), 0.3)
    if va > 0:
        vx, vy = (W() / 2, by + (bh - 80) / 2 + 40) if P() else (W() / 2, by + (bh - (90 if verdict else 20)) / 2)
        c.arc(vx, vy, 62 * min(1, va), 0, 2 * math.pi); c.set_source_rgba(*RED, 1); c.fill()
        text_center(c, "VS", vx, vy, 50, WHITE, min(1, va))
    if verdict:
        if P():
            pics.text_block(c, verdict, W() / 2, by + bh + 70, 42, W() - 180, YELLOW, ramp(frac, 0.6, 0.67))
        else:
            label(c, verdict, W() / 2, by + bh - 30, 44, W() * 0.85, YELLOW, ramp(frac, 0.6, 0.67))
        x.once("verdict", "thump", 0.6)
    el.caption(c, x.seg["caption"], lt)


def scene_wave(c, x):
    """1-3 animated waves in lanes (sound, light, radio, AC...) with labels; one wave gets a wavelength marker."""
    t, lt, frac = x.t, x.lt, x.frac
    waves = [w_ for w_ in (x.seg.get("waves") or []) if isinstance(w_, dict)][:3] or [{"label": "WAVE", "freq": 2}]
    bx, by, bw, bh = pc.stage_full()
    n = len(waves)
    lane = bh / n
    lab_w = 0 if P() else bw * 0.22
    for i, wv in enumerate(waves):
        a = ramp(frac, 0.02 + i * 0.1, 0.08 + i * 0.1)
        if a <= 0:
            continue
        x.once(f"w{i}", "pop", 0.02 + i * 0.1)
        try:
            f = max(0.3, min(10.0, float(wv.get("freq", 2))))
            amp = max(0.15, min(1.0, float(wv.get("amp", 0.8))))
        except (TypeError, ValueError):
            f, amp = 2.0, 0.8
        col = PALETTE[i % len(PALETTE)]
        y0 = by + lane * i + lane / 2 + (20 if P() else 0)
        x0, x1 = bx + lab_w, bx + bw - 10
        if P():
            el.text_left(c, str(wv.get("label", ""))[:28], bx, y0 - lane * 0.38, 36, col, a)
        else:
            el.text_left(c, str(wv.get("label", ""))[:22], bx, y0, 38, col, a)
        h = lane * 0.32 * amp
        grow = ease(ramp(frac, 0.02 + i * 0.1, 0.3 + i * 0.1))
        c.set_line_width(6)
        for j in range(301):
            u = j / 300
            if u > grow:
                break
            yy = y0 - h * math.sin(u * f * 2 * math.pi * 2 - t * 4 * (1 + f * 0.2))
            (c.move_to if j == 0 else c.line_to)(x0 + u * (x1 - x0), yy)
        c.save(); c.set_source_rgba(*col, a); c.stroke_preserve(); c.set_operator(cairo.OPERATOR_ADD)
        c.set_source_rgba(*col, 0.15 * a); c.set_line_width(18); c.stroke(); c.restore()
        if n == 1 and frac > 0.35:   # one wavelength marker
            lam = (x1 - x0) / (f * 2)
            ma = ramp(frac, 0.35, 0.42)
            mx0 = x0 + (x1 - x0) * 0.3
            yy = y0 + h + 50
            arrow(c, mx0 + lam / 2, yy, mx0, yy, WHITE, ma, 4, 16); arrow(c, mx0 + lam / 2, yy, mx0 + lam, yy, WHITE, ma, 4, 16)
            label(c, x.seg.get("marker", "1 WAVELENGTH"), mx0 + lam / 2, yy + 40, 30, max(lam, 300), SOFT, ma, bold=False)
    sub_line(c, x, x.seg.get("sub"))
    el.caption(c, x.seg["caption"], lt)


def scene_orbit(c, x):
    """A body in the middle with 1-3 things going round it on orbits (moon, satellites, planets, electrons)."""
    t, lt, frac = x.t, x.lt, x.frac
    bodies = [b for b in (x.seg.get("bodies") or []) if isinstance(b, dict)][:3] or [{"node": "moon", "label": "MOON"}]
    bx, by, bw, bh = pc.stage_full()
    cx_, cy_ = bx + bw / 2, by + bh / 2
    flat = 0.42 if not P() else 0.75
    R = min(bw * 0.45, bh * 0.45 / flat) if not P() else bw * 0.46
    a0 = ramp(frac, 0.0, 0.06)
    c.save(); c.set_operator(cairo.OPERATOR_ADD); soft_blob(c, cx_, cy_, R * 0.35, ACCENT, 0.15 * a0); c.restore()
    rnd = random.Random(9)
    for _ in range(60):   # stars
        c.arc(bx + rnd.random() * bw, by + rnd.random() * bh, rnd.uniform(1, 2.6), 0, 2 * math.pi)
        c.set_source_rgba(1, 1, 1, 0.4 * a0 * (0.5 + 0.5 * math.sin(t * 2 + rnd.random() * 6))); c.fill()
    n = len(bodies)
    items = []
    for i, b in enumerate(bodies):
        r = R * (0.45 + 0.55 * (i + 1) / n)
        a = ramp(frac, 0.08 + i * 0.1, 0.14 + i * 0.1)
        c.save(); c.translate(cx_, cy_); c.scale(r, r * flat); c.arc(0, 0, 1, 0, 2 * math.pi); c.restore()
        c.set_source_rgba(1, 1, 1, 0.2 * a); c.set_line_width(3); c.set_dash([10, 12]); c.stroke(); c.set_dash([])
        try:
            sp = float(b.get("speed", 1.0))
        except (TypeError, ValueError):
            sp = 1.0
        ang = t * 0.5 * sp / (1 + i * 0.6) + i * 2.1
        px_, py_ = cx_ + r * math.cos(ang), cy_ + r * flat * math.sin(ang)
        items.append((math.sin(ang), px_, py_, b, a, i))
    center = (cy_, -1)

    def draw_body(px_, py_, b, a, i):
        s = 120 if not P() else 110
        node_icon(c, b.get("node"), px_, py_, s * (0.8 + 0.2 * (py_ - cy_ + R) / (2 * R)), t, a)
        label(c, b.get("label", ""), px_, py_ + s * 0.7, 30, 300, WHITE, a)
        x.once(f"b{i}", "pop", 0.08 + i * 0.1)
    for it in sorted(items, key=lambda q: q[0]):
        if it[0] < 0:
            draw_body(*it[1:])
    node_icon(c, x.seg.get("center", "earth"), cx_, cy_, (260 if not P() else 240), t, a0)
    if x.seg.get("center_label"):
        label(c, x.seg["center_label"], cx_, cy_ + 165, 36, 400, ACCENT, a0)
    for it in sorted(items, key=lambda q: q[0]):
        if it[0] >= 0:
            draw_body(*it[1:])
    del center
    sub_line(c, x, x.seg.get("sub"))
    el.caption(c, x.seg["caption"], lt)


def scene_gears(c, x):
    """2-3 meshing gears; small gear spins fast, big gear slow, with tooth counts and turns."""
    t, lt, frac = x.t, x.lt, x.frac
    teeth = []
    for v in (x.seg.get("teeth") or [12, 36])[:3]:
        try:
            teeth.append(max(6, min(60, int(float(v)))))
        except (TypeError, ValueError):
            teeth.append(12)
    if len(teeth) < 2:
        teeth.append(teeth[0] * 3)
    labels = x.seg.get("labels") or []
    bx, by, bw, bh = pc.stage_full()
    base = 6.5 if not P() else 6.0
    radii = [tt * base for tt in teeth]
    span = sum(radii) * 2
    lim = (bw - 80) if not P() else (bh - 260)
    k = min(1.0, lim / span, (bh * 0.8 if not P() else bw * 0.95) / (2 * max(radii) * 1.16))
    radii = [r * k for r in radii]
    spin = ramp(frac, 0.1, 0.2) * 2.2
    pos, cur = [], -sum(radii)
    for r in radii:
        cur += r
        pos.append(cur); cur += r
    ang0 = t * spin
    for i, (r, tt) in enumerate(zip(radii, teeth)):
        a = min(1, pop(x.at(0.02 + i * 0.06), 0.3))
        if a <= 0:
            continue
        x.once(f"g{i}", "pop", 0.02 + i * 0.06)
        if P():
            gx, gy = bx + bw / 2, by + bh / 2 - 60 + pos[i]
        else:
            gx, gy = bx + bw / 2 + pos[i], by + bh * 0.46
        ratio = teeth[0] / tt
        ang = (ang0 * ratio) * (1 if i % 2 == 0 else -1) + (math.pi / tt if i % 2 else 0)
        draw_gear(c, gx, gy, r * 0.9, tt, ang, PALETTE[i % len(PALETTE)] if i else GREY, a)
        c.save(); c.translate(gx, gy); c.rotate(ang)   # a mark to count turns
        c.arc(r * 0.62, 0, max(6, r * 0.08), 0, 2 * math.pi); c.set_source_rgba(1, 1, 1, a); c.fill(); c.restore()
        lab = labels[i] if i < len(labels) else f"{tt} TEETH"
        above = i % 2 == 0 and i < len(radii) - 1
        label(c, lab, gx, (gy - r - 40) if above else gy + r + 50, 36, max(280, r * 2), WHITE, a)
    sub_line(c, x, x.seg.get("sub"))
    el.caption(c, x.seg["caption"], lt)


def scene_forces(c, x):
    """One thing in the middle with labelled force arrows growing from it (lift, weight, thrust, drag...)."""
    t, lt, frac = x.t, x.lt, x.frac
    forces = [f for f in (x.seg.get("forces") or []) if isinstance(f, dict)][:4] or [{"dir": "up", "label": "FORCE"}]
    bx, by, bw, bh = pc.stage_full()
    cx_, cy_ = bx + bw / 2, by + bh / 2 + (0 if not P() else -20)
    motion = str(x.seg.get("motion", "")).lower()
    if motion in ("left", "right") and not P():
        el.air_streaks(c, t, 0.7, by + 40, by + bh - 40)
    s = 260 if not P() else 240
    bob = 8 * math.sin(t * 2) if motion == "up" or motion == "float" else 0
    node_icon(c, x.seg.get("node", "plane"), cx_, cy_ + bob, s, t, ramp(frac, 0, 0.05))
    dirs = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
    cols = {"up": GREEN, "down": RED, "left": YELLOW, "right": CYAN}
    for i, f in enumerate(forces):
        d = str(f.get("dir", "up")).lower()
        dx, dy = dirs.get(d, (0, -1))
        try:
            size = max(0.3, min(1.0, float(f.get("size", 0.8))))
        except (TypeError, ValueError):
            size = 0.8
        g = ease(ramp(frac, 0.08 + i * 0.12, 0.2 + i * 0.12))
        if g <= 0:
            continue
        x.once(f"f{i}", "whoosh", 0.08 + i * 0.12)
        reach = (bh * 0.42 if dy else bw * 0.4) if not P() else (bh * 0.4 if dy else bw * 0.46)
        st_ = s * 0.55
        L = st_ + (reach - st_) * size * g
        x0, y0 = cx_ + dx * st_, cy_ + dy * st_ + bob
        x1, y1 = cx_ + dx * L, cy_ + dy * L + bob
        col = cols.get(d, ACCENT)
        arrow(c, x0, y0, x1, y1, col, 1.0, 16, 44)
        la = ramp(frac, 0.15 + i * 0.12, 0.2 + i * 0.12)
        if dy:
            label(c, f.get("label", ""), x1 + (0 if not P() else 0), y1 + dy * 45, 40, 500, col, la)
        else:
            lx = x1 - dx * 40
            label(c, f.get("label", ""), lx - (0 if not P() else dx * 60), y1 - 50, 40, 420, col, la)
    sub_line(c, x, x.seg.get("sub"))
    el.caption(c, x.seg["caption"], lt)


def scene_layers(c, x):
    """2-6 stacked bands from top to bottom (atmosphere, inside the earth, screen layers...), a probe moving down."""
    t, lt, frac = x.t, x.lt, x.frac
    layers = [l_ for l_ in (x.seg.get("layers") or []) if isinstance(l_, dict)][:6] or [{"label": "LAYER"}]
    n = len(layers)
    bx, by, bw, bh = pc.stage_full()
    hh = bh / n
    for i, ly in enumerate(layers):
        a = ramp(frac, 0.02 + i * 0.07, 0.08 + i * 0.07)
        if a <= 0:
            continue
        x.once(f"l{i}", "pop", 0.02 + i * 0.07)
        col = PALETTE[i % len(PALETTE)]
        k = i / max(1, n - 1)
        yy = by + i * hh
        g = cairo.LinearGradient(0, yy, 0, yy + hh)
        g.add_color_stop_rgba(0, *[v * (0.35 + 0.25 * k) for v in col], a)
        g.add_color_stop_rgba(1, *[v * (0.25 + 0.25 * k) for v in col], a)
        rrect(c, bx, yy + 4, bw, hh - 8, 16); c.set_source(g); c.fill()
        if P():
            pics.text_block(c, ly.get("label", ""), bx + bw / 2, yy + hh * 0.36, 40, bw - 60, WHITE, a)
            pics.text_block(c, ly.get("note", ""), bx + bw / 2, yy + hh * 0.7, 30, bw - 60, SOFT, a, bold=False)
        else:
            el.text_left(c, str(ly.get("label", ""))[:30], bx + 40, yy + hh * 0.5 + 14, 42, WHITE, a)
            note = str(ly.get("note", ""))
            if note:
                el.font if False else None
                label(c, note, bx + bw * 0.68, yy + hh * 0.5, 34, bw * 0.55, SOFT, a, bold=False)
    u = ramp(frac, 0.5, 0.95)
    if u > 0:
        py_ = by + 20 + u * (bh - 40)
        px_ = bx + bw * (0.42 if not P() else 0.9)
        c.save(); c.set_operator(cairo.OPERATOR_ADD); soft_blob(c, px_, py_, 30, WHITE, 0.8); c.restore()
        c.move_to(px_, by); c.line_to(px_, py_); c.set_source_rgba(1, 1, 1, 0.3); c.set_line_width(3); c.stroke()
    el.caption(c, x.seg["caption"], lt)


def scene_circuit(c, x):
    """Battery/socket, switch and a load in a loop. Switch closes, electrons flow, the load comes alive."""
    t, lt, frac = x.t, x.lt, x.frac
    bx, by, bw, bh = pc.stage_full()
    if P():
        x0, y0, x1, y1 = bx + 110, by + 80, bx + bw - 110, by + bh - 160
    else:
        x0, y0, x1, y1 = bx + bw * 0.18, by + 60, bx + bw * 0.82, by + bh - 80
    closed = frac > 0.3
    k = ramp(frac, 0.3, 0.33)
    loop = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    c.set_line_width(10); c.set_line_cap(cairo.LINE_CAP_ROUND)
    sw_x0, sw_x1 = lerp(x0, x1, 0.4), lerp(x0, x1, 0.6)
    c.move_to(sw_x1, y0); c.line_to(x1, y0); c.line_to(x1, y1); c.line_to(x0, y1); c.line_to(x0, y0); c.line_to(sw_x0, y0)
    c.set_source_rgba(*pc.COPPER, 1); c.stroke()
    ang = -0.5 * (1 - k)
    c.save(); c.translate(sw_x0, y0); c.rotate(ang); c.move_to(0, 0); c.line_to(sw_x1 - sw_x0, 0)
    c.set_source_rgba(*(GREEN if closed else RED), 1); c.stroke(); c.restore()
    for xx in (sw_x0, sw_x1):
        c.arc(xx, y0, 12, 0, 2 * math.pi); c.set_source_rgba(*WHITE, 1); c.fill()
    label(c, "SWITCH " + ("ON" if closed else "OFF"), (sw_x0 + sw_x1) / 2, y0 - 55, 32, 400, GREEN if closed else RED)
    x.once("click", "thump", 0.3)
    if closed:   # electrons along the loop
        per = sum(math.hypot(b[0] - a_[0], b[1] - a_[1]) for a_, b in zip(loop, loop[1:]))
        c.save(); c.set_operator(cairo.OPERATOR_ADD)
        for j in range(26):
            d = ((t * 0.12 + j / 26) % 1) * per
            for a_, b in zip(loop, loop[1:]):
                L = math.hypot(b[0] - a_[0], b[1] - a_[1])
                if d <= L:
                    soft_blob(c, lerp(a_[0], b[0], d / L), lerp(a_[1], b[1], d / L), 13, CYAN, 0.9 * k); break
                d -= L
        c.restore()
    src = x.seg.get("source", "battery")
    sx, sy = x0, (y0 + y1) / 2
    bs = 150 if not P() else 105
    el.card(c, sx - bs, sy - bs, 2 * bs, 2 * bs, 1.0, YELLOW)
    node_icon(c, src if kind_of(src) != "app" else "battery", sx, sy - bs / 6, bs * 1.33, t)
    label(c, x.seg.get("source_label", "POWER"), sx, sy + bs * 0.73, 36 if not P() else 28, bs * 1.85, WHITE)
    lx, ly = x1, (y0 + y1) / 2
    el.card(c, lx - bs, ly - bs, 2 * bs, 2 * bs, 1.0, GREEN if closed else None)
    load = x.seg.get("load", "bulb")
    if closed:
        node_icon(c, load, lx, ly - bs / 6, bs * 1.33, t)
    else:
        node_icon(c, load, lx, ly - bs / 6, bs * 1.33, 0, 0.35)
    label(c, x.seg.get("load_label", str(load).upper()), lx, ly + bs * 0.73, 36 if not P() else 28, bs * 1.85, WHITE)
    sub_line(c, x, x.seg.get("sub"))
    el.caption(c, x.seg["caption"], lt)


def scene_particles(c, x):
    """Molecules in boxes. mode heat: they speed up as it heats; states: solid / liquid / gas side by side;
    pressure: a piston squeezes them."""
    t, lt, frac = x.t, x.lt, x.frac
    mode = str(x.seg.get("mode", "heat")).lower()
    bx, by, bw, bh = pc.stage_full()
    rnd = random.Random(4)
    labels = x.seg.get("labels") or []

    def box_of(x0, y0, w, h, n, speed, order, a, col, top=None):
        rrect(c, x0, y0, w, h, 16); c.set_source_rgba(1, 1, 1, 0.06 * a); c.fill()
        rrect(c, x0, y0, w, h, 16); c.set_source_rgba(*col, 0.7 * a); c.set_line_width(4); c.stroke()
        top = y0 if top is None else top
        r = min(w, h) * 0.035 + 6
        cols_ = int(math.sqrt(n * w / max(h, 1))) or 1
        for i in range(n):
            gx = x0 + r * 2 + (i % cols_) * (w - r * 4) / max(1, cols_ - 1)
            gy = y0 + h - r * 2 - (i // cols_) * r * 2.3
            fx, fy = rnd.random(), rnd.random()
            ph1, ph2 = rnd.random() * 6, rnd.random() * 6
            px_ = x0 + r + (w - 2 * r) * ((fx + t * speed * 0.13 * (0.5 + ph1 / 6)) % 1)
            py_ = top + r + (y0 + h - top - 2 * r) * abs(((fy + t * speed * 0.11 * (0.5 + ph2 / 6)) % 2) - 1)
            jx = math.sin(t * 20 + ph1) * 3 * speed
            jy = math.cos(t * 23 + ph2) * 3 * speed
            xx = lerp(px_, gx + jx, order)
            yy = lerp(py_, gy + jy, order) if top == y0 else py_
            c.arc(xx, yy, r, 0, 2 * math.pi); c.set_source_rgba(*col, a); c.fill()
    if mode == "states":
        names = labels or ["SOLID", "LIQUID", "GAS"]
        n = 3
        if P():
            bwid, bhgt = bw, (bh - 120) / 3
        else:
            bwid, bhgt = (bw - 80) / 3, bh - 120
        for i in range(n):
            a = ramp(frac, 0.03 + i * 0.12, 0.09 + i * 0.12)
            if a <= 0:
                continue
            x.once(f"s{i}", "pop", 0.03 + i * 0.12)
            x0, y0 = (bx, by + i * (bhgt + 40)) if P() else (bx + i * (bwid + 40), by)
            order = [1.0, 0.0, 0.0][i]
            speed = [0.3, 1.0, 3.0][i]
            col = [CYAN, BLUE, (0.85, 0.9, 1.0)][i]
            if i == 1:   # liquid: settled at the bottom but moving
                box_of(x0, y0, bwid, bhgt, 24, speed, 0.0, a, col, top=y0 + bhgt * 0.45)
            else:
                box_of(x0, y0, bwid, bhgt, 24 if i == 0 else 14, speed, order, a, col)
            label(c, names[i] if i < len(names) else "", x0 + bwid / 2, y0 + bhgt + (28 if not P() else 0) - (0 if not P() else -20),
                  36, bwid, WHITE, a) if not P() else el.text_left(c, str(names[i] if i < len(names) else ""), x0 + 20, y0 + 50, 36, WHITE, a)
    elif mode == "pressure":
        squeeze = ease(ramp(frac, 0.2, 0.6))
        w, h = (bw * 0.5, bh - 60) if not P() else (bw * 0.8, bh - 200)
        x0, y0 = bx + (bw - w) / 2, by + 20
        top = y0 + squeeze * h * 0.55
        c.rectangle(x0 + 6, top - 30, w - 12, 30); c.set_source_rgba(*GREY, 1); c.fill()
        c.rectangle(x0 + w / 2 - 12, y0 - 200, 24, top - 30 - y0 + 200); c.fill()
        box_of(x0, y0, w, h, 30, 1.0 + 2.5 * squeeze, 0.0, 1.0, CYAN, top=top)
        g = el
        del g
        if squeeze > 0.1:
            label(c, x.seg.get("note", "SAME AIR, LESS SPACE = MORE PRESSURE"), W() / 2,
                  y0 + h + (40 if not P() else 70), 34, W() * 0.85, YELLOW, ramp(frac, 0.4, 0.5))
        x.once("press", "whoosh", 0.2)
    else:   # heat
        heat = ease(ramp(frac, 0.1, 0.8))
        w, h = (bw * 0.6, bh - 80) if not P() else (bw, bh - 300)
        x0, y0 = bx + (bw * 0.05 if not P() else 0), by + 20
        col = (lerp(0.35, 1.0, heat), lerp(0.7, 0.35, heat), lerp(1.0, 0.15, heat))
        box_of(x0, y0, w, h, 30, 0.4 + 4 * heat, 0.0, 1.0, col)
        tx = (bx + bw * 0.8) if not P() else bx + bw / 2
        temp_lo, temp_hi = x.seg.get("from", 20), x.seg.get("to", 100)
        try:
            tv = float(temp_lo) + (float(temp_hi) - float(temp_lo)) * heat
            ttxt = f"{tv:.0f}°C"
        except (TypeError, ValueError):
            ttxt = ""
        if not P():
            node_icon(c, "thermometer", tx, by + bh * 0.4, 260, t)
            label(c, ttxt, tx, by + bh * 0.4 + 190, 56, 300, col)
            label(c, labels[0] if labels else "HOTTER = FASTER", tx, by + bh * 0.4 + 260, 32, 420, SOFT, bold=False)
        else:
            label(c, ttxt + "   " + (labels[0] if labels else "HOTTER = FASTER"), tx, y0 + h + 70, 44, bw, col)
    el.caption(c, x.seg["caption"], lt)


def scene_gauge(c, x):
    """A dial whose needle sweeps to a value (speed, pressure, battery, sugar level...)."""
    t, lt, frac = x.t, x.lt, x.frac
    try:
        lo, hi = float(x.seg.get("min", 0)), float(x.seg.get("max", 100))
        val = float(x.seg.get("value", hi * 0.7))
    except (TypeError, ValueError):
        lo, hi, val = 0.0, 100.0, 70.0
    if hi <= lo:
        hi = lo + 1
    bx, by, bw, bh = pc.stage_full()
    cx_ = bx + bw / 2
    R = min(bw * 0.32, bh * 0.55) if not P() else bw * 0.45
    cy_ = by + bh * 0.62 if not P() else by + bh * 0.45
    a0, a1 = math.pi * 0.85, math.pi * 2.15
    for i in range(60):
        u0, u1 = i / 60, (i + 0.8) / 60
        col = (lerp(0.3, 1, u0), lerp(0.85, 0.3, u0), lerp(0.45, 0.25, u0))
        c.arc(cx_, cy_, R, lerp(a0, a1, u0), lerp(a0, a1, u1)); c.set_source_rgba(*col, 0.9); c.set_line_width(R * 0.12); c.stroke()
    for i in range(11):
        ang = lerp(a0, a1, i / 10)
        c.move_to(cx_ + R * 0.8 * math.cos(ang), cy_ + R * 0.8 * math.sin(ang))
        c.line_to(cx_ + R * 0.9 * math.cos(ang), cy_ + R * 0.9 * math.sin(ang))
        c.set_source_rgba(1, 1, 1, 0.7); c.set_line_width(4); c.stroke()
        if i % 5 == 0:
            v = lo + (hi - lo) * i / 10
            text_center(c, f"{v:g}", cx_ + R * 0.66 * math.cos(ang), cy_ + R * 0.66 * math.sin(ang), 30, SOFT)
    u = ease(ramp(frac, 0.1, 0.5)) * clamp((val - lo) / (hi - lo))
    u += 0.006 * math.sin(t * 30) * (u > 0)
    ang = lerp(a0, a1, u)
    c.move_to(cx_, cy_); c.line_to(cx_ + R * 0.85 * math.cos(ang), cy_ + R * 0.85 * math.sin(ang))
    c.set_source_rgba(*RED, 1); c.set_line_width(10); c.stroke()
    c.arc(cx_, cy_, 22, 0, 2 * math.pi); c.set_source_rgba(*WHITE, 1); c.fill()
    shown = lo + (hi - lo) * u
    s = f"{shown:,.0f}" if abs(hi - lo) >= 20 else f"{shown:.1f}"
    label(c, f"{s} {x.seg.get('unit', '')}".strip(), cx_, cy_ + R * 0.45, 70, R * 1.6, WHITE)
    label(c, x.seg.get("label", ""), cx_, cy_ + R * 0.45 + 75, 36, R * 1.8, ACCENT, bold=False)
    x.once("tick", "riser", 0.1)
    sub_line(c, x, x.seg.get("sub"))
    el.caption(c, x.seg["caption"], lt)


def scene_timeline(c, x):
    """2-6 dated points along a line that draws itself."""
    t, lt, frac = x.t, x.lt, x.frac
    pts = [p for p in (x.seg.get("points") or []) if isinstance(p, dict)][:6] or [{"year": "", "label": ""}]
    n = len(pts)
    bx, by, bw, bh = pc.stage_full()
    g = ease(ramp(frac, 0.02, 0.6))
    if P():
        lx, y0, y1 = bx + 120, by + 40, by + bh - 40
        c.move_to(lx, y0); c.line_to(lx, lerp(y0, y1, g))
    else:
        ly, x0, x1 = by + bh * 0.5, bx + 60, bx + bw - 60
        c.move_to(x0, ly); c.line_to(lerp(x0, x1, g), ly)
    c.set_source_rgba(*ACCENT, 0.9); c.set_line_width(8); c.stroke()
    for i, p in enumerate(pts):
        u = (i + 0.5) / n
        if g < u:
            continue
        a = min(1, pop((g - u) * x.dur * 0.6, 0.3))
        x.once(f"p{i}", "pop", (0.02 + u * 0.58))
        col = PALETTE[i % len(PALETTE)]
        if P():
            yy = lerp(y0, y1, u)
            c.arc(lx, yy, 18, 0, 2 * math.pi); c.set_source_rgba(*col, a); c.fill()
            el.text_left(c, str(p.get("year", "")), lx + 50, yy - 20, 44, col, a)
            el.text_left(c, str(p.get("label", ""))[:30], lx + 50, yy + 30, 32, WHITE, a, bold=False)
        else:
            xx = lerp(x0, x1, u)
            up = i % 2 == 0
            c.arc(xx, ly, 18, 0, 2 * math.pi); c.set_source_rgba(*col, a); c.fill()
            c.move_to(xx, ly + (-24 if up else 24)); c.line_to(xx, ly + (-90 if up else 90))
            c.set_source_rgba(*col, 0.6 * a); c.set_line_width(3); c.stroke()
            ty = ly + (-150 if up else 150)
            label(c, p.get("year", ""), xx, ty - 25, 50, bw / n * 1.6, col, a)
            label(c, p.get("label", ""), xx, ty + 30, 30, bw / n * 1.5, WHITE, a, bold=False)
    sub_line(c, x, x.seg.get("sub"))
    el.caption(c, x.seg["caption"], lt)


def scene_part(c, x):
    """One thing big on the left with an info card (any subject)."""
    t, lt, frac = x.t, x.lt, x.frac
    bx, by, bw, bh = pc.stage()
    s = min(bw, bh) * 0.62
    bob = 10 * math.sin(t * 2)
    c.save(); c.set_operator(cairo.OPERATOR_ADD); soft_blob(c, bx + bw / 2, by + bh / 2, s, ACCENT, 0.12); c.restore()
    z = 0.85 + 0.15 * ease(ramp(frac, 0, 0.2))
    node_icon(c, x.seg.get("node", "app"), bx + bw / 2, by + bh / 2 + bob, s * z, t)
    pc.info_panel(c, x, x.seg.get("title", ""), x.seg.get("facts") or [])
    el.caption(c, x.seg["caption"], lt)


def backdrop(c, t):
    """Dark studio background, faint moving grid and slow floating specks."""
    es.studio_bg(c)
    c.save(); c.set_line_width(1.5)
    off = (t * 15) % 90
    c.set_source_rgba(0.35, 0.55, 0.8, 0.04)
    for xx in range(-90, W() + 90, 90):
        c.move_to(xx + off, 0); c.line_to(xx + off, H())
    for yy in range(-90, H() + 90, 90):
        c.move_to(0, yy + off * 0.5); c.line_to(W(), yy + off * 0.5)
    c.stroke()
    rnd = random.Random(7)
    for _ in range(30):
        x0, y0 = rnd.uniform(0, W()), rnd.uniform(0, H())
        u = (t * rnd.uniform(0.01, 0.04) + rnd.random()) % 1
        c.arc(x0 + 30 * math.sin(t * 0.3 + x0), (y0 - u * H()) % H(), rnd.uniform(2, 5), 0, 2 * math.pi)
        c.set_source_rgba(0.6, 0.8, 1, 0.1 * math.sin(u * math.pi)); c.fill()
    c.restore()


SCENES = {"hook": scene_hook, "part": scene_part, "flow": pc.scene_flow, "cycle": scene_cycle,
          "compare": scene_compare, "wave": scene_wave, "orbit": scene_orbit, "gears": scene_gears,
          "forces": scene_forces, "layers": scene_layers, "circuit": scene_circuit, "particles": scene_particles,
          "gauge": scene_gauge, "timeline": scene_timeline, "bars": pc.scene_bars, "stat": pc.scene_stat,
          "tip": pc.scene_tip, "myth": pc.scene_myth, "steps": pc.scene_recap, "recap": pc.scene_recap,
          "binary": pc.scene_binary, "outro": pc.scene_outro}


def install():
    """Point pc.py's frame loop at this module's icons, backdrop and scenes."""
    pc.node_icon = node_icon
    pc.backdrop = backdrop
    pc.NODES = sorted(ALL | set(ALIASES))
    pc.SCENES.clear(); pc.SCENES.update(SCENES)


install()

if __name__ == "__main__":
    args = sys.argv[1:]
    only = None
    if "--short" in args:
        i = args.index("--short")
        only = args[i + 1].split(",")
        del args[i:i + 2]
        pc.set_portrait()
    if "--frames" in args:
        i = args.index("--frames")
        pc.stills(*args[:3], args[i + 1:], only)
    else:
        pc.render(*args[:3], only)
