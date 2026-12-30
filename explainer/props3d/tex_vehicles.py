"""Draws the printed pictures of the vehicles (tex/veh_*.png). Run with the main venv:
    "S:/Leo Factory/.venv/Scripts/python.exe" tex_vehicles.py [name ...]"""
import math
import os
import sys

import cairo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
TEX = os.path.join(HERE, "tex") + os.sep
import typo  # noqa: E402

DRAWS = {}


def pic(name, w, h):
    def deco(fn):
        def run():
            s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h); c = cairo.Context(s)
            fn(c, w, h); s.write_to_png(TEX + "veh_" + name + ".png")
        DRAWS[name] = run
        return fn
    return deco


def rr(c, x, y, w, h, r):
    c.new_sub_path()
    for cx, cy, a in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)):
        c.arc(cx, cy, r, math.radians(a), math.radians(a + 90))
    c.close_path()


@pic("ev", 640, 480)
def ev(c, w, h):
    """Screen of the car charger: battery filling, 78 %."""
    c.set_source_rgb(.015, .03, .045); c.paint()
    c.set_source_rgb(.10, .85, .45); rr(c, 60, 160, 440, 170, 28); c.set_line_width(12); c.stroke(); rr(c, 512, 210, 26, 70, 8); c.fill()
    for i in range(5):
        c.set_source_rgba(.10, .85, .45, 1 if i < 4 else .22); rr(c, 82 + i * 81, 182, 70, 126, 10); c.fill()
    typo.draw(c, "CHARGING", w / 2, 85, 66, (.92, .96, .98)); typo.draw(c, "78%", 60, 400, 92, (.92, .96, .98), align="left"); typo.draw(c, "7.4 kW", 580, 402, 62, (.45, .80, .95), align="right")


def led_board(c, w, h, parts, rgb=(1.0, .55, .06), dot=8):
    """Text shown by rows of small lamps: draw it small, then every pixel becomes a round dot."""
    import numpy as np
    gw, gh = w // dot, h // dot; k = 6
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, gw * k, gh * k); q = cairo.Context(s); q.set_source_rgb(0, 0, 0); q.paint()
    for text, x, size, al in parts:
        typo.draw(q, text, x * gw * k, gh * k * .5, size * gh * k, (1, 1, 1), align=al)
    s.flush(); a = np.ndarray((gh * k, s.get_stride() // 4, 4), np.uint8, s.get_data())[:, :gw * k, 1].reshape(gh, k, gw, k).mean((1, 3)) / 255
    c.set_source_rgb(.012, .012, .014); c.paint()
    for y in range(gh):
        for x in range(gw):
            v = min(1.0, a[y, x] * 1.35); c.set_source_rgb(*[.035 + p * v for p in rgb]); c.arc((x + .5) * dot, (y + .5) * dot, dot * .40, 0, 7); c.fill()


@pic("bus_led", 1536, 208)
def bus_led(c, w, h):
    led_board(c, w, h, [("27B", .02, .74, "left"), ("கோயம்பேடு", .63, .62, "center")])


@pic("bus_led_side", 768, 160)
def bus_led_side(c, w, h):
    led_board(c, w, h, [("27B கோயம்பேடு", .5, .44, "center")])


@pic("bus_side", 1600, 160)
def bus_side(c, w, h):
    typo.draw(c, "நகரப் பேருந்து", w * .30, h * .5, 100, (.93, .91, .84)); typo.draw(c, "CITY BUS", w * .80, h * .5, 92, (.93, .91, .84))


def flower(c, x, y, r, petals=8, a=(.85, .10, .16), b=(.98, .80, .10)):
    for k in range(petals):
        c.save(); c.translate(x, y); c.rotate(math.tau * k / petals); c.scale(1, .46); c.arc(r * .58, 0, r * .42, 0, 7); c.restore(); c.set_source_rgb(*a); c.fill()
        c.save(); c.translate(x, y); c.rotate(math.tau * k / petals); c.scale(1, .30); c.arc(r * .50, 0, r * .24, 0, 7); c.restore(); c.set_source_rgb(min(1, a[0] * 1.2 + .1), a[1] + .25, a[2] + .2); c.fill()
    c.arc(x, y, r * .24, 0, 7); c.set_source_rgb(*b); c.fill()


def noise(w, h, cell, seed, octaves=4):
    """Soft random field 0..1 of the picture's size; cell = size of the biggest blobs in pixels (x, y)."""
    import numpy as np
    from PIL import Image
    rnd = np.random.default_rng(seed); a = np.zeros((h, w), np.float32); amp = 1.0; tot = 0.0
    cx, cy = cell if isinstance(cell, tuple) else (cell, cell)
    for _ in range(octaves):
        n = rnd.random((max(2, int(h / cy) + 2), max(2, int(w / cx) + 2))).astype(np.float32)
        a += amp * np.asarray(Image.fromarray(n, "F").resize((w, h), Image.BICUBIC)); tot += amp; amp *= .55; cx = max(1, cx / 2); cy = max(1, cy / 2)
    a /= tot; lo, hi = np.percentile(a, (1, 99)); return np.clip((a - lo) / (hi - lo), 0, 1)


def weathered(c, seed=1, dust=.55, fade=.35, chips=.988, strokes=.16, undercoat=(.16, .11, .08), low=1.0, spare=0):
    """Turns a clean painted picture into old sign painting: hand-wobbled edges, brush strokes, sun fading, chips, scratches, dust
    that gets thicker towards the bottom."""
    import numpy as np
    from PIL import Image
    s = c.get_target(); s.flush(); w, h = s.get_width(), s.get_height()
    buf = np.ndarray((h, s.get_stride() // 4, 4), np.uint8, s.get_data())[:, :w]
    a = buf[..., 2::-1].astype(np.float32) / 255
    yy, xx = np.mgrid[0:h, 0:w]                                       # the painter's hand is not a ruler
    dx = ((noise(w, h, 60, seed + 1, 3) - .5) * 9).astype(int); dy = ((noise(w, h, 60, seed + 2, 3) - .5) * 9).astype(int)
    a = a[np.clip(yy + dy, 0, h - 1), np.clip(xx + dx, 0, w - 1)]
    st = noise(w, h, (260, 7), seed + 3, 3) * .6 + noise(w, h, (9, 200), seed + 4, 3) * .4      # brush marks
    a *= (1 + (st - .5) * 2 * strokes)[..., None]
    big = noise(w, h, 300, seed + 5, 5); grey = a.mean(2, keepdims=True)
    a = a + ((grey * .7 + .20) - a) * (fade * (.35 + .65 * big))[..., None]                        # bleached by the sun
    fine = noise(w, h, 26, seed + 6, 5); q = np.quantile(fine * .85 + big * .15, chips); ch = np.clip((fine * .85 + big * .15 - q) * 45, 0, 1) * (yy > spare)          # no chips in the lettering
    a += (np.array(undercoat) - a) * ch[..., None]
    rnd = np.random.default_rng(seed); sc = np.zeros((h, w), np.float32)
    for _ in range(int(w / 30)):
        x, y, n, k = rnd.integers(w), rnd.integers(h), int(rnd.integers(20, 160)), rnd.uniform(-.25, .25)
        for i in range(n):
            X, Y = x + i, int(y + k * i)
            if 0 <= X < w and 0 <= Y < h:
                sc[Y, X] = .5
    a += (np.array((.62, .55, .45)) - a) * sc[..., None]
    d = (.18 + .82 * (yy / h) ** 2.2 * low) * (.35 + .9 * noise(w, h, (90, 220), seed + 7, 5)) * dust
    a += (np.array((.44, .36, .27)) - a) * np.clip(d, 0, .85)[..., None]
    buf[..., 2::-1] = (np.clip(a, 0, 1) * 255).astype(np.uint8); s.mark_dirty()


def leaf(c, x, y, r, a, rgb=(.05, .38, .14)):
    c.save(); c.translate(x, y); c.rotate(a); c.move_to(0, 0); c.curve_to(r * .4, -r * .4, r * .8, -r * .3, r, 0); c.curve_to(r * .8, r * .3, r * .4, r * .4, 0, 0); c.restore(); c.set_source_rgb(*rgb); c.fill()


def panel(c, x, y, w, h, bg, kind):
    c.set_source_rgb(*bg); c.rectangle(x, y, w, h); c.fill()
    c.set_line_width(7); c.set_source_rgb(.96, .78, .12); rr(c, x + 14, y + 14, w - 28, h - 28, 26); c.stroke(); c.set_line_width(3); c.set_source_rgb(.95, .94, .88); rr(c, x + 25, y + 25, w - 50, h - 50, 20); c.stroke()
    X, Y = x + w / 2, y + h / 2; r = min(w, h) * .30
    if kind == 0:
        for a in (.5, 2.64, 3.64, 5.78):
            leaf(c, X, Y, r * 1.45, a)
        flower(c, X, Y, r)
    elif kind == 1:       # diamond
        for q, col in ((1.25, (.96, .78, .12)), (1.05, (.75, .06, .08)), (.72, (.95, .94, .88)), (.48, (.05, .20, .55))):
            c.move_to(X, Y - r * q * 1.2); c.line_to(X + r * q, Y); c.line_to(X, Y + r * q * 1.2); c.line_to(X - r * q, Y); c.close_path(); c.set_source_rgb(*col); c.fill()
    else:                 # lotus
        for a in (-1.15, 1.15, -.75, .75, -.38, .38, 0):
            c.save(); c.translate(X, Y + r * .6); c.rotate(a); c.move_to(0, 0); c.curve_to(-r * .42, -r * .5, -r * .25, -r * 1.1, 0, -r * 1.45); c.curve_to(r * .25, -r * 1.1, r * .42, -r * .5, 0, 0); c.restore()
            c.set_source_rgb(.92, .36 + .18 * (1 - abs(a)), .52); c.fill_preserve(); c.set_line_width(3); c.set_source_rgb(.60, .05, .22); c.stroke()


@pic("truck_side", 2400, 560)
def truck_side(c, w, h):
    n = 6; pw = w / n; bgs = [(.62, .10, .06), (.06, .22, .42), (.62, .10, .06), (.05, .30, .20), (.62, .10, .06), (.06, .22, .42)]
    for k in range(n):
        panel(c, k * pw, 124, pw, h - 124, bgs[k], (0, 1, 2, 0, 1, 2)[k])
    c.set_source_rgb(.93, .70, .08); c.rectangle(0, 0, w, 124); c.fill(); c.set_source_rgb(.60, .05, .05); c.set_line_width(6); c.move_to(0, 9); c.line_to(w, 9); c.move_to(0, 115); c.line_to(w, 115); c.stroke()
    for x, text, size, col in ((.165, "அன்பே சிவம்", 76, (.55, .04, .05)), (.555, "நன்றி! மீண்டும் வருக", 72, (.03, .12, .42)), (.895, "16 TONNES", 58, (.55, .04, .05))):
        typo.draw(c, text, x * w, 66, size, col)
    for x in (.335, .775):
        flower(c, x * w, 62, 44)
    weathered(c, 5, spare=124)


@pic("truck_visor", 1200, 190)
def truck_visor(c, w, h):
    c.set_source_rgb(.90, .66, .06); c.paint(); c.set_source_rgb(.60, .05, .05); c.set_line_width(12); rr(c, 14, 14, w - 28, h - 28, 30); c.stroke()
    typo.draw(c, "GOODS CARRIER", w / 2, h * .52, 92, (.58, .04, .05), maxw=w - 370); flower(c, 86, h / 2, 56); flower(c, w - 86, h / 2, 56)
    weathered(c, 23, dust=.35, chips=.996, low=.4, spare=h)


@pic("auto_band", 1200, 130)
def auto_band(c, w, h):
    c.set_source_rgb(.012, .16, .05); c.paint(); typo.draw(c, "அன்னை துணை", w / 2, h * .52, 84, (.97, .80, .10)); flower(c, 110, h / 2, 46); flower(c, w - 110, h / 2, 46)


SEG = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}


def seven(c, text, x, y, h, on=(.03, .05, .04), off=.035):
    """Seven segment figures of a liquid crystal display, right edge at x."""
    w = h * .52; t = h * .115; adv = w + h * .25
    n = sum(ch != "." for ch in text); px = x - n * adv - h * .06; k = 0
    for ch in text:
        if ch == ".":
            c.set_source_rgba(*on, 1); c.rectangle(px + k * adv - h * .135, y + h - t * .6, t * 1.1, t * 1.1); c.fill(); continue
        X = px + k * adv + h * .05; k += 1; hh = h / 2
        for sname, (x0, y0, ln, vert) in dict(a=(0, 0, w, 0), g=(0, hh, w, 0), d=(0, h, w, 0), f=(0, 0, hh, 1), b=(w, 0, hh, 1), e=(0, hh, hh, 1), c=(w, hh, hh, 1)).items():
            g = t * .30; P = [(g, 0), (g + t / 2, -t / 2), (ln - g - t / 2, -t / 2), (ln - g, 0), (ln - g - t / 2, t / 2), (g + t / 2, t / 2)]
            P = [(x0 + (q if vert else p), y0 + (p if vert else q)) for p, q in P]
            for i, (p, q) in enumerate(P):
                (c.line_to if i else c.move_to)(X + p + .08 * (h - q), y + q)
            c.close_path()
            c.set_source_rgba(*on, 1 if sname in SEG[ch] else off); c.fill()


@pic("fuel_face", 1100, 640)
def fuel_face(c, w, h):
    """Display of a petrol pump: amount, litres, rate."""
    c.set_source_rgb(.018, .022, .03); c.paint()
    for y, lab, tam, val, hh in ((40, "RUPEES", "தொகை", "500.00", 128), (240, "LITRES", "லிட்டர்", "4.93", 128), (440, "RATE / L", "விலை", "101.40", 100)):
        g = cairo.LinearGradient(0, y, 0, y + hh + 40); g.add_color_stop_rgb(0, .62, .72, .60); g.add_color_stop_rgb(1, .74, .82, .70); c.set_source(g); rr(c, 400, y, 650, hh + 40, 14); c.fill()
        seven(c, val, 1020, y + 20, hh); typo.draw(c, tam, 45, y + hh * .36, 54, (.95, .95, .92), align="left"); typo.draw(c, lab, 45, y + hh * .92, 44, (.62, .70, .80), align="left", style="bold")


@pic("fuel_top", 1100, 200)
def fuel_top(c, w, h):
    g = cairo.LinearGradient(0, 0, 0, h); g.add_color_stop_rgb(0, .90, .30, .03); g.add_color_stop_rgb(1, .78, .16, .02); c.set_source(g); c.paint()
    typo.draw(c, "பெட்ரோல்", w * .28, h * .5, 92, (1, .97, .92)); typo.draw(c, "PETROL", w * .74, h * .5, 92, (1, .97, .92))


@pic("fuel_door", 900, 900)
def fuel_door(c, w, h):
    typo.draw(c, "புகைபிடிக்காதீர்", w / 2, 90, 62, (.70, .05, .04)); typo.draw(c, "NO SMOKING", w / 2, 170, 56, (.70, .05, .04))
    x, y, r = w / 2, 430, 170; c.set_source_rgb(.97, .97, .95); c.arc(x, y, r, 0, 7); c.fill(); c.set_source_rgb(.05, .05, .06); c.rectangle(x - 105, y - 16, 150, 34); c.fill(); c.set_source_rgb(.85, .35, .05); c.rectangle(x + 50, y - 16, 22, 34); c.fill()
    c.set_line_width(12); c.set_source_rgb(.45, .45, .47); c.move_to(x + 78, y - 30); c.curve_to(x + 50, y - 70, x + 105, y - 80, x + 78, y - 115); c.stroke()
    c.set_source_rgb(.78, .04, .04); c.set_line_width(34); c.arc(x, y, r, 0, 7); c.stroke(); c.move_to(x - r * .7, y - r * .7); c.line_to(x + r * .7, y + r * .7); c.stroke()
    typo.draw(c, "SWITCH OFF ENGINE", w / 2, 690, 50, (.10, .14, .25))


if __name__ == "__main__":
    for n in sys.argv[1:] or DRAWS:
        DRAWS[n](); print(n)
