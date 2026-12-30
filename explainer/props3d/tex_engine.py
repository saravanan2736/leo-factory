"""Draws the printed picture for props_engine.py: tex/engine_oil.png (label of the oil bottle). Run with the main venv."""
import math
import os
import sys

import cairo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import typo as T  # noqa: E402

GOLD, PALE = (0.93, 0.66, 0.20), (1.0, 0.88, 0.58)


def oil():
    w, h = 760, 1120
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h); c = cairo.Context(s)
    r = 60
    for x, y, a in ((w - r, r, -90), (w - r, h - r, 0), (r, h - r, 90), (r, r, 180)):
        c.arc(x, y, r, math.radians(a), math.radians(a + 90))
    c.close_path(); c.clip()
    g = cairo.LinearGradient(0, 0, 0, h); g.add_color_stop_rgb(0, 0.045, 0.047, 0.055); g.add_color_stop_rgb(1, 0.010, 0.011, 0.014)
    c.set_source(g); c.paint()
    # golden sweep across the lower part
    for k, (dy, col) in enumerate(((0, (0.55, 0.30, 0.04)), (26, GOLD), (60, (0.42, 0.035, 0.03)))):
        c.move_to(0, 800 + dy); c.curve_to(240, 940 + dy, 520, 820 + dy, w, 640 + dy); c.line_to(w, h); c.line_to(0, h); c.close_path()
        c.set_source_rgb(*col); c.fill()
    # oil drop
    c.save(); c.translate(w / 2, 212); c.scale(1.02, 1.02)
    c.move_to(0, -150); c.curve_to(40, -70, 92, -20, 92, 40); c.arc(0, 40, 92, 0, math.pi); c.curve_to(-92, -20, -40, -70, 0, -150); c.close_path()
    g = cairo.LinearGradient(-90, -120, 90, 130); g.add_color_stop_rgb(0, *PALE); g.add_color_stop_rgb(0.5, *GOLD); g.add_color_stop_rgb(1, 0.62, 0.32, 0.03)
    c.set_source(g); c.fill()
    c.arc(0, 40, 62, math.radians(100), math.radians(170)); c.set_line_width(13); c.set_line_cap(cairo.LINE_CAP_ROUND); c.set_source_rgba(1, 1, 1, 0.75); c.stroke()
    c.restore()
    T.draw(c, "ENGINE OIL", w / 2, 430, 118, (0.97, 0.97, 0.97), maxw=w - 90)
    T.draw(c, "10W-30", w / 2, 590, 190, PALE, maxw=w - 110, grad=GOLD)
    T.draw(c, "4T  MOTORCYCLE", w / 2, 722, 62, (0.90, 0.90, 0.92), style="bold", maxw=w - 160)
    T.draw(c, "SEMI SYNTHETIC", w / 2, 960, 60, (1, 1, 1), style="bold", maxw=w - 160)
    T.draw(c, "1 L", w - 110, 1050, 64, (1, 1, 1), style="bold")
    s.write_to_png(os.path.join(HERE, "tex", "engine_oil.png"))


oil()
