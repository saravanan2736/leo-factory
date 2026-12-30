"""Printed pictures for props_power.py → tex/pow_*.png. Run with the main venv:
    "S:/Leo Factory/.venv/Scripts/python.exe" tex_power.py [names]"""
import math
import random
import sys
from pathlib import Path

import cairo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import typo as T  # noqa: E402

TAU = 2 * math.pi
ALL = {}


def pic(w, h, bg=None):
    def deco(fn):
        def run():
            s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h); c = cairo.Context(s)
            if bg:
                c.set_source_rgb(*bg); c.paint()
            fn(c, w, h); s.write_to_png(str(HERE / "tex" / f"pow_{fn.__name__}.png"))
        ALL[fn.__name__] = run
        return run
    return deco


@pic(640, 640, (0.93, 0.93, 0.91))
def gauge(c, w, h):
    c.translate(w / 2, h / 2)
    a = lambda v: math.radians(135 + 270 * v / 10)   # noqa: E731
    for v0, v1, col in ((0, 6, (0.10, 0.50, 0.20)), (6, 8, (0.85, 0.62, 0.05)), (8, 10, (0.75, 0.06, 0.05))):
        c.set_source_rgb(*col); c.set_line_width(20); c.arc(0, 0, 262, a(v0), a(v1)); c.stroke()
    c.set_source_rgb(0.05, 0.05, 0.06)
    for i in range(51):
        big = i % 5 == 0; an = a(i / 5)
        c.set_line_width(8 if big else 3.5)
        r0 = 200 if big else 222
        c.move_to(r0 * math.cos(an), r0 * math.sin(an)); c.line_to(248 * math.cos(an), 248 * math.sin(an)); c.stroke()
        if i % 10 == 0:
            T.draw(c, str(i // 5), 158 * math.cos(an), 158 * math.sin(an), 54, (0.05, 0.05, 0.06), style="bold")
    T.draw(c, "bar", 0, 118, 46, (0.05, 0.05, 0.06), style="bold")
    T.draw(c, "PRESSURE", 0, -84, 26, (0.25, 0.25, 0.27), style="text")


@pic(1800, 1080, (0.80, 0.81, 0.82))
def solar(c, w, h):
    """10 x 6 half-cut mono cells with cut corners, fine fingers and busbars."""
    rnd = random.Random(4); m = 14; cw = (w - 2 * m) / 10; ch = (h - 2 * m) / 6
    c.set_source_rgb(0.62, 0.66, 0.72); c.rectangle(0, 0, w, h); c.fill()
    for i in range(10):
        for j in range(6):
            x, y = m + i * cw + 2.6, m + j * ch + 2.6; a, b, k = cw - 5.2, ch - 5.2, 17
            c.move_to(x + k, y); c.line_to(x + a - k, y); c.line_to(x + a, y + k); c.line_to(x + a, y + b - k); c.line_to(x + a - k, y + b)
            c.line_to(x + k, y + b); c.line_to(x, y + b - k); c.line_to(x, y + k); c.close_path()
            v = rnd.uniform(0.9, 1.12)
            g = cairo.LinearGradient(x, y, x + a, y + b)
            g.add_color_stop_rgb(0, 0.055 * v, 0.095 * v, 0.215 * v); g.add_color_stop_rgb(1, 0.040 * v, 0.070 * v, 0.170 * v)
            c.set_source(g); c.fill_preserve(); c.save(); c.clip()
            c.set_source_rgba(0.55, 0.62, 0.75, 0.20); c.set_line_width(0.8)
            for q in range(1, 30):
                c.move_to(x, y + b * q / 30); c.line_to(x + a, y + b * q / 30); c.stroke()
            c.set_source_rgba(0.78, 0.82, 0.88, 0.85); c.set_line_width(2.4)
            for q in range(5):
                c.move_to(x + a * (q + 0.5) / 5, y); c.line_to(x + a * (q + 0.5) / 5, y + b); c.stroke()
            c.restore()


@pic(1600, 400, (0.86, 0.86, 0.85))
def led(c, w, h):
    for x in (400, 1200):
        T.draw(c, "9W", x, 130, 130, (0.10, 0.13, 0.20), style="title")
        T.draw(c, "LED  6500K  900 lm", x, 235, 40, (0.10, 0.13, 0.20), style="bold")
        T.draw(c, "220-240V ~ 50Hz   B22", x, 295, 32, (0.25, 0.27, 0.32), style="text")


@pic(500, 340, (0.62, 0.63, 0.64))
def plate(c, w, h):
    c.set_source_rgb(0.10, 0.10, 0.11); c.set_line_width(5); c.rectangle(14, 14, w - 28, h - 28); c.stroke()
    T.draw(c, "3~ MOTOR", w / 2, 56, 42, (0.08, 0.08, 0.09), style="title")
    for i, s in enumerate(("1.5 kW   2 HP", "415 V    3.4 A", "1430 rpm   50 Hz", "IP55   Cl. F")):
        c.set_line_width(2); c.move_to(14, 88 + i * 58); c.line_to(w - 14, 88 + i * 58); c.stroke()
        T.draw(c, s, w / 2, 118 + i * 58, 32, (0.08, 0.08, 0.09), style="bold")


@pic(640, 480, (0.88, 0.88, 0.86))
def danger(c, w, h):
    red = (0.72, 0.03, 0.03)
    c.set_source_rgb(*red); c.set_line_width(20); c.rectangle(16, 16, w - 32, h - 32); c.stroke()
    T.draw(c, "அபாயம்", w / 2, 78, 76, red, style="tamil"); T.draw(c, "11000 V", w / 2, 172, 84, red, style="title"); T.draw(c, "DANGER", w / 2, 420, 66, red, style="title")
    c.save(); c.translate(w / 2, 300); c.set_source_rgb(0.05, 0.05, 0.06)
    for s in (-1, 1):                                                       # crossed bones
        c.save(); c.rotate(s * 0.45); c.rectangle(-120, 26, 240, 15); c.fill()
        for x in (-120, 120):
            for y in (24, 43):
                c.arc(x, y, 13, 0, TAU); c.fill()
        c.restore()
    c.save(); c.scale(1, 0.95); c.arc(0, -18, 52, 0, TAU); c.fill(); c.restore(); c.rectangle(-28, 10, 56, 36); c.fill()
    c.set_source_rgb(0.88, 0.88, 0.86)
    for x in (-20, 20):
        c.arc(x, -14, 14, 0, TAU); c.fill()
    c.move_to(0, 2); c.line_to(-7, 16); c.line_to(7, 16); c.fill()
    for x in (-14, 0, 14):
        c.rectangle(x - 1.5, 26, 3, 20); c.fill()
    c.restore()


@pic(1024, 1024, (0.016, 0.016, 0.018))
def lens(c, w, h):
    """Text ring on the front of the lens."""
    c.translate(w / 2, h / 2)
    for s, a0, col in (("ASPH  ZOOM  24-70mm  1:2.8", -90, (0.85, 0.85, 0.83)), ("MULTI-COATED   Ø77", 90, (0.70, 0.70, 0.68))):
        size = 50; tot = sum(T.width(ch, size, "bold") + 5 if ch != " " else 20 for ch in s); a = math.radians(a0) - tot / 2 / 446
        for ch in s:
            adv = (T.width(ch, size, "bold") + 5 if ch != " " else 20) / 446; c.save(); c.rotate(a + adv / 2 + math.pi / 2); c.translate(0, -446)
            if ch != " ":
                T.draw(c, ch, 0, 0, size, col, style="bold")
            c.restore(); a += adv


@pic(900, 1270, (0.95, 0.95, 0.94))
def page(c, w, h):
    """A printed page: heading, photo, text lines and a chart."""
    ink = (0.10, 0.11, 0.14); T.draw(c, "Energy Report", 70, 95, 74, (0.05, 0.20, 0.42), style="title", align="left"); c.set_source_rgb(0.90, 0.45, 0.05); c.rectangle(70, 150, 200, 9); c.fill()
    g = cairo.LinearGradient(0, 200, 0, 560); g.add_color_stop_rgb(0, 0.16, 0.42, 0.72); g.add_color_stop_rgb(0.62, 0.95, 0.72, 0.42); g.add_color_stop_rgb(0.63, 0.12, 0.30, 0.14); g.add_color_stop_rgb(1, 0.05, 0.16, 0.06)
    c.save(); c.rectangle(70, 200, w - 140, 360); c.clip(); c.set_source(g); c.paint(); c.set_source_rgb(1, 0.93, 0.70); c.arc(600, 395, 46, 0, TAU); c.fill()
    for i, k in ((0, 0.20), (1, 0.13)):
        c.set_source_rgb(0.10 + k * 0.5, 0.22 + k * 0.4, 0.24 + k * 0.3); c.move_to(70, 430 + i * 30)
        for x in range(0, 800, 10):
            c.line_to(70 + x, 400 + i * 40 - 40 * math.sin(x * 0.011 + i * 2) - 20 * math.sin(x * 0.027 + i))
        c.line_to(w, 560); c.line_to(70, 560); c.fill()
    c.restore(); rnd = random.Random(2); c.set_source_rgb(*[q + 0.18 for q in ink])
    for i in range(9):
        x = 70
        while x < w - 130:
            q = rnd.uniform(24, 90); q = min(q, w - 70 - x); c.rectangle(x, 610 + i * 27, q, 9); c.fill(); x += q + 11
    for i, (v, col) in enumerate(((0.45, (0.05, 0.30, 0.60)), (0.62, (0.05, 0.30, 0.60)), (0.55, (0.05, 0.30, 0.60)), (0.80, (0.90, 0.45, 0.05)), (0.70, (0.05, 0.30, 0.60)), (0.95, (0.90, 0.45, 0.05)))):
        c.set_source_rgb(*col); c.rectangle(90 + i * 62, 1170 - 260 * v, 40, 260 * v); c.fill()
    c.set_source_rgb(*ink); c.rectangle(70, 1170, 400, 4); c.fill()
    a = -1.57
    for v, col in ((0.45, (0.05, 0.30, 0.60)), (0.30, (0.90, 0.45, 0.05)), (0.25, (0.20, 0.55, 0.30))):
        c.set_source_rgb(*col); c.move_to(680, 1035); c.arc(680, 1035, 125, a, a + v * TAU); c.fill(); a += v * TAU


@pic(700, 400, (0.02, 0.05, 0.09))
def panel(c, w, h):
    T.draw(c, "Ready", 40, 52, 44, (0.9, 0.95, 1), style="bold", align="left"); T.draw(c, "10:24", w - 40, 52, 40, (0.9, 0.95, 1), style="text", align="right")
    for i, (s, col) in enumerate((("Copy", (0.10, 0.45, 0.85)), ("Scan", (0.12, 0.62, 0.45)), ("Print", (0.90, 0.48, 0.10)))):
        x = 40 + i * 212; c.set_source_rgb(*col); c.new_sub_path()
        for cx, cy, a in ((x + 172, 120, -90), (x + 172, 332, 0), (x + 24, 332, 90), (x + 24, 120, 180)):
            c.arc(cx, cy, 24, math.radians(a), math.radians(a + 90))
        c.close_path(); c.fill(); c.set_source_rgb(1, 1, 1); c.set_line_width(9); c.rectangle(x + 66, 135, 64, 82); c.stroke(); c.rectangle(x + 80, 160, 36, 6); c.fill(); c.rectangle(x + 80, 182, 36, 6); c.fill()
        T.draw(c, s, x + 98, 296, 40, (1, 1, 1), style="bold")


PACKS = [("சோப்பு", "SOAP", (0.05, 0.42, 0.62), (0.95, 0.95, 0.92)), ("பிஸ்கட்", "BISCUIT", (0.86, 0.62, 0.08), (0.62, 0.05, 0.04)), ("தேயிலை", "TEA", (0.12, 0.38, 0.12), (0.97, 0.88, 0.40)),
         ("மசாலா", "MASALA", (0.70, 0.10, 0.04), (0.98, 0.86, 0.30)), ("சிப்ஸ்", "CHIPS", (0.93, 0.76, 0.05), (0.10, 0.35, 0.10)), ("காபி", "COFFEE", (0.25, 0.10, 0.05), (0.95, 0.80, 0.50)),
         ("உப்பு", "SALT", (0.90, 0.92, 0.95), (0.05, 0.22, 0.60)), ("ரவை", "RAVA", (0.90, 0.40, 0.06), (1.0, 0.97, 0.88)), ("பால்", "MILK", (0.92, 0.95, 0.97), (0.05, 0.45, 0.75)),
         ("மஞ்சள்", "TURMERIC", (0.93, 0.66, 0.04), (0.45, 0.06, 0.05)), ("ஷாம்பு", "SHAMPOO", (0.45, 0.10, 0.42), (0.98, 0.92, 0.97)), ("அரிசி", "RICE", (0.88, 0.86, 0.78), (0.10, 0.42, 0.18))]


@pic(1200, 1200)
def packs(c, w, h):
    """Invented grocery packets, 4 x 3."""
    for i, (ta, en, bg, fg) in enumerate(PACKS):
        c.save(); c.translate(i % 4 * 300, i // 4 * 400); c.rectangle(0, 0, 300, 400); c.clip(); c.set_source_rgb(*bg); c.paint()
        c.set_source_rgba(*fg, 0.92); c.arc(150, 150, 122, 0, TAU); c.fill(); c.set_source_rgba(*fg, 0.8); c.rectangle(0, 330, 300, 14); c.fill()
        T.draw(c, ta, 150, 140, 62, bg, style="tamil", maxw=215); T.draw(c, en, 150, 205, 30, bg, style="title", maxw=180)
        T.draw(c, "100 g" if i % 2 else "250 g", 150, 300, 34, fg, style="bold"); T.draw(c, "Rs 10" if i % 3 else "Rs 20", 230, 372, 28, fg, style="bold")
        g = cairo.LinearGradient(0, 0, 300, 0); g.add_color_stop_rgba(0, 0, 0, 0, 0.25); g.add_color_stop_rgba(0.12, 1, 1, 1, 0.10); g.add_color_stop_rgba(0.5, 0, 0, 0, 0); g.add_color_stop_rgba(1, 0, 0, 0, 0.25)
        c.set_source(g); c.paint(); c.restore()


@pic(2000, 420, (0.55, 0.035, 0.03))
def sign(c, w, h):
    g = cairo.LinearGradient(0, 0, 0, h); g.add_color_stop_rgb(0, 0.66, 0.05, 0.035); g.add_color_stop_rgb(1, 0.42, 0.02, 0.02); c.set_source(g); c.paint()
    c.set_source_rgb(0.95, 0.72, 0.12); c.set_line_width(12); c.rectangle(20, 20, w - 40, h - 40); c.stroke()
    T.draw(c, "முருகன் மளிகை கடை", w / 2, 165, 178, (1.0, 0.86, 0.16), style="tamil", maxw=1700); T.draw(c, "MURUGAN STORES", w / 2, 335, 74, (0.97, 0.96, 0.92), style="title")


@pic(420, 260, (0.92, 0.92, 0.88))
def board(c, w, h):
    T.draw(c, "டீ  காபி", w / 2, 70, 70, (0.62, 0.04, 0.03), style="tamil"); T.draw(c, "Rs 12", w / 2, 175, 84, (0.05, 0.16, 0.45), style="title")


def fire_sim(out, RZ=208, N=252):
    """A small 3D fluid simulation of burning gas (about 6 minutes): hot gas rises, whirls and cools; one file per frame."""
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import scipy.fft as sf
    from scipy.ndimage import gaussian_filter, map_coordinates
    os.makedirs(out, exist_ok=True)
    RX, RY = int(RZ * .64) // 8 * 8, int(RZ * .40) // 8 * 8; W = 12; ex = ThreadPoolExecutor(W)
    Z,Y,X=np.meshgrid(np.arange(RZ,dtype=np.float32),np.arange(RY,dtype=np.float32),np.arange(RX,dtype=np.float32),indexing='ij')
    u=np.zeros((3,RZ,RY,RX),np.float32); T=np.zeros((RZ,RY,RX),np.float32); C=T.copy()   # u = (z,y,x) in cells/step
    kz,ky,kx=np.meshgrid(sf.fftfreq(RZ),sf.fftfreq(RY),sf.rfftfreq(RX),indexing='ij'); k2=(kz**2+ky**2+kx**2); k2[0,0,0]=1
    k=RZ/160; rng=np.random.default_rng(3)
    def samp(fs,co):
        """trilinear sampling of several fields at co, in threads"""
        sl=[slice(i*RZ//W,(i+1)*RZ//W) for i in range(W)]
        def job(a): i,q=a; return map_coordinates(fs[i],[c[q] for c in co],order=1,mode='nearest',prefilter=False)
        r=list(ex.map(job,[(i,q) for i in range(len(fs)) for q in sl])); return [np.concatenate(r[i*W:(i+1)*W]) for i in range(len(fs))]
    def advect(fs):
        back=[Z-u[0],Y-u[1],X-u[2]]; a=samp(fs,back)                          # MacCormack: predictor, back again, limited correction
        fw=[Z+u[0],Y+u[1],X+u[2]]; b=samp(a,fw); r=[]
        for f,p,q in zip(fs,a,b):
            c=p+0.5*(f-q); m=0.12*np.abs(p)+0.02; r.append(np.clip(c,p-m,p+m))
        return r
    def project(u,div=None):
        F=[sf.rfftn(c,workers=W) for c in u]; d=(kz*F[0]+ky*F[1]+kx*F[2])*2j*np.pi
        if div is not None: d-=sf.rfftn(div,workers=W)
        p=d/(-(2*np.pi)**2*k2)
        return np.stack([sf.irfftn(f-2j*np.pi*q*p,s=(RZ,RY,RX),workers=W) for f,q in zip(F,(kz,ky,kx))]).astype(np.float32)
    grad=lambda f,a: 0.5*(np.roll(f,-1,a)-np.roll(f,1,a))
    edge=np.minimum.reduce([X,RX-1-X,Y,RY-1-Y])/(6*k); edge=np.clip(edge,0,1); edge*=np.clip((RZ-1-Z)/(14*k),0,1); edge*=np.clip((Z+1)/(3*k),0,1)
    bk=0.85; beds=[(a*bk,b*bk,c*bk) for a,b,c in ((0,0,.110),(-.125,.01,.070),(.120,-.015,.078),(.035,.070,.07),(-.045,-.065,.075))]
    h0=slice(int(3*k),int(9*k)); g=0.145*k; cool=0.041; vort=0.08; t0=time.time()
    for f in range(N):
        src=np.zeros(X[h0].shape,np.float32)
        for i,(bx,by,r) in enumerate(beds):
            w=0.72+0.28*math.sin(f*0.16*(1+.17*i)+i*2.1)*math.sin(f*0.061*(1+.3*i)+i)
            d=np.hypot(X[h0]-RX/2-(bx+.016*math.sin(f*.10+i*3))*RZ,Y[h0]-RY/2-(by+.012*math.cos(f*.09+i*2))*RZ)/(r*RZ*(0.75+0.25*w)*np.sqrt(np.clip(1-((Z[h0]-3*k)/(7*k))**2,0.05,1))); src=np.maximum(src,np.clip((1-d)*2.5,0,1)*w)
        if f%3==0: nz=gaussian_filter(rng.standard_normal((RY,RX)),4*k,mode='wrap'); nz=np.clip(0.75+0.5*nz/nz.std(),0.15,1.2)
        T[h0]=np.maximum(T[h0],np.clip(src*nz,0,1.15))
        lap=1.0
        T=np.maximum(0,T-cool*(0.55+0.9*np.clip(T,0,1)*0)/k**0.5)
        C=C*0.965+0.10*np.clip(T,0,1)
        u[0]+=g*np.clip(T*1.0+C*0.25,0,1.6)
        w0=grad(u[2],1)-grad(u[1],2); w1=grad(u[0],2)-grad(u[2],0); w2=grad(u[1],0)-grad(u[0],1)   # vorticity (z,y,x order)
        wz,wy,wx=grad(u[2],1)*-1+grad(u[1],2),grad(u[0],2)*-1+grad(u[2],0),grad(u[1],0)*-1+grad(u[0],1)
        wz,wy,wx=-wz,-wy,-wx
        m=np.sqrt(wz*wz+wy*wy+wx*wx); ez,ey,exx=grad(m,0),grad(m,1),grad(m,2); n=np.sqrt(ez*ez+ey*ey+exx*exx)+1e-4; ez/=n;ey/=n;exx/=n
        u[2]+=vort*(ey*wz-ez*wy)*-1; u[1]+=vort*(ez*wx-exx*wz)*-1; u[0]+=vort*(exx*wy-ey*wx)*-1
        u*=edge*0.996
        u=project(u,0.06*np.clip(T,0,1)*(T>.5))
        r=advect([T,C,u[0],u[1],u[2]]); T,C=np.clip(r[0],0,1.3),np.maximum(r[1],0); u=np.stack(r[2:])
        if f>=129: np.savez(f"{out}/{f:03d}.npz",f=T.astype(np.float16))
        if f%20==0: print(f,'umax',np.abs(u).max().round(2),'h',(T>.1).any((1,2)).nonzero()[0].max(),round(time.time()-t0,1),flush=True)


def fire(folder):
    """The simulated frames as one big sheet of 96 pictures that loops: tex/pow_fire.jpg (12 across, 8 down)."""
    import glob
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter, zoom
    fs = sorted(glob.glob(folder + "/*.npz")); CW, CH, N, X = 400, 600, 96, 24
    rnd = random.Random(9)
    sp = [(rnd.random(), rnd.uniform(-60, 60), rnd.uniform(150, 420), rnd.uniform(-70, 70), rnd.uniform(6, 22), rnd.uniform(0, 6), rnd.choice((1, 1, 2)), rnd.uniform(0.9, 1.9)) for _ in range(34)]

    def light(i):
        t = np.load(fs[i])["f"].astype(np.float32); t = zoom(t[:, ::1, :], (CH / t.shape[0], 1, CW / t.shape[2]), order=3)
        s = lambda a, b: np.clip((t - a) / (b - a), 0, 1)   # noqa: E731
        e = s(0.02, .35) * (1 - 0.55 * s(.7, 1.1)); d = t.shape[1] * 0.19
        return np.stack([(e * s(0, .25)).sum(1) / d * 2.6, (e * s(.12, .80) ** 1.35).sum(1) / d * 1.35, (e * s(.5, 1.1) ** 2).sum(1) / d * .42], -1)[::-1]

    def frame(i):
        l_ = light(i)
        if i < X:
            w = (i + 0.5) / X; w = w * w * (3 - 2 * w); l_ = l_ * w + light(N + i) * (1 - w)
        y = np.arange(CH)[:, None, None]; x = np.arange(CW)[None, :, None]
        l_ = l_ * np.clip((CH - 8 - y) / 46, 0, 1) ** 1.2 * np.clip(y / 40, 0, 1) * np.clip(np.minimum(x, CW - 1 - x) / 24, 0, 1)
        l_ = (l_ + gaussian_filter(l_, (16, 16, 0)) * 0.16) * np.clip((CH - 4 - y) / 26, 0, 1) ** 1.5
        im = np.zeros((CH, CW), np.float32)
        for p0, x0, h, dx, wob, ph, k, r in sp:                             # glowing sparks
            for j in range(5):
                q = (p0 + k * (i + j * 0.18) / N) % 1.0; yy = CH - 60 - (h + 80) * q ** 0.8; xx = CW / 2 + x0 + dx * q + wob * math.sin(ph + 7 * q); b = min(1, q * 9) * (1 - q) ** 0.8
                x1, y1 = int(xx), int(yy)
                if 6 < x1 < CW - 6 and 6 < y1 < CH - 6:
                    gy, gx = np.mgrid[y1 - 4:y1 + 5, x1 - 4:x1 + 5]; im[y1 - 4:y1 + 5, x1 - 4:x1 + 5] += 0.55 * b * np.exp(-((gx - xx) ** 2 + (gy - yy) ** 2) / (0.5 * r * r))
        l_ = l_ + im[..., None] * np.array((3.0, 0.95, 0.13))
        return (255 * (1 - np.exp(-l_)) ** (1 / 2.0)).clip(0, 255).astype(np.uint8)
    sheet = np.zeros((CH * 8, CW * 12, 3), np.uint8)
    with ThreadPoolExecutor(8) as ex:
        for i, p in enumerate(ex.map(frame, range(N))):
            sheet[i // 12 * CH:(i // 12 + 1) * CH, i % 12 * CW:(i % 12 + 1) * CW] = p
    Image.fromarray(sheet).save(HERE / "tex" / "pow_fire.jpg", quality=88)


if __name__ == "__main__":
    if sys.argv[1:2] == ["fire"]:                                           # python tex_power.py fire <work folder>
        import glob
        if not glob.glob(sys.argv[2] + "/*.npz"):
            fire_sim(sys.argv[2])
        fire(sys.argv[2]); sys.exit()
    for n in sys.argv[1:] or ALL:
        ALL[n]()
