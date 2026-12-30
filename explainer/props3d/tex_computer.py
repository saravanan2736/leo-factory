"""Pictures printed on the computer parts (props_pc.py): circuit boards, silicon dies, labels, laser marks.

    "S:/Leo Factory/.venv/Scripts/python.exe" tex_computer.py [names]

Every board gives two files: tex/pc_<name>.png (colour) and tex/pc_<name>_d.png (red = bare metal, green = height, blue = roughness).
Positions are in millimetres from the top left corner, y down; props_pc.py reads the same layout lists (no cairo needed for that).
"""
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "tex", "pc_")
TAU = 2 * math.pi

# ------------------------------------------------------------------ layouts shared with the 3D models (mm, y down)
RAM = dict(w=133.35, h=31.25, chips=[(14.6 + 11.6 * i + (17 if i > 3 else 0), 11.5) for i in range(8)], cw=9.0, ch=11.0, pmic=(66.7, 9.5))
SSD = dict(w=80.0, h=22.0, ctrl=(17.5, 11, 13, 13), dram=(31.5, 11, 9.0, 13.5), nand=[(46.5, 11, 14, 18), (63.5, 11, 14, 18)])
BOARD = dict(w=244.0, h=305.0, socket=(112, 78), dimm=[168, 177.5, 187, 196.5], pcie=[(48, 178, 89), (48, 199, 25), (48, 241, 89), (48, 262, 25)],
             chipset=(190, 226), battery=(156, 200), bios=(158, 284), audio=(20, 246))
BIOS = dict(w=19.0, h=15.5, chip=(8.4, 7.6), pins=(17.0, 3.6), smd=[(1.5, 4.2, 1), (2.6, 1.5, 0), (14.4, 3.4, 1), (14.4, 7.0, 1), (14.4, 10.6, 1), (2.6, 13.4, 0), (5.8, 13.4, 0), (9.0, 13.4, 0), (12.2, 13.4, 0)])


def rng(seed):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ circuit boards
class Pcb:
    def __init__(self, w, h, ppm, seed=1):
        import cairo
        self.cairo, self.w, self.h, self.k = cairo, w, h, ppm
        self.W, self.H = int(round(w * ppm)), int(round(h * ppm))
        self.surf, self.ctx = {}, {}
        for n in ("gap", "cu", "silk", "pad", "tin", "hole", "clear"):
            s = cairo.ImageSurface(cairo.FORMAT_A8, self.W, self.H); c = cairo.Context(s); c.scale(ppm, ppm)
            c.set_line_cap(cairo.LINE_CAP_ROUND); c.set_line_join(cairo.LINE_JOIN_ROUND)
            self.surf[n], self.ctx[n] = s, c
        self.g = 0.2                                               # occupancy grid, mm
        self.occ = np.zeros((int(h / self.g) + 1, int(w / self.g) + 1), bool)
        self.r = random.Random(seed)
        self.block(-1, -1, w + 2, 1.5); self.block(-1, h - 0.5, w + 2, 2); self.block(-1, -1, 1.5, h + 2); self.block(w - 0.5, -1, 2, h + 2)

    def block(self, x, y, w, h):
        g = self.g
        self.occ[max(0, int(y / g)):max(0, int((y + h) / g) + 1), max(0, int(x / g)):max(0, int((x + w) / g) + 1)] = True

    def rect(self, lay, x, y, w, h, r=0.0, lw=0.0):
        c = self.ctx[lay]; c.new_path()
        if r:
            for cx, cy, a in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)):
                c.arc(cx, cy, r, math.radians(a), math.radians(a + 90))
            c.close_path()
        else:
            c.rectangle(x, y, w, h)
        if lw:
            c.set_line_width(lw); c.stroke()
        else:
            c.fill()

    def dot(self, lay, x, y, r, lw=0.0):
        c = self.ctx[lay]; c.new_path(); c.arc(x, y, r, 0, TAU)
        if lw:
            c.set_line_width(lw); c.stroke()
        else:
            c.fill()

    def via(self, x, y, r=0.32, bare=False):
        self.dot("gap", x, y, r + 0.16); self.dot("cu", x, y, r); self.dot("hole", x, y, r * 0.48)
        if bare:
            self.dot("tin", x, y, r)

    def line(self, pts, w, gap=0.14):
        for lay, lw in (("gap", w + 2 * gap), ("cu", w)):
            c = self.ctx[lay]; c.new_path()
            for p in pts:
                c.line_to(*p)
            c.set_line_width(lw); c.stroke()

    @staticmethod
    def offset(pts, d):
        out = []
        for i, p in enumerate(pts):
            a = np.subtract(p, pts[i - 1]) if i else None
            b = np.subtract(pts[i + 1], p) if i < len(pts) - 1 else None
            a = a / np.hypot(*a) if a is not None else b / np.hypot(*b)
            b = b / np.hypot(*b) if b is not None else a
            n = np.array([-(a + b)[1], (a + b)[0]]); n /= np.hypot(*n)
            out.append((p[0] + n[0] * d / max(0.3, n @ np.array([-a[1], a[0]])), p[1] + n[1] * d / max(0.3, n @ np.array([-a[1], a[0]]))))
        return out

    def cells(self, pts):
        q = []
        for a, b in zip(pts, pts[1:]):
            n = max(2, int(math.dist(a, b) / (self.g * 0.7)))
            q.append(np.linspace(a, b, n))
        q = np.concatenate(q); ij = np.round(q / self.g).astype(int)
        return ij[:, 1], ij[:, 0], q

    def bundle(self, pts, n, pitch, w, ends=True):
        """n parallel tracks along a path; refused if something is in the way. The last tracks end in vias."""
        paths = [self.offset(pts, (i - (n - 1) / 2) * pitch) for i in range(n)]
        all_ = []
        for p in paths:
            y, x, q = self.cells(p)
            if q.min() < 0.8 or q[:, 0].max() > self.w - 0.8 or q[:, 1].max() > self.h - 0.8:
                return False
            if self.occ[y, x].any():
                return False
            all_.append((y, x))
        for y, x in all_:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    self.occ[np.clip(y + dy, 0, self.occ.shape[0] - 1), np.clip(x + dx, 0, self.occ.shape[1] - 1)] = True
        for i, p in enumerate(paths):
            self.line(p, w)
            if ends:
                for q, o in ((p[0], p[1]), (p[-1], p[-2])):
                    self.via(*q, max(0.24, w * 0.95))
        return True

    def route(self, tries=2500, widths=((0.18, 0.42), (0.18, 0.42), (0.25, 0.6)), most=9, lengths=(5, 45), area=None):
        """Fill the free room with bundles of tracks that run straight, bend 45 degrees and run on."""
        r = self.r; x0, y0, x1, y1 = area or (0, 0, self.w, self.h)
        for t in range(tries):
            f = 1 - t / tries
            n = max(1, int(r.randint(1, most) * (0.35 + 0.65 * f))); w, pitch = r.choice(widths)
            L = lengths[0] + (lengths[1] - lengths[0]) * f * r.random() + 1
            d = r.choice((0, 2, 4, 6)); s = r.choice((-1, 1)); p = (r.uniform(x0, x1), r.uniform(y0, y1)); pts = [p]
            for dd, l_ in ((d, L * r.uniform(0.3, 1)), (d + s, L * r.uniform(0.1, 0.5)), (d + r.choice((0, 2 * s)), L * r.uniform(0.3, 1))):
                a = dd * math.pi / 4; p = (p[0] + l_ * math.cos(a), p[1] + l_ * math.sin(a)); pts.append(p)
            self.bundle(pts, n, pitch, w)
        return self

    def snake(self, x, y, w, h, pitch=1.0, lw=0.18):
        """Length-matching meander."""
        pts, up = [(x, y)], False
        n = int(w / (pitch / 2))
        for i in range(n):
            pts.append((x + i * pitch / 2, y + (0 if i % 2 else h))); pts.append((x + (i + 1) * pitch / 2, y + (0 if i % 2 else h)))
        self.line(pts, lw); self.block(x, y, w, h)

    def stitch(self, n=400, r=0.26):
        for _ in range(n):
            x, y = self.r.uniform(1, self.w - 1), self.r.uniform(1, self.h - 1); j, i = int(y / self.g), int(x / self.g)
            if not self.occ[max(0, j - 2):j + 3, max(0, i - 2):i + 3].any():
                self.via(x, y, r); self.occ[max(0, j - 3):j + 4, max(0, i - 3):i + 4] = True

    def text(self, s, x, y, size, style="arialb", align="center", rot=0, lay="silk", free=False):
        import typo
        c = self.ctx[lay]; w = typo.width(s, size, style); dx = {"center": -w / 2, "left": 0, "right": -w}[align]
        x0, y0, bw, bh = (x + dx - 0.4, y - size * 0.55, w + 0.8, size * 1.1) if not rot else (x - size * 0.55, y - w / 2 - 0.4, size * 1.1, w + 0.8)
        g = self.g; part = self.occ[max(0, int(y0 / g)):int((y0 + bh) / g) + 1, max(0, int(x0 / g)):int((x0 + bw) / g) + 1]
        if free and part.any():
            return
        self.block(x0, y0, bw, bh); c.save(); c.translate(x, y); c.rotate(rot); typo.draw(c, s, 0, 0, size, style=style, align=align); c.restore()

    def smd(self, x, y, l=1.6, w=0.8, rot=0, lay="tin"):
        """Pads of a small two-pin part (the part itself is a 3D box on top)."""
        dx, dy = (l * 0.5, 0) if not rot else (0, l * 0.5)
        for s in (-1, 1):
            a, b = (w * 0.75, w * 1.15) if not rot else (w * 1.15, w * 0.75)
            self.rect(lay, x + s * dx - a / 2, y + s * dy - b / 2, a, b, 0.06)

    def arr(self, n):
        s = self.surf[n]; s.flush()
        return np.ndarray((self.H, s.get_stride()), np.uint8, s.get_data())[:, :self.W].astype(np.float32) / 255

    def save(self, name, mask=(0.055, 0.060, 0.068), copper=1.55, silk=(0.80, 0.81, 0.80), gold=(0.93, 0.70, 0.30), rough=0.34, extra=None):
        from scipy.ndimage import gaussian_filter
        cu = np.maximum(0.45 * (1 - self.arr("gap")), self.arr("cu")) * (1 - self.arr("clear"))
        silk_a, pad, tin, hole = self.arr("silk"), self.arr("pad"), self.arr("tin"), self.arr("hole")
        mask = np.asarray(mask, np.float32); cloud = gaussian_filter(rng(3).random((self.H, self.W)).astype(np.float32), self.k * 6); cloud = (cloud - cloud.mean()) / (cloud.std() + 1e-6)
        col = mask * (1 + (copper - 1) * cu[..., None]) * (1 + 0.035 * cloud[..., None])
        put = lambda a, c: col * (1 - a[..., None]) + np.asarray(c, np.float32) * a[..., None]   # noqa: E731
        col = put(silk_a * 0.94, silk); col = put(pad, gold); col = put(tin, (0.78, 0.78, 0.77)); col = put(hole, (0.02, 0.02, 0.02))
        metal = np.clip(pad + tin, 0, 1) * (1 - hole)
        height = gaussian_filter(np.clip(0.42 * cu + 0.35 * silk_a + 0.25 * metal, 0, 1), 0.6) * (1 - 0.8 * hole)
        ro = rough + 0.22 * silk_a * (1 - metal) - (rough - 0.27) * metal
        if extra:
            col = extra(col)
        write(name, col); write(name + "_d", np.dstack([metal, height, ro]))


def write(name, a):
    from PIL import Image
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)); p = TEX + name + ".png"
    im.save(p, compress_level=9); print(f"pc_{name}.png {im.size} {os.path.getsize(p) // 1024} KB", flush=True)


PICS = {}


def pic(fn):
    PICS[fn.__name__] = fn
    return fn


# ------------------------------------------------------------------ boards
@pic
def ram():
    L = RAM; b = Pcb(L["w"], L["h"], 15, 4)
    for x, y in L["chips"]:
        b.block(x - 4.5, y - 5.5, 9, 11); b.rect("silk", x - 4.9, y - 5.9, 9.8, 11.8, 0.2, 0.12); b.dot("silk", x - 5.4, y - 6.4, 0.22)
    b.block(57, 2, 19, 14); b.block(0, 26, L["w"], 6)
    # gold fingers along the lower edge, in two groups beside the notch
    n = 0
    x = 3.4
    while x < L["w"] - 3.4:
        if not (68.0 < x < 72.0):
            b.rect("pad", x - 0.30, L["h"] - 2.9, 0.60, 2.9, 0.1); n += 1
            b.line([(x, L["h"] - 2.9), (x, L["h"] - 3.8)], 0.16)
        x += 0.85
    for cx, _ in L["chips"]:
        for i in range(6):
            xx = cx - 3.4 + i * 1.35; b.smd(xx, 19.6, 1.1, 0.55, 1); b.block(xx - 0.6, 18.6, 1.2, 2)
        for i in range(8):                                   # meanders between chips and fingers
            pass
        b.snake(cx - 4, 21.6, 7.6, 1.5, 0.75, 0.13)
    b.text("DDR5  16GB  UDIMM", 66.7, 24.3, 1.5); b.text("94V-0  E3", 8, 24.6, 1.0); b.text("REV 1.2", 125, 24.6, 1.0)
    b.route(1500, ((0.13, 0.32), (0.13, 0.32), (0.2, 0.5)), 10, (3, 22)); b.stitch(500, 0.2)
    b.save("ram", (0.046, 0.054, 0.066), 2.3)


@pic
def ssd():
    L = SSD; b = Pcb(L["w"], L["h"], 22, 8)
    for x, y, w, h in (L["ctrl"], L["dram"], *L["nand"]):
        b.block(x - w / 2, y - h / 2, w, h); b.rect("silk", x - w / 2 - 0.4, y - h / 2 - 0.4, w + 0.8, h + 0.8, 0.2, 0.12)
    b.block(0, 0, 5.2, 22)
    for i in range(38):                                      # M.2 edge contacts, key M notch
        y = 1.6 + i * 0.5
        if not 15.9 < y < 18.4:
            b.rect("pad", 0, y - 0.175, 3.4, 0.35, 0.06); b.line([(3.4, y), (4.2, y)], 0.12)
    c = b.ctx["pad"]; c.new_path(); c.arc(80, 11, 3.1, 0, TAU); c.fill()
    b.block(76, 7, 5, 8)
    for i in range(7):
        b.smd(8.3, 3.0 + i * 1.6, 1.0, 0.5); b.block(7, 2.4 + i * 1.6, 2.6, 1.3)
    for i in range(5):
        b.smd(73.2, 4 + i * 1.7, 1.0, 0.5); b.block(72, 3.4 + i * 1.7, 2.4, 1.3)
    b.text("M.2 2280", 75.5, 19.6, 1.0); b.text("REV 2.0", 9.5, 19.8, 0.9)
    b.route(1500, ((0.12, 0.3), (0.12, 0.3), (0.2, 0.5)), 8, (2, 14)); b.stitch(200, 0.17)
    b.save("ssd", (0.034, 0.058, 0.115), 2.2)


@pic
def board():
    L = BOARD; b = Pcb(L["w"], L["h"], 9, 12); r = b.r
    sx, sy = L["socket"]
    b.block(sx - 32, sy - 34, 64, 68); b.rect("silk", sx - 33, sy - 36, 66, 72, 1, 0.3)
    for x in L["dimm"]:
        b.block(x - 3, 10, 6, 144)
    for i, x in enumerate(L["dimm"]):
        b.text(f"DIMM_{'A1 A2 B1 B2'.split()[i]}", x, 157, 2.0, rot=0)
    for x, y, l_ in L["pcie"]:
        b.block(x - 3, y - 4.5, l_ + 12, 9); b.text(f"PCIE{'X16 X1 X16_2 X1_2'.split()[L['pcie'].index((x, y, l_))]}", x + l_ + 16, y, 2.0, align="left")
    cx, cy = L["chipset"]; b.block(cx - 24, cy - 24, 48, 48); b.rect("silk", cx - 27, cy - 27, 54, 54, 2, 0.3)
    bx, by = L["battery"]; b.block(bx - 11, by - 11, 22, 22); b.dot("silk", bx, by, 11.6, 0.3); b.text("+", bx + 10, by - 11, 4)
    qx, qy = L["bios"]; b.block(qx - 5, qy - 4, 10, 8); b.rect("silk", qx - 5, qy - 4, 10, 8, 0.2, 0.2); b.text("BIOS", qx, qy + 6, 2.4)
    for x, y in ((6, 8), (6, 163), (6, 287), (163, 8), (163, 163), (163, 294), (237, 8), (237, 163), (237, 287)):   # mounting holes
        b.dot("tin", x, y, 4.0); b.dot("hole", x, y, 2.0); b.block(x - 4.5, y - 4.5, 9, 9)
        for k in range(10):
            b.dot("hole", x + 3.1 * math.cos(k * TAU / 10), y + 3.1 * math.sin(k * TAU / 10), 0.25)
    # audio corner is separated by a light line
    c = b.ctx["clear"]; c.set_line_width(0.9); c.new_path(); c.move_to(0, 212); c.line_to(36, 212); c.line_to(42, 218); c.line_to(42, 305); c.stroke()
    b.block(36, 208, 8, 97); b.text("AUDIO", 26, 300, 2.2)
    b.text("DDR5", 182, 6, 3.2); b.text("LGA SOCKET", sx, sy + 40, 2.2); b.text("ATX_PWR", 226, 156, 1.8)
    # bus from the processor to the memory slots: the best known wiring on a board
    for k in range(9):
        y = sy - 30 + k * 7.4
        b.bundle([(sx + 33.5, y), (sx + 38, y), (sx + 41 + (k % 2), y + 3), (163, y + 3)], 6, 0.75, 0.32)
    for k in range(6):
        b.snake(sx + 34 + 0.0, sy - 33.5 + k * 7.4 * 1.5, 14, 1.8, 0.9, 0.26)
    for k in range(5):                                      # processor to the big card slot
        b.bundle([(sx - 26 + k * 10, sy + 45), (sx - 26 + k * 10, sy + 70), (sx - 34 + k * 10, sy + 78), (sx - 34 + k * 10, 172)], 8, 0.85, 0.36)
    for k in range(4):
        b.bundle([(cx - 28, cy - 18 + k * 9), (cx - 40, cy - 18 + k * 9), (cx - 46, cy - 24 + k * 9), (150, cy - 24 + k * 9)], 7, 0.85, 0.34)
    b.route(3000, ((0.34, 0.80), (0.34, 0.80), (0.5, 1.2)), 12, (12, 70))
    for _ in range(420):                                    # part names
        x, y = r.uniform(8, 236), r.uniform(8, 297)
        b.text(r.choice(("R", "C", "C", "L", "U", "Q")) + str(r.randint(10, 989)), x, y, 1.3, rot=r.choice((0, 0, -math.pi / 2)), free=True)
    b.route(3500, ((0.34, 0.80), (0.34, 0.80), (0.5, 1.2)), 6, (3, 24)); b.stitch(1500, 0.42)
    b.save("board", (0.052, 0.058, 0.070), 2.3, rough=0.38)


@pic
def bios():
    L = BIOS; b = Pcb(L["w"], L["h"], 100, 5); x, y = L["chip"]
    b.block(x - 5.6, y - 4.4, 11.2, 8.8)
    for i in range(4):                                      # SOIC-8: four legs on each side
        for s in (-1, 1):
            yy = y - 1.905 + i * 1.27; b.rect("tin", x + s * 3.95 - 0.85, yy - 0.34, 1.7, 0.68, 0.12)
            b.line([(x + s * 4.7, yy), (x + s * 5.9, yy)], 0.22)
            b.bundle([(x + s * 5.9, yy), (x + s * (6.4 + i * 0.4), yy), (x + s * (7.4 + i * 0.4), yy - 1.0), (x + s * (7.4 + i * 0.4), yy - 4.4 + i * 0.3)], 1, 0.4, 0.22)
    b.rect("silk", x - 5.0, y - 3.4, 10.0, 6.8, 0.2, 0.14); b.dot("silk", x - 5.5, y - 2.4, 0.26)
    b.text("BIOS", x - 1.6, y - 4.6, 1.9); b.text("U27", x + 3.4, y + 4.4, 0.9)
    for i, (px, py, rr) in enumerate(BIOS["smd"]):
        b.smd(px, py, 1.6, 1.0, rr); b.block(px - 1.4, py - 1.4, 2.8, 2.8); b.text(f"{'RC'[i % 2]}{311 + i * 7}", px, py + (1.35 if not rr else 1.65), 0.72)
    hx, hy = BIOS["pins"]
    for i in range(4):
        b.dot("tin", hx, hy + i * 2.54, 0.92); b.block(hx - 1, hy + i * 2.54 - 1, 2, 2)
    b.rect("silk", hx - 1.45, hy - 1.45, 2.9, 3 * 2.54 + 2.9, 0, 0.12); b.block(hx - 1.5, hy - 1.5, 3, 11); b.text("SPI", hx, hy + 9.7, 0.9)
    b.route(2200, ((0.14, 0.36), (0.14, 0.36), (0.22, 0.55)), 7, (1.2, 12)); b.route(3000, ((0.14, 0.34), (0.2, 0.5)), 4, (0.6, 5)); b.stitch(120, 0.17)
    b.save("bios", (0.030, 0.075, 0.060), 2.5, rough=0.36)


@pic
def cpu_top():
    """Processor substrate seen from the lid side: green solder mask, tiny pads and gold marks along the edges."""
    b = Pcb(45, 37.5, 40, 3); b.block(5, 3, 35, 31.5)
    for i in range(9):
        for y in (1.5, 36.0):
            b.dot("pad", 8 + i * 3.6, y, 0.34)
    for k in range(7):
        for x in (1.6, 43.4):
            b.dot("pad", x, 6 + k * 4.2, 0.30)
    c = b.ctx["pad"]; c.new_path(); b.block(0, 33, 4.5, 5); c.move_to(1.0, 36.6); c.line_to(1.0, 34.2); c.line_to(3.4, 36.6); c.close_path(); c.fill()
    b.route(900, ((0.10, 0.26), (0.10, 0.26)), 9, (1, 7)); b.stitch(220, 0.12)
    b.save("cpu_top", (0.055, 0.200, 0.095), 1.6, rough=0.36)


@pic
def cpu_pads():
    """Underside of the processor: about 1700 gold landing pads around a field of small capacitors."""
    b = Pcb(45, 37.5, 48, 3)
    nx, ny = 46, 40; px, py = 42.2 / (nx - 1), 34.8 / (ny - 1)
    for j in range(ny):
        for i in range(nx):
            x, y = 1.4 + i * px, 1.35 + j * py
            if abs(x - 22.5) < 7.6 and abs(y - 18.75) < 5.6 or (i < 2 and 16 < j < 22) or (i > nx - 3 and 16 < j < 22) or (i < 1 and j > ny - 3):
                continue
            w, h = px * 0.74, py * 0.66
            b.rect("gap", x - w / 2 - 0.08, y - h / 2 - 0.08, w + 0.16, h + 0.16, 0.2); b.rect("pad", x - w / 2, y - h / 2, w, h, 0.20)
    b.block(0, 0, 45, 13); b.block(0, 24.5, 45, 13); b.block(0, 0, 14.6, 38); b.block(30.4, 0, 15, 38)
    b.route(300, ((0.10, 0.26),), 6, (1, 5)); b.stitch(60, 0.12)
    b.save("cpu_pads", (0.040, 0.150, 0.070), 1.3, gold=(0.98, 0.74, 0.33), rough=0.36)


@pic
def die_base():
    """Flip-chip substrate around a bare die."""
    b = Pcb(37.5, 37.5, 40, 6); b.block(4.4, 8.6, 28.7, 20.3)
    for k in range(4):
        x, y = (2, 35.5, 2, 35.5)[k], (2, 2, 35.5, 35.5)[k]; b.dot("pad", x, y, 0.55)
    c = b.ctx["pad"]; c.new_path(); b.block(0, 32.5, 5, 5); c.move_to(1.0, 36.6); c.line_to(1.0, 33.6); c.line_to(4.0, 36.6); c.close_path(); c.fill()
    for i in range(10):
        for y in (5.6, 32.0):
            b.smd(6.2 + i * 2.8, y, 1.0, 0.5, 1); b.block(5.6 + i * 2.8, y - 1.0, 1.2, 2)
    b.text("5N-XR2  A7", 18.75, 35.2, 1.3); b.text("204816", 18.75, 2.2, 1.1)
    b.route(1600, ((0.10, 0.25), (0.10, 0.25), (0.16, 0.4)), 12, (1.5, 12)); b.stitch(500, 0.13)
    b.save("die_base", (0.035, 0.150, 0.095), 1.9, rough=0.30)


# ------------------------------------------------------------------ silicon
def film(t):
    """Interference colour of a thin clear layer t nanometres thick (what gives chips their rainbow)."""
    lam = np.array([615.0, 535.0, 455.0]); t = np.asarray(t, np.float32)[..., None]
    return 0.5 - 0.5 * np.cos(4 * math.pi * 1.46 * t / lam / 2)


def die_picture(W, H, plan, seed=1, s=1.0):
    """plan = [(kind, x, y, w, h, film thickness, mirror x, mirror y, pattern number)], 0..1. Returns colour, height."""
    from scipy.ndimage import gaussian_filter, zoom
    t = np.full((H, W), 205.0, np.float32); v = np.full((H, W), 0.20, np.float32)

    def blocky(r, h, w, cell):
        a = r.random((h // cell[0] + 2, w // cell[1] + 2)).astype(np.float32)
        return np.repeat(np.repeat(a, cell[0], 0), cell[1], 1)[:h, :w]

    def sram(r, h, w, base):
        tt = np.full((h, w), base, np.float32); y, x = np.mgrid[0:h, 0:w]
        bw, bh = max(10, int(round(w / max(1, round(w / (46 * s)))))), max(10, int(round(h / max(1, round(h / (74 * s))))))
        vv = 0.66 + 0.10 * ((x // max(1, int(2 * s))) % 2) + 0.06 * ((y // max(1, int(3 * s))) % 2)
        ex, ey = np.minimum(x % bw, bw - 1 - x % bw), np.minimum(y % bh, bh - 1 - y % bh)
        vv = np.where(ex < 1.6 * s, 0.30, vv); vv = np.where(ey < 2.2 * s, 0.24, vv); mid = np.abs(y % bh - bh / 2) < 2.4 * s
        vv = np.where(mid, 0.95, vv); tt = tt + 26 * mid + 5 * ((x // bw + y // bh) % 2)
        return tt, vv

    def logic(r, h, w, base):
        n = gaussian_filter(r.random((h, w)).astype(np.float32), 16 * s); n = n / n.std() + 0.9 * (lambda q_: q_ / q_.std())(gaussian_filter(r.random((h, w)).astype(np.float32), 4 * s)); n = (n - n.min()) / (np.ptp(n) + 1e-6)
        q = np.floor(n * 5.999); tt = base + (np.array([-26, 6, -10, 14, -2, 30], np.float32) * 0.7)[q.astype(int)]
        a = blocky(r, h, w, (max(1, int(3 * s)), max(1, int(7 * s)))); b_ = blocky(r, h, w, (max(1, int(2 * s)), max(1, int(3 * s))))
        vv = 0.50 + 0.12 * a + 0.10 * b_ + 0.07 * (q / 5)
        rows = (np.arange(h) // max(1, int(2 * s))) % 2; vv = vv * (0.88 + 0.12 * rows[:, None])
        for _ in range(int(w * h / (2600 * s * s))):          # small memories sprinkled in the logic
            ww, hh = int(r.integers(8, 26) * s), int(r.integers(6, 20) * s); x, y = int(r.integers(0, max(1, w - ww))), int(r.integers(0, max(1, h - hh)))
            if r.random() < 0.28:
                tt[y:y + hh, x:x + ww] = base + r.choice((60, -50, 85)); vv[y:y + hh, x:x + ww] = 0.70 + 0.16 * ((np.arange(ww) // max(1, int(2 * s))) % 2)
                vv[y:y + 1, x:x + ww] = 0.2; vv[y:y + hh, x:x + 1] = 0.2
        return tt, vv

    def pads(r, h, w, base):
        horiz = w > h; L = w if horiz else h; c = max(4, int(11 * s)); a = np.arange(L) % c
        line = np.where(a < c * 0.62, 0.88, 0.22); vv = np.tile(line, (h, 1)) if horiz else np.tile(line[:, None], (1, w))
        k = np.arange(h if horiz else w); m = ((k // max(3, int(14 * s))) % 2) * 0.35
        return np.full((h, w), base, np.float32), np.clip(vv - (m[:, None] if horiz else m[None]), 0.15, 1)

    for i, (kind, x, y, w, h, base, mx, my, pat) in enumerate(plan):
        x0, y0, x1, y1 = int(x * W), int(y * H), int((x + w) * W), int((y + h) * H)
        r = rng(seed * 1000 + (pat if pat is not None else 500 + i))
        tt, vv = {"sram": sram, "logic": logic, "pads": pads}[kind](r, y1 - y0, x1 - x0, base)
        if mx:
            tt, vv = tt[:, ::-1], vv[:, ::-1]
        if my:
            tt, vv = tt[::-1], vv[::-1]
        g = max(1, int(1.6 * s)); t[y0 + g:y1 - g, x0 + g:x1 - g] = tt[g:-g, g:-g]; v[y0 + g:y1 - g, x0 + g:x1 - g] = vv[g:-g, g:-g]
    drift = gaussian_filter(rng(9).random((H, W)).astype(np.float32), min(H, W) / 7); drift = (drift - drift.mean()) / (drift.std() + 1e-6)
    c = film(t + 9 * drift); grey = c.mean(2, keepdims=True); c = grey + (c - grey) * 0.72
    col = (0.10 + 0.90 * c) * (0.18 + 0.86 * v[..., None])
    return col, v


def core_plan(x, y, w, h, mx, my, tag=0):
    """One processor core: the same blocks every time, mirrored left/right and up/down like on a real die."""
    parts = [("logic", 0.00, 0.00, 0.42, 0.40, 455), ("logic", 0.42, 0.00, 0.33, 0.27, 740), ("sram", 0.42, 0.27, 0.33, 0.16, 555), ("logic", 0.00, 0.40, 0.27, 0.34, 690),
             ("sram", 0.27, 0.43, 0.24, 0.22, 500), ("logic", 0.51, 0.43, 0.24, 0.31, 470), ("logic", 0.27, 0.65, 0.24, 0.09, 300), ("logic", 0.75, 0.00, 0.25, 0.18, 700),
             ("sram", 0.75, 0.18, 0.25, 0.56, 508), ("logic", 0.00, 0.74, 0.60, 0.26, 725), ("sram", 0.60, 0.74, 0.40, 0.26, 590)]
    out = []
    for i, (k, a, b, c, d, t) in enumerate(parts):
        a2 = 1 - a - c if mx else a; b2 = 1 - b - d if my else b
        out.append((k, x + a2 * w, y + b2 * h, c * w, d * h, t, mx, my, 40 + i))
    return out


@pic
def die():
    """Whole desktop processor: 8 cores around a big cache, graphics on the left, memory and connections along the edges."""
    plan = [("pads", 0.012, 0.012, 0.976, 0.042, 250, 0, 0, None), ("pads", 0.012, 0.946, 0.976, 0.042, 250, 0, 0, None)]
    gx = 0.018
    for j in range(4):                                       # graphics: repeated units
        for i in range(2):
            y = 0.066 + j * 0.170; x = gx + i * 0.083
            plan += [("logic", x, y, 0.081, 0.100, 700, i, j % 2, 71), ("sram", x, y + 0.100, 0.081, 0.066, 505, i, j % 2, 72)]
    plan += [("logic", gx, 0.750, 0.100, 0.186, 455, 0, 0, 80), ("sram", gx + 0.100, 0.750, 0.064, 0.090, 600, 0, 0, 81), ("logic", gx + 0.100, 0.840, 0.064, 0.096, 720, 0, 0, 82)]
    x0, cw = 0.192, 0.160
    for i in range(4):
        plan += core_plan(x0 + i * cw, 0.066, cw - 0.004, 0.315, i % 2, 0)
        plan += core_plan(x0 + i * cw, 0.622, cw - 0.004, 0.315, i % 2, 1)
        for j in range(2):
            plan.append(("sram", x0 + i * cw, 0.388 + j * 0.121, cw - 0.004, 0.106, (606, 614)[i % 2], i % 2, j, 90))
    plan.append(("logic", x0, 0.494, 4 * cw - 0.004, 0.015, 455, 0, 0, 95))
    xr = x0 + 4 * cw + 0.002
    plan += [("logic", xr, 0.066, 0.098, 0.20, 735, 0, 0, 101), ("logic", xr, 0.268, 0.098, 0.16, 450, 0, 0, 102), ("sram", xr, 0.430, 0.098, 0.10, 540, 0, 0, 103),
             ("logic", xr, 0.532, 0.098, 0.22, 690, 0, 0, 104), ("logic", xr, 0.754, 0.098, 0.18, 470, 0, 0, 105), ("pads", xr + 0.101, 0.066, 0.040, 0.870, 640, 0, 0, None)]
    col, v = die_picture(2400, 1600, plan, 3, 1.0)
    write("die", col)


@pic
def die_corner():
    """Corner of a die under a microscope: pads along two edges, a core and its cache."""
    plan = [("pads", 0.02, 0.02, 0.96, 0.06, 250, 0, 0, None), ("pads", 0.02, 0.09, 0.05, 0.89, 340, 0, 0, None)]
    plan += core_plan(0.08, 0.09, 0.45, 0.44, 0, 0) + core_plan(0.535, 0.09, 0.45, 0.44, 1, 0)
    plan += [("sram", 0.08 + 0.2265 * i, 0.54 + 0.222 * j, 0.224, 0.218, 606 + 8 * (i % 2), i % 2, j, 90) for i in range(4) for j in range(2)]
    col, v = die_picture(1800, 1800, plan, 3, 1.7); write("die_corner", col)


@pic
def cache_tile():
    """Top of one stacked cache chip: only memory banks, with a spine in the middle."""
    plan = [("pads", 0.02, 0.02, 0.96, 0.05, 250, 0, 0, None), ("pads", 0.02, 0.93, 0.96, 0.05, 250, 0, 0, None), ("logic", 0.02, 0.465, 0.96, 0.07, 720, 0, 0, 3)]
    plan += [("sram", 0.02 + 0.241 * i, (0.08, 0.27, 0.545, 0.735)[j], 0.237, 0.185, (606, 510, 616, 502)[(i + j) % 2], 0, 0, 90) for i in range(4) for j in range(4)]
    col, v = die_picture(1024, 1024, plan, 3, 1.5); write("cache_tile", col)


# ------------------------------------------------------------------ labels
class Art:
    def __init__(self, w, h, rgb=None):
        import cairo
        self.s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h); self.c = cairo.Context(self.s); self.w, self.h = w, h
        if rgb:
            self.c.set_source_rgb(*rgb); self.c.paint()

    def rect(self, x, y, w, h, rgb, a=1.0, lw=0):
        self.c.set_source_rgba(*rgb, a); self.c.rectangle(x, y, w, h)
        if lw:
            self.c.set_line_width(lw); self.c.stroke()
        else:
            self.c.fill()

    def text(self, s, x, y, size, rgb=(0.1, 0.1, 0.1), style="arialb", align="left", a=1.0):
        import typo
        return typo.draw(self.c, s, x, y, size, rgb, a, style, align)

    def barcode(self, x, y, w, h, seed=1, rgb=(0.05, 0.05, 0.05)):
        r = random.Random(seed); p = x
        while p < x + w:
            k = r.choice((2, 2, 3, 5)); self.rect(p, y, k, h, rgb); p += k + r.choice((2, 3, 4))

    def matrix(self, x, y, size, n=18, seed=2, rgb=(0.05, 0.05, 0.05), a=1.0):
        r = random.Random(seed); q = size / n
        for j in range(n):
            for i in range(n):
                if i == 0 or j == n - 1 or (j == 0 and i % 2 == 0) or (i == n - 1 and j % 2) or r.random() < 0.48:
                    self.rect(x + i * q, y + j * q, q * 1.03, q * 1.03, rgb, a)

    def array(self):
        self.s.flush(); a = np.ndarray((self.h, self.s.get_stride() // 4, 4), np.uint8, self.s.get_data())[:, :self.w].astype(np.float32) / 255
        al = a[..., 3:]; c = np.where(al > 0, a[..., 2::-1] / np.maximum(al, 1e-4), 0)
        return np.concatenate([c, al], 2)

    def save(self, name):
        a = self.array(); write(name, a if a[..., 3].min() < 1 else a[..., :3])


@pic
def lid():
    """Laser marks on the metal lid of the processor (white on clear)."""
    a = Art(1500, 1500); g = (1, 1, 1)
    a.text("PROCESSOR", 110, 205, 172, g, "black"); a.text("8 CORE  /  16 THREAD", 116, 390, 118, g)
    a.text("SR-7742X   5.20 GHz", 116, 600, 128, g); a.text("X338A129 08   L2 16MB", 116, 775, 118, g)
    a.text("64-BIT DESKTOP CPU", 116, 940, 118, g); a.text("ASSEMBLED 2025", 116, 1105, 118, g)
    a.matrix(1130, 1180, 250, 20, 4, g); a.text("J4 K827 3306", 116, 1330, 118, g)
    a.save("lid")


def chip_mark(name, lines, w=700, h=560, dot=True, logo=None):
    a = Art(w, h); g = (0.62, 0.63, 0.64)
    y = h * 0.27
    for s, k in lines:
        a.text(s, w * 0.10, y, h * k, g, "arialb"); y += h * k * 1.45
    if dot:
        a.c.arc(w * 0.08, h * 0.07, h * 0.032, 0, TAU); a.c.set_source_rgb(*g); a.c.fill()
    if logo:
        a.matrix(w * 0.74, h * 0.66, h * 0.24, 14, 3, g)
    a.save(name)


@pic
def marks():
    chip_mark("mark_ram", [("D5-6000", 0.17), ("16Gb x8", 0.12), ("2507 KTR", 0.12)], 540, 660)
    chip_mark("mark_nand", [("3D NAND", 0.12), ("512GB TLC", 0.085), ("V8 232L", 0.075), ("2519 A47", 0.075)], 560, 720, logo=True)
    chip_mark("mark_ctrl", [("NVMe", 0.20), ("CONTROLLER", 0.11), ("PCIe 4.0 x4", 0.10), ("2520 TW", 0.10)], 640, 640, logo=True)
    chip_mark("mark_dram", [("DRAM", 0.14), ("1GB LP4", 0.09), ("2518", 0.09)], 460, 690)
    chip_mark("mark_bios", [("BIOS", 0.25), ("25Q256 SPI", 0.105), ("FLASH 256Mb", 0.105), ("2523 K7", 0.105)], 800, 800)
    chip_mark("mark_ic", [("AC-1220", 0.17), ("HD AUDIO", 0.12), ("2511", 0.12)], 560, 560)


@pic
def psu_label():
    a = Art(1600, 860, (0.075, 0.078, 0.085)); w = (0.86, 0.87, 0.88); d = (0.16, 0.165, 0.175)
    a.rect(0, 0, 1600, 150, (0.80, 0.56, 0.16)); a.text("POWER SUPPLY  750W", 50, 78, 92, (0.05, 0.05, 0.05), "black"); a.text("80+ GOLD", 1550, 78, 66, (0.05, 0.05, 0.05), "arialb", "right")
    cols = [50, 470, 690, 900, 1130, 1350]
    for j, row in enumerate((("DC OUTPUT", "+3.3V", "+5V", "+12V", "-12V", "+5Vsb"), ("MAX CURRENT", "20A", "20A", "62.5A", "0.3A", "3A"), ("MAX POWER", "103W", "", "750W", "3.6W", "15W"))):
        y = 200 + j * 120; a.rect(40, y, 1520, 110, d if j else (0.24, 0.245, 0.26))
        for x, s in zip(cols, row):
            a.text(s, x + 10, y + 56, 48, w, "arialb")
    a.text("AC INPUT  100-240V ~  50/60Hz  10A", 50, 610, 50, w); a.text("CAUTION: HAZARDOUS VOLTAGE INSIDE", 50, 690, 40, (0.88, 0.70, 0.24))
    a.rect(1090, 580, 460, 200, (0.88, 0.88, 0.87)); a.barcode(1115, 600, 410, 120, 3); a.text("PSU7502508114", 1320, 750, 36, (0.05, 0.05, 0.05), align="center")
    a.text("S/N 7502508114   MADE FOR DESKTOP PC", 50, 775, 38, w, "arial")
    a.save("psu_label")


@pic
def hdd_board_label():
    a = Art(900, 520, (0.86, 0.87, 0.87)); k = (0.07, 0.07, 0.08)
    a.rect(0, 0, 900, 110, (0.05, 0.20, 0.42)); a.text("HARD DISK  4TB", 30, 57, 74, (0.95, 0.95, 0.95), "black")
    a.text("7200 RPM   SATA 6Gb/s", 30, 165, 46, k); a.text("5V 0.60A   12V 0.75A", 30, 235, 42, k, "arial"); a.barcode(30, 290, 560, 110, 8); a.text("S/N  ZX4T25 08817", 30, 450, 42, k, "arial"); a.matrix(690, 300, 170, 18, 9)
    a.save("hdd_label")


@pic
def land():
    """Land mask for the network globe (from the space pictures) and its night side: coast glow and city lights."""
    from PIL import Image
    from scipy.ndimage import gaussian_filter, zoom
    d = np.asarray(Image.open(os.path.join(HERE, "tex", "space_earth_d.jpg")).convert("RGB").resize((3072, 1536))).astype(np.float32) / 255
    la = np.clip((0.55 - d[..., 1]) * 4, 0, 1); H, W = la.shape; la[int(H * 0.86):] = 0; r = rng(5)
    coast = np.clip(gaussian_filter(la, 1.2) * (1 - gaussian_filter(la, 1.2)) * 4, 0, 1); shore = np.clip(1.25 - gaussian_filter(la, 22), 0, 1) * la
    n = zoom(r.random((96, 192)).astype(np.float32), (16, 16), order=3); n = (gaussian_filter(n, 5) - 0.45) * 5
    lat = np.abs(np.linspace(90, -90, H))[:, None]; people = np.clip(n + 0.4, 0, 1.4) * np.clip(1.2 - np.maximum(lat - 38, 0) / 25, 0, 1) * (0.35 + shore) * la
    spots = (r.random((H, W)) < 0.013 * people ** 1.6).astype(np.float32) * r.random((H, W)) ** 2
    lights = gaussian_filter(spots, 0.9) * 6 + gaussian_filter(spots, 7) * 9
    grid = np.zeros((H, W), np.float32); grid[:, ::128] = 1; grid[::128] = 1; grid = gaussian_filter(grid, 0.8)
    sea, ground = np.array([0.010, 0.040, 0.105]), np.array([0.050, 0.235, 0.390])
    c = sea + (ground - sea) * la[..., None] * (0.75 + 0.35 * n[..., None].clip(0, 1)) + coast[..., None] * np.array([0.05, 0.42, 0.62]) * 0.75 + grid[..., None] * np.array([0.02, 0.09, 0.15]) * 0.8
    c = c + np.clip(lights, 0, 1.3)[..., None] * np.array([1.0, 0.72, 0.36]); write("globe", c)


@pic
def usb_mark():
    a = Art(900, 420); g = (0.93, 0.93, 0.94)
    a.text("64", 450, 160, 230, g, "black", "center"); a.text("GB  USB 3.2", 450, 330, 86, g, "arialb", "center"); a.save("usb_mark")


def main(names):
    sys.path.insert(0, os.path.dirname(HERE))
    import typo
    f = lambda *n: [(x, 0, 0) for x in n]   # noqa: E731
    typo.FONTS.update(arial=f("arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"), arialb=f("arialbd.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
                      black=f("ariblk.ttf", "seguibl.ttf", "NotoSans-Black.ttf"))
    for n in names or list(PICS):
        PICS[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
