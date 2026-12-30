"""Objects: the motorcycle engine. One accurate cut-open single-cylinder 4-stroke, reused by many clips, and its parts.

Engine sizes are in millimetres (S turns them into Blender units). Origin = crankshaft centre, x right, z up, y away from the
viewer; the engine is cut open at y = 0 and its front half is gone. phi = crank angle 0..720 degrees, 0 = piston at the top at the
start of the intake stroke; the crank turns clockwise, the cam at half speed.
"""
import math

import bmesh
import numpy as np

import kit as K
from kit import TAU, D
from props_registry import prop

S = 0.0055                       # Blender units per millimetre
PI = math.pi


# ------------------------------------------------------------------ flat outlines made of blended shapes (forgings, castings)
def circ(cx, cz, r):
    return lambda x, z: np.hypot(x - cx, z - cz) - r


def rect(cx, cz, hx, hz, r=0.0, rot=0.0):
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))

    def f(x, z):
        dx, dz = x - cx, z - cz
        qx, qz = np.abs(c * dx + s * dz) - hx + r, np.abs(c * dz - s * dx) - hz + r
        return np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0) - r
    return f


def bar(ax, az, bx, bz, ra, rb=None):
    """Bar with round ends, half as wide as ra at one end and rb at the other."""
    rb = ra if rb is None else rb
    dx, dz = bx - ax, bz - az
    n = dx * dx + dz * dz

    def f(x, z):
        t = np.clip(((x - ax) * dx + (z - az) * dz) / n, 0, 1)
        return np.hypot(x - ax - t * dx, z - az - t * dz) - ra - t * (rb - ra)
    return f


def _smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def join(k, *fs):
    def f(x, z):
        v = fs[0](x, z)
        for g in fs[1:]:
            v = _smin(v, g(x, z), k)
        return v
    return f


def less(k, a, *bs):
    """a with the shapes bs taken away."""
    def f(x, z):
        v = a(x, z)
        for b in bs:
            v = -_smin(-v, b(x, z), k)
        return v
    return f


def both(k, a, b):
    return lambda x, z: -_smin(-a(x, z), -b(x, z), k)


def grow(f, d):
    return lambda x, z: f(x, z) - d


_CASES = {1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)], 4: [(1, 2)], 5: [(3, 0), (1, 2)], 6: [(0, 2)], 7: [(3, 2)], 8: [(2, 3)], 9: [(0, 2)],
          10: [(0, 1), (2, 3)], 11: [(1, 2)], 12: [(1, 3)], 13: [(0, 1)], 14: [(3, 0)]}


def outline(f, x0, z0, x1, z1, step=2.0, ds=1.5):
    """Edge of a blended shape as closed loops of points [(x, z)], the biggest first (the others are its holes)."""
    xs, zs = np.arange(x0, x1 + step, step), np.arange(z0, z1 + step, step)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    V = f(X, Z)
    V = np.where(np.abs(V) < 1e-9, 1e-9, V)
    I = (V < 0).astype(int)
    code = I[:-1, :-1] + 2 * I[1:, :-1] + 4 * I[1:, 1:] + 8 * I[:-1, 1:]
    near, pos = {}, {}

    def key(e, i, j):
        k = {0: (0, i, j), 1: (1, i + 1, j), 2: (0, i, j + 1), 3: (1, i, j)}[e]
        if k not in pos:
            d, a, b = k
            v0, v1 = V[a, b], (V[a + 1, b] if d == 0 else V[a, b + 1])
            t = v0 / (v0 - v1)
            pos[k] = (xs[a] + (t * step if d == 0 else 0), zs[b] + (t * step if d == 1 else 0))
        return k
    for i, j in zip(*np.nonzero((code > 0) & (code < 15))):
        for a, b in _CASES[int(code[i, j])]:
            ka, kb = key(a, i, j), key(b, i, j)
            near.setdefault(ka, []).append(kb); near.setdefault(kb, []).append(ka)
    loops, seen = [], set()
    for k0 in near:
        if k0 in seen:
            continue
        lp, k, prev = [], k0, None
        while k not in seen:
            seen.add(k); lp.append(pos[k])
            nx = [q for q in near[k] if q != prev]
            prev, k = k, (nx[0] if nx else k0)
        if len(lp) > 5:
            loops.append(np.array(lp))

    def snap(p):
        for _ in range(3):
            e = 0.02
            v = f(p[:, 0], p[:, 1])
            gx = (f(p[:, 0] + e, p[:, 1]) - f(p[:, 0] - e, p[:, 1])) / (2 * e)
            gz = (f(p[:, 0], p[:, 1] + e) - f(p[:, 0], p[:, 1] - e)) / (2 * e)
            g = np.maximum(gx * gx + gz * gz, 0.2)
            p = p - np.clip(v / g, -1, 1)[:, None] * np.stack([gx, gz], 1)
        return p
    out = []
    for lp in loops:
        lp = snap(lp)
        q = np.vstack([lp, lp[:1]])
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        n = max(16, int(s[-1] / ds))
        u = np.linspace(0, s[-1], n, endpoint=False)
        lp = snap(np.stack([np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])], 1))
        area = 0.5 * np.sum(lp[:, 0] * np.roll(lp[:, 1], -1) - np.roll(lp[:, 0], -1) * lp[:, 1])
        out.append((abs(area), [tuple(p) for p in (lp if area > 0 else lp[::-1])]))
    return [p for _, p in sorted(out, key=lambda t: -t[0])]


def ring_pts(r, n=48, cx=0.0, cz=0.0):
    return [(cx + r * math.cos(TAU * k / n), cz + r * math.sin(TAU * k / n)) for k in range(n)]


# ------------------------------------------------------------------ solids (sizes in mm)
def mm(p):
    return tuple(c * S for c in p)


def make(v, f, m, idx=None, smooth=42, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), weld=True):
    """Mesh object from points in mm. m = material or list of materials (idx = material number of each face)."""
    me = D.meshes.new("e")
    me.from_pydata([(p[0] * S, p[1] * S, p[2] * S) for p in v], [], f)
    for q in (m if isinstance(m, (list, tuple)) else [m]):
        me.materials.append(q)
    if idx is not None:
        me.polygons.foreach_set("material_index", idx)
    bm = bmesh.new(); bm.from_mesh(me)
    if weld:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    o = D.objects.new("e", me); K.link(o, parent); o.location = mm(loc); o.rotation_euler = rot
    shade(o, smooth)
    return o


def shade(o, deg):
    me = o.data
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.set_sharp_from_angle(angle=math.radians(deg))
    return o


def spin(prof, m, a0=0.0, a1=TAU, n=96, cut=None, axis="Z", **kw):
    """Turned solid from a closed profile [(r, z)]; r may be a function of the angle (square fins). a0..a1 less than a full turn
    leaves it cut open, with proper cut faces (material cut)."""
    full = abs(a1 - a0 - TAU) < 1e-6
    a = np.linspace(a0, a1, n, endpoint=not full)
    J = len(prof); N = len(a)
    rr = np.stack([np.broadcast_to(np.asarray(r(a) if callable(r) else r, float), a.shape) for r, _ in prof], 1)
    zz = np.array([z for _, z in prof], float)
    x, y, z = rr * np.cos(a)[:, None], rr * np.sin(a)[:, None], np.broadcast_to(zz, rr.shape)
    v = np.stack([x, y, z], 2).reshape(-1, 3)
    if axis == "Y":                      # profile axis along +y (away from the viewer)
        v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)
    f = [(k * J + j, ((k + 1) % N) * J + j, ((k + 1) % N) * J + (j + 1) % J, k * J + (j + 1) % J)
         for k in range(N if full else N - 1) for j in range(J)]
    idx = [0] * len(f)
    if not full:
        f += [tuple(range(J)), tuple((N - 1) * J + j for j in range(J - 1, -1, -1))]; idx += [1, 1]
    return make(v, f, [m, cut or m], idx, **kw)


def rounded_rect(x0, z0, x1, z1, r=0.8, n=3):
    """Closed profile of a rectangle with rounded corners."""
    out = []
    for cx, cz, a in ((x1 - r, z0 + r, -90), (x1 - r, z1 - r, 0), (x0 + r, z1 - r, 90), (x0 + r, z0 + r, 180)):
        out += [(cx + r * math.cos(math.radians(a + 90 * i / n)), cz + r * math.sin(math.radians(a + 90 * i / n))) for i in range(n + 1)]
    return out


def prism(loop, y0, y1, m, **kw):
    """Straight block with the outline loop [(x, z)] seen from the front (sharp edges; for cutting and joining)."""
    n = len(loop)
    v = [(x, y0, z) for x, z in loop] + [(x, y1, z) for x, z in loop]
    f = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    return make(v, f, m, **kw)


def plate(loops, y0, y1, m, bev=0.8, parent=None, holes=(), seg=3):
    """Plate with rounded edges and holes, outline seen from the front."""
    o = K.extrude([mm(p) for p in loops[0]], (y1 - y0) * S, m, bev * S, (0, (y0 + y1) / 2 * S, 0), (PI / 2, 0, 0), parent,
                  holes=[[mm(p) for p in h] for h in [*loops[1:], *holes]], seg=seg)
    return o


def cyl(r, h, loc, m, axis="Z", bev=0.5, r2=None, verts=48, parent=None, rot=None):
    return K.cyl(r * S, h * S, mm(loc), m, axis, bev * S, verts, None if r2 is None else r2 * S, rot, parent)


def box(sx, sy, sz, loc, m, bev=0.8, rot=(0, 0, 0), parent=None):
    return K.box(sx * S, sy * S, sz * S, mm(loc), m, bev * S, 3, rot, parent)


def sweep(path, sect, m, idx=None, closed_sect=True, caps=True, **kw):
    """Skin a cross-section along a path in the cut plane. path = [(x, z)], sect(i) = [(u, v)]: u across the path, v = away (y)."""
    p = np.array(path, float)
    t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    v, f, ids = [], [], []
    J = None
    for i in range(len(p)):
        sc = sect(i); J = len(sc)
        nx, nz = -t[i, 1], t[i, 0]
        v += [(p[i, 0] + u * nx, w, p[i, 1] + u * nz) for u, w in sc]
    for i in range(len(p) - 1):
        for j in range(J if closed_sect else J - 1):
            f.append((i * J + j, i * J + (j + 1) % J, (i + 1) * J + (j + 1) % J, (i + 1) * J + j)); ids.append(idx[j] if idx else 0)
    if caps:
        f += [tuple(range(J)), tuple((len(p) - 1) * J + j for j in range(J - 1, -1, -1))]; ids += [0, 0]
    return make(v, f, m, ids, **kw)


def curve(pts, n=40):
    """Smooth path through points."""
    p = K.smooth_profile(pts, max(2, n // (len(pts) - 1)))
    p = np.array(p); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    u = np.linspace(0, s[-1], n)
    return [tuple(np.interp(q, s, p[:, k]) for k in range(p.shape[1])) for q in u]


def cut(o, *tools, op="DIFFERENCE"):
    for t in tools:
        K.cut(o, t, op, solver="MANIFOLD")
    return o


def halve(o, m, y=0.0, deg=42):
    """Cut the front half away; the cut faces get material m."""
    cut(o, prism([(-600, -600), (600, -600), (600, 600), (-600, 600)], -600, y, m))
    paint_cut(o, m, y)
    return shade(o, deg)


def recolour(o, m, where):
    """Material m on the faces whose centre (mm) satisfies where()."""
    me = o.data; me.materials.append(m)
    for f in me.polygons:
        if where(f.center / S):
            f.material_index = len(me.materials) - 1


def paint_cut(o, m, y=0.0):
    me = o.data
    i = me.materials.find(m.name)
    if i < 0:
        me.materials.append(m); i = len(me.materials) - 1
    n = len(me.polygons)
    c, nr, ix = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32), np.empty(n, np.int32)
    me.polygons.foreach_get("center", c); me.polygons.foreach_get("normal", nr); me.polygons.foreach_get("material_index", ix)
    ix[(np.abs(c[1::3] - y * S) < 2e-4) & (np.abs(nr[1::3]) > 0.98)] = i
    me.polygons.foreach_set("material_index", ix)
    return o


# ------------------------------------------------------------------ materials
def rounded(m, r=0.5, samples=4):
    """Shade the edges of a material as if they were rounded (r in mm): castings and cut faces never have razor edges."""
    nt = m.node_tree
    if not nt.nodes.get("edge"):
        b = nt.nodes.new("ShaderNodeBevel"); b.name = "edge"; b.samples = samples; b.inputs["Radius"].default_value = r * S
        bp = next((q for q in nt.nodes if q.type == "BUMP"), None)
        nt.links.new(b.outputs[0], (bp or nt.nodes["Principled BSDF"]).inputs["Normal"])
    return m


def m_cast():
    return rounded(K.mat("e_cast", (0.56, 0.57, 0.59), 1, 0.43, bump=(150, 0.22), wear=0.08), 0.5)


def m_fine():
    """Cast aluminium for parts shown very big: finer grain."""
    return rounded(K.mat("e_fine", (0.56, 0.57, 0.59), 1, 0.40, bump=(420, 0.10), wear=0.08), 0.6)


def m_case():
    return rounded(K.mat("e_case", (0.36, 0.37, 0.39), 1, 0.45, bump=(130, 0.28), wear=0.08), 0.6)


def m_red():
    return rounded(K.mat("e_red", (0.36, 0.010, 0.011), 0, 0.40, coat=0.25, coat_rough=0.2, bump=(190, 0.10), wear=0.12), 0.45)


def m_mach():
    return K.mat("e_mach", (0.60, 0.61, 0.63), 1, 0.27, wear=0.07)


def m_steel():
    return K.mat("e_steel", (0.52, 0.53, 0.55), 1, 0.20, wear=0.07)


def m_forged():
    return rounded(K.mat("e_forged", (0.33, 0.335, 0.35), 1, 0.36, bump=(130, 0.09), wear=0.10), 0.5)


def m_iron():
    return K.mat("e_iron", (0.30, 0.305, 0.315), 1, 0.30, wear=0.05)


def m_spring():
    return K.mat("e_spring", (0.42, 0.45, 0.52), 1, 0.26, wear=0.06)


def m_black():
    return rounded(K.mat("e_black", (0.020, 0.021, 0.023), 0, 0.42, coat=0.35, coat_rough=0.25, bump=(160, 0.10), wear=0.07), 0.5)


def m_ceramic():
    return K.mat("e_ceramic", (0.80, 0.79, 0.76), 0, 0.10, coat=1.0, coat_rough=0.04, sss=0.04, sss_rgb=(0.6, 0.5, 0.4))


def m_bronze():
    return K.mat("e_bronze", (0.72, 0.46, 0.20), 1, 0.30, wear=0.06)


def m_oil(name="e_oil", rgb=(0.95, 0.50, 0.05), dens=6.0, shine=0.0):
    """Clear golden oil: a perfectly clear liquid that swallows the blue light on its way through."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, (1, 0.86, 0.45), 0, 0.02, trans=1.0, ior=1.47)
    nt = m.node_tree
    a = nt.nodes.new("ShaderNodeVolumeAbsorption"); a.inputs["Color"].default_value = (*rgb, 1); a.inputs["Density"].default_value = dens
    e = nt.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (1.0, 0.43, 0.025, 1); e.inputs[1].default_value = shine
    s = nt.nodes.new("ShaderNodeAddShader"); nt.links.new(a.outputs[0], s.inputs[0]); nt.links.new(e.outputs[0], s.inputs[1])
    nt.links.new((s if shine else a).outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs["Volume"])
    return m


# ------------------------------------------------------------------ small node calculator (for the gas)
class Calc:
    def __init__(self, m):
        self.nt = m.node_tree; self.keys = {}

    def node(self, kind, **kw):
        n = self.nt.nodes.new("ShaderNode" + kind)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def put(self, sock, v):
        if hasattr(v, "is_output"):
            self.nt.links.new(v, sock)
        else:
            sock.default_value = v

    def key(self, name, v=0.0):
        """A number that the animation can change."""
        n = self.node("Value"); n.outputs[0].default_value = v; self.keys[name] = n.outputs[0]
        return n.outputs[0]

    def f(self, op, a, b=0.0, c=0.0, clamp=False):
        n = self.node("Math", operation=op, use_clamp=clamp)
        for s, v in zip(n.inputs, (a, b, c)):
            self.put(s, v)
        return n.outputs[0]

    def v(self, op, a, b=(0, 0, 0), out=0):
        n = self.node("VectorMath", operation=op)
        self.put(n.inputs[0], a); self.put(n.inputs[1], b)
        return n.outputs["Value" if out else "Vector"]

    def xyz(self, x=0.0, y=0.0, z=0.0):
        n = self.node("CombineXYZ")
        for s, v in zip(n.inputs, (x, y, z)):
            self.put(s, v)
        return n.outputs[0]

    def ramp(self, x, a, b, c=0.0, d=1.0, kind="SMOOTHSTEP"):
        n = self.node("MapRange", interpolation_type=kind)
        for s, v in zip(n.inputs, (x, a, b, c, d)):
            self.put(s, v)
        return n.outputs[0]

    def noise(self, p, scale, detail=4.0, rough=0.55, dist=0.0):
        n = self.node("TexNoise"); self.put(n.inputs["Vector"], p)
        n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough; n.inputs["Distortion"].default_value = dist
        return n.outputs[0]

    def colours(self, x, stops):
        n = self.node("ValToRGB"); e = n.color_ramp.elements
        while len(e) < len(stops):
            e.new(0.5)
        for q, (p, c) in zip(e, stops):
            q.position = p; q.color = (*c, 1)
        self.put(n.inputs[0], x)
        return n.outputs[0]


FLAME = [(0.0, (0.40, 0.022, 0.001)), (0.30, (1.0, 0.10, 0.003)), (0.62, (1.0, 0.25, 0.012)), (1.0, (1.0, 0.58, 0.12))]


def gas(name, fires=1, flow=False):
    """Mist, flame and smoke in one volume. Animated numbers (all in mm): fresh, smoke = how thick; top = height of the piston crown;
    ox, oz = how far the mist has moved; r0.. = size of each fire ball, hot = brightness, front = brightness of the flame edge."""
    m = D.materials.new(name); m.use_nodes = True
    c = Calc(m); nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    tc = c.node("TexCoord"); p = c.v("MULTIPLY", tc.outputs["Object"], (1 / S, 1 / S, 1 / S))
    sep = c.node("SeparateXYZ"); c.put(sep.inputs[0], p)
    off = c.xyz(c.key("ox"), c.key("oy"), c.key("oz"))
    q = c.v("ADD", p, off)
    n1 = c.noise(q, 0.062, 4, 0.55, 0.9)
    n2 = c.noise(q, 0.15, 3, 0.6, 0.6)
    n = c.f("ADD", c.f("MULTIPLY", n1, 0.68), c.f("MULTIPLY", n2, 0.32))
    inside = c.ramp(sep.outputs[2], c.key("top", -500), c.f("ADD", c.keys["top"], 1.2))
    burnt, edge = 0.0, 0.0
    if fires:
        for k in range(fires):
            at = c.xyz(*(c.key(f"{a}{k}") for a in "xyz"))
            d = c.f("ADD", c.v("DISTANCE", p, at, 1), c.f("MULTIPLY", c.f("SUBTRACT", n, 0.5), 34.0))
            r = c.key(f"r{k}", -60)
            burnt = c.f("MAXIMUM", burnt, c.ramp(d, r, c.f("SUBTRACT", r, 5.0)))
            edge = c.f("MAXIMUM", edge, c.ramp(c.f("ABSOLUTE", c.f("SUBTRACT", d, c.f("SUBTRACT", r, 4.0))), 5.5, 0.0))
    fresh = c.f("MULTIPLY", c.f("MULTIPLY", c.key("fresh"), c.ramp(n, 0.40, 0.60, 0.06, 1.0)), inside)
    smoke = c.f("MULTIPLY", c.f("MULTIPLY", c.key("smoke"), c.ramp(n, 0.40, 0.60, 0.05, 1.0)), inside)
    if fires:
        fresh = c.f("MULTIPLY", fresh, c.f("SUBTRACT", 1.0, burnt)); smoke = c.f("MULTIPLY", smoke, burnt) if flow is None else smoke
    sh = []

    def add(kind, col, dens, **kw):
        s = c.node(kind); c.put(s.inputs["Color"], col if hasattr(col, "is_output") else (*col, 1))
        c.put(s.inputs["Strength" if kind == "Emission" else "Density"], dens)
        for k, v in kw.items():
            s.inputs[k].default_value = v
        sh.append(s.outputs[0])
    add("VolumeScatter", (0.34, 0.62, 1.0), fresh, Anisotropy=0.2)
    add("VolumeAbsorption", (0.10, 0.42, 1.0), c.f("MULTIPLY", fresh, 0.40))
    add("Emission", (0.03, 0.22, 1.0), c.f("MULTIPLY", fresh, 0.13))
    add("VolumeScatter", (0.52, 0.51, 0.50), smoke, Anisotropy=0.1)
    add("VolumeAbsorption", (0.45, 0.43, 0.41), c.f("MULTIPLY", smoke, 0.45))
    if fires:
        hot, front = c.key("hot"), c.key("front")
        lumps = c.ramp(n, 0.39, 0.62)
        body = c.f("MULTIPLY", c.f("MULTIPLY", hot, burnt), c.ramp(lumps, 0, 1, 0.07, 1.0, "LINEAR"))
        add("VolumeAbsorption", (0.03, 0.02, 0.02), c.f("MULTIPLY", c.f("MULTIPLY", c.key("soot"), burnt), inside))
        rim = c.f("MULTIPLY", front, edge)
        add("Emission", c.colours(c.f("ADD", c.f("MULTIPLY", lumps, c.key("tint", 0.75)), c.f("MULTIPLY", edge, 0.45)), FLAME),
            c.f("MULTIPLY", c.f("ADD", body, rim), inside))
    out = sh[0]
    for s in sh[1:]:
        a = c.node("AddShader"); c.put(a.inputs[0], out); c.put(a.inputs[1], s); out = a.outputs[0]
    nt.links.new(out, next(q for q in nt.nodes if q.type == "OUTPUT_MATERIAL").inputs["Volume"])
    m.cycles.volume_sampling = "MULTIPLE_IMPORTANCE"

    def put(**kw):
        for k, v in kw.items():
            if k in c.keys:
                c.keys[k].default_value = v
    return m, put


# ------------------------------------------------------------------ the engine: sizes (mm)
CR, ROD, BORE = 28.0, 95.0, 33.0          # crank radius, rod length, half bore
DECK, ROOF, TILT = 146.0, 14.7, 24.0       # top of the cylinder, height of the chamber, angle of the valves
CROWN = 21.5                               # piston crown above its pin
VX, VZ = 18.0, DECK + ROOF * (1 - 18.0 / BORE)
CAM_S, CAM_R, CAM_N, CAM_W = 84.0, 14.0, 3.9, 52.5     # cam centre along the valve axis, base circle, nose, half angle
CAM_D = (CAM_R - CAM_N) / math.cos(math.radians(CAM_W))
PEAK = {-1: 98.0, 1: 622.0}                # crank angle at which the intake (-1) and exhaust (1) valve is fully open
SA, CA = math.sin(math.radians(TILT)), math.cos(math.radians(TILT))


def along(side, s, off=0.0):
    """Point (x, z) on the valve axis, s mm up from the valve head (off = to the outside)."""
    return side * (VX + SA * s + CA * off), VZ + CA * s - SA * off


def lift(side, phi):
    d = (phi - PEAK[side] + 360) % 720 - 360
    return max(0.0, CAM_D * math.cos(math.radians(d / 2)) - (CAM_R - CAM_N)) if abs(d) < 180 else 0.0


def pin_z(phi):
    a = math.radians(phi)
    return CR * math.cos(a) + math.sqrt(ROD ** 2 - (CR * math.sin(a)) ** 2)


def upright(loop, z=0.0):
    return [(x, z, y) for x, y in loop]


# ------------------------------------------------------------------ moving parts
def piston(parent=None):
    """Piston with rings and pin, origin at the pin (which lies along y)."""
    g = K.empty(parent=parent, name="piston")
    alu = K.mat("e_pist", (0.66, 0.665, 0.68), 1, 0.27, wear=0.08)
    R = BORE - 0.35
    prof = [(0, 14.6), (R - 5.0, 14.6), (R - 4.0, 13.2), (R - 3.6, 2.0), (R - 2.2, -16.4), (R - 1.2, -17.0), (R - 0.05, -16.0), (R, 4.2), (R - 0.25, 4.8), (R - 0.25, 6.0),
            (R - 3.2, 6.0), (R - 3.2, 8.6), (R - 0.2, 8.6), (R - 0.2, 10.9), (R - 3.0, 10.9), (R - 3.0, 12.5), (R - 0.2, 12.5), (R - 0.2, 14.8), (R - 3.0, 14.8), (R - 3.0, 16.4),
            (R - 0.3, 16.4), (R - 0.35, 20.8), (R - 1.1, CROWN), (22.0, CROWN), (18.0, CROWN - 0.9), (0, CROWN - 1.3)]
    verts, faces = [], []
    n = 160
    for r, z in prof:
        verts += [(r * math.cos(TAU * k / n), r * math.sin(TAU * k / n), z) for k in range(n)]
    J = len(prof)
    for j in range(J - 1):
        faces += [(j * n + k, j * n + (k + 1) % n, (j + 1) * n + (k + 1) % n, (j + 1) * n + k) for k in range(n)]
    o = make(verts, faces, rounded(alu, 0.35), smooth=30)
    boss = cyl(9.4, 54, (0, 0, 0), alu, "Y", 0)
    cut(o, boss, op="UNION")
    # flats beside the pin on both sides, the skirt stays only where it slides on the wall
    for s in (-1, 1):
        cut(o, box(38, 12, 24, (0, s * 31.8, -9.3), alu, 0))
    # skirt cut away under the pin, in an arch
    cut(o, prism(ring_pts(17.5, 64, 0, -26.5), -40, 40, alu))
    cut(o, cyl(7.1, 80, (0, 0, 0), alu, "Y", 0, verts=64))
    shade(o, 32); o.parent = g
    # rings with their gap
    iron = K.mat("e_ring", (0.30, 0.305, 0.32), 1, 0.20, wear=0.04)
    for z0, z1, gap in ((14.95, 16.25, -1.15), (11.05, 12.35, -1.95)):
        spin(rounded_rect(R - 2.9, z0, BORE - 0.02, z1, 0.25, 2), iron, gap + 0.012, gap - 0.012 + TAU, 160, parent=g)
    for z0, z1 in ((6.12, 6.75), (7.85, 8.48)):
        spin(rounded_rect(R - 2.9, z0, BORE - 0.02, z1, 0.18, 2), iron, -1.40, -1.424 + TAU, 160, parent=g)
    spin([(R - 3.1, 6.8), (R - 1, 6.8), (R - 1, 7.8), (R - 3.1, 7.8)], K.dark_metal(), 0, TAU, 160, parent=g)
    # hollow pin and its spring clips
    st = K.mat("e_pin", (0.62, 0.63, 0.65), 1, 0.13, wear=0.04)
    spin([(4.2, -25.0), (6.5, -25.0), (7.0, -24.4), (7.0, 24.4), (6.5, 25.0), (4.2, 25.0)], st, axis="Y", n=64, parent=g)
    for y in (-25.4, 25.4):
        q = spin(ring_pts(0.6, 10, 6.9, y), K.dark_metal(), 0.35, TAU - 0.35, 48, axis="Y", parent=g)
    return g


def big_rod(parent=None):
    """Connecting rod, origin at the big end, small end at (0, ROD)."""
    g = K.empty(parent=parent, name="rod")
    f = m_forged(); mach = m_mach()
    body = join(7, circ(0, 0, 17.2), bar(0, 14, 0, ROD - 8, 7.6, 5.6), circ(0, ROD, 11.6))
    full = less(0, join(1.5, body, rect(-16.6, 0, 4.2, 9.5, 1.5), rect(16.6, 0, 4.2, 9.5, 1.5)), circ(0, 0, 12.6), circ(0, ROD, 7.1))
    plate(outline(full, -26, -24, 26, ROD + 16), -3.0, 3.0, f, 0.4, g)
    inner = both(2.5, grow(body, -2.7), less(0, less(0, rect(0, 52, 9, 31.5, 4), circ(0, ROD, 15)), circ(0, 0, 21)))
    ls = outline(full, -26, -24, 26, ROD + 16) + outline(inner, -26, 0, 26, ROD)
    plate([ls[0]], -7.6, 7.6, f, 0.9, g, holes=ls[1:])
    # bearing shells, small end bush, cap joint and bolts
    spin([(11.2, -8.0), (12.7, -8.0), (12.7, 8.0), (11.2, 8.0)], m_bronze(), axis="Y", n=80, parent=g)
    o = spin([(7.02, -8.0), (8.3, -8.0), (8.3, 8.0), (7.02, 8.0)], m_bronze(), axis="Y", n=64, parent=g); o.location = mm((0, 0, ROD))
    for x in (-17.0, 17.0):
        box(9.4, 15.8, 0.35, (x * 0.98, 0, 0), K.black_plastic(), 0.02, parent=g)
        cyl(3.1, 25, (x * 1.02, 0, -0.6), m_steel(), "Z", 0.3, verts=32, parent=g)
        cyl(4.3, 4.4, (x * 1.02, 0, -11.6), m_steel(), "Z", 0.5, verts=6, parent=g)
        cyl(4.1, 2.6, (x * 1.02, 0, 10.4), m_steel(), "Z", 0.5, verts=32, parent=g)
    return g


def web_loops():
    """Crank web with counterweight, crank pin at +z."""
    fan = both(4, circ(0, 0, 47.0), join(3, bar(-60, -36, 60, -36, 30), rect(0, -4, 17, 24, 6)))
    f = join(9, fan, bar(0, 0, 0, CR, 19, 14.5))
    return outline(f, -56, -56, 56, 56), f


def cam_lobe():
    w = math.radians(CAM_W)
    p = [(CAM_R * math.cos(a), CAM_R * math.sin(a)) for a in np.linspace(w, TAU - w, 90)]
    return p + [(CAM_D + CAM_N * math.cos(a), CAM_N * math.sin(a)) for a in np.linspace(-w, w, 26)]


def valve(side, parent, at=None, tilt=TILT, whole=False):
    """Valve with spring, collar and tappet; local z = its axis, origin at the head. Returns set(lift)."""
    g = K.empty(mm(at or (side * VX, 0, VZ)), parent); g.rotation_euler = (0, side * math.radians(tilt), 0)
    mv = K.empty(parent=g)
    R = 13.2 if side < 0 else 12.0
    hot = K.mat("e_valve_in", (0.60, 0.61, 0.63), 1, 0.20, wear=0.06) if side < 0 else K.mat("e_valve_ex", (0.46, 0.40, 0.35), 1, 0.27, wear=0.08)
    neck = K.smooth_profile([(R * 0.80, 3.2), (R * 0.50, 5.6), (3.6, 9.5), (2.6, 15.0), (2.5, 24.0)], 7)
    K.lathe([(r * S, z * S) for r, z in [(0, 0.3), (R * 0.62, 0.3), (R * 0.70, 0), (R - 0.5, 0), (R, 0.5), (R, 1.3)] + neck + [(2.5, 64), (2.3, 64.4), (2.3, 65.6), (2.5, 66), (2.5, 68.6), (0, 68.8)]],
            m=hot, parent=mv, seg=72, smooth=40)
    K.lathe([(r * S, z * S) for r, z in [(2.6, 61.5), (4.2, 61.6), (9.6, 61.6), (10.2, 62.2), (10.2, 63.0), (9.6, 63.6), (6.2, 64.6), (4.6, 67.0), (2.6, 67.2)]], m=m_steel(), parent=mv, seg=64)
    # tappet, cut open like the housing
    if whole:
        spin([(0, 66.8), (10.2, 66.8), (10.6, 63.0), (11.3, 63.0), (11.6, 63.4), (11.6, 69.4), (11.0, 70.0), (0, 70.0)], m_steel(), parent=mv)
    else:
        spin([(0, 68.9), (10.0, 68.9), (10.4, 68.0), (10.4, 55.0), (11.3, 55.0), (11.6, 55.4), (11.6, 69.4), (11.0, 70.0), (0, 70.0)], m_steel(), 0, PI, 60, cut=m_mach(), parent=mv)
    base = 38.0
    sp = K.empty((0, 0, base * S), g)
    L0 = 61.4 - base
    turns, per = 6.2, 40
    pts = []
    for i in range(int(turns * per) + 1):
        t = i / per
        z = 1.3 + (L0 - 2.6) * (np.interp(t, [0, 0.8, turns - 0.8, turns], [0, 0.055, 0.945, 1]))
        a = TAU * t - 1.0
        pts.append(mm((7.9 * math.cos(a), 7.9 * math.sin(a), z)))
    K.tube(pts, 1.35 * S, m_spring(), smooth_path=False, parent=sp)
    # seat of the spring, guide and valve seat (fixed)
    spin([(3, base - 1.4), (11.5, base - 1.4), (11.5, base), (3, base)], m_steel(), 0, PI, 60, cut=m_steel(), parent=g)
    spin([(2.62, 19.0), (4.6, 19.0), (5.2, 21.0), (5.2, 41.0), (4.6, 42.5), (2.62, 42.5)], m_bronze(), 0, PI, 40, cut=m_bronze(), parent=g)
    spin([(R - 1.6, 1.0), (R + 1.7, -0.4), (R + 1.7, 5.0), (R - 1.4, 5.0)], m_iron(), 0, PI, 60, cut=m_mach(), parent=g)

    def put(h):
        mv.location = mm((0, 0, -h)); sp.scale = (1, 1, (L0 - h) / L0)
    return g, put


def cam(side, parent, y0=-6.5, y1=6.5, shaft=(-9.5, 31)):
    x, z = along(side, CAM_S)
    g = K.empty(mm((x, 0, z)), parent)
    lobe = K.mat("e_lobe", (0.72, 0.73, 0.75), 1, 0.30, wear=0.06)
    plate([cam_lobe()], y0, y1, lobe, 0.7, g)
    cyl(8.2, shaft[1] - shaft[0], (0, sum(shaft) / 2, 0), m_forged(), "Y", 0.8, parent=g)
    cyl(3.0, 0.8, (0, shaft[0] - 0.1, 0), K.dark_metal(), "Y", 0.1, verts=32, parent=g)
    aim_ = math.atan2(-CA, -side * SA)

    def put(phi):
        g.rotation_euler = (0, -(aim_ - math.radians((phi - PEAK[side]) / 2)), 0)
    return g, put


def plug_body(parent):
    """Spark plug, origin at its seat, tip downwards."""
    st = K.mat("e_plugst", (0.70, 0.71, 0.72), 1, 0.29, wear=0.07)
    L = lambda pr, m, **kw: K.lathe([(r * S, z * S) for r, z in pr], m=m, parent=parent, **kw)   # noqa: E731
    th = [(4.3, -20.6), (4.6, -20.4)]
    z = -19.8
    while z < -2.6:
        th += [(4.98, z), (4.98, z + 0.18), (4.42, z + 0.50), (4.42, z + 0.62)]; z += 1.0
    L([(3.6, -19.0), (3.6, -20.6)] + th + [(4.3, -2.0), (4.3, -1.6), (7.0, -1.5), (7.2, -0.8), (6.4, 0.0), (7.2, 0.3), (7.6, 1.2), (7.6, 3.4), (7.0, 4.0)], st, seg=72, smooth=28)
    hx = K.extrude([(8.6 * S * math.cos(TAU * i / 6), 8.6 * S * math.sin(TAU * i / 6)) for i in range(6)], 8.0 * S, st, 0.0, mm((0, 0, 8.0)))
    cut(hx, spin([(0, 3.9), (7.5, 3.9), (8.8, 5.0), (8.8, 11.0), (7.5, 12.1), (0, 12.1)], st, n=96), op="INTERSECT"); shade(hx, 20); hx.parent = parent
    rounded(st, 0.25)
    L([(7.5, 11.8), (7.4, 13.4), (6.8, 14.6), (5.8, 15.0)], st, seg=72)
    ins = [(5.7, 14.0), (5.6, 17.0)]
    for i in range(4):
        q = 18.5 + 4.0 * i
        ins += [(5.55, q), (5.9, q + 0.8), (5.9, q + 1.6), (5.2, q + 2.4), (5.1, q + 3.2)]
    ins += [(5.0, 36), (4.4, 42.0), (3.6, 43.0), (0, 43.0)]
    L(ins, m_ceramic(), seg=72, smooth=50)
    L([(2.6, 42.6), (2.6, 44.4), (1.9, 45.0), (1.9, 46.2), (2.9, 47.0), (3.1, 48.2), (3.1, 50.2), (2.4, 51.4), (0, 51.6)], st, seg=48)
    L([(0, -23.2), (1.0, -23.2), (1.9, -22.2), (2.5, -20.0), (2.9, -17), (2.9, -14)], K.mat("e_nose", (0.72, 0.66, 0.58), 0, 0.45), seg=48, smooth=60)
    L([(0, -25.0), (0.95, -25.0), (1.1, -24.8), (1.1, -22), (0, -22)], K.mat("e_elec", (0.55, 0.53, 0.50), 1, 0.30), seg=32)
    # earth electrode: flat strip, bent over the tip
    path = [(4.1, -20.0), (4.15, -23.0), (4.1, -25.6), (3.6, -27.1), (2.6, -27.75), (1.0, -27.8), (-1.2, -27.8)]
    sweep(curve(path, 30), lambda i: rounded_rect(-0.65, -1.25, 0.65, 1.25, 0.25, 2), K.mat("e_elec", (0.55, 0.53, 0.50), 1, 0.30), parent=parent)
    return parent


# ------------------------------------------------------------------ the cut-open engine
def cut_engine():
    """Builds the whole cut-open engine. Returns pose(phi, **gas numbers)."""
    g = K.empty(name="eng")
    red, cast, case, mach = m_red(), m_cast(), m_case(), m_mach()

    def fixed(o, y=0.0):
        paint_cut(o, red, y); o.parent = g
        return shade(o, 40)

    # ---- crankcase: round housing with sump, mounting ears and the rear bearing wall
    out = join(8, circ(0, 0, 63), rect(0, 46, 49, 24.5, 5), rect(0, -52, 50, 17, 7), bar(-46, -34, -67, -44, 13, 8.5), bar(46, -34, 67, -44, 13, 8.5), bar(48, 32, 66, 38, 14, 8.5))
    o = prism(outline(out, -80, -78, 80, 80)[0], 0, 46, case)
    cav = join(5, circ(0, 0, 54), rect(0, 40, 39, 24, 2), rect(0, -46, 38, 15, 6))
    cavl = outline(cav, -62, -66, 62, 72)[0]
    cut(o, prism(cavl, -1, 33, case), cyl(36.7, 40, (0, 0, 60), case, "Z", 0, verts=96))
    for x, z in ((-67, -44), (67, -44), (66, 38)):
        cut(o, cyl(4.6, 120, (x, 0, z), case, "Y", 0, verts=40))
    fixed(o)
    for x, z in ((-67, -44), (67, -44), (66, 38)):
        spin([(3.4, -0.6), (4.7, -0.6), (4.7, 46), (3.4, 46)], mach, axis="Y", n=40, parent=g).location = mm((x, 0, z))
    # rear main bearing in its boss, ribs to the wall
    spin([(16, 32.9), (31, 32.9), (29, 27.5), (27.2, 26.8), (16, 26.8)], case, axis="Y", parent=g)
    spin([(20.5, 26.6), (25.6, 26.6), (25.6, 33), (20.5, 33)], m_steel(), axis="Y", parent=g)
    for k in range(9):
        q = K.sphere(3.0 * S, mm((18.4 * math.cos(TAU * k / 9), 29, 18.4 * math.sin(TAU * k / 9))), m_steel(), seg=20, parent=g)
    for a in range(20, 380, 40):
        a = math.radians(a)
        box(24, 4.5, 3.4, (41 * math.cos(a), 31.2, 41 * math.sin(a)), case, 1.0, (0, -a, 0), g)
    # oil in the sump, drain plug below
    pool = both(0, grow(cav, -0.15), rect(0, -100, 70, 50.0))
    prism(outline(pool, -60, -66, 60, -40)[0], 0.4, 32.8, m_oil(), parent=g, smooth=30)
    cyl(6.5, 5, (0, 14, -71), m_steel(), "Z", 0.6, verts=6, parent=g)
    # ---- cylinder: iron liner in a finned aluminium barrel
    iron, edge = m_iron(), K.mat("e_linercut", (0.42, 0.43, 0.45), 1, 0.33, wear=0.05)
    spin([(BORE, 57), (36.4, 57), (36.4, DECK - 0.2), (BORE, DECK - 0.2)], K.mat("e_bore", (0.50, 0.505, 0.52), 1, 0.25, wear=0.06), 0, PI, 90, cut=edge, parent=g)

    def fin(hx, hy, e=7):
        return lambda a: (np.abs(np.cos(a) / hx) ** e + np.abs(np.sin(a) / hy) ** e) ** (-1 / e)
    prof = [(36.6, 70.9), (36.6, DECK - 0.2), (fin(48, 45), DECK - 0.2), (fin(48, 45), DECK - 4.5), (42, DECK - 6)]
    zf = [134.0 - 7.6 * k for k in range(8)]
    for z in zf:
        w = 66.0
        prof += [(42, z + 1.9), (43.5, z + 1.45), (fin(w, 50), z + 0.75), (fin(w + .4, 50.4), z), (fin(w, 50), z - 0.75), (43.5, z - 1.45), (42, z - 1.9)]
    prof += [(42, 76.6), (fin(49, 45), 75.6), (fin(49, 45), 70.9)]
    o = spin(prof, cast, 0, PI, 110, cut=red, parent=g)
    # ---- cylinder head
    L_, R_ = [along(s, CAM_S) for s in (-1, 1)]
    port = {-1: [(*along(-1, -3),), (*along(-1, 4),), (*along(-1, 12),), (-31, 167.2), (-45, 168.2), (-70, 168.5)],
            1: [(*along(1, -3),), (*along(1, 4),), (*along(1, 12),), (31, 166.8), (45, 166.4), (70, 163.5)]}
    tower = [bar(*along(s, 34), *along(s, CAM_S), 18, 27.5) for s in (-1, 1)]
    hf = join(5, rect(0, 166, 46, 20.0, 1), *tower, rect(0, 207, 46, 21, 2), bar(-34, 167.8, -60, 168.5, 14.4), bar(34, 166.6, 60, 164, 14.0))
    hf = join(0.8, hf, *[rect(0, z, 66, 1.0, 0.8) for z in (149.2,)], *[rect(s * 68, 168.5 if s < 0 else 163.5, 2.6, 17, 1.5) for s in (-1, 1)], rect(-64, 168.5, 6, 14.4), rect(64, 163.5, 6, 14.0))
    hf = both(0, hf, rect(0, 187, 90, 41.0))
    o = prism(outline(hf, -92, 141, 92, 233, 1.5, 1.2)[0], 0, 42, cast)
    tools = [prism([(-BORE, 145), (BORE, 145), (BORE, DECK), (0, DECK + ROOF), (-BORE, DECK)], -5, 29, cast)]
    for s in (-1, 1):
        pth = curve(port[s], 40); r = 10.4 if s < 0 else 9.6
        tools.append(sweep(pth + [(s * 90, pth[-1][1] + (0.6 if s < 0 else -1.6))], lambda i, r=r: ring_pts(r, 40), cast))
        x, z = along(s, 0)
        rt = (0, s * math.radians(TILT), 0)
        tools.append(spin([(0, 36.4), (12.0, 36.4), (12.0, 95), (0, 95)], cast, n=64, loc=(x, 0, z), rot=rt))
        tools.append(spin([(0, 18), (5.2, 18), (5.2, 40), (0, 40)], cast, n=40, loc=(x, 0, z), rot=rt))
        tools.append(prism(ring_pts(23.0, 80, *along(s, CAM_S)), -5, 31, cast))
    tools.append(spin([(0, 178), (9.6, 178), (9.6, 295), (0, 295)], cast, n=64))
    tools.append(spin([(0, 145), (5.0, 145), (5.0, 185), (0, 185)], cast, n=64))
    cut(o, *tools)
    fixed(o)
    # ---- cam cover
    cf = join(9, circ(*L_, 27.0), circ(*R_, 27.0), rect(0, 231, 48, 14, 4))
    cf = less(3.0, cf, circ(0, 257, 13.5))
    cf = both(0, join(0.5, cf, rect(0, 230.8, 80.5, 2.0, 0.6)), rect(0, 329.4, 200, 100))
    o = prism(outline(cf, -92, 223, 92, 263, 1.5, 1.2)[0], 0, 41, m_black())
    cut(o, *[prism(ring_pts(23.0, 80, *q), -5, 31, m_black()) for q in (L_, R_)], spin([(0, 178), (9.6, 178), (9.6, 295), (0, 295)], cast, n=64))
    fixed(o)
    recolour(o, cast, lambda c: min(np.hypot(c[0] - q[0], c[2] - q[1]) for q in (L_, R_)) < 23.2 and c[1] > 0.1)
    gk = prism([(-79.5, 228), (79.5, 228), (79.5, 229.4), (-79.5, 229.4)], 0.3, 40.5, K.rubber())
    cut(gk, *[prism(ring_pts(23.0, 80, *q), -5, 31, m_black()) for q in (L_, R_)], spin([(0, 178), (9.6, 178), (9.6, 295), (0, 295)], cast, n=64)); gk.parent = g
    # ---- intake: rubber joint and throttle body; exhaust: chrome pipe
    pipe(g, [(-71, 168.5), (-80, 168.9), (-92, 170)], 10.5, 14.4, K.rubber(), red=K.mat("e_rubcut", (0.05, 0.05, 0.055), 0, 0.6))
    for x in (-76, -88):
        pipe(g, [(x - 1.6, 169.2), (x + 1.6, 169)], 14.4, 15.7, m_steel())
    pipe(g, [(-90, 169.8), (-104, 171.1), (-121, 172.6)], 10.6, 14.4, cast, red=red)
    pipe(g, [(-121, 172.6), (-125, 173), (-129, 173.3)], 12.2, 17.5, cast, red=red, flare=2.0)
    a = K.empty(mm((-106, 0, 171.2)), g); a.rotation_euler = (0, math.radians(10), 0)
    cyl(10.3, 1.1, (0, 0, 0), K.mat("e_fly", (0.62, 0.50, 0.30), 1, 0.42), "Z", 0.3, parent=a); cyl(1.9, 26, (0, 4, 0), m_steel(), "Y", 0.3, verts=32, parent=a)
    ex = curve([(71, 163.5), (82, 162.2), (96, 155), (105, 140), (108, 122), (109, 96)], 60)
    pipe(g, ex, 9.7, 12.2, K.mat("e_exh", (0.66, 0.62, 0.56), 1, 0.13, wear=0.06), red=mach)
    # ---- moving parts
    vs = {s: valve(s, g)[1] for s in (-1, 1)}
    cs = {s: cam(s, g)[1] for s in (-1, 1)}
    for s in (-1, 1):
        x, z = along(s, CAM_S)
        spin([(8.4, 19), (17, 19), (17, 31), (8.4, 31)], cast, axis="Y", n=60, parent=g).location = mm((x, 0, z))
    crank = K.empty(parent=g)
    loops, wf = web_loops()
    plate(loops, 9.5, 24.5, m_forged(), 1.4, crank)
    spin([(0, 24), (17, 24), (17, 60), (0, 60)], mach, axis="Y", parent=crank)
    spin([(13.5, 8.9), (17.6, 8.9), (17.6, 10), (13.5, 10)], mach, axis="Y", parent=crank).location = mm((0, 0, CR))
    spin([(0, -10.6), (2.8, -10.6), (2.8, -12.4), (10.4, -12.4), (11.1, -11.6), (11.1, 12), (0, 12)], m_steel(), axis="Y", parent=crank, n=64).location = mm((0, 0, CR))
    spin([(0, 8.0), (10, 8.0), (10.5, 8.6), (10.5, 12), (0, 12)], m_steel(), axis="Y", parent=crank, n=64)
    rod = big_rod(g); pis = piston(g)
    pl = K.empty(mm((0, 0, 178)), g); plug_body(pl)
    spin([(3.3, 47), (3.6, 46), (7.4, 46), (7.8, 47), (7.8, 79), (7.0, 81), (0, 81)], K.rubber(), parent=pl, n=64)
    K.tube([mm((0, 0, 78)), mm((0, 3, 88)), mm((3, 14, 96)), mm((9, 32, 97)), mm((16, 50, 84)), mm((20, 58, 60))], 3.4 * S, K.rubber(), parent=pl)
    # ---- gas
    chamber = [(-BORE + .1, 60), (BORE - .1, 60), (BORE - .1, DECK), (0, DECK + ROOF), (-BORE + .1, DECK)]
    mg, gset = gas("e_gas", 5)
    dom = prism(chamber, 0.25, 32.2, mg, parent=g, weld=False)
    sets = {}
    for s in (-1, 1):
        mp, sets[s] = gas(f"e_port{s}", 0)
        pth = curve(port[s], 40)[4:]
        far = [(-90, 169.8), (-110, 171.6), (-128, 173.2)] if s < 0 else ex[2:]
        r = 10.2 if s < 0 else 9.5
        sweep(pth + list(far), lambda i, r=r: [(r * math.cos(a), 0.3 + (r - .3) * math.sin(a)) for a in np.linspace(0, PI, 24)], mp, parent=g)
        sets[s](top=-900)
    drops = Droplets(g, [(-128, 173.2), (-110, 171.6), (-90, 169.8)] + [p[:2] for p in port[-1]][::-1][:-1])
    fire = K.point(mm((0, 6, 150)), 0.0, (1.0, 0.24, 0.035), 0.06); fire.parent = g
    spark = Spark(pl)

    def pose(phi, **kw):
        zp = pin_z(phi); a = math.radians(phi)
        crank.rotation_euler = (0, a, 0)
        px, pz = CR * math.sin(a), CR * math.cos(a)
        rod.location = mm((px, 0, pz)); rod.rotation_euler = (0, math.atan2(-px, zp - pz), 0)
        pis.location = mm((0, 0, zp))
        for s in (-1, 1):
            vs[s](lift(s, phi)); cs[s](phi)
        gset(top=zp + CROWN - 0.6, **kw)
        sets[-1](**{k[3:]: v for k, v in kw.items() if k.startswith("in_")})
        sets[1](**{k[3:]: v for k, v in kw.items() if k.startswith("ex_")})
        drops(phi, zp + CROWN)
        fire.data.energy = kw.get("light", 0.0); fire.location = mm((0, 5, (zp + CROWN + DECK + 8) / 2))
        spark(kw.get("spark", 0.0), int(phi / 4))
    pose.group = g
    return pose


def pipe(g, path, r0, r1, m, red=None, flare=0.0):
    """Half pipe (cut open at y = 0) along a path."""
    path = [tuple(p) for p in path]
    n = 24
    N = len(path)

    def sect(i):
        k = flare * (i / (N - 1))
        a = np.linspace(0, PI, n)
        return [((r1 + k) * math.cos(q), (r1 + k) * math.sin(q)) for q in a] + [((r0 + k) * math.cos(q), (r0 + k) * math.sin(q)) for q in a[::-1]]
    o = sweep(path, sect, m, parent=g)
    if red:
        paint_cut(o, red)
    return shade(o, 40)


class Droplets:
    """Fine petrol droplets riding on the fresh air: in through the port, past the valve, squeezed by the piston, gone at the spark."""
    def __init__(self, parent, path, n=170):
        m = K.mat("e_drop", (0.45, 0.72, 1.0), 0, 0.12, coat=1.0, emis=(0.25, 0.55, 1.0), power=0.9)
        me = K.ico(1.0 * S, (0, 0, 0), m, 2).data
        D.objects.remove(next(o for o in D.objects if o.data is me), do_unlink=True)
        r = np.random.default_rng(11)
        self.path = np.array(curve(path, 60)); self.o = []
        for i in range(n):
            o = D.objects.new("drop", me); K.link(o, parent); o["nofit"] = 1; self.o.append(o)
        self.start = 4 + 180 * (np.arange(n) + r.uniform(0, 1, n)) / n
        self.size = r.uniform(0.35, 0.85, n)
        a, q = r.uniform(0, PI, n), np.sqrt(r.uniform(0, 1, n))
        self.across = np.stack([q * np.cos(a), q * np.sin(a)], 1)                    # place in the port
        x = r.uniform(-0.92, 0.92, n)
        self.to = np.stack([x * BORE, 1 + r.uniform(0, 1, n) ** 1.6 * 0.9 * np.sqrt(1 - x * x) * BORE, r.uniform(0.06, 0.92, n)], 1)
        self.wob = r.uniform(0, TAU, (n, 3))

    def __call__(self, phi, crown):
        for i, o in enumerate(self.o):
            t = (phi - self.start[i]) / 34
            if t <= 0 or phi > 356:
                o.hide_render = True
                continue
            o.hide_render = False
            k = min(1.0, t) * 59; j = min(58, int(k)); p = self.path[j] + (self.path[j + 1] - self.path[j]) * (k - j)
            sq = 1 - 0.55 * max(0, min(1, t) - 0.75) * 4 * 0.6
            a = np.array([p[0], 0.8 + 7.6 * self.across[i, 1], p[1] + 7.6 * sq * self.across[i, 0]])
            if t > 1:
                w = min(1.0, (t - 1) / 1.5); w = w * (2 - w)
                x, y, h = self.to[i]
                roof = DECK + ROOF * (1 - abs(x) / BORE)
                b = np.array([x, y, crown + 1.5 + h * (roof - crown - 3.0)]) + 1.6 * np.sin(self.wob[i] + phi * 0.045) * np.array([1, 0, 0.4])
                a = a + (b - a) * w
                a[0] = np.clip(a[0], -BORE + 1.5, BORE - 1.5) if a[2] < DECK else a[0]
                a[2] = max(a[2], crown + 0.8)
            o.location = mm(a)
            s = self.size[i] * min(1, t * 8) * (1 if phi < 318 else max(0.02, (356 - phi) / 38))
            o.scale = (s, s, s)


class Spark:
    """Blue-white electric arc between the electrodes of a plug, with a small light."""
    def __init__(self, parent, power=1.0, n=6, thick=0.17, halo=0.0):
        core = K.glow("spark", (0.62, 0.78, 1.0), 170)
        self.k = power; self.arcs = []
        rnd = np.random.default_rng(4)
        for i in range(n):
            x = rnd.uniform(-0.5, 0.5); pts = []
            for j in range(9):
                t = j / 8
                w = math.sin(PI * t)
                pts.append(mm((x + w * rnd.uniform(-0.55, 0.55) - w * 0.4, -0.5 + w * rnd.uniform(-1.8, 0.0), -24.9 - 2.3 * t)))
            o = K.tube(pts, thick * S, core, parent=parent, smooth_path=False); o["nofit"] = 1
            self.arcs.append(o)
        if halo:
            m = D.materials.new("halo"); m.use_nodes = True; c = Calc(m); m.node_tree.nodes.remove(m.node_tree.nodes["Principled BSDF"])
            q = c.v("MULTIPLY", c.node("TexCoord").outputs["Object"], (1 / S, 1 / S, 1 / S))
            f = c.f("POWER", c.ramp(c.v("LENGTH", q, out=1), halo, 0.0, kind="LINEAR"), 3.0)
            self.h = c.key("on")
            e, a, s_ = c.node("Emission"), c.node("VolumeAbsorption"), c.node("AddShader")
            c.put(e.inputs[0], (0.10, 0.30, 1.0, 1)); c.put(e.inputs[1], c.f("MULTIPLY", c.f("MULTIPLY", f, self.h), 120.0))
            c.put(a.inputs[0], (0.2, 0.4, 0.9, 1)); c.put(a.inputs[1], c.f("MULTIPLY", c.f("MULTIPLY", f, self.h), 7.0))
            c.put(s_.inputs[0], e.outputs[0]); c.put(s_.inputs[1], a.outputs[0])
            c.put(next(x for x in m.node_tree.nodes if x.type == "OUTPUT_MATERIAL").inputs["Volume"], s_.outputs[0])
            b = K.ico(halo * S, mm((0, 0, -26)), m, 3, parent); b["nofit"] = 1
        self.l = K.point(mm((0, -2.0, -26)), 0, (0.55, 0.72, 1.0), 0.01); self.l.parent = parent

    def __call__(self, on, k=0):
        for i, o in enumerate(self.arcs):
            o.hide_render = not (on > 0 and i in (k % len(self.arcs), (k * 3 + 1) % len(self.arcs)))
        self.l.data.energy = self.k * on
        if hasattr(self, "h"):
            self.h.default_value = on


def cycle(phi):
    """How the gas looks at a crank angle (0..720)."""
    w = lambda a, b: float(np.clip((phi - a) / (b - a), 0, 1))                        # noqa: E731
    e = lambda a, b: w(a, b) ** 2 * (3 - 2 * w(a, b))                                  # noqa: E731
    vol = (pin_z(0) - pin_z(phi) + 7) / 63
    k = dict(ox=0.55 * phi, oz=0.25 * phi - (pin_z(phi) - 128) * 0.5, x0=0.0, y0=0.0, z0=152.0)
    k["fresh"] = 0.0 if phi >= 420 else 13.0 * e(4, 50) * (0.7 + 0.3 / max(vol, 0.18)) * (1 - e(385, 415))
    k["r0"] = -30 + 0 * phi if phi < 348 else -20 + 105 * w(348, 420) ** 0.8
    k["hot"] = 38 * e(350, 366) * (1 - 0.94 * e(380, 530)) * (1 - e(505, 560))
    k["front"] = 26 * e(348, 358) * (1 - e(380, 405))
    k["tint"] = 0.95 - 0.55 * e(390, 520)
    k["smoke"] = 17.0 * e(430, 535) * (1 - e(690, 716))
    k["soot"] = 17.0 * e(350, 366) * (1 - e(440, 545))
    k["light"] = 2.6 * e(350, 366) * (1 - 0.93 * e(372, 520))
    k["spark"] = 1.0 if 342 <= phi <= 362 else 0.0
    k["in_fresh"] = 34.0 * e(0, 26) * (1 - e(190, 222)); k["in_ox"] = -1.7 * phi; k["in_oz"] = 0.3 * phi
    k["ex_smoke"] = 60.0 * e(515, 548) * (1 - e(690, 716)); k["ex_ox"] = -1.7 * phi; k["ex_oz"] = 0.9 * phi
    return k


ENG_CAM = dict(dist=9.0, height=1.9, look=(0, 0, 0.9))


@prop("eng_run", loop=True, frames=120, yaw=-17, tags="cut-open four-stroke engine running", cam=ENG_CAM)
def eng_run():
    pose = cut_engine()
    return lambda u: pose((u % 1.0) * 720, **cycle((u % 1.0) * 720))


def one_stroke(a, **floor):
    """One stroke of the cut-open engine: u = 0..1 is 180 degrees from crank angle a. floor = gas that must stay visible to the end."""
    pose = cut_engine()

    def anim(u):
        phi = a + 180 * min(0.9999, u); k = cycle(phi)
        for q, v in floor.items():
            k[q] = max(k[q], v)
        pose(phi, **k)
    return anim


STROKE = dict(frames=60, yaw=-17, cam=ENG_CAM)


@prop("eng_intake", tags="intake stroke: valve open, blue mixture flows in, piston goes down", **STROKE)
def eng_intake():
    return one_stroke(0, in_fresh=20.0)


@prop("eng_compression", tags="compression stroke: both valves shut, mixture squeezed, spark at the end", **STROKE)
def eng_compression():
    return one_stroke(180)


@prop("eng_power", tags="power stroke: burning gas pushes the piston down", **STROKE)
def eng_power():
    return one_stroke(360)


@prop("eng_exhaust", tags="exhaust stroke: grey burnt gas pushed out", **STROKE)
def eng_exhaust():
    return one_stroke(540, ex_smoke=34.0, smoke=9.0)


@prop("eng_knock", tags="engine knock: several flame fronts collide", **STROKE)
def eng_knock():
    pose = cut_engine()
    fires = [(0.0, 3.0, 0.90, 346, 0.85), (-29.0, 3.0, 0.20, 349, 1.0), (28.0, 3.0, 0.35, 353, 1.0), (12.0, 2.0, 0.02, 366, 0.7), (-10.0, 2.0, 0.05, 372, 0.6)]

    def anim(u):
        phi = 360 + 180 * min(0.9999, u); k = cycle(phi)
        crown = pin_z(phi) + CROWN
        for i, (x, y, h, t0, v) in enumerate(fires):
            roof = DECK + ROOF * (1 - abs(x) / BORE)
            k.update({f"x{i}": x, f"y{i}": y, f"z{i}": crown + 1 + h * (roof - crown - 2), f"r{i}": -6 + v * 0.30 * max(0.0, phi - t0) - (0 if phi > t0 else 40)})
        g = 1 - float(np.clip((phi - 425) / 55, 0, 1))
        k["fresh"] = 26.0 * g
        k["front"] = 26.0 * g
        k["hot"] = max(12.0, k["hot"] * 0.55) if phi < 430 else k["hot"]
        k["soot"] = max(k["soot"], 17.0 * g)
        k["spark"] = 1.0 if phi < 364 else 0.0
        shake = 0.9 * float(np.clip((phi - 364) / 6, 0, 1)) * math.exp(-max(0, phi - 370) / 55)
        pose(phi, **k)
        pose.group.location = mm((shake * math.sin(phi * 1.9), 0, 0.7 * shake * math.sin(phi * 2.7 + 1)))
    return anim


# ------------------------------------------------------------------ the parts, one by one
def enlarge(k, tilt=(0, 0, 0), loc=(0, 0, 0)):
    """Group that makes a small part about 2 units big."""
    g = K.empty(loc, name="big"); g.scale = (k, k, k); g.rotation_euler = tuple(math.radians(a) for a in tilt)
    return g


@prop("eng_piston", swing=18, yaw=-24, tags="piston with rings, pin and connecting rod", cam=dict(dist=9, height=3.0, look=(0, 0, 0.9)))
def eng_piston():
    g = enlarge(2.55)
    rod = big_rod(g)
    p = piston(g); p.location = mm((0, 0, ROD)); p.rotation_euler = (0, math.radians(7), 0)


@prop("eng_crankshaft", swing=18, yaw=-28, tags="forged crankshaft with counterweights, crank pin and gear", cam=dict(dist=9, height=2.6, look=(0, 0, 0.5)))
def eng_crankshaft():
    g = enlarge(2.1, (0, 0, 90))
    crank_full(g)


def crank_full(g, pin=True):
    """Whole crankshaft along y, crank pin at +z."""
    f, mach, st = m_forged(), m_mach(), m_steel()
    loops, wf = web_loops()
    hole = [ring_pts(4.2, 32, x, -33) for x in (-19, 19)]
    for y0, y1 in ((-24.5, -9.8), (9.8, 24.5)):
        plate(loops, y0, y1, f, 1.6, g, holes=hole)
        s = 1 if y0 > 0 else -1
        spin([(13, s * 8.9), (17.8, s * 8.9), (17.8, s * 10), (13, s * 10)][::s], mach, axis="Y", parent=g).location = mm((0, 0, CR))
        spin([(12, s * 24.3), (19.5, s * 24.3), (19.5, s * 25.7), (12, s * 25.7)][::s], mach, axis="Y", parent=g)
    if pin:
        spin([(0, -10), (11.6, -10), (11.0, -8.6), (11.0, 8.6), (11.6, 10), (0, 10)], st, axis="Y", parent=g).location = mm((0, 0, CR))
        for s in (-1, 1):
            spin([(3.2, s * 24.2), (11.6, s * 24.2), (11.6, s * 25.0), (11.0, s * 25.4), (3.6, s * 25.4), (3.2, s * 25.0)][::s], st, axis="Y", parent=g, n=64).location = mm((0, 0, CR))
            cyl(3.3, 1.0, (0, s * 24.6, CR), K.black_plastic(), "Y", 0, verts=40, parent=g)
    # left end: journal, taper with key, thread
    prof = [(0, -96), (4.6, -96), (5.2, -95.4)]
    y = -95.0
    while y < -83:
        prof += [(5.6, y), (5.6, y + 0.2), (4.9, y + 0.62), (4.9, y + 0.75)]; y += 1.25
    prof += [(4.8, -82), (4.8, -80), (7.6, -79.4), (7.8, -79), (10.6, -54), (10.6, -52.5), (12.6, -52), (12.9, -51.6), (12.9, -25), (0, -25)]
    o = spin(prof, st, axis="Y", parent=g, smooth=28)
    box(3.0, 15, 4, (0, -67, 8.9), K.dark_metal(), 0.5, rot=(math.radians(6.4), 0, 0), parent=g)
    # right end: journal, drive gear, splines, thread
    spin([(0, 25), (12.9, 25), (12.9, 51), (12.4, 51.6), (9.8, 52), (9.8, 60), (0, 60)], st, axis="Y", parent=g)
    from props_a import gear_pts
    o = K.extrude([(x * S, z * S) for x, z in gear_pts(22, 19)], 11 * S, K.mat("e_gear", (0.50, 0.505, 0.52), 1, 0.24, wear=0.06), 0.5 * S, mm((0, 41, 0)), (PI / 2, 0, 0), g, holes=[[mm(p) for p in ring_pts(12.7, 48)]])
    K.torus(15.0 * S, 0.8 * S, mm((0, 35.4, 0)), mach, "Y", g)
    sp = []
    for k in range(14):
        for u, r_ in ((0.05, 8.0), (0.40, 8.0), (0.50, 9.7), (0.95, 9.7)):
            a = (k + u) * TAU / 14; sp.append((r_ * math.cos(a), r_ * math.sin(a)))
    K.extrude([mm(p) for p in sp], 22 * S, st, 0.35 * S, mm((0, 63, 0)), (PI / 2, 0, 0), g, smooth=25)
    prof = [(0, 73), (6.6, 73), (6.6, 75)]
    y = 75.0
    while y < 86:
        prof += [(6.6, y), (6.6, y + 0.2), (5.9, y + 0.62), (5.9, y + 0.75)]; y += 1.25
    spin(prof + [(6.0, 87.2), (5.2, 88), (0, 88)], st, axis="Y", parent=g, smooth=28)
    cyl(1.6, 1.0, (0, -38, -12.6), K.black_plastic(), "Z", 0, verts=24, parent=g)


@prop("eng_valves", loop=True, frames=96, yaw=-34, ground=False, tags="camshaft turning, pushing two valves against their springs", cam=dict(dist=9, height=1.9, look=(0, 0, 0.9)))
def eng_valves():
    g = enlarge(2.5)
    cast, red, st = m_fine(), m_red(), m_steel()
    xs = {-1: -24.0, 1: 24.0}
    o = prism(rounded_rect(-52, 0.4, 52, 37.0, 3, 5), 0, 36, cast)
    tools = []
    for s, x in xs.items():
        R = 13.2 if s < 0 else 12.0
        bowl = K.smooth_profile([(R + 1.8, -1), (R - 1.0, 4.5), (R - 1.4, 9), (R - 1.8, 15), (R - 5, 21), (0.0, 23.5)], 6)
        tools.append(spin([(0, -1)] + bowl, cast, n=64, loc=(x, 0, 0)))
        tools.append(cyl(8.4, 60, (x, 30, 13.0), cast, "Y", 0))
        tools.append(spin([(0, 18), (5.2, 18), (5.2, 40), (0, 40)], cast, n=40, loc=(x, 0, 0)))
    cut(o, *tools); paint_cut(o, red); shade(o, 40); o.parent = g
    vs = {s: valve(s, g, (x, 0, 0), 0, True)[1] for s, x in xs.items()}
    # camshaft across the picture
    c = K.empty(mm((0, 0, CAM_S)), g); c2 = K.empty(parent=c); c2.rotation_euler = (0, 0, -PI / 2)        # its y runs along x
    lobe = K.mat("e_lobe", (0.72, 0.73, 0.75), 1, 0.30, wear=0.06)
    turn = {-1: 0.0, 1: 110.0}
    for s, x in xs.items():
        a = math.radians(turn[s])
        pts = [(q[0] * math.cos(a) - q[1] * math.sin(a), q[0] * math.sin(a) + q[1] * math.cos(a)) for q in cam_lobe()]
        plate([pts], x - 7, x + 7, lobe, 0.8, c2)
    f = m_mach()
    spin([(0, -56), (9.2, -56), (10, -55.2), (10, -40), (8.6, -39), (8.6, -9), (10.5, -8), (10.5, 8), (8.6, 9), (8.6, 39), (10, 40), (10, 58), (0, 58)], f, axis="Y", parent=c2, smooth=30)
    spin([(9.9, -52), (10.35, -51.8), (10.35, -41.2), (9.9, -41)], st, axis="Y", parent=c2)
    # chain wheel on the far end
    n = 28; R = 25.5
    w = []
    for k in range(n):
        for u, q in ((0, R - 2.3), (0.13, R - 2.1), (0.24, R - 1.2), (0.32, R + 0.1), (0.40, R + 1.1), (0.46, R + 1.35), (0.54, R + 1.35), (0.60, R + 1.1), (0.68, R + 0.1), (0.76, R - 1.2), (0.87, R - 2.1)):
            a = (k + u) * TAU / n; w.append((q * math.cos(a), q * math.sin(a)))
    slots = [ring_pts(5.0, 32, 16 * math.cos(TAU * k / 5), 16 * math.sin(TAU * k / 5)) for k in range(5)]
    plate([w], 58.5, 61.8, K.mat("e_gear", (0.50, 0.505, 0.52), 1, 0.24, wear=0.06), 0.4, c2, holes=slots)
    cyl(6.4, 5, (0, 64, 0), st, "Y", 0.5, verts=6, parent=c2); cyl(8.6, 1.4, (0, 62.4, 0), st, "Y", 0.3, parent=c2)
    # bearing blocks on the head
    for x in (-46.0, 47.0):
        b = prism(ring_pts(15, 60, 0, CAM_S)[0:31] + [(-15, 36), (15, 36)], x - 4.5, x + 4.5, cast)
        cut(b, cyl(10.1, 30, (0, x, CAM_S), cast, "Y", 0)); shade(b, 40)
        h = K.empty(parent=g); h.rotation_euler = (0, 0, -PI / 2); b.parent = h


    def anim(u):
        a = TAU * u
        c.rotation_euler = (a, 0, 0)
        for s in (-1, 1):
            d = (math.degrees(a) * CAM_DIR + turn[s] + 90 + 180) % 360 - 180
            vs[s](max(0.0, CAM_D * math.cos(math.radians(d)) - (CAM_R - CAM_N)) if abs(d) < 90 else 0.0)
    return anim


CAM_DIR = -1


@prop("eng_spark", swing=16, yaw=-12, ground=False, tags="spark plug with a blue spark at the electrode gap", cam=dict(dist=9, height=1.6, look=(0, 0, 0.9)))
def eng_spark():
    g = enlarge(4.4, (0, -32, 0), (0, 0, 0.9))
    plug_body(g)
    s = Spark(g, 7.0, 8, 0.26, 13.0)

    def anim(u):
        f = int(u * 71 + 0.5)
        s((1.0, 0.8, 0.95, 0.65, 0.0, 0.0)[f % 6], f)
    return anim


# ------------------------------------------------------------------ the whole engine from outside
def hexbolt(p, r=4.0, axis="Y", parent=None, flange=True, h=4.5, m=None):
    """Flanged hexagon bolt head; the head points to -y (axis Y) or up (Z)."""
    m = m or m_steel(); x, y, z = p
    d = (0, -1, 0) if axis == "Y" else (0, 0, 1)
    if flange:
        cyl(r * 1.45, 1.4, (x + d[0] * 0.7, y + d[1] * 0.7, z + d[2] * 0.7), m, axis, 0.3, verts=32, parent=parent)
    return cyl(r, h, tuple(c + q * (1.4 + h / 2) for c, q in zip(p, d)), m, axis, 0.5, verts=6, parent=parent)


def heat(name, rgb, metal, rough, power, core=(30, 62), top=(60, 215)):
    """Metal that glows dull red where it is close to the hot cylinder (local x, y = across, z = along the cylinder, in mm)."""
    m = K.mat(name, rgb, metal, rough, bump=(150, 0.12), wear=0.06)
    c = Calc(m); b = m.node_tree.nodes["Principled BSDF"]
    p = c.v("MULTIPLY", c.node("TexCoord").outputs["Object"], (1 / S, 1 / S, 1 / S))
    s = c.node("SeparateXYZ"); c.put(s.inputs[0], p)
    r = c.v("LENGTH", c.v("MULTIPLY", p, (1, 1, 0)), out=1)
    n = c.noise(p, 0.03, 3)
    h = c.f("MULTIPLY", c.ramp(r, core[1], core[0]), c.f("MULTIPLY", c.ramp(s.outputs[2], top[0], top[1] - 60), c.ramp(s.outputs[2], top[1] + 25, top[1] - 25)))
    h = c.f("MULTIPLY", h, c.ramp(n, 0.25, 0.7, 0.55, 1.15, "LINEAR"))
    c.put(b.inputs["Emission Color"], c.colours(h, [(0.0, (0.30, 0.008, 0.0)), (0.5, (0.9, 0.055, 0.003)), (1.0, (1.0, 0.20, 0.02))]))
    c.put(b.inputs["Emission Strength"], c.f("MULTIPLY", c.f("POWER", h, 1.9), c.key("glow", power)))
    return m, c.keys["glow"]


def rrect(hx, hy, r, n=10):
    return K.rrect_pts(2 * hx, 2 * hy, r, n)


def whole_engine(hot=0.0):
    g = K.empty(name="whole")
    case = rounded(K.mat("w_case", (0.27, 0.275, 0.29), 1, 0.40, bump=(170, 0.14), wear=0.08), 0.6)
    cover = rounded(K.mat("w_cover", (0.50, 0.51, 0.53), 1, 0.27, bump=(300, 0.03), wear=0.08), 0.5)
    blk = rounded(K.mat("w_black", (0.030, 0.031, 0.034), 0.2, 0.40, coat=0.3, coat_rough=0.25, bump=(170, 0.12), wear=0.08), 0.5)
    mach, st, dark = m_mach(), m_steel(), K.dark_metal()
    glows = []
    if hot:
        finm, k1 = heat("w_finhot", (0.055, 0.050, 0.050), 0.4, 0.42, hot)
        glows.append(k1)
    else:
        finm = blk
    # ---- crankcase halves with the joint flange
    body = join(16, circ(8, 0, 62), circ(-82, 6, 48), rect(-40, -28, 88, 32, 12), rect(8, 45, 52, 24, 6), circ(-112, 34, 22))
    ol = outline(body, -150, -90, 90, 90, 2, 2.2)[0]
    plate([ol], -46, 46, case, 7, g, seg=4)
    ears = join(7, grow(body, 4.5), bar(-120, 40, -136, 58, 13, 9), bar(-110, -40, -128, -56, 13, 9), bar(50, -36, 74, -48, 13, 9), bar(52, 30, 74, 40, 13, 9))
    el = outline(ears, -170, -100, 100, 90, 2, 2.2)[0]
    plate([el], -5, 5, case, 1.4, g, holes=[ring_pts(4.8, 32, *q) for q in ((-136, 58), (-128, -56), (74, -48), (74, 40))])
    for q in ((-136, 58), (-128, -56), (74, -48), (74, 40)):
        spin([(4.4, -7), (7.6, -7), (7.6, 7), (4.4, 7)], mach, axis="Y", n=48, parent=g).location = mm((q[0], 0, q[1]))
    for k in range(9):                                    # cooling ribs under the case
        box(3.0, 74, 9, (-104 + 15 * k, 0, -60), case, 1.2, parent=g)
    # ---- clutch cover on the near side
    cf = join(14, circ(-52, 4, 60), circ(30, -4, 44))
    cl = outline(cf, -130, -80, 90, 80, 2, 2.0)[0]
    fl = outline(grow(cf, 5.0), -140, -90, 100, 90, 2, 2.0)[0]
    plate([fl], -52.5, -46.0, cover, 1.2, g)
    plate([fl], -46.2, -45.0, K.rubber(), 0.2, g)
    plate([cl], -72, -50, cover, 9, g, seg=6)
    spin([(0, -78.5), (31, -78.5), (36, -77.5), (39.5, -74), (41.5, -70), (0, -70)], cover, axis="Y", parent=g, n=128, smooth=60).location = mm((-52, 0, 4))
    spin([(41.6, -72.6), (43.2, -72.6), (43.2, -70), (41.6, -70)], dark, axis="Y", parent=g, n=128).location = mm((-52, 0, 4))
    for k in range(5):
        box(44 - 4 * abs(k - 2), 1.4, 2.0, (-52, -78.7, 4 + (k - 2) * 7.5), dark, 0.4, parent=g)
    spin([(0, -75.0), (17, -75.0), (19, -74.2), (20, -72), (20, -70), (0, -70)], cover, axis="Y", parent=g, n=96, smooth=50).location = mm((30, 0, -4))
    spin([(0, -77), (9, -77), (9.6, -76.4), (9.6, -74.6), (0, -74.6)], dark, axis="Y", parent=g, n=64).location = mm((30, 0, -4))
    box(14, 1.2, 2.4, (30, -77.2, -4), st, 0.3, parent=g)
    # bolts round the cover
    f0 = np.array(outline(grow(cf, 0.8), -140, -90, 100, 90, 2, 2.0)[0])
    s_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.vstack([f0, f0[:1]]), axis=0).T))])
    for k in range(11):
        i = int(np.searchsorted(s_, s_[-1] * (k + 0.35) / 11)) % len(f0)
        spin([(0, -55.5), (6.6, -55.5), (7.4, -54.5), (7.4, -48), (0, -48)], cover, axis="Y", parent=g, n=40).location = mm((f0[i][0], 0, f0[i][1]))
        hexbolt((f0[i][0], -55.4, f0[i][1]), 4.0, parent=g, m=dark)
    # oil filler cap and level window
    spin([(0, -66), (10, -66), (11.4, -65), (11.4, -60), (0, -60)], K.black_plastic(), axis="Y", parent=g, n=14).location = mm((12, 2, 47))
    spin([(7.2, -72.6), (10, -73.2), (10.6, -72), (10.6, -66), (7.2, -66)], st, axis="Y", parent=g, n=64).location = mm((-4, 0, -44))
    spin([(0, -71.8), (7.3, -71.8), (7.3, -66), (0, -66)], K.mat("w_oil", (0.55, 0.24, 0.02), 0, 0.05, coat=1.0), axis="Y", parent=g, n=64).location = mm((-4, 0, -44))
    # gear lever and starter shaft
    cyl(6.5, 26, (-108, -62, -26), st, "Y", 0.8, parent=g)
    plate([outline(bar(-108, -26, -150, -34, 9, 5.5), -160, -50, -90, -10, 1, 1)[0]], -76, -69, mach, 1.4, g)
    K.tube([mm((-150, -73, -34)), mm((-150, -104, -34))], 4.4 * S, st, parent=g, smooth_path=False)
    K.tube([mm((-150, -86, -34)), mm((-150, -106, -34))], 7.0 * S, K.rubber(), parent=g, smooth_path=False)
    # electric starter behind the cylinder
    spin([(0, -34), (15, -34), (17, -32), (17, 28), (0, 28)], blk, axis="Y", parent=g, n=72).location = mm((-88, 0, 72))
    spin([(0, -39), (7, -39), (15.5, -35), (17.4, -33), (17.4, -29), (0, -29)], mach, axis="Y", parent=g, n=72).location = mm((-88, 0, 72))
    # drain plug
    hexbolt((-30, -50, -52), 6.0, parent=g)
    # ---- cylinder leaning forwards
    c = K.empty(parent=g); c.rotation_euler = (0, math.radians(11), 0)
    edge_cut = lambda o: recolour_rim(o, mach) if not hot else None                    # noqa: E731
    spin([(0, 58), (54, 58), (54, 66), (42, 68), (0, 68)], case, parent=c, n=96)
    spin([(0, 66), (40, 66), (40, 212), (0, 212)], finm, parent=c, n=96)
    def fin(z, hx, hy, r_=16, th=2.6, holes=()):
        o = K.extrude([mm(p) for p in rrect(hx, hy, r_)], th * S, finm, 0.7 * S, mm((0, 0, z)), parent=c, seg=2)
        edge_cut(o)
        # the material works in the space of the cylinder, not of the single fin
        o.data.transform(__import__("mathutils").Matrix.Translation(mm((0, 0, z)))); o.location = (0, 0, 0)
        return o
    for k in range(9):
        fin(76 + 8.6 * k, 58 + (1.5 if k > 0 else -4), 56 + (1.5 if k > 0 else -4))
    # joint faces and head
    K.extrude([mm(p) for p in rrect(50, 48, 14)], 9 * S, finm, 0.8 * S, mm((0, 0, 153.5)), parent=c)
    K.extrude([mm(p) for p in rrect(50.6, 48.6, 14)], 1.0 * S, st, 0.1 * S, mm((0, 0, 153.5)), parent=c)
    for k in range(6):
        fin(163 + 8.6 * k, 62 - (0 if k < 4 else 5 * (k - 3)), 60 - (0 if k < 4 else 4 * (k - 3)), 18)
    # port necks
    for s in (-1, 1):
        o = cyl(19, 34, (s * 52, 0, 176), finm if s > 0 else blk, "X", 1.0, parent=c)
        plate([outline(join(5, circ(0, 0, 18), circ(-22, 0, 8), circ(22, 0, 8)), -40, -30, 40, 30, 1.5, 1.2)[0]], -3, 3, mach, 1.0, c).rotation_euler = (PI / 2, 0, PI / 2)
        q = [o_ for o_ in D.objects if o_.parent is c][-1]; q.location = mm((s * 70, 0, 176))
        for y in (-22, 22):
            cyl(3.8, 5, (s * 75, y, 176), st, "X", 0.5, verts=6, parent=c)
    # rocker cover
    K.extrude([mm(p) for p in rrect(50, 46, 15)], 5 * S, cover, 1.0 * S, mm((0, 0, 213)), parent=c)
    K.extrude([mm(p) for p in rrect(47.5, 43.5, 15)], 26 * S, cover, 8 * S, mm((0, 0, 224)), parent=c, seg=6)
    for x, y in ((-41, -37), (41, -37), (-41, 37), (41, 37)):
        cyl(7, 10, (x, y, 219), cover, "Z", 1.5, parent=c); hexbolt((x, y, 224), 4.0, "Z", c)
    for x in (-22, 22):                                   # caps over the valve adjusters
        o = spin([(0, -51), (13.5, -51), (15, -49.8), (15, -40), (0, -40)], cover, axis="Y", parent=c, n=72); o.location = mm((x, 0, 223))
        cyl(8.4, 5, (x, -53, 223), st, "Y", 0.8, verts=6, parent=c)
    for k in range(5):
        box(2.2, 58, 3, (-16 + 8 * k, 0, 238), cover, 0.8, parent=c)
    # long studs with nuts between the fins
    for x, y in ((-43, -43), (43, -43)):
        cyl(3.4, 92, (x, y, 110), st, "Z", 0.3, verts=32, parent=c)
        cyl(6, 7, (x, y, 154), st, "Z", 0.8, verts=6, parent=c)
    # spark plug with cap and cable
    pl = K.empty(mm((8, -44, 186)), c); pl.rotation_euler = (math.radians(66), 0, math.radians(14)); plug_body(pl)
    spin([(3.4, 27), (5.8, 27), (8.0, 28), (8.2, 33), (7.4, 35), (7.4, 66), (6.2, 68), (0, 68)], K.rubber(), parent=pl, n=64)
    K.tube([mm((0, 0, 60)), mm((0, 0, 72)), mm((-9, 7, 81)), mm((-32, 17, 84)), mm((-62, 24, 74)), mm((-84, 14, 50)), mm((-92, -6, 28)), mm((-92, -40, 8))], 3.6 * S, K.rubber(), parent=pl)
    # ---- intake: rubber joint, carburettor
    i_ = K.empty(mm((-73, 0, 176)), c); i_.rotation_euler = (0, math.radians(-14), 0)
    spin([(0, 0), (17, 0), (17, 2), (15.5, 4), (15.5, 18), (18, 20), (18, 28), (0, 28)], K.rubber(), parent=i_, rot=(0, -PI / 2, 0))
    spin([(18.1, 21), (19.4, 21), (19.4, 26), (18.1, 26)], st, parent=i_, rot=(0, -PI / 2, 0))
    alu = m_cast()
    spin([(0, 26), (17, 26), (17, 34), (21, 36), (21, 62), (18, 64), (18, 72), (23, 74), (23, 78), (17.5, 78), (15.5, 70), (15.5, 60), (0, 60)], alu, parent=i_, rot=(0, -PI / 2, 0))
    K.extrude([mm(p) for p in rrect(19, 21, 5)], 30 * S, alu, 1.6 * S, mm((-49, 0, -26)), parent=i_)
    K.extrude([mm(p) for p in rrect(21, 23, 6)], 3.5 * S, alu, 0.8 * S, mm((-49, 0, -15)), parent=i_)
    cyl(6, 7, (-49, 0, -44), m_bronze(), "Z", 0.8, verts=6, parent=i_)
    spin([(0, 14), (18, 14), (18, 40), (19.6, 40), (19.6, 45), (16, 49), (7, 51), (7, 56), (0, 56)], alu, parent=i_, n=96).location = mm((-49, 0, 0))
    cyl(3.6, 12, (-49, -25, 6), m_bronze(), "Y", 0.6, parent=i_)
    K.tube([mm((-49, -18, -30)), mm((-49, -34, -34)), mm((-60, -42, -60)), mm((-66, -40, -96))], 3.0 * S, K.rubber(), parent=i_)
    # ---- exhaust
    if hot:
        em, k2 = heat("w_pipehot", (0.40, 0.34, 0.30), 1, 0.30, hot * 1.0, core=(70, 118), top=(60, 215)); glows.append(k2)
    else:
        em = K.mat("w_exh", (0.70, 0.67, 0.62), 1, 0.12, wear=0.05)
    K.tube([mm(p) for p in curve([(70, 0, 176), (88, 0, 175), (108, -3, 164), (120, -7, 138), (119, -10, 100), (110, -14, 50), (97, -17, 4), (84, -20, -30)], 40)], 14.5 * S, em, parent=c)
    spin([(14.6, 0), (20, 0), (20, 5), (17, 8), (14.6, 8)], st, parent=c, loc=(72, 0, 176), rot=(0, PI / 2, 0))
    return glows


WHOLE_CAM = dict(dist=9.6, height=2.5, look=(0, 0, 0.8))


@prop("engine", swing=18, yaw=20, tags="air-cooled motorcycle engine with cooling fins", cam=WHOLE_CAM)
def engine():
    whole_engine()


def recolour_rim(o, m):
    """Machined bright edge on a painted fin: the faces that look sideways."""
    me = o.data; me.materials.append(m); i = len(me.materials) - 1
    for f in me.polygons:
        if abs(f.normal.z) < 0.2:
            f.material_index = i


@prop("eng_hot", swing=18, yaw=20, tags="overheated air-cooled engine, fins glowing dull red", cam=WHOLE_CAM)
def eng_hot():
    keys = whole_engine(1.5)

    def anim(u):
        for k in keys:
            k.default_value = 1.5 * (0.78 + 0.22 * math.sin(PI * u))
    return anim


# ------------------------------------------------------------------ throttle, crank drive, gearbox, chain, flywheel
def tooth_wheel(teeth, r):
    from props_a import gear_pts
    return gear_pts(teeth, r)


def sideways(parent, loc=(0, 0, 0)):
    """Group whose own y axis runs to the right (+x of the picture)."""
    g = K.empty(mm(loc), parent); g.rotation_euler = (0, 0, -PI / 2)
    return g


@prop("eng_throttle", frames=72, yaw=-30, tags="throttle body, butterfly valve opening", cam=dict(dist=9, height=2.1, look=(0, 0, 0.9)))
def eng_throttle():
    g = enlarge(3.6)
    alu = m_fine(); st = m_steel(); dark = K.dark_metal()
    R = 26.0
    bore = K.mat("t_bore", (0.52, 0.525, 0.54), 1, 0.24, wear=0.06)
    # body: turned bell mouth in front, flange behind
    o = spin([(R, -26), (R + 0.6, -29), (R + 2.2, -31.4), (R + 4.6, -32.4), (R + 7, -31.6), (R + 7.8, -29.4), (R + 7.4, -27), (R + 5.4, -25), (R + 5.2, 20), (R + 5.2, 28), (R, 28)],
             alu, axis="Y", n=140, smooth=50)
    boss = cyl(9.5, 2 * R + 26, (0, 0, 0), alu, "X", 1.2)
    cut(o, boss, op="UNION"); cut(o, cyl(R, 100, (0, 0, 0), bore, "Y", 0, verts=140)); shade(o, 40); o.parent = g
    recolour(o, bore, lambda c: math.hypot(c[0], c[2]) < R + 0.05)
    plate([outline(join(6, rect(0, 0, 32, 32, 9), circ(-31, -31, 8), circ(31, 31, 8), circ(-31, 31, 8), circ(31, -31, 8)), -46, -46, 46, 46, 1.5, 1.2)[0]], 21, 28, alu, 1.2, g,
          holes=[ring_pts(R, 120)] + [ring_pts(3.6, 32, x, z) for x in (-31, 31) for z in (-31, 31)])
    for x in (-31, 31):
        for z in (-31, 31):
            hexbolt((x, 21, z), 4.6, parent=g)
    # injector / idle screw housings on the body
    cyl(7, 16, (0, 0, R + 11), alu, "Z", 1.5, parent=g); cyl(5.0, 5, (0, 0, R + 21), m_bronze(), "Z", 0.6, verts=6, parent=g)
    cyl(2.6, 9, (0, 0, R + 27), st, "Z", 0.6, verts=40, parent=g)
    cyl(5.2, 20, (20, -4, -R - 4), alu, "Y", 1.0, parent=g); cyl(3.4, 6, (20, -16, -R - 4), m_bronze(), "Y", 0.5, parent=g)
    box(5.2, 1.0, 0.9, (20, -19.0, -R - 4), dark, 0.1, parent=g)
    # position sensor on the left
    blk = K.black_plastic()
    cyl(15, 9, (-R - 17.5, 0, 0), blk, "X", 1.6, parent=g); box(9, 13, 24, (-R - 17.5, 0, -18), blk, 1.5, parent=g); box(7.5, 9, 6, (-R - 17.5, 0, -31), blk, 0.8, parent=g)
    for y in (-11, 11):
        cyl(2.4, 2.4, (-R - 22.6, y, 5), st, "X", 0.4, parent=g)
    # shaft, plate, pulley and spring: they turn together
    t = K.empty(parent=g)
    cyl(4.0, 2 * R + 48, (6, 0, 0), st, "X", 0.4, verts=64, parent=t)
    box(2 * R - 3, 1.2, 9.2, (0, -3.6, 0), st, 0.3, parent=t)
    fly = K.mat("t_fly", (0.86, 0.62, 0.28), 1, 0.27, wear=0.09)
    pl = K.extrude([mm((x, z * 1.004)) for x, z in ring_pts(R - 0.12, 140)], 1.7 * S, fly, 0.45 * S, mm((0, -5.0, 0)), (PI / 2, 0, 0), t)
    for x in (-9, 9):
        q = K.lathe([(r_ * S, z_ * S) for r_, z_ in [(0, 1.5), (2.2, 1.4), (3.4, 0.7), (3.6, 0), (0, 0)]], m=st, parent=t, axis="Y", rot=(PI / 2, 0, 0)); q.location = mm((x, -5.9, 0))
        box(5.2, 0.8, 0.9, (x, -7.2, 0), dark, 0.1, rot=(0, 0.5, 0), parent=t)
    side_ = sideways(t)
    quad = join(3, both(2, circ(0, 0, 20), rect(2, 9, 30, 11.5, 2)), circ(0, 0, 9))
    for y0, y1, d in ((R + 21, R + 22.6, 0), (R + 22.4, R + 26.0, -2.6), (R + 25.8, R + 27.4, 0)):
        plate([outline(grow(quad, d), -30, -30, 30, 30, 1, 1)[0]], y0, y1, m_mach(), 0.4, side_)
    cyl(6.4, 6, (R + 30, 0, 0), st, "X", 0.6, verts=6, parent=t); cyl(8.4, 1.6, (R + 28, 0, 0), st, "X", 0.3, parent=t)
    K.helix(10.5 * S, 2.6 * S, 4, 0.95 * S, m_spring(), mm((R + 10.4, 0, 0)), g, axis="X", per=40)
    # throttle cable from below, end nipple in the pulley
    K.tube([mm((R + 24.2, 17.6, 6)), mm((R + 24.2, 18.6, -8)), mm((R + 24.2, 19, -34))], 1.0 * S, st, parent=g)
    K.tube([mm((R + 24.2, 19, -30)), mm((R + 24.4, 19.5, -48)), mm((R + 30, 21, -64))], 3.0 * S, K.rubber(), parent=g)
    cyl(4.2, 9, (R + 24.2, 19, -29), st, "Z", 0.6, verts=6, parent=g)
    box(20, 12, 2, (R + 14, 19, -33.5), st, 0.4, parent=g); box(2, 12, 18, (R + 5, 19, -25.5), st, 0.4, parent=g)

    def anim(u):
        k = u * u * (3 - 2 * u)
        t.rotation_euler = (math.radians(4 + 84 * k), 0, 0)
    return anim


def face_light(yaw, power=230, size=3.6, z=2.2):
    """Soft box placed so that flat steel faces turned by yaw degrees mirror it to the camera (they would mirror a dark room)."""
    a = math.radians(yaw)
    return K.area("face", (6 * math.sin(a), -6 * math.cos(a), z), (0, 0, 0.7), size, power, (1.0, 0.97, 0.93))


def cylinder_back(g):
    """Back half of a finned cylinder with its liner, cut face red."""
    red, cast = m_red(), m_cast()

    def fin(hx, hy, e=7):
        return lambda a: (np.abs(np.cos(a) / hx) ** e + np.abs(np.sin(a) / hy) ** e) ** (-1 / e)
    top = pin_z(0) + CROWN + 5
    spin([(BORE, 57), (36.4, 57), (36.4, top), (BORE, top)], K.mat("e_bore", (0.50, 0.505, 0.52), 1, 0.25, wear=0.06), 0, PI, 90, cut=m_mach(), parent=g)
    prof = [(36.6, 70.9), (36.6, top - 0.2), (fin(48, 45), top - 0.2), (fin(48, 45), top - 5), (42, top - 6.5)]
    for k in range(8):
        z = 134.0 - 7.6 * k
        prof += [(42, z + 1.9), (43.5, z + 1.45), (fin(64, 50), z + 0.75), (fin(64.4, 50.4), z), (fin(64, 50), z - 0.75), (43.5, z - 1.45), (42, z - 1.9)]
    prof += [(42, 76.6), (fin(49, 45), 75.6), (fin(49, 45), 70.9)]
    spin(prof, cast, 0, PI, 110, cut=red, parent=g)


def crank_drive(g):
    """Piston, rod and whole crankshaft in a cut cylinder. Returns pose(angle in degrees)."""
    c = K.empty(parent=g); crank_full(c)
    rod = big_rod(g); pis = piston(g)

    def pose(phi):
        a = math.radians(phi); zp = pin_z(phi); px, pz = CR * math.sin(a), CR * math.cos(a)
        c.rotation_euler = (0, a, 0); pis.location = mm((0, 0, zp))
        rod.location = mm((px, 0, pz)); rod.rotation_euler = (0, math.atan2(-px, zp - pz), 0)
    pose.crank = c
    return pose


@prop("eng_crank", loop=True, frames=72, yaw=34, ground=False, tags="piston, connecting rod and crankshaft turning", cam=dict(dist=9.4, height=2.0, look=(0, 0, 0.8)))
def eng_crank():
    g = enlarge(1.55); cylinder_back(g); face_light(34, 100)
    pose = crank_drive(g)
    return lambda u: pose(360 * (u % 1.0))


@prop("eng_flywheel", loop=True, frames=84, yaw=36, ground=False, tags="heavy flywheel turning on the crankshaft, piston and rod", cam=dict(dist=9.4, height=2.0, look=(0, 0, 0.8)))
def eng_flywheel():
    g = enlarge(1.5); face_light(36); pose = crank_drive(g); c = pose.crank
    iron = rounded(K.mat("f_iron", (0.27, 0.275, 0.29), 1, 0.42, bump=(120, 0.10), wear=0.08), 0.6)
    face = K.mat("f_face", (0.60, 0.605, 0.62), 1, 0.34, wear=0.05)
    R = 84.0
    f = K.empty(mm((0, -52, 0)), c)
    # rim, dished web and hub, all turned
    o = spin([(12, -16), (24, -16), (25, -15), (25.6, -4), (28, -1.5), (54, -1.5), (57, -4), (58, -15), (59, -16), (R - 2, -16), (R, -14), (R, 13), (R - 1.5, 14), (12, 14)], iron, axis="Y", n=200, smooth=30)
    for k in range(6):
        a = TAU * (k + 0.5) / 6
        cut(o, cyl(9.0, 60, (41.5 * math.cos(a), 0, 41.5 * math.sin(a)), iron, "Y", 0, verts=64))
    shade(o, 32); o.parent = f
    recolour(o, face, lambda p: p[1] < -15.9 or (math.hypot(p[0], p[2]) > R - 0.6 and p[1] < 3))
    spin([(60.5, -16.25), (R - 4, -16.25), (R - 4, -15), (60.5, -15)], face, axis="Y", n=200, parent=f)
    nt = 90
    ring = [(q * math.cos((k + u) * TAU / nt), q * math.sin((k + u) * TAU / nt)) for k in range(nt)
            for u, q in ((0.0, R + 0.6), (0.20, R + 0.6), (0.34, R + 3.4), (0.40, R + 3.8), (0.80, R + 3.8), (0.86, R + 3.4))]
    plate([ring], 3.5, 13.0, m_steel(), 0.2, f, holes=[ring_pts(R - 0.5, 160)])
    for k in range(6):
        a = TAU * k / 6
        hexbolt((18.4 * math.cos(a), -16, 18.4 * math.sin(a)), 3.3, parent=f, m=K.dark_metal())
    spin([(0, -21), (7.0, -21), (8.6, -19.6), (8.6, -14), (0, -14)], m_steel(), axis="Y", n=6, parent=f, smooth=20)
    spin([(8, -17.4), (13.6, -17.4), (13.6, -15), (8, -15)], m_steel(), axis="Y", parent=f)
    # timing mark and balance drillings: one side only, so the turning is easy to see
    box(2.6, 0.5, 19, (0, -16.3, 71), K.mat("f_mark", (0.90, 0.42, 0.02), 0, 0.45), 0.1, parent=f)
    for a in (-1.35, -1.57, -1.79):
        cyl(4.2, 1.0, (70 * math.cos(a), -16.2, 70 * math.sin(a)), K.black_plastic(), "Y", 0.1, verts=40, parent=f)
    return lambda u: pose(360 * (u % 1.0))


def bearing(parent, y, r0, r1, w=11):
    """Ball bearing around local y."""
    st = m_steel(); h = w / 2
    k = r1 - r0
    spin([(r0, y - h), (r0 + k * 0.28, y - h), (r0 + k * 0.28, y + h), (r0, y + h)], st, axis="Y", parent=parent)
    spin([(r1 - k * 0.26, y - h), (r1 - 0.5, y - h), (r1, y - h + 0.5), (r1, y + h - 0.5), (r1 - 0.5, y + h), (r1 - k * 0.26, y + h)], st, axis="Y", parent=parent)
    spin([(r0 + k * 0.29, y - h + 1.2), (r1 - k * 0.27, y - h + 1.2), (r1 - k * 0.27, y + h - 1.2), (r0 + k * 0.29, y + h - 1.2)], K.dark_metal(), axis="Y", parent=parent)
    n = int(PI * (r0 + r1) / 2 / (k * 0.27)); rm = (r0 + r1) / 2 + k * 0.01
    b = K.sphere(k * 0.24 * S, (0, 0, 0), m_steel(), seg=24, parent=parent)
    pl = [(mm((rm * math.cos(TAU * i / n), y - h * 0.62, rm * math.sin(TAU * i / n))), (0, 0, 0)) for i in range(n)]
    b.location = pl[0][0]; K.copies(b, pl[1:], parent)


@prop("eng_gearbox", loop=True, frames=120, yaw=32, tags="motorcycle gearbox: clutch, two shafts with gear pairs turning", cam=dict(dist=9.6, height=2.9, look=(0, 0, 0.6)))
def eng_gearbox():
    g = enlarge(1.62)
    gm = K.mat("g_gear", (0.50, 0.505, 0.52), 1, 0.22, wear=0.06)
    gm2 = K.mat("g_gear2", (0.40, 0.385, 0.36), 1, 0.26, wear=0.07)
    st, cast = m_steel(), m_fine()
    Z, D0, H = 42, 63.0, 62.0                         # sum of teeth, distance of the shafts, height of the shafts
    tilt = math.radians(16)                           # the output shaft is in front and a little lower
    ax2 = (0, -D0 * math.cos(tilt), H - D0 * math.sin(tilt))
    s1, s2 = sideways(g, (0, 0, H)), sideways(g, ax2)
    a1, a2 = K.empty(parent=s1), K.empty(parent=s2)   # what turns with each shaft
    # in a "sideways" group local x points to the viewer (-y), local z up
    psi = math.atan2(ax2[2] - H, D0 * math.cos(tilt))
    pairs = [(-38, 14, True), (-14, 17, False), (10, 20, False), (34, 23, False)]          # position, teeth on the input shaft, in gear?
    free = []
    for x, t1, engaged in pairs:
        t2 = Z - t1; r1, r2 = D0 * t1 / Z, D0 * t2 / Z
        w = 13
        o = plate([tooth_wheel(t1, r1)], x - w / 2 - 0.8, x + w / 2 + 0.8, gm, 0.7, a1, holes=[ring_pts(8.5, 48)])
        spin([(8, x - w / 2 - 2.6), (r1 * 0.68, x - w / 2 - 2.6), (r1 * 0.70, x - w / 2 - 2.0), (r1 * 0.70, x + w / 2 + 2.0), (r1 * 0.68, x + w / 2 + 2.6), (8, x + w / 2 + 2.6)], gm, axis="Y", parent=a1)
        h = a2 if engaged else K.empty(parent=s2)
        plate([tooth_wheel(t2, r2)], x - w / 2, x + w / 2, gm2 if engaged else gm, 0.7, h, holes=[ring_pts(9.5, 48)] + ([ring_pts(4.6, 32, 24 * math.cos(TAU * k / 6), 24 * math.sin(TAU * k / 6)) for k in range(6)] if engaged else []))
        if not engaged:
            for s in (-1, 1):                       # turned recess and hub
                spin([(9.6, x + s * (w / 2 + 2.4)), (14, x + s * (w / 2 + 2.4)), (14.6, x + s * (w / 2 + 1.8)), (14.6, x + s * (w / 2 - 1)), (9.6, x + s * (w / 2 - 1))][::s], st, axis="Y", parent=h)
                K.torus(r2 * 0.72 * S, 0.7 * S, mm((0, x + s * w / 2, 0)), K.dark_metal(), "Y", h)
            free.append((h, t1, t2))
        else:
            spin([(9, x - w / 2 - 4), (15, x - w / 2 - 4), (15.6, x - w / 2 - 3.4), (15.6, x + w / 2 + 3.4), (15, x + w / 2 + 4), (9, x + w / 2 + 4)], gm2, axis="Y", parent=h)
    # shafts with splines between the gears
    for a, y0, y1 in ((a1, -112, 62), (a2, -60, 92)):
        spin([(0, y0), (7.0, y0), (8, y0 + 1), (8, y1 - 1), (7.0, y1), (0, y1)], st, axis="Y", parent=a)
        sp = []
        for k in range(6):
            for u, q in ((0.06, 8.0), (0.42, 8.0), (0.50, 9.6), (0.98, 9.6)):
                b = (k + u) * TAU / 6; sp.append((q * math.cos(b), q * math.sin(b)))
        K.extrude([mm(p) for p in sp], 100 * S, st, 0.3 * S, mm((0, -2, 0)), (PI / 2, 0, 0), a, smooth=25)
    # bearings in two plates that carry the shafts
    for x in (-56, 53):
        o = join(12, circ(0, H, 27), circ(-ax2[1], ax2[2], 27), rect(-ax2[1] / 2, 8, 62, 8, 2), bar(0, H, 0, 10, 15), bar(-ax2[1], ax2[2], -ax2[1], 10, 15))
        q = outline(o, -60, -20, 130, 110, 1.6, 1.4)
        pg = sideways(g)
        plate([q[0]], x - 5, x + 5, cast, 1.4, pg, holes=[ring_pts(20.0, 80, 0, H), ring_pts(20.0, 80, -ax2[1], ax2[2])] + [h_ for h_ in q[1:]])
        for s, a in ((s1, a1), (s2, a2)):
            bearing(a, x, 8.0, 20.0, 9)
    # clutch on the end of the input shaft
    c = K.empty(mm((0, -88, 0)), a1)
    bask = rounded(K.mat("g_basket", (0.60, 0.60, 0.60), 1, 0.33, bump=(300, 0.06), wear=0.07), 0.5)
    plate([tooth_wheel(66, 60)], 15, 23, gm, 0.6, c, holes=[ring_pts(20, 60)])
    spin([(12, 8), (47, 8), (48, 9), (48, 15), (12, 15)], bask, axis="Y", parent=c)
    n = 12
    for k in range(n):                                # fingers of the basket
        a0, a1_ = TAU * (k + 0.17) / n, TAU * (k + 0.83) / n
        an = np.linspace(a0, a1_, 10)
        lp = [(48 * math.cos(q), 48 * math.sin(q)) for q in an] + [(42.5 * math.cos(q), 42.5 * math.sin(q)) for q in an[::-1]]
        plate([lp], -22, 10, bask, 0.8, c)
    cork = K.mat("g_cork", (0.20, 0.105, 0.045), 0, 0.75, bump=(300, 0.2))
    for i in range(5):                                # friction plates (their ears sit between the fingers) and steel plates
        y = -14 + 4.6 * i
        lp = []
        for k in range(n):
            for u, q in ((-0.13, 46.8), (0.13, 46.8), (0.15, 41.8), (0.5, 41.8), (0.85, 41.8)):
                b = TAU * (k + u) / n; lp.append((q * math.cos(b), q * math.sin(b)))
        plate([lp], y - 1.5, y + 1.5, cork, 0.2, c, holes=[ring_pts(28, 60)])
        spin([(24, y + 1.6), (40.5, y + 1.6), (40.5, y + 3.0), (24, y + 3.0)], st, axis="Y", parent=c)
    spin([(0, -25), (12, -25), (13, -24), (14, -21.4), (32, -21.4), (35, -19.8), (40.2, -18.4), (40.2, -16), (0, -16)], bask, axis="Y", parent=c, n=128, smooth=40)
    for k in range(6):                                # springs with their bolts
        q = (24 * math.cos(TAU * k / 6), 24 * math.sin(TAU * k / 6))
        spin([(5.4, -26.5), (7.6, -26.5), (8.2, -25.8), (8.2, -20), (5.4, -20)], bask, axis="Y", parent=c, n=48).location = mm((q[0], 0, q[1]))
        sp = K.helix(4.6 * S, 1.9 * S, 3, 0.75 * S, m_spring(), mm((q[0], -27.5, q[1])), c, axis="Y", per=28)
        cyl(4.9, 1.0, (q[0], -28.0, q[1]), st, "Y", 0.3, parent=c); cyl(3.1, 3.0, (q[0], -29.8, q[1]), K.dark_metal(), "Y", 0.4, verts=6, parent=c)
    spin([(0, -27), (5, -27), (6.2, -26), (6.2, -24), (0, -24)], st, axis="Y", parent=c, n=48)
    # chain sprocket on the output shaft
    plate([sprocket_loop(14, 12.7 * 0.72)], 73, 78, gm2, 0.6, a2, holes=[ring_pts(8.6, 48)])
    spin([(8, 68), (14, 68), (14, 82), (12.5, 83), (8, 83)], st, axis="Y", parent=a2)

    def anim(u):
        t = TAU * (u % 1.0)
        a1.rotation_euler = (0, -t, 0)
        def beta(t1, t2):
            return psi + PI - TAU / t2 * (0.5 - (psi - t) * t1 / TAU)
        a2.rotation_euler = (0, -beta(14, 28), 0)
        for h, t1, t2 in free:
            h.rotation_euler = (0, -beta(t1, t2), 0)
    return anim


def sprocket_loop(n, p, roll=0.33):
    """Outline of a chain sprocket: n teeth, chain pitch p. A roller seat is at angle 0."""
    R = p / (2 * math.sin(PI / n)); rr = roll * p
    out = []
    for k in range(n):
        a = TAU * k / n; ca, sa = math.cos(a), math.sin(a)
        loc = []
        for d in np.linspace(-62, 62, 11):            # seat: arc on the side of the centre
            q = math.radians(180 + d); loc.append((R + rr * math.cos(q), rr * math.sin(q)))
        half = PI / n
        tip = [((R + 0.42 * p) * math.cos(half * f), (R + 0.42 * p) * math.sin(half * f)) for f in (0.86, 1.0)]
        fl = [((R + 0.20 * p) * math.cos(half * 0.70), (R + 0.20 * p) * math.sin(half * 0.70))]
        loc = sorted(loc, key=lambda t: t[1])
        pts = [(x, -y) for x, y in fl[::-1]] + loc + fl + tip
        out += [(x * ca - y * sa, x * sa + y * ca) for x, y in pts]
    return out


def merge(objs, parent=None):
    """Several objects melted into one mesh (keeps their materials)."""
    import bpy
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    bm = bmesh.new(); mats = []
    for o in objs:
        me = D.meshes.new_from_object(o.evaluated_get(dg)); me.transform(o.matrix_world)
        n = len(bm.faces); bm.from_mesh(me); bm.faces.ensure_lookup_table()
        for f in bm.faces[n:]:
            q = me.materials[f.material_index]
            if q not in mats:
                mats.append(q)
            f.material_index = mats.index(q)
    for o in objs:
        D.objects.remove(o, do_unlink=True)
    me = D.meshes.new("merged"); bm.to_mesh(me); bm.free()
    for q in mats:
        me.materials.append(q)
    o = D.objects.new("merged", me); K.link(o, parent)
    return o


@prop("eng_chain", loop=True, frames=96, yaw=24, ground=False, tags="chain drive: small front sprocket, chain, big rear sprocket", cam=dict(dist=9.4, height=1.9, look=(0, 0, 0.8)))
def eng_chain():
    g = enlarge(1.35); face_light(24, 120)
    p = 12.7; n1, n2 = 14, 42
    r1, r2 = p / (2 * math.sin(PI / n1)), p / (2 * math.sin(PI / n2))
    # distance of the wheels so that the chain is exactly 58 links
    links = 58

    def parts(d):
        b = math.asin((r2 - r1) / d); straight = math.sqrt(d * d - (r2 - r1) ** 2)
        return b, straight / p, (PI - 2 * b) / TAU * n1, (PI + 2 * b) / TAU * n2
    lo, hi = 120.0, 500.0
    for _ in range(60):
        d = (lo + hi) / 2; b, s, k1, k2 = parts(d)
        lo, hi = (d, hi) if 2 * s + k1 + k2 < links else (lo, d)
    x1, x2 = -d * 0.62, d * 0.38                     # front sprocket on the left, wheel on the right

    def at(t):
        """Middle of roller number t (a real number) on the path: over the top to the left, round the front, back below."""
        t %= links
        if t < s:                                    # upper run, from the wheel to the front
            f = t / s
            a = PI / 2 + b
            p0, p1 = (x2 + r2 * math.cos(a), r2 * math.sin(a)), (x1 + r1 * math.cos(a), r1 * math.sin(a))
            return p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f
        t -= s
        if t < k1:
            a = PI / 2 + b + t / n1 * TAU
            return x1 + r1 * math.cos(a), r1 * math.sin(a)
        t -= k1
        if t < s:
            f = t / s; a = -PI / 2 - b
            p0, p1 = (x1 + r1 * math.cos(a), r1 * math.sin(a)), (x2 + r2 * math.cos(a), r2 * math.sin(a))
            return p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f - 5.0 * math.sin(PI * f) ** 2
        t -= s
        a = -PI / 2 - b + t / n2 * TAU
        return x2 + r2 * math.cos(a), r2 * math.sin(a)
    # links
    gold = K.mat("c_gold", (0.92, 0.66, 0.27), 1, 0.24, wear=0.06); st = m_steel(); dk = K.mat("c_link", (0.34, 0.345, 0.36), 1, 0.26, wear=0.06)

    def link_(y, m, th=1.5, w=5.6):
        lp = outline(join(3.5, circ(-p / 2, 0, w), circ(p / 2, 0, w)), -16, -8, 16, 8, 0.8, 0.9)[0]
        return [plate([lp], q - th / 2, q + th / 2, m, 0.35, seg=2) for q in (-y, y)]
    inner = merge(link_(4.4, dk) + [spin([(2.3, -3.6), (4.1, -3.6), (4.25, -3.3), (4.25, 3.3), (4.1, 3.6), (2.3, 3.6)], st, axis="Y", n=32, loc=(x, 0, 0)) for x in (-p / 2, p / 2)], g)
    outer = merge(link_(6.2, gold) + [spin([(0, -8.2), (1.9, -8.2), (2.3, -7.8), (2.3, 7.8), (1.9, 8.2), (0, 8.2)], st, axis="Y", n=28, loc=(x, 0, 0)) for x in (-p / 2, p / 2)], g)
    items = []
    for i in range(links):
        o = D.objects.new("lk", (outer if i % 2 else inner).data); K.link(o, g); items.append(o)
    D.objects.remove(inner, do_unlink=True); D.objects.remove(outer, do_unlink=True)
    # front sprocket on its splined shaft
    fs = K.empty(mm((x1, 0, 0)), g); rs = K.empty(mm((x2, 0, 0)), g)
    sm = K.mat("c_spr", (0.40, 0.405, 0.42), 1, 0.25, wear=0.07)
    plate([sprocket_loop(n1, p)], -3.2, 3.2, sm, 0.8, fs, holes=[ring_pts(9.0, 48)])
    spin([(8, -7), (15, -7), (16, -6), (16, 6), (15, 7), (8, 7)], sm, axis="Y", parent=fs)
    sp = []
    for k in range(6):
        for u, q in ((0.06, 7.4), (0.42, 7.4), (0.50, 9.4), (0.98, 9.4)):
            c = (k + u) * TAU / 6; sp.append((q * math.cos(c), q * math.sin(c)))
    K.extrude([mm(q) for q in sp], 40 * S, st, 0.5 * S, mm((0, 9, 0)), (PI / 2, 0, 0), fs, smooth=25)
    for x in (-11.8, 11.8):
        hexbolt((x, -7, 0), 2.5, parent=fs, flange=False, h=2.4, m=K.dark_metal())
    plate([outline(join(4, circ(0, 0, 11), circ(-11.8, 0, 4.2), circ(11.8, 0, 4.2)), -20, -14, 20, 14, 1, 1)[0]], -8.4, -7, st, 0.3, fs, holes=[ring_pts(5, 32)])
    # rear sprocket with cut-outs, bolted to its carrier
    slot = []
    for k in range(6):
        a0, a1 = TAU * (k + 0.17) / 6, TAU * (k + 0.83) / 6
        lp = less(0, both(3.5, less(0, circ(0, 0, r2 - 14), circ(0, 0, 49)), both(3.5, lambda x, z, a=a0: x * math.sin(a) - z * math.cos(a), lambda x, z, a=a1: -x * math.sin(a) + z * math.cos(a))))
        slot.append(outline(lp, -80, -80, 80, 80, 1.5, 1.3)[0])
    plate([sprocket_loop(n2, p)], -2.9, 2.9, K.mat("c_spr2", (0.58, 0.585, 0.60), 1, 0.27, wear=0.07), 0.7, rs, holes=[ring_pts(26, 80)] + slot)
    hub = m_black()
    spin([(9, -12), (17, -12), (18, -11), (19, -3), (31, -3), (31, 3), (47, 3.2), (48, 4), (48, 16), (46, 18), (26, 22), (24, 44), (9, 44)], hub, axis="Y", parent=rs, smooth=30)
    for k in range(6):
        c = TAU * k / 6
        cyl(6.6, 1.4, (41 * math.cos(c), -3.5, 41 * math.sin(c)), st, "Y", 0.3, parent=rs)
        cyl(4.5, 5.0, (41 * math.cos(c), -6.4, 41 * math.sin(c)), st, "Y", 0.6, verts=6, parent=rs)
        cyl(2.6, 7.6, (41 * math.cos(c), -7.4, 41 * math.sin(c)), K.dark_metal(), "Y", 0.4, verts=32, parent=rs)
    bearing(rs, -9.6, 8.0, 16.6, 6)
    cyl(7.9, 70, (0, 10, 0), st, "Y", 0.8, verts=64, parent=rs); cyl(5, 1, (0, -25.2, 0), K.dark_metal(), "Y", 0.1, verts=40, parent=rs)
    spin([(8, -20), (12.2, -20), (13, -19), (13, -13), (8, -13)], st, axis="Y", n=6, parent=rs, smooth=20)

    def anim(u):
        t = 14.0 * (u % 1.0)
        for i, o in enumerate(items):
            q0, q1 = at(i + t), at(i + 1 + t)
            o.location = mm(((q0[0] + q1[0]) / 2, 0, (q0[1] + q1[1]) / 2)); o.rotation_euler = (0, -math.atan2(q1[1] - q0[1], q1[0] - q0[0]), 0)
        # a roller sits in a seat: seat angle = roller angle on each wheel (counted from the start of its arc)
        fs.rotation_euler = (0, -(PI / 2 + b + (t - s) / n1 * TAU), 0)
        rs.rotation_euler = (0, -(-PI / 2 - b + (t - 2 * s - k1) / n2 * TAU), 0)
    return anim


# ------------------------------------------------------------------ oil and filters
def stick(o, name, **kw):
    """Printed picture on the UV map of a quad."""
    import os
    key = "pic_" + name
    if key not in K.MATS:
        K.MATS[key] = K.image_mat(key, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", f"engine_{name}.png"), alpha=True, **kw)
        K.MATS[key].node_tree.nodes["Image Texture"].interpolation = "Linear"
    o.data.materials.clear(); o.data.materials.append(K.MATS[key])
    return o


@prop("eng_oil", loop=True, frames=90, yaw=-14, tags="oil bottle pouring golden engine oil into a glass", cam=dict(dist=9.4, height=2.3, look=(0, 0, 0.9)))
def eng_oil():
    g = enlarge(1.2)
    red = K.mat("o_red", (0.40, 0.012, 0.012), 0, 0.30, wear=0.05, coat=0.25, sss=0.05, sss_rgb=(1, 0.1, 0.05), bump=(260, 0.03))
    ANG = 106.0
    b = K.empty(parent=g); b.rotation_euler = (0, -math.radians(ANG), 0)
    # bottle: moulded body with a hollow handle on the right, neck on the left
    body = join(16, rect(0, 72, 50, 72, 14), rect(-21, 172, 17, 26, 8), bar(-14, 150, 38, 138, 30, 14), bar(8, 186, 41, 160, 9.5, 9.5), bar(41, 160, 41, 120, 9.5, 10))
    hole = join(4, bar(17, 157, 28, 149, 6.5, 6.5), bar(28, 149, 28, 124, 6.0, 5.0))
    f = less(5, body, hole)
    lp = outline(f, -60, -10, 60, 210, 1.6, 1.6)
    K_ = K.extrude([mm(p) for p in lp[0]], 60 * S, red, 15 * S, (0, 0, 0), (PI / 2, 0, 0), b, holes=[[mm(p) for p in lp[1]]], seg=7, smooth=60)
    # neck with thread and open mouth
    nx = -21
    prof = [(13.0, 192), (15.0, 196), (15.0, 199), (18.5, 199.6), (18.5, 202), (14.6, 202.6)]
    for i in range(3):
        z = 205 + 4.6 * i
        prof += [(14.4, z), (16.0, z + 0.9), (16.0, z + 1.7), (14.4, z + 2.8)]
    prof += [(14.4, 221), (13.8, 222), (12.6, 222), (12.0, 221), (12.0, 192)]
    spin(prof, red, parent=b, loc=(nx, 0, 0), n=96)
    # label front and back, level strip of clear plastic at the side
    for s in (-1, 1):
        q = K.quad(76 * S, 112 * S, mm((0, s * 30.25, 74)), None, (0, 0, 0 if s < 0 else PI), b); stick(q, "oil", rough=0.30, coat=0.4)
    # path of the oil
    th = math.radians(ANG)
    turn = lambda x, z: (x * math.cos(th) - z * math.sin(th), x * math.sin(th) + z * math.cos(th))     # noqa: E731
    lip = turn(nx - 9.0, 223); inn = turn(nx - 9.5, 196)
    base = -lip[1] + 205                                # height of the mouth above the table
    b.location = mm((-lip[0] - 40, 0, base))
    x0, z0 = -40.0, 205.0
    pts = [(inn[0] - lip[0] + x0, inn[1] + base), (x0, z0)]
    for i in range(1, 60):
        q = i / 59; fall = z0 - 42
        pts.append((x0 - 24 * q ** 0.62 - 0 * q, z0 - 2.0 * q - fall * q ** 1.35 if q < 1 else z0 - 2 - fall))
    path = np.array(curve(pts, 110))
    xe = path[-1, 0]
    tan = np.gradient(path, axis=0); tan /= np.linalg.norm(tan, axis=1)[:, None]
    oil = m_oil("o_oil", (0.985, 0.62, 0.03), 22.0, 5.0); oil2 = m_oil("o_oil2", (0.99, 0.70, 0.06), 5.5, 0.35)
    N, J = len(path), 28
    an = np.linspace(0, TAU, J, endpoint=False)
    faces = [(i * J + j, i * J + (j + 1) % J, (i + 1) * J + (j + 1) % J, (i + 1) * J + j) for i in range(N - 1) for j in range(J)] + [tuple(range(J)), tuple((N - 1) * J + j for j in range(J - 1, -1, -1))]
    u_ = np.linspace(0, 1, N)
    r0 = 3.9 + 4.6 * (1 - u_) ** 3 + 5.0 * np.clip((u_ - 0.955) / 0.045, 0, 1) ** 2
    wide = 1 + 0.75 * np.exp(-((u_ - 0.10) / 0.13) ** 2)

    def stream(t):
        r = r0 * (1 + 0.055 * np.sin(TAU * (4 * u_ ** 1.5 - 3 * t)) * u_ + 0.03 * np.sin(TAU * (9 * u_ ** 1.5 - 5 * t) + 1) * u_)
        dx = 0.9 * u_ * np.sin(TAU * (1.5 * u_ - 2 * t))
        c, s = np.cos(an), np.sin(an)
        nx_, nz_ = -tan[:, 1], tan[:, 0]
        A = (r / np.sqrt(wide))[:, None] * c; B = (r * wide)[:, None] * s
        return np.stack([(path[:, 0] + dx)[:, None] + A * nx_[:, None], B, path[:, 1][:, None] + A * nz_[:, None]], 2).reshape(-1, 3)
    st_ = make([tuple(p) for p in stream(0)], faces, oil, smooth=60, parent=g, weld=False)
    # glass jug with the oil in it
    gl = K.glass("o_glass", (0.97, 0.985, 0.98))
    j = K.empty(mm((xe, 0, 0)), g)
    spin([(0, 0), (43, 0), (46, 2.5), (46.6, 6), (47.6, 96), (48.8, 98), (48.2, 99.4), (46.4, 98.8), (45.4, 94), (44.2, 9), (41, 6), (0, 5.4)], gl, parent=j, n=160, smooth=60)
    LV = 44.0
    ring_r = np.concatenate([np.linspace(0.5, 40, 70), [42.5, 43.8, 44.35]])

    def surface(t):
        d = ring_r
        z = LV + 1.7 * np.exp(-d / 15) * np.sin(TAU * (d / 11 - 3 * t)) + np.where(d > 42, (d - 42) * 0.45, 0)
        return z
    rr = np.concatenate([ring_r, [43.9, 40.8, 0.5]]); M = 128; aa = np.linspace(0, TAU, M, endpoint=False)

    def pool(t):
        z = np.concatenate([surface(t), [9.4, 6.6, 6.0]])
        return np.stack([rr[:, None] * np.cos(aa), rr[:, None] * np.sin(aa), np.broadcast_to(z[:, None], (len(rr), M))], 2).reshape(-1, 3)
    pf = [(i * M + k, i * M + (k + 1) % M, (i + 1) * M + (k + 1) % M, (i + 1) * M + k) for i in range(len(rr) - 1) for k in range(M)] + [tuple(range(M)), tuple((len(rr) - 1) * M + k for k in range(M))]
    po = make([tuple(p) for p in pool(0)], pf, oil2, smooth=70, parent=j, weld=False)
    # a few bubbles where the oil dives in
    bub = K.mat("o_bub", (1.0, 0.80, 0.35), 0, 0.03, trans=1.0, ior=1.2)
    bs = []
    for i in range(9):
        o = K.ico((0.7 + 0.25 * (i % 4)) * S, (0, 0, 0), bub, 2, j); bs.append((o, i * 2.4, 5 + 1.6 * (i % 5), i / 9))
    K.area("back", (-2.4, 3.0, 1.4), (-0.4, 0, 0.6), 2.4, 130, (1.0, 0.93, 0.80), reflect=False)

    def anim(u):
        u %= 1.0
        for o, fn in ((st_, stream), (po, pool)):
            o.data.vertices.foreach_set("co", (fn(u) * S).astype(np.float32).ravel()); o.data.update()
        for o, a, r_, p in bs:
            q = (u + p) % 1.0
            o.location = mm(((r_ + 9 * q) * math.cos(a), (r_ + 9 * q) * math.sin(a), LV - 1.2 - 16 * (1 - q) ** 2)); s = min(1, q * 6, (1 - q) * 6); o.scale = (s, s, s)
    return anim


def paper(name, dusty):
    """Pleated filter paper; dusty = covered with grey-brown road dust."""
    m = K.mat(name, (0.80, 0.72, 0.50), 0, 0.82, sss=0.05, sss_rgb=(0.6, 0.45, 0.25), spec=0.25)
    c = Calc(m); b = m.node_tree.nodes["Principled BSDF"]
    p = c.v("MULTIPLY", c.node("TexCoord").outputs["Object"], (1 / S, 1 / S, 1 / S))
    fine = c.noise(p, 1.6, 5, 0.7); big = c.noise(p, 0.045, 5, 0.6, 0.6)
    if dusty:
        s = c.node("SeparateXYZ"); c.put(s.inputs[0], p)
        r = c.v("LENGTH", c.v("MULTIPLY", p, (1, 1, 0)), out=1)
        d = c.f("ADD", c.f("ADD", c.f("MULTIPLY", big, 0.95), c.f("MULTIPLY", fine, 0.32)), c.ramp(r, 47, 61, -0.05, 0.10))
        col = c.colours(c.ramp(d, 0.40, 0.90, kind="LINEAR"), [(0.0, (0.40, 0.29, 0.155)), (0.30, (0.24, 0.17, 0.10)), (0.64, (0.115, 0.086, 0.060)), (1.0, (0.045, 0.037, 0.030))])
    else:
        col = c.colours(c.f("ADD", c.f("MULTIPLY", big, 0.5), c.f("MULTIPLY", fine, 0.5)), [(0.30, (0.74, 0.63, 0.38)), (0.70, (0.86, 0.78, 0.56))])
    c.put(b.inputs["Base Color"], col)
    bp = c.node("Bump"); bp.inputs["Strength"].default_value = 0.75 if dusty else 0.16; bp.inputs["Distance"].default_value = 0.012
    c.put(bp.inputs["Height"], fine); c.put(b.inputs["Normal"], bp.outputs[0])
    return m


def dust_over(m, amount=0.5):
    """Dust lying on a clean material, more on the faces that look up."""
    c = Calc(m); b = m.node_tree.nodes["Principled BSDF"]
    p = c.v("MULTIPLY", c.node("TexCoord").outputs["Object"], (1 / S, 1 / S, 1 / S))
    n = c.f("ADD", c.f("MULTIPLY", c.noise(p, 0.07, 6, 0.7), 0.7), c.f("MULTIPLY", c.noise(p, 0.9, 4, 0.7), 0.3))
    s = c.node("SeparateXYZ"); c.put(s.inputs[0], c.node("NewGeometry").outputs["Normal"])
    k = c.ramp(c.f("ADD", n, c.f("MULTIPLY", s.outputs[2], 0.13)), 0.62 - 0.25 * amount, 0.80 - 0.22 * amount)
    mx = c.node("Mix"); mx.data_type = "RGBA"
    c.put(mx.inputs[0], k); mx.inputs[6].default_value = b.inputs["Base Color"].default_value; mx.inputs[7].default_value = (0.13, 0.092, 0.056, 1)
    c.put(b.inputs["Base Color"], mx.outputs[2]); c.put(b.inputs["Roughness"], c.ramp(k, 0, 1, 0.45, 0.95))
    return m


def air_filter(dirty):
    g = enlarge(2.5); H, R1, R0, n = 104.0, 60.0, 44.0, 62
    rnd = np.random.default_rng(5)
    pap = paper("f_dirty" if dirty else "f_clean", dirty)
    # folded paper: rounded folds, slightly uneven like a real one
    pts = []
    for k in range(n):
        j0, j1, da = rnd.uniform(-0.8, 0.5), rnd.uniform(-0.6, 0.6), rnd.uniform(-0.09, 0.09)
        for u, q in ((-0.115, R1 - 1.2), (-0.07, R1 - 0.2), (0.0, R1), (0.07, R1 - 0.2), (0.115, R1 - 1.2), (0.385, R0 + 1.2), (0.43, R0 + 0.2), (0.5, R0), (0.57, R0 + 0.2), (0.615, R0 + 1.2)):
            a = (k + u + (da if abs(u) < 0.2 else 0)) * TAU / n; q += j0 if abs(u) < 0.2 else j1; pts.append((q * math.cos(a), q * math.sin(a), k + u))
    zs = np.linspace(6, H - 6, 15); J = len(pts); v = []
    for z in zs:
        for x, y, k in pts:
            w = 0.012 * math.sin(z * 0.06 + k * 2.1) + 0.006 * math.sin(z * 0.17 + k * 5.3)
            v.append((x * math.cos(w) - y * math.sin(w), x * math.sin(w) + y * math.cos(w), z))
    f = [(i * J + j, i * J + (j + 1) % J, (i + 1) * J + (j + 1) % J, (i + 1) * J + j) for i in range(len(zs) - 1) for j in range(J)]
    make(v, f, pap, smooth=50, parent=g, weld=False)
    # threads of glue that keep the folds apart
    glue = K.mat("f_glue2" if dirty else "f_glue", (0.13, 0.095, 0.06) if dirty else (0.86, 0.80, 0.62), 0, 0.5)
    for z in (H * 0.36, H * 0.64):
        K.tube([mm(((R1 + 0.3 + 0.35 * math.sin(k * n)) * math.cos(k), (R1 + 0.3 + 0.35 * math.sin(k * n)) * math.sin(k), z)) for k in np.linspace(0, TAU, n * 6, endpoint=False)], 0.75 * S, glue, True, g, False)
    # moulded rubber ends
    rub = K.mat("f_rub2" if dirty else "f_rub", (0.62, 0.115, 0.012), 0, 0.42, bump=(190, 0.05), wear=0.06, sss=0.03)
    if dirty:
        dust_over(rub, 0.75)
    top = [(36, 0), (62, 0), (64.2, 1.2), (65, 3.4), (65, 7.4), (64.2, 9.4), (62, 10.2), (60, 9.6), (40, 9.6), (36, 9.6)]
    spin(top, rub, parent=g, n=180, smooth=40)
    q = [(36, H - 9.6), (60, H - 9.6), (62, H - 10.2), (64.2, H - 9.4), (65, H - 7.4), (65, H - 3.4), (64.2, H - 1.2), (62, H), (58, H), (57, H - 1.6), (54, H - 1.6), (53, H + 1.4), (50.6, H + 3.2), (48.2, H + 1.4), (47.2, H - 1.6), (43, H - 1.6), (42, H), (38, H), (36, H - 1.5)]
    spin(q, rub, parent=g, n=180, smooth=40)
    # perforated steel tube inside
    cage = K.mat("f_cage", (0.58, 0.59, 0.61), 1, 0.30, wear=0.08)
    if dirty:
        dust_over(cage, 0.35)
    nh, rows = 40, 15; v, f = [], []
    # every cell of the tube is a square with a six-sided hole
    for i in range(rows):
        for k in range(nh):
            b0 = len(v); cz = 5 + (H - 10) * (i + 0.5) / rows; dz = (H - 10) / rows; ca = (k + 0.5) * TAU / nh; dw = TAU / nh
            sq = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]
            for ex, ez in sq:
                v.append((41 * math.cos(ca + ex * dw / 2), 41 * math.sin(ca + ex * dw / 2), cz + ez * dz / 2))
            for ex, ez in sq:
                l_ = math.hypot(ex, ez); v.append((41 * math.cos(ca + 0.62 * ex / l_ * dw / 2), 41 * math.sin(ca + 0.62 * ex / l_ * dw / 2), cz + 0.62 * ez / l_ * dz / 2))
            f += [(b0 + j, b0 + (j + 1) % 8, b0 + 8 + (j + 1) % 8, b0 + 8 + j) for j in range(8)]
    make(v, f, cage, smooth=60, parent=g)
    if dirty:                                            # grit and fluff on the folds, on the rim and on the table
        gm = K.mat("f_grit", (0.085, 0.064, 0.044), 0, 0.95, spec=0.1); gl = K.mat("f_grit2", (0.24, 0.18, 0.115), 0, 0.95, spec=0.1)
        ico = [(0, 0, 1), (0.94, 0, 0.3), (0.29, 0.89, 0.3), (-0.76, 0.55, 0.3), (-0.76, -0.55, 0.3), (0.29, -0.89, 0.3), (0, 0, -0.6)]
        fi = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 1), (6, 2, 1), (6, 3, 2), (6, 4, 3), (6, 5, 4), (6, 1, 5)]
        for mt, count, big in ((gm, 1700, 1.15), (gl, 1500, 0.8)):
            v, f = [], []
            for i in range(count):
                z_ = rnd.uniform(0, 1); a = rnd.uniform(0, TAU); s = rnd.uniform(0.25, 1.0) ** 2 * big
                if z_ < 0.62:
                    k = rnd.integers(n); u = rnd.normal(0, 0.10); a = (k + u) * TAU / n; q = R1 + 0.1 - abs(u) * 22; p = (q * math.cos(a), q * math.sin(a), 10 + rnd.uniform(0, 1) ** 1.3 * (H - 20))
                elif z_ < 0.78:
                    q = rnd.uniform(43, 47) if rnd.uniform() < 0.5 else rnd.uniform(54, 57); p = (q * math.cos(a), q * math.sin(a), H - 1.5)
                else:
                    q = 65 + abs(rnd.normal(0, 13)); p = (q * math.cos(a), q * math.sin(a), 0.25 * s)
                b0 = len(v); t_ = rnd.uniform(0.6, 1.4, 3)
                v += [(p[0] + x * s * t_[0], p[1] + y * s * t_[1], p[2] + z * s * t_[2]) for x, y, z in ico]; f += [tuple(b0 + j for j in q_) for q_ in fi]
            o = make(v, f, mt, smooth=80, parent=g, weld=False); o["nofit"] = 1


FILTER = dict(swing=16, yaw=12, cam=dict(dist=9.4, height=3.7, look=(0, 0, 0.7)))


@prop("eng_filter_clean", tags="clean paper air filter", **FILTER)
def eng_filter_clean():
    air_filter(False)


@prop("eng_filter_dirty", tags="air filter clogged with dust", **FILTER)
def eng_filter_dirty():
    air_filter(True)
