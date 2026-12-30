"""Objects: energy, streets and nature's building blocks (motor, pipes, power line, transformer, fire, water, ice, road, shop ...)."""
import math
import os
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, noise as mnoise

import kit as K
from kit import TAU
from props_registry import prop

D = bpy.data
PI = math.pi
TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "pow_")
FRONT = (PI / 2, 0, 0)                                                      # an outline (right, up) that faces the camera
SIDE = tuple(Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0))).to_euler())          # an outline (depth, up) swept from left to right


# ================================================================== helpers: materials
def _new(m, kind, **inputs):
    n = m.node_tree.nodes.new(kind)
    for k, v in inputs.items():
        n.inputs[k.replace("_", " ")].default_value = v
    return n


def _bsdf(m):
    return m.node_tree.nodes["Principled BSDF"]


def _wire(m, a, b):
    m.node_tree.links.new(a, b)


def noise(m, scale=(1, 1, 1), detail=5, rough=0.6, coord="Object"):
    tc = _new(m, "ShaderNodeTexCoord"); mp = _new(m, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale if isinstance(scale, (tuple, list)) else (scale,) * 3
    t = _new(m, "ShaderNodeTexNoise", Scale=1.0, Detail=detail, Roughness=rough)
    _wire(m, tc.outputs[coord], mp.inputs[0]); _wire(m, mp.outputs[0], t.inputs["Vector"])
    return t.outputs["Fac"]


def ramp(m, fac, stops):
    r = _new(m, "ShaderNodeValToRGB"); e = r.color_ramp.elements
    while len(e) < len(stops):
        e.new(0.5)
    for q, (p, c) in zip(e, stops):
        q.position = p; q.color = (*c, 1) if len(c) == 3 else c
    _wire(m, fac, r.inputs[0])
    return r.outputs[0]


def remap(m, fac, a, b, c, d):
    r = _new(m, "ShaderNodeMapRange")
    for i, v in enumerate((a, b, c, d)):
        r.inputs[i + 1].default_value = v
    _wire(m, fac, r.inputs[0])
    return r.outputs[0]


def bumpy(m, fac, strength=0.3, dist=0.02):
    b = _bsdf(m); bp = _new(m, "ShaderNodeBump", Strength=strength, Distance=dist)
    old = b.inputs["Normal"].links
    if old:
        _wire(m, old[0].from_socket, bp.inputs["Normal"])
    _wire(m, fac, bp.inputs["Height"]); _wire(m, bp.outputs[0], b.inputs["Normal"])
    return m


def mottled(name, stops, scale=3.0, rough=0.6, bump=0.0, bump_scale=40.0, metal=0.0, detail=8, coat=0.0, rvar=0.0, spec=0.5):
    """Uneven colour (concrete, soil, old paint, galvanising) through colour stops."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, stops[0][1], metal, rough, coat=coat, spec=spec)
    f = noise(m, scale, detail, 0.65)
    _wire(m, ramp(m, f, stops), _bsdf(m).inputs["Base Color"])
    if rvar:
        _wire(m, remap(m, f, 0.3, 0.7, rough - rvar, rough + rvar), _bsdf(m).inputs["Roughness"])
    if bump:
        bumpy(m, noise(m, bump_scale, 6, 0.65), bump)
    return m


def picture(name, rough=0.35, emis=0.0, metal=0.0, coat=0.0, alpha=False):
    key = f"pic_{name}_{rough}_{emis}_{metal}"
    if key not in K.MATS:
        K.MATS[key] = K.image_mat(key, TEX + name + ".png", rough, emis, metal, coat, alpha)
    return K.MATS[key]


def concrete():
    return mottled("concrete", [(0.30, (0.30, 0.29, 0.275)), (0.52, (0.42, 0.41, 0.39)), (0.72, (0.52, 0.51, 0.485))], 2.6, 0.86, 0.35, 42)


def galvanised():
    return mottled("galv", [(0.35, (0.42, 0.44, 0.46)), (0.65, (0.62, 0.64, 0.66))], 9, 0.40, 0.05, 60, 1, 5, rvar=0.10)


def porcelain():
    return K.mat("porcelain", (0.17, 0.055, 0.026), 0, 0.16, coat=1.0, coat_rough=0.05, wear=0.05)


# ================================================================== helpers: shapes
def fast(verts, faces, m=None, smooth=0, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), name="fast", uv=None, mats=None, idx=None):
    """Big mesh from numpy arrays: verts (n, 3), faces (k, 3 or 4); smooth = angle in degrees (0 flat)."""
    verts = np.asarray(verts, np.float32); faces = np.asarray(faces, np.int32)
    k, w = faces.shape
    me = D.meshes.new(name); me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(k * w); me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(k); me.polygons.foreach_set("loop_start", np.arange(0, k * w, w, dtype=np.int32))
    if uv is not None:
        me.uv_layers.new(name="uv").data.foreach_set("uv", np.asarray(uv, np.float32)[faces.ravel()].ravel())
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.full(k, bool(smooth)))
    if smooth and smooth < 180:
        me.set_sharp_from_angle(angle=math.radians(smooth))
    o = D.objects.new(name, me); K.link(o, parent); o.location = loc; o.rotation_euler = rot
    for q in (mats or ([m] if m else [])):
        me.materials.append(q)
    if idx is not None:
        me.polygons.foreach_set("material_index", np.asarray(idx, np.int32))
    return o


def mesh_data(o):
    """(verts, triangles) of an object, which is removed: the pattern for swarm()."""
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    me = D.meshes.new_from_object(o.evaluated_get(dg)); me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", v)
    f = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", f)
    M = np.array(o.matrix_basis); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    D.objects.remove(o, do_unlink=True)
    return v, f.reshape(-1, 3)


def swarm(base, mats, m=None, smooth=40, parent=None, name="swarm"):
    """Thousands of copies of one small shape melted into one mesh. base = (verts, faces), mats = (n, 4, 4)."""
    v, f = base; mats = np.asarray(mats, np.float32); n = len(mats)
    V = np.einsum("nij,kj->nki", mats[:, :3, :3], v) + mats[:, None, :3, 3]
    F = (f[None] + (np.arange(n) * len(v))[:, None, None]).reshape(-1, f.shape[1])
    return fast(V.reshape(-1, 3), F, m, smooth, parent, name=name)


def places(pos, scale=1.0, rot=None):
    pos = np.asarray(pos, np.float32); n = len(pos)
    M = np.zeros((n, 4, 4), np.float32); M[:, 3, 3] = 1; M[:, :3, 3] = pos
    a = np.zeros((n, 3), np.float32) if rot is None else np.asarray(rot, np.float32)
    cx, cy, cz = np.cos(a).T; sx, sy, sz = np.sin(a).T
    R = np.empty((n, 3, 3), np.float32)
    R[:, 0, 0] = cy * cz; R[:, 0, 1] = sx * sy * cz - cx * sz; R[:, 0, 2] = cx * sy * cz + sx * sz
    R[:, 1, 0] = cy * sz; R[:, 1, 1] = sx * sy * sz + cx * cz; R[:, 1, 2] = cx * sy * sz - sx * cz
    R[:, 2, 0] = -sy; R[:, 2, 1] = sx * cy; R[:, 2, 2] = cx * cy
    s = np.asarray(scale, np.float32)
    s = np.broadcast_to(s[:, None] if s.ndim == 1 else s, (n, 3))
    M[:, :3, :3] = R * s[:, None, :]
    return M


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def wires(paths, r, m=None, sides=8, parent=None, smooth=60, section=None, up=None, loc=(0, 0, 0)):
    """Many wires (or bars with any cross-section) melted into one mesh. paths = (n, p, 3) points, all with the same count."""
    P = np.asarray(paths, np.float64)
    if P.ndim == 2:
        P = P[None]
    n, p, _ = P.shape
    T = np.empty_like(P); T[:, 1:-1] = P[:, 2:] - P[:, :-2]; T[:, 0] = P[:, 1] - P[:, 0]; T[:, -1] = P[:, -1] - P[:, -2]; T = _unit(T)
    if up is None:
        ref = np.where(np.abs(T[:, 0, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    else:
        ref = np.broadcast_to(np.asarray(up, np.float64), (n, 3))
    N = _unit(ref - (ref * T[:, 0]).sum(-1, keepdims=True) * T[:, 0])
    if section is None:
        a = TAU * np.arange(sides) / sides; sec = np.stack([np.cos(a), np.sin(a)], 1) * r
    else:
        sec = np.asarray(section, np.float64) * r
    q = len(sec); V = np.empty((n, p, q, 3))
    for i in range(p):
        N = _unit(N - (N * T[:, i]).sum(-1, keepdims=True) * T[:, i]); B = np.cross(T[:, i], N)
        V[:, i] = P[:, i, None] + sec[None, :, :1] * N[:, None] + sec[None, :, 1:] * B[:, None]
    i, k = np.meshgrid(np.arange(p - 1), np.arange(q), indexing="ij"); k2 = (k + 1) % q
    f = np.stack([i * q + k, i * q + k2, (i + 1) * q + k2, (i + 1) * q + k], -1).reshape(-1, 4)
    f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    e = (p - 1) * q
    cap = [(0, j + 1, j) for j in range(1, q - 1)] + [(e, e + j, e + j + 1) for j in range(1, q - 1)]
    f = np.concatenate([f, np.array(cap)])
    F = (f[None] + (np.arange(n) * p * q)[:, None, None]).reshape(-1, 3)
    return fast(V.reshape(-1, 3), F, m, smooth, parent, loc)


ANGLE = [(0, 0), (1, 0), (1, 0.16), (0.16, 0.16), (0.16, 1), (0, 1)]        # rolled steel angle


def bars(segs, w, m, up=None, section=None, parent=None):
    """Straight steel members [(a, b), ...]: rolled angles by default."""
    return wires(np.asarray(segs, np.float64), w, m, section=ANGLE if section is None else section, up=up, parent=parent, smooth=0)


def revolve(prof, m, a0=0.0, a1=360.0, cap=None, parent=None, seg=160, smooth=32):
    """Closed profile [(radius, x), ...] turned around the x axis from a0 to a1 degrees (0 = away, 90 = up, 180 = to the viewer);
    a part-turn leaves flat cut faces in the material cap."""
    full = abs(a1 - a0) >= 359.9; n = seg if full else max(3, int(seg * (a1 - a0) / 360)); q = len(prof)
    v = []
    for k in range(n if full else n + 1):
        a = math.radians(a0 + (a1 - a0) * k / n); c, s = math.cos(a), math.sin(a)
        v += [(x, r * c, r * s) for r, x in prof]
    f = [(k * q + j, k * q + (j + 1) % q, ((k + 1) % n if full else k + 1) * q + (j + 1) % q, ((k + 1) % n if full else k + 1) * q + j)
         for k in range(n) for j in range(q)]
    if not full:
        f += [tuple(range(q)), tuple(n * q + j for j in range(q - 1, -1, -1))]
    o = K.mesh_obj("rev", v, f, m, smooth, parent=parent)
    if cap and not full:
        o.data.materials.append(cap)
        for p in o.data.polygons:
            if p.loop_total == q and q != 4 or p.index >= len(f) - 2:
                p.material_index = 1; p.use_smooth = False
    return o


def circle(r, n=64, x=0.0, y=0.0):
    return [(x + r * math.cos(TAU * i / n), y + r * math.sin(TAU * i / n)) for i in range(n)]


def side(pts, width, m=None, bevel=0.01, loc=(0, 0, 0), parent=None, holes=()):
    """Outline (depth y, height z) swept sideways along x."""
    return K.extrude(pts, width, m, bevel, loc, SIDE, parent, holes)


def front(pts, depth, m=None, bevel=0.01, loc=(0, 0, 0), parent=None, holes=(), seg=3):
    """Outline (x, z) facing the camera, depth thick."""
    return K.extrude(pts, depth, m, bevel, loc, FRONT, parent, holes, seg)


def pt(r, deg):
    a = math.radians(deg)
    return (r * math.cos(a), r * math.sin(a))


def cap_faces(o, m, nx=None, test=None):
    """Give the faces chosen by test(centre, normal) another material."""
    o.data.materials.append(m); i = len(o.data.materials) - 1
    for p in o.data.polygons:
        if test(p.center, p.normal):
            p.material_index = i
    return o


def sun(direction=(-0.55, -0.75, 1.0), power=3.2, soft=1.2, rgb=(1.0, 0.94, 0.86)):
    """Sunlight for buildings and other big things outside (does not turn with the object)."""
    l_ = D.lights.new("sun", "SUN"); l_.energy = power; l_.angle = math.radians(soft); l_.color = rgb
    o = D.objects.new("sun", l_); bpy.context.collection.objects.link(o)
    o.rotation_euler = (-Vector(direction)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    k = D.objects["key"]; o.parent = k; o.matrix_parent_inverse = k.matrix_world.inverted()
    return o


# ================================================================== electric motor
@prop("motor", loop=True, frames=72, yaw=-34, tags="electric motor cut open: copper windings, squirrel cage rotor turning, cooling fan",
      cam=dict(height=3.6, look=(0, 0, 0.7)), fit=0.92)
def motor():
    g = K.empty((0, 0, 0.72)); W0, W1 = 104, 206                            # the window cut into the housing (degrees)
    blue = K.mat("motorblue", (0.018, 0.075, 0.19), 0.1, 0.36, coat=0.5, coat_rough=0.15, bump=(140, 0.10), wear=0.06)
    red = K.mat("cutred", (0.50, 0.035, 0.022), 0, 0.42, wear=0.05)
    st, dk = K.steel(), K.dark_metal()
    cu = K.mat("enamel", (0.80, 0.30, 0.115), 1, 0.27, coat=0.6, coat_rough=0.12, wear=0.05)
    # housing with cooling fins
    pts = []
    a = W1
    while a < W0 + 360:
        b = a % 360
        fin = 0.0 if 243 < b < 297 or 68 < b < 104 else 0.085
        pts += [pt(0.515, a), pt(0.515, a + 3.4)] + ([pt(0.515 + fin, a + 4.0), pt(0.515 + fin, a + 5.6), pt(0.515, a + 6.2)] if fin else [pt(0.515, a + 5)])
        a += 7.2
    pts = [p for p in pts] + [pt(0.515, W0)] + [pt(0.462, W0 + 360 - (360 - W1 + W0) * i / 90) for i in range(91)]
    hs = side(pts, 1.34, blue, 0.004, parent=g)
    for s0, s1 in ((W1, 1), (W0, -1)):
        d = Vector((0, -math.sin(math.radians(s0)) * -s1, math.cos(math.radians(s0)) * -s1))
        radial = Vector((0, *pt(1, s0)))
        cap_faces(hs, red, test=lambda c, n, r_=radial: False)
    # (cut faces: thin red plates on the two cut edges, as on training models)
    for a in (W0, W1):
        c, s = pt(1, a); e = 1 if a == W1 else -1
        q = K.box(1.335, 0.052, 0.006, (0, 0.4885 * c, 0.4885 * s), red, 0.001, rot=(math.radians(a), 0, 0), parent=g)
        q.location += Vector((0, s * e * 0.002, -c * e * 0.002))
    for x in (-0.655, 0.655):                                               # flange rings
        revolve([(0.462, x - 0.03), (0.545, x - 0.03), (0.545, x + 0.03), (0.462, x + 0.03)], blue, W1, W0 + 360, red, g)
    # stator: steel sheets with slots, a smaller window
    lam = K.mat("lam", (0.42, 0.43, 0.45), 1, 0.33, wear=0.05)
    wv = _new(lam, "ShaderNodeTexWave", Scale=26.0, Distortion=0.0); wv.bands_direction = "Z"; tc = _new(lam, "ShaderNodeTexCoord")
    _wire(lam, tc.outputs["Object"], wv.inputs["Vector"])
    bumpy(lam, wv.outputs["Fac"], 0.5, 0.006)
    _wire(lam, ramp(lam, wv.outputs["Fac"], [(0.0, (0.20, 0.205, 0.215)), (0.45, (0.50, 0.51, 0.53))]), _bsdf(lam).inputs["Base Color"])
    NS = 24; S0, S1 = 120.0, 195.0
    inner = []
    for k in range(NS):
        c = k * 15.0
        inner += [pt(0.292, c - 6.6), pt(0.292, c - 1.7), pt(0.304, c - 1.7), pt(0.312, c - 4.1), pt(0.395, c - 4.4), pt(0.408, c - 2.8),
                  pt(0.408, c + 2.8), pt(0.395, c + 4.4), pt(0.312, c + 4.1), pt(0.304, c + 1.7), pt(0.292, c + 1.7), pt(0.292, c + 6.6)]
    keep = [k for k in range(NS) if not S0 < k * 15.0 < S1]
    ring_in = [p for k in list(range(13, 24)) + list(range(0, 9)) for p in inner[k * 12:k * 12 + 12]]
    ol = [pt(0.460, S1 - 3.7 + (360 - S1 + S0 + 7.4) * i / 120) for i in range(121)]
    side(ol + ring_in[::-1], 0.84, lam, 0.002, parent=g)
    # copper in the slots, slot paper
    paper = K.mat("slotpaper", (0.62, 0.55, 0.36), 0, 0.6)
    rnd = random.Random(3); seg = []
    for k in keep:
        for rr in (0.322, 0.340, 0.358, 0.376, 0.394):
            for da in (-2.6, -0.1, 2.4):
                y, z = pt(rr, k * 15 + da); seg.append([(-0.46, y, z), (0.46, y, z)])
    wires(seg, 0.0095, cu, 8, g)
    # coil heads: every coil leaves one slot on the outer layer, crosses over and dives into another slot on the inner layer
    for sgn in (-1, 1):
        P = []
        for k in range(NS):
            for j in range(12):
                lay, col = j // 4, j % 4
                u = np.linspace(0, 1, 26)
                th = np.radians(k * 15.0 + 75.0 * (u * u * (3 - 2 * u)) + (col - 1.5) * 1.7 * (1 - 0.0 * u))
                nose = np.sin(PI * np.clip(u, 0, 1)) ** 0.72
                x = 0.40 + nose * (0.155 + lay * 0.020) + (col - 1.5) * 0.004 * nose
                rr = 0.400 - 0.080 * (u * u * (3 - 2 * u)) - lay * 0.013 + 0.030 * nose
                P.append(np.stack([sgn * x, rr * np.cos(th), rr * np.sin(th)], 1))
        wires(P, 0.0088, cu, 7, g)
        cord = K.mat("cord", (0.72, 0.68, 0.58), 0, 0.8)
        for k in range(24):                                                 # lacing cord
            a = k * 15 + 7
            L = [(sgn * (0.505 + 0.075 * math.cos(q)), *pt(0.376 + 0.062 * math.sin(q), a + 1.5 * math.sin(q))) for q in np.linspace(0, TAU, 20)]
            wires([L], 0.0055, cord, 6, g)
    # rotor: steel with skewed aluminium bars, end rings with small fan blades, shaft
    rot = K.empty((0, 0, 0), g)
    alu = K.mat("rotoralu", (0.74, 0.75, 0.77), 1, 0.30, wear=0.08); rs = K.mat("rotorsteel", (0.17, 0.17, 0.185), 1, 0.38, wear=0.08)
    NB, n, L = 20, 360, 24; v, f, idx = [], [], []
    for i in range(L + 1):
        x = -0.40 + 0.80 * i / L; sk = 16.0 * i / L
        for k in range(n):
            ph = ((k * 360 / n) % (360 / NB)) / (360 / NB)
            v.append((x, *pt(0.282 if ph > 0.36 else 0.2775, k * 360 / n + sk)))
    for i in range(L):
        for k in range(n):
            f.append((i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k))
            idx.append(1 if ((k * 360 / n) % (360 / NB)) / (360 / NB) < 0.33 else 0)
    fast(v, f, None, 25, rot, mats=[rs, alu], idx=idx)
    for s in (-1, 1):
        revolve([(0.10, s * 0.40), (0.281, s * 0.40), (0.281, s * 0.452), (0.272, s * 0.46), (0.175, s * 0.46), (0.165, s * 0.43), (0.10, s * 0.43)], alu, parent=rot)
        for k in range(10):
            y, z = pt(0.228, k * 36)
            K.box(0.11, 0.075, 0.016, (s * 0.50, y, z), alu, 0.005, 2, (math.radians(k * 36), 0, 0), rot)
    shaft = [(0, 1.22), (0.072, 1.22), (0.080, 1.212), (0.080, 0.86), (0.094, 0.855), (0.094, 0.66), (0.112, 0.655), (0.112, -0.60), (0.09, -0.605), (0.09, -0.98), (0, -0.98)]
    sh = K.lathe([(r, z) for r, z in shaft], m=st, axis="X", parent=rot, smooth=25)
    key = K.rbox(0.26, 0.040, 0.030, 0.019, (1.04, 0, 0.078), K.brass(), 0.004, parent=rot)
    for i in range(1, 1):
        pass
    # bearings
    for x in (0.735, -0.715):
        revolve([(0.095, x - 0.045), (0.125, x - 0.045), (0.125, x - 0.02), (0.118, x), (0.125, x + 0.02), (0.125, x + 0.045), (0.095, x + 0.045)], K.chrome(), parent=rot)
        revolve([(0.165, x - 0.045), (0.20, x - 0.045), (0.20, x + 0.045), (0.165, x + 0.045), (0.165, x + 0.02), (0.172, x), (0.165, x - 0.02)], st, W1 - 4, W0 + 364, st, g)
        cage = K.empty((x, 0, 0), rot)
        for k in range(10):
            K.sphere(0.027, (0, *pt(0.146, 36 * k)), K.chrome(), parent=cage, seg=24)
    # end shields (cast), cut in the same window, with ribs and bolts
    def shield(s):
        x = lambda q: s * q   # noqa: E731
        prof = [(0.200, x(0.675)), (0.300, x(0.700)), (0.462, x(0.660)), (0.462, x(0.685)), (0.560, x(0.685)), (0.560, x(0.745)), (0.46, x(0.752)),
                (0.33, x(0.775)), (0.245, x(0.800)), (0.235, x(0.835)), (0.115, x(0.840)), (0.115, x(0.79)), (0.200, x(0.79))]
        o = revolve(prof, blue, W1, W0 + 360, red, g, smooth=24)
        for k in range(8):
            a = 45 * k + 22
            if W0 - 3 < a % 360 < W1 + 3:
                continue
            y, z = pt(0.35, a); K.box(0.05, 0.22, 0.028, (x(0.782), y, z), blue, 0.010, 3, (math.radians(a), 0, 0), g)
        for a in (45, 90, 225, 270, 315, 0):
            y, z = pt(0.515, a + 1); K.cyl(0.026, 0.03, (x(0.755), y, z), st, "X", 0.005, 6, parent=g)
        return o
    shield(1); shield(-1)
    revolve([(0.083, 0.838), (0.150, 0.838), (0.150, 0.850), (0.10, 0.868), (0.083, 0.868)], K.rubber(), parent=g)
    # fan and its cover
    fan = K.mat("fan", (0.045, 0.047, 0.052), 0, 0.38, wear=0.06)
    revolve([(0.085, -0.88), (0.17, -0.88), (0.17, -0.90), (0.41, -0.885), (0.41, -0.897), (0.17, -0.985), (0.085, -0.985)], fan, parent=rot)
    for k in range(8):
        y, z = pt(0.285, 45 * k); K.box(0.115, 0.25, 0.012, (-0.945, y, z), fan, 0.004, 2, (math.radians(45 * k), 0, 0), rot)
    cow = K.mat("cowl", (0.018, 0.075, 0.19), 0.1, 0.30, coat=0.6, coat_rough=0.12)
    revolve([(0.562, -0.74), (0.574, -0.74), (0.574, -1.03), (0.545, -1.085), (0.12, -1.10), (0.12, -1.09), (0.540, -1.073), (0.562, -1.03)], cow, W1, W0 + 360, red, g, smooth=28)
    # feet, terminal box, plate, lifting eye
    for sy in (-1, 1):
        o = side([(sy * 0.30, -0.44), (sy * 0.36, -0.60), (sy * 0.66, -0.655), (sy * 0.66, -0.71), (sy * 0.22, -0.71), (sy * 0.20, -0.47)], 0.24, blue, 0.012, (0.40, 0, 0), g)
        K.copies(o, [((-0.40, 0, 0), o.rotation_euler)])
        for x in (-0.40, 0.40):
            K.cyl(0.042, 0.016, (x, sy * 0.545, -0.633), K.steel(), "Z", 0.004, 40, parent=g, rot=(math.radians(-sy * 10), 0, 0)); K.cyl(0.03, 0.05, (x, sy * 0.545, -0.612), st, "Z", 0.006, 6, parent=g)
    K.rbox(0.46, 0.34, 0.06, 0.04, (0.12, 0.10, 0.535), blue, 0.008, parent=g)
    K.rbox(0.44, 0.32, 0.14, 0.05, (0.12, 0.10, 0.63), blue, 0.014, parent=g); K.rbox(0.47, 0.35, 0.035, 0.055, (0.12, 0.10, 0.715), blue, 0.012, parent=g)
    for x in (-0.07, 0.31):
        for y in (-0.03, 0.23):
            K.cyl(0.016, 0.014, (x, y, 0.737), st, "Z", 0.004, 6, parent=g)
    K.lathe([(0.055, 0), (0.055, 0.05), (0.045, 0.06), (0.045, 0.10), (0.030, 0.11), (0, 0.11)], (0.12, -0.05, 0.635), K.black_plastic(), 40, "Y", g).rotation_euler = (PI / 2, 0, 0)
    p = K.quad(0.19, 0.13, (0.12, 0.10, 0.7335), picture("plate", 0.35, metal=0.6), (-PI / 2, 0, 0), g)
    K.torus(0.062, 0.017, (-0.42, 0.06, 0.60), st, "Y", g, 48); K.cyl(0.038, 0.03, (-0.42, 0.06, 0.525), st, "Z", 0.006, 24, parent=g)

    def anim(u):
        rot.rotation_euler = (-u * TAU, 0, 0)
    return anim


# ================================================================== copper pipe
def _arc(c, r, a0, a1, u, v, n=14):
    """Quarter bend: points around c in the plane of the unit vectors u, v."""
    c, u, v = Vector(c), Vector(u), Vector(v)
    return [tuple(c + u * r * math.cos(math.radians(a0 + (a1 - a0) * i / n)) + v * r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def hexnut(r, h, loc, m, axis="X", parent=None):
    """Hexagon with turned-off corners."""
    o = K.cyl(r, h, (0, 0, 0), None, "Z", 0, 6, parent=None)
    K.cut(o, K.lathe([(0, -h), (r * 0.80, -h * 0.62), (r * 1.02, -h * 0.36), (r * 1.02, h * 0.36), (r * 0.80, h * 0.62), (0, h)], seg=48), "INTERSECT")
    K._finish(o, m, 35, r * 0.03, 2)
    o.location = loc; o.rotation_euler = {"X": (0, PI / 2, 0), "Y": (PI / 2, 0, 0), "Z": (0, 0, 0)}[axis]; o.parent = parent
    return o


@prop("pipe", swing=20, yaw=-26, tags="copper pipe with elbow, brass valve and pressure gauge", cam=dict(height=2.6, look=(0, 0, 0.9)), fit=0.88)
def pipe():
    cop = K.mat("pipecopper", (0.93, 0.44, 0.26), 1, 0.20, bump=(3.5, 0.10), wear=0.10)
    _wire(cop, ramp(cop, noise(cop, 3.0, 8, 0.7), [(0.30, (0.70, 0.27, 0.15)), (0.50, (0.93, 0.44, 0.26)), (0.75, (0.98, 0.53, 0.33))]), _bsdf(cop).inputs["Base Color"])
    ins = K.mat("pipein", (0.45, 0.17, 0.09), 1, 0.35); solder = K.mat("braze", (0.72, 0.70, 0.66), 1, 0.33, bump=(40, 0.5))
    br, R, z = K.brass(), 0.092, 1.22
    ex, ez, ey = (1, 0, 0), (0, 0, 1), (0, 1, 0)

    def collar(p, axis, w=0.13):                                            # soldered socket: sleeve with a bead of solder on each side
        K.lathe([(R, -w / 2 - 0.004), (R + 0.017, -w / 2), (R + 0.019, w / 2 - 0.02), (R + 0.012, w / 2 - 0.006), (R, w / 2)], p, cop, 64, axis)

    def bead(p, axis):
        K.torus(R + 0.003, 0.011, p, solder, axis, seg=64)

    def run(pts, r=R):
        o = K.tube(pts, r, cop, smooth_path=False); return o
    # left leg, wide elbow, the long run, tee, right leg
    run([(-0.82, 0, 0.05), (-0.82, 0, z - 0.24)]); run(_arc((-0.58, 0, z - 0.24), 0.24, 180, 90, ex, ez, 20), R + 0.013); run([(-0.58, 0, z), (0.80, 0, z)])
    for p, ax in (((-0.82, 0, z - 0.29), "Z"), ((-0.53, 0, z), "X")):
        o = K.lathe([(R, -0.075), (R + 0.020, -0.07), (R + 0.020, 0.05), (R + 0.013, 0.07), (R, 0.075)], p, cop, 64, ax)
        if ax == "X":
            o.rotation_euler = (0, -PI / 2, 0)
    bead((-0.82, 0, z - 0.368), "Z"); bead((-0.452, 0, z), "X")
    run([(0.74, 0, 0.05), (0.74, 0, z)])
    K.cyl(R + 0.020, 0.36, (0.74, 0, z), cop, "X", 0.014); K.cyl(R + 0.020, 0.22, (0.74, 0, z - 0.11), cop, "Z", 0.014)
    bead((0.553, 0, z), "X"); bead((0.927, 0, z), "X"); bead((0.74, 0, z - 0.228), "Z")
    # open, cleanly cut end
    K.lathe([(R, -0.02), (R, 0.0), (R - 0.004, 0.004), (R - 0.018, 0.004), (R - 0.020, 0.0), (R - 0.020, -0.30), (0, -0.30)], (1.10, 0, z), cop, 96, "X")
    K.lathe([(R, -0.29), (R, 0)], (1.10, 0, z), cop, 96, "X"); K.lathe([(R - 0.0195, 0.0), (R - 0.0195, -0.29), (0, -0.29)], (1.10, 0, z), ins, 64, "X")
    # brass ball valve with a red lever
    vx = 0.20
    K.lathe([(0.10, -0.20), (0.118, -0.20), (0.118, -0.185), (0.112, -0.18), (0.112, -0.10), (0.150, -0.07), (0.168, -0.035), (0.172, 0), (0.168, 0.035), (0.150, 0.07),
             (0.112, 0.10), (0.112, 0.18), (0.118, 0.185), (0.118, 0.20), (0.10, 0.20)], (vx, 0, z), br, 96, "X", smooth=50)
    for s in (-1, 1):
        hexnut(0.158, 0.105, (vx + s * 0.155, 0, z), br); bead((vx + s * 0.218, 0, z), "X")
    K.cyl(0.075, 0.12, (vx, 0, z + 0.19), br, "Z", 0.01); hexnut(0.078, 0.05, (vx, 0, z + 0.262), br, "Z"); K.cyl(0.035, 0.10, (vx, 0, z + 0.30), K.steel(), "Z", 0.006)
    red = K.mat("lever", (0.55, 0.018, 0.014), 0, 0.33, coat=0.7, wear=0.05)
    prof = [(-0.10, z + 0.29), (0.09, z + 0.29), (0.20, z + 0.36), (0.62, z + 0.36), (0.66, z + 0.335), (0.665, z + 0.349), (0.62, z + 0.376), (0.195, z + 0.376), (0.085, z + 0.306), (-0.10, z + 0.306)]
    o = front([(x + vx, q) for x, q in prof], 0.105, red, 0.003)
    grip = K.rbox(0.42, 0.120, 0.034, 0.055, (vx + 0.43, 0, z + 0.368), red, 0.015)
    hexnut(0.045, 0.032, (vx, 0, z + 0.327), K.steel(), "Z")
    # pressure gauge on a brass tee
    gx = -0.22
    K.lathe([(0.10, -0.12), (0.120, -0.12), (0.124, -0.11), (0.124, 0.11), (0.120, 0.12), (0.10, 0.12)], (gx, 0, z), br, 96, "X"); bead((gx - 0.128, 0, z), "X"); bead((gx + 0.128, 0, z), "X")
    K.cyl(0.062, 0.17, (gx, 0, z + 0.15), br, "Z", 0.01); hexnut(0.080, 0.075, (gx, 0, z + 0.235), br, "Z"); K.cyl(0.032, 0.10, (gx, 0, z + 0.31), br, "Z", 0.004)
    gz, st = z + 0.62, K.chrome()
    K.lathe([(0, 0.095), (0.24, 0.095), (0.268, 0.075), (0.272, 0.0), (0.272, -0.050), (0.286, -0.056), (0.290, -0.075), (0.280, -0.095), (0.262, -0.098), (0.256, -0.085), (0.256, -0.050), (0, -0.050)],
            (gx, 0, gz), st, 128, "Y", smooth=40)
    face = picture("gauge", 0.5, coat=1.0)
    d = front(circle(0.255, 96), 0.004, face, 0, (gx, -0.054, gz)); uv = d.data.uv_layers.active or d.data.uv_layers.new(name="uv")
    for lp in d.data.loops:
        c = d.data.vertices[lp.vertex_index].co; uv.data[lp.index].uv = (0.5 + c.x / 0.53, 0.5 + c.y / 0.53)
    nd = K.empty((gx, -0.064, gz)); black = K.mat("needle", (0.02, 0.02, 0.022), 0, 0.4)
    front([(-0.013, -0.07), (0.013, -0.07), (0.006, 0.20), (0.0, 0.212), (-0.006, 0.20)], 0.005, black, 0.001, parent=nd); K.cyl(0.026, 0.014, (0, -0.004, 0), black, "Y", 0.004, 40, parent=nd)
    # floor flanges
    for x in (-0.82, 0.74):
        K.lathe([(R, 0.10), (R + 0.03, 0.10), (R + 0.035, 0.045), (R + 0.05, 0.036), (0.225, 0.034), (0.232, 0.026), (0.232, 0), (0, 0)], (x, 0, 0), br, 96)
        for k in range(4):
            a = PI / 4 + k * PI / 2; K.cyl(0.024, 0.02, (x + 0.178 * math.cos(a), 0.178 * math.sin(a), 0.043), K.steel(), "Z", 0.004, 6)

    def anim(u):
        nd.rotation_euler = (0, math.radians(-8 + 5 * math.sin(TAU * 2 * u)), 0)
    return anim


def halo(loc, rx, ry, core, rgb, a, flat=False):
    """Soft glow in the air around a lamp (or on the floor under it): pure light with a see-through film, so it works on any background."""
    m = D.materials.new("halo"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); x, y, z = coords(m)
    out, em, tr, mx = _new(m, "ShaderNodeOutputMaterial"), _new(m, "ShaderNodeEmission", Strength=2.6), _new(m, "ShaderNodeBsdfTransparent"), _new(m, "ShaderNodeMixShader")
    v = y if flat else z; r = ((x / rx) ** 2.0 + (v / ry) ** 2.0) ** 0.5
    k = (1.0 - (r - core) / (1.0 - core)).max(0.0).min(1.0); _wire(m, (k ** 2.4 * a).s, mx.inputs[0]); em.inputs[0].default_value = (*rgb, 1)
    _wire(m, tr.outputs[0], mx.inputs[1]); _wire(m, em.outputs[0], mx.inputs[2]); _wire(m, mx.outputs[0], out.inputs["Surface"])
    if flat:                                                                # far bigger than the glow: the shadow under it must not change at an edge
        rx = ry = 9.0
    q = [(-rx, -ry), (rx, -ry), (rx, ry), (-rx, ry)]
    o = K.mesh_obj("halo", [(a_, b, 0) if flat else (a_, 0, b) for a_, b in q], [(0, 1, 2, 3)], m, 0, loc=loc); o["nofit"] = 1
    o.visible_diffuse = o.visible_glossy = o.visible_transmission = o.visible_shadow = False
    return o


# ================================================================== LED bulb
@prop("led", swing=16, yaw=-8, tags="glowing LED bulb, bayonet cap", cam=dict(height=1.5, look=(0, 0, 1)), fit=0.76)
def led():
    # frosted dome, lit from inside: brightest in the middle, warmer and softer towards the rim and the collar, so that it stays round
    dome = K.mat("dome", (0.27, 0.255, 0.23), 0, 0.38, coat=0.35, coat_rough=0.16, emis=(1.0, 0.93, 0.82), power=1.0)
    lw = _new(dome, "ShaderNodeLayerWeight", Blend=0.42); z = coords(dome)[2]
    f = V_(dome, lw.outputs["Facing"]).smooth(0.05, 0.98, 1.0, 0.0); hot = (f * z.smooth(0.98, 1.50, 0.42, 1.0))
    _wire(dome, (hot ** 1.35 * 2.3 + 0.16).s, _bsdf(dome).inputs["Emission Strength"])
    _wire(dome, ramp(dome, hot.s, [(0.0, (1.0, 0.62, 0.30)), (0.45, (1.0, 0.80, 0.55)), (0.95, (1.0, 0.94, 0.84))]), _bsdf(dome).inputs["Emission Color"])
    K.lathe(K.smooth_profile([(0.0, 2.02), (0.20, 1.995), (0.40, 1.90), (0.545, 1.73), (0.600, 1.52), (0.580, 1.30), (0.525, 1.12), (0.497, 1.02)], 10) + [(0.48, 1.02)], m=dome, smooth=80)
    white = K.mat("ledbody", (0.80, 0.80, 0.79), 0, 0.27, coat=0.35, coat_rough=0.08, wear=0.05, sss=0.05, sss_rgb=(0.6, 0.5, 0.4))
    body = [(0.485, 1.035), (0.505, 1.03), (0.512, 1.015), (0.510, 0.995)]
    low = K.smooth_profile([(0.505, 0.985), (0.470, 0.86), (0.400, 0.70), (0.325, 0.55), (0.283, 0.45), (0.272, 0.40)], 8)
    K.lathe([(0.47, 1.03)] + body + [(0.500, 0.990)], m=K.brushed(), smooth=40)
    o = K.lathe(low + [(0.262, 0.385), (0.20, 0.385)], m=white, smooth=60)
    # cooling ribs
    def rad(z):
        for (r0, z0), (r1, z1) in zip(low, low[1:]):
            if z1 <= z <= z0:
                return r1 + (r0 - r1) * (z - z1) / max(1e-6, z0 - z1)
        return low[-1][0]
    zs = np.linspace(0.955, 0.50, 16); pts = [(rad(z) + 0.022 * math.sin(PI * i / 15) ** 0.5, z) for i, z in enumerate(zs)] + [(rad(z) - 0.02, z) for z in zs[::-1]]
    # the front keeps a smooth field for the print
    rib = K.extrude(pts, 0.016, white, 0.006, rot=(PI / 2, 0, 0)); M = rib.matrix_basis.copy()
    for k in range(40):
        a = math.degrees(TAU * k / 40)
        if min(abs((a - t + 180) % 360 - 180) for t in (270, 90)) < 38:
            continue
        q = rib.copy(); K.link(q); q.rotation_euler = (PI / 2, 0, math.radians(a))
    D.objects.remove(rib, do_unlink=True)
    # print on the front, wrapped on the cone
    lab = picture("led", 0.3); n = 40; v, f, uv = [], [], []
    zz = np.linspace(0.565, 0.94, 14)
    for j, z in enumerate(zz):
        for i in range(n + 1):
            a = math.radians(270 - 36 + 72 * i / n); r = rad(z) + 0.0025
            v.append((r * math.cos(a), r * math.sin(a), z)); uv.append((i / n * 0.5, j / 13))
    for j in range(13):
        for i in range(n):
            f.append((j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i))
    lab2 = K.image_mat("ledprint", TEX + "led.png", 0.3)
    fast(v, f, lab2, 180, uv=uv)
    # B22 bayonet cap: nickel sleeve, two pins, black insulator with two solder contacts
    ni = K.mat("nickel", (0.66, 0.65, 0.63), 1, 0.19, wear=0.08)
    K.lathe([(0.268, 0.395), (0.272, 0.385), (0.262, 0.37), (0.247, 0.362), (0.247, 0.095), (0.240, 0.075), (0.225, 0.068), (0.212, 0.075), (0.20, 0.09)], m=ni, smooth=45)
    K.lathe([(0.21, 0.088), (0.19, 0.078), (0.10, 0.070), (0, 0.070)], m=K.mat("capglass", (0.012, 0.012, 0.016), 0, 0.12, coat=1))
    for s in (-1, 1):
        K.cyl(0.026, 0.07, (s * 0.268, 0, 0.185), ni, "X", 0.010, 40); K.sphere(0.048, (s * 0.088, 0, 0.066), K.mat("solder", (0.72, 0.72, 0.74), 1, 0.3), (1, 1, 0.55), seg=32)
    for k in range(14):                                                     # punched collar marks
        a = TAU * k / 14; K.sphere(0.010, (0.248 * math.cos(a), 0.248 * math.sin(a), 0.335), ni, seg=12)
    halo((0, 0.05, 1.50), 1.22, 0.83, 0.50, (1.0, 0.72, 0.40), 0.62)
    halo((0, 0.0, 0.006), 1.25, 1.25, 0.10, (1.0, 0.70, 0.38), 0.55, flat=True)                                      # pool of light on the floor
    for a in range(5):                                                      # light that falls from the dome on its own body and collar
        a = TAU * a / 5 + 0.3; K.point((0.72 * math.sin(a), -0.72 * math.cos(a), 1.06), 2.6, (1.0, 0.84, 0.62), 0.25)


# ================================================================== solar panel
@prop("solar", swing=18, yaw=-20, tags="solar panel on a steel stand", cam=dict(dist=9.5, height=3.2, look=(0, 0, 0.8)), fit=0.92)
def solar():
    gal, alu = galvanised(), K.mat("frame", (0.66, 0.67, 0.69), 1, 0.30, wear=0.06)
    tilt = math.radians(40); W, H, T_ = 2.15, 1.29, 0.055
    p = K.empty((0, 0, 0.98)); p.rotation_euler = (tilt, 0, 0)              # the panel lies in x-y of this group, y = up the slope
    cells = K.image_mat("cells", TEX + "solar.png", 0.34, 0, 0.0, 0.22); b = _bsdf(cells); b.inputs["Coat Roughness"].default_value = 0.03; b.inputs["Specular IOR Level"].default_value = 0.12
    q = K.quad(W - 0.05, H - 0.05, (0, 0, 0.012), cells, (-PI / 2, 0, 0), p)
    K.box(W - 0.02, H - 0.02, 0.012, (0, 0, 0.004), K.white_plastic(), 0.002, 2, parent=p)
    fr = [(-0.5, -1), (0.5, -1), (0.5, 0.36), (-0.5, 0.36)]
    for s in (-1, 1):                                                       # frame, with visible corner joints
        K.box(W, 0.030, T_, (0, s * (H / 2 - 0.015), -0.006), alu, 0.004, 3, parent=p)
        K.box(0.030, H - 0.062, T_, (s * (W / 2 - 0.015), 0, -0.006), alu, 0.004, 3, parent=p)
        K.box(0.10, H + 0.16, 0.035, (s * 0.62, 0, -0.055), gal, 0.004, 2, parent=p)        # rails
        K.box(W * 0.80, 0.075, 0.05, (0, s * 0.40, -0.098), gal, 0.004, 2, parent=p)        # purlins
        for y in (-1, 1):
            K.box(0.062, 0.045, 0.016, (s * 0.62, y * (H / 2 + 0.006), 0.026), alu, 0.003, 2, parent=p); K.cyl(0.013, 0.02, (s * 0.62, y * (H / 2 + 0.014), 0.040), K.steel(), "Z", 0.003, 6, parent=p)
    K.rbox(0.20, 0.15, 0.05, 0.02, (0, 0.44, -0.03), K.black_plastic(), 0.008, parent=p)
    bpy.context.view_layer.update()

    def world(x, y, z):
        c, s = math.cos(tilt), math.sin(tilt)
        return (x, y * c - z * s, 0.98 + y * s + z * c)
    # legs: short in front, tall behind, braced; bolted to concrete blocks
    seg = []
    for s in (-1, 1):
        F, B = world(s * 0.62, -0.40, -0.12), world(s * 0.62, 0.40, -0.12)
        K.box(0.075, 0.075, F[2] - 0.13, (F[0], F[1], (F[2] + 0.13) / 2), gal, 0.004, 2); K.box(0.075, 0.075, B[2] - 0.13, (B[0], B[1], (B[2] + 0.13) / 2), gal, 0.004, 2)
        seg += [((F[0], F[1], F[2] * 0.5 + 0.02), (B[0], B[1], B[2] * 0.72)), ((B[0], B[1], 0.24), (B[0], F[1], 0.24))]
        for q_ in (F, B):
            K.box(0.26, 0.26, 0.13, (q_[0], q_[1], 0.065), concrete(), 0.014, 3); K.box(0.17, 0.17, 0.014, (q_[0], q_[1], 0.137), gal, 0.003, 2)
            for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                K.cyl(0.011, 0.03, (q_[0] + dx * 0.063, q_[1] + dy * 0.063, 0.15), K.steel(), "Z", 0.002, 6)
    B = world(0.62, 0.40, -0.12)
    seg += [((-0.62, B[1], 0.30), (0.62, B[1], B[2] - 0.12)), ((0.62, B[1] + 0.02, 0.30), (-0.62, B[1] + 0.02, B[2] - 0.12))]
    bars(seg, 0.045, gal)
    K.tube([world(0.05, 0.44, -0.06), world(0.05, 0.42, -0.22), (0.35, B[1] - 0.05, 0.95), (0.655, B[1] - 0.05, 0.85), (0.665, B[1] - 0.05, 0.3), (0.67, B[1] - 0.05, 0.16)], 0.010, K.rubber())


# ================================================================== steel lattices
def lattice(levels, leg, brace, mats, belt=None, sub=True, sides=4, turn=PI / 4):
    """Tapered steel tower: levels = [(height, corner radius), ...], one bay between two levels with crossed bracing.
    mats = one material, or a function(bay number) → material (red and white bands)."""
    pick = mats if callable(mats) else (lambda i: mats)
    A = [turn + TAU * k / sides for k in range(sides)]
    P = lambda k, z, r: np.array((r * math.cos(A[k % sides]), r * math.sin(A[k % sides]), z))   # noqa: E731
    for i, ((z0, r0), (z1, r1)) in enumerate(zip(levels, levels[1:])):
        m = pick(i); legs, up, br, bu = [], [], [], []
        for k in range(sides):
            legs.append((P(k, z0, r0), P(k, z1, r1))); a = A[k] + PI - PI / 4; up.append((math.cos(a), math.sin(a), 0))
            a0, a1, b0, b1 = P(k, z0, r0), P(k, z1, r1), P(k + 1, z0, r0), P(k + 1, z1, r1)
            t = r0 / (r0 + r1); c = a0 + (b1 - a0) * t                      # where the two diagonals cross
            n_ = (a0 + b0) * np.array((1, 1, 0)); n_ = n_ / np.linalg.norm(n_)
            new = [(a0, b1), (b0, a1)]
            if belt is None or i % belt == 0:
                new.append((a0, b0))
            if sub and z1 - z0 > 0.22:                                      # small secondary members
                la, lb = a0 + (a1 - a0) * t, b0 + (b1 - b0) * t
                new += [(la, c), (lb, c), (a0 + (a1 - a0) * t * 0.5, a0 + (c - a0) * 0.5), (b0 + (b1 - b0) * t * 0.5, b0 + (c - b0) * 0.5)]
            br += new; bu += [tuple(-n_)] * len(new)
        bars(legs, leg * (0.75 + 0.25 * r0 / levels[0][1]), m, np.array(up)); bars(br, brace, m, np.array(bu))


def tower_steel():
    return mottled("towersteel", [(0.35, (0.46, 0.48, 0.50)), (0.65, (0.66, 0.68, 0.70))], 7, 0.42, metal=0.55, detail=4)


def fade(m, a, b, length=True, axis="Y"):
    """See-through towards the ends, for wires that run out of the picture (distance from the middle along one axis)."""
    tc = _new(m, "ShaderNodeTexCoord"); sp = _new(m, "ShaderNodeSeparateXYZ"); ab = _new(m, "ShaderNodeMath"); ab.operation = "ABSOLUTE"
    _wire(m, tc.outputs["Object"], sp.inputs[0]); _wire(m, sp.outputs[axis], ab.inputs[0])
    _wire(m, remap(m, ab.outputs[0], a, b, 1, 0), _bsdf(m).inputs["Alpha"])
    return m


def disc_string(n, r, pitch):
    """Pattern of a suspension insulator string, hanging down from z = 0."""
    prof = [(0, 0.0), (r * 0.18, 0.0)]
    for i in range(n):
        z = -pitch * (i + 0.45)
        prof += [(r * 0.20, z + pitch * 0.36), (r * 0.42, z + pitch * 0.24), (r * 0.97, z - pitch * 0.02), (r, z - pitch * 0.10), (r * 0.90, z - pitch * 0.12), (r * 0.30, z - pitch * 0.06), (r * 0.18, z - pitch * 0.5)]
    return prof + [(0, prof[-1][1])]


@prop("pylon", swing=16, yaw=-28, tags="high-voltage steel lattice tower with insulators and wires", cam=dict(dist=10, height=1.0, look=(0, 0, 1.15)), fit=0.94)
def pylon():
    st = mottled("pylonsteel", [(0.35, (0.27, 0.285, 0.30)), (0.65, (0.44, 0.46, 0.48))], 7, 0.42, metal=0.5, detail=4)
    lv = [(0.02, 0.44), (0.36, 0.350), (0.66, 0.270), (0.92, 0.205), (1.13, 0.155), (1.29, 0.122), (1.42, 0.115), (1.56, 0.108), (1.69, 0.102), (1.83, 0.095), (1.95, 0.090)]
    lattice(lv, 0.026, 0.0125, st)
    top = lv[-1][1]; c = top * math.cos(PI / 4)
    seg = [((sx * c, sy * c, 1.95), (0, 0, 2.28)) for sx in (-1, 1) for sy in (-1, 1)]
    for t in (0.33, 0.62):
        q = c * (1 - t); z = 1.95 + 0.33 * t; w = [(-q, -q, z), (q, -q, z), (q, q, z), (-q, q, z)]; seg += [(w[k], w[(k + 1) % 4]) for k in range(4)]
    bars(seg, 0.014, st)
    ins = K.mat("insul", (0.20, 0.085, 0.045), 0, 0.13, coat=1.0, coat_rough=0.04)
    alu = fade(K.mat("conductor", (0.72, 0.73, 0.75), 0.7, 0.42), 0.55, 1.30)
    strings, wire = [], []
    for z, L, rad in ((1.29, 0.50, 0.122), (1.56, 0.60, 0.108), (1.83, 0.47, 0.095)):
        b = rad * math.cos(PI / 4); h = 0.125
        for s in (-1, 1):
            tip = np.array((s * L, 0, z + 0.012)); ch, wb = [], []
            lo = [np.array((s * b, y, z)) for y in (-b, b)]; hi = [np.array((s * b * 0.97, y * 0.97, z + h)) for y in (-b, b)]
            ch += [(lo[0], tip), (lo[1], tip), (hi[0], tip + (0, 0, 0.012)), (hi[1], tip + (0, 0, 0.012))]
            n = 5
            for i in range(n):
                t0, t1 = i / n, (i + 1) / n; f = lambda a, t: a + (tip - a) * t   # noqa: E731
                for j in (0, 1):
                    wb += [(f(lo[j], t0), f(hi[j], t1)), (f(hi[j], t1), f(lo[j], t1))] if i < n - 1 else []
                if i < n - 1:
                    wb += [(f(lo[i % 2], t0), f(lo[1 - i % 2], t1)), (f(lo[0], t1), f(lo[1], t1))]
            bars(ch, 0.0155, st); bars(wb, 0.0085, st)
            strings.append((s * L, 0, z - 0.012)); zc = z - 0.20
            y = np.linspace(-1.7, 1.7, 41)
            for dx in (-0.011, 0.011):
                wire.append(np.stack([np.full(41, s * L + dx), y, zc + 0.085 * np.minimum(y * y, 3) * 0.35 - 0.10 * np.abs(y)], 1))
    pat = mesh_data(K.lathe(disc_string(9, 0.027, 0.0195), seg=28)); swarm(pat, places(strings), ins, 50)
    cl = mesh_data(K.box(0.036, 0.05, 0.016, (0, 0, -0.186), None, 0.004, 2)); swarm(cl, places(strings), K.steel())
    hk = mesh_data(K.cyl(0.0045, 0.03, (0, 0, 0.004), None, "Z", 0, 10)); swarm(hk, places(strings), K.steel())
    y = np.linspace(-1.7, 1.7, 41); wire.append(np.stack([y * 0, y, 2.28 - 0.08 * np.abs(y) + 0.02 * y * y], 1))
    o = wires(wire, 0.0048, alu, 8); o["nofit"] = 1
    c = lv[0][1] * math.cos(PI / 4)
    for sx in (-1, 1):
        for sy in (-1, 1):
            K.lathe([(0.062, 0), (0.062, 0.05), (0.040, 0.075), (0, 0.075)], (sx * c, sy * c, -0.03), concrete(), 40)
    K.quad(0.10, 0.075, (0, -0.232, 0.52), picture("danger", 0.4), (math.radians(-13), 0, 0))


@prop("tower", swing=20, yaw=-24, tags="mobile phone tower with panel antennas and dishes", cam=dict(dist=10, height=0.9, look=(0, 0, 1.15)), fit=0.94)
def tower():
    red = K.mat("bandred", (0.50, 0.030, 0.022), 0.1, 0.40, wear=0.08); wht = K.mat("bandwhite", (0.74, 0.74, 0.72), 0.1, 0.40, wear=0.08)
    gal, dk = galvanised(), K.black_plastic()
    z, r, lv = 0.05, 0.30, []
    while z < 1.98:
        lv.append((z, 0.30 - 0.215 * min(1, z / 1.72))); z += 0.235 - 0.105 * min(1, z / 1.9)
    lattice(lv, 0.021, 0.0105, lambda i: red if (i // 2) % 2 == 0 else wht)
    zt = lv[-1][0]
    K.cyl(0.008, 0.36, (0, 0, zt + 0.10), gal, "Z", 0.002, 16); K.sphere(0.012, (0, 0, zt + 0.285), gal, seg=16)
    K.cyl(0.020, 0.030, (0.05, 0, zt + 0.02), K.mat("beacon", (0.6, 0.02, 0.01), 0, 0.2, emis=(1, 0.05, 0.02), power=3), "Z", 0.006, 24)
    pan = K.mat("radome", (0.76, 0.77, 0.77), 0, 0.42, wear=0.05); cab = K.rubber()

    def antenna(a, rad, zc, h, w=0.074):
        """One panel antenna on its pipe, with the radio unit behind it."""
        g = K.empty((rad * math.cos(a), rad * math.sin(a), zc)); g.rotation_euler = (0, 0, a + PI / 2)   # its front faces -y of the group
        K.cyl(0.0095, h * 1.18, (0, 0.045, 0), gal, "Z", 0.002, 20, parent=g)
        t = K.empty((0, 0, 0), g); t.rotation_euler = (math.radians(4), 0, 0)
        K.rbox(w, 0.038, h, 0.016, (0, 0, 0), pan, 0.007, parent=t)
        K.rbox(w * 1.02, 0.041, 0.022, 0.016, (0, 0, -h / 2 + 0.004), K.mat("radcap", (0.30, 0.31, 0.32), 0, 0.5), 0.004, parent=t)
        for s in (-1, 1):
            K.box(0.030, 0.05, 0.016, (0, 0.032, s * h * 0.36), gal, 0.003, 2, parent=g)
            K.cyl(0.0055, 0.03, (s * w * 0.2, 0, -h / 2 - 0.018), dk, "Z", 0.001, 12, parent=t)
            K.tube([(s * w * 0.2, 0, -h / 2 - 0.03), (s * w * 0.2, 0.01, -h / 2 - 0.09), (s * 0.01, 0.07, -h / 2 - 0.05), (0, 0.082, -h * 0.30)], 0.0042, cab, parent=g)
        K.box(0.062, 0.036, 0.12, (0, 0.082, -h * 0.12), pan, 0.006, 3, parent=g)
        for i in range(6):
            K.box(0.004, 0.018, 0.10, ((i - 2.5) * 0.010, 0.106, -h * 0.12), pan, 0.001, 1, parent=g)
        return g
    # two antenna levels on ring frames
    for zc, rad, h, off in ((1.80, 0.235, 0.36, -90), (1.33, 0.25, 0.30, -60)):
        for s in (-1, 1):
            zz = zc + s * h * 0.34
            corners = [((rad - 0.03) * 1.25 * math.cos(math.radians(off + 60 + 120 * k)), (rad - 0.03) * 1.25 * math.sin(math.radians(off + 60 + 120 * k)), zz) for k in range(3)]
            wires([[corners[k], corners[(k + 1) % 3]] for k in range(3)], 0.0085, gal, 10)
            wires([[corners[k], (corners[k][0] * 0.3, corners[k][1] * 0.3, zz)] for k in range(3)], 0.007, gal, 8)
        for k in range(3):
            a0 = math.radians(off + 120 * k)
            for da in (-1, 0, 1):
                d = 0.115 * da; ca, sa = math.cos(a0), math.sin(a0); ap = (rad - 0.03) * 0.63 + 0.045
                x, y = ap * ca - d * sa, ap * sa + d * ca
                g = antenna(a0, ap, zc, h * (0.80 if da == 0 else 1.0), 0.060 if da == 0 else 0.072); g.location = (x, y, zc)
    # microwave dishes
    for a, zc, rr in ((-118, 1.085, 0.105), (-38, 0.98, 0.080), (150, 1.09, 0.09)):
        a = math.radians(a); g = K.empty((0.235 * math.cos(a), 0.235 * math.sin(a), zc)); g.rotation_euler = (0, 0, a + PI / 2)
        K.lathe([(0, 0.045), (rr * 0.5, 0.040), (rr * 0.95, 0.004), (rr, 0.0), (rr, -0.055), (rr * 0.97, -0.062), (rr * 0.6, -0.072), (0, -0.078)], (0, 0, 0), pan, 64, "Y", g, smooth=30)
        K.lathe([(rr * 1.012, -0.045), (rr * 1.012, -0.056), (rr * 0.99, -0.058)], (0, 0, 0), K.steel(), 64, "Y", g)
        K.cyl(0.024, 0.05, (0, 0.06, 0), gal, "Y", 0.004, 24, parent=g); K.cyl(0.010, 0.20, (0, 0.085, 0), gal, "Z", 0.002, 16, parent=g)
        for s in (-1, 1):
            K.box(0.012, 0.09, 0.012, (0, 0.125, s * 0.06), gal, 0.002, 1, parent=g)
    # ladder with the feeder cables, base plates, equipment cabinets
    seg = [[(x, 0.02, 0.06), (x * 0.8, 0.02, 1.95)] for x in (-0.035, 0.035)] + [[(-0.035 + 0.007 * z / 1.95, 0.02, z), (0.035 - 0.007 * z / 1.95, 0.02, z)] for z in np.arange(0.1, 1.94, 0.045)]
    wires(seg, 0.0042, gal, 8)
    for i in range(6):
        x = -0.028 + 0.011 * i; K.tube([(0.36 + 0.01 * i, -0.02, 0.40), (0.25, 0.012, 0.44 + 0.012 * i), (0.10, 0.010, 0.42 + 0.012 * i), (x, 0.008, 0.52 + 0.01 * i), (x, 0.008, 1.0), (x * 0.8, 0.008, 1.78)], 0.0045, cab)
    c = lv[0][1] * math.cos(PI / 4)
    for sx in (-1, 1):
        for sy in (-1, 1):
            K.box(0.12, 0.12, 0.05, (sx * c, sy * c, 0.025), concrete(), 0.008, 2); K.box(0.075, 0.075, 0.010, (sx * c, sy * c, 0.054), gal, 0.002, 1)
    K.box(0.44, 0.34, 0.05, (0.50, 0.0, 0.025), concrete(), 0.008, 2)
    cabm = K.mat("cabinet", (0.60, 0.62, 0.61), 0.1, 0.42, wear=0.06)
    K.box(0.34, 0.24, 0.36, (0.50, 0.0, 0.235), cabm, 0.010, 3); K.box(0.37, 0.27, 0.018, (0.50, 0, 0.425), cabm, 0.006, 2)
    for x in (0.418, 0.582):
        K.box(0.152, 0.010, 0.32, (x, -0.121, 0.235), cabm, 0.004, 2)
        for i in range(8):
            K.box(0.10, 0.006, 0.0055, (x, -0.128, 0.12 + 0.012 * i), dk, 0.001, 1)
    K.box(0.010, 0.014, 0.055, (0.512, -0.130, 0.27), K.steel(), 0.003, 2)


def land(rx, ry, stops, scale, z=0.0, hill=0.0, tufts=0, loc=(0, 0), edge=0.22, seed=4):
    """Ground around something big: soil that breaks up and fades out at its edge instead of ending in a cut slab."""
    m = mottled("land", stops, scale, 0.92, 0.5, 70); x, y, _ = coords(m)
    r = ((x / rx) ** 2.0 + (y / ry) ** 2.0) ** 0.5
    n = V_(m, noise(m, 3.2 / rx, 4, 0.6)) - 0.5; f = V_(m, noise(m, 60 / rx, 3, 0.7)) - 0.5
    _wire(m, (1.0 - r + n * edge * 2.2 + f * edge * 2.6 - edge * 0.55).smooth(-0.03, 0.03).s, _bsdf(m).inputs["Alpha"])
    N = 48; g = np.linspace(-1, 1, N); X, Y = np.meshgrid(g * rx * 1.05, g * ry * 1.05)
    H = lambda x, y: z + hill * (np.sin(x * 9 / rx) * np.cos(y * 7 / ry + 1) * 0.5) * np.clip(np.hypot(x / rx, y / ry) * 2 - 0.6, 0, 1)   # noqa: E731
    i, k = np.meshgrid(np.arange(N - 1), np.arange(N - 1), indexing="ij"); q = i * N + k
    o = fast(np.stack([X, Y, H(X, Y)], -1).reshape(-1, 3), np.stack([q, q + 1, q + N + 1, q + N], -1).reshape(-1, 4), m, 180); o["nofit"] = 1; o.location = (*loc, 0)
    if tufts:                                                               # grass, thinner towards the edge
        rg = np.random.default_rng(seed); a = rg.uniform(0, TAU, tufts); q = rg.uniform(0.28, 1.0, tufts) ** 0.8; x, y = q * rx * np.cos(a), q * ry * np.sin(a)
        blade = (np.array([(-0.10, 0, 0), (0.10, 0, 0), (0.14, 0, 1.0), (0, -0.10, 0), (0, 0.10, 0), (-0.05, 0.12, 0.85), (0.08, 0.06, 0), (-0.06, -0.08, 0), (-0.2, -0.1, 0.7)], np.float32), np.arange(9).reshape(3, 3))
        gm = mottled("tuft", [(0.35, (0.045, 0.080, 0.018)), (0.65, (0.16, 0.17, 0.06))], 12 / rx, 0.8)
        t = swarm(blade, places(np.stack([x, y, H(x, y) - 0.001], 1), rg.uniform(0.010, 0.026, tufts), np.stack([rg.uniform(-0.3, 0.3, tufts), 0 * a, a * 5], 1)), gm, 0); t["nofit"] = 1; t.location = (*loc, 0)
    return o


# ================================================================== wind turbine
def _blade(R, root, chord, m, tip, parent):
    """Rotor blade along +z: round root, widest at a fifth of the length, twisted, thin at the tip."""
    n = 40; secs = []; ss = [0, 0.02, 0.05, 0.09, 0.13, 0.17, 0.21, 0.26, 0.33, 0.42, 0.52, 0.62, 0.72, 0.78, 0.785, 0.84, 0.845, 0.91, 0.95, 0.98, 0.994, 1.0]
    a = np.linspace(0, TAU, n, endpoint=False); xc = 0.5 * (1 + np.cos(a))
    yt = 5 * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1036 * xc ** 4) * np.where(np.sin(a) >= 0, 1, -0.55)
    for s in ss:
        k = min(1, max(0, (s - 0.03) / 0.18)); k = k * k * (3 - 2 * k)
        ch = 2 * root * (1 - k) + chord * k if s < 0.21 else chord * (1 - 0.80 * ((s - 0.21) / 0.79) ** 0.85)
        if s > 0.95:
            ch *= math.sqrt(max(0.02, 1 - ((s - 0.95) / 0.052) ** 2))
        th = 0.34 - 0.20 * min(1, max(0, s - 0.1) / 0.6)
        X = -(xc - 0.32) * ch; Y = yt * th * ch                             # round leading edge at +x: it goes first when the rotor turns clockwise
        cx, cy = -root * np.cos(a), root * np.sin(a)
        X, Y = cx * (1 - k) + X * k, cy * (1 - k) + Y * k
        tw = -math.radians(16 * (1 - min(1, s * 1.25)) ** 1.4 + 3)          # the leading edge leans into the wind (towards the viewer)
        pre = -0.045 * R * s ** 2.2
        secs.append([(x * math.cos(tw) - y * math.sin(tw), x * math.sin(tw) + y * math.cos(tw) + pre, R * s) for x, y in zip(X, Y)])
    o = K.loft(secs, m, parent=parent, smooth=50)
    return cap_faces(o, tip, test=lambda c, nn: R * 0.784 < c.z < R * 0.843 or c.z > R * 0.911)


@prop("turbine", loop=True, frames=108, yaw=-26, ground=False, tags="white wind turbine, blades turning", cam=dict(dist=11, height=0.7, look=(0, 0, 1.2)), fit=0.95)
def turbine():
    w = K.mat("turbwhite", (0.76, 0.77, 0.77), 0, 0.30, coat=0.4, coat_rough=0.12, wear=0.05, bump=(2.0, 0.02)); dk = K.mat("seam", (0.35, 0.36, 0.37), 0, 0.5)
    red = K.mat("tipred", (0.55, 0.030, 0.020), 0, 0.32, coat=0.4, wear=0.05); H = 1.46
    TR = lambda z: 0.053 - 0.019 * z / H   # noqa: E731   slim steel tower
    prof = [(TR(H * i / 24), H * i / 24) for i in range(25)]
    K.lathe([(0.066, -0.0), (0.066, 0.010), (0.054, 0.013)] + prof[1:], m=w, seg=96, smooth=50)
    for z in (0.36, 0.78, 1.16):
        r = TR(z); K.torus(r, 0.0014, (0, 0, z), dk, seg=96)
    K.lathe([(0.105, -0.03), (0.105, -0.006), (0.099, 0.0), (0, 0.0)], m=concrete(), seg=80)
    K.rbox(0.028, 0.012, 0.066, 0.010, (0, -0.0515, 0.068), w, 0.003, axis="Y"); K.rbox(0.021, 0.014, 0.056, 0.007, (0, -0.0530, 0.068), dk, 0.002, axis="Y")
    for i in range(4):
        K.box(0.032, 0.014, 0.003, (0, -0.064 - 0.012 * i, 0.030 - 0.009 * i), K.steel(), 0.001, 1)
    K.box(0.050, 0.030, 0.044, (0.105, -0.045, 0.012), galvanised(), 0.003, 2)                                       # small switch cabinet
    land(0.46, 0.40, [(0.36, (0.050, 0.070, 0.022)), (0.50, (0.085, 0.105, 0.035)), (0.62, (0.19, 0.155, 0.095))], 7, z=-0.012, hill=0.012, tufts=900)
    # nacelle: rounded body that narrows to the back, cooler and wind vane on the roof
    g = K.empty((0, 0, H + 0.062)); g.rotation_euler = (math.radians(-4), 0, 0)
    secs = []
    for y, rx, rz, zc in ((-0.125, 0.052, 0.055, 0), (-0.115, 0.064, 0.066, 0), (-0.05, 0.072, 0.072, 0.002), (0.08, 0.073, 0.073, 0.004), (0.20, 0.068, 0.066, 0.008), (0.275, 0.060, 0.056, 0.012), (0.292, 0.048, 0.044, 0.012)):
        secs.append([(a, y, b) for a, b in K.superellipse(rx, rz, 4.2, 48, zc)])
    K.loft(secs, w, parent=g, smooth=50)
    K.cyl(0.041, 0.03, (0, 0, H + 0.004), dk, "Z", 0.004, 64)
    K.box(0.110, 0.030, 0.045, (0, 0.225, 0.094), w, 0.006, 2, parent=g)
    for i in range(7):
        K.box(0.006, 0.004, 0.034, (-0.042 + 0.014 * i, 0.209, 0.094), dk, 0.001, 1, parent=g)
    for s in (-1, 1):
        K.cyl(0.0022, 0.05, (s * 0.035, 0.255, 0.135), dk, "Z", 0, 8, parent=g)
        K.box(0.018, 0.006, 0.005, (s * 0.035, 0.255, 0.160), dk, 0.001, 1, parent=g)
        for y in (0.02, 0.10, 0.18):
            K.box(0.002, 0.045, 0.006, (s * 0.0725, y, -0.02), dk, 0.0005, 1, parent=g)
    hub = K.empty((0, -0.19, 0), g)
    K.lathe(K.smooth_profile([(0, 0.105), (0.028, 0.098), (0.052, 0.070), (0.064, 0.030), (0.066, -0.02), (0.060, -0.055), (0.050, -0.060)], 6), m=w, axis="Z", parent=hub, smooth=80, rot=(PI / 2, 0, 0))
    for k in range(3):
        q = K.empty((0, 0, 0), hub); q.rotation_euler = (0, TAU * k / 3, 0)
        K.cyl(0.034, 0.022, (0, 0, 0.062), dk, "Z", 0.003, 48, parent=q)
        b = _blade(0.86, 0.029, 0.098, w, red, q); b.location = (0, 0, 0.055)

    def anim(u):
        hub.rotation_euler = (0, u * 2 * TAU / 3 + 0.35, 0)
    return anim


# ================================================================== street transformer
def bushing(h, r, n, m, parent=None, loc=(0, 0, 0), rot=(0, 0, 0)):
    """Porcelain post with sheds, standing on z = 0."""
    prof = [(0, h), (r * 0.42, h), (r * 0.45, h * 0.94)]
    for i in range(n):
        z = h * (0.90 - 0.86 * i / n); p = h * 0.86 / n
        prof += [(r * 0.48, z), (r * 0.62, z - p * 0.18), (r * (0.92 + 0.08 * i / n), z - p * 0.52), (r * (0.93 + 0.08 * i / n), z - p * 0.62), (r * 0.60, z - p * 0.66), (r * 0.50, z - p * 0.80)]
    o = K.lathe(prof + [(r * 0.55, 0), (0, 0)], loc, m, 48, "Z", parent, smooth=45); o.rotation_euler = rot
    return o


@prop("transformer", swing=16, yaw=-27, tags="Indian street distribution transformer between two concrete poles", cam=dict(dist=10, height=1.0, look=(0, 0, 1.1)), fit=0.94)
def transformer():
    con, gal, por, st = concrete(), galvanised(), porcelain(), K.steel()
    tank = K.mat("tankgrey", (0.20, 0.235, 0.255), 0.05, 0.36, coat=0.35, coat_rough=0.15, wear=0.08)
    wireb = K.mat("lvcable", (0.020, 0.020, 0.022), 0, 0.45, wear=0.08); alu = K.mat("barewire", (0.62, 0.63, 0.65), 1, 0.35)
    X = 0.60
    for s in (-1, 1):                                                       # prestressed concrete poles, wider at the foot
        secs = [[(s * X + x * w, y * w * 1.35, z) for x, y in K.rrect_pts(1, 1, 0.10, 3)] for z, w in ((0, 0.108), (0.6, 0.101), (1.2, 0.094), (1.8, 0.087), (2.30, 0.080))]
        K.loft(secs, con, smooth=30)
        for z in (0.30, 0.50, 1.02, 1.35, 1.80):
            K.cyl(0.012, 0.16, (s * X, 0, z), K.mat("hole", (0.05, 0.05, 0.05), 0, 0.9), "Y", 0, 16)
        K.cyl(0.10, 0.03, (s * X, 0, 0.0), con, "Z", 0.01, 40)
    chan = [(-0.5, -1), (0.5, -1), (0.5, -0.80), (-0.28, -0.80), (-0.28, 0.80), (0.5, 0.80), (0.5, 1), (-0.5, 1)]

    def channel(a, b, w=0.036, up=(0, 0, 1), face=1):
        wires([[a, b]], w, gal, section=[(q * 1.0, p * 1.0 * face) for p, q in chan], up=up, smooth=0)
    zb = 0.74
    for y in (-0.105, 0.105):                                               # platform
        channel((-X - 0.12, y, zb), (X + 0.12, y, zb), 0.040, face=1 if y < 0 else -1)
        for s in (-1, 1):
            K.cyl(0.012, 0.03, (s * X, y * 1.32, zb), st, "Y", 0.003, 6)
    for x in (-0.24, 0.24):
        channel((x, -0.22, zb + 0.062), (x, 0.22, zb + 0.062), 0.024)
    bars([((s * X, y, 0.45), (s * 0.30, y, zb - 0.02)) for s in (-1, 1) for y in (-0.085, 0.085)], 0.032, gal)
    # tank, cooling fins, cover with bolts
    g = K.empty((0, 0, zb + 0.085)); W, Dp, H = 0.60, 0.26, 0.46
    K.rbox(W, Dp, H, 0.045, (0, 0, H / 2 + 0.01), tank, 0.008, parent=g); K.rbox(W + 0.06, Dp + 0.06, 0.018, 0.06, (0, 0, H + 0.016), tank, 0.004, parent=g); K.rbox(W + 0.06, Dp + 0.06, 0.018, 0.06, (0, 0, H + 0.036), tank, 0.004, parent=g)
    for i in range(12):
        for s in (-1, 1):
            K.cyl(0.0085, 0.062, (-0.29 + 0.0527 * i, s * (Dp / 2 + 0.017), H + 0.026), st, "Z", 0.002, 6, parent=g)
    fin = mesh_data(K.rbox(0.013, 0.13, 0.36, 0.022, (0, 0, 0), None, 0.004, axis="Y", rot=(0, 0, 0)))
    fin = mesh_data(side([(-0.065, -0.17), (0.065, -0.185), (0.065, 0.185), (-0.065, 0.17)], 0.011, None, 0.004))
    pos, rot = [], []
    for c in (-0.185, 0.0, 0.185):
        for i in range(7):
            for s in (-1, 1):
                pos.append((c + (i - 3) * 0.0215, s * (Dp / 2 + 0.085), 0.235)); rot.append((0, 0, 0 if s > 0 else PI))
    for s in (-1, 1):
        for i in range(8):
            pos.append((s * (W / 2 + 0.085), (i - 3.5) * 0.0265, 0.235)); rot.append((0, 0, -s * PI / 2))
    swarm(fin, places(pos, 1.0, rot), tank, 30, g)
    for z in (0.075, 0.395):                                                # header pipes of the radiators
        for c in (-0.185, 0.0, 0.185):
            for s in (-1, 1):
                K.cyl(0.017, 0.155, (c, s * (Dp / 2 + 0.085), z), tank, "X", 0.005, 24, parent=g); K.cyl(0.014, 0.09, (c, s * (Dp / 2 + 0.04), z), tank, "Y", 0.002, 20, parent=g)
        for s in (-1, 1):
            K.cyl(0.017, 0.21, (s * (W / 2 + 0.085), 0, z), tank, "Y", 0.005, 24, parent=g); K.cyl(0.014, 0.09, (s * (W / 2 + 0.04), 0, z), tank, "X", 0.002, 20, parent=g)
    # oil conservator with level glass and breather
    zt = H + 0.045
    K.lathe([(0, -0.135), (0.050, -0.135), (0.062, -0.128), (0.064, -0.12), (0.064, 0.12), (0.062, 0.128), (0.050, 0.135), (0, 0.135)], (0.30, 0.0, zt + 0.135), tank, 64, "Y", g)
    for y in (-0.08, 0.08):
        K.box(0.016, 0.03, 0.10, (0.30, y, zt + 0.04), tank, 0.003, 2, parent=g)
    K.tube([(0.26, 0, zt + 0.10), (0.20, 0, zt + 0.07), (0.17, 0, zt)], 0.010, tank, parent=g)
    K.cyl(0.020, 0.008, (0.30, -0.138, zt + 0.135), K.brass(), "Y", 0.002, 32, parent=g); K.cyl(0.014, 0.010, (0.30, -0.139, zt + 0.135), K.mat("oil", (0.50, 0.24, 0.03), 0, 0.1, coat=1), "Y", 0.002, 32, parent=g)
    K.tube([(0.345, -0.05, zt + 0.11), (0.41, -0.07, zt + 0.09), (0.43, -0.09, zt - 0.04), (0.43, -0.09, zt - 0.09)], 0.006, tank, parent=g)
    K.cyl(0.021, 0.075, (0.43, -0.09, zt - 0.13), K.mat("silica", (0.62, 0.20, 0.02), 0, 0.12, coat=1, bump=(300, 0.6)), "Z", 0.006, 40, parent=g); K.cyl(0.024, 0.014, (0.43, -0.09, zt - 0.09), K.black_plastic(), "Z", 0.003, 32, parent=g)
    K.cyl(0.024, 0.014, (0.43, -0.09, zt - 0.172), K.black_plastic(), "Z", 0.003, 32, parent=g)
    # bushings: 3 high voltage behind, 4 low voltage in front
    hv, lv = [], []
    for i in range(3):
        x = -0.225 + 0.15 * i; bushing(0.17, 0.036, 5, por, g, (x, 0.045, zt)); K.cyl(0.006, 0.05, (x, 0.045, zt + 0.185), K.brass(), "Z", 0.001, 12, parent=g); hv.append((x, 0.045, g.location.z + zt + 0.205))
    for i in range(4):
        x = -0.245 + 0.115 * i; bushing(0.060, 0.022, 2, por, g, (x, -0.075, zt)); K.cyl(0.006, 0.035, (x, -0.075, zt + 0.068), K.brass(), "Z", 0.001, 12, parent=g); lv.append((x, -0.075, g.location.z + zt + 0.078))
    q = K.box(0.155, 0.006, 0.118, (0.0, -Dp / 2 - 0.156, 0.25), K.white_plastic(), 0.002, 2, parent=g); K.quad(0.150, 0.112, (0.0, -Dp / 2 - 0.1605, 0.25), picture("danger", 0.35), parent=g)
    # upper steel: cross-arms, disc insulators, fuses and arresters
    zt2, zf = 2.18, 1.80
    for y in (-0.072, 0.072):
        channel((-X - 0.16, y, zt2), (X + 0.16, y, zt2), 0.034, face=1 if y < 0 else -1); channel((-X - 0.16, y * 1.05, zf), (X + 0.16, y * 1.05, zf), 0.034, face=1 if y < 0 else -1)
    pat = K.lathe(disc_string(3, 0.040, 0.045), seg=40); pat = mesh_data(pat); line, jump = [], []
    fine = fade(K.mat("hvline", (0.60, 0.61, 0.63), 1, 0.35), 0.7, 1.9)
    for i, x in enumerate((-0.38, 0.0, 0.38)):
        swarm(pat, places([(x, 0.10, zt2)], 1.0, [(math.radians(98), 0, 0)]), por, 50); ye = 0.10 + 0.15
        K.cyl(0.008, 0.05, (x, ye, zt2 + 0.02), st, "Y", 0.002, 12)
        y = np.linspace(ye, 2.0, 24); line.append(np.stack([x + 0 * y, y, zt2 + 0.022 - 0.10 * (y - ye) + 0.03 * (y - ye) ** 2], 1))
        # drop-out fuse: porcelain body, tilted fuse tube
        f = K.empty((x, -0.115, zf)); f.rotation_euler = (math.radians(-14), 0, 0)
        bushing(0.24, 0.030, 6, por, f, (0, 0, -0.13)); K.box(0.030, 0.085, 0.016, (0, -0.036, 0.115), K.brass(), 0.003, 2, parent=f); K.box(0.030, 0.085, 0.016, (0, -0.036, -0.135), K.brass(), 0.003, 2, parent=f)
        K.cyl(0.0125, 0.26, (0, -0.070, -0.010), K.mat("fusetube", (0.50, 0.33, 0.12), 0, 0.35, coat=0.5), "Z", 0.003, 24, parent=f); K.cyl(0.016, 0.03, (0, -0.070, 0.118), K.brass(), "Z", 0.003, 24, parent=f); K.cyl(0.016, 0.03, (0, -0.070, -0.135), K.brass(), "Z", 0.003, 24, parent=f)
        jump.append([(x, ye - 0.02, zt2 + 0.015), (x + 0.03, 0.02, zt2 + 0.115), (x + 0.035, -0.11, zt2 + 0.03), (x + 0.01, -0.135, zf + 0.14)])
        jump.append([(x, -0.11, zf - 0.14), (x * 0.9, -0.07, zf - 0.22), (hv[i][0] * 1.1 + 0.02, 0.01, hv[i][2] + 0.10), hv[i]])
        bushing(0.15, 0.024, 5, K.mat("arrester", (0.32, 0.33, 0.35), 0, 0.4), None, (x + 0.12, -0.075, zf + 0.018))   # lightning arrester
        jump.append([(x + 0.12, -0.075, zf + 0.17), (x + 0.10, -0.12, zf + 0.21), (x + 0.05, -0.14, zf + 0.19), (x + 0.01, -0.135, zf + 0.14)])
    w_ = wires(line, 0.0055, fine, 8); w_["nofit"] = 1
    for j in jump:
        K.tube(j, 0.0055, alu)
    # low-voltage cables, switch box on the right pole
    for i, p in enumerate(lv):
        K.tube([p, (p[0] + 0.02, p[1] - 0.05, p[2] + 0.045), (p[0] + 0.12, -0.20 - 0.008 * i, p[2] + 0.02 - 0.01 * i), (0.44 + 0.018 * i, -0.17, 1.22 - 0.03 * i), (X - 0.045 + 0.028 * i, -0.095, 0.95), (X - 0.045 + 0.028 * i, -0.088, 0.62)], 0.0105, wireb)
    boxm = K.mat("lvbox", (0.44, 0.47, 0.47), 0.1, 0.40, wear=0.08)
    K.box(0.27, 0.15, 0.35, (X, -0.145, 0.43), boxm, 0.008, 3); K.box(0.30, 0.18, 0.014, (X, -0.15, 0.612), boxm, 0.004, 2); K.box(0.245, 0.012, 0.315, (X, -0.224, 0.425), boxm, 0.005, 2)
    K.cyl(0.013, 0.014, (X + 0.095, -0.234, 0.43), st, "Y", 0.003, 24); K.quad(0.085, 0.064, (X - 0.02, -0.2315, 0.50), picture("danger", 0.35))
    for i in range(5):
        K.box(0.10, 0.004, 0.005, (X - 0.02, -0.231, 0.32 + 0.014 * i), K.black_plastic(), 0.001, 1)
    for i in range(4):
        K.tube([(X - 0.06 + 0.04 * i, -0.13, 0.26), (X - 0.05 + 0.035 * i, -0.12, 0.14), (X - 0.04 + 0.03 * i, -0.09, 0.0)], 0.011, wireb)
    K.box(0.016, 0.004, 1.9, (-X - 0.02, -0.070, 0.98), gal, 0.001, 1)
    for z in (0.62, 0.86, 1.6, 2.02):                                       # straps
        for s in (-1, 1):
            K.box(0.115, 0.155, 0.018, (s * X, 0, z), gal, 0.004, 2)


# ================================================================== node arithmetic for smoke and other volumes
class V_:
    """A value in a shader that can be added, multiplied ... like a number."""
    def __init__(self, m, s):
        self.m, self.s = m, s

    def op(self, kind, b=None, c=None):
        n = self.m.node_tree.nodes.new("ShaderNodeMath"); n.operation = kind
        for i, v in enumerate((self, b, c)):
            if isinstance(v, V_):
                self.m.node_tree.links.new(v.s, n.inputs[i])
            elif v is not None:
                n.inputs[i].default_value = v
        return V_(self.m, n.outputs[0])

    def __add__(self, b): return self.op("ADD", b)
    def __sub__(self, b): return self.op("SUBTRACT", b)
    def __mul__(self, b): return self.op("MULTIPLY", b)
    def __truediv__(self, b): return self.op("DIVIDE", b)
    def __pow__(self, b): return self.op("POWER", b)
    __radd__, __rmul__ = __add__, __mul__
    def __rsub__(self, b): return self.op("MULTIPLY_ADD", -1.0, b)
    def max(self, b): return self.op("MAXIMUM", b)
    def min(self, b): return self.op("MINIMUM", b)

    def smooth(self, a, b, c=0.0, d=1.0):
        r = self.m.node_tree.nodes.new("ShaderNodeMapRange"); r.interpolation_type = "SMOOTHSTEP"
        for i, v in enumerate((a, b, c, d)):
            r.inputs[i + 1].default_value = v
        self.m.node_tree.links.new(self.s, r.inputs[0])
        return V_(self.m, r.outputs[0])


def coords(m):
    tc = _new(m, "ShaderNodeTexCoord"); sp = _new(m, "ShaderNodeSeparateXYZ"); _wire(m, tc.outputs["Object"], sp.inputs[0])
    return [V_(m, sp.outputs[i]) for i in range(3)]


def rising_noise(m, xyz, scale, speed, detail=4, rough=0.55, stretch=0.6, distort=0.0):
    """Noise that streams upwards and repeats without a jump: two copies, one clip apart, faded over each other.
    Returns (value, set_time) with set_time(u)."""
    outs, offs = [], []
    for j in range(2):
        cb = _new(m, "ShaderNodeCombineXYZ"); off = _new(m, "ShaderNodeValue"); offs.append(off)
        for i, c in enumerate(xyz):
            q = c * (scale * (stretch if i == 2 else 1.0))
            if i == 2:
                q = q - V_(m, off.outputs[0])
            _wire(m, q.s, cb.inputs[i])
        t = _new(m, "ShaderNodeTexNoise", Scale=1.0, Detail=detail, Roughness=rough, Distortion=distort); _wire(m, cb.outputs[0], t.inputs["Vector"])
        outs.append(V_(m, t.outputs["Fac"]))
    wa, wb = _new(m, "ShaderNodeValue"), _new(m, "ShaderNodeValue")
    v = (outs[0] - 0.5) * V_(m, wa.outputs[0]) + (outs[1] - 0.5) * V_(m, wb.outputs[0]) + 0.5

    def at(u):
        k = u * u * (3 - 2 * u); n = math.hypot(k, 1 - k)
        offs[0].outputs[0].default_value = 11.0 + speed * u; offs[1].outputs[0].default_value = 11.0 + speed * (u - 1)
        wa.outputs[0].default_value = (1 - k) / n; wb.outputs[0].default_value = k / n
    return v, at


def plume(loc, r0, h, spread, wind, density, scale=5.0, speed=3.0, rgb=(0.96, 0.97, 1.0), bend=1.4, seed=0.0, sunward=(-0.40, -0.55, 0.73), reach=0.10):
    """Steam or smoke that rises from a mouth of radius r0, widens, leans with the wind and thins out. Returns set_time(u).
    The light in it is worked out here (how much vapour lies towards the sun) and given off by the vapour itself: scattered light would
    leave grain in the see-through picture, this is smooth with few samples."""
    m = D.materials.new("plume"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); out = _new(m, "ShaderNodeOutputMaterial"); sets = []; X = coords(m)

    def dens(x, y, z, detail, soft):
        t = (z / h).max(0.0)
        big, a1 = rising_noise(m, (x + seed, y, z), scale * 0.42, speed * 0.42, 1, 0.5); fine, a2 = rising_noise(m, (x, y + seed, z), scale, speed, detail, 0.60, 0.80, 0.4); sets.extend((a1, a2))
        ax = (t ** bend) * wind + (big - 0.5) * 0.30 * h * t.min(1.0); rad = (t ** 0.80) * spread + r0
        dist = ((x - ax) ** 2.0 + y ** 2.0) ** 0.5
        edge = 1.0 - dist / rad + (fine - 0.5) * (t.min(1.0) * 1.9 + 0.75) - (t.max(0.22) - 0.22) * 0.85
        return edge.smooth(0.0, soft) * t.smooth(0.30, 0.97, 1.0, 0.0) * z.smooth(-0.012, 0.012) / (1.0 + t * 2.2)
    d = dens(*X, 6, 0.75); q = dens(*[c + s_ * reach for c, s_ in zip(X, sunward)], 3, 0.75)
    lit = (q * -2.6).op("EXPONENT") * 0.85 + (d * -1.2).op("EXPONENT") * 0.15
    cr = ramp(m, lit.s, [(0.08, tuple(c * k for c, k in zip(rgb, (0.30, 0.35, 0.43)))), (0.55, tuple(c * k for c, k in zip(rgb, (0.66, 0.70, 0.76)))), (1.0, tuple(c * k for c, k in zip(rgb, (1.05, 1.02, 0.97))))])
    ab, em, ad = _new(m, "ShaderNodeVolumeAbsorption"), _new(m, "ShaderNodeEmission"), _new(m, "ShaderNodeAddShader"); ab.inputs[0].default_value = (0, 0, 0, 1)
    k = d * density; _wire(m, k.s, ab.inputs["Density"]); _wire(m, cr, em.inputs[0]); _wire(m, k.s, em.inputs["Strength"])
    _wire(m, ab.outputs[0], ad.inputs[0]); _wire(m, em.outputs[0], ad.inputs[1]); _wire(m, ad.outputs[0], out.inputs["Volume"])
    x0, x1 = min(0, wind) - r0 - spread * 1.2, max(0, wind) + r0 + spread * 1.2; w = r0 + spread * 1.1
    v = [(a, b, c) for c in (-0.02, h) for a, b in ((x0, -w), (x1, -w), (x1, w), (x0, w))]
    o = K.mesh_obj("plume", v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], m, 0, loc=loc)
    o["nofit"] = 1; o.visible_shadow = o.visible_diffuse = o.visible_glossy = False

    def at(u):
        for f in sets:
            f(u)
    return at


@prop("factory", loop=True, frames=120, yaw=-24, tags="thermal power plant: cooling towers with steam, striped chimney with smoke, boiler house",
      cam=dict(dist=26, height=4.0, look=(0, 0, 0.9)), fit=1.06, samples=48, studio=dict(light=0.62, world_power=0.42))
def factory():
    s = bpy.context.scene.cycles; s.volume_step_rate = 0.35; s.volume_max_steps = 128; s.volume_bounces = 0
    sun((-0.80, -0.50, 0.75), 2.3)
    con = mottled("towercon", [(0.30, (0.36, 0.355, 0.34)), (0.50, (0.50, 0.495, 0.475)), (0.72, (0.60, 0.595, 0.575))], (5, 5, 1.1), 0.85, 0.25, 30)
    dark = K.mat("dark", (0.06, 0.065, 0.07), 0, 0.8); gal, st = galvanised(), K.steel()
    def grimy(m, top, amount=0.55, rim=0.0, scale=(16, 16, 0.9)):
        """Rain streaks that run down from the top edge, damp and dirt at the foot."""
        z = coords(m)[2]; f = V_(m, noise(m, scale, 5, 0.62)); g = V_(m, noise(m, (6, 6, 0.5), 2, 0.5)); b = _bsdf(m)
        run = (f - 0.47).max(0.0) * 5.0 * (z / top).smooth(0.25, 1.0, 0.25, 1.0) * (g * 1.6) + (z / top).smooth(0.0, 0.16, 0.45, 0.0) * (f * 1.6)
        mx = _new(m, "ShaderNodeMix"); mx.data_type = "RGBA"; mx.inputs[7].default_value = (0.055, 0.052, 0.047, 1); _wire(m, (run * amount).min(0.85).s, mx.inputs[0])
        if b.inputs["Base Color"].links:
            _wire(m, b.inputs["Base Color"].links[0].from_socket, mx.inputs[6])
        else:
            mx.inputs[6].default_value = b.inputs["Base Color"].default_value
        _wire(m, mx.outputs[2], b.inputs["Base Color"])
    grimy(con, 1.12, 1.15)
    lines = _new(con, "ShaderNodeTexWave", Scale=16.0); lines.bands_direction = "Z"; tc = _new(con, "ShaderNodeTexCoord"); _wire(con, tc.outputs["Object"], lines.inputs["Vector"]); bumpy(con, lines.outputs["Fac"], 0.10, 0.01)

    def cooling(x, y, H, R):
        prof = []
        for i in range(41):
            z = H * (0.10 + 0.90 * i / 40); q = (z / H - 0.78) / 0.78; prof.append((R * 0.60 * math.sqrt(1 + 1.75 * q * q), z))
        K.lathe(prof + [(prof[-1][0] + 0.010, H), (prof[-1][0] + 0.010, H + 0.012), (prof[-1][0] - 0.014, H + 0.012)] + [(r - 0.014, z) for r, z in prof[::-1]] + [prof[0]], (x, y, 0), con, 160, smooth=50)
        ro, zo = prof[0]; seg = []; n = 28                                  # slanted columns at the air inlet
        for k in range(n):
            a = TAU * k / n
            for d in (-1, 1):
                b = a + d * PI / n; seg.append([(x + ro * 1.05 * math.cos(a), y + ro * 1.05 * math.sin(a), 0), (x + ro * math.cos(b), y + ro * math.sin(b), zo + 0.01)])
        wires(seg, 0.0085, con, 8); K.cyl(ro * 0.86, zo * 0.8, (x, y, zo * 0.4), dark, "Z", 0.004); K.cyl(ro * 1.13, 0.016, (x, y, 0.008), con, "Z", 0.004, 128)
        return (x, y, H), prof[-1][0]
    p1, r1 = cooling(-0.66, 0.20, 1.12, 0.42); p2, r2 = cooling(0.13, 0.72, 1.12, 0.42)
    clad = K.mat("clad", (0.38, 0.42, 0.45), 0.25, 0.42, wear=0.06); blue = K.mat("cladblue", (0.055, 0.15, 0.27), 0.25, 0.40, wear=0.06)
    for m in (clad, blue):
        w = _new(m, "ShaderNodeTexWave", Scale=18.0); w.bands_direction = "DIAGONAL"; t = _new(m, "ShaderNodeTexCoord"); mp = _new(m, "ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1, 1, 0)
        _wire(m, t.outputs["Object"], mp.inputs[0]); _wire(m, mp.outputs[0], w.inputs["Vector"]); bumpy(m, w.outputs["Fac"], 0.35, 0.006)
    grimy(clad, 0.80, 0.75); grimy(blue, 0.80, 0.5)
    win = K.mat("winlit", (0.02, 0.03, 0.04), 0, 0.10, coat=1); roof = K.mat("roof", (0.30, 0.31, 0.32), 0.1, 0.6)
    # boiler house: tall block with a blue band, stairs, ducts; turbine hall in front
    def block(x, y, w, d, h, band=None, rows=()):
        K.box(w, d, h, (x, y, h / 2), clad, 0.004, 2); K.box(w + 0.014, d + 0.014, 0.016, (x, y, h + 0.004), roof, 0.003, 2)
        if band:
            K.box(w + 0.006, d + 0.006, band[1] - band[0], (x, y, (band[0] + band[1]) / 2), blue, 0.002, 1)
        for z, hh in rows:
            n = max(2, int(w / 0.055)); K.box(w * 0.93, 0.006, hh + 0.012, (x, y - d / 2 - 0.001, z), roof, 0.001, 1)
            for i in range(n):
                K.box(w * 0.90 / n * 0.84, 0.008, hh, (x - w * 0.45 + w * 0.90 * (i + 0.5) / n, y - d / 2 - 0.002, z), win, 0.001, 1)
            n = max(2, int(d / 0.055)); K.box(0.006, d * 0.93, hh + 0.012, (x + w / 2 + 0.001, y, z), roof, 0.001, 1)
            for i in range(n):
                K.box(0.008, d * 0.90 / n * 0.84, hh, (x + w / 2 + 0.002, y - d * 0.45 + d * 0.90 * (i + 0.5) / n, z), win, 0.001, 1)
    block(0.58, 0.02, 0.40, 0.42, 0.74, (0.60, 0.70), ((0.40, 0.035), (0.52, 0.035))); block(0.64, 0.05, 0.22, 0.26, 0.86, None, ())
    block(0.28, -0.42, 0.98, 0.30, 0.25, (0.205, 0.240), ((0.14, 0.055),)); block(0.90, -0.10, 0.20, 0.36, 0.34, None, ((0.24, 0.03),))
    for i in range(7):
        K.cyl(0.022, 0.03, (-0.10 + i * 0.125, -0.42, 0.272), gal, "Z", 0.004, 24); K.cyl(0.030, 0.012, (-0.10 + i * 0.125, -0.42, 0.292), gal, "Z", 0.004, 24)
    for i in range(4):
        K.box(0.085, 0.012, 0.13, (-0.10 + i * 0.25, -0.573, 0.065), blue if i % 2 else roof, 0.002, 1)
    seg = []                                                                # steel stair tower and pipe racks
    for z in np.linspace(0.02, 0.72, 9):
        seg += [[(0.36, -0.20, z), (0.36, -0.29, z)], [(0.36, -0.29, z), (0.27, -0.29, z)], [(0.36, -0.29, z), (0.27, -0.29, min(0.78, z + 0.088))], [(0.27, -0.29, z), (0.27, -0.20, z)]]
    seg += [[(x, y, 0), (x, y, 0.78)] for x in (0.27, 0.36) for y in (-0.29, -0.20)]
    wires(seg, 0.0042, gal, 6)
    for i in range(3):
        K.tube([(0.10 - 0.03 * i, -0.24, 0.10 + 0.0 * i), (0.10 - 0.03 * i, -0.24, 0.30 + 0.05 * i), (0.10 - 0.03 * i, -0.02, 0.30 + 0.05 * i), (0.40, -0.02, 0.30 + 0.05 * i)], 0.011, gal, smooth_path=False)
    # flue gas: dust filter hoppers, duct, striped chimney
    K.box(0.26, 0.24, 0.20, (0.92, 0.42, 0.24), clad, 0.004, 2); K.box(0.12, 0.12, 0.12, (0.78, 0.26, 0.46), gal, 0.004, 2)
    for i in range(3):
        K.cyl(0.012, 0.15, (0.83 + 0.09 * i, 0.42, 0.075), gal, "Z", 0.002, 16, r2=0.045)
    cx, cy, cz = 0.98, 0.72, 1.72; K.box(0.09, 0.34, 0.10, (cx, 0.58, 0.32), gal, 0.004, 2)
    cw, cr = K.mat("chimwhite", (0.72, 0.72, 0.70), 0, 0.6, wear=0.05), K.mat("chimred", (0.50, 0.045, 0.030), 0, 0.55, wear=0.05)
    r = lambda z: 0.062 - 0.026 * z / cz   # noqa: E731
    K.lathe([(r(0), 0), (r(1.0), 1.0)], (cx, cy, 0), con, 64)
    for i in range(6):
        z0, z1 = 1.0 + 0.12 * i, 1.0 + 0.12 * (i + 1); K.lathe([(r(z0) + 0.0008, z0), (r(z1) + 0.0008, z1)], (cx, cy, 0), cr if i % 2 else cw, 64)
    K.lathe([(r(cz), cz), (r(cz) + 0.005, cz), (r(cz) + 0.005, cz + 0.014), (r(cz) - 0.008, cz + 0.014), (r(cz) - 0.008, cz - 0.1), (0, cz - 0.1)], (cx, cy, 0), dark, 48)
    for z in (0.96, 1.42):
        K.lathe([(r(z), z), (r(z) + 0.024, z), (r(z) + 0.024, z + 0.004), (r(z), z + 0.004)], (cx, cy, 0), gal, 48); K.torus(r(z) + 0.024, 0.0018, (cx, cy, z + 0.03), gal, seg=48)
    # coal conveyor
    a, b = np.array((-0.42, -0.46, 0.05)), np.array((0.40, -0.06, 0.66)); K.box(0.07, 0.07, 0.09, tuple(a), clad, 0.004, 2)
    wires([[a, b]], 0.036, clad, section=[(-1, -0.9), (1, -0.9), (1, 0.9), (-1, 0.9)], up=(0, 0, 1), smooth=0)
    seg = []
    for t in (0.3, 0.55, 0.8):
        q = a + (b - a) * t
        for d in (-0.045, 0.045):
            seg.append([(q[0] - d, q[1] + d * 2, 0), (q[0], q[1], q[2] - 0.03)])
    wires(seg, 0.006, gal, 6)
    q = K.ico(0.22, (-0.60, -0.52, 0), mottled("coal", [(0.3, (0.012, 0.012, 0.013)), (0.7, (0.045, 0.045, 0.048))], 30, 0.6, 0.9, 60), 5); q.scale = (1.1, 0.7, 0.42); K.displace(q, 0.06, 0.07)
    cutz = K.box(3, 3, 1, (-0.6, -0.5, -0.5), None, 0); K.cut(q, cutz)
    # the site: worn earth and scrub that fades out, concrete yard, road with trucks, fence, lamps, pipe bridge, trees
    land(1.62, 1.55, [(0.34, (0.085, 0.092, 0.050)), (0.48, (0.165, 0.140, 0.098)), (0.62, (0.235, 0.205, 0.160))], 4.5, z=-0.004, loc=(0.06, 0.12), edge=0.20)
    yard = mottled("yard", [(0.35, (0.135, 0.132, 0.125)), (0.65, (0.225, 0.22, 0.205))], 5, 0.9, 0.2, 60); road = mottled("tar", [(0.35, (0.045, 0.045, 0.047)), (0.65, (0.075, 0.074, 0.072))], 8, 0.85)
    for w_, d_, x_, y_ in ((1.22, 0.92, 0.42, -0.10), (0.50, 0.60, 0.92, 0.50)):
        K.box(w_, d_, 0.006, (x_, y_, 0.0005), yard, 0.002, 1)
    K.box(2.25, 0.085, 0.006, (0.05, -0.685, 0.001), road, 0.002, 1); K.box(0.075, 0.42, 0.006, (-0.27, -0.45, 0.0015), road, 0.002, 1)
    mk = K.mat("roadline", (0.62, 0.61, 0.57), 0, 0.7)
    for i in range(26):
        K.box(0.040, 0.0035, 0.001, (-1.02 + 0.086 * i, -0.685, 0.0045), mk, 0, 1)
    cab, tip_, tyre = K.mat("truckcab", (0.46, 0.20, 0.035), 0.1, 0.45, wear=0.05), K.mat("trucktip", (0.17, 0.18, 0.18), 0.3, 0.6), K.mat("trucktyre", (0.02, 0.02, 0.02), 0, 0.9)
    for x_, y_, a_ in ((-0.62, -0.666, 0.0), (0.72, -0.704, PI), (-0.27, -0.50, PI / 2)):                             # coal trucks: they give the size away
        g = K.empty((x_, y_, 0.004)); g.rotation_euler = (0, 0, a_)
        K.box(0.018, 0.024, 0.024, (0.032, 0, 0.018), cab, 0.003, 2, parent=g); K.box(0.050, 0.025, 0.018, (-0.006, 0, 0.019), tip_, 0.002, 2, parent=g); K.box(0.044, 0.020, 0.006, (-0.006, 0, 0.029), K.MATS["coal"], 0.002, 2, parent=g)
        for q_ in (0.030, -0.010, -0.024):
            K.cyl(0.0055, 0.027, (q_, 0, 0.0055), tyre, "Y", 0.001, 16, parent=g)
    lampm = K.glow("yardlamp", (1.0, 0.72, 0.38), 14.0); seg = []; pos = []
    for x_, y_ in ((-0.98, -0.62), (-0.55, -0.62), (-0.12, -0.62), (0.30, -0.62), (0.72, -0.62), (1.08, -0.62), (-0.18, -0.10), (1.10, 0.05), (1.12, 0.45)):
        seg.append([(x_, y_, 0), (x_, y_, 0.115), (x_, y_ - 0.012, 0.122)]); pos.append((x_, y_ - 0.016, 0.120))
    wires(seg, 0.0018, gal, 6); swarm(mesh_data(K.ico(0.0052, sub=1)), places(pos), lampm, 180)
    pos = [(0.96 + 0.0 * i, -0.285, 0.36 - 0.10 * i) for i in range(2)] + [(cx + 0.040 * math.cos(q_), cy + 0.040 * math.sin(q_), z_) for z_ in (1.05, cz - 0.02) for q_ in (-0.6, -2.1, -3.6)]
    swarm(mesh_data(K.ico(0.0065, sub=1)), places(pos[2:]), K.glow("airlamp", (1.0, 0.05, 0.02), 22.0), 180)
    fx = np.arange(-1.06, 1.18, 0.028); wires([[(x_, -0.755, 0), (x_, -0.755, 0.026)] for x_ in fx], 0.0011, gal, 4); wires([[(-1.06, -0.755, z_), (1.16, -0.755, z_)] for z_ in (0.009, 0.017, 0.025)], 0.0007, gal, 4)
    seg, P = [], []                                                         # pipe bridge from the cooling towers to the turbine hall
    for i in range(8):
        x_ = -0.42 + 0.085 * i; seg += [[(x_, -0.235, 0), (x_, -0.235, 0.105)], [(x_, -0.185, 0), (x_, -0.185, 0.105)], [(x_, -0.240, 0.075), (x_, -0.180, 0.075)], [(x_, -0.240, 0.105), (x_, -0.180, 0.105)]]
        if i:
            seg += [[(x_ - 0.085, -0.235, 0.075 if i % 2 else 0.105), (x_, -0.235, 0.105 if i % 2 else 0.075)]]
    wires(seg, 0.0028, gal, 6); wires([[(-0.46, -0.232 + 0.0145 * i, 0.083 + (0.030 if i % 2 else 0)), (0.20, -0.232 + 0.0145 * i, 0.083 + (0.030 if i % 2 else 0))] for i in range(4)], 0.0060, st, 10)
    for w_, d_, x_, y_, z_ in ((0.40, 0.42, 0.58, 0.02, 0.752), (0.22, 0.26, 0.64, 0.05, 0.872), (0.98, 0.30, 0.28, -0.42, 0.262), (0.20, 0.36, 0.90, -0.10, 0.352)):       # handrails on the roofs
        c_ = [(x_ + a_ * w_ / 2, y_ + b_ * d_ / 2) for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]; wires([[(*c_[i], z_ + e_), (*c_[i + 1], z_ + e_)] for i in range(4) for e_ in (0.011, 0.021)], 0.0010, gal, 4)
        P += [[(c_[i][0] + (c_[i + 1][0] - c_[i][0]) * t_, c_[i][1] + (c_[i + 1][1] - c_[i][1]) * t_, z_ + e_) for e_ in (0, 0.021)] for i in range(4) for t_ in np.linspace(0, 1, 12)]
    wires(P, 0.0010, gal, 4)
    rg = np.random.default_rng(12); pos = []                                # trees and scrub along the edge of the site
    while len(pos) < 90:
        x_, y_ = rg.uniform(-1.35, 1.45), rg.uniform(-1.05, 1.35)
        if (abs(x_) > 1.16 or y_ > 1.12 or y_ < -0.79) and ((x_ - 0.06) / 1.5) ** 2 + ((y_ - 0.12) / 1.4) ** 2 < 1:
            pos.append((x_, y_, 0.0))
    o = K.ico(1.0, sub=3); K.displace(o, 0.9, 0.55); base = mesh_data(o); sc = rg.uniform(0.010, 0.030, len(pos)); pos = np.array(pos); pos[:, 2] = sc * 0.75
    swarm(base, places(pos, np.stack([sc, sc, sc * rg.uniform(0.8, 1.25, len(sc))], 1), rg.uniform(0, 6, (len(sc), 3)) * (0.06, 0.06, 1)), mottled("treegreen", [(0.35, (0.020, 0.040, 0.012)), (0.65, (0.062, 0.085, 0.026))], 40, 0.9, 0.8, 150), 60)
    at = [plume((*p1[:2], p1[2] - 0.03), r1 * 0.93, 1.05, 0.30, 0.52, 13, 4.6, 2.6), plume((*p2[:2], p2[2] - 0.03), r2 * 0.93, 1.05, 0.30, 0.52, 13, 4.6, 2.6, seed=3.7),
          plume((cx, cy, cz), 0.030, 0.42, 0.075, 0.30, 26, 10.0, 3.4, (0.60, 0.60, 0.62), 1.1, 8.1, reach=0.03)]

    def anim(u):
        for f in at:
            f(u)
    return anim


# ================================================================== water, ice: clear things
def clear(name, rgb=(1, 1, 1), ior=1.33, rough=0.0, shade=0.12, tint=0.0):
    """Glass or water that lets light through to what lies behind (plain glass gives black shadows without caustics).
    tint > 0 colours it by thickness."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, rgb, 0, rough, trans=1.0, ior=ior); nt = m.node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    lp, tr, mx = _new(m, "ShaderNodeLightPath"), _new(m, "ShaderNodeBsdfTransparent"), _new(m, "ShaderNodeMixShader")
    tr.inputs[0].default_value = (*[c * (1 - shade) for c in rgb], 1)
    _wire(m, lp.outputs["Is Shadow Ray"], mx.inputs[0]); _wire(m, _bsdf(m).outputs[0], mx.inputs[1]); _wire(m, tr.outputs[0], mx.inputs[2]); _wire(m, mx.outputs[0], out.inputs["Surface"])
    if tint:
        ab = _new(m, "ShaderNodeVolumeAbsorption", Density=tint); ab.inputs["Color"].default_value = (0.35, 0.78, 0.92, 1); _wire(m, ab.outputs[0], out.inputs["Volume"])
    return m


def see_through():
    """What is behind clear objects in the video shows through them."""
    c = bpy.context.scene.cycles; c.film_transparent_glass = True; c.film_transparent_roughness = 0.1; c.transmission_bounces = 14; c.max_bounces = 14


def inner_sky(stops, power):
    """Light that has been inside clear ice or water comes from a pale sky (brighter up and behind) instead of the dark studio: no black pieces.
    What passes straight through still shows the video."""
    nt = bpy.context.scene.world.node_tree; out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD"); old = out.inputs[0].links[0].from_socket
    new = lambda k: nt.nodes.new("ShaderNode" + k); L = nt.links.new   # noqa: E731
    lp, gt, mx, bg, geo, dot, cr, mr = new("LightPath"), new("Math"), new("MixShader"), new("Background"), new("TexCoord"), new("VectorMath"), new("ValToRGB"), new("MapRange")
    gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = 0.5; L(lp.outputs["Transmission Depth"], gt.inputs[0])
    dot.operation = "DOT_PRODUCT"; dot.inputs[1].default_value = (-0.25, 0.60, 0.76); L(geo.outputs["Generated"], dot.inputs[0]); mr.inputs[1].default_value = -1.0; L(dot.outputs["Value"], mr.inputs[0])
    e = cr.color_ramp.elements
    while len(e) < len(stops):
        e.new(0.5)
    for q, (p, c) in zip(e, stops):
        q.position = p; q.color = (*c, 1)
    L(mr.outputs[0], cr.inputs[0]); L(cr.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = power
    L(gt.outputs[0], mx.inputs[0]); L(old, mx.inputs[1]); L(bg.outputs[0], mx.inputs[2]); L(mx.outputs[0], out.inputs[0])


def film_water(name, tint=(0.96, 0.98, 0.99), rough=0.02):
    """Thin water on a table: the table shows through, only the shine of the surface is added (no dark rim)."""
    m = K.mat(name, (0, 0, 0), 0, rough); out = next(n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
    fr, tr, mx = _new(m, "ShaderNodeFresnel", IOR=1.38), _new(m, "ShaderNodeBsdfTransparent"), _new(m, "ShaderNodeMixShader"); gl = _new(m, "ShaderNodeBsdfGlossy", Roughness=rough)
    tr.inputs[0].default_value = (*tint, 1); geo = _new(m, "ShaderNodeNewGeometry"); _wire(m, (V_(m, fr.outputs[0]) * (1.0 - V_(m, geo.outputs["Backfacing"]))).s, mx.inputs[0]); _wire(m, tr.outputs[0], mx.inputs[1]); _wire(m, gl.outputs[0], mx.inputs[2]); _wire(m, mx.outputs[0], out.inputs["Surface"])
    return m


class Live:
    """A mesh whose points are set again in every frame."""
    def __init__(self, faces, n, m, name="live", smooth=180, parent=None):
        self.o = fast(np.zeros((n, 3)), faces, m, smooth, parent, name=name)

    def set(self, v):
        self.o.data.vertices.foreach_set("co", np.asarray(v, np.float32).ravel()); self.o.data.update()


def spun(n_prof, seg):
    """Faces of a surface of revolution whose profile has n_prof points (first and last may lie on the axis)."""
    i, k = np.meshgrid(np.arange(n_prof - 1), np.arange(seg), indexing="ij"); k2 = (k + 1) % seg
    return np.stack([i * seg + k, (i + 1) * seg + k, (i + 1) * seg + k2, i * seg + k2], -1).reshape(-1, 4)      # outside = up / outwards for a profile that runs out and down


def card(y=3.2, z=0.4, w=7.0, h=5.0, power=0.9, low=(0.030, 0.16, 0.30), high=(0.72, 0.90, 1.0), soft=0):
    """Bright backdrop that is only seen through (and mirrored in) clear things: gives water its light body and dark outline."""
    m = D.materials.new("card"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out, em = _new(m, "ShaderNodeOutputMaterial"), _new(m, "ShaderNodeEmission", Strength=power); _, _, q = coords(m)
    _wire(m, ramp(m, (q / h + 0.5).s, [(0.1, low), (0.8, high)]), em.inputs[0]); _wire(m, em.outputs[0], out.inputs["Surface"])
    if soft:                                                                # fades out towards the middle of the picture
        x = coords(m)[0]; tr, mx = _new(m, "ShaderNodeBsdfTransparent"), _new(m, "ShaderNodeMixShader")
        _wire(m, x.smooth(-soft * w / 2, -soft * (w / 2 - 1.3)).s, mx.inputs[0]); _wire(m, tr.outputs[0], mx.inputs[1]); _wire(m, em.outputs[0], mx.inputs[2]); _wire(m, mx.outputs[0], out.inputs["Surface"])
    o = K.mesh_obj("card", [(-w / 2, 0, -h / 2), (w / 2, 0, -h / 2), (w / 2, 0, h / 2), (-w / 2, 0, h / 2)], [(0, 1, 2, 3)], m, 0, loc=(0, y, z)); o["nofit"] = 1
    o.visible_camera = o.visible_diffuse = o.visible_shadow = False
    return o


def spin_pts(r, z, seg, wob=None):
    a = TAU * np.arange(seg) / seg; r, z = np.asarray(r), np.asarray(z)
    R = r[:, None] * np.ones(seg) if wob is None else r[:, None] * wob; Z = z[:, None] * np.ones(seg) if z.ndim == 1 else z
    return np.stack([R * np.cos(a), R * np.sin(a), Z], -1).reshape(-1, 3)


@prop("water", loop=True, frames=90, yaw=-14, tags="glass of water being filled from a tap, ripples and bubbles", cam=dict(height=2.2, look=(0, 0, 0.95)), fit=0.92, studio=dict(world_power=1.0))
def water():
    see_through()
    gl = clear("tumbler", (0.97, 0.99, 0.985), 1.47, shade=0.10); wa = clear("water", (0.95, 0.985, 1.0), 1.33, shade=0.10, tint=0.30)
    R = lambda z: 0.335 + 0.075 * z   # noqa: E731   inner radius of the glass
    zf = 0.075; top = 1.16
    K.lathe([(0, 0), (0.29, 0), (0.318, 0.006), (0.332, 0.03), (R(0.1) + 0.022, 0.10), (R(top) + 0.016, top - 0.01), (R(top) + 0.012, top), (R(top) + 0.004, top), (R(top), top - 0.01), (R(0.13), 0.13),
             (R(0.1) - 0.012, 0.095), (R(0.1) - 0.05, zf + 0.004), (0.18, zf), (0, zf)], m=gl, seg=160, smooth=60)
    lvl, sx = 0.80, 0.07                                                    # water level, where the stream lands
    # surface as a polar grid with ripples, joined to the water body below
    NR, NS = 90, 160; rr = np.linspace(0, 1, NR) ** 0.9
    a = TAU * np.arange(NS) / NS; RL = R(lvl) + 0.0015
    gx, gy = rr[:, None] * RL * np.cos(a), rr[:, None] * RL * np.sin(a); d = np.hypot(gx - sx, gy); edge = rr[:, None] * np.ones(NS)
    low = [(R(z) + 0.0015, z) for z in np.linspace(lvl - 0.03, 0.14, 24)] + [(R(0.1) - 0.008, 0.096), (R(0.1) - 0.048, zf + 0.003), (0.18, zf - 0.002), (0, zf - 0.002)]
    lp = spin_pts([p[0] for p in low], [p[1] for p in low], NS)
    body = Live(spun(NR + len(low), NS), NS * (NR + len(low)), wa, "body")
    # stream from the tap: a tube that thins as it falls, with travelling waves
    for s in (-1, 1):                                                       # bright only at the sides: the empty glass stays see-through
        card(3.2, 0.6, 3.6, 5.0, 0.95, soft=s).location.x = s * 2.05
    zt, SR, SN = 1.80, 26, 90; zs = np.linspace(0, 1, SN)
    stream = Live(spun(SN, SR), SN * SR, wa, "stream")
    rnd = random.Random(7); bub = clear("bubble", (1, 1, 1), 0.75, shade=0.0)
    pat = mesh_data(K.ico(1.0, sub=3)); NB = 150
    B_ = [(rnd.random(), rnd.uniform(0, TAU), rnd.uniform(0.3, 1.0), rnd.choice((0.006, 0.008, 0.011, 0.016, 0.022)), rnd.randint(1, 2), rnd.uniform(0.25, 1.0)) for _ in range(NB)]
    bub_o = Live(np.concatenate([pat[1] + i * len(pat[0]) for i in range(NB)]), NB * len(pat[0]), bub, "bubbles")
    foam = [(rnd.uniform(0, TAU), rnd.random(), rnd.uniform(0.006, 0.016)) for _ in range(46)]
    fo = Live(np.concatenate([pat[1] + i * len(pat[0]) for i in range(46)]), 46 * len(pat[0]), bub, "foam")
    # chrome tap
    ch = K.chrome()
    K.tube([(sx, 0, zt + 0.02), (sx, 0, zt + 0.16), (sx + 0.05, 0, zt + 0.30), (sx + 0.20, 0, zt + 0.40), (sx + 0.42, 0.0, zt + 0.42), (sx + 0.62, 0.0, zt + 0.42)], 0.062, ch)
    K.lathe([(0.044, 0.04), (0.044, 0), (0.074, 0), (0.078, 0.008), (0.078, 0.085), (0.072, 0.095), (0.060, 0.095)], (sx, 0, zt), ch, 64)
    K.lathe([(0, 0.0), (0.095, 0.0), (0.10, 0.01), (0.10, 0.20), (0.09, 0.215), (0, 0.215)], (sx + 0.62, 0, zt + 0.42), ch, 64, "X"); K.cyl(0.060, 0.16, (sx + 0.72, 0, zt + 0.55), ch, "Z", 0.012)
    K.tube([(sx + 0.72, 0, zt + 0.62), (sx + 0.70, -0.05, zt + 0.66), (sx + 0.52, -0.16, zt + 0.70)], 0.022, ch); K.sphere(0.034, (sx + 0.51, -0.165, zt + 0.702), ch, seg=32)
    K.lathe([(0.10, 0.0), (0.17, 0.004), (0.18, 0.012), (0.18, 0.03), (0, 0.03)], (sx + 0.835, 0, zt + 0.42), ch, 64, "X")

    def anim(u):
        p = TAU * u
        h = 0.016 * np.exp(-d * 5.0) * np.cos(d * 78 - 7 * p) * np.clip(d / 0.05, 0, 1) + 0.0035 * np.sin(gx * 17 + 2 * p) * np.cos(gy * 14 - 3 * p + 1) - 0.050 * np.exp(-(d / 0.045) ** 2)
        h = h + 0.012 * np.exp(-((d - 0.075) / 0.022) ** 2) * (1 + 0.45 * np.sin(5 * np.arctan2(gy, gx - sx) + 3 * p) * np.sin(2 * p + 1)); h = h * (1 - edge ** 8) + 0.012 * np.clip((edge - 0.955) / 0.045, 0, 1) ** 2
        s = np.stack([gx, gy, lvl + h], -1).reshape(-1, 3); body.set(np.concatenate([s, lp]))
        z = zt + 0.02 - (zt + 0.02 - lvl + 0.055) * zs; f = np.sqrt(1 / np.sqrt(1 + 5.0 * zs))
        r = 0.041 * f * (1 + 0.05 * np.sin(38 * zs ** 0.8 - 8 * p) + 0.08 * zs * np.sin(23 * zs - 6 * p + 1)); aa = TAU * np.arange(SR) / SR
        w = 1 + 0.10 * zs[:, None] * np.cos(3 * aa[None] + 9 * zs[:, None] - 4 * p) + 0.12 * np.cos(2 * aa[None] + 14 * zs[:, None]) * (0.3 + 0.7 * np.sin(PI * zs)[:, None])
        q = spin_pts(r, z, SR, w).reshape(SN, SR, 3); q[..., 0] += sx + 0.006 * (zs * np.sin(9 * zs - 3 * p))[:, None]; q[..., 1] += 0.005 * (zs * np.cos(8 * zs - 2 * p))[:, None]
        q[-1] = q[-1].mean(0); q[0] = q[0].mean(0); stream.set(q.reshape(-1, 3))
        V = []
        for t0, an, rad, sz, k, dep in B_:                                  # bubbles are dragged down by the stream, then rise and drift out
            t = (t0 + k * u) % 1.0; dn = min(1, t / 0.28); up = max(0, (t - 0.28) / 0.72)
            zz = lvl - 0.05 - 0.52 * dep * (dn ** 0.7) + (0.52 * dep + 0.03) * up ** 1.1; rr_ = 0.018 + 0.03 * dn + 0.24 * rad * up ** 0.7 * (0.3 + 0.7 * dep); g_ = min(1, t * 12, (1 - t) * 14) * sz
            zz = min(zz, lvl - 0.012 - g_); V.append(pat[0] * g_ + (sx * (1 - 0.6 * up) + rr_ * math.cos(an + 2.0 * up), rr_ * math.sin(an + 2.0 * up), zz))
        bub_o.set(np.concatenate(V)); V = []
        for an, t0, sz in foam:
            t = (t0 + u) % 1.0; q_ = 0.07 + 0.20 * t; V.append(pat[0] * sz * min(1, t * 10, (1 - t) * 8) + (sx * (1 - t) + q_ * math.cos(an), q_ * math.sin(an), lvl + 0.001))
        fo.set(np.concatenate(V))
    return anim


@prop("drop", loop=True, frames=96, ground=False, tags="water drop hitting a water surface, crown, jet and ripples", cam=dict(height=2.6, look=(0, 0, 0.6)), fit=0.0, samples=80, studio=dict(world_power=1.0))
def drop():
    """One continuous water surface. Its profile runs from the middle outwards: jet, crater, inner wall of the crown, over the rim, outer wall, open water."""
    see_through(); K.camera(dist=8.0, height=2.75, look=(0, 0, 0.52), lens=126)
    inner_sky([(0.0, (0.02, 0.10, 0.16)), (0.30, (0.06, 0.30, 0.42)), (0.60, (0.42, 0.74, 0.86)), (1.0, (0.95, 1.0, 1.0))], 0.95)
    wa = clear("water", (0.97, 0.995, 1.0), 1.33, shade=0.05)
    # what the surface mirrors: a bright window with bars, and a hall that gets darker upwards
    win = D.materials.new("window"); win.use_nodes = True; nt = win.node_tree; nt.nodes.clear(); x, _, z = coords(win)
    o_, em = _new(win, "ShaderNodeOutputMaterial"), _new(win, "ShaderNodeEmission", Strength=1.0)
    bar = ((x * 0.62 + 0.5).op("FRACT") - 0.5).op("ABSOLUTE").smooth(0.40, 0.44, 1.0, 0.0) * ((z * 0.55).op("FRACT") - 0.5).op("ABSOLUTE").smooth(0.42, 0.45, 1.0, 0.0) * (x + 0.7).op("ABSOLUTE").smooth(1.3, 2.1, 1.0, 0.0)
    _wire(win, (bar * 1.0 + 0.08).s, em.inputs["Strength"]); em.inputs[0].default_value = (0.80, 0.93, 1.0, 1); _wire(win, em.outputs[0], o_.inputs["Surface"])
    w_ = K.mesh_obj("window", [(-6, 0, 0.2), (6, 0, 0.2), (6, 0, 4.6), (-6, 0, 4.6)], [(0, 1, 2, 3)], win, 0, loc=(0, 5.5, 0)); w_.visible_camera = w_.visible_diffuse = w_.visible_shadow = w_.visible_transmission = False
    # the lit floor of the basin with a net of light, seen through the water
    deep = D.materials.new("deep"); deep.use_nodes = True; nt = deep.node_tree; nt.nodes.clear()
    o_, em = _new(deep, "ShaderNodeOutputMaterial"), _new(deep, "ShaderNodeEmission", Strength=1.0); x, y, _ = coords(deep)
    q = ((x * 0.70) ** 2.0 + (y - 0.10) ** 2.0) ** 0.5
    vo = _new(deep, "ShaderNodeTexVoronoi", Scale=3.4); vo.feature = "DISTANCE_TO_EDGE"; vo.voronoi_dimensions = "4D"; cb = _new(deep, "ShaderNodeCombineXYZ"); warp = V_(deep, noise(deep, 2.6, 3, 0.5)) - 0.5
    _wire(deep, (x + warp * 0.35).s, cb.inputs[0]); _wire(deep, (y * 0.8 - warp * 0.30).s, cb.inputs[1]); _wire(deep, cb.outputs[0], vo.inputs["Vector"])
    net = V_(deep, vo.outputs["Distance"]).smooth(0.0, 0.16, 1.0, 0.0) ** 2.0
    _wire(deep, ramp(deep, q.s, [(0.05, (0.075, 0.40, 0.54)), (0.55, (0.022, 0.20, 0.33)), (1.0, (0.008, 0.075, 0.15))]), em.inputs[0]); _wire(deep, (net * 0.75 + 0.85).s, em.inputs["Strength"])
    tr, mx = _new(deep, "ShaderNodeBsdfTransparent"), _new(deep, "ShaderNodeMixShader"); _wire(deep, y.smooth(1.0, 7.5, 1.0, 0.0).s, mx.inputs[0]); _wire(deep, tr.outputs[0], mx.inputs[1]); _wire(deep, em.outputs[0], mx.inputs[2]); _wire(deep, mx.outputs[0], o_.inputs["Surface"])     # (no hard line inside the jet)
    dp = K.mesh_obj("deep", [(-8, -4, -0.42), (8, -4, -0.42), (8, 8, -0.42), (-8, 8, -0.42)], [(0, 1, 2, 3)], deep, 0); dp.visible_camera = dp.visible_shadow = dp.visible_glossy = dp.visible_diffuse = False
    pool = K.mat("pool", (0.96, 0.99, 1.0), 0, 0.0, trans=1.0, ior=1.33)
    x, y, _ = coords(pool); e = ((x * x + y * y) ** 0.5 + (V_(pool, noise(pool, 3.0, 3, 0.5)) - 0.5) * 0.16).smooth(0.82, 1.24, 1.0, 0.0); _wire(pool, e.s, _bsdf(pool).inputs["Alpha"])

    NS = 420; an = TAU * np.arange(NS) / NS; NA, NB, NC, ND = 120, 46, 14, 170; NR = NA + 2 * NB + NC + ND
    surf = Live(spun(NR, NS), NR * NS, pool, "surf")
    ball = mesh_data(K.sphere(1.0, seg=96)); dr = Live(ball[1], len(ball[0]), wa, "drop"); d2 = Live(ball[1], len(ball[0]), wa, "drop2")
    small = mesh_data(K.ico(1.0, sub=3)); NF = 14; rnd = random.Random(5)
    F_ = [(TAU * (k + rnd.uniform(-0.22, 0.22)) / NF, rnd.uniform(0.60, 1.20), rnd.uniform(0.85, 1.25), rnd.uniform(0.0, 0.05)) for k in range(NF)]        # fingers: direction, height, width, moment of shedding
    near = np.argmin(np.abs((an[:, None] - np.array([f[0] for f in F_])[None] + PI) % TAU - PI), 1); fa, fh, fw, fs = [np.array([f[i] for f in F_]) for i in range(4)]; off = (an - fa[near] + PI) % TAU - PI
    nb = 2 * NF; cr = Live(np.concatenate([small[1] + i * len(small[0]) for i in range(nb)]), nb * len(small[0]), wa, "crowndrops")

    def S(t, a, b):
        q = np.clip((t - a) / (b - a), 0, 1); return q * q * (3 - 2 * q)
    HIT = 0.20

    def water(r, a, T, u):
        """Height of the open water: fine standing ripples all the time, and the ring waves after the impact."""
        x, y = r * np.cos(a), r * np.sin(a); w = TAU * u
        h = 0.0022 * np.sin(8 * x + 5 * y + 2 * w) + 0.0018 * np.sin(-6 * x + 10 * y - 2 * w + 1) + 0.0009 * np.sin(17 * x - 12 * y + 3 * w + 2) + 0.0004 * np.sin(29 * x + 27 * y - 5 * w)
        if T > 0:
            f = 0.10 + 1.30 * T ** 0.85; env = np.exp(-((r - f * 0.74) / (0.10 + 0.34 * T)) ** 2) * S(T, 0.02, 0.15) * (1 - S(T, 0.60, 1.0))
            h = h + 0.040 * env * np.cos(r * 40 - 44 * T) / (0.7 + 1.6 * r)
        return h

    def anim(u):
        t = u - HIT; T = max(0.0, t / (1 - HIT)); A = an[None]
        # crown: sheet height, radius, fingers; crater; jet
        H0 = 0.215 * S(T, 0.0, 0.10) * (1 - S(T, 0.12, 0.27)); HF = 0.150 * S(T, 0.035, 0.13) * (1 - S(T, 0.16, 0.27)); rc = 0.135 + 0.215 * S(T, 0, 0.22); lean = 0.55 * S(T, 0.0, 0.14)
        cd = 0.13 * S(T, 0, 0.09) * (1 - S(T, 0.15, 0.32)); cw = rc * 0.92
        J = 0.60 * S(T, 0.24, 0.45) * (1 - S(T, 0.60, 0.84)); jf = S(J, 0.0, 0.16)
        on = S(H0, 0.0, 0.05)
        # angle by angle: height of the edge (hanging arcs between the fingers), width of the finger
        w = 0.052 / max(rc, 0.1) * fw[near]; bump = np.exp(-np.abs(off / w) ** 2.6); arc = (np.abs(off) / (PI / NF)) ** 1.6
        He = H0 * (1 - 0.16 * arc + 0.05 * np.sin(3 * an + 1)) + HF * fh[near] * bump
        ks = np.linspace(0, 1, NB) ** 0.8; tw = (0.0105 + 0.055 * (1 - ks) ** 3.2) * on + 0.03 * (1 - ks) * (1 - on)             # wall: wide foot, thin sheet
        rim = 0.0175 * on; cap = np.linspace(0, PI, NC + 2)[1:-1]
        wall_t = np.maximum(tw, 0.0)
        # profile from the middle outwards, every row = (offset from the crown circle, share of the height, extra height)
        q = np.linspace(0, 1, NA); r_flat = q ** 1.15 * (rc - wall_t[0])
        # jet: round bead on top, neck, column that widens into the foot
        k = q; jr = np.interp(k, [0, .04, .08, .12, .16, .20, .24, .29, .36, .46, .58, .70, .82, .92, 1.0], [0, .022, .040, .050, .052, .046, .036, .029, .030, .035, .043, .058, .092, .150, rc - wall_t[0]])
        jz = np.interp(k, [0, .04, .08, .12, .16, .20, .24, .29, .36, .46, .58, .70, .82, .92, 1.0], [1, .985, .945, .885, .82, .765, .72, .66, .57, .43, .26, .125, .035, .006, 0])
        ker = np.hanning(9); ker /= ker.sum(); sm = lambda v: np.convolve(np.pad(v, 4, "reflect", reflect_type="odd"), ker, "valid")   # noqa: E731
        jr, jz = np.maximum(sm(jr), 0), sm(jz); jr[0] = 0; late = S(T, 0.52, 0.64)
        jr = jr * (1 - 0.35 * late * (1 - S(k, 0.12, 0.34))) if late > 0 else jr                                              # the bead has left: blunt tip
        rj = r_flat * (1 - jf) + jr * jf; rows_r = [np.repeat(rj[:, None], NS, 1)]; rows_z = [J * jz[:, None] + water(rj[:, None], A, T, u)]
        z_in = He[None] * ks[:, None]; hk = z_in / 0.30; z_out = z_in[::-1]
        fat = 1 + 0.55 * S(z_in, H0 * 0.9, H0 * 0.9 + 0.12) * bump * on                                                     # fingers are thicker than the sheet
        lr = lean * 0.42 * hk ** 1.5 * 0.55
        ri, ro = rc - wall_t[:, None] * fat + lr, (rc + wall_t[:, None] * fat + lr)[::-1]
        zt = He; lt = lr[-1]; tt = wall_t[-1] * fat[-1]; Rr = np.maximum(rim, tt)
        c_r = rc + lt - np.cos(cap)[:, None] * (Rr * on + tt * (1 - on)); c_z = zt[None] + np.sin(cap)[:, None] * Rr * 1.15 * on
        rows_r += [ri, c_r, ro]; rows_z += [z_in + water(ri, A, T, u), c_z + water(c_r, A, T, u), z_out + water(ro, A, T, u)]
        r1 = rc + wall_t[0]; g = np.linspace(0, 1, ND + 1)[1:]; rout = r1 + (1.30 - r1) * g ** 1.25; rows_r.append(np.repeat(rout[:, None], NS, 1)); rows_z.append(water(rout[:, None], A, T, u))
        R_, Z_ = np.concatenate(rows_r), np.concatenate(rows_z)
        Z_ = Z_ - cd * np.exp(-(R_ / cw) ** 4) * (np.arange(NR) < NA + NB)[:, None] * np.clip(1 - np.concatenate([np.zeros((NA, NS)), hk * 3, np.zeros((NR - NA - NB, NS))]), 0, 1)
        # angle of the points: a finger is narrow at its neck and wide at the bead on its tip
        part = np.concatenate([np.zeros((NA, NS)), z_in, np.repeat(He[None], NC, 0), z_out, np.zeros((ND, NS))]); y = (part - H0 * 0.95) / max(HF, 1e-4) / fh[near][None]
        flare = (1 + (-0.30 * np.exp(-((y - 0.45) / 0.28) ** 2) + 0.40 * np.exp(-((y - 0.92) / 0.22) ** 2)) * np.exp(-(off / (w * 1.5)) ** 4)[None] * S(HF, 0.02, 0.07)) if HF > 0.004 else 1.0
        A2 = fa[near][None] + off[None] * flare
        surf.set(np.stack([R_ * np.cos(A2), R_ * np.sin(A2), Z_], -1).reshape(-1, 3))
        # the falling drop: almost round, trembling a little; the next one is on its way when the clip ends
        if u <= HIT + 0.03:
            z = max(1.42 - 1.42 * ((u + 0.14) / (HIT + 0.14)) ** 2 + 0.115, -0.10)
        elif u > 0.86:
            z = 1.42 - 1.42 * ((u - 1 + 0.14) / (HIT + 0.14)) ** 2 + 0.115
        else:
            z = None
        if z is None or (T > 0 and z < 0):
            dr.set(ball[0] * 0 + (0, 0, -9))
        else:
            q = 0.05 * math.sin(TAU * 3 * u + 0.6); s = 0.115 * (min(1.0, (u - 0.86) / 0.05) if u > 0.86 else 1.0); b = ball[0] * (s * (1 - q / 2), s * (1 - q / 2), s * (1 + q)); b[:, 2] += 0.16 * s * np.clip(ball[0][:, 2], 0, 1) ** 4; dr.set(b + (0, 0, z))
        if 0.40 < T < 0.86:                                                 # the bead that leaves the jet, rises a little and falls back
            q_ = T - 0.40; z = 0.515 + 2.05 * q_ - 7.2 * q_ * q_; g = S(T, 0.40, 0.43); s = 0.056 * g; q = 0.13 * math.sin(q_ * 50) * math.exp(-q_ * 7)
            d2.set(ball[0] * (s * (1 - q / 2), s * (1 - q / 2), s * (1 + q)) + (0.0, 0, z) if z > -0.06 else ball[0] * 0 + (0, 0, -9))
        else:
            d2.set(ball[0] * 0 + (0, 0, -9))
        V = []
        for i in range(nb):                                                 # round drops shed by the finger tips, a second smaller one behind each
            f = i % NF; a, hh, ww, ts = F_[f]; b2 = i >= NF; t0 = 0.095 + ts + (0.035 if b2 else 0.0); q = T - t0
            z = 0.215 + 0.150 * hh + (1.55 if not b2 else 1.05) * hh * q - 7.4 * q * q; sz = (0.017 if not b2 else 0.010) * ww * S(q, 0.0, 0.035)
            if q <= 0 or z < -0.03:
                V.append(small[0] * 0 + (0, 0, -9)); continue
            r = 0.345 + (1.10 if not b2 else 0.80) * q * (0.7 + 0.4 * hh); V.append(small[0] * sz * (1, 1, 1 + 0.25 * math.sin(60 * q + f)) + (r * math.cos(a), r * math.sin(a), z))
        cr.set(np.concatenate(V))
    return anim


@prop("ice", swing=22, yaw=12, tags="ice cubes with trapped bubbles and some meltwater", cam=dict(height=3.4, look=(0, 0, 0.55)), fit=1.0)
def ice():
    see_through(); s = bpy.context.scene.cycles; s.volume_step_rate = 4.0; s.volume_max_steps = 48; s.volume_bounces = 0; s.max_bounces = 14; s.transmission_bounces = 14; s.film_transparent_roughness = 0.2
    inner_sky([(0.0, (0.05, 0.12, 0.17)), (0.35, (0.24, 0.42, 0.53)), (0.62, (0.62, 0.82, 0.93)), (1.0, (0.95, 1.0, 1.0))], 0.95)
    D.objects["ground"].visible_transmission = D.objects["ground"].visible_glossy = False
    m = clear("ice", (0.93, 0.98, 1.0), 1.31, 0.015, shade=0.10, tint=0.22); bumpy(m, noise(m, 5.0, 4, 0.5), 0.35, 0.03)
    core = D.materials.new("icecore"); core.use_nodes = True; nt = core.node_tree; nt.nodes.clear()
    out = _new(core, "ShaderNodeOutputMaterial"); vol = _new(core, "ShaderNodeVolumePrincipled"); _wire(core, vol.outputs[0], out.inputs["Volume"]); vol.inputs["Color"].default_value = (0.95, 0.98, 1, 1)
    x, y, z = coords(core); f = V_(core, noise(core, (9, 9, 3.0), 7, 0.7)); r = ((x * x + y * y + z * z) ** 0.5) * 3.6
    d = (1.0 - r + (f - 0.5) * 2.4).smooth(0.0, 0.8) * 5.5; _wire(core, d.s, vol.inputs["Density"]); vol.inputs["Emission Color"].default_value = (0.80, 0.93, 1.0, 1); _wire(core, (d * 0.30).s, vol.inputs["Emission Strength"])
    rnd = random.Random(11); bub = clear("bubble", (1, 1, 1), 0.76, shade=0.0); pat = mesh_data(K.ico(1.0, sub=2)); crack = clear("crack", (1, 1, 1), 1.05, 0.12, shade=0.0)

    def cube(loc, rot, s):
        g = K.empty(loc); g.rotation_euler = tuple(math.radians(q) for q in rot); A = 0.62 * s
        o = K.box(A, A, A * 0.96, (0, 0, 0), m, 0, parent=g)
        b = o.modifiers.new("b", "BEVEL"); b.width = 0.085 * s; b.segments = 5; K.subsurf(o, 3); K.displace(o, 0.075, 0.42, detail=2)
        c = K.ico(0.26 * s, (0, 0, 0), core, 3, g); c.scale = (0.95, 0.95, 1.05)
        pos = []
        for _ in range(130):                                                # fine needles of air that point outwards
            v = np.array([rnd.gauss(0, 1) for _ in range(3)]); v /= np.linalg.norm(v); pos.append((v * rnd.uniform(0.10, 0.255) * s, v))
        P = [p for p, _ in pos]; rt = [(0, math.acos(max(-1, min(1, v[2]))), math.atan2(v[1], v[0])) for _, v in pos]
        sc = [(q, q, q * rnd.uniform(1.0, 5.0)) for q in (rnd.uniform(0.0025, 0.0065) * s for _ in pos)]
        swarm(pat, places(P, sc, rt), bub, 180, g)
        for _ in range(2):                                                  # inner cracks
            n = 14; k = [(rnd.uniform(0.6, 1), i / n * TAU) for i in range(n)]; R = 0.17 * s
            ds = K.mesh_obj("crack", [(0, 0, 0)] + [(R * q * math.cos(t), R * q * math.sin(t), 0.03 * s * math.sin(3 * t)) for q, t in k], [(0, i + 1, (i + 1) % n + 1) for i in range(n)], crack, 180, parent=g,
                            loc=tuple(rnd.uniform(-0.1, 0.1) * s for _ in range(3)), rot=(rnd.uniform(0, 3), rnd.uniform(0, 3), 0))
            K.subsurf(ds, 2)
        return g
    cube((-0.40, 0.02, 0.325), (0, 0, 24), 1.0); cube((0.33, -0.12, 0.325), (0, 0, -31), 1.0); cube((0.02, 0.50, 0.32), (0, 0, 8), 0.98); cube((0.02, 0.06, 0.915), (4, -5, 52), 0.97); cube((0.80, -0.48, 0.255), (90, 0, 12), 0.80)
    # meltwater: a flat puddle with a rounded edge, and drops
    w = film_water("melt"); bumpy(w, noise(w, 6.0, 2, 0.5), 0.12, 0.02)
    n = 220; pts = []
    for i in range(n):
        a = TAU * i / n; r = 0.86 + 0.13 * math.sin(2 * a + 0.8) + 0.08 * math.sin(3 * a + 2) + 0.045 * math.sin(7 * a) + 0.02 * math.sin(13 * a + 1); pts.append((r * math.cos(a) * 1.08 + 0.06, r * math.sin(a) * 0.80 - 0.02))
    K.extrude(pts, 0.016, w, 0.0078, (0, 0, 0.008), seg=5, smooth=180)
    for _ in range(26):
        a = rnd.uniform(0, TAU); r = rnd.uniform(1.02, 1.28); s = rnd.choice((0.016, 0.024, 0.034, 0.05)); o = K.sphere(s, (r * math.cos(a) * 1.08, r * math.sin(a) * 0.85 - 0.05, 0.002), w, (rnd.uniform(0.9, 1.3), 1, 0.34), seg=32)


# ================================================================== fire
@prop("fire", loop=True, frames=96, ground=False, blend="add", tags="flames with sparks on burning logs", fit=0.0, samples=32, cam=dict(height=1.0),
      studio=dict(light=0.0, world_power=0.02))
def fire():
    """Camp fire: burning logs and embers are models; the flames are a real fluid simulation (tex_power.py fire), a sheet of 96 pictures shown one
    after the other. Several copies at different moments are drawn out into pointed tongues, torn by rising noise and added up as light."""
    K.camera(dist=9, height=1.75, look=(0, 0, 0.92), lens=100); c = bpy.context.scene.camera.data; c.type = "ORTHO"; c.ortho_scale = 2.1
    s = bpy.context.scene; s.view_settings.view_transform = "Standard"; s.view_settings.look = "None"; s.cycles.use_denoising = False
    img = D.images.load(TEX + "fire.jpg"); sets = []

    def flames(y, layers, seed, gain):
        m = D.materials.new("fire"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); x, _, z = coords(m)
        out, em, tr, ad = _new(m, "ShaderNodeOutputMaterial"), _new(m, "ShaderNodeEmission", Strength=1.0), _new(m, "ShaderNodeBsdfTransparent"), _new(m, "ShaderNodeAddShader")
        sway, t1 = rising_noise(m, (x + seed, x * 0.0 + seed, z), 1.7, 4.0, 2, 0.5, 1.0); tear, t2 = rising_noise(m, (x + seed, x * 0.0 + 3 + seed, z), 7.5, 7.0, 4, 0.55, 0.24, 0.35)
        sets.extend((t1, t2)); total = [None, None, None]
        for ph, mir, x0, z0, W, H, g in layers:
            v = (z - z0) / H; xs = x - x0 - (sway - 0.5) * 0.55 * z.max(0.0) ** 1.2 + v * x0 * 0.55                # leans in towards the middle, bends as it rises
            u = xs * mir / (V_(m, (1.0 - v * 0.42).s) * W) + 0.5
            inside = u.smooth(0.0, 0.04) * u.smooth(0.96, 1.0, 1.0, 0.0) * v.smooth(0.0, 0.05) * v.smooth(0.92, 0.99, 1.0, 0.0)
            cb, off, t = _new(m, "ShaderNodeCombineXYZ"), _new(m, "ShaderNodeVectorMath"), _new(m, "ShaderNodeTexImage"); t.image = img; t.interpolation = "Cubic"
            _wire(m, (u * (0.99 / 12)).s, cb.inputs[0]); _wire(m, (v * (0.90 / 8) + 0.09 / 8).s, cb.inputs[1]); _wire(m, cb.outputs[0], off.inputs[0]); _wire(m, off.outputs[0], t.inputs[0])

            def at(q, off=off, ph=ph):
                i = (int(round(q * 96)) + ph) % 96; off.inputs[1].default_value = (i % 12 / 12 + 0.0004, 1 - (i // 12 + 1) / 8 + 0.0006, 0)
            sets.append(at); sp = _new(m, "ShaderNodeSeparateColor"); _wire(m, t.outputs[0], sp.inputs[0])
            for i in range(3):                                              # picture value back to an amount of light, so that layers add up like light
                q = (1.0 - V_(m, sp.outputs[i]).min(0.985)).op("LOGARITHM", math.e) * (-g) * inside; total[i] = q if total[i] is None else total[i] + q
        keep = ((tear - 0.5) * 3.4 + 1.30 - z * 0.55).smooth(0.0, 0.85); low = (z + (tear - 0.5) * 0.35).smooth(0.02, 0.26)
        cc = _new(m, "ShaderNodeCombineColor")
        for i, k in enumerate((1.0, 0.92, 0.80)):
            e = total[i] * keep * low * (gain * k); _wire(m, (1.0 - (e * -1.0).op("EXPONENT")).s, cc.inputs[i])
        _wire(m, cc.outputs[0], em.inputs[0]); _wire(m, em.outputs[0], ad.inputs[0]); _wire(m, tr.outputs[0], ad.inputs[1]); _wire(m, ad.outputs[0], out.inputs["Surface"])
        o = K.mesh_obj("flames", [(-1.05, 0, 0), (1.05, 0, 0), (1.05, 0, 2.1), (-1.05, 0, 2.1)], [(0, 1, 2, 3)], m, 0, loc=(0, y, 0))
        o.visible_diffuse = o.visible_glossy = o.visible_shadow = False
    flames(0.10, [(0, 1, 0.02, 0.02, 1.30, 2.10, 0.75), (37, -1, -0.22, 0.0, 1.05, 1.75, 0.60), (61, 1, 0.24, 0.0, 1.00, 1.60, 0.60)], 0.0, 1.0)
    flames(-0.30, [(20, -1, -0.16, 0.06, 0.70, 1.05, 0.5), (78, 1, 0.20, 0.05, 0.66, 0.90, 0.5)], 5.3, 0.8)
    # logs, burnt black with glowing cracks and grey ash
    char = K.mat("char", (0.030, 0.024, 0.020), 0, 0.85); x, y, z = coords(char); v = _new(char, "ShaderNodeTexVoronoi", Scale=1.0); v.feature = "DISTANCE_TO_EDGE"
    tc, mp = _new(char, "ShaderNodeTexCoord"), _new(char, "ShaderNodeMapping"); mp.inputs["Scale"].default_value = (25, 25, 10); _wire(char, tc.outputs["Object"], mp.inputs[0]); _wire(char, mp.outputs[0], v.inputs["Vector"])
    n = V_(char, noise(char, 5.0, 4, 0.6)); d = V_(char, v.outputs["Distance"]); gp, sx = _new(char, "ShaderNodeNewGeometry"), _new(char, "ShaderNodeSeparateXYZ"); _wire(char, gp.outputs["Position"], sx.inputs[0]); wx, wy, wz = [V_(char, sx.outputs[i]) for i in range(3)]
    hot = (((wx * 1.25) ** 2.0 + (wy + 0.12) ** 2.0) ** 0.5 + (n - 0.5) * 0.9).smooth(0.10, 0.50, 1.0, 0.0)              # burning through in the middle, only charred at the ends
    glow_ = d.smooth(0.0, 0.075, 1.0, 0.0) * hot * (V_(char, noise(char, 9.0, 2, 0.5)) - 0.36).max(0.0) * 3.2 + (n - 0.50).max(0.0) * hot * 1.6; _wire(char, ramp(char, glow_.s, [(0.0, (0.35, 0.015, 0.0)), (0.35, (0.95, 0.11, 0.008)), (1.0, (1.0, 0.42, 0.07))]), _bsdf(char).inputs["Emission Color"])
    pulse = _new(char, "ShaderNodeValue"); _wire(char, (glow_ * V_(char, pulse.outputs[0])).s, _bsdf(char).inputs["Emission Strength"])
    _wire(char, ramp(char, noise(char, 7, 4, 0.6), [(0.48, (0.024, 0.019, 0.016)), (0.75, (0.20, 0.18, 0.16))]), _bsdf(char).inputs["Base Color"]); bumpy(char, d.smooth(0.0, 0.22).s, 0.9, 0.035)
    for a_, b_, r_ in (((-0.70, -0.30, 0.075), (0.28, 0.06, 0.20), 0.074), ((0.68, -0.36, 0.072), (-0.20, 0.10, 0.24), 0.068), ((-0.36, -0.52, 0.058), (0.30, -0.40, 0.062), 0.052), ((-0.50, 0.25, 0.10), (0.25, -0.12, 0.33), 0.066), ((0.52, 0.22, 0.09), (0.0, -0.05, 0.36), 0.060)):
        a_, b_ = Vector(a_), Vector(b_); L = (b_ - a_).length; pr = [(0, -L / 2)] + [(r_ * (0.90 + 0.10 * math.sin(5 * t + a_.x * 9)), L * (t - 0.5)) for t in np.linspace(0, 1, 26)] + [(0, L / 2)]
        o = K.lathe(pr, tuple((a_ + b_) / 2), char, 64, smooth=60); o.rotation_euler = (b_ - a_).to_track_quat("Z", "Y").to_euler(); K.subsurf(o, 1); K.displace(o, 0.030, 0.07)
    rg = np.random.default_rng(8); N = 420; a = rg.uniform(0, TAU, N); q = rg.uniform(0, 1, N) ** 0.6; pos = np.stack([0.56 * q * np.cos(a), -0.06 + 0.42 * q * np.sin(a), 0.055 * (1 - q) + rg.uniform(0, 0.02, N)], 1)
    em = K.mat("ember", (0.035, 0.028, 0.024), 0, 0.9); n = V_(em, noise(em, 6.5, 4, 0.65)); h = (n - 0.42).max(0.0) * 5.0; p2 = _new(em, "ShaderNodeValue")
    _wire(em, ramp(em, h.s, [(0.0, (0.35, 0.012, 0.0)), (0.5, (1.0, 0.13, 0.008)), (1.0, (1.0, 0.46, 0.08))]), _bsdf(em).inputs["Emission Color"]); _wire(em, (h * V_(em, p2.outputs[0])).s, _bsdf(em).inputs["Emission Strength"])
    swarm(mesh_data(K.ico(1.0, sub=1)), places(pos, rg.uniform(0.010, 0.040, (N, 1)) * rg.uniform(0.6, 1.3, (N, 3)), rg.uniform(0, 6, (N, 3))), em, 25)
    halo((0, -0.1, -0.02), 1.02, 1.05, 0.0, (1.0, 0.24, 0.035), 0.13, flat=True)                                       # light on the ground around it
    L_ = [K.point((x_, y_, z_), 1.0, (1.0, 0.34, 0.07), 0.12) for x_, y_, z_ in ((0, -0.12, 0.55), (-0.25, -0.55, 0.40), (0.30, -0.50, 0.45))]

    def anim(u):
        for f in sets:
            f(u)
        w = TAU * u; k = 1 + 0.13 * math.sin(3 * w) + 0.09 * math.sin(7 * w + 1) + 0.06 * math.sin(13 * w + 2)
        pulse.outputs[0].default_value = 1.5 * k; p2.outputs[0].default_value = 1.1 * k
        for l_, e in zip(L_, (9.0, 2.2, 2.2)):
            l_.data.energy = e * k
    return anim


# ================================================================== camera
def knurl(r, w, y, m, teeth=90, depth=0.010, parent=None, duty=0.55, axis="Y"):
    """Ribbed ring (zoom ring, dial) around the y or z axis, w wide."""
    pts = []
    for k in range(teeth):
        a = TAU * k / teeth; s = TAU / teeth
        for u, q in ((0, r - depth), (0.5 - duty / 2, r - depth), (0.5 - duty / 2 + 0.10, r), (0.5 + duty / 2 - 0.10, r), (0.5 + duty / 2, r - depth)):
            pts.append((q * math.cos(a + u * s), q * math.sin(a + u * s)))
    o = K.extrude(pts, w, m, depth * 0.25, seg=2, parent=parent, smooth=25)
    if axis == "Y":
        o.rotation_euler = (PI / 2, 0, 0); o.location = (0, y, 0)
    else:
        o.location = y
    return o


@prop("camera", swing=20, yaw=-27, tags="mirrorless camera with zoom lens", cam=dict(height=2.0, look=(0, 0, 0.6)), fit=0.90)
def camera():
    mag = K.mat("magnesium", (0.050, 0.052, 0.057), 0.35, 0.40, coat=0.25, coat_rough=0.3, bump=(420, 0.10), wear=0.06)
    silver = K.mat("camsilver", (0.52, 0.525, 0.535), 1, 0.36, bump=(380, 0.06), wear=0.05)
    lea = K.mat("leather", (0.030, 0.030, 0.033), 0, 0.52, spec=0.55); v = _new(lea, "ShaderNodeTexVoronoi", Scale=64.0); tc = _new(lea, "ShaderNodeTexCoord")
    _wire(lea, tc.outputs["Object"], v.inputs["Vector"]); bumpy(lea, remap(lea, v.outputs["Distance"], 0.0, 0.7, 1.0, 0.0), 0.55, 0.010)
    rub, dk, st = K.mat("lensrubber", (0.026, 0.026, 0.028), 0, 0.55, wear=0.06), K.black_plastic(), K.steel(); D2 = 0.40
    # body: silver base, leather middle, silver top with the finder hump
    K.extrude(K.rrect_pts(1.50, D2, 0.13), 0.075, silver, 0.012, (0, 0, 0.0375)); K.extrude(K.rrect_pts(1.485, D2 - 0.012, 0.125), 0.56, lea, 0.004, (0, 0, 0.35))
    K.extrude(K.rrect_pts(1.50, D2, 0.13), 0.155, silver, 0.022, (0, 0, 0.705)); K.extrude(K.rrect_pts(1.503, D2 + 0.003, 0.13), 0.006, dk, 0.001, (0, 0, 0.628))
    hump = [(-0.30, 0.0), (-0.215, 0.165), (-0.185, 0.19), (0.185, 0.19), (0.215, 0.165), (0.30, 0.0)]
    front([(x + 0.05, z + 0.775) for x, z in hump], D2 - 0.02, silver, 0.020); front([(x * 0.80 + 0.05, z * 0.78 + 0.79) for x, z in hump], D2 + 0.012, mag, 0.012)
    K.box(0.20, 0.17, 0.012, (0.05, 0.02, 0.970), st, 0.003, 2); K.box(0.145, 0.15, 0.010, (0.05, 0.015, 0.978), dk, 0.002, 1)
    for s in (-1, 1):
        K.box(0.022, 0.17, 0.018, (0.05 + s * 0.089, 0.02, 0.986), st, 0.003, 2); K.box(0.036, 0.17, 0.007, (0.05 + s * 0.080, 0.02, 0.997), st, 0.002, 1)
    for i in range(4):
        K.cyl(0.007, 0.004, (0.02 + 0.02 * i, 0.03, 0.985), K.gold(), "Z", 0.001, 16)
    # grip on the viewer's left, with the shutter button and dials
    secs = []
    for z, d, w in ((0.075, 0.085, 0.27), (0.20, 0.135, 0.285), (0.40, 0.150, 0.29), (0.55, 0.140, 0.285), (0.64, 0.115, 0.275)):
        a = [(-0.735 + w * (0.5 - 0.5 * math.cos(q)) * 1.0, -D2 / 2 + 0.02 - d * max(0, math.sin(q)) ** 0.62, z) for q in np.linspace(0, PI, 22)]
        secs.append(a + [(-0.735 + w, -0.10, z), (-0.735, -0.10, z)])
    K.loft(secs, lea, smooth=50)
    K.cyl(0.066, 0.020, (-0.585, -0.115, 0.790), silver, "Z", 0.005, 64); K.cyl(0.044, 0.030, (-0.585, -0.115, 0.803), K.chrome(), "Z", 0.010, 64); knurl(0.075, 0.040, (-0.585, -0.115, 0.792), mag, 44, 0.006, axis="Z")
    knurl(0.100, 0.075, (-0.425, 0.055, 0.820), silver, 56, 0.007, axis="Z"); K.cyl(0.088, 0.010, (-0.425, 0.055, 0.861), mag, "Z", 0.004, 64)
    knurl(0.078, 0.055, (-0.640, 0.075, 0.810), silver, 46, 0.006, axis="Z"); K.cyl(0.066, 0.008, (-0.640, 0.075, 0.840), mag, "Z", 0.003, 64)
    knurl(0.105, 0.070, (0.545, 0.02, 0.817), silver, 56, 0.007, axis="Z"); K.cyl(0.092, 0.010, (0.545, 0.02, 0.856), mag, "Z", 0.004, 64)
    for (cx, cy, cz), r, n in (((-0.425, 0.055, 0.8665), 0.070, 12), ((0.545, 0.02, 0.8615), 0.074, 9)):
        for k in range(n):
            a = TAU * k / n; K.box(0.016, 0.0045, 0.001, (cx + r * math.cos(a), cy + r * math.sin(a), cz), K.mat("mark", (0.8, 0.8, 0.78), 0, 0.5) if k else K.mat("markr", (0.7, 0.08, 0.04), 0, 0.5), 0, rot=(0, 0, a))
    K.cyl(0.030, 0.012, (-0.30, -D2 / 2 - 0.002, 0.70), K.mat("aflamp", (0.55, 0.20, 0.05), 0, 0.12, coat=1), "Y", 0.004, 40); K.torus(0.031, 0.004, (-0.30, -D2 / 2 - 0.006, 0.70), dk, "Y", seg=48)
    K.cyl(0.034, 0.030, (0.40, -D2 / 2 - 0.012, 0.36), silver, "Y", 0.006, 48)                                     # lens release
    for s in (-1, 1):                                                        # strap lugs
        K.cyl(0.018, 0.03, (s * 0.755, 0.02, 0.70), st, "X", 0.004, 24); K.torus(0.030, 0.005, (s * 0.780, 0.02, 0.675), st, "Y", seg=40)
    # lens
    L = K.empty((0.05, -D2 / 2, 0.415)); mx = lambda pr, m, sm=30: K.lathe([(r, -y) for r, y in pr], m=m, axis="Y", parent=L, seg=160, smooth=sm)   # noqa: E731
    for o in [mx([(0.345, 0.0), (0.345, 0.028), (0.335, 0.036), (0.30, 0.036)], K.chrome())]:
        pass
    body = [(0.30, 0.036), (0.318, 0.040), (0.322, 0.12), (0.322, 0.135), (0.350, 0.165), (0.352, 0.170), (0.352, 0.36), (0.349, 0.364), (0.349, 0.372), (0.356, 0.376), (0.356, 0.40), (0.372, 0.415), (0.374, 0.58), (0.374, 0.655), (0.384, 0.668), (0.384, 0.70),
            (0.378, 0.708), (0.358, 0.708), (0.352, 0.700)]
    mx(body, mag, 25); knurl(0.366, 0.155, -0.265, rub, 72, 0.010, L); knurl(0.386, 0.110, -0.515, rub, 110, 0.008, L, 0.5)
    mx([(0.3535, 0.385), (0.3575, 0.385), (0.3575, 0.391), (0.3535, 0.391)], K.mat("redring", (0.55, 0.03, 0.02), 0, 0.3))
    for k, a in enumerate((-60, -48, -34, -18, 0, 20)):                       # focal length marks, on top of the barrel
        a = math.radians(a + 100); K.box(0.004, 0.022, 0.002, (0.3535 * math.cos(a), -0.352, 0.3535 * math.sin(a)), K.mat("mark", (0.8, 0.8, 0.78), 0, 0.5), 0, rot=(0, PI / 2 - a, 0), parent=L)
    rg = K.image_mat("lensring", TEX + "lens.png", 0.42); n = 160; v, uv, f = [], [], []
    for j, (r, y) in enumerate(((0.352, 0.700), (0.288, 0.676))):
        for i in range(n):
            a = TAU * i / n; v.append((r * math.cos(a), -y, r * math.sin(a))); uv.append((0.5 + 0.5 * r / 0.368 * math.cos(a), 0.5 + 0.5 * r / 0.368 * math.sin(a)))
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]; fast(v, f, rg, 180, L, uv=uv)
    blk = K.mat("baffle", (0.008, 0.008, 0.009), 0, 0.55)
    prof = [(0.288, 0.676)]
    for i in range(8):
        prof += [(0.286 - 0.016 * i, 0.665 - 0.030 * i), (0.276 - 0.016 * i, 0.660 - 0.030 * i)]
    mx(prof + [(0.12, 0.40), (0, 0.40)], blk, 10)

    def element(R0, y, bulge, tint, thick, name):                             # coated glass: dark body, coloured reflections
        m = K.mat(name, tint, 0, 0.015, coat=0.0, spec=1.0, alpha=1.0); b = _bsdf(m)
        if "Thin Film Thickness" in b.inputs:
            b.inputs["Thin Film Thickness"].default_value = thick; b.inputs["Thin Film IOR"].default_value = 1.9
        return mx([(R0 * math.sin(q), y + bulge * math.cos(q) / 1.0) for q in np.linspace(PI / 2, 0, 24)], m, 180)
    mx([(0.250, 0.575), (0.232, 0.582), (0.228, 0.570)], K.mat("ringin", (0.10, 0.10, 0.11), 1, 0.3)); element(0.230, 0.515, 0.115, (0.006, 0.004, 0.014), 430, "el2")
    pupil = clear("innerglass", (0.55, 0.60, 0.95), 1.5, shade=0.02)
    for r_, y_, bl, col in ((0.150, 0.6235, 0.0, (0.020, 0.010, 0.060)), (0.085, 0.632, 0.0, (0.003, 0.003, 0.006))):    # darker pupil seen inside the glass
        a = 0.515 + 0.115; mx([(r_ * math.sin(q), 0.5165 + 0.115 * math.sqrt(max(0, 1 - (r_ * math.sin(q) / 0.230) ** 2)) + (0.0004 if r_ < 0.1 else 0)) for q in np.linspace(PI / 2, 0, 14)], K.mat(f"pupil{r_}", col, 0, 0.02, coat=1.0, coat_rough=0.0), 180)
    q = K.torus(0.284, 0.004, (0, -0.668, 0), K.mat("ringin", (0.10, 0.10, 0.11), 1, 0.3), "Y", L)
    a_ = K.area("lensglow", (-1.3, -4.2, 2.6), (0, 0, 0.5), 1.0, 40, (0.85, 0.92, 1.0))


# ================================================================== printer
@prop("printer", swing=20, yaw=-28, tags="office colour printer with a printed page coming out", cam=dict(height=3.1, look=(0, 0, 0.6)), fit=0.90)
def printer():
    wh = K.mat("prwhite", (0.70, 0.705, 0.71), 0, 0.38, coat=0.12, wear=0.05, bump=(300, 0.04)); gr = K.mat("prgrey", (0.060, 0.063, 0.070), 0, 0.42, bump=(320, 0.08), wear=0.06); dk = K.mat("prdark", (0.012, 0.012, 0.014), 0, 0.6)
    gl = K.mat("prgloss", (0.018, 0.019, 0.022), 0, 0.12, coat=1.0); W, D3 = 1.60, 1.08
    pap = K.mat("paper", (0.80, 0.80, 0.785), 0, 0.75)
    # base with the paper cassette
    K.extrude(K.rrect_pts(W, D3, 0.10), 0.30, wh, 0.018, (0, 0, 0.17)); K.extrude(K.rrect_pts(W - 0.06, D3 - 0.06, 0.08), 0.05, gr, 0.004, (0, 0, 0.02))
    K.rbox(W - 0.16, 0.05, 0.225, 0.030, (0, -D3 / 2 - 0.004, 0.170), wh, 0.010, axis="Y"); K.rbox(0.44, 0.03, 0.060, 0.028, (0, -D3 / 2 - 0.022, 0.215), dk, 0.004, axis="Y")
    K.box(0.44, 0.04, 0.012, (0, -D3 / 2 - 0.026, 0.250), wh, 0.004, 2); K.box(W - 0.13, 0.03, 0.006, (0, -D3 / 2 + 0.01, 0.288), dk, 0.001, 1)
    for i in range(6):                                                      # paper level marks
        K.box(0.022, 0.004, 0.005, (0.62, -D3 / 2 - 0.029, 0.12 + 0.014 * i), gr, 0.001, 1)
    # middle: output bay cut into the body
    bay = K.extrude(K.rrect_pts(W, D3, 0.10), 0.40, wh, 0.016, (0, 0, 0.525)); bay.modifiers.clear()
    K.cut(bay, K.box(1.12, 1.10, 0.215, (-0.06, -0.30, 0.545), None, 0.0)); K._finish(bay, wh, 35, 0.010, 3)
    K.box(1.13, 0.02, 0.23, (-0.06, 0.245, 0.545), dk, 0.002, 1); K.box(1.115, 0.77, 0.010, (-0.06, -0.14, 0.442), gr, 0.003, 1)
    K.box(1.115, 0.77, 0.008, (-0.06, -0.14, 0.649), dk, 0.002, 1)
    for s in (-1, 1):
        K.box(0.008, 0.77, 0.205, (-0.06 + s * 0.556, -0.14, 0.545), dk, 0.002, 1)
    for i in range(3):
        K.cyl(0.024, 0.09, (-0.36 + 0.30 * i, 0.205, 0.500), K.rubber(), "X", 0.006, 40)
    K.cyl(0.012, 1.05, (-0.06, 0.205, 0.500), K.steel(), "X", 0.002, 24)
    # tray with the finished pages
    K.box(0.86, 0.50, 0.016, (-0.06, -0.62, 0.436), gr, 0.006, 3, rot=(math.radians(-4), 0, 0)); K.box(0.30, 0.018, 0.060, (-0.06, -0.865, 0.470), gr, 0.006, 3, rot=(math.radians(-14), 0, 0))

    def sheet(dy, dz, turn, mat_):
        n = 26; PW, PL = 0.80, 1.13; v, uv = [], []
        for j in range(n + 1):
            t = j / n; y = 0.24 - PL * t + dy; z = 0.505 + dz - 0.050 * t + 0.030 * math.sin(PI * min(1, t * 1.15)) - 0.03 * max(0, t - 0.75) * 2
            for i in range(9):
                s = i / 8; v.append((-0.06 + (s - 0.5) * PW, y, z + 0.010 * (2 * s - 1) ** 2 * (0.4 + t))); uv.append((s, 1 - t) if False else (s, t))
        f = [(j * 9 + i, j * 9 + i + 1, (j + 1) * 9 + i + 1, (j + 1) * 9 + i) for j in range(n) for i in range(8)]
        o = fast(v, f, mat_, 180, uv=[(a, 1 - b) for a, b in uv]); o.rotation_euler = (0, 0, turn); return o
    pg = K.image_mat("page", TEX + "page.png", 0.62)
    for i in range(4):
        sheet(0.02 - 0.012 * i, -0.020 + 0.0035 * i, math.radians((-0.6, 0.5, -0.2, 0.3)[i]), pap)
    sheet(-0.05, 0.0, 0, pg)
    # scanner lid with document feeder, tilted control panel
    K.extrude(K.rrect_pts(W, D3, 0.10), 0.030, gr, 0.004, (0, 0, 0.738)); K.extrude(K.rrect_pts(W + 0.010, D3 + 0.006, 0.105), 0.085, wh, 0.026, (0, 0, 0.797))
    K.rbox(1.18, 0.62, 0.135, 0.07, (-0.12, 0.16, 0.895), wh, 0.030); K.box(1.00, 0.36, 0.014, (-0.12, 0.02, 0.968), gr, 0.005, 3, rot=(math.radians(9), 0, 0))
    K.box(1.02, 0.012, 0.030, (-0.12, -0.150, 0.890), dk, 0.004, 2)
    for i in range(3):
        o = K.box(0.76, 0.60, 0.0022, (-0.12, 0.23, 1.000 + 0.004 * i), pap, 0, rot=(math.radians(14), 0, math.radians((0.4, -0.5, 0.2)[i])))
    for s in (-1, 1):
        K.box(0.014, 0.18, 0.05, (-0.12 + s * 0.395, 0.06, 1.000), gr, 0.004, 2, rot=(math.radians(11), 0, 0))
    p = K.empty((0.46, -D3 / 2 - 0.02, 0.700)); p.rotation_euler = (math.radians(-28), 0, 0)
    K.rbox(0.62, 0.045, 0.235, 0.030, (0, 0, 0), gl, 0.010, parent=p, axis="Y"); K.quad(0.336, 0.190, (-0.105, -0.0245, 0), picture("panel", 0.2, 1.3), parent=p)
    for i, col in enumerate(((0.10, 0.55, 0.20), (0.75, 0.42, 0.05), (0.70, 0.08, 0.05))):
        z = 0.062 - 0.062 * i; K.cyl(0.021, 0.012, (0.195, -0.026, z), K.mat(f"btn{i}", col, 0, 0.35, emis=col, power=0.5), "Y", 0.004, 40, parent=p)
    K.box(0.030, 0.004, 0.005, (0.258, -0.024, 0.075), K.glow("prled", (0.1, 0.9, 0.35), 5), 0.001, 1, parent=p)
    K.box(0.012, 0.012, 0.05, (0.74, -D3 / 2 - 0.004, 0.60), dk, 0.002, 1)                                       # USB slot
    for i in range(12):                                                     # vents on the side
        K.box(0.006, 0.20, 0.010, (W / 2 + 0.0, 0.20, 0.42 + 0.021 * i), dk, 0.002, 1)
    K.box(0.006, 0.55, 0.006, (W / 2, -0.10, 0.345), dk, 0.001, 1)


# ================================================================== road and soil blocks
def stones(points, sizes, mats, seed=0, sub=2, rough=0.30, flat=(0.65, 1.0)):
    """Broken stones or gravel at the given points, in a few shapes and colours."""
    rng = np.random.default_rng(seed); points = np.asarray(points); sizes = np.asarray(sizes); pats = []
    for k in range(5):
        v, f = mesh_data(K.ico(1.0, sub=sub)); n = np.zeros(len(v))
        for _ in range(9):                                                  # cut flat facets like crushed stone
            d = _unit(rng.standard_normal(3)); c = rng.uniform(0.52, 0.85); h = v @ d; v = v - np.maximum(h - c, 0)[:, None] * d
        pats.append((v * (1 + rough * 0.1 * rng.standard_normal((len(v), 1))), f))
    g = rng.integers(0, 5, len(points)); mm = rng.integers(0, len(mats), len(points))
    for k in range(5):
        for j, m in enumerate(mats):
            q = (g == k) & (mm == j)
            if q.any():
                s = sizes[q][:, None] * rng.uniform(flat[0], flat[1], (q.sum(), 3)); swarm(pats[k], places(points[q], s, rng.uniform(0, TAU, (q.sum(), 3))), m, 38)


def rock(name, a, b, scale=14):
    return mottled(name, [(0.32, a), (0.68, b)], scale, 0.82, 0.35, 60)


@prop("road", swing=18, yaw=-32, tags="piece of road cut out: asphalt with markings, binder, gravel, soil", cam=dict(height=3.9, look=(0, 0, 0.4)), fit=0.92)
def road():
    rng = np.random.default_rng(4); L, D4 = 2.2, 1.45
    lay = [("soil", 0.0, 0.26, 1.10, None), ("base", 0.26, 0.50, 0.90, None), ("binder", 0.50, 0.62, 0.70, None), ("top", 0.62, 0.72, 0.50, None)]
    asp = mottled("asphalt", [(0.36, (0.030, 0.031, 0.034)), (0.60, (0.062, 0.063, 0.067)), (0.70, (0.17, 0.17, 0.165))], 75, 0.80, 0.75, 95, detail=3)
    bind = mottled("bindermat", [(0.36, (0.016, 0.016, 0.018)), (0.56, (0.040, 0.040, 0.042)), (0.70, (0.15, 0.145, 0.135))], 38, 0.75, 0.9, 50, detail=3)
    sand = mottled("fines", [(0.35, (0.20, 0.185, 0.16)), (0.65, (0.33, 0.31, 0.275))], 26, 0.92, 0.6, 90); soil = mottled("subsoil", [(0.30, (0.13, 0.070, 0.036)), (0.52, (0.21, 0.120, 0.062)), (0.72, (0.29, 0.18, 0.10))], 9, 0.95, 0.9, 38)
    x0 = -L / 2
    for (name, z0, z1, x1, _), m in zip(lay, (soil, sand, bind, asp)):
        o = K.box(x1 - x0, D4, z1 - z0, ((x0 + x1) / 2, 0, (z0 + z1) / 2), m, 0.012, 3); bpy.context.view_layer.update()
    # stones in the open faces and on the steps
    def face(n, z0, z1, x1, inset):
        t = rng.random(n); y = np.where(t < 0.56, -D4 / 2 + inset, rng.uniform(-D4 / 2, D4 / 2, n)); x = np.where(t < 0.56, rng.uniform(x0, x1, n), x1 - inset); return np.stack([x, y, rng.uniform(z0, z1, n)], 1)
    gre = [rock("st1", (0.20, 0.20, 0.205), (0.36, 0.36, 0.36)), rock("st2", (0.27, 0.25, 0.225), (0.45, 0.42, 0.385)), rock("st3", (0.13, 0.135, 0.145), (0.26, 0.265, 0.275))]
    p = face(1500, 0.275, 0.488, 0.90, 0.004); stones(p, rng.uniform(0.016, 0.044, len(p)), gre, 1)
    n = 520; p = np.stack([rng.uniform(0.715, 0.885, n), rng.uniform(-D4 / 2 + 0.015, D4 / 2 - 0.015, n), np.full(n, 0.500)], 1); stones(p, rng.uniform(0.016, 0.040, n), gre, 2)
    dkst = [rock("bs1", (0.050, 0.050, 0.053), (0.15, 0.15, 0.15), 30), rock("bs2", (0.10, 0.098, 0.092), (0.23, 0.225, 0.21), 30)]
    p = face(1500, 0.508, 0.613, 0.70, 0.001); stones(p, rng.uniform(0.007, 0.018, len(p)), dkst, 3, 1)
    n = 900; p = np.stack([rng.uniform(0.505, 0.695, n), rng.uniform(-D4 / 2 + 0.008, D4 / 2 - 0.008, n), np.full(n, 0.618)], 1); stones(p, rng.uniform(0.007, 0.017, n), dkst, 4, 1)
    p = face(2200, 0.625, 0.715, 0.50, 0.000); stones(p, rng.uniform(0.004, 0.010, len(p)), dkst, 5, 1)
    n = 5200; p = np.stack([rng.uniform(x0 + .006, 0.495, n), rng.uniform(-D4 / 2 + .006, D4 / 2 - .006, n), np.full(n, 0.7165)], 1); stones(p, rng.uniform(0.004, 0.0085, n), [asp, dkst[0]], 6, 1, flat=(0.5, 0.9))
    brn = [rock("cl1", (0.15, 0.085, 0.045), (0.27, 0.17, 0.095)), rock("cl2", (0.24, 0.20, 0.155), (0.38, 0.33, 0.27))]
    p = face(420, 0.02, 0.24, 1.10, 0.004); stones(p, rng.uniform(0.008, 0.034, len(p)) * rng.uniform(0.4, 1, len(p)), brn, 7)
    n = 330; p = np.stack([rng.uniform(0.905, 1.09, n), rng.uniform(-D4 / 2 + .02, D4 / 2 - .02, n), np.full(n, 0.260)], 1); stones(p, rng.uniform(0.006, 0.026, n), brn, 8)
    # thermoplastic markings, worn so the asphalt shows through
    for nm, col, rects in (("markwhite", (0.74, 0.74, 0.70), [(-1.085, 0.485, -0.625, -0.555)] + [(a, b, -0.035, 0.035) for a, b in ((-1.085, -0.72), (-0.34, 0.20))]), ("markyellow", (0.78, 0.46, 0.035), [(-1.085, 0.485, 0.555, 0.625)])):
        m = K.mat(nm, col, 0, 0.55); f = noise(m, 58, 5, 0.75); big = noise(m, 5, 3, 0.6)
        _wire(m, (V_(m, f) * 0.72 + V_(m, big) * 0.35).smooth(0.40, 0.45).s, _bsdf(m).inputs["Alpha"]); bumpy(m, noise(m, 90, 4, 0.7), 0.5)
        for a, b, c, d in rects:
            n = 2; K.box(b - a, d - c, 0.004, ((a + b) / 2, (c + d) / 2, 0.7255), m, 0.001, 1)


@prop("ground", swing=20, yaw=-30, tags="block of earth cut out: grass, topsoil with roots, subsoil with stones, rock", cam=dict(height=3.3, look=(0, 0, 0.6)), fit=0.90)
def ground():
    rng = np.random.default_rng(8); rnd = random.Random(8); S, H = 1.60, 1.12
    # the block: a fine grid pushed in and out by noise, rougher further down
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0); bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=70, use_grid_fill=True); me = D.meshes.new("earth"); bm.to_mesh(me); bm.free()
    v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
    top = v[:, 2] > 0.499; bot = v[:, 2] < -0.499; nx = np.where(np.abs(v[:, 0]) > 0.499, np.sign(v[:, 0]), 0); ny = np.where(np.abs(v[:, 1]) > 0.499, np.sign(v[:, 1]), 0)
    q = np.stack([v[:, 0] * S, v[:, 1] * S, (v[:, 2] + 0.5) * H], 1)
    hill = lambda x, y: 0.030 * np.sin(2.3 * x + 1) * np.cos(2.0 * y) + 0.014 * np.sin(6 * x + 2) * np.sin(5 * y + 1)   # noqa: E731
    d = np.array([0.055 * mnoise.fractal(Vector(p * 3.1), 1.0, 2.0, 5) + 0.018 * mnoise.noise(Vector(p * 17)) + 0.007 * mnoise.noise(Vector(p * 45)) for p in q.astype(float)])
    lay = 0.018 * np.sin(q[:, 2] * 46) * (q[:, 2] < 0.27)
    sidew = (nx != 0) | (ny != 0); k = np.where(sidew & ~bot, 1.0, 0.0); d = d * k + lay * k; q[:, 0] += nx * d; q[:, 1] += ny * d; q[:, 2] += np.where(top, hill(q[:, 0], q[:, 1]), 0) + np.where(top & ~sidew, d * 0.2, 0)
    me.vertices.foreach_set("co", q.astype(np.float32).ravel()); me.update(); o = D.objects.new("earth", me); K.link(o)
    m = K.mat("earth", (0.1, 0.06, 0.03), 0, 0.95, spec=0.25); x, y, z = coords(m); w = V_(m, noise(m, 2.6, 5, 0.6)); lvl = z + (w - 0.5) * 0.16
    base = ramp(m, lvl.s, [(0.0, (0.115, 0.112, 0.108)), (0.225, (0.185, 0.175, 0.16)), (0.245, (0.29, 0.155, 0.070)), (0.50, (0.33, 0.185, 0.085)), (0.66, (0.20, 0.105, 0.048)), (0.80, (0.060, 0.033, 0.018)), (1.0, (0.032, 0.019, 0.011))])
    mix = _new(m, "ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "OVERLAY"; mix.inputs[0].default_value = 0.75; _wire(m, base, mix.inputs[6]); _wire(m, ramp(m, noise(m, 24, 8, 0.72), [(0.28, (0.18, 0.18, 0.18)), (0.72, (0.80, 0.80, 0.80))]), mix.inputs[7]); _wire(m, mix.outputs[2], _bsdf(m).inputs["Base Color"])
    bumpy(m, noise(m, 42, 8, 0.75), 0.9, 0.03); bumpy(m, noise(m, 11, 5, 0.65), 0.6, 0.05); K._finish(o, m, 180)

    def on_side(n, z0, z1, out=0.0):
        t = rng.random(n); a = rng.uniform(-S / 2 + 0.03, S / 2 - 0.03, n); z = rng.uniform(z0, z1, n); s = np.where(rng.random(n) < 0.5, -1, 1)
        p = np.where((t < 0.5)[:, None], np.stack([a, np.full(n, -S / 2 - out), z], 1), np.stack([s * (S / 2 + out), a, z], 1)); return p
    gr = [rock("rk1", (0.14, 0.13, 0.115), (0.29, 0.27, 0.24), 8), rock("rk2", (0.17, 0.135, 0.095), (0.33, 0.27, 0.20), 8), rock("rk3", (0.09, 0.088, 0.085), (0.21, 0.20, 0.19), 8)]
    p = on_side(80, 0.24, 0.72); stones(p, rng.uniform(0.018, 0.062, len(p)) * rng.uniform(0.5, 1, len(p)), gr, 1, 3); p = on_side(190, 0.08, 0.34); stones(p, rng.uniform(0.02, 0.085, len(p)), gr[1:], 2, 3)
    p = on_side(1300, 0.25, 1.05); stones(p, rng.uniform(0.004, 0.014, len(p)), [rock("cr1", (0.075, 0.042, 0.022), (0.17, 0.10, 0.05)), rock("cr2", (0.20, 0.12, 0.065), (0.32, 0.21, 0.12))], 3, 1)
    # roots
    P = []
    for i in range(210):
        f = rnd.random() < 0.5; s = rnd.choice((-1, 1)); a = rnd.uniform(-S / 2 + 0.03, S / 2 - 0.03); ln = rnd.uniform(0.12, 0.42); ph = rnd.uniform(0, 6); am = rnd.uniform(0.01, 0.035); zt = H - 0.02 - rnd.uniform(0, 0.10); dr = rnd.uniform(-0.12, 0.12); pts = []
        for t in np.linspace(0, 1, 14):
            b = a + dr * t + am * math.sin(ph + 9 * t) * t + am * 0.5 * math.sin(ph + 21 * t); e = S / 2 + 0.018 + 0.012 * math.sin(ph + 6 * t); zz = zt - ln * t; pts.append((b, -e, zz) if f else (s * e, b, zz))
        P.append(pts)
    wires(P[:150], 0.0022, K.mat("root", (0.26, 0.185, 0.105), 0, 0.8), 6); wires(P[150:], 0.0050, K.mat("root2", (0.30, 0.20, 0.115), 0, 0.85), 7)
    # grass: tens of thousands of bent blades in clumps
    n = 30000; xy = rng.uniform(-S / 2 - 0.02, S / 2 + 0.02, (n, 2)); cl = np.array([mnoise.noise(Vector((a * 4, b * 4, 1.0))) for a, b in xy]); h = np.clip(rng.gamma(6, 0.018, n) * (1.0 + 0.7 * cl), 0.035, 0.26)
    an = rng.uniform(0, TAU, n); lean = rng.uniform(0.15, 0.95, n) * h; wd = rng.uniform(0.0030, 0.0062, n); u = np.linspace(0, 1, 5); V, F, C = [], [], []
    ox = np.clip(xy, -S / 2 + 0.004, S / 2 - 0.004) - xy; bx, by = xy[:, 0] + ox[:, 0], xy[:, 1] + ox[:, 1]; bz = H + hill(bx, by) - 0.012
    V = np.empty((n, 9, 3)); sx, sy = -np.sin(an), np.cos(an)
    for i, t in enumerate(u):
        cx = bx + np.cos(an) * lean * t ** 2; cy = by + np.sin(an) * lean * t ** 2; cz = bz + h * (t - 0.32 * t ** 3 * lean / h); ww = wd * (1 - t ** 1.6)
        if i < 4:
            V[:, 2 * i] = np.stack([cx - sx * ww, cy - sy * ww, cz], 1); V[:, 2 * i + 1] = np.stack([cx + sx * ww, cy + sy * ww, cz], 1)
        else:
            V[:, 8] = np.stack([cx, cy, cz], 1)
    f0 = np.array([(0, 1, 3), (0, 3, 2), (2, 3, 5), (2, 5, 4), (4, 5, 7), (4, 7, 6), (6, 7, 8)]); F = (f0[None] + np.arange(n)[:, None, None] * 9).reshape(-1, 3)
    uv = np.stack([np.repeat(rng.random(n), 9), np.tile(np.repeat(u, 2)[:9], n)], 1); g = K.mat("grass", (0.08, 0.2, 0.03), 0, 0.48, spec=0.35); tc = _new(g, "ShaderNodeTexCoord"); sp = _new(g, "ShaderNodeSeparateXYZ"); _wire(g, tc.outputs["UV"], sp.inputs[0])
    a_, b_ = V_(g, sp.outputs[0]), V_(g, sp.outputs[1]); col = ramp(g, (a_ * 0.55 + b_ * 0.45).s, [(0.05, (0.012, 0.035, 0.006)), (0.35, (0.040, 0.110, 0.016)), (0.70, (0.105, 0.225, 0.030)), (0.97, (0.27, 0.32, 0.075))]); _wire(g, col, _bsdf(g).inputs["Base Color"])
    _bsdf(g).inputs["Subsurface Weight"].default_value = 0.0; tl = _new(g, "ShaderNodeBsdfTranslucent"); mx = _new(g, "ShaderNodeMixShader"); mx.inputs[0].default_value = 0.30; out = next(q for q in g.node_tree.nodes if q.type == "OUTPUT_MATERIAL")
    _wire(g, col, tl.inputs[0]); _wire(g, _bsdf(g).outputs[0], mx.inputs[1]); _wire(g, tl.outputs[0], mx.inputs[2]); _wire(g, mx.outputs[0], out.inputs["Surface"]); fast(V.reshape(-1, 3), F, g, 180, uv=uv)


# ================================================================== street shop
def packets(items, mat_, parent=None, pillow=0.0):
    """Printed boxes and pouches in one mesh: items = [(x, y, z of the bottom, w, d, h, picture 0-11, turn)]. All sides show the packet print."""
    V, F, UV = [], [], []; n = 6
    for x, y, z, w, d, h, t, a in items:
        u0, v1 = (t % 4) / 4, 1 - (t // 4) / 3; c, s = math.cos(a), math.sin(a)

        def add(p, u, v):
            V.append((x + p[0] * c - p[1] * s, y + p[0] * s + p[1] * c, z + p[2])); UV.append((u0 + (0.012 + 0.976 * u) / 4, v1 - 1 / 3 + (0.012 + 0.976 * v) / 3)); return len(V) - 1
        if pillow:                                                          # sealed pouch: swollen in the middle, flat at the edges
            for side_ in (-1, 1):
                g = [[add(((i / n - 0.5) * w * (1 - 0.05 * math.sin(PI * j / n)), side_ * d / 2 * (math.sin(PI * i / n) * math.sin(PI * j / n)) ** 0.55, j / n * h), i / n if side_ < 0 else 1 - i / n, j / n) for i in range(n + 1)] for j in range(n + 1)]
                for j in range(n):
                    for i in range(n):
                        q = (g[j][i], g[j][i + 1], g[j + 1][i + 1], g[j + 1][i]); F.append(q if side_ < 0 else q[::-1])
        else:
            w2, d2 = w / 2, d / 2
            for p in (((-w2, -d2, 0), (w2, -d2, 0), (w2, -d2, h), (-w2, -d2, h)), ((w2, -d2, 0), (w2, d2, 0), (w2, d2, h), (w2, -d2, h)), ((-w2, d2, 0), (-w2, -d2, 0), (-w2, -d2, h), (-w2, d2, h))):
                F.append(tuple(add(q, u, v) for q, (u, v) in zip(p, ((0, 0), (1, 0), (1, 1), (0, 1)))))
            F.append(tuple(add(q, u, v) for q, (u, v) in zip(((-w2, -d2, h), (w2, -d2, h), (w2, d2, h), (-w2, d2, h)), ((0, .02), (1, .02), (1, .12), (0, .12)))))
    return fast(V, F, mat_, 50 if pillow else 0, parent, uv=UV)


@prop("shop", swing=18, yaw=-22, tags="small Indian street grocery shop with sign, jars, hanging packets", cam=dict(dist=10, height=2.0, look=(0, 0, 0.95)), fit=0.93)
def shop():
    rnd = random.Random(12); W, D5, H = 1.90, 0.95, 1.55; yb, yf = D5 / 2, -D5 / 2
    wall = mottled("shopwall", [(0.28, (0.10, 0.27, 0.27)), (0.50, (0.17, 0.42, 0.41)), (0.75, (0.24, 0.50, 0.48))], 3.2, 0.72, 0.25, 30); inn = mottled("shopin", [(0.35, (0.42, 0.36, 0.24)), (0.65, (0.55, 0.49, 0.35))], 4, 0.8, 0.15, 30)
    con, gal, dk = concrete(), galvanised(), K.black_plastic(); wood = K.mat("shopwood", (0.24, 0.115, 0.048), 0, 0.45, coat=0.2); f = noise(wood, (1.5, 14, 14), 6, 0.7)
    _wire(wood, ramp(wood, f, [(0.3, (0.15, 0.068, 0.028)), (0.7, (0.33, 0.17, 0.075))]), _bsdf(wood).inputs["Base Color"]); pk = K.image_mat("packs", TEX + "packs.png", 0.32); foil = K.image_mat("packfoil", TEX + "packs.png", 0.22, metal=0.25, coat=0.5)
    # step, walls, back, ceiling
    K.box(W + 0.24, D5 + 0.42, 0.09, (0, -0.10, 0.045), con, 0.012, 3); K.box(W + 0.10, 0.16, 0.05, (0, yf - 0.30, 0.025), con, 0.010, 3); z0 = 0.09
    for s in (-1, 1):
        K.box(0.09, D5, H, (s * (W / 2 - 0.045), 0, z0 + H / 2), wall, 0.008, 3); K.box(0.004, D5 - 0.06, H, (s * (W / 2 - 0.093), 0.01, z0 + H / 2), inn, 0)
        K.box(0.096, D5 + 0.004, 0.22, (s * (W / 2 - 0.045), 0, z0 + 0.11), mottled("skirt", [(0.35, (0.16, 0.035, 0.025)), (0.65, (0.27, 0.065, 0.045))], 5, 0.7), 0.006, 2)
    K.box(W, 0.06, H, (0, yb - 0.03, z0 + H / 2), inn, 0.006, 2); K.box(W + 0.16, D5 + 0.20, 0.07, (0, -0.03, z0 + H + 0.035), con, 0.010, 3)
    # rolled-up shutter in its box, guide rails
    sh = K.mat("shutter", (0.36, 0.39, 0.41), 0.8, 0.42, wear=0.1); K.cyl(0.085, W - 0.20, (0, yf + 0.10, z0 + H - 0.095), sh, "X", 0.01); 
    for i in range(6):
        K.cyl(0.011, W - 0.22, (0, yf + 0.045, z0 + H - 0.17 - 0.020 * i), sh, "X", 0.002, 20)
    K.box(W - 0.22, 0.02, 0.03, (0, yf + 0.045, z0 + H - 0.30), dk, 0.003, 2)
    for s in (-1, 1):
        K.box(0.03, 0.05, H - 0.2, (s * (W / 2 - 0.105), yf + 0.045, z0 + H / 2 - 0.1), sh, 0.003, 2)
    # sign board on a steel frame
    zs = z0 + H + 0.235; K.box(W + 0.12, 0.05, 0.43, (0, yf - 0.10, zs), dk, 0.006, 2); K.quad(W + 0.09, 0.40, (0, yf - 0.1265, zs), picture("sign", 0.30, 0.0, coat=0.4))
    for s in (-1, 1):
        K.box(W + 0.13, 0.06, 0.018, (0, yf - 0.10, zs + s * 0.213), gal, 0.004, 2); K.box(0.018, 0.06, 0.44, (s * (W / 2 + 0.056), yf - 0.10, zs), gal, 0.004, 2)
        K.tube([(s * 0.62, yf - 0.10, zs + 0.215), (s * 0.62, yf - 0.20, zs + 0.31), (s * 0.62, yf - 0.32, zs + 0.29)], 0.008, dk); K.lathe([(0.02, 0.04), (0.055, 0.0), (0.050, 0.0), (0.0, 0.03)], (s * 0.62, yf - 0.335, zs + 0.25), dk, 32)
    # striped awning
    v, f_, idx = [], [], []; ns, nj = 16, 10
    for j in range(nj + 1):
        t = j / nj; y = yf - 0.02 - 0.52 * min(1, t / 0.86); z = z0 + H + 0.02 - 0.19 * min(1, t / 0.86) - 0.018 * math.sin(PI * min(1, t / 0.86))
        for i in range(ns * 4 + 1):
            x = (i / (ns * 4) - 0.5) * (W + 0.10); zz = z - (0.075 + 0.022 * abs(math.sin(PI * i / 4)) ** 0.8 if t > 0.98 else 0.035 if t > 0.88 else 0); v.append((x, y - (0.004 if t > 0.88 else 0), zz))
    for j in range(nj):
        for i in range(ns * 4):
            a = j * (ns * 4 + 1) + i; f_.append((a, a + 1, a + ns * 4 + 2, a + ns * 4 + 1)); idx.append((i // 4) % 2)
    aw = fast(v, f_, None, 60, mats=[K.mat("aw1", (0.62, 0.61, 0.56), 0, 0.75, bump=(200, 0.1)), K.mat("aw2", (0.045, 0.16, 0.36), 0, 0.75, bump=(200, 0.1))], idx=idx); so = aw.modifiers.new("s", "SOLIDIFY"); so.thickness = 0.006
    for s in (-1, 1):
        K.tube([(s * (W / 2 - 0.02), yf, z0 + H - 0.32), (s * (W / 2 + 0.03), yf - 0.46, z0 + H - 0.17)], 0.008, gal, smooth_path=False)
    # shelves full of packets
    items = []; zsh = [z0 + 0.52, z0 + 0.76, z0 + 1.00, z0 + 1.23]
    for k, z in enumerate(zsh):
        K.box(W - 0.20, 0.23, 0.020, (0, yb - 0.18, z), wood, 0.004, 2); x = -W / 2 + 0.13
        while x < W / 2 - 0.16:
            t = rnd.randrange(12); w = rnd.uniform(0.070, 0.105); h = rnd.uniform(0.12, 0.19); m = rnd.randint(1, 3)
            for i in range(m):
                if x + w < W / 2 - 0.10:
                    items.append((x + w / 2, yb - 0.235 + rnd.uniform(-0.006, 0.006), z + 0.010, w * 0.95, 0.10, h, t, rnd.uniform(-0.05, 0.05)))
                    if rnd.random() < 0.55 and h < 0.145:
                        items.append((x + w / 2, yb - 0.23, z + 0.010 + h, w * 0.93, 0.09, min(0.22 - h, 0.06), t, 0))
                x += w + 0.003
            x += rnd.uniform(0.002, 0.015)
    packets(items, pk)
    for x in (-0.31, 0.31):
        K.box(0.018, 0.23, 1.02, (x, yb - 0.18, z0 + 0.86), wood, 0.004, 2)
    # counter with glass jars of sweets, scale, packets; front panel with crates of vegetables
    yc = yf + 0.16; K.box(W - 0.20, 0.34, 0.47, (0, yc, z0 + 0.235), mottled("counter", [(0.35, (0.36, 0.20, 0.045)), (0.65, (0.52, 0.31, 0.075))], 4, 0.55, coat=0.2), 0.008, 3); K.box(W - 0.16, 0.42, 0.030, (0, yc - 0.01, z0 + 0.485), wood, 0.008, 3)
    zc = z0 + 0.50; jar = clear("jarglass", (0.97, 0.99, 0.99), 1.47, shade=0.05); lid = [K.mat(f"lid{i}", c, 0, 0.35, coat=0.3) for i, c in enumerate(((0.55, 0.03, 0.025), (0.03, 0.14, 0.42), (0.62, 0.42, 0.03)))]
    ball = mesh_data(K.ico(1.0, sub=2)); cols = [(0.62, 0.05, 0.05), (0.80, 0.42, 0.04), (0.10, 0.36, 0.10), (0.70, 0.62, 0.48), (0.50, 0.10, 0.30), (0.28, 0.13, 0.05), (0.78, 0.60, 0.10)]
    for i in range(7):
        x = -0.80 + 0.148 * i; y = yc - 0.085; r = 0.062
        K.lathe([(0, 0.003), (r * 0.94, 0.003), (r, 0.012), (r, 0.125), (r * 0.78, 0.150), (r * 0.78, 0.158), (r * 0.72, 0.158), (r * 0.72, 0.149), (r * 0.94, 0.122), (r * 0.94, 0.014), (0, 0.010)], (x, y, zc), jar, 48, smooth=50)
        K.lathe([(r * 0.84, 0.148), (r * 0.86, 0.152), (r * 0.86, 0.176), (r * 0.80, 0.182), (0, 0.184)], (x, y, zc), lid[i % 3], 48); P = []
        for q in range(150):
            a, b = rnd.uniform(0, TAU), 0.80 * r * math.sqrt(rnd.random()); P.append((x + b * math.cos(a), y + b * math.sin(a), zc + rnd.uniform(0.020, 0.112)))
        swarm(ball, places(P, [rnd.uniform(0.0085, 0.0115) for _ in P]), K.mat(f"sweet{i}", cols[i], 0, 0.25, coat=0.5), 180)
    items = [(0.30 + 0.085 * i, yc - 0.10, zc + 0.045 * j, 0.082, 0.13, 0.043, t, 0) for i, t in enumerate((1, 3, 0)) for j in range(3)]; packets(items, pk)
    K.box(0.21, 0.16, 0.05, (0.69, yc - 0.06, zc + 0.027), K.mat("scale", (0.62, 0.63, 0.63), 0, 0.4), 0.010, 3); K.cyl(0.012, 0.03, (0.69, yc - 0.06, zc + 0.065), gal); K.rbox(0.23, 0.17, 0.010, 0.02, (0.69, yc - 0.06, zc + 0.082), K.steel(), 0.004)
    K.quad(0.10, 0.026, (0.69, yc - 0.1415, zc + 0.030), K.glow("scaleled", (0.9, 0.08, 0.03), 1.2))
    # strips of sachets and chips hanging from a rod under the awning, bananas
    yr, zr = yf - 0.05, z0 + H - 0.10; K.cyl(0.007, W - 0.05, (0, yr, zr), gal, "X", 0.001, 16); items = []; seg = []
    for i, (x, t, n, w, h) in enumerate(((-0.86, 10, 7, 0.058, 0.070), (-0.79, 5, 7, 0.058, 0.070), (-0.72, 0, 6, 0.058, 0.070), (-0.61, 4, 3, 0.115, 0.15), (-0.48, 3, 3, 0.115, 0.15), (0.50, 4, 3, 0.115, 0.15), (0.63, 1, 3, 0.115, 0.15), (0.74, 10, 6, 0.058, 0.070), (0.81, 7, 7, 0.058, 0.070), (0.88, 2, 6, 0.058, 0.070))):
        sw = rnd.uniform(-0.03, 0.03); seg.append([(x, yr, zr), (x, yr, zr - 0.03)])
        for j in range(n):
            items.append((x + sw * j * 0.1, yr + rnd.uniform(-0.008, 0.008), zr - 0.03 - h * (j + 1), w, 0.016 if w < 0.1 else 0.045, h * 0.985, t, rnd.uniform(-0.18, 0.18)))
    packets(items, foil, pillow=1); wires(seg, 0.002, dk, 5)
    ban = K.mat("banana", (0.72, 0.47, 0.035), 0, 0.42, wear=0.06); _wire(ban, ramp(ban, noise(ban, 9, 5, 0.65), [(0.30, (0.30, 0.17, 0.02)), (0.42, (0.74, 0.48, 0.035)), (0.70, (0.66, 0.52, 0.06))]), _bsdf(ban).inputs["Base Color"])
    bx, bz = 0.30, zr - 0.05; K.tube([(bx, yr, zr), (bx, yr - 0.005, bz - 0.05), (bx + 0.005, yr, bz - 0.30)], 0.011, K.mat("bstem", (0.20, 0.17, 0.045), 0, 0.7))
    for tier in range(4):
        for k in range(8):
            a = TAU * k / 8 + tier * 0.35; ca, sa = math.cos(a), math.sin(a); z = bz - 0.10 - tier * 0.062; s = 1 - 0.09 * tier
            K.tube([(bx + ca * q * s, yr + sa * q * s, z + dz * s) for q, dz in ((0.010, 0.0), (0.038, 0.002), (0.066, 0.025), (0.076, 0.060), (0.070, 0.086))], 0.0145 * s, ban, radii=[0.45, 0.95, 1.1, 0.95, 0.35], res=5)
    # sacks and a crate of vegetables on the step
    jute = mottled("jute", [(0.35, (0.36, 0.25, 0.125)), (0.65, (0.50, 0.37, 0.20))], 40, 0.9, 0.9, 140); con_ = [((0.60, 0.40, 0.17), 0.018), ((0.42, 0.055, 0.060), 0.026), ((0.62, 0.20, 0.03), 0.020)]
    for i, (x, r, h) in enumerate(((-0.70, 0.150, 0.25), (-0.36, 0.145, 0.23), (-0.04, 0.135, 0.21))):
        o = K.lathe(K.smooth_profile([(0, 0.0), (r * 0.80, 0.0), (r * 1.02, h * 0.18), (r * 1.06, h * 0.50), (r * 0.94, h * 0.82), (r * 0.86, h * 0.95)], 6) + [(r * 0.90, h * 1.04), (r * 0.98, h * 1.05), (r * 1.00, h * 0.98), (r * 0.96, h * 0.90)], (x, yf - 0.165, z0), jute, 72, smooth=180)
        K.displace(o, 0.022, 0.10, detail=2); c, sz = (((0.58, 0.38, 0.16), 0.0105), ((0.38, 0.050, 0.075), 0.026), ((0.40, 0.27, 0.13), 0.029))[i]; P = []
        for q in range(int(0.6 * (r * 0.86 / sz) ** 2 * 1.9)):
            a, b = rnd.uniform(0, TAU), 0.86 * r * math.sqrt(rnd.random()); P.append((x + b * math.cos(a), yf - 0.165 + b * math.sin(a), z0 + h * 0.90 + 0.045 * (1 - (b / r) ** 2) + rnd.uniform(-0.3, 0.3) * sz))
        m = mottled(f"veg{i}", [(0.35, tuple(q * 0.65 for q in c)), (0.65, c)], 30, (0.6, 0.30, 0.75)[i], 0.15, 60); swarm(ball, places(P, [(sz * rnd.uniform(0.85, 1.1), sz * rnd.uniform(0.85, 1.1), sz * rnd.uniform(0.75, 0.95)) for _ in P], [[rnd.uniform(0, 6) for _ in range(3)] for _ in P]), m, 180)
    cr = K.mat("crate", (0.03, 0.17, 0.42), 0, 0.45, wear=0.06); cx, cy = 0.45, yf - 0.165
    for z in (0.03, 0.075, 0.12, 0.165):
        for s in (-1, 1):
            K.box(0.46, 0.014, 0.032, (cx, cy + s * 0.135, z0 + z), cr, 0.004, 2); K.box(0.014, 0.27, 0.032, (cx + s * 0.225, cy, z0 + z), cr, 0.004, 2)
    for sx in (-1, 1):
        for sy in (-1, 1):
            K.box(0.026, 0.026, 0.185, (cx + sx * 0.222, cy + sy * 0.132, z0 + 0.0925), cr, 0.005, 2)
    P = [(cx + rnd.uniform(-0.19, 0.19), cy + rnd.uniform(-0.10, 0.10), z0 + rnd.uniform(0.12, 0.205)) for _ in range(150)]
    swarm(ball, places(P, [(0.031 * q, 0.031 * q, 0.027 * q) for q in (rnd.uniform(0.85, 1.1) for _ in P)]), K.mat("tomato", (0.60, 0.045, 0.018), 0, 0.18, coat=0.5, wear=0.04), 180)
    K.box(0.20, 0.012, 0.126, (0.80, yf - 0.022, z0 + 0.30), dk, 0.003, 2); K.quad(0.19, 0.118, (0.80, yf - 0.029, z0 + 0.30), picture("board", 0.4))
    # light inside
    K.cyl(0.013, 0.60, (0, yf + 0.33, z0 + H - 0.06), K.glow("tube", (1.0, 0.95, 0.86), 9), "X", 0.004, 24); a = K.area("in", (0, yf + 0.36, z0 + H - 0.10), (0, yb, z0 + 0.7), 0.9, 9, (1.0, 0.93, 0.82), sy=0.12, reflect=False)
