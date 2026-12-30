"""Objects: nature, human body, science.

Organic shapes are described as distance fields (blobs, tubes, ellipsoids melted together) and turned into a mesh by
sdf_mesh(); landscapes are height maps (tex/nat_*.png, eroded by water in tex-making scripts); clouds and smoke are real
volumes whose sunlight is worked out here with numpy, so Cycles only has to look through them (fast, no grain).
"""
import math
import os
import random

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

import kit as K
from kit import TAU
from props_registry import prop

D = bpy.data
TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "")
F32 = np.float32


# ================================================================== numbers: noise
_R = np.random.default_rng(11)
_PM = np.tile(_R.permutation(256), 3).astype(np.int32)
_GR = _R.normal(size=(256, 3)); _GR = (_GR / np.linalg.norm(_GR, axis=1, keepdims=True)).astype(F32)


def noise3(P, seed=0):
    """Smooth noise at points (n, 3), about -1..1."""
    P = np.asarray(P, F32) + F32(seed * 17.317)
    i = np.floor(P); f = P - i; i = i.astype(np.int32)
    u = f * f * f * (f * (f * 6 - 15) + 10)
    out = np.zeros(len(P), F32)
    for dx in (0, 1):
        a = _PM[(i[:, 0] + dx) & 255]; wx = u[:, 0] if dx else 1 - u[:, 0]; fx = f[:, 0] - dx
        for dy in (0, 1):
            b = _PM[a + ((i[:, 1] + dy) & 255)]; wy = wx * (u[:, 1] if dy else 1 - u[:, 1]); fy = f[:, 1] - dy
            for dz in (0, 1):
                g = _GR[_PM[b + ((i[:, 2] + dz) & 255)]]
                out += wy * (u[:, 2] if dz else 1 - u[:, 2]) * (g[:, 0] * fx + g[:, 1] * fy + g[:, 2] * (f[:, 2] - dz))
    return out * 1.6


_ROT = Euler((0.6, 0.9, 0.4)).to_matrix(); _ROT = np.array(_ROT, F32)


def fbm(P, octaves=5, gain=0.5, seed=0, ridge=False, lac=2.03):
    """Layered noise (rough natural surfaces); ridge=True gives sharp crests, 0..1."""
    P = np.asarray(P, F32); out = np.zeros(len(P), F32); a = 1.0; tot = 0.0
    for o in range(octaves):
        n = noise3(P, seed + o)
        out += a * ((1 - np.abs(n)) ** 2 if ridge else n); tot += a
        a *= gain; P = (P @ _ROT.T) * F32(lac)
    return out / tot


def worley(P, seed=0, jitter=0.9):
    """Distance to the nearest and second nearest random cell point (cells, scales, cracks)."""
    P = np.asarray(P, F32); i = np.floor(P); f = P - i; i = i.astype(np.int32)
    d1 = np.full(len(P), 9, F32); d2 = d1.copy()
    pts = np.random.default_rng(100 + seed).random((256, 3)).astype(F32) * jitter + (1 - jitter) / 2
    for dx in (-1, 0, 1):
        a = _PM[(i[:, 0] + dx) & 255]
        for dy in (-1, 0, 1):
            b = _PM[a + ((i[:, 1] + dy) & 255)]
            for dz in (-1, 0, 1):
                q = pts[_PM[b + ((i[:, 2] + dz) & 255)]]
                d = (dx + q[:, 0] - f[:, 0]) ** 2 + (dy + q[:, 1] - f[:, 1]) ** 2 + (dz + q[:, 2] - f[:, 2]) ** 2
                near = d < d1
                d2 = np.where(near, d1, np.minimum(d2, d)); d1 = np.where(near, d, d1)
    return np.sqrt(d1), np.sqrt(d2)


def _spline(n, m):
    """Weights that spread m random numbers smoothly over n cells."""
    x = np.linspace(0, m - 1.001, n); i = np.floor(x).astype(int); t = x - i
    W = np.zeros((n, m + 3), F32); r = np.arange(n)
    for k, w in enumerate(((1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t ** 2 + 4) / 6, (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6, t ** 3 / 6)):
        W[r, i + k] += w.astype(F32)
    return W


def grid_noise(shape, cells, octaves=4, gain=0.5, seed=0):
    """Layered smooth noise on a whole 3D grid, very fast (about -1..1). cells = blobs along the longest side."""
    rng = np.random.default_rng(seed); out = np.zeros(shape, F32); a = 1.0; tot = 0.0; big = max(shape)
    for o in range(octaves):
        ms = [max(2, int(round(cells * 2 ** o * s / big))) + 1 for s in shape]
        q = rng.normal(size=[m + 3 for m in ms]).astype(F32)
        for ax in range(3):
            q = np.moveaxis(np.tensordot(_spline(shape[ax], ms[ax]), q, (1, ax)), 0, ax)
        out += a * q; tot += a; a *= gain
    return out * 1.35 / tot


def sstep(x, lo=0.0, hi=1.0):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    t = np.asarray(t)[..., None] if np.ndim(t) and np.ndim(a) != np.ndim(t) else t
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


# ================================================================== numbers: distance fields → mesh
def smin(a, b, k):
    h = np.clip(k - np.abs(a - b), 0, None) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


def d_ball(P, c, r):
    return np.sqrt(((P - np.asarray(c, F32)) ** 2).sum(1)) - r


def d_ell(P, c, rad, rot=None):
    """Ellipsoid; rot = Euler angles in degrees."""
    q = P - np.asarray(c, F32)
    if rot is not None:
        q = q @ np.array(Euler([math.radians(a) for a in rot]).to_matrix(), F32)
    r = np.asarray(rad, F32)
    k0 = np.sqrt(((q / r) ** 2).sum(1)); k1 = np.sqrt(((q / (r * r)) ** 2).sum(1)) + 1e-9
    return k0 * (k0 - 1) / k1


def d_tube(P, pts, rad, flat=None):
    """Tube through points with changing thickness. flat = (axis vector, factor): squeezed cross-section."""
    pts = np.asarray(pts, F32); rad = np.broadcast_to(np.asarray(rad, F32), (len(pts),))
    out = np.full(len(P), 9, F32)
    for a, b, ra, rb in zip(pts, pts[1:], rad, rad[1:]):
        ba = b - a; t = np.clip(((P - a) @ ba) / max(float(ba @ ba), 1e-9), 0, 1)
        q = P - a - t[:, None] * ba
        if flat is not None:
            n = np.asarray(flat[0], F32); s = q @ n; q = q + (s * (flat[1] - 1))[:, None] * n
        out = np.minimum(out, np.sqrt((q * q).sum(1)) - (ra + (rb - ra) * t))
    return out


_CURVES = {}


def curve(pts, n=8):
    """Smooth path through points (tuples of any length)."""
    key = (tuple(tuple(map(float, p)) for p in pts), n)
    if key not in _CURVES:                                     # asked for again and again by the distance fields
        _CURVES[key] = np.array(K.smooth_profile(list(key[0]), n), F32)
    return _CURVES[key].copy()


def in_parts(fn, size=16000):
    """The same distance field, worked out in small pieces on all processor cores (same numbers, less waiting)."""
    from concurrent.futures import ThreadPoolExecutor

    def run(P):
        if len(P) <= size:
            return fn(P)
        with ThreadPoolExecutor(min(8, os.cpu_count() or 2)) as ex:
            return np.concatenate(list(ex.map(fn, [P[k:k + size] for k in range(0, len(P), size)])))
    return run


def sdf_mesh(fn, lo, hi, h, slack=1.35, coarse=4, polish=1):
    """Surface where fn(points) = 0 → vertices, quads. Only looks closely near the surface (h = cell size)."""
    lo = np.asarray(lo, F32); nb = np.ceil((np.asarray(hi) - lo) / h / coarse).astype(int); n = nb * coarse
    ax = [lo[k] + h * (np.arange(nb[k]) * coarse + (coarse - 1) / 2) for k in range(3)]
    cen = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3).astype(F32)
    dc = fn(cen).reshape(nb)
    F = np.repeat(np.repeat(np.repeat(np.where(dc < 0, F32(-1), F32(1)), coarse, 0), coarse, 1), coarse, 2)
    act = np.argwhere(np.abs(dc) < h * coarse * 0.87 * slack)
    off = np.stack(np.meshgrid(*[np.arange(coarse)] * 3, indexing="ij"), -1).reshape(-1, 3)
    idx = (act[:, None] * coarse + off[None]).reshape(-1, 3)
    F[idx[:, 0], idx[:, 1], idx[:, 2]] = fn((lo + idx * F32(h)).astype(F32))
    S = F < 0
    c = np.zeros([s - 1 for s in S.shape], np.int8)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                c += S[i:S.shape[0] - 1 + i, j:S.shape[1] - 1 + j, k:S.shape[2] - 1 + k]
    on = (c > 0) & (c < 8); ids = np.argwhere(on)
    num = np.full(c.shape, -1, np.int32); num[on] = np.arange(len(ids))
    cor = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    val = np.stack([F[ids[:, 0] + a, ids[:, 1] + b, ids[:, 2] + q] for a, b, q in cor], 1)
    acc = np.zeros((len(ids), 3), F32); cnt = np.zeros(len(ids), F32)
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(cor[a] - cor[b]).sum() != 1:
                continue
            fa, fb = val[:, a], val[:, b]; m = (fa < 0) != (fb < 0); t = fa[m] / (fa[m] - fb[m])
            acc[m] += cor[a] + t[:, None] * (cor[b] - cor[a]); cnt[m] += 1
    V = lo + (ids + acc / cnt[:, None]) * F32(h)
    quads = []
    for d in range(3):
        o1, o2 = [(1, 2), (2, 0), (0, 1)][d]
        sl = [slice(1, -1)] * 3; sl[d] = slice(0, -1); A = S[tuple(sl)]; sl[d] = slice(1, None); B = S[tuple(sl)]
        for flip in (0, 1):
            e = np.argwhere(A & ~B if flip == 0 else ~A & B)
            if not len(e):
                continue
            q = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                w = e.copy(); w[:, o1] += u; w[:, o2] += v
                q.append(num[w[:, 0], w[:, 1], w[:, 2]])
            q = np.stack(q, 1); quads.append(q if flip == 0 else q[:, ::-1])
    V = V.astype(F32)
    for _ in range(polish):                       # slide the points exactly onto the surface
        e = F32(h * 0.5); d0 = fn(V)
        g = np.stack([fn(V + np.eye(3, dtype=F32)[k] * e) - fn(V - np.eye(3, dtype=F32)[k] * e) for k in range(3)], 1) / (2 * e)
        V = V - np.clip(d0 / np.maximum((g * g).sum(1), 0.25), -h, h)[:, None] * g
    return V, np.concatenate(quads)


def normals(V, F):
    """Smooth surface direction at every vertex."""
    n = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, -1]] - V[F[:, 1]] if F.shape[1] == 4 else V[F[:, 1]] - V[F[:, 0]])
    if F.shape[1] == 3:
        n = -n
    N = np.zeros_like(V)
    for k in range(F.shape[1]):
        for c in range(3):
            N[:, c] += np.bincount(F[:, k], n[:, c], len(V))
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)


def neighbours_mean(V, F, val):
    """Average of a value over the neighbouring vertices (one smoothing step on the mesh)."""
    a = np.concatenate([F, np.roll(F, 1, 1)]).ravel(); b = np.concatenate([np.roll(F, -1, 1), F]).ravel()
    n = np.bincount(a, minlength=len(V)) + 1e-9
    if val.ndim == 1:
        return (np.bincount(a, val[b], len(V)) / n).astype(F32)
    return np.stack([np.bincount(a, val[b, c], len(V)) / n for c in range(val.shape[1])], 1).astype(F32)


def fast_mesh(name, V, F, m=None, cols=None, uv=None, smooth=True, parent=None, loc=(0, 0, 0), sharp=None):
    """Object from numpy arrays. F = quads or triangles (array, or a list of arrays). cols = {name: per-vertex value/colour}."""
    me = D.meshes.new(name); V = np.asarray(V, F32); parts = [p for p in (F if isinstance(F, (list, tuple)) else [F]) if len(p)]
    lp = np.concatenate([np.asarray(p).ravel() for p in parts]).astype(np.int32)
    sz = np.concatenate([np.full(len(p), np.asarray(p).shape[1]) for p in parts])
    me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel())
    me.loops.add(len(lp)); me.loops.foreach_set("vertex_index", lp)
    me.polygons.add(len(sz)); me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sz)[:-1]]).astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.full(len(sz), bool(smooth)))
    me.update(calc_edges=True)
    for k, a in (cols or {}).items():
        a = np.asarray(a, F32)
        if a.ndim == 1:
            me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", a)
        else:
            if a.shape[1] == 3:
                a = np.concatenate([a, np.ones((len(a), 1), F32)], 1)
            me.attributes.new(k, "FLOAT_COLOR", "POINT").data.foreach_set("color", a.ravel())
    if uv is not None:
        me.uv_layers.new(name="uv").data.foreach_set("uv", np.asarray(uv, F32)[lp].ravel())
    if sharp:
        me.set_sharp_from_angle(angle=math.radians(sharp))
    o = D.objects.new(name, me); K.link(o, parent); o.location = loc
    if m:
        for q in (m if isinstance(m, (list, tuple)) else [m]):
            me.materials.append(q)
    return o


def set_verts(o, V):
    o.data.vertices.foreach_set("co", np.asarray(V, F32).ravel()); o.data.update()


def mesh_arrays(o):
    """Vertices and quads/triangles of an object made of one kind of face."""
    me = o.data; V = np.empty(len(me.vertices) * 3, F32); me.vertices.foreach_get("co", V)
    L = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", L)
    return V.reshape(-1, 3), L.reshape(len(me.polygons), -1)


def mesh_poly(o):
    """Vertices and triangles of any mesh object."""
    me = o.data; me.calc_loop_triangles(); V = np.empty(len(me.vertices) * 3, F32); me.vertices.foreach_get("co", V)
    T = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", T)
    return V.reshape(-1, 3), T.reshape(-1, 3)


_ICO = {}


def ico_np(sub):
    if sub not in _ICO:
        o = K.ico(1.0, sub=sub); _ICO[sub] = mesh_arrays(o); D.objects.remove(o, do_unlink=True)
    return _ICO[sub]


def scatter(V, F, pos, rot=None, scale=1.0):
    """Many copies of a small shape in one mesh: pos (k, 3), rot (k, 3, 3), scale number / (k,) / (k, 3)."""
    pos = np.asarray(pos, F32); k = len(pos); V = np.asarray(V, F32); s = np.asarray(scale, F32)
    s = np.broadcast_to(s.reshape(-1, 1) if s.ndim < 2 else s, (k, 3))
    W = V[None] * s[:, None]
    if rot is not None:
        W = np.einsum("kij,knj->kni", np.asarray(rot, F32), W)
    W = (W + pos[:, None]).reshape(-1, 3)
    return W, (np.asarray(F)[None] + (np.arange(k) * len(V))[:, None, None]).reshape(-1, np.asarray(F).shape[1])


def frames(Z, spin=None, up=(0, 0, 1)):
    """Rotation matrices whose z axis points along Z (k, 3), turned by spin around it."""
    Z = np.asarray(Z, F32); Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    u = np.broadcast_to(np.asarray(up, F32), Z.shape).copy(); bad = np.abs((u * Z).sum(1)) > 0.97; u[bad] = (1, 0, 0)
    X = np.cross(u, Z); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9; Y = np.cross(Z, X)
    if spin is not None:
        c, s = np.cos(spin)[:, None], np.sin(spin)[:, None]; X, Y = X * c + Y * s, Y * c - X * s
    return np.stack([X, Y, Z], 2).astype(F32)


def fib_sphere(n):
    """n points spread evenly over a ball."""
    i = np.arange(n) + 0.5; z = 1 - 2 * i / n; a = i * TAU * 0.61803398875; r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1).astype(F32)


# ================================================================== shaders written as formulas
class Val:
    """A number or colour flowing through a shader; + - * / work on it."""
    def __init__(s, sh, sock):
        s.sh, s.k = sh, sock

    def _m(s, op, *a, clamp=False):
        nd = s.sh.nt.nodes.new("ShaderNodeMath"); nd.operation = op; nd.use_clamp = clamp
        for i, x in enumerate((s, *a)):
            s.sh.put(nd.inputs[i], x)
        return Val(s.sh, nd.outputs[0])

    def _r(s, op, o):
        nd = s.sh.nt.nodes.new("ShaderNodeMath"); nd.operation = op; s.sh.put(nd.inputs[0], o); s.sh.put(nd.inputs[1], s)
        return Val(s.sh, nd.outputs[0])

    def __add__(s, o): return s._m("ADD", o)
    def __radd__(s, o): return s._m("ADD", o)
    def __sub__(s, o): return s._m("SUBTRACT", o)
    def __rsub__(s, o): return s._r("SUBTRACT", o)
    def __mul__(s, o): return s._m("MULTIPLY", o)
    def __rmul__(s, o): return s._m("MULTIPLY", o)
    def __truediv__(s, o): return s._m("DIVIDE", o)
    def __rtruediv__(s, o): return s._r("DIVIDE", o)
    def __pow__(s, o): return s._m("POWER", o)
    def floor(s): return s._m("FLOOR")
    def fract(s): return s._m("FRACT")
    def sin(s): return s._m("SINE")
    def abs(s): return s._m("ABSOLUTE")
    def min(s, o): return s._m("MINIMUM", o)
    def max(s, o): return s._m("MAXIMUM", o)
    def clip(s): return s._m("ADD", 0, clamp=True)

    def step(s, lo, hi, a=0.0, b=1.0):
        """Smooth change from a to b while the value goes from lo to hi."""
        nd = s.sh.nt.nodes.new("ShaderNodeMapRange"); nd.interpolation_type = "SMOOTHSTEP"
        for i, x in enumerate((s, lo, hi, a, b)):
            s.sh.put(nd.inputs[i], x)
        return Val(s.sh, nd.outputs[0])


class Sh:
    """Short way to write a material: s = Sh("skin", rgb, rough=0.4); s.set("Base Color", s.mix(f, a, b)); s.m is the material."""
    def __init__(s, name, rgb=(0.8, 0.8, 0.8), **kw):
        K.MATS.pop(name, None)
        s.m = K.mat(name, rgb, **kw); s.nt = s.m.node_tree; s.b = s.nt.nodes["Principled BSDF"]; s.out = s.nt.nodes["Material Output"]
        s.tc = None

    def put(s, sock, v):
        if isinstance(v, Val):
            s.nt.links.new(v.k, sock)
        elif isinstance(v, bpy.types.NodeSocket):
            s.nt.links.new(v, sock)
        elif isinstance(v, bpy.types.Node):
            s.nt.links.new(v.outputs[0], sock)
        elif isinstance(v, (tuple, list)) and sock.type == "RGBA" and len(v) == 3:
            sock.default_value = (*v, 1)
        elif sock.type in ("RGBA", "VECTOR") and not isinstance(v, (tuple, list)):
            sock.default_value = (v, v, v, 1) if sock.type == "RGBA" else (v, v, v)
        else:
            sock.default_value = v

    def set(s, name, v):
        s.put(s.b.inputs[name], v)
        return s

    def node(s, kind, ins=None, out=0, **attrs):
        nd = s.nt.nodes.new("ShaderNode" + kind)
        for k, v in attrs.items():
            setattr(nd, k, v)
        for k, v in (ins or {}).items():
            s.put(nd.inputs[k], v)
        return Val(s, nd.outputs[out])

    def obj(s):
        return s.node("TexCoord", out="Object")

    def attr(s, name, scalar=False):
        return s.node("Attribute", out="Fac" if scalar else "Color", attribute_name=name)

    def noise(s, scale, detail=5, rough=0.55, vec=None, dist=0.0, out=0, w=None):
        ins = {"Scale": scale, "Detail": detail, "Roughness": rough, "Distortion": dist, "Vector": vec if vec is not None else s.obj()}
        if w is not None:
            return s.node("TexNoise", {**ins, "W": w}, out, noise_dimensions="4D")
        return s.node("TexNoise", ins, out)

    def vor(s, scale, feature="F1", vec=None, out=0, smooth=None, rand=1.0):
        ins = {"Scale": scale, "Vector": vec if vec is not None else s.obj(), "Randomness": rand}
        if smooth is not None:
            ins["Smoothness"] = smooth
        return s.node("TexVoronoi", ins, out, feature=feature)

    def vec(s, v=None, scale=(1, 1, 1), loc=(0, 0, 0), rot=(0, 0, 0)):
        return s.node("Mapping", {"Vector": v if v is not None else s.obj(), "Scale": scale, "Location": loc, "Rotation": rot})

    def xyz(s, v=None):
        nd = s.nt.nodes.new("ShaderNodeSeparateXYZ"); s.put(nd.inputs[0], v if v is not None else s.obj())
        return [Val(s, q) for q in nd.outputs]

    def join(s, x, y, z):
        return s.node("CombineXYZ", {0: x, 1: y, 2: z})

    def mix(s, f, a, b, how="MIX"):
        """Colour a → b."""
        nd = s.nt.nodes.new("ShaderNodeMix"); nd.data_type = "RGBA"; nd.blend_type = how
        s.put(nd.inputs[0], f); s.put(nd.inputs[6], a); s.put(nd.inputs[7], b)
        return Val(s, nd.outputs[2])

    def mixf(s, f, a, b):
        nd = s.nt.nodes.new("ShaderNodeMix"); s.put(nd.inputs[0], f); s.put(nd.inputs[2], a); s.put(nd.inputs[3], b)
        return Val(s, nd.outputs[0])

    def ramp(s, f, stops, interp="LINEAR"):
        nd = s.nt.nodes.new("ShaderNodeValToRGB"); s.put(nd.inputs[0], f); e = nd.color_ramp.elements; nd.color_ramp.interpolation = interp
        while len(e) < len(stops):
            e.new(0.5)
        for q, (p, c) in zip(e, stops):
            q.position = p; q.color = (*c, 1) if len(c) == 3 else c
        return Val(s, nd.outputs[0])

    def bump(s, h, strength=0.5, dist=0.02, normal=None):
        ins = {"Height": h, "Strength": strength, "Distance": dist}
        if normal is not None:
            ins["Normal"] = normal
        v = s.node("Bump", ins); s.set("Normal", v)
        return v

    def geo(s, out):
        return s.node("NewGeometry", out=out)

    def facing(s, blend=0.5):
        """0 where the surface looks at the camera, 1 at the rim."""
        return s.node("LayerWeight", {"Blend": blend}, "Facing")

    def image(s, path, vec=None, linear=False, out=0, ext="EXTEND"):
        nd = s.nt.nodes.new("ShaderNodeTexImage"); nd.extension = ext; nd.interpolation = "Cubic"
        nd.image = D.images.load(path, check_existing=True) if isinstance(path, str) else path
        if linear:
            nd.image.colorspace_settings.name = "Non-Color"
        if vec is not None:
            s.put(nd.inputs[0], vec)
        return Val(s, nd.outputs[out])

    def surface(s, shader):
        s.nt.links.new(shader.k if isinstance(shader, Val) else shader, s.out.inputs[0])

    def volume(s, shader):
        s.nt.links.new(shader.k if isinstance(shader, Val) else shader, s.out.inputs[1])


def box_guide(lo, hi):
    """Invisible corners that tell the camera how big the object is (used with o["nofit"] = 1 on the real thing)."""
    v = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    me = D.meshes.new("guide"); me.from_pydata(v, [], []); return K.link(D.objects.new("guide", me))


def fit_to(lo, hi):
    """Frame the picture on this box only (everything built so far is ignored by the camera fit)."""
    for o in D.objects:
        if o.type in ("MESH", "CURVE", "FONT") and not o.name.startswith(("ground", "guide")):
            o["nofit"] = 1
    return box_guide(lo, hi)


def fit_ball(c, r, rx=None):
    """Frame a round thing: a flat guide, so the corners of its box do not count."""
    return fit_to((c[0] - (rx or r), c[1], c[2] - r), (c[0] + (rx or r), c[1], c[2] + r))


def shell_glass(name="shellglass", tint=(0.90, 0.95, 0.96), rough=0.0, ior=1.5, gain=1.0):
    """Thin clear wall (jar, tube, window): light goes straight through, the studio reflects on it."""
    s = Sh(name); f = s.facing(0.5)
    t = s.node("BsdfTransparent", {"Color": s.mix(f ** 3, (0.985, 0.99, 0.99), tint)})
    g = s.node("BsdfGlossy", {"Color": (1, 1, 1), "Roughness": rough})
    s.surface(s.node("MixShader", {0: s.node("Fresnel", {"IOR": ior}) * gain, 1: t, 2: g}))
    return s.m


def air_glass(name="airglass", body=0.03, edge=0.55, power=3.0, strips=0.6, rim=(0.80, 0.90, 0.96), bands=((-62, 13), (74, 6)), glow=2.6, sheen=0.0):
    """Clear thin wall as photographed against any backdrop: only bright rims and the long reflections of two strip lights
    are seen, everything else is really see-through (a mirror shader would show the dark studio and turn the glass black)."""
    s = Sh(name); f = s.facing(0.5); x, y, z = s.xyz(s.node("TexCoord", out="Reflection"))
    az = s.node("Math", {0: x, 1: y * -1}, operation="ARCTAN2") * (360 / TAU); st = None
    for c, w in bands:                                         # where the strip lights stand (degrees from the camera), and half width
        b = (az - c).abs().step(w * 0.70, w, 1, 0); st = b if st is None else st.max(b)
    st = st * z.abs().step(0.80, 0.97, 1, 0) * s.geo("Backfacing").step(0, 1, 1, 0.35)
    a = body + (f ** power) * edge
    if sheen:                                                  # broad soft reflection lying diagonally over a flat pane
        p, q, r = s.xyz(); a = a + ((p + q) * 0.55 + r * 0.8 - 0.62).abs().step(0.02, 0.34, sheen, 0)
    hi = (st * strips).clip(); al = (a + hi).clip()
    e = s.node("Emission", {"Color": s.mix((hi / (al + 0.001)).clip(), rim, (1, 1, 1)), "Strength": s.mixf((hi / (al + 0.001)).clip(), 0.75, glow)})
    al = al * s.node("LightPath", out="Is Camera Ray")
    s.surface(s.node("MixShader", {0: al, 1: s.node("BsdfTransparent", {"Color": (1, 1, 1)}), 2: e})); s.m.cycles.emission_sampling = "NONE"
    return s.m


def soft_liquid(name, rgb, body=0.30, edge=0.35, dark=0.72):
    """Clear liquid in a thin vessel: a light tint, denser towards the sides, never the dark studio bent through it."""
    s = Sh(name); f = s.facing(0.5); al = (body + (f ** 2.2) * edge) * s.node("LightPath", out="Is Camera Ray")
    e = s.node("Emission", {"Color": s.mix(f ** 2.5, rgb, tuple(c * dark for c in rgb)), "Strength": 0.85})
    s.surface(s.node("MixShader", {0: al, 1: s.node("BsdfTransparent", {"Color": (1, 1, 1)}), 2: e})); s.m.cycles.emission_sampling = "NONE"
    return s.m


def soft_glow(name, rgb, strong=1.0, power=2.0, light=2.0, attr=None):
    """Ball or tube of pure light, thick in the middle and fading to nothing at its rim. attr = fades along the mesh too."""
    s = Sh(name); f = 1 - s.facing(0.5); al = (f ** power) * strong
    if attr:
        al = al * s.attr(attr, True)
    e = s.node("Emission", {"Color": rgb, "Strength": light})
    s.surface(s.node("MixShader", {0: al.clip() * s.node("LightPath", out="Is Camera Ray"), 1: s.node("BsdfTransparent", {"Color": (1, 1, 1)}), 2: e}))
    s.m.cycles.emission_sampling = "NONE"
    return s.m


def smooth_noise(see_through=False):
    """The other denoiser: the graphics card's own one leaves a print-dot grain on satin balls and salt.
    see_through: every sample is taken, because transparency itself is never denoised."""
    bpy.context.scene.cycles.use_adaptive_sampling = not see_through
    bpy.context.scene.cycles.denoiser = "OPENIMAGEDENOISE"; bpy.context.scene.cycles.denoising_use_gpu = True


def soft_ball(name, rgb, deep, rough=0.42, rim=0.25, rim_rgb=(1, 1, 1), scale=0.10, sss=0.85):
    """Satin, slightly see-into ball for scientific pictures: light goes in, the rim is a little brighter, no mirror reflections."""
    s = Sh(name, rgb, rough=rough, sss=sss, spec=0.35); f = s.facing(0.5)
    s.set("Base Color", s.mix(f.step(0.0, 0.85), deep, rgb)); s.set("Subsurface Radius", (1.0, 0.7, 0.6)); s.set("Subsurface Scale", scale)
    s.set("Emission Color", rim_rgb); s.set("Emission Strength", (f ** 3.5) * rim); s.m.cycles.emission_sampling = "NONE"
    return s


def clear(name, rgb=(1, 1, 1), rough=0.0, ior=1.333, shadow=0.85, s=None):
    """Solid clear stuff that bends light (water, ice, thick glass) but does not throw a black shadow."""
    s = s or Sh(name, rgb, rough=rough, trans=1.0, ior=ior)
    t = s.node("BsdfTransparent", {"Color": tuple(shadow * c for c in rgb)})
    s.surface(s.node("MixShader", {0: s.node("LightPath", out="Is Shadow Ray"), 1: s.b.outputs[0], 2: t}))
    return s


def settle(objs, steps=70, walls=(), friction=0.6, bounce=0.05, mass=1.0, shape="CONVEX_HULL"):
    """Let objects fall and come to rest on the floor (z = 0) and on each other, like real things dropped on a table."""
    sc = bpy.context.scene
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.5)); fl = bpy.context.object; fl.scale = (30, 30, 1)
    if sc.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    sc.rigidbody_world.point_cache.frame_end = steps + 5; sc.rigidbody_world.substeps_per_frame = 12
    for o, act in [(fl, False)] + [(w, False) for w in walls] + [(o, True) for o in objs]:
        with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o], selected_editable_objects=[o]):
            bpy.ops.rigidbody.object_add(type="ACTIVE" if act else "PASSIVE")
        rb = o.rigid_body; rb.friction = friction; rb.restitution = bounce; rb.mass = mass; rb.use_margin = True; rb.collision_margin = 0.0
        rb.collision_shape = shape if act else ("BOX" if o is fl else "MESH"); rb.linear_damping = 0.08; rb.angular_damping = 0.25
    for f in range(1, steps):
        sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get(); mats = [o.evaluated_get(dg).matrix_world.copy() for o in objs]
    for o in [fl, *walls, *objs]:
        with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o], selected_editable_objects=[o]):
            bpy.ops.rigidbody.object_remove()
    with bpy.context.temp_override(scene=sc):
        bpy.ops.rigidbody.world_remove()
    D.objects.remove(fl, do_unlink=True); sc.frame_set(1)
    for o, m in zip(objs, mats):
        o.matrix_world = m


def tube_np(path, rad, m=10):
    """Tube mesh along a path (n, 3) with a radius per point; closed at both ends → vertices, quads."""
    p = np.asarray(path, F32); rad = np.broadcast_to(np.asarray(rad, F32), (len(p),)); T = np.gradient(p, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    N = np.zeros_like(p); a = np.array((0.31, 0.17, 0.93), F32) if abs(T[0, 2]) < 0.9 else np.array((1.0, 0, 0), F32); n = np.cross(T[0], a); N[0] = n / np.linalg.norm(n)
    for k in range(1, len(p)):
        n = N[k - 1] - T[k] * (N[k - 1] @ T[k]); N[k] = n / (np.linalg.norm(n) + 1e-9)
    B = np.cross(T, N); t = np.arange(m) * TAU / m
    V = p[:, None] + rad[:, None, None] * (N[:, None] * np.cos(t)[None, :, None] + B[:, None] * np.sin(t)[None, :, None])
    V = np.concatenate([np.repeat(p[:1] - T[:1] * rad[0] * 0.5, m, 0)[None], V, np.repeat(p[-1:] + T[-1:] * rad[-1] * 0.5, m, 0)[None]])
    k = np.arange(len(V) - 1)[:, None] * m; j = np.arange(m)[None]; j2 = (j + 1) % m
    return V.reshape(-1, 3).astype(F32), np.stack([k + j, k + j2, k + m + j2, k + m + j], -1).reshape(-1, 4)


def join_np(parts):
    """[(V, F, value), ...] → one V, F and a value per vertex."""
    V, F, c, n = [], [], [], 0
    for v, f, x in parts:
        V.append(v); F.append(f + n); c.append(np.broadcast_to(np.asarray(x, F32), (len(v), *np.shape(x)[-1:]) if np.ndim(x) and len(np.atleast_1d(x)) != len(v) else (len(v), *np.shape(x)[1:]))); n += len(v)
    return np.concatenate(V), np.concatenate(F), np.concatenate(c)


def grad(fn, P, e=0.004):
    P = np.asarray(P, F32); I = np.eye(3, dtype=F32) * F32(e); n = len(P)
    if n > 20000:
        return np.stack([fn(P + I[k]) - fn(P - I[k]) for k in range(3)], 1) / (2 * e)
    d = fn(np.concatenate([P + I[0], P + I[1], P + I[2], P - I[0], P - I[1], P - I[2]])).reshape(6, n)      # one call: many times faster for a few points
    return (d[:3] - d[3:]).T / (2 * e)


def onto(fn, P, steps=5, off=0.0):
    """Slide points onto the surface fn = 0 (off = height above it)."""
    P = np.asarray(P, F32).copy()
    for _ in range(steps):
        g = grad(fn, P); P -= np.clip((fn(P) - off) / np.maximum((g * g).sum(1), 0.3), -0.06, 0.06)[:, None] * g
    return P


def d_vessel(P, pts, wall=0.030, n=5, open0=False, open1=True, depth=0.22):
    """Blood vessel through (x, y, z, radius) points, cut off cleanly with its hollow inside showing."""
    C = curve(pts, n); q, r = C[:, :3], C[:, 3]; d = d_tube(P, q, r); inner = None
    for on, e, f in ((open0, q[0], q[1]), (open1, q[-1], q[-2])):
        if on:
            ax = (e - f) / np.linalg.norm(e - f); h = (P - e) @ ax
            d = smax(d, h, 0.012); hole = smax(d_tube(P, np.concatenate([q, (e + ax * 0.2)[None]]) if on is open1 and e is not q[0] else np.concatenate([(e + ax * 0.2)[None], q]),
                                                      np.concatenate([r, r[-1:]]) - wall if e is not q[0] else np.concatenate([r[:1], r]) - wall), -(h + depth), 0.03)
            inner = hole if inner is None else np.minimum(inner, hole)
    return d if inner is None else smax(d, -inner, 0.012)


# ================================================================== molecules and atoms
def ball_cloud(name, pos, rad, col, m, sub=3, parent=None):
    """Many balls in one mesh, each with its own size and colour (attribute "Col")."""
    V, F = ico_np(sub); W, G = scatter(V, F, pos, None, np.asarray(rad, F32))
    return fast_mesh(name, W, G, m, {"Col": np.repeat(np.asarray(col, F32), len(V), 0)}, parent=parent)


def stick_cloud(name, A, B, r, col, m, n=10, parent=None):
    """Many round rods from A to B in one mesh."""
    A, B = np.asarray(A, F32), np.asarray(B, F32); a = np.arange(n) * TAU / n
    V = np.array([(math.cos(t), math.sin(t), z) for z in (0, 1) for t in a], F32)
    F = np.array([(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)])
    L = np.linalg.norm(B - A, axis=1); s = np.stack([np.full(len(A), r), np.full(len(A), r), L], 1)
    W, G = scatter(V, F, A, frames(B - A), s)
    return fast_mesh(name, W, G, m, {"Col": np.repeat(np.asarray(col, F32), len(V), 0)}, parent=parent)


def gloss_balls(name, rough=0.22, sss=0.25, scale=0.05, coat=0.6):
    """Coloured by the "Col" attribute: hard glossy plastic with a little light inside."""
    s = Sh(name, rough=rough, sss=sss, coat=coat, wear=0.05); s.set("Base Color", s.attr("Col"))
    s.set("Subsurface Radius", (1, 0.6, 0.45)); s.set("Subsurface Scale", scale)
    return s.m


@prop("molecule", samples=160, swing=26, yaw=8, ground=False, tags="water molecule H2O, soft scientific model", cam=dict(height=1.5, look=(0, 0, 1)))
def molecule():
    smooth_noise(True)
    a = math.radians(104.5 / 2); L = 0.74
    O = np.array((0, 0, 1.22), F32); H = [np.array((s * L * math.sin(a), 0, 1.22 - L * math.cos(a)), F32) for s in (-1, 1)]

    def f(P):
        return smin(smin(d_ball(P, O, 0.62), d_ball(P, H[0], 0.43), 0.07), d_ball(P, H[1], 0.43), 0.07)
    V, F = sdf_mesh(f, (-1.2, -0.75, 0.2), (1.2, 0.75, 2.0), 0.016, polish=2)
    dO = d_ball(V, O, 0.62); dH = np.minimum(d_ball(V, H[0], 0.43), d_ball(V, H[1], 0.43))
    s = Sh("h2o", rough=0.52, sss=1.0, spec=0.35); t = s.attr("t", True).step(-0.022, 0.022); q = s.facing(0.5)
    red = s.mix(q.step(0.0, 0.9), (0.42, 0.006, 0.008), (0.72, 0.030, 0.022)); white = s.mix(q.step(0.0, 0.9), (0.50, 0.56, 0.64), (0.74, 0.78, 0.84))
    s.set("Base Color", s.mix(t, red, white))
    s.set("Subsurface Radius", (1.0, 0.55, 0.45)); s.set("Subsurface Scale", 0.16)
    s.set("Emission Color", s.mix(t, (1.0, 0.16, 0.10), (0.75, 0.88, 1.0))); s.set("Emission Strength", (q ** 3) * 0.55); s.m.cycles.emission_sampling = "NONE"
    s.set("Alpha", s.mixf(t, q.step(0.05, 0.75, 0.52, 0.97), q.step(0.05, 0.75, 0.54, 0.96)))
    fast_mesh("h2o", V, F, s.m, {"t": dO - dH})
    # what shows softly through: the dense heart of each atom and the two bonds
    K.ico(0.33, tuple(O), soft_ball("coreO", (0.80, 0.030, 0.020), (0.55, 0.010, 0.010), 0.5, 0.3, (1.0, 0.25, 0.15)).m, 5)
    cw = soft_ball("coreH", (0.86, 0.89, 0.93), (0.70, 0.74, 0.80), 0.5, 0.2, (0.8, 0.9, 1.0)).m
    for h in H:
        K.ico(0.21, tuple(h), cw, 5)
    stick_cloud("bonds", [O, O], H, 0.075, [(1, 1, 1)] * 2, cw, 32)


@prop("atom", samples=112, loop=True, frames=96, ground=False, tags="carbon atom, nucleus and 6 electrons", cam=dict(height=2.2, look=(0, 0, 1)), swing=6)
def atom():
    smooth_noise(True)
    rng = np.random.default_rng(5); n = 12; r = 0.112
    p = rng.normal(size=(n, 3)) * 0.2                          # nucleons pull together and push each other apart
    for _ in range(500):
        p -= 0.03 * p; d = p[:, None] - p[None]; L = np.linalg.norm(d, axis=2) + np.eye(n)
        p += (d / L[..., None] * np.clip(2 * r * 0.96 - L, 0, None)[..., None] * (1 - np.eye(n))[..., None]).sum(1) * 0.4
    p -= p.mean(0); nuc = K.empty((0, 0, 1.0))
    ms = [soft_ball("proton", (0.62, 0.040, 0.020), (0.38, 0.012, 0.008), rim=0.45, rim_rgb=(1.0, 0.35, 0.18)).m,
          soft_ball("neutron", (0.21, 0.28, 0.38), (0.10, 0.15, 0.23), rim=0.45, rim_rgb=(0.45, 0.75, 1.0)).m]
    left, kind = list(range(n)), {}                            # 6 + 6, spread so that equal ones are not all on one side
    for k in range(n):
        same = [i for i in kind if kind[i] == k % 2]
        i = max(left, key=lambda j: min([np.linalg.norm(p[j] - p[q]) for q in same] or [0]) + 0.02 * rng.random()); kind[i] = k % 2; left.remove(i)
    for k in range(n):
        K.ico(r, p[k], ms[kind[k]], 5, nuc)
    g = Sh("nucglow"); L = g.node("VectorMath", {0: g.obj()}, operation="LENGTH", out="Value")          # warm glow on a disc behind the nucleus
    g.surface(g.node("MixShader", {0: ((1 - L / 0.60).clip() ** 2.0) * 0.55 * g.node("LightPath", out="Is Camera Ray"), 1: g.node("BsdfTransparent", {"Color": (1, 1, 1)}),
                                   2: g.node("Emission", {"Color": (1.0, 0.36, 0.14), "Strength": 1.3})})); g.m.cycles.emission_sampling = "NONE"
    K.mesh_obj("nucglow", [(0.60 * math.cos(TAU * i / 48), 0, 0.60 * math.sin(TAU * i / 48)) for i in range(48)], [tuple(range(48))], g.m, 0, loc=(0, 0.36, 1.0))
    # shells: 2 electrons inside, 4 outside, each pulling a trail of light that thins out behind it
    core = soft_glow("trail", (0.30, 0.68, 1.0), 0.95, 0.7, 2.6, "t"); haze = soft_glow("trailhaze", (0.10, 0.42, 1.0), 0.42, 2.0, 1.9, "t")
    el = soft_glow("electron", (0.72, 0.90, 1.0), 1.0, 0.25, 5.0); hal = soft_glow("ehalo", (0.16, 0.52, 1.0), 0.75, 2.4, 2.4)
    rings = []
    for tx, ty, R, turns, ph in ((66, 8, 0.56, 1, 0.12), (70, -40, 0.94, 1, 0.05), (70, 40, 0.94, -1, 0.32)):
        hold = K.empty((0, 0, 1.0)); hold.rotation_euler = (Matrix.Rotation(math.radians(ty), 3, "Y") @ Matrix.Rotation(math.radians(90 - tx), 3, "X")).to_euler()
        sp = K.empty((0, 0, 0), hold); e = 1.0 if R > 0.7 else 0.85
        for k in range(2):
            a = np.linspace(0, math.radians(168), 150); w = 1 - a / a[-1]; b = k * math.pi - a * (1 if turns > 0 else -1)
            path = np.stack([R * np.cos(b), R * np.sin(b), 0 * b], 1)
            for m, r0, r1, g in ((core, 0.0135, 0.0035, 1.1), (haze, 0.050, 0.012, 1.6)):
                V, F = tube_np(path, e * (r1 + (r0 - r1) * w), 16); t = np.concatenate([[1], w, [0]]) ** g
                fast_mesh("trail", V, F, m, {"t": np.repeat(t, 16)}, parent=sp)
            c = (R * math.cos(k * math.pi), R * math.sin(k * math.pi), 0)
            K.ico(0.036 * e, c, el, 4, sp); K.ico(0.105 * e, c, hal, 4, sp)
        rings.append((sp, turns, ph))
    fit_ball((0, 0, 1.0), 1.0)

    def anim(u):
        nuc.rotation_euler = (0.25 * math.sin(TAU * u), 0.2 * math.cos(TAU * u), TAU * u)
        for sp, turns, ph in rings:
            sp.rotation_euler = (0, 0, TAU * (turns * u + ph))
    return anim


@prop("dna", loop=True, frames=120, ground=False, tags="DNA double helix turning", cam=dict(height=1.0, look=(0, 0, 1)))
def dna():
    hold = K.empty((0, 0, 1.0)); hold.rotation_euler = (0, math.radians(36), 0); spin = K.empty((0, 0, 0), hold)
    n, turns, R, L = 24, 2.0, 0.40, 2.70                        # base pairs, twists, radius, length
    minor = math.radians(140)                                  # the two strands are not opposite: wide and narrow groove
    zz = np.linspace(-L / 2, L / 2, 420).astype(F32); tint = dict(A=(0.60, 0.075, 0.035), T=(0.66, 0.36, 0.045), G=(0.030, 0.27, 0.12), C=(0.030, 0.13, 0.40))
    ang = lambda z: TAU * turns * z / L                        # noqa: E731
    s = Sh("strand", rough=0.30, sss=0.4, coat=0.5, coat_rough=0.12, wear=0.05)
    s.set("Base Color", s.mix(s.attr("k", True), (0.045, 0.085, 0.17), (0.20, 0.29, 0.42))); s.set("Subsurface Radius", (0.4, 0.6, 1.0)); s.set("Subsurface Scale", 0.05)
    s.bump(s.noise(60, 4, 0.6), 0.12, 0.01)
    pts = {}
    for q, off in ((0, -minor / 2), (1, minor / 2)):
        c = np.stack([R * np.cos(ang(zz) + off), R * np.sin(ang(zz) + off), zz], 1)
        T = np.gradient(c, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.stack([np.cos(ang(zz) + off), np.sin(ang(zz) + off), 0 * zz], 1); B = np.cross(T, N)
        m = 40; a = np.arange(m) * TAU / m
        ph = (zz / L + 0.5) * n * TAU                          # one phosphate bulge per base pair
        V = np.concatenate([c[:, None] + (N[:, None] * np.cos(a)[None, :, None] * (0.066 + 0.017 * np.cos(ph))[:, None, None]
                                          + B[:, None] * np.sin(a)[None, :, None] * (0.094 + 0.013 * np.cos(ph + 0.8))[:, None, None])]).reshape(-1, 3)
        V = V + noise3(V * 17, q)[:, None] * 0.006 * np.repeat(N, m, 0)
        k = np.arange(len(zz) - 1)[:, None] * m; j = np.arange(m)[None]; j2 = (j + 1) % m
        F = np.stack([k + j, k + j2, k + m + j2, k + m + j], -1).reshape(-1, 4)
        cap = [np.array([[0, 0, 0, 0]])] ; e = (len(zz) - 1) * m
        V = np.concatenate([V, c[:1] - T[:1] * 0.05, c[-1:] + T[-1:] * 0.05]); w = len(V)
        tri = np.concatenate([np.stack([np.full(m, w - 2), (np.arange(m) + 1) % m, np.arange(m)], 1), np.stack([np.full(m, w - 1), e + np.arange(m), e + (np.arange(m) + 1) % m], 1)])
        kk = np.concatenate([np.repeat(0.5 + 0.5 * np.cos(ph), m), [0.5, 0.5]])
        fast_mesh("strand", V, [F, tri], s.m, {"k": kk}, parent=spin)
        P = (np.arange(n) + 0.5) / n * L - L / 2
        pts[q] = np.stack([R * np.cos(ang(P) + off), R * np.sin(ang(P) + off), P], 1)
    # base pairs: two flat rounded pieces that meet in the middle, held by hydrogen bonds
    seq = "ATGCCGTAACGTGATCGACTTACG"; pair = dict(A="T", T="A", G="C", C="G")

    def f(P):
        x, y, z = P.T
        return smax(np.sqrt(np.clip(np.abs(y) - 0.030, 0, None) ** 2 + np.clip(np.abs(z) - 0.004, 0, None) ** 2) - 0.026, np.abs(x) - 0.5, 0.05)
    BV, BF = sdf_mesh(f, (-0.55, -0.075, -0.05), (0.55, 0.075, 0.05), 0.008, slack=1.6)
    BV[:, 0] += 0.5
    b = Sh("bases", rough=0.28, sss=0.35, coat=0.6, coat_rough=0.1, wear=0.05); b.set("Base Color", b.attr("Col")); b.set("Subsurface Radius", (1, 0.6, 0.5)); b.set("Subsurface Scale", 0.03)
    A = pts[0]; Bp = pts[1]; W, G, C = [], [], []
    for i in range(n):
        mid = (A[i] + Bp[i]) / 2; cut = 0.56 if seq[i] in "AG" else 0.44
        for p, q, letter, ln in ((A[i], Bp[i], seq[i], cut), (Bp[i], A[i], pair[seq[i]], 1 - cut)):
            d = q - p; full = np.linalg.norm(d); X = d / full; Z = np.array((0, 0, 1.0)); Y = np.cross(Z, X)
            M = np.stack([X, Y, Z], 1); v = BV.copy(); v[:, 0] *= full * ln - 0.012
            W.append(v @ M.T + p); G.append(BF + len(BV) * len(G)); C.append(np.tile(np.array(tint[letter]), (len(BV), 1)))
    fast_mesh("bases", np.concatenate(W), np.concatenate(G), b.m, {"Col": np.concatenate(C)}, parent=spin)
    fit_to((-1.02, 0, -0.20), (1.02, 0, 2.20))

    def anim(u):
        spin.rotation_euler = (0, 0, TAU * u)
    return anim


# ================================================================== microscopic life
@prop("blood", loop=True, frames=120, ground=False, tags="red blood cells tumbling", cam=dict(height=1.4, look=(0, 0, 1)))
def blood():
    # the measured outline of a red blood cell (Evans and Fung), laid over a ball
    B, F = ico_np(6); q2 = B[:, 0] ** 2 + B[:, 1] ** 2; base = B.copy()
    base[:, 2] = B[:, 2] * 0.5 * (0.81 + 7.83 * q2 - 4.39 * q2 ** 2) / 3.91
    s = Sh("redcell", (0.42, 0.012, 0.010), rough=0.44, sss=0.6, coat=0.12, coat_rough=0.25)
    rim = s.facing(0.35)
    s.set("Base Color", s.mix(rim, s.mix(s.noise(9, 4), (0.30, 0.005, 0.005), (0.46, 0.014, 0.010)), (0.70, 0.045, 0.030)))
    s.set("Subsurface Radius", (1.0, 0.10, 0.06)); s.set("Subsurface Scale", 0.10); s.bump(s.noise(38, 5, 0.6), 0.16, 0.02)
    s.set("Sheen Weight", 0.25); s.set("Sheen Tint", (1.0, 0.35, 0.28))
    rng = random.Random(4); cells = []
    spots = [(-0.02, -0.55, 0.98, 0.50), (-0.78, 0.05, 1.42, 0.44), (0.74, -0.02, 1.50, 0.45), (0.82, 0.10, 0.52, 0.43), (-0.74, -0.05, 0.46, 0.45),
             (0.02, 0.62, 1.86, 0.40), (0.06, 0.75, 0.16, 0.38), (-1.30, 0.75, 0.95, 0.36), (1.42, 0.85, 1.02, 0.36)]
    for k, (x, y, z, r) in enumerate(spots):
        b1, b2 = rng.uniform(-0.10, 0.14), rng.uniform(-0.05, 0.08)
        V = base.copy(); V[:, 2] += b1 * V[:, 0] ** 2 + b2 * V[:, 0] * V[:, 1]
        V *= 1 + 0.035 * noise3(B * 1.3, k)[:, None]
        o = fast_mesh("rbc", V * r, F, s.m); o.location = (x, y, z); o.rotation_mode = "QUATERNION"
        ax = Vector((rng.uniform(-1, 1), rng.uniform(-0.5, 0.5), rng.uniform(-1, 1))).normalized()
        q0 = Euler((rng.uniform(0.9, 1.9) if k else 1.15, rng.uniform(-0.5, 0.5) if k else 0.35, 0)).to_quaternion()
        cells.append((o, ax, q0, rng.random(), 1 if rng.random() < 0.5 else -1))
    fit_to((-1.45, 0, 0.0), (1.50, 0, 2.08))

    def anim(u):
        from mathutils import Quaternion
        for k, (o, ax, q0, ph, d) in enumerate(cells):
            x, y, z, r = spots[k]; a = TAU * (u + ph)
            o.rotation_quaternion = Quaternion(ax, d * TAU * u) @ q0
            o.location = (x + 0.035 * math.sin(a), y, z + 0.05 * math.cos(a))
    return anim


@prop("virus", swing=30, ground=False, tags="virus with spike proteins", cam=dict(height=1.4, look=(0, 0, 1)))
def virus():
    B, F = ico_np(7); rng = np.random.default_rng(3); c = np.array((0, 0, 1.0), F32); R = 0.66
    d1, d2 = worley(B * 13, 1); lump = fbm(B * 2.2, 4, seed=3)
    bead = np.clip(1 - d1 * 1.25, 0, 1) ** 0.7
    V = B * (R + 0.035 * lump + 0.030 * bead + 0.010 * fbm(B * 24, 3, seed=9))[:, None]
    s = Sh("envelope", rough=0.46, sss=0.45, coat=0.25, coat_rough=0.25)
    t = s.attr("bead", True); n = s.noise(5, 5)
    col = s.mix(t.step(0.05, 0.85), (0.085, 0.10, 0.12), (0.42, 0.43, 0.42)); col = s.mix(n.step(0.35, 0.7) * 0.55, col, (0.30, 0.20, 0.24))
    s.set("Base Color", col); s.set("Subsurface Radius", (0.9, 0.5, 0.45)); s.set("Subsurface Scale", 0.06); s.bump(s.noise(70, 4, 0.6), 0.35, 0.01)
    fast_mesh("envelope", V + c, F, s.m, {"bead": bead})
    # one spike protein: a stalk and a crown of three twisted lobes, like the real trimer
    def f(P):
        x, y, z = P.T; tw = 1.9 * z / 0.3; X = np.stack([x * np.cos(tw) - y * np.sin(tw), x * np.sin(tw) + y * np.cos(tw), z], 1)
        d = d_tube(P, [(0, 0, -0.06), (0, 0, 0.10), (0, 0, 0.17)], [0.020, 0.015, 0.024])
        for k in range(3):
            a = TAU * k / 3; ux, uy = math.cos(a), math.sin(a)
            d = smin(d, d_ell(X, (0.030 * ux, 0.030 * uy, 0.185), (0.030, 0.030, 0.062)), 0.022)
            d = smin(d, d_ell(X, (0.054 * ux, 0.054 * uy, 0.245), (0.040, 0.040, 0.034)), 0.016)
            d = smin(d, d_ell(X, (0.026 * math.cos(a + 0.9), 0.026 * math.sin(a + 0.9), 0.275), (0.026, 0.026, 0.028)), 0.012)
        return d - 0.0035 * noise3(P * 60, 2)
    SV, SF = sdf_mesh(f, (-0.13, -0.13, -0.07), (0.13, 0.13, 0.33), 0.0075, polish=1)
    n = 74; dirs = fib_sphere(n) + rng.normal(scale=0.055, size=(n, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    tilt = dirs + rng.normal(scale=0.13, size=(n, 3))
    W, G = scatter(SV, SF, dirs * (R + 0.01) + c, frames(tilt, rng.uniform(0, TAU, n)), rng.uniform(0.92, 1.10, n))
    q = Sh("spike", rough=0.38, sss=0.5, coat=0.35, coat_rough=0.2)
    h = q.attr("h", True); v = q.attr("v", True)
    q.set("Base Color", q.mix(h.step(0.05, 0.75), (0.20, 0.018, 0.020), q.mix(v, (0.52, 0.030, 0.022), (0.62, 0.085, 0.035))))
    q.set("Subsurface Radius", (1, 0.25, 0.15)); q.set("Subsurface Scale", 0.05); q.bump(q.noise(90, 3, 0.6), 0.25, 0.008)
    fast_mesh("spikes", W, G, q.m, {"h": np.tile(np.clip(SV[:, 2] / 0.3, 0, 1), n), "v": np.repeat(rng.random(n), len(SV))})
    # small membrane proteins between the spikes
    m = 150; dirs = fib_sphere(m) + rng.normal(scale=0.05, size=(m, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    P3 = np.concatenate([dirs + 0.030 * rng.normal(size=(m, 3)) * k for k in (0.4, 0.8, 1.0)]); P3 /= np.linalg.norm(P3, axis=1, keepdims=True)
    ball_cloud("mprot", P3 * (R + 0.026) + c, rng.uniform(0.016, 0.026, len(P3)), np.tile(np.array([(0.52, 0.27, 0.06)]), (len(P3), 1)) * rng.uniform(0.7, 1.15, (len(P3), 1)),
               gloss_balls("mprotm", 0.4, 0.4, 0.03, 0.2), 3)
    fit_ball(c, 0.99)


@prop("cell", swing=30, ground=False, tags="human cell, see-through membrane, nucleus", cam=dict(height=1.6, look=(0, 0, 1)))
def cell():
    c = np.array((0, 0, 1.0), F32); B, F = ico_np(7); rng = np.random.default_rng(8)
    d1, _ = worley(B * 7.5, 2); pit = np.clip(1 - d1, 0, 1)
    V = B * (0.95 + 0.045 * fbm(B * 1.5, 4, seed=4) + 0.022 * pit ** 1.5 + 0.007 * noise3(B * 22, 5))[:, None]
    s = Sh("membrane", (0.20, 0.45, 0.62), rough=0.22, sss=0.0, coat=0.6, coat_rough=0.08); f = s.facing(0.42)
    s.set("Base Color", s.mix(f, (0.30, 0.55, 0.66), (0.10, 0.30, 0.48))); s.bump(s.noise(26, 5, 0.6), 0.35, 0.015)
    body = s.node("AddShader", {0: s.b.outputs[0], 1: s.node("BsdfTranslucent", {"Color": (0.20, 0.42, 0.55)})})
    s.surface(s.node("MixShader", {0: (f ** 1.7 * 0.86 + 0.09).clip(), 1: s.node("BsdfTransparent", {"Color": (0.86, 0.95, 1.0)}), 2: body}))
    o = fast_mesh("membrane", V + c, F, s.m, {"p": pit})
    # nucleus with pores, and the dark nucleolus shining through
    nc = np.array((0.10, -0.06, 1.06), F32); d1, _ = worley(B * 9, 5)
    NV = B * (0.40 + 0.022 * fbm(B * 2.5, 4, seed=6) - 0.012 * np.clip(1 - d1 * 1.9, 0, 1))[:, None]
    n = Sh("nucleus", rough=0.38, sss=0.6, coat=0.3, coat_rough=0.2); k = n.noise(5, 5, 0.6)
    spot = n.node("VectorMath", {0: n.obj(), 1: (0.02, -0.40, 1.16)}, 1, operation="DISTANCE")
    n.set("Base Color", n.mix(spot.step(0.06, 0.24), (0.11, 0.012, 0.10), n.mix(k.step(0.35, 0.65), (0.25, 0.035, 0.25), (0.40, 0.085, 0.34))))
    n.set("Subsurface Radius", (0.9, 0.3, 0.7)); n.set("Subsurface Scale", 0.10); n.bump(n.noise(34, 4, 0.6), 0.3, 0.012)
    fast_mesh("nucleus", NV + nc, F, n.m)
    # folded membranes around the nucleus (endoplasmic reticulum), mitochondria, small bubbles
    er = Sh("er", (0.42, 0.13, 0.14), rough=0.42, sss=0.5, coat=0.2); er.set("Subsurface Radius", (1, 0.4, 0.3)); er.set("Subsurface Scale", 0.05)

    def g(P):
        q = P - nc; r = np.sqrt((q * q).sum(1)); u = q / (r[:, None] + 1e-6)
        w = noise3(u * 2.6, 3) + 0.5 * noise3(u * 5.5, 4); t = r + 0.045 * w
        lay = np.minimum.reduce([np.abs(t - a) for a in (0.475, 0.535, 0.595)]) - 0.012
        gate = 0.10 - (u @ np.array((-0.55, -0.55, -0.62), F32) + 0.35 * noise3(u * 3.1, 9) - 0.42) * 0.35
        return smax(lay, gate - 0.10 + 0.03, 0.03)
    EV, EF = sdf_mesh(g, nc - 0.7, nc + 0.7, 0.013, slack=2.0, polish=0); fast_mesh("er", EV, EF, er.m)
    mt = Sh("mito", (0.58, 0.17, 0.035), rough=0.38, sss=0.5, coat=0.35); mt.set("Subsurface Radius", (1, 0.4, 0.2)); mt.set("Subsurface Scale", 0.04)
    x, y, z = mt.xyz(); mt.bump(mt.noise(30, 2), 0.3, 0.02)
    IV, IF = ico_np(4); caps = IV.copy(); caps[:, 2] += np.sign(caps[:, 2]) * 1.15 * np.minimum(1, np.abs(caps[:, 2]) * 3); caps[:, 0] += 0.22 * caps[:, 2] ** 2 * 0.5
    pos = []
    while len(pos) < 15:
        p = rng.normal(size=3); p *= rng.uniform(0.60, 0.76) / np.linalg.norm(p)
        if np.linalg.norm(p + c - nc) > 0.58 and all(np.linalg.norm(p - q) > 0.24 for q in pos):
            pos.append(p)
    W, G = scatter(caps, IF, np.array(pos) + c, frames(rng.normal(size=(len(pos), 3))), rng.uniform(0.050, 0.064, len(pos)))
    fast_mesh("mito", W, G, mt.m)
    p = rng.normal(size=(90, 3)); p *= (rng.uniform(0.62, 0.84, 90) / np.linalg.norm(p, axis=1))[:, None]
    p = p[np.linalg.norm(p + c - nc, axis=1) > 0.52]; w = rng.random(len(p))[:, None]
    ball_cloud("vesicles", p + c, rng.uniform(0.014, 0.042, len(p)), (0.10, 0.36, 0.32) * (1 - w) + (0.55, 0.42, 0.12) * w, gloss_balls("vesicle", 0.25, 0.5, 0.03), 3)
    K.point((-0.3, -0.5, 1.6), 6, (1, 0.95, 0.9), 0.2)
    fit_ball(c, 1.0)


@prop("antibody", swing=30, ground=False, tags="antibody, Y shaped protein", cam=dict(height=1.0, look=(0, 0, 1)))
def antibody():
    def rot2(p, a):
        return (p[0] * math.cos(a) + p[2] * math.sin(a), p[1], -p[0] * math.sin(a) + p[2] * math.cos(a))
    heavy, light, tips = [], [], []
    for s in (-1, 1):                                          # stem: two chains side by side
        heavy += [((0.145 * s, 0.04 * s, 0.30), (0.165, 0.155, 0.215)), ((0.150 * s, -0.05 * s, 0.68), (0.150, 0.145, 0.195))]
        a = s * math.radians(52); base = np.array((0.10 * s, 0, 1.02))
        for ch, side, dy in ((heavy, 1, 0.05), (light, -1, -0.05)):   # arms: heavy and light chain
            for t, r in ((0.27, 0.185), (0.66, 0.190)):
                p = np.array(rot2((-side * s * 0.125, dy, t), a)) + base; ch.append((tuple(p), (r * 0.92, r * 0.9, r * 1.08)))
        for side in (-1, 1):
            tips.append(np.array(rot2((side * 0.09, 0, 0.86), a)) + base)

    def chain(P, parts):
        d = np.full(len(P), 9, F32)
        for c, r in parts:
            d = smin(d, d_ell(P, c, r), 0.06)
        return d

    def f(P):
        d = smin(chain(P, heavy), chain(P, light), 0.03)
        for s in (-1, 1):
            d = smin(d, d_tube(P, [(0.08 * s, 0.02 * s, 0.80), (0.055 * s, 0.03 * s, 0.93), (0.13 * s, 0.01, 1.06), (0.24 * s, 0.0, 1.16)], 0.042), 0.05)
        return d
    V, F = sdf_mesh(f, (-1.15, -0.35, 0.0), (1.15, 0.35, 1.95), 0.0125)
    N = normals(V, F); d1, _ = worley(V * 13.5, 3); d2, _ = worley(V * 27, 4)      # the bumps are single amino acids and atoms
    lump = np.clip(1 - d1 * 1.15, 0, 1) ** 0.75; fine = np.clip(1 - d2 * 1.15, 0, 1)
    dh, dl = chain(V, heavy), chain(V, light); hot = np.min([np.linalg.norm(V - t, axis=1) for t in tips], 0)
    V = V + N * (0.052 * lump + 0.012 * fine - 0.02)[:, None]
    s = Sh("protein", rough=0.40, sss=0.45, coat=0.3, coat_rough=0.2); k = s.attr("k", True); L = s.attr("light", True)
    col = s.mix(L.step(-0.012, 0.012), (0.075, 0.21, 0.40), (0.17, 0.42, 0.44)); col = s.mix(s.attr("hot", True), col, (0.68, 0.24, 0.035))
    s.set("Base Color", s.mix(k.step(0.0, 0.8), s.mix(0.62, col, (0.01, 0.015, 0.03)), col))
    s.set("Subsurface Radius", (0.7, 0.7, 0.8)); s.set("Subsurface Scale", 0.05); s.bump(s.noise(80, 3), 0.15, 0.01)
    fast_mesh("antibody", V, F, s.m, {"k": lump * 0.8 + 0.2 * fine, "light": dh - dl, "hot": 1 - sstep(hot + 0.03 * noise3(V * 9), 0.13, 0.22)})
    fit_to((-1.03, 0, 0.05), (1.03, 0, 1.88))


def salt_grain(rng, twin):
    """One table-salt crystal about 1 unit big: a cube with blunt edges, broken corners, stepped faces; twin = two or three grown together."""
    parts = []
    for k in range(rng.integers(2, 4) if twin else 1):
        h = rng.uniform(0.40, 0.52, 3) * (1 if k == 0 else rng.uniform(0.45, 0.75)); c = np.zeros(3) if k == 0 else rng.choice((-1, 1), 3) * rng.uniform(0.18, 0.42, 3)
        R = np.eye(3) if k == 0 or rng.random() < 0.6 else np.array(Euler(rng.uniform(-0.5, 0.5, 3)).to_matrix()); parts.append((h.astype(F32), c.astype(F32), R.astype(F32)))
    chips = []
    for _ in range(rng.integers(1, 4)):                         # corners and edges knocked off
        v = rng.choice((-1, 1), 3) * rng.uniform(0.45, 1, 3) * (rng.random(3) > 0.2); v = v if np.abs(v).sum() > 0 else np.ones(3); v = v / np.linalg.norm(v)
        chips.append((v.astype(F32), float(np.abs(v * parts[0][0]).sum() - rng.uniform(0.04, 0.11))))
    ax = int(rng.integers(0, 3)); sg = rng.choice((-1, 1)); seed = int(rng.integers(0, 90))
    turn = np.array(Euler(rng.uniform(0.25, 0.6, 3)).to_matrix(), F32)      # faces never lie along the grid cells (that gives speckles)

    def f(P):
        P = P @ turn
        d = None
        for h, c, R in parts:
            q = np.abs((P - c) @ R) - (h - 0.045); b = np.sqrt((np.maximum(q, 0) ** 2).sum(1)) + np.minimum(q.max(1), 0) - 0.045
            d = b if d is None else smin(d, b, 0.02)
        for v, o in chips:
            d = smax(d, P @ v - o + 0.05 * noise3(P * 5, seed), 0.03)
        w = np.abs(np.delete(P, ax, 1)).max(1); top = P[:, ax] * sg - (parts[0][0][ax] - 0.035 * (w < 0.30))      # shallow step in one face
        d = smax(d, top, 0.02) if not twin else d
        return d + 0.006 * noise3(P * 3.5, seed + 1) + 0.003 * noise3(P * 11, seed + 2)
    V, F = sdf_mesh(f, (-0.95,) * 3, (0.95,) * 3, 0.034)
    return V @ turn, F


@prop("crystal", swing=24, yaw=12, tags="heap of salt crystals, cubic grains", fit=1.0, cam=dict(height=2.9, look=(0, 0, 0.4)))
def crystal():
    smooth_noise(); bpy.context.scene.cycles.film_transparent_glass = False      # milky stuff: no sharp holes to the video behind
    rng = np.random.default_rng(8)
    s = Sh("salt", (0.96, 0.975, 0.99), rough=0.2, sss=1.0, trans=0.50, ior=1.33, spec=0.9)
    s.set("Subsurface Radius", (1, 1, 1)); s.set("Subsurface Scale", 0.10)
    clr = (s.attr("clear", True) - s.noise(2.6, 4, 0.6).step(0.36, 0.70) * 0.30).clip(); s.set("Transmission Weight", clr)      # some grains clear, some milky, clouds inside
    s.set("Emission Color", (0.80, 0.90, 1.0)); s.set("Emission Strength", clr * 0.16); s.m.cycles.emission_sampling = "NONE"   # light wandering about inside the heap
    s.set("Roughness", s.noise(7, 5, 0.7).step(0.36, 0.70, 0.05, 0.30)); s.bump(s.noise(16.0, 5, 0.6), 0.08, 0.02)
    import bmesh
    shapes, hulls = [], []
    for k in range(11):
        V, F = salt_grain(rng, k % 3 == 2); shapes.append((V, F))
        bm = bmesh.new()                                       # simple hull of the grain, for the fall
        for v in V[np.unique(np.argmax(V @ fib_sphere(90).T, 0))]:
            bm.verts.new(v)
        bmesh.ops.convex_hull(bm, input=bm.verts); me = D.meshes.new("hull"); bm.to_mesh(me); bm.free(); hulls.append(me)
    # poured in layers, nothing touching at the start; they tumble into a heap inside a ring, then the ring is lifted away
    size = np.sort(np.clip(rng.lognormal(-1.58, 0.36, 100), 0.11, 0.33))[::-1]; size = np.concatenate([rng.permutation(size[:80]), size[80:]]); obs, which, z, k = [], [], 0.05, 0
    while k < len(size):
        m = 5 if size[k:k + 25].max() < 0.23 else 4; q = float(size[k:k + m * m].max()); step = q * 1.45; z += step * 0.5
        for i in range(m * m):
            if k < len(size):
                w = k % 11; o = K.link(D.objects.new("hull", hulls[w])); o.scale = (size[k],) * 3; o.rotation_euler = tuple(rng.uniform(-3, 3, 3)); obs.append(o); which.append(w); k += 1
                o.location = ((i % m - (m - 1) / 2) * step, (i // m - (m - 1) / 2) * step, z)
        z += step * 0.5
    bpy.context.view_layer.update()
    wall = K.lathe([(1.02, -0.2), (1.02, 9), (1.5, 9), (1.5, -0.2), (1.02, -0.2)], seg=32)
    settle(obs, 64, (wall,), friction=0.5, bounce=0.0); D.objects.remove(wall, do_unlink=True)
    keep = [(o, w) for o, w in zip(obs, which) if o.matrix_world.translation.z < 0.95 * (1 - math.hypot(*o.matrix_world.translation[:2]) / 0.92) + 0.02]
    for o in set(obs) - {q[0] for q in keep}:                    # only what lies inside a cone stays: a heap, not a drum
        D.objects.remove(o, do_unlink=True)
    obs, which = [q[0] for q in keep], [q[1] for q in keep]
    settle(obs, 80, friction=1.0, bounce=0.0)
    parts = []
    for o, w in zip(obs, which):
        M = np.array(o.matrix_world, F32); D.objects.remove(o, do_unlink=True)
        if math.hypot(M[0, 3], M[1, 3]) < 1.15:                # the odd one that rolled far away is left out
            parts.append((shapes[w][0] @ M[:3, :3].T + M[:3, 3], shapes[w][1], rng.uniform(0.55, 1.0)))
    V, F, clr = join_np(parts); fast_mesh("salt", V, F, s.m, {"clear": clr}, sharp=40)
    n = 60; a = rng.uniform(0, TAU, n); d = rng.uniform(0.75, 1.22, n); sc = rng.uniform(0.022, 0.065, n)       # crumbs
    V, F = salt_grain(rng, False)
    W, G = scatter(V, F, np.stack([d * np.cos(a), d * np.sin(a) * 0.85, sc * 0.46], 1), frames(np.tile((0, 0, 1.0), (n, 1)), rng.uniform(0, TAU, n)), sc)
    fast_mesh("crumbs", W, G, s.m, {"clear": np.full(len(W), 0.5, F32)})["nofit"] = 1


# ================================================================== medicine
def capsule_grains(n, r, inside, gravity, seed=0, steps=160):
    """Little balls packed by their own weight: inside(P) pushes points back into the container."""
    rng = np.random.default_rng(seed); p = inside(rng.uniform(-1, 1, (n, 3))); g = np.asarray(gravity)
    for k in range(steps):
        p = p + g * (1 - k / steps)
        for _ in range(2):
            d = p[:, None] - p[None]; L = np.sqrt((d * d).sum(2)) + np.eye(n); push = np.clip(r[:, None] + r[None] - L, 0, None) * (1 - np.eye(n))
            p = p + (d / L[..., None] * push[..., None]).sum(1) * 0.36
            p = inside(p)
    return p


@prop("pill", swing=24, yaw=-6, tags="capsule with granules and two tablets", cam=dict(height=3.3, look=(0, 0, 0.3)))
def pill():
    cap = K.empty((0.02, 0.22, 0.285)); cap.rotation_euler = (0, 0, math.radians(24)); R, x0, x1 = 0.285, -0.98, 0.92

    def half(r, end, start, m, sgn, wall=0.013):              # one gelatine half, open at one side; wall=0: a single thin skin
        arc = [(r * math.sin(a), end - sgn * (r - r * math.cos(a))) for a in np.linspace(0, math.pi / 2, 22)]
        if not wall:
            o = K.lathe(arc + [(r, start)], m=m, seg=128, smooth=180, parent=cap); o.rotation_euler = (0, math.pi / 2, 0); return o
        out = arc + [(r, start - sgn * -0.004), (r - 0.003, start)]
        inn = [(max(0, q - wall), z - sgn * wall * (1 if q < r * 0.9 else 0)) for q, z in arc[::-1]]
        o = K.lathe(out + [(r - wall, start)] + inn, m=m, seg=128, smooth=50, parent=cap); o.rotation_euler = (0, math.pi / 2, 0)
        return o
    half(R - 0.012, x0, 0.0, air_glass("gelclear", 0.05, 0.62, 2.6, 0.0, (0.86, 0.92, 0.95)), -1, 0)
    g = Sh("gelred", (0.40, 0.012, 0.018), rough=0.20, coat=0.6, coat_rough=0.12, sss=0.3, bump=(3.0, 0.05), wear=0.04); g.set("Subsurface Radius", (1, 0.2, 0.15)); g.set("Subsurface Scale", 0.05)
    half(R, x1, -0.05, g.m, 1)
    K.torus(R - 0.0015, 0.0035, (0.62, 0, 0), g.m, "X", cap); K.torus(R - 0.0015, 0.0035, (0.60, 0, 0), g.m, "X", cap)
    shine = air_glass("gelshine", 0.0, 0.0, 3, 0.0)            # soft long highlight along the clear half
    s = Sh("gelshine"); x, y, z = s.xyz(s.node("TexCoord", out="Normal")); w = s.xyz(s.obj())[2]
    k = (s.node("VectorMath", {0: s.geo("Normal"), 1: (-0.28, -0.52, 0.80)}, operation="DOT_PRODUCT", out="Value")).step(0.955, 0.995) * 0.62 * s.node("LightPath", out="Is Camera Ray")
    s.surface(s.node("MixShader", {0: k, 1: s.node("BsdfTransparent", {"Color": (1, 1, 1)}), 2: s.node("Emission", {"Color": (1, 1, 1), "Strength": 2.4})})); s.m.cycles.emission_sampling = "NONE"
    half(R - 0.010, x0, -0.055, s.m, -1, 0)
    n = 430; rng = np.random.default_rng(2); r = rng.uniform(0.030, 0.043, n); rin = R - 0.018

    def inside(p):
        x = np.clip(p[:, 0], x0 + 0.02 + r, 0.40); ax = np.clip(x, x0 + R, 9)
        q = p - np.stack([ax, 0 * x, 0 * x], 1); q[:, 0] = x - ax; L = np.linalg.norm(q, axis=1) + 1e-9; lim = rin - r
        q *= np.minimum(1, lim / L)[:, None]
        return np.stack([ax + q[:, 0], q[:, 1], q[:, 2]], 1)
    p = capsule_grains(n, r, inside, (0, 0, -0.012), 2, 90)
    pal = np.array([(0.80, 0.77, 0.70), (0.80, 0.77, 0.70), (0.82, 0.34, 0.035), (0.62, 0.05, 0.035), (0.80, 0.62, 0.16)])
    gr = Sh("granule", rough=0.52, sss=0.35, bump=(70, 0.3)); gr.set("Base Color", gr.attr("Col")); gr.set("Subsurface Scale", 0.02)
    ball_cloud("granules", p, r, pal[rng.integers(0, 5, n)], gr.m, 3, cap)
    # tablets: pressed powder, a little rough and speckled, with a break line
    t = Sh("tablet", (0.70, 0.69, 0.655), rough=0.72, sss=0.12, spec=0.25); o = t.obj(); sp = t.noise(46, 2, 0.5, vec=o).step(0.62, 0.70); gn = t.noise(75, 4, 0.7, vec=o)
    t.set("Base Color", t.mix(sp, t.mix(gn, (0.62, 0.61, 0.575), (0.75, 0.74, 0.71)), (0.47, 0.44, 0.38))); t.set("Subsurface Radius", (1, 1, 1)); t.set("Subsurface Scale", 0.02)
    t.bump(gn * 0.7 + t.vor(60, vec=o) * 0.5, 0.42, 0.012)

    def f(P):
        q = np.sqrt(P[:, 0] ** 2 + P[:, 1] ** 2)
        d = smax(np.abs(P[:, 2]) - (0.088 + 0.042 * np.clip(1 - (q / 0.40) ** 2, 0, 1)), q - 0.40, 0.03)
        return smax(d, -(np.sqrt(P[:, 0] ** 2 + (np.abs(P[:, 2]) - 0.150) ** 2 * 0.55) - 0.050), 0.008)
    V, F = sdf_mesh(f, (-0.44, -0.44, -0.16), (0.44, 0.44, 0.16), 0.0085)
    a = fast_mesh("tablet", V, F, t.m); A = np.array((-0.20, -0.72, -float(V[:, 2].min())), F32); a.location = A; a.rotation_euler = (0, 0, 0.9)
    # the second one stands with its edge on the floor and leans on the rim of the first: slide it in until they just touch
    side = np.array((0.80, -0.60, 0)); Rb = Matrix.Rotation(math.radians(27), 3, Vector((-side[1], side[0], 0))) @ Matrix.Rotation(1.15, 3, "Z")
    W = V @ np.array(Rb, F32).T; low = -float(W[:, 2].min()); Ra = np.array(Matrix.Rotation(0.9, 3, "Z"), F32); lo, hi = 0.0, 0.9
    for _ in range(14):
        m = (lo + hi) / 2; q = (W + (side * m + (0, 0, low - A[2])).astype(F32)) @ Ra
        lo, hi = (lo, m) if float(f(q).min()) > 0.0008 else (m, hi)
    b = fast_mesh("tablet", W + np.array((A[0] + side[0] * hi, A[1] + side[1] * hi, low), F32), F, t.m)


def syringe_scale():
    """Printed marks, 0 to 5 mL, drawn big enough to be read on a phone."""
    from PIL import Image, ImageDraw, ImageFont
    W, H = 640, 2400; im = Image.new("RGBA", (W, H), (14, 20, 34, 0)); d = ImageDraw.Draw(im); ink = (14, 20, 34, 255)
    ft = next((p for p in K.FONT_FILES["bold"] if os.path.exists(p)), None); f = ImageFont.truetype(ft, 230) if ft else ImageFont.load_default(230)
    for k in range(11):
        y = 100 + k * (H - 200) / 10; big = k % 2 == 0
        d.rounded_rectangle((40, y - 14, 40 + (330 if big else 190), y + 14), 8, fill=ink)
        if big and k:
            d.text((500, y), str(k // 2), font=f, fill=ink, anchor="mm")
    return np.asarray(im, F32) / 255


@prop("syringe", swing=18, yaw=-8, tags="syringe and vaccine vial", cam=dict(height=1.8, look=(0, 0, 0.95)))
def syringe():
    smooth_noise()
    # ---- vial
    v = K.empty((-0.20, 0.02, 0)); gl = air_glass("vialglass", 0.035, 0.70, 3.0, 0.55); straw = (0.95, 0.77, 0.34)
    out = K.smooth_profile([(0.0, 0.028), (0.18, 0.024), (0.252, 0.008), (0.288, 0.035), (0.292, 0.09), (0.292, 0.70), (0.290, 0.76), (0.262, 0.835), (0.180, 0.888), (0.152, 0.915), (0.150, 0.955)], 7)
    K.lathe(out, m=gl, smooth=80, parent=v); lq = soft_liquid("vaccine", straw, 0.30, 0.34); top = soft_liquid("liquidtop", (1.0, 0.93, 0.72), 0.42, 0.10)
    K.lathe([(0.0, 0.052), (0.18, 0.050), (0.245, 0.045), (0.268, 0.075), (0.274, 0.10), (0.274, 0.700)], m=lq, smooth=60, parent=v)
    K.lathe([(0.0, 0.690), (0.24, 0.690), (0.262, 0.694), (0.274, 0.704)], m=top, smooth=60, parent=v)      # the surface, climbing a little up the glass
    K.torus(0.2725, 0.0038, (0, 0, 0.703), soft_liquid("meniscus", (1.0, 0.95, 0.80), 0.75, 0.0), "Z", v)
    K.lathe([(0.0, 0.93), (0.155, 0.93), (0.205, 0.945), (0.212, 0.955), (0.212, 1.075), (0.204, 1.090), (0.19, 1.094), (0.0, 1.094)], m=K.brushed(), smooth=40, parent=v)
    for z in (0.968, 1.058):
        K.torus(0.2105, 0.004, (0, 0, z), K.brushed(), "Z", v)
    K.lathe([(0.0, 1.085), (0.196, 1.085), (0.206, 1.095), (0.206, 1.135), (0.196, 1.148), (0.15, 1.150), (0.145, 1.143), (0.0, 1.143)], m=K.plastic("cap", (0.025, 0.16, 0.42), 0.32), smooth=40, parent=v)
    lab = K.image_mat("viallabel", TEX + "nat_vial.png", rough=0.42, coat=0.15); n = 90; a = np.radians(np.linspace(-90 - 148, -90 + 148, n + 1)); r = 0.2945
    V = np.array([(r * math.cos(t), r * math.sin(t), z) for z in (0.075, 0.590) for t in a]); F = np.array([(k, k + 1, n + 2 + k, n + 1 + k) for k in range(n)])
    fast_mesh("label", V, F, lab, uv=[(k / n, z) for z in (0, 1) for k in range(n + 1)], parent=v)
    o = K.lathe([(0.0, 0.012), (0.27, 0.012), (0.27, 0.05), (0.0, 0.05)], m=K.rubber(), parent=v); o.visible_camera = o.visible_glossy = False      # clear things throw no shadow: this gives the vial its contact with the table
    # ---- syringe, built along z (needle up), leaning on the cap of the vial
    ang = math.radians(47.5); s = K.empty((1.13, -0.03, 0.135)); s.rotation_euler = (0, -ang, 0); L0, L1, R = 0.62, 2.02, 0.150
    pl = K.plastic("plunger", (0.78, 0.80, 0.82), 0.30); bar = air_glass("barrel", 0.085, 0.72, 2.6, 0.55, (0.84, 0.91, 0.95))
    out = [(R, L0), (R, L1 - 0.05), (R - 0.02, L1 - 0.012), (0.075, L1 + 0.02), (0.058, L1 + 0.03), (0.050, L1 + 0.15)]
    K.lathe(out, m=bar, smooth=60, parent=s)
    fl = K.extrude([(0.30 * math.copysign(abs(math.cos(t)) ** 0.8, math.cos(t)), 0.185 * math.copysign(abs(math.sin(t)) ** 0.75, math.sin(t))) for t in np.linspace(0, TAU, 80, endpoint=False)], 0.034,
                   K.mat("flange", (0.74, 0.79, 0.82), 0, 0.22, coat=0.5, sss=0.3, alpha=0.82), 0.010, holes=[[(0.134 * math.cos(t), 0.134 * math.sin(t)) for t in np.linspace(0, TAU, 60, endpoint=False)]], parent=s)
    fl.location = (0, 0, L0)
    scale = K.image_mat("syringescale", syringe_scale(), rough=0.5, alpha=True); a = np.radians(np.linspace(-90 - 62 - 1, -90 + 62 - 1, 41)); r = R + 0.0012
    V = np.array([(r * math.cos(t), r * math.sin(t), z) for z in (L0 + 0.16, L1 - 0.06) for t in a]); F = np.array([(k, k + 1, 42 + k, 41 + k) for k in range(40)])
    fast_mesh("scale", V, F, scale, uv=[(k / 40, z) for z in (0, 1) for k in range(41)], parent=s)
    zs = 1.16                                                # front of the rubber stopper
    rb = R - 0.0175
    K.lathe([(0, zs + 0.055), (0.05, zs + 0.045), (rb - 0.012, zs + 0.004), (rb, zs - 0.008), (rb, zs - 0.040), (rb - 0.012, zs - 0.052), (rb - 0.012, zs - 0.10), (rb, zs - 0.112), (rb, zs - 0.146), (rb - 0.014, zs - 0.156), (0, zs - 0.156)],
            m=K.rubber(), smooth=50, parent=s)
    li = R - 0.013
    K.lathe([(li, zs), (li, L1 - 0.065), (0.066, L1 + 0.004), (0.046, L1 + 0.02), (0.040, L1 + 0.12)], m=soft_liquid("vaccine2", straw, 0.38, 0.34), smooth=60, parent=s)
    K.torus(li - 0.002, 0.0035, (0, 0, zs + 0.004), soft_liquid("meniscus2", (1.0, 0.95, 0.80), 0.7, 0.0), "Z", s)
    for k in range(2):
        K.box(0.225, 0.020, zs - 0.16 - 0.04, (0, 0, (zs - 0.16 + 0.04) / 2), pl, 0.006, parent=s, rot=(0, 0, k * math.pi / 2 + 0.5))
    for z in (0.30, 0.58, 0.86):
        K.cyl(0.112, 0.014, (0, 0, z), pl, "Z", 0.004, parent=s)
    K.lathe([(0, 0), (0.175, 0), (0.190, 0.010), (0.190, 0.034), (0.178, 0.044), (0, 0.044)], (0, 0, 0), pl, smooth=40, parent=s)
    # needle hub and bevelled needle
    hub = Sh("hub", (0.90, 0.30, 0.03), rough=0.16, trans=0.55, ior=1.4, coat=0.5).m
    K.lathe([(0.0, L1 + 0.05), (0.072, L1 + 0.05), (0.082, L1 + 0.06), (0.082, L1 + 0.085), (0.070, L1 + 0.095), (0.060, L1 + 0.22), (0.034, L1 + 0.26), (0.028, L1 + 0.34), (0.018, L1 + 0.355), (0, L1 + 0.355)], m=hub, smooth=35, parent=s)
    for k in range(6):
        K.box(0.014, 0.012, 0.12, (0.069 * math.cos(k * TAU / 6), 0.069 * math.sin(k * TAU / 6), L1 + 0.155), hub, 0.004, parent=s, rot=(0, 0, k * TAU / 6))
    n = 28; a = np.arange(n) * TAU / n; r, ri, z0, z1 = 0.0125, 0.0078, L1 + 0.30, L1 + 1.02
    ring = lambda q, z, sl: np.stack([q * np.cos(a), q * np.sin(a), z + sl * q * np.cos(a)], 1)      # noqa: E731
    V = np.concatenate([ring(r, z0, 0), ring(r, z1, 3.4), ring(ri, z1, 3.4), ring(ri, z0, 0)]); j = np.arange(n); j2 = (j + 1) % n
    F = np.concatenate([np.stack([k * n + j, k * n + j2, (k + 1) * n + j2, (k + 1) * n + j], 1) for k in range(3)])
    fast_mesh("needle", V, F, K.chrome(), parent=s, sharp=30)
    K.sphere(0.026, (0.004, 0, z1 + 0.050), air_glass("dropn", 0.30, 0.60, 1.8, 0.9), (1, 1, 1.12), s, 32)


# ================================================================== the human body
def flesh(name, **kw):
    """Wet living tissue: light goes a little way in, a thin film of water on top."""
    s = Sh(name, rough=kw.pop("rough", 0.42), sss=kw.pop("sss", 0.35), coat=kw.pop("coat", 0.55), coat_rough=kw.pop("coat_rough", 0.13), **kw)
    s.set("Subsurface Radius", (1.0, 0.22, 0.12)); s.set("Subsurface Scale", 0.05)
    return s


@prop("heart", loop=True, frames=72, swing=7, yaw=4, ground=False, tags="human heart, beating", cam=dict(height=1.3, look=(0, 0, 1)))
def heart():
    LV = [(0.17, 0.12, 0.98, 0.37), (0.27, 0.06, 0.70, 0.415), (0.40, -0.05, 0.40, 0.315), (0.50, -0.13, 0.16, 0.165), (0.53, -0.16, 0.08, 0.10)]
    RV = [(0.06, -0.20, 1.16, 0.185), (-0.07, -0.20, 0.96, 0.27), (-0.14, -0.17, 0.70, 0.36), (0.02, -0.16, 0.42, 0.31), (0.26, -0.17, 0.20, 0.17), (0.42, -0.17, 0.10, 0.09)]
    PT = [(0.06, -0.20, 1.10, 0.185), (0.10, -0.17, 1.28, 0.178), (0.17, -0.06, 1.44, 0.170), (0.24, 0.08, 1.53, 0.158)]
    AO = [(0.0, 0.04, 1.06, 0.19), (-0.075, 0.02, 1.30, 0.185), (-0.075, 0.03, 1.52, 0.178), (0.02, 0.12, 1.72, 0.170), (0.20, 0.27, 1.775, 0.160), (0.36, 0.42, 1.64, 0.150),
          (0.40, 0.48, 1.35, 0.145), (0.40, 0.48, 0.95, 0.14)]
    lv, rv, pt = curve(LV, 5), curve(RV, 5), PT

    def ra(P):
        return smin(d_ell(P, (-0.50, 0.08, 0.93), (0.27, 0.31, 0.37)), d_ell(P, (-0.43, 0.10, 0.66), (0.24, 0.26, 0.24)), 0.15)

    def rau(P):                                                # right auricle: a crinkled flap in front of the aorta
        w = 0.028 * noise3(P * 9.5, 5)
        return smin(d_ell(P, (-0.385, -0.20, 1.115), (0.20, 0.125, 0.155), (0, 24, 20)), d_ell(P, (-0.235, -0.255, 1.17), (0.105, 0.075, 0.085)), 0.08) + w

    def lau(P):
        w = 0.026 * noise3(P * 10.5, 6)
        return smin(d_ell(P, (0.40, -0.03, 1.13), (0.155, 0.125, 0.115), (0, 30, -20)), d_ell(P, (0.335, -0.175, 1.11), (0.085, 0.075, 0.062)), 0.07) + w
    veins = [([(-0.45, 0.10, 1.10, 0.14), (-0.42, 0.10, 1.40, 0.130), (-0.405, 0.09, 1.70, 0.125), (-0.41, 0.08, 1.90, 0.125)], 1),
             ([(-0.45, 0.16, 0.62, 0.15), (-0.45, 0.20, 0.40, 0.145), (-0.44, 0.22, 0.20, 0.14)], 1)]
    pas = [[(0.18, 0.02, 1.49, 0.13), (0.36, 0.14, 1.545, 0.125), (0.56, 0.20, 1.53, 0.115), (0.74, 0.22, 1.50, 0.112)],
           [(0.20, 0.10, 1.50, 0.13), (-0.02, 0.25, 1.47, 0.125), (-0.34, 0.27, 1.44, 0.118), (-0.62, 0.24, 1.42, 0.115), (-0.76, 0.22, 1.41, 0.113)]]
    pvs = [[(0.30, 0.42, 1.12, 0.085), (0.55, 0.38, 1.20, 0.078), (0.76, 0.34, 1.23, 0.075)], [(0.32, 0.42, 1.00, 0.085), (0.58, 0.40, 0.99, 0.078), (0.78, 0.37, 0.98, 0.075)],
           [(-0.30, 0.42, 1.14, 0.085), (-0.56, 0.36, 1.18, 0.078), (-0.80, 0.30, 1.19, 0.075)], [(-0.30, 0.42, 1.00, 0.085), (-0.58, 0.38, 0.98, 0.078), (-0.80, 0.33, 0.96, 0.075)]]
    arch = [[(-0.02, 0.10, 1.74, 0.092), (-0.10, 0.07, 1.90, 0.080), (-0.17, 0.05, 2.05, 0.078)], [(0.08, 0.17, 1.80, 0.066), (0.075, 0.16, 1.94, 0.056), (0.07, 0.15, 2.09, 0.055)],
            [(0.20, 0.27, 1.81, 0.070), (0.23, 0.27, 1.95, 0.062), (0.27, 0.27, 2.08, 0.060)]]
    dLV = lambda P: d_tube(P, lv[:, :3], lv[:, 3])             # noqa: E731
    dRV = lambda P: d_tube(P, rv[:, :3], rv[:, 3])             # noqa: E731

    def muscle(P):
        d = smin(dLV(P), dRV(P), 0.075)
        d = smin(d, ra(P), 0.05); d = smin(d, d_ell(P, (0.06, 0.40, 1.02), (0.42, 0.24, 0.27)), 0.09)
        return smin(smin(d, rau(P), 0.025), lau(P), 0.025) + 0.012 * noise3(P * 3.1, 2)

    def art(P):
        d = d_vessel(P, AO, 0.034, 6, open1=True)
        for q in arch:
            d = smin(d, d_vessel(P, q, 0.018, 4), 0.045)
        return d

    def ven(P):
        d = d_vessel(P, veins[0][0], 0.022, 5)
        return np.minimum(d, d_vessel(P, veins[1][0], 0.022, 4))

    def pul(P):
        c = curve(pt, 6); d = d_tube(P, c[:, :3], c[:, 3])
        for q in pas:
            d = smin(d, d_vessel(P, q, 0.024, 5), 0.06)
        return d

    def pvn(P):
        d = d_vessel(P, pvs[0], 0.018, 4)
        for q in pvs[1:]:
            d = np.minimum(d, d_vessel(P, q, 0.018, 4))
        return d

    def whole(P):
        d = smin(muscle(P), ven(P), 0.05); d = smin(d, pul(P), 0.030); d = smin(d, art(P), 0.022)
        return smin(d, pvn(P), 0.05)
    V, F = sdf_mesh(in_parts(whole), (-0.92, -0.72, -0.10), (0.92, 0.80, 2.14), 0.0145)
    N = normals(V, F)
    # what is where: muscle, arteries, veins; fat fills the grooves
    dm, da, dv, dp, dq = muscle(V), art(V), ven(V), pul(V), pvn(V)
    kind = np.stack([dm, da, np.minimum(dv, dp), dq], 1); W = np.exp(-(kind - kind.min(1, keepdims=True)) / 0.010); W /= W.sum(1, keepdims=True)
    gr = np.minimum(np.abs(dLV(V) - dRV(V)), 9); ga = np.abs(ra(V) - np.minimum(dRV(V), dLV(V))); front = sstep(-V[:, 1], -0.35, 0.05)
    base = np.abs(V[:, 2] - 1.10 - 0.10 * V[:, 0]); lump = fbm(V * 5.5, 4, seed=21); d1, _ = worley(V * 17, 6)
    fat = np.maximum.reduce([np.exp(-(gr / 0.085) ** 2) * sstep(V[:, 2], 0.02, 0.25), np.exp(-(ga / 0.10) ** 2) * 1.05, np.exp(-(np.minimum(np.minimum(dp, da), 9) / 0.06) ** 2) * (dm < 0.03) * 0.9,
                             0.55 * np.exp(-(base / 0.10) ** 2)])
    fat = sstep(fat * W[:, 0] + 0.42 * lump * (fat > 0.05) - 0.05, 0.38, 0.66) * W[:, 0]
    V = V + N * (fat * (0.016 + 0.016 * np.clip(1 - d1, 0, 1)) + 0.004 * lump * W[:, 0])[:, None]
    hollow = sstep(-np.minimum.reduce([d_vessel(V, AO, 0.0, 6, open1=False)] + [d_vessel(V, q, 0.0, 4, open1=False) for q in arch + pas + pvs + [veins[0][0], veins[1][0]]]), 0.006, 0.03) * (1 - W[:, 0])

    s = flesh("heart", rough=0.40)
    w = s.attr("kind"); r, g, b = s.node("SeparateColor", {0: w}, 0).sh.nt.nodes[-1].outputs[:3]
    r, g, b = Val(s, r), Val(s, g), Val(s, b); f = s.attr("fat", True); ho = s.attr("hollow", True)
    fib = s.noise(6.0, 7, 0.62, vec=s.vec(rot=(0, 0.75, 0), scale=(1.0, 1.0, 5.5)), dist=0.4); blot = s.noise(3.5, 6, 0.6)
    red = s.mix(fib.step(0.32, 0.70), (0.155, 0.012, 0.012), (0.36, 0.045, 0.034)); red = s.mix(blot.step(0.45, 0.75) * 0.55, red, (0.46, 0.11, 0.085))
    vx = s.vor(7.0, "DISTANCE_TO_EDGE", vec=s.node("VectorMath", {0: s.obj(), 1: s.node("VectorMath", {0: s.noise(5, 3, out="Color"), 1: (0.24, 0.24, 0.24)}, operation="MULTIPLY")}, operation="ADD"))
    red = s.mix((1 - vx.step(0.004, 0.030)) * 0.50, red, (0.13, 0.008, 0.022))                      # fine network of veins
    artery = s.mix(blot.step(0.3, 0.75), (0.50, 0.105, 0.070), (0.62, 0.21, 0.14)); vein = s.mix(blot.step(0.3, 0.7), (0.105, 0.085, 0.20), (0.21, 0.15, 0.28))
    pv = (0.40, 0.09, 0.10)
    col = s.mix(g, s.mix(b, s.mix(s.attr("pv", True), red, pv), vein), artery)
    col = s.mix(f, col, s.mix(s.noise(16, 4).step(0.35, 0.7), (0.60, 0.30, 0.095), (0.74, 0.47, 0.20)))
    s.set("Base Color", s.mix(ho, col, (0.065, 0.006, 0.008)))
    s.bump(fib * 0.55 + s.noise(30, 5, 0.6) * 0.30 + s.vor(38, "SMOOTH_F1", smooth=0.6) * f * 0.8, 0.42, 0.016)
    s.set("Coat Weight", 0.75 - ho * 0.6)
    body = fast_mesh("heart", V, F, s.m, {"kind": W[:, :3], "fat": fat, "hollow": hollow, "pv": W[:, 3]})

    # ---- coronary arteries (red) and veins (blue) lying in the grooves, branching over the muscle
    surf = lambda P: np.minimum(muscle(P), np.minimum(pul(P), art(P)))     # noqa: E731
    rng = np.random.default_rng(6); parts = []

    def lay(pts, r0, r1, col, off=0.35, groove=None, n=9, wig=0.010):
        c = curve(pts, n)[:, :3]
        if groove:
            for _ in range(8):
                g = groove(c); q = grad(groove, c); c = c - np.clip(g / np.maximum((q * q).sum(1), 0.2), -0.05, 0.05)[:, None] * q; c = onto(surf, c, 1)
            for _ in range(3):
                c[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4
        c = c + wig * np.stack([noise3(c * 9, 31 + k) for k in range(3)], 1)
        rr = np.linspace(r0, r1, len(c)); c = onto(surf, c, 4, 0.0); nn = grad(surf, c); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
        c = c + nn * (0.012 + rr * off)[:, None]
        for _ in range(2):
            c[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4
        v, f_ = tube_np(c, rr, 10); parts.append((v, f_, np.array(col, F32)))
        return c, rr

    def twigs(c, rr, col, every, length, k0=2, level=0):
        for i in range(k0, len(c) - 2, every):
            if rr[i] < 0.0045:
                continue
            t = c[i + 1] - c[i - 1]; t /= np.linalg.norm(t); nn = grad(surf, c[i:i + 1])[0]; nn /= np.linalg.norm(nn); side = np.cross(nn, t) * (1 if (i // every) % 2 else -1)
            d = t * rng.uniform(0.35, 0.8) + side * rng.uniform(0.7, 1.0); p = c[i].copy(); path = [p.copy()]; L = length * rng.uniform(0.6, 1.2)
            for _ in range(int(L / 0.022)):
                d = d + rng.normal(scale=0.22, size=3) + np.array((0.03, 0, -0.10)); nn = grad(surf, p[None])[0]; nn /= np.linalg.norm(nn) + 1e-9; d -= nn * (d @ nn); d /= np.linalg.norm(d)
                p = onto(surf, (p + d * 0.022)[None], 2, 0.0)[0]; path.append(p.copy())
            if len(path) > 5:
                q = np.array(path); q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4; r2 = np.linspace(rr[i] * 0.62, 0.0022, len(q))
                nq = grad(surf, q); nq /= np.linalg.norm(nq, axis=1, keepdims=True) + 1e-9; q = q + nq * (0.004 + r2 * 0.30)[:, None]; q[0] = c[i]
                v, f_ = tube_np(q, r2, 8); parts.append((v, f_, np.array(col, F32)))
                if level < 1:
                    twigs(q, r2, col, 5, length * 0.45, 3, level + 1)
    A, B = (0.42, 0.030, 0.022), (0.085, 0.050, 0.155)
    iv = lambda P: dLV(P) - dRV(P)                                         # noqa: E731
    av = lambda P: ra(P) - dRV(P)                                          # noqa: E731
    c, rr = lay([(0.22, -0.34, 1.06), (0.24, -0.42, 0.90), (0.30, -0.42, 0.70), (0.38, -0.38, 0.45), (0.50, -0.30, 0.22), (0.56, -0.26, 0.09)], 0.026, 0.010, A, groove=iv); twigs(c, rr, A, 5, 0.42)
    off = lambda P: dLV(P) - dRV(P) + 0.075                                # noqa: E731
    c, rr = lay([(0.30, -0.30, 1.04), (0.32, -0.38, 0.88), (0.37, -0.38, 0.68), (0.45, -0.34, 0.45), (0.55, -0.28, 0.24)], 0.024, 0.009, B, groove=off); twigs(c, rr, B, 7, 0.30, 4)
    c, rr = lay([(-0.12, -0.36, 1.12), (-0.24, -0.40, 0.98), (-0.34, -0.36, 0.80), (-0.42, -0.26, 0.60), (-0.44, -0.12, 0.44), (-0.40, 0.05, 0.34)], 0.027, 0.018, A, groove=av); twigs(c, rr, A, 6, 0.36)
    c, rr = lay([(-0.42, -0.26, 0.54), (-0.30, -0.38, 0.38), (-0.08, -0.42, 0.24), (0.16, -0.36, 0.12), (0.36, -0.30, 0.05)], 0.018, 0.006, A); twigs(c, rr, A, 6, 0.24)
    c, rr = lay([(-0.40, -0.30, 0.66), (-0.22, -0.46, 0.55), (0.0, -0.50, 0.42), (0.18, -0.42, 0.28)], 0.015, 0.005, B); twigs(c, rr, B, 6, 0.24)
    c, rr = lay([(0.29, -0.40, 0.80), (0.48, -0.32, 0.72), (0.64, -0.14, 0.56), (0.72, 0.0, 0.40)], 0.018, 0.006, A); twigs(c, rr, A, 5, 0.26)
    c, rr = lay([(0.34, -0.40, 0.58), (0.52, -0.32, 0.48), (0.66, -0.18, 0.34)], 0.014, 0.005, A); twigs(c, rr, A, 5, 0.2)
    c, rr = lay([(0.50, -0.10, 1.00), (0.62, -0.08, 0.84), (0.70, -0.02, 0.62), (0.70, 0.02, 0.40)], 0.018, 0.006, B); twigs(c, rr, B, 5, 0.24)
    CV, CF, CC = join_np(parts)
    cs = flesh("coronary", rough=0.30, coat=0.8); cs.set("Base Color", cs.attr("Col")); cs.bump(cs.noise(40, 3), 0.15, 0.01)
    cor = fast_mesh("coronary", CV, CF, cs.m, {"Col": CC})

    # ---- the beat: first the atria squeeze, then the ventricles wring and shorten, the great vessels swell
    ax0, ax1 = np.array((0.06, 0.06, 1.12), F32), np.array((0.50, -0.14, 0.05), F32); ax = (ax1 - ax0) / np.linalg.norm(ax1 - ax0)

    def fields(P):
        q = P - ax0; t = q @ ax; per = q - t[:, None] * ax; L = np.linalg.norm(ax1 - ax0)
        wv = sstep(t, -0.02, 0.36); turn = np.cross(np.broadcast_to(ax, P.shape), per)
        dv_ = -0.135 * per * wv[:, None] + turn * (0.13 * wv * np.clip(t / L, 0, 1.1))[:, None] + ax * (0.045 * (1 - np.clip(t / L, 0, 1)) * sstep(P[:, 2], 1.45, 0.95))[:, None] - ax * (0.02 * wv * np.clip(t / L, 0, 1))[:, None]
        wa = np.maximum(np.exp(-np.maximum(ra(P), 0) / 0.05), np.maximum(np.exp(-np.maximum(rau(P), 0) / 0.04), np.exp(-np.maximum(lau(P), 0) / 0.04))) * (1 - wv * 0.8)
        cen = np.where(P[:, :1] < 0, np.array([[-0.46, 0.02, 0.95]], F32), np.array([[0.38, 0.0, 1.10]], F32)); da_ = -0.085 * (P - cen) * wa[:, None]
        ga_ = np.zeros_like(P)
        for path, amp in ((AO, 0.055), (PT, 0.050)):
            c_ = curve(path, 5); i_ = np.argmin(((P[:, None] - c_[None, :, :3]) ** 2).sum(2), 1); v = P - c_[i_, :3]; L_ = np.linalg.norm(v, axis=1)
            ga_ += amp * v * (np.exp(-np.maximum(L_ - c_[i_, 3], 0) / 0.02) * sstep(P[:, 2], 1.12, 1.30))[:, None]
        return dv_, da_, ga_
    fb, fc = fields(V), fields(CV)

    def pulse(x, a, b, c_):                                    # rises from a to b, falls until c
        x = x % 1.0
        return float(sstep(x, a, b) * (1 - sstep(x, b, c_)))
    fit_to((-0.80, 0, -0.03), (0.80, 0, 2.06))

    def anim(u):
        x = (2 * u) % 1.0
        kv, ka, kg = pulse(x, 0.14, 0.38, 0.72), pulse(x, 0.0, 0.12, 0.30) - 0.35 * pulse(x, 0.22, 0.45, 0.8), pulse(x, 0.24, 0.46, 0.85)
        for o, P, (a_, b_, c_) in ((body, V, fb), (cor, CV, fc)):
            set_verts(o, P + kv * a_ + ka * b_ + kg * c_)
    return anim


# ================================================================== physics
@prop("balls", samples=80, loop=True, frames=110, yaw=-24, tags="gas molecules flying in a clear glass box", cam=dict(height=2.5, look=(0, 0, 0.8)))
def balls():
    smooth_noise()
    S = 1.7; h = S / 2; t = 0.016; r = 0.078; lim = h - t - r - 0.004
    pane = air_glass("boxpane", 0.022, 0.05, 2.0, 0.0, (0.80, 0.92, 0.96), sheen=0.10)
    e = Sh("glassedge", (0.30, 0.55, 0.53), rough=0.12, spec=0.8, coat=1.0); lit = e.noise(1.1, 2, 0.5).step(0.40, 0.66)      # green-grey glass edge, brighter where it catches light
    e.set("Emission Color", (0.66, 0.95, 0.94)); e.set("Emission Strength", lit * 0.75 + 0.06); e.set("Alpha", lit * 0.35 + 0.50); e.m.cycles.emission_sampling = "NONE"
    for ax in range(3):
        for sg in (-1, 1):
            c = [(-h, -h), (h, -h), (h, h), (-h, h)]; V = [np.insert(np.array(q), ax, sg * h) for q in c]
            o = K.mesh_obj("pane", [tuple(v + np.array((0, 0, h))) for v in V], [(0, 1, 2, 3)], pane, 0); o.visible_shadow = False
    for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1)):            # polished edges, where glass catches the light
        for ax in range(3):
            d = [t, t, t]; d[ax] = S + t; c = [0, 0, h]; o = [q for q in range(3) if q != ax]; c[o[0]] += a * h; c[o[1]] += b * h
            K.box(*d, c, e.m, 0.005, 2)
    # straight flights that bounce off the walls, chosen so no two balls ever touch and the last frame meets the first
    rng = np.random.default_rng(12); us = np.linspace(0, 1, 221)[:, None]; way = []
    tri = lambda x: 1 - 4 * np.abs(x - np.floor(x) - 0.5)          # noqa: E731   -1..1
    tries = 0
    while len(way) < 32 and tries < 40000:
        tries += 1
        n = rng.integers(1, 3, 3) * rng.choice((-1, 1), 3); ph = rng.random(3); p = tri(n * us + ph) * lim
        if not way or np.min(((np.stack([q[2] for q in way]) - p) ** 2).sum(2)) > (2 * r + 0.006) ** 2:
            way.append((n, ph, p.astype(F32)))
    ms = [soft_ball("gasA", (0.80, 0.77, 0.70), (0.60, 0.56, 0.48), 0.30, 0.10, (1, 0.95, 0.85), 0.03, 0.0).m,
          soft_ball("gasB", (0.72, 0.22, 0.045), (0.50, 0.10, 0.015), 0.30, 0.10, (1, 0.6, 0.3), 0.03, 0.0).m]
    obs = [(K.sphere(r, (0, 0, h), ms[k % 3 == 0], seg=48), n, ph) for k, (n, ph, _) in enumerate(way)]

    def anim(u):
        for o, n, ph in obs:
            q = tri(n * u + ph) * lim; o.location = (q[0], q[1], q[2] + h)
    return anim


# ================================================================== pictures in tex/ (run once: python -c "import render, props_nature as n; n.make_textures()")
def tex_vial():
    from PIL import Image, ImageDraw, ImageFont
    W, H = 2100, 740; im = Image.new("RGB", (W, H), (236, 239, 240)); d = ImageDraw.Draw(im)
    ft = lambda s, b=True: ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf" if b else "C:/Windows/Fonts/arial.ttf", s)      # noqa: E731
    d.rectangle((0, 0, W, 118), fill=(18, 74, 142)); d.rectangle((0, 118, W, 134), fill=(228, 120, 28)); d.rectangle((0, H - 40, W, H), fill=(18, 74, 142))
    cx = W // 2; ink = (28, 38, 52)
    d.text((cx, 60), "STERILE", font=ft(66), fill=(240, 244, 248), anchor="mm")
    d.text((cx, 240), "VACCINE", font=ft(150), fill=(18, 60, 118), anchor="mm")
    d.text((cx, 366), "Suspension for injection", font=ft(54, False), fill=ink, anchor="mm")
    d.text((cx, 440), "10 doses  -  5 mL", font=ft(62), fill=ink, anchor="mm")
    d.line((cx - 370, 496, cx + 370, 496), fill=(150, 160, 170), width=4)
    d.text((cx, 540), "Store at 2 to 8 °C.  Do not freeze.", font=ft(42, False), fill=ink, anchor="mm")
    d.text((cx, 604), "Shake before use", font=ft(42, False), fill=ink, anchor="mm")
    rng = random.Random(4); x = 210
    while x < 520:
        w = rng.choice((5, 5, 9, 14)); d.rectangle((x, 220, x + w, 520), fill=ink); x += w + rng.choice((5, 8, 13))
    d.text((365, 560), "LOT 24A071", font=ft(44, False), fill=ink, anchor="mm")
    for k, t in enumerate(("LOT  24A071", "EXP  08 / 2028", "For intramuscular", "use only", "Keep out of light")):
        d.text((1560, 230 + k * 76), t, font=ft(48, k < 2), fill=ink, anchor="lm")
    im.save(TEX + "nat_vial.png")


def tex_syringe():
    from PIL import Image, ImageDraw, ImageFont
    W, H = 640, 2400; im = Image.new("RGBA", (W, H), (16, 20, 28, 0)); d = ImageDraw.Draw(im); ink = (16, 20, 28, 255)
    f = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 128)
    for k in range(26):
        y = 90 + k * (H - 180) / 25; big = k % 5 == 0; L = 300 if big else 170
        d.rectangle((70, y - 7, 70 + L, y + 7), fill=ink)
        if big and k:
            d.text((480, y), str(k // 5), font=f, fill=ink, anchor="mm")
    d.text((490, 90), "mL", font=ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 96), fill=ink, anchor="mm")
    im.save(TEX + "nat_syringe.png")


def make_textures(*names):
    for k, f in list(globals().items()):
        if k.startswith("tex_") and (not names or k[4:] in names):
            f(); print("made", k[4:], flush=True)
