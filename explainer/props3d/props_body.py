"""Objects: the human body from close up (brain, eye, ear, lungs, bone, skin), a leaf and a spoon of sea salt.

Uses the distance-field and shader helpers of props_nature.py. Everything is worked out here with numpy, no picture
files are needed.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector
from mathutils.bvhtree import BVHTree

import kit as K
from kit import TAU
from props_nature import (F32, Sh, Val, clear, curve, d_ball, d_ell, d_tube, d_vessel, fast_mesh, fbm, fib_sphere, fit_to, flesh,
                          ico_np, join_np, mesh_poly, noise3, normals, scatter, sdf_mesh, set_verts, smax, smin, sstep, tube_np, worley)
from props_registry import prop

D = bpy.data


# ================================================================== helpers
def lerp(a, b, t):
    """Colours a → b with one weight per vertex."""
    t = np.asarray(t, F32)[..., None]
    return np.asarray(a, F32) * (1 - t) + np.asarray(b, F32) * t


class Net:
    """The network of neighbours of a mesh: fast smoothing of values over the surface, and walks along it."""
    def __init__(s, V, F):
        n = len(V); a = np.concatenate([F, np.roll(F, 1, 1)]).ravel(); b = np.concatenate([np.roll(F, -1, 1), F]).ravel()
        key = np.unique(a.astype(np.int64) * n + b); a = (key // n).astype(np.int32); b = (key % n).astype(np.int32)
        cnt = np.bincount(a, minlength=n); w = min(9, cnt.max()); first = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        k = np.minimum(np.arange(w)[None], np.maximum(cnt, 1)[:, None] - 1)
        s.nb = b[np.minimum(first[:, None] + k, len(b) - 1)]; s.w = (np.arange(w)[None] < cnt[:, None]).astype(F32); s.w /= np.maximum(s.w.sum(1, keepdims=True), 1)
        s.cnt = cnt

    def smooth(s, v, times=1, k=0.5):
        for _ in range(times):
            m = np.einsum("ij,ij->i", v[s.nb], s.w) if v.ndim == 1 else np.einsum("ijk,ij->ik", v[s.nb], s.w)
            v = v * (1 - k) + m * k
        return v


def folds(net, bias, n1, ratio=2.6, iters=45, gain=2.2, seed=0):
    """Winding stripes that grow on a surface the way brain folds and fingerprints do (Turing pattern), -1..1.
    bias pulls the pattern to where the big known grooves are (negative = groove)."""
    rng = np.random.default_rng(seed); u = net.smooth(rng.normal(size=len(bias)).astype(F32), n1); u /= u.std() * 2
    n2 = int(n1 * ratio)
    for i in range(iters):
        a = net.smooth(u, n1, 0.6); b = net.smooth(a, n2 - n1, 0.6); d = a - b; d /= d.std() + 1e-6
        u = np.tanh(gain * 0.6 * d + bias * (1.0 if i < iters * 0.7 else 0.7)).astype(F32)
    a = net.smooth(u, max(1, n1 // 2), 0.6)
    return a / np.percentile(np.abs(a), 92)


def boxed(fn, lo, hi, m=0.05):
    """The same distance field, but only worked out near its box (outside, the distance to the box is good enough)."""
    lo, hi = np.asarray(lo, F32) - m, np.asarray(hi, F32) + m

    def f(P):
        q = np.maximum(np.maximum(lo - P, P - hi), 0); d = np.sqrt((q * q).sum(1)); on = d <= 0
        if on.any():
            d = d + F32(m); d[on] = fn(P[on])
        return d
    return f


def near_path(P, pts, n=8):
    """Distance to a smooth path."""
    return d_tube(P, curve(pts, n)[:, :3], 0.0)


class Skin:
    """A finished surface that vessels can creep over."""
    def __init__(s, V, F, val=None):
        s.t = BVHTree.FromPolygons(V.tolist(), F.tolist()); s.V, s.F = V, F; s.val = None if val is None else val[F].mean(1)

    def drop(s, p):
        loc, nn, i, _ = s.t.find_nearest(Vector(p))
        return np.array(loc, F32), np.array(nn, F32), (0.0 if s.val is None else float(s.val[i]))

    def crawl(s, p, d, length, rng, step=0.02, pull=1.0, wander=0.3, home=None):
        """Path over the surface that prefers low values (grooves)."""
        p, n, _ = s.drop(p); d = np.asarray(d, F32); out, nor = [p], [n]
        for _ in range(int(length / step)):
            d = d - n * (d @ n); d /= np.linalg.norm(d) + 1e-9; side = np.cross(n, d); best = None
            for a in (-0.75, -0.35, 0.0, 0.35, 0.75):
                e = d * math.cos(a) + side * math.sin(a); q, m, v = s.drop(p + e * step); c = v * pull + 0.05 * abs(a) + wander * 0.2 * rng.random()
                if best is None or c < best[0]:
                    best = (c, q, m, e)
            _, p, n, d = best
            if home is not None:
                d = d + np.asarray(home, F32) * 0.06
            out.append(p); nor.append(n)
        return np.array(out), np.array(nor)


def soften(p, n=2):
    p = p.copy()
    for _ in range(n):
        p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    return p


def vessel_tree(skin, starts, rng, r0, r1, length, every=6, step=0.02, pull=1.0, wander=0.3, levels=2, lift=0.35, m=8, home=None):
    """Branching blood vessels lying on a surface → vertices, faces, thickness."""
    parts = []

    def grow(p, d, ra, rb, L, lv):
        c, n = skin.crawl(p, d, L, rng, step, pull, wander, home); c = soften(c, 2); rr = np.linspace(ra, rb, len(c)); q = c + soften(n, 3) * (rr * lift)[:, None]
        v, f = tube_np(q, rr, m); parts.append((v, f, np.full(len(v), 1.0 if lv == levels else 0.6, F32)))
        if lv <= 0:
            return
        for i in range(3, len(c) - 3, every):
            t = c[i + 1] - c[i - 1]; t /= np.linalg.norm(t) + 1e-9; sd = np.cross(n[i], t) * (1 if (i // every) % 2 else -1)
            grow(c[i], t * rng.uniform(0.3, 0.7) + sd, rr[i] * 0.6, max(rb * 0.6, 0.0012), L * rng.uniform(0.3, 0.6) * (1 - 0.4 * i / len(c)), lv - 1)
    for p, d in starts:
        grow(np.array(p, F32), d, r0, r1, length, levels)
    return join_np([(v, f, c[:, None]) for v, f, c in parts])


def tight(skip=()):
    """Frame the picture on the real outline of what is built so far (the corners of a turned box leave too much air)."""
    bpy.context.view_layer.update(); obs = [o for o in D.objects if o.type == "MESH" and not o.name.startswith(("ground", "guide")) and o not in skip]
    P = []
    for o in obs:
        v = np.empty(len(o.data.vertices) * 3, F32); o.data.vertices.foreach_get("co", v); M = np.array(o.matrix_world, F32); P.append(v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]); o["nofit"] = 1
    P = np.concatenate(P); at = np.unique(np.argmax(P @ fib_sphere(160).T, 0))
    for k in at:
        me = D.meshes.new("guide"); me.from_pydata([P[k].tolist()], [], []); K.link(D.objects.new("guide", me))


def tint(name, val, stops, **kw):
    """Tissue whose colour runs through stops along a per-vertex value."""
    s = flesh(name, **kw); s.set("Base Color", s.ramp(s.attr(val, True), stops))
    return s


def rgb_split(s, v):
    nd = s.nt.nodes.new("ShaderNodeSeparateColor"); s.put(nd.inputs[0], v)
    return [Val(s, q) for q in nd.outputs]


# ================================================================== brain
@prop("brain", swing=20, yaw=-24, frames=84, ground=False, tags="human brain with folds, side view", cam=dict(height=1.9, look=(0, 0, 0.75)))
def brain():
    # the front of the brain is at -x, its left side looks at the camera; q = distance from the middle plane
    def half(P):
        q = P.copy(); q[:, 1] = np.abs(q[:, 1])
        d = d_ell(q, (0.02, 0.26, 0.93), (0.98, 0.50, 0.52), (0, 3, 0))
        d = smin(d, d_ell(q, (-0.50, 0.22, 0.77), (0.47, 0.38, 0.44)), 0.12)
        d = smin(d, d_ell(q, (0.60, 0.22, 0.76), (0.44, 0.34, 0.38)), 0.14)
        d = smax(d, -(q[:, 2] - 0.47 - 0.10 * sstep(q[:, 0], 0.5, 0.0)), 0.16)
        t = smin(d_ell(q, (-0.06, 0.46, 0.545), (0.50, 0.26, 0.24), (0, -10, 0)), d_ell(q, (0.32, 0.44, 0.60), (0.42, 0.26, 0.22), (0, -8, 0)), 0.15)
        d = smin(d, t, 0.05)
        return smax(d, 0.022 - q[:, 1], 0.09)
    V, F = sdf_mesh(half, (-1.15, -0.95, 0.1), (1.2, 0.95, 1.55), 0.0135)
    N = normals(V, F); net = Net(V, F); q = V.copy(); q[:, 1] = np.abs(q[:, 1])
    # the big grooves everybody has
    syl = [(-0.62, 0.50, 0.60), (-0.40, 0.66, 0.66), (0.0, 0.74, 0.76), (0.30, 0.72, 0.88), (0.42, 0.68, 1.00)]
    cen = [(0.06, 0.05, 1.45), (0.03, 0.30, 1.38), (-0.06, 0.52, 1.20), (-0.13, 0.68, 0.98), (-0.20, 0.74, 0.80)]
    big = [(syl, 0.055, 2.6), (cen, 0.034, 2.0),
           ([(-0.55, 0.60, 0.44), (-0.15, 0.72, 0.52), (0.30, 0.70, 0.66), (0.58, 0.58, 0.86)], 0.030, 1.5),            # upper temporal
           ([(-0.90, 0.22, 1.02), (-0.60, 0.34, 1.24), (-0.18, 0.36, 1.38)], 0.030, 1.3),                                  # upper frontal
           ([(-0.86, 0.42, 0.82), (-0.60, 0.56, 1.00), (-0.32, 0.62, 1.10)], 0.030, 1.3),                                  # lower frontal
           ([(-0.26, 0.10, 1.44), (-0.28, 0.36, 1.32), (-0.34, 0.56, 1.10), (-0.40, 0.66, 0.86)], 0.030, 1.3),             # in front of the centre
           ([(0.28, 0.12, 1.42), (0.24, 0.40, 1.30), (0.20, 0.60, 1.12)], 0.030, 1.3), ([(0.36, 0.38, 1.26), (0.62, 0.34, 1.14), (0.86, 0.26, 0.92)], 0.030, 1.3)]
    bias = np.zeros(len(V), F32); wide = np.zeros(len(V), F32)
    for path, w, amp in big:
        d = near_path(q, path); bias -= amp * np.exp(-(d / w) ** 2); bias += 0.35 * amp * np.exp(-((d - 0.085) / 0.04) ** 2)
        wide = np.maximum(wide, np.exp(-(d / (w * 0.8)) ** 2) * min(1, amp / 2.6))
    u = folds(net, bias, 10, seed=4)
    ph = np.arccos(np.clip(u * 0.96 + 0.20, -1, 1)) / math.pi                           # 0 = top of a fold, 1 = bottom of a groove
    h = np.clip(1 - ph ** 2.7, 0, 1) ** 0.62; h = net.smooth(h.astype(F32), 1); dark = sstep(ph, 0.93, 0.50).astype(F32)
    fine = fbm(V * 7, 3, seed=8); under = sstep(V[:, 2], 0.30, 0.55)
    V = V - N * ((1 - h) * (0.105 + 0.05 * wide) * (0.55 + 0.45 * under) - 0.012 * fine - 0.010 * h)[:, None]

    s = Sh("brain", rough=0.46, sss=0.22, coat=0.5, coat_rough=0.22); s.set("Subsurface Radius", (1.0, 0.35, 0.22)); s.set("Subsurface Scale", 0.03)
    hh = s.attr("h", True); bl = s.noise(3.2, 5, 0.6); f2 = s.noise(24, 5, 0.6)
    top = s.mix(bl.step(0.3, 0.7), (0.50, 0.255, 0.215), (0.60, 0.36, 0.30)); top = s.mix(f2.step(0.45, 0.8) * 0.45, top, (0.47, 0.17, 0.15))
    s.set("Base Color", s.mix(hh, (0.060, 0.008, 0.010), top))
    s.bump(s.noise(45, 5, 0.6) * 0.6 + s.noise(9, 3) * 0.5, 0.35, 0.014); s.set("Coat Roughness", s.noise(14, 4).step(0.3, 0.7, 0.10, 0.34))
    fast_mesh("cortex", V, F, s.m, {"h": dark})

    # blood vessels: dark veins lying in the grooves, fine red arteries spreading over the folds
    rng = np.random.default_rng(12); sk = Skin(V, F, h)
    ve = [((x, -0.10, 1.5), (0.1 * k, -1, -0.3)) for k, x in enumerate((-0.62, -0.36, -0.10, 0.16, 0.42, 0.66))] + [((-0.5, -0.8, 0.62), (1, 0, 0.2))]
    vv, vf, vc = vessel_tree(sk, ve, rng, 0.0115, 0.004, 0.85, 7, 0.022, 0.55, 0.3, 1, 0.15)
    ar = [((x, -0.8, z), d) for x, z, d in ((-0.42, 0.68, (-0.2, 0, 1)), (-0.20, 0.72, (0, 0, 1)), (0.02, 0.76, (0.3, 0, 1)), (0.25, 0.84, (0.6, 0, 0.7)), (0.40, 0.92, (1, 0, 0.2)), (0.1, 0.72, (0.3, 0, -1)), (-0.3, 0.62, (0.1, 0, -1)), (0.36, 0.86, (0.7, 0, -0.7)))]
    ar += [((-0.75, -0.05, 1.2), (0.6, -0.8, 0.2)), ((0.8, -0.1, 1.0), (-0.3, -1, 0.1))]
    av, af, ac = vessel_tree(sk, ar, rng, 0.0085, 0.0028, 0.75, 5, 0.02, 0.10, 0.45, 2, 0.30)
    for nm, W, G, rgb in (("bveins", vv, vf, (0.075, 0.014, 0.045)), ("barteries", av, af, (0.27, 0.018, 0.016))):
        fast_mesh(nm, W, G, flesh(nm, rough=0.35, coat=0.6, rgb=rgb).m)

    # small brain behind and below, with its fine leaves
    def cbl(P):
        q = P.copy(); q[:, 1] = np.abs(q[:, 1])
        d = smin(d_ell(q, (0.60, 0.27, 0.33), (0.36, 0.33, 0.205), (0, 14, 0)), d_ell(q, (0.60, 0.0, 0.33), (0.29, 0.12, 0.19), (0, 14, 0)), 0.05)
        return d
    V, F = sdf_mesh(cbl, (0.1, -0.75, 0.0), (1.1, 0.75, 0.65), 0.0095); N = normals(V, F)
    q = V - np.array((0.26, 0, 0.36), F32); a = np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1] * 0.75)) + 0.035 * fbm(V * 4.5, 3, seed=2)
    k = np.abs(((a * 11.5) % 1.0) * 2 - 1); big_ = np.abs((a * 2.3 + 0.35) % 1.0 * 2 - 1)
    lf = np.clip(1 - k ** 5, 0, 1) ** 0.7 * np.clip(1 - big_ ** 16, 0, 1)
    V = V - N * ((1 - lf) * 0.034 - 0.006 * fbm(V * 9, 2, seed=5))[:, None]
    c = Sh("cerebellum", rough=0.42, sss=0.25, coat=0.5, coat_rough=0.2); c.set("Subsurface Radius", (1, 0.35, 0.22)); c.set("Subsurface Scale", 0.03)
    c.set("Base Color", c.mix(c.attr("h", True).step(0.05, 0.9), (0.17, 0.03, 0.03), c.mix(c.noise(5, 4).step(0.3, 0.7), (0.50, 0.24, 0.20), (0.62, 0.36, 0.30)))); c.bump(c.noise(40, 3), 0.15, 0.01)
    fast_mesh("cerebellum", V, F, c.m, {"h": lf.astype(F32)})

    # brain stem
    def stem(P):
        d = d_tube(P, [(0.12, 0, 0.62), (0.20, 0, 0.36), (0.27, 0, 0.12), (0.34, 0, -0.20)], [0.17, 0.155, 0.115, 0.088])
        d = smin(d, d_ell(P, (0.12, 0, 0.36), (0.155, 0.20, 0.155), (0, -14, 0)), 0.05)
        return smax(d, -(P[:, 2] + 0.16 - 0.25 * (P[:, 0] - 0.34)), 0.015)
    V, F = sdf_mesh(stem, (-0.2, -0.35, -0.3), (0.6, 0.35, 0.8), 0.014); N = normals(V, F)
    V = V + N * (0.006 * fbm(V * np.array((22, 22, 5)), 3, seed=3))[:, None]
    b = Sh("stem", rough=0.4, sss=0.3, coat=0.5, coat_rough=0.18); b.set("Subsurface Scale", 0.04)
    b.set("Base Color", b.mix(b.noise(6, 5).step(0.3, 0.7), (0.62, 0.42, 0.33), (0.72, 0.55, 0.45))); b.bump(b.noise(20, 4), 0.2, 0.01)
    fast_mesh("stem", V, F, b.m)
    tall = K.empty()
    for o in [o for o in D.objects if o.type == "MESH" and not o.name.startswith("ground")]:
        o.parent = tall
    tall.scale = (1, 1, 1.10); tight()


# ================================================================== eye
CR, CO = 0.65, 0.47                                                      # cornea: radius and how far its centre sits forward (eyeball radius 1)
LIM = math.acos((1 - CR ** 2 + CO ** 2) / (2 * CO))                      # angle where the clear cornea meets the white


def front(t):
    """Distance from the centre of the eye to its outer surface, t = angle from the front."""
    c = np.cos(t); return np.maximum(1.0, CO * c + np.sqrt(np.maximum(CR ** 2 - CO ** 2 * (1 - c * c), 0)) * (t < LIM * 1.02))


def iris(rp=0.20, ro=0.565, y=-0.835, na=1100, nr=130, half=False):
    """Coloured ring with real fibres: vertices for a pupil size, faces, colours. Looks towards -y."""
    a = np.arange(na) * TAU / na; t = np.linspace(0, 1, nr) ** 0.9; A, T = np.meshgrid(a, t); a, t = A.ravel(), T.ravel(); cs = np.stack([np.cos(a), np.sin(a)], 1)
    wob = 0.10 * noise3(np.stack([cs[:, 0] * 2.5, cs[:, 1] * 2.5, t * 1.5], 1), 3)
    col = 0.36 + 0.06 * noise3(np.stack([cs[:, 0] * 5, cs[:, 1] * 5, t * 0], 1), 9)                                        # the frill (collarette)
    ang = lambda f, z, sd, w=1.0: noise3(np.stack([(cs[:, 0] + wob * w * 0.3 * -cs[:, 1]) * f, (cs[:, 1] + wob * w * 0.3 * cs[:, 0]) * f, t * z], 1), sd)   # noqa: E731
    f1, f2, f3 = 1 - np.abs(ang(17, 1.6, 1)), 1 - np.abs(ang(38, 2.2, 2)), ang(80, 3.0, 4)
    fib = 0.55 * f1 ** 3 + 0.35 * f2 ** 3 + 0.12 * f3
    d1, _ = worley(np.stack([cs[:, 0] * (3 + 3 * t), cs[:, 1] * (3 + 3 * t), t * 1.2], 1), 5); cry = sstep(d1, 0.36, 0.12) * sstep(t, 0.25, 0.42) * sstep(t, 0.95, 0.7)   # crypts
    ringy = sstep(np.abs(((t * 9 + 0.6 * wob) % 1) - 0.5), 0.12, 0.0) * sstep(t, 0.55, 0.8) * 0.5                          # contraction furrows
    inner = sstep(t, col + 0.05, col - 0.03); frill = np.exp(-((t - col) / 0.035) ** 2)
    h = 0.030 * fib + 0.028 * frill - 0.026 * cry - 0.010 * ringy - 0.014 * inner
    amber, olive, dark = np.array((0.46, 0.17, 0.030)), np.array((0.235, 0.135, 0.045)), np.array((0.035, 0.016, 0.006))
    c = lerp(olive, amber, np.clip(inner + 0.45 * sstep(ang(4, 0.8, 7), -0.1, 0.8) * (1 - t), 0, 1)); pale = np.array((0.62, 0.42, 0.17))
    c = lerp(c * 0.42, pale, np.clip((fib - 0.28) * 1.15, 0, 1)); c = lerp(c, dark, 0.75 * cry); c = lerp(c, dark, np.clip(sstep(t, 0.66, 0.96) * 0.93 + sstep(t, 0.035, 0.0) * 0.95, 0, 1))
    c = lerp(c, pale, 0.25 * frill)
    k = (np.arange(nr - 1)[:, None] * na); j = np.arange(na)[None]; F = np.stack([k + j, k + na + j, k + na + (j + 1) % na, k + (j + 1) % na], -1).reshape(-1, 4)

    def at(rp):
        r = rp * (1 + 0.012 * noise3(np.stack([cs[:, 0] * 12, cs[:, 1] * 12, t * 0], 1), 2) * (1 - t)) + (ro - rp) * t
        return np.stack([r * cs[:, 0], y - h - 0.05 * (1 - (r / ro) ** 2) + 0.05 * sstep(t, 0.07, 0.0), r * cs[:, 1]], 1).astype(F32)
    return at, F, np.clip(c, 0, 1)


def iris_mat():
    s = Sh("iris", rough=0.5, sss=0.12, coat=0.0); s.set("Base Color", s.attr("Col")); s.set("Subsurface Scale", 0.02)
    return s.m


def eye_shell(name="sclera"):
    """White of the eye that turns clear over the cornea, wet all over."""
    s = flesh(name, rough=0.32, sss=0.30, coat=1.0, coat_rough=0.03); s.set("Subsurface Scale", 0.06); s.set("Subsurface Radius", (1, 0.5, 0.35))
    bk = s.attr("back", True); n = s.noise(3.0, 5, 0.6); n2 = s.noise(11, 6, 0.65)
    w = s.mix(n.step(0.35, 0.7), (0.74, 0.70, 0.64), (0.70, 0.60, 0.53)); w = s.mix(n2.step(0.5, 0.8) * 0.30, w, (0.66, 0.33, 0.28))
    w = s.mix(bk.step(0.25, 0.95), w, s.mix(n2.step(0.35, 0.7), (0.64, 0.37, 0.31), (0.70, 0.50, 0.40)))
    lim = s.attr("lim", True) + (n2 - 0.5) * 0.10
    s.set("Base Color", s.mix(lim.step(0.30, 0.62), w, (0.085, 0.070, 0.065))); s.bump(n2 * 0.5 + s.noise(5, 3), 0.12, 0.02)
    g = clear("cornea", s=Sh("cornea_tmp", rough=0.0, trans=1.0, ior=1.336)).b
    # clear cornea: bends the light like the real one, but does not darken the iris behind it
    fr = (s.node("Fresnel", {"IOR": 1.42}) / 0.35).min(2.8)           # the shine is sampled more often than its share, so it stays free of grain
    gl = s.node("BsdfRefraction", {"Color": (1.5, 1.5, 1.5), "Roughness": 0.0, "IOR": 1.336}); gs = s.node("BsdfGlossy", {"Color": s.join(fr, fr, fr), "Roughness": 0.02})
    cl = s.node("MixShader", {0: 0.35, 1: gl, 2: gs}); cl = s.node("MixShader", {0: s.node("LightPath", out="Is Shadow Ray"), 1: cl, 2: s.node("BsdfTransparent", {"Color": (0.95, 0.95, 0.95)})})
    s.surface(s.node("MixShader", {0: lim.step(0.52, 0.90), 1: s.b.outputs[0], 2: cl}))
    return s.m


@prop("eye", swing=20, yaw=-24, frames=84, samples=72, ground=False, tags="human eyeball, detailed iris, wet cornea", cam=dict(height=1.25, look=(0, 0, 1)))
def eye():
    bpy.context.scene.cycles.denoising_input_passes = "RGB"                # the clear dome confuses the helper pictures of the grain filter
    hold = K.empty((0, 0, 1.0))
    n, m = 300, 260; t = np.linspace(0, math.pi, m); r = front(t); r = np.convolve(np.pad(r, 9, "edge"), np.hanning(19) / np.hanning(19).sum(), "valid")
    a = np.arange(n) * TAU / n; T, A = np.meshgrid(t, a, indexing="ij"); Rr = np.repeat(r[:, None], n, 1); T, A, Rr = T.ravel(), A.ravel(), Rr.ravel()
    V = np.stack([Rr * np.sin(T) * np.cos(A), -Rr * np.cos(T), Rr * np.sin(T) * np.sin(A)], 1).astype(F32)
    k = np.arange(m - 1)[:, None] * n; j = np.arange(n)[None]; F = np.stack([k + j, k + n + j, k + n + (j + 1) % n, k + (j + 1) % n], -1).reshape(-1, 4)
    V = V + (V / np.linalg.norm(V, axis=1, keepdims=True)) * (0.006 * fbm(V * 2.6, 3, seed=4) * sstep(T, 0.7, 1.4))[:, None]
    fast_mesh("sclera", V, F, eye_shell(), {"lim": sstep(T, LIM + 0.15, LIM - 0.11), "back": sstep(T, 0.8, 1.9)}, parent=hold)

    at, IF, IC = iris(); ir = fast_mesh("iris", at(0.2), IF, iris_mat(), {"Col": IC}, parent=hold)
    K.cyl(0.52, 0.02, (0, -0.74, 0), K.mat("pupil", (0.002, 0.002, 0.003), 0, 0.5), "Y", 0.0, parent=hold)
    # blood vessels in the white: they come from the back and thin out towards the iris
    rng = np.random.default_rng(3); sk = Skin(V[::1], F); st = []
    for k in range(26):
        b = TAU * (k + rng.uniform(-0.4, 0.4)) / 26; q = rng.uniform(1.15, 1.75); st.append(((math.sin(q) * math.cos(b), -math.cos(q), math.sin(q) * math.sin(b)), (0, -1, 0)))
    v, f, _ = vessel_tree(sk, st, rng, 0.0070, 0.0010, 0.85, 6, 0.022, 0, 1.6, 2, -0.45, 6)
    keep = np.linalg.norm(v[:, [0, 2]], axis=1) > 0.60; f = f[keep[f].all(1) | (v[f][:, :, 1].mean(1) > 0)]
    fast_mesh("veins", v, f, flesh("eveins", rough=0.25, coat=1.0, coat_rough=0.03, rgb=(0.50, 0.085, 0.065), sss=0.5).m, parent=hold)

    # eye muscles and the nerve behind
    def mus(P):
        out = None
        for an, w in ((0, 0.26), (90, 0.27), (180, 0.27), (270, 0.26)):
            c, s_ = math.cos(math.radians(an)), math.sin(math.radians(an)); x = P[:, 0] * c + P[:, 2] * s_; z = -P[:, 0] * s_ + P[:, 2] * c; y = P[:, 1]
            g = np.linspace(-0.62, 1.45, 90); sl = np.where(g < 0.50, np.sqrt(np.clip(1 - g * g, 0, 1)), math.sqrt(0.75) - 0.50 * (g - 0.50) + 0.10 * (g - 0.5) ** 2)
            tk = 0.060 * sstep(g, -0.50, 0.30); xc = np.interp(y, g, sl + tk * 0.75); tk = np.interp(y, g, tk); slope = np.interp(y, g, np.gradient(sl, g))
            hw = np.interp(y, (-0.6, 0.1, 0.6, 1.4), (w * 1.1, w * 0.92, w * 0.80, w * 0.55))
            d = np.abs(x - xc - 0.10 * z * z * (y > 9)) / np.sqrt(1 + slope ** 2) - tk + 0.009; rz = np.sqrt(np.clip(1.0 - y * y, 0.0, 1)) - np.sqrt(np.clip(1.0 - y * y - z * z, 0.0, 1)); d = np.abs(x + np.where(y < 0.5, rz, rz) - xc) / np.sqrt(1 + slope ** 2) - tk + 0.009
            d = np.where(x < 0.05, 1.0, d); d = smax(d, np.abs(z) - hw, 0.09); d = smax(d, y - 1.30, 0.02)
            out = d if out is None else np.minimum(out, d)
        return out
    MV, MF = sdf_mesh(mus, (-1.2, -0.65, -1.2), (1.2, 1.4, 1.2), 0.0185); N = normals(MV, MF)
    fibm = noise3(np.stack([np.arctan2(MV[:, 2], MV[:, 0]) * 26, MV[:, 1] * 1.6, np.linalg.norm(MV[:, [0, 2]], axis=1) * 9], 1), 4); MV = MV + N * (0.010 * fibm * sstep(MV[:, 1], -0.45, 0.0))[:, None]
    mm = flesh("emuscle", rough=0.42, coat=0.5, coat_rough=0.2); ten = mm.attr("ten", True); fb = mm.attr("fib", True)
    mm.set("Base Color", mm.mix(ten, mm.mix(fb.step(-0.5, 0.6), (0.20, 0.022, 0.020), (0.42, 0.10, 0.08)), (0.72, 0.60, 0.50)))
    fast_mesh("muscles", MV, MF, mm.m, {"ten": sstep(MV[:, 1] + 0.10 * fibm, -0.02, -0.40), "fib": fibm}, parent=hold)
    NV, NF = sdf_mesh(lambda P: smax(d_tube(P, [(0.0, 0.85, 0), (0.02, 1.25, 0), (0.05, 1.7, 0)], [0.20, 0.155, 0.15]), P[:, 1] - 1.62, 0.02), (-0.4, 0.7, -0.4), (0.4, 1.8, 0.4), 0.02)
    fast_mesh("nerve", NV, NF, flesh("nerve", rgb=(0.70, 0.52, 0.40), rough=0.4).m, parent=hold)
    tight()

    def anim(u):
        set_verts(ir, at(0.235 - 0.075 * float(sstep(u, 0.15, 0.8))))
    return anim


@prop("eye_cut", swing=16, yaw=12, frames=84, ground=False, tags="eyeball cut in half: cornea, iris, lens, retina, optic nerve", cam=dict(height=1.9, look=(0, 0, 1)))
def eye_cut():
    hold = K.empty((0, 0, 1.0)); n = 110                                    # the front of the eye is at -x, the cut looks at the camera

    def shell(name, th, ro, ri, m, cols=None, a0=0.0, a1=math.pi):
        """Bowl with a wall between ro and ri, cut open: outer skin, inner skin and the two cut faces."""
        th = np.asarray(th); a = np.linspace(a0, a1, n + 1); P = []; F = []; nn = 0; C_ = []
        def skin(r, flip, part):
            nonlocal nn
            x, q = -r * np.cos(th), r * np.sin(th); A, X = np.meshgrid(a, x); Q = np.repeat(q[:, None], n + 1, 1); V = np.stack([X, Q * np.sin(A), Q * np.cos(A)], -1).reshape(-1, 3)
            k = np.arange(len(th) - 1)[:, None] * (n + 1); j = np.arange(n)[None]; f = np.stack([k + j, k + j + 1, k + n + 2 + j, k + n + 1 + j], -1).reshape(-1, 4)
            P.append(V); F.append((f if flip else f[:, ::-1]) + nn); C_.append(np.full(len(V), part)); nn += len(V)
        skin(ro, True, 0.0); skin(ri, False, 1.0)
        for s in (1, -1):                                                    # cut faces, with a few steps across the wall
            g = np.linspace(0, 1, 5); r = ro[:, None] * (1 - g) + ri[:, None] * g; x = -r * np.cos(th)[:, None]; z = s * r * np.sin(th)[:, None]
            V = np.stack([x, np.zeros_like(x), z], -1).reshape(-1, 3); k = np.arange(len(th) - 1)[:, None] * 5; j = np.arange(4)[None]; f = np.stack([k + j, k + j + 1, k + 6 + j, k + 5 + j], -1).reshape(-1, 4)
            P.append(V); F.append((f if s > 0 else f[:, ::-1]) + nn); C_.append(np.tile(0.2 + 0.6 * g, len(th))); nn += len(V)
        for e in (0, -1):                                                    # rims
            A = a; r = np.array([ro[e], ri[e]]); x = -r * math.cos(th[e]); q = r * math.sin(th[e]); V = np.stack([np.repeat(x[:, None], n + 1, 1), q[:, None] * np.sin(A), q[:, None] * np.cos(A)], -1).reshape(-1, 3)
            j = np.arange(n); f = np.stack([j, j + 1, n + 2 + j, n + 1 + j], -1); P.append(V); F.append((f if e else f[:, ::-1]) + nn); C_.append(np.full(len(V), 0.5)); nn += len(V)
        return fast_mesh(name, np.concatenate(P), np.concatenate(F), m, {"part": np.concatenate(C_).astype(F32)}, parent=hold, sharp=40)
    PI = math.pi; tb = np.linspace(LIM, PI, 150)
    sc = flesh("scl", rough=0.38, coat=0.7, coat_rough=0.12, sss=0.3); sn = sc.noise(4, 5, 0.6); sc.set("Base Color", sc.mix(sn.step(0.3, 0.7), (0.74, 0.68, 0.60), (0.68, 0.56, 0.48))); sc.bump(sc.noise(16, 4), 0.15, 0.015)
    thick = 0.085 + 0.02 * sstep(tb, 2.2, PI); shell("sclera", tb, np.ones(150), 1 - thick, sc.m)
    tc = np.linspace(LIM + 0.10, PI, 140); th2 = 0.085 + 0.02 * sstep(tc, 2.2, PI)
    ch = flesh("choroid", rgb=(0.115, 0.016, 0.012), rough=0.45, coat=0.4); shell("choroid", tc, 1 - th2 + 0.001, 1 - th2 - 0.034, ch.m)
    tr = np.linspace(1.12, PI, 140); th3 = 0.119 + 0.02 * sstep(tr, 2.2, PI); rt = flesh("retina", rough=0.34, coat=0.7, coat_rough=0.10, sss=0.4)
    rn = rt.noise(3.5, 5, 0.6); base = rt.mix(rn.step(0.3, 0.7), (0.62, 0.19, 0.085), (0.72, 0.29, 0.13)); fv = rt.node("VectorMath", {0: rt.obj(), 1: (0.84, 0.0, 0.10)}, out="Value", operation="DISTANCE")
    rt.set("Base Color", rt.mix(fv.step(0.20, 0.02) * 0.6, rt.mix(rt.attr("part", True).step(0.85, 0.6), base, (0.80, 0.45, 0.24)), (0.30, 0.05, 0.02))); rt.bump(rt.noise(22, 4), 0.10, 0.01)
    shell("retina", tr, 1 - th3 + 0.001, 1 - th3 - 0.040 * sstep(tr, 1.10, 1.25) - 0.003, rt.m)
    # cornea: a thick clear dome
    t2 = np.linspace(0.0, 0.93, 60); cx = np.stack([-CO - CR * np.cos(t2), CR * np.sin(t2)], 1); ci = np.stack([-CO + 0.02 - (CR - 0.075) * np.cos(t2), (CR - 0.050) * np.sin(t2)], 1)
    a = np.linspace(0, PI, n + 1)

    def spin(c):
        return np.stack([np.repeat(c[:, :1], n + 1, 1), c[:, 1:2] * np.sin(a), c[:, 1:2] * np.cos(a)], -1).reshape(-1, 3)
    k = np.arange(59)[:, None] * (n + 1); j = np.arange(n)[None]; f = np.stack([k + j, k + j + 1, k + n + 2 + j, k + n + 1 + j], -1).reshape(-1, 4); V = [spin(cx), spin(ci)]; F = [f, f[:, ::-1] + len(V[0])]; nn = 2 * len(V[0])
    for s in (1, -1):
        W = np.stack([np.concatenate([cx[:, 0], ci[:, 0]]), np.zeros(120), s * np.concatenate([cx[:, 1], ci[:, 1]])], 1); q = np.arange(59); g = np.stack([q, q + 1, q + 61, q + 60], 1); V.append(W); F.append((g if s < 0 else g[:, ::-1]) + nn); nn += 120
    co = Sh("cornea2"); fc = co.facing(0.5); gl = co.node("BsdfGlossy", {"Color": (1, 1, 1), "Roughness": 0.08}); df = co.node("BsdfDiffuse", {"Color": (0.62, 0.72, 0.80)})
    see = co.node("MixShader", {0: 0.10 + fc ** 2 * 0.35, 1: co.node("BsdfTransparent", {"Color": (0.93, 0.97, 1.0)}), 2: df}); co.surface(co.node("MixShader", {0: (co.node("Fresnel", {"IOR": 1.4}) * 1.1).min(0.30), 1: see, 2: gl}))
    fast_mesh("cornea", np.concatenate(V), np.concatenate(F), co.m, parent=hold, sharp=40)

    # iris (cut), ciliary body with its folds, the threads that hold the lens
    at, IF, IC = iris(0.21, 0.565, -0.70, 1100, 110); V = at(0.21); W = np.stack([V[:, 1], -V[:, 0], V[:, 2]], 1); keep = (W[IF][:, :, 1] > 0).all(1)
    iv = np.concatenate([W, W + np.array((0.045, 0, 0), F32)]); fr = IF[keep]; fast_mesh("iris", iv, np.concatenate([fr, fr[:, ::-1] + len(W)]), iris_mat(), {"Col": np.concatenate([np.clip(IC * 1.7 + np.array((0.055, 0.030, 0.012)), 0, 0.9), IC * 0.15])}, parent=hold)
    lit = K.point((0, 0, 0), 5.0, (1.0, 0.96, 0.90), 0.12); lit.parent = hold; lit.location = (-1.02, -0.30, 0.10)                          # light in the front chamber
    ie = flesh("iriscut", rgb=(0.20, 0.09, 0.04), rough=0.45)
    for s in (1, -1):
        K.box(0.055, 0.02, 0.36, (-0.705, 0.006, s * 0.39), ie.m, 0.012, parent=hold, rot=(0, s * 0.05, 0))

    def cil(P):
        r = np.linalg.norm(P[:, 1:], axis=1); an = np.arctan2(P[:, 1], P[:, 2]); q = np.stack([P[:, 0], r, 0 * r], 1); d = smin(d_ell(q, (-0.60, 0.66, 0), (0.17, 0.085, 1), (0, 0, 48)), d_ell(q, (-0.65, 0.60, 0), (0.07, 0.075, 1)), 0.05)
        ribs = np.abs(np.sin(an * 36)) ** 0.7; d = d + 0.040 * (1 - ribs) * sstep(r, 0.72, 0.60)
        return smax(smax(d, r * 0 + np.linalg.norm(P, axis=1) - 0.93, 0.01), -P[:, 1] - 0.002, 0.006)
    CV, CF = sdf_mesh(cil, (-0.90, -0.03, -0.90), (-0.35, 0.90, 0.90), 0.0135); cb = flesh("ciliary", rough=0.36, coat=0.6); cb.set("Base Color", cb.mix(cb.noise(9, 5).step(0.3, 0.7), (0.20, 0.035, 0.026), (0.40, 0.12, 0.085)))
    cb.bump(cb.noise(30, 4), 0.2, 0.01); fast_mesh("ciliary", CV, CF, cb.m, parent=hold)
    le = Sh("lens", (1.0, 0.95, 0.80), rough=0.06, trans=0.93, ior=1.20, coat=1.0, coat_rough=0.05); clear("lens", (1.0, 0.97, 0.90), s=le, shadow=0.9); prof = [(-0.185, 0), (-0.176, 0.12), (-0.140, 0.27), (-0.070, 0.395), (0.005, 0.440), (0.090, 0.395), (0.170, 0.27), (0.222, 0.12), (0.236, 0)]
    lp = K.smooth_profile([(r, x) for x, r in prof], 8); ln = K.lathe([(max(r, 0), x) for r, x in lp], (-0.45, 0.0, 0), le.m, 128, "X", hold, 180)
    th_ = [np.linspace(q, q, 1) for q in ()]; b = np.linspace(0.02, PI - 0.02, 64); A_ = []; B_ = []
    for q in b:
        for dx, ex in ((-0.05, -0.05), (0.04, 0.05)):
            A_.append((-0.45 + dx, 0.40 * math.sin(q), 0.40 * math.cos(q))); B_.append((-0.62 + ex, 0.60 * math.sin(q), 0.60 * math.cos(q)))
    parts = [(*tube_np(np.array([p, (np.array(p) + r_) / 2, r_]), 0.0032, 6), 0.0) for p, r_ in zip(A_, B_)]; v, f, _ = join_np([(v, f, np.zeros((len(v), 1), F32)) for v, f, _ in parts])
    fast_mesh("zonule", v, f, flesh("zonule", rgb=(0.75, 0.70, 0.62), rough=0.3).m, parent=hold)

    # optic nerve, cut along its length, and the vessels that fan out from it over the retina
    zc = -0.20; pth = [(0.80, 0, zc), (1.0, 0, zc * 1.12), (1.25, 0, zc * 1.35), (1.72, 0, zc * 2.0)]; c = curve(pth, 12)

    def about(P):
        """Along the nerve: distance from its middle line, angle around it."""
        zz = np.interp(P[:, 0], c[:, 0], c[:, 2]); v = (P[:, 2] - zz) * 0.95; return np.hypot(P[:, 1], v), np.arctan2(v, P[:, 1])

    def sheath(P):
        q, an = about(P); x = P[:, 0]; ro = np.interp(x, (0.80, 1.0, 1.18, 1.7), (0.120, 0.150, 0.172, 0.176)) + 0.004 * noise3(P * 7, 2)
        edge = 1.455 + 0.018 * np.sin(an * 2 + 1) + 0.010 * np.sin(an * 5); d = np.maximum(smax(q - ro, x - edge, 0.012), -np.maximum(q - ro + 0.036, 0.90 - x) * 1.0)
        return smax(d, -P[:, 1] - np.interp(x, (0.985, 1.07), (0.008, 0.30)), 0.010)                                             # whole outside the eye, cut open where it passes the wall
    SV, SF = sdf_mesh(sheath, (0.76, -0.22, -0.72), (1.55, 0.22, 0.05), 0.0095, slack=1.6); sh = flesh("nsheath", rough=0.42, coat=0.45, coat_rough=0.15, sss=0.25); sn2 = sh.noise(1.0, 5, 0.6, vec=sh.vec(scale=(4, 26, 26)))
    sh.set("Base Color", sh.mix(sn2.step(0.35, 0.7), (0.68, 0.54, 0.44), (0.56, 0.35, 0.27))); sh.bump(sn2 * 0.6 + sh.noise(40, 4) * 0.3, 0.25, 0.012); fast_mesh("sheath", SV, SF, sh.m, parent=hold)
    cn, cz = np.array((0.80, -0.60, 0.0), F32), 1.60 * 0.80; rg = np.random.default_rng(3); ph = np.sqrt((np.arange(46) + 0.5) / 46) * 0.122; pa = np.arange(46) * 2.39996; BC = np.stack([ph * np.cos(pa), ph * np.sin(pa)], 1) + rg.normal(0, 0.003, (46, 2))

    def cells(P):
        zz = np.interp(P[:, 0], c[:, 0], c[:, 2]); tw = 0.35 * (P[:, 0] - 1.3); u, v = P[:, 1], (P[:, 2] - zz) * 0.95; u, v = u * np.cos(tw) - v * np.sin(tw), u * np.sin(tw) + v * np.cos(tw)
        return np.sqrt((u[:, None] - BC[None, :, 0]) ** 2 + (v[:, None] - BC[None, :, 1]) ** 2)

    def bundle(P):
        d = cells(P).min(1) - 0.0165; q = about(P)[0]; d = np.minimum(d, q - 0.095); return smax(smax(d, P @ cn - cz + 0.0, 0.006), -P[:, 1] - np.interp(P[:, 0], (0.985, 1.07), (0.004, 0.30)), 0.006)      # many round cords, cut off at a slant
    NV, NF = sdf_mesh(bundle, (0.78, -0.17, -0.72), (1.76, 0.17, 0.0), 0.0075, slack=1.6); D2 = cells(NV); own = D2.argmin(1); two = np.partition(D2, 1, axis=1); gap = sstep(two[:, 1] - two[:, 0], 0.012, 0.002); face_ = sstep(NV @ cn - cz, -0.010, -0.003); q_, _ = about(NV)
    tone = rg.uniform(0, 1, 46)[own]; streak = 0.5 + 0.5 * noise3(np.stack([NV[:, 0] * 3 + own * 7.1, NV[:, 1] * 60, NV[:, 2] * 60], 1), 3); col = lerp(np.array((0.74, 0.56, 0.36)), np.array((0.60, 0.38, 0.22)), np.clip(0.5 * tone + 0.6 * (streak - 0.3), 0, 1))
    col = lerp(col, np.array((0.80, 0.66, 0.46)), face_ * 0.7); col = lerp(col, np.array((0.20, 0.075, 0.045)), gap * (0.75 + 0.2 * face_))
    for k_, rgb_ in ((0, (0.50, 0.015, 0.015)), (1, (0.09, 0.045, 0.20))):
        col = lerp(col, np.array(rgb_), (own == k_) * np.maximum(face_, NV[:, 0] < 1.07) * 0.95)                                    # the artery and the vein in the middle
    ne = flesh("nerve2", rough=0.36, coat=0.6, sss=0.25); ne.set("Base Color", ne.attr("Col")); ne.bump(ne.noise(1.0, 4, vec=ne.vec(scale=(10, 90, 90))), 0.25, 0.008); fast_mesh("nerve", NV, NF, ne.m, {"Col": col}, parent=hold)
    rng = np.random.default_rng(7); BV, BF = ico_np(6); BV = BV * (1 - 0.166 - 0.02 * sstep(np.arccos(np.clip(-BV[:, 0], -1, 1)), 2.2, PI))[:, None]; sk = Skin(BV, BF[:, ::-1] if BF.shape[1] == 3 else BF); src = np.array((0.79, 0.05, zc)); parts = []
    st = [(src, (-0.1, 0.9, 1)), (src, (-0.2, 0.8, -0.8)), (src, (0.1, 1, 0.15)), (src, (0.1, 0.35, 1))]
    for col_, r0, w in (((0.36, 0.02, 0.016), 0.012, 0), ((0.13, 0.012, 0.05), 0.0145, 1)):
        s0 = [(p + np.array((0, 0.012 * w, 0.02 * w)), (d[0], d[1] + 0.25 * w, d[2])) for p, d in st]
        v, f, _ = vessel_tree(sk, s0, rng, r0, 0.0028, 1.55, 9, 0.03, 0, 0.35, 2, 0.1, 7); ok = v[:, 1] > 0.0; f = f[ok[f].all(1)]
        fast_mesh("rv", v, f, flesh(f"rv{w}", rgb=col_, rough=0.3).m, parent=hold)
    K.sphere(0.10, (0.812, 0.02, zc), flesh("disc", rgb=(0.86, 0.60, 0.33), rough=0.35).m, (0.18, 1, 1), hold, 48)
    tight()


# ================================================================== ear
def skin(name, rgb=(0.50, 0.265, 0.165), rough=0.46, pores=60, red=(0.52, 0.165, 0.105)):
    """Living skin, medium brown: pores, small lines, uneven redness, light going a little way in. Attributes red and dark (0..1) add to it."""
    s = Sh(name, rough=rough, sss=0.40, coat=0.12, coat_rough=0.35); s.set("Subsurface Radius", (1.0, 0.36, 0.20)); s.set("Subsurface Scale", 0.045)
    b1, b2 = s.noise(2.4, 5, 0.6), s.noise(16, 5, 0.65); c = s.mix(b1.step(0.3, 0.72), tuple(0.86 * q for q in rgb), tuple(1.08 * q for q in rgb)); c = s.mix(b2.step(0.45, 0.8) * 0.35, c, red)
    c = s.mix(s.attr("red", True), c, red); c = s.mix(s.attr("dark", True), c, tuple(0.16 * q for q in rgb)); s.set("Base Color", c)
    v = s.vor(pores, "SMOOTH_F1", smooth=0.25); ln = s.vor(pores * 0.55, "DISTANCE_TO_EDGE")
    s.bump(v.step(0.05, 0.5) * 0.6 + ln.step(0.0, 0.10) * 0.35 + s.noise(pores * 0.3, 5, 0.6) * 0.7, 0.24, 0.010); s.set("Roughness", b2.step(0.3, 0.7, rough - 0.08, rough + 0.10))
    return s


def ear_field(bare=False, wide=1.0):
    """Distance field of an outer ear (about 2 high, seen from the side, face to the left, opening towards -y). wide > 1: more of the head around it."""
    hel = curve([(0.10, 0.21, 0.93, 0.020), (-0.04, 0.12, 0.96, 0.042), (-0.22, 0.02, 1.05, 0.056), (-0.37, -0.03, 1.25, 0.062), (-0.385, -0.07, 1.52, 0.066), (-0.25, -0.14, 1.78, 0.073), (0.02, -0.23, 1.92, 0.076), (0.30, -0.31, 1.84, 0.074), (0.49, -0.355, 1.60, 0.071), (0.55, -0.355, 1.30, 0.066),
                 (0.52, -0.32, 1.02, 0.057), (0.43, -0.265, 0.76, 0.048), (0.31, -0.19, 0.54, 0.038), (0.23, -0.14, 0.40, 0.026)], 3)
    ant = curve([(0.10, -0.13, 0.47, 0.070), (0.21, -0.19, 0.58, 0.062), (0.305, -0.245, 0.80, 0.060), (0.33, -0.265, 1.04, 0.066), (0.29, -0.235, 1.27, 0.070), (0.23, -0.185, 1.46, 0.062), (0.14, -0.12, 1.62, 0.045)], 3)
    low = curve([(0.28, -0.22, 1.24, 0.064), (0.14, -0.165, 1.33, 0.056), (-0.04, -0.09, 1.38, 0.048), (-0.22, -0.02, 1.41, 0.040)], 3)

    def f(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        out = smin(smin(np.hypot((x - 0.07) / 0.52, (z - 1.36) / 0.60), np.hypot((x - 0.02) / 0.42, (z - 0.80) / 0.62), 0.2), np.hypot((x + 0.05) / 0.21, (z - 0.30) / 0.25), 0.35)
        plate = 0.045 - 0.33 * np.clip(x + 0.30, 0, 1) * (0.45 + 0.55 * sstep(z, 0.3, 1.0)) - 0.03 * sstep(z, 0.6, 0.2)
        bowl = sstep(np.hypot((x + 0.03) / 0.33, (z - 0.86) / 0.37), 1.10, 0.45); cym = sstep(np.hypot((x + 0.03) / 0.28, (z - 1.20) / 0.12), 1.7, 0.1); tri = sstep(np.hypot((x - 0.0) / 0.22, (z - 1.56) / 0.13), 1.3, 0.2)
        mid = plate + 0.27 * bowl + 0.11 * cym + 0.05 * tri
        fat_ = 0.055 * 4 * bowl * (1 - bowl) + 0.030 * 4 * cym * (1 - cym); mid = mid + fat_                                    # steep walls stay as thick as the rest
        d = np.maximum((np.abs(y - mid) - 0.040 - fat_) * 0.50, (out - 0.99) * 0.40)
        d = smin(d, d_tube(P, hel[:, :3], hel[:, 3]), 0.062); d = smin(d, d_tube(P, ant[:, :3], ant[:, 3]), 0.10); d = smin(d, d_tube(P, low[:, :3], low[:, 3]), 0.075)
        d = smin(d, d_ell(P, (-0.035, -0.105, 0.285), (0.225, 0.072, 0.245), (0, 0, -16)), 0.20)                            # lobe
        d = smin(d, d_ell(P, (0.105, -0.150, 0.50), (0.090, 0.055, 0.065)), 0.10)                                             # antitragus
        # the side of the head behind it, open where the ear bowl goes in
        head = smin(d_ell(P, (-0.12, 2.30, 0.95), (2.4, 2.24, 2.6)), d_ell(P, (-0.62, 0.20, 0.92), (0.46, 0.15, 1.5)), 0.2); edge = np.hypot((x + 0.10) / 0.84, (z - 0.98) / 1.13); head = smax(head, (edge - wide) * 0.72, 0.10); head = smax(head, y - 0.42 - 0.8 * (wide > 1), 0.04)
        head = smax(head, -np.maximum((y - mid + 0.005) * 0.5, (out - 0.93) * 0.40), 0.03); head = np.minimum(head, d_ell(P, (-0.12, 0.40, 0.84), (0.36, 0.10, 0.36)))
        if bare:
            head = smax(d_ell(P, (-0.10, 0.34, 0.92), (0.36, 0.20, 0.50)), (mid - 0.005 - y) * 0.5, 0.03)
        d = smin(d, head, 0.055)
        trag = smin(d_ell(P, (-0.285, -0.035, 0.79), (0.115, 0.036, 0.110), (0, -14, 30)), d_ell(P, (-0.36, 0.05, 0.86), (0.14, 0.09, 0.26)), 0.16)
        d = smin(d, trag, 0.11) + 0.012 * noise3(P * 2.6, 8)
        hole = d_tube(P, [(-0.10, 0.10, 0.80), (-0.17, 0.22, 0.81), (-0.21, 0.27, 0.82)], [0.110, 0.095, 0.080])
        return smax(d, -hole, 0.05)
    return f, hel, ant


@prop("ear", swing=15, yaw=-3, frames=78, ground=False, tags="human outer ear with skin and hair around it, side view", cam=dict(height=1.3, look=(0, 0, 1)))
def ear():
    rng = np.random.default_rng(3); f, hel, ant = ear_field(False, 1.75); V, F = sdf_mesh(f, (-1.75, -0.50, -1.15), (1.62, 1.10, 3.15), 0.0225, slack=2.3); N = normals(V, F); net = Net(V, F)
    s = skin("earskin", pores=46); r = np.exp(-np.maximum(d_tube(V, hel[:, :3], hel[:, 3]), 0) / 0.05) * 0.5 + 0.45 * np.exp(-((V[:, 0] + 0.05) ** 2 + (V[:, 2] - 0.26) ** 2) / 0.05)
    hole = np.hypot(V[:, 0] + 0.17, V[:, 2] - 0.81); dk = sstep(V[:, 1], 0.20, 0.33) * sstep(hole, 0.20, 0.12); V = V + N * (0.004 * fbm(V * 6, 3, seed=1))[:, None]
    ao = net.smooth(np.einsum("ij,ij->i", net.smooth(V, 9) - V, N).astype(F32), 2); r = np.clip(r + 5 * np.clip(ao, 0, 0.06), 0, 0.8)
    # skin and hair melt away in a soft oval, there is no edge
    def soft(q):
        x, _, z = q.xyz(); return ((((x + 0.06) / 1.22) ** 2 + ((z - 1.02) / 1.44) ** 2) ** 0.5).step(1.0, 0.66)

    # hairline: sideburn in front, over the ear, and down behind it
    x, z = V[:, 0], V[:, 2]
    def line(x, z):
        side = np.interp(z, (0.55, 0.75, 1.3, 1.9, 2.1), (-1.02, -0.74, -0.62, -0.42, 0.0)); front_ = side - x                                      # in front of the ear
        over = z - np.interp(x, (-0.60, -0.35, 0.10, 0.45, 0.74, 0.86, 1.3), (1.55, 1.95, 2.12, 2.02, 1.45, 0.60, 0.05)); return np.maximum(np.where(z > 0.55, front_, -1), over)
    behind = sstep(V[:, 1], 0.02, 0.10) * (np.hypot((x - 0.08) / 0.58, (z - 1.10) / 1.05) > 0.97); e = line(x, z) + 0.05 * noise3(V * 5, 3); g = sstep(e, -0.04, 0.10) * behind * sstep(z - 0.25 * x, 0.35, 0.75) * (np.hypot((x + 0.06) / 1.25, (z - 1.02) / 1.48) < 1.05)
    s.put(s.b.inputs["Alpha"], soft(s)); fade(s, soft(s)); shade = 0.70 * g
    K.subsurf(fast_mesh("ear", V, F, s.m, {"red": (r * (1 - g)).astype(F32), "dark": np.clip(dk * 0.95 + shade, 0, 1).astype(F32)}), 1)

    def skull(P):
        return smin(d_ell(P, (-0.12, 2.30, 0.95), (2.4, 2.24, 2.6)), d_ell(P, (-0.62, 0.20, 0.92), (0.46, 0.15, 1.5)), 0.2)

    def flow(p, n):
        a = np.interp(p[:, 0], (-0.9, -0.3, 0.3, 0.9), (0.05, 0.35, 0.65, 0.45)); w = 0.22 * noise3(p * 2.2, 8) + 0.10 * noise3(p * 7, 9); a = a + w; return np.stack([np.sin(a), 0 * a, -np.cos(a)], 1).astype(F32)
    root = on_surface(V, F, 26000, rng, (g ** 1.5 + 1e-6).astype(F32)); L = (0.16 + 0.42 * sstep(root[:, 2], 1.5, 2.3)) * rng.uniform(0.55, 1.1, len(root)); L = L * (0.45 + 0.55 * sstep(line(root[:, 0], root[:, 2]), 0.0, 0.25)); L = L.astype(F32)
    P = comb(root, skull, flow, L, (L * rng.uniform(0.10, 0.30, len(L)) + 0.01).astype(F32), 9, 900, 0.5, rng, 0.012)
    sf = lambda p: sstep(np.hypot((p[:, 0] + 0.06) / 1.22, (p[:, 2] - 1.02) / 1.44), 1.0, 0.66)      # noqa: E731
    far, mid = sf(P[:, -1]), sf(P[:, 4]); ok = (mid > 0.9 * rng.random(len(P))) & (np.minimum(far, mid) > 0.03); P, mid = P[ok], mid[ok]; bpy.context.scene.cycles.transparent_max_bounces = 40
    strands("hair", P, rng.uniform(0.0030, 0.0046, len(P)) * (0.5 + 0.5 * mid), hair_mat("earhair", 0.97, 0.3, 0.28, soft))
    # fine down on the rim, the lobe and the cheek
    w = (1 - g) * (N[:, 1] < -0.10) * (V[:, 1] < 0.55) * (hole > 0.33); tv = on_surface(V, F, 4200, rng, (w + 1e-6).astype(F32)); lv = rng.uniform(0.035, 0.085, len(tv)).astype(F32)
    i = np.array([0]); T = BVHTree.FromPolygons(V.tolist(), F.tolist()); nn = np.array([T.find_nearest(Vector(p))[1] for p in tv], F32); d = np.array((0.45, 0, -0.9), F32) + 0.5 * rng.normal(size=(len(tv), 3)); d = d - nn * (d * nn).sum(1, keepdims=True); d /= np.linalg.norm(d, axis=1, keepdims=True); t = np.linspace(0, 1, 6)[None, :, None]
    strands("down", tv[:, None] + (d[:, None] * t + nn[:, None] * (0.55 * np.sin(t * 1.9))) * lv[:, None, None], 0.00075, hair_mat("eardown", 0.14, 0.6, 0.35, soft)); fit_to((-1.10, -0.1, -0.24), (0.98, 0.1, 2.28))


def cut_sheet(name, inside, paint, lo, hi, h, m, y=-0.0015, parent=None):
    """The flat face of something cut open, drawn very finely: inside(x, z) < 0 is solid, paint(x, z, d) → colour, depth of the relief."""
    nx, nz = int((hi[0] - lo[0]) / h) + 1, int((hi[1] - lo[1]) / h) + 1; X, Z = np.meshgrid(lo[0] + np.arange(nx) * h, lo[1] + np.arange(nz) * h, indexing="ij"); x, z = X.ravel().astype(F32), Z.ravel().astype(F32)
    d = inside(x, z); e = h * 0.5; gx = (inside(x + e, z) - inside(x - e, z)) / h; gz = (inside(x, z + e) - inside(x, z - e)) / h; g2 = np.maximum(gx ** 2 + gz ** 2, 0.3)
    mv = np.where((d > 0) & (d < 1.6 * h), d / g2, 0); x, z = x - gx * mv, z - gz * mv                                 # the outermost points slide onto the outline
    col, rel = paint(x, z, d); V = np.stack([x, y + rel, z], 1); i = np.arange(nx - 1)[:, None] * nz; j = np.arange(nz - 1)[None]
    F = np.stack([i + j, i + nz + j, i + nz + j + 1, i + j + 1], -1).reshape(-1, 4); F = F[(d[F] < 1.5 * h).all(1) & (d[F] < 0).any(1)]
    use = np.unique(F); num = np.zeros(len(V), np.int32); num[use] = np.arange(len(use))
    return fast_mesh(name, V[use], num[F], m, {"Col": np.clip(col[use], 0, 1)}, parent=parent)


def cut_mat(name="cutface", rough=0.42, coat=0.45):
    s = flesh(name, rough=rough, coat=coat, coat_rough=0.2, sss=0.18); s.set("Base Color", s.attr("Col")); s.set("Subsurface Scale", 0.02); s.bump(s.noise(55, 4, 0.6), 0.12, 0.008)
    return s.m


def p3(x, z, y=0.0):
    return np.stack([x, np.full_like(x, y), z], 1)


@prop("ear_cut", swing=11, yaw=7, frames=84, ground=False, tags="ear cross-section: canal, eardrum, ossicles, cochlea", cam=dict(height=1.5, look=(0, 0, 1)))
def ear_cut():
    ef, *_ = ear_field(True); S = 0.80; th = math.radians(-50); c, s_ = math.cos(th), math.sin(th); o = np.array((-0.50, 0.02, 0.95), F32); l0 = np.array((0.17, 0.24, 0.81), F32)

    def pinna_(P):
        q = P - o; x, y = q[:, 0] * c + q[:, 1] * s_, -q[:, 0] * s_ + q[:, 1] * c; q = np.stack([-(x / S + l0[0]), y / S + l0[1], q[:, 2] / S + l0[2]], 1)
        return ef(q) * S
    pinna = boxed(pinna_, (-1.25, -0.72, 0.18), (0.05, 0.50, 1.95), 0.06)
    can = curve([(-0.62, 0, 0.93, 0.120), (-0.42, 0, 0.945, 0.115), (-0.20, 0, 1.00, 0.098), (0.02, 0, 0.99, 0.092), (0.24, 0, 0.95, 0.112)], 4)
    eus = curve([(0.44, 0.02, 0.86, 0.085), (0.60, 0.02, 0.68, 0.050), (0.84, 0.02, 0.48, 0.045), (1.08, 0.02, 0.35, 0.062), (1.27, 0.02, 0.22, 0.08)], 4)
    a = np.linspace(0, TAU * 2.55, 64); q = a / a[-1]; Rc = 0.215 * (1 - q) ** 0.85 + 0.018; cc = np.array((1.045, 0.0, 0.875))
    co = np.stack([cc[0] + Rc * np.cos(2.5 - a), 0.075 - 0.19 * q, cc[1] * 0 + cc[2] + Rc * np.sin(2.5 - a)], 1).astype(F32); cr = 0.071 * (1 - q) ** 0.70 + 0.023

    def loop(cen, u, v, r):
        w = np.linspace(-2.3, 2.3, 22)[:, None]; return (np.array(cen) + r * (np.cos(w) * np.array(u) + np.sin(w) * np.array(v))).astype(F32)
    ves = (0.825, 0.055, 1.055); k3 = 0.7
    lp = [loop((0.82, 0.045, 1.265), (0.0, -0.10, 1), (1, 0.15, 0), 0.150), loop((0.94, 0.09, 1.21), (0.75, 0.1, 0.65), (-0.45, 0.75, 0.45), 0.135), loop((0.700, 0.02, 1.14), (-0.80, -0.35, 0.32), (0.30, -0.10, 0.94), 0.115)]

    def inner_(P):
        d = np.minimum(d_tube(P, co, cr), 9); d = smin(d, d_ell(P, ves, (0.095, 0.075, 0.105)), 0.05); d = smin(d, d_tube(P, [ves, co[0]], [0.07, cr[0]]), 0.04)
        for w in lp:
            r = np.full(len(w), 0.027, F32); r[:3] = 0.036; r[-3:] = 0.036; d = smin(d, d_tube(P, w, r), 0.03); d = smin(d, d_tube(P, [w[0], ves], 0.028), 0.03); d = smin(d, d_tube(P, [w[-1], ves], 0.028), 0.03)
        return d
    inner = boxed(inner_, (0.54, -0.16, 0.52), (1.36, 0.36, 1.50), 0.06)
    mid = lambda P: smin(d_ell(P, (0.45, 0.0, 1.06), (0.215, 0.26, 0.300), (0, 14, 0)), d_tube(P, eus[:, :3], eus[:, 3]), 0.06)                        # noqa: E731
    nv = curve([(1.07, 0.08, 0.92, 0.07), (1.24, 0.05, 1.02, 0.075), (1.42, 0.03, 1.13, 0.085), (1.62, 0.02, 1.25, 0.09)], 5)

    def outline(P):
        x, z = P[:, 0] - 0.48, P[:, 2] - 0.96; w = 0.030 * noise3(P * 2.2, 3); d = (np.abs(x / 0.96) ** 3.2 + np.abs(z / 0.70) ** 3.2) ** (1 / 3.2); return (d - 1) * 0.66 + w

    def holes(P):
        d = np.minimum(d_tube(P, can[:, :3], can[:, 3]), mid(P)); d = np.minimum(d, inner(P) - 0.022); return np.minimum(d, d_tube(P, nv[:, :3], nv[:, 3] + 0.012))

    def block(P):
        d = smax(outline(P), P[:, 1] - 0.42, 0.10); d = smax(d, -P[:, 1], 0.004); return smax(d, -holes(P), 0.012)

    def whole(P):
        pin = smax(pinna(P), -np.maximum(d_tube(P, can[:, :3], can[:, 3]), -9), 0.03); pin = smax(pin, P[:, 0] + 0.36 - 0.5 * np.abs(P[:, 1]), 0.03); return smin(block(P), pin, 0.022)
    V, F = sdf_mesh(whole, (-1.30, -0.75, 0.15), (1.55, 0.50, 1.95), 0.0215, slack=2.2); flat = (np.abs(V[:, 1]) < 0.008) & (V[:, 0] > -0.46) & (pinna(V) > 0.012); F = F[~(flat[F].all(1) & (normals(V, F)[F][:, :, 1] < -0.8).all(1))]; dc = d_tube(V, can[:, :3], can[:, 3]); dm = mid(V); di = inner(V)
    s = skin("ecskin", pores=60, rough=0.44); isk = sstep(V[:, 0], -0.30, -0.42); lin = s.attr("lin", True); bone = s.mix(s.noise(18, 5).step(0.35, 0.7), (0.62, 0.44, 0.28), (0.76, 0.62, 0.44)); pink = s.mix(s.noise(7, 4).step(0.3, 0.7), (0.56, 0.19, 0.14), (0.68, 0.33, 0.25))
    old = s.b.inputs["Base Color"].links[0].from_socket
    s.set("Base Color", s.mix(s.attr("skin", True), s.mix(lin, bone, pink), Val(s, old)))
    fast_mesh("block", V, F, s.m, {"skin": isk.astype(F32), "lin": np.maximum(sstep(dc, 0.05, 0.02), sstep(dm, 0.05, 0.02)).astype(F32), "red": 0.25 * isk, "dark": np.zeros(len(V), F32)})

    # ---- the cut face
    def paint(x, z, d):
        P = p3(x, z); d1, d2 = worley(np.stack([x * 26, 0 * x, z * 26], 1) + 0.5 * noise3(P * 9, 2)[:, None], 3); n1 = fbm(P * 7, 4, seed=4); n2 = fbm(P * 30, 3, seed=5)
        edge = -outline(P); hc = d_tube(P, can[:, :3], can[:, 3]); hm = np.minimum(mid(P), 9); hi_ = inner(P); hn = d_tube(P, nv[:, :3], nv[:, 3])
        left = sstep(x + 0.05 * n1 + 0.10 * np.abs(z - 0.95), -0.02, -0.08); solid = np.minimum(np.minimum(hm, hi_), np.where(x > -0.05, hc, 9)); dense = np.clip(sstep(solid, 0.075, 0.035) + sstep(edge, 0.05, 0.02), 0, 1)
        por = sstep(d1, 0.42, 0.20) * (1 - dense) * (1 - left) * sstep(n1, -0.6, 0.1); bone = lerp(np.array((0.52, 0.34, 0.19)), np.array((0.66, 0.50, 0.33)), np.clip(0.5 + n2 + 0.4 * dense, 0, 1)); col = lerp(bone, np.array((0.17, 0.022, 0.016)), 0.95 * por)
        f1, f2 = worley(np.stack([x * 21, 0 * x, z * 21], 1), 7); fat = lerp(np.array((0.72, 0.40, 0.10)), np.array((0.42, 0.13, 0.05)), sstep(f2 - f1, 0.14, 0.02)); fat = lerp(fat, np.array((0.50, 0.10, 0.075)), sstep(n1, 0.15, 0.5) * 0.7); col = lerp(col, fat, left)
        cart = left * sstep(np.abs(hc - 0.062 + 0.012 * n1), 0.026, 0.018) * sstep(np.abs(((x * 4.2 + 0.4 * (z > 0.95)) % 1) - 0.5), 0.47, 0.42); col = lerp(col, np.array((0.60, 0.70, 0.72)), cart)
        sk = np.maximum(sstep(edge + 0.012 * n1, 0.055, 0.042) * left, sstep(hc, 0.026, 0.020)); col = lerp(col, np.array((0.66, 0.29, 0.21)), sk); col = lerp(col, np.array((0.40, 0.10, 0.07)), np.maximum(sstep(hm, 0.018, 0.010), 0) * 0.8)
        rel = 0.020 * por - 0.003 * n2 * (1 - left) + left * (0.012 * sstep(f2 - f1, 0.18, 0.0) - 0.006) * (1 - cart) * (1 - sk)
        return col, rel
    cut_sheet("cut", lambda x, z: np.maximum(block(p3(x, z, 0.012)), 0.004 - pinna(p3(x, z))), paint, (-0.60, 0.15), (1.52, 1.75), 0.0060, cut_mat())

    # ---- eardrum: a thin pearly cone, tilted, its middle pulled inwards
    r = np.linspace(0, 0.150, 22); w = np.linspace(-0.05, math.pi + 0.05, 60); R_, W_ = np.meshgrid(r, w, indexing="ij"); R_, W_ = R_.ravel(), W_.ravel(); u = R_ * np.cos(W_); v = R_ * np.sin(W_) * 0.95; dx = 0.040 * (1 - (R_ / 0.15)) ** 1.0
    tl = math.radians(24); dv = np.stack([0.270 + dx * math.cos(tl) - u * math.sin(tl), v, 0.955 + u * math.cos(tl) + dx * math.sin(tl)], 1); k = np.arange(21)[:, None] * 60; j = np.arange(59)[None]; df = np.stack([k + j, k + j + 1, k + 61 + j, k + 60 + j], -1).reshape(-1, 4)
    dm_ = flesh("drum", rgb=(0.72, 0.36, 0.27), rough=0.25, sss=0.5, coat=1.0, coat_rough=0.08); o_ = fast_mesh("drum", dv, df, dm_.m); so = o_.modifiers.new("s", "SOLIDIFY"); so.thickness = 0.016; so.offset = 0
    # ---- hammer, anvil, stirrup
    b3 = flesh("oss", rough=0.34, coat=0.55, sss=0.25); b3.set("Base Color", b3.mix(b3.noise(14, 5).step(0.3, 0.7), (0.80, 0.63, 0.42), (0.88, 0.77, 0.60))); b3.bump(b3.noise(40, 4), 0.15, 0.008); yy = 0.055
    mal = lambda P: smin(d_tube(P, curve([(0.300, yy, 0.945, 0.016), (0.318, yy, 1.03, 0.020), (0.335, yy - 0.005, 1.11, 0.026), (0.365, yy - 0.01, 1.185, 0.040)], 4)[:, :3], curve([(0.016,), (0.020,), (0.026,), (0.036,)], 4)[:, 0]), d_ell(P, (0.372, yy - 0.01, 1.215), (0.055, 0.048, 0.062), (0, 15, 0)), 0.03)   # noqa: E731
    inc = lambda P: smin(smin(d_ell(P, (0.462, yy, 1.205), (0.056, 0.042, 0.050), (0, -20, 0)), d_tube(P, [(0.47, yy, 1.19), (0.505, yy, 1.10), (0.512, yy, 1.02), (0.522, yy - 0.004, 0.990)], [0.034, 0.022, 0.016, 0.015]), 0.03), d_tube(P, [(0.47, yy, 1.215), (0.545, yy + 0.02, 1.245)], [0.034, 0.012]), 0.03)   # noqa: E731
    fp = np.array((0.632, yy, 1.02)); hd = np.array((0.543, yy, 0.988)); arc = lambda sg: curve([tuple(hd), tuple((hd + fp) / 2 + np.array((0.0, -0.006, 0.046 * sg))), tuple(fp + np.array((-0.004, 0, 0.040 * sg)))], 6)[:, :3]   # noqa: E731
    sta = lambda P: smin(smin(np.minimum(d_tube(P, arc(1), 0.0095), d_tube(P, arc(-1), 0.0095)), d_ball(P, hd, 0.017), 0.015), d_ell(P, fp, (0.012, 0.030, 0.056)), 0.012)   # noqa: E731
    for nm, fn in (("malleus", mal), ("incus", inc), ("stapes", sta)):
        W, G = sdf_mesh(fn, (0.24, -0.05, 0.88), (0.70, 0.20, 1.32), 0.0065); piv = np.array((0.300, 0.055, 0.945), F32); fast_mesh(nm, (W - piv) * 1.40 + piv - np.array((0, 0.030, 0), F32), G, b3.m)
    # ---- inner ear and its nerve
    W, G = sdf_mesh(inner_, (0.50, -0.20, 0.52), (1.40, 0.36, 1.52), 0.0125)
    ie = flesh("innerear", rough=0.30, coat=0.8, coat_rough=0.10, sss=0.35); ie.set("Base Color", ie.mix(ie.noise(9, 5).step(0.3, 0.7), (0.52, 0.27, 0.36), (0.66, 0.44, 0.50))); ie.bump(ie.noise(24, 4), 0.14, 0.01); fast_mesh("innerear", W, G, ie.m)
    parts = []; rng = np.random.default_rng(4)
    for k in range(34):
        f = math.sqrt((k + 0.5) / 34) * 0.92; g = k * 2.39996; off = np.stack([0 * nv[:, 0], np.cos(g + nv[:, 0] * 0.8) * f, np.sin(g + nv[:, 0] * 0.8) * f], 1) * nv[:, 3:4]; tb = tube_np(nv[:, :3] + off, 0.0165, 8); parts.append((*tb, np.array(lerp(np.array((0.82, 0.58, 0.20)), np.array((0.88, 0.72, 0.42)), rng.random()), F32)))
    W, G, C_ = join_np(parts); ns = flesh("enerve", rough=0.4, coat=0.4); ns.set("Base Color", ns.attr("Col")); fast_mesh("enerve", W, G, ns.m, {"Col": C_})
    tight()


# ================================================================== a person
EYE = (0.119, -0.256, 1.541)


def head_field():
    """A calm, nobody-in-particular human head (chin at z = 1.05, crown at 2.0, looking towards -y). Works on |x|, so it is symmetric."""
    def f(P):
        q = P.copy(); q[:, 0] = np.sqrt(q[:, 0] ** 2 + 1e-5); x, y, z = q[:, 0], q[:, 1], q[:, 2]
        d = smin(d_ell(q, (0, 0.075, 1.640), (0.325, 0.405, 0.350)), d_ell(q, (0, -0.075, 1.42), (0.248, 0.290, 0.33)), 0.12)
        d = smin(d, d_ell(q, (0, -0.115, 1.215), (0.185, 0.205, 0.145)), 0.10)                                               # lower face
        d = smin(d, d_tube(q, [(0.198, 0.045, 1.34), (0.180, 0.0, 1.245), (0.105, -0.17, 1.140), (0.030, -0.275, 1.105)], [0.055, 0.060, 0.058, 0.055]), 0.09)   # jaw line
        d = smin(d, d_ell(q, (0.0, -0.300, 1.115), (0.070, 0.055, 0.050)), 0.07)                                             # chin
        d = smin(d, d_ell(q, (0.165, -0.215, 1.435), (0.085, 0.080, 0.055), (0, 25, 0)), 0.09)                                # cheek bone
        d = smin(d, d_tube(q, [(0.0, -0.335, 1.600), (0.07, -0.338, 1.622), (0.15, -0.300, 1.628), (0.225, -0.205, 1.585)], [0.022, 0.030, 0.028, 0.020]), 0.07)   # brow
        d = smax(d, -d_ell(q, (0.120, -0.405, 1.543), (0.074, 0.112, 0.046), (0, 0, 14)), 0.050)                               # eye hollow
        d = smax(d, -d_ell(q, (0.105, -0.420, 1.36), (0.05, 0.05, 0.10), (0, 20, 0)), 0.09)                                    # beside the nose
        # nose
        n = d_tube(q, [(0, -0.322, 1.585), (0, -0.368, 1.50), (0, -0.412, 1.415)], [0.022, 0.024, 0.030]); n = smin(n, d_ell(q, (0, -0.425, 1.392), (0.036, 0.040, 0.033)), 0.03)
        n = smin(n, d_ell(q, (0.043, -0.378, 1.376), (0.025, 0.036, 0.025)), 0.022); d = smin(d, n, 0.042); d = smax(d, -d_ell(q, (0.022, -0.402, 1.354), (0.012, 0.022, 0.014)), 0.014)
        # mouth
        d = smin(d, d_ell(q, (0, -0.290, 1.255), (0.095, 0.070, 0.075)), 0.06)
        up = d_tube(q, [(0.0, -0.366, 1.281), (0.018, -0.368, 1.286), (0.055, -0.347, 1.274), (0.094, -0.308, 1.262)], [0.0135, 0.0145, 0.0115, 0.004]); lo = d_tube(q, [(0.0, -0.360, 1.243), (0.04, -0.350, 1.245), (0.092, -0.308, 1.260)], [0.0185, 0.0165, 0.004])
        d = smin(d, up, 0.016); d = smin(d, lo, 0.018); d = smax(d, -d_tube(q, [(0, -0.386, 1.2635), (0.05, -0.366, 1.2625), (0.098, -0.318, 1.2590)], 0.0035), 0.010); d = smax(d, -d_ell(q, (0, -0.392, 1.322), (0.010, 0.018, 0.026)), 0.022)
        # eyes: ball, upper and lower lid
        e = np.array(EYE, F32); v = q - e; ex, ez = v[:, 0], v[:, 2]; k = 1 - (np.abs(ex) / 0.056) ** 2.3; top = 0.0195 * k + 0.012 * ex; bot = -0.0165 * k + 0.012 * ex
        op = np.maximum(ez - top, bot - ez); d = smin(d, smax(d_ball(q, e, 0.0715), np.abs(ex) - 0.074, 0.02), 0.022); d = smax(d, -np.maximum(op, d_ball(q, e, 0.10)), 0.006)
        d = smax(d, -d_tube(q, [(0.060, -0.325, 1.564), (0.09, -0.330, 1.579), (0.13, -0.325, 1.582), (0.180, -0.290, 1.566)], 0.002), 0.010)                              # crease above the lid
        # neck
        k = d_tube(q, [(0, 0.10, 1.35), (0, 0.085, 1.10), (0, 0.115, 0.80)], [0.175, 0.165, 0.190]); k = smin(k, d_tube(q, [(0.20, 0.085, 1.33), (0.155, -0.01, 1.10), (0.045, -0.075, 0.875)], [0.045, 0.042, 0.030]), 0.05)
        k = smin(k, d_ell(q, (0, -0.075, 1.045), (0.030, 0.030, 0.045)), 0.05)
        return smin(d, k, 0.055)
    return f


def fade(s, f):
    """Lets a surface melt away softly where f (0..1 in the shader) goes to 0."""
    first = 1 - s.node("LightPath", out="Transparent Depth").step(0.4, 0.6)                          # what lies behind the outer skin stays hidden
    s.set("Alpha", f.clip() * first); return s


def hair_mat(name="hairs", melanin=0.93, red=0.35, rough=0.30, fade_=None):
    """Real hair fibres; fade_(s) → 0..1 lets them end softly at the edge of the picture."""
    s = Sh(name); h = s.node("BsdfHairPrincipled", {"Melanin": melanin, "Melanin Redness": red, "Roughness": rough, "Radial Roughness": 0.42, "Coat": 0.0, "Random Color": 0.35, "Random Roughness": 0.2},
                             parametrization="MELANIN", model="CHIANG")
    s.surface(h if fade_ is None else s.node("MixShader", {0: fade_(s).clip() * (1 - s.node("LightPath", out="Transparent Depth").step(0.4, 0.6)), 1: s.node("BsdfTransparent"), 2: h})); return s.m


def strands(name, P, r, m, parent=None):
    """Hair: P (hairs, points, 3); r = radius, thinner towards the tips."""
    n, k = P.shape[:2]; c = D.hair_curves.new(name); c.add_curves([k] * n)
    c.attributes["position"].data.foreach_set("vector", P.astype(F32).ravel()); t = np.linspace(0, 1, k); w = np.where(t < 0.55, 1, 1 - 0.75 * (t - 0.55) / 0.45)
    c.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", (np.broadcast_to(np.asarray(r, F32), (n,))[:, None] * w[None]).astype(F32).ravel())
    c.materials.append(m); o = D.objects.new(name, c); K.link(o, parent); return o


def on_surface(V, F, n, rng, keep=None):
    """n random points spread evenly over a mesh; keep = weight per vertex."""
    T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]) if F.shape[1] == 4 else F
    a = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    if keep is not None:
        a = a * keep[T].mean(1)
    i = rng.choice(len(T), n, p=a / a.sum()); u, v = rng.random(n), rng.random(n); q = u + v > 1; u[q], v[q] = 1 - u[q], 1 - v[q]
    return (V[T[i, 0]] + (V[T[i, 1]] - V[T[i, 0]]) * u[:, None] + (V[T[i, 2]] - V[T[i, 0]]) * v[:, None]).astype(F32)


def comb(root, skull, flow, length, lift, k=9, locks=1200, pinch=0.6, rng=None, wave=0.0):
    """Hairs that grow from root over the surface skull (distance field) along flow(p, n) and gather in locks."""
    n = len(root); P = np.empty((n, k, 3), F32); P[:, 0] = root; p = root.copy(); st = (length / (k - 1))[:, None]

    def gr(q):
        e = 0.004; g = np.stack([skull(q + np.eye(3, dtype=F32)[j] * F32(e)) - skull(q - np.eye(3, dtype=F32)[j] * F32(e)) for j in range(3)], 1); return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)
    base = skull(root)
    for i in range(1, k):
        g = gr(p); d = flow(p, g); d = d - g * (d * g).sum(1, keepdims=True); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; p = p + d * st
        t = i / (k - 1); want = base + lift * math.sin(math.pi * min(0.62, 0.62 * t)) ** 0.8; p = p + g * (want - skull(p))[:, None]; P[:, i] = p
    if locks:                                                                       # every hair leans towards the leader of its lock
        lead = rng.choice(n, locks, replace=False); own = np.empty(n, np.int64); R = root[lead]
        for a in range(0, n, 4000):
            own[a:a + 4000] = ((root[a:a + 4000, None] - R[None]) ** 2).sum(2).argmin(1)
        t = np.linspace(0, 1, k)[None, :, None]; g = P[lead[own]] - P; w = pinch * t ** 1.4 * rng.uniform(0.5, 1.0, n)[:, None, None]; P = P + g * w
    if wave:
        P = P + wave * np.linspace(0, 1, k)[None, :, None] * noise3((P * 9).reshape(-1, 3), 5).reshape(n, k, 1) * rng.normal(size=(n, 1, 3))
    return P


@prop("user", swing=12, yaw=199, frames=84, ground=False, studio=dict(world_yaw=180, world_power=0.40), tags="person seen from behind: short black hair, neck, t-shirt", cam=dict(height=1.55, look=(0, 0, 1)))
def user():
    D.lights["rimL"].energy *= 0.10; D.lights["rimR"].energy *= 0.30                                                          # no burnt cheek
    rng = np.random.default_rng(4); f = head_field(); V, F = sdf_mesh(f, (-0.45, -0.55, 0.70), (0.45, 0.55, 2.05), 0.0125, slack=1.5); N = normals(V, F)
    s = skin("userskin", (0.40, 0.205, 0.120), rough=0.50, pores=95, red=(0.42, 0.13, 0.085)); s.set("Subsurface Scale", 0.020)
    crease = 0.0
    for zc, y0 in ((1.215, 0.0), (1.10, 0.02)):                                                                             # the two soft lines across the back of the neck
        crease = crease + 0.0045 * np.exp(-((V[:, 2] - zc - 0.035 * np.abs(V[:, 0]) + 0.006 * noise3(V * 6, 4)) / 0.0075) ** 2) * sstep(V[:, 1], 0.12, 0.22)
    V = V - N * crease[:, None]; K.subsurf(fast_mesh("head", V, F, s.m, {"red": (0.10 + 90 * crease).clip(0, 0.6).astype(F32), "dark": np.clip((60 * crease).clip(0, 0.35) + 0.75 * sstep(np.where(V[:, 1] > 0.02, V[:, 2] - np.interp(V[:, 1], (0.02, 0.10, 0.15, 0.20, 0.25, 0.45), (1.40, 1.44, 1.46, 1.26, 1.150, 1.135)), -1), -0.05, 0.10), 0, 0.8).astype(F32)}), 1)
    # ears
    ef, *_ = ear_field(True); EV, EF = sdf_mesh(lambda P: smax(ef(P), P[:, 1] - 0.42, 0.05), (-0.75, -0.50, -0.05), (0.75, 0.55, 2.1), 0.030, slack=2.2); E_ = EV - np.array((-0.15, 0.30, 1.0), F32); er = np.exp(-((EV[:, 2] - 1.95) / 0.5) ** 2) * 0.35 + 0.18
    for sg in (-1, 1):
        a = E_ * 0.118; a = np.stack([-a[:, 1] * sg * 1.0, a[:, 0], a[:, 2]], 1); W = np.stack([a[:, 0] + sg * 0.285, a[:, 1] + 0.075, a[:, 2] + 1.485], 1)
        K.subsurf(fast_mesh("ear", W, EF if sg > 0 else EF[:, ::-1], s.m, {"red": er.astype(F32), "dark": np.zeros(len(W), F32)}), 1)

    # short hair, hair by hair, growing out of a whorl at the crown
    def skull(P):
        q = P.copy(); q[:, 0] = np.abs(q[:, 0]); d = smin(d_ell(q, (0, 0.075, 1.640), (0.325, 0.405, 0.350)), d_ell(q, (0, 0.10, 1.42), (0.262, 0.27, 0.30)), 0.10); return smin(d, d_tube(q, [(0, 0.10, 1.35), (0, 0.085, 1.10)], [0.178, 0.168]), 0.06)
    y, z = V[:, 1], V[:, 2]; zl = np.interp(y, (-0.40, -0.30, -0.24, -0.17, -0.08, 0.0, 0.035, 0.10, 0.15, 0.20, 0.25, 0.45), (1.845, 1.835, 1.79, 1.68, 1.59, 1.52, 1.40, 1.44, 1.46, 1.26, 1.150, 1.135))
    edge = z - zl + 0.012 * noise3(V * 14, 3); grow = sstep(edge, -0.03, 0.05) + 0.18 * sstep(edge, -0.08, 0.0)               # thins out at the hairline
    root = on_surface(V, F, 90000, rng, grow.astype(F32)); C0 = np.array((0.055, 0.265, 1.850), F32)
    up = sstep(root[:, 2], 1.20, 1.78); L = (0.011 + 0.026 * sstep(root[:, 2], 1.20, 1.55) + 0.120 * up ** 2.6) * rng.uniform(0.62, 1.12, len(root)); L = np.maximum(L, 0.007)

    def flow(p, g):
        r = p - C0; q = np.linalg.norm(r, axis=1, keepdims=True); d = r / (q + 1e-6); sw = np.cross(g, d) * np.exp(-(q / 0.13) ** 2) * 1.6
        d = d + sw + np.array((0, 0, -1), F32) * sstep(q[:, 0], 0.10, 0.45)[:, None] * 0.7; sd = np.cross(g, d); w = 0.42 * noise3(p * 4.5, 8) + 0.26 * noise3(p * 13, 9); return d + sd * w[:, None]
    lift = L * rng.uniform(0.12, 0.34, len(L)) + 0.004; fly = rng.random(len(L)) < 0.015; lift[fly] = L[fly] * rng.uniform(0.4, 0.6, fly.sum())
    P = comb(root, skull, flow, L, lift, 9, 2600, 0.55, rng, 0.004); strands("hair", P, rng.uniform(0.0008, 0.0013, len(P)) * (0.55 + 0.45 * sstep(L, 0.012, 0.05)), hair_mat("hairs", 0.97, 0.25))
    cap = grow > 0.55; keep = cap[F].all(1); sc = Sh("scalp", (0.030, 0.018, 0.013), rough=0.7); fast_mesh("scalp", V + N * 0.0015, F[keep], sc.m)
    tv = on_surface(V, F, 5000, rng, (sstep(edge, -0.20, -0.02) * (edge < 0) * (z < 1.35) * (y > 0.0) + 0.0).astype(F32)); d0 = np.array((0, 0.02, -1), F32); lv = rng.uniform(0.010, 0.022, len(tv)).astype(F32)      # down on the neck
    strands("down", comb(tv, skull, lambda p, g: d0 + 0.4 * noise3(p * 9, 2)[:, None] * np.array((1, 0, 0), F32), lv, lv * 0.35, 5, 0, 0, rng), 0.00042, hair_mat("downm", 0.75, 0.6))

    # t-shirt over back and shoulders, melting away towards the bottom of the picture
    C0b, UP, E2 = np.array((0, 0.070, 0.95), F32), np.array((0, 0, 1), F32), np.array((0, -1, 0), F32)                       # neckline
    fd = lambda q: q.xyz()[2].step(0.02, 0.50)      # noqa: E731

    def torso(P):
        q = P.copy(); q[:, 0] = np.abs(q[:, 0]); d = d_ell(q, (0, 0.13, 0.15), (0.58, 0.335, 0.78)); d = smin(d, d_ell(q, (0.20, 0.27, 0.42), (0.27, 0.17, 0.30), (0, 12, 0)), 0.14); d = smin(d, d_ell(q, (0, 0.06, 0.68), (0.40, 0.215, 0.20)), 0.14); d = smin(d, d_ell(q, (0, 0.175, 0.83), (0.21, 0.135, 0.17)), 0.10)
        d = smin(d, d_tube(q, [(0.12, 0.14, 0.92), (0.42, 0.13, 0.765), (0.625, 0.11, 0.625)], [0.10, 0.135, 0.170]), 0.14); d = smax(d, -d_tube(q, [(0, 0.60, 0.55), (0, 0.61, 0.0)], 0.13), 0.12)
        return smin(d, d_tube(q, [(0.620, 0.11, 0.60), (0.715, 0.09, 0.20), (0.76, 0.05, -0.30)], [0.178, 0.160, 0.145]), 0.05)

    def shirt(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]; dg = np.abs(x); a = noise3(P * 1.7, 3); b = noise3(P * 3.4, 12)
        rid = lambda q: np.exp(-(((q + 0.5) % 1 - 0.5) / 0.17) ** 2)      # noqa: E731                                             # one soft ridge per unit
        arm = rid((z - 0.62) * 3.1 - (dg - 0.6) * 4.4 + 0.75 * a) * sstep(dg, 0.30, 0.52) * sstep(z, 0.72, 0.48) * sstep(dg, 0.80, 0.62)           # pulled towards the armpit
        back = rid(z * 2.1 + 1.25 * np.sign(x) * (dg - 0.1) + 0.9 * a + 0.35 * b) * sstep(dg, 0.55, 0.30) * sstep(z, 0.80, 0.45) * (0.35 + 0.65 * sstep(b, -0.4, 0.5)); slv = rid(z * 5.2 + dg * 1.6 + 0.9 * a) * sstep(dg, 0.64, 0.78) * sstep(z, 0.46, 0.25)
        yoke = rid(dg * 6 + z * 2.4 + 0.8 * b) * sstep(np.hypot(x, (y - 0.12) * 0.8), 0.42, 0.24) * sstep(z, 0.66, 0.80) * 0.5
        d = torso(P) - 0.028 - 0.030 * arm - 0.021 * back - 0.018 * slv - 0.009 * yoke - 0.004 * b; d = smax(d, -0.05 - z, 0.02)
        return smax(d, -np.maximum(np.hypot(x, (P - C0b) @ E2) - 0.210, 0.55 - z), 0.012)
    SV, SF = sdf_mesh(shirt, (-1.05, -0.45, -0.08), (1.05, 0.62, 1.10), 0.0155, slack=1.6)
    cl = Sh("cotton", rough=0.92, sheen=0.25, spec=0.2); th = cl.noise(1.0, 3, 0.7, vec=cl.vec(scale=(330, 330, 90))); mel = cl.noise(1.0, 2, 0.6, vec=cl.vec(scale=(120, 120, 480))); big = cl.noise(3, 4)
    cx, cy, cz = cl.xyz(); near = cz.step(0.48, 0.80)                                                    # the speckle calms down before the cloth melts away
    cl.set("Base Color", cl.mix(((th * 0.6 + mel * 0.4) - 0.5) * (near * 0.7 + 0.3) + 0.5, cl.mix(big.step(0.3, 0.7), (0.012, 0.014, 0.018), (0.030, 0.034, 0.041)), (0.44, 0.455, 0.48)))
    ln = (cx.abs() + (cz - 0.5) * 0.10 - 0.585).abs(); kn = cl.node("TexWave", {"Vector": cl.obj(), "Scale": 95.0, "Distortion": 1.2, "Detail": 2.0, "Detail Scale": 3.0}, out="Fac", bands_direction="X")
    cl.bump(kn * 0.10 + mel * 0.14 + ln.step(0.0, 0.010) * 1.2 - (ln - 0.018).abs().step(0.003, 0.0) * 0.35, 0.40, 0.010); fade(cl, fd(cl)); K.subsurf(fast_mesh("shirt", SV, SF, cl.m), 1)
    CV, CF = sdf_mesh(lambda P: smax(smax(torso(P) - 0.008, np.hypot(P[:, 0], (P - C0b) @ E2) - 0.235, 0.02), 0.6 - P[:, 2], 0.02), (-0.5, -0.4, 0.5), (0.5, 0.5, 1.05), 0.018); fast_mesh("chest", CV, CF, s.m)
    # ribbed collar following the neckline
    w = np.linspace(0, TAU, 160, endpoint=False); path = []; h_ = np.linspace(0.25, -0.40, 130)
    for q in w:
        L_ = (C0b + 0.215 * (np.array((math.cos(q), 0, 0)) + math.sin(q) * E2) + h_[:, None] * UP).astype(F32); path.append(h_[np.argmax(torso(L_) - 0.026 < 0)])
    k = np.hanning(41); k /= k.sum(); hh = np.convolve(np.concatenate([path[-20:], path, path[:20]]), k, "valid"); ring = []
    for j, (dr, dz) in enumerate([(0.016 * math.cos(t) * 0.62 - 0.030 * math.sin(t) * 0.45, 0.034 * math.sin(t) + 0.012) for t in np.linspace(0, TAU, 24, endpoint=False)]):      # a flat upright band, thicker than the cloth
        ring.append(C0b + (0.219 + dr) * (np.cos(w)[:, None] * np.array((1.0, 0, 0)) + np.sin(w)[:, None] * E2) + (hh + dz)[:, None] * UP)
    R_ = np.stack(ring, 1).reshape(-1, 3); i = np.arange(160)[:, None]; j = np.arange(24)[None]; G = np.stack([i * 24 + j, (i + 1) % 160 * 24 + j, (i + 1) % 160 * 24 + (j + 1) % 24, i * 24 + (j + 1) % 24], -1).reshape(-1, 4)
    rb = Sh("rib", rough=0.92, sheen=0.25, spec=0.2); an = rb.attr("ang", True); rv = (an * 150 * TAU).sin(); mm = rb.noise(1.0, 3, 0.7, vec=rb.vec(scale=(330, 330, 90))); rb.set("Base Color", rb.mix(mm, rb.mix(rv.step(-1, 0.6), (0.006, 0.007, 0.009), (0.030, 0.034, 0.041)), (0.40, 0.415, 0.44))); rb.bump(rv * 0.5 + mm * 0.2, 0.5, 0.006)
    ang = np.repeat(np.minimum(w, TAU - w) / TAU, 24); fast_mesh("collar", R_, G, rb.m, {"ang": ang.astype(F32)}); fit_to((-0.86, -0.05, 0.16), (0.86, 0.10, 2.07))


# ================================================================== lungs
@prop("lungs", loop=True, frames=120, swing=8, yaw=0, ground=False, tags="human lungs with windpipe, breathing", cam=dict(height=1.25, look=(0, 0, 1.1)))
def lungs():
    def lung(P, sg):
        q = P.copy(); q[:, 0] = P[:, 0] * sg; x, y, z = q[:, 0], q[:, 1], q[:, 2]
        d = smin(d_ell(q, (0.44, 0.06, 1.38), (0.26, 0.27, 0.45), (0, 8, 0)), d_ell(q, (0.57, 0.05, 0.95), (0.35, 0.34, 0.60)), 0.22); d = smin(d, d_ell(q, (0.62, 0.07, 0.62), (0.40, 0.37, 0.50)), 0.20)
        d = smax(d, -d_ell(q, (0.56, 0.10, -0.02), (0.56, 0.50, 0.44)), 0.07)                                             # resting on the diaphragm
        d = smax(d, -d_ell(q, (0.03, 0.05, 1.18), (0.19, 0.34, 0.75)), 0.09)
        if sg > 0:                                                                                                            # room for the heart, with the little tongue below it
            d = smax(d, -d_ell(q, (0.12, -0.20, 0.70), (0.30, 0.30, 0.36), (0, -22, 0)), 0.07)
        else:
            d = smax(d, -d_ell(q, (0.06, -0.16, 0.66), (0.20, 0.28, 0.40)), 0.07)
        w = 0.030 * noise3(P * 3.0, 4); ob = (z - (0.66 + 0.55 * (x - 0.55) + 0.95 * y) + w) / 1.45; g = np.abs(ob)
        if sg < 0:
            g = np.minimum(g, np.where(ob > 0, np.abs(z - 1.00 - 0.10 * (x - 0.5) + w), 9))
        return d + 0.060 * np.exp(-g / 0.020) + 0.010 * noise3(P * 2.4, 2), g
    s = flesh("lung", rough=0.42, coat=0.45, coat_rough=0.22, sss=0.25); b1, b2 = s.noise(2.2, 5, 0.6), s.noise(13, 6, 0.65); wob = s.node("VectorMath", {0: s.obj(), 1: s.node("VectorMath", {0: s.noise(7, 3, out="Color"), 1: (0.10, 0.10, 0.10)}, operation="MULTIPLY")}, operation="ADD")
    v1, v2 = s.vor(11, "DISTANCE_TO_EDGE", vec=wob), s.vor(27, "DISTANCE_TO_EDGE", vec=wob); c = s.mix(b1.step(0.3, 0.7), (0.52, 0.180, 0.150), (0.64, 0.300, 0.250)); c = s.mix(b2.step(0.42, 0.75) * 0.6, c, (0.42, 0.115, 0.105))
    c = s.mix((1 - v1.step(0.0, 0.030)) * 0.55 + (1 - v2.step(0.0, 0.05)) * 0.28, c, (0.215, 0.055, 0.070)); c = s.mix(s.noise(30, 3).step(0.66, 0.74) * 0.5, c, (0.14, 0.05, 0.06)); s.set("Base Color", s.mix(s.attr("gap", True), c, (0.13, 0.018, 0.022)))
    s.bump(v1.step(0.0, 0.10) * 0.8 + v2.step(0.0, 0.16) * 0.55 + s.noise(40, 4) * 0.4, 0.38, 0.016); obs = []
    for sg in (1, -1):
        V, F = sdf_mesh(lambda P: lung(P, sg)[0], (min(0.05 * sg, 1.12 * sg), -0.45, 0.05), (max(0.05 * sg, 1.12 * sg), 0.55, 1.95), 0.0165, slack=1.8)
        obs.append((fast_mesh("lung", V, F, s.m, {"gap": sstep(lung(V, sg)[1], 0.018, 0.002)}), V))

    # windpipe and the two main branches with their rings of cartilage
    tr = curve([(0, 0.02, 2.24, 0.108), (0, 0.03, 1.90, 0.106), (0.0, 0.05, 1.62, 0.106), (0, 0.06, 1.46, 0.108)], 6); br = [curve([(0, 0.06, 1.47, 0.090), (0.13, 0.065, 1.33, 0.080), (0.30, 0.075, 1.17, 0.070), (0.44, 0.08, 1.05, 0.058)], 5), curve([(0, 0.06, 1.47, 0.092), (-0.10, 0.06, 1.32, 0.086), (-0.24, 0.07, 1.17, 0.076), (-0.40, 0.08, 1.05, 0.060)], 5)]

    def pipe(P):
        d = d_tube(P, tr[:, :3], tr[:, 3])
        for b in br:
            d = smin(d, d_tube(P, b[:, :3], b[:, 3]), 0.030)
        return smax(smax(d, P[:, 2] - 2.20, 0.012), -np.maximum(d_tube(P, [(0, 0.02, 2.5), (0, 0.03, 1.95)], 0.082), 1.98 - P[:, 2]), 0.012)
    V, F = sdf_mesh(pipe, (-0.55, -0.15, 0.95), (0.55, 0.25, 2.25), 0.0125); N = normals(V, F); C_ = np.concatenate([tr[:-1], *br]); seg = np.argmin(((V[:, None] - C_[None, :, :3]) ** 2).sum(2), 1)
    s0 = np.concatenate([2.2 - tr[:-1, 2]] + [1.0 + np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(b[:, :3], axis=0), axis=1))]) for b in br]); T = np.concatenate([np.gradient(a[:, :3], axis=0) for a in (tr[:-1], *br)]); T /= np.linalg.norm(T, axis=1, keepdims=True)
    along = s0[seg] + ((V - C_[seg, :3]) * T[seg]).sum(1); ring = sstep(np.abs((along / 0.086 + 0.05 * noise3(V * 6, 2)) % 1 - 0.5), 0.40, 0.20) * sstep(V[:, 1], 0.14, 0.09) * (V[:, 2] < 2.185); V = V + N * (0.011 * ring)[:, None]
    ts = flesh("trachea", rough=0.36, coat=0.6); ts.set("Base Color", ts.mix(ts.attr("ring", True), ts.mix(ts.noise(9, 4).step(0.3, 0.7), (0.50, 0.17, 0.125), (0.60, 0.27, 0.20)), ts.mix(ts.noise(12, 4).step(0.3, 0.7), (0.66, 0.50, 0.42), (0.74, 0.62, 0.54)))); ts.bump(ts.noise(30, 3), 0.12, 0.01)
    fast_mesh("trachea", V, F, ts.m, {"ring": ring.astype(F32)})
    for nm, rgb, paths in (("lart", (0.16, 0.10, 0.20), [[(0.50, 0.02, 1.15, 0.050), (0.30, -0.03, 1.215, 0.054), (0.13, -0.075, 1.275, 0.060)], [(-0.50, 0.0, 1.12, 0.050), (-0.28, -0.04, 1.195, 0.054), (-0.10, -0.08, 1.265, 0.060)]]),
                             ("lvein", (0.33, 0.045, 0.040), [[(0.50, 0.0, 1.02, 0.036), (0.28, -0.05, 1.075, 0.040), (0.12, -0.08, 1.095, 0.043)], [(0.48, 0.0, 0.90, 0.034), (0.28, -0.04, 0.965, 0.038), (0.13, -0.07, 0.995, 0.040)],
                                                              [(-0.48, 0.0, 0.99, 0.036), (-0.26, -0.06, 1.050, 0.040), (-0.10, -0.08, 1.075, 0.043)], [(-0.46, 0.0, 0.88, 0.034), (-0.26, -0.05, 0.945, 0.038), (-0.11, -0.07, 0.975, 0.040)]])):
        def ves(P):
            d = np.full(len(P), 9, F32)
            for p in paths:
                d = np.minimum(d, d_vessel(P, p, 0.014, 5, depth=0.10))
            return d
        W, G = sdf_mesh(ves, (-0.6, -0.20, 0.80), (0.6, 0.12, 1.40), 0.0095); vs = flesh(nm, rgb=rgb, rough=0.36, coat=0.6); vs.set("Base Color", vs.mix(vs.noise(14, 5).step(0.3, 0.7), tuple(0.75 * q for q in rgb), tuple(1.25 * q for q in rgb))); fast_mesh(nm, W, G, vs.m)
    fit_to((-1.10, 0, 0.06), (1.10, 0, 2.21))

    def anim(u):
        k = float(sstep(u, 0.0, 0.42) * (1 - sstep(u, 0.46, 0.97)))                                                         # in, a short rest, out
        for (o, V) in obs:
            sg = np.sign(V[:, 0].mean()); low = sstep(V[:, 2], 1.75, 0.35); D_ = np.stack([(V[:, 0] - 0.18 * sg) * 0.105 * (0.4 + 0.6 * low), (V[:, 1] - 0.10) * 0.16, -0.115 * low], 1); set_verts(o, V + D_ * (k - 0.35))
    return anim


# ================================================================== bone
@prop("bone", swing=20, yaw=0, frames=84, ground=False, tags="human thigh bone (femur)", studio=dict(world_power=0.40, world_yaw=180), cam=dict(height=1.3, look=(0, 0, 1)))
def bone():
    D.lights["rimL"].energy *= 0.22; D.lights["rimR"].energy *= 0.30

    def fem(P):
        sh = curve([(0.0, 0.03, 0.34, 0.135), (0.0, 0.0, 0.60, 0.108), (-0.005, -0.045, 0.95, 0.088), (-0.01, -0.052, 1.40, 0.086), (-0.02, -0.02, 1.80, 0.096), (-0.035, 0.01, 2.08, 0.122)], 4); d = d_tube(P, sh[:, :3], sh[:, 3])
        d = smin(d, d_tube(P, [(0.0, 0.060, 0.70), (-0.01, 0.050, 1.25), (-0.02, 0.060, 1.80)], [0.018, 0.030, 0.022]), 0.06)                                                                        # rough line at the back
        d = smin(d, d_ell(P, (0.0, 0.0, 0.42), (0.185, 0.125, 0.30)), 0.12)                                                                                                                            # the shaft widens towards the knee
        d = smin(d, d_tube(P, [(-0.06, 0.0, 2.12), (0.09, -0.018, 2.265), (0.25, -0.032, 2.392)], [0.128, 0.106, 0.110]), 0.11); d = smin(d, d_ball(P, (0.300, -0.035, 2.430), 0.150), 0.045)          # neck and head
        d = smin(d, d_ell(P, (-0.125, 0.025, 2.205), (0.098, 0.128, 0.150), (0, -14, 0)), 0.12); d = smin(d, d_ell(P, (0.066, 0.085, 1.965), (0.050, 0.050, 0.068)), 0.08)                                 # trochanters
        d = smin(d, d_tube(P, [(-0.13, 0.10, 2.20), (0.05, 0.11, 2.02)], 0.026), 0.07); d = smin(d, d_tube(P, [(-0.12, -0.095, 2.22), (0.0, -0.105, 2.07), (0.07, -0.075, 1.94)], 0.014), 0.06); d = smax(d, -d_ball(P, (0.450, -0.045, 2.466), 0.026), 0.03)
        k = smin(d_ell(P, (0.122, 0.070, 0.172), (0.122, 0.212, 0.165), (0, 0, -6)), d_ell(P, (-0.126, 0.065, 0.186), (0.124, 0.205, 0.160), (0, 0, 8)), 0.10); k = smin(k, d_ell(P, (0.0, -0.062, 0.235), (0.185, 0.115, 0.150)), 0.09)    # the two rollers and the flat front between them
        d = smin(d, k, 0.10); d = smin(d, d_ell(P, (0.200, 0.05, 0.300), (0.045, 0.075, 0.100)), 0.11); d = smin(d, d_ell(P, (-0.200, 0.05, 0.300), (0.045, 0.075, 0.100)), 0.11)
        d = smax(d, -d_ell(P, (0.0, 0.195, 0.032), (0.052, 0.268, 0.128)), 0.065); return smax(d, -d_ell(P, (0.008, -0.262, 0.14), (0.085, 0.112, 0.25)), 0.12)                                              # notch behind, shallow groove in front
    V, F = sdf_mesh(fem, (-0.36, -0.32, -0.05), (0.52, 0.36, 2.66), 0.0115, slack=1.5); N = normals(V, F); net = Net(V, F); z = V[:, 2]; ends = np.maximum(sstep(z, 0.78, 0.36), sstep(z, 1.92, 2.15))
    cart = np.maximum(sstep(np.linalg.norm(V - np.array((0.30, -0.035, 2.43), F32), axis=1), 0.172, 0.154), sstep(z - 0.55 * np.abs(V[:, 1] + 0.02) * (V[:, 1] > 0) - 0.4 * np.maximum(-V[:, 1], 0), 0.15, 0.07) * (z < 0.5))
    hol = np.zeros(len(V), F32)
    for t, w in ((12, 1.0), (60, 1.0)):                                                                                                                                                                # hollows, small and wide
        hol += w * np.clip(np.einsum("ij,ij->i", net.smooth(V, t) - V, N) / (0.0022 if t < 20 else 0.010), -0.4, 1)
    hol = net.smooth(hol, 3); worn = fbm(V * 15, 4, seed=3); ridge_ = np.maximum(0, fbm(V * np.array((17, 17, 1.6), F32), 3, seed=9)); rgh = sstep(V[:, 1], 0.02, 0.09) * sstep(np.abs(V[:, 0] + 0.01), 0.06, 0.02) * sstep(z, 0.6, 0.8) * sstep(z, 2.0, 1.8)
    V = V + N * (0.0055 * worn * (1 - 0.8 * cart) * (0.30 + ends) - 0.0035 * ridge_ * (1 - ends) + 0.006 * rgh * fbm(V * 30, 3, seed=6) + 0.006 * fbm(V * np.array((5, 5, 1.5), F32), 3, seed=5) * (1 - cart))[:, None]
    rng = np.random.default_rng(8)                                                                                                                                                                      # nicks and small holes for blood vessels
    nick = np.zeros(len(V), F32); pick = rng.choice(len(V), 34)
    for i in pick:
        d = V - V[i]; a = rng.uniform(-0.5, 0.5); ax = np.array((math.sin(a), 0, math.cos(a)), F32); l = d @ ax; r = np.sqrt(np.maximum((d * d).sum(1) - l * l, 0)); big = rng.uniform(0.6, 1.3); nick = np.maximum(nick, np.exp(-(l / (0.028 * big)) ** 2 - (r / (0.0085 * big)) ** 2))
    V = V - N * (0.0075 * nick * (1 - cart))[:, None]
    s = Sh("bonem", rough=0.62, sss=0.10, spec=0.28); s.set("Subsurface Radius", (1, 0.7, 0.45)); s.set("Subsurface Scale", 0.02); e, k, h, nk = s.attr("ends", True), s.attr("cart", True), s.attr("hol", True), s.attr("nick", True)
    n1, n2, n3 = s.noise(2.3, 6, 0.62), s.noise(1.0, 7, 0.72, vec=s.vec(scale=(26, 26, 1.7))), s.noise(24, 6, 0.68); fine = s.noise(1.0, 4, 0.7, vec=s.vec(scale=(120, 120, 5)))
    c = s.mix(n1.step(0.32, 0.68), (0.47, 0.335, 0.195), (0.60, 0.485, 0.335)); c = s.mix(n2.step(0.47, 0.72) * 0.60 * (1 - e * 0.7), c, (0.30, 0.175, 0.085)); c = s.mix(fine.step(0.55, 0.75) * 0.35 * (1 - e), c, (0.24, 0.14, 0.07))
    wb = s.node("VectorMath", {0: s.obj(), 1: s.node("VectorMath", {0: s.noise(20, 3, out="Color"), 1: (0.03, 0.03, 0.03)}, operation="MULTIPLY")}, operation="ADD"); pit = s.vor(95, "F1", vec=wb); pit2 = s.vor(38, "F1", vec=wb); ph = ((1 - pit.step(0.20, 0.50)) * 0.65 + (1 - pit2.step(0.08, 0.24)) * 0.7).clip() * (n1 * 0.5 + n3 * 0.5).step(0.44, 0.60) * e * (1 - k * 0.9)      # spongy bone shows at the ends
    c = s.mix(ph * 0.72, c, (0.150, 0.075, 0.036)); c = s.mix((h.step(0.10, 0.95) * n3.step(0.25, 0.60) * 0.80).clip(), c, (0.185, 0.095, 0.042)); c = s.mix(n1.step(0.56, 0.74) * n3.step(0.35, 0.6) * 0.40, c, (0.25, 0.145, 0.068))
    c = s.mix(k * 0.55, c, s.mix(n3.step(0.35, 0.7), (0.56, 0.44, 0.30), (0.46, 0.335, 0.205))); c = s.mix(nk * 0.75, c, (0.13, 0.065, 0.032)); s.set("Base Color", c); s.set("Roughness", s.mixf(k, n3.step(0.3, 0.7, 0.54, 0.76), 0.58))
    s.bump(0 - ph * 1.6 + n2 * 0.7 * (1 - k) + fine * 0.35 * (1 - k) + s.noise(75, 4) * 0.35 * (1 - k * 0.7), 0.50, 0.012)
    o = fast_mesh("femur", V - np.array((0.04, 0, 1.30), F32), F, s.m, {"ends": ends.astype(F32), "cart": np.clip(cart, 0, 1).astype(F32), "hol": np.clip(hol, 0, 1).astype(F32), "nick": (nick * (1 - cart)).astype(F32)})
    o.location = (0, 0, 1.0); o.rotation_euler = (0, math.radians(43), 0); tight()


# ================================================================== skin, cut open
@prop("sweat", swing=13, yaw=-22, frames=84, ground=False, tags="skin cross-section: sweat gland, hair, layers, drop of sweat", cam=dict(height=3.7, look=(0, 0, 0.95)))
def sweat():
    X, Y, ZB = 0.86, 0.44, 0.0                                              # half width, half depth, bottom
    def top(x, y):
        P = np.stack([x, y, 0 * x], 1).astype(F32); f1, f2 = worley(P * 7.5 + 0.35 * noise3(P * 3, 2)[:, None], 4); lines = sstep(f2 - f1, 0.14, 0.0)
        h = 1.80 + 0.018 * noise3(P * 1.6, 3) - 0.022 * lines + 0.007 * noise3(P * 14, 5) + 0.004 * noise3(P * 34, 6)
        for (hx, hy), (w, dp) in PITS:
            r = np.hypot(x - hx, y - hy); h = h - dp * np.exp(-(r / w) ** 2) + dp * 0.35 * np.exp(-((r - w * 1.7) / (w * 0.6)) ** 2)
        return h
    gland, hair0 = (-0.40, -Y), (0.30, -Y); PITS = [(gland, (0.034, 0.06)), (hair0, (0.050, 0.07)), ((0.62, 0.05), (0.040, 0.05)), ((-0.05, 0.20), (0.040, 0.05)), ((-0.62, 0.22), (0.03, 0.04)), ((0.10, -0.12), (0.03, 0.04)), ((0.45, 0.30), (0.03, 0.04)), ((-0.25, 0.02), (0.028, 0.04))]

    def layers(x, y, z):
        """Colour and relief of the cut face, from the depth under the surface."""
        P = np.stack([x, y, z], 1).astype(F32); d = top(x, y) - z; n1, n2 = fbm(P * 4, 4, seed=2), fbm(P * 22, 3, seed=3)
        pap = 0.215 + 0.050 * np.sin(x * 21 + 2.2 * noise3(P * 3, 5) + y * 17) + 0.012 * n2; fatl = 1.02 + 0.09 * noise3(P * np.array((2.2, 2.2, 0.3), F32), 7) + 0.05 * n1
        f1, f2 = worley(P * np.array((26, 26, 34), F32), 8); cell = sstep(f2 - f1, 0.16, 0.03); nuc = sstep(f1, 0.24, 0.12); deep = sstep(d, pap - 0.085, pap - 0.01)
        ep = lerp(np.array((0.62, 0.30, 0.19)), np.array((0.40, 0.125, 0.085)), deep); ep = lerp(ep, np.array((0.23, 0.045, 0.060)), np.clip(0.75 * nuc * (0.35 + 0.65 * deep) + 0.30 * cell, 0, 1)); horny = sstep(d + 0.006 * n2, 0.070, 0.055); lay = np.abs(np.sin(d * 330 + 5 * noise3(P * 6, 6)))
        ep = lerp(ep, lerp(np.array((0.66, 0.44, 0.29)), np.array((0.50, 0.28, 0.165)), sstep(lay, 0.5, 0.1)), horny)
        fib = noise3(np.stack([x * 7 + 1.5 * noise3(P * 3, 9), y * 7, z * 30 + 3.5 * noise3(P * 2.6, 4)], 1), 11); fb2 = noise3(np.stack([x * 13 + 2 * noise3(P * 4, 12), y * 13, z * 62 + 6 * noise3(P * 3.2, 14)], 1), 13)
        de = lerp(np.array((0.55, 0.185, 0.145)), np.array((0.70, 0.36, 0.28)), np.clip(0.5 + 0.55 * fib + 0.35 * fb2, 0, 1)); de = lerp(de, np.array((0.46, 0.10, 0.085)), sstep(d - pap, 0.11, 0.0) * 0.55)
        g1, g2 = worley(P * np.array((7.8, 7.8, 8.6), F32) + 0.25 * noise3(P * 9, 3)[:, None], 15); wall = sstep(g2 - g1, 0.13, 0.02); fa = lerp(np.array((0.80, 0.50, 0.115)), np.array((0.70, 0.36, 0.065)), sstep(g1, 0.1, 0.6)); fa = lerp(fa, np.array((0.50, 0.17, 0.07)), wall)
        col = lerp(ep, de, sstep(d - pap, -0.006, 0.006)); isf = sstep(d - fatl, -0.008, 0.008); col = lerp(col, fa, isf)
        rel = 0.004 * n2 + isf * (0.030 * wall - 0.026 * np.clip(1 - 1.5 * g1, 0, 1)) - (1 - isf) * sstep(d, pap, pap + 0.02) * 0.007 * fib + 0.003 * lay * horny
        return col, rel
    m = cut_mat("skincut", 0.55, 0.12); h = 0.0052

    def sheet(nm, along):
        """One upright cut face. along = "x" (front and back) or "y" (sides), at the given signed distance."""
        ax, at_ = along; L = X if ax == "x" else Y; nx = int(2 * L / h) + 1; a = np.linspace(-L, L, nx); nz = 345; t_ = np.linspace(0, 1, nz); A, T_ = np.meshgrid(a, t_, indexing="ij"); A, T_ = A.ravel(), T_.ravel()
        x, y = (A, np.full_like(A, at_)) if ax == "x" else (np.full_like(A, at_), A); z = ZB + (top(x, y) - ZB) * T_; col, rel = layers(x, y, z); edge = np.minimum(np.minimum(L - np.abs(A), z - ZB), top(x, y) - z); rel = rel * sstep(edge, 0.0, 0.02) + 0.012 * sstep(edge, 0.016, 0.0) ** 2
        s_ = np.sign(at_); V = np.stack([x, y - s_ * rel, z], 1) if ax == "x" else np.stack([x - s_ * rel, y, z], 1); i = np.arange(nx - 1)[:, None] * nz; j = np.arange(nz - 1)[None]; F = np.stack([i + j, i + nz + j, i + nz + j + 1, i + j + 1], -1).reshape(-1, 4)
        fast_mesh(nm, V, F if (at_ < 0) == (ax == "x") else F[:, ::-1], m, {"Col": np.clip(col, 0, 1)})
    sheet("front", ("x", -Y)); sheet("right", ("y", X)); sheet("left", ("y", -X))
    n = 260; a, b = np.linspace(-X, X, n), np.linspace(-Y, Y, n // 2); A, B = np.meshgrid(a, b, indexing="ij"); A, B = A.ravel(), B.ravel(); ed = np.minimum(X - np.abs(A), Y - np.abs(B)); V = np.stack([A, B, top(A, B) - 0.012 * sstep(ed, 0.016, 0.0) ** 2], 1); nb = n // 2
    i = np.arange(n - 1)[:, None] * nb; j = np.arange(nb - 1)[None]; F = np.stack([i + j, i + nb + j, i + nb + j + 1, i + j + 1], -1).reshape(-1, 4); sk = skin("topskin", (0.46, 0.235, 0.140), 0.42, 40); fast_mesh("top", V, F, sk.m, {"red": np.zeros(len(V), F32), "dark": np.zeros(len(V), F32)})
    K.box(2 * X - 0.02, 2 * Y - 0.02, 0.02, (0, 0, 0.006), K.mat("under", (0.55, 0.30, 0.08), 0, 0.6), 0.004)
    zt = lambda x, y: float(top(np.array([x], F32), np.array([y], F32))[0])        # noqa: E731

    # ---- sweat gland: a long tube wound into a ball, a duct that climbs up and twists through the outer skin to the pore
    rng = np.random.default_rng(5); gx, gz = -0.42, 0.70; n = 230; q = np.arange(n) / n; w = np.stack([noise3(np.stack([q * 15, 0 * q + 3.3 * k, 0 * q], 1), 20 + k) for k in range(3)], 1); w = w / (np.linalg.norm(w, axis=1, keepdims=True) + 0.25); ball = np.array((gx, -Y - 0.020, gz)) + w * np.array((0.215, 0.085, 0.165))
    for _ in range(26):                                                      # the windings push each other apart
        D_ = ball[:, None] - ball[None]; r = np.linalg.norm(D_, axis=2) + 1e-6; far = np.abs(np.arange(n)[:, None] - np.arange(n)[None]) > 7; f = np.clip(0.066 - r, 0, None) * far; ball = ball + 0.35 * (D_ / r[..., None] * f[..., None]).sum(1); ball[1:-1] = 0.5 * ball[1:-1] + 0.25 * (ball[:-2] + ball[2:]); ball[:, 1] = np.clip(ball[:, 1], -Y - 0.11, -Y + 0.05)
    up = [ball[-1], (gx + 0.10, -Y - 0.045, gz + 0.22), (gx + 0.055, -Y - 0.030, 1.05), (gx - 0.01, -Y - 0.028, 1.28), (gx + 0.02, -Y - 0.024, 1.48)]; ztop = zt(gland[0], -Y); hz = np.linspace(1.50, ztop - 0.012, 90); tw = (hz - 1.50) * 75; hel = np.stack([gland[0] + 0.024 * np.cos(tw) * sstep(hz, 1.50, 1.54), -Y - 0.016 + 0.012 * np.sin(tw), hz], 1)
    path = np.concatenate([curve([tuple(p) for p in ball[::2]], 3), curve([tuple(p) for p in up], 10)[1:], hel[1:]]); path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4; rad = np.interp(np.arange(len(path)), (0, 0.5 * len(path), len(path) - 150, len(path) - 95, len(path) - 60, len(path) - 1), (0.034, 0.033, 0.026, 0.022, 0.017, 0.013))
    W, G = tube_np(path, rad, 14); gs = flesh("gland", rough=0.28, coat=0.9, coat_rough=0.08, sss=0.35); gs.set("Base Color", gs.mix(gs.noise(11, 4).step(0.3, 0.7), (0.17, 0.30, 0.39), (0.33, 0.45, 0.50))); gs.bump(gs.noise(45, 3), 0.15, 0.008); fast_mesh("gland", W, G, gs.m)

    # ---- hair with its root, oil gland and little muscle
    hd = np.array((0.30, 0.0, 1.0)); hd /= np.linalg.norm(hd); hp = np.array((hair0[0], -Y - 0.004, zt(hair0[0], -Y))); root = hp - hd * 1.02
    sh = lambda P: smin(d_tube(P, [root + hd * 0.05, root + hd * 0.30, root + hd * 0.75, hp - hd * 0.03], [0.070, 0.052, 0.046, 0.050]), d_ell(P, root + hd * 0.02, (0.085, 0.080, 0.105), (0, 17, 0)), 0.06)      # noqa: E731
    W, G = sdf_mesh(lambda P: smax(smax(sh(P), -np.maximum(d_tube(P, [root + hd * 0.10, hp + hd * 0.2], [0.030, 0.034]), P[:, 1] + Y + 0.0 - 9), 0.008), -(P[:, 1] + Y + 0.040), 0.006), (-0.25, -Y - 0.14, 0.55), (0.55, -Y + 0.10, 1.90), 0.0105)
    fs = flesh("follicle", rough=0.38, coat=0.6); r_ = np.linalg.norm(np.cross(W - root, hd), axis=1); fs.set("Base Color", fs.mix(fs.attr("in", True), fs.mix(fs.noise(9, 4).step(0.3, 0.7), (0.52, 0.20, 0.15), (0.66, 0.36, 0.27)), (0.74, 0.50, 0.36))); fast_mesh("follicle", W, G, fs.m, {"in": sstep(r_, 0.045, 0.036) * sstep(W[:, 1], -Y - 0.030, -Y - 0.038)})
    tt = np.linspace(0, 1, 60)[:, None]; hr = root + hd * 0.06 + hd * 1.62 * tt + np.array((0.16, -0.02, -0.05)) * np.clip(tt - 0.6, 0, 1) ** 2 * 3.0; hr[:, 1] -= 0.026
    hm = Sh("hairm", (0.022, 0.013, 0.009), rough=0.34, coat=0.5, coat_rough=0.2); hm.bump(hm.noise(1.0, 3, vec=hm.vec(scale=(30, 30, 90))), 0.4, 0.006); fast_mesh("hairshaft", *tube_np(hr, np.interp(tt[:, 0], (0, 0.08, 0.7, 1), (0.036, 0.027, 0.025, 0.006)), 18), hm.m)
    for hx, hy, L in ((0.62, 0.05, 0.34), (-0.05, 0.20, 0.38)):
        p0 = np.array((hx, hy, zt(hx, hy) - 0.02)); q = np.linspace(0, 1, 30)[:, None]; fast_mesh("hair2", *tube_np(p0 + np.array((0.30, -0.05, 1.0)) * L * q + np.array((0.16, 0, -0.06)) * q ** 2, np.linspace(0.021, 0.004, 30), 14), hm.m)
    og = [d_ for d_ in ((0.105, 1.33, 0.062), (0.155, 1.27, 0.056), (0.070, 1.25, 0.055), (0.120, 1.20, 0.052), (0.175, 1.19, 0.046))]; bx = lambda z: root[0] + (z - root[2]) * hd[0] / hd[2]      # noqa: E731

    def oil(P):
        d = np.full(len(P), 9, F32)
        for dx, z, r in og:
            d = smin(d, d_ball(P, (bx(z) + dx, -Y - 0.012, z), r), 0.018)
        return smin(d, d_tube(P, [(bx(1.30) + 0.09, -Y - 0.01, 1.30), (bx(1.40) + 0.02, -Y - 0.02, 1.42)], 0.024), 0.03)
    W, G = sdf_mesh(oil, (0.0, -Y - 0.12, 1.05), (0.55, -Y + 0.10, 1.50), 0.010); os_ = flesh("oil", rough=0.32, coat=0.8, sss=0.4); os_.set("Base Color", os_.mix(os_.vor(26, "DISTANCE_TO_EDGE").step(0.0, 0.08), (0.62, 0.36, 0.13), (0.80, 0.62, 0.30))); fast_mesh("oil", W, G, os_.m)
    parts = []                                                                # the muscle that raises the hair: a flat bundle of threads
    for k in range(9):
        o_ = (k - 4) * 0.011; c = curve([(bx(1.02) + 0.05, -Y - 0.012, 1.02 + o_), (0.26, -Y - 0.026, 1.20 + 1.15 * o_), (0.50, -Y - 0.022, 1.40 + 1.2 * o_), (0.66, -Y - 0.006, 1.53 + o_)], 8)[:, :3]; c = c + np.array((0.16, 0, -0.02)) * np.sin(np.linspace(0, math.pi, len(c)))[:, None] * 0.6; parts.append((*tube_np(c, 0.0085, 8), np.zeros((len(c) * 8 + 16, 1), F32)))
    W, G, _ = join_np(parts); fast_mesh("muscle", W, G, flesh("pili", rgb=(0.40, 0.065, 0.050), rough=0.4).m)

    # ---- blood vessels and a nerve along the border of the layers
    for nm, rgb, dz, r in (("sart", (0.33, 0.028, 0.022), 0.0, 0.0200), ("svein", (0.075, 0.055, 0.155), -0.062, 0.0235), ("snerve", (0.72, 0.50, 0.12), -0.125, 0.0170)):
        xs = np.linspace(-X + 0.004, X - 0.004, 80); parts = [(*tube_np(np.stack([xs, np.full(80, -Y - 0.008), 0.475 + dz + 0.028 * np.sin(xs * 5 + dz * 9) + 0.010 * np.sin(xs * 13)], 1), r, 14), np.zeros((82 * 14, 1), F32))]
        if nm != "snerve":
            for k, x0 in enumerate((-0.74, -0.12, 0.70)):
                s_ = 1 if nm == "sart" else -1; x1 = x0 + 0.026 * s_; z0 = 0.475 + dz + 0.028 * math.sin(x1 * 5 + dz * 9); c = curve([(x1 - 0.05 * s_, -Y - 0.012, z0), (x1, -Y - 0.020, z0 + 0.14), (x1 + 0.02, -Y - 0.012, 0.95), (x1 - 0.012, -Y - 0.012, 1.25), (x1 + 0.012, -Y - 0.012, 1.44)], 10); parts.append((*tube_np(c, np.linspace(r * 0.8, r * 0.38, len(c)), 12), np.zeros((len(c) * 12 + 24, 1), F32)))
                for g in range(4):                                            # fine loops reaching up under the outer skin
                    a0 = x1 + (g - 1.5) * 0.050 + 0.012 * math.sin(7 * x0 + 3 * g); c = curve([(x1 + 0.012, -Y - 0.012, 1.42), ((a0 + x1) / 2, -Y - 0.013, 1.47), (a0, -Y - 0.012, 1.515 + 0.02 * (g % 2)), (a0 + 0.011, -Y - 0.012, 1.550 + 0.02 * (g % 2))], 6); parts.append((*tube_np(c, np.linspace(r * 0.36, r * 0.22, len(c)), 8), np.zeros((len(c) * 8 + 16, 1), F32)))
        W, G, _ = join_np(parts); fast_mesh(nm, W, G, flesh(nm, rgb=rgb, rough=0.30, coat=0.8).m)

    # ---- sweat: a drop that wells up from the pore, smaller ones around
    wm = clear("sweatdrop", (0.90, 0.96, 1.0), 0.0, 1.36, 0.62).m; prof = K.smooth_profile([(0, 1.02), (0.36, 0.955), (0.70, 0.745), (0.93, 0.43), (1.0, 0.14), (0.955, -0.08)], 8); drops = []
    for x, y, r in ((gland[0], -Y + 0.150, 0.172), (0.05, -0.25, 0.050), (-0.62, 0.20, 0.060), (0.46, 0.28, 0.055), (-0.10, -0.02, 0.034), (0.72, -0.22, 0.045)):
        dr = K.lathe(prof, (x, y, zt(x, y) - 0.004), wm, 96, smooth=180); dr.scale = (r, r * 0.96, r); drops.append((dr, r))
    tight()

    def anim(u):
        k = 0.70 + 0.30 * float(sstep(u, 0.0, 0.9)); dr, r = drops[0]; dr.scale = (r * k, r * 0.96 * k, r * k * (0.90 + 0.10 * k))
    return anim


# ================================================================== leaf
@prop("leaf", swing=20, yaw=-10, frames=84, ground=False, tags="green leaf with veins, light shining through", cam=dict(height=1.1, look=(0, 0, 1)))
def leaf():
    # flat pattern first: u along the middle vein (0 = stalk, 1 = tip), v = sideways
    nu, nv = 640, 380; u, w = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing="ij"); u, w = u.ravel().astype(F32), w.ravel().astype(F32); L = 2.15
    half = np.interp(u, np.linspace(0, 1, 13), K_ := np.array((0.0, 0.30, 0.50, 0.605, 0.645, 0.640, 0.600, 0.530, 0.435, 0.325, 0.205, 0.090, 0.0))); k_ = np.hanning(61); k_ /= k_.sum(); prof = np.interp(np.linspace(-0.05, 1.05, 1001), np.linspace(0, 1, 13), K_); prof = np.convolve(prof, k_, "same"); half = np.interp(u, np.linspace(-0.05, 1.05, 1001), prof) * sstep(u, -0.02, 0.05) * np.sqrt(np.clip((1 - u) * 14, 0, 1)) + 0.003
    half = half * (1 + 0.010 * np.sin(u * 40 + 2 * np.sin(u * 9)) * sstep(u, 0.08, 0.3) * sstep(1 - u, 0, 0.15)); x, z = w * half, u * L; ax = np.abs(x); sd = np.where(w < 0, 0.0, 0.5)
    # side veins: they leave the middle at an angle and bend towards the tip; s = which vein, running number between two of them
    s = (u * L - 0.62 * ax - 0.42 * ax ** 2 + 0.018 * noise3(np.stack([x * 4, z * 4, sd], 1), 2)) / 0.205 + sd; fr = s - np.floor(s); dv = np.minimum(fr, 1 - fr) * 0.205 * 0.82; edge = (1 - np.abs(w)) * half
    ws = 0.0125 * np.clip(1 - 0.80 * np.abs(w), 0.12, 1) * sstep(u, 0.0, 0.1) * np.clip(1.25 - u, 0.3, 1); wm = 0.026 * (1 - 0.80 * u) + 0.003
    P = np.stack([x, z, 0 * x], 1); wp = np.stack([noise3(P * 9, 5), noise3(P * 9, 6), 0 * x], 1); rng = 0
    lad = np.stack([ax * 7.0 + 1.1 * fr, s * 1.0, sd * 9], 1); a1, a2 = worley(lad * np.array((1.9, 2.0, 1), F32) + 0.22 * wp, 3); b1, b2 = worley(P * 34 + 0.5 * wp, 4); c1, c2 = worley(P * 88 + 0.6 * wp, 5)
    v1 = sstep(ax, wm * 1.25, wm * 0.55); v2 = sstep(dv, ws * 1.5, ws * 0.45) * sstep(edge, 0.0, 0.05); v3 = sstep(a2 - a1, 0.075, 0.015) * sstep(edge, 0, 0.03); v4 = sstep(b2 - b1, 0.10, 0.02); v5 = sstep(c2 - c1, 0.14, 0.02); rim = sstep(edge, 0.010, 0.003)
    vein = np.clip(np.maximum.reduce([v1, v2, 0.56 * v3, 0.34 * v4, 0.20 * v5, 0.6 * rim]), 0, 1)
    puff = np.clip(np.minimum(dv / 0.075, ax / 0.10), 0, 1) ** 0.8; hgt = 0.022 * puff + 0.006 * np.clip(1 - 1.2 * a1, 0, 1) + 0.0035 * np.clip(1 - b1, 0, 1) - 0.012 * v1 - 0.006 * v2 - 0.0025 * v3 - 0.0012 * v4
    # bend it like a living leaf: folded a little along the middle, tip curling over, edge waving
    y = -hgt - 0.42 * ax ** 1.25 * (1 - 0.35 * u) + 0.045 * np.sin(u * 11 + sd * 5) * (ax / 0.6) ** 2; q = (u - 0.45) * 0.95; zz = np.sin(q) * L / 0.95; yy = -(1 - np.cos(q)) * L / 0.95 * 0.75
    V = np.stack([x + 0.10 * (u - 0.4) ** 2, y + yy, zz + 1.05], 1).astype(F32); i = np.arange(nu - 1)[:, None] * nv; j = np.arange(nv - 1)[None]; F = np.stack([i + j, i + j + 1, i + nv + j + 1, i + nv + j], -1).reshape(-1, 4)[:, ::-1]
    hold = K.empty((0, 0, 0)); m = Sh("leafm", rough=0.36, coat=0.25, coat_rough=0.22); ve, sp = m.attr("vein", True), m.attr("spot", True); n1, n2 = m.noise(2.4, 5, 0.6), m.noise(18, 5, 0.65)
    face = m.mix(n1.step(0.3, 0.7), (0.020, 0.085, 0.010), (0.045, 0.145, 0.014)); face = m.mix(n2.step(0.4, 0.8) * 0.4, face, (0.070, 0.165, 0.018)); m.set("Base Color", m.mix(ve ** 1.3, face, (0.27, 0.40, 0.105)))
    thru = m.mix(n1.step(0.3, 0.7), (0.050, 0.25, 0.006), (0.105, 0.37, 0.010)); thru = m.mix(sp * 0.35, thru, (0.21, 0.46, 0.020)); thru = m.mix(ve ** 0.9 * 0.92, thru, m.mix(ve, (0.20, 0.45, 0.045), (0.46, 0.62, 0.16))); m.bump(m.noise(120, 3) * 0.5 + n2 * 0.5, 0.16, 0.006)
    m.surface(m.node("MixShader", {0: 0.60, 1: m.b.outputs[0], 2: m.node("BsdfTranslucent", {"Color": thru})})); fast_mesh("leaf", V, F, m.m, {"vein": vein, "spot": np.clip(1 - b1 * 1.3, 0, 1)}, parent=hold)
    # middle vein standing out at the back, and the stalk
    mid = V.reshape(nu, nv, 3)[::12, nv // 2]; stalk = curve([tuple(mid[0] + np.array((-0.10, 0.10, -0.44))), tuple(mid[0] + np.array((-0.045, 0.045, -0.24))), tuple(mid[0] + np.array((0, 0.012, 0)))], 14); c = np.concatenate([stalk[:-1], mid[1:] + np.array((0, 0.012, 0))]); r = np.concatenate([np.linspace(0.036, 0.026, len(stalk) - 1), np.linspace(0.026, 0.004, len(mid) - 1)])
    st = Sh("stalk", rough=0.42, sss=0.4, coat=0.3); st.set("Base Color", st.mix(st.noise(12, 4).step(0.3, 0.7), (0.17, 0.27, 0.045), (0.27, 0.37, 0.085))); st.set("Subsurface Radius", (0.5, 1, 0.2)); st.bump(st.noise(1, 3, vec=st.vec(scale=(60, 60, 5))), 0.2, 0.006); fast_mesh("stalk", *tube_np(c, r, 14), st.m, parent=hold)
    hold.rotation_euler = (0, math.radians(20), 0)
    K.area("sun", (1.7, 4.2, 3.4), (0, 0, 1.0), 1.3, 230, (1.0, 0.95, 0.80), reflect=False)
    # dew
    G_ = V.reshape(nu, nv, 3); gn = normals(V, F).reshape(nu, nv, 3); wm_ = clear("dew", (1, 1, 1), 0.0, 1.333, 0.95).m; pr = K.smooth_profile([(0, 0.80), (0.36, 0.745), (0.70, 0.56), (0.93, 0.29), (1.0, 0.05), (0.96, -0.12)], 8)
    for a, b, r in ((0.42, 0.72, 0.040), (0.36, 0.66, 0.018), (0.60, 0.30, 0.030), (0.27, 0.25, 0.034), (0.68, 0.66, 0.022), (0.52, 0.80, 0.020), (0.22, 0.66, 0.024), (0.78, 0.42, 0.020), (0.49, 0.16, 0.017)):
        p, n_ = G_[int(a * nu), int(b * nv)], gn[int(a * nu), int(b * nv)]; n_ = n_ * (-1 if n_[1] > 0 else 1); d_ = K.lathe(pr, tuple(p - n_ * 0.003), wm_, 64, smooth=180, parent=hold); d_.scale = (1.7 * r,) * 3; d_.rotation_euler = Vector(n_).to_track_quat("Z", "Y").to_euler()
    tight()


# ================================================================== sea salt
@prop("seed_salt", swing=18, fit=0.92, yaw=-28, frames=84, tags="wooden spoon with coarse sea salt", cam=dict(height=3.7, look=(0, 0, 0.2)))
def seed_salt():
    rng = np.random.default_rng(9)
    def spoon(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]; lift = 0.13 * np.clip(x - 0.1, 0, 9) ** 1.35; q = P.copy(); q[:, 2] = z - lift
        d = smax(d_ell(q, (-0.55, 0, 0.300), (0.545, 0.400, 0.300)), q[:, 2] - 0.292, 0.035); h = d_tube(q, curve([(-0.12, 0, 0.225, 0.085), (0.12, 0, 0.235, 0.070), (0.30, 0, 0.235, 0.062), (0.55, 0, 0.225, 0.074), (0.80, 0, 0.210, 0.090), (0.90, 0, 0.205, 0.078)], 3)[:, :3], curve([(0.085,), (0.066,), (0.062,), (0.074,), (0.090,), (0.078,)], 3)[:, 0], flat=((0, 0, 1), 1.35))
        d = smin(d, h, 0.075); return smax(d, -d_ell(q, (-0.555, 0, 0.330), (0.475, 0.335, 0.262)), 0.022)
    V, F = sdf_mesh(spoon, (-1.2, -0.5, -0.05), (1.85, 0.5, 0.5), 0.0140, slack=1.6)
    m = Sh("wood", rough=0.48, coat=0.15, coat_rough=0.3); g = m.vec(scale=(1.1, 9.0, 9.0)); wp = m.noise(1.5, 4, vec=g, out="Color"); ring = m.node("TexWave", {"Vector": g, "Scale": 0.55, "Distortion": 5.0, "Detail": 3, "Detail Scale": 1.2}, "Fac", bands_direction="Y"); fine = m.noise(1.0, 6, 0.7, vec=m.vec(scale=(5, 95, 95)))
    c = m.mix(ring.step(0.1, 0.95), (0.335, 0.165, 0.070), (0.210, 0.088, 0.034)); c = m.mix(fine.step(0.45, 0.75) * 0.65, c, (0.115, 0.042, 0.016)); c = m.mix(m.noise(2.2, 4).step(0.4, 0.75) * 0.4, c, (0.41, 0.22, 0.095)); m.set("Base Color", c); m.bump(fine, 0.28, 0.008); fast_mesh("spoon", V, F, m.m)

    # crystals: broken little cubes and plates, clear with a milky heart
    kinds = []
    for k in range(7):
        a = rng.uniform(0.75, 1.0, 3) * (np.array((1, 1, 0.5)) if k > 4 else 1); o = K.box(2 * a[0], 2 * a[1], 2 * a[2], (0, 0, 0), None, 0.0); bpy.context.view_layer.objects.active = o
        for _ in range(3):                                                    # chipped corners
            bm = bmesh.new(); bm.from_mesh(o.data); n = Vector(rng.normal(size=3)).normalized(); r = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=n * rng.uniform(0.95, 1.20), plane_no=n, clear_outer=True); ed = [e for e in r["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
            if ed:
                bmesh.ops.contextual_create(bm, geom=ed)
            bm.to_mesh(o.data); bm.free()
        b = o.modifiers.new("b", "BEVEL"); b.width = 0.07; b.segments = 2; K.apply(o)
        kinds.append(mesh_poly(o)); D.objects.remove(o, do_unlink=True)
    s = Sh("seasalt", (0.93, 0.945, 0.95), rough=0.13, trans=0.62, ior=1.50, sss=0.0); f = s.noise(9, 4, 0.6); s.set("Transmission Weight", f.step(0.35, 0.65, 0.90, 0.35)); s.bump(s.noise(35, 4), 0.25, 0.01); sm = clear("seasalt", (0.93, 0.95, 0.96), s=s, shadow=0.80).m
    pos, siz = [], []

    def heap(x, y):
        r = np.hypot((x + 0.555) / 0.455, y / 0.318); return 0.255 + 0.235 * np.clip(1 - r ** 1.7, 0, 1) + 0.020 * noise3(np.stack([x * 7, y * 7, 0 * x], 1), 3)
    tries = rng.uniform((-1.02, -0.33), (-0.09, 0.33), (9000, 2)); keep = np.hypot((tries[:, 0] + 0.555) / 0.45, tries[:, 1] / 0.312) < 1; taken = np.zeros((0, 3))
    for x, y in tries[keep]:
        r = float(np.clip(rng.lognormal(-3.32, 0.38), 0.018, 0.066)); p = np.array((x, y, float(heap(np.array([x], F32), np.array([y], F32))[0]) + rng.uniform(-0.035, 0.012)))
        if len(taken) and (np.linalg.norm(taken - p, axis=1) < 1.05 * (r + np.array(siz))).any():
            continue
        pos.append(p); siz.append(r); taken = np.array(pos)
        if len(pos) > 1100:
            break
    nin = len(pos)
    for k in range(60):                                                       # spilled around the spoon
        a, rr = rng.uniform(0, TAU), 0.42 + abs(rng.normal(0, 0.12)); r = float(np.clip(rng.lognormal(-3.35, 0.38), 0.015, 0.060)); x, y = -0.45 + rr * 1.35 * math.cos(a), rr * math.sin(a) * 1.05 - 0.05
        if np.hypot((x + 0.55) / 0.40, y / 0.28) < 1 or (x > -0.2 and abs(y) < 0.13):
            continue
        pos.append(np.array((x, y, r * 0.62))); siz.append(r)
    pos, siz = np.array(pos, F32), np.array(siz, F32); R = np.array([Euler(rng.uniform(0, TAU, 3)).to_matrix() for _ in pos], F32)
    for q in range(nin, len(pos)):
        R[q] = np.array(Euler((0, 0, rng.uniform(0, TAU))).to_matrix(), F32)
    which = rng.integers(0, 7, len(pos))
    for k, (v, f_) in enumerate(kinds):
        on = which == k; W, G = scatter(v, f_, pos[on], R[on], siz[on]); fast_mesh("salt", W, G, sm, smooth=True, sharp=25)
    # the finer salt that fills the space under the big crystals
    n = 60; gx, gy = np.meshgrid(np.linspace(-1.03, -0.08, 2 * n), np.linspace(-0.335, 0.335, n), indexing="ij"); gx, gy = gx.ravel().astype(F32), gy.ravel().astype(F32); hz = heap(gx, gy) - 0.032; i = np.arange(2 * n - 1)[:, None] * n; j = np.arange(n - 1)[None]; G = np.stack([i + j, i + n + j, i + n + j + 1, i + j + 1], -1).reshape(-1, 4); ok = np.hypot((gx + 0.555) / 0.47, gy / 0.332) < 1
    fl = Sh("finesalt", (0.72, 0.74, 0.76), rough=0.6, sss=0.3); fl.set("Subsurface Radius", (1, 1, 1)); fl.bump(fl.vor(75), 0.9, 0.02); fast_mesh("fine", np.stack([gx, gy, hz], 1), G[ok[G].all(1)], fl.m)
    tight()
