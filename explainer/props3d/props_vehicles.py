"""Objects: cars, bikes, buses, trains, ships, aircraft, engines, and things in space.

Big vehicles are written in real metres (x = length, y = width, z = up) and shrunk to about 2 units by @metres.
The printed pictures tex/veh_* are drawn by tex_vehicles.py (main venv).
"""
import math
import os
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt
from mathutils.interpolate import poly_3d_calc

import kit as K
from props_registry import prop

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "tex") + os.sep
TAU = 2 * math.pi
PI = math.pi


# ------------------------------------------------------------------ helpers: placing
def metres(k, lift=0.0):
    """The object is written in real metres; shrink everything it made by k."""
    def deco(fn):
        def run():
            before = set(bpy.data.objects)
            anim = fn()
            g = K.empty((0, 0, lift), name="metres")
            for o in list(bpy.data.objects):
                if o not in before and o is not g and o.parent is None and o.type != "CAMERA":
                    o.parent = g
            g.scale = (k, k, k)
            return anim
        return run
    return deco


def studio_light(name, loc, look, sx, sy, power, rgb=(1, 1, 1), reflect=True):
    """Extra soft box standing in the studio (it does not turn with the object)."""
    o = K.area(name, loc, look, sx, power, rgb, sy, reflect=reflect)
    bpy.context.view_layer.update(); k = bpy.data.objects["key"]; o.parent = k; o.matrix_parent_inverse = k.matrix_world.inverted()
    return o


def car_lights(p=1.0):
    """Long light strips at the side, as in car photography: they draw the shape of the body as bright lines."""
    studio_light("stripL", (-6.0, -2.6, 1.9), (0, 0, .5), 6.5, .55, 90 * p, (1, .98, .96))
    studio_light("stripF", (2.4, -6.5, 2.6), (0, 0, .5), 4.0, .40, 45 * p, (.92, .96, 1))


def tilt(roll, pitch, at=(0, 0, 0)):
    """Lean the whole finished object (degrees): roll about x, pitch about y."""
    g = K.empty(at, name="tilt")
    for o in list(bpy.data.objects):
        if o.parent is None and o is not g and o.type in ("MESH", "EMPTY") and not o.name.startswith("ground"):
            o.parent = g; o.matrix_parent_inverse = Matrix.Translation(-Vector(at))
    g.rotation_euler = (math.radians(-roll), math.radians(pitch), 0)
    return g


class Made:
    """with Made() as p: ...   → p.objs = everything built inside."""
    def __enter__(self):
        self.before = set(bpy.data.objects)
        return self

    def __exit__(self, *_):
        self.objs = [o for o in bpy.data.objects if o not in self.before]


def clone(objs, M=None):
    """The same parts once more, moved by the matrix M (parents inside the set are kept)."""
    M = M or Matrix()
    new = {}
    for o in objs:
        q = o.copy(); bpy.context.collection.objects.link(q); new[o] = q
    for o, q in new.items():
        if o.parent in new:
            q.parent = new[o.parent]; q.matrix_parent_inverse = o.matrix_parent_inverse
        else:
            q.matrix_basis = M @ o.matrix_basis
    return list(new.values())


def mirrored(objs, axis="y"):
    return clone(objs, Matrix.Diagonal((-1 if axis == "x" else 1, -1 if axis == "y" else 1, -1 if axis == "z" else 1, 1)))


def baked(objs, name="part", parent=None):
    """Many parts → one mesh (modifiers applied), so that copies of it cost nothing."""
    bpy.context.view_layer.update()
    ms = [o for o in objs if o.type == "MESH"]
    for o in ms:
        if o.data.users > 1:
            o.data = o.data.copy()
        if o.modifiers:
            K.apply(o)
        W = o.matrix_world.copy(); o.parent = None; o.data.transform(W); o.matrix_world = Matrix()
        if W.determinant() < 0:
            o.data.flip_normals()
    for o in objs:
        if o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)
    with bpy.context.temp_override(object=ms[0], active_object=ms[0], selected_objects=ms, selected_editable_objects=ms):
        bpy.ops.object.join()
    ms[0].name = name
    if parent:
        ms[0].parent = parent
    return ms[0]


# ------------------------------------------------------------------ helpers: outlines
def rounded(pts, r=0.05, n=6):
    """Polygon with rounded corners; a point may carry its own radius (x, y, r)."""
    out, m = [], len(pts)
    for i in range(m):
        p0, p1, p2 = (Vector(pts[(i + k) % m][:2]) for k in (-1, 0, 1))
        rr = pts[i][2] if len(pts[i]) > 2 else r
        a, b = p0 - p1, p2 - p1
        la, lb = a.length, b.length
        a.normalize(); b.normalize()
        ang = a.angle(b)
        if rr <= 0 or ang > math.pi - 0.03:
            out.append(tuple(p1)); continue
        t = min(rr / math.tan(ang / 2), la * 0.49, lb * 0.49)
        q0, q1 = p1 + a * t, p1 + b * t
        for k in range(n + 1):
            u = k / n
            out.append(tuple(q0 * (1 - u) ** 2 + p1 * 2 * u * (1 - u) + q1 * u * u))
    return out


def circle(r, n=48, x=0.0, y=0.0, a0=0.0):
    return [(x + r * math.cos(a0 + TAU * i / n), y + r * math.sin(a0 + TAU * i / n)) for i in range(n)]


def arc(r, a0, a1, n=24, x=0.0, y=0.0):
    """Points on a circle, angles in degrees."""
    return [(x + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), y + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def grow(pts, d):
    """Outline moved outwards by d (inwards if negative)."""
    P = np.asarray([p[:2] for p in pts], float)
    area = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    e = np.roll(P, -1, 0) - P
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    n = np.stack([e[:, 1], -e[:, 0]], 1) * (1 if area > 0 else -1)
    m = n + np.roll(n, 1, 0)
    m /= np.maximum(np.sum(m * n, 1, keepdims=True), 0.3)
    return [tuple(q) for q in P + m * d]


def resample(pts, step, closed=False):
    """Points at even distances along a line (2D or 3D)."""
    P = [Vector(p) for p in pts] + ([Vector(pts[0])] if closed else [])
    out = []
    for a, b in zip(P, P[1:]):
        n = max(1, int(math.ceil((b - a).length / step)))
        out += [tuple(a.lerp(b, k / n)) for k in range(n)]
    return out if closed else out + [tuple(P[-1])]


def within(poly, P):
    """Which of the points P (n, 2) lie inside the polygon."""
    poly = np.asarray(poly, float); x, y = P[:, 0], P[:, 1]
    r = np.zeros(len(P), bool)
    for (a, b), (c_, d) in zip(poly, np.roll(poly, -1, 0)):
        if b != d:
            r ^= (y > min(b, d)) & (y <= max(b, d)) & (x < (c_ - a) * (y - b) / (d - b) + a)
    return r


def fill(outline, holes=(), step=0.05):
    """Triangles filling an outline (with holes) and extra points inside, so the sheet can be bent."""
    loops = [np.asarray([p[:2] for p in lp], float) for lp in (outline, *holes)]
    V = np.concatenate(loops); E, n0 = [], 0
    for lp in loops:
        E += [(n0 + i, n0 + (i + 1) % len(lp)) for i in range(len(lp))]; n0 += len(lp)
    lo, hi = loops[0].min(0), loops[0].max(0)
    gx, gy = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step * 0.87))
    gx = gx + (np.arange(gx.shape[0]) % 2)[:, None] * step / 2
    G = np.stack([gx.ravel(), gy.ravel()], 1)
    if len(G):
        ok = within(loops[0], G)
        for h in loops[1:]:
            ok &= ~within(h, G)
        G = G[ok]
    if len(G):
        near = np.full(len(G), 9e9)
        for lp in loops:
            A, B = lp, np.roll(lp, -1, 0); D = B - A; L = np.maximum((D ** 2).sum(1), 1e-12)
            t = np.clip(((G[:, None] - A[None]) * D[None]).sum(2) / L[None], 0, 1)
            near = np.minimum(near, np.linalg.norm(G[:, None] - (A[None] + t[..., None] * D[None]), axis=2).min(1))
        G = G[near > step * 0.42]
        V = np.concatenate([V, G])
    vs, _, fs, *_ = delaunay_2d_cdt([Vector(v) for v in V], E, [], 0, 1e-6, False)
    vs = np.asarray([tuple(v) for v in vs]); fs = np.asarray([tuple(f) for f in fs])
    c_ = vs[fs].mean(1); ok = within(loops[0], c_)
    for h in loops[1:]:
        ok &= ~within(h, c_)
    fs = fs[ok]
    P = vs[fs]; ar = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 1, 1] - P[:, 0, 1]) * (P[:, 2, 0] - P[:, 0, 0])
    fs[ar < 0] = fs[ar < 0][:, ::-1]
    return vs, fs


def plate(outline, holes=(), t=0.03, lift=None, step=0.02, m=None, side=None, bevel=0.003, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), seg=2):
    """A sheet with holes that may be curved: lift(x, y) = height of its top. Second material for the cut sides."""
    vs, fs = fill(outline, holes, step)
    n = len(vs); z = np.zeros(n) if lift is None else np.asarray([lift(x, y) for x, y in vs])
    V = [(x, y, h) for (x, y), h in zip(vs, z)] + [(x, y, h - t) for (x, y), h in zip(vs, z)]
    F = [tuple(int(i) for i in f) for f in fs] + [tuple(int(i) + n for i in f[::-1]) for f in fs]
    cnt = {}
    for f in fs:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            cnt[(int(a), int(b))] = 1
    S = [(b, a, a + n, b + n) for a, b in cnt if (b, a) not in cnt]
    o = K.mesh_obj("plate", V, F + S, m, 40, bevel, seg, parent, loc, rot)
    if side:
        o.data.materials.append(side)
        nr = np.zeros(len(o.data.polygons) * 3); o.data.polygons.foreach_get("normal", nr)
        o.data.polygons.foreach_set("material_index", (np.abs(nr.reshape(-1, 3)[:, 2]) < 0.35).astype(np.int32))
    return o


# ------------------------------------------------------------------ helpers: shapes
def pipe(points, r, m=None, closed=False, parent=None, smooth_path=True, res=8, radii=None, n=14, **_):
    """Round wire or tube through points, like K.tube but built directly (many of them stay fast)."""
    P = [tuple(map(float, p)) for p in points]; R = list(radii) if radii else [1.0] * len(P)
    if smooth_path and len(P) > 2:
        Q4 = [(*p, q) for p, q in zip(P, R)]
        Q4 = K.smooth_profile([Q4[-1]] + Q4 + Q4[:2], res)[res:-res] if closed else K.smooth_profile(Q4, res)
        if closed:
            Q4 = Q4[:-1]
        P, R = [q[:3] for q in Q4], [q[3] for q in Q4]
    A = np.asarray(P); keep = [0]
    for i in range(1, len(A)):
        if np.linalg.norm(A[i] - A[keep[-1]]) > 1e-9:
            keep.append(i)
    A = A[keep]; R = np.asarray(R)[keep] * r; k = len(A)
    T = (np.roll(A, -1, 0) - np.roll(A, 1, 0)) if closed else np.gradient(A, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    a = np.eye(3)[np.argmin(np.abs(T[0]))]; u = np.cross(T[0], a); u /= np.linalg.norm(u); V = []
    ca, sa = np.cos(np.arange(n) * TAU / n)[:, None], np.sin(np.arange(n) * TAU / n)[:, None]
    for i in range(k):
        u = u - T[i] * (u @ T[i]); u /= max(np.linalg.norm(u), 1e-12); w = np.cross(T[i], u)
        V.append(A[i] + R[i] * (ca * u + sa * w))
    V = np.concatenate(V).tolist(); F = []
    for i in range(k if closed else k - 1):
        j = (i + 1) % k; F += [(i * n + q, i * n + (q + 1) % n, j * n + (q + 1) % n, j * n + q) for q in range(n)]
    if not closed:
        F += [tuple(range(n - 1, -1, -1)), tuple((k - 1) * n + q for q in range(n))]
    me = bpy.data.meshes.new("pipe"); me.from_pydata(V, [], F); me.update()
    o = bpy.data.objects.new("pipe", me); K.link(o, parent)
    return K._finish(o, m, 60)


def cyl(r, h, loc=(0, 0, 0), m=None, axis="Z", bevel=0.012, verts=64, r2=None, rot=None, parent=None, seg=3):
    """Like K.cyl (cylinder or cone with rounded edges), built directly."""
    r2 = r if r2 is None else r2; b = min(bevel, r * .45, h * .45, max(r2, 1e-4) * .45)
    q = [(b * (1 - math.sin(a)), b * (1 - math.cos(a))) for a in (0, PI / 6, PI / 3, PI / 2)] if b > 1e-6 else [(0, 0)]
    lo = [(r - x, -h / 2 + y) for y, x in q][::1] if b > 1e-6 else [(r, -h / 2)]
    lo = [(r - b * (1 - math.sin(a)), -h / 2 + b * (1 - math.cos(a))) for a in (0, PI / 6, PI / 3, PI / 2)] if b > 1e-6 else [(r, -h / 2)]
    hi = [(r2 - b * (1 - math.sin(a)), h / 2 - b * (1 - math.cos(a))) for a in (PI / 2, PI / 3, PI / 6, 0)] if b > 1e-6 else [(r2, h / 2)]
    pr = [(0, -h / 2), (max(1e-5, (r - b) * .96), -h / 2)] + lo + hi + [(max(1e-5, (r2 - b) * .96), h / 2), (0, h / 2)]
    o = K.lathe(pr, loc, m, verts, axis, parent, 35, rot=rot)
    return o


def helix(r, pitch, turns, wire, m=None, loc=(0, 0, 0), parent=None, per=20):
    k = int(turns * per)
    o = pipe([(r * math.cos(TAU * i / per), r * math.sin(TAU * i / per), pitch * i / per) for i in range(k + 1)], wire, m, parent=parent, smooth_path=False, n=10)
    o.location = loc
    return o


def bars(items, m, n=4, parent=None, up=(0, 0, 1), smooth=35):
    """Many straight bars as one mesh: [(p0, p1, width[, depth]), ...]. n = 4: square section, more: round."""
    V, F = [], []
    for it in items:
        a, b = Vector(it[0]), Vector(it[1]); w = it[2] / 2; h = (it[3] if len(it) > 3 else it[2]) / 2
        d = (b - a).normalized()
        u = Vector(up) if abs(d.dot(Vector(up))) < 0.98 else Vector((1, 0, 0))
        s = d.cross(u).normalized(); t = s.cross(d).normalized()
        i = len(V)
        if n == 4:
            sec = [(-w, -h), (w, -h), (w, h), (-w, h)]
        else:
            sec = [(w * math.cos(TAU * k / n), h * math.sin(TAU * k / n)) for k in range(n)]
        for p in (a, b):
            V += [tuple(p + s * x + t * y) for x, y in sec]
        F += [(i + k, i + (k + 1) % n, i + n + (k + 1) % n, i + n + k) for k in range(n)]
        F += [tuple(i + k for k in range(n))[::-1], tuple(i + n + k for k in range(n))]
    return K.mesh_obj("bars", V, F, m, smooth, parent=parent)


def ribbon(path, w, t, m, closed=False, parent=None, side=(0, 1, 0), smooth=35):
    """Flat strap along a path; its width points along side (belts, straps, trims)."""
    P = [Vector(p) for p in path]; n = len(P); V, F = [], []
    sd = Vector(side).normalized()
    for i, p in enumerate(P):
        d = (P[(i + 1) % n] - P[i - 1]) if closed or 0 < i < n - 1 else (P[1] - P[0] if i == 0 else P[-1] - P[-2])
        nr = d.normalized().cross(sd).normalized()
        V += [tuple(p + sd * a * w / 2 + nr * b * t / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        F += [(i * 4 + k, i * 4 + (k + 1) % 4, j * 4 + (k + 1) % 4, j * 4 + k) for k in range(4)]
    if not closed:
        F += [(3, 2, 1, 0), tuple((n - 1) * 4 + k for k in range(4))]
    return K.mesh_obj("ribbon", V, F, m, smooth, parent=parent)


def cage(patches, creases=(), level=3, m=None, both=True, parent=None, name="body", shape=None):
    """Smooth body over a cage of points. patches = grids [[(x, y, z), ...], ...] that share their border points;
    creases = [([points along a line of the cage], sharpness 0..1), ...]; both = add the mirrored half (y → -y);
    shape(P) changes the finished points (n, 3): wheel flares, hollows."""
    idx, V, F, cr = {}, [], [], {}

    def at(p, s=1):
        k = (round(p[0], 4), round(p[1] * s, 4) + 0.0, round(p[2], 4))
        if k not in idx:
            idx[k] = len(V); V.append(k)
        return idx[k]
    for g in patches:
        for A, B in zip(g, g[1:]):
            for k in range(len(A) - 1):
                q = [A[k], A[k + 1], B[k + 1], B[k]]
                for s in ((1, -1) if both else (1,)):
                    f = []
                    for p in q[::s]:
                        i = at(p, s)
                        if i not in f:
                            f.append(i)
                    if len(f) > 2:
                        F.append(f)
    for line, w in creases:
        for p, q in zip(line, line[1:]):
            for s in ((1, -1) if both else (1,)):
                a, b = at(p, s), at(q, s); cr[(min(a, b), max(a, b))] = w
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], F); me.update()
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    lay = bm.edges.layers.float.new("crease_edge")
    for e in bm.edges:
        a, b = e.verts[0].index, e.verts[1].index
        e[lay] = cr.get((min(a, b), max(a, b)), 0.0)
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); K.link(o, parent)
    K.subsurf(o, level); K.apply(o)
    if shape:
        P = np.zeros(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", P)
        o.data.vertices.foreach_set("co", np.asarray(shape(P.reshape(-1, 3))).ravel()); o.data.update()
    return K._finish(o, m, 180)


class Skin:
    """Finds points on finished bodies, so that windows, seams and labels lie exactly on them."""
    def __init__(self, *objs):
        dg = bpy.context.evaluated_depsgraph_get(); dg.update()
        V, F, N = [], [], []
        for o in objs:
            ev = o.evaluated_get(dg); me = ev.to_mesh(); i = len(V); M = o.matrix_world
            V += [M @ v.co for v in me.vertices]; F += [tuple(i + k for k in p.vertices) for p in me.polygons]
            N += [(M.to_3x3() @ v.normal).normalized() for v in me.vertices]
            ev.to_mesh_clear()
        self.bvh = BVHTree.FromPolygons(V, F); self.V, self.F, self.N = V, F, N

    def smooth_normal(self, q, i, n):
        """Normal blended between the corners of the face, so that things laid on the body shine as smoothly as the body."""
        f = self.F[i]; w = poly_3d_calc([self.V[k] for k in f], q); s = Vector((0, 0, 0))
        for k, a in zip(f, w):
            s += self.N[k] * a
        s = s.normalized() if s.length > 1e-6 else n
        return s if s.dot(n) > 0.6 else n

    def hit(self, p, d, far=1e4):
        q, n, i, _ = self.bvh.ray_cast(Vector(p), Vector(d).normalized(), far)
        if q is None:
            q, n, i, _ = self.bvh.find_nearest(Vector(p))
            return q, self.smooth_normal(q, i, n)
        n = self.smooth_normal(q, i, n)
        return q, (-n if n.dot(Vector(d)) > 0 else n)

    @staticmethod
    def frame(d):
        """Looking along d: (right, up)."""
        d = Vector(d).normalized()
        r = d.cross(Vector((0, 0, 1))) if abs(d.z) < 0.9 else Vector((1, 0, 0))
        r.normalize()
        return r, r.cross(d).normalized()

    def lay(self, pts, d, eye, off=0.0):
        """2D points (right, up as seen looking along d) → 3D points on the body."""
        r, u = self.frame(d); out, ns = [], []
        for p in pts:
            q, n = self.hit(Vector(eye) + r * p[0] + u * p[1], d)
            out.append(q + n * off); ns.append(n)
        return out, ns

    def seam(self, pts, d, eye, r=0.004, m=None, closed=False, step=0.03, off=0.0, parent=None):
        """A line drawn on the body: gaps between panels, rubber seals, trim."""
        P, _ = self.lay(resample(pts, step, closed), d, eye, off)
        return pipe([tuple(p) for p in P], r, m or gap(), closed, smooth_path=False, parent=parent)

    def patch(self, outline, d, eye, off=0.002, m=None, step=0.05, holes=(), parent=None, thick=0.0, name="patch"):
        """A piece of the body's own surface in another material: glass, lamps, labels. UV = the outline's box."""
        out = resample(outline, step, True)
        vs, fs = fill(out, [resample(h, step, True) for h in holes], step)
        P, N = self.lay(vs, d, eye, off)
        me = bpy.data.meshes.new(name); me.from_pydata([tuple(p) for p in P], [], [tuple(int(i) for i in f) for f in fs]); me.update()
        lo, hi = vs.min(0), vs.max(0); uv = me.uv_layers.new(name="uv"); q = (vs - lo) / np.maximum(hi - lo, 1e-9)
        idx = np.zeros(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", idx)
        uv.data.foreach_set("uv", q[idx].ravel())
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        o = bpy.data.objects.new(name, me); K.link(o, parent)
        if sum(p.normal.dot(N[p.vertices[0]]) for p in me.polygons) < 0:
            me.flip_normals()
        me.normals_split_custom_set_from_vertices([tuple(n) for n in N])
        if m:
            me.materials.append(m)
        if thick:
            s = o.modifiers.new("s", "SOLIDIFY"); s.thickness = thick; s.offset = 1
        return o

    def wrap(self, o, d, eye, off=0.0):
        """Bend a flat object (built in x = right, y = up, z = out) onto the body."""
        r, u = self.frame(d)
        for v in o.data.vertices:
            q, n = self.hit(Vector(eye) + r * v.co.x + u * v.co.y, d)
            v.co = q + n * (v.co.z + off)
        o.matrix_basis = Matrix(); o.data.update()
        return o


def basis(d, at=(0, 0, 0)):
    """Matrix of a part that is seen looking along d: x = right, y = up, z = towards the viewer."""
    r, u = Skin.frame(d); n = -Vector(d).normalized()
    return Matrix.Translation(Vector(at)) @ Matrix((r, u, n)).transposed().to_4x4()


def prism(pts, d, a, b, m=None):
    """Block with the outline pts (seen looking along d), from distance a to b along d: a cutting tool."""
    r, u = Skin.frame(d); d = Vector(d).normalized(); n = len(pts)
    V = [tuple(r * p[0] + u * p[1] + d * t) for t in (a, b) for p in pts]
    F = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(k, k + n, (k + 1) % n + n, (k + 1) % n) for k in range(n)]
    return K.mesh_obj("cutter", V, F, m, 35)


def carve(o, tools):
    """Cut several separate tools out of o at once; the cut takes the tool's material."""
    t = baked(tools, "tools")
    md = o.modifiers.new("cut", "BOOLEAN"); md.object = t; md.operation = "DIFFERENCE"; md.solver = "MANIFOLD"; md.material_mode = "TRANSFER"
    n = len(o.data.polygons); K.apply(o, "cut")
    if len(o.data.polygons) == n:
        md = o.modifiers.new("cut", "BOOLEAN"); md.object = t; md.operation = "DIFFERENCE"; md.solver = "EXACT"; md.material_mode = "TRANSFER"
        K.apply(o, "cut")
    bpy.data.objects.remove(t, do_unlink=True)
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons)); o.data.set_sharp_from_angle(angle=math.radians(38))
    return o


def pillow(sx, sy, sz, loc=(0, 0, 0), m=None, p=3.0, rot=(0, 0, 0), parent=None, sub=4, shape=None):
    """Soft rounded block (superellipsoid): p = 2 egg, 4 = cushion, 8 = box. shape(P) may bend the points."""
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=1)
    o = bpy.context.object; n = len(o.data.vertices); P = np.zeros(n * 3); o.data.vertices.foreach_get("co", P); P = P.reshape(-1, 3)
    P = P / (np.abs(P) ** p).sum(1, keepdims=True) ** (1 / p) * np.asarray((sx, sy, sz)) / 2
    if shape:
        P = np.asarray(shape(P))
    o.data.vertices.foreach_set("co", P.ravel()); o.data.update()
    o.location = loc; o.rotation_euler = rot; o.parent = parent
    return K._finish(o, m, 180 if not shape else 50)


# ------------------------------------------------------------------ materials
def gap():
    """The dark line between two panels."""
    return K.mat("gap", (0.004, 0.004, 0.005), 0, 0.8)


def tyre_rubber():
    return K.mat("tyrerubber", (0.021, 0.021, 0.023), 0, 0.60, bump=(120, 0.06), wear=0.10, spec=0.42)


def soft_black():
    """Unpainted grained plastic: bumpers, mirror feet, wiper arms."""
    return K.mat("softblack", (0.026, 0.027, 0.030), 0, 0.56, bump=(420, 0.10), wear=0.06)


def dark_glass():
    """Tinted window that shows a little of the inside."""
    return K.mat("darkglass", (0.20, 0.23, 0.24), 0, 0.0, trans=1.0, ior=1.12, coat=1.0, coat_rough=0.0)


def pane(name="pane", tint=(0.42, 0.47, 0.47), gloss=1.0, rough=0.0, sky=1.0):
    """Thin window glass: see-through, darker by tint. It mirrors a drawn outdoor scene (soft sky above a dark, uneven
    skyline) and never the studio's soft boxes, so a flat window cannot flash white while the object turns."""
    if name in K.MATS:
        return K.MATS[name]
    g = Nodes(name); geo = g("NewGeometry")
    ior = g.math("ADD", 1.52, g.math("MULTIPLY", geo.outputs["Backfacing"], 1 / 1.52 - 1.52))
    fr = g.math("MINIMUM", g.math("MULTIPLY", g("Fresnel", {0: ior}), 1.7 * gloss), .85)
    r = g("SeparateXYZ", {0: g("TexCoord").outputs["Reflection"]})
    n = g("TexNoise", Scale=2.6, Detail=4); g.put(n.inputs["Vector"], g("CombineXYZ", {0: r.outputs[0], 1: r.outputs[1]}))
    h = g.math("SUBTRACT", r.outputs[2], g.math("MULTIPLY", g.math("SUBTRACT", n.outputs["Fac"], .38), .55))
    c_ = g.ramp(g.math("ADD", g.math("MULTIPLY", h, .5), .5), (0.0, (.10, .095, .09)), (.47, (.05, .055, .055)), (.505, (.08, .10, .10)), (.55, (.50, .60, .70)), (.72, (.36, .47, .62)), (1.0, (.16, .24, .36)))
    mx = g("MixShader", {0: fr, 1: g("BsdfTransparent", {0: tint}), 2: g("Emission", {0: c_, 1: sky})})
    g.put(g.end.inputs[0], mx); K.MATS[name] = g.m
    return g.m


def lamp_glass():
    return K.mat("lampglass", (0.97, 0.98, 1.0), 0, 0.0, trans=1.0, ior=1.10, coat=1.0, coat_rough=0.0)


def mirror_metal():
    return K.mat("mirrormetal", (0.86, 0.87, 0.89), 1, 0.035)


def alu():
    return K.mat("alu", (0.58, 0.59, 0.61), 1, 0.27, wear=0.05)


class Nodes:
    """Short way to write a shader: g = Nodes('name'); n = g('TexNoise', Scale=5); g.out(...)"""
    def __init__(self, name):
        self.m = bpy.data.materials.new(name); self.m.use_nodes = True
        self.nt = self.m.node_tree; self.b = self.nt.nodes["Principled BSDF"]; self.end = self.nt.nodes["Material Output"]

    def __call__(self, kind, _at=None, _set=None, **ins):
        n = self.nt.nodes.new("ShaderNode" + kind)
        for k, v in (_set or {}).items():
            setattr(n, k, v)
        for k, v in list((_at or {}).items()) + list(ins.items()):
            self.put(n.inputs[k if isinstance(k, int) else k.replace("_", " ")], v)
        return n

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        elif isinstance(v, bpy.types.Node):
            self.nt.links.new(v.outputs[0], sock)
        else:
            sock.default_value = (*v, 1) if isinstance(v, (tuple, list)) and len(v) == 3 and len(sock.default_value) == 4 else v

    def shade(self, **ins):
        for k, v in ins.items():
            self.put(self.b.inputs[k.replace("_", " ")], v)
        return self.m

    def math(self, op, a, b=0.0, c=0.0):
        return self("Math", {0: a, 1: b, 2: c}, dict(operation=op)).outputs[0]

    def ramp(self, fac, *stops, mode="LINEAR"):
        """Colour ramp: stops = (position, rgb or grey)."""
        n = self("ValToRGB"); self.put(n.inputs[0], fac); cr = n.color_ramp; cr.interpolation = mode
        while len(cr.elements) < len(stops):
            cr.elements.new(0.5)
        for e, (p, c_) in zip(cr.elements, stops):
            e.position = p; e.color = (*c_, 1) if isinstance(c_, (tuple, list)) else (c_, c_, c_, 1)
        return n.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self("Mix", _set=dict(data_type="RGBA", blend_type=blend))
        self.put(n.inputs[0], fac); self.put(n.inputs[6], a); self.put(n.inputs[7], b)
        return n.outputs[2]


def ground_mark():
    """Fixed point of the finished object: dirt measured from it has the right height on every part."""
    return bpy.data.objects.get("groundmark") or K.empty((0, 0, 0), name="groundmark")


def car_paint(name, rgb, flake=0.5, rough=0.34, dust=0.0, z0=0.25, z1=0.62, coat=1.0, peel=1.0):
    """Metallic lacquer: coloured flakes under a clear coat with a trace of orange peel; dust = how much road dirt lies
    between the heights z1 (clean) and z0 (metres, as the part was modelled)."""
    if "cp_" + name in K.MATS:
        return K.MATS["cp_" + name]
    g = Nodes("n_cp_" + name); tc = g("TexCoord", _set=dict(object=ground_mark())); co = tc.outputs["Object"]; z = g("SeparateXYZ", {0: co}).outputs[2]
    t = g("TexNoise", Scale=2.4, Detail=9, Roughness=.66); g.put(t.inputs["Vector"], co)
    t2 = g("TexNoise", Scale=26, Detail=8, Roughness=.7); g.put(t2.inputs["Vector"], co)
    low = g("MapRange", {0: z, 1: z0, 2: z1, 3: 1.0, 4: 0.0}).outputs[0]
    d = g.math("MULTIPLY", g.math("POWER", low, 1.5), g.math("ADD", .35, g.math("ADD", g.math("MULTIPLY", t.outputs["Fac"], .7), g.math("MULTIPLY", g.math("SUBTRACT", t2.outputs["Fac"], .5), 1.1))))
    film = g.math("MULTIPLY", g.ramp(t.outputs["Fac"], (.40, 0.0), (.72, 1.0)), .035)      # thin dust everywhere
    d = g.math("MINIMUM", g.math("MAXIMUM", g.math("MULTIPLY", g.math("ADD", d, film), dust), 0.0), .92)
    pn = g("TexNoise", Scale=170, Detail=1); g.put(pn.inputs["Vector"], co); bp = g("Bump", Strength=.055 * peel, Distance=.004); g.put(bp.inputs["Height"], pn.outputs["Fac"])
    K.MATS["cp_" + name] = g.shade(Base_Color=g.mix(d, rgb, tuple(.62 * a + .38 * b for a, b in zip((.150, .105, .070), rgb))), Metallic=g.math("MULTIPLY", flake, g.math("SUBTRACT", 1.0, d)), Roughness=g.math("ADD", rough, g.math("MULTIPLY", d, .5)),
                                   Coat_Weight=g.math("MULTIPLY", coat, g.math("SUBTRACT", 1.0, d)), Coat_Roughness=g.math("ADD", .02, g.math("MULTIPLY", g.math("ADD", d, film), .5)), IOR=1.5, Coat_Normal=bp)
    return K.MATS["cp_" + name]


def worn_paint(name, rgb, rough=.40):
    """Brush-painted wood or steel on a working lorry: uneven, sun-faded, chipped to the dark undercoat, dusty low down."""
    if name in K.MATS:
        return K.MATS[name]
    g = Nodes("n_" + name); tc = g("TexCoord", _set=dict(object=ground_mark())); co = tc.outputs["Object"]
    t = g("TexNoise", Scale=1.7, Detail=8, Roughness=.65); t2 = g("TexNoise", Scale=22, Detail=6, Roughness=.75)
    for q in (t, t2):
        g.put(q.inputs["Vector"], co)
    fade = tuple(.55 * a + .45 * (sum(rgb) / 3 * .9 + .06) for a in rgb)
    col = g.mix(g.ramp(t.outputs["Fac"], (.38, 0.0), (.74, .75)), rgb, fade); col = g.mix(g.ramp(t2.outputs["Fac"], (.655, 0.0), (.68, .85)), col, (.055, .040, .032))
    K.MATS[name] = g.shade(Base_Color=col, Roughness=g.ramp(t2.outputs["Fac"], (.35, rough - .05), (.7, rough + .22)), Coat_Weight=.12, Coat_Roughness=.25)
    return K.MATS[name]


def road_dirt(name, rgb, dirt=.55, rgbd=(.135, .100, .070), scale=1.0, metal=.15, rough=.62):
    """Chassis, bogies, wheels: base colour under caked brown dust and a few greasy dark patches."""
    if name in K.MATS:
        return K.MATS[name]
    g = Nodes("n_" + name); tc = g("TexCoord"); co = tc.outputs["Object"]
    t = g("TexNoise", Scale=3.4 * scale, Detail=9, Roughness=.7); t2 = g("TexNoise", Scale=1.3 * scale, Detail=5); g.put(t.inputs["Vector"], co); g.put(t2.inputs["Vector"], co)
    col = g.mix(g.math("MULTIPLY", g.ramp(t.outputs["Fac"], (.34, 0.0), (.64, 1.0)), dirt), rgb, rgbd); col = g.mix(g.ramp(t2.outputs["Fac"], (.60, 0.0), (.72, .8)), col, (.012, .011, .010))
    K.MATS[name] = g.shade(Base_Color=col, Metallic=metal, Roughness=g.ramp(t2.outputs["Fac"], (.58, rough), (.72, .30)))
    return K.MATS[name]


def tarp_cloth():
    """Oiled canvas: fine weave, folds, faded and dusty on the ridges."""
    if "tarp" in K.MATS:
        return K.MATS["tarp"]
    g = Nodes("n_tarp"); co = g("TexCoord").outputs["Object"]; t = g("TexNoise", Scale=1.4, Detail=9, Roughness=.7, Distortion=.6); t2 = g("TexNoise", Scale=5.5, Detail=5, Distortion=1.2)
    g.put(t.inputs["Vector"], co); mp = g("Mapping"); g.put(mp.inputs[0], co); g.put(mp.inputs["Scale"], (1.6, .45, .8)); g.put(t2.inputs["Vector"], mp.outputs[0])
    b = g("Bump", Strength=.55, Distance=.05); g.put(b.inputs["Height"], t2.outputs["Fac"])
    K.MATS["tarp"] = g.shade(Base_Color=g.ramp(t.outputs["Fac"], (.30, (.022, .052, .058)), (.55, (.045, .085, .090)), (.78, (.13, .135, .115))), Roughness=.66, Normal=b)
    return K.MATS["tarp"]


def picture(file, rough=0.35, coat=0.0, emis=0.0, alpha=False, metal=0.0):
    """Material showing tex/<file> on the UV map."""
    n = "pic_" + file + str(emis)
    if n not in K.MATS:
        K.MATS[n] = K.image_mat(n, TEX + file, rough, emis, metal, coat, alpha)
    return K.MATS[n]


# ------------------------------------------------------------------ wheels (axle along y, outer face towards -y)
def ring_text(s, r, size, y, m, a0=0.0, depth=0.0012, parent=None, spread=1.0):
    """Raised lettering around a circle on the outer face of a wheel; a0 = where its middle is, in degrees from the top."""
    o = K.text(s, size, depth, m, font="black")
    for v in o.data.vertices:
        a = math.radians(a0) + v.co.x * spread / r; rr = r + v.co.y
        v.co = (rr * math.sin(a), -y - v.co.z - depth / 2, rr * math.cos(a))
    o.matrix_basis = Matrix(); o.parent = parent; o.data.update()
    return o


def tyre(R, w, rim, pitches=62, kind="car", m=None, parent=None, deep=None):
    """Tyre with real tread blocks. R = outer radius, w = width, rim = radius where it sits on the wheel."""
    h = R - rim; d = deep or {"car": 0.0075, "truck": 0.014, "bike": 0.006, "zig": 0.012}[kind]
    # across: (part of width, is a groove, how deep the sideways cuts are here, sideways twist in pitches)
    if kind == "car":
        rib = [(-0.43, 0, .85, 0.95), (-0.35, 0, .85, 0.70), (-0.272, 0, .85, 0.45), (-0.268, 1, 0, 0.45), (-0.227, 1, 0, 0.2), (-0.223, 0, .7, 0.2),
               (-0.155, 0, .7, -0.1), (-0.087, 0, .55, -0.5), (-0.083, 1, 0, -0.5), (-0.047, 1, 0, -0.3), (-0.043, 0, .0, -0.3), (0.0, 0, .0, 0.0)]
    elif kind == "truck":
        rib = [(-0.44, 0, .6, 0.0), (-0.32, 0, .6, 0.0), (-0.285, 0, .2, 0.0), (-0.275, 1, 0, 0.12), (-0.235, 1, 0, 0.12), (-0.225, 0, .25, 0.12),
               (-0.155, 0, .25, -0.12), (-0.085, 0, .25, 0.12), (-0.075, 1, 0, 0.12), (-0.035, 1, 0, -0.12), (-0.025, 0, .2, -0.12), (0.0, 0, .2, 0.0)]
    elif kind == "bike":
        rib = [(-0.47, 0, .9, 0.9), (-0.38, 0, .9, 0.55), (-0.26, 0, .9, 0.15), (-0.17, 0, .8, -0.15), (-0.10, 0, 0, -0.3), (-0.045, 0, 0, -0.3),
               (-0.04, 1, 0, -0.3), (-0.012, 1, 0, 0), (-0.008, 0, 0, 0), (0.0, 0, 0, 0)]
    else:
        rib = [(-0.44, 0, .9, 0.4), (-0.30, 0, .9, 0.2), (-0.16, 0, .9, -0.1), (-0.15, 1, 0, -.1), (-0.10, 1, 0, .1), (-0.09, 0, .5, 0.1), (0.0, 0, .5, 0.0)]
    rib = rib + [(-y, g, c_, (tw if kind in ("bike", "zig") else -tw)) for y, g, c_, tw in rib[-2::-1]]
    crown = {"car": 0.022, "truck": 0.012, "bike": 0.36, "zig": 0.06}[kind]
    cols = []
    for y, g, c_, tw in rib:
        cols.append((y * w, R - crown * w * (abs(y) / 0.44) ** 2.4, g, c_, tw))
    e, r_e = cols[-1][0], cols[-1][1]
    wall = [(0.462, 0.030, .8), (0.482, 0.085, .45), (0.492, 0.150, .12), (0.497, 0.24, 0), (0.5, 0.26, 0), (0.5, 0.40, 0), (0.5, 0.55, 0), (0.497, 0.68, 0),
            (0.488, 0.70, 0), (0.480, 0.80, 0), (0.485, 0.83, 0), (0.470, 0.90, 0), (0.440, 0.97, 0), (0.400, 1.01, 0), (0.33, 1.03, 0)]
    if kind == "bike":
        wall = [(0.485, 0.42, .7), (0.495, 0.50, .2), (0.5, 0.58, 0), (0.49, 0.72, 0), (0.44, 0.84, 0), (0.37, 0.95, 0), (0.30, 1.02, 0)]
    right = [(y * w, max(rim - 0.03 * h, min(r_e, R - v * h)), 0, c_, cols[-1][4]) for y, v, c_ in wall]
    left = [(-y, r, g, c_, cols[0][4]) for y, r, g, c_, _ in right[::-1]]
    cols = left + cols + right
    f = [(0.0, 0), (0.012, 1), (0.125, 1), (0.137, 0), (0.33, 0), (0.55, 0), (0.556, .55), (0.578, .55), (0.584, 0), (0.80, 0)]
    if kind == "bike":
        f = [(0.0, 0), (0.02, 1), (0.22, 1), (0.24, 0), (0.45, 0), (0.62, 0), (0.80, 0)]
    if kind == "zig":
        f = [(0.0, 0), (0.03, 1), (0.36, 1), (0.40, 0), (0.60, 0), (0.80, 0)]
    A = np.asarray([(p + q[0]) / pitches * TAU for p in range(pitches) for q in f]); cutj = np.asarray([q[1] for _ in range(pitches) for q in f])
    Y, Rr, Gr, Ct, Tw = (np.asarray(v, float) for v in zip(*cols))
    ang = A[:, None] + Tw[None] * TAU / pitches * (0.5 if kind != "bike" else 0.8)
    rad = Rr[None] - d * np.maximum(Gr[None], Ct[None] * cutj[:, None])
    V = np.stack([rad * np.sin(ang), np.broadcast_to(Y, rad.shape), rad * np.cos(ang)], 2).reshape(-1, 3)
    n, c_ = len(A), len(cols)
    i, j = np.meshgrid(np.arange(n), np.arange(c_ - 1), indexing="ij"); a = i * c_ + j; b = ((i + 1) % n) * c_ + j
    Fc = np.stack([a, b, b + 1, a + 1], 2).reshape(-1, 4)
    me = bpy.data.meshes.new("tyre"); me.from_pydata(V.tolist(), [], Fc.tolist()); me.update()
    o = bpy.data.objects.new("tyre", me); K.link(o, parent)
    return K._finish(o, m or tyre_rubber(), 32)


def alloy(R, w, face=None, back=None, spokes=5, parent=None, cap=True, nuts=5):
    """Diamond-cut alloy wheel: bright face, dark pockets, deep barrel, nuts and a cap. R = radius of the rim's edge."""
    face = face or K.mat("rimface", (0.62, 0.63, 0.65), 1, 0.20, aniso=0.5, wear=0.05)
    back = back or K.mat("rimback", (0.035, 0.036, 0.040), 0.6, 0.38, coat=0.5)
    g = parent or K.empty()
    s = TAU / spokes; ro = R * 0.905
    holes = []
    for k in range(spokes):
        a = k * s
        P = lambda r, t: (r * math.cos(a + t), r * math.sin(a + t))   # noqa: E731
        w1, w2 = 0.265, 0.36
        holes.append(rounded([P(R * 0.40, -w1 * 0.55)] + [P(ro, -w2 + 2 * w2 * i / 10) for i in range(11)] + [P(R * 0.40, w1 * 0.55)], R * 0.045, 7))
        a += s / 2; w3 = 0.105
        holes.append(rounded([P(R * 0.47, -0.030)] + [P(ro * 0.985, -w3 + 2 * w3 * i / 5) for i in range(6)] + [P(R * 0.47, 0.030)], R * 0.022, 6))
        a -= s / 2
    for k in range(nuts):
        a = k * TAU / nuts + s / 2
        holes.append(circle(R * 0.052, 20, R * 0.245 * math.cos(a), R * 0.245 * math.sin(a)))
    top = w * 0.47

    def lift(x, y):
        r = math.hypot(x, y) / R
        return top - w * (0.02 + 0.20 * (1 - min(1, r / 0.93)) ** 1.25)
    plate(circle(R * 0.965, 144), holes, w * 0.20, lift, R * 0.055, face, back, R * 0.012, g, rot=(math.pi / 2, 0, 0))
    K.lathe([(R * 0.90, w * 0.40), (R * 0.95, w * 0.452), (R * 0.985, w * 0.492), (R * 1.03, w * 0.51), (R * 1.045, w * 0.497), (R * 1.03, w * 0.46), (R * 0.99, w * 0.40),
             (R * 0.965, w * 0.25), (R * 0.90, w * 0.10), (R * 0.90, -w * 0.30), (R * 0.97, -w * 0.45), (R * 1.03, -w * 0.5), (R * 0.95, -w * 0.5), (R * 0.88, -w * 0.35),
             (R * 0.87, w * 0.05), (R * 0.88, w * 0.30), (R * 0.90, w * 0.40)][::-1], m=back, axis="Y", rot=(math.pi / 2, 0, 0), parent=g, smooth=50)
    K.lathe([(R * 0.955, w * 0.448), (R * 0.985, w * 0.4925), (R * 1.03, w * 0.512), (R * 1.047, w * 0.498), (R * 1.04, w * 0.47)][::-1], m=face, rot=(math.pi / 2, 0, 0), parent=g, smooth=50)
    zc = -lift(0, 0)
    for k in range(nuts):
        a = k * TAU / nuts + s / 2
        cyl(R * 0.042, w * 0.10, (R * 0.245 * math.cos(a), zc + w * 0.05, R * 0.245 * math.sin(a)), K.steel(), "Y", R * 0.008, 6, parent=g)
    if cap:
        K.lathe([(0, w * 0.050), (R * 0.10, w * 0.047), (R * 0.125, w * 0.036), (R * 0.135, w * 0.0), (R * 0.135, -w * 0.06)], (0, zc, 0), back, rot=(math.pi / 2, 0, 0), parent=g)
        K.torus(R * 0.105, R * 0.006, (0, zc - w * 0.046, 0), face, "Y", g, 64)
    K.lathe([(0, 0.0), (R * 0.30, 0.0), (R * 0.30, -w * 0.3), (0, -w * 0.3)], (0, zc + w * 0.22, 0), K.cast_alu(), rot=(math.pi / 2, 0, 0), parent=g)
    return g


def lettering(R, w, rim, parent=None, words=("RADIAL TUBELESS", "195/55 R16 87V", "GRIP TOURING", "195/55 R16 87V")):
    m = K.mat("sidetext", (0.040, 0.040, 0.043), 0, 0.5)
    h = R - rim
    for i, s in enumerate(words):
        ring_text(s, rim + h * 0.40, h * (0.24 if i % 2 == 0 else 0.17), w * 0.5 - 0.0002, m, i * 360 / len(words), 0.0016, parent)


@prop("wheel", loop=True, frames=96, yaw=-34, tags="rolling car wheel, tyre tread, alloy rim", cam=dict(height=1.35))
@metres(3.1)
def wheel():
    g = K.empty((0, 0, 0.318))
    tyre(0.318, 0.215, 0.216, parent=g)
    alloy(0.210, 0.205, parent=g)
    lettering(0.318, 0.215, 0.216, g)
    cyl(0.0045, 0.03, (0.150, -0.075, 0.105), K.rubber(), "Y", 0.001, 16, parent=g)

    def anim(u):
        g.rotation_euler = (0, u * TAU, 0)
    return anim


# ------------------------------------------------------------------ car
def bell(x, w):
    return np.exp(-(x / w) ** 2)


def step01(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


CAR_WHEELS = (1.22, -1.33)       # x of the axles
CAR_R = 0.326                    # tyre radius


def car_body(m):
    """Hatchback, 4 m long: nose at +x. Cage rows run from the middle of the nose around the side to the middle of the tail."""
    sx = [1.62, 1.42, 1.22, 1.02, 0.80, 0.52, 0.18, -0.20, -0.58, -0.93, -1.13, -1.33, -1.53, -1.70]
    sw = [.958, .986, 1.0, 1.0, .994, .990, .990, .990, .991, .997, 1.0, 1.0, .985, .952]
    fr = [(0, 0), (.30, .018), (.54, .075), (.70, .170), (.795, .30)]
    re = [(.790, .125), (.70, .055), (.54, .020), (.30, .005), (0, 0)]

    def row(xf, xr, w, zf, zs, zr, sb=1.0):
        k = w / 0.86; zs = zs if isinstance(zs, list) else [zs] * 14
        a = [(xf - d * sb, y * k, zf) for y, d in fr]
        b = [(x, w * q, z) for x, q, z in zip(sx, sw, zs)]
        c_ = [(xr + d * sb, y * k, zr) for y, d in re]
        return a + b + c_
    zsh = [.785, .815, .845, .870, .890, .905, .918, .930, .940, .950, .955, .958, .958, .955]
    low = [row(1.76, -1.79, .70, .205, .20, .22, .4), row(1.895, -1.915, .812, .225, .225, .25, .8), row(1.965, -1.975, .858, .37, .37, .38),
           row(1.985, -1.995, .872, .53, .54, .54), row(1.965, -1.985, .872, .665, .72, .75), row(1.905, -1.955, .856, .775, zsh, .950)]
    sh = low[-1]
    # bonnet: from the front edge back to the windscreen
    mid = [(1.76, .858), (1.56, .912), (1.35, .948), (1.16, .970), (1.00, .980)]
    hood = [sh[:5]]
    for a, (xc, zc) in enumerate(mid):
        e = sh[5 + a]; r = []
        for y in (0, .30, .54, .69):
            t = y / e[1]
            r.append((xc + (e[0] - xc) * t ** 2.2, y, zc + (e[2] - zc) * t ** 2.6 + (.006 if y == .54 else 0)))
        hood.append(r + [e])
    hood[-1] = [(1.00, 0, .980), (.985, .30, .976), (.935, .54, .964), (.860, .665, .950), sh[9]]
    p2 = (.755, .745, .952)
    belt = hood[-1][:4] + [p2] + [(x, y, z) for x, y, z in zip(sx[5:], (.785, .797, .80, .80, .795, .79, .78, .765, .735), (.962, .972, .982, .993, 1.003, 1.008, 1.013, 1.017, 1.02))]
    belt += [(-1.80, .66, 1.02), (-1.855, .57, 1.02), (-1.888, .43, 1.02), (-1.907, .24, 1.02), (-1.913, 0, 1.02)]
    rail = [(.36, 0, 1.432), (.355, .22, 1.427), (.335, .42, 1.410), (.305, .545, 1.388), (.245, .590, 1.372), (.09, .612, 1.385), (-.12, .622, 1.397), (-.36, .626, 1.403),
            (-.62, .626, 1.402), (-.86, .620, 1.396), (-1.04, .612, 1.388), (-1.22, .602, 1.378), (-1.40, .588, 1.364), (-1.55, .565, 1.348), (-1.625, .525, 1.343),
            (-1.665, .45, 1.350), (-1.685, .34, 1.358), (-1.697, .18, 1.364), (-1.70, 0, 1.366)]
    midr = [((a[0] + b[0]) / 2 + (.012 if i < 4 else -.012 if i > 13 else 0), (a[1] + b[1]) / 2 + (.016 if 3 < i < 15 else 0), (a[2] + b[2]) / 2 + (.012 if i < 4 or i > 13 else 0))
            for i, (a, b) in enumerate(zip(belt, rail))]
    r1 = [(.27, 0, 1.453), (.265, .20, 1.449), (.24, .37, 1.439), (.20, .46, 1.428), (.13, .50, 1.424), (0, .505, 1.433), (-.20, .51, 1.444), (-.41, .512, 1.449), (-.63, .51, 1.448),
          (-.84, .505, 1.442), (-1.0, .50, 1.434), (-1.15, .49, 1.424), (-1.31, .478, 1.410), (-1.44, .455, 1.396), (-1.52, .42, 1.390), (-1.555, .36, 1.392), (-1.575, .27, 1.396),
          (-1.585, .14, 1.400), (-1.59, 0, 1.401)]
    spx = [.16, .08, 0, -.07, -.14, -.22, -.34, -.48, -.64, -.82, -.96, -1.08, -1.20, -1.30, -1.36, -1.41, -1.46, -1.50, -1.53]
    spine = [(x, 0, 1.473 - .055 * ((x + .30) / 1.0) ** 2 * (1 if x < -.3 else .35)) for x in spx]
    bottom = [(p[0] * .9, 0, .20) for p in low[0]]
    cr = [(sh[5:19], .55), (sh[:6], .22), (belt[4:15], .5), (belt[14:], .4), (belt[:4], .5), (rail[4:15], .30), (rail[:5], .35), (rail[14:], .45), (low[1], .5), (low[0], .6),
          ([h[2] for h in hood[1:]], .25), ([belt[3], midr[3], rail[3]], .4), ([belt[4], midr[4], rail[4]], .4), ([belt[14], midr[14], rail[14]], .35), ([belt[13], midr[13], rail[13]], .3)]

    def shape(P):
        x, y, z = P.T.copy(); s = np.sign(y); a = np.abs(y)
        z = z - .060 * np.clip((-x - .5) / 1.1, 0, 1.2) ** 2 * step01(z, 1.02, 1.42)                                # roof falls towards the tail
        x = np.where(x < -1.25, -1.25 + (x + 1.25) * .78, x)                                                       # short tail
        for cx in CAR_WHEELS:            # raised lips around the wheels
            r = np.hypot(x - cx, z - CAR_R)
            a = a + .017 * bell(r - .372, .048) * step01(a, .70, .80) * step01(z, .16, .30) * step01(1.0 - z, .06, .16)
        a = a - .016 * bell(z - .47, .10) * step01(x, -1.0, -.75) * step01(-x, -.85, -.55) * step01(a, .7, .8)      # hollow along the doors
        a = a + .006 * bell(z - .30, .04) * step01(x, -1.0, -.8) * step01(-x, -.9, -.6) * step01(a, .7, .8)
        return np.stack([x, s * a, z], 1)
    return cage([[bottom] + low, hood, [sh[9:], belt[4:]], [[hood[-1][3], p2], [sh[9], p2]], [belt, midr, rail, r1, spine]], cr, 3, m, shape=shape)


def flat(d, eye, pts):
    """3D points → 2D points as seen looking along d from eye."""
    r, u = Skin.frame(d); e = Vector(eye)
    return [(((Vector(p[:3]) - e).dot(r)), ((Vector(p[:3]) - e).dot(u))) + tuple(p[3:]) for p in pts]


def both(pts):
    """Outline points of the right half (y >= 0, from the middle out and back to the middle) → the whole symmetric outline."""
    return pts + [(p[0], -p[1], *p[2:]) for p in pts[::-1] if abs(p[1]) > 1e-6]


SIDE_D, FRONT_D, REAR_D = (0, 1, 0), (-1, 0, 0), (1, 0, 0)


def plate_text(s, w, h, at, d, bg=(0.80, 0.80, 0.78), fg=(0.01, 0.01, 0.012), parent=None):
    """Number plate standing on the point at, seen looking along d."""
    M = basis(d, at)
    a = K.rbox(w, h, 0.006, h * 0.12, m=K.mat("plate" + str(bg), bg, 0, 0.35, coat=0.3), bevel=0.002)
    t = K.text(s, h * 0.70, 0.002, K.mat("platetext" + str(fg), fg, 0, 0.4), (0, 0, 0.004), (0, 0, 0))
    tw = max(v.co.x for v in t.data.vertices) - min(v.co.x for v in t.data.vertices)
    t.data.transform(Matrix.Scale(min(1.0, w * 0.88 / tw), 4, (1, 0, 0)))
    b = K.extrude(K.rrect_pts(w * 0.965, h * 0.88, h * 0.09), 0.0012, K.mat("platetext" + str(fg), fg, 0, 0.4), 0, (0, 0, 0.0031), holes=[K.rrect_pts(w * 0.95, h * 0.82, h * 0.07)])
    for o in (a, t, b):
        o.matrix_basis = M @ o.matrix_basis; o.parent = parent
    return a


def seat(x, y, m, parent=None):
    K.box(0.50, 0.50, 0.16, (x, y, 0.62), m, 0.05, parent=parent)
    K.box(0.14, 0.48, 0.58, (x - 0.27, y, 0.95), m, 0.06, rot=(0, -0.28, 0), parent=parent)
    pillow(0.10, 0.27, 0.17, (x - 0.385, y, 1.305), m, 4, (0, -0.25, 0), parent)
    cyl(0.008, 0.10, (x - 0.37, y - 0.06, 1.21), K.steel(), parent=parent); cyl(0.008, 0.10, (x - 0.37, y + 0.06, 1.21), K.steel(), parent=parent)


def hexmesh(w, h, r, t, m, wall=0.22):
    """Honeycomb grille, flat, centred: x = right, y = up."""
    V, F = [], []
    dx, dy = r * math.sqrt(3), r * 1.5
    ny, nx = int(h / 2 / dy) + 2, int(w / 2 / dx) + 2
    for j in range(-ny, ny + 1):
        for i in range(-nx, nx + 1):
            cx, cy = i * dx + (j % 2) * dx / 2, j * dy
            if abs(cx) > w / 2 + r or abs(cy) > h / 2 + r:
                continue
            k = len(V)
            for z, q in ((0, 1.0), (t, 1 - wall * 0.5), (t, 1 - wall), (0, 1 - wall * 1.4)):
                V += [(cx + r * q * math.sin(TAU * a / 6), cy + r * q * math.cos(TAU * a / 6), z) for a in range(6)]
            for a in range(6):
                b = (a + 1) % 6
                F += [(k + p * 6 + a, k + p * 6 + b, k + p * 6 + 6 + b, k + p * 6 + 6 + a) for p in range(3)]
    return K.mesh_obj("hex", V, F, m, 30)


def car_model(paint, ev=False, plate="TN 00 AB 1234", plate_bg=(0.80, 0.80, 0.78), plate_fg=(0.01, 0.01, 0.012)):
    """The whole car. Everything is laid on the smooth body, windows are real openings with a cabin behind."""
    body = car_body(paint); sk = Skin(body)
    E = (0, -3, 0); FE = (3, 0, 0)                           # where the side and the front are looked at from
    black, soft = K.mat("pianoblack", (0.006, 0.006, 0.007), 0, 0.10, coat=1.0, coat_rough=0.02), soft_black()
    frit = K.mat("fritblack", (0.010, 0.010, 0.011), 0, 0.45, spec=.35)         # window surround: satin, so it never mirrors a soft box
    cabin = K.mat("cabin", (0.075, 0.074, 0.074), 0, 0.8)
    # ---- openings
    win = [rounded([(.655, .998, .02), (.215, 1.345, .05), (-.02, 1.362, .3), (-.285, 1.370, .02), (-.285, 1.022, .02)], n=6),
           rounded([(-.375, 1.024, .02), (-.375, 1.371, .02), (-.70, 1.360, .3), (-1.02, 1.332, .04), (-1.10, 1.050, .05)], n=6),
           rounded([(-1.160, 1.054, .04), (-1.088, 1.320, .03), (-1.26, 1.298, .05), (-1.455, 1.090, .05)], n=6)]
    dlo = rounded([(.735, .972, .02), (.235, 1.372, .06), (-.02, 1.386, .3), (-.36, 1.392, .3), (-.72, 1.382, .3), (-1.05, 1.354, .3), (-1.29, 1.322, .06), (-1.535, 1.064, .05), (-1.1, 1.026, .3), (-.3, 1.000, .3)], n=6)
    WD = (-.583, 0, -.812); WE = tuple(-3 * Vector(WD) + Vector((.68, 0, 1.2)))
    wsc = both([(.93, 0, 1.026), (.905, .30, 1.020), (.860, .50, 1.012), (.795, .625, 1.005, .05), (.350, .500, 1.375, .05), (.385, .30, 1.402), (.392, 0, 1.408)])
    wfr = both([(.985, 0, .99), (.96, .30, .985), (.905, .54, .975), (.835, .668, .968, .02), (.310, .530, 1.392, .03), (.350, .30, 1.422), (.358, 0, 1.430)])
    ws, wf = (rounded(flat(WD, WE, [(*p[:3], p[3] if len(p) > 3 else .3) for p in q]), n=6) for q in (wsc, wfr))
    rwin = rounded([(-.50, 1.075, .06), (.50, 1.075, .06), (.43, 1.335, .06), (-.43, 1.335, .06)], n=6)
    glassfn = lambda: pane("carglass", (0.68, 0.73, 0.72))   # noqa: E731
    panes = []
    for s in (1, -1):
        d, e = (0, s, 0), (0, -3 * s, 0); fx = [[(p[0] * s, p[1]) for p in q] for q in win]
        dl = [(p[0] * s, p[1]) for p in dlo]
        sk.patch(dl, d, e, 0.0022, frit, 0.05, holes=fx)
        for q in fx:
            panes.append(sk.patch(q, d, e, -0.004, pane("sideglass", (0.60, 0.65, 0.64)), 0.05))
            sk.seam(q, d, e, 0.0035, soft, True, 0.04)
        sk.seam(dl, d, e, 0.0035, K.mat("trim", (0.50, 0.51, 0.53), 1, 0.16) if not ev else black, True, 0.04, 0.001)
    sk.patch(wf, WD, WE, 0.0018, frit, 0.05, holes=[ws])
    sk.patch(ws, WD, WE, -0.002, glassfn(), 0.05)
    sk.patch(rwin, REAR_D, (-4, 0, 0), 0.002, pane("sideglass", (0.60, 0.65, 0.64)), 0.05)
    # lamps and grille pockets (right half as seen from the front has y > 0)
    hl2 = rounded([(.440, .735, .015), (.60, .775, .10), (.800, .852, .02), (.842, .800, .04), (.775, .690, .05), (.60, .655, .08), (.475, .660, .03)], n=5)
    LD = Vector((-.80, -.60, 0)).normalized()
    LE = tuple(-3 * LD + Vector((1.75, .66, 0)))
    hl3, _ = sk.lay(hl2, FRONT_D, FE); lampL = flat(LD, LE, [tuple(p) for p in hl3])
    grU = rounded([(-.425, .728, .012), (.425, .728, .012), (.455, .668, .012), (.30, .640, .10), (-.30, .640, .10), (-.455, .668, .012)], n=4)
    grL = rounded([(-.50, .455, .03), (.50, .455, .03), (.42, .300, .04), (-.42, .300, .04)], n=5)
    fog = rounded([(.585, .470, .03), (.735, .520, .03), (.720, .400, .03), (.60, .335, .03)], n=5)
    dark = K.mat("pocket", (0.010, 0.010, 0.012), 0, 0.5)
    inner = body.copy(); inner.data = body.data.copy(); K.link(inner)
    nr = np.zeros(len(inner.data.vertices) * 3); inner.data.vertices.foreach_get("normal", nr)
    co = np.zeros_like(nr); inner.data.vertices.foreach_get("co", co); inner.data.vertices.foreach_set("co", co - nr * 0.05)
    inner.data.materials.clear(); inner.data.materials.append(cabin); inner.data.update()
    K.cut(inner, K.box(2.55, 1.5, 1.2, (-.42, 0, 1.10), cabin, 0), "INTERSECT", solver="MANIFOLD")
    md = body.modifiers.new("cut", "BOOLEAN"); md.object = inner; md.operation = "DIFFERENCE"; md.solver = "MANIFOLD"; md.material_mode = "TRANSFER"; K.apply(body, "cut")
    bpy.data.objects.remove(inner, do_unlink=True)
    tools = [prism(q, SIDE_D, -1.5, 1.5, frit) for q in win]
    t = prism(ws, WD, -0.4, 0.4, frit); t.location = Vector(WE) + 3 * Vector(WD); tools.append(t)
    carve(body, tools)
    tools = []
    for x in CAR_WHEELS:
        for s in (1, -1):
            tools.append(cyl(.370, .44, (x, s * .75, CAR_R + .003), soft, "Y", 0, 96))
    for s in (1, -1):
        d = Vector((LD.x, LD.y * s, 0)); e = (LE[0], LE[1] * s, 0)
        t = prism([(p[0] * s, p[1]) for p in lampL][::s], d, 0, 3.12, dark); t.location = e; tools.append(t)
        t = prism([(p[0] * s, p[1]) for p in fog][::s], FRONT_D, 0, 1.32, dark); t.location = FE; tools.append(t)
    if not ev:
        t = prism(grU, FRONT_D, 0, 1.13, dark); t.location = FE; tools.append(t)
    t = prism(grL, FRONT_D, 0, 1.16, dark); t.location = FE; tools.append(t)
    carve(body, tools)
    # ---- grille
    slat = K.mat("slat", (0.035, 0.036, 0.040), 0.3, 0.28, coat=0.6)
    if not ev:
        h = hexmesh(.90, .085, .0135, .012, slat); bm = bmesh.new(); bm.from_mesh(h.data)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not (.640 < v.co.y + .686 < .728 and abs(v.co.x) < .445)], context="VERTS"); bm.to_mesh(h.data); bm.free()
        for v in h.data.vertices:
            v.co.y += .686
        sk.wrap(h, FRONT_D, FE, -0.020)
        sk.seam(grU, FRONT_D, FE, 0.0055, K.chrome(), True, 0.03, 0.001)
    else:
        sk.patch(grU, FRONT_D, FE, 0.001, black, 0.04, thick=0.003)
    for k in range(4):
        z = .330 + k * .034; w = .435 + (z - .30) * .5
        pts, _ = sk.lay(resample([(-w, z), (w, z)], 0.04), FRONT_D, FE, -0.022)
        ribbon([tuple(p) for p in pts], .030, .010, slat, side=(1, 0, -.25))
    sk.seam(grL, FRONT_D, FE, 0.006, black, True, 0.03)
    lip = rounded([(-.60, .285, .02), (.60, .285, .02), (.70, .322, .02), (.72, .235, .02), (-.72, .235, .02), (-.70, .322, .02)], n=4)
    sk.patch(lip, FRONT_D, FE, 0.001, soft, 0.04, thick=0.006)
    # ---- lamps
    refl, chrome = mirror_metal(), K.chrome()
    for s in (1, -1):
        hs = [(p[0] * s, p[1]) for p in hl2]
        sk.patch(hs, FRONT_D, FE, 0.002, pane("lampcover", (0.93, 0.95, 0.96)), 0.03)
        sk.seam(hs, FRONT_D, FE, 0.0028, gap(), True, 0.03)
        for y, z, r in ((.565, .715, .033), (.655, .737, .033)):
            p, n = sk.hit((3, s * y, z), FRONT_D); p = p - Vector((.050, 0, 0))
            K.lathe([(r * .86, .0), (r * 1.08, .022), (r * 1.16, .020), (r * 1.16, -.05), (0, -.05)][::-1], tuple(p), chrome, rot=(0, PI / 2, 0))
            K.lathe([(0, .018), (r * .4, .016), (r * .7, .009), (r * .86, 0), (0, -.02)], tuple(p), K.glass("lens"), rot=(0, PI / 2, 0))
            cyl(r * .5, .004, tuple(p - Vector((.022, 0, 0))), K.glow("led", (1.0, .97, .92), 9), "X", 0)
        drl = [(.475 * s, .728), (.60 * s, .768), (.70 * s, .803), (.795 * s, .838)]
        P, _ = sk.lay(resample(drl, .02), FRONT_D, FE, -0.010)
        pipe([tuple(p) for p in P], 0.0058, K.glow("drl", (.90, .95, 1.0), 7), smooth_path=False)
        P, _ = sk.lay(resample([(.49 * s, .672), (.60 * s, .668), (.76 * s, .702), (.815 * s, .795)], .02), FRONT_D, FE, -0.016)
        ribbon([tuple(p) for p in P], .026, .004, chrome, side=(1, 0, 0))
        p, n = sk.hit((3, s * .660, .435), FRONT_D); p = p - Vector((.035, 0, 0))
        K.lathe([(0, .0), (.030, .004), (.040, .018), (.046, .018), (.046, -.02), (0, -.02)][::-1], tuple(p), refl, rot=(0, PI / 2, 0))
        K.lathe([(0, .021), (.025, .019), (.040, .014), (0, .0)], tuple(p), K.glass("lens"), rot=(0, PI / 2, 0))
        sk.seam([(q[0] * s, q[1]) for q in fog], FRONT_D, FE, 0.005, black, True, 0.03)

        # tail lamp, wrapped round the corner
        tl = rounded([(-1.70 * s, .99, .02), (-1.99 * s, .99, .01), (-1.99 * s, .80, .01), (-1.76 * s, .83, .04)], n=4)
        sk.patch(tl, (0, s, 0), (0, -3 * s, 0), 0.003, K.mat("tail", (0.22, 0.004, 0.006), 0, 0.12, coat=1, coat_rough=0.02), 0.03, thick=0.004)
    # ---- shut lines
    g = gap(); G = 0.0052
    for s in (1, -1):
        d, e = (0, s, 0), (0, -3 * s, 0); f = lambda q: [(p[0] * s, p[1]) for p in q]   # noqa: E731,B023
        sk.seam(f(rounded([(.800, .955, 0), (.815, .80, .1), (.800, .50, .2), (.755, .275, .05), (.60, .262, 0)], .05)[:-1]), d, e, G, g)
        sk.seam(f([(.755, .262), (-.93, .262)]), d, e, G, g)
        sk.seam(f([(-.332, 1.00), (-.345, .70), (-.340, .262)]), d, e, G, g)
        sk.seam(f([(-.332, 1.392), (-.332, 1.00)]), d, e, G * .8, g)
        sk.seam(f(rounded([(-1.138, 1.05, 0), (-1.13, .86, .10), (-.985, .56, .30), (-.94, .262, 0)], .1)), d, e, G, g)
        sk.seam(f([(1.60, .79), (1.40, .815), (1.10, .858), (.96, .876), (.812, .894)]), d, e, G * .8, g)       # bonnet and wing
        sk.seam(f([(1.585, .505), (1.66, .60), (1.70, .70)]), d, e, G * .8, g)                                   # bumper joint
        # sill cladding, handles, mirror, indicator
        sk.patch(f(rounded([(.86, .285, .01), (-.965, .285, .01), (-.99, .214, .01), (.88, .214, .01)], n=3)), d, e, 0.002, soft, 0.05, thick=0.008)
        for x in (-.185, -.945):
            sk.patch(f(rounded([(x + .075, .868, .03), (x - .075, .868, .03), (x - .075, .812, .03), (x + .075, .812, .03)], n=5)), d, e, 0.0008, dark, 0.012)
            q, n = sk.hit((x, -3 * s, .846), d)
            pipe([tuple(q + Vector((a, 0, 0)) + n * b) for a, b in ((.098, .000), (.085, .024), (.04, .031), (-.04, .031), (-.085, .024), (-.098, .0))], .0115, paint)
        P = lambda pts: np.stack([pts[:, 0] - .10 * np.clip(-pts[:, 0] / .1, 0, 2) * np.abs(pts[:, 1] / .1) ** 2 * .3, pts[:, 1], pts[:, 2] * (1 - .16 * pts[:, 1] * -s / .1)], 1)   # noqa: E731,B023
        mr = pillow(.150, .235, .150, (.60, -.965 * s, 1.040), paint, 3.0, (0, 0, .16 * s), shape=P)
        mr.data.set_sharp_from_angle(angle=math.radians(70))
        pillow(.120, .225, .050, (.592, -.955 * s, .975), soft, 3.0, (0, 0, .16 * s), sub=3)
        pipe([(.62, -.80 * s, .965), (.61, -.86 * s, .972), (.60, -.91 * s, .985)], .022, soft)
        ribbon([(.678, -.90 * s, 1.030), (.680, -.98 * s, 1.030), (.660, -1.045 * s, 1.030), (.625, -1.076 * s, 1.030)], .013, .006, K.mat("amber", (.75, .22, .02), 0, .15, coat=1), side=(0, 0, 1))
    for y0, y1, x0 in ((.52, -.10, .0), (-.06, -.60, .0)):
        P, N = sk.lay(resample(flat(WD, WE, [(.955, y0, 1.0), (.915, y1, 1.02)]), .05), WD, WE, 0.014)
        ribbon([tuple(p) for p in P], .016, .012, soft, side=(.6, 0, .4))

    # bonnet front edge and creases
    P = both([(1.862, 0, .81), (1.848, .30, .81), (1.80, .52, .812), (1.735, .64, .82)])
    P3 = [sk.hit((3, p[1], .800 + .030 * (abs(p[1]) / .64) ** 2), FRONT_D) for p in P]
    P3 = sorted([tuple(q) for q, _ in P3], key=lambda q: q[1])
    pipe(P3, 0.0038, g)
    # badge
    q, n = sk.hit((3, 0, .765), FRONT_D)
    b = K.lathe([(0, .010), (.026, .009), (.036, .005), (.040, 0), (0, -.004)], m=chrome); b.matrix_basis = Matrix.Translation(q) @ n.to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Diagonal((.78, 1.35, 1, 1))
    q, n = sk.hit((3, 0, .545), FRONT_D); plate_text(plate, .50, .115, q + Vector((.012, 0, 0)), FRONT_D, plate_bg, plate_fg)
    # shark fin
    z0 = sk.hit((-1.16, 0, 3), (0, 0, -1))[0].z
    K.loft([[(-1.10 - .070 * t ** .7 - (.115 - .085 * t) * u, w * .017 * (1 - t * .8) * math.sin(math.pi * u ** .7) ** .7, z0 - .012 + t * .046) for u, w in
             [(k / 8, 1) for k in range(8)] + [(1, 0)] + [(k / 8, -1) for k in range(7, 0, -1)]] for t in (0, .3, .6, .85, 1)], paint, smooth=80)
    # ---- cabin
    K.box(.34, 1.26, .20, (.76, 0, .850), cabin, .06)
    K.box(.16, 1.30, .10, (.66, 0, .985), cabin, .04)
    fab = K.mat("seatfab", (0.155, 0.142, 0.125), 0, 0.85, bump=(300, .15))
    for x in (.15, -.75):                                     # daylight inside, as it falls through all the windows
        K.point((x, 0, 1.33), 1.0, (1, .97, .92), .12)
    for y in (.36, -.36):
        seat(-.02, y, fab)
    K.box(.50, 1.16, .16, (-.86, 0, .64), fab, .05); K.box(.14, 1.16, .55, (-1.16, 0, .92), fab, .06, rot=(0, -.32, 0))
    for y in (.38, -.38, 0):
        pillow(.10, .25, .14, (-1.27, y, 1.21), fab, 4, (0, -.25, 0))
    K.torus(.178, .014, (.44, .36, 1.00), K.black_plastic(), rot=(0, -1.12, 0)); pipe([(.44, .36, 1.0), (.66, .36, .90)], .03, K.black_plastic())
    K.box(.10, .06, .05, (.45, .36, .995), K.black_plastic(), .02, rot=(0, -1.12, 0))
    K.box(.02, .20, .06, (.545, 0, 1.345), K.black_plastic(), .01, rot=(0, .2, 0))
    # ---- wheels
    with Made() as p:
        w = K.empty(); tyre(CAR_R, .205, .224, parent=w); alloy(.218, .195, parent=w)
        cyl(.148, .02, (0, .015, 0), K.brushed(), "Y", .003, parent=w)
        K.box(.075, .06, .17, (-.125, -.005, .02), K.dark_metal(), .02, parent=w)
        baked(p_objs(w), "wheelmesh")
    wh = [o for o in bpy.data.objects if o.name.startswith("wheelmesh")][-1]
    for i, x in enumerate(CAR_WHEELS):
        for s in (1, -1):
            q = wh.copy(); q.data = wh.data.copy(); K.link(q); q.data.transform(Matrix.Rotation(.35 + i * .9, 4, "Y"))
            q.location = (x, -.765 * s, CAR_R); q.rotation_euler = (0, 0, 0 if s == 1 else PI)
    bpy.data.objects.remove(wh, do_unlink=True)
    K.box(2.9, 1.2, .10, (-.05, 0, .225), soft, .03)
    return body, sk


def p_objs(root):
    """Everything hanging under root, and root itself."""
    return [root] + [o for o in bpy.data.objects if o is not root and _under(o, root)]


def _under(o, root):
    while o.parent:
        o = o.parent
        if o is root:
            return True
    return False


@prop("car", swing=22, yaw=-36, tags="modern red hatchback car", cam=dict(height=1.9), fit=1.0)
@metres(0.5)
def car():
    car_lights()
    car_model(car_paint("red", (0.36, 0.005, 0.009), dust=.62, z1=.52))


# ------------------------------------------------------------------ more shapes for bikes, aircraft, trains
def hullx(secs, m=None, n=48, steps=6, parent=None, smooth=50, y0=0.0, loc=(0, 0, 0), ends=True, side_only=None):
    """Smooth body along x: secs = (x, middle z, half width, half height, squareness p, taper: + = wider at the top)."""
    S = []
    for x, zc, ry, rz, p, tp in K.smooth_profile([tuple(s) + (0.0,) * (6 - len(s)) for s in secs], steps):
        ry, rz = max(ry, 1e-4), max(rz, 1e-4); ring_ = []
        for y, z in K.superellipse(ry, rz, max(p, 1.2), n):
            ring_.append((x, y0 + y * (1 + tp * z / rz), zc + z))
        S.append(ring_)
    return K.loft(S, m, ends, parent, smooth, loc)


def sheet(grid, t, m=None, parent=None, smooth=50, bevel=0.0, uv=False, offset=-1.0):
    """Bent metal or plastic sheet from a grid of 3D points."""
    a, b = len(grid), len(grid[0])
    o = K.mesh_obj("sheet", [tuple(p) for r in grid for p in r], [(i * b + j, i * b + j + 1, (i + 1) * b + j + 1, (i + 1) * b + j) for i in range(a - 1) for j in range(b - 1)],
                   m, smooth, parent=parent)
    if uv:
        me = o.data; lay = me.uv_layers.new(name="uv")
        for lp in me.loops:
            lay.data[lp.index].uv = ((lp.vertex_index % b) / (b - 1), (lp.vertex_index // b) / (a - 1))
    if t:
        s = o.modifiers.new("s", "SOLIDIFY"); s.thickness = t; s.offset = offset
    if bevel:
        q = o.modifiers.new("b", "BEVEL"); q.width = bevel; q.segments = 2; q.limit_method = "ANGLE"; q.angle_limit = 0.7
    return o


def mudguard(c, R, w, a0, a1, m, t=0.004, drop=0.35, edge=0.02, parent=None, y0=0.0, taper=0.0):
    """Curved guard over a wheel; angles in degrees, 0 = +x, 90 = up. drop = how much the sides hang down."""
    g = []
    for i in range(41):
        a = math.radians(a0 + (a1 - a0) * i / 40); u_ = i / 40; ww = w * (1 - taper * abs(2 * u_ - 1) ** 3); row = []
        for j in range(-8, 9):
            v = j / 8; r = R - drop * w * abs(v) ** 2.6
            row.append((c[0] + r * math.cos(a), y0 + ww / 2 * math.copysign(abs(v) ** 0.9, v), c[1] + r * math.sin(a)))
        g.append(row)
    return sheet(g, t, m, parent)


def taper_tube(pts, rs, m, parent=None):
    return pipe(pts, 1.0, m, radii=rs, parent=parent)


def fins(n, sx, sy, pitch, t, r, m, M, parent=None, taper=0.0):
    """Stack of cooling fins, standing along z of the matrix M."""
    with Made() as p:
        for k in range(n):
            q = 1 - taper * abs(k / max(1, n - 1) - .5) * 2
            K.rbox(sx * q, sy * q, t, r, (0, 0, k * pitch), m, t * .35, n=5)
    for o in p.objs:
        o.matrix_basis = M @ o.matrix_basis; o.parent = parent
    return p.objs


def spoke_wheel(R, rim, w, kind="bike", spokes=6, face=None, disc=None, parent=None, rimw=None, two=0.0):
    """Motorcycle wheel with cast alloy spokes (pairs that spread towards the rim)."""
    face = face or K.mat("bikerim", (0.030, 0.031, 0.035), 0.4, 0.30, coat=0.6)
    g = K.empty(parent=parent); rw = rimw or w * .78
    tyre(R, w, rim, 44, kind, parent=g)
    prof = [(rim - .002, rw * .5), (rim + .006, rw * .52), (rim + .004, rw * .44), (rim - .012, rw * .40), (rim - .020, rw * .20), (rim - .034, rw * .14), (rim - .036, 0)]
    prof = prof + [(r, -y) for r, y in prof[-2::-1]]
    K.lathe(prof[::-1] + [prof[-1]], m=face, rot=(PI / 2, 0, 0), parent=g, smooth=50)
    ri = rim - .033
    for k in range(spokes):
        a = TAU * k / spokes
        for s in (-1, 1):
            P = lambda r, t: (r * math.cos(a + t), r * math.sin(a + t))   # noqa: E731,B023
            K.extrude([P(.034, .30 * s), P(ri * .55, .10 * s), P(ri + .004, .235 * s), P(ri + .004, .335 * s), P(ri * .55, .20 * s), P(.034, .52 * s)][::s], rw * .24, face, .004,
                      rot=(PI / 2, 0, 0), parent=g)
    cyl(.040, w * .95, (0, 0, 0), face, "Y", .006, parent=g); cyl(.012, w * 1.5, (0, 0, 0), K.steel(), "Y", .002, 32, parent=g)
    if disc:
        side_, rd = disc
        holes = [circle(rd * .62, 48)] + [circle(.0052, 10, r * math.cos(TAU * k / 20 + j * .12), r * math.sin(TAU * k / 20 + j * .12)) for k in range(20) for j, r in enumerate((rd * .72, rd * .81, rd * .90))]
        K.extrude(circle(rd, 96), .005, K.mat("rotor", (0.55, 0.55, 0.57), 1, 0.28, aniso=0.6, wear=0.06), .001, (0, side_ * w * .62, 0), (PI / 2, 0, 0), g, holes)
        for k in range(5):
            a = TAU * k / 5
            K.extrude([(.02 * math.cos(a - 1.2), .02 * math.sin(a - 1.2)), (rd * .66 * math.cos(a - .12), rd * .66 * math.sin(a - .12)), (rd * .66 * math.cos(a + .12), rd * .66 * math.sin(a + .12)),
                       (.02 * math.cos(a + 1.2), .02 * math.sin(a + 1.2))], .005, face, .001, (0, side_ * w * .60, 0), (PI / 2, 0, 0), g)
    return g


def lamp_round(at, d, r, m_shell=None, on=0.0, parent=None, depth=0.5):
    """Round headlamp: chrome ring, reflector bowl, bulb and ribbed glass, facing against d."""
    M = basis(d, at)
    with Made() as p:
        K.lathe([(r * .93, .0), (r * .98, r * .06), (r * 1.05, r * .05), (r * 1.08, -r * .06), (r * 1.05, -r * .16)][::-1], m=K.chrome())
        K.lathe([(r * .95, 0), (r * .80, -r * .28), (r * .50, -r * .46), (r * .16, -r * .52)][::-1], m=mirror_metal(), smooth=70)
        K.lathe([(0, r * .16), (r * .45, r * .13), (r * .80, r * .05), (r * .96, -r * .01)][::-1], m=pane("lampcover", (0.93, 0.95, 0.96)), smooth=80)
        K.sphere(r * .15, (0, 0, -r * .30), K.glow("bulbwarm", (1, .93, .80), on) if on else K.white_plastic(), seg=32)
        if m_shell:
            K.lathe([(r * 1.04, -r * .10), (r * 1.06, -r * .25), (r * .98, -r * depth), (r * .72, -r * depth * 1.5), (0, -r * depth * 1.75)][::-1], m=m_shell, smooth=60)
    for o in p.objs:
        o.matrix_basis = M @ o.matrix_basis; o.parent = parent


def blinker(at, d, r=.024, parent=None):
    M = basis(d, at)
    with Made() as p:
        pillow(r * 2.6, r * 1.9, r * 2.2, (0, 0, -r * .8), soft_black(), 3, sub=3)
        pillow(r * 2.3, r * 1.6, r * 1.6, (0, 0, -r * .05), K.mat("amberglass", (.85, .26, .02), 0, .12, coat=1, sss=.3, sss_rgb=(1, .4, .05)), 3, sub=3)
    for o in p.objs:
        o.matrix_basis = M @ o.matrix_basis; o.parent = parent


def mirror_stalk(foot, at, m=None, parent=None, w=.13, h=.085):
    s = math.copysign(1, at[1])
    pipe([foot, (foot[0] - .005, foot[1] + .02 * s, foot[2] + .10), (at[0], at[1] - .03 * s, at[2])], .0055, K.black_plastic(), parent=parent)
    pillow(.045, w, h, at, m or K.black_plastic(), 3.2, (0, .12, -.15 * s), parent)
    K.rbox(w * .88, h * .84, .003, h * .34, (at[0] - .0215, at[1], at[2] + .002), mirror_metal(), .001, (PI / 2, .0, -PI / 2 - .15 * s), parent)


# ------------------------------------------------------------------ motorcycle
def bike_model(paint, accent):
    blk, alu_, steel, chrome = soft_black(), cast(), K.steel(), K.chrome()
    satin = K.mat("satinblack", (0.020, 0.021, 0.024), 0.3, 0.36, coat=.3, wear=.05)
    grey = cast("engine", (0.130, 0.133, 0.142), .42)
    FX, RX, FR, RR = .665, -.655, .298, .305
    RW = -.012
    # wheels
    f = spoke_wheel(FR, .222, .088, disc=(-1, .122)); f.location = (FX, 0, FR)
    r = spoke_wheel(RR, .222, .108); r.location = (RX, 0, RR)
    K.lathe([(0, -.075), (.062, -.075), (.070, -.066), (.072, -.02), (0, -.02)], (RX, 0, RR), satin, rot=(PI / 2, 0, 0)); cyl(.066, .02, (RX, -.055, RR), satin, "Y", .004)
    # fork
    top, bot = Vector((.392, 0, .955)), Vector((FX - .012, 0, FR + .015)); d = (top - bot).normalized()
    for y in (-.092, .092):
        o = Vector((0, y, 0))
        pipe([tuple(bot + o - d * .03), tuple(bot + o + d * .30)], .0265, satin, smooth_path=False)
        pipe([tuple(bot + o + d * .30), tuple(bot + o + d * .325)], .029, blk, smooth_path=False)
        pipe([tuple(bot + o + d * .30), tuple(top + o)], .0165, chrome, smooth_path=False)
        cyl(.020, .05, tuple(bot + o), satin, "Y", .005)
    for t in (.50, .665):
        q = bot + d * t; K.box(.075, .235, .035, tuple(q), satin, .012, rot=(0, math.atan2(d.x, d.z), 0))
    # calliper
    K.box(.050, .045, .095, (FX - .105, -.070, FR + .070), satin, .014, rot=(0, .85, 0)); K.box(.030, .05, .05, (FX - .105, -.074, FR + .070), K.paint("cal", (.35, .02, .015)), .01, rot=(0, .85, 0))
    pipe([(FX - .10, -.09, FR + .10), (FX - .16, -.115, FR + .28), (.42, -.12, .78), (.38, -.20, 1.00)], .0045, blk)
    mudguard((FX, FR), FR + .030, .118, 18, 162, paint, drop=.30, taper=.25)
    for y in (-.066, .066):
        K.extrude(rounded([(FX - .075, FR + .30), (FX + .02, FR + .31), (FX - .02, FR + .17), (FX - .055, FR + .17)], .02), .004, blk, .001, (0, y, 0), (PI / 2, 0, 0))
    # frame
    fr = K.mat("frame", (0.016, 0.017, 0.019), .2, .34, coat=.5)
    pipe([(.425, 0, .90), (.385, 0, .79)], .034, fr, smooth_path=False)
    pipe([(.39, 0, .82), (.28, 0, .55), (.235, 0, .34)], .021, fr)
    pipe([(.39, 0, .84), (.10, 0, .74), (-.18, 0, .66), (-.25, 0, .46), (-.24, 0, .33)], .020, fr)
    for y in (-.10, .10):
        pipe([(-.16, y * .8, .70), (-.40, y, .725), (-.80, y * .85, .80)], .014, fr)
        pipe([(-.24, y * .8, .47), (-.55, y, .73)], .012, fr)
        K.box(.44, .028, .048, (-.455, y * 1.02, .325), fr, .010, rot=(0, .06, 0))                     # swing arm
        # shock absorber with spring
        a, b = Vector((-.585, y * 1.28, .345)), Vector((-.485, y * 1.28, .690)); e = (b - a).normalized()
        pipe([tuple(a), tuple(b)], .009, chrome, smooth_path=False); pipe([tuple(a + e * .02), tuple(a + e * .15)], .0185, fr, smooth_path=False); pipe([tuple(b - e * .10), tuple(b)], .0205, fr, smooth_path=False)
        h = helix(.0265, .0265, 9.5, .0050, K.paint("spring", (.42, .012, .012)), per=20); h.matrix_basis = Matrix.Translation(a + e * .06) @ e.to_track_quat("Z", "Y").to_matrix().to_4x4()
        for q in (a, b):
            cyl(.017, .03, tuple(q), fr, "Y", .003, 32)
        blk_ = y / abs(y)
        # rider and passenger foot rests
        pipe([(-.13, .11 * blk_, .315), (-.13, .245 * blk_, .318)], .0135, K.rubber(), smooth_path=False); K.box(.05, .02, .05, (-.13, .115 * blk_, .32), fr, .008)
        pipe([(-.26, .10 * blk_, .47), (-.40, .125 * blk_, .435)], .010, fr, smooth_path=False); pipe([(-.40, .12 * blk_, .435), (-.40, .215 * blk_, .437)], .011, K.rubber(), smooth_path=False)
    # engine: crankcase, covers, finned cylinder and head
    hullx([(-.215, .40, .070, .060, 3), (-.18, .40, .100, .095, 3.5), (-.06, .39, .115, .110, 4), (.08, .37, .115, .115, 4), (.185, .355, .095, .090, 3.5), (.225, .345, .060, .050, 3)], grey, y0=0)
    for y, s in ((-.112, -1), (.112, 1)):
        o = K.lathe([(0, .042), (.040, .041), (.050, .034), (.078, .032), (.092, .020), (.097, 0), (.097, -.03), (0, -.03)], (-.065 if s < 0 else .10, y, .385 if s < 0 else .36), alu_, rot=(PI / 2 * -s, 0, 0), smooth=40)
        for k in range(7):
            a = TAU * k / 7 + .2; c0 = o.location
            cyl(.0065, .012, (c0.x + .088 * math.cos(a), y + s * .026, c0.z + .088 * math.sin(a)), steel, "Y", .001, 6)
    K.lathe([(0, .030), (.034, .029), (.046, .020), (.050, 0), (.050, -.03), (0, -.03)], (.115, -.110, .345), alu_, rot=(PI / 2, 0, 0), smooth=40)
    K.extrude(rounded([(-.17, .44), (.17, .42), (.185, .30), (-.03, .275), (-.16, .315)], .05), .06, grey, .015, (0, -.085, 0), (PI / 2, 0, 0))
    M = Matrix.Translation((.125, 0, .470)) @ Matrix.Rotation(.26, 4, "Y")
    fins(9, .170, .185, .0165, .0065, .030, grey, M); fins(5, .185, .200, .0175, .0070, .035, grey, M @ Matrix.Translation((0, 0, .150)))
    with Made() as p:
        K.box(.115, .125, .24, (0, 0, .10), grey, .02); K.rbox(.150, .150, .045, .03, (0, 0, .245), grey, .012)
        for x, y in ((-.05, -.05), (.05, -.05), (.05, .05), (-.05, .05)):
            K.bolt((x, y, .272), .008, "Z")
        pipe([(.02, -.095, .185), (.02, -.115, .20)], .010, K.white_plastic(), smooth_path=False)
        pipe([(.02, -.113, .198), (.02, -.135, .205), (-.01, -.12, .27), (-.06, -.05, .31)], .0055, K.rubber())
    for o in p.objs:
        o.matrix_basis = M @ o.matrix_basis
    pipe([(.03, 0, .62), (-.04, 0, .615), (-.12, 0, .60)], .030, K.rubber()); cyl(.036, .075, (-.045, 0, .612), alu_, "X", .008); cyl(.024, .055, (-.045, 0, .575), alu_, "Z", .008)
    K.box(.17, .15, .15, (-.17, 0, .585), blk, .03)
    # exhaust: header bends from the head down and back, silencer on the right
    ex = K.mat("exhaust", (0.42, 0.41, 0.40), 1, .20, wear=.07)
    pipe([(.225, -.02, .590), (.300, -.035, .560), (.318, -.055, .440), (.262, -.085, .290), (.12, -.120, .222), (-.06, -.150, .222), (-.24, -.168, .255)], .0195, ex)
    cyl(.030, .014, (.235, -.02, .588), steel, "X", .003, rot=(0, PI / 2 + .3, 0))
    a, b = Vector((-.235, -.170, .252)), Vector((-.86, -.182, .405)); e = (b - a).normalized(); L = (b - a).length
    mf = K.lathe([(.0, 0), (.021, 0), (.028, .02), (.046, .10), (.056, .17), (.058, .25), (.058, L - .05), (.050, L - .015), (.036, L), (.022, L), (.019, L - .04), (0, L - .04)], m=satin, smooth=40, seg=96)
    q = e.to_track_quat("Z", "Y").to_matrix().to_4x4(); mf.matrix_basis = Matrix.Translation(a) @ q
    c_ = Vector((0, -1, .25))
    g_ = [[tuple(a + e * (.17 + (L - .30) * i / 12) + (c_ - e * c_.dot(e)).normalized() * .0635 * math.cos(w) + e.cross((c_ - e * c_.dot(e)).normalized()) * .0635 * math.sin(w))
           for w in [math.radians(-60 + 120 * j / 14) for j in range(15)]] for i in range(13)]
    sheet(g_, .003, K.brushed(), smooth=60)
    # chain guard on the far side, brake pedal, side stand
    K.box(.42, .012, .06, (-.44, .125, .375), blk, .008, rot=(0, .06, 0))
    pipe([(-.12, -.155, .30), (.02, -.165, .285), (.075, -.165, .315)], .0075, steel); K.box(.045, .03, .012, (.082, -.17, .322), K.rubber(), .004)
    pipe([(-.17, .10, .29), (-.24, .22, .02)], .011, fr, smooth_path=False)
    # ---- painted parts: tank with shrouds, side panels, tail
    tank = hullx([(.375, .880, .020, .030, 2.4, 0), (.365, .882, .070, .068, 2.6, .05), (.315, .887, .118, .100, 2.8, .05), (.22, .893, .148, .117, 3.0, .02), (.10, .890, .152, .118, 3.0, -.05),
                  (-.02, .868, .125, .106, 2.9, -.10), (-.12, .835, .092, .080, 2.7, -.10), (-.185, .808, .070, .055, 2.4, 0), (-.20, .80, .02, .03, 2.2)], paint, 56, 7)
    tk = Skin(tank)
    K.lathe([(0, .014), (.024, .014), (.034, .010), (.040, .002), (.040, -.01)][::-1], tuple(tk.hit((.16, 0, 2), (0, 0, -1))[0]), chrome, smooth=50)
    for s in (-1, 1):
        dd, ee = (0, -s, 0), (0, 2 * s, 0)
        fl = lambda q: [(-p[0] * s, *p[1:]) for p in q]   # noqa: E731,B023
        # shroud: a bent wing beside the tank reaching down over the engine
        out = rounded([(.10, .872, .03), (.330, .900, .05), (.425, .800, .02), (.375, .690, .04), (.300, .640, .015), (.262, .735, .05), (.12, .800, .06)], n=6)
        vs, fs = fill(resample(out, .012, True), (), .016)
        lift_ = lambda x, z: s * (.155 + .030 * math.sin(max(0, min(1, (x - .10) / .32)) * PI * .62) - .16 * max(0, z - .845) ** 1.2 * 1.6 - .10 * max(0, .74 - z))   # noqa: E731,B023
        sh = K.mesh_obj("shroud", [(x, lift_(x, z), z) for x, z in vs], [tuple(int(i) for i in f) for f in fs], paint, 60)
        so = sh.modifiers.new("s", "SOLIDIFY"); so.thickness = .010; so.offset = 0; bv = sh.modifiers.new("b", "BEVEL"); bv.width = .003; bv.segments = 3; bv.limit_method = "ANGLE"
        shk = Skin(sh)
        shk.patch(fl(rounded([(.315, .800, .008), (.392, .795, .008), (.352, .705, .006), (.305, .672, .006), (.290, .740, .01)], n=4)), dd, ee, .0007, blk, .012)
        shk.patch(fl(rounded([(.120, .845, .002), (.330, .862, .01), (.385, .815, .004), (.325, .845, .01), (.130, .832, .002)], n=4)), dd, ee, .0007, accent, .012)
        tk.patch(fl(rounded([(.20, .945, .02), (.02, .915, .02), (-.13, .848, .004), (.02, .893, .02), (.20, .925, .02)], n=5)), dd, ee, .0007, accent, .015)
        # rubber knee pad line
        # side panel under the seat
        pts = rounded([(-.055, .742, .03), (-.31, .755, .03), (-.40, .735, .02), (-.285, .585, .03), (-.205, .515, .02), (-.150, .530, .03)], n=6)
        vs, fs = fill(resample(pts, .012, True), (), .018)
        sp = K.mesh_obj("sidepanel", [(x, s * (.112 + .022 * math.cos(max(-1, min(1, (z - .67) / .13)) * PI / 2) * .8), z) for x, z in vs], [tuple(int(i) for i in f) for f in fs], paint, 60)
        so = sp.modifiers.new("s", "SOLIDIFY"); so.thickness = .012; so.offset = 0; bv = sp.modifiers.new("b", "BEVEL"); bv.width = .004; bv.segments = 3; bv.limit_method = "ANGLE"
        spk = Skin(sp)
        spk.patch(fl(rounded([(-.11, .715, .005), (-.345, .722, .005), (-.330, .700, .005), (-.115, .695, .005)], n=3)), dd, ee, .0008, accent, .02)
        t_ = K.text("150", .050, .0015, K.mat("lettersilver", (.70, .71, .73), .9, .25), font="black")
        for v in t_.data.vertices:
            v.co.x += v.co.y * .28 + (-.215) * -s * 1.0; v.co.y += .640
        spk.wrap(t_, dd, ee, .001)
    # tail cowl
    for s in (-1, 1):
        g_ = []
        for i in range(25):
            u = i / 24; x = -.33 - .52 * u; zb = .735 + .085 * u ** 1.3; h = .085 * (1 - u * .60) * (0.35 + .65 * min(1, u * 5)); w = .118 * (1 - .42 * u ** 1.6)
            g_.append([(x - .02 * math.sin(v * PI) * u, s * (w + .012 * math.sin(v * PI)), zb + h * v) for v in [j / 8 for j in range(9)]])
        o = sheet(g_, .010, paint, bevel=.003, offset=0)
        ok = Skin(o); ok.patch([(-p[0] * s, *p[1:]) for p in rounded([(-.40, .800, .005), (-.70, .832, .004), (-.78, .850, .003), (-.70, .845, .004), (-.40, .815, .005)], n=3)], (0, -s, 0), (0, 2 * s, 0), .0008, accent, .02)
    K.box(.44, .17, .05, (-.60, 0, .800), blk, .02, rot=(0, .13, 0))
    # seat: stepped, with stitched line
    seat_m = K.mat("seatvinyl", (0.022, 0.022, 0.024), 0, .55, bump=(500, .15), wear=.05)
    st = hullx([(-.075, .838, .035, .022, 2.4), (-.10, .842, .068, .036, 2.8), (-.18, .838, .100, .044, 3), (-.30, .830, .128, .045, 3.2), (-.40, .836, .132, .046, 3.2), (-.455, .862, .120, .054, 3.2),
                (-.50, .880, .108, .055, 3.2), (-.64, .894, .098, .047, 3), (-.77, .908, .080, .038, 2.8), (-.825, .912, .040, .020, 2.4)], seat_m, 48, 6)
    sk = Skin(st)
    for s in (-1, 1):
        sk.seam([(x * -s, z) for x, z in ((-.12, .848), (-.30, .845), (-.42, .853), (-.50, .888), (-.77, .915))], (0, -s, 0), (0, 2 * s, 0), .0022, K.mat("piping", (.10, .10, .105), 0, .6), step=.02)
    # grab rail, tail lamp, rear mudguard, plate, indicators
    pipe([(-.52, -.118, .835), (-.68, -.122, .875), (-.83, -.100, .915), (-.885, -.05, .925), (-.89, 0, .926), (-.885, .05, .925), (-.83, .100, .915), (-.68, .122, .875), (-.52, .118, .835)], .0125, satin)
    pillow(.085, .115, .055, (-.862, 0, .862), K.mat("tail", (0.30, 0.004, 0.006), 0, 0.12, coat=1, coat_rough=0.02), 3.2, (0, .15, 0))
    mudguard((RX, RR), RR + .072, .150, 88, 172, blk, drop=.22)
    pipe([(-.80, 0, .80), (-.93, 0, .67), (-1.0, 0, .53)], .016, blk); sheet([[(-.78 - .235 * u - .02 * abs(v) ** 2, .075 * v, .80 - .30 * u ** 1.15) for v in [j / 6 for j in range(-6, 7)]] for u in [i / 16 for i in range(17)]], .006, blk)
    plate_text("TN 00 CK 1507", .20, .085, (-1.012, 0, .535), (1, 0, 0))
    for s in (-1, 1):
        pipe([(-.86, .05 * s, .80), (-.875, .135 * s, .80)], .008, blk, smooth_path=False); blinker((-.895, .150 * s, .80), (1, 0, 0), .024)
        pipe([(.465, .06 * s, .825), (.465, .165 * s, .825)], .008, blk, smooth_path=False); blinker((.490, .180 * s, .825), (-1, 0, 0), .024)
    # ---- front: headlamp cowl, cluster, bars
    cowl = cage([[[(.430, 0, .735), (.420, .055, .738), (.385, .092, .752)], [(.548, 0, .772), (.530, .066, .776), (.440, .112, .795)], [(.582, 0, .852), (.562, .082, .855), (.450, .128, .868)],
                  [(.560, 0, .938), (.536, .078, .938), (.440, .122, .940)], [(.500, 0, 1.010), (.480, .060, 1.006), (.410, .096, 1.000)], [(.445, 0, 1.055), (.430, .045, 1.050), (.385, .072, 1.040)]]],
                [([(.548, 0, .772), (.530, .066, .776), (.440, .112, .795)], .4), ([(.560, 0, .938), (.536, .078, .938), (.440, .122, .940)], .5)], 4, paint)
    ck = Skin(cowl); so = cowl.modifiers.new("s", "SOLIDIFY"); so.thickness = .006; so.offset = -1
    hl = rounded([(-.072, .925, .02), (.072, .925, .02), (.082, .868, .03), (.045, .795, .03), (-.045, .795, .03), (-.082, .868, .03)], n=6)
    ck.patch(hl, FRONT_D, (2, 0, 0), .0012, K.mat("pocket", (0.010, 0.010, 0.012), 0, 0.5), .012)
    ck.patch(grow(hl, -.006), FRONT_D, (2, 0, 0), .0022, mirror_metal(), .012); ck.patch(hl, FRONT_D, (2, 0, 0), .016, pane("lampcover", (0.93, 0.95, 0.96)), .012); ck.seam(hl, FRONT_D, (2, 0, 0), .005, satin, True, .01, .010)
    q, n = ck.hit((2, 0, .868), FRONT_D); K.sphere(.030, tuple(q), K.glow("bikebeam", (1, .95, .86), 5), (.35, 1, .8), seg=32)
    P, _ = ck.lay(resample([(-.055, .812), (0, .806), (.055, .812)], .01), FRONT_D, (2, 0, 0), .008); pipe([tuple(q) for q in P], .004, K.glow("drl", (.90, .95, 1.0), 7), smooth_path=False)
    ck.patch(rounded([(-.045, .952, .01), (.045, .952, .01), (.034, 1.035, .02), (-.034, 1.035, .02)], n=5), FRONT_D, (2, 0, 0), .0025, K.black_glass(), .012)
    K.box(.075, .17, .05, (.405, 0, 1.005), blk, .02, rot=(0, .45, 0)); K.box(.045, .14, .004, (.392, 0, 1.032), K.black_glass(), .002, rot=(0, .45, 0))
    pipe([(.265, -.345, 1.030), (.335, -.235, 1.045), (.375, -.13, 1.000), (.385, -.05, .985), (.385, .05, .985), (.375, .13, 1.000), (.335, .235, 1.045), (.265, .345, 1.030)], .011, satin)
    for s in (-1, 1):
        a, b = Vector((.330, .243 * s, 1.0445)), Vector((.262, .350 * s, 1.0295)); e = (b - a).normalized()
        pipe([tuple(a), tuple(b + e * .012)], .0165, K.rubber(), smooth_path=False); pipe([tuple(b + e * .012), tuple(b + e * .028)], .0175, satin, smooth_path=False)
        for i in range(8):
            q = a + e * (.012 + i * .0145); o = K.torus(.0165, .0022, tuple(q), K.rubber(), seg=24); o.rotation_euler = e.to_track_quat("Z", "Y").to_euler()
        K.box(.030, .045, .036, tuple(a - e * .025), blk, .010, rot=(0, 0, .55 * s))
        pipe([tuple(a + Vector((.018, -.012 * s, 0))), tuple(a + Vector((.062, .02 * s, -.004))), tuple(b + Vector((.055, .0, -.012)))], .0055, alu())
        mirror_stalk(tuple(a - e * .02 + Vector((0, 0, .014))), (.300, .300 * s, 1.205), blk)
    cyl(.024, .035, (.372, -.165, 1.052), blk, "Z", .006)
    # horn, plug lead, small engine pipes
    K.lathe([(0, .012), (.012, .010), (.034, .004), (.040, 0), (.040, -.012), (0, -.02)], (.400, -.02, .640), satin, rot=(0, PI / 2, 0), smooth=50)
    pipe([(.20, -.10, .43), (.24, -.13, .50), (.19, -.11, .58)], .006, blk)
    return f, r


@prop("bike", swing=18, yaw=-24, tags="Indian 150cc commuter motorcycle", cam=dict(height=1.7))
@metres(1.0)
def bike():
    car_lights(.8)
    bike_model(car_paint("bikeblue", (0.010, 0.050, 0.30)), K.mat("decal", (.66, .67, .69), .7, .28, coat=1))


def cast(name="castfine", rgb=(0.40, 0.41, 0.43), rough=0.40, scale=700, power=0.10):
    """Cast aluminium with a fine grain, for things written in metres."""
    if name not in K.MATS:
        g = Nodes("n_" + name); tc = g("TexCoord"); t = g("TexNoise", Scale=scale, Detail=3); g.put(t.inputs["Vector"], tc.outputs["Object"])
        bp = g("Bump", Strength=power, Distance=.0008); g.put(bp.inputs["Height"], t.outputs["Fac"])
        t2 = g("TexNoise", Scale=14, Detail=6); g.put(t2.inputs["Vector"], tc.outputs["Object"])
        K.MATS[name] = g.shade(Base_Color=rgb, Metallic=1.0, Roughness=g.ramp(t2.outputs["Fac"], (.3, rough - .08), (.7, rough + .10)), Normal=bp.outputs[0])
    return K.MATS[name]


# ------------------------------------------------------------------ rocket
def hull_white(name, rgb=(.74, .745, .75), rough=.30, streak=.16, rows=0.0, cols=0, dirt=(.42, .40, .37), zdirt=None, scale=1.0, line=.018):
    """White painted hull of a rocket or aircraft: faint streaks along z, thin panel joints every rows metres and cols around."""
    if name in K.MATS:
        return K.MATS[name]
    g = Nodes("n_" + name); tc = g("TexCoord"); mp = g("Mapping"); g.put(mp.inputs[0], tc.outputs["Object"]); g.put(mp.inputs["Scale"], (2.2 * scale, 2.2 * scale, .10 * scale))
    t = g("TexNoise", Scale=1.0, Detail=7, Roughness=.65); g.put(t.inputs["Vector"], mp.outputs[0])
    t2 = g("TexNoise", Scale=.55 * scale, Detail=6); g.put(t2.inputs["Vector"], tc.outputs["Object"])
    s = g.math("MULTIPLY", g.ramp(t.outputs["Fac"], (.45, 0.0), (.80, 1.0)), streak * 2)
    s = g.math("ADD", s, g.math("MULTIPLY", g.ramp(t2.outputs["Fac"], (.45, 0.0), (.75, 1.0)), streak * .6))
    xyz = g("SeparateXYZ", {0: tc.outputs["Object"]})
    if zdirt:       # sooty towards one end
        s = g.math("ADD", s, g.math("MULTIPLY", g("MapRange", {0: xyz.outputs[2], 1: zdirt[0], 2: zdirt[1], 3: zdirt[2], 4: 0.0}).outputs[0], g.math("ADD", t.outputs["Fac"], .3)))
    col = g.mix(s, rgb, dirt)
    if rows or cols:
        joint = 0.0
        if rows:
            fz = g.math("PINGPONG", xyz.outputs[2], rows / 2); joint = g.math("LESS_THAN", fz, line)
        if cols:
            a = g.math("ARCTAN2", xyz.outputs[1], xyz.outputs[0]); fa = g.math("PINGPONG", g.math("ADD", a, 10), math.pi / cols)
            rad = g.math("SQRT", g.math("ADD", g.math("POWER", xyz.outputs[0], 2.0), g.math("POWER", xyz.outputs[1], 2.0)))
            j2 = g.math("LESS_THAN", g.math("MULTIPLY", fa, rad), line * .8); joint = g.math("MAXIMUM", joint, j2) if rows else j2
        col = g.mix(g.math("MULTIPLY", joint, .55), col, (.10, .10, .105))
    K.MATS[name] = g.shade(Base_Color=col, Roughness=g.ramp(t2.outputs["Fac"], (.3, rough - .06), (.7, rough + .10)), Coat_Weight=.35, Coat_Roughness=.12)
    return K.MATS[name]


def nozzle(r0, r1, h, at, m=None, parent=None, inside=None, rings=6):
    """Rocket engine bell hanging down from the point at; r0 = throat, r1 = mouth."""
    m = m or K.mat("bell", (.20, .185, .175), 1, .36, wear=.10); inside = inside or K.mat("bellin", (.045, .040, .038), .6, .55)
    pr = [(r0 + (r1 - r0) * (1 - (1 - u) ** 1.9), -h * u) for u in [i / 16 for i in range(17)]]
    K.lathe([(r0 * 1.5, h * .28), (r0 * 1.55, h * .10), (r0 * 1.15, .03 * h)] + pr + [(r1 * 1.02, -h), (r1 * .985, -h * .995)], at, m, parent=parent, smooth=60)
    K.lathe([(r * .965, z - .0005) for r, z in pr[::-1]] + [(0, 0)], at, inside, parent=parent, smooth=60)
    for k in range(rings):
        r, z = pr[3 + int(k * 13 / rings)]; K.torus(r * 1.012, r1 * .012, (at[0], at[1], at[2] + z), m, parent=parent, seg=96)


def lay_text(sk, s, size, d, eye, at, m, off=.02, rot=0.0, depth=.012, font="black", squash=1.0):
    """Painted letters lying on a body; at = (right, up) as seen looking along d."""
    t = K.text(s, size, depth, m, font=font); c_, q = math.cos(rot), math.sin(rot)
    bm = bmesh.new(); bm.from_mesh(t.data); bmesh.ops.triangulate(bm, faces=bm.faces)
    for _ in range(4):
        long_ = [e for e in bm.edges if e.calc_length() > size * .16]
        if not long_:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_, cuts=1, use_grid_fill=False); bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(t.data); bm.free()
    for v in t.data.vertices:
        x, y = v.co.x * squash, v.co.y; v.co.x, v.co.y = at[0] + x * c_ - y * q, at[1] + x * q + y * c_
    return sk.wrap(t, d, eye, off)


def tricolour(sk, d, eye, x, y, w, off):
    h = w / 1.5
    for i, c_ in enumerate(((.80, .20, .02), (.80, .80, .79), (.02, .22, .03))):
        z = y + h / 2 - (i + .5) * h / 3
        sk.patch([(x - w / 2, z - h / 6), (x + w / 2, z - h / 6), (x + w / 2, z + h / 6), (x - w / 2, z + h / 6)], d, eye, off, K.mat("flag%d" % i, c_, 0, .4, coat=.4), w / 12)
    sk.seam(circle(h * .13, 24, x, y), d, eye, h * .018, K.mat("chakra", (.01, .02, .25), 0, .4), True, h * .04, off)


@prop("rocket", swing=20, yaw=16, tags="orbital launch vehicle with two strap-on boosters", cam=dict(dist=9.0, height=1.0, look=(0, 0, 1.0)), fit=0.92)
@metres(0.046)
def rocket():
    white = hull_white("rocketwhite", rows=2.6, cols=6, zdirt=(3.0, 9.0, .5)); wb = hull_white("boosterwhite", rows=0, cols=0, zdirt=(3.0, 12.0, .7))
    blk = K.mat("rocketblack", (.016, .017, .019), .1, .34, coat=.5, wear=.08); metal = K.mat("tankmetal", (.38, .385, .39), 1, .36, wear=.10)
    dark = K.mat("skirt", (.05, .05, .053), .5, .45, wear=.1); red = K.mat("rocketred", (.42, .018, .012), 0, .32, coat=.6)
    studio_light("stripR", (5.0, -3.0, 1.6), (0, 0, 1), .7, 5.0, 70, (.90, .95, 1.0))
    # ---- core
    c1 = K.lathe([(1.90, 3.3), (2.0, 3.45), (2.0, 6.0), (2.0, 24.0)], m=white, smooth=30, seg=160)
    K.lathe([(0, 3.4), (1.9, 3.3)], m=dark)
    K.lathe([(2.0, 24.0), (2.03, 24.02), (2.03, 24.30), (2.0, 24.32), (2.0, 27.7), (2.03, 27.72), (2.03, 27.95), (2.0, 27.97)], m=blk, smooth=30, seg=160)
    K.lathe([(2.0, 27.97), (2.0, 31.4)], m=white, smooth=30, seg=160)
    fair = K.lathe([(2.0, 31.4), (2.02, 31.45), (2.5, 32.9), (2.52, 32.95), (2.52, 38.0)] + K.smooth_profile([(2.52, 38.0), (2.36, 39.6), (2.0, 41.1), (1.45, 42.4), (.85, 43.25), (.40, 43.62)], 8)[1:] + [(.22, 43.74), (0, 43.80)], m=hull_white("fairing", rows=0, cols=0, streak=.10), smooth=40, seg=160)
    for y in (0,):
        for s in (-1, 1):       # split line of the fairing halves
            P = [(s * (r + .004), 0, z) for r, z in K.smooth_profile([(2.52, 33), (2.52, 38.0), (2.36, 39.6), (2.0, 41.1), (1.45, 42.4), (.85, 43.25), (.25, 43.72)], 5)]
            pipe(P, .022, dark, smooth_path=False)
    for z, r in ((31.42, 2.03), (32.93, 2.535), (36.6, 2.525), (38.0, 2.525), (3.6, 2.02), (5.0, 2.015), (15.2, 2.015), (23.2, 2.015), (29.7, 2.015)):
        K.torus(r, .030, (0, 0, z), dark if z in (31.42, 36.6) else metal, seg=160)
    # riveted stringers on the interstage
    st = K.box(.07, .05, 3.2, (0, 0, 26.0), blk, .01); K.ring(st, 40, 2.02, "Z")
    # cable ducts, vents, thruster pods, umbilical plates
    for a in (-112, 40):
        a = math.radians(a); K.box(.16, .30, 19.0, (2.06 * math.cos(a), 2.06 * math.sin(a), 13.8), wb, .05, rot=(0, 0, a))
        K.box(.12, .22, 3.0, (2.05 * math.cos(a), 2.05 * math.sin(a), 29.6), wb, .04, rot=(0, 0, a))
    for a in (-60, -150, 100):
        a = math.radians(a); K.box(.22, .7, .9, (2.06 * math.cos(a), 2.06 * math.sin(a), 28.7), dark, .06, rot=(0, 0, a))
        for k in range(2):
            cyl(.09, .22, (2.22 * math.cos(a), 2.22 * math.sin(a), 28.5 + k * .4), metal, "Z", .01, 24, r2=.05, rot=(0, PI / 2, a))
    sk = Skin(c1); E = (0, -9, 0)
    lay_text(sk, "VAAN  III", 1.55, SIDE_D, E, (0, 16.0), K.mat("rockettext", (.012, .03, .16), 0, .35), .012, -PI / 2)
    tricolour(sk, SIDE_D, E, 0, 22.0, 1.9, .012)
    fs_ = Skin(fair); lay_text(fs_, "SATELLITE", .52, SIDE_D, E, (0, 35.4), K.mat("rockettext", (.012, .03, .16), 0, .35), .012); tricolour(fs_, SIDE_D, E, 0, 37.1, 1.5, .012)
    for x in (-.62, .62):
        nozzle(.26, .72, 1.75, (x, 0, 2.95))
    # ---- boosters
    with Made() as p:
        pr = [(1.28, 2.55), (1.72, 2.60), (1.86, 2.75), (1.86, 3.2), (1.62, 4.9), (1.60, 5.0), (1.60, 23.2)] + K.smooth_profile([(1.60, 23.2), (1.50, 24.3), (1.20, 25.7), (.72, 26.9), (.34, 27.5)], 7)[1:] + [(.18, 27.66), (0, 27.7)]
        b = K.lathe(pr, m=wb, smooth=36, seg=128); K.lathe([(0, 2.7), (1.28, 2.55)], m=dark)
        for z in (5.0, 5.35, 11.0, 11.35, 17.0, 17.35, 22.4, 23.2):
            K.torus(1.605, .040, (0, 0, z), metal, seg=128)
        K.lathe([(1.612, 7.4), (1.612, 8.6)], m=blk, seg=128); K.lathe([(1.612, 19.2), (1.612, 20.4)], m=blk, seg=128)
        K.lathe([(1.612, 20.45), (1.612, 20.75)], m=red, seg=128)
        K.box(.14, .26, 18.6, (-.6, -1.53, 13.8), wb, .04, rot=(0, 0, PI / 2 - .38)); nozzle(.55, 1.12, 2.0, (0, 0, 2.55))
        for a in (0, 90, 180, 270):
            a = math.radians(a + 45)
            w = plate([(1.60, 3.0), (2.95, 2.65), (2.95, 3.65), (1.60, 6.3)], (), .10, m=wb, bevel=.02, rot=(PI / 2, 0, 0), step=.4); w.matrix_basis = Matrix.Rotation(a, 4, "Z") @ w.matrix_basis
        for k in range(4):      # small separation motors
            a = math.radians(200 + k * 30); cyl(.10, .5, (1.50 * math.cos(a), 1.50 * math.sin(a), 24.3), dark, "Z", .02, 24, r2=.07)
    booster = baked(p.objs, "booster")
    X = 2.0 + 1.60 + .28
    c2 = booster.copy(); K.link(c2); c2.location = (X, 0, 0); booster.location = (-X, 0, 0)
    c2.matrix_basis = Matrix.Translation((X, 0, 0)) @ Matrix.Rotation(PI * 0, 4, "Z")
    for s in (-1, 1):
        bars([((s * 1.9, y, z0), (s * (X - 1.5), y * .5, z1), .16) for y in (-.7, .7) for z0, z1 in ((22.8, 22.8), (5.2, 5.2), (6.3, 5.3))], metal, 10)
        K.box(.55, .5, .5, (s * 2.15, 0, 22.8), metal, .08); K.box(.55, .5, .5, (s * 2.15, 0, 5.2), metal, .08)
    # ---- launch table
    conc = K.mat("pad", (.20, .205, .21), .2, .62, bump=(3, .15), wear=.1); steel_ = K.mat("padsteel", (.24, .25, .27), .7, .45, wear=.1); yel = K.mat("padyellow", (.55, .34, .02), 0, .45)
    hole = [K.rrect_pts(9.9, 3.4, .4)]
    K.extrude(K.rrect_pts(14.4, 9.0, .3), .7, steel_, .05, (0, 0, .15), holes=hole)
    K.extrude(K.rrect_pts(15.2, 9.8, .3), .5, conc, .05, (0, 0, -.95), holes=hole)
    bars([((x, y, -.8), (x + dx, y, -.1), .14) for y in (-4.2, 4.2) for x in np.arange(-7, 7, 1.4) for dx in (0, 1.4)] + [((x, y, -.8), (x, y + dy, -.1), .14) for x in (-6.9, 6.9) for y in np.arange(-4.2, 4.1, 1.4) for dy in (0, 1.4)], steel_, 4)
    rail = [((x, -4.35, .5), (x, -4.35, 1.5), .06) for x in np.arange(-7, 7.1, 1.0)] + [((s * 7.05, y, .5), (s * 7.05, y, 1.5), .06) for s in (-1, 1) for y in np.arange(-4.35, 4.4, .97)]
    rail += [((-7.05, -4.35, z), (7.05, -4.35, z), .06) for z in (1.0, 1.5)] + [((s * 7.05, -4.35, z), (s * 7.05, 4.35, z), .06) for s in (-1, 1) for z in (1.0, 1.5)]
    bars(rail, yel, 6)
    for x, y in [(s * X + dx, dy) for s in (-1, 1) for dx, dy in ((0, 1.95), (0, -1.95))]:
        K.box(.55, .7, 1.9, (x, y * 1.02, 1.45), steel_, .08); K.box(.8, .5, .35, (x, y * .92, 2.5), dark, .06)


# ------------------------------------------------------------------ airliner
def wing(root, tip, m, n=28, thick=(.13, .10), steps=8, parent=None, curve=None, smooth=60):
    """Wing between two chords ((x front, y, z, chord), ...) with a real aerofoil; more stations allowed."""
    st = [root, tip] if not isinstance(root[0], tuple) else list(root)
    S = []
    for j, (x, y, z, c_) in enumerate(st):
        t = thick[0] + (thick[1] - thick[0]) * j / (len(st) - 1); P = []
        for k in range(n):
            a = TAU * k / n; u = .5 * (1 + math.cos(a)); yt = 5 * t * (.2969 * math.sqrt(u) - .126 * u - .3516 * u * u + .2843 * u ** 3 - .1030 * u ** 4) + .0012
            cam = .018 * math.sin(PI * u ** .8)
            P.append((x - c_ * u, y, z + c_ * (cam + math.copysign(yt, math.sin(a) if abs(math.sin(a)) > 1e-9 else 1))))
        S.append(P)
    return K.loft(S, m, True, parent, smooth)


def wing_skin():
    """Grey painted wing: slightly different panels, rivet rows, dark streaks running backwards (x)."""
    if "wingskin" in K.MATS:
        return K.MATS["wingskin"]
    g = Nodes("n_wingskin"); co = g("TexCoord").outputs["Object"]; xyz = g("SeparateXYZ", {0: co})
    px, py = g.math("FLOOR", g.math("DIVIDE", xyz.outputs[0], 1.15)), g.math("FLOOR", g.math("DIVIDE", xyz.outputs[1], 1.7))
    wn = g("TexWhiteNoise"); g.put(wn.inputs["Vector"], g("CombineXYZ", {0: px, 1: py}))
    t = g("TexNoise", Scale=1.0, Detail=8, Roughness=.68); mp = g("Mapping"); g.put(mp.inputs[0], co); g.put(mp.inputs["Scale"], (.28, 2.6, 1)); g.put(t.inputs["Vector"], mp.outputs[0])
    col = g.mix(wn.outputs["Value"], (.40, .415, .435), (.50, .51, .525)); col = g.mix(g.math("MULTIPLY", g.ramp(t.outputs["Fac"], (.44, 0.0), (.74, 1.0)), .45), col, (.17, .165, .16))
    j1 = g.math("LESS_THAN", g.math("PINGPONG", xyz.outputs[1], .85), .012); col = g.mix(g.math("MULTIPLY", j1, .45), col, (.12, .12, .13))
    K.MATS["wingskin"] = g.shade(Base_Color=col, Metallic=.35, Roughness=g.math("ADD", .38, g.math("MULTIPLY", wn.outputs["Value"], .10)), Coat_Weight=.1, Coat_Roughness=.3)
    return K.MATS["wingskin"]


def many(outlines):
    """One flat object holding many small filled outlines (cabin windows), to be laid on a body with Skin.wrap."""
    V, F = [], []
    for o in outlines:
        i = len(V); V += [(p[0], p[1], 0) for p in o]; F.append(tuple(range(i, i + len(o))))
    return K.mesh_obj("many", V, F, None, 0)


@prop("plane", swing=16, yaw=-56, ground=False, tags="airliner in flight", cam=dict(dist=9.0, height=4.2, look=(0, 0, 1.0)), fit=0.98)
@metres(0.055, 1.0)
def plane():
    white = K.mat("airwhite", (.72, .73, .74), 0, .40, coat=.2, coat_rough=.2); grey = wing_skin(); lead = K.mat("leading", (.62, .63, .65), 1, .16)
    blue = K.mat("airblue", (.008, .045, .24), .1, .38, coat=.35, coat_rough=.15); gold = K.mat("airorange", (.72, .20, .015), .1, .38, coat=.3, coat_rough=.15)
    studio_light("under", (-2.0, -5.0, -3.0), (0, 0, 1), 5, 3, 90, (.80, .88, 1.0))
    L = 18.8
    g = Nodes("n_livery"); tc = g("TexCoord"); xyz = g("SeparateXYZ", {0: tc.outputs["Object"]})
    th = g.ramp(g.math("MULTIPLY", g.math("ADD", xyz.outputs[0], 20.0), 1 / 40), *[((x + 20) / 40, (z + 3) / 6) for x, z in ((-20, 2.9), (-15.2, 2.75), (-13.6, 1.9), (-11.6, .55), (-9.2, -.35), (-5.5, -.80), (3, -1.0), (19, -.92))], mode="B_SPLINE")
    dz = g.math("SUBTRACT", g.math("MULTIPLY", g.math("ADD", xyz.outputs[2], 3.0), 1 / 6), g("SeparateColor", {0: th}).outputs[0])
    col = g.mix(g.math("LESS_THAN", dz, .052), (.72, .73, .74), (.72, .20, .015)); col = g.mix(g.math("LESS_THAN", dz, .028), col, (.72, .73, .74)); col = g.mix(g.math("LESS_THAN", dz, .012), col, (.008, .045, .24))
    fz = g.math("PINGPONG", g.math("ADD", xyz.outputs[0], 40.0), 1.6); ring_ = g.math("LESS_THAN", fz, .022)                # joints between the fuselage barrels
    lap = g.math("LESS_THAN", g("Math", {0: g.math("SUBTRACT", xyz.outputs[2], 1.42)}, dict(operation="ABSOLUTE")).outputs[0], .016); col = g.mix(g.math("MULTIPLY", g.math("MAXIMUM", ring_, lap), .30), col, (.10, .11, .12))
    t = g("TexNoise", Scale=1.0, Detail=8, Roughness=.65); mp = g("Mapping"); g.put(mp.inputs[0], tc.outputs["Object"]); g.put(mp.inputs["Scale"], (.12, 1.4, 1.4)); g.put(t.inputs["Vector"], mp.outputs[0])
    col = g.mix(g.math("MULTIPLY", g.ramp(t.outputs["Fac"], (.46, 0.0), (.78, 1.0)), .22), col, (.33, .31, .28))              # airflow streaks
    liv = g.shade(Base_Color=col, Roughness=.42, Coat_Weight=.18, Coat_Roughness=.22)
    fu = hullx([(18.75, -.40, .02, .02, 2.0), (18.62, -.39, .44, .42, 2.0), (18.15, -.32, .86, .84, 2.05), (17.3, -.20, 1.24, 1.26, 2.05), (16.2, -.05, 1.60, 1.66, 2.0), (14.8, .0, 1.86, 1.94, 2.0), (13.0, 0, 1.97, 2.06, 2.0),
                (8, 0, 1.98, 2.07, 2.0), (0, 0, 1.98, 2.07, 2.0), (-6, 0, 1.98, 2.07, 2.0), (-9.0, .06, 1.94, 1.98, 2.0), (-12.0, .38, 1.62, 1.62, 2.0), (-15.0, .82, 1.06, 1.12, 2.0), (-17.4, 1.15, .52, .62, 2.0), (-18.6, 1.28, .20, .26, 2.0), (-18.75, 1.28, .12, .16, 2.0)],
               liv, 96, 8, smooth=80)
    sk = Skin(fu)
    cyl(.13, .2, (-18.78, 0, 1.28), K.mat("apu", (.05, .05, .05), .6, .5), "X", .01)
    hullx([(5.6, -1.35, .3, .2, 2.4), (4.2, -1.42, 1.75, .95, 2.6), (1.5, -1.46, 2.12, 1.05, 2.6), (-2.5, -1.46, 2.10, 1.02, 2.6), (-5.0, -1.40, 1.5, .8, 2.6), (-6.6, -1.35, .3, .2, 2.4)], liv, 48, 6, smooth=70)
    fl = lambda s, q: [(p[0] * s, *p[1:]) for p in q]   # noqa: E731
    dk = K.mat("cabinwin", (.012, .014, .020), 0, .08, coat=1)
    for s in (1, -1):
        d, e = (0, s, 0), (0, -9 * s, 0)
        # cabin windows
        xs = [x for x in np.arange(-11.6, 14.0, .533) if min(abs(x - q) for q in (14.6, 3.05, -12.2)) > .55 and min(abs(x - 1.9), abs(x - .85)) > -1]
        w = many([[(p[0] + x * s, p[1] + .42) for p in K.rrect_pts(.25, .36, .115, 5)] for x in xs]); w.data.materials.append(dk); sk.wrap(w, d, e, .012)
        w = many([[(p[0] + x * s, p[1] + .42) for p in K.rrect_pts(.33, .44, .15, 5)] for x in xs]); w.data.materials.append(K.mat("winring", (.45, .46, .48), .6, .3)); sk.wrap(w, d, e, .006)
        for x, w_, h_ in ((14.75, .82, 1.85), (-12.45, .78, 1.75)):
            sk.seam([(p[0] + x * s, p[1] + .22) for p in K.rrect_pts(w_, h_, .16, 6)], d, e, .020, K.mat("doorline", (.16, .17, .19), .3, .4), True, .1)
            o = many([[(p[0] + x * s, p[1] + .62) for p in K.rrect_pts(.16, .24, .07, 5)]]); o.data.materials.append(dk); sk.wrap(o, d, e, .012)
        for x in (1.90, .85):
            sk.seam([(p[0] + x * s, p[1] + .30) for p in K.rrect_pts(.56, 1.05, .12, 6)], d, e, .015, K.mat("doorline", (.16, .17, .19), .3, .4), True, .1)
        lay_text(sk, "VAANAM", 1.15, d, e, (9.2 * s, 1.24), blue, .022, depth=.004)
    # cockpit windows: one dark band wrapped round the nose, divided by thin posts
    up, eu = (0, 0, -1), (0, 0, 9); ck_glass = K.mat("cockpit", (.010, .013, .018), 0, .28, spec=.22); post = K.mat("cockpitpost", (.50, .51, .53), .3, .45)
    top = [(16.62, 0), (16.60, .45), (16.40, .85), (16.02, 1.16), (15.62, 1.36)]; bot = [(17.50, 0), (17.42, .46), (17.05, .94), (16.45, 1.36), (15.72, 1.66)]
    zt, zb = [1.17, 1.16, 1.12, 1.06, 1.00], [.60, .585, .56, .54, .54]
    def band(side_, i, v):                       # a point of the band: i = 0 .. 4 along it, v = 0 bottom .. 1 top
        k = min(3, int(i)); u = i - k; f = lambda q: q[k] + (q[k + 1] - q[k]) * u   # noqa: E731
        a, b = Vector((f([p[0] for p in bot]), f([p[1] for p in bot]), f(zb))), Vector((f([p[0] for p in top]), f([p[1] for p in top]), f(zt)))
        q = a.lerp(b, v); c_ = Vector((14.6, 0, .15)); d_ = q - c_; w_, n_ = sk.hit(c_ + d_ * 3, -d_); w_ = w_ + n_ * .014
        return (w_.x, w_.y * side_, w_.z)
    for s in (1, -1):
        sheet([[band(s, i / 8, .5 + (.5 if v > 0 else -.5) * min(1, abs(v)) * (1 if i < 29 else (1 - ((i - 29) / 3) ** 2 * .35))) for v in np.linspace(-1, 1, 9)] for i in range(33)], 0, ck_glass, smooth=80)
        for i in (0, 1.35, 2.75):
            if i or s > 0:
                pipe([tuple(Vector(band(s, i, v)) + Vector((.012, 0, .008))) for v in np.linspace(0, 1, 7)], .030, post, smooth_path=False, n=8)
        for v in (0, 1):
            pipe([band(s, i / 8, v) for i in range(33)], .022, post, smooth_path=False, n=8)
        pipe([tuple(Vector(band(s, .25, .06)) + Vector((.03, 0, .01))), tuple(Vector(band(s, .95, .62)) + Vector((.03, 0, .02)))], .016, K.mat("wiper", (.02, .02, .02), 0, .5), smooth_path=False, n=8)
    # wings, tail
    def half(s):
        w = wing([(5.3, 1.2 * s, -1.05, 7.4), (3.6, 4.6 * s, -.78, 5.0), (2.2, 6.6 * s, -.62, 3.75), (-2.9, 15.2 * s, .08, 1.75), (-3.35, 16.1 * s, .20, 1.50)], None, grey, thick=(.135, .105))
        wing([(-3.35, 16.1 * s, .20, 1.50), (-3.85, 16.62 * s, .55, 1.28), (-4.45, 16.95 * s, 1.35, .98), (-5.15, 17.12 * s, 2.45, .55)], None, blue, thick=(.10, .08))
        ws = Skin(w); up, eu = (0, 0, -1), (0, 0, 9)
        ln = K.mat("wingline", (.10, .105, .115), .5, .4)
        for q in ([(1.55, 1.95), (1.55, 6.2)], [(-.35, 6.4), (-3.55, 12.4)], [(-3.60, 12.5), (-4.25, 15.6)], [(-.4 + .0, 6.3), (-1.7, 6.35)], [(-3.5, 12.4), (-4.5, 12.45)]):
            sk_ = [(a, b * s) for a, b in q]; ws.seam([(p[0], p[1]) for p in flat(up, eu, [(a, b, 0) for a, b in sk_])], up, eu, .018, ln, False, .3)
        for up, eu in (((0, 0, -1), (0, 0, 9)), ((0, 0, 1), (0, 0, -9))):      # gaps of slats, flaps, ailerons and spoilers, on both faces
            le = lambda y: 5.3 - (y - 1.2) / 3.4 * 1.7 if y < 4.6 else 3.6 - (y - 4.6) / 2 * 1.4 if y < 6.6 else 2.2 - (y - 6.6) / 8.6 * 5.1   # noqa: E731
            ch = lambda y: 7.4 - (y - 1.2) / 3.4 * 2.4 if y < 4.6 else 5.0 - (y - 4.6) / 2 * 1.25 if y < 6.6 else 3.75 - (y - 6.6) / 8.6 * 2.0   # noqa: E731
            at = lambda y, u: (le(y) - ch(y) * u, y * s)   # noqa: E731,B023
            lay_ = lambda q, r_=.030: ws.seam([(p[0], p[1]) for p in flat(up, eu, [(a, b, 0) for a, b in q])], up, eu, r_, ln, False, .3)   # noqa: E731,B023
            for u, y0, y1 in ((.13, 2.2, 5.2), (.13, 6.4, 15.0), (.70, 2.1, 6.4), (.70, 6.6, 12.3), (.70, 12.6, 15.1)):
                lay_([at(y, u) for y in np.linspace(y0, y1, 9)])
            for y in (2.1, 6.4, 6.6, 12.3, 12.6, 15.1):
                lay_([at(y, .70), at(y, .97)])
            for y in (8.6, 10.8, 13.0):
                lay_([at(y, .005), at(y, .13)], .022)
            if up[2] < 0:
                for y in (7.0, 8.2, 9.4, 10.6, 11.8):
                    lay_([at(y, .56), at(y, .69)], .024)
                lay_([at(y, .56) for y in np.linspace(7.0, 11.8, 6)], .024)
        P = [(5.32, 1.9 * s, -1.0), (3.62, 4.6 * s, -.775), (2.22, 6.6 * s, -.615), (-2.88, 15.2 * s, .085), (-3.33, 16.0 * s, .20)]
        pipe(P, .085, lead, smooth_path=False, radii=[1.6, 1.25, 1.0, .5, .42])
        for y, x, l_ in ((3.9, -1.0, 3.6), (7.6, -1.9, 3.0), (10.6, -3.0, 2.6)):        # flap track fairings
            hullx([(x + l_ * .55, -.98 + y * .045, .03, .03, 2), (x + l_ * .3, -1.12 + y * .045, .16, .20, 2.2), (x - .3, -1.10 + y * .045, .17, .20, 2.2), (x - l_ * .5, -.95 + y * .045, .02, .03, 2)], grey, 20, 5, y0=y * s)
        t = wing([(-14.0, .5 * s, 1.25, 3.3), (-17.3, 6.2 * s, 1.75, 1.35)], None, grey, thick=(.10, .09)); pipe([(-13.98, .95 * s, 1.30), (-17.28, 6.2 * s, 1.75)], .05, lead, smooth_path=False)
        # engine
        g = K.empty((5.55, 5.75 * s, -2.05))
        K.lathe([(.86, .10), (.90, .02), (.98, .0), (1.06, .06), (1.10, .16)], (0, 0, 0), lead, axis="X", rot=(0, -PI / 2, 0), parent=g, smooth=70)
        K.lathe([(1.10, .16), (1.20, .7), (1.22, 1.5), (1.16, 2.4), (1.00, 3.3), (.97, 3.3), (1.05, 2.5)], (0, 0, 0), blue, rot=(0, -PI / 2, 0), parent=g, smooth=70)
        K.lathe([(.86, .10), (.87, .8), (.88, 1.2)], (0, 0, 0), K.mat("duct", (.30, .31, .33), .6, .35), rot=(0, -PI / 2, 0), parent=g, smooth=70)
        K.lathe([(0, 1.1), (.88, 1.1)], (0, 0, 0), K.mat("ductdark", (.01, .01, .012), 0, .6), rot=(0, -PI / 2, 0), parent=g)
        K.lathe([(0, .42), (.10, .50), (.22, .72), (.30, .95), (.30, 1.05)], (0, 0, 0), K.mat("spinner", (.045, .046, .05), .3, .30, coat=.5), rot=(0, -PI / 2, 0), parent=g, smooth=70)
        K.lathe([(.78, 2.6), (.72, 3.4), (.55, 4.1), (.52, 4.1), (.42, 3.9)], (0, 0, 0), K.mat("hot", (.22, .20, .185), 1, .38), rot=(0, -PI / 2, 0), parent=g, smooth=70)
        K.lathe([(.42, 3.4), (.36, 4.0), (.12, 4.75), (0, 4.85)], (0, 0, 0), K.mat("hot", (.22, .20, .185), 1, .38), rot=(0, -PI / 2, 0), parent=g, smooth=70)
        fan = K.empty((0, 0, 0), g)
        V = [(-1.0 + (.17 * (1 - 2 * v)) * (.7 + .5 * u), (.26 + .60 * u) * math.cos(a0), (.26 + .60 * u) * math.sin(a0)) for u in (0, .33, .66, 1) for v in (0, 1) for a0 in [(v - .5) * (.42 + .06 * u) + .15 * u * u]]
        bl = K.mesh_obj("blade", V, [(0, 1, 3, 2), (2, 3, 5, 4), (4, 5, 7, 6)], K.mat("fanblade", (.30, .305, .32), 1, .25), 60, parent=fan)
        K.copies(bl, [((0, 0, 0), (TAU * k / 22, 0, 0)) for k in range(1, 22)], fan)
        # pylon
        K.loft([[(4.6 + a, (5.75 + b) * s, z) for a, b in ((0, 0), (-.5, .14), (-2.6, .16), (-5.0, 0), (-2.6, -.16), (-.5, -.14))] for z in (-1.15, -.62)], grey, True, None, 60)
        return fan
    fans = [half(1), half(-1)]
    fin = [(-11.4, 0, 1.75, 6.3), (-12.9, 0, 2.6, 5.0), (-16.6, 0, 7.9, 2.25)]
    f = wing([(x, z, 0, c_) for x, _, z, c_ in fin], None, blue, thick=(.10, .09)); f.rotation_euler = (PI / 2, 0, 0)
    fk = Skin(f)
    for s in (1, -1):
        d, e = (0, s, 0), (0, -9 * s, 0)
        fk.patch(fl(s, circle(.92, 40, -16.4, 5.4)), d, e, .012, gold, .2); fk.patch(fl(s, rounded([(-14.6, 3.1, .1), (-15.9, 4.1, .8), (-17.6, 4.2, .1), (-17.45, 4.55, .1), (-15.9, 4.55, .8)], n=6)), d, e, .016, white, .2)
        fk.seam(fl(s, [(-15.75, 2.2), (-18.2, 7.6)]), d, e, .02, K.mat("finline", (.004, .02, .10), 0, .4))
    pipe([(-11.38, 0, 1.95), (-12.88, 0, 2.62), (-16.58, 0, 7.9)], .06, lead, smooth_path=False)
    # antennas, lights
    for x in (9.0, 2.0):
        K.loft([[(x - .25 * t + a, b, 2.05 + .42 * t) for a, b in ((.25, 0), (0, .03), (-.3 + .1 * t, 0), (0, -.03))] for t in (0, 1)], white)
    K.sphere(.10, (.5, 0, 2.10), K.glow("beacon", (1, .05, .02), 6), seg=24)
    tilt(-16, -4)

    def anim(u):
        for f_ in fans:
            f_.rotation_euler = (u * TAU * 3, 0, 0)
    return anim


# ------------------------------------------------------------------ electric car at the charger
@prop("ev", swing=14, yaw=-34, tags="electric car charging at a wall charger", cam=dict(height=2.0), fit=.95)
@metres(0.44)
def ev():
    car_lights()
    body, sk = car_model(car_paint("evwhite", (0.50, 0.55, 0.58), .15, .28, .62, z1=.52), ev=True, plate="TN 00 EV 2026", plate_bg=(0.012, 0.20, 0.050), plate_fg=(0.82, 0.82, 0.80))
    blk, soft = K.mat("pianoblack", (0.006, 0.006, 0.007), 0, 0.10, coat=1.0, coat_rough=0.02), soft_black()
    teal = K.mat("evteal", (0.01, 0.33, 0.36), .2, .25, coat=1); led = K.glow("evled", (.10, 1.0, .45), 9)
    # charging socket in the nose with its open flap
    q, n = sk.hit((3, .250, .690), FRONT_D)       # on the far side of the number plate, so the cable does not cross it
    M = basis(FRONT_D, q)
    with Made() as p:
        K.rbox(.150, .135, .020, .028, (0, 0, .002), blk, .004); K.torus(.050, .0045, (0, 0, .014), led, seg=64); cyl(.046, .02, (0, 0, .008), soft, bevel=.004)
        K.rbox(.150, .135, .010, .028, (0, .135, .062), car_paint("evwhite", (0.50, 0.55, 0.58), .15, .28, .62, z1=.52), .004, (1.25, 0, 0))
    for o in p.objs:
        o.matrix_basis = M @ o.matrix_basis
    # plug
    a = q + Vector((.012, 0, 0)); pipe([tuple(a), tuple(a + Vector((.085, 0, .003)))], .040, soft, smooth_path=False)
    pipe([tuple(a + Vector((.075, 0, .003))), tuple(a + Vector((.150, 0, -.005))), tuple(a + Vector((.235, 0, -.055)))], .027, soft); pipe([tuple(a + Vector((.082, 0, .003))), tuple(a + Vector((.092, 0, .003)))], .0412, teal, smooth_path=False)
    # charger on its post
    px, py = 2.80, .34
    P0 = Vector((px, py, 0)); face = -.62        # the front is turned towards the car and the viewer
    g = K.empty((px, py, 0)); g.rotation_euler = (0, 0, face)
    white = K.mat("evcase", (.70, .71, .72), 0, .28, coat=.5, wear=.05); post = K.mat("evpost", (.055, .058, .065), .5, .38, coat=.3, wear=.06)
    K.rbox(.46, .30, .020, .03, (0, 0, .010), post, .004, parent=g)
    for x, y in ((-.18, -.11), (.18, -.11)):
        K.bolt((x, y, .026), .016, "Z", parent=g)
    K.rbox(.30, .13, 1.62, .03, (0, .05, .82), post, .006, parent=g)
    K.rbox(.40, .17, .62, .075, (0, -.075, 1.36), white, .030, parent=g, axis="Y")
    K.rbox(.335, .010, .545, .055, (0, -.163, 1.365), blk, .004, parent=g, axis="Y")
    pic = picture("veh_ev.png", .15, 0, 2.2); K.quad(.265, .200, (0, -.1700, 1.490), pic, parent=g)
    ring_ = K.torus(.052, .0055, (0, -.170, 1.285), led, "Y", g, 96)
    bolt_ = K.extrude([(.010, .040), (-.024, -.006), (-.003, -.006), (-.010, -.040), (.024, .008), (.003, .008)], .003, led, 0, (0, -.170, 1.285), (PI / 2, 0, 0), g)
    # holster and cable
    cyl(.050, .075, (0, -.185, 1.150), soft, "Y", .012, parent=g)
    bpy.context.view_layer.update(); W = g.matrix_world
    s0 = W @ Vector((.0, -.10, 1.075)); e0 = a + Vector((.235, 0, -.055))
    pipe([tuple(W @ Vector((.0, -.10, 1.09))), tuple(W @ Vector((.0, -.165, .95))), tuple(W @ Vector((-.01, -.175, .62))), tuple(W @ Vector((-.03, -.20, .28))), (px - .17, py - .30, .075), (px - .27, py - .42, .0175),
          (px - .42, py - .52, .0160), (px - .58, py - .48, .0170), (px - .66, py - .36, .045), (e0.x + .13, e0.y - .06, .22), (e0.x + .06, e0.y, e0.z - .13), tuple(e0)],
         .0155, K.mat("evcable", (.010, .012, .013), 0, .45, coat=.3), res=14)
    K.box(.30, .02, .035, (0, -.02, .60), teal, .006, parent=g)


# ------------------------------------------------------------------ box-shaped vehicles: trains, buses, lorries
def zbody(rows, m=None, parent=None, nc=8, ns=24, smooth=40, ends=True):
    """Body built up from plan outlines, bottom to top: rows = (z, front x, rear x, half width, front corner radius, rear corner radius[, bow of the front])."""
    S = []
    for r in rows:
        z, xf, xr, w, rf, rr = r[:6]; bow = r[6] if len(r) > 6 else 0
        rf, rr = min(rf, w * .98), min(rr, w * .98); P = []
        for i in range(ns):
            P.append((xr + rr + (xf - rf - xr - rr) * i / ns, -w))
        P += arc(rf, -90, 0, nc, xf - rf, -w + rf)[:-1]
        for i in range(8):
            P.append((xf, -w + rf + 2 * (w - rf) * i / 8))
        P += arc(rf, 0, 90, nc, xf - rf, w - rf)[:-1]
        for i in range(ns):
            P.append((xf - rf + (xr + rr - xf + rf) * i / ns, w))
        P += arc(rr, 90, 180, nc, xr + rr, w - rr)[:-1]
        for i in range(4):
            P.append((xr, w - rr - 2 * (w - rr) * i / 4))
        P += arc(rr, 180, 270, nc, xr + rr, -w + rr)[:-1]
        S.append([(x - (bow * (y / w) ** 2 if x > xf - rf - 1e-6 else bow * (y / w) ** 2 * max(0, 1 - (xf - rf - x) / 1.0) ** 2), y, z) for x, y in P])
    return K.loft(S, m, ends, parent, smooth)


def banded(name, stops, dirt=.35, zdirt=(.6, 1.6), rough=.30, coat=.8, metal=.1, axis=2):
    """Paint in horizontal bands: stops = [(z where the band starts, rgb), ...]; dusty towards the bottom."""
    if name in K.MATS:
        return K.MATS[name]
    g = Nodes("n_" + name); tc = g("TexCoord"); xyz = g("SeparateXYZ", {0: tc.outputs["Object"]}); z = xyz.outputs[axis]; col = stops[0][1]
    for z0, c_ in stops[1:]:
        col = g.mix(g.math("GREATER_THAN", z, z0), col, c_)
    t = g("TexNoise", Scale=1.6, Detail=7, Roughness=.65); mp = g("Mapping"); g.put(mp.inputs[0], tc.outputs["Object"]); g.put(mp.inputs["Scale"], (1, 1, .35)); g.put(t.inputs["Vector"], mp.outputs[0])
    d = g.math("MULTIPLY", g("MapRange", {0: z, 1: zdirt[0], 2: zdirt[1], 3: 1.0, 4: .12}).outputs[0], g.ramp(t.outputs["Fac"], (.35, 0.0), (.75, 1.0)))
    d = g.math("MULTIPLY", d, dirt)
    K.MATS[name] = g.shade(Base_Color=g.mix(d, col, (.17, .14, .11)), Metallic=metal, Roughness=g.math("ADD", rough, g.math("MULTIPLY", d, .7)), Coat_Weight=g.math("SUBTRACT", coat, g.math("MULTIPLY", d, coat)), Coat_Roughness=.04)
    return K.MATS[name]


def steel_wheel(R, rim, w, parent=None, col=None, dual=False, hub=None):
    """Lorry or bus wheel: pressed steel disc with hand holes, ten nuts and the axle hub; outer face towards -y."""
    g = K.empty(parent=parent); col = col or K.mat("wheelsteel", (.30, .31, .33), .4, .38, wear=.08); hub = hub or col
    tyre(R, w, rim, 46, "truck", parent=g)
    y0 = -w * .5
    K.lathe([(rim + .012, y0 + .010), (rim + .016, y0 - .004), (rim + .004, y0 - .006), (rim - .012, y0 + .012), (rim - .030, y0 + .06), (rim - .035, y0 + .16)], m=col, rot=(0, 0, 0), parent=g).matrix_basis = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    hs = [circle(rim * .115, 20, rim * .70 * math.cos(TAU * k / 8), rim * .70 * math.sin(TAU * k / 8)) for k in range(8)]
    top = lambda x, y: -.075 + .055 * step01(math.hypot(x, y) / rim, .60, .42) - .02 * step01(math.hypot(x, y) / rim, .8, .98)   # noqa: E731
    plate(circle(rim - .02, 72), hs, .012, lambda x, y: top(x, y) + (w * .5 + .0), .04, col, bevel=.002, rot=(PI / 2, 0, 0), parent=g)
    yc = y0 + .020
    for k in range(10):
        a = TAU * k / 10; cyl(rim * .050, .030, (rim * .44 * math.cos(a) * .82, yc - .012, rim * .44 * math.sin(a) * .82), K.steel(), "Y", .003, 6, parent=g)
    K.lathe([(0, .10), (rim * .16, .098), (rim * .19, .085), (rim * .20, .0), (rim * .25, 0), (rim * .26, -.03), (0, -.03)], (0, yc, 0), hub, rot=(PI / 2, 0, 0), parent=g)
    if dual:
        q = tyre(R, w, rim, 46, "truck", parent=g); q.location = (0, w * 1.12, 0)
    return g


def put_wheels(build, places):
    """places = (x, y, z, turn): one wheel model used many times, facing outwards."""
    with Made() as p:
        build()
    w = baked(p.objs, "wheelset")
    for i, (x, y, z, a) in enumerate(places):
        q = w.copy(); q.data = w.data.copy(); K.link(q); q.data.transform(Matrix.Rotation(a, 4, "Y")); q.location = (x, y, z); q.rotation_euler = (0, 0, 0 if y < 0 else PI)
    bpy.data.objects.remove(w, do_unlink=True)


def scatter(n, area_, size, m, zfun, seed=1, squash=.7):
    """Loose stones melted into one mesh: area_ = (x0, x1, y0, y1)."""
    rnd = np.random.default_rng(seed); bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1)
    v = np.array([p.co[:] for p in bm.verts]); f = np.array([[q.index for q in p.verts] for p in bm.faces]); bm.free()
    P = np.stack([rnd.uniform(area_[0], area_[1], n), rnd.uniform(area_[2], area_[3], n)], 1); V = []
    s = rnd.uniform(.6, 1.25, (n, 1, 3)) * size * np.array((1, 1, squash)); a = rnd.uniform(0, TAU, n)
    W = v[None] * (1 + rnd.uniform(-.28, .28, (n, len(v), 1))) * s
    x = W[..., 0] * np.cos(a)[:, None] - W[..., 1] * np.sin(a)[:, None]; y = W[..., 0] * np.sin(a)[:, None] + W[..., 1] * np.cos(a)[:, None]
    z0 = np.array([zfun(*p) for p in P])
    V = np.stack([x + P[:, :1], y + P[:, 1:2], W[..., 2] + z0[:, None]], 2).reshape(-1, 3); F = (f[None] + (np.arange(n) * len(v))[:, None, None]).reshape(-1, 3)
    me = bpy.data.meshes.new("stones"); me.from_pydata(V.tolist(), [], F.tolist()); me.update(); me.materials.append(m)
    o = bpy.data.objects.new("stones", me); K.link(o)
    return o


def louvres(sk, x0, x1, z0, z1, d, e, n, m, frame_=None, off=.012, vertical=False):
    """Ventilation grille on a side: slats inside a frame."""
    fr = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    sk.patch(fr, d, e, off * .4, K.mat("pocket", (0.010, 0.010, 0.012), 0, 0.5), max(abs(x1 - x0), abs(z1 - z0)) / 4)
    for k in range(n):
        u = (k + .5) / n
        p = [(x0, z0 + (z1 - z0) * u), (x1, z0 + (z1 - z0) * u)] if not vertical else [(x0 + (x1 - x0) * u, z0), (x0 + (x1 - x0) * u, z1)]
        P, N = sk.lay(p, d, e, off)
        ribbon([tuple(q) for q in P], (abs(z1 - z0) if not vertical else abs(x1 - x0)) / n * .62, off * .6, m, side=(0, .45 * -Vector(d).y, 1) if not vertical else (1, 0, 0))
    sk.seam(fr, d, e, off * .9, frame_ or m, True, 1.0, off * .8)


# ------------------------------------------------------------------ train
def track(x0, x1, sleepers=True):
    """Broad gauge track: rails 1.676 m apart, concrete sleepers, ballast. Rail top at z = 0."""
    rail = K.mat("rail", (.13, .085, .06), .7, .55, wear=.1); top = K.mat("railtop", (.62, .63, .65), 1, .18)
    con = K.mat("sleeper", (.33, .32, .30), 0, .8, bump=(12, .3)); st = K.mat("ballast", (.17, .16, .15), 0, .85, bump=(9, .5))
    for s in (-1, 1):
        y = s * .875
        prof = [(-.075, -.172), (.075, -.172), (.075, -.160), (.012, -.145), (.010, -.050), (.036, -.036), (.036, -.004), (-.036, -.004), (-.036, -.036), (-.010, -.050), (-.012, -.145), (-.075, -.160)]
        K.loft([[(x, y + a, b) for a, b in prof] for x in (x0, x1)], rail); K.box(x1 - x0, .060, .010, ((x0 + x1) / 2, y, -.004), top, .003)
    b = K.box(.24, 2.75, .20, (0, 0, -.27), con, .03); n = int((x1 - x0) / .62); K.copies(b, [((x0 + .3 + k * .62, 0, -.27), (0, 0, 0)) for k in range(n)]); bpy.data.objects.remove(b, do_unlink=True)
    zf = lambda x, y: -.24 - .42 * max(0, abs(y) - 1.45) - (0 if abs(y) > 1.4 else .03)   # noqa: E731
    K.loft([[(x, y, z) for y, z in ((-2.35, -.66), (-1.5, -.27), (1.5, -.27), (2.35, -.66), (2.35, -.75), (-2.35, -.75))] for x in (x0, x1)], st)
    scatter(int((x1 - x0) * 260), (x0, x1, -2.45, 2.45), .055, st, zf)


def rail_bogie(xc, axles, R, base, m, parent=None):
    """Bogie frame with wheels, springs and axle boxes (both sides)."""
    whl = K.mat("trainwheel", (.10, .095, .09), .8, .45, wear=.1); tread = K.mat("railtop", (.62, .63, .65), 1, .18); spring = K.mat("bogspring", (.10, .10, .11), .5, .45)
    xs = [xc + (i - (axles - 1) / 2) * base for i in range(axles)]
    for x in xs:
        cyl(.09, 1.7, (x, 0, R), whl, "Y")
        for s in (-1, 1):
            K.lathe([(0, .05), (R * .30, .05), (R * .36, .01), (R * .78, .0), (R * .84, .045), (R, .045), (R * 1.0, -.07), (R * 1.055, -.085), (R * 1.04, -.11), (0, -.11)], (x, s * .875, R), whl, rot=(PI / 2 * s * -1 * -1, 0, 0) if s < 0 else (-PI / 2, 0, 0), smooth=30)
            K.lathe([(R * 1.002, .043), (R * 1.002, -.068)], (x, s * .875, R), tread, rot=(PI / 2, 0, 0) if s < 0 else (-PI / 2, 0, 0))
            K.box(.34, .22, .32, (x, s * 1.12, R), m, .04); cyl(.12, .06, (x, s * 1.25, R), m, "Y", .02, 32)
            for q in (-.30, .30):
                h = helix(.075, .075, 4.2, .018, spring, (x + q, s * 1.13, R + .06), per=16)
    L = (axles - 1) * base
    for s in (-1, 1):
        pts = [(xc - L / 2 - .62, R + .42), (xc + L / 2 + .62, R + .42), (xc + L / 2 + .62, R + .62), (xc + L / 2 + .2, R + .66), (xc - L / 2 - .2, R + .66), (xc - L / 2 - .62, R + .62)]
        K.extrude(rounded(pts, .05), .14, m, .02, (0, s * 1.13, 0), (PI / 2, 0, 0))
        for a, b in zip(xs, xs[1:]):
            K.box(.55, .16, .42, ((a + b) / 2, s * 1.13, R + .28), m, .05); pipe([((a + b) / 2 - .5, s * 1.24, R + .1), ((a + b) / 2 + .5, s * 1.24, R + .1)], .03, m, smooth_path=False)


def pantograph(x, z, up, m, dirn=1):
    """Single arm current collector; up = height of the contact strip above the roof."""
    ins = K.mat("insulator", (.22, .055, .03), 0, .25, coat=.8); cop = K.copper()
    for a, b in ((-.65, -.55), (-.65, .55), (.65, -.55), (.65, .55)):
        K.lathe([(.05, 0)] + [q for k in range(4) for q in ((.05, .03 + k * .07), (.11, .05 + k * .07), (.05, .07 + k * .07))] + [(.05, .32), (0, .32)], (x + a, b, z), ins, seg=32)
    bars([((x - .75, y, z + .34), (x + .75, y, z + .34), .07) for y in (-.55, .55)] + [((x + a, -.6, z + .34), (x + a, .6, z + .34), .07) for a in (-.7, .0, .7)], m, 8)
    k0 = Vector((x + .55 * dirn, 0, z + .38)); h = up - .38; kn = Vector((x - 1.05 * dirn, 0, z + .38 + h * .46)); tp = Vector((x + .35 * dirn, 0, z + up - .06))
    pipe([tuple(k0), tuple(kn)], .055, m, smooth_path=False); pipe([tuple(k0 + Vector((.18 * dirn * -1, 0, .0))), tuple(kn + Vector((0, 0, -.12)))], .022, m, smooth_path=False)
    bars([(tuple(kn), (tp.x, y, tp.z), .045) for y in (-.28, .28)] + [((tp.x, -.30, tp.z), (tp.x, .30, tp.z), .045)], m, 8)
    for q in (-.18, .18):
        pipe([(tp.x + q, -1.0, tp.z - .10), (tp.x + q, -.72, tp.z + .04), (tp.x + q, 0, tp.z + .06), (tp.x + q, .72, tp.z + .04), (tp.x + q, 1.0, tp.z - .10)], .026, cop)


@prop("train", swing=6, yaw=-63, tags="Indian electric locomotive with a coach", cam=dict(dist=2.8, height=.55, look=(0, 0, .25)), fit=0.95)
@metres(0.062)
def train():
    cream, red, dgrey = (.60, .575, .50), (.36, .012, .010), (.045, .047, .052)
    mt = banded("loco", [(0, dgrey), (1.30, red), (1.42, cream), (1.86, red), (2.52, cream), (2.60, red), (2.66, cream), (3.62, (.26, .265, .27))], .45, (.9, 2.4))
    under = K.mat("underframe", (.055, .052, .050), .5, .55, bump=(8, .2), wear=.1); blk = soft_black(); steel = K.steel(); white = K.mat("handrail", (.68, .68, .66), .1, .35)
    glass_ = K.mat("dkglass", (.010, .013, .016), 0, .05, coat=1, coat_rough=.02)
    track(-22.0, 22.6)
    X0 = 21.0                                     # front of the locomotive
    f = lambda z: X0 - .30 * max(0, z - 2.15) ** 1.15 if z < 3.70 else X0 - .30 * 1.55 ** 1.15 - (z - 3.70) * 2.2   # noqa: E731
    R_ = lambda z, w: (z, f(z), X0 - 20.0 + (X0 - f(z)) * .9, w, .28, .28, .10)   # noqa: E731
    rows = [R_(z, w) for z, w in ((1.02, 1.52), (1.05, 1.56), (1.30, 1.575), (1.86, 1.575), (2.10, 1.575), (2.40, 1.57), (2.9, 1.555), (3.4, 1.53), (3.60, 1.50), (3.74, 1.42), (3.85, 1.27), (3.93, 1.02), (3.98, .66), (4.0, .25))]
    body = zbody(rows, mt); sk = Skin(body); F, FE = FRONT_D, (30, 0, 0)
    # front: windscreens, headlamp, louvre band, marker lamps, number, rails
    for s in (-1, 1):
        q = rounded([(.13 * s, 2.68, .05), (1.30 * s, 2.68, .06), (1.24 * s, 3.36, .08), (.13 * s, 3.36, .05)], n=5)
        sk.patch(q, F, FE, .008, glass_, .15); sk.seam(q, F, FE, .024, blk, True, .12)
        P, _ = sk.lay([(.40 * s, 2.70), (.75 * s, 3.16)], F, FE, .05); pipe([tuple(p) for p in P], .013, blk, smooth_path=False)
        for y, c_ in ((1.02, (.90, .93, 1)), (1.28, (1, .04, .02))):
            p, n = sk.hit((30, y * s, 1.62), F); K.lathe([(0, .06), (.085, .05), (.105, .03), (.12, .03), (.125, -.02)][::-1], tuple(p), steel, axis="X"); K.lathe([(0, .064), (.085, .054), (.10, .034)][::-1], tuple(p), K.glow("mk" + str(c_), c_, 2.2) if y < 1.1 else K.mat("tail", (0.30, 0.004, 0.006), 0, 0.12, coat=1), axis="X")
        p, _ = sk.hit((30, 1.40 * s, 2.1), F); pipe([(p.x + .02, 1.40 * s, 1.35), (p.x + .09, 1.40 * s, 1.40), (p.x + .09, 1.40 * s, 2.45), (p.x + .0, 1.40 * s, 2.52)], .017, white)
        pipe([(X0 - .02, .30 * s, 2.42), (X0 + .05, .34 * s, 2.44), (X0 + .02, 1.20 * s, 2.44), (X0 - .08, 1.24 * s, 2.42)], .015, white)
        # buffers
        cyl(.13, .42, (X0 + .14, .98 * s, 1.08), blk, "X", .02, 48); cyl(.09, .30, (X0 + .42, .98 * s, 1.08), steel, "X", .01, 48); K.lathe([(0, .05), (.15, .045), (.225, .01), (.23, -.02), (0, -.03)], (X0 + .58, .98 * s, 1.08), K.mat("bufferface", (.16, .155, .15), .9, .38, wear=.1), axis="X", smooth=30)
        pipe([(X0 + .1, .45 * s, .95), (X0 + .22, .45 * s, .75), (X0 + .14, .42 * s, .42)], .035, blk)
    lamp = rounded([(-.30, 3.44, .05), (.30, 3.44, .05), (.27, 3.70, .06), (-.27, 3.70, .06)], n=5)
    K.box(.34, .70, .34, (X0 - .56, 0, 3.60), K.mat("lampbox", red, .1, .3, coat=.8), .06)
    for s in (-1, 1):
        K.lathe([(.105, .0), (.115, .02), (.125, .0)], (X0 - .39, .155 * s, 3.60), K.chrome(), axis="X"); K.lathe([(0, .012), (.105, .004)][::-1], (X0 - .39, .155 * s, 3.60), K.glow("locolamp", (1, .95, .84), 14), axis="X")
    lay_text(sk, "30412", .26, F, FE, (0, 2.19), K.mat("cream", cream, 0, .35), .012, depth=.004)
    K.box(.12, 3.0, .30, (X0 - .02, 0, 1.06), K.mat("bufbeam", (.30, .012, .010), .1, .4, wear=.08), .03)
    K.box(.50, .22, .26, (X0 + .22, 0, 1.03), blk, .05); K.box(.16, .30, .34, (X0 + .50, 0, 1.03), under, .06); pipe([(X0 + .42, 0, .95), (X0 + .52, 0, .70), (X0 + .42, 0, .52)], .04, under)
    # rail guard with yellow and black bars
    v = [[(X0 + .10 - .10 * abs(y) / 1.3 - .06 * u, y, .74 - .52 * u) for y in np.linspace(-1.30, 1.30, 15)] for u in (0, .5, 1)]
    g = Nodes("n_chev"); tc = g("TexCoord"); xyz = g("SeparateXYZ", {0: tc.outputs["Object"]}); w_ = g.math("PINGPONG", g.math("ADD", g("Math", {0: xyz.outputs[1]}, dict(operation="ABSOLUTE")).outputs[0], g.math("MULTIPLY", xyz.outputs[2], 1.0)), .16)
    sheet(v, .04, g.shade(Base_Color=g.mix(g.math("GREATER_THAN", w_, .08), (.60, .40, .02), (.02, .02, .022)), Roughness=.45), smooth=30)
    # sides
    for s in (1, -1):
        d, e = (0, s, 0), (0, -30 * s, 0); S = lambda q: [(p[0] * s, *p[1:]) for p in q]   # noqa: E731,B023
        for x in (X0 - 1.35, X0 - 18.65):
            q = S(rounded([(x - .42, 2.72, .06), (x + .42, 2.72, .06), (x + .42, 3.34, .06), (x - .42, 3.34, .06)])); sk.patch(q, d, e, .008, glass_, .3); sk.seam(q, d, e, .022, K.mat("alutrim", (.55, .56, .58), 1, .3), True, .2)
        for x in (X0 - 2.35, X0 - 17.65):
            sk.seam(S([(x - .36, 1.32), (x + .36, 1.32), (x + .36, 3.40), (x - .36, 3.40)]), d, e, .014, gap(), True, .3)
            q = S(rounded([(x - .22, 2.72, .05), (x + .22, 2.72, .05), (x + .22, 3.2, .05), (x - .22, 3.2, .05)])); sk.patch(q, d, e, .008, glass_, .3)
            for a in (-.48, .48):
                P, _ = sk.lay(S([(x + a, 1.35), (x + a, 2.7)]), d, e, .06); pipe([tuple(p) for p in P], .017, white, smooth_path=False)
            for z in (.86, .56):
                K.box(.55, .22, .03, (x, -1.42 * s, z), under, .01)
        for k in range(6):
            x = X0 - 4.6 - k * 2.05
            louvres(sk, (x - .78) * s, (x + .78) * s, 2.72, 3.42, d, e, 9, K.mat("grille", (.30, .305, .31), .7, .4, wear=.08), off=.02)
        for x in np.arange(X0 - 16.2, X0 - 3.2, 2.05):
            sk.seam(S([(x, 1.32), (x, 3.45)]), d, e, .006, gap(), False, .4)
    rail_bogie(X0 - 4.1, 3, .545, 1.95, under); rail_bogie(X0 - 15.9, 3, .545, 1.95, under)
    K.box(4.8, 2.3, .62, (X0 - 10, 0, .72), under, .10); K.box(19.2, 2.4, .20, (X0 - 10, 0, 1.0), under, .05)
    # roof
    rg = K.mat("roofgear", (.30, .305, .31), .5, .45, wear=.08)
    K.box(3.2, 1.7, .34, (X0 - 9.8, 0, 4.10), rg, .08); K.box(2.2, 1.6, .28, (X0 - 13.0, 0, 4.06), rg, .08); K.box(1.3, 1.5, .30, (X0 - 1.9, 0, 3.98), rg, .08)
    pantograph(X0 - 4.6, 3.98, .62, K.mat("panto", (.10, .012, .010), .3, .4), -1); pantograph(X0 - 15.8, 3.98, 1.55, K.mat("panto", (.10, .012, .010), .3, .4), 1)
    ins = K.mat("insulator", (.22, .055, .03), 0, .25, coat=.8)
    for x in np.arange(X0 - 14.4, X0 - 5.6, 1.45):
        K.lathe([(.04, 0)] + [q for k in range(3) for q in ((.04, .03 + k * .06), (.085, .045 + k * .06), (.04, .06 + k * .06))] + [(.04, .24)], (x, .95, 4.02 - .10), ins, seg=24)
    pipe([(X0 - 15.6, .95, 4.18), (X0 - 4.9, .95, 4.18)], .025, K.copper(), smooth_path=False)
    # overhead wire
    zc = 3.98 + 1.55 + .02
    for a, b, r in (((-24, 0, zc), (25, 0, zc), .012), ((-24, 0, zc + .9), (25, 0, zc + .9), .012)):
        o = pipe([a, b], r, K.mat("wire", (.25, .16, .11), 1, .4), smooth_path=False); o["nofit"] = 1
    for x in np.arange(-23, 25, 6):
        o = pipe([(x, 0, zc), (x, 0, zc + .9)], .007, K.mat("wire", (.25, .16, .11), 1, .4), smooth_path=False); o["nofit"] = 1
    # ---- coach
    C1 = X0 - 21.1; CL = 21.0
    cm = banded("coach", [(0, (.010, .045, .20)), (2.02, (.14, .34, .52)), (2.96, (.010, .045, .20)), (3.52, (.24, .245, .25))], .5, (1.0, 2.6), .42, .25)
    R_ = lambda z, w: (z, C1 + min(0, (3.5 - z)) * .5, C1 - CL - min(0, (3.5 - z)) * .5, w, .10, .10)   # noqa: E731
    co = zbody([R_(z, w) for z, w in ((1.02, 1.56), (1.05, 1.60), (1.3, 1.625), (2.0, 1.625), (3.0, 1.615), (3.40, 1.57), (3.60, 1.46), (3.78, 1.24), (3.92, .92), (4.0, .5), (4.02, .2))], cm); ck = Skin(co)
    d, e = SIDE_D, (0, -30, 0); alu_ = K.mat("alutrim", (.55, .56, .58), 1, .3)
    for k in range(9):
        x = C1 - 3.35 - k * 1.78; q = rounded([(x - .55, 2.16, .06), (x + .55, 2.16, .06), (x + .55, 2.84, .06), (x - .55, 2.84, .06)])
        ck.patch(q, d, e, .008, glass_, .3); ck.seam(q, d, e, .022, alu_, True, .2)
        for z in np.linspace(2.24, 2.76, 5):
            P, _ = ck.lay([(x - .55, z), (x + .55, z)], d, e, .03); pipe([tuple(p) for p in P], .012, alu_, smooth_path=False)
        ck.seam([(x + .89, 1.10), (x + .89, 3.40)], d, e, .006, gap(), False, .4)
    for x in (C1 - 1.35, C1 - CL + 1.35):
        ck.seam([(x - .40, 1.15), (x + .40, 1.15), (x + .40, 3.12), (x - .40, 3.12)], d, e, .016, gap(), True, .3)
        q = rounded([(x - .22, 2.2, .05), (x + .22, 2.2, .05), (x + .22, 2.85, .05), (x - .22, 2.85, .05)]); ck.patch(q, d, e, .008, glass_, .3); ck.seam(q, d, e, .016, alu_, True, .2)
        for a in (-.52, .52):
            P, _ = ck.lay([(x + a, 1.45), (x + a, 2.7)], d, e, .06); pipe([tuple(p) for p in P], .017, white, smooth_path=False)
        for z in (.86, .58):
            K.box(.75, .25, .03, (x, -1.48, z), under, .01)
    lay_text(ck, "SLEEPER  S 4", .24, d, e, (C1 - 10.5, 1.62), K.mat("cream", cream, 0, .35), .012, depth=.004)
    rail_bogie(C1 - 3.2, 2, .457, 2.9, under); rail_bogie(C1 - CL + 3.2, 2, .457, 2.9, under)
    K.box(CL - .3, 2.6, .20, (C1 - CL / 2, 0, 1.0), under, .05); K.box(3.0, 1.9, .55, (C1 - 9.0, 0, .72), under, .08); K.box(1.6, 1.9, .50, (C1 - 13.0, 0, .72), under, .08)
    K.box(1.0, 1.5, 2.3, (C1 + .48, 0, 2.15), K.rubber(), .1)
    for k in range(9):
        K.lathe([(.10, 0), (.10, .10), (.20, .12), (.20, .20), (0, .24)], (C1 - 2.4 - k * 2.0, .0, 3.98), rg, seg=32)
    bars([((x, s * .98, 1.05), (x + .45 * 1, s * .98, 1.05), .16) for x in (C1 - .05,) for s in (-1, 1)], under, 12)


# ------------------------------------------------------------------ container ship
def boxes(items, m):
    """Many plain boxes as one mesh: (cx, cy, cz, sx, sy, sz)."""
    c_ = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]) / 2; f = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    A = np.asarray(items, float); n = len(A)
    V = (c_[None] * A[:, None, 3:] + A[:, None, :3]).reshape(-1, 3); F = (f[None] + (np.arange(n) * 8)[:, None, None]).reshape(-1, 4)
    me = bpy.data.meshes.new("boxes"); me.from_pydata(V.tolist(), [], F.tolist()); me.update(); me.materials.append(m)
    o = bpy.data.objects.new("boxes", me); K.link(o)
    return o


def container_paint(name, rgb):
    """Corrugated, slightly faded and rusty steel."""
    if name in K.MATS:
        return K.MATS[name]
    g = Nodes("n_" + name); tc = g("TexCoord"); xyz = g("SeparateXYZ", {0: tc.outputs["Object"]}); geo = g("NewGeometry"); nn = g("SeparateXYZ", {0: geo.outputs["True Normal"]})
    t = g("TexNoise", Scale=.45, Detail=7); g.put(t.inputs["Vector"], tc.outputs["Object"]); t2 = g("TexNoise", Scale=.05, Detail=1); g.put(t2.inputs["Vector"], tc.outputs["Object"])
    h = g.math("ADD", g.math("PINGPONG", xyz.outputs[0], .28), g.math("PINGPONG", xyz.outputs[1], .28)); bp = g("Bump", Strength=.8, Distance=.10); g.put(bp.inputs["Height"], g.math("MULTIPLY", h, 3.0))
    col = g.mix(g.ramp(t.outputs["Fac"], (.56, 0.0), (.72, .55)), rgb, (.13, .07, .045)); col = g.mix(g.ramp(t2.outputs["Fac"], (.4, 0.0), (.7, .10)), col, (.40, .38, .36))
    K.MATS[name] = g.shade(Base_Color=col, Roughness=.55, Normal=bp.outputs[0])
    return K.MATS[name]


@prop("ship", swing=12, yaw=-38, ground=False, tags="container ship at sea", cam=dict(dist=8.0, height=3.3, look=(0, 0, .10)), fit=0.98)
@metres(0.0112)
def ship():
    L, B, D = 200.0, 32.0, 14.5             # length, width, deck height above the water
    hullm = banded("shiphull", [(-20, (.22, .022, .016)), (2.0, (.58, .58, .57)), (2.45, (.010, .030, .085)), (13.2, (.56, .56, .55))], .30, (-2, 9), .42, .3)
    white = K.mat("shipwhite", (.70, .70, .685), 0, .42, bump=(.6, .05), wear=.08); deck = K.mat("shipdeck", (.20, .045, .03), 0, .65, bump=(2, .2), wear=.1); dk = K.mat("shipglass", (.010, .014, .018), 0, .08, coat=1)
    gry = K.mat("shipgrey", (.26, .27, .285), .3, .5, wear=.1); orange = K.mat("lifeboat", (.72, .14, .010), 0, .35, coat=.4)
    rnd = random.Random(5)
    # hull sections: half width at height z for the station t (0 = stern, 1 = bow)
    zs = [-3.0, -1.0, .5, 2.0, 4.0, 6.5, 9.0, 11.5, 13.2, D + 1.0]
    S = []
    for i in range(61):
        t = i / 60; x = -L / 2 + L * (t if t < .7 else .7 + (t - .7) * 1.0)
        up = []
        for z in zs:
            k = (z + 3) / (D + 4.0)
            tb = max(0, (t - (.66 + .16 * k)) / (1 - (.66 + .16 * k) + .0)); w = (1 - tb ** (2.0 + .9 * k)) if tb > 0 else 1.0          # fine bow with flare
            ta = max(0, (.16 - .10 * k - t) / .16); w *= 1 - (.60 - .52 * k) * ta ** 1.3
            sheer = 2.6 * max(0, (t - .86) / .14) ** 1.4 * k; rake = 9.5 * max(0, (t - .82) / .18) * (k - .35)
            up.append((x + rake, B / 2 * max(w, .0015), z + sheer))
        S.append([(p[0], -p[1], p[2]) for p in up] + [(p[0], p[1], p[2]) for p in up[::-1]])
    hull = K.loft(S, hullm, True, smooth=50); sk = Skin(hull)
    sheet([[(p[0], w * abs(p[1]) * .985, p[2] - 1.05) for w in (-1, 0, 1)] for p in [s[len(zs) - 1] for s in S]], .1, deck)
    E = (0, -60, 0)
    lay_text(sk, "KAVERI LINES", 6.4, SIDE_D, E, (-8, 7.6), white, .10, depth=.02, squash=1.15); lay_text(sk, "KAVERI STAR", 2.0, SIDE_D, E, (87.0, 12.4), white, .08, depth=.02)
    q, n = sk.hit((83.0, -60, 9.3), SIDE_D); K.box(2.0, .5, .5, tuple(q + n * .3), gry, .1); K.box(.5, .5, 2.6, tuple(q + n * .35 + Vector((0, 0, .9))), gry, .1); K.box(2.6, .5, .5, tuple(q + n * .3 + Vector((0, 0, -.6))), gry, .15)
    # containers
    cols = {"cblue": (.012, .075, .21), "cred": (.27, .022, .014), "cgreen": (.018, .115, .065), "cgrey": (.33, .34, .34), "corange": (.45, .11, .012), "cwhite": (.55, .55, .53), "cbrown": (.15, .040, .022), "cteal": (.02, .16, .20)}
    keys = list(cols); wts = [5, 5, 3, 3, 3, 3, 4, 2]; items = {k: [] for k in keys}; rib = []
    cx, cy, cz = 12.0, 2.44, 2.60; z0 = D + 1.0
    bays = [-90.5 + k * 13.6 for k in range(13)]; bridge_bay = 2
    for b, x in enumerate(bays):
        if b == bridge_bay:
            continue
        t = (x + 7 + L / 2) / L; half = 6 if t < .80 else (5 if t < .85 else (4 if t < .90 else 3)); high = [4, 5, 0, 6, 6, 6, 6, 6, 5, 6, 5, 4, 3][b]
        boxes([(x, 0, z0 - .35, cx + .6, (half * 2 + 1) * 2.5, 1.0)], gry)
        for j in range(-half, half + 1):
            top = high - (rnd.random() < .22) - (rnd.random() < .08)
            for k in range(top):
                c_ = rnd.choices(keys, wts)[0]; zc = z0 + .2 + cz * (k + .5)
                if rnd.random() < .25:
                    items[c_].append((x - 3.03, j * 2.5, zc, 5.95, cy, cz - .06)); items[rnd.choices(keys, wts)[0]].append((x + 3.03, j * 2.5, zc, 5.95, cy, cz - .06))
                else:
                    items[c_].append((x, j * 2.5, zc, cx, cy, cz - .06))
                    if abs(j) == half and rnd.random() < .45:
                        rib.append((x + rnd.choice((-3.2, 0, 2.0)), j * 2.5 + math.copysign(cy / 2 + .02, j), zc + .1, 4.6, .04, .85))
        # lashing bridge
        w = (half * 2 + 1) * 2.5 + .6
        boxes([(x + 6.8, y, z0 + 4.2, .35, .35, 8.4) for y in np.linspace(-w / 2, w / 2, 8)] + [(x + 6.8, 0, z0 + z, .8, w, .22) for z in (2.7, 5.4, 8.2)], gry)
    for k, v in items.items():
        if v:
            boxes(v, container_paint(k, cols[k]))
    boxes(rib, K.mat("clogo", (.62, .62, .60), 0, .5))
    # bridge
    x = bays[bridge_bay]; zt = z0
    for k in range(9):
        w = 24 if k < 8 else 26; boxes([(x, 0, zt + 1.4, 10.5, w, 2.62)], white); boxes([(x, 0, zt + 2.78, 11.6, w + 1.4, .18)], white)
        boxes([(x + 5.27, y, zt + 1.55, .06, .9, .8) for y in np.arange(-w / 2 + 1.6, w / 2 - 1, 2.0)] + [(x + a, s * (w / 2 + .02), zt + 1.55, .9, .06, .8) for a in (-3.5, -1.2, 1.2, 3.5) for s in (-1, 1)], dk)
        zt += 2.85
    boxes([(x + .5, 0, zt + 1.6, 9.0, 24, 3.0)], white); boxes([(x + 1.0, 0, zt + .4, 7.0, 39.0, .8), (x + 1.5, 0, zt + 3.2, 10.0, 25, .25)], white); boxes([(x + 1.0, 0, zt + .95, 7.0, 39.0, .10)], deck)
    boxes([(x + 5.02, 0, zt + 2.0, .06, 23, 1.25)] + [(x + .5, s * 12.02, zt + 2.0, 8.4, .06, 1.25) for s in (-1, 1)], dk); boxes([(x + 5.06, y, zt + 2.0, .08, .22, 1.3) for y in np.arange(-11.5, 11.6, 1.9)], white)
    bars([((x + 4.5, s * 19.4, zt + z), (x - 2.5, s * 19.4, zt + z), .10) for s in (-1, 1) for z in (1.4, 1.9)] + [((x + 4.5, a, zt + z), (x + 4.5, b, zt + z), .10) for a, b in ((-19.4, -12), (12, 19.4)) for z in (1.4, 1.9)], white, 6)
    bars([((x, 0, zt + 3), (x, 0, zt + 12), .8), ((x, -3, zt + 7), (x, 3, zt + 7), .3), ((x, -2, zt + 10), (x, 2, zt + 10), .25)], white, 12); boxes([(x + .6, 0, zt + 8.2, .5, 4.6, .5)], white); K.sphere(1.3, (x - 2, 6, zt + 4.6), white, seg=32); K.sphere(1.0, (x - 2, -6, zt + 4.4), white, seg=32)
    for s in (-1, 1):                    # free-fall style covered lifeboats
        pillow(8.0, 2.7, 2.9, (x - .5, s * 14.4, z0 + 5.2), orange, 3); boxes([(x - 3.5, s * 14.2, z0 + 4.8, .4, 1.8, 6.5), (x + 2.6, s * 14.2, z0 + 4.8, .4, 1.8, 6.5)], white)
    fx = bays[1] + 7.2
    K.loft([[(fx + a * (1 - .1 * u), b * (1 - .12 * u), z0 + 26.0 * u) for a, b in rounded([(2.6, 3.6), (-2.6, 3.6), (-2.6, -3.6), (2.6, -3.6)], 1.2, 6)] for u in (0, .72)], white); K.loft([[(fx + a * (1 - .1 * u), b * (1 - .12 * u), z0 + 26.0 * u) for a, b in rounded([(2.63, 3.63), (-2.63, 3.63), (-2.63, -3.63), (2.63, -3.63)], 1.2, 6)] for u in (.72, .84, 1.04)], K.mat("funnel", (.010, .030, .085), 0, .4, coat=.3))
    for a, b in ((-.9, -1.2), (.9, -1.2), (-.9, 1.2), (.9, 1.2)):
        cyl(.45, 3.0, (fx + a, b, z0 + 28.0), K.mat("stack", (.03, .03, .03), .4, .6), bevel=.05, verts=24)
    # forecastle: foremast, winches, rails
    dz = D + 1.0 + 2.2; bars([((90, 0, dz - 1), (90, 0, dz + 12), .7), ((90, -1.8, dz + 9), (90, 1.8, dz + 9), .25)], white, 12)
    for y in (-3.5, 3.5):
        cyl(1.1, 3.0, (84, y, dz - .6), gry, "Y", .1, 32)
    top = [s[len(zs) - 1] for s in S if s[0][0] > 60]; bars([((p[0], s * abs(p[1]), p[2]), (p[0], s * abs(p[1]), p[2] + 1.1), .10) for p in top for s in (-1, 1)] + [((p[0], s * abs(p[1]), p[2] + h), (q[0], s * abs(q[1]), q[2] + h), .09) for p, q in zip(top, top[1:]) for s in (-1, 1) for h in (.6, 1.1)], white, 4)
    # ---- sea: dark water with waves, fading out to nothing; foam along the hull and behind
    g = Nodes("n_sea"); tc = g("TexCoord"); o_ = tc.outputs["Object"]
    a = g("TexNoise", Scale=.055, Detail=9, Roughness=.62, Distortion=.4); g.put(a.inputs["Vector"], o_)
    xyz = g("SeparateXYZ", {0: o_}); X, Y = xyz.outputs[0], xyz.outputs[1]
    e = g.math("SQRT", g.math("ADD", g.math("POWER", g.math("DIVIDE", X, 128.0), 2.0), g.math("POWER", g.math("DIVIDE", Y, 74.0), 2.0)))
    al = g("MapRange", {0: g.math("ADD", e, g.math("MULTIPLY", g.math("SUBTRACT", a.outputs[0], .5), .22)), 1: .62, 2: .98, 3: 1.0, 4: 0.0}, dict(interpolation_type="SMOOTHSTEP")).outputs[0]
    fo = g("Attribute", _set=dict(attribute_name="foam")).outputs["Fac"]; n2 = g("TexNoise", Scale=.30, Detail=10, Roughness=.75); g.put(n2.inputs["Vector"], o_)
    fm = g.ramp(g.math("ADD", g.math("MULTIPLY", fo, .75), g.math("MULTIPLY", g.math("SUBTRACT", n2.outputs[0], .5), 1.4)), (.24, 0.0), (.50, 1.0))
    bp = g("Bump", Strength=.75, Distance=2.6); g.put(bp.inputs["Height"], a.outputs[0])
    seam_ = g.shade(Base_Color=g.mix(fm, g.mix(a.outputs[0], (.004, .035, .060), (.012, .110, .150)), (.66, .72, .74)), Roughness=g.math("ADD", .17, g.math("MULTIPLY", fm, .6)), Normal=bp.outputs[0], Alpha=al, IOR=1.33)
    xs, ys = np.linspace(-135, 135, 271), np.linspace(-78, 78, 157); XX, YY = np.meshgrid(xs, ys, indexing="ij")
    V = np.stack([XX, YY, .35 * np.sin(XX * .11 + YY * .19) + .25 * np.sin(XX * .23 - YY * .13 + 1)], 2).reshape(-1, 3); i, j = np.meshgrid(np.arange(270), np.arange(156), indexing="ij"); a0 = i * 157 + j
    me = bpy.data.meshes.new("sea"); me.from_pydata(V.tolist(), [], np.stack([a0, a0 + 157, a0 + 158, a0 + 1], 2).reshape(-1, 4).tolist()); me.update(); me.materials.append(seam_); me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    t = np.clip((V[:, 0] + 100) / 200, 0, 1); hw = np.interp(t, [i_ / 60 for i_ in range(61)], [abs(s[3][1]) for s in S]); dist = np.abs(V[:, 1]) - hw; dx = np.maximum(V[:, 0] - 100.5, 0) * 1.0
    foam = np.exp(-(np.maximum(dist, 0) + dx * 3) / (2.2 + 5.5 * (1 - t) ** 1.5)) * (.75 + .25 * t); back = V[:, 0] < -99; foam[back] = (np.exp(-np.maximum(np.abs(V[back, 1]) - 10, 0) / 5) * np.exp((V[back, 0] + 99) / 40))
    bow = np.exp(-((np.abs(V[:, 1]) - hw - (100 - V[:, 0]) * .16) / 1.8) ** 2) * np.clip((V[:, 0] - 45) / 45, 0, 1) * (V[:, 0] < 101); foam = np.maximum(foam, bow * .85)
    at = me.attributes.new("foam", "FLOAT", "POINT"); at.data.foreach_set("value", foam.astype(np.float32))
    o = bpy.data.objects.new("sea", me); K.link(o); o["nofit"] = 1


# ------------------------------------------------------------------ city bus
def hollow(body, inner, cutter=None):
    """Take the shape inner out of body (it is used up)."""
    md = body.modifiers.new("cut", "BOOLEAN"); md.object = inner; md.operation = "DIFFERENCE"; md.solver = "MANIFOLD"; md.material_mode = "TRANSFER"; K.apply(body, "cut")
    bpy.data.objects.remove(inner, do_unlink=True)


def side_prism(pts, y0, y1, m):
    """Cutter with the outline pts = (x, z) between y0 and y1."""
    return K.mesh_obj("cutter", [(p[0], y, p[1]) for y in (y0, y1) for p in pts], [tuple(range(len(pts))), tuple(range(2 * len(pts) - 1, len(pts) - 1, -1))] +
                      [(k, k + len(pts), (k + 1) % len(pts) + len(pts), (k + 1) % len(pts)) for k in range(len(pts))], m, 35)


def rect(x0, x1, z0, z1, r=.05, n=5):
    return rounded([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], r, n)


YELLOW_PLATE = dict(bg=(.72, .50, .03), fg=(0.01, 0.01, 0.012))


@prop("bus", swing=16, yaw=218, tags="Indian city bus with Tamil destination board", cam=dict(dist=7.0, height=1.45, look=(0, 0, .4)), fit=0.94)
@metres(0.20)
def bus():
    car_lights(1.0)
    red, cream = (.40, .012, .010), (.62, .58, .48)
    paint = banded("buspaint", [(0, red), (1.02, cream), (1.12, red), (1.20, cream), (1.235, red), (2.62, cream)], .42, (.25, 1.3), .28, .9)
    blk, soft, alu_ = K.mat("pianoblack", (0.006, 0.006, 0.007), 0, 0.10, coat=1.0, coat_rough=0.02), soft_black(), K.mat("busalu", (.52, .53, .55), 1, .32, wear=.07)
    inside = K.mat("businside", (.36, .37, .36), 0, .6); dark = K.mat("pocket", (0.010, 0.010, 0.012), 0, 0.5); yel = K.mat("busyellow", (.62, .38, .02), 0, .35, coat=.4); under = K.mat("underframe", (.055, .052, .050), .5, .55, bump=(8, .2), wear=.1)
    X, W = 5.5, 1.28
    R_ = lambda z, w, f=0.0, r=0.0: (z, X - f, -X + r, w, .26, .20, .10)   # noqa: E731
    rows = [R_(.34, W - .03, .03), R_(.38, W - .01), R_(1.0, W), R_(1.35, W, .01), R_(2.0, W - .008, .06), R_(2.60, W - .025, .13, .03), R_(2.86, W - .05, .20, .06), R_(2.98, W - .12, .28, .12), R_(3.05, W - .28, .42, .25), R_(3.09, W - .60, .75, .5), R_(3.10, W - 1.0, 1.2, .9)]
    body = zbody(rows, paint, nc=8, ns=30); sk = Skin(body)
    ins = [R_(z, w - .07, f + .07, .07) for z, w, f in ((.95, W, 0), (1.35, W, .01), (2.0, W - .008, .06), (2.60, W - .025, .13), (2.80, W - .06, .2))]
    hollow(body, zbody(ins, inside, nc=5, ns=6))
    # openings: windows both sides, doors on the left (+y) only, windscreen
    wl = [(-4.95, -3.95), (-3.85, -2.75), (-2.65, -1.55), (-1.45, -.70), (.95, 2.05), (2.15, 3.10)]; wr = [(-4.95 + 1.1 * k, -3.95 + 1.1 * k) for k in range(8)] + [(3.95, 4.85)]
    wl = [(a, b) for a, b in wl]; doors = [(-.55, .75), (3.35, 4.55)]
    wz = (1.42, 2.40); tools = [side_prism(rect(a, b, *wz, .07), .9, 1.6, blk) for a, b in wl] + [side_prism(rect(a, b, *wz, .07), -1.6, -.9, blk) for a, b in wr]
    tools += [side_prism(rect(a, b, .44, 2.46, .06), .8, 1.6, blk) for a, b in doors]
    F, FE = FRONT_D, (12, 0, 0); ws = rounded([(-1.10, 1.30, .10), (1.10, 1.30, .10), (1.07, 2.44, .10), (-1.07, 2.44, .10)], n=6)
    t = prism(ws, F, 6.0, 6.9, blk); t.location = FE; tools.append(t)
    carve(body, tools)
    AX = (2.72, -2.85); hz = .505
    carve(body, [cyl(.60, .62, (x, s * 1.10, hz + .02), dark, "Y", 0, 72) for x in AX for s in (-1, 1)])
    gl, gs = pane("carglass", (0.50, 0.56, 0.55)), pane("busside", (.46, .50, .49))
    sk.patch(ws, F, FE, -.012, gl, .15); sk.seam(ws, F, FE, .022, soft, True, .1)
    P, _ = sk.lay([(0, 1.30), (0, 1.9), (0, 2.44)], F, FE, .0); pipe([tuple(p) for p in P], .016, soft, smooth_path=False)
    for s, wins in ((1, wl), (-1, wr)):
        d, e = (0, -s, 0), (0, 9 * s, 0); S = lambda q: [(-p[0] * s, *p[1:]) for p in q]   # noqa: E731,B023
        for a, b in wins:
            q = S(rect(a, b, *wz, .07)); sk.seam(q, d, e, .020, alu_, True, .2, .002); m_ = (a + b) / 2
            zt = wz[0] + .44
            sk.patch(S(rect(a, b, zt + .02, wz[1], .05)), d, e, -.03, gs, .3)
            sk.patch(S(rect(a, m_ + .03, wz[0], zt, .04)), d, e, -.035, gs, .3)
            for q_, r_ in (([(a, zt), (b, zt)], .014), ([(m_, wz[0]), (m_, zt)], .011), ([(a, wz[0] + .15), (b, wz[0] + .15)], .009), ([(a, wz[0] + .29), (b, wz[0] + .29)], .009)):
                P, _ = sk.lay(S(q_), d, e, -.012); pipe([tuple(p) for p in P], r_, alu_, smooth_path=False)
        # skirts, mouldings, hatches, lamps
        for z in (1.02, 1.215):
            sk.seam(S([(-5.2, z), (5.2, z)] if s < 0 else [(-5.2, z), (-.60, z)]), d, e, .013, alu_, False, .4)
            if s > 0:
                sk.seam(S([(.80, z), (3.30, z)]), d, e, .013, alu_, False, .4)
        for a, b in (((-2.0, -.75), (1.0, 1.95), (-5.0, -3.6)) if s > 0 else ((-2.0, -.6), (-.4, 1.0), (1.1, 2.0), (-5.0, -3.6))):
            sk.seam(S(rect(a, b, .46, .94, .03)), d, e, .009, gap(), True, .3)
        louvres(sk, -4.9 * -s, -3.75 * -s, .56, .86, d, e, 7, K.mat("grille", (.10, .10, .105), .4, .45), off=.012)
        for x in (-4.6, -1.0, 1.4, 3.2 if s < 0 else 4.95):
            sk.patch(S(rect(x - .07, x + .07, .965, 1.005, .008)), d, e, .010, K.mat("amber", (.75, .22, .02), 0, .15, coat=1), .1)
        for x in AX:         # wheel arch lips
            pts = [(x + .62 * math.cos(a), hz + .02 + .62 * math.sin(a)) for a in np.linspace(-.22, PI + .22, 40)]; sk.seam(S(pts), d, e, .020, soft, False, .1)
        for x in np.arange(-4.0, 4.5, 1.1):
            sk.seam(S([(x, 2.50), (x, 2.84)]), d, e, .004, gap(), False, .2)
    d, e = (0, -1, 0), (0, 9, 0)
    q = [(1.0, 2.50), (4.6, 2.50), (4.6, 2.86), (1.0, 2.86)]; sk.patch(q, d, e, .006, K.mat("rednote", red, 0, .3, coat=.6), .3); sk.patch([(1.0, 2.50), (4.6, 2.50), (4.6, 2.86), (1.0, 2.86)], d, e, .010, picture("veh_bus_side.png", .35, .3, alpha=True), .3)
    q = rect(-3.10, -1.50, 2.52, 2.84, .03); sk.patch(q, d, e, .006, blk, .3); sk.patch(rect(-3.05, -1.55, 2.54, 2.82, .02), d, e, .012, picture("veh_bus_led_side.png", .2, 0, 3.0), .3)
    # doors: two glazed leaves each, a little inside the body, with steps
    for a, b in doors:
        for k in (0, 1):
            x0 = a + (b - a) / 2 * k + .012; x1 = x0 + (b - a) / 2 - .024; y = W - .055
            for z0, z1 in ((.62, 1.30), (1.38, 2.36)):
                K.box(x1 - x0 - .10, .006, z1 - z0, ((x0 + x1) / 2, y, (z0 + z1) / 2), gs, .001)
            bars([((x0 + .025, y, .46), (x0 + .025, y, 2.44), .05, .035), ((x1 - .025, y, .46), (x1 - .025, y, 2.44), .05, .035)], alu_)
            bars([((x0, y, z), (x1, y, z), .035, h_) for z, h_ in ((.54, .16), (1.34, .08), (2.40, .08))], alu_)
        pipe([((a + b) / 2, W - .05, .46), ((a + b) / 2, W - .05, 2.44)], .017, soft, smooth_path=False)
        K.box(b - a, .5, .04, ((a + b) / 2, W - .36, .52), under, .01); sk.seam([(-p[0], p[1]) for p in rect(a, b, .44, 2.46, .06)], d, e, .018, soft, True, .2)
        pipe([((a + b) / 2 - .5, W - .30, .9), ((a + b) / 2 - .5, W - .30, 2.7)], .018, yel, smooth_path=False)
    # front: destination board, lamps, grille, bumper, plate, wipers, mirrors
    q = rect(-1.02, 1.02, 2.53, 2.83, .05); sk.patch(q, F, FE, .004, blk, .15); sk.patch(rect(-.97, .97, 2.555, 2.805, .02), F, FE, .010, picture("veh_bus_led.png", .2, 0, 3.2), .15); sk.seam(q, F, FE, .014, soft, True, .1)
    for s in (-1, 1):
        q = rounded([(.62 * s, .60, .08), (1.19 * s, .60, .10), (1.21 * s, .90, .08), (.62 * s, .86, .08)], n=6); sk.patch(q, F, FE, .003, blk, .08); sk.seam(q, F, FE, .010, K.chrome(), True, .06)
        for y, r in ((.75, .092), (.97, .092)):
            p, n = sk.hit((12, y * s, .74), F); lamp_round(tuple(p + Vector((.035, 0, 0))), F, r, on=5.0)
        p, n = sk.hit((12, 1.13 * s, .745), F); pillow(.05, .07, .16, tuple(p), K.mat("amberglass", (.85, .26, .02), 0, .12, coat=1, sss=.3, sss_rgb=(1, .4, .05)), 3)
        p, n = sk.hit((12, .95 * s, 2.90), F); pillow(.10, .12, .05, tuple(p), K.mat("amberglass", (.85, .26, .02), 0, .12, coat=1, sss=.3, sss_rgb=(1, .4, .05)), 3)
        P, _ = sk.lay([(.55 * s, 1.27), (.18 * s, 1.95)], F, FE, .035); pipe([tuple(p) for p in P], .012, soft, smooth_path=False); P, _ = sk.lay([(.42 * s - .12, 1.42), (.0 * s + .06 * s, 2.12)], F, FE, .022); pipe([tuple(p) for p in P], .012, soft, smooth_path=False)
        # mirrors on bent arms
        pipe([(X - .22, 1.17 * s, 2.66), (X + .16, 1.27 * s, 2.72), (X + .30, 1.37 * s, 2.62), (X + .30, 1.38 * s, 2.45)], .017, soft); K.rbox(.21, .06, .42, .05, (X + .30, 1.39 * s, 2.24), soft, .02, (0, 0, (PI / 2 - .25) * s), axis="Y"); K.rbox(.175, .004, .37, .04, (X + .268, 1.385 * s, 2.24), mirror_metal(), .001, (0, 0, (PI / 2 - .25) * s), axis="Y")
    louvres(sk, -.55, .55, .66, .92, F, FE, 5, K.mat("grille", (.10, .10, .105), .4, .45), K.chrome(), .014)
    g_ = [[(p[0], p[1], p[2]) for p in [(X + .07 - .10 * (y / 1.3) ** 2 - .35 * max(0, abs(y) - 1.10) ** 1.3 / .12 * .3, y, z) for y in np.linspace(-1.27, 1.27, 33)]] for z in (.30, .33, .50, .53)]
    sheet(g_, .07, K.mat("bumper", (.085, .088, .095), .2, .45, coat=.2), smooth=50, bevel=.012)
    plate_text("TN 00 N 6274", .62, .14, (X + .083, 0, .415), F, **{"bg": YELLOW_PLATE["bg"], "fg": YELLOW_PLATE["fg"]})
    # inside: floor, seats, poles, driver
    fab = K.mat("busseat", (.02, .07, .22), 0, .55, bump=(120, .15)); K.box(10.6, 2.36, .06, (-.05, 0, .97), K.mat("busfloor", (.10, .10, .105), 0, .6), .01)
    with Made() as p:
        K.box(.42, .88, .10, (0, 0, 1.40), fab, .04); K.box(.09, .88, .62, (-.22, 0, 1.70), fab, .04, rot=(0, -.12, 0)); pipe([(-.27, -.42, 1.95), (-.29, -.40, 2.06), (-.29, .40, 2.06), (-.27, .42, 1.95)], .014, yel); bars([((-.0, y, 1.0), (0, y, 1.36), .03) for y in (-.3, .3)], alu_, 8)
    st = baked(p.objs, "seat2")
    for k in range(9):
        x = -4.6 + k * .82
        for s in (-1, 1):
            if s > 0 and (-1.0 < x < 1.1 or x > 2.6):
                continue
            q = st.copy(); K.link(q); q.location = (x, s * .74, 0)
    bpy.data.objects.remove(st, do_unlink=True)
    pipe([(4.35, -.62, 1.0), (4.62, -.62, 1.55)], .04, soft, smooth_path=False); K.torus(.23, .016, (4.60, -.62, 1.60), soft, rot=(0, -.55, 0)); K.box(.46, .5, .12, (3.95, -.62, 1.42), soft, .05); K.box(.12, .5, .66, (3.70, -.62, 1.76), soft, .05, rot=(0, -.12, 0)); K.box(.45, 2.0, .34, (X - .42, 0, 1.12), soft, .08)
    for s in (-1, 1):
        pipe([(-4.8, .42 * s, 2.62), (4.0, .42 * s, 2.62)], .016, yel, smooth_path=False)
        bars([((x, .42 * s, 1.0), (x, .42 * s, 2.75), .032) for x in (-3.4, -1.0, 1.0, 2.9)], yel, 10)
    # roof hatches
    for x in (-2.8, 1.4):
        K.box(.95, .75, .07, (x, 0, 3.13), K.mat("hatch", (.50, .48, .42), 0, .45), .03)
    # wheels and underside
    put_wheels(lambda: steel_wheel(hz, .29, .27, dual=False), [(AX[0], -1.10, hz, .2), (AX[0], 1.10, hz, .5), (AX[1], -1.10, hz, .8), (AX[1], 1.10, hz, 1.1)])
    K.box(9.6, 1.5, .25, (-.1, 0, .52), under, .05)
    for x in AX:
        cyl(.08, 2.0, (x, 0, hz), under, "Y")
    for s in (-1, 1):
        K.box(.02, .40, .34, (AX[1] - .72, 1.06 * s, .34), K.rubber(), .004); K.box(.02, .32, .26, (AX[0] - .72, 1.06 * s, .36), K.rubber(), .004)


# ------------------------------------------------------------------ lorry
@prop("truck", swing=16, yaw=-38, tags="decorated Indian lorry, goods carrier", cam=dict(dist=7.0, height=1.5, look=(0, 0, .4)), fit=0.99)
@metres(0.24)
def truck():
    car_lights(1.0)
    orange = car_paint("truckcab", (.50, .095, .006), .05, .36, dust=1.5, z0=.60, z1=1.9, coat=.75, peel=2.0); yel, green, redp = worn_paint("tkyellow", (.62, .39, .025)), worn_paint("tkgreen", (.02, .16, .07)), worn_paint("tkred", (.38, .022, .016))
    soft, chrome, blk = soft_black(), K.chrome(), K.mat("pianoblack", (0.006, 0.006, 0.007), 0, 0.10, coat=1.0, coat_rough=0.02); fr = road_dirt("chassis", (.040, .038, .038), .60); steel = K.steel(); dark = K.mat("pocket", (0.010, 0.010, 0.012), 0, 0.5)
    alu_ = K.mat("busalu", (.52, .53, .55), 1, .32, wear=.07); wood = K.mat("tkwood", (.16, .075, .035), 0, .6, bump=(14, .3)); amberg = K.mat("amberglass", (.85, .26, .02), 0, .12, coat=1, sss=.3, sss_rgb=(1, .4, .05))
    X, W = 4.0, 1.14
    R_ = lambda z, w, f=0.0: (z, X - f, X - 1.95, w, .20, .10, .07)   # noqa: E731
    rows = [R_(.78, W - .02, .03), R_(.82, W), R_(1.35, W + .005), R_(1.72, W, .02), R_(2.2, W - .03, .12), R_(2.58, W - .07, .22), R_(2.70, W - .12, .30), R_(2.77, W - .26, .45), R_(2.79, W - .6, .75)]
    cab = zbody(rows, orange, ns=20); sk = Skin(cab); hollow(cab, zbody([(z, X - f - .07, X - 1.88, w - .07, .14, .05, .05) for z, w, f in ((1.12, W, 0), (1.72, W, .02), (2.2, W - .03, .12), (2.60, W - .08, .23))], K.mat("cabliner", (.17, .155, .135), 0, .7), nc=5, ns=6))
    F, FE = FRONT_D, (9, 0, 0); ws = rounded([(-1.00, 1.74, .08), (1.00, 1.74, .08), (.95, 2.46, .08), (-.95, 2.46, .08)], n=6); dw = rounded([(X - 1.30, 1.66, .05), (X - .28, 1.66, .06), (X - .40, 2.40, .07), (X - 1.30, 2.44, .06)], n=6)
    t = prism(ws, F, 4.2, 5.6, blk); t.location = FE; carve(cab, [side_prism(dw, -1.5, 1.5, K.mat("fritblack", (0.010, 0.010, 0.011), 0, 0.45, spec=.35)), t]); hz, AXF = .505, 2.98
    carve(cab, [cyl(.62, 3.0, (AXF, 0, hz + .02), dark, "Y", 0, 72)])
    sk.patch(ws, F, FE, -.010, pane("carglass", (0.50, 0.56, 0.55)), .12); sk.seam(ws, F, FE, .020, soft, True, .08); P, _ = sk.lay([(0, 1.74), (0, 2.46)], F, FE); pipe([tuple(p) for p in P], .013, soft, smooth_path=False)
    for s in (1, -1):
        d, e = (0, s, 0), (0, -9 * s, 0); S = lambda q: [(p[0] * s, *p[1:]) for p in q]   # noqa: E731,B023
        sk.patch(S(dw), d, e, -.012, pane("sideglass", (0.60, 0.65, 0.64)), .2); sk.seam(S(dw), d, e, .014, soft, True, .08)
        sk.seam(S(rounded([(X - 1.42, 1.12, .04), (X - .60, 1.12, .3), (X - .20, 1.35, .15), (X - .20, 1.72, .1), (X - .36, 2.52, .06), (X - 1.42, 2.54, .05)], n=6)), d, e, .010, gap(), True, .1)
        # painted flashes on the door
        sk.patch(S(rounded([(X - 1.38, 1.50, .02), (X - .24, 1.50, .02), (X - .24, 1.40, .02), (X - .75, 1.40, .2), (X - 1.38, 1.22, .02)], n=5)), d, e, .004, yel, .1); sk.patch(S(rounded([(X - 1.38, 1.18, .02), (X - .80, 1.35, .2), (X - .24, 1.36, .02), (X - .24, 1.33, .02), (X - .80, 1.31, .2), (X - 1.38, 1.13, .02)], n=5)), d, e, .004, green, .1)
        P, _ = sk.lay(S([(X - 1.28, 1.60), (X - 1.10, 1.60)]), d, e, .025); pipe([tuple(p) for p in P], .013, chrome, smooth_path=False)
        P, _ = sk.lay(S([(X - 1.52, 1.25), (X - 1.52, 2.35)]), d, e, .05); pipe([tuple(p) for p in P], .013, alu_, smooth_path=False)
        for z, x in ((.52, X - 1.22), (.86, X - 1.24)):
            K.box(.40, .20, .035, (x + .28 if z < .6 else x, -(W - .06) * s, z), fr, .01) if z < .6 else None
        # mirror
        pipe([(X - .22, -(W - .02) * s, 2.30), (X + .10, -(W + .20) * s, 2.32), (X + .10, -(W + .22) * s, 1.85), (X - .14, -(W + .0) * s, 1.70)], .013, soft); K.rbox(.20, .05, .36, .04, (X + .10, -(W + .22) * s, 2.08), soft, .015, (0, 0, (PI / 2 - .3) * -s), axis="Y"); K.rbox(.17, .004, .32, .03, (X + .072, -(W + .213) * s, 2.08), mirror_metal(), .001, (0, 0, (PI / 2 - .3) * -s), axis="Y")
    # front: visor board, grille, lamps, bumper
    M = basis(F, (X - .03, 0, 2.66))
    K.box(.10, 2.28, .40, (X - .13, 0, 2.70), yel, .03, rot=(0, .10, 0)); o = K.quad(2.20, .345, (X - .073, 0, 2.70), picture("veh_truck_visor.png", .62)); o.rotation_euler = (0, .10, PI / 2)
    for y in np.linspace(-.95, .95, 5):
        pillow(.09, .10, .06, (X - .14, y, 2.925), amberg if abs(y) > .1 else K.mat("greenlens", (.03, .40, .10), 0, .12, coat=1), 3)
    q = rounded([(-.78, 1.02, .05), (.78, 1.02, .05), (.78, 1.52, .06), (-.78, 1.52, .06)], n=5); sk.patch(q, F, FE, .003, dark, .1); sk.seam(q, F, FE, .018, chrome, True, .1)
    for k in range(7):
        P, _ = sk.lay(resample([(-.76, 1.06 + k * .07), (.76, 1.06 + k * .07)], .2), F, FE, .014); ribbon([tuple(p) for p in P], .042, .012, alu_ if k % 2 else K.mat("grille", (.10, .10, .105), .4, .45), side=(.5, 0, 1))
    lay_text(sk, "SPEED 40 KM", .085, F, FE, (-.55, 1.62), K.mat("tktext", (.70, .66, .55), 0, .4), .006, depth=.002); lay_text(sk, "NATIONAL PERMIT", .085, F, FE, (.45, 1.62), K.mat("tktext", (.70, .66, .55), 0, .4), .006, depth=.002)
    for s in (-1, 1):
        p, n = sk.hit((9, .94 * s, 1.25), F); lamp_round(tuple(p + Vector((.05, 0, 0))), F, .115, yel, on=5.0, depth=.3); pillow(.06, .13, .07, tuple(p + Vector((.02, 0, .20))), amberg, 3)
        P, _ = sk.lay([(.55 * s, 1.72), (.12 * s, 2.20)], F, FE, .03); pipe([tuple(p) for p in P], .012, soft, smooth_path=False)
    bm_ = K.mat("tkbumper", (.55, .36, .02), 0, .36, coat=.5); K.box(.14, 2.34, .30, (X + .10, 0, .72), bm_, .03); K.box(.03, 2.20, .05, (X + .175, 0, .84), redp, .008); K.box(.03, 2.20, .05, (X + .175, 0, .60), redp, .008); K.box(.5, .9, .14, (X - .15, 0, .72), fr, .02)
    plate_text("TN 00 AQ 5190", .60, .15, (X + .180, 0, .72), F, YELLOW_PLATE["bg"], YELLOW_PLATE["fg"])
    for s in (-1, 1):
        K.box(.05, .20, .12, (X + .18, .82 * s, .72), amberg, .015)
        pipe([(X + .10, 1.10 * s, .86), (X + .10, 1.10 * s, 1.45)], .010, chrome, smooth_path=False); K.sphere(.028, (X + .10, 1.10 * s, 1.47), redp, seg=24)
    # inside of the cab
    K.point((X - .9, 0, 2.45), 1.8, (1, .97, .92), .10)
    for y in (-.55, .55):
        K.box(.5, .55, .16, (X - 1.15, y, 1.45), K.mat("tkseat", (.26, .05, .035), 0, .6), .05); K.box(.14, .55, .65, (X - 1.45, y, 1.82), K.mat("tkseat", (.26, .05, .035), 0, .6), .05)
    K.box(.35, 2.0, .30, (X - .40, 0, 1.52), soft, .06); K.torus(.24, .016, (X - .68, -.55, 1.82), soft, rot=(0, -.7, 0))
    # ---- cargo body with painted panels, posts and a roped cover
    x0, x1, zf, zt, w = -4.35, 1.88, 1.16, 2.62, 1.22
    K.box(x1 - x0, 2 * w, .14, ((x0 + x1) / 2, 0, zf), wood, .02); K.box(x1 - x0 + .06, 2 * w + .06, .09, ((x0 + x1) / 2, 0, zf - .03), redp, .015)
    K.box(x1 - x0, 2 * w - .10, zt - zf, ((x0 + x1) / 2, 0, (zt + zf) / 2), wood, .02)
    pic_ = picture("veh_truck_side.png", .52, .12); L = x1 - x0; h = zt - zf
    for s in (-1, 1):
        o = K.quad(L, h, ((x0 + x1) / 2, s * (w - .045), (zt + zf) / 2 + .01), pic_)
        if s > 0:
            o.rotation_euler = (0, 0, PI)
        bars([((x0 + L * k / 6, s * (w - .01), zf), (x0 + L * k / 6, s * (w - .01), zf + h * (1 - 124 / 560) if 0 < k < 6 else zt - .02), .085, .09) for k in range(7)], yel); hr = zf + h * (1 - 124 / 560)      # the lettered board on top runs through
        bars([((x0, s * (w - .02), z), (x1, s * (w - .02), z), .05, .06) for z in (zt, hr, zf + .06)], yel)
        for k in range(6):
            for a in (.18, .82):
                x = x0 + L * (k + a) / 6; pipe([(x - .03, s * (w + .035), zf + .02), (x - .03, s * (w + .06), zf - .06), (x + .03, s * (w + .06), zf - .06), (x + .03, s * (w + .035), zf + .02)], .008, steel)
    # crown over the cab
    K.box(.10, 2 * w, .95, (x1 + .03, 0, 2.55), wood, .02); q = K.box(.05, 2 * w, .30, (x1 + .10, 0, 3.0), yel, .02)
    tarp = tarp_cloth(); rnd = np.random.default_rng(4); g_ = []
    ph = rnd.uniform(0, 6, 8)
    for i in range(81):
        x = x0 - .02 + (L + .02) * i / 80; row = []
        for j in range(41):
            v = -1 + j / 20; a = abs(v); e_ = 1 - .75 * max(0, abs(2 * i / 80 - 1) - .82) / .18
            top = zt + .10 + .48 * e_ * (1 - max(0, (a - .1) / .9) ** 2.6) + .035 * math.sin(x * 2.1 + ph[0]) * math.cos(v * 3 + ph[1]) + .025 * math.sin(x * 4.7 + v * 5 + ph[2]); y = (w + .035) * math.copysign(min(1, a / .92) ** .9, v)
            if a > .92:
                top = zt + .07 - (a - .92) / .08 * (.055 + .025 * math.sin(x * 5 + ph[3]) + .015 * math.sin(x * 11)); y = math.copysign(w + .045 + .012 * math.sin(x * 9 + ph[4]), v)
            pull = .035 * max(0, math.cos((x - x0) / L * 6 * TAU / 1 * .5)) ** 12; row.append((x, y, top - pull * (a < .92)))
        g_.append(row)
    sheet(g_, .012, tarp, smooth=70); rope = K.mat("rope", (.42, .33, .18), 0, .8)
    for k in range(1, 6):
        x = x0 + L * k / 6 + .02; i = int(80 * k / 6 + .3); pipe([(p[0], p[1] * 1.01, p[2] + .012) for p in g_[i][::1]], .012, rope, smooth_path=False); [pipe([(x, s * (w + .060), zt - .02), (x + .10, s * (w + .060), zf - .05)], .009, rope, smooth_path=False) for s in (-1, 1)]
    # chassis, tank, battery, tyres
    for s in (-1, 1):
        K.box(8.0, .09, .26, (-.15, .42 * s, .90), fr, .01)
        K.box(.10, .10, .20, (1.4, .95 * s, 1.02), fr, .01)
        bars([((-.2 + a, 1.08 * s, .45), (-.2 + a, 1.08 * s, 1.08), .05) for a in (-.7, .7)] + [((-1.05, 1.10 * s, z), (.65, 1.10 * s, z), .03, .10) for z in (.50, .72)], alu_)
        for x in (-2.02 + .72, -3.35 - .72):
            K.box(.02, .56, .50, (x if x < -3 else x + .02, .92 * s, .62), K.rubber(), .004) if x < -3 else None
        mudguard((AXF, hz), .63, .34, -5, 185, soft, y0=.98 * s, drop=.05)
        for k in range(6):
            K.box(1.2 - k * .17, .08, .016, (-2.68, .62 * s, .62 + k * -.017), fr, .003)
    tank = K.extrude(K.rrect_pts(.56, .52, .10), 1.15, K.mat("tkalu", (.50, .51, .53), 1, .30, wear=.07), .02, (1.05, -.86, .72), (PI / 2, 0, PI / 2)); cyl(.05, .05, (1.35, -1.0, 1.0), steel); [K.box(.04, .60, .56, (x, -.86, .72), fr, .01) for x in (.72, 1.38)]
    K.box(.60, .40, .42, (1.15, .88, .72), fr, .03)
    put_wheels(lambda: steel_wheel(hz, .29, .26, col=road_dirt("tkwheel", (.36, .025, .015), .45), hub=K.mat("tkhub", (.60, .40, .03), .1, .4), dual=False), [(AXF, -1.02, hz, .2), (AXF, 1.02, hz, .5)])
    put_wheels(lambda: steel_wheel(hz, .29, .26, col=road_dirt("tkwheel", (.36, .025, .015), .45), hub=K.mat("tkhub", (.60, .40, .03), .1, .4), dual=True), [(-2.02, -1.06, hz, .4), (-2.02, 1.06, hz, .5), (-3.32, -1.06, hz, .9), (-3.32, 1.06, hz, .5)])
    for x in (AXF, -2.02, -3.32):
        cyl(.09, 2.0, (x, 0, hz), fr, "Y")
    K.box(.06, 2.3, .14, (-4.38, 0, .70), bm_, .01)


# ------------------------------------------------------------------ auto rickshaw
@prop("auto", swing=18, yaw=216, tags="Indian yellow and green auto rickshaw", cam=dict(height=1.7), fit=0.88)
@metres(0.95)
def auto():
    car_lights(.9)
    green = K.mat("autogreen", (.012, .125, .035), .1, .28, coat=1, coat_rough=.03); yel = K.mat("autoyellow", (.68, .40, .012), 0, .30, coat=.9, coat_rough=.04); vinyl = K.mat("autovinyl", (.66, .39, .015), 0, .46, bump=(300, .12), wear=.06, coat=.15)
    soft, chrome, steel, blk = soft_black(), K.chrome(), K.steel(), K.mat("satinblack", (0.020, 0.021, 0.024), 0.3, 0.36, coat=.3, wear=.05); dark = K.mat("pocket", (0.010, 0.010, 0.012), 0, 0.5); seat_m = K.mat("autoseat", (.030, .030, .034), 0, .5, bump=(400, .15)); alu_ = alu()
    # front shield: a sheet bent around the nose; v = -1 .. 1 from side to side
    def nose(z, v):
        k = max(0, min(1, (z - .34) / .68)); xf = 1.13 - .17 * k ** 1.5; w = .34 + .23 * k ** .75; xe = .46
        a = v * PI / 2; c_ = abs(math.cos(a)) ** .72; s_ = math.copysign(abs(math.sin(a)) ** .80, a)
        return (xe + (xf - xe) * c_, w * s_, z)
    zs = [.32, .34, .38, .45, .55, .65, .75, .85, .93, .99, 1.02]
    sh = sheet([[nose(z, j / 24) for j in range(-24, 25)] for z in zs], .018, green, smooth=70, bevel=.004); sk = Skin(sh); F, FE = FRONT_D, (4, 0, 0)
    pipe([nose(1.02, j / 24) for j in range(-24, 25)], .014, soft); pipe([nose(.325, j / 24) for j in range(-24, 25)], .013, soft)
    # windscreen in its frame, leaning back
    def scr(u, v):
        z = 1.03 + .52 * u; xc = .945 - .30 * u; w = .555 - .015 * u; a = v * 1.18
        return (xc - .20 * (1 - math.cos(a)) / (1 - math.cos(1.18)), w * math.sin(a) / math.sin(1.18), z)
    sheet([[scr(i / 8, j / 16) for j in range(-16, 17)] for i in range(9)], 0, pane("carglass", (0.50, 0.56, 0.55)), smooth=80)
    edge = [scr(0, j / 16) for j in range(-16, 17)] + [scr(i / 8, 1) for i in range(1, 8)] + [scr(1, j / 16) for j in range(16, -17, -1)] + [scr(i / 8, -1) for i in range(7, 0, -1)]
    pipe(edge, .013, soft, closed=True, smooth_path=False); pipe([scr(.02, .0), scr(.5, -.12), scr(.62, -.16)], .005, soft)
    sheet([[tuple(Vector(scr(.80 + .20 * i / 3, j / 16)) + Vector((.004, 0, .002))) for j in range(-15, 16)] for i in range(4)], 0, picture("veh_auto_band.png", .4, .3), uv=True, smooth=80)
    # nose details: lamp, indicators, grille slots, plate, wipers, stripe
    p, _ = sk.hit((4, 0, .80), F); lamp_round((p.x + .050, 0, .80), F, .083, blk, on=5.0, depth=.7)
    for s in (-1, 1):
        p, n = sk.hit((4, .245 * s, .80), F); K.torus(.036, .006, tuple(p + n * .004), chrome, rot=tuple(n.to_track_quat("Z", "Y").to_euler()), seg=48); pillow(.066, .066, .05, tuple(p + n * .006), K.mat("amberglass", (.85, .26, .02), 0, .12, coat=1, sss=.3, sss_rgb=(1, .4, .05)), 2.4, rot=tuple(n.to_track_quat("Z", "Y").to_euler()))
        q = rounded([(.07 * s, .965, .01), (.44 * s, .965, .01), (.44 * s, .925, .01), (.07 * s, .925, .01)], n=3); sk.patch(q, F, FE, .0015, yel, .03)
    for k in range(3):
        sk.patch(rounded([(-.14, .53 + k * .032, .007), (.14, .53 + k * .032, .007), (.14, .546 + k * .032, .007), (-.14, .546 + k * .032, .007)], n=4), F, FE, .001, dark, .02)
    p, _ = sk.hit((4, 0, .655), F); plate_text("TN 00 CQ 3318", .27, .075, (p.x + .010, 0, .655), F, YELLOW_PLATE["bg"], YELLOW_PLATE["fg"])
    # front wheel and its guard
    HR = .205
    def whl():
        tyre(HR, .10, .115, 40, "zig"); g = K.lathe([(.120, .040), (.124, .046), (.118, .050), (.108, .038), (.100, .020), (.060, .010), (.045, .030), (.030, .034), (0, .034)], m=K.mat("autorim", (.40, .41, .42), .7, .35, wear=.08), rot=(PI / 2, 0, 0), smooth=40)
        K.lathe([(.120, -.040), (.100, -.02), (.0, -.02)], m=K.mat("autorim", (.40, .41, .42), .7, .35, wear=.08), rot=(PI / 2, 0, 0))
        for k in range(4):
            cyl(.0075, .012, (.078 * math.cos(k * PI / 2 + .4), -.016, .078 * math.sin(k * PI / 2 + .4)), steel, "Y", .001, 6)
    FX, RX, RY = .86, -.74, .565
    put_wheels(whl, [(FX, -.001, HR, .2), (RX, -RY, HR, .4), (RX, RY, HR, .9)])
    mudguard((FX, HR), HR + .035, .15, 8, 172, blk, drop=.35); pipe([(FX, .075, HR), (FX - .02, .085, .36), (.80, .03, .52)], .017, blk); cyl(.03, .17, (FX, 0, HR), blk, "Y")
    # floor, side sills
    K.box(1.06, 1.02, .035, (-.07, 0, .335), blk, .01); K.extrude([(nose(.33, j / 24)[0] - .015, nose(.33, j / 24)[1] * .96) for j in range(-24, 25)], .03, blk, .004, (0, 0, .338)); K.box(1.3, .9, .10, (-.2, 0, .29), blk, .02)
    for s in (-1, 1):
        K.box(.95, .035, .075, (.02, .555 * s, .335), green, .012); K.box(.62, .10, .012, (.02, .60 * s, .372), alu_, .003)
    # rear tub
    W = .64
    rows = [(.36, -.33, -1.22, W - .03, .06, .16), (.38, -.32, -1.24, W - .01, .06, .17), (.60, -.315, -1.265, W, .06, .18), (.86, -.33, -1.275, W, .06, .18), (.955, -.345, -1.27, W - .005, .06, .18), (.975, -.36, -1.255, W - .02, .06, .17)]
    tub = zbody(rows, green, ns=24); tk = Skin(tub); hollow(tub, zbody([(z, -.2, -1.16, W - .05, .05, .12) for z in (.58, .75, 1.10)], seat_m, nc=4, ns=4))
    carve(tub, [cyl(.262, .30, (RX, .60 * s, HR + .02), dark, "Y", 0, 64) for s in (-1, 1)])
    for s in (1, -1):
        d, e = (0, s, 0), (0, -4 * s, 0); S = lambda q: [(p[0] * s, *p[1:]) for p in q]   # noqa: E731,B023
        tk.seam(S([(RX + .275 * math.cos(a), HR + .02 + .275 * math.sin(a)) for a in np.linspace(.35, PI - .35, 40)]), d, e, .011, soft, False, .03)
        tk.patch(S(rounded([(-.37, .80, .01), (-1.07, .80, .01), (-1.07, .74, .01), (-.37, .74, .01)], n=3)), d, e, .0015, yel, .05)
        tk.seam(S([(-.37, .90), (-1.07, .90)]), d, e, .006, green, False, .05); louvres(tk, -1.075 * s, -1.02 * s, .46, .66, d, e, 6, blk, off=.004)
        tk.patch(S(rect(-1.10, -1.04, .70, .725, .004)), d, e, .003, K.mat("tail", (0.30, 0.004, 0.006), 0, 0.12, coat=1, coat_rough=0.02), .03)
        pipe([(-.345, .60 * s * -1, .97), (-.325, .60 * s * -1, 1.2), (-.33, .585 * s * -1, 1.55)], .015, blk)      # middle post
    t_ = lambda s: lay_text(tk, "TN 00 CQ 3318", .055, (0, s, 0), (0, -4 * s, 0), (-.56 * s, .845), K.mat("lettercream", (.75, .70, .50), 0, .4), .003, depth=.001)   # noqa: E731
    t_(-1); t_(1)
    # passenger seat, backrest, driver's seat, bars
    pillow(.46, 1.10, .15, (-.62, 0, .66), seat_m, 5); pillow(.12, 1.10, .44, (-.90, 0, .92), seat_m, 5, (0, -.16, 0))
    for y in (-.28, 0, .28):
        pipe([(-.41, y, .735), (-.62, y, .741), (-.82, y, .735)], .003, dark)
    pillow(.32, .62, .10, (.22, 0, .635), seat_m, 5); K.box(.28, .50, .28, (.20, 0, .46), blk, .03); pillow(.07, .50, .20, (.03, 0, .84), seat_m, 5); pipe([(.03, -.22, .62), (.02, -.22, .84), (.02, .22, .84), (.03, .22, .62)], .010, blk)
    pipe([(-.18, -.50, .36), (-.18, -.50, .98), (-.18, .50, .98), (-.18, .50, .36)], .013, blk)
    # handlebar, meter, mirrors, dashboard
    pipe([(.82, 0, .50), (.68, 0, .98)], .026, blk, smooth_path=False); pipe([(.60, -.30, 1.02), (.68, -.14, 1.0), (.68, .14, 1.0), (.60, .30, 1.02)], .012, blk)
    for s in (-1, 1):
        pipe([(.63, -.24 * s, 1.013), (.592, -.325 * s, 1.022)], .018, K.rubber(), smooth_path=False)
        pipe([nose(1.0, .72 * s), tuple(Vector(nose(1.0, .72 * s)) + Vector((.06, .10 * s, .10))), tuple(Vector(nose(1.0, .72 * s)) + Vector((.07, .15 * s, .20)))], .006, blk); q = Vector(nose(1.0, .72 * s)) + Vector((.07, .15 * s, .25)); pillow(.04, .12, .15, tuple(q), blk, 3.2); K.rbox(.105, .003, .135, .03, tuple(q + Vector((-.0195, 0, 0))), mirror_metal(), .001, (0, 0, PI / 2), axis="Y")
    K.box(.10, .16, .11, (.70, .36, 1.12), blk, .015); K.quad(.12, .06, (.648, .36, 1.13), K.glow("meter", (1, .08, .03), 1.2), (0, 0, -PI / 2)); pipe([(.70, .36, 1.07), (.72, .40, .98)], .012, blk)
    K.box(.12, .84, .05, (.78, 0, .985), blk, .02)
    # hood: cloth over three hoops, hanging down as a back wall and side flaps
    def hood(u, v):
        x = .625 - 1.80 * u; sag = .010 * abs(math.sin(u * PI * 3.0)) ; zc = 1.585 + .055 * math.sin(PI * min(1, u * 1.1 + .05)) - .02 * u; a = v * PI / 2
        w = .600 + .035 * min(1, u * 3); y = w * math.copysign(abs(math.sin(a)) ** .62, a); return (x, y, zc - sag - .175 * (1 - abs(math.cos(a)) ** .45))
    sheet([[hood(i / 48, j / 24) for j in range(-24, 25)] for i in range(49)], .012, vinyl, smooth=80)
    trim = K.mat("autotrim", (.014, .015, .017), 0, .45, coat=.2)
    for u in (0, 1 / 3, 2 / 3, 1):
        pipe([tuple(Vector(hood(u, j / 24)) + Vector((0, 0, .004))) for j in range(-24, 25)], .011 if u in (0, 1) else .007, trim if u in (0, 1) else vinyl, smooth_path=False)
    for s in (-1, 1):
        pipe([hood(i / 48, s) for i in range(49)], .011, trim, smooth_path=False)
        pipe([scr(1, s), hood(.0, s * .9)], .013, soft, smooth_path=False); pipe([scr(0, s), tuple(Vector(nose(1.02, .93 * s)))], .013, soft, smooth_path=False)
        # side flap behind the seat with its little window
        g_ = [[(-.80 - .40 * a - .02 * b, s * (.634 + .006 * math.sin(a * 9)), .965 + (1.44 - .965) * b) for a in [i / 12 for i in range(13)]] for b in [j / 10 for j in range(11)]]
        fp = sheet(g_, .008, vinyl, smooth=80, offset=0); fk = Skin(fp); d, e = (0, -s, 0), (0, 4 * s, 0); q = [(-p[0] * s, p[1]) for p in rounded([(-.90, 1.10, .05), (-1.12, 1.10, .05), (-1.12, 1.32, .05), (-.90, 1.32, .05)], n=6)]
        fk.patch(q, d, e, .006, K.mat("celluloid", (.10, .11, .10), 0, .12, coat=1), .03); fk.seam(q, d, e, .006, trim, True, .03); pipe([(-.80, s * .634, .965), (-.82, s * .634, 1.44)], .009, trim, smooth_path=False)
        pipe([(-1.20, s * .634, .965), (-1.18, s * .634, 1.45)], .013, trim, smooth_path=False)
    sheet([[tuple(Vector((-1.215, hood(1, v)[1] * .985, .965)).lerp(Vector(hood(1, v)) + Vector((.012, 0, -.004)), b)) for v in np.linspace(-1, 1, 33)] for b in [j / 8 for j in range(9)]], .008, vinyl, smooth=80)


# ------------------------------------------------------------------ petrol pump
def pump_nozzle(cover, M, hose=True):
    """Filling nozzle standing upright: spout on top bending towards -y... towards +y (into the pump), grip below, hose joint at the lower end."""
    body_m, steel = cast("nozzlealu", (.46, .47, .49), .34, 500, .05), K.steel(); blk = soft_black()
    with Made() as p:
        pipe([(0, .005, .075), (0, .010, .150), (0, .055, .215), (0, .125, .245), (0, .165, .250)], 1.0, K.mat("spout", (.55, .56, .58), 1, .22, wear=.06), radii=[.0135, .0120, .0110, .0105, .0105])
        hullx([(-.115, 0, .016, .017, 2.6), (-.105, 0, .021, .022, 2.8), (-.02, .0, .021, .023, 2.8), (.03, .004, .030, .034, 2.8), (.075, .004, .030, .034, 2.8), (.098, .003, .020, .022, 2.4), (.104, .002, .012, .014, 2.2)], cover, 32, 6).matrix_basis = Matrix(((0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1)))
        cyl(.024, .014, (0, -.036, .052), body_m, "Y", .004); K.bolt((0, -.045, .052), .009, "Y"); cyl(.019, .030, (0, .004, .110), body_m, "Z", .004)
        ribbon([(0, -.020, .030), (0, -.055, .010), (0, -.062, -.050), (0, -.050, -.110), (0, -.016, -.120)], .017, .008, blk, side=(1, 0, 0), smooth=60)       # guard
        ribbon([(0, -.026, .018), (0, -.040, -.010), (0, -.038, -.055), (0, -.030, -.085)], .011, .005, steel, side=(1, 0, 0), smooth=60)                           # trigger
        cyl(.0165, .045, (0, 0, -.135), body_m, "Z", .004); cyl(.0185, .020, (0, 0, -.155), steel, "Z", .003, 6)
    for o in p.objs:
        o.matrix_basis = M @ o.matrix_basis
    return M @ Vector((0, 0, -.165))


@prop("fuel", swing=22, yaw=-24, tags="petrol pump dispenser with nozzles", cam=dict(height=1.6), fit=0.9)
@metres(0.95)
def fuel():
    white = K.mat("pumpwhite", (.66, .67, .67), 0, .30, coat=.6, wear=.05); org = K.mat("pumporange", (.68, .13, .010), 0, .28, coat=.9, coat_rough=.05); navy = K.mat("pumpnavy", (.010, .030, .10), .1, .30, coat=.8)
    steel, soft, blk, alu_ = K.steel(), soft_black(), K.black_glass(), K.mat("busalu", (.52, .53, .55), 1, .32, wear=.07); dark = K.mat("pocket", (0.010, 0.010, 0.012), 0, 0.5); con = K.mat("kerb", (.36, .355, .34), 0, .8, bump=(14, .35))
    y0 = -.27                          # front face
    K.rbox(1.35, .92, .14, .05, (0, 0, -.07), con, .02); K.rbox(1.36, .93, .035, .05, (0, 0, -.135), K.mat("tkyellow", (.66, .42, .02), 0, .32, coat=.7), .01)
    K.box(.92, .50, .10, (0, 0, .05), dark, .01)
    K.rbox(.96, .54, .74, .035, (0, 0, .47), white, .010)                 # pump housing
    K.box(.90, .50, .42, (0, .02, 1.05), navy, .01)                       # nozzle bay
    for s in (-1, 1):
        K.rbox(.075, .54, .46, .02, (s * .4425, 0, 1.055), white, .008)
    K.rbox(.96, .54, .60, .035, (0, 0, 1.58), white, .010); K.rbox(1.02, .60, .19, .05, (0, 0, 1.975), org, .018); K.rbox(.90, .48, .05, .04, (0, 0, 2.085), white, .015)
    K.box(.965, .545, .018, (0, 0, .846), org, .004); K.box(.965, .545, .018, (0, 0, 1.284), org, .004)
    # display
    K.rbox(.80, .020, .50, .03, (0, y0 - .004, 1.595), blk, .006, axis="Y"); K.quad(.745, .433, (0, y0 - .0155, 1.605), picture("veh_fuel_face.png", .22, .25, 1.15))
    K.quad(.86, .156, (0, -.3015, 1.975), picture("veh_fuel_top.png", .3, .5))
    # keypad beside / card slot under the display
    for k in range(4):
        K.rbox(.040, .010, .014, .004, (-.09 + k * .06, y0 - .017, 1.363), alu_, .002, axis="Y")
    # lower door with print, lock, vents, screws
    o = K.extrude(K.rrect_pts(.84, .62, .02), .012, white, .004, (0, y0 - .003, .47), (PI / 2, 0, 0)); K.quad(.42, .42, (0, y0 - .0105, .48), picture("veh_fuel_door.png", .32, .4, alpha=True))
    pipe([(-.42, y0 - .001, .785), (.42, y0 - .001, .785), (.42, y0 - .001, .155), (-.42, y0 - .001, .155)], .0028, gap(), closed=True, smooth_path=False)
    cyl(.018, .012, (.365, y0 - .012, .47), steel, "Y", .003); K.box(.004, .004, .016, (.365, y0 - .019, .47), dark, .001)
    for k in range(6):
        K.rbox(.16, .008, .008, .004, (.28, y0 - .010, .22 + k * .017), dark, .002, axis="Y")
    K.rbox(.17, .005, .075, .006, (.27, y0 - .010, .66), alu_, .001, axis="Y")
    for k in range(3):
        K.box(.13 - .03 * k, .002, .006, (.265 - .015 * k, y0 - .0135, .678 - k * .016), dark, 0)
    for x in (-.40, .40):
        for z in (.18, .76):
            cyl(.0085, .006, (x, y0 - .011, z), steel, "Y", .002, 24)
    # nozzles in their boots, hoses looping out to the sides and up to the head
    hose = K.mat("hose", (.016, .016, .018), 0, .42, bump=(200, .05), coat=.2)
    for s, col, tone in ((-1, K.mat("nozgreen", (.012, .17, .05), 0, .36, coat=.4), "PETROL"), (1, K.mat("nozblue", (.012, .05, .22), 0, .36, coat=.4), "DIESEL")):
        x = s * .205
        K.rbox(.20, .030, .36, .04, (x, y0 + .040, 1.065), soft, .010, axis="Y"); K.rbox(.12, .05, .115, .03, (x, y0 + .020, 1.180), dark, .01, axis="Y"); K.rbox(.075, .075, .030, .015, (x, y0 - .005, .925), soft, .008)
        end = pump_nozzle(col, Matrix.Translation((x, y0 - .055, 1.055)) @ Matrix.Rotation(-.10, 4, "X"))

        X = s * .53
        pipe([tuple(end + Vector((0, .001, .02))), tuple(end), (x + s * .015, y0 - .075, .74), (x + s * .12, y0 - .13, .42), (x + s * .27, y0 - .10, .33), (X + s * .115, y0 + .06, .62), (X + s * .115, -.02, 1.20), (X + s * .075, -.005, 1.62), (X + s * .035, 0, 1.76)], .0165, hose, res=14)
        cyl(.030, .06, (s * .495, 0, 1.775), alu_, "X", .006); pipe([(s * .50, 0, 1.775), (X + s * .012, 0, 1.775), (X + s * .035, 0, 1.755)], .022, steel)

        K.text(tone, .036, .002, K.mat("pumpprint", (.80, .80, .78), 0, .4), (s * .095, y0 - .0125, .815), font="black"); K.rbox(.172, .008, .050, .010, (s * .095, y0 - .008, .815), col, .002, axis="Y")
    # beacon lamp and price holder on top
    K.box(.28, .012, .014, (0, -.302, 1.872), alu_, .003)


# ------------------------------------------------------------------ helicopter
def spin(o, axis, angle, blur=0.0):
    """Turn o to angle; blur = how far it moves while the shutter is open (real motion blur)."""
    s = bpy.context.scene; s.render.use_motion_blur = True; s.render.motion_blur_shutter = 1.0
    if o.animation_data is None:
        for f in (0, 2):
            o.keyframe_insert("rotation_euler", index=axis, frame=f)
    kp = o.animation_data.action.fcurves[0].keyframe_points
    kp[0].co = (0, angle - blur); kp[1].co = (2, angle + blur); kp[0].interpolation = kp[1].interpolation = "LINEAR"
    o.animation_data.action.fcurves[0].update(); s.frame_set(1)


@prop("helicopter", loop=True, frames=72, yaw=-36, ground=False, tags="rescue helicopter with turning rotor", cam=dict(dist=8.5, height=1.9, look=(0, 0, .9)), fit=0.96)
@metres(0.185, .55)
def helicopter():
    car_lights(.9)
    white, org = (.66, .67, .68), (.62, .085, .008)
    g = Nodes("n_heli"); tc = g("TexCoord"); xyz = g("SeparateXYZ", {0: tc.outputs["Object"]})
    th = g("SeparateColor", {0: g.ramp(g.math("MULTIPLY", g.math("ADD", xyz.outputs[0], 8.0), 1 / 12), *[((x + 8) / 12, (z + 1) / 5) for x, z in ((-8, 2.9), (-5.0, 2.55), (-2.6, 1.95), (-.8, 1.22), (1.2, 1.00), (4, .92))], mode="B_SPLINE")}).outputs[0]
    dz = g.math("SUBTRACT", g.math("MULTIPLY", g.math("ADD", xyz.outputs[2], 1.0), 1 / 5), th)
    col = g.mix(g.math("LESS_THAN", dz, .022), white, (.010, .030, .11)); col = g.mix(g.math("LESS_THAN", dz, .006), col, white); col = g.mix(g.math("LESS_THAN", dz, -.002), col, org)
    pt = g.shade(Base_Color=col, Roughness=.24, Coat_Weight=1.0, Coat_Roughness=.03)
    soft, alu_, steel, dark = soft_black(), K.mat("busalu", (.52, .53, .55), 1, .32, wear=.07), K.steel(), K.mat("pocket", (0.010, 0.010, 0.012), 0, 0.5); blk = K.mat("satinblack", (0.020, 0.021, 0.024), 0.3, 0.36, coat=.3, wear=.05)
    # cabin and tail boom in one skin
    fu = hullx([(2.62, 1.06, .02, .02, 2.0), (2.58, 1.06, .22, .17, 2.1), (2.40, 1.08, .48, .36, 2.2), (2.05, 1.18, .72, .60, 2.3), (1.55, 1.32, .90, .83, 2.5), (.90, 1.40, .98, .97, 2.7), (.10, 1.40, 1.0, 1.0, 2.8), (-.70, 1.42, .97, .98, 2.7), (-1.40, 1.56, .82, .82, 2.5),
                (-2.05, 1.78, .54, .55, 2.3), (-2.70, 1.92, .33, .36, 2.1), (-3.8, 2.00, .245, .275, 2.0), (-5.4, 2.08, .185, .21, 2.0), (-6.6, 2.14, .14, .165, 2.0), (-6.72, 2.15, .08, .09, 2.0)], pt, 72, 8, smooth=80)
    sk = Skin(fu)
    inner = hullx([(2.3, 1.12, .34, .22, 2.2), (2.05, 1.18, .64, .52, 2.3), (1.55, 1.32, .82, .75, 2.5), (.90, 1.40, .90, .89, 2.7), (.10, 1.40, .92, .92, 2.8), (-.85, 1.42, .88, .88, 2.7)], K.mat("cabin", (0.035, 0.036, 0.040), 0, 0.8), 40, 5)
    K.cut(inner, K.box(5, 3, 3, (0, 0, 2.18), K.mat("cabin", (0.035, 0.036, 0.040), 0, 0.8), 0), "INTERSECT", solver="MANIFOLD"); hollow(fu, inner)
    # windows: windscreen halves, chin, front door, sliding door, roof lights
    F = Vector((-.90, 0, -.42)).normalized(); FE = tuple(Vector((1.9, 0, 1.75)) - F * 6)
    wins = []
    for s in (1, -1):
        d = tuple(Vector((-.80, .48 * s, -.36)).normalized()); e = tuple(Vector((1.95, -.38 * s, 1.55)) - Vector(d) * 6)
        q3 = [sk.hit((6, -.045 * s, z), FRONT_D)[0] for z in (1.36, 1.55)] + [sk.hit((1.42, -.045 * s, 6), (0, 0, -1))[0], sk.hit((1.20, -.045 * s, 6), (0, 0, -1))[0], sk.hit((1.10, -.45 * s, 6), (0, 0, -1))[0], sk.hit((1.30, -6 * s, 1.92), (0, s, 0))[0], sk.hit((1.72, -6 * s, 1.38), (0, s, 0))[0], sk.hit((6, -.46 * s, 1.30), FRONT_D)[0]]
        q = [(*p[:2], .09) for p in flat(d, e, [tuple(p) for p in q3])]; wins.append((d, e, rounded(q, n=6)))
        d, e = (0, s, 0), (0, -6 * s, 0)
        wins.append((d, e, rounded([(p[0] * s, *p[1:]) for p in [(1.56, 1.30, .10), (1.16, 2.00, .14), (.52, 2.06, .10), (.52, 1.30, .10)]], n=6)))
        wins.append((d, e, rounded([(p[0] * s, *p[1:]) for p in [(.34, 1.36, .12), (.34, 2.04, .12), (-.62, 2.00, .14), (-.62, 1.36, .14)]], n=6)))
    tools = []
    for d, e, q in wins:
        a = 0; t = prism(q, d, a, 6.45 if abs(d[1]) < .9 else 5.6, dark); t.location = e; tools.append(t)
    for t in tools:
        carve(fu, [t])
    for d, e, q in wins:
        sk.patch(q, d, e, -.004, pane("heliglass", (.34, .39, .40)), .09); sk.seam(q, d, e, .016, soft, True, .06)
    gp = gap()
    for s in (1, -1):
        d, e = (0, s, 0), (0, -6 * s, 0); S = lambda q: [(p[0] * s, *p[1:]) for p in q]   # noqa: E731,B023
        sk.seam(S(rounded([(1.74, 1.24, .08), (1.24, 2.10, .16), (.44, 2.14, .06), (.44, .72, .10), (1.46, .72, .30)], n=6)), d, e, .009, gp, True, .06); sk.seam(S(rounded([(.41, 2.13, .06), (-.76, 2.10, .12), (-.76, .70, .10), (.41, .70, .06)], n=6)), d, e, .009, gp, True, .06)
        for x in (.62, .24):
            P, N = sk.lay(S([(x - .08, 1.16), (x + .08, 1.16)]), d, e, .022); pipe([tuple(p) for p in P], .014, blk, smooth_path=False)
        P, _ = sk.lay(S([(-.80, 2.12), (-1.70, 2.10)]), d, e, .010); pipe([tuple(p) for p in P], .018, alu_, smooth_path=False)
        lay_text(sk, "RESCUE", .34, d, e, (-.14 * s, 1.02), K.mat("heliwhite", (.72, .72, .70), 0, .35), .008, depth=.003); lay_text(sk, "VT-LEO", .22, d, e, (-4.15 * s, 1.98), K.mat("heliwhite", (.72, .72, .70), 0, .35), .008, depth=.002)
        louvres(sk, -1.75 * s, -1.30 * s, 1.55, 1.85, d, e, 6, blk, off=.010)
    # engine housing, inlet, exhausts, mast
    hullx([(.75, 2.36, .05, .04, 2.2), (.66, 2.40, .34, .14, 2.4), (.30, 2.50, .52, .30, 2.6), (-.50, 2.54, .56, .36, 2.7), (-1.30, 2.44, .48, .34, 2.6), (-1.95, 2.24, .28, .22, 2.4), (-2.45, 2.10, .06, .05, 2.2)], pt, 48, 8, smooth=80)
    for s in (-1, 1):
        K.rbox(.46, .05, .22, .08, (.28, .515 * s, 2.52), dark, .02, axis="Y"); pipe([(-1.15, .30 * s, 2.58), (-1.55, .46 * s, 2.62), (-1.86, .62 * s, 2.66)], .125, K.mat("hot", (.22, .20, .185), 1, .38)); cyl(.105, .02, (-1.865, .622 * s, 2.661), dark, rot=(0, -PI / 2, -.5 * s), bevel=0)
    K.lathe([(.26, 0), (.20, .10), (.115, .22), (.085, .24), (.085, .62), (0, .62)], (-.20, 0, 2.80), blk, smooth=50)
    rotor = K.empty((-.20, 0, 3.36)); blade_m = K.mat("blade", (.050, .052, .058), .1, .40, wear=.06); tip = K.mat("bladetip", (.62, .40, .02), 0, .4)
    K.lathe([(0, .12), (.10, .11), (.17, .05), (.19, 0), (.19, -.06), (.10, -.10), (0, -.10)], (0, 0, 0), steel, parent=rotor, smooth=50); K.lathe([(.18, -.36), (.20, -.33), (.18, -.30)], (0, 0, 0), alu_, parent=rotor); cyl(.16, .035, (0, 0, -.33), alu_, parent=rotor)
    for k in range(4):
        b = K.empty((0, 0, 0), rotor); b.rotation_euler = (0, 0, k * PI / 2)
        K.box(.62, .13, .055, (.42, 0, .0), blk, .02, parent=b); cyl(.045, .16, (.30, 0, 0), steel, "Z", .008, 24, parent=b); pipe([(.12, .15, -.32), (.42, .13, -.04)], .012, steel, smooth_path=False, parent=b)
        for a0, a1, mm in ((.62, 4.42, blade_m), (4.42, 4.62, tip), (4.62, 4.75, blade_m)):
            S_ = []
            for r in np.linspace(a0, a1, 8):
                c_ = .34; dr = -.0040 * r * r + .012 * r; tw = .10 - .014 * r
                S_.append([(r, (.30 * c_ - c_ * u) , dr + (.028 * 4 * u * (1 - u) * (1 if up else -.6)) + tw * (.30 * c_ - c_ * u)) for u, up in [(i / 8, 1) for i in range(9)] + [(i / 8, 0) for i in range(7, 0, -1)]])
            K.loft(S_, mm, True, b, 60)
    # specks on the circle of the blade tips, so that the framing leaves room for the turning rotor
    P = [(4.78 * math.cos(TAU * k / 24), 4.78 * math.sin(TAU * k / 24)) for k in range(24)]
    for x, y in P:
        K.mesh_obj("speck", [(x, y, 0), (x + .001, y, 0), (x, y + .001, 0)], [(0, 1, 2)], dark, 0, parent=rotor)
    # tail: fin, stabiliser, tail rotor, skid
    f = wing([(-5.95, 2.05, 0, 1.05), (-6.55, 2.75, 0, .78), (-7.05, 3.42, 0, .52)], None, K.mat("heliorange", org, 0, .25, coat=1, coat_rough=.03), thick=(.12, .10)); f.rotation_euler = (PI / 2, 0, 0)
    f = wing([(-6.15, 2.2, 0, .72), (-6.55, 1.50, 0, .42)], None, K.mat("heliorange", org, 0, .25, coat=1, coat_rough=.03), thick=(.12, .10)); f.rotation_euler = (PI / 2, 0, 0)
    for s in (-1, 1):
        wing([(-4.75, .12 * s, 2.08, .52), (-4.80, 1.05 * s, 2.10, .44)], None, K.mat("heliwhite2", white, 0, .25, coat=1), thick=(.12, .10)); wing([(-4.66, 2.34, 0, .55), (-4.72, 1.84, 0, .55)], None, K.mat("heliorange", org, 0, .25, coat=1, coat_rough=.03), thick=(.08, .08)).matrix_basis = Matrix.Translation((0, 1.06 * s, 0)) @ Matrix.Rotation(PI / 2, 4, "X")
    tr = K.empty((-6.62, -.24, 2.72)); cyl(.045, .24, (-6.62, -.12, 2.72), steel, "Y"); K.box(.22, .16, .22, (-6.60, 0, 2.70), blk, .05); cyl(.07, .07, (0, 0, 0), steel, "Y", .01, parent=tr)
    for k in range(2):
        for s in (-1, 1):
            b = K.box(.115, .018, .80, (0, 0, s * .46), blade_m, .008, parent=tr) if k == 0 else K.box(.80, .018, .115, (s * .46, 0, 0), blade_m, .008, parent=tr)
            K.box(.117, .019, .07, (0, 0, s * .76), tip, .004, parent=tr) if k == 0 else K.box(.07, .019, .117, (s * .76, 0, 0), tip, .004, parent=tr)
    sm = K.mat("skid", (.045, .047, .052), .4, .36, coat=.3)
    for s in (-1, 1):
        pipe([(2.05, 1.02 * s, .10), (1.85, 1.02 * s, -.10), (1.55, 1.02 * s, -.18), (0, 1.02 * s, -.18), (-1.35, 1.02 * s, -.18)], .045, sm)
        for x in (1.05, -.65):
            pipe([(x, 0, .46), (x, .45 * s, .42), (x, .82 * s, .18), (x, 1.02 * s, -.16)], .042, sm)
        pipe([(1.10, .93 * s, .16), (.35, .93 * s, .16), (-.65, .93 * s, .16)], .028, alu_, smooth_path=False)
    # cabin
    for y in (-.40, .40):
        K.box(.45, .48, .12, (1.0, y, 1.0), K.mat("seatfab", (0.075, 0.074, 0.076), 0, 0.85, bump=(300, .15)), .04); K.box(.12, .46, .75, (.76, y, 1.38), K.mat("seatfab", (0.075, 0.074, 0.076), 0, 0.85, bump=(300, .15)), .05)
    K.box(.30, 1.0, .40, (1.85, 0, 1.12), soft, .08); K.box(.45, 1.5, .12, (-.30, 0, 1.0), K.mat("seatfab", (0.075, 0.074, 0.076), 0, 0.85, bump=(300, .15)), .04)
    K.sphere(.07, (-2.2, 0, 1.22), K.glow("beacon", (1, .05, .02), 6), seg=24); p, _ = sk.hit((2.0, 0, -4), (0, 0, 1)); K.sphere(.13, tuple(p), mirror_metal(), (1, 1, .6), seg=32)
    tilt(-6, 4, (0, 0, 1.4))

    def anim(u):
        spin(rotor, 2, u * TAU * 3, .30); spin(tr, 1, u * TAU * 6, .5)
    return anim


# ------------------------------------------------------------------ scooter
@prop("scooter", swing=18, yaw=-26, tags="Indian automatic scooter", cam=dict(height=1.7), fit=0.88)
@metres(1.05)
def scooter():
    car_lights(.85)
    paint = car_paint("scooterteal", (0.004, 0.095, 0.105), .45, .32); soft, blk = soft_black(), K.mat("satinblack", (0.020, 0.021, 0.024), 0.3, 0.36, coat=.3, wear=.05); chrome, steel = K.chrome(), K.steel()
    inner_m = K.mat("innerpanel", (.040, .042, .047), 0, .48, bump=(420, .08)); dark = K.mat("pocket", (0.010, 0.010, 0.012), 0, 0.5); eng = cast("engine", (0.130, 0.133, 0.142), .42); alu_ = cast()
    FX, RX, FR, RR = .625, -.615, .228, .222
    # wheels
    face = K.mat("scootrim", (.33, .34, .36), .8, .30, coat=.4, wear=.05)
    f = spoke_wheel(FR, .155, .092, spokes=5, face=face, disc=None, kind="bike"); f.location = (FX, 0, FR); r = spoke_wheel(RR, .132, .098, spokes=5, face=face, kind="bike"); r.location = (RX, 0, RR)
    K.lathe([(0, .052), (.020, .052), (.030, .046), (.060, .044), (.074, .036), (.078, 0), (0, 0)], (FX, 0, FR), alu_, rot=(PI / 2, 0, 0), smooth=40)
    # fork and front guard
    for s in (-1, 1):
        pipe([(FX, .070 * s, FR), (FX - .045, .074 * s, FR + .13), (FX - .105, .070 * s, FR + .33)], .0165, blk)
        cyl(.018, .02, (FX, .080 * s, FR), steel, "Y", .003, 6)
    mudguard((FX, FR), FR + .040, .152, 8, 168, paint, t=.004, drop=.62, taper=.32)
    # apron: front shield bent around the steering column
    def apron(z, v):
        k = (z - .285) / (.93 - .285); xf = .655 - .245 * k + .055 * math.sin(PI * min(1, max(0, k * 1.05))); w = .115 + .115 * math.sin(PI * min(1, .18 + k * .72)) ** .8 - .04 * max(0, k - .78) / .22; xe = .375 - .085 * k + .02
        a = v * PI / 2; return (xe + (xf - xe) * abs(math.cos(a)) ** .85, w * math.copysign(abs(math.sin(a)) ** .85, a), z)
    zs = np.linspace(.30, .93, 24); ap = sheet([[apron(z, j / 20) for j in range(-20, 21)] for z in zs], .010, paint, smooth=80, bevel=.003); ak = Skin(ap); F, FE = FRONT_D, (3, 0, 0)
    # inside of the leg shield, dark, with key lock and hook
    sheet([[(apron(z, 1)[0] + .012, apron(z, 1)[1] * q, z) for q in np.linspace(-.97, .97, 13)] for z in zs], .010, inner_m, smooth=70); cyl(.017, .02, (.330, -.05, .80), chrome, "X", .003); K.rbox(.10, .012, .13, .02, (.345, .05, .70), inner_m, .005, (0, 0, PI / 2), axis="Y")
    for s in (-1, 1):       # blinkers and slots let into the apron
        q = rounded([(.055 * s, .800, .015), (.150 * s, .835, .02), (.170 * s, .790, .02), (.075 * s, .745, .015)], n=6); ak.patch(q, F, FE, .0015, dark, .012); ak.patch(grow(q, -.006), F, FE, .004, K.mat("amberglass", (.85, .26, .02), 0, .12, coat=1, sss=.3, sss_rgb=(1, .4, .05)), .012); ak.seam(q, F, FE, .0028, chrome, True, .012)
        ak.seam([(.035 * s, .90), (.050 * s, .74), (.075 * s, .60), (.060 * s, .40)], F, FE, .0022, gap(), False, .02)
        for k in range(3):
            ak.patch(rounded([(.075 * s, .50 - k * .022, .004), (.130 * s, .52 - k * .022, .004), (.130 * s, .509 - k * .022, .004), (.075 * s, .489 - k * .022, .004)], n=3), F, FE, .001, dark, .012)
    ak.patch(rounded([(-.028, .725, .01), (.028, .725, .01), (.022, .665, .015), (-.022, .665, .015)], n=5), F, FE, .003, chrome, .012)
    plate_text("TN 00 BD 7702", .20, .050, (apron(.565, 0)[0] + .008, 0, .565), F)
    # floor board with ribs
    K.extrude(rounded([(.40, .165, .05), (.40, -.165, .05), (-.02, -.185, .03), (-.02, .185, .03)], .03), .050, inner_m, .012, (0, 0, .300)); [K.box(.30, .014, .006, (.19, y, .328), K.rubber(), .002) for y in np.linspace(-.12, .12, 7)]
    for s in (-1, 1):
        ribbon([(.40, .172 * s, .290), (.20, .182 * s, .285), (-.02, .192 * s, .288)], .060, .010, paint, side=(0, 0, 1), smooth=70)
    # body: big shell under the seat, swept up to the tail
    bd = hullx([(.035, .52, .03, .10, 2.6), (.015, .515, .115, .195, 3.0), (-.06, .515, .165, .215, 3.0), (-.18, .525, .195, .212, 2.8), (-.34, .575, .205, .175, 2.6), (-.52, .635, .190, .135, 2.5), (-.70, .685, .155, .100, 2.4), (-.86, .722, .110, .072, 2.3), (-.945, .742, .060, .045, 2.2), (-.965, .748, .02, .02, 2.0)], paint, 64, 8, smooth=80)
    bk = Skin(bd)
    for s in (1, -1):
        d, e = (0, s, 0), (0, -3 * s, 0); S = lambda q: [(p[0] * s, *p[1:]) for p in q]   # noqa: E731,B023
        bk.seam(S(rounded([(-.02, .34, 0), (-.05, .60, .10), (-.30, .672, .30), (-.62, .712, .3), (-.90, .765, 0)], .1)), d, e, .0024, gap(), False, .02)
        P, _ = bk.lay(resample(S(rounded([(-.09, .575, 0), (-.34, .640, .3), (-.66, .690, .3), (-.88, .735, 0)], .1)), .02), d, e, .0025); ribbon([tuple(p) for p in P], .012, .004, chrome, side=(0, 0, 1), smooth=70)
        lay_text(bk, "125", .044, d, e, (-.235 * s, .545), K.mat("lettersilver", (.70, .71, .73), .9, .25), .002, depth=.002)
        for k in range(4):
            bk.patch(S(rounded([(-.11 - k * .026, .46, .005), (-.123 - k * .026, .46, .005), (-.143 - k * .026, .40, .005), (-.130 - k * .026, .40, .005)], n=3)), d, e, .0012, dark, .012)
        # wrap-round tail lamp corner and blinker
        bk.patch(S(rounded([(-.845, .755, .01), (-.955, .760, .01), (-.955, .715, .01), (-.865, .700, .015)], n=5)), d, e, .0025, K.mat("tail", (0.30, 0.004, 0.006), 0, 0.12, coat=1, coat_rough=0.02), .010)
        bk.patch(S(rounded([(-.780, .738, .008), (-.838, .748, .008), (-.852, .705, .008), (-.800, .692, .008)], n=5)), d, e, .0025, K.mat("amberglass", (.85, .26, .02), 0, .12, coat=1, sss=.3, sss_rgb=(1, .4, .05)), .010)
    # seat and rail
    seat_m = K.mat("scootseat", (0.030, 0.027, 0.026), 0, .55, bump=(500, .15), wear=.05)
    st = hullx([(.030, .748, .05, .020, 2.4), (.010, .752, .100, .040, 2.8), (-.08, .757, .140, .052, 3.2), (-.24, .755, .160, .053, 3.4), (-.36, .772, .162, .056, 3.4), (-.44, .792, .155, .058, 3.2), (-.62, .815, .135, .050, 3), (-.75, .830, .100, .038, 2.8), (-.79, .836, .045, .018, 2.4)], seat_m, 56, 7); sk = Skin(st)
    for s in (-1, 1):
        sk.seam([(x * -s, z) for x, z in ((-.0, .770), (-.24, .772), (-.40, .792), (-.62, .832), (-.77, .845))], (0, -s, 0), (0, 2 * s, 0), .0020, K.mat("piping", (.10, .10, .105), 0, .6), step=.02)
    pipe([(-.60, -.150, .775), (-.76, -.150, .815), (-.90, -.115, .845), (-.955, -.05, .855), (-.955, .05, .855), (-.90, .115, .845), (-.76, .150, .815), (-.60, .150, .775)], .0125, blk)
    # handlebar cowl with headlamp, cluster, grips, mirrors
    cw = hullx([(.520, .985, .02, .02, 2.2), (.508, .985, .075, .050, 2.4), (.470, .990, .120, .072, 2.6), (.40, 1.000, .150, .070, 2.6), (.33, 1.005, .150, .050, 2.6), (.285, 1.005, .110, .028, 2.4), (.272, 1.005, .03, .01, 2.0)], paint, 56, 7, smooth=80); ck = Skin(cw)
    pipe([(.46, 0, .88), (.41, 0, .97)], .050, blk, smooth_path=False)
    hl = rounded([(-.095, 1.022, .02), (.095, 1.022, .02), (.080, .955, .03), (-.080, .955, .03)], n=7); ck.patch(hl, F, FE, .0015, mirror_metal(), .010); ck.patch(hl, F, FE, .010, pane("lampcover", (0.93, 0.95, 0.96)), .010); ck.seam(hl, F, FE, .0042, soft, True, .01, .004)
    for y in (-.036, .036):
        p, n = ck.hit((3, y, .988), F); K.sphere(.021, tuple(p), K.glow("bikebeam", (1, .95, .86), 5), (.30, 1, .9), seg=32)
    P, _ = ck.lay(resample([(-.07, .964), (0, .960), (.07, .964)], .01), F, FE, .007); pipe([tuple(q) for q in P], .0032, K.glow("drl", (.90, .95, 1.0), 7), smooth_path=False)
    K.rbox(.13, .075, .008, .025, (.335, 0, 1.050), K.black_glass(), .003, (0, .20, PI / 2)); 
    for s in (-1, 1):
        a, b = Vector((.345, .150 * s, 1.005)), Vector((.262, .335 * s, 1.000)); e_ = (b - a).normalized(); hullx([(0, 0, .030, .026, 2.4), (.05, 0, .026, .022, 2.4), (.085, 0, .020, .018, 2.2)], soft, 24, 4).matrix_basis = Matrix.Translation(a - e_ * .02) @ e_.to_track_quat("X", "Z").to_matrix().to_4x4()
        g0 = a + e_ * .072; pipe([tuple(g0), tuple(b)], .0165, K.rubber(), smooth_path=False); pipe([tuple(b), tuple(b + e_ * .018)], .018, blk, smooth_path=False)
        for i in range(8):
            o = K.torus(.0165, .0020, tuple(g0 + e_ * (.012 + i * .0135)), K.rubber(), seg=24); o.rotation_euler = e_.to_track_quat("Z", "Y").to_euler()
        pipe([tuple(a + e_ * .05 + Vector((.022, 0, 0))), tuple(a + e_ * .09 + Vector((.052, 0, -.004))), tuple(b + Vector((.046, 0, -.012)))], .0052, alu())
        mirror_stalk(tuple(a + e_ * .03 + Vector((0, 0, .018))), (.315, .270 * s, 1.185), paint, w=.125, h=.080)
    # engine and drive under the body, exhaust on the right, air box and kick lever on the left
    hullx([(-.20, .29, .05, .05, 2.8), (-.24, .29, .085, .075, 3), (-.45, .275, .095, .085, 3.2), (-.60, .255, .070, .070, 3), (-.66, .25, .04, .05, 2.6)], eng, 32, 5)
    hullx([(-.18, .285, .02, .05, 3), (-.21, .285, .045, .075, 3.4), (-.40, .270, .048, .078, 3.4), (-.62, .235, .045, .070, 3.2), (-.70, .225, .02, .045, 2.8)], alu_, 32, 5, y0=.125)
    a, b = Vector((-.33, -.150, .235)), Vector((-.800, -.165, .300)); e_ = (b - a).normalized(); L = (b - a).length; q = e_.to_track_quat("Z", "Y").to_matrix().to_4x4()
    K.lathe([(0, 0), (.022, 0), (.040, .012), (.054, .045), (.058, .08), (.058, L - .05), (.050, L - .012), (.034, L), (0, L)], m=blk, smooth=40).matrix_basis = Matrix.Translation(a) @ q; pipe([tuple(b - e_ * .01), tuple(b + e_ * .035), tuple(b + e_ * .055 + Vector((0, 0, -.018)))], .011, steel)
    c_ = Vector((0, -1, .20)); c_ = (c_ - e_ * c_.dot(e_)).normalized(); c2 = e_.cross(c_)
    shd = sheet([[tuple(a + e_ * (.07 + (L - .13) * i / 12) + (c_ * math.cos(w) + c2 * math.sin(w)) * .066) for w in [math.radians(-68 + 136 * j / 16) for j in range(17)]] for i in range(13)], .003, chrome, smooth=60)
    kk = Skin(shd)
    for k in range(5):
        x = -.47 - k * .045; z = .255 - (x + .33) * .138 - .0; kk.patch(rounded([(x, z + .022, .006), (x - .012, z + .022, .006), (x - .026, z - .022, .006), (x - .014, z - .022, .006)], n=4), SIDE_D, (0, -3, 0), .001, dark, .01)
    pipe([(-.28, -.08, .30), (-.24, -.125, .235), (-.32, -.150, .232)], .015, K.mat("exhaust", (0.42, 0.41, 0.40), 1, .20, wear=.07))
    p0, p1 = Vector((RX - .02, -.115, .285)), Vector((-.52, -.120, .555)); e_ = (p1 - p0).normalized(); pipe([tuple(p0), tuple(p1)], .008, chrome, smooth_path=False); pipe([tuple(p0), tuple(p0 + e_ * .11)], .016, blk, smooth_path=False); helix(.0225, .021, 8.5, .0045, blk).matrix_basis = Matrix.Translation(p0 + e_ * .06) @ e_.to_track_quat("Z", "Y").to_matrix().to_4x4()
    # rear guard, plate, stand
    sheet([[(-.80 - .135 * u - .01 * v * v, .072 * v, .690 - .32 * u ** 1.1) for v in [j / 6 for j in range(-6, 7)]] for u in [i / 14 for i in range(15)]], .006, soft); mudguard((RX, RR), RR + .035, .13, 60, 165, soft, drop=.25); plate_text("TN 00 BD 7702", .19, .08, (-.918, 0, .47), REAR_D)
    for s in (-1, 1):
        pipe([(-.36, .09 * s, .20), (-.42, .13 * s, .035), (-.47, .135 * s, .030)], .010, blk)


# ------------------------------------------------------------------ tyre cut open
def shell(profile, a0, a1, m, R0=1.0, seg=1.5, parent=None, smooth=40):
    """Closed outline (y across, r) swept around the axle from a0 to a1 degrees (0 = +x, 90 = up), with flat ends.
    UV: u = length along the tyre, v = way along the outline, both in the unit of the outline."""
    n = max(2, int(abs(a1 - a0) / seg)); k = len(profile); V, F = [], []
    ln = [0.0]
    for p, q in zip(profile, profile[1:]):
        ln.append(ln[-1] + math.hypot(q[0] - p[0], q[1] - p[1]))
    for i in range(n + 1):
        a = math.radians(a0 + (a1 - a0) * i / n); V += [(r * math.cos(a), y, r * math.sin(a)) for y, r in profile]
    for i in range(n):
        F += [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for j in range(k)]
    vs = [Vector((p[0], p[1])) for p in profile]; tv, _, tf, *_ = delaunay_2d_cdt(vs, [(j, (j + 1) % k) for j in range(k)], [], 1, 1e-7, False)
    if len(tv) == k:
        F += [tuple(f) for f in tf] + [tuple(n * k + j for j in f) for f in tf]
    me = bpy.data.meshes.new("shell"); me.from_pydata(V, [], F); me.update(); o = bpy.data.objects.new("shell", me); K.link(o, parent); lay = me.uv_layers.new(name="uv")
    for lp in me.loops:
        i, j = divmod(lp.vertex_index, k); lay.data[lp.index].uv = (math.radians(a0 + (a1 - a0) * i / n) * R0, ln[j])
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    return K._finish(o, m, smooth)


def cord_mat(name, rgb, cord, pitch, angle, metal=0.0, rough=.45, width=.62):
    """Rubber sheet full of parallel cords: angle 0 = running around the tyre, 90 = across."""
    if name in K.MATS:
        return K.MATS[name]
    g = Nodes("n_" + name); uv = g("SeparateXYZ", {0: g("TexCoord").outputs["UV"]}); a = math.radians(angle)
    w = g.math("ADD", g.math("MULTIPLY", uv.outputs[0], math.sin(a)), g.math("MULTIPLY", uv.outputs[1], math.cos(a))); t = g.math("PINGPONG", g.math("ADD", w, 50.0), pitch / 2)
    h = g.math("SQRT", g.math("MAXIMUM", g.math("SUBTRACT", 1.0, g.math("POWER", g.math("DIVIDE", t, pitch / 2 * width), 2.0)), 0.0)); on = g.math("GREATER_THAN", h, .05)
    bp = g("Bump", Strength=1.0, Distance=pitch * .8); g.put(bp.inputs["Height"], h); K.MATS[name] = g.shade(Base_Color=g.mix(on, rgb, cord), Metallic=g.math("MULTIPLY", on, metal), Roughness=rough, Normal=bp.outputs[0])
    return K.MATS[name]


@prop("tyre_cut", swing=16, yaw=-52, tags="car tyre cut open: tread, steel belts, fabric ply, bead", cam=dict(height=1.7), fit=0.9)
@metres(3.1)
def tyre_cut():
    studio_light("stripR", (3.0, -5.0, 3.0), (0, 0, .9), 2.5, .5, 60, (.92, .96, 1))
    R, w, rim = .318, .215, .200; g = K.empty((0, 0, R)); A0, A1 = 62, 298       # the whole tyre is left between these angles
    # rubber blocks of the tread, from the full tyre, only where it is left whole
    t = tyre(R, w, rim, 62, parent=g); me = t.data; bm = bmesh.new(); bm.from_mesh(me)
    bad = [v for v in bm.verts if not (A0 + .2 <= math.degrees(math.atan2(v.co.z, v.co.x)) % 360 <= A1 - .2)]; bmesh.ops.delete(bm, geom=bad, context="VERTS"); bm.to_mesh(me); bm.free()
    # carcass centre line (y, r) from bead to bead
    half = [(0, .3010), (.030, .3008), (.060, .2995), (.080, .2968), (.0945, .2915), (.1015, .2820), (.1040, .2680), (.1030, .2520), (.0985, .2360), (.0925, .2230), (.0885, .2130), (.0870, .2060)]
    mid = K.smooth_profile(half, 5); mid = [(-y, r) for y, r in mid[:0:-1]] + mid
    P = np.asarray(mid); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.stack([-T[:, 1], T[:, 0]], 1); N[N[:, 1] < 0] *= 1; s_arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); s_arc -= s_arc[len(P) // 2]
    if N[len(P) // 2, 1] < 0:
        N = -N
    def band(off0, off1, lim=None):
        ok = np.ones(len(P), bool) if lim is None else np.abs(s_arc) <= lim
        a, b = P[ok] + N[ok] * off1, P[ok] + N[ok] * off0; return [tuple(p) for p in a] + [tuple(p) for p in b[::-1]]
    rub = K.mat("cutrubber", (.030, .030, .033), 0, .62, bump=(260, .20), wear=.08); rub2 = K.mat("cutrubber2", (.050, .048, .050), 0, .60, bump=(300, .15)); liner = K.mat("liner", (.022, .022, .025), 0, .34, coat=.25, wear=.06)
    ply = cord_mat("plycord", (.060, .040, .028), (.52, .36, .19), .0042, 90, 0, .60, .80); b1 = cord_mat("belt1", (.030, .029, .030), (.66, .54, .34), .0046, 24, 1.0, .28, .70); b2 = cord_mat("belt2", (.030, .029, .030), (.66, .66, .68), .0046, -24, 1.0, .26, .70); nyl = cord_mat("nylon", (.12, .11, .10), (.70, .66, .55), .0040, 0, 0, .55, .82)
    # outer rubber: tread base and side walls, between the outside of the tyre and the belts / ply
    out = [(0, R - .0078), (.060, R - .0082), (.084, R - .0095), (.0935, R - .0115), (.0995, .299), (.1055, .286), (.1070, .270), (.1068, .250), (.1045, .226), (.1035, .216), (.1015, .2065), (.095, .1995), (.082, .1985)]
    out = K.smooth_profile(out, 4); out = [(-y, r) for y, r in out[:0:-1]] + out; inn = [(P[i] + N[i] * (.0075 if abs(s_arc[i]) < .080 else max(.0008, .0075 - (abs(s_arc[i]) - .080) * .35))) for i in range(len(P))]
    shell(out + [tuple(p) for p in inn[::-1]], A0, A1, rub, R, parent=g)
    step = [(nyl, .0052, .0074, .088, 47), (b2, .0028, .0050, .084, 32), (b1, .0004, .0026, .091, 16), (ply, -.0022, .0002, None, -2), (liner, -.0046, -.0024, None, -18)]
    for m, o0, o1, lim, a in step:
        shell(band(o0, o1, lim), a, A1, m, R, parent=g, smooth=60)
    # side rubber peels away with the ply: thin strip over the bead stays
    for s in (-1, 1):
        bead = [(s * (.0855 + .0075 * math.cos(q)), .2045 + .0085 * math.sin(q)) for q in np.linspace(0, TAU, 25)[:-1]]
        shell(bead, -12, A1, rub2, R, parent=g)
        wires = [(s * (.0855 + (i - 1.5) * .0025), .2045 + (j - 1.5) * .0025) for i in range(4) for j in range(4)]; wm = K.mat("beadwire", (.80, .52, .24), 1, .25)
        for y, r in wires:
            pipe([(r * math.cos(a), y, r * math.sin(a)) for a in np.radians(np.linspace(-34, -10, 12))], .00115, wm, smooth_path=False, parent=g, n=8);
            a = math.radians(A1 + .25); cyl(.00115, .001, (r * math.cos(a), y, r * math.sin(a)), wm, rot=(0, -a, 0), parent=g, bevel=0, verts=10)
    # bare steel cords sticking out of the belts, and ply cords out of the fabric
    def cords(n, lim, off, a_, ang, m, r, l_):
        V = []; idx = np.linspace(-lim, lim, n)
        for q in idx:
            pts = []
            for k in range(5):
                u = k / 4 * l_; y_ = np.interp(q + u * math.sin(math.radians(ang)), s_arc, P[:, 0]); rr_ = np.interp(q + u * math.sin(math.radians(ang)), s_arc, P[:, 1]) + off + .0010 * u / l_ * (1 + math.sin(q * 900)); aa = math.radians(a_) - u * math.cos(math.radians(ang)) / R + .0; pts.append((rr_ * math.cos(aa), y_, rr_ * math.sin(aa)))
            pipe(pts, r, m, smooth_path=False, parent=g, n=7)
    steel_ = K.mat("beltsteel", (.66, .66, .68), 1, .24); brass_ = K.mat("beltbrass", (.66, .54, .34), 1, .26)
    cords(40, .080, .0039, 32, -24, steel_, .00085, .014); cords(42, .086, .0015, 16, 24, brass_, .00085, .014)
