"""Objects: money, shop, city and hand tools (bank, coins, notes, card, cash machine, QR stand, map pin, key, ...).

The printed pictures tex/mon_*.png are drawn by tex_money.py. All names, notes, coins and cards are invented.
"""
import math
import os
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

import kit as K
from kit import TAU
from props_registry import prop

D = bpy.data
PI = math.pi
TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "mon_")
FRONT = (PI / 2, 0, 0)                                                      # an outline (right, up) that faces the camera
SIDE = tuple(Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0))).to_euler())          # an outline (depth, up) swept from left to right
rad = math.radians


# ================================================================== helpers: materials
def _new(m, kind, **inputs):
    n = m.node_tree.nodes.new(kind)
    for k, v in inputs.items():
        n.inputs[k.replace("_", " ")].default_value = v
    return n


def _b(m):
    return m.node_tree.nodes["Principled BSDF"]


def _wire(m, a, b):
    m.node_tree.links.new(a, b)


def noise(m, scale=1.0, detail=5, rough=0.6, coord="Object"):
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
        q.position = p; q.color = (*c, 1)
    _wire(m, fac, r.inputs[0])
    return r.outputs[0]


def remap(m, fac, a, b, c, d):
    r = _new(m, "ShaderNodeMapRange")
    for i, v in enumerate((a, b, c, d)):
        r.inputs[i + 1].default_value = v
    _wire(m, fac, r.inputs[0])
    return r.outputs[0]


def bumpy(m, fac, strength=0.3, dist=0.02):
    b = _b(m); bp = _new(m, "ShaderNodeBump", Strength=strength, Distance=dist)
    old = b.inputs["Normal"].links
    if old:
        _wire(m, old[0].from_socket, bp.inputs["Normal"])
    _wire(m, fac, bp.inputs["Height"]); _wire(m, bp.outputs[0], b.inputs["Normal"])
    return m


def mottled(name, stops, scale=3.0, rough=0.6, bump=0.0, bump_scale=40.0, metal=0.0, detail=8, coat=0.0, spec=0.5, sheen=0.0):
    """Uneven colour (stone, wood, cloth, leather) through colour stops."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, stops[0][1], metal, rough, coat=coat, spec=spec, sheen=sheen)
    _wire(m, ramp(m, noise(m, scale, detail, 0.65), stops), _b(m).inputs["Base Color"])
    if bump:
        bumpy(m, noise(m, bump_scale, 6, 0.65), bump)
    return m


def wood(name="woodm", a=(0.17, 0.075, 0.030), b=(0.36, 0.185, 0.085), along="X", rough=0.34, coat=0.35):
    if name in K.MATS:
        return K.MATS[name]
    s = {"X": (0.9, 9, 9), "Y": (9, 0.9, 9), "Z": (9, 9, 0.9)}[along]
    m = mottled(name, [(0.28, a), (0.50, tuple((p + q) / 2 for p, q in zip(a, b))), (0.72, b)], s, rough, coat=coat, detail=10)
    fine = {"X": (4, 160, 160), "Y": (160, 4, 160), "Z": (160, 160, 4)}[along]
    return bumpy(m, noise(m, fine, 3), 0.10, 0.006)


def print_mat(name, col=None, data=None, rough=0.4, metal=0.0, coat=0.0, coat_rough=0.05, emis=0.0, bump=0.0, alpha=False, rgb=(0.8, 0.8, 0.8),
              wear=0.0, dist=0.004, gamma=1.0):
    """Printed picture. data = second picture of measurements: red = bare metal, green = height, blue = roughness."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, rgb, metal, rough, coat, coat_rough, wear=wear)
    b = _b(m).inputs

    def image(file, plain):
        t = _new(m, "ShaderNodeTexImage"); t.interpolation = "Cubic" if plain else "Linear"; t.extension = "EXTEND"
        t.image = D.images.load(TEX + file + ".png", check_existing=True)
        if not plain:
            t.image.colorspace_settings.name = "Non-Color"
        return t
    if col:
        t = image(col, True); out = t.outputs[0]
        if gamma != 1:                       # deeper print colours
            ga = _new(m, "ShaderNodeGamma", Gamma=gamma); _wire(m, out, ga.inputs[0]); out = ga.outputs[0]
        if emis:
            b["Base Color"].default_value = (0.002, 0.002, 0.003, 1); _wire(m, out, b["Emission Color"]); b["Emission Strength"].default_value = emis
        else:
            _wire(m, out, b["Base Color"])
        if alpha:
            _wire(m, t.outputs[1], b["Alpha"])
    if data:
        t = image(data, False); sp = _new(m, "ShaderNodeSeparateColor"); _wire(m, t.outputs[0], sp.inputs[0])
        _wire(m, sp.outputs[0], b["Metallic"]); _wire(m, sp.outputs[2], b["Roughness"])
        if bump:
            bumpy(m, sp.outputs[1], bump, dist)
    return m


def pane(name="pane", rgb=(0.96, 0.98, 0.98), ior=1.33, rough=0.02):
    """Thin clear sheet (acrylic, watch glass): see-through, reflects, lets the light in."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, rgb); nt = m.node_tree; out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    tr = _new(m, "ShaderNodeBsdfTransparent"); tr.inputs[0].default_value = (*rgb, 1)
    gl = _new(m, "ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = rough
    fr = _new(m, "ShaderNodeFresnel", IOR=ior); mx = _new(m, "ShaderNodeMixShader")
    ge = _new(m, "ShaderNodeNewGeometry"); fm = _new(m, "ShaderNodeMath"); fm.operation = "MULTIPLY"       # only the front of the sheet reflects
    _wire(m, fr.outputs[0], fm.inputs[0]); _wire(m, remap(m, ge.outputs["Backfacing"], 0, 1, 1, 0), fm.inputs[1])
    _wire(m, fm.outputs[0], mx.inputs[0]); _wire(m, tr.outputs[0], mx.inputs[1]); _wire(m, gl.outputs[0], mx.inputs[2]); _wire(m, mx.outputs[0], out.inputs[0])
    return m


def lens_glass(name="lens", rgb=(1, 1, 1), ior=1.5):
    """Solid glass that bends the view but does not throw a black shadow."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.glass(name, rgb, 0.0, ior); nt = m.node_tree; out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    tr = _new(m, "ShaderNodeBsdfTransparent"); tr.inputs[0].default_value = (*[0.93 * c for c in rgb], 1)
    lp = _new(m, "ShaderNodeLightPath"); mx = _new(m, "ShaderNodeMixShader"); mt = _new(m, "ShaderNodeMath"); mt.operation = "MAXIMUM"
    _wire(m, lp.outputs["Is Shadow Ray"], mt.inputs[0]); _wire(m, lp.outputs["Is Diffuse Ray"], mt.inputs[1]); _wire(m, mt.outputs[0], mx.inputs[0])
    _wire(m, _b(m).outputs[0], mx.inputs[1]); _wire(m, tr.outputs[0], mx.inputs[2]); _wire(m, mx.outputs[0], out.inputs[0])
    return m


def pane(name="pane", rgb=(0.96, 0.98, 0.98), ior=1.33, rough=0.02):
    """Thin clear sheet (acrylic, watch glass): see-through, reflects, lets the light in."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, rgb); nt = m.node_tree; out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    tr = _new(m, "ShaderNodeBsdfTransparent"); tr.inputs[0].default_value = (*rgb, 1)
    gl = _new(m, "ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = rough
    fr = _new(m, "ShaderNodeFresnel", IOR=ior); mx = _new(m, "ShaderNodeMixShader")
    ge = _new(m, "ShaderNodeNewGeometry"); fm = _new(m, "ShaderNodeMath"); fm.operation = "MULTIPLY"       # only the front of the sheet reflects
    _wire(m, fr.outputs[0], fm.inputs[0]); _wire(m, remap(m, ge.outputs["Backfacing"], 0, 1, 1, 0), fm.inputs[1])
    _wire(m, fm.outputs[0], mx.inputs[0]); _wire(m, tr.outputs[0], mx.inputs[1]); _wire(m, gl.outputs[0], mx.inputs[2]); _wire(m, mx.outputs[0], out.inputs[0])
    return m


def lens_glass(name="lens", rgb=(1, 1, 1), ior=1.5):
    """Solid glass that bends the view but does not throw a black shadow."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.glass(name, rgb, 0.0, ior); nt = m.node_tree; out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    tr = _new(m, "ShaderNodeBsdfTransparent"); tr.inputs[0].default_value = (*[0.93 * c for c in rgb], 1)
    lp = _new(m, "ShaderNodeLightPath"); mx = _new(m, "ShaderNodeMixShader"); mt = _new(m, "ShaderNodeMath"); mt.operation = "MAXIMUM"
    _wire(m, lp.outputs["Is Shadow Ray"], mt.inputs[0]); _wire(m, lp.outputs["Is Diffuse Ray"], mt.inputs[1]); _wire(m, mt.outputs[0], mx.inputs[0])
    _wire(m, _b(m).outputs[0], mx.inputs[1]); _wire(m, tr.outputs[0], mx.inputs[2]); _wire(m, mx.outputs[0], out.inputs[0])
    return m


# ================================================================== helpers: shapes
def flat(pts, m, loc=(0, 0, 0), rot=(0, 0, 0), parent=None, box=None, uv=(0, 0, 1, 1)):
    """Flat outline facing +z with a picture over the rectangle box (x0, y0, x1, y1)."""
    me = D.meshes.new("face"); me.from_pydata([(x, y, 0) for x, y in pts], [], [tuple(range(len(pts)))])
    if sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1])) < 0:
        me.flip_normals()
    x0, y0, x1, y1 = box or (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
    lay = me.uv_layers.new(name="uv")
    for lp in me.loops:
        x, y = pts[lp.vertex_index]
        lay.data[lp.index].uv = (uv[0] + (x - x0) / (x1 - x0) * (uv[2] - uv[0]), uv[1] + (y - y0) / (y1 - y0) * (uv[3] - uv[1]))
    me.update()
    o = D.objects.new("face", me); K.link(o, parent); o.location = loc; o.rotation_euler = rot
    if m:
        me.materials.append(m)
    return o


def face(w, h, m, loc=(0, 0, 0), rot=(0, 0, 0), r=0.0, parent=None, n=10):
    pts = K.rrect_pts(w, h, r, n) if r else [(w / 2, h / 2), (-w / 2, h / 2), (-w / 2, -h / 2), (w / 2, -h / 2)]
    return flat(pts, m, loc, rot, parent, (-w / 2, -h / 2, w / 2, h / 2))


def fast(verts, faces, m=None, smooth=True, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), uv=None, name="fast", mat_index=None):
    """Big mesh from numpy arrays: verts (n, 3), faces (k, 4)."""
    verts = np.asarray(verts, np.float32); faces = np.asarray(faces, np.int32); k, w = faces.shape
    me = D.meshes.new(name); me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(k * w); me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(k); me.polygons.foreach_set("loop_start", np.arange(0, k * w, w, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.full(k, bool(smooth)))
    if uv is not None:
        me.uv_layers.new(name="uv").data.foreach_set("uv", np.asarray(uv, np.float32)[faces.ravel()].ravel())
    for q in (m if isinstance(m, (list, tuple)) else [m]):
        if q:
            me.materials.append(q)
    if mat_index is not None:
        me.polygons.foreach_set("material_index", np.asarray(mat_index, np.int32))
    me.update(calc_edges=True)
    o = D.objects.new(name, me); K.link(o, parent); o.location = loc; o.rotation_euler = rot
    return o


def grid_faces(nu, nv, wrap_u=False, wrap_v=False, base=0):
    """Quads of a grid of nu x nv points stored as [u * nv + v]."""
    u = np.arange(nu if wrap_u else nu - 1); v = np.arange(nv if wrap_v else nv - 1)
    U, V = [q.ravel() for q in np.meshgrid(u, v, indexing="ij")]; U2, V2 = (U + 1) % nu, (V + 1) % nv
    return np.stack([U * nv + V, U2 * nv + V, U2 * nv + V2, U * nv + V2], 1) + base


def grid(P, m=None, wrap_u=False, wrap_v=False, parent=None, uv=None, smooth=True, thick=0.0, loc=(0, 0, 0), rot=(0, 0, 0)):
    """Surface through points P[u][v]; thick gives it a real thickness (cloth, paper, leather)."""
    P = np.asarray(P, np.float32); nu, nv = P.shape[:2]
    if uv is None:
        a, b = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij"); uv = np.stack([a, b], 2)
    o = fast(P.reshape(-1, 3), grid_faces(nu, nv, wrap_u, wrap_v), m, smooth, parent, loc, rot, np.asarray(uv).reshape(-1, 2))
    if thick:
        s = o.modifiers.new("sol", "SOLIDIFY"); s.thickness = thick; s.offset = 0
    return o


def circle(r, n=64, x=0.0, y=0.0):
    return [(x + r * math.cos(TAU * i / n), y + r * math.sin(TAU * i / n)) for i in range(n)]


def arc(r, a0, a1, n=24, x=0.0, y=0.0):
    return [(x + r * math.cos(rad(a0 + (a1 - a0) * i / n)), y + r * math.sin(rad(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def rounded(pts, r=0.05, n=6):
    """Polygon with rounded corners; a point may carry its own radius (x, y, r)."""
    out, k = [], len(pts)
    for i in range(k):
        p0, p1, p2 = (Vector(pts[(i + q) % k][:2]) for q in (-1, 0, 1)); rr = pts[i][2] if len(pts[i]) > 2 else r
        a, b = p0 - p1, p2 - p1; la, lb = a.length, b.length; a.normalize(); b.normalize(); ang = a.angle(b)
        if rr <= 0 or ang > PI - 0.03:
            out.append(tuple(p1)); continue
        t = min(rr / math.tan(ang / 2), la * 0.49, lb * 0.49); q0, q1 = p1 + a * t, p1 + b * t
        out += [tuple(q0 * (1 - j / n) ** 2 + p1 * 2 * (j / n) * (1 - j / n) + q1 * (j / n) ** 2) for j in range(n + 1)]
    return out


def side(pts, width, m=None, bevel=0.01, loc=(0, 0, 0), parent=None, holes=()):
    return K.extrude(pts, width, m, bevel, loc, SIDE, parent, holes)


def front(pts, depth, m=None, bevel=0.01, loc=(0, 0, 0), parent=None, holes=(), seg=3):
    return K.extrude(pts, depth, m, bevel, loc, FRONT, parent, holes, seg)


def group(parent=None, loc=(0, 0, 0), rot=(0, 0, 0), scale=1.0):
    g = K.empty(loc, parent); g.rotation_euler = rot; g.scale = (scale,) * 3
    return g


def clone(objs, loc=(0, 0, 0), rot=(0, 0, 0), parent=None, scale=1.0):
    """The same loose parts again (shared meshes) in a new group."""
    g = group(parent, loc, rot, scale)
    for o in objs:
        n = o.copy(); K.link(n, g); n.matrix_basis = o.matrix_basis
    return g


def inside(g):
    """Everything directly in a group."""
    return [o for o in D.objects if o.parent is g]


def joined(objs, parent=None):
    """Many parts → one mesh, so that copies cost nothing."""
    bpy.context.view_layer.update()
    ms = [o for o in objs if o.type == "MESH"]
    for o in ms:
        if o.data.users > 1:
            o.data = o.data.copy()
        if o.modifiers:
            K.apply(o)
        W = o.matrix_world.copy(); o.parent = None; o.data.transform(W); o.matrix_world = Matrix()
    with bpy.context.temp_override(object=ms[0], active_object=ms[0], selected_objects=ms, selected_editable_objects=ms):
        bpy.ops.object.join()
    if parent:
        ms[0].parent = parent
    return ms[0]


def ease(u, a=0.0, b=1.0):
    u = min(1.0, max(0.0, (u - a) / (b - a)))
    return u * u * (3 - 2 * u)


def screw(loc, r=0.02, parent=None, rot=FRONT, m=None):
    g = group(parent, loc, rot); m = m or K.steel()
    K.lathe([(0, r * 0.5), (r * 0.5, r * 0.46), (r * 0.82, r * 0.32), (r, r * 0.08), (r, -r * 0.2)], m=m, seg=28, parent=g, smooth=70)
    for a in (0.5, 0.5 + PI / 2):
        K.box(r * 1.2, r * 0.22, r * 0.06, (0, 0, r * 0.49), K.mat("slot", (0.01, 0.01, 0.012), 0.5, 0.5), 0, rot=(0, 0, a), parent=g)
    return g


# ================================================================== bank
def stone(name="stone", joints=True, tone=1.0):
    """Warm limestone, cut in blocks."""
    if name in K.MATS:
        return K.MATS[name]
    m = mottled(name, [(0.25, (0.275 * tone, 0.250 * tone, 0.215 * tone)), (0.50, (0.375 * tone, 0.345 * tone, 0.300 * tone)), (0.76, (0.445 * tone, 0.415 * tone, 0.370 * tone))],
                (5.5, 5.5, 1.8), 0.85, 0.30, 90, spec=0.25)
    ao = _new(m, "ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = 0.05; ao.samples = 8        # soot in the corners
    mu = _new(m, "ShaderNodeMix"); mu.data_type = "RGBA"; mu.blend_type = "MULTIPLY"; mu.inputs[0].default_value = 1.0
    _wire(m, _b(m).inputs["Base Color"].links[0].from_socket, mu.inputs[6])
    _wire(m, ramp(m, ao.outputs["AO"], [(0.25, (0.62, 0.60, 0.575)), (0.70, (1, 1, 1))]), mu.inputs[7]); _wire(m, mu.outputs[2], _b(m).inputs["Base Color"])
    if joints:
        tc = _new(m, "ShaderNodeTexCoord"); mp = _new(m, "ShaderNodeMapping"); mp.inputs["Rotation"].default_value = (PI / 2, 0, 0)
        mp.inputs["Scale"].default_value = (1, 1, 1)
        br = _new(m, "ShaderNodeTexBrick", Scale=1.0, Brick_Width=0.118, Row_Height=0.050, Mortar_Size=0.0017)
        br.inputs["Color1"].default_value = (0.80, 0.79, 0.77, 1); br.inputs["Color2"].default_value = (1.06, 1.05, 1.03, 1); br.inputs["Mortar"].default_value = (0.42, 0.41, 0.40, 1)
        _wire(m, tc.outputs["Object"], mp.inputs[0]); _wire(m, mp.outputs[0], br.inputs["Vector"])
        mx = _new(m, "ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1.0
        old = _b(m).inputs["Base Color"].links[0].from_socket
        _wire(m, old, mx.inputs[6]); _wire(m, br.outputs[0], mx.inputs[7]); _wire(m, mx.outputs[2], _b(m).inputs["Base Color"])
        inv = remap(m, br.outputs[1], 0, 1, 1, 0); bumpy(m, inv, 0.45, 0.003)
    return m


def column(h, r, m, parent=None):
    """Fluted Ionic column of height h, standing at 0."""
    g = group(parent); b = 0.075 * h; c = 0.085 * h
    K.box(r * 2.9, r * 2.9, b * 0.40, (0, 0, b * 0.20), m, 0.004, 2, parent=g)
    K.lathe([(r * 1.42, b * 0.40), (r * 1.46, b * 0.52), (r * 1.42, b * 0.66), (r * 1.18, b * 0.70), (r * 1.14, b * 0.80), (r * 1.22, b * 0.86), (r * 1.22, b * 0.94), (r * 1.05, b * 1.02)],
            m=m, parent=g, smooth=60, seg=64)
    nf, per, nz = 20, 8, 14; nt = nf * per
    P = np.empty((nt, nz, 3)); z = np.linspace(b, h - c, nz)
    for j in range(nz):
        u = j / (nz - 1); rr = r * (1 - 0.15 * u ** 1.6)
        t = np.arange(nt) / nt * TAU; f = np.abs(((np.arange(nt) / per) % 1) - 0.5) * 2           # 1 on the ridge
        q = rr * (1 - 0.105 * np.sqrt(np.clip(1 - (f / 0.80) ** 2, 0, 1)))
        P[:, j] = np.stack([q * np.cos(t), q * np.sin(t), np.full(nt, z[j])], 1)
    grid(P, m, wrap_u=True, parent=g)
    zt = h - c; k = r * 0.85
    K.lathe([(k, zt), (k * 1.10, zt + c * 0.05), (k * 1.10, zt + c * 0.14), (k * 1.02, zt + c * 0.18), (k * 1.28, zt + c * 0.50), (k * 1.28, zt + c * 0.6)], m=m, parent=g, smooth=60, seg=64)
    for s in (-1, 1):                       # scrolls
        K.cyl(k * 0.50, k * 2.25, (s * k * 1.12, 0, zt + c * 0.36), m, "Y", 0.004, 32, parent=g)
        for q in (-1, 1):
            pts = []
            for i in range(41):
                a = i / 40 * TAU * 1.75; rr = k * (0.44 - 0.34 * i / 40)
                pts.append((s * k * 1.12 + s * rr * math.sin(a), q * k * 1.14, zt + c * 0.36 + rr * math.cos(a)))
            K.tube(pts, k * 0.065, m, parent=g, smooth_path=False)
    K.box(k * 2.9, k * 2.35, c * 0.20, (0, 0, zt + c * 0.70), m, 0.003, 2, parent=g)
    K.box(k * 3.1, k * 2.7, c * 0.20, (0, 0, zt + c * 0.90), m, 0.004, 2, parent=g)
    return g


def sky_glass(name="winglass"):
    """Window pane by day: a dark room behind it, and sky, clouds and the houses across the street mirrored in it."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, (0.012, 0.014, 0.017), 0, 0.05, coat=0.5); tc = _new(m, "ShaderNodeTexCoord"); sp = _new(m, "ShaderNodeSeparateXYZ"); ns = _new(m, "ShaderNodeTexNoise", Scale=3.2, Detail=5); mp = _new(m, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1, 1, 2.2); _wire(m, tc.outputs["Object"], mp.inputs[0]); va = _new(m, "ShaderNodeVectorMath"); va.operation = "ADD"; _wire(m, mp.outputs[0], va.inputs[0]); _wire(m, tc.outputs["Reflection"], va.inputs[1]); _wire(m, va.outputs[0], ns.inputs["Vector"])
    gx = _new(m, "ShaderNodeSeparateXYZ"); _wire(m, tc.outputs["Generated"], gx.inputs[0]); ad = _new(m, "ShaderNodeMath"); ad.operation = "ADD"; _wire(m, gx.outputs[2], ad.inputs[0]); _wire(m, remap(m, ns.outputs["Fac"], 0.3, 0.7, -0.28, 0.28), ad.inputs[1])
    col = ramp(m, ad.outputs[0], [(0.10, (0.012, 0.014, 0.017)), (0.40, (0.050, 0.060, 0.070)), (0.52, (0.20, 0.27, 0.35)), (0.80, (0.42, 0.53, 0.66)), (1.0, (0.24, 0.36, 0.54))])
    _wire(m, col, _b(m).inputs["Emission Color"]); _b(m).inputs["Emission Strength"].default_value = 0.75
    return m


def window(w, h, loc, m_stone, arch=False, parent=None):
    """Tall window: stone frame, sill, small cornice, dark glass with warm light inside, glazing bars."""
    x, y, z = loc; g = group(parent, loc)
    gl = sky_glass()
    fr = K.mat("winframe", (0.10, 0.085, 0.07), 0.2, 0.4)
    K.box(w, 0.02, h, (0, 0.004, 0), gl, 0, parent=g)
    for s in (-1, 1):
        K.box(0.036, 0.055, h + 0.03, (s * (w / 2 + 0.018), -0.008, 0), m_stone, 0.005, 2, parent=g)
        K.box(0.010, 0.022, h, (s * (w / 2 - 0.005), -0.008, 0), fr, 0.002, 1, parent=g)
    K.box(w + 0.075, 0.055, 0.036, (0, -0.008, h / 2 + 0.018), m_stone, 0.005, 2, parent=g)
    K.box(w + 0.13, 0.085, 0.022, (0, -0.018, h / 2 + 0.050), m_stone, 0.005, 2, parent=g)
    K.box(w + 0.11, 0.085, 0.026, (0, -0.018, -h / 2 - 0.020), m_stone, 0.005, 2, parent=g)
    K.box(0.011, 0.022, h, (0, -0.008, 0), fr, 0.002, 1, parent=g)
    for q in (-0.17, 0.17):
        K.box(w, 0.022, 0.009, (0, -0.008, q * h), fr, 0.002, 1, parent=g)
    return g


@prop("bank", swing=14, yaw=-22, tags="stone bank building with columns", studio=dict(light=0.7), cam=dict(dist=10, height=1.75, look=(0, 0, 0.8)))
def bank():
    s, sj = stone("stonep", False, 1.08), stone("stonej", True)
    trim = stone("trim", False, 1.16)
    # pavement, steps
    pave = mottled("pave", [(0.3, (0.150, 0.146, 0.140)), (0.7, (0.235, 0.230, 0.220))], 4, 0.85, 0.2, 90)
    tc = _new(pave, "ShaderNodeTexCoord"); br = _new(pave, "ShaderNodeTexBrick", Scale=1.0, Brick_Width=0.17, Row_Height=0.11, Mortar_Size=0.0022); br.inputs["Color1"].default_value = (0.80, 0.80, 0.80, 1); br.inputs["Color2"].default_value = (1.05, 1.04, 1.02, 1); br.inputs["Mortar"].default_value = (0.40, 0.40, 0.40, 1)
    _wire(pave, tc.outputs["Object"], br.inputs["Vector"]); mx = _new(pave, "ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = 1.0; _wire(pave, _b(pave).inputs["Base Color"].links[0].from_socket, mx.inputs[6]); _wire(pave, br.outputs[0], mx.inputs[7]); _wire(pave, mx.outputs[2], _b(pave).inputs["Base Color"])
    ln = _new(pave, "ShaderNodeVectorMath"); ln.operation = "LENGTH"; sc = _new(pave, "ShaderNodeMapping"); sc.inputs["Location"].default_value = (0, 0.02, 0); sc.inputs["Scale"].default_value = (1 / 1.62, 1 / 1.38, 1); _wire(pave, tc.outputs["Object"], sc.inputs[0]); _wire(pave, sc.outputs[0], ln.inputs[0])
    fa = _new(pave, "ShaderNodeMapRange"); fa.interpolation_type = "SMOOTHERSTEP"; [setattr(fa.inputs[i + 1], "default_value", v) for i, v in enumerate((0.72, 1.0, 1.0, 0.0))]; _wire(pave, ln.outputs["Value"], fa.inputs[0]); _wire(pave, fa.outputs[0], _b(pave).inputs["Alpha"])      # the paving melts away, no slab
    face(3.4, 3.0, pave, (0, 0, 0.049))["nofit"] = 1
    for i in range(5):
        K.box(1.76 - i * 0.045, 0.66 - i * 0.065, 0.040, (0, -0.63 + i * 0.0325, 0.07 + i * 0.040), trim, 0.006, 2)
    z0 = 0.25
    K.box(1.62, 0.52, 0.02, (0, -0.42, z0 - 0.008), trim, 0.004)
    for x in (-0.90, 0.90):                      # low walls beside the steps with lamps
        K.box(0.13, 0.62, 0.20, (x, -0.62, 0.15), s, 0.008); K.box(0.16, 0.65, 0.030, (x, -0.62, 0.262), trim, 0.006)
        br = K.mat("bronze", (0.10, 0.075, 0.045), 1, 0.42, wear=0.1)
        K.lathe([(0.045, 0.277), (0.040, 0.30), (0.014, 0.32), (0.011, 0.50), (0.020, 0.515), (0.030, 0.525), (0, 0.53)], (x, -0.80, 0), br, 32, smooth=60)
        K.lathe([(0.0, 0.066), (0.010, 0.064), (0.022, 0.056), (0.024, 0.051), (0.0, 0.050)], (x, -0.80, 0.573), br, 32, smooth=60); K.sphere(0.052, (x, -0.80, 0.573), K.mat("lampglobe", (0.80, 0.79, 0.76), 0, 0.22, trans=0.35, coat=0.6, emis=(1.0, 0.80, 0.52), power=0.16), seg=32)
    # main block
    H = 1.17
    K.box(2.44, 1.08, H, (0, 0.34, H / 2 + 0.05), sj, 0.010); K.box(2.50, 1.14, 0.13, (0, 0.34, 0.115), s, 0.010)
    K.box(2.48, 1.12, 0.030, (0, 0.34, 0.735), trim, 0.006)
    for dz, g in ((0.0, 0.05), (0.035, 0.10), (0.070, 0.15)):
        K.box(2.44 + g, 1.08 + g, 0.036, (0, 0.34, H + 0.045 + dz), trim, 0.007, 2)
    K.box(2.40, 1.04, 0.15, (0, 0.34, H + 0.20), s, 0.008); K.box(2.46, 1.10, 0.030, (0, 0.34, H + 0.285), trim, 0.006)
    for q in (-1, 1):
        for x in (1.02,):
            window(0.17, 0.36, (q * x, -0.203, 0.42), trim); window(0.17, 0.27, (q * x, -0.203, 0.955), trim)
        for y in (0.0, 0.34, 0.68):              # side windows
            for z, hh in ((0.42, 0.36), (0.955, 0.27)):
                window(0.17, hh, (0, 0, 0), trim).matrix_basis = Matrix.Translation((q * 1.223, y, z)) @ Matrix.Rotation(q * PI / 2, 4, "Z")
        for z in (0.18 + i * 0.17 for i in range(6)):          # corner stones
            for a, b in ((0.15, 0.10),):
                K.box(a if int(z * 100) % 2 else b, 0.03, 0.080, (q * (1.22 - (a if int(z * 100) % 2 else b) / 2 + 0.012), -0.20, z + 0.05), trim, 0.006, 2)
    # portico: columns, beam, gable
    col = column(0.86, 0.056, trim)
    parts = joined(inside(col)); D.objects.remove(col)
    xs = (-0.72, -0.432, -0.150, 0.150, 0.432, 0.72)
    for i, x in enumerate(xs):
        o = parts if i == 0 else parts.copy()
        if i:
            K.link(o)
        o.location = (x, -0.60, z0)
    for x in xs[::5]:
        o = parts.copy(); K.link(o); o.location = (x, -0.27, z0)
    zt = z0 + 0.86
    K.box(1.66, 0.52, 0.060, (0, -0.42, zt + 0.030), trim, 0.006, 2)
    K.box(1.63, 0.50, 0.175, (0, -0.42, zt + 0.145), s, 0.004, 2); K.box(1.70, 0.56, 0.024, (0, -0.42, zt + 0.240), trim, 0.005, 2)
    dent = K.box(0.026, 0.03, 0.026, (0, -0.700, zt + 0.264), trim, 0.003, 1)
    K.copies(dent, [((-0.80 + i * 1.60 / 32, -0.700, zt + 0.264), (0, 0, 0)) for i in range(33) if i != 16])
    K.box(1.65, 0.54, 0.030, (0, -0.42, zt + 0.264), s, 0.004, 1)
    K.box(1.80, 0.66, 0.030, (0, -0.42, zt + 0.293), trim, 0.007, 2)
    zg = zt + 0.308; ap = 0.30
    K.extrude([(-0.84, 0), (0.84, 0), (0, ap)], 0.50, s, 0, (0, -0.40, zg), FRONT)
    for q in (-1, 1):
        L = math.hypot(0.90, ap); a = math.atan2(ap, 0.90)
        K.box(L + 0.016, 0.66, 0.036, (q * 0.45, -0.42, zg + ap / 2 + 0.022), trim, 0.007, 2, rot=(0, q * a, 0))
        K.box(L - 0.07, 0.04, 0.020, (q * 0.44, -0.672, zg + ap / 2 - 0.016), trim, 0.004, 2, rot=(0, q * a, 0))
    gd = K.mat("gilt", (0.95, 0.66, 0.26), 1, 0.30, wear=0.10)
    K.torus(0.090, 0.011, (0, -0.655, zg + 0.118), gd, "Y"); K.cyl(0.088, 0.012, (0, -0.655, zg + 0.118), K.mat("medal", (0.015, 0.035, 0.085), 0.1, 0.45), "Y", 0.002)
    K.text("₹", 0.150, 0.014, K.mat("ivory", (0.80, 0.74, 0.60), 0, 0.4), (0.0, -0.668, zg + 0.118), font="black")
    t = K.text("B A N K", 0.235, 0.022, K.mat("letters", (0.055, 0.038, 0.022), 0.8, 0.35), (0, -0.680, zt + 0.147), font="black", bevel=0.0025)
    t.scale = (1.25, 0.95, 1)
    # door wall inside the portico
    K.box(1.56, 0.03, 0.86, (0, -0.205, z0 + 0.42), sj, 0.002)
    K.box(0.42, 0.05, 0.64, (0, -0.215, z0 + 0.32), trim, 0.008); K.box(0.52, 0.08, 0.035, (0, -0.23, z0 + 0.655), trim, 0.006)
    bz = K.mat("doorbronze", (0.24, 0.13, 0.055), 1, 0.38, wear=0.12)
    warm = K.mat("doorglass", (0.05, 0.045, 0.04), 0, 0.08, coat=1.0, emis=(1.0, 0.62, 0.28), power=0.9)
    for q in (-1, 1):
        K.box(0.160, 0.03, 0.58, (q * 0.082, -0.238, z0 + 0.295), bz, 0.005, 2)
        K.box(0.106, 0.012, 0.26, (q * 0.082, -0.254, z0 + 0.40), warm, 0.002, 1); K.box(0.106, 0.016, 0.15, (q * 0.082, -0.250, z0 + 0.125), bz, 0.007, 2)
        for i in (-1, 1):
            K.box(0.005, 0.012, 0.26, (q * 0.082 + i * 0.020, -0.262, z0 + 0.40), bz, 0, parent=None)
        K.tube([(q * 0.018, -0.262, z0 + 0.23), (q * 0.018, -0.272, z0 + 0.24), (q * 0.018, -0.272, z0 + 0.31), (q * 0.018, -0.262, z0 + 0.32)], 0.004, K.brass(), smooth_path=False)
        window(0.17, 0.40, (q * 0.50, -0.226, z0 + 0.36), trim)
    K.point((0, -0.42, z0 + 0.72), 3.0, (1.0, 0.75, 0.45), 0.12)
    K.area("sunlow", (-4.0, -6.0, 5.0), (0, 0, 0.7), 0.5, 520, (1.0, 0.93, 0.84), reflect=False)
    return None


# ================================================================== coins
def relief(name):
    from PIL import Image
    a = np.asarray(Image.open(TEX + name + ".png")).astype(np.float32) / 65535
    return a


def sample(a, x, y):
    """Bilinear lookup, x and y from -1 to 1 (y up)."""
    n = a.shape[0]; u = np.clip((x + 1) / 2 * (n - 1), 0, n - 1.001); v = np.clip((1 - y) / 2 * (n - 1), 0, n - 1.001)
    i, j = v.astype(int), u.astype(int); fu, fv = u - j, v - i
    return (a[i, j] * (1 - fu) + a[i, j + 1] * fu) * (1 - fv) + (a[i + 1, j] * (1 - fu) + a[i + 1, j + 1] * fu) * fv


def coin_mesh(R=0.5, T=0.066, parent=None):
    """Two-metal coin lying flat, middle at 0: real relief on both faces, milled edge."""
    if "coinmesh" in D.meshes:
        o = D.objects.new("coin", D.meshes["coinmesh"]); return K.link(o, parent)
    nt, nr, amp = 840, 260, 0.024
    t = np.arange(nt) / nt * TAU; r = np.linspace(0.0, 0.985, nr) ** 0.92; rows, hs = [], []
    for nm, s in (("coin_a", 1), ("coin_b", -1)):
        h = relief(nm); X = np.outer(np.cos(t), r); Y = np.outer(np.sin(t), r)
        q = sample(h, X if s > 0 else -X, Y); hs.append(np.clip((q * 1.4 - 0.4) / 0.70, 0, 1)); z = (q - 1) * amp * 1.4 + T / 2
        rows.append(np.stack([X * R, Y * R, s * z], 2))
    mill = 1 - 0.0055 * (0.5 + 0.5 * np.cos(t * 140)) * np.where((t * 12 / TAU).astype(int) % 2 == 0, 1, 0)
    edge = []
    for rr, z, k in ((0.996, 0.5, 0), (1.0, 0.44, 0.4), (1.0, 0.36, 1), (1.0, -0.36, 1), (1.0, -0.44, 0.4), (0.996, -0.5, 0)):
        q = R * rr * (1 - (1 - mill) * k); edge.append(np.stack([q * np.cos(t), q * np.sin(t), np.full(nt, z * T)], 1))
    P = np.concatenate([rows[0], np.stack(edge, 1), rows[1][:, ::-1]], 1); nv = P.shape[1]
    F = grid_faces(nt, nv, wrap_u=True)
    v = F[:, 0] % nv; mi = np.ones(len(F), int); inner = int((r < 0.690).sum())
    mi[v < inner - 1] = 0; mi[v >= nv - inner] = 0
    ni = K.mat("coinni", (0.60, 0.585, 0.555), 1, 0.40, wear=0.05); br = K.mat("coinbr", (0.74, 0.47, 0.16), 1, 0.36, wear=0.06)
    for m in (ni, br):                      # dirt in the low parts makes the relief readable
        ao = _new(m, "ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = 0.030; ao.samples = 6
        base = _b(m).inputs["Base Color"].default_value[:3]
        _wire(m, ramp(m, ao.outputs["AO"], [(0.40, tuple(c * 0.16 for c in base)), (0.95, base)]), _b(m).inputs["Base Color"])
        at = _new(m, "ShaderNodeAttribute"); at.attribute_name = "relief"; mu = _new(m, "ShaderNodeMix"); mu.data_type = "RGBA"; mu.blend_type = "MULTIPLY"
        mu.inputs[0].default_value = 1.0; _wire(m, _b(m).inputs["Base Color"].links[0].from_socket, mu.inputs[6])
        _wire(m, ramp(m, at.outputs["Fac"], [(0.05, (0.50, 0.48, 0.46)), (0.55, (1, 1, 1))]), mu.inputs[7]); _wire(m, mu.outputs[2], _b(m).inputs["Base Color"])
        _wire(m, remap(m, at.outputs["Fac"], 0.0, 0.5, 0.46, 0.22), _b(m).inputs["Roughness"])
        at = _new(m, "ShaderNodeAttribute"); at.attribute_name = "relief"; mu = _new(m, "ShaderNodeMix"); mu.data_type = "RGBA"; mu.blend_type = "MULTIPLY"
        mu.inputs[0].default_value = 1.0; _wire(m, _b(m).inputs["Base Color"].links[0].from_socket, mu.inputs[6])
        _wire(m, ramp(m, at.outputs["Fac"], [(0.05, (0.50, 0.48, 0.46)), (0.55, (1, 1, 1))]), mu.inputs[7]); _wire(m, mu.outputs[2], _b(m).inputs["Base Color"])
        _wire(m, remap(m, at.outputs["Fac"], 0.0, 0.5, 0.46, 0.22), _b(m).inputs["Roughness"])
    o = fast(P.reshape(-1, 3), F[:, ::-1], [ni, br], True, parent, name="coinmesh", mat_index=mi)
    top = np.concatenate([hs[0], np.ones((nt, 6)), hs[1][:, ::-1]], 1).astype(np.float32)
    o.data.attributes.new("relief", "FLOAT", "POINT").data.foreach_set("value", np.ascontiguousarray(top).ravel())
    top = np.concatenate([hs[0], np.ones((nt, 6)), hs[1][:, ::-1]], 1).astype(np.float32)
    o.data.attributes.new("relief", "FLOAT", "POINT").data.foreach_set("value", np.ascontiguousarray(top).ravel())
    return o


@prop("coin", swing=16, yaw=-8, tags="stack of ten rupee style coins, gold and silver metal", studio=dict(world_power=0.8), cam=dict(height=2.7, look=(0, 0, 0.35)))
def coin():
    r = random.Random(3); T = 0.066; n = 10

    def put(loc, rot):
        o = coin_mesh(); o.rotation_mode = "XYZ"; o.location = loc; o.rotation_euler = rot; return o
    for i in range(n):
        put((0.36 + r.uniform(-0.022, 0.022), 0.30 + r.uniform(-0.022, 0.022), T * (i + 0.5)), (0, 0, r.uniform(0, 6.28) if i < n - 1 else 0.25))
    for i in range(4):
        put((-0.72 + r.uniform(-0.02, 0.02), 0.42 + r.uniform(-0.02, 0.02), T * (i + 0.5)), (0, 0, r.uniform(0, 6.28) if i < 3 else -0.3))
    a = rad(66)                               # one leans on the pile and shows its face
    put((-0.12, -0.34, 0.5 * math.sin(a) + T / 2 * math.cos(a)), (a, 0, rad(-6)))
    b = put((0.72, -0.62, T / 2), (0, 0, -0.35))
    return None


# ================================================================== notes
def bundle(parent=None, n=80, w=1.7, d=0.748, t=0.0026, seed=1):
    """Pack of notes with a paper band, lying flat, face up, bottom at 0."""
    g = group(parent); r = np.random.default_rng(seed); nx = 41
    x = np.linspace(-0.5, 0.5, nx); squeeze = 1 - 0.20 * np.exp(-((x * w) / 0.30) ** 2)
    V, F, U = [], [], []; base = 0
    for i in range(n):
        ox, oy, a = r.normal(0, 0.0045), r.normal(0, 0.0045), r.normal(0, 0.0022)
        curl = 0.0016 * i / n * (np.abs(x) * 2) ** 3 * r.uniform(0.4, 1.8) * (3 if i > n - 4 else 1)
        z = (i * t) * squeeze + curl * 6
        for lay in (0, 1):
            for yy in (-0.5, 0.5):
                X = x * w; Y = np.full(nx, yy * d)
                V.append(np.stack([X - Y * a + ox, Y + X * a + oy, z + lay * t * 0.86], 1)); U.append(np.stack([x + 0.5, np.full(nx, yy + 0.5)], 1))
        k = np.arange(nx - 1); A, B, C_, E = (base + q * nx for q in range(4))       # bottom front/back, top front/back
        F += [np.stack([C_ + k, C_ + k + 1, E + k + 1, E + k], 1), np.stack([A + k + 1, A + k, B + k, B + k + 1], 1),
              np.stack([A + k, A + k + 1, C_ + k + 1, C_ + k], 1), np.stack([B + k + 1, B + k, E + k, E + k + 1], 1),
              np.array([[A + nx - 1, B + nx - 1, E + nx - 1, C_ + nx - 1], [B, A, C_, E]])]
        base += 4 * nx
    note = print_mat("notem", "note", rough=0.62); bumpy(note, noise(note, 26, 4), 0.10)
    fast(np.concatenate(V), np.concatenate(F), note, False, g, uv=np.concatenate(U))
    h = n * t * 0.80 + 0.004; bw = 0.275                       # the band
    sec = K.rrect_pts(d + 0.016, h + 0.010, 0.008, 4)
    L = [0.0]
    pts = sec[len(sec) // 4 * 1:] + sec[:len(sec) // 4 * 1 + 1]
    for p, q in zip(pts, pts[1:]):
        L.append(L[-1] + math.dist(p, q))
    P = [[(x_, p[0], p[1] + h / 2) for p in pts] for x_ in np.linspace(-bw / 2, bw / 2, 3)]
    # picture runs across the note, readable from the front, on the top side
    UV = [[(0.5 + p[0] / 0.80, v) for p in pts] for v in (1, 0.5, 0)]
    m = print_mat("bandm", "band", rough=0.6)
    o = grid(P, m, parent=g, uv=UV, smooth=False, thick=0.003)
    return g, h


@prop("cash", swing=15, yaw=-14, tags="bundles of sample notes with paper bands", studio=dict(light=0.62), cam=dict(height=3.4, look=(0, 0, 0.35)))
def cash():
    a, h = bundle(seed=1); parts = inside(a); H = 80 * 0.0026 + 0.006
    a.location = (0, 0.42, 0); a.rotation_euler = (0, 0, rad(3))
    b, _ = bundle(seed=2); b.location = (0.03, 0.44, H); b.rotation_euler = (0, 0, rad(-7))
    clone(parts, (-0.04, 0.42, 2 * H), (0, 0, rad(5)))
    c, _ = bundle(seed=4); q = rad(58)
    c.location = (0.02, -0.40, 0.374 * math.sin(q) + 0.002); c.rotation_euler = (q, 0, rad(-4))
    return None


# ================================================================== bank card
def chip_mat(name="chipm"):
    if name in K.MATS:
        return K.MATS[name]
    m = print_mat(name, None, "chip", bump=0.9, dist=0.010, rgb=(0.93, 0.70, 0.36))
    sp = next(n for n in m.node_tree.nodes if n.type == "SEPARATE_COLOR")
    f = noise(m, 2.2, 6)
    gold = ramp(m, f, [(0.35, (0.72, 0.42, 0.12)), (0.65, (0.88, 0.58, 0.22))])
    mx = _new(m, "ShaderNodeMix"); mx.data_type = "RGBA"; mx.inputs[6].default_value = (0.045, 0.035, 0.022, 1)
    _wire(m, sp.outputs[0], mx.inputs[0]); _wire(m, gold, mx.inputs[7]); _wire(m, mx.outputs[2], _b(m).inputs["Base Color"])
    return m


def chip_plate(w, loc, parent=None, rot=(0, 0, 0)):
    h = w * 1770 / 1950
    return face(w, h, chip_mat(), loc, rot, w * 0.135, parent, 14)


def card_model(W=1.9, parent=None):
    """Bank card lying on its back, 85.6 x 54 mm scaled to W."""
    mm = W / 85.6; H = 54 * mm; T = 0.95 * mm; g = group(parent)
    K.rbox(W, H, T, 3.18 * mm, (0, 0, 0), K.mat("cardcore", (0.60, 0.66, 0.78), 0, 0.35, coat=0.3), 0.18 * mm, parent=g, n=16)
    m = print_mat("cardface", "card", "card_h", bump=0.85, dist=0.012, coat=0.7, coat_rough=0.10)
    face(W - 0.3 * mm, H - 0.3 * mm, m, (0, 0, T / 2 + 0.0004), r=3.05 * mm, parent=g, n=16)
    chip_plate(13.0 * mm, ((16 - 42.8) * mm, (27 - 23.9) * mm, T / 2 + 0.0012), g)
    st = K.mat("stripe", (0.012, 0.012, 0.014), 0, 0.35)
    face(W - 0.3 * mm, H - 0.3 * mm, K.mat("cardback", (0.035, 0.10, 0.26), 0, 0.35, coat=0.5), (0, 0, -T / 2 - 0.0004), (PI, 0, 0), 3.05 * mm, g, 16)
    face(W - 0.3 * mm, 12.7 * mm, st, (0, 16 * mm, -T / 2 - 0.0010), (PI, 0, 0), 0, g)
    return g


@prop("card", swing=20, yaw=-20, tags="blue debit card with gold chip, sample", ground=False, cam=dict(height=1.4, look=(0, 0, 0)))
def card():
    card_model().rotation_euler = (rad(76), 0, 0); D.objects["top"].visible_glossy = False
    K.area("sheen", (1.6, -3.6, 3.4), (0, 0, 0), 1.0, 70, sy=2.6)
    return None


@prop("card_chip", swing=16, yaw=-22, tags="gold contacts of a card chip, macro, cut piece of a card", ground=False, studio=dict(light=0.8),
      cam=dict(dist=5.0, height=2.9, look=(0, 0, 0), lens=100))
def card_chip():
    """A piece sawn out of the card: printed skin, white plastic core, and the contact plate in its milled pocket."""
    g = group(rot=(rad(27), 0, 0)); mm = 0.1; W, H = 85.6 * mm, 54 * mm; w, h, T = 2.12, 1.86, 0.095
    clear = K.mat("skin", (0.30, 0.42, 0.62), 0, 0.2, coat=0.8, coat_rough=0.06); core = K.mat("core", (0.70, 0.69, 0.66), 0, 0.55, bump=(60, 0.25))
    K.rbox(w - 0.012, h - 0.012, T * 0.74, 0.05, (0, 0, -T / 2), core, 0.004, parent=g); K.rbox(w, h, T * 0.13, 0.05, (0, 0, -T * 0.075), K.mat("ink", (0.02, 0.08, 0.30), 0, 0.3), 0.004, parent=g)
    K.rbox(w, h, T * 0.13, 0.05, (0, 0, -T * 0.925), clear, 0.004, parent=g)
    m = print_mat("cardmacro", "card", "card_h", bump=0.85, dist=0.05, coat=0.6, coat_rough=0.22)
    bumpy(m, noise(m, 30, 3), 0.025)
    x0, y0 = -16 * mm, 23.9 * mm             # the picture is placed so that its chip position is at the middle
    flat(K.rrect_pts(w - 0.008, h - 0.008, 0.046, 8), m, (0, 0, 0.0005), (0, 0, 0), g, (x0, y0 - H, x0 + W, y0))
    K.rbox(13.35 * mm, 12.15 * mm, 0.006, 1.9 * mm, (0, 0, 0.0005), K.mat("glue", (0.012, 0.013, 0.018), 0, 0.5), 0.002, parent=g, n=14)
    chip_plate(13.0 * mm, (0, 0, 0.0055), g)
    K.area("sheen", (1.6, -3.6, 3.0), (0, 0, 0), 0.8, 40, sy=2.6)
    return None


# ================================================================== cash machine
def atm_metal():
    return K.mat("atmgrey", (0.40, 0.42, 0.45), 0.2, 0.36, bump=(240, 0.10), wear=0.05, coat=0.3, coat_rough=0.25)


@prop("atm", swing=16, yaw=-28, tags="cash machine, lit screen, keypad, notes coming out", studio=dict(light=0.85), cam=dict(height=2.0, look=(0, 0, 1.0)))
def atm():
    gr, dk = atm_metal(), K.mat("atmdark", (0.035, 0.038, 0.045), 0.1, 0.40, bump=(240, 0.08), wear=0.06)
    # powder-coated blue panels: satin and lightly grained, so that they keep their colour at every angle (no mirror image of the rim lights)
    blue = K.mat("atmblue", (0.014, 0.082, 0.35), 0, 0.62, bump=(240, 0.08), wear=0.05, spec=0.22); st = K.brushed()
    for n in ("rimL", "rimR"):
        D.objects[n].data.energy *= 0.55
    W = 0.86
    # plinth, safe (lower part), upper part with sloping front
    K.box(W - 0.06, 0.74, 0.07, (0, 0.03, 0.035), dk, 0.01)
    lower = [(-0.42, 0.07), (0.42, 0.07), (0.42, 0.86), (-0.42, 0.86)]
    side(rounded(lower, 0.012), W - 0.02, gr, 0.008)
    K.box(W - 0.10, 0.02, 0.66, (0, -0.424, 0.46), gr, 0.010)                      # safe door
    face(W - 0.18, (W - 0.18) * 0.52, print_mat("atmfrontm", "atm_front", rough=0.35, coat=0.6), (0, -0.4355, 0.53), FRONT, 0.02)
    K.cyl(0.026, 0.016, (0.29, -0.437, 0.25), K.chrome(), "Y", 0.004); K.box(0.006, 0.006, 0.020, (0.29, -0.446, 0.25), K.black_plastic(), 0.001)
    # shelf with keypad
    shelf = rounded([(-0.55, 0.86), (0.42, 0.86), (0.42, 1.06), (-0.27, 1.06), (-0.53, 0.93)], 0.02)
    side(shelf, W - 0.02, dk, 0.010)
    kp = group(None, (0.10, -0.405, 1.0035), (math.atan2(0.13, 0.26), 0, 0))
    K.box(0.34, 0.225, 0.016, (0, 0, 0), st, 0.006, parent=kp)
    keys = [("1", 0, 0), ("2", 1, 0), ("3", 2, 0), ("4", 0, 1), ("5", 1, 1), ("6", 2, 1), ("7", 0, 2), ("8", 1, 2), ("9", 2, 2), ("0", 1, 3)]
    k0 = K.box(0.058, 0.038, 0.014, (0, 0, 0.012), K.steel(), 0.005, 2, parent=kp)
    for j in range(4):
        for i in range(4):
            x, y = -0.118 + i * 0.074, 0.076 - j * 0.050
            if i < 3:
                o = k0.copy(); K.link(o, kp); o.location = (x, y, 0.012)
            else:
                col = ((0.60, 0.03, 0.02), (0.75, 0.48, 0.02), (0.02, 0.36, 0.09), (0.30, 0.30, 0.32))[j]
                K.box(0.078, 0.038, 0.014, (x + 0.012, y, 0.012), K.plastic(f"key{j}", col), 0.005, 2, parent=kp)
    for s, i, j in keys:
        K.text(s, 0.032, 0.002, K.mat("keyink", (0.02, 0.02, 0.025), 0, 0.5), (-0.118 + i * 0.074, 0.076 - j * 0.050, 0.0200), (0, 0, 0), kp)
    D.objects.remove(k0)
    # screen part, leaning back
    side(rounded([(-0.26, 1.055), (0.42, 1.055), (0.42, 1.78), (-0.115, 1.78)], 0.01), W - 0.02, gr, 0.006)
    lean = math.atan2(0.145, 0.725); sc = group(None, (0, -0.1875, 1.4175), (PI / 2 - lean, 0, 0))   # picture plane: x right, y up the slope, z out
    K.rbox(0.60, 0.50, 0.030, 0.02, (-0.085, 0.045, 0.010), dk, 0.008, parent=sc)
    face(0.525, 0.394, print_mat("atmscr", "atm_screen", rough=0.08, emis=1.25, coat=0.7, coat_rough=0.03), (-0.085, 0.052, 0.0262), r=0.006, parent=sc)
    for q in (-1, 1):
        for j in range(4):
            K.box(0.020, 0.036, 0.012, (-0.085 + q * 0.281, 0.17 - j * 0.082, 0.028), st, 0.004, 2, parent=sc)
    # card slot with green light, receipt slot
    K.rbox(0.13, 0.115, 0.045, 0.02, (0.320, 0.10, 0.020), dk, 0.010, parent=sc)
    K.box(0.092, 0.010, 0.004, (0.320, 0.112, 0.0425), K.mat("hole", (0.004, 0.004, 0.005), 0, 0.6), 0.001, 1, parent=sc)
    K.box(0.100, 0.008, 0.005, (0.320, 0.082, 0.0425), K.glow("green", (0.10, 1.0, 0.30), 9), 0.002, 1, parent=sc)
    face(0.074, 0.047, print_mat("cardface", "card", "card_h", bump=0.85, dist=0.012, coat=0.7, coat_rough=0.10), (0.320, 0.123, 0.0445), (rad(76), 0, 0), 0.004, sc)
    K.rbox(0.13, 0.075, 0.025, 0.014, (0.320, -0.055, 0.012), dk, 0.008, parent=sc); K.box(0.095, 0.007, 0.004, (0.320, -0.050, 0.0245), K.mat("hole", (0.004, 0.004, 0.005), 0, 0.6), 0, parent=sc)
    K.quad(0.080, 0.060, (0.320, -0.080, 0.030), K.mat("slip", (0.80, 0.80, 0.77), 0, 0.6), (rad(-62), 0, 0), sc)
    # cash slot under the screen, notes
    K.rbox(0.42, 0.075, 0.050, 0.018, (-0.085, -0.285, 0.022), st, 0.010, parent=sc)
    K.box(0.345, 0.030, 0.004, (-0.085, -0.285, 0.0465), K.mat("hole", (0.004, 0.004, 0.005), 0, 0.6), 0.001, 1, parent=sc)
    K.box(0.345, 0.006, 0.005, (-0.085, -0.258, 0.0475), K.glow("green", (0.10, 1.0, 0.30), 9), 0.002, 1, parent=sc)
    note = print_mat("notem", "note", rough=0.62); notes = group(sc, (-0.085, -0.285, 0.0))
    for i in range(6):
        v = np.linspace(0, 1, 12); P = [[(x, -0.004 + i * 0.0024 + 0.0005 * i * q * q * 4 - 0.020 * q * q, q * 0.142) for q in v] for x in np.linspace(-0.161, 0.161, 3)]
        grid(P, note, parent=notes, thick=0.0008)
    # cheeks: side panels that stand forward, hood with the lit sign
    ch = rounded([(-0.36, 0.86), (0.43, 0.86), (0.43, 2.06), (-0.40, 2.06), (-0.40, 1.80, 0.10), (-0.20, 1.56, 0.25), (-0.36, 1.06, 0.12)], 0.03, 10)
    for q in (-1, 1):
        side(ch, 0.045, blue, 0.012, (q * (W / 2 + 0.010), 0, 0))
    side(rounded([(-0.38, 1.78), (0.42, 1.78), (0.42, 2.05), (-0.38, 2.05)], 0.02), W - 0.02, gr, 0.01)
    K.box(W - 0.05, 0.02, 0.225, (0, -0.382, 1.915), dk, 0.008)
    face(W - 0.08, (W - 0.08) * 0.2625, print_mat("atmsignm", "atm_sign", rough=0.12, emis=1.5, coat=0.6), (0, -0.3935, 1.915), FRONT, 0.008)
    K.box(W - 0.20, 0.10, 0.008, (0, -0.24, 1.777), K.glow("lamp", (1.0, 0.95, 0.86), 6), 0)
    K.point((0, -0.40, 1.70), 3.2, (1.0, 0.96, 0.9), 0.15)
    K.sphere(0.018, (0.33, -0.392, 1.805), K.black_glass(), seg=32); K.torus(0.020, 0.004, (0.33, -0.388, 1.805), st, "Y", seg=32)

    def anim(u):
        notes.location.z = -0.10 + 0.125 * ease(u, 0.15, 0.75)
    return anim


# ================================================================== QR stand
@prop("qr", swing=14, yaw=-24, tags="QR code stand on a shop counter, scan and pay", cam=dict(height=2.1, look=(0, 0, 0.8)))
def qr():
    H = 1.62; W = H * 1200 / 1700; a = rad(-13)
    for n in ("key", "top", "fill"):             # no white patches over the print
        D.objects[n].visible_glossy = False
    top = 0.10
    K.box(2.0, 1.15, top, (0, 0.05, top / 2), wood("counter", (0.13, 0.055, 0.022), (0.30, 0.145, 0.062)), 0.022, 5)
    g = group(None, (0, -0.10, top + 0.012), (a, 0, 0))
    K.box(W - 0.004, 0.012, H - 0.004, (0, 0.008, H / 2 + 0.03), K.mat("board", (0.75, 0.75, 0.73), 0, 0.5), 0.002, parent=g)
    K.quad(W, H, (0, 0.0005, H / 2 + 0.03), print_mat("qrm", "qr", rough=0.45, coat=0.25), parent=g)
    ac = pane("acryl", (0.95, 0.975, 0.97), 1.40)
    front(K.rrect_pts(W + 0.10, H + 0.10, 0.045, 10), 0.016, ac, 0.005, (0, -0.012, H / 2 + 0.03), g)
    front(K.rrect_pts(W + 0.10, H + 0.10, 0.045, 10), 0.014, ac, 0.005, (0, 0.024, H / 2 + 0.03), g)
    K.box(W + 0.10, 0.52, 0.020, (0, 0.12, top + 0.012), ac, 0.007)
    for q in (-1, 1):
        for z in (0.04, H + 0.02):
            K.cyl(0.020, 0.014, (q * (W / 2 + 0.022), -0.026, z), K.steel(), "Y", 0.004, 32, parent=g)
    for i, (x, y, z, r) in enumerate(((0.78, -0.30, 0, 0.3), (0.77, -0.29, 1, 2.0), (0.79, -0.31, 2, -0.2), (0.60, -0.42, 0, 0.5))):       # change on the counter
        o = coin_mesh(); o.scale = (0.24,) * 3; o.location = (x, y, top + 0.016 * z + 0.008); o.rotation_euler = (0, 0, r)
    return None


# ================================================================== map pin, navigation
def pin_model(h=1.0, parent=None, hole=True, red=(0.62, 0.012, 0.014)):
    """Glossy red map pin, its tip at 0, height h."""
    g = group(parent, scale=h); R = 0.29; zc = 1 - R
    D.objects["ground"].visible_glossy = False; a0 = rad(-36); P = [(0.0, 0.0), (0.010, 0.004), (0.020, 0.022)]
    t = Vector((R * math.cos(a0), zc + R * math.sin(a0)))
    for i in range(1, 25):                                         # neck: slim at the tip, runs smoothly into the ball
        u = i / 25; p0, p1, p2 = Vector((0.020, 0.022)), t + Vector((math.sin(a0), -math.cos(a0))) * 0.33, t
        q = p0 * (1 - u) ** 2 + p1 * 2 * u * (1 - u) + p2 * u * u; P.append(tuple(q))
    P += [(R * math.cos(a), zc + R * math.sin(a)) for a in [a0 + (PI / 2 - a0) * i / 40 for i in range(40)]] + [(0, 1.0)]
    m = K.mat("pinred", red, 0.0, 0.30, coat=0.7, coat_rough=0.04, spec=0.35)
    o = K.lathe(P, m=m, parent=g, smooth=80, seg=160)
    if hole:
        r = 0.125; d = math.sqrt(R * R - r * r)
        tool = K.cyl(r, 0.4, (0, -d + 0.045 - 0.2, zc), None, "Y", 0, 96, parent=g); bpy.context.view_layer.update(); K.cut(o, tool)
        w = K.mat("pinwhite", (0.80, 0.80, 0.79), 0, 0.25, coat=1.0)
        K.torus(r - 0.002, 0.012, (0, -d + 0.002, zc), m, "Y", g, 96)
        K.lathe([(0, 0.020), (0.06, 0.017), (0.10, 0.006), (r - 0.002, -0.012)], (0, -d + 0.020, zc), w, 96, "Y", g, 80)
    return g


@prop("pin", swing=11, yaw=-13, tags="steel map pin with a small red head stuck into a folded paper map", cam=dict(dist=4.6, height=4.3, look=(0, 0, 0.25), fstop=1.5, focus=(0, -0.35, 0.45)), fit=0.97, studio=dict(world_power=0.32))
def pin():
    for n in ("rimL", "rimR"):
        D.lights[n].energy *= 0.45
    D.lights["top"].energy *= 0.35; D.lights["fill"].energy *= 0.6; D.lights["key"].size = 0.6; D.objects["key"].location = (-4.0, -1.4, 5.4)
    K.aim(D.objects["key"], (0, 0, 0.2))                                     # a smaller lamp: the pin throws a clear shadow on the paper
    cork = mottled("corkboard", [(0.30, (0.13, 0.060, 0.022)), (0.48, (0.36, 0.20, 0.090)), (0.62, (0.46, 0.27, 0.13)), (0.75, (0.24, 0.12, 0.05))], 26, 0.85, 0.5, 60)
    K.box(2.24, 2.08, 0.085, (0, 0, 0.0425), cork, 0.018, 4); top = 0.085
    # part of a street map, folded: mountain and valley creases, a slight bow in every panel
    n = 161; x = np.linspace(-1, 1, n); X, Y = np.meshgrid(x, x, indexing="ij")
    fx = np.abs(((X * 1.5 + 0.5) % 2) - 1); fy = np.abs(((Y * 1.0 + 1) % 2) - 1)
    height = lambda X, Y, fx, fy: top + 0.006 + 0.060 * fx ** 1.15 + 0.022 * (1 - fy) + 0.006 * (1 + np.sin(3.1 * X + 1.3 * Y) * np.cos(2.3 * Y)) + 0.060 * np.clip(np.abs(X * Y) - 0.55, 0, 1)   # noqa: E731
    Z = height(X, Y, fx, fy)
    px, py = 0.0, -0.10; hx, hy = 1.05, 0.97                      # where the needle goes in
    d = np.hypot(X * hx - px, Y * hy - py); Z = Z + 0.012 * np.exp(-(d / 0.035) ** 2)
    P = np.stack([X * hx, Y * hy, Z], 2); uv = np.stack([0.50 + X * 0.34, 0.52 + Y * 0.315], 2)
    m = print_mat("mapm", "map", rough=0.62, gamma=1.7); bumpy(m, noise(m, 55, 5), 0.10, 0.006); grid(P, m, uv=uv, thick=0.006)
    k = np.unravel_index(np.argmin(d), d.shape); z0 = float(Z[k])
    # the pin leans a little, as when pushed in by hand
    g = group(None, (px, py, z0 - 0.02), (rad(-9), rad(13), 0)); L = 0.80; rh = 0.145; rn = 0.0170
    st = K.mat("needle", (0.62, 0.63, 0.66), 1, 0.16, wear=0.05)
    K.lathe([(rn * 0.55, 0.0), (rn, 0.07), (rn, L)], m=st, parent=g, seg=48, smooth=50)
    red = K.mat("pinhead", (0.56, 0.010, 0.012), 0, 0.24, coat=0.5, coat_rough=0.06, wear=0.05, spec=0.45)
    a0 = math.asin(0.034 / rh)                                     # moulded plastic ball with a short collar
    ball = [(rh * math.sin(a), L + rh * 0.96 - rh * math.cos(a)) for a in np.linspace(a0 * 1.5, PI, 60)]
    K.lathe([(rn, L - 0.035), (0.030, L - 0.035), (0.034, L - 0.030), (0.034, L + 0.002)] + ball[:-1] + [(0, L + rh * 1.96)], m=red, parent=g, seg=128, smooth=50)
    K.lathe([(0.0165, 0), (0.030, 0.0015), (0.036, 0.0)], (px, py, z0 + 0.0045), K.mat("pinhole", (0.16, 0.155, 0.15), 0, 0.8), 32)
    return None


@prop("gps", loop=True, frames=96, swing=7, yaw=-20, tags="phone navigation, map with route and glowing red position pin", cam=dict(height=2.6, look=(0, 0, 0.8)))
def gps():
    W, H, T, Rr = 0.985, 2.02, 0.10, 0.150
    g = group(None, (0, 0, 0), (rad(50), 0, 0))
    ti = K.mat("titan", (0.36, 0.36, 0.37), 1, 0.30, wear=0.05)
    K.rbox(W, H, T, Rr, (0, 0, 0), ti, 0.024, parent=g, n=16)
    K.rbox(W - 0.018, H - 0.018, 0.012, Rr - 0.009, (0, 0, T / 2 - 0.002), K.black_glass(), 0.0055, parent=g, n=16)
    zs = T / 2 + 0.0046; sw, sh = W - 0.062, H - 0.062
    face(sw, sh, print_mat("gpsm", "gps", rough=0.07, gamma=1.5, emis=0.95, coat=0.6, coat_rough=0.02), (0, 0, zs), r=Rr - 0.031, parent=g, n=16)
    K.cyl(0.016, 0.002, (0, H / 2 - 0.075, zs + 0.0005), K.black_glass(), bevel=0.0005, parent=g)
    for y, ln in ((0.34, 0.24), (0.68, 0.16)):
        K.box(0.018, ln, 0.044, (W / 2 + 0.002, y, 0), ti, 0.007, parent=g)
    # stand: bent metal plate behind the phone
    K.box(0.62, 1.10, 0.030, (0, -0.10, -T / 2 - 0.017), K.brushed(), 0.012, parent=g); K.box(0.62, 0.15, 0.030, (0, -H / 2 - 0.017, 0.012), K.brushed(), 0.012, rot=(PI / 2, 0, 0), parent=g)
    zb = -(H / 2 + 0.03) * math.sin(rad(50))
    side(K.rrect_pts(1.05, 0.034, 0.015, 6), 0.62, K.brushed(), 0.010, (0, 0.10, zb - 0.02))
    # place on the map: end of the route, 661 x 971 of 960 x 2000
    px, py = (661 / 960 - 0.5) * sw, (0.5 - 971 / 2000) * sh
    spot = group(g, (px, py, zs + 0.004))
    holder = group(spot, (0, 0, 0.012), (rad(-26), 0, 0)); p = pin_model(0.56, holder); p.rotation_euler = (0, 0, 0)
    def ringm(i):
        return K.mat(f"pulse{i}", (0.9, 0.05, 0.04), 0, 0.4, emis=(1.0, 0.030, 0.020), power=1.1)
    rings = []
    for i in range(2):
        m = ringm(i); rings.append((grid([[(r_ * math.cos(t), r_ * math.sin(t), 0) for r_ in (0.86, 1.0)] for t in np.linspace(0, TAU, 97)], m, parent=spot), m))
    K.cyl(0.036, 0.004, (0, 0, 0.002), K.glow("spot", (1.0, 0.06, 0.04), 2.5), parent=spot, bevel=0.001)
    lamp = K.point((0, 0, 0), 1.6, (1.0, 0.15, 0.10), 0.03); lamp.parent = spot; lamp.location = (0, 0, 0.12)

    def anim(u):
        holder.location.z = 0.012 + 0.045 * (0.5 - 0.5 * math.cos(TAU * 2 * u))
        for i, (o, m) in enumerate(rings):
            q = (u * 2 + i * 0.5) % 1.0
            o.scale = (0.05 + 0.27 * q,) * 2 + (1,); o.location.z = 0.001 + 0.001 * i
            _b(m).inputs["Alpha"].default_value = max(0.0, 0.95 * (1 - q) ** 1.3)
    return anim


# ================================================================== keys
def key_model(m, teeth, bow="round", parent=None):
    """Door key hanging down from its hole (at 0), 2 long; flat side faces the camera."""
    g = group(parent)
    if bow == "round":                       # wide oval bow
        head = [(0.40 * math.copysign(abs(math.cos(t)) ** 0.75, math.cos(t)), -0.20 + 0.36 * math.copysign(abs(math.sin(t)) ** 0.8, math.sin(t))) for t in
                [rad(-62 + i * (304 / 60)) for i in range(61)]]
    else:                                    # six-sided bow
        head = rounded([(0.20, -0.56), (0.43, -0.36), (0.43, 0.0), (0.24, 0.18), (-0.24, 0.18), (-0.43, 0.0), (-0.43, -0.36), (-0.20, -0.56)], 0.07, 6)
    w = 0.145; y0 = -0.545
    blade = [(-w - 0.045, y0 - 0.02), (-w - 0.045, y0 - 0.12), (-w, y0 - 0.14), (-w, -1.70), (-w + 0.10, -1.80), (0.0, -1.80)]
    x = w; pts = [(w + 0.045, y0 - 0.02), (w + 0.045, y0 - 0.12), (w, y0 - 0.14), (w, y0 - 0.20)]
    z = y0 - 0.22; step = (1.76 + z) / len(teeth)
    for d in teeth:                          # the cuts of the lock pins
        pts += [(w - d * 0.028, z - step * 0.32), (w - d * 0.028, z - step * 0.62)]; z -= step
        pts += [(w - 0.012, z + step * 0.06)]
    pts += [(0.06, -1.79)]
    out = head + blade + pts[::-1]
    T = 0.075; hole = K.rrect_pts(0.24, 0.13, 0.064, 8) if bow != "round" else circle(0.085, 40)
    o = front(out, T, m, 0.009, parent=g, holes=[hole])
    for q in (-1, 1):                        # milled grooves
        for x_, ww, d in ((-0.065, 0.040, 0.020), (0.022, 0.030, 0.016)):
            t = K.box(ww, 0.10, 1.32, (x_, q * (T / 2 + 0.05 - d), -1.235), None, 0, parent=g); bpy.context.view_layer.update(); K.cut(o, t)
    o.modifiers.clear(); K._finish(o, None, 30)
    dk = K.mat("engr", (0.10, 0.085, 0.06), 0.6, 0.6)
    if bow != "round":
        K.text("S&B", 0.15, 0.004, dk, (0, -T / 2, -0.24), parent=g); K.text("4 1 7 2", 0.060, 0.004, dk, (0, -T / 2, -0.40), parent=g)
    else:
        t = K.text("BOLTS", 0.125, 0.004, dk, (0, -T / 2, -0.27), parent=g)
        K.torus(0.105, 0.007, (0, -T / 2, 0), m, "Y", g, 64)
    return g


@prop("key", swing=17, yaw=-20, tags="two door keys on a steel ring", ground=False, studio=dict(world_power=0.8), cam=dict(height=0.4, look=(0, 0, -0.5)))
def key():
    ni = K.mat("nickelkey", (0.50, 0.485, 0.455), 1, 0.40, wear=0.04); br = K.mat("brasskey", (0.70, 0.45, 0.16), 1, 0.38, wear=0.05)
    D.objects["fill"].visible_glossy = False     # its mirror image would burn the flat sides white
    a = key_model(ni, (3, 1, 4, 2, 3), "hex"); a.rotation_euler = (0, rad(24), rad(8)); a.location = (0.0, -0.07, 0)
    b = key_model(br, (2, 4, 1, 3, 2), "round"); b.rotation_euler = (0, rad(-27), rad(-6)); b.location = (-0.0, 0.07, 0.0)
    R = 0.33; q = rad(38)                    # split ring: two turns of wire
    pts = [((R + 0.0) * math.sin(t) * math.sin(q) + (-0.032 + 0.064 * i / 200) * math.cos(q), (R) * math.sin(t) * math.cos(q) - (-0.032 + 0.064 * i / 200) * math.sin(q),
            R - 0.035 - R * math.cos(t)) for i in range(201) for t in [TAU * 2 * i / 200 + 1.9]]
    K.tube(pts, 0.029, K.chrome(), smooth_path=False)
    return None


# ================================================================== magnifier
@prop("magnifier", swing=12, yaw=-10, tags="magnifying glass over a printed page, letters look bigger", studio=dict(light=0.8), cam=dict(dist=5.4, height=8.6, look=(0, 0, 0.2)))
def magnifier():
    page = print_mat("pagem", "page", rough=0.7, gamma=1.25)
    n = 25; x = np.linspace(-0.5, 0.5, n); X, Y = np.meshgrid(x, x, indexing="ij")
    for i, (a, dx, dy) in enumerate(((0.05, 0.03, 0.04), (0, 0, 0))):
        P = np.stack([X * 1.9 + dx, Y * 1.9 + dy, 0.004 + 0.006 * i + 0.05 * np.clip(X + Y - 0.72, 0, 1) ** 1.4 + 0.004 * np.sin(X * 5)], 2)
        o = grid(P, page, uv=np.stack([X + 0.5, Y + 0.5], 2), thick=0.004); o.rotation_euler = (0, 0, a)
    g = group(None, (-0.14, 0.16, 0.60), (Matrix.Rotation(rad(27), 3, "X") @ Matrix.Rotation(rad(-47), 3, "Z")).to_euler())
    R = 0.56; ch = K.mat("magbrass", (0.86, 0.60, 0.25), 1, 0.17, wear=0.06)
    prof = [(R - 0.028, -0.055), (R + 0.030, -0.055), (R + 0.045, -0.040), (R + 0.045, 0.040), (R + 0.030, 0.055), (R - 0.028, 0.055), (R - 0.028, 0.030), (R - 0.012, 0.024),
            (R - 0.012, -0.024), (R - 0.028, -0.030), (R - 0.028, -0.055)]
    K.lathe(prof, m=ch, parent=g, seg=160, smooth=40)
    for z in (-0.020, 0.0, 0.020):
        K.torus(R + 0.045, 0.004, (0, 0, z), K.dark_metal(), parent=g, seg=160)
    rc = 1.75; edge = R - 0.010; cap = rc - math.sqrt(rc * rc - edge * edge)
    top = [(edge * math.sin(i / 30 * PI / 2), rc * 0 + math.sqrt(rc * rc - (edge * math.sin(i / 30 * PI / 2)) ** 2) - rc + cap + 0.012) for i in range(31)]
    K.lathe(top + [(r_, -z) for r_, z in top[::-1]], m=lens_glass("lens", (0.985, 1.0, 0.995), 1.52), parent=g, seg=160, smooth=60)
    # neck and turned handle, along +x of the group
    K.lathe([(0.0, 0.0), (0.050, 0.0), (0.050, 0.07), (0.066, 0.08), (0.066, 0.12), (0.050, 0.13), (0.045, 0.17), (0.070, 0.18), (0.078, 0.20), (0.078, 0.26), (0.0, 0.26)],
            (R + 0.035, 0, 0), ch, 64, "X", g, 40)
    hd = K.smooth_profile([(0.070, 0.25), (0.092, 0.33), (0.080, 0.50), (0.092, 0.72), (0.112, 0.95), (0.106, 1.10), (0.080, 1.17), (0.0, 1.19)], 10)
    K.lathe([(0, 0.25)] + [(max(0, a), b) for a, b in hd], (R + 0.035, 0, 0), wood("handle", (0.045, 0.014, 0.007), (0.15, 0.050, 0.022), "Z", 0.22, 0.9), 64, "X", g, 60)
    K.lathe([(0.076, 1.150), (0.084, 1.165), (0.070, 1.195), (0.030, 1.215), (0, 1.218)], (R + 0.035, 0, 0), ch, 64, "X", g, 60)
    return None


# ================================================================== book
def foil_cloth(name, mask, rgb):
    """Book cloth with a gold stamped picture."""
    if name in K.MATS:
        return K.MATS[name]
    m = mottled(name, [(0.35, tuple(c * 0.86 for c in rgb)), (0.65, rgb)], 7, 0.78, spec=0.3, sheen=0.15)
    wv = noise(m, (150, 150, 150), 2); bumpy(m, wv, 0.28, 0.006)
    t = _new(m, "ShaderNodeTexImage"); t.image = D.images.load(TEX + mask + ".png", check_existing=True); t.extension = "CLIP"
    b = _b(m).inputs; mx = _new(m, "ShaderNodeMix"); mx.data_type = "RGBA"; mx.inputs[7].default_value = (0.95, 0.68, 0.28, 1)
    _wire(m, t.outputs[1], mx.inputs[0]); _wire(m, b["Base Color"].links[0].from_socket, mx.inputs[6]); _wire(m, mx.outputs[2], b["Base Color"])
    _wire(m, t.outputs[1], b["Metallic"]); _wire(m, remap(m, t.outputs[1], 0, 1, 0.78, 0.27), b["Roughness"])
    return m


@prop("book", swing=18, yaw=32, tags="hardback book, cloth cover with gold title", cam=dict(height=2.9, look=(0, 0, 0.95)))
def book():
    W, H, T = 1.36, 1.96, 0.36; rgb = (0.014, 0.075, 0.085); bt = 0.034
    cl = foil_cloth("bookcloth", "book", rgb); sp = foil_cloth("bookspine", "spine", rgb); pl = foil_cloth("bookplain", "book", rgb)
    pl = mottled("plaincloth", [(0.35, tuple(c * 0.86 for c in rgb)), (0.65, rgb)], 7, 0.78, spec=0.3, sheen=0.15)
    if not _b(pl).inputs["Normal"].links:
        bumpy(pl, noise(pl, 150, 2), 0.28, 0.006)
    for q in (-1, 1):
        K.box(W, bt, H, (0.03, q * (T / 2 - bt / 2), H / 2), pl, 0.010, 4)
    K.quad(W - 0.022, H - 0.022, (0.03, -T / 2 - 0.0006, H / 2), cl)
    # rounded spine with joint grooves
    n = 41; t = np.linspace(-1, 1, n); xs = -W / 2 + 0.034 - 0.085 * np.cos(t * PI / 2) ** 0.9 - 0.030; ys = t * (T / 2 - 0.004)
    zz = np.linspace(0, 1, 3)
    P = [[(xs[i], ys[i], z * H) for z in zz] for i in range(n)]; UV = [[(0.5 - t[i] * 0.5, z) for z in zz] for i in range(n)]
    UV = [[((ys[i] / T + 0.5) * -1 + 1, z) for z in zz] for i in range(n)]
    grid(P, sp, uv=UV, thick=0.022)
    for q in (-1, 1):
        K.cyl(0.011, H - 0.03, (-W / 2 + 0.088, q * (T / 2 + 0.003), H / 2), K.mat("groove", tuple(c * 0.35 for c in rgb), 0, 0.9), bevel=0, verts=16)
        K.cyl(0.020, H - 0.004, (-W / 2 + 0.018, q * (T / 2 - 0.016), H / 2), pl, bevel=0.003, verts=24)
    # block of pages: thin wavy lines on three sides, hollow fore edge
    pg = K.mat("pages", (0.74, 0.69, 0.58), 0, 0.85)
    f = noise(pg, (1.5, 170, 1.5), 2, 0.4); bumpy(pg, f, 0.5, 0.008)
    _wire(pg, ramp(pg, f, [(0.38, (0.42, 0.36, 0.27)), (0.60, (0.78, 0.73, 0.62))]), _b(pg).inputs["Base Color"])
    T2 = T - 2 * bt - 0.002; xr = W / 2 - 0.035
    o = [(-W / 2 + 0.02 - 0.05 * math.cos(q * PI / 2), q * T2 / 2) for q in np.linspace(1, -1, 13)] + [(xr - 0.045 * math.cos(q * PI / 2), q * T2 / 2) for q in np.linspace(-1, 1, 13)]
    K.extrude(o, H - 0.075, pg, 0.002, (0, 0, H / 2))
    hb = K.mat("headband", (0.55, 0.42, 0.10), 0, 0.7)                     # stitched headband, ribbon
    K.tube([(-W / 2 + 0.005 - 0.045 * math.cos(q * PI / 2), q * T2 / 2, H - 0.035) for q in np.linspace(-1, 1, 11)], 0.013, hb)
    rb = K.mat("ribbonred", (0.45, 0.02, 0.02), 0, 0.42, sheen=0.4)
    s = np.linspace(0, 1, 26); path = [(-0.45 + 0.62 * a, 0.03, H - 0.030 + 0.0 * a) for a in s]
    lo = [(0.30 + 0.05 * math.sin(3 * a), -0.02 + 0.05 * a, 0.055 - 0.050 * a) for a in s]
    grid([[(x, y - 0.022, z + 0.004), (x, y + 0.022, z + 0.004)] for x, y, z in path], rb, thick=0.004)
    return None


# ================================================================== desk calendar
@prop("calendar", swing=16, yaw=-22, tags="desk calendar, one date marked red", cam=dict(height=2.0, look=(0, 0, 0.7)), studio=dict(light=0.8))
def calendar():
    W, H = 1.90, 1.425; a = rad(17); bd = K.mat("calboard", (0.045, 0.047, 0.055), 0, 0.6, bump=(120, 0.08)); z0 = 0.02
    pap = K.mat("calpaper", (0.70, 0.695, 0.67), 0, 0.7)
    top = (H + 0.12) * math.cos(a) + z0
    for q in (-1, 1):
        g = group(None, (0, 0, top), (q * a, 0, 0) if q > 0 else (-a, 0, 0))
        # local: the board hangs down from the binding; q = -1 is the front
        K.rbox(W + 0.10, 0.028, H + 0.16, 0.03, (0, 0, -(H + 0.16) / 2 + 0.035), bd, 0.006, parent=g, axis="Y")
        if q < 0:
            r = random.Random(2)
            for i in range(9):
                K.box(W + r.uniform(-0.004, 0.004), 0.0035, H, (r.uniform(-0.003, 0.003), -0.0165 - i * 0.0042, -H / 2 - 0.040 + r.uniform(-0.003, 0.003)), pap, 0.0008, 1, parent=g)
            n = 21; v = np.linspace(0, 1, n)          # top page, slightly bent
            P = [[(x, -0.0165 - 9 * 0.0042 - 0.002 - 0.030 * (1 - q_) ** 3 - 0.012 * (1 - q_) ** 2 * (x / W + 0.5), -H * (1 - q_) - 0.040) for q_ in v] for x in np.linspace(-W / 2, W / 2, 9)]
            grid(P, print_mat("calm", "calendar", rough=0.55, gamma=1.15), parent=g, thick=0.003)
    # wire binding
    wire = K.mat("wirewhite", (0.70, 0.71, 0.73), 1, 0.25); ring = K.torus(0.052, 0.0085, (0, 0, 0), wire, "X", seg=40); hole = K.cyl(0.015, 0.003, (0, 0, 0), K.mat("hole2", (0.01, 0.01, 0.012), 0, 0.8), "Y", 0, 20)
    P1 = []; P2 = []
    n = 26
    for i in range(n):
        x = -W / 2 + 0.09 + i * (W - 0.18) / (n - 1)
        for d in (-0.011, 0.011):
            P1.append(((x + d, -0.010, top - 0.022), (0, PI / 2, 0)))
        P2.append(((x, -0.0305 - 9 * 0.0042 - 0.006 + 0.0, top - 0.077), (-PI / 2 - a, 0, 0)))
    K.copies(ring, P1); D.objects.remove(ring)
    K.copies(hole, P2); D.objects.remove(hole)
    return None


# ================================================================== gift
def ribbon_mat(name="ribbon", rgb=(0.80, 0.53, 0.16)):
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, rgb, 0.45, 0.33, sheen=0.3, aniso=0.6)
    w = noise(m, (240, 14, 240), 2); return bumpy(m, w, 0.10, 0.004)


@prop("gift", swing=18, yaw=-28, tags="red gift box with golden ribbon bow", cam=dict(height=2.9, look=(0, 0, 0.8)), studio=dict(light=0.85))
def gift():
    S, H, L = 1.40, 1.02, 0.30
    paper = K.mat("giftpaper", (0.42, 0.010, 0.022), 0.0, 0.30, coat=0.5, coat_rough=0.15, wear=0.05); bumpy(paper, noise(paper, 5, 3), 0.06, 0.03)
    K.box(S, S, H, (0, 0, H / 2), paper, 0.014); K.box(S + 0.06, S + 0.06, L, (0, 0, H + 0.02), paper, 0.016)
    rb = ribbon_mat(); w = 0.20; zt = H + 0.02 + L / 2
    for rz in (0, PI / 2):                   # ribbon round the box
        g = group(rot=(0, 0, rz)); h2 = S / 2 + 0.030
        pth = [(-S / 2 - 0.004, 0.0), (-S / 2 - 0.004, H - 0.135), (-h2 - 0.004, H - 0.128), (-h2 - 0.004, zt - 0.014), (-h2 + 0.010, zt + 0.004), (h2 - 0.010, zt + 0.004),
               (h2 + 0.004, zt - 0.014), (h2 + 0.004, H - 0.128), (S / 2 + 0.004, H - 0.135), (S / 2 + 0.004, 0.0)]
        o = K.extrude([(x, z) for x, z in pth] + [(x * (1 + 0.006 / max(abs(x), 0.1)), z + (0.006 if z > H + 0.1 else 0)) for x, z in pth[::-1]], w, rb, 0.001, (0, 0, 0), FRONT, g)
    # bow: loops of satin
    B = group(None, (0, 0, zt + 0.02), (0, 0, rad(24)))

    def loop(ang, L_, lift, width, tilt=0.0, parent=B):
        n, k = 49, 9; P = []
        for i in range(n):
            t = i / (n - 1); a = TAU * t
            x = L_ * (0.5 - 0.5 * math.cos(a)) ** 0.75; z = lift * math.sin(a) * (0.5 - 0.5 * math.cos(a)) ** 0.35 * (1.0 if t < 0.5 else 0.45) + 0.03
            ww = width * (0.30 + 0.70 * (0.5 - 0.5 * math.cos(a)) ** 0.6)
            row = []
            for j in range(k):
                v = j / (k - 1) - 0.5
                fold = 0.035 * math.sin(v * 9.0) * (1 - (0.5 - 0.5 * math.cos(a))) ** 1.2 + 0.05 * v * v * (0.5 - 0.5 * math.cos(a))
                row.append((x, v * ww, z + fold + tilt * v * x))
            P.append(row)
        g_ = group(parent, rot=(0, 0, ang)); grid(P, rb, parent=g_, thick=0.006)
        return g_
    for a, L_, lf, ww, ti in ((0.0, 0.66, 0.36, 0.30, 0.10), (PI, 0.66, 0.36, 0.30, -0.10), (PI / 2 + 0.15, 0.52, 0.40, 0.27, 0.1), (-PI / 2 + 0.15, 0.52, 0.40, 0.27, -0.1)):
        loop(a, L_, lf, ww, ti)
    top_ = group(B, (0, 0, 0.10))
    for a, L_, lf in ((0.8, 0.40, 0.34), (0.8 + PI, 0.40, 0.34)):
        loop(a, L_, lf, 0.24, 0.0, top_)
    for a, ln in ((rad(-62), 0.82), (rad(-115), 0.74)):      # tails that hang over the edge
        g_ = group(B, rot=(0, 0, a)); P = []; n = 30
        for i in range(n):
            t = i / (n - 1); x = t * ln; z = 0.03 + 0.07 * math.sin(t * PI * 1.5) * (1 - t) + 0.012 * math.sin(t * 9)
            ww = 0.10 + 0.10 * min(1, t * 3); row = []
            for j in range(9):
                v = j / 8 - 0.5; row.append((x - (0.10 * (0.5 - abs(v)) * 2 * (t > 0.999)), v * ww, max(z + 0.02 * math.cos(v * 5) * (1 - t), 0.0)))
            P.append(row)
        grid(P, rb, parent=g_, thick=0.006)
    k = K.sphere(0.10, (0, 0, 0.11), rb, (1.0, 1.15, 0.85), B, 48)
    return None


# ================================================================== balance scale
def chain(p, q, link, parent, rings=None):
    """Fine chain from p to q: copies of one link."""
    p, q = Vector(p), Vector(q); n = max(2, int((q - p).length / 0.034)); d = (q - p).normalized(); base = d.to_track_quat("X", "Z").to_matrix().to_4x4(); out = []
    for i in range(n):
        o = link.copy(); K.link(o, parent)
        o.matrix_basis = Matrix.Translation(p + (q - p) * ((i + 0.5) / n)) @ base @ Matrix.Rotation(i % 2 * PI / 2, 4, "X"); out.append(o)
    return out


@prop("scale", loop=True, frames=110, swing=5, yaw=-14, tags="brass balance scale, coins against a weight", cam=dict(height=2.9, look=(0, 0, 0.95)))
def scale():
    br = K.mat("scalebrass", (0.80, 0.53, 0.20), 1, 0.22, wear=0.10); wd = wood("scalewood", (0.055, 0.018, 0.008), (0.17, 0.062, 0.026), "X", 0.28, 0.8)
    front_ = rounded([(-0.48, 0), (0.48, 0), (0.48, 0.05), (0.44, 0.10), (-0.44, 0.10), (-0.48, 0.05)], 0.012)
    front(front_, 0.52, wd, 0.012)
    for x in (-0.40, 0.40):
        for y in (-0.19, 0.19):
            K.cyl(0.03, 0.03, (x, y, -0.012), br)
    K.lathe(K.smooth_profile([(0.24, 0.10), (0.235, 0.125), (0.15, 0.145), (0.08, 0.18), (0.045, 0.26), (0.040, 0.32)], 6) + [(0.065, 0.33), (0.068, 0.35), (0.040, 0.37)] +
            K.smooth_profile([(0.036, 0.38), (0.046, 0.60), (0.034, 1.10), (0.030, 1.48)], 8) + [(0.055, 1.50), (0.058, 1.53), (0.036, 1.55), (0.034, 1.62), (0.0, 1.62)], m=br, smooth=50)
    zp = 1.66; K.box(0.12, 0.16, 0.10, (0, 0, zp - 0.01), br, 0.02)
    beam = group(None, (0, 0, zp)); A = 0.82
    top_ = [(x, 0.030 + 0.075 * (1 - abs(x) / A) ** 1.5 + 0.035 * math.sin(abs(x) / A * PI)) for x in np.linspace(-A, A, 61)]
    bot = [(x, -0.020 - 0.030 * (1 - abs(x) / A) + 0.040 * math.sin(abs(x) / A * PI)) for x in np.linspace(A, -A, 61)]
    front(top_ + bot, 0.036, br, 0.008, parent=beam); K.cyl(0.050, 0.23, (0, 0, 0.0), br, "Y", 0.010, parent=beam); K.cyl(0.022, 0.26, (0, 0, 0.0), K.steel(), "Y", 0.006, 6, parent=beam)
    K.lathe([(0, 0.25), (0.018, 0.235), (0.030, 0.205), (0.018, 0.175), (0.030, 0.150), (0.036, 0.09), (0, 0.08)], m=br, parent=beam, smooth=60, seg=48)
    front([(-0.010, 0), (0.010, 0), (0.002, -0.48), (-0.002, -0.48)], 0.008, K.steel(), 0.001, (0, -0.090, 0), beam)            # pointer
    arcp = arc(0.52, -112, -68, 24) + arc(0.44, -68, -112, 24)
    front(arcp, 0.010, K.mat("dialivory", (0.62, 0.58, 0.47), 0, 0.45), 0.002, (0, -0.066, zp)); K.box(0.03, 0.05, 0.03, (0, -0.045, zp - 0.48), br, 0.004)
    for i in range(-5, 6):
        q = rad(-90 + i * 4); K.box(0.0035, 0.004, 0.05 if i % 5 == 0 else 0.03, (0.485 * math.cos(q), -0.072, zp + 0.485 * math.sin(q)), K.mat("tick", (0.02, 0.02, 0.02), 0, 0.5), 0, 1, rot=(0, -q - PI / 2, 0))
    link = K.torus(0.0145, 0.0042, (0, 0, 0), br, seg=20); link.scale = (1.35, 0.85, 1); K.apply(link)
    link.data.transform(Matrix.Diagonal((1.35, 0.85, 1, 1))); link.scale = (1, 1, 1)
    pans = []; drop, Rp = 0.86, 0.36
    for s in (-1, 1):
        K.torus(0.030, 0.008, (s * (A - 0.012), 0, -0.012), br, "Y", beam, 40)
        h = group(None); pans.append((h, s))
        K.torus(0.026, 0.006, (0, 0, -0.045), br, "X", h, 40); K.sphere(0.022, (0, 0, -0.085), br, parent=h, seg=32)
        for k in range(3):
            a = TAU * k / 3 + 0.35 * s + PI / 2 * 0; e = (Rp * 0.97 * math.cos(a), Rp * 0.97 * math.sin(a), -drop + 0.02)
            chain((0.012 * math.cos(a), 0.012 * math.sin(a), -0.095), e, link, h); K.torus(0.016, 0.005, e, br, "Y", h, 24)
        bowl = K.smooth_profile([(0.0, -0.075), (0.14, -0.070), (0.26, -0.045), (0.34, -0.008), (Rp, 0.012)], 7)
        K.lathe(bowl + [(Rp + 0.010, 0.016), (Rp + 0.010, 0.008)] + [(r_, z - 0.010) for r_, z in bowl[::-1]], (0, 0, -drop), br, parent=h, smooth=60)
        if s < 0:
            r = random.Random(5)
            for i in range(20):
                o = coin_mesh(parent=h); o.scale = (0.21,) * 3
                q = r.uniform(0, 6.28); rr = 0.13 * (i % 5 > 0); o.location = (rr * math.cos(i * 1.6), rr * math.sin(i * 1.6), -drop - 0.052 + 0.0145 * (i // 5 * 1.6 + (i % 5 > 0) * 0.6) + 0.004)
                o.rotation_euler = (r.uniform(-0.1, 0.1), r.uniform(-0.1, 0.1), q)
        else:
            K.lathe([(0, 0), (0.105, 0), (0.115, 0.01), (0.115, 0.17), (0.105, 0.185), (0.05, 0.195), (0.030, 0.205), (0.026, 0.225), (0.040, 0.245), (0.045, 0.265), (0.030, 0.285), (0, 0.29)],
                    (0.02, 0, -drop - 0.066), K.mat("weight", (0.52, 0.53, 0.55), 1, 0.25, wear=0.08), parent=h, smooth=40, seg=64)
            K.text("100 g", 0.055, 0.003, K.mat("tick", (0.02, 0.02, 0.02), 0, 0.5), (0.02, -0.1155, -drop + 0.03), parent=h)
    D.objects.remove(link)

    def anim(u):
        a = rad(6.5) * math.sin(TAU * u); beam.rotation_euler = (0, a, 0)
        for h, s in pans:
            h.location = (s * (A - 0.012) * math.cos(a), 0, zp - 0.02 - s * (A - 0.012) * math.sin(a)); h.rotation_euler = (0, rad(1.6) * math.cos(TAU * u), 0)
    anim(0)
    return anim


# ================================================================== stopwatch, pressure gauge, trophy
def hand(L, w, tail, m, parent, y, tip=0.3):
    g = group(parent, (0, y, 0)); o = front([(-w, -tail), (w, -tail), (w * 0.9, 0), (w * tip, L), (-w * tip, L), (-w * 0.9, 0)], 0.008, m, 0.002, parent=g)
    return g


@prop("stopwatch", loop=True, frames=120, swing=6, yaw=-20, tags="mechanical stopwatch, running hand", ground=False, studio=dict(world_power=0.95), cam=dict(height=1.2, look=(0, 0, 0.1)))
def stopwatch():
    g = group(rot=(rad(-6), 0, 0)); ch = K.mat("swcase", (0.62, 0.63, 0.66), 1, 0.13, wear=0.05); R = 0.80
    case = [(0.0, 0.17), (0.62, 0.165), (0.74, 0.13), (0.80, 0.06), (0.81, 0.0), (0.80, -0.06), (0.785, -0.10), (0.80, -0.115), (0.80, -0.135), (0.775, -0.165), (0.725, -0.185), (0.700, -0.180), (0.690, -0.150), (0.690, -0.120), (0, -0.120)]
    K.lathe(case, m=ch, axis="Y", parent=g, seg=192, smooth=35)
    face(1.40, 1.40, print_mat("swdial", "stopwatch", rough=0.55), (0, -0.1225, 0), FRONT, 0.695, g, 48)
    K.lathe([(0.0, -0.205), (0.30, -0.200), (0.55, -0.185), (0.695, -0.160), (0.700, -0.155)], m=pane("watchglass", (0.97, 0.985, 0.985), 1.40), axis="Y", parent=g, seg=128, smooth=80)
    bl = K.mat("handblue", (0.015, 0.03, 0.10), 0.7, 0.25); rd = K.mat("handred", (0.55, 0.015, 0.012), 0.1, 0.3)
    big = hand(0.61, 0.017, 0.20, rd, g, -0.150, 0.18); K.cyl(0.040, 0.010, (0, 0, -0.10), rd, "Y", 0.002, parent=big); K.cyl(0.040, 0.020, (0, -0.152, 0), K.brass(), "Y", 0.006, 48, parent=g)
    sm = hand(0.115, 0.009, 0.03, bl, group(g, (0, 0, 0.245)), -0.132); sm.rotation_euler = (0, rad(84), 0); K.cyl(0.014, 0.014, (0, -0.135, 0.245), K.brass(), "Y", 0.003, 24, parent=g)
    # crown, side pushers, ring
    K.cyl(0.075, 0.12, (0, 0, 0.855), ch, bevel=0.01, parent=g)
    n = 40; P = []
    for z, r in ((0.90, 0.118), (0.912, 0.132), (1.055, 0.132), (1.070, 0.118)):
        P.append([(r * (1 + 0.045 * math.cos(n * t)) * math.cos(t), r * (1 + 0.045 * math.cos(n * t)) * math.sin(t), z) for t in [TAU * i / 320 for i in range(320)]])
    grid(np.array(P).transpose(1, 0, 2), ch, wrap_u=True, parent=g, smooth=True); K.lathe([(0.119, 1.069), (0.10, 1.082), (0, 1.086)], m=ch, parent=g, smooth=60); K.lathe([(0.119, 0.901), (0.07, 0.895)], m=ch, parent=g)
    for q in (-1, 1):
        p = group(g, rot=(0, q * rad(38), 0)); K.cyl(0.040, 0.14, (0, 0, 0.86), ch, bevel=0.005, parent=p); K.lathe([(0.0, 0.90), (0.075, 0.90), (0.082, 0.910), (0.082, 0.965), (0.070, 0.982), (0, 0.988)], m=ch, parent=p, smooth=40, seg=64)
    pts = [(0.235 * math.sin(rad(a)), 0, 1.12 - 0.235 * math.cos(rad(a))) for a in range(38, 323, 6)]
    K.tube(pts, 0.026, ch, parent=g); K.cyl(0.030, 0.33, (0, 0, 0.935), ch, "X", 0.008, 32, parent=g)

    def anim(u):
        big.rotation_euler = (0, TAU * u, 0)
    return anim


@prop("gauge_meter", loop=True, frames=110, swing=5, yaw=-20, tags="pressure gauge on a pipe, needle moving", cam=dict(height=1.5, look=(0, 0, 0.95)))
def gauge_meter():
    g = group(None, (0, 0, 1.38)); st = K.mat("gsteel", (0.55, 0.56, 0.58), 1, 0.22, wear=0.08); br = K.brass()
    K.lathe([(0.0, 0.22), (0.60, 0.215), (0.645, 0.18), (0.655, 0.10), (0.655, -0.10), (0.675, -0.11), (0.690, -0.13), (0.690, -0.175), (0.670, -0.200), (0.630, -0.205), (0.612, -0.190), (0.605, -0.150), (0, -0.150)],
            m=st, axis="Y", parent=g, seg=192, smooth=35)
    face(1.22, 1.22, print_mat("gdial", "gauge", rough=0.55), (0, -0.1525, 0), FRONT, 0.605, g, 48)
    K.lathe([(0.0, -0.186), (0.615, -0.186)], m=pane("watchglass", (0.97, 0.985, 0.985), 1.40), axis="Y", parent=g, seg=96)
    nd = hand(0.455, 0.020, 0.15, K.mat("needle", (0.012, 0.012, 0.014), 0, 0.35), g, -0.168, 0.12); K.cyl(0.050, 0.022, (0, -0.172, 0), K.mat("needle", (0.012, 0.012, 0.014), 0, 0.35), "Y", 0.006, 48, parent=g)
    # brass stem with hexagon, tee on a pipe
    K.cyl(0.085, 0.16, (0, 0.02, 0.70), br, bevel=0.01); K.cyl(0.155, 0.14, (0, 0.02, 0.60), br, bevel=0.016, verts=6)
    P = [(0.0, 0.54), (0.088, 0.54)]
    for i in range(5):
        P += [(0.100, 0.53 - i * 0.024), (0.084, 0.518 - i * 0.024)]
    K.lathe(P, (0, 0.02, 0), br, smooth=60)
    ir = K.mat("pipecast", (0.30, 0.31, 0.325), 1, 0.42, bump=(70, 0.30), wear=0.10)
    K.lathe([(0.0, 0.44), (0.13, 0.44), (0.165, 0.43), (0.170, 0.38), (0.165, 0.33), (0.145, 0.32), (0.145, 0.18)], (0, 0.02, 0), ir, smooth=40)
    K.lathe([(0.0, -0.36), (0.185, -0.36), (0.200, -0.35), (0.200, -0.26), (0.185, -0.25), (0.160, -0.24), (0.160, 0.24), (0.185, 0.25), (0.200, 0.26), (0.200, 0.35), (0.185, 0.36), (0, 0.36)], (0, 0.02, 0.20), ir, 96, "X", None, 40)
    K.cyl(0.128, 1.62, (0, 0.02, 0.20), K.mat("pipe", (0.42, 0.43, 0.45), 1, 0.36, wear=0.10, bump=(40, 0.05)), "X", 0.012)

    def anim(u):
        v = 4.6 - 2.5 * math.cos(TAU * u) + 0.10 * math.sin(TAU * 7 * u) * math.sin(PI * u) ** 2
        nd.rotation_euler = (0, rad(-135 + 27 * v), 0)
    return anim


@prop("trophy", swing=22, yaw=-10, tags="golden winner's cup on a black marble base", cam=dict(height=1.5, look=(0, 0, 0.95)), studio=dict(world_power=0.7))
def trophy():
    go = K.mat("cupgold", (1.0, 0.62, 0.18), 1, 0.16, wear=0.05)
    mb = mottled("marble", [(0.42, (0.008, 0.008, 0.010)), (0.60, (0.020, 0.020, 0.024)), (0.66, (0.22, 0.21, 0.19)), (0.70, (0.015, 0.015, 0.018))], 2.4, 0.12, coat=1.0)
    K.box(0.92, 0.92, 0.10, (0, 0, 0.05), mb, 0.014); K.box(0.76, 0.76, 0.30, (0, 0, 0.25), mb, 0.012)
    K.box(0.50, 0.012, 0.17, (0, -0.384, 0.25), go, 0.005); K.text("WINNER", 0.105, 0.004, K.mat("engr2", (0.05, 0.03, 0.01), 0.3, 0.5), (0, -0.391, 0.25), font="black")
    P = K.smooth_profile([(0.30, 0.40), (0.295, 0.425), (0.22, 0.45), (0.11, 0.50), (0.060, 0.58), (0.050, 0.64)], 7) + [(0.085, 0.655), (0.105, 0.685), (0.105, 0.705), (0.085, 0.735), (0.052, 0.745)] + \
        K.smooth_profile([(0.055, 0.76), (0.10, 0.80), (0.24, 0.87), (0.355, 1.00), (0.405, 1.18), (0.42, 1.38), (0.445, 1.60), (0.485, 1.74)], 9) + [(0.498, 1.752), (0.498, 1.768), (0.482, 1.772)] + \
        K.smooth_profile([(0.470, 1.74), (0.430, 1.60), (0.405, 1.38), (0.385, 1.18), (0.33, 1.02), (0.20, 0.90), (0, 0.87)], 7)
    K.lathe(P, m=go, seg=192, smooth=50)
    for z, r in ((1.275, 0.413), (1.600, 0.447)):
        K.torus(r, 0.011, (0, 0, z), go, seg=160)
    n = 18                                   # leaves round the lower bowl
    for k in range(n):
        a = TAU * k / n; pts = []
        for t in np.linspace(0, 1, 9):
            r_ = 0.10 + (0.386 - 0.10) * t ** 0.62; z = 0.795 + 0.30 * t ** 1.5; pts.append((r_ * math.cos(a), r_ * math.sin(a), z))
        K.tube(pts, 0.026, go, radii=[max(0.15, math.sin(PI * min(1, 0.12 + 0.88 * t)) ** 0.7) for t in np.linspace(0, 1, 9)])
    for s in (-1, 1):                        # S-shaped handles
        pts = [(s * x, 0, z) for x, z in ((0.435, 1.55), (0.56, 1.66), (0.70, 1.63), (0.745, 1.48), (0.69, 1.30), (0.56, 1.14), (0.47, 1.05), (0.375, 1.04))]
        K.tube(pts, 0.032, go, radii=[0.8, 1.0, 1.15, 1.25, 1.15, 1.0, 0.9, 0.8]); K.sphere(0.045, (s * 0.57, 0, 1.675), go, seg=40); K.sphere(0.036, (s * 0.60, 0, 1.115), go, seg=40)
    st = []                                  # star on the front
    for i in range(10):
        r_ = 0.150 if i % 2 == 0 else 0.062; a = PI / 2 + TAU * i / 10; st.append((r_ * math.cos(a), r_ * math.sin(a)))
    s_ = front(st, 0.030, K.mat("stargold", (0.95, 0.62, 0.22), 1, 0.42), 0.012, (0, -0.432, 1.435)); s_.rotation_euler = (PI / 2 + rad(-5), 0, 0)
    return None


# ================================================================== warning light
@prop("warning_light", loop=True, frames=96, swing=4, yaw=-14, tags="red rotating warning light", cam=dict(height=1.9, look=(0, 0, 0.8)), studio=dict(light=0.75))
def warning_light():
    dk = K.mat("wlbase", (0.030, 0.031, 0.036), 0.1, 0.40, bump=(200, 0.10), wear=0.06); R = 0.56
    K.lathe([(0, 0), (0.80, 0), (0.82, 0.015), (0.82, 0.075), (0.80, 0.095), (0.70, 0.105), (0.665, 0.13), (0.655, 0.34), (0.64, 0.365), (0.60, 0.375), (0, 0.375)], m=dk, seg=160)
    for k in range(4):
        a = TAU * k / 4 + PI / 4; K.cyl(0.055, 0.012, (0.745 * math.cos(a), 0.745 * math.sin(a), 0.101), K.steel(), bevel=0.003); K.cyl(0.032, 0.03, (0.745 * math.cos(a), 0.745 * math.sin(a), 0.115), K.steel(), bevel=0.004, verts=6)
    K.lathe([(0.60, 0.372), (0.625, 0.385), (0.625, 0.425), (0.60, 0.44)], m=K.chrome(), seg=160)
    # dome: red clear plastic with vertical ribs
    m = K.mat("dome", (0.8, 0.02, 0.01)); nt = m.node_tree; out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    tr = _new(m, "ShaderNodeBsdfTransparent"); tr.inputs[0].default_value = (0.86, 0.030, 0.018, 1)
    gl = _new(m, "ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = 0.05; tl = _new(m, "ShaderNodeBsdfTranslucent"); tl.inputs[0].default_value = (0.75, 0.015, 0.010, 1)
    fr = _new(m, "ShaderNodeFresnel", IOR=1.5); a1 = _new(m, "ShaderNodeMixShader"); a2 = _new(m, "ShaderNodeMixShader"); a1.inputs[0].default_value = 0.30
    em = _new(m, "ShaderNodeEmission"); em.inputs[0].default_value = (1.0, 0.035, 0.012, 1); ad = _new(m, "ShaderNodeAddShader")
    # light spot on the dome that turns with the mirror: dot(direction from the axis, beam direction)
    tc = _new(m, "ShaderNodeTexCoord"); nz = _new(m, "ShaderNodeVectorMath"); nz.operation = "NORMALIZE"; dt = _new(m, "ShaderNodeVectorMath"); dt.operation = "DOT_PRODUCT"
    sb = _new(m, "ShaderNodeVectorMath"); sb.operation = "SUBTRACT"; sb.inputs[1].default_value = (0, 0, 0.80)
    _wire(m, tc.outputs["Object"], sb.inputs[0]); _wire(m, sb.outputs[0], nz.inputs[0]); _wire(m, nz.outputs[0], dt.inputs[0])
    pw = _new(m, "ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 7.0; cl = _new(m, "ShaderNodeMath"); cl.operation = "MAXIMUM"; cl.inputs[1].default_value = 0.0
    _wire(m, dt.outputs["Value"], cl.inputs[0]); _wire(m, cl.outputs[0], pw.inputs[0]); mu = _new(m, "ShaderNodeMath"); mu.operation = "MULTIPLY_ADD"; mu.inputs[1].default_value = 5.0; mu.inputs[2].default_value = 0.06
    _wire(m, pw.outputs[0], mu.inputs[0]); _wire(m, mu.outputs[0], em.inputs[1])
    ln = nt.links.new
    ln(tr.outputs[0], a1.inputs[1]); ln(tl.outputs[0], a1.inputs[2]); ln(fr.outputs[0], a2.inputs[0]); ln(a1.outputs[0], a2.inputs[1]); ln(gl.outputs[0], a2.inputs[2])
    ln(a2.outputs[0], ad.inputs[0]); ln(em.outputs[0], ad.inputs[1]); ln(ad.outputs[0], out.inputs[0])
    prof = [(R, 0.42), (R - 0.004, 0.70), (R - 0.012, 1.02)] + K.smooth_profile([(R - 0.018, 1.10), (R - 0.05, 1.22), (R - 0.15, 1.33), (R - 0.33, 1.395), (0.0, 1.41)], 8)
    nt_ = 360; t = np.arange(nt_) / nt_ * TAU; P = np.empty((nt_, 0, 3)); zs = [(R, z) for z in np.linspace(0.42, 1.04, 24)] + prof[3:]; rows = []
    for r_, z in zs:
        k = 0.010 * np.clip((1.16 - z) / 0.12, 0, 1) * np.clip((z - 0.44) / 0.04, 0, 1); q = r_ * (1 + k * (np.abs(np.sin(t * 22)) - 0.5) * 1.6)
        rows.append(np.stack([q * np.cos(t), q * np.sin(t), np.full(nt_, z)], 1))
    dome = grid(np.stack(rows, 1), m, wrap_u=True)
    # turning mirror and lamp
    ro = group(None, (0, 0, 0)); ch = K.mat("mirror", (0.85, 0.86, 0.88), 1, 0.05)
    K.cyl(0.30, 0.05, (0, 0, 0.42), dk, parent=ro); K.cyl(0.05, 0.22, (0, 0, 0.53), K.steel(), parent=ro)
    n = 40; U, V = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij"); X = U * 0.30 * np.sqrt(1 - V * V * 0.5); Z = V * 0.27 * np.sqrt(1 - U * U * 0.5)
    Y = 0.20 - 1.55 * (X * X + Z * Z); grid(np.stack([X, Y, Z + 0.80], 2), ch, parent=ro, thick=0.014)
    K.sphere(0.055, (0, -0.02, 0.80), K.glow("lampcore", (1.0, 0.42, 0.20), 45), (1, 1, 1.3), ro, 32); K.cyl(0.040, 0.12, (0, -0.02, 0.69), K.brass(), parent=ro)
    sp = D.lights.new("beam", "SPOT"); sp.energy = 60; sp.color = (1.0, 0.25, 0.15); sp.spot_size = rad(70); sp.spot_blend = 0.6; so = D.objects.new("beam", sp); K.link(so, ro)
    so.location = (0, -0.05, 0.80); so.rotation_euler = (PI / 2, 0, 0); so.visible_camera = False

    def anim(u):
        a = TAU * 2 * u; ro.rotation_euler = (0, 0, a); dt.inputs[1].default_value = (math.sin(a), -math.cos(a), 0.10)
    return anim


# ================================================================== stairs
@prop("stairs", swing=14, yaw=40, tags="staircase, oak steps, glass sides, steel handrail", cam=dict(height=3.6, look=(0, 0, 0.9)), studio=dict(light=0.8))
def stairs():
    n, run, rise, wd = 8, 0.215, 0.165, 0.92; x0 = -0.98
    con = mottled("concr", [(0.30, (0.30, 0.295, 0.285)), (0.55, (0.40, 0.395, 0.38)), (0.75, (0.48, 0.475, 0.46))], 3.0, 0.8, 0.18, 60)
    oak = wood("oak", (0.23, 0.115, 0.045), (0.42, 0.245, 0.110), "Y", 0.42, 0.2)
    pts = [(x0, 0)]
    for i in range(n):
        pts += [(x0 + i * run, (i + 1) * rise), (x0 + (i + 1) * run, (i + 1) * rise)]
    xe = x0 + n * run + 0.30; zt = n * rise
    pts[-1] = (xe, zt); pts += [(xe, zt - 0.20), (x0 + n * run - 0.06, zt - 0.20), (x0 + 0.36, 0)]
    front(pts, wd - 0.05, con, 0.006)
    for i in range(n):
        ln = run + 0.030 if i < n - 1 else run + 0.33
        K.box(ln, wd, 0.034, (x0 + i * run - 0.030 + ln / 2, 0, (i + 1) * rise + 0.017), oak, 0.009, 4)
        K.box(0.008, wd - 0.12, 0.004, (x0 + i * run + 0.008, 0, (i + 1) * rise + 0.0345), K.black_plastic(), 0.001, 1)
    K.box(0.30, wd - 0.05, zt - 0.20, (xe - 0.13, 0, (zt - 0.20) / 2), con, 0.006)         # wall under the landing
    st = K.mat("railsteel", (0.52, 0.53, 0.55), 1, 0.24, wear=0.06); gl = pane("stairglass", (0.86, 0.95, 0.93), 1.45)
    sl = rise / run; hz = 0.62
    for q in (-1, 1):
        y = q * (wd / 2 + 0.018)
        L = lambda x: rise + 0.03 + (x - x0) * sl                               # noqa: E731  nosing line
        xa, xb = x0 + 0.03, x0 + (n - 1) * run
        cor = [(xa, L(xa) - 0.12), (xb, L(xb) - 0.12), (xe - 0.03, L(xb) - 0.12), (xe - 0.03, L(xb) + hz), (xb, L(xb) + hz), (xa, L(xa) + hz)]
        front(rounded(cor, 0.02), 0.014, gl, 0.003, (0, y, 0))
        edge = K.mat("glassedge", (0.10, 0.30, 0.25), 0, 0.15, coat=1.0)
        for p, r in zip(cor, cor[1:] + cor[:1]):
            K.tube([(p[0], y, p[1]), (r[0], y, r[1])], 0.0045, edge, smooth_path=False)
        rail = [(xa - 0.10, y, L(xa) + hz + 0.022 - 0.06), (xa - 0.02, y, L(xa) + hz + 0.022 - 0.01), (xb - 0.02, y, L(xb) + hz + 0.018), (xb + 0.04, y, L(xb) + hz + 0.030), (xe + 0.01, y, L(xb) + hz + 0.030)]
        K.tube(rail, 0.028, st, smooth_path=False)
        for i in (0, 2, 4, 6):                       # round clamps that hold the glass
            for dz in (0.0,):
                x = x0 + (i + 0.55) * run; K.cyl(0.034, 0.030, (x, y + q * 0.012, L(x) - 0.055), st, "Y", 0.005, 48)
        K.cyl(0.034, 0.030, (xe - 0.12, y + q * 0.012, L(xb) - 0.06), st, "Y", 0.005, 48)
    return None


# ================================================================== spanner
@prop("tool_wrench", swing=15, yaw=-14, tags="chrome combination spanner", ground=False, studio=dict(world_power=1.5), cam=dict(height=0.6, look=(0, 0, 0)))
def tool_wrench():
    for n in ("fill", "key"):                    # their mirror images would burn the flat faces white
        D.objects[n].visible_glossy = False
    g = group(rot=(0, rad(36), 0)); ch = K.mat("spanner", (0.62, 0.63, 0.65), 1, 0.27, wear=0.04); sat = K.mat("spannersatin", (0.42, 0.43, 0.46), 1, 0.36, wear=0.06)
    # shank with a sunk panel
    zz = np.linspace(-0.80, 0.80, 41); w = lambda z: 0.082 + 0.030 * abs(z / 0.8) ** 2 + 0.075 * max(0, (abs(z) - 0.60) / 0.2) ** 2      # noqa: E731
    front([(w(z), z) for z in zz] + [(-w(z), z) for z in zz[::-1]], 0.088, ch, 0.024, parent=g, seg=5)
    for q in (-1, 1):
        front(K.rrect_pts(0.092, 0.98, 0.045, 12), 0.004, sat, 0.001, (0, q * 0.0435, 0), g)
        for r in (0.0,):
            pts = K.rrect_pts(0.100, 0.99, 0.049, 12); K.tube([(x, q * 0.0445, z) for x, z in pts], 0.0045, ch, closed=True, parent=g, smooth_path=False)
    t = K.text("CHROME  VANADIUM   17", 0.066, 0.006, ch, (0, -0.0465, 0.0), (PI / 2, -PI / 2, 0), g)
    # open jaw, turned by 15 degrees
    J = group(g, (0, 0, 0.955), (0, rad(-15), 0)); s = 0.150; Rj = 0.295
    body = [(Rj * math.cos(a), Rj * math.sin(a)) for a in [rad(6 - i * (192 / 60)) for i in range(61)]]
    jaw = [(s + 0.012, 0.335), (s + 0.080, 0.300), (0.283, 0.165)] + body + [(-0.283, 0.165), (-s - 0.080, 0.300), (-s - 0.012, 0.335), (-s, 0.310), (-s, -0.02)] + \
          [(s * math.cos(a), -0.03 + 0.085 * math.sin(a)) for a in [rad(200 + i * 140 / 10) for i in range(11)]] + [(s, -0.02), (s, 0.310)]
    front(rounded(jaw, 0.03, 4), 0.125, ch, 0.022, parent=J, seg=5)
    # ring end with 12 corners, slightly raised
    B = group(g, (0, 0, -0.945), (rad(-6), 0, 0)); hole = []
    for i in range(24):
        r = 0.178 if i % 2 == 0 else 0.160; a = TAU * i / 24; hole.append((r * math.cos(a), r * math.sin(a)))
    front(circle(0.262, 120), 0.165, ch, 0.034, parent=B, holes=[hole], seg=6)
    return None


# ================================================================== gear lever
@prop("gear_shift", loop=True, frames=120, swing=4, yaw=-24, tags="manual gear lever moving through the gears", cam=dict(height=5.6, look=(0, 0, 0.5)), studio=dict(world_power=0.8))
def gear_shift():
    pl = K.mat("console", (0.030, 0.031, 0.035), 0.0, 0.46, bump=(260, 0.14), wear=0.06); ch = K.mat("satchrome", (0.60, 0.61, 0.63), 1, 0.20, wear=0.05)
    # console: wide rounded block with a satin frame
    K.rbox(1.62, 1.90, 0.16, 0.20, (0, 0, 0.08), pl, 0.050); K.rbox(1.30, 1.54, 0.05, 0.22, (0, 0, 0.165), ch, 0.020, n=20); K.rbox(1.16, 1.40, 0.05, 0.17, (0, 0, 0.172), K.mat("inlay", (0.012, 0.012, 0.014), 0, 0.10, coat=1.0), 0.004, n=20)
    # leather boot
    lea = mottled("leather", [(0.35, (0.020, 0.019, 0.019)), (0.65, (0.034, 0.032, 0.031))], 6, 0.50, spec=0.5)
    vo = _new(lea, "ShaderNodeTexVoronoi", Scale=95.0); tc = _new(lea, "ShaderNodeTexCoord"); _wire(lea, tc.outputs["UV"], vo.inputs["Vector"]); bumpy(lea, vo.outputs[0], 0.35, 0.006)
    nu, nv = 200, 60; t = np.arange(nu + 1) / nu * TAU; v = np.linspace(0, 1, nv); zb, zt = 0.19, 0.80
    P = np.empty((nu + 1, nv, 3), np.float32)
    for j, q in enumerate(v):
        p = 2 + 3.0 * (1 - q) ** 1.5; c, s = np.cos(t), np.sin(t); k = (np.abs(c) ** p + np.abs(s) ** p) ** (-1 / p)
        rad_ = 1 - q ** 0.72; ax, ay = 0.075 + 0.445 * rad_, 0.075 + 0.555 * rad_
        corner = np.abs(np.sin(2 * t)) ** 3
        fold = 1 + (0.055 * math.sin(q * 19) * (1 - corner * 0.5) + 0.03 * np.sin(q * 34 + 3 * np.sin(t))) * math.sin(PI * min(1, q * 1.05)) ** 0.8
        P[:, j] = np.stack([ax * k * c * fold, ay * k * s * fold, np.full(nu + 1, zb + (zt - zb) * q) + 0.010 * np.sin(4 * t + q * 9) * math.sin(PI * q)], 1)
    boot = grid(P, lea, uv=np.stack(np.meshgrid(np.linspace(0, 4, nu + 1), np.linspace(0, 1.4, nv), indexing="ij"), 2)); me = boot.data
    seam = []                                                        # sewn seams on the four corners
    th = K.mat("thread", (0.42, 0.43, 0.45), 0, 0.6)
    idx = [int(round(nu * (0.125 + 0.25 * i))) for i in range(4)]
    st = K.box(0.024, 0.007, 0.007, (0, 0, 0), th, 0.002, 1); stitches = []
    for i in idx:
        for off in (-3, 3):
            for j in range(2, nv - 6, 2):
                o = st.copy(); K.link(o); stitches.append((o, i + off, j))
    D.objects.remove(st)
    # lever, collar, knob
    lv = group(None, (0, 0, 0.10))
    K.cyl(0.045, 0.60, (0, 0, 0.75), ch, parent=lv); K.lathe([(0.085, 0.655), (0.092, 0.665), (0.092, 0.715), (0.080, 0.73), (0.046, 0.735)], m=ch, parent=lv, smooth=50)
    kn = K.smooth_profile([(0.070, 0.955), (0.095, 0.975), (0.125, 1.06), (0.185, 1.20), (0.222, 1.32), (0.222, 1.42), (0.208, 1.49), (0.182, 1.516)], 9)
    K.lathe(kn, m=lea, parent=lv, smooth=70); K.lathe([(0.072, 0.905), (0.092, 0.915), (0.098, 0.945), (0.090, 0.972), (0.06, 0.975)], m=ch, parent=lv, smooth=60)
    K.lathe([(0.186, 1.508), (0.189, 1.526), (0.180, 1.534), (0.172, 1.528)], m=ch, parent=lv, smooth=60)
    K.lathe([(0.176, 1.526), (0.10, 1.538), (0, 1.542)], m=K.mat("knobtop", (0.014, 0.014, 0.016), 0, 0.38, coat=0.3, coat_rough=0.2), parent=lv, smooth=60)
    sm_ = print_mat("shiftm", "shift", rough=0.4, alpha=True); _b(sm_).inputs["Emission Color"].default_value = (1, 1, 1, 1); _b(sm_).inputs["Emission Strength"].default_value = 0.35
    face(0.270, 0.270, sm_, (0, 0, 1.5435), parent=lv)
    for k in (0, 1):                                                 # seam lines on the knob
        pts = [(r * math.cos(PI * k + PI / 2 * 0), r * math.sin(PI * k), z) for r, z in kn]; K.tube([(x * 1.004, y, z) for x, y, z in pts], 0.004, th, parent=lv, smooth_path=False)
    base = P.reshape(-1, 3).copy(); w = np.repeat(v[None], nu + 1, 0).reshape(-1) ** 1.35; col = P.copy()
    path = [(0, (0, 0)), (0.05, (0, 0)), (0.11, (-1, 0)), (0.20, (-1, 1)), (0.30, (-1, 1)), (0.46, (-1, -1)), (0.56, (-1, -1)), (0.65, (-0.9, 0)), (0.70, (0, 0.15)), (0.78, (0, 1)), (0.88, (0, 1)), (0.97, (0, 0)), (1.0, (0, 0))]

    def anim(u):
        for (a, p), (b, q) in zip(path, path[1:]):
            if a <= u <= b:
                k = ease(u, a, b); x, y = p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k; break
        ax, ay = rad(9) * x, rad(12.5) * y
        lv.rotation_euler = (-ay, ax, 0)
        M = np.array(lv.rotation_euler.to_matrix()); piv = np.array((0, 0, 0.10)); d = (base - piv) @ M.T + piv - base
        V = base + d * w[:, None]; me.vertices.foreach_set("co", V.astype(np.float32).ravel()); me.update()
        G = V.reshape(nu + 1, nv, 3)
        for o, i, j in stitches:
            p0, p1 = G[i % (nu + 1), j], G[i % (nu + 1), j + 1]; o.location = p0 * 1.0 + np.array((p0[0], p0[1], 0)) * 0.006
            o.rotation_euler = Vector(p1 - p0).to_track_quat("X", "Z").to_euler()
    anim(0)
    return anim


# ================================================================== helmet
@prop("helmet", swing=24, yaw=-34, tags="full face motorcycle helmet, dark visor", cam=dict(height=1.5, look=(0, 0, 0.9)))
def helmet():
    def surf(ph, z, off=0.0):
        """Helmet skin: ph = angle from the front (to the wearer's left), z = height; returns points."""
        ph, z = np.broadcast_arrays(np.asarray(ph, float), np.asarray(z, float)); top, low = 0.94, 1.30
        k = np.where(z > 0, np.sqrt(np.clip(1 - (np.abs(z) / top) ** 2.15, 0, 1)), np.clip(1 - (np.abs(z) / low) ** 2.4, 0, 1) ** 0.5)
        c, s = np.cos(ph), np.sin(ph); fr = np.clip(c, 0, 1); bk = np.clip(-c, 0, 1)
        a = 0.775 * k; b = np.where(c > 0, 0.93, 1.02) * k
        chin = np.exp(-((z + 0.62) / 0.30) ** 2) * fr ** 2.2
        x = a * s * (1 - 0.10 * chin); y = -b * c - 0.25 * chin
        y = y + 0.10 * bk ** 2 * np.exp(-((z - 0.05) / 0.5) ** 2) * 0.6 + 0.10 * bk * np.clip(-z, 0, 1)
        p = np.stack([x, y, z], -1); n = np.stack([x / 0.6, y / 0.9, z * np.where(z > 0, 0.85, 0.35)], -1)
        return p + off * n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    zc = 0.93; g = group(None, (0, 0, zc))
    cut = lambda ph: -0.86 + 0.10 * (0.5 - 0.5 * np.cos(ph)) + 0.05 * np.sin(ph) ** 2      # noqa: E731  lower edge
    # paint: picture on the (angle, height) map
    w, h = 2048, 1024; V, U = np.mgrid[0:h, 0:w]; ph = (U + 0.5) / w * TAU - PI; ap = np.abs(ph); zz = 0.94 - (V + 0.5) / h * 1.80
    sm = lambda d, e=0.006: np.clip(d / e * 0.5 + 0.5, 0, 1)[..., None]                  # noqa: E731
    img = np.ones((h, w, 3)) * np.array((0.66, 0.035, 0.04))
    line = 0.02 + 0.20 * (ap - 1.5) - 0.10 * np.sin(ap * 1.6)                              # swoosh along the side
    band = 0.16 * np.clip((ap - 0.75) / 1.5, 0, 1) ** 0.8
    white, black = np.array((0.86, 0.86, 0.85)), np.array((0.045, 0.045, 0.05))
    d = band - np.abs(zz - line - 0.02); img = img * (1 - sm(d)) + white * sm(d)
    d = band * 0.55 - np.abs(zz - line + 0.18); img = img * (1 - sm(d)) + black * sm(d)
    d = np.minimum(0.10 - np.abs(ap * np.sqrt(np.clip(1 - (zz / 0.94) ** 2, 0, 1)) * 0.8), zz - 0.30); img = img * (1 - sm(d)) + white * sm(d)
    d = -0.70 + 0.05 * np.cos(ph) - zz; img = img * (1 - sm(d)) + black * sm(d)
    pm = K.image_mat("helmpaint", img, rough=0.28, coat=1.0); _b(pm).inputs["Coat Roughness"].default_value = 0.03
    nu, nv = 361, 170; pv = np.linspace(-PI, PI, nu); s = np.linspace(0, 1, nv); P = np.empty((nu, nv, 3)); UV = np.empty((nu, nv, 2))
    for i, a in enumerate(pv):
        zl = cut(a); z = np.where(s < 0.55, 0.94 * np.cos(s / 0.55 * PI / 2), zl * (s - 0.55) / 0.45); P[i] = surf(a, z); UV[i] = np.stack([np.full(nv, (a + PI) / TAU), 1 - (0.94 - z) / 1.80], 1)
    shell = grid(P, pm, parent=g, uv=UV)
    rub = K.mat("helmrubber", (0.014, 0.014, 0.016), 0, 0.55); lin = K.mat("liner", (0.035, 0.036, 0.040), 0, 0.95, sheen=0.4, bump=(90, 0.4))
    K.tube([tuple(p) for p in surf(pv[:-1], cut(pv[:-1]), 0.002)], 0.026, rub, closed=True, parent=g, smooth_path=False)
    # padding inside the neck opening
    ring = []
    for a in pv:
        q = surf(a, cut(a)); ring.append([tuple(q), (q[0] * 0.90, q[1] * 0.90, q[2] + 0.02), (q[0] * 0.76, q[1] * 0.76, q[2] + 0.06), (q[0] * 0.70, q[1] * 0.70, q[2] + 0.25), (0, 0, q[2] + 0.45)])
    grid(ring, lin, parent=g)
    # visor: dark, very glossy, slightly in front of the shell, narrows towards the hinges
    A, B = np.meshgrid(np.linspace(-1, 1, 161), np.linspace(-1, 1, 41), indexing="ij"); wide = 1.42; pa = A * wide; q = np.abs(A)
    lo = -0.300 + 0.20 * q ** 3; hi = 0.310 - 0.20 * q ** 3.0; e = np.clip(1 - np.clip((q - 0.90) / 0.10, 0, 1) ** 2, 0, 1) ** 0.5; mid = (lo + hi) / 2
    lo, hi = mid + (lo - mid) * (0.25 + 0.75 * e), mid + (hi - mid) * (0.25 + 0.75 * e); Z = lo + (hi - lo) * (B * 0.5 + 0.5)
    vis = K.mat("visor", (0.012, 0.014, 0.020), 0.0, 0.035, coat=1.0, coat_rough=0.01, spec=0.9)
    grid(surf(pa, Z, 0.022), vis, parent=g, thick=0.016)
    edge = lambda r: [tuple(p) for p in surf(r[:, 0], r[:, 1], 0.012)]                    # noqa: E731
    bd = np.concatenate([np.stack([pa[:, 0], Z[:, 0]], 1), np.stack([pa[-1, 1:], Z[-1, 1:]], 1), np.stack([pa[::-1, -1], Z[::-1, -1]], 1)[1:], np.stack([pa[0, ::-1], Z[0, ::-1]], 1)[1:-1]])
    K.tube(edge(bd), 0.021, rub, closed=True, parent=g, smooth_path=False)
    tab = surf(0.0, -0.285, 0.035); K.box(0.14, 0.03, 0.022, tuple(tab), rub, 0.008, parent=g)
    for q in (-1, 1):                                               # hinge covers
        c = surf(q * 1.36, 0.005, 0.030); n = Vector((c[0] / 0.6, c[1] / 0.93, 0)).normalized(); r = n.to_track_quat("Z", "Y").to_euler()
        k = group(g, tuple(c), r); K.lathe([(0, 0.022), (0.075, 0.020), (0.098, 0.008), (0.104, -0.03)], m=K.mat("hinge", (0.05, 0.05, 0.055), 0.3, 0.30, coat=0.5), parent=k, smooth=50, seg=64); screw((0, 0, 0.022), 0.024, k, (0, 0, 0))
    # vents: chin and brow
    vm = K.mat("vent", (0.022, 0.022, 0.025), 0.1, 0.38, wear=0.05); hol = K.mat("vhole", (0.003, 0.003, 0.004), 0, 0.8)
    def patch(p0, p1, z0, z1, off, m, thick, r=0.25):
        A_, B_ = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 13), indexing="ij"); sq = np.sqrt(np.clip(1 - np.abs(A_) ** 6 * r * 2, 0, 1))
        grid(surf((p0 + p1) / 2 + A_ * (p1 - p0) / 2, (z0 + z1) / 2 + B_ * sq * (z1 - z0) / 2, off), m, parent=g, thick=thick)
    patch(-0.34, 0.34, -0.66, -0.47, 0.012, vm, 0.030)
    for i in range(3):
        patch(-0.26, 0.26, -0.625 + i * 0.050, -0.600 + i * 0.050, 0.030, hol, 0.002)
    for q in (-1, 1):
        patch(q * 0.46 - 0.15, q * 0.46 + 0.15, 0.50, 0.60, 0.012, vm, 0.030); patch(q * 0.46 - 0.10, q * 0.46 + 0.10, 0.530, 0.565, 0.030, hol, 0.002)
    return None


# ================================================================== bicycle
def rods(items, m, parent=None, n=10):
    """Many straight round bars in one mesh: items = [(p, q, radius), ...]."""
    V, F, base = [], [], 0; a = np.arange(n) / n * TAU
    for p, q, r in items:
        p, q = np.array(p, float), np.array(q, float); d = (q - p) / np.linalg.norm(q - p); u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)); u /= np.linalg.norm(u); w = np.cross(d, u)
        c = r * (np.outer(np.cos(a), u) + np.outer(np.sin(a), w)); V += [p + c, q + c]; k = np.arange(n); k2 = (k + 1) % n
        F.append(np.stack([base + k, base + k2, base + n + k2, base + n + k], 1)); base += 2 * n
    return fast(np.concatenate(V), np.concatenate(F), m, True, parent)


def sprocket(teeth, r, t, m, parent, y, holes=()):
    pts = []
    for i in range(teeth):
        for u, k in ((0.0, 0.94), (0.22, 0.94), (0.40, 1.05), (0.52, 1.05), (0.72, 0.94)):
            a = TAU * (i + u) / teeth; pts.append((r * k * math.cos(a), r * k * math.sin(a)))
    return front(pts, t, m, t * 0.15, (0, y, 0), parent, holes, 1)


@prop("bicycle", loop=True, frames=90, swing=6, yaw=-20, tags="city bicycle with gears, wheels and pedals turning", cam=dict(dist=10, height=1.6, look=(0, 0, 0.6)), fit=0.94)
def bicycle():
    S = group(scale=1.12)                                           # metres; the bicycle rides to the right
    fr = K.paint("bikegreen", (0.010, 0.115, 0.105), 0.28); al = K.mat("bikealu", (0.58, 0.59, 0.61), 1, 0.25, wear=0.06); dk = K.mat("bikeblack", (0.022, 0.022, 0.025), 0.1, 0.42, wear=0.05)
    ru = K.mat("tyre", (0.026, 0.025, 0.025), 0, 0.75, bump=(300, 0.15)); lea = mottled("saddleleather", [(0.35, (0.105, 0.040, 0.015)), (0.65, (0.20, 0.085, 0.032))], 9, 0.45, 0.10, 220, coat=0.15)
    Rw = 0.345; ra, bb, fa = Vector((-0.47, 0, Rw)), Vector((-0.02, 0, 0.285)), Vector((0.615, 0, Rw)); ht, hb = Vector((0.402, 0, 0.815)), Vector((0.447, 0, 0.665)); sc = Vector((-0.170, 0, 0.745))

    def wheel(c, rear):
        g = group(S, tuple(c))
        K.torus(Rw - 0.021, 0.0205, (0, 0, 0), ru, "Y", g, 160)
        tan = K.mat("tanwall", (0.33, 0.20, 0.10), 0, 0.7)
        for s in (-1, 1):
            K.torus(Rw - 0.030, 0.0085, (0, s * 0.0155, 0), tan, "Y", g, 120)
        K.lathe([(Rw - 0.036, -0.013), (Rw - 0.036, 0.013), (Rw - 0.050, 0.0125), (Rw - 0.058, 0.006), (Rw - 0.058, -0.006), (Rw - 0.050, -0.0125), (Rw - 0.036, -0.013)], m=al, axis="Y", parent=g, seg=128, smooth=30)
        fl, y0 = 0.024 if not rear else 0.028, 0.032; it = []
        for i in range(32):
            s = 1 if i % 2 else -1; j = i // 2; d = 1 if j % 2 else -1; a = TAU * i / 32; b = a + d * rad(66)
            it.append(((fl * math.cos(b), s * y0, fl * math.sin(b)), ((Rw - 0.055) * math.cos(a), s * 0.004, (Rw - 0.055) * math.sin(a)), 0.00125))
        rods(it, K.mat("spoke", (0.70, 0.71, 0.73), 1, 0.2), g, 6)
        K.lathe([(0, -0.050), (0.010, -0.050), (0.012, -0.040), (0.013, -0.036), (fl + 0.005, -0.034), (fl + 0.005, -0.030), (0.015, -0.024), (0.013, 0), (0.015, 0.024), (fl + 0.005, 0.030), (fl + 0.005, 0.034), (0.013, 0.036), (0.012, 0.050), (0, 0.050)],
                m=al, axis="Y", parent=g, seg=48, smooth=35)
        am = K.mat("reflector", (0.85, 0.32, 0.015), 0, 0.2, coat=1.0)
        for k in range(2):
            a = PI * k + 0.4; K.box(0.070, 0.008, 0.020, (0.225 * math.cos(a), 0, 0.225 * math.sin(a)), am, 0.003, 2, rot=(0, -a + PI / 2, 0), parent=g)
        rods([((Rw - 0.055, 0, 0), (Rw - 0.095, 0, 0), 0.0032)], al, g)
        return g
    wr, wf = wheel(ra, True), wheel(fa, False)
    # frame
    v = lambda p, y=0.0: (p[0], y, p[2])                               # noqa: E731
    hd = (hb - ht).normalized(); sd = (sc - bb).normalized()
    fi = [(v(bb), v(sc), 0.0165), (v(sc - sd * 0.03), v(ht - hd * -0.035), 0.0155), (v(bb), v(hb - hd * 0.025), 0.0185), (v(ht - hd * 0.008), v(hb + hd * 0.008), 0.0215)]
    for s in (-1, 1):
        fi += [((bb.x - 0.01, s * 0.030, bb.z), (ra.x + 0.01, s * 0.062, ra.z), 0.0095), (v(sc - sd * 0.02, s * 0.016), (ra.x, s * 0.062, ra.z), 0.0080)]
    rods(fi, fr, S, 24)
    K.cyl(0.024, 0.078, tuple(bb), fr, "Y", 0.003, 48, parent=S)
    for p in (ht, hb):
        q = p + hd * (-0.010 if p is ht else 0.010); K.cyl(0.0245, 0.016, tuple(q), al, "Z", 0.003, 48, rot=tuple(hd.to_track_quat("Z", "Y").to_euler()), parent=S)
    cl = sc + sd * 0.008; K.cyl(0.021, 0.022, tuple(cl), al, rot=tuple(sd.to_track_quat("Z", "Y").to_euler()), parent=S)
    # fork
    cr = hb + hd * 0.028
    for s in (-1, 1):
        K.tube([(cr.x, s * 0.012, cr.z + 0.004), (cr.x + 0.012, s * 0.045, cr.z - 0.030), (cr.x + 0.050, s * 0.052, 0.52), (cr.x + 0.085, s * 0.052, 0.43), (fa.x, s * 0.050, fa.z)], 0.0105, fr, parent=S, radii=[1.15, 1.15, 1.0, 0.85, 0.7])
    # seat post, saddle
    top = sc + sd * 0.165; rods([(tuple(sc), tuple(top), 0.0125)], al, S, 24)
    sec = []; L = 0.275
    for i in range(33):
        u = i / 32; x = -0.150 + L * u; wd = 0.078 * (1 - u) ** 0.0 if u < 0.0 else np.interp(u, [0, 0.06, 0.16, 0.34, 0.55, 0.80, 0.95, 1.0], [0.030, 0.062, 0.080, 0.074, 0.040, 0.021, 0.018, 0.006]); hz = np.interp(u, [0, 0.10, 0.4, 0.9, 1.0], [0.012, 0.030, 0.026, 0.030, 0.010])
        zc = np.interp(u, [0, 0.15, 0.5, 1.0], [0.012, 0.012, -0.002, 0.004]); ring = []
        for j in range(24):
            a = TAU * j / 24; ca, sa = math.cos(a), math.sin(a); ring.append((x, wd * math.copysign(abs(ca) ** 0.8, ca), zc + (hz * 0.55 * sa if sa > 0 else hz * sa * (0.4 + 0.9 * abs(ca)))))
        sec.append(ring)
    sd_ = K.loft(sec, lea, parent=S, smooth=60); sd_.location = (top.x + 0.012, 0, top.z + 0.050); sd_.rotation_euler = (0, rad(-2), 0); K.subsurf(sd_, 1)
    for s in (-1, 1):
        K.tube([(top.x - 0.105, s * 0.045, top.z + 0.030), (top.x - 0.05, s * 0.024, top.z + 0.004), (top.x + 0.04, s * 0.022, top.z + 0.004), (top.x + 0.105, s * 0.010, top.z + 0.036)], 0.0038, al, parent=S)
        K.helix(0.014, 0.0085, 4, 0.0026, al, (top.x - 0.110, s * 0.050, top.z + 0.002), S, 16)
    K.box(0.036, 0.060, 0.022, (top.x - 0.004, 0, top.z + 0.002), al, 0.006, parent=S)
    # stem, swept handlebar, grips, levers, bell
    st = ht - hd * 0.13; rods([(tuple(ht), tuple(st), 0.0125)], al, S, 24); K.sphere(0.0165, tuple(st), al, parent=S, seg=32); cp = st + Vector((0.065, 0, 0.012)); rods([(tuple(st), tuple(cp), 0.0125)], al, S, 24); K.cyl(0.019, 0.045, tuple(cp), al, "Y", 0.004, parent=S)
    def bar(s):
        return [(cp.x, s * 0.0, cp.z), (cp.x, s * 0.06, cp.z), (cp.x + 0.004, s * 0.13, cp.z + 0.020), (cp.x - 0.035, s * 0.215, cp.z + 0.050), (cp.x - 0.120, s * 0.265, cp.z + 0.050), (cp.x - 0.235, s * 0.290, cp.z + 0.040)]
    gp = mottled("grip", [(0.35, (0.105, 0.040, 0.015)), (0.65, (0.20, 0.085, 0.032))], 9, 0.5)
    for s in (-1, 1):
        B = bar(s); K.tube(B, 0.0115, al, parent=S); rods([(B[4], B[5], 0.0165)], gp, S, 24); K.sphere(0.0170, B[5], dk, parent=S, seg=24)
        K.tube([(B[3][0] - 0.02, B[3][1] + s * 0.012, B[3][2] - 0.004), (B[3][0] - 0.03, B[3][1] + s * 0.034, B[3][2] - 0.030), (B[4][0] - 0.05, B[4][1] + s * 0.040, B[4][2] - 0.040)], 0.0055, al, parent=S)
        K.tube([(B[3][0] + 0.01, B[3][1], B[3][2] - 0.01), (B[3][0] + 0.10, s * 0.13, B[3][2] - 0.02), (hb.x + 0.055, s * 0.035, hb.z + 0.10), (hb.x + 0.035 if s > 0 else 0.30, s * 0.022, hb.z + 0.0 if s > 0 else 0.60)], 0.0028, dk, parent=S)
    K.lathe([(0, 0.026), (0.014, 0.024), (0.024, 0.014), (0.026, 0.0), (0, 0)], (cp.x - 0.02, -0.155, cp.z + 0.052), K.brass(), 48, parent=S, smooth=60)
    # lamp in front, rear light
    K.lathe([(0, 0.05), (0.016, 0.048), (0.032, 0.025), (0.036, 0.0), (0.036, -0.008), (0.033, -0.010)], (hb.x + 0.080, 0, hb.z + 0.06), al, 64, parent=S, smooth=60).rotation_euler = (0, -PI / 2, 0)
    K.cyl(0.032, 0.006, (hb.x + 0.087, 0, hb.z + 0.06), K.mat("lampface", (0.8, 0.78, 0.7), 0, 0.1, coat=1, emis=(1, 0.92, 0.75), power=2.0), "X", 0.002, 48, parent=S); rods([((hb.x + 0.01, 0, hb.z + 0.045), (hb.x + 0.05, 0, hb.z + 0.045), 0.005)], al, S)
    # mudguards and stays
    def guard(c, a0, a1):
        P = []
        for a in np.linspace(rad(a0), rad(a1), 80):
            row = []
            for j in range(13):
                q = -1 + j / 6; r = Rw + 0.020 - 0.012 * q * q * (1 + 0.3 * abs(q)); row.append((c.x + r * math.cos(a), q * 0.027, c.z + r * math.sin(a)))
            P.append(row)
        grid(P, fr, parent=S, thick=0.0025)
    guard(ra, 12, 188); guard(fa, 42, 206); it = []
    for c, a in ((ra, 150), (ra, 184), (fa, 202)):
        for s in (-1, 1):
            it.append(((c.x, s * 0.056, c.z), (c.x + (Rw + 0.006) * math.cos(rad(a)), s * 0.029, c.z + (Rw + 0.006) * math.sin(rad(a))), 0.0022))
    # luggage rack
    zr = ra.z + Rw + 0.060; x0, x1 = ra.x - 0.20, ra.x + 0.17
    for s in (-1, 1):
        it += [((x0, s * 0.062, zr), (x1, s * 0.062, zr), 0.0050), ((ra.x, s * 0.066, ra.z + 0.01), (ra.x - 0.12, s * 0.062, zr), 0.0045), ((ra.x, s * 0.066, ra.z + 0.01), (ra.x + 0.07, s * 0.062, zr), 0.0045), ((x1, s * 0.062, zr), (sc.x - 0.01, s * 0.016, sc.z - 0.03), 0.0040)]
    for x in np.linspace(x0, x1, 6):
        it.append(((x, -0.062, zr), (x, 0.062, zr), 0.0045))
    rods(it, dk, S, 12); K.box(0.012, 0.060, 0.030, (x0 - 0.010, 0, zr - 0.012), K.mat("rearlight", (0.6, 0.01, 0.01), 0, 0.15, coat=1, emis=(1, 0.03, 0.02), power=0.8), 0.004, parent=S)
    rods([((bb.x - 0.07, 0.040, bb.z - 0.01), (bb.x - 0.20, 0.110, 0.055), 0.0070)], al, S, 16)                    # kickstand
    # crank set, cassette, gear changer
    yc = -0.052; crk = group(S, tuple(bb)); rc = 0.090; cas = group(S, tuple(ra))
    hole = [circle(rc * 0.72, 60)]; sprocket(44, rc, 0.0035, al, crk, yc, hole)
    for k in range(5):
        a = TAU * k / 5; rods([((0, yc - 0.002, 0), (rc * 0.78 * math.cos(a), yc - 0.001, rc * 0.78 * math.sin(a)), 0.0065)], al, crk, 12)
    K.cyl(0.019, 0.026, (0, yc - 0.008, 0), al, "Y", 0.004, 48, parent=crk)
    for s in (-1, 1):
        y = s * 0.074; e = (s * 0.170, 0)
        rr = K.rrect_pts(0.196, 0.026, 0.0125, 8); o = front([(x + s * 0.085, z) for x, z in rr], 0.013, al, 0.004, (0, y, 0), crk)
        pd = group(crk, (s * 0.170, s * 0.128, 0)); K.box(0.088, 0.090, 0.022, (0, 0, 0), dk, 0.006, parent=pd); rods([((0, -s * 0.06, 0), (0, s * 0.045, 0), 0.0065)], al, pd)
        for q in (-1, 1):
            K.box(0.006, 0.050, 0.012, (q * 0.045, 0, 0), K.mat("reflector", (0.85, 0.32, 0.015), 0, 0.2, coat=1.0), 0.002, 1, parent=pd)
        crk["ped%d" % s] = pd.name
    peds = [D.objects[crk["ped%d" % s]] for s in (-1, 1)]
    cog = [(28, 0.0565), (24, 0.0485), (22, 0.0445), (19, 0.0385), (17, 0.0345), (14, 0.0285), (12, 0.0245)]
    for i, (n, r) in enumerate(cog):
        sprocket(n, r, 0.0020, K.mat("cog", (0.40, 0.405, 0.42), 1, 0.30, wear=0.06), cas, -0.034 - i * 0.0042)
    yk = -0.034 - 2 * 0.0042; rk = 0.0445                               # the chain runs on the third cog (22 teeth)
    p1, p2 = Vector((ra.x + 0.012, 0, ra.z - 0.078)), Vector((ra.x - 0.004, 0, ra.z - 0.142)); rp = 0.0165
    for p in (p1, p2):
        K.cyl(rp - 0.002, 0.006, (p.x, yk, p.z), dk, "Y", 0.001, 32, parent=S)
    for s in (-1, 1):
        front(rounded([(p1.x - 0.014, p1.z + 0.012), (p1.x + 0.014, p1.z + 0.012), (p2.x + 0.013, p2.z - 0.012), (p2.x - 0.013, p2.z - 0.012)], 0.010), 0.002, al, 0.0004, (0, yk + s * 0.007, 0), S)
    K.box(0.030, 0.026, 0.060, (ra.x + 0.010, yk - 0.018, ra.z - 0.045), dk, 0.009, rot=(0, rad(18), 0), parent=S); K.tube([(ra.x - 0.004, yk - 0.018, ra.z - 0.050), (ra.x - 0.085, yk - 0.016, ra.z - 0.055), (ra.x - 0.070, -0.066, ra.z + 0.010), (ra.x + 0.03, -0.066, ra.z + 0.002)], 0.0028, dk, parent=S)
    # chain: one closed line round ring, cog and the two small wheels, made of links that move
    def tang(c0, r0, s0, c1, r1, s1):
        """Straight line touching two circles; s = +1 when the chain passes with the circle on its right."""
        d = Vector((c1.x - c0.x, c1.z - c0.z)); L_ = d.length; a = math.atan2(d.y, d.x); b = math.asin((s1 * r1 - s0 * r0) / L_)
        n = (math.cos(a + PI / 2 + b), math.sin(a + PI / 2 + b)); return (c0.x + s0 * r0 * n[0], c0.z + s0 * r0 * n[1]), (c1.x + s1 * r1 * n[0], c1.z + s1 * r1 * n[1])
    circ = [(ra, rk, 1), (bb, rc, 1), (p2, rp, 1), (p1, rp, -1)]; line_ = []
    segs = [tang(*circ[i], *circ[(i + 1) % 4]) for i in range(4)]
    for i in range(4):
        (c, r, s), pin_, pout = circ[i], segs[i - 1][1], segs[i][0]
        a0 = math.atan2(pin_[1] - c.z, pin_[0] - c.x); a1 = math.atan2(pout[1] - c.z, pout[0] - c.x); da = -((a0 - a1) % TAU) if s > 0 else (a1 - a0) % TAU
        line_ += [(c.x + r * math.cos(a0 + da * k / 24), c.z + r * math.sin(a0 + da * k / 24)) for k in range(25)]
    line_ = np.array(line_ + line_[:1]); dist = np.r_[0, np.cumsum(np.hypot(*np.diff(line_, axis=0).T))]; N = int(round(dist[-1] / 0.0127 / 2)) * 2; step = dist[-1] / N
    dcr = yc - yk
    bx = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]) / 2; bf = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    def chain_pts(off):
        sN = (np.arange(N) * step + off) % dist[-1]; mid = lambda q: np.stack([np.interp(q % dist[-1], dist, line_[:, k]) for k in (0, 1)], 1)    # noqa: E731
        c = mid(sN); d = mid(sN + step * 0.5) - mid(sN - step * 0.5); d /= np.linalg.norm(d, axis=1, keepdims=True); nr = np.stack([-d[:, 1], d[:, 0]], 1); out = []
        yy = yk + dcr * np.clip((c[:, 0] - ra.x) / (bb.x - ra.x), 0, 1); wide = np.where(np.arange(N) % 2 == 0, 0.0036, 0.0024)
        for s in (-1, 1):
            q = c[:, None] + bx[None, :, 0, None] * 0.0150 * d[:, None] + bx[None, :, 2, None] * 0.0075 * nr[:, None]; y = (yy + s * wide)[:, None] + bx[None, :, 1] * 0.0012
            out.append(np.stack([q[..., 0], y, q[..., 1]], 2))
        return np.concatenate(out).reshape(-1, 3).astype(np.float32)
    ch_ = fast(chain_pts(0), (bf[None] + 8 * np.arange(2 * N)[:, None, None]).reshape(-1, 4), K.mat("chainm", (0.42, 0.41, 0.40), 1, 0.30), False, S)

    def anim(u):                                                       # riding to the right: everything turns clockwise
        crk.rotation_euler = (0, TAU * u, 0); wr.rotation_euler = wf.rotation_euler = cas.rotation_euler = (0, TAU * 2 * u, 0)
        for p in peds:
            p.rotation_euler = (0, -TAU * u, 0)
        ch_.data.vertices.foreach_set("co", chain_pts(44 * step * u).ravel()); ch_.data.update()
    anim(0)
    return anim
