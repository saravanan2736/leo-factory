"""Objects: home and energy (kitchen, appliances, switches, batteries, power stations, buildings, fire, water)."""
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
TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "home_")
PI = math.pi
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


def noise(m, scale=(1, 1, 1), detail=5, rough=0.6, coord="Object", dim="3D"):
    """Noise value (0..1) in the space of the object; scale may be stretched (brushed metal, wood)."""
    tc = _new(m, "ShaderNodeTexCoord"); mp = _new(m, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale if isinstance(scale, (tuple, list)) else (scale,) * 3
    t = _new(m, "ShaderNodeTexNoise", Scale=1.0, Detail=detail, Roughness=rough)
    _wire(m, tc.outputs[coord], mp.inputs[0]); _wire(m, mp.outputs[0], t.inputs["Vector"])
    return t.outputs["Fac"]


def ramp(m, fac, stops):
    """Value → colour through [(position, rgb), ...]."""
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
    """Add height to the surface shine; can be used more than once on a material."""
    b = _bsdf(m); bp = _new(m, "ShaderNodeBump", Strength=strength, Distance=dist)
    old = b.inputs["Normal"].links
    if old:
        _wire(m, old[0].from_socket, bp.inputs["Normal"])
    _wire(m, fac, bp.inputs["Height"]); _wire(m, bp.outputs[0], b.inputs["Normal"])
    return m


def brush(name, rgb=(0.50, 0.505, 0.52), rough=0.27, along="X", fine=1.0, var=0.09, aniso=0.55, bump=0.05, coat=0.0):
    """Brushed metal: very fine lines along one axis of the object, reflections smeared across them."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, rgb, 1, rough, aniso=aniso, coat=coat, coat_rough=0.12)
    s = {"X": (0.7, 130, 130), "Y": (130, 0.7, 130), "Z": (130, 130, 0.7)}[along]
    f = noise(m, tuple(q * fine for q in s), 3, 0.7)
    big = noise(m, 1.7, 4, 0.6)
    mx = _new(m, "ShaderNodeMath"); mx.operation = "MULTIPLY_ADD"; mx.inputs[1].default_value = 0.35
    _wire(m, big, mx.inputs[0]); _wire(m, f, mx.inputs[2])
    _wire(m, remap(m, mx.outputs[0], 0.40, 0.95, rough - var, rough + var), _bsdf(m).inputs["Roughness"])
    bumpy(m, f, bump, 0.004)
    t = _new(m, "ShaderNodeVectorTransform"); t.vector_type = "VECTOR"; t.convert_from = "OBJECT"; t.convert_to = "WORLD"
    t.inputs[0].default_value = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[along]
    _wire(m, t.outputs[0], _bsdf(m).inputs["Tangent"])
    return m


def mottled(name, stops, scale=3.0, rough=0.6, bump=0.0, bump_scale=40.0, metal=0.0, detail=8, coat=0.0, rvar=0.0, spec=0.5, sss=0.0,
            sss_rgb=(1, 0.3, 0.2)):
    """Uneven colour (concrete, stone, vegetables, old paint) through colour stops."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, stops[0][1], metal, rough, coat=coat, spec=spec, sss=sss, sss_rgb=sss_rgb)
    f = noise(m, scale, detail, 0.65)
    _wire(m, ramp(m, f, stops), _bsdf(m).inputs["Base Color"])
    if rvar:
        _wire(m, remap(m, f, 0.3, 0.7, rough - rvar, rough + rvar), _bsdf(m).inputs["Roughness"])
    if bump:
        bumpy(m, noise(m, bump_scale, 6, 0.65), bump)
    return m


def picture(name, rough=0.35, emis=0.0, metal=0.0, coat=0.0, alpha=False, file=None):
    """Printed picture tex/home_<name>.png on the UV map."""
    key = f"pic_{name}_{rough}_{emis}_{metal}"
    if key not in K.MATS:
        K.MATS[key] = K.image_mat(key, TEX + (file or name) + ".png", rough, emis, metal, coat, alpha)
        K.MATS[key].node_tree.nodes["Image Texture"].interpolation = "Linear"
    return K.MATS[key]


def fade(m, axis, a, b, space="Object"):
    """See-through towards one end (a = solid, b = gone), for wires that run out of the picture."""
    tc = _new(m, "ShaderNodeTexCoord"); sp = _new(m, "ShaderNodeSeparateXYZ")
    _wire(m, tc.outputs[space], sp.inputs[0])
    _wire(m, remap(m, sp.outputs["XYZ".index(axis)], a, b, 1, 0), _bsdf(m).inputs["Alpha"])
    return m


def soft_white(name="softwhite", rgb=(0.80, 0.80, 0.785), rough=0.24, coat=0.25):
    """Glossy white plastic of switches and appliances, light goes a little into it."""
    return K.mat(name, rgb, 0, rough, wear=0.05, coat=coat, coat_rough=0.08, sss=0.06, sss_rgb=(0.6, 0.5, 0.4))


def concrete():
    return mottled("concrete", [(0.30, (0.30, 0.29, 0.275)), (0.52, (0.42, 0.41, 0.39)), (0.72, (0.52, 0.51, 0.485))], 2.6, 0.86, 0.35, 42)


def galvanised():
    return mottled("galv", [(0.35, (0.38, 0.40, 0.42)), (0.65, (0.56, 0.58, 0.60))], 9, 0.42, 0.06, 60, 1, 5, rvar=0.10)


# ================================================================== helpers: shapes
def fast(verts, faces, m=None, smooth=True, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), name="fast", uv=None):
    """Big mesh from numpy arrays: verts (n, 3), faces (k, 3 or 4)."""
    verts = np.asarray(verts, np.float32); faces = np.asarray(faces, np.int32)
    k, w = faces.shape
    me = D.meshes.new(name); me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(k * w); me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(k); me.polygons.foreach_set("loop_start", np.arange(0, k * w, w, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.full(k, bool(smooth)))
    if uv is not None:
        me.uv_layers.new(name="uv").data.foreach_set("uv", np.asarray(uv, np.float32)[faces.ravel()].ravel())
    me.update(calc_edges=True)
    o = D.objects.new(name, me); K.link(o, parent); o.location = loc; o.rotation_euler = rot
    if m:
        me.materials.append(m)
    return o


def mesh_data(o, apply=True):
    """(verts, faces) of an object as triangles, ready for swarm()."""
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    me = D.meshes.new_from_object(o.evaluated_get(dg)); me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", v)
    f = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", f)
    v = v.reshape(-1, 3)
    if apply:
        M = np.array(o.matrix_basis); v = v @ M[:3, :3].T + M[:3, 3]
    D.objects.remove(o, do_unlink=True)
    return v, f.reshape(-1, 3)


def swarm(base, mats, m=None, smooth=True, parent=None, name="swarm"):
    """Thousands of copies of one small shape melted into a single mesh. base = (verts, faces), mats = (n, 4, 4)."""
    v, f = base; mats = np.asarray(mats, np.float32); n = len(mats)
    V = np.einsum("nij,kj->nki", mats[:, :3, :3], v) + mats[:, None, :3, 3]
    F = (f[None] + (np.arange(n) * len(v))[:, None, None]).reshape(-1, f.shape[1])
    return fast(V.reshape(-1, 3), F, m, smooth, parent, name=name)


def places(pos, scale=1.0, rot=None):
    """(n, 4, 4) transforms from positions, scales (number, (n,) or (n, 3)) and Euler angles (n, 3)."""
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


def wrap_uv(o, z0, z1, a0=-1.5 * PI):
    """Label picture wrapped once around a lathed shape: its middle is at the front."""
    me = o.data; n, k = len(me.loops), len(me.polygons)
    vi = np.empty(n, np.int32); me.loops.foreach_get("vertex_index", vi)
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); p = co.reshape(-1, 3)[vi]
    ls = np.empty(k, np.int32); me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(k, np.int32); me.polygons.foreach_get("loop_total", lt)
    cen = np.add.reduceat(p, ls) / lt[:, None]
    ca = np.repeat((np.arctan2(cen[:, 1], cen[:, 0]) - a0) % TAU, lt)
    d = (np.arctan2(p[:, 1], p[:, 0]) - a0 - ca + PI) % TAU - PI
    uv = np.stack([(ca + d) / TAU, (p[:, 2] - z0) / (z1 - z0)], 1).astype(np.float32)
    me.uv_layers.new(name="uv").data.foreach_set("uv", uv.ravel())
    return o


def circle(r, n=64, x=0.0, y=0.0):
    return [(x + r * math.cos(TAU * i / n), y + r * math.sin(TAU * i / n)) for i in range(n)]


def shift(pts, x, y):
    return [(a + x, b + y) for a, b in pts]


def side(pts, width, m=None, bevel=0.01, loc=(0, 0, 0), parent=None, holes=()):
    """Outline (depth y, height z) swept sideways along x."""
    return K.extrude(pts, width, m, bevel, loc, SIDE, parent, holes)


def front(pts, depth, m=None, bevel=0.01, loc=(0, 0, 0), parent=None, holes=(), seg=3):
    """Outline (x, z) facing the camera, depth thick."""
    return K.extrude(pts, depth, m, bevel, loc, FRONT, parent, holes, seg)


def screw(loc, r=0.03, m=None, parent=None, rot=FRONT, slots=2, turn=0.5):
    """Pan head screw facing the camera: cross (slots=2) or single slot."""
    h = K.lathe([(0, r * 0.5), (r * 0.5, r * 0.46), (r * 0.82, r * 0.32), (r, r * 0.08), (r, -r * 0.1), (0, -r * 0.1)], m=m or K.steel(), seg=32)
    for k in range(slots):
        K.cut(h, K.box(r * 1.35, r * 0.24, r * 0.7, (0, 0, r * 0.52), None, 0, rot=(0, 0, turn + k * PI / 2)))
    h.location = loc; h.rotation_euler = rot; h.parent = parent
    return h


def sun(direction=(-0.55, -0.75, 1.0), power=3.2, soft=1.2, rgb=(1.0, 0.94, 0.86)):
    """Sunlight from a direction, for buildings and other big things outside (does not turn with the object)."""
    l_ = D.lights.new("sun", "SUN"); l_.energy = power; l_.angle = math.radians(soft); l_.color = rgb
    o = D.objects.new("sun", l_); bpy.context.collection.objects.link(o)
    o.rotation_euler = (-Vector(direction)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    k = D.objects["key"]; o.parent = k; o.matrix_parent_inverse = k.matrix_world.inverted()
    return o


def ease(u, a=0.0, b=1.0):
    u = min(1.0, max(0.0, (u - a) / (b - a)))
    return u * u * (3 - 2 * u)


def spin(o, axis, angle, blur=0.0):
    """Turn o to angle; blur = how far it turns while the shutter is open (real motion blur)."""
    if not blur:
        o.rotation_euler[axis] = angle
        return
    s = bpy.context.scene; s.render.use_motion_blur = True; s.render.motion_blur_shutter = 1.0
    if o.animation_data is None:
        for f in (0, 2):
            o.keyframe_insert("rotation_euler", index=axis, frame=f)
    kp = o.animation_data.action.fcurves[0].keyframe_points
    kp[0].co = (0, angle - blur); kp[1].co = (2, angle + blur)
    kp[0].interpolation = kp[1].interpolation = "LINEAR"
    o.animation_data.action.fcurves[0].update()
    s.frame_set(1)


# ================================================================== batteries
def aa_cell(parent=None):
    """Alkaline AA cell standing on its minus end, 2 units tall, with its printed film."""
    g = K.empty(parent=parent)
    R = 0.287
    lab = picture("aa", 0.26, metal=0.45, coat=0.9)
    prof = [(0.236, 0.012), (0.258, 0.006), (0.276, 0.014), (R, 0.040), (R, 1.0), (R, 1.900), (0.279, 1.926), (0.262, 1.936), (0.238, 1.932), (0.231, 1.915)]
    wrap_uv(K.lathe(prof, m=lab, parent=g, seg=160, smooth=50), 0.0, 1.94)
    ni = K.mat("nickel", (0.62, 0.61, 0.59), 1, 0.20, wear=0.08)
    # plus end: insulating ring, raised steel cap and nub
    K.lathe([(0.233, 1.912), (0.205, 1.908), (0.190, 1.908)], m=K.plastic("ring", (0.62, 0.62, 0.60), 0.5), parent=g)
    K.lathe([(0.192, 1.905), (0.186, 1.922), (0.170, 1.928), (0.128, 1.930), (0.116, 1.938), (0.110, 1.955), (0.108, 1.985), (0.101, 1.997), (0.088, 2.0), (0, 2.0)],
            m=ni, parent=g, smooth=60)
    # minus end: steel cup with a pressed ring
    K.lathe([(0.240, 0.014), (0.205, 0.012), (0.198, 0.004), (0.186, 0.0), (0.120, 0.0), (0.112, 0.006), (0.100, 0.006), (0.092, 0.0), (0, 0.0)], m=ni, parent=g, smooth=60)
    return g


@prop("battery", swing=14, yaw=-10, tags="two AA cells, one standing and one lying, plus and minus ends", cam=dict(height=3.1, look=(0, 0, 0.8)))
def battery():
    a = aa_cell(); a.location = (-0.42, 0.25, 0); a.rotation_euler = (0, 0, 0.12)
    b = aa_cell(); b.rotation_euler = (0, 0, 0)
    M = Matrix.Translation((0.62, 0.42, 0.287)) @ Matrix.Rotation(math.radians(-24), 4, "Z") @ Matrix.Rotation(math.radians(-90), 4, "X") @ Matrix.Rotation(math.radians(34), 4, "Z") @ \
        Matrix.Translation((0, 0, -1.0))
    b.matrix_basis = M


@prop("battery_full", swing=18, yaw=-26, tags="car battery, red and black terminals, fully charged", cam=dict(height=3.0, look=(0, 0, 0.75)))
def battery_full():
    pp = K.mat("pp", (0.020, 0.021, 0.024), 0, 0.36, bump=(300, 0.10), wear=0.07)
    lid = K.mat("pplid", (0.075, 0.078, 0.085), 0, 0.34, bump=(300, 0.10), wear=0.07)
    # case: slightly narrower at the bottom, ribs, foot rail
    K.loft([[(x * w, y * d, z) for x, y in K.rrect_pts(1, 1, 0.045, 6)] for z, w, d in ((0.0, 1.93, 1.17), (0.02, 1.95, 1.19), (1.02, 1.985, 1.225))], pp, smooth=30)
    K.box(2.02, 1.27, 0.085, (0, 0, 0.055), pp, 0.02)
    for s in (-1, 1):
        for i in range(9):
            K.box(0.025, 0.03, 0.80, (-0.88 + i * 0.22, s * 0.605, 0.53), pp, 0.008) if s > 0 else None
        for i in range(6):
            K.box(0.03, 0.025, 0.86, (s * 0.980, -0.45 + i * 0.18, 0.55), pp, 0.008)
    # lid with a step, seam, vent strip and handle
    K.rbox(2.03, 1.27, 0.10, 0.05, (0, 0, 1.075), lid, 0.018)
    K.rbox(2.00, 1.24, 0.09, 0.05, (0, 0, 1.155), lid, 0.022)
    K.rbox(1.46, 0.78, 0.12, 0.05, (0, 0.18, 1.235), lid, 0.025)
    for i in range(6):
        x = -0.575 + i * 0.23
        K.cyl(0.078, 0.022, (x, 0.18, 1.302), lid, bevel=0.007, verts=48)
        K.box(0.11, 0.022, 0.012, (x, 0.18, 1.314), lid, 0.004, rot=(0, 0, 0.5))
    # charge eye: green
    K.cyl(0.050, 0.018, (0.80, 0.30, 1.205), K.black_plastic(), bevel=0.006, verts=48)
    K.sphere(0.034, (0.80, 0.30, 1.205), K.mat("eye", (0.02, 0.55, 0.08), 0, 0.08, coat=1, emis=(0.05, 0.9, 0.12), power=0.7), (1, 1, 0.5), seg=32)
    # label on the front and the four charge bars
    q = K.quad(1.62, 0.702, (0, -0.6085, 0.545), picture("car_battery", 0.28, coat=0.6, alpha=True)); q.rotation_euler = (math.radians(0.9), 0, 0)
    for i in range(4):
        K.box(0.060, 0.008, 0.040 + i * 0.013, (0.40 + i * 0.075, -0.613, 0.262 + i * 0.0065), K.glow("bars", (0.10, 0.95, 0.20), 0.75), 0.003)
    # lead posts, clamps and cables
    lead = K.mat("lead", (0.42, 0.42, 0.44), 1, 0.42, wear=0.1, bump=(60, 0.15))
    for s, rgb, sign in ((-1, (0.62, 0.012, 0.010), "+"), (1, (0.016, 0.016, 0.018), "–")):
        x, y = s * 0.80, -0.36
        col = K.mat("term" + sign, rgb, 0, 0.34, wear=0.06, coat=0.3)
        K.lathe([(0.135, 1.20), (0.135, 1.222), (0.115, 1.236), (0.105, 1.236)], (x, y, 0), col)
        K.lathe([(0.088, 1.20), (0.080, 1.47), (0.072, 1.482), (0, 1.482)], (x, y, 0), lead)
        c_ = K.lathe([(0.086, 1.275), (0.142, 1.275), (0.150, 1.285), (0.150, 1.420), (0.140, 1.432), (0.084, 1.432)], (x, y, 0), brass_clamp(), smooth=40)
        K.cut(c_, K.box(0.030, 0.3, 0.4, (x, y - 0.16, 1.35), None, 0))
        for q_ in (-1, 1):
            K.box(0.050, 0.120, 0.120, (x + q_ * 0.042, y - 0.185, 1.352), brass_clamp(), 0.012)
        K.tube([(x - 0.13, y - 0.205, 1.352), (x + 0.13, y - 0.205, 1.352)], 0.021, K.steel(), smooth_path=False)
        for q_ in (-1, 1):
            K.cyl(0.042, 0.040, (x + q_ * 0.088, y - 0.205, 1.352), K.steel(), "X", 0.006, 6)
        K.rbox(0.20, 0.26, 0.13, 0.05, (x, y + 0.20, 1.355), col, 0.03)
        K.tube([(x, y + 0.24, 1.360), (x + s * 0.02, y + 0.42, 1.385), (x + s * 0.10, y + 0.72, 1.36), (x + s * 0.21, y + 0.92, 1.12), (x + s * 0.235, y + 1.02, 0.70), (x + s * 0.24, y + 1.04, 0.05)],
               0.058, K.mat("cable" + sign, rgb, 0, 0.42, wear=0.06))
        t = K.text(sign, 0.20, 0.02, col, (x - s * 0.24, y - 0.02, 1.208), (0, 0, 0), font="black", bevel=0.004)
    K.tube([(-0.99, 0.10, 0.92), (-1.045, 0.10, 0.96), (-1.06, 0.02, 0.965), (-1.06, -0.22, 0.965), (-1.045, -0.30, 0.96), (-0.99, -0.30, 0.92)], 0.026, pp)


def brass_clamp():
    return K.mat("clamp", (0.70, 0.62, 0.46), 1, 0.34, wear=0.1, bump=(50, 0.1))


@prop("battery_cut", swing=16, yaw=-8, tags="lithium cell cut open: copper anode, white separator, cathode layers, steel can, cap", cam=dict(height=4.4, look=(0, 0, 0.9)))
def battery_cut():
    a0, a1 = math.radians(-160), math.radians(-38)           # the wedge that is cut away (front)
    R = 0.592
    can = K.mat("canst", (0.66, 0.665, 0.68), 1, 0.33, wear=0.07)
    film = K.mat("film", (0.010, 0.085, 0.30), 0, 0.28, coat=0.7, wear=0.04)
    zc = 0.42                                               # height of the flat cut

    def shell(r1, r2, z0, z1, m, cutaway=True, rot=0.0):
        a, b = (a1, a0 + TAU) if cutaway else (0, TAU)
        n = 128
        t = [a + (b - a) * i / n for i in range(n + 1)]
        if not cutaway:
            return K.lathe([(r1, z0), (r1, z1), (r2, z1), (r2, z0), (r1, z0)], m=m, smooth=30)
        pts = [(r2 * math.cos(q), r2 * math.sin(q)) for q in t] + [(r1 * math.cos(q), r1 * math.sin(q)) for q in t[::-1]]
        return K.extrude(pts, z1 - z0, m, 0.0015, (0, 0, (z0 + z1) / 2), seg=1)
    # can and printed film
    K.lathe([(0, 0.0), (0.44, 0.0), (0.46, 0.012), (R - 0.03, 0.012), (R - 0.006, 0.030), (R - 0.004, 0.05), (R - 0.004, 0.06)], m=can, smooth=50)
    shell(R - 0.028, R - 0.004, 0.05, zc, can, False); shell(R - 0.004, R + 0.007, 0.03, zc, film, False)
    shell(R - 0.028, R - 0.004, zc, 1.80, can); shell(R - 0.004, R + 0.007, zc, 1.93, film)
    # the roll: separator, anode (graphite on copper), separator, cathode (oxide on aluminium)
    sep = K.mat("sep", (0.80, 0.79, 0.74), 0, 0.55, sss=0.2, sss_rgb=(0.5, 0.45, 0.4))
    graphite = K.mat("graphite", (0.030, 0.031, 0.034), 0, 0.60, bump=(120, 0.25))
    cu = K.mat("cufoil", (0.95, 0.42, 0.20), 1, 0.26, wear=0.08)
    nmc = K.mat("nmc", (0.085, 0.105, 0.165), 0, 0.62, bump=(140, 0.25))
    al = K.mat("alfoil", (0.78, 0.79, 0.81), 1, 0.28, wear=0.08)
    layers = [(sep, 0.0110, 1.625), (graphite, 0.0185, 1.560), (cu, 0.0100, 1.590), (graphite, 0.0185, 1.560), (sep, 0.0110, 1.625), (nmc, 0.0200, 1.530), (al, 0.0110, 1.560), (nmc, 0.0200, 1.530)]
    pitch = sum(w for _, w, _ in layers)
    r0, turns = 0.085, 3.08
    off = 0.0
    for m, w, top in layers:
        def band(t0, t1, z0, z1):
            n = max(8, int((t1 - t0) * 22)); ts = [t0 + (t1 - t0) * i / n for i in range(n + 1)]
            out = [((r0 + off + w * 0.96 + pitch * t / TAU) * math.cos(t), (r0 + off + w * 0.96 + pitch * t / TAU) * math.sin(t)) for t in ts]
            inn = [((r0 + off + pitch * t / TAU) * math.cos(t), (r0 + off + pitch * t / TAU) * math.sin(t)) for t in ts]
            K.extrude(out + inn[::-1], z1 - z0, m, 0, (0, 0, (z0 + z1) / 2))
        band(0, turns * TAU, 0.07, zc)
        k = -1
        while True:
            t0, t1 = max(0, a1 + k * TAU), min(turns * TAU, a0 + (k + 1) * TAU)
            if t0 >= turns * TAU:
                break
            if t1 > t0:
                band(t0, t1, zc, top)
            k += 1
        off += w
    K.lathe([(0.050, 0.07), (0.050, 1.60), (0.066, 1.60), (0.066, 0.07)], m=can, smooth=30)             # hollow centre pin
    K.lathe([(0.082, 0.045), (R - 0.03, 0.045), (R - 0.03, 0.068), (0.082, 0.068)], m=sep)
    # cap assembly, also cut: gasket, safety vent disc, terminal with holes
    blk = K.plastic("gasket", (0.055, 0.075, 0.115), 0.42)
    span = dict(angle=a0 + TAU - a1, start=a1)
    K.lathe([(0.10, 1.655), (R - 0.03, 1.655), (R - 0.03, 1.672), (0.10, 1.672), (0.10, 1.655)], m=sep, **span)          # top insulator
    K.lathe([(0.40, 1.745), (R - 0.030, 1.745), (R - 0.030, 1.925), (0.455, 1.925), (0.455, 1.905), (0.500, 1.905), (0.500, 1.775), (0.40, 1.775), (0.40, 1.745)], m=blk, **span)
    K.lathe([(R - 0.030, 1.80), (R - 0.004, 1.80), (R - 0.004, 1.925), (R - 0.016, 1.945), (0.462, 1.945), (0.462, 1.930), (R - 0.035, 1.930), (R - 0.030, 1.915), (R - 0.030, 1.80)], m=can, smooth=40, **span)
    K.lathe([(0, 1.795), (0.18, 1.795), (0.23, 1.812), (0.495, 1.812), (0.495, 1.830), (0.225, 1.830), (0.175, 1.813), (0, 1.813)], m=al, smooth=40, **span)
    K.lathe([(0.495, 1.838), (0.495, 1.860), (0.355, 1.860), (0.325, 1.985), (0.305, 2.0), (0, 2.0), (0, 1.978), (0.295, 1.978), (0.31, 1.965), (0.335, 1.838), (0.495, 1.838)], m=K.mat("nickel2", (0.72, 0.71, 0.69), 1, 0.36, wear=0.08), smooth=40, **span)
    # tab from the aluminium foil to the cap
    a = a0 - math.radians(30)
    K.tube([(0.30 * math.cos(a), 0.30 * math.sin(a), 1.50), (0.30 * math.cos(a), 0.30 * math.sin(a), 1.70), (0.20 * math.cos(a), 0.20 * math.sin(a), 1.76), (0.10 * math.cos(a), 0.10 * math.sin(a), 1.80)], 0.018, al)


@prop("charger", swing=16, yaw=-24, tags="phone charger brick with USB-C cable", cam=dict(height=3.4, look=(0, 0, 0.4)))
def charger():
    w = soft_white("chwhite", (0.79, 0.79, 0.78), 0.26, 0.35)
    b = K.empty((-0.28, 0.28, 0.0))
    body = K.rbox(0.94, 0.94, 0.86, 0.19, (0, 0, 0.47), w, 0.055, parent=b, axis="Z")
    body.rotation_euler = (0, PI / 2, 0)
    K.box(0.006, 0.80, 0.80, (0.235, 0, 0.47), K.mat("seam", (0.30, 0.30, 0.30), 0, 0.6), 0, parent=b).hide_render = True
    seam = K.rbox(0.944, 0.944, 0.010, 0.192, (-0.27, 0, 0.47), K.mat("seam", (0.30, 0.30, 0.30), 0, 0.6), 0, parent=b); seam.rotation_euler = (0, PI / 2, 0)
    ni = K.mat("nickel", (0.62, 0.61, 0.59), 1, 0.20, wear=0.08)
    K.rbox(0.70, 0.42, 0.03, 0.18, (-0.437, 0, 0.47), w, 0.012, parent=b).rotation_euler = (0, PI / 2, 0)
    for s in (-1, 1):                                        # two round pins with insulated sleeves
        K.lathe([(0.052, 0), (0.052, 0.20), (0.046, 0.21)], (-0.44, s * 0.205, 0.47), K.black_plastic(), parent=b, rot=(0, -PI / 2, 0))
        K.lathe([(0.047, 0), (0.047, 0.40), (0.040, 0.432), (0.022, 0.445), (0, 0.447)], (-0.44, s * 0.205, 0.47), ni, parent=b, rot=(0, -PI / 2, 0))
    lab = K.quad(0.60, 0.45, (0.05, -0.4722, 0.47), picture("charger", 0.4, alpha=True), parent=b)
    # port side: USB-C plug pushed in
    K.rbox(0.30, 0.13, 0.012, 0.06, (0.428, 0, 0.47), K.mat("portrim", (0.42, 0.42, 0.42), 0, 0.5), 0.003, parent=b).rotation_euler = (0, PI / 2, PI / 2)
    x0 = 0.43 - 0.28

    def plug_c(M):
        g = K.empty(); g.matrix_basis = M                    # built along +x, the metal tip at -x
        s1 = K.rbox(0.095, 0.185, 0.42, 0.045, (0.21, 0, 0), w, 0.022, parent=g); s1.rotation_euler = (0, PI / 2, 0)
        tip = K.rbox(0.050, 0.165, 0.15, 0.0249, (-0.07, 0, 0), K.steel(), 0.006, parent=g); tip.rotation_euler = (0, PI / 2, 0)
        K.lathe([(0.044, 0.42), (0.046, 0.44), (0.040, 0.50), (0.034, 0.58), (0.030, 0.60)], m=w, parent=g, rot=(0, PI / 2, 0))
        for i in range(4):
            K.torus(0.040 - i * 0.002, 0.006, (0.45 + i * 0.033, 0, 0), w, "X", g, 48)
        return g
    plug_c(Matrix.Translation((x0, 0.28, 0.47)))
    # cable: droops to the floor and lies in loops
    r = 0.030
    pts = [(x0 + 0.56, 0.28, 0.47), (x0 + 0.70, 0.26, 0.43), (x0 + 0.80, 0.16, 0.20), (x0 + 0.80, 0.0, 0.045)]
    cx, cy = 0.20, -0.56
    for i in range(27):
        a = math.radians(42 - i * 30)
        k = i / 26
        rx, ry = 0.66 - 0.10 * k + 0.03 * math.sin(i * 1.7), 0.40 - 0.05 * k + 0.02 * math.sin(i * 2.3)
        pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a), 0.032 + 0.062 * min(1, max(0, (i - 8) / 5)) * (0.55 + 0.45 * math.sin(i * 1.05)) + (0.03 if i > 18 else 0)))
    e = pts[-1]
    pts += [(-0.38, -0.84, 0.06), (-0.52, -0.92, 0.045)]
    K.tube(pts, r, K.mat("cablew", (0.74, 0.74, 0.735), 0, 0.42, wear=0.05, sss=0.05), res=8)
    a = math.atan2(-0.92 + 0.84, -0.52 + 0.38)
    plug_c(Matrix.Translation((-0.52 + 0.56 * math.cos(a), -0.92 + 0.56 * math.sin(a), 0.048)) @ Matrix.Rotation(a + PI, 4, "Z"))


# ================================================================== switches and sockets
def rocker(loc, w, h, m, parent=None, lamp=True):
    """Modular rocker switch; returns the part that tilts (rotation_euler.x)."""
    g = K.empty(loc, parent)
    pts = [(-0.052, -h / 2), (-0.066, -h / 2 + 0.012)]
    for i in range(17):                                      # slightly hollow face, the classic finger curve
        t = -1 + i / 8
        pts.append((-0.052 - 0.018 * t * t, t * (h / 2 - 0.018)))
    pts += [(-0.066, h / 2 - 0.012), (-0.052, h / 2), (0.10, h / 2 - 0.03), (0.10, -h / 2 + 0.03)]
    side(pts, w, m, 0.007, parent=g)
    if lamp:
        K.box(w * 0.42, 0.010, 0.020, (0, -0.0665, h * 0.36), K.mat("redmark", (0.70, 0.015, 0.012), 0, 0.3, emis=(1, 0.05, 0.03), power=0.35), 0.004, parent=g)
    return g


def socket_3pin(loc, w, m, parent=None):
    """Indian 6 A socket module: big earth hole on top, two smaller holes below, dark shutters inside."""
    g = K.empty(loc, parent)
    k = w / 0.73                                             # 0.73 units = 45 mm
    o = front(K.rrect_pts(w - 0.008, w - 0.008, 0.012), 0.10, m, 0.007, (0, 0.012, 0), g)
    holes = [(0, 0.150 * k, 0.066 * k), (-0.155 * k, -0.115 * k, 0.050 * k), (0.155 * k, -0.115 * k, 0.050 * k)]
    # raised island around the holes
    isl = K.cyl(0.315 * k, 0.05, (0, -0.045, 0.01 * k), m, "Y", 0.010, 96, parent=g)
    for t in (o, isl):
        for x, z, r in holes:
            c_ = K.cyl(r, 0.6, (x, 0, z), None, "Y", 0, 40); c_.parent = g
            bpy.context.view_layer.update(); K.cut(t, c_)
    dark = K.mat("hole", (0.012, 0.012, 0.012), 0, 0.5)
    K.box(w * 0.9, 0.02, w * 0.9, (0, 0.075, 0), dark, 0, parent=g)
    br = K.brass()
    for x, z, r in holes:                                    # countersunk rims and the brass sleeve deep inside
        K.lathe([(r * 1.0, 0.004), (r * 1.14, 0.0), (r * 1.17, 0.003), (r * 1.17, 0.012)], (x, -0.0705, z), m, parent=g, rot=(-PI / 2, 0, 0), seg=48)
        K.lathe([(r * 0.98, 0.035), (r * 0.80, 0.035), (r * 0.80, 0.09)], (x, 0, z), br, parent=g, rot=(-PI / 2, 0, 0), seg=48)
    q = K.quad(0.20 * k, 0.20 * k, (0, -0.0712, -0.215 * k), picture("socket", 0.4, alpha=True), parent=g)
    return g, holes


def wall_plate(w, h, openings, m, parent=None, box_depth=0.30):
    """Surface-mounted box with a glossy cover frame; modules sit in the openings [(x, z, w, h)], faces at y = 0."""
    r = 0.075
    hole = lambda grow, rr: [shift(K.rrect_pts(ow + grow, oh + grow, rr, 4), x, z) for x, z, ow, oh in openings]   # noqa: E731
    front(K.rrect_pts(w, h, r), 0.065, m, 0.026, (0, 0.012, 0), parent, hole(0, 0.012), 5)
    for x, z, ow, oh in openings:
        front(K.rrect_pts(ow + 0.07, oh + 0.07, 0.030), 0.020, m, 0.008, (x, -0.022, z), parent, [K.rrect_pts(ow + 0.002, oh + 0.002, 0.012, 4)])
        K.box(ow - 0.01, 0.02, oh - 0.01, (x, 0.044, z), K.mat("hole", (0.012, 0.012, 0.012), 0, 0.5), 0, parent=parent)
    front(K.rrect_pts(w - 0.05, h - 0.05, r - 0.02), box_depth, K.mat("boxw", (0.70, 0.70, 0.685), 0, 0.42, wear=0.05), 0.02, (0, 0.045 + box_depth / 2, 0), parent)


def switch_module(loc, m, parent=None, on=False):
    """One 22 mm rocker module with its small frame."""
    front(K.rrect_pts(0.356, 0.722, 0.012), 0.05, m, 0.006, (loc[0], -0.006, loc[1]), parent, [K.rrect_pts(0.296, 0.640, 0.010, 3)])
    r = rocker((loc[0], 0.012, loc[1]), 0.288, 0.632, m, parent)
    r.rotation_euler = (math.radians(-6.5 if on else 6.5), 0, 0)
    return r


def plug_body(parent, m):
    """Indian 3-pin plug top, pins pointing to +y; pins' plane at y = 0 is the front face of the plug."""
    out = []                                                 # shield outline: wide shoulders, narrower foot
    for x, z, r in ((0.16, 0.255, 0.10), (-0.16, 0.255, 0.10), (-0.285, -0.02, 0.09), (-0.225, -0.235, 0.075), (0.225, -0.235, 0.075), (0.285, -0.02, 0.09)):
        out.append((x, z, r))
    pts = hull([q for x, z, r in out for q in circle(r, 40, x, z)])
    front(pts, 0.165, m, 0.022, (0, -0.0825, 0), parent, seg=4)                                  # front half with the pins
    front([(x * 0.985, z * 0.985) for x, z in pts], 0.03, m, 0.004, (0, -0.172, 0), parent)       # seam
    front(pts, 0.175, m, 0.045, (0, -0.268, 0), parent, seg=6)                                   # back half
    front([(x * 0.80, z * 0.80) for x, z in pts], 0.02, m, 0.008, (0, -0.352, 0), parent)
    for i in range(6):                                       # finger grip ribs on both sides
        for q in (-1, 1):
            K.box(0.022, 0.016, 0.21, (q * 0.323, -0.205 - i * 0.026, 0.115), m, 0.007, parent=parent, rot=(0, -q * 0.395, 0))
    screw((0, -0.361, 0.02), 0.044, K.steel(), parent)
    K.text("6A 240V~", 0.062, 0.008, m, (0, -0.363, 0.155), parent=parent, bevel=0.0015)
    br = K.mat("pinbrass", (0.90, 0.70, 0.36), 1, 0.20, wear=0.07)
    for x, z, r, L in ((0, 0.150, 0.056, 0.345), (-0.155, -0.115, 0.041, 0.270), (0.155, -0.115, 0.041, 0.270)):
        K.lathe([(r * 1.35, -0.01), (r * 1.35, 0.006), (r, 0.010), (r, L - r * 0.55), (r * 0.88, L - r * 0.22), (r * 0.62, L - r * 0.05), (r * 0.3, L), (0, L)], (x, 0, z), br,
                parent=parent, rot=(-PI / 2, 0, 0), seg=48, smooth=40)


def hull(pts):
    """Convex outline around points."""
    pts = sorted(set((round(x, 6), round(y, 6)) for x, y in pts))
    def half(p):
        h = []
        for q in p:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h[:-1]
    return half(pts) + half(pts[::-1])


@prop("plug", swing=5, yaw=47, ground=False, tags="Indian 3-pin plug going into a wall socket with switch", cam=dict(height=2.3, look=(0, 0, 0.95)))
def plug():
    wh = soft_white()
    g = K.empty((0.05, 0, 1.0)); g.scale = (1.18,) * 3
    wall_plate(1.44, 1.10, [(0, 0, 1.10, 0.73)], wh, g)
    socket_3pin((-0.183, 0, 0), 0.73, wh, g)
    rk = switch_module((0.366, 0), wh, g)
    for x in (-0.635, 0.635):
        K.cyl(0.026, 0.012, (x, -0.024, 0), wh, "Y", 0.004, 32, parent=g)
    p = K.empty((-0.183, 0, 0), g)
    blk = K.mat("plugblack", (0.030, 0.031, 0.034), 0, 0.40, bump=(240, 0.08), wear=0.07)
    plug_body(p, blk)
    K.lathe([(0.066, -0.02), (0.066, 0.02), (0.058, 0.05), (0.064, 0.065), (0.055, 0.095), (0.060, 0.11), (0.050, 0.14), (0.052, 0.155), (0.043, 0.19), (0.036, 0.21)], (0, -0.19, -0.30), blk, parent=p,
            rot=(PI, 0, 0), seg=40)
    # flexible cable: hangs down from the plug and fades out below
    cu = D.curves.new("cord", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = 0.036; cu.bevel_resolution = 6; cu.resolution_u = 20
    sp = cu.splines.new("BEZIER"); sp.bezier_points.add(2); co = D.objects.new("cord", cu); K.link(co, g); co["nofit"] = 1
    cu.materials.append(fade(K.mat("cord", (0.030, 0.031, 0.034), 0, 0.44, wear=0.06), "Z", -0.98, -1.22))
    mark = K.box(0.05, 0.05, 0.05, (-0.183, -0.3, -1.06), parent=g); mark.visible_camera = mark.visible_shadow = mark.visible_glossy = mark.visible_diffuse = False

    def anim(u):
        d = 0.74 * (1 - ease(u, 0.04, 0.72))
        p.location = (-0.183, -0.072 - d, 0)
        rk.rotation_euler = (math.radians(6.5) * (1 - 2 * ease(u, 0.82, 0.93)), 0, 0)
        y = -0.072 - d - 0.19
        P = [(-0.183, y, -0.46), (-0.183 + 0.02 * d, y * 0.75 - 0.05, -0.82), (-0.183, -0.33 - 0.25 * d, -1.28)]
        H = [(0, 0, -0.12), (0.0, 0.035 * d + 0.01, -0.14), (0.0, 0.0, -0.14)]
        for q, c_, h in zip(sp.bezier_points, P, H):
            q.co = c_; q.handle_left = Vector(c_) - Vector(h); q.handle_right = Vector(c_) + Vector(h)
    return anim


@prop("switch", swing=5, yaw=-25, ground=False, tags="Indian wall switchboard with fan regulator and socket, one rocker switch toggles", cam=dict(height=1.95, look=(0, 0, 0.95)))
def switch():
    wh = soft_white()
    g = K.empty((0, 0, 1.0))
    wall_plate(1.82, 1.94, [(0, 0.40, 1.44, 0.73), (0, -0.40, 1.44, 0.73)], wh, g)
    rk = [switch_module((-0.54 + i * 0.36, 0.40), wh, g, i in (0, 3)) for i in range(4)]
    socket_3pin((0.36, 0, -0.40), 0.73, wh, g)
    # fan regulator
    front(K.rrect_pts(0.722, 0.722, 0.012), 0.10, wh, 0.007, (-0.36, 0.012, -0.40), g)
    K.quad(0.66, 0.66, (-0.36, -0.0392, -0.40), picture("regulator", 0.4, alpha=True), parent=g)
    kn = K.empty((-0.36, -0.04, -0.40), g); kn.rotation_euler = (0, math.radians(-54), 0)
    K.lathe([(0.205, 0.0), (0.205, 0.022), (0.190, 0.034), (0.172, 0.036), (0.166, 0.125), (0.158, 0.136), (0.0, 0.138)], m=wh, parent=kn, rot=FRONT, smooth=30)
    K.ring(K.box(0.012, 0.085, 0.010, (0, -0.080, 0), wh, 0.004, parent=kn), 40, 0.168, "Y", parent=kn)
    K.box(0.016, 0.004, 0.090, (0, -0.139, 0.095), K.mat("redmark", (0.70, 0.015, 0.012), 0, 0.3, emis=(1, 0.05, 0.03), power=0.35), 0.0015, parent=kn)

    def anim(u):
        rk[2].rotation_euler = (math.radians(6.5) * (1 - 2 * ease(u, 0.40, 0.56)), 0, 0)
    return anim
