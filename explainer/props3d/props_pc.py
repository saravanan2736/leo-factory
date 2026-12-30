"""Objects: inside the computer, and network things (processor, memory, disks, cards, boards, router, cables).

Models are built in millimetres in a group (stage()) that is scaled to scene size. Boards, dies and labels are printed
pictures made by tex_computer.py; its layout lists say where the parts sit.
"""
import math
import os
import random

import bpy
import numpy as np

import kit as K
import tex_computer as T
from kit import TAU
from props_registry import prop

D = bpy.data
PI = math.pi
R = math.radians
TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "pc_")


# ================================================================== helpers: materials (noise sizes in millimetres)
def node(m, kind, **inputs):
    n = m.node_tree.nodes.new(kind)
    for k, v in inputs.items():
        n.inputs[k.replace("_", " ")].default_value = v
    return n


def wire(m, a, b):
    m.node_tree.links.new(a, b)


def bsdf(m):
    return m.node_tree.nodes["Principled BSDF"]


def noise(m, scale, detail=5, rough=0.6, coord="Object"):
    tc = node(m, "ShaderNodeTexCoord"); mp = node(m, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale if isinstance(scale, (tuple, list)) else (scale,) * 3
    t = node(m, "ShaderNodeTexNoise", Scale=1.0, Detail=detail, Roughness=rough)
    wire(m, tc.outputs[coord], mp.inputs[0]); wire(m, mp.outputs[0], t.inputs["Vector"])
    return t.outputs["Fac"]


def remap(m, fac, a, b, c, d):
    r = node(m, "ShaderNodeMapRange")
    for i, v in enumerate((a, b, c, d)):
        r.inputs[i + 1].default_value = v
    wire(m, fac, r.inputs[0])
    return r.outputs[0]


def bumpy(m, fac, strength, dist):
    bp = node(m, "ShaderNodeBump", Strength=strength, Distance=dist)
    wire(m, fac, bp.inputs["Height"]); wire(m, bp.outputs[0], bsdf(m).inputs["Normal"])
    return m


def M(name, rgb, metal=0.0, rough=0.4, var=0.0, size=30.0, grain=None, **kw):
    """Material; var = unevenness of the shine in patches of about size mm; grain = (mm, strength) fine texture."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, rgb, metal, rough, **kw)
    if var:
        wire(m, remap(m, noise(m, 2.0 / size, 8, 0.66), 0.32, 0.68, max(0.02, rough - var), rough + var), bsdf(m).inputs["Roughness"])
    if grain:
        bumpy(m, noise(m, 1.0 / grain[0], 2, 0.5), grain[1], grain[0] * 0.5)
    return m


def brushed(name, rgb, rough=0.30, along="X", var=0.08, mm=0.35, bump=0.12, metal=1.0):
    """Metal with fine parallel scratches."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, rgb, metal, rough)
    s = [1 / mm] * 3; s["XYZ".index(along)] = 0.02 / mm
    f = noise(m, tuple(s), 3, 0.7); wire(m, remap(m, f, 0.3, 0.7, rough - var, rough + var), bsdf(m).inputs["Roughness"])
    return bumpy(m, f, bump, mm * 0.25)


def image(m, path, colour=True, cubic=True):
    t = node(m, "ShaderNodeTexImage"); t.interpolation = "Cubic" if cubic else "Linear"; t.extension = "EXTEND"
    t.image = D.images.load(path, check_existing=True)
    if not colour:
        t.image.colorspace_settings.name = "Non-Color"
    return t


def pcb(name, bump=0.25, dist=0.05, gain=1.0, coat=0.35):
    """Printed circuit board: solder mask over copper tracks, bare gold and tin, white print."""
    key = "pcb_" + name
    if key in K.MATS:
        return K.MATS[key]
    m = K.mat(key, (0.1, 0.1, 0.1), 0, 0.35, coat=coat, coat_rough=0.16); b = bsdf(m).inputs
    t = image(m, TEX + name + ".png"); d = image(m, TEX + name + "_d.png", False, False); out = t.outputs[0]
    if gain != 1:
        h = node(m, "ShaderNodeHueSaturation", Value=gain); wire(m, out, h.inputs["Color"]); out = h.outputs[0]
    sp = node(m, "ShaderNodeSeparateColor"); wire(m, d.outputs[0], sp.inputs[0]); wire(m, out, b["Base Color"])
    wire(m, sp.outputs[0], b["Metallic"]); wire(m, sp.outputs[2], b["Roughness"])
    return bumpy(m, sp.outputs[1], bump, dist)


def print_mat(name, rough=0.4, metal=0.0, tint=None, strength=1.0, emis=0.0, coat=0.0):
    """Label or laser mark: the see-through parts of the picture stay see-through. tint = one flat colour instead of the picture's."""
    key = f"pr_{name}_{rough}_{metal}_{tint}"
    if key in K.MATS:
        return K.MATS[key]
    m = K.mat(key, tint or (0.5, 0.5, 0.5), metal, rough, coat=coat); t = image(m, TEX + name + ".png"); b = bsdf(m).inputs
    if not tint:
        wire(m, t.outputs[0], b["Base Color"])
    if emis:
        wire(m, t.outputs[0], b["Emission Color"]); b["Emission Strength"].default_value = emis
    mu = node(m, "ShaderNodeMath"); mu.operation = "MULTIPLY"; mu.inputs[1].default_value = strength
    wire(m, t.outputs[1], mu.inputs[0]); wire(m, mu.outputs[0], b["Alpha"])
    return m


def silicon(name, gain=1.0, shift=0.045):
    """Bare die: the colours come from thin layers, so they slide as the chip turns; mirror-like with fine relief."""
    key = "si_" + name
    if key in K.MATS:
        return K.MATS[key]
    m = K.mat(key, (0.5, 0.5, 0.5), 0.92, 0.27, coat=0.2, coat_rough=0.05); b = bsdf(m).inputs; t = image(m, TEX + name + ".png")
    lw = node(m, "ShaderNodeLayerWeight", Blend=0.5); h = node(m, "ShaderNodeHueSaturation", Saturation=1.0, Value=gain)
    wire(m, t.outputs[0], h.inputs["Color"]); wire(m, remap(m, lw.outputs["Facing"], 0.0, 0.7, 0.5 - shift, 0.5 + shift), h.inputs["Hue"])
    wire(m, h.outputs[0], b["Base Color"])
    bw = node(m, "ShaderNodeRGBToBW"); wire(m, t.outputs[0], bw.inputs[0])
    return bumpy(m, bw.outputs[0], 0.03, 0.04)


# the usual stuff
def m_epoxy():
    return M("epoxy", (0.030, 0.031, 0.034), 0, 0.40, 0.05, 8, (0.12, 0.10))


def m_tin():
    return M("tin", (0.66, 0.66, 0.67), 1, 0.30, 0.08, 1.5)


def m_nickel():
    return M("nickel", (0.60, 0.59, 0.57), 1, 0.26, 0.06, 12)


def m_steel():
    return M("steelmm", (0.50, 0.51, 0.53), 1, 0.28, 0.08, 25)


def m_alu():
    return brushed("alumm", (0.58, 0.59, 0.61), 0.32)


def m_black():
    return M("blackmm", (0.030, 0.031, 0.035), 0, 0.42, 0.07, 25, (0.35, 0.10))


def m_dark():
    """Black anodised aluminium."""
    return M("anod", (0.060, 0.063, 0.072), 0.85, 0.36, 0.06, 30, (0.15, 0.08))


def m_gold():
    return M("goldmm", (1.0, 0.72, 0.30), 1, 0.20, 0.05, 6)


def m_copper():
    return M("coppermm", (0.95, 0.47, 0.28), 1, 0.22, 0.08, 14)


def m_hole():
    return M("holemm", (0.006, 0.006, 0.007), 0, 0.6)


def m_white():
    return M("whitemm", (0.78, 0.79, 0.80), 0, 0.34, 0.05, 30, coat=0.2)


# ================================================================== helpers: shapes
def stage(width_mm, size=2.0, parent=None, loc=(0, 0, 0), rot=(0, 0, 0)):
    """Group in which 1 unit = 1 mm; width_mm becomes size units."""
    g = K.empty(loc, parent); g.rotation_euler = rot; g.scale = (size / width_mm,) * 3
    return g


def grp(parent=None, loc=(0, 0, 0), rot=(0, 0, 0)):
    g = K.empty(loc, parent); g.rotation_euler = rot
    return g


def raw(v, f, m, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), smooth=0, bevel=0.0, seg=2, uv=None):
    me = D.meshes.new("raw"); v = np.asarray(v, np.float32); f = np.asarray(f, np.int32); n, k = f.shape
    me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel()); me.loops.add(n * k); me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(n); me.polygons.foreach_set("loop_start", np.arange(0, n * k, k, dtype=np.int32))
    if uv is not None:
        me.uv_layers.new(name="uv").data.foreach_set("uv", np.asarray(uv, np.float32)[f.ravel()].ravel())
    me.update(calc_edges=True)
    o = D.objects.new("raw", me); K.link(o, parent); o.location = loc; o.rotation_euler = rot
    return K._finish(o, m, smooth, bevel, seg)


BOXV = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]) / 2
BOXF = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])


def boxes(items, m, parent=None, bevel=0.0, seg=2, loc=(0, 0, 0), rot=(0, 0, 0)):
    """Many boxes in one mesh: [(x, y, z, sx, sy, sz), ...], x y z = centres."""
    it = np.asarray(items, np.float64).reshape(-1, 6); n = len(it)
    v = (it[:, None, :3] + BOXV[None] * it[:, None, 3:]).reshape(-1, 3); f = (BOXF[None] + 8 * np.arange(n)[:, None, None]).reshape(-1, 4)
    return raw(v, f, m, parent, loc, rot, 35 if bevel else 0, bevel, seg)


def box(sx, sy, sz, loc, m, bevel=0.5, parent=None, rot=(0, 0, 0), seg=3):
    return K.box(sx, sy, sz, loc, m, bevel, seg, rot, parent)


def plate(pts, z0, z1, m, bevel=0.4, parent=None, holes=(), loc=(0, 0, 0), seg=3):
    """Outline (x, y) standing from z0 to z1."""
    return K.extrude(pts, z1 - z0, m, bevel, (loc[0], loc[1], loc[2] + (z0 + z1) / 2), (0, 0, 0), parent, holes, seg)


def rr(w, h, r, x=0.0, y=0.0, n=8):
    return [(x + a, y + b) for a, b in K.rrect_pts(w, h, r, n)]


def circle(r, n=64, x=0.0, y=0.0, a0=0.0):
    return [(x + r * math.cos(a0 + TAU * i / n), y + r * math.sin(a0 + TAU * i / n)) for i in range(n)]


def flat(pts, m, z=0.0, parent=None, box=None, down=False, loc=(0, 0, 0), rot=(0, 0, 0)):
    """Flat printed outline facing +z (or -z); the picture covers box = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box or (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
    me = D.meshes.new("flat"); me.from_pydata([(x, y, z) for x, y in pts], [], [tuple(range(len(pts)))])
    if (sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1])) < 0) != down:
        me.flip_normals()
    lay = me.uv_layers.new(name="uv")
    for lp in me.loops:
        x, y = pts[lp.vertex_index]; u = (x - x0) / (x1 - x0); lay.data[lp.index].uv = (1 - u if down else u, (y - y0) / (y1 - y0))
    me.update(); o = D.objects.new("flat", me); K.link(o, parent); o.location = loc; o.rotation_euler = rot; me.materials.append(m)
    return o


def rect(w, h, x=0.0, y=0.0):
    return [(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)]


def cyl(r, h, loc, m, parent=None, bevel=0.3, verts=48, axis="Z", r2=None, seg=2):
    return K.cyl(r, h, loc, m, axis, bevel, verts, r2, None, parent, seg)


def turn(prof, m, parent=None, loc=(0, 0, 0), seg=64, smooth=35, axis="Z"):
    return K.lathe(prof, loc, m, seg, axis, parent, smooth)


def many(o, places):
    """Copies of o at [(x, y, z) or (x, y, z, turn)], o itself becomes the first."""
    for i, p in enumerate(places):
        q = o if i == 0 else o.copy()
        if i:
            K.link(q, o.parent)
        q.location = p[:3]
        if len(p) > 3:
            q.rotation_euler = (o.rotation_euler[0], o.rotation_euler[1], p[3])
    return o


def passives(items, parent, z=0.0, kind="cap"):
    """Chip capacitors / resistors: [(x, y, length, width, height, upright)], silver ends."""
    body, ends = [], []
    for x, y, l_, w, h, up in items:
        e = l_ * 0.22
        body.append((x, y, z + h / 2, *((l_ - 2 * e, w) if not up else (w, l_ - 2 * e)), h * 0.97))
        for s in (-1, 1):
            ends.append((x + (0 if up else s * (l_ - e) / 2), y + (s * (l_ - e) / 2 if up else 0), z + h / 2, *((e, w * 1.03) if not up else (w * 1.03, e)), h))
    boxes(body, M("mlcc", (0.42, 0.30, 0.20), 0, 0.38, 0.05, 2) if kind == "cap" else M("resist", (0.02, 0.02, 0.022), 0, 0.3), parent, 0.04)
    boxes(ends, m_tin(), parent, min(0.09, min(i[4] for i in items) * 0.16))


def chip(x, y, w, h, t, mark=None, parent=None, z=0.0, pins=0, mark_k=0.86):
    """Black chip lying on a board; pins = legs per long side (left and right)."""
    box(w, h, t, (x, y, z + t / 2), m_epoxy(), min(0.22, t * 0.2), parent)
    if mark:
        im = D.images.load(TEX + mark + ".png", check_existing=True); k = min(w * mark_k / im.size[0], h * mark_k / im.size[1])
        flat(rect(im.size[0] * k, im.size[1] * k, x, y), print_mat(mark, 0.55, 0, None, 0.95), z + t + 0.012, parent)
    if pins:
        p = [(x + s * (w / 2 + 0.5), y - h / 2 + h * (i + 0.5) / pins, z + 0.2, 1.4, h / pins * 0.45, 0.18) for s in (-1, 1) for i in range(pins)]
        boxes(p, m_tin(), parent)


def spin(o, axis, angle, blur=0.0):
    """Turn o; blur = angle covered to each side while the shutter is open (real motion blur)."""
    if not blur:
        o.rotation_euler[axis] = angle
        return
    s = bpy.context.scene; s.render.use_motion_blur = True; s.render.motion_blur_shutter = 1.0
    if o.animation_data is None:
        for f in (0, 2):
            o.keyframe_insert("rotation_euler", index=axis, frame=f)
    kp = o.animation_data.action.fcurves[0].keyframe_points
    kp[0].co = (0, angle - blur); kp[1].co = (2, angle + blur); kp[0].interpolation = kp[1].interpolation = "LINEAR"
    o.animation_data.action.fcurves[0].update(); s.frame_set(1)


def track(u, keys):
    """Value through [(time, value), ...] with soft starts and stops; first and last value are the same for a loop."""
    for (a, p), (b, q) in zip(keys, keys[1:]):
        if u <= b:
            k = min(1, max(0, (u - a) / (b - a))); return p + (q - p) * k * k * k * (k * (6 * k - 15) + 10)
    return keys[-1][1]


def blades(r0, r1, n, m, depth=14.0, chord=1.05, twist=0.45, sweep=0.35, t=1.6, parent=None, nr=14, nc=12):
    """Fan rotor blades turning round z, wind towards -z. chord = part of the room between two blades; sweep = lean of the tip."""
    V, F = [], []
    for b in range(n):
        base = len(V)
        for i in range(nr + 1):
            u = i / nr; r = r0 + (r1 - r0) * u; wide = TAU / n * chord * (0.92 - 0.10 * u + 0.16 * math.sin(PI * u)); dep = depth * (1 - twist * u)
            for side in (1, -1):
                for j in range(nc + 1):
                    c = j / nc; a = TAU * b / n + (c - 0.5) * wide + sweep * u * u; camber = 0.16 * dep * math.sin(PI * c)
                    th = t * 0.5 * math.sqrt(max(0, 4 * c * (1 - c))) ** 0.8 * (1 - 0.35 * u) + 0.12
                    V.append((r * math.cos(a), r * math.sin(a), (c - 0.5) * dep + camber + side * th))
        q = nc + 1; row = 2 * q
        for i in range(nr):
            for j in range(nc):
                a, b_ = base + i * row + j, base + (i + 1) * row + j
                F.append((a, a + 1, b_ + 1, b_)); F.append((a + q, b_ + q, b_ + q + 1, a + q + 1))
            for j in (0, nc):
                a, b_ = base + i * row + j, base + (i + 1) * row + j; F.append((a, b_, b_ + q, a + q) if j == 0 else (a, a + q, b_ + q, b_))
        a = base + nr * row
        for j in range(nc):
            F.append((a + j, a + j + 1, a + j + 1 + q, a + j + q))
    o = raw(V, F, m, parent, smooth=50)
    return o


def rotor(r_hub, r_tip, n, m, parent, loc=(0, 0, 0), depth=14, hub_h=12, ring=True, badge=None, **kw):
    """Complete fan rotor: hub with a cap, blades and (on graphics cards) a thin ring round the tips."""
    g = grp(parent, loc)
    turn([(0, hub_h * 0.52), (r_hub * 0.72, hub_h * 0.52), (r_hub * 0.93, hub_h * 0.44), (r_hub, hub_h * 0.25), (r_hub, -hub_h * 0.5), (0, -hub_h * 0.5)], m, g, smooth=50)
    turn([(0, hub_h * 0.54 + 0.25), (r_hub * 0.60, hub_h * 0.54 + 0.25), (r_hub * 0.64, hub_h * 0.52), (r_hub * 0.64, hub_h * 0.4)], badge or m_dark(), g)
    blades(r_hub * 0.97, r_tip, n, m, depth, parent=g, **kw)
    if ring:
        w = depth * 0.30; turn([(r_tip - 0.2, -w), (r_tip + 1.1, -w), (r_tip + 1.1, w), (r_tip - 0.2, w), (r_tip - 0.2, -w)], m, g, seg=96)
    return g


def screw(r, loc, m=None, parent=None, axis="Z", torx=True):
    """Countersunk screw head seen from +z (axis Z) or from the front (axis Y)."""
    g = grp(parent, loc, {"Z": (0, 0, 0), "Y": (PI / 2, 0, 0), "X": (0, PI / 2, 0)}[axis])
    turn([(0, r * 0.38), (r * 0.7, r * 0.36), (r * 0.94, r * 0.20), (r, 0), (r, -r * 0.3)], m or m_steel(), g, seg=32, smooth=60)
    if torx:
        pts = [(r * (0.50 if i % 2 else 0.36) * math.cos(TAU * i / 12), r * (0.50 if i % 2 else 0.36) * math.sin(TAU * i / 12)) for i in range(12)]
        flat(pts, m_hole(), r * 0.385, g)
    else:
        for a in (0.5, 0.5 + PI / 2):
            K.box(r * 1.1, r * 0.22, r * 0.05, (0, 0, r * 0.38), m_hole(), 0, 2, (0, 0, a), g)
    return g


def card(loc, look, w, h, power, rgb=(1, 1, 1), soft=2.0, yaw=0.0):
    """Glowing gradient board that is only seen in reflections: gives dark mirrors (disks, glass, dies) a soft bright sweep."""
    c, s_ = math.cos(R(-yaw)), math.sin(R(-yaw)); loc = (loc[0] * c - loc[1] * s_, loc[0] * s_ + loc[1] * c, loc[2])      # the model is turned by yaw later
    m = D.materials.new("card"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission"); tc = nt.nodes.new("ShaderNodeTexCoord"); em.inputs[0].default_value = (*rgb, 1)
    mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Location"].default_value = (-1, -1, 0); mp.inputs["Scale"].default_value = (2, 2, 0)
    gr = nt.nodes.new("ShaderNodeTexGradient"); gr.gradient_type = "SPHERICAL"; pw = nt.nodes.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = soft
    mu = nt.nodes.new("ShaderNodeMath"); mu.operation = "MULTIPLY"; mu.inputs[1].default_value = power
    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); ad = nt.nodes.new("ShaderNodeAddShader"); L = nt.links.new
    L(tc.outputs["UV"], mp.inputs[0]); L(mp.outputs[0], gr.inputs[0]); L(gr.outputs[1], pw.inputs[0]); L(pw.outputs[0], mu.inputs[0]); L(mu.outputs[0], em.inputs[1])
    L(em.outputs[0], ad.inputs[0]); L(tr.outputs[0], ad.inputs[1]); L(ad.outputs[0], out.inputs[0])
    o = flat(rect(w, h), m); o.name = "ground_card"; o["nofit"] = 1; o.location = loc; K.aim(o, look); o.rotation_euler.rotate_axis("X", PI)
    o.visible_camera = o.visible_diffuse = o.visible_shadow = o.visible_transmission = False
    e = K.empty(name="hold"); o.parent = None; D.objects.remove(e)
    return o


# ================================================================== processor
def cpu_model(parent, loc=(0, 0, 0), rot=(0, 0, 0)):
    """45 x 37.5 mm desktop processor lying flat, lid up, centre of its underside at the origin."""
    g = grp(parent, loc, rot); W, H = 45, 37.5
    out = []
    for x, y in rr(W, H, 0.7, n=4):
        out.append((x, y))
    nt = lambda s, y: [(s * W / 2, y - s * 1.3), (s * (W / 2 - 0.5), y - s * 1.0), (s * (W / 2 - 0.9), y - s * 0.4), (s * (W / 2 - 0.9), y + s * 0.4), (s * (W / 2 - 0.5), y + s * 1.0), (s * W / 2, y + s * 1.3)]   # noqa: E731
    n = 5; out = out[:n] + out[n:2 * n] + nt(-1, 9.5) + out[2 * n:3 * n] + out[3 * n:] + nt(1, 9.5)
    plate(out, 0, 1.2, M("substrate", (0.10, 0.20, 0.10), 0, 0.45, 0.05, 6), 0.08, g)
    flat(out, pcb("cpu_top"), 1.215, g, (-W / 2, -H / 2, W / 2, H / 2)); flat(out, pcb("cpu_pads", 0.35, 0.08), -0.015, g, (-W / 2, -H / 2, W / 2, H / 2), down=True)
    ni = brushed("lid", (0.56, 0.555, 0.54), 0.34, "X", 0.035, 0.10, 0.025)
    fl = [(-19.4, -10), (-19.4, 10), (-17.6, 11.8), (-17.6, 15.6), (17.6, 15.6), (17.6, 11.8), (19.4, 10), (19.4, -10), (17.6, -11.8), (17.6, -15.6), (-17.6, -15.6), (-17.6, -11.8)]
    plate([(x * 1.012, y * 1.012) for x, y in fl], 1.2, 1.55, M("glue", (0.02, 0.02, 0.02), 0, 0.5), 0.1, g)
    plate(fl, 1.45, 2.65, ni, 0.35, g); plate(rr(32.4, 28.6, 1.3), 2.4, 4.4, ni, 0.55, g, seg=5)
    flat(rect(26.5, 26.5, -0.8, -0.2), print_mat("lid", 0.62, 0.1, (0.030, 0.031, 0.034), 0.97), 4.412, g)
    r = random.Random(4); caps = [(-5.8 + i * 1.95, -3.6 + j * 2.4, 1.3, 0.75, 0.6, 1) for i in range(7) for j in range(4) if r.random() > 0.08]
    under = grp(g, (0, 0, 0), (PI, 0, 0)); passives(caps, under)
    return g


@prop("cpu", swing=15, yaw=-14, tags="desktop processor: metal lid with laser marks, second one showing its gold contacts", cam=dict(dist=9, height=3.4, look=(0, 0, 0.6)), fit=0.9)
def cpu():
    s = stage(45, 1.72)
    cpu_model(s, (-6, -8.5, 16.2), (R(62), 0, R(-3)))
    cpu_model(s, (13, 9, 25.5), (R(-101), R(0), R(8))).rotation_euler = (R(-104), R(8), R(4))


@prop("cpu_die", swing=16, yaw=-14, tags="bare processor die, coloured circuit blocks, on its green carrier", cam=dict(dist=9, height=3.6, look=(0, 0, 0.6)), fit=0.88)
def cpu_die():
    s = stage(37.5, 2.0); g = grp(s, (0, 0, 17), (R(71), 0, 0)); W = 37.5
    out = rr(W, W, 0.8, n=4)
    plate(out, 0, 1.2, M("substrate", (0.10, 0.20, 0.10), 0, 0.45, 0.05, 6), 0.08, g); flat(out, pcb("die_base"), 1.215, g, (-W / 2, -W / 2, W / 2, W / 2))
    dw, dh = 27.0, 18.0
    plate(rr(dw + 1.7, dh + 1.7, 0.9), 1.2, 1.62, M("underfill", (0.018, 0.022, 0.030), 0, 0.22, coat=0.6), 0.40, g, seg=5)
    box(dw, dh, 0.85, (0, 0, 1.2 + 0.52), M("diewall", (0.34, 0.35, 0.40), 1, 0.16), 0.03, g)
    flat(rect(dw - 0.05, dh - 0.05), silicon("die", 1.0), 2.158, g)
    passives([(6.2 + i * 2.8 - W / 2, s_ * 13.2 + 0.0, 1.35, 0.8, 0.62, 1) for i in range(10) for s_ in (-1, 1)], g, 1.2)


# ================================================================== memory and storage
def ram_model(parent, loc=(0, 0, 0), rot=(0, 0, 0)):
    """Memory stick in the x y plane, contacts towards -y, chips up."""
    L = T.RAM; W, H = L["w"], L["h"]; g = grp(parent, loc, rot); P = lambda x, y: (x - W / 2, H / 2 - y)   # noqa: E731
    nx = 70 - W / 2; b = -H / 2
    out = [(-W / 2, b + 0.4), (-W / 2 + 0.4, b)] + [(nx - 1.1, b), (nx - 1.1, b + 3.0), (nx - 0.6, b + 3.7), (nx + 0.6, b + 3.7), (nx + 1.1, b + 3.0), (nx + 1.1, b)] + [(W / 2 - 0.4, b), (W / 2, b + 0.4)]
    for s in (1, -1):
        side = [(s * W / 2, y) for y in ()]
        c = [(s * (W / 2 - 1.3 * math.cos(a)), -1.5 + 1.3 * math.sin(a)) for a in np.linspace(-PI / 2, PI / 2, 9)]; c2 = [(s * (W / 2 - 1.3 * math.cos(a)), 9.5 + 1.3 * math.sin(a)) for a in np.linspace(-PI / 2, PI / 2, 9)]
        pts = side + c + c2 + [(s * W / 2, H / 2)]
        out += pts if s > 0 else pts[::-1]
    plate(out, -0.62, 0.62, M("fr4", (0.05, 0.055, 0.05), 0, 0.5), 0.05, g)
    m = pcb("ram"); flat(out, m, 0.632, g, (-W / 2, -H / 2, W / 2, H / 2)); flat(out, m, -0.632, g, (-W / 2, -H / 2, W / 2, H / 2), down=True)
    for x, y in L["chips"]:
        chip(*P(x, y), L["cw"], L["ch"], 1.05, "mark_ram", g, 0.63)
    px, py = P(*L["pmic"]); chip(px - 2.0, py, 5, 5, 0.8, "mark_ic", g, 0.63); box(3.4, 3.2, 1.3, (px + 4.6, py + 2.2, 1.25), M("choke", (0.09, 0.09, 0.095), 0.3, 0.5, grain=(0.2, 0.2)), 0.25, g)
    box(3.4, 3.2, 1.3, (px + 4.6, py - 2.4, 1.25), K.MATS["choke"], 0.25, g)
    caps = [(*P(x - 3.4 + i * 1.35, 19.6), 1.15, 0.62, 0.55, 1) for x, _ in L["chips"] for i in range(6)]
    caps += [(px - 6.5, py - 3 + i * 1.5, 1.2, 0.65, 0.6, 0) for i in range(5)] + [(px + 8.4, py - 3 + i * 1.5, 1.2, 0.65, 0.6, 0) for i in range(5)]
    passives(caps, g, 0.63)
    return g


@prop("ram", swing=15, yaw=-20, ground=False, tags="two memory sticks with black chips and gold contacts", cam=dict(dist=9, height=2.2, look=(0, 0, 0.3)), fit=0.94)
def ram():
    s = stage(133.35, 2.3)
    g = grp(s, (0, 0, 40), (R(76), 0, 0)); g2 = grp(g, (0, 0, 0), (0, 0, R(27)))
    ram_model(g2, (9, 21, -9), (R(2), 0, 0)); ram_model(g2, (-9, -17, 9), (R(4), 0, 0))


def ssd_model(parent, loc=(0, 0, 0), rot=(0, 0, 0)):
    L = T.SSD; W, H = L["w"], L["h"]; g = grp(parent, loc, rot); P = lambda x, y: (x - W / 2, H / 2 - y)   # noqa: E731
    yk = H / 2 - 17.1; x0 = -W / 2
    hole = [(W / 2 - 1.75 * math.cos(a), 1.75 * math.sin(a)) for a in np.linspace(-PI / 2, PI / 2, 15)]
    out = [(x0 + 0.3, -H / 2 + 0.9), (x0 + 1, -H / 2), (W / 2 - 0.3, -H / 2), (W / 2, -H / 2 + 0.3)] + hole + [(W / 2, H / 2 - 0.3), (W / 2 - 0.3, H / 2), (x0 + 1, H / 2), (x0, H / 2 - 0.9)]
    out += [(x0, yk + 0.6), (x0 + 2.9, yk + 0.6), (x0 + 3.5, yk + 0.3), (x0 + 3.5, yk - 0.3), (x0 + 2.9, yk - 0.6), (x0, yk - 0.6), (x0, -H / 2 + 0.9)]
    plate(out, -0.4, 0.4, M("fr4b", (0.03, 0.05, 0.09), 0, 0.5), 0.04, g)
    m = pcb("ssd"); flat(out, m, 0.41, g, (-W / 2, -H / 2, W / 2, H / 2)); flat(out, m, -0.41, g, (-W / 2, -H / 2, W / 2, H / 2), down=True)
    c = L["ctrl"]; box(c[2], c[3], 0.5, (*P(*c[:2]), 0.65), M("bga", (0.05, 0.10, 0.07), 0, 0.4), 0.05, g)
    x, y = P(*c[:2]); box(c[2] - 1.6, c[3] - 1.6, 0.9, (x, y, 1.2), M("ctrlcap", (0.52, 0.52, 0.51), 1, 0.40, 0.02, 4), 0.35, g); flat(rect(9.6, 9.6, x + 0.3, y), print_mat("mark_ctrl", 0.6, 0.1, (0.025, 0.025, 0.028), 0.97), 1.665, g)
    c = L["dram"]; chip(*P(*c[:2]), c[2], c[3], 1.0, "mark_dram", g, 0.4)
    for c in L["nand"]:
        chip(*P(*c[:2]), c[2], c[3], 1.35, "mark_nand", g, 0.4)
    passives([(*P(8.3, 3.0 + i * 1.6), 1.1, 0.62, 0.55, 0) for i in range(7)] + [(*P(73.2, 4 + i * 1.7), 1.1, 0.62, 0.55, 0) for i in range(5)], g, 0.41)
    x, y = P(9.6, 14.6); box(2.6, 2.6, 1.2, (x + 0.6, y - 1.8, 1.0), M("choke", (0.09, 0.09, 0.095), 0.3, 0.5, grain=(0.2, 0.2)), 0.2, g)
    return g


@prop("ssd", swing=14, yaw=-16, ground=False, tags="M.2 NVMe SSD stick, blue board, flash chips, gold edge contacts", cam=dict(dist=9, height=2.6, look=(0, 0, 0.6)), fit=0.92)
def ssd():
    s = stage(80, 2.1); g = grp(s, (0, 0, 22), (R(74), 0, 0)); g2 = grp(g, (0, 0, 0), (0, 0, R(26)))
    ssd_model(g2)


# ================================================================== hard disk
@prop("hdd", loop=True, frames=108, yaw=-24, swing=4, tags="open hard disk, mirror platter turning, arm seeking", cam=dict(dist=9, height=8.2, look=(0, 0, 0.1)), fit=0.9)
def hdd():
    s = stage(147, 2.1); W, H = 147, 101.6; px = -20.0
    card((-2.3, 7.5, 7.9), (0, 0, 0.3), 3.6, 4.4, 3.2, (0.86, 0.93, 1.0), 1.0, -24)
    cast = M("hddcast", (0.44, 0.45, 0.47), 1, 0.42, 0.08, 20, (0.6, 0.10)); mach = brushed("hddrim", (0.62, 0.63, 0.65), 0.30, "X", 0.04, 0.4, 0.03)
    a0 = math.asin(44 / 49.0)
    cav = [(px + 49 * math.cos(a), 49 * math.sin(a)) for a in np.linspace(a0, TAU - a0, 90)] + [(p[0] + 44, p[1]) for p in rr(48, 88, 6)[27:]] + [(p[0] + 44, p[1]) for p in rr(48, 88, 6)[:9]]
    plate(rr(W, H, 3.5), 0, 5, cast, 1.0, s); plate(rr(W, H, 3.5), 4.8, 23.2, cast, 0.6, s, [cav]); plate(rr(W - 0.6, H - 0.6, 3.3), 23.1, 24.4, mach, 0.35, s, [cav])
    seal = [(p[0] * 1.0, p[1]) for p in cav]
    K.tube([(px + (x - px) * 1.022 if x < px + 10 else x + 0.9, y * 1.022, 24.45) for x, y in seal], 0.45, M("seal", (0.02, 0.02, 0.022), 0, 0.6), True, s, False)
    for x, y in ((-69.5, 46.5), (69.5, 46.5), (-69.5, -46.5), (69.5, -46.5), (24, 47.8), (24, -47.8)):
        cyl(2.1, 0.2, (x, y, 24.42), m_steel(), s, 0.05); cyl(1.35, 0.25, (x, y, 24.45), m_hole(), s, 0)
    for x in (-45, 0, 45):                                     # screw holes in the side walls
        cyl(1.9, 0.3, (x, -H / 2 - 0.02, 8), m_hole(), s, 0, axis="Y")
    # platters and spindle
    rot = grp(s, (px, 0, 0))
    mir = K.mat("platter", (0.80, 0.81, 0.84), 1, 0.035); f = noise(mir, 0.05, 6, 0.7); wire(mir, remap(mir, f, 0.35, 0.75, 0.02, 0.085), bsdf(mir).inputs["Roughness"])
    for z in (12.0, 18.6):
        turn([(12.5, z - 0.6), (47.1, z - 0.6), (47.5, z - 0.3), (47.5, z + 0.3), (47.1, z + 0.6), (12.5, z + 0.6), (12.5, z - 0.6)], mir, rot, seg=180)
    turn([(16.2, 19.2), (16.2, 20.4), (15.6, 21.0), (12.0, 21.0), (11.4, 20.5), (6.2, 20.5), (5.8, 21.2), (5.2, 21.5), (0, 21.5)], brushed("clamp", (0.60, 0.60, 0.62), 0.22), rot, smooth=30)
    turn([(16.4, 19.25), (16.8, 19.25), (16.8, 19.7), (16.4, 19.7)], m_steel(), rot)
    for k in range(6):
        a = TAU * k / 6; screw(1.75, (9.0 * math.cos(a), 9.0 * math.sin(a), 20.6), M("screwdk", (0.22, 0.22, 0.24), 1, 0.3), rot)
        cyl(0.8, 0.1, (13.9 * math.cos(a + 0.52), 13.9 * math.sin(a + 0.52), 21.0), m_hole(), rot, 0)
    # arm
    piv = (37.0, 27.0); arm = grp(s, (*piv, 0)); al = M("armalu", (0.66, 0.67, 0.69), 1, 0.27, 0.06, 8)
    toward = math.atan2(-piv[1], px - piv[0])                  # direction from the pivot to the middle of the platter
    body = [(8.2 * math.cos(a), 8.2 * math.sin(a)) for a in np.linspace(R(48), R(312), 30)] + [(12, -5.8), (33, -3.1), (35, -2.0), (35, 2.0), (33, 3.1), (12, 5.8)]
    hole1 = [(11.5, -2.8), (22, -1.9), (22, 1.9), (11.5, 2.8)]; hole2 = [(24.5, -1.6), (31, -1.1), (31, 1.1), (24.5, 1.6)]
    for z in (15.4, 21.4):
        plate(body, z - 0.7, z + 0.7, al, 0.25, arm, [hole1, hole2])
        plate([(32, -1.9), (49, -0.7), (51, -0.7), (51, 0.7), (49, 0.7), (32, 1.9)], z - 0.85, z - 0.68, m_steel(), 0.04, arm)   # spring
        box(1.6, 1.3, 0.55, (50.2, 0, z - 1.2), M("slider", (0.03, 0.03, 0.035), 0.2, 0.25), 0.08, arm)
    turn([(0, 23.0), (3.2, 23.0), (3.6, 22.6), (3.6, 22.1), (7.0, 22.1), (7.6, 21.6), (7.6, 8), (0, 8)], m_steel(), arm); screw(2.3, (0, 0, 23.0), None, arm)
    plate([(-6, -5), (-23, -13), (-26, -8), (-27, 0), (-26, 8), (-23, 13), (-6, 5)], 16.4, 18.6, M("coilframe", (0.10, 0.10, 0.11), 0, 0.45), 0.3, arm, [[(-11, -3.6), (-20.5, -8), (-22, 0), (-20.5, 8), (-11, 3.6)]])
    coil = [(-10.5, -4.6), (-21.4, -9.8), (-23.4, -5), (-24, 0), (-23.4, 5), (-21.4, 9.8), (-10.5, 4.6)]
    for z in (16.9, 17.5, 18.1):
        for k in (0.94, 1.0):
            K.tube([(-16 + (x + 16) * k, y * k, z + 0.35) for x, y in coil], 0.42, m_copper(), True, arm, False)
    # magnet plate over the coil (fixed)
    mg = grp(s, (*piv, 0), (0, 0, toward)); arc = lambda r, a, b, n=20: [(r * math.cos(t), r * math.sin(t)) for t in np.linspace(a, b, n)]   # noqa: E731
    ni = M("magplate", (0.62, 0.62, 0.63), 1, 0.17, 0.05, 18)
    lo, hi = PI - 0.62, PI + 0.62
    for z0, z1 in ((9, 12.5), (20.4, 22.6)):
        plate(arc(29, lo - 0.05, hi + 0.05) + arc(15.5, hi, lo), z0, z1, ni, 0.5, mg)
    for a in (lo + 0.10, hi - 0.10):
        screw(2.0, (26.2 * math.cos(a), 26.2 * math.sin(a), 22.6), None, mg)
    # ribbon cable to the plug in the corner, air filter
    kap = M("kapton", (0.52, 0.22, 0.045), 0, 0.28, coat=0.5)
    box(17, 9, 9, (56, -34, 10), m_black(), 0.8, s); boxes([(50 + i * 1.5, -34, 14.7, 0.7, 6.5, 0.3) for i in range(9)], m_gold(), s)
    fix = [(48, -26), (40, -20), (33, -10), (34.5, 6), (36.5, 18.5)]
    q = K.smooth_profile(fix, 8); V, F = [], []
    for x, y in q:
        V += [(x, y, 11.5), (x, y, 18.5), (x + 0.15, y + 0.1, 11.5), (x + 0.15, y + 0.1, 18.5)]
    for i in range(len(q) - 1):
        a, b = 4 * i, 4 * i + 4; F += [(a, a + 1, b + 1, b), (a + 2, b + 2, b + 3, a + 3), (a + 1, a + 3, b + 3, b + 1)]
    raw(V, F, kap, s, smooth=60)
    box(13, 5, 9, (22.5, -39.2, 12), M("filter", (0.80, 0.80, 0.77), 0, 0.8), 1.2, s, (0, 0, R(-24)))
    box(7, 16, 8, (62, 22, 9), m_black(), 1.2, s)
    keys = [(0, 24), (0.06, 24), (0.17, 41), (0.24, 41), (0.32, 31), (0.40, 31), (0.50, 44), (0.56, 44), (0.70, 21), (0.76, 21), (0.86, 35), (0.92, 35), (1.0, 24)]

    def anim(u):
        spin(rot, 2, -TAU * 2 * u, R(2.6)); arm.rotation_euler[2] = toward + R(track(u, keys))
    return anim


# ================================================================== graphics card
@prop("gpu", loop=True, frames=96, yaw=25, swing=5, tags="graphics card with three fans turning", cam=dict(dist=9, height=2.6, look=(0, 0, 0.5)), fit=0.95)
def gpu():
    s = stage(292, 2.5); g = grp(s, (0, 0, 66), (PI / 2, 0, 0))          # model: x along the card, y up, z towards the viewer
    W, H = 284, 116; fx = (-92, 0, 92); fr = 43.0
    shroud = M("shroud", (0.085, 0.088, 0.098), 0.65, 0.38, 0.05, 40, (0.4, 0.14)); trim = brushed("gputrim", (0.42, 0.43, 0.46), 0.30, "X", 0.07, 0.35, 0.10)
    plate(rr(W, H, 5), -3, 0, m_dark(), 0.8, g)                          # backplate, board, cooling fins
    box(W - 8, H - 6, 1.6, (0, 0, 2.6), M("gpupcb", (0.03, 0.035, 0.04), 0, 0.4), 0.2, g)
    fins = brushed("fins", (0.55, 0.56, 0.58), 0.30, "Y", 0.06, 0.5, 0.05)
    boxes([(-W / 2 + 6 + i * 2.35, 0, 16, 0.55, H - 7, 24) for i in range(int((W - 12) / 2.35))], fins, g)
    for y in (H / 2 - 5.0, H / 2 - 13, -H / 2 + 7):
        K.tube([(-W / 2 + 8, y, 12), (W / 2 - 8, y, 12)], 3.0, m_copper(), False, g, False)
    k = 10
    out = [(-W / 2, -H / 2 + k), (-W / 2 + k, -H / 2), (-50, -H / 2), (-44, -H / 2 + 5), (44, -H / 2 + 5), (50, -H / 2), (W / 2 - k * 1.8, -H / 2), (W / 2, -H / 2 + k * 1.8),
           (W / 2, H / 2 - k), (W / 2 - k, H / 2), (52, H / 2), (46, H / 2 - 5), (-46, H / 2 - 5), (-52, H / 2), (-W / 2 + k * 1.8, H / 2), (-W / 2, H / 2 - k * 1.8)]
    plate(out, 24, 38, shroud, 2.2, g, [circle(fr + 1.6, 96, x) for x in fx], seg=4)
    # raised side panels with sharp folds, and rings round the fans
    for a, b in ((0, 1), (1, 2)):
        xm = (fx[a] + fx[b]) / 2
        for sy in (-1, 1):
            tri = [(xm - 20, sy * (H / 2 - 9)), (xm + 20, sy * (H / 2 - 9)), (xm + 5.5, sy * 27), (xm + 1.6, sy * 13), (xm - 1.6, sy * 13), (xm - 5.5, sy * 27)]
            plate(tri if sy < 0 else tri[::-1], 37.5, 40.4, trim, 0.9, g)
    for sx in (-1, 1):
        for sy in (-1, 1):
            xo, yo = sx * W / 2, sy * H / 2
            c = [(xo - sx * 3.5, yo - sy * 22), (xo - sx * 22, yo - sy * 3.5), (xo - sx * 32, yo - sy * 3.5), (xo - sx * 3.5, yo - sy * 34)]
            plate(c, 37.5, 40.2, trim, 0.8, g)
    for x in fx:
        turn([(fr + 0.6, 36.5), (fr + 0.9, 39.2), (fr + 1.7, 39.9), (fr + 2.7, 39.6), (fr + 3.1, 38.0)], M("fanlip", (0.16, 0.165, 0.18), 0.8, 0.28), g, (x, 0, 0), 128, 60)
    led = K.glow("gpuled", (0.20, 0.72, 1.0), 5.0)
    for sx in (-1, 1):
        box(20, 1.2, 0.8, (sx * 46, 0, 38.3), led, 0.3, g).hide_render = True
    # fans
    blade = M("fanblade", (0.050, 0.052, 0.058), 0, 0.34, 0.04, 20, coat=0.25); rotors = []
    for x in fx:
        rotors.append(rotor(16.0, 40.6, 11, blade, g, (x, 0, 31.0), 11, 11, True, brushed("fanbadge", (0.45, 0.46, 0.49), 0.28), chord=1.02, twist=0.30, sweep=0.42, t=1.3))
    # side: name strip on the top edge, power socket
    box(86, 1.2, 9, (-60, H / 2 - 0.2, 31), trim, 0.4, g); K.text("GRAPHICS", 7.6, 0.5, led, (-60, H / 2 + 0.55, 31), (-PI / 2, 0, 0), g, "black")
    box(20, 7, 11, (78, H / 2 + 0.6, 10), m_black(), 0.6, g); boxes([(70.8 + 4.8 * i, H / 2 + 4.1, 7.6 + 4.8 * j, 3.2, 0.4, 3.2) for i in range(4) for j in range(2)], m_hole(), g)
    # bracket with display sockets on the left end
    st = M("bracket", (0.62, 0.62, 0.63), 1, 0.30, 0.08, 20)
    vents = [rr(3.2, 16, 1.5, 27.5, -34 + i * 5.4, 4) for i in range(0)]
    br = plate(rr(40, 118, 1.5, 17, 0), -0.6, 0.6, st, 0.3, g, vents); br.rotation_euler = (0, -PI / 2, 0); br.location = (-W / 2 - 2.6, 0, 0)
    box(14, 1.2, 40, (-W / 2 - 8.5, 59, 17), st, 0.4, g)
    for i, y in enumerate((-42, -20, 2, 24)):
        box(3, 17, 6.5, (-W / 2 - 2.8, y, 6.5), m_black(), 0.4, g); box(0.6, 13.5, 3.2, (-W / 2 - 4.2, y, 6.5), m_hole(), 0.2, g)
    boxes([(-W / 2 - 3.3, -48 + i * 5.2, 26, 0.3, 3.0, 13) for i in range(19)], m_hole(), g)
    # board edge with gold contacts under the card
    e = -H / 2 - 3.6; edge = [(-88, -52), (-88, e - 4), (-77.5, e - 4), (-77.5, -56), (-75.5, -56), (-75.5, e - 4), (-3, e - 4), (-3, -52)]
    plate(edge, 1.8, 3.4, M("gpupcb", (0.03, 0.035, 0.04), 0, 0.4), 0.1, g)
    boxes([(x, e - 0.4, 3.42, 0.72, 6.4, 0.1) for x in [-87 + i * 1.0 for i in range(10)] + [-74.6 + i * 1.0 for i in range(72)]], m_gold(), g)

    def anim(u):
        for i, r in enumerate(rotors):
            spin(r, 2, -TAU * 2 * u + i * 0.2, R(3.4))
    return anim


# ================================================================== motherboard
def finned(w, h, z0, z1, n, m, parent, loc=(0, 0, 0), along="Y", trim=None):
    """Extruded aluminium heatsink block with grooves."""
    g = grp(parent, loc); mid = z0 + (z1 - z0) * 0.35
    box(w, h, mid - z0, (0, 0, (z0 + mid) / 2), m, 0.5, g); L = w if along == "Y" else h; p = L / n
    boxes([(-L / 2 + p * (i + 0.5), 0, (mid + z1) / 2, p * 0.58, h, z1 - mid + 0.4) if along == "Y" else (0, -L / 2 + p * (i + 0.5), (mid + z1) / 2, w, p * 0.58, z1 - mid + 0.4) for i in range(n)], m, g, 0.35)
    return g


def polycap(r, h, m_mark, parent):
    """Solid capacitor: aluminium can with a coloured mark on its top."""
    g = grp(parent)
    turn([(0, 0), (r, 0), (r, 0.8), (r * 0.94, 1.0), (r * 0.94, 1.3), (r, 1.6), (r, h - 0.6), (r * 0.94, h - 0.12), (r * 0.86, h), (0, h - 0.05)], M("cancan", (0.68, 0.69, 0.71), 1, 0.24, 0.05, 10), g, seg=40, smooth=50)
    pts = [(r * 0.84 * math.cos(a), r * 0.84 * math.sin(a)) for a in np.linspace(R(200), R(340), 16)]; flat(pts, m_mark, h + 0.02, g)
    return g


def clones(g, places, parent=None):
    """More of a whole group (shared meshes)."""
    for p in places:
        n = grp(parent or g.parent, p[:3], (0, 0, p[3] if len(p) > 3 else 0))
        for o in g.children:
            q = o.copy(); K.link(q, n)


@prop("board", swing=15, yaw=20, tags="desktop motherboard: socket, memory slots, card slots, heatsinks, capacitors", cam=dict(dist=9, height=3.0, look=(0, 0, 0.8)), fit=0.93)
def board():
    L = T.BOARD; W, H = L["w"], L["h"]; s = stage(H, 2.3); g = grp(s, (0, 0, 140), (R(68), 0, 0)); rnd = random.Random(7)
    P = lambda x, y: (x - W / 2, H / 2 - y)   # noqa: E731
    plate(rr(W, H, 2.5), -1.6, 0, M("fr4", (0.05, 0.055, 0.05), 0, 0.5), 0.1, g); flat(rr(W, H, 2.5), pcb("board", 0.35, 0.10, 1.25), 0.02, g, (-W / 2, -H / 2, W / 2, H / 2))
    blk, dk, st = m_black(), m_dark(), m_steel(); trim = brushed("mbtrim", (0.50, 0.51, 0.54), 0.30, "X", 0.07, 0.4, 0.08); busy = []
    armor = M("armor", (0.075, 0.078, 0.088), 0.75, 0.36, 0.05, 40, (0.4, 0.12)); hole = m_hole(); gold = m_gold()

    def taken(x, y, w, h):
        busy.append((x - w / 2 - 1.2, y - h / 2 - 1.2, x + w / 2 + 1.2, y + h / 2 + 1.2))

    # processor socket: frame, load plate, gold pins, lever
    sx, sy = L["socket"]; x, y = P(sx, sy); taken(sx, sy, 68, 74); q = grp(g, (x, y, 0))
    plate(rr(62, 66, 2), 0, 3.4, blk, 0.5, q, [rr(41, 41, 1)]); flat(rect(41, 41), pcb("cpu_pads", 0.35, 0.08), 1.6, q)
    plate(rr(58, 60, 5), 3.2, 5.0, M("loadplate", (0.60, 0.60, 0.60), 1, 0.27, 0.07, 16), 0.5, q, [rr(39.5, 41, 3)])
    boxes([(sx_ * 24, sy_ * 22.5, 5.2, 7, 5, 1.4) for sx_ in (-1, 1) for sy_ in (-1, 1)], st, q, 0.5)
    K.tube([(33.5, 28, 5), (33.5, -30, 5), (32.6, -33.6, 5), (28, -34.5, 5)], 1.1, m_nickel(), False, q); box(7, 12, 5, (31.5, 29, 3), st, 0.8, q)
    for a, b in ((-37.5, -37.5), (37.5, -37.5), (-37.5, 37.5), (37.5, 37.5)):
        cyl(3.4, 0.5, (a, b, 0.2), m_tin(), q); cyl(2.0, 0.6, (a, b, 0.25), hole, q, 0)
    # memory slots
    grey = M("slotgrey", (0.22, 0.225, 0.235), 0, 0.42, 0.05, 20)
    for i, dx in enumerate(L["dimm"]):
        x, y = P(dx, 82); taken(dx, 82, 8, 148); m = blk if i % 2 == 0 else grey
        boxes([(x - 2.4, y, 4.5, 2.2, 140, 9), (x + 2.4, y, 4.5, 2.2, 140, 9), (x, y, 1.6, 6.5, 140, 3), (x, y - 8, 4, 5, 2.4, 7.6)], m, g, 0.35)
        boxes([(x + s_ * 1.15, y - 66 + j * 1.7, 5.6, 0.25, 0.8, 4.6) for j in range(78) for s_ in (-1, 1) if j not in (33, 34)], gold, g)
        for e in (-1, 1):
            box(6.6, 7, 15, (x, y + e * 72.5, 7.5), m, 1.0, g); box(4.6, 5.5, 4.5, (x, y + e * 74.5, 16.0), M("latch", (0.55, 0.56, 0.58), 0, 0.4), 1.0, g)
    # card slots
    for i, (px, py, ln) in enumerate(L["pcie"]):
        x, y = P(px + ln / 2, py); taken(px + ln / 2 + 3, py, ln + 14, 10)
        boxes([(x, y - 2.6, 5.5, ln, 2.2, 11), (x, y + 2.6, 5.5, ln, 2.2, 11), (x, y, 2, ln, 7.4, 4), (x - ln / 2 + 12.5 if ln > 30 else x - 1, y, 5, 2.0, 6, 9.6)], blk, g, 0.35)
        boxes([(x - ln / 2 + 1.6 + k * 1.05, y + s_ * 1.4, 6.5, 0.6, 0.25, 6.5) for k in range(int((ln - 3) / 1.05)) for s_ in (-1, 1)], gold, g)
        if ln > 30:
            box(9, 6, 12, (x + ln / 2 + 5.5, y, 6), blk, 1.0, g); box(7, 9, 2.4, (x + ln / 2 + 9.0, y, 11.4), grey, 0.8, g, (0, R(18), 0))
        if i in (0, 2):
            boxes([(x, y - 4.1, 6.2, ln + 1.5, 0.7, 12.2), (x, y + 4.1, 6.2, ln + 1.5, 0.7, 12.2)], m_nickel(), g, 0.2)
    # heatsinks over the power stages, cover over the rear sockets
    x, y = P(47, 76); taken(47, 76, 24, 112); finned(23, 110, 1.5, 27, 13, armor, g, (x, y, 0), "X"); box(8, 111, 1.6, (x - 3, y, 27.6), trim, 0.5, g)
    x, y = P(104, 14.5); taken(104, 14.5, 90, 20); finned(88, 19, 1.5, 27, 13, armor, g, (x, y, 0), "Y"); box(89, 6, 1.6, (x, y + 2, 27.6), trim, 0.5, g)
    x, y = P(15, 88); taken(14, 88, 36, 164)
    io = plate([(-14, -78), (12, -78), (16, -70), (16, 40), (10, 52), (10, 78), (-14, 78)], 1, 36, armor, 2.0, g, loc=(x, y, 0)); io.name = "io"
    plate([(-9, -66), (4, -66), (10, -56), (10, 30), (4, 42), (-9, 42)], 35.4, 37.2, trim, 0.7, g, loc=(x, y, 0))
    K.text("PRO SERIES", 9, 0.5, M("ink", (0.05, 0.05, 0.055), 0.3, 0.45), (x + 0.5, y - 12, 37.35), (0, 0, PI / 2), g, "black")
    xl = -W / 2 - 2.2
    for i, (yy, hh, kind) in enumerate(((20, 14, "usb"), (38, 14, "usb"), (56, 15, "hdmi"), (75, 14, "usb"), (94, 16, "lan"), (113, 14, "usb"), (134, 18, "audio"))):
        y = P(0, yy)[1]; box(6, hh, 30, (xl + 1.4, y, 17), m_nickel() if kind != "audio" else blk, 0.5, g)
        if kind == "audio":
            for j, c in enumerate(((0.10, 0.55, 0.20), (0.75, 0.25, 0.35), (0.10, 0.35, 0.70))):
                K.torus(3.0, 0.9, (xl - 1.8, y, 8 + j * 9), K.plastic(f"jack{j}", c), "X", g, 32); cyl(2.2, 0.4, (xl - 1.75, y, 8 + j * 9), hole, g, 0, 24, "X")
        else:
            n = {"usb": 2, "hdmi": 2, "lan": 1}[kind]
            for j in range(n):
                z = 9.5 + j * 14 if n == 2 else 17; hz = 5.4 if n == 2 else 15
                box(0.5, hh - 3, hz, (xl - 1.75, y, z), hole, 0.2, g)
                if kind == "usb":
                    box(0.8, hh - 5.5, 1.9, (xl - 1.9, y, z + 0.9), K.plastic("usbblue", (0.03, 0.18, 0.62)), 0.2, g)
    # coils, power chips, capacitors round the socket
    ch = M("choke", (0.09, 0.09, 0.095), 0.3, 0.5, grain=(0.2, 0.2)); ck = box(9.4, 9.4, 8, (0, 0, 4), ch, 1.2, g); pos = []
    for i in range(8):
        pos.append((*P(66, 33 + i * 11.4), 4))
    for i in range(7):
        pos.append((*P(76 + i * 11.4, 31.5), 4))
    many(ck, pos); taken(66, 73, 11, 96); taken(110, 31.5, 84, 11)
    cap = polycap(3.1, 8.5, K.plastic("capmark", (0.10, 0.11, 0.42)), g); cap.location = (*P(76, 47), 0)
    clones(cap, [(*P(76, 47 + i * 8.0), 0) for i in range(1, 9)] + [(*P(148, 44 + i * 8.0), 0) for i in range(8)] + [(*P(88 + i * 8.0, 120.5), 0) for i in range(7)]); taken(76, 80, 7, 76); taken(149, 74, 8, 72); taken(112, 120.5, 58, 7)
    # chipset plate and drive cover
    cx, cy = L["chipset"]; x, y = P(cx, cy); taken(cx, cy, 58, 58)
    plate([(-26, -26), (18, -26), (26, -18), (26, 26), (-18, 26), (-26, 18)], 1, 9, armor, 1.2, g, loc=(x, y, 0))
    for i in range(4):
        plate([(-24 + i * 9, -24), (-20.5 + i * 9, -24), (1.5 + i * 9, 24), (-2 + i * 9, 24)] if i < 3 else [(6, -24), (17, -24), (24, -17), (24, 17)], 8.6, 9.9, trim, 0.4, g, loc=(x, y, 0))
    x, y = P(96, 220); taken(96, 220, 92, 24); finned(90, 23, 1, 8, 8, armor, g, (x, y, 0), "X"); box(20, 23.4, 1.2, (x + 30, y, 8.4), trim, 0.4, g)
    for e in (-1, 1):
        screw(2.2, (x + e * 41, y, 8.2), None, g, torx=False)
    # battery, BIOS chip, sound corner
    bx, by = L["battery"]; x, y = P(bx, by); taken(bx, by, 24, 24)
    turn([(11.4, 0), (11.4, 4), (10.4, 4), (10.4, 1), (0, 1)], blk, g, (x, y, 0)); turn([(0, 4.6), (8.6, 4.6), (8.9, 4.3), (9.9, 4.2), (10, 3.8), (10, 1)], m_nickel(), g, (x, y, 0), 96, 40)
    K.text("CR2032", 2.6, 0.05, M("engr", (0.16, 0.16, 0.17), 1, 0.5), (x, y, 4.62), (0, 0, 0), g); K.text("+  3V", 2.4, 0.05, K.MATS["engr"], (x, y - 4, 4.62), (0, 0, 0), g); box(4, 7, 1, (x, y + 9.4, 4.9), st, 0.3, g)
    qx, qy = L["bios"]; taken(qx, qy, 12, 9); chip(*P(qx, qy), 5.5, 5.5, 1.7, "mark_bios", g, 0.1, 4)
    ax, ay = L["audio"]; taken(ax, ay, 10, 10); chip(*P(ax, ay), 8, 8, 1.2, "mark_ic", g, 0, 12)
    ac = polycap(3.0, 7.5, K.plastic("capgold", (0.62, 0.42, 0.10)), g); ac.location = (*P(9, 226), 0)
    clones(ac, [(*P(9 + (i % 3) * 9, 226 + (i // 3) * 34 + (i % 2) * 3), 0) for i in range(1, 6)] + [(*P(9 + i * 9, 278), 0) for i in range(3)]); taken(18, 228, 28, 10); taken(18, 262, 28, 12); taken(18, 278, 28, 8)
    # power sockets
    for px, py, nx, ny in ((232, 128, 2, 12), (28, 6.5, 4, 2)):
        x, y = P(px, py); taken(px, py, nx * 4.2 + 4, ny * 4.2 + 4); plate(rr(nx * 4.2 + 1.6, ny * 4.2 + 1.6, 0.5), 0, 12, blk, 0.4, g, [rr(3.3, 3.3, 0.6, (i - (nx - 1) / 2) * 4.2, (j - (ny - 1) / 2) * 4.2, 3) for i in range(nx) for j in range(ny)], (x, y, 0))
        boxes([(x + (i - (nx - 1) / 2) * 4.2, y + (j - (ny - 1) / 2) * 4.2, 5, 1.0, 1.0, 8) for i in range(nx) for j in range(ny)], m_tin(), g)
        box(3 if nx == 2 else 10, 10 if nx == 2 else 3, 9, (x + (6.2 if nx == 2 else 0), y + (0 if nx == 2 else -5.6), 5), blk, 0.5, g)
    # drive sockets on the right edge, pin headers along the bottom
    for i in range(3):
        x, y = P(236, 196 + i * 17); taken(236, 196 + i * 17, 18, 16); box(16, 14.5, 12, (x, y, 6), blk, 0.7, g); boxes([(x + 8.1, y, 3.2, 0.4, 11, 3), (x + 8.1, y, 8.8, 0.4, 11, 3)], hole, g)
    pins, base = [], []
    for k, (px, n) in enumerate(((52, 5), (74, 5), (98, 10), (134, 5), (182, 5), (206, 10))):
        x, y = P(px, 298); w = n * 2.54; base.append((x + w / 2, y, 1.3, w + 0.6, 5.4, 2.6)); taken(px + w / 2, 298, w + 2, 7)
        pins += [(x + 1.27 + i * 2.54, y + s_ * 1.27, 4.4, 0.64, 0.64, 8.8) for i in range(n) for s_ in (-1, 1)]
    boxes(base, blk, g, 0.2); boxes(pins, gold, g)
    for px, py in ((160, 6), (232, 60), (232, 84), (150, 160)):
        x, y = P(px, py); taken(px, py, 11, 7); box(10.2, 1.0, 7, (x, y + 2.4, 3.5), grey, 0.3, g); box(10.2, 5.6, 2.6, (x, y, 1.3), grey, 0.3, g); boxes([(x - 3.8 + 2.54 * i, y, 5.6, 0.64, 0.64, 7) for i in range(4)], m_tin(), g)
    # small parts wherever there is room
    caps, res, ics = [], [], []
    for x0, y0, x1, y1 in [(px - 4.5, py - 4.5, px + 4.5, py + 4.5) for px in (6, 163, 237) for py in (8, 163, 287)]:
        busy.append((x0, y0, x1, y1))

    def put(w, h, tries=40):
        for _ in range(tries):
            px, py = rnd.uniform(34, W - 6), rnd.uniform(6, H - 8)
            if all(px + w / 2 < a or px - w / 2 > c or py + h / 2 < b or py - h / 2 > d for a, b, c, d in busy):
                busy.append((px - w / 2 - 0.7, py - h / 2 - 0.7, px + w / 2 + 0.7, py + h / 2 + 0.7)); return P(px, py)
        return None
    for w, h, n in ((9, 9, 4), (6, 6, 9), (5, 4, 16), (3.4, 3.2, 22)):
        for _ in range(n):
            p = put(w + 2, h + 1)
            if p:
                chip(*p, w, h, 1.2, None, g, 0, max(3, int(h / 1.2)))
    for lst, n in ((caps, 260), (res, 170)):
        for _ in range(n):
            up = rnd.random() < 0.5; l_, w = (2.4, 1.4) if rnd.random() < 0.35 else (1.7, 0.95); p = put(*((w, l_) if up else (l_, w)), 12)
            if p:
                lst.append((*p, l_, w, 1.0 if lst is caps else 0.55, up))
    passives(caps, g); passives(res, g, 0, "res")


# ================================================================== power supply
@prop("psu", loop=True, frames=96, yaw=-34, swing=4, tags="computer power supply, fan turning, bundle of cables with plugs", cam=dict(dist=9, height=3.6, look=(0, 0, 0.6)), fit=0.94)
def psu():
    s = stage(150, 1.55); W, HH, DP = 150, 140, 86
    case = M("psucase", (0.070, 0.072, 0.080), 0.5, 0.44, 0.06, 60, (0.5, 0.25)); blk = m_black(); st = m_nickel()
    # x: left = mains socket, right = cables; -y: the side with the fan
    front = grp(s, (0, -DP / 2, HH / 2), (PI / 2, 0, 0)); fr = 62.0
    plate(rr(W, HH, 2.0), -2.0, 0, case, 0.6, front, [circle(fr, 128)], seg=3)
    boxes([(0, 0, 1, W, DP - 0.4, 2), (0, 0, HH - 1, W, DP - 0.4, 2), (0, DP / 2 - 1, HH / 2, W, 2, HH), (W / 2 - 1, 0, HH / 2, 2, DP - 0.4, HH), (-W / 2 + 1, 0, HH / 2, 2, DP - 0.4, HH)], case, s, 0.6)
    box(W - 8, 1, HH - 8, (0, -DP / 2 + 34, HH / 2), M("inside", (0.012, 0.012, 0.014), 0, 0.6), 0, s)
    # parts dimly seen behind the blades
    boxes([(-30, -DP / 2 + 31, 40, 34, 4, 26), (22, -DP / 2 + 31, 96, 44, 4, 14), (30, -DP / 2 + 31, 44, 18, 4, 44)], m_alu(), s, 0.5)
    ro = rotor(21, 57.5, 9, M("psublade", (0.050, 0.052, 0.058), 0, 0.36, 0.04, 20, coat=0.2), front, (0, 0, -15), 15, 14, False, M("fansticker", (0.30, 0.31, 0.34), 0.7, 0.35), chord=0.92, twist=0.35, sweep=0.35)
    turn([(fr - 1.0, -26), (fr - 1.0, -2.2), (fr + 2, -2.2)], blk, front, seg=96)
    # wire grille
    gw = m_nickel(); zg = 2.4
    for i in range(8):
        K.torus(13 + i * 7.2, 0.85, (0, 0, zg), gw, "Z", front, 96)
    for a in (45, 135, 225, 315):
        ca, sa = math.cos(R(a)), math.sin(R(a)); K.tube([(13 * ca, 13 * sa, zg - 1.4), (63.4 * ca, 63.4 * sa, zg - 1.4), (74 * ca * 0.985, 74 * sa * 0.985, 0.8)], 1.15, gw, False, front, False); screw(3.2, (73.5 * ca, 73.5 * sa, 1.0), None, front, torx=False)
    turn([(0, zg + 1.2), (11.0, zg + 1.2), (12.4, zg + 0.6), (12.6, zg - 0.6), (0, zg - 0.6)], brushed("psubadge", (0.40, 0.41, 0.44), 0.28), front)
    # mains side: honeycomb air holes, socket, switch
    lf = grp(s, (-W / 2, 0, HH / 2), (0, -PI / 2, 0))             # x' = up, y' = depth
    hexs = []
    for i in range(24):
        for j in range(15):
            u, v = -62 + i * 5.6, -36.5 + j * 5.0 + (2.5 if i % 2 else 0)
            if abs(v) < 38.5 and not (u < -5 and v > -14) and u < 64:
                hexs.append([(u + 2.6 * math.cos(TAU * k / 6), v + 2.6 * math.sin(TAU * k / 6), 0.06) for k in range(6)])
    V = [p for h in hexs for p in h]; raw(V, [[6 * i + k for k in range(6)] for i in range(len(hexs))], m_hole(), lf)
    plate(rr(28, 48, 3, -46, 14), 0, 1.6, blk, 0.5, lf); plate(rr(21, 28, 4, -46, 7), 1.5, 2.6, blk, 0.5, lf, [rr(17, 24, 4, -46, 7)]); flat(rr(17, 24, 4, -46, 7), m_hole(), 1.7, lf)
    boxes([(-43 if k == 0 else -48.5, 7 + (0 if k == 0 else (k * 2 - 3) * 6), 2.2, 5, 1.6, 3) for k in range(3)], m_tin(), lf, 0.2)
    plate(rr(13, 10, 1, -18, 14), 0, 1.4, blk, 0.4, lf); box(10, 7.4, 3, (-18, 14, 1.6), M("rocker", (0.35, 0.02, 0.02), 0, 0.3, coat=0.4), 0.8, lf, (0, R(9), 0))
    # label on top
    flat(rect(118, 62, 0, 4), print_mat("psu_label", 0.35, 0, coat=0.3), HH + 0.1, s)
    # cables from the right side, tied, running to the front with plugs
    cols = {"y": (0.80, 0.56, 0.03), "r": (0.55, 0.02, 0.02), "k": (0.020, 0.020, 0.022), "o": (0.75, 0.20, 0.02), "b": (0.03, 0.10, 0.45), "g": (0.03, 0.30, 0.08)}
    rnd = random.Random(3); K.torus(15, 2.2, (W / 2 + 0.4, 10, 62), blk, "X", s, 48)

    def loom(path, wires, spread, rend=None):
        """Bundle: every wire keeps its own place around the path and wanders a little."""
        path = K.smooth_profile(path, 7); n = len(path)
        for i, c in enumerate(wires):
            a = i * 2.4; r = spread * math.sqrt((i + 0.6) / len(wires)); ph = rnd.random() * 6; pts = []
            for k, p in enumerate(path):
                e = min(1, k / (n * 0.25)) * (1 if rend is None else 1); w = 0.8 * math.sin(k * 0.45 + ph) * e; q = (r * math.cos(a) + w, r * math.sin(a) - w * 0.6)
                t = np.subtract(path[min(n - 1, k + 1)], path[max(0, k - 1)]); t = t / np.linalg.norm(t); sd = np.cross(t, (0, 0, 1)); sd = sd / max(1e-6, np.linalg.norm(sd)); up = np.cross(sd, t)
                c0 = np.array(p) + sd * q[0] + up * q[1]
                if rend and k > n - 6:                             # the last bit fans out into the rows of the plug
                    f = (k - (n - 6)) / 5; c0 = c0 * (1 - f) + (np.array(p) + sd * rend[i][0] + up * rend[i][1]) * f
                pts.append(tuple(c0))
            K.tube(pts, 1.15, K.plastic("w" + c, cols[c], 0.42), parent=s, res=3)
        return path

    def plug(p, d, nx, ny, m):
        """Square power plug at p looking along d (on the floor)."""
        q = grp(s, p, (0, 0, math.atan2(d[1], d[0]))); a, b = ny * 4.4 + 1, nx * 4.4 + 1
        box(16, b, a, (8, 0, 0), m, 0.6, q); boxes([(16.1, (i - (nx - 1) / 2) * 4.4, (j - (ny - 1) / 2) * 4.4, 0.4, 3.0, 3.0) for i in range(nx) for j in range(ny)], m_hole(), q); box(11, 7, 1.6, (6, 0, a / 2 + 1.6), m, 0.5, q)
    x0 = W / 2 - 4; grid = lambda nx, ny: [((i - (nx - 1) / 2) * 4.4, (j - (ny - 1) / 2) * 4.4) for i in range(nx) for j in range(ny)]   # noqa: E731
    pm = M("plugblk", (0.035, 0.036, 0.040), 0, 0.36, 0.05, 10)
    loom([(x0, 10, 66), (98, 6, 66), (120, -6, 44), (124, -30, 14), (112, -62, 7), (88, -84, 6.5), (60, -92, 6.5)], list("yyrkkorkykbkgkykrrkokkyk"[:24]), 10, grid(12, 2)); plug((60, -92, 6.5), (-1, -0.28), 12, 2, pm)
    loom([(x0, 14, 58), (100, 18, 56), (132, 14, 34), (146, -8, 9), (146, -40, 6), (134, -72, 6)], list("ykykykyk"), 6, grid(4, 2)); plug((134, -72, 6), (-0.35, -1), 4, 2, pm)
    loom([(x0, 6, 70), (104, 14, 74), (138, 24, 52), (164, 18, 14), (170, -6, 5), (166, -34, 5)], list("rkkyo"), 4, grid(5, 1)); plug((166, -34, 5), (-0.1, -1), 5, 1, pm)
    K.torus(11.5, 1.2, (101, 5, 63), blk, None, s, 40, (0, R(60), 0))

    def anim(u):
        spin(ro, 2, -TAU * 2 * u, R(3.6))
    return anim


# ================================================================== processor cooler
@prop("cooler", loop=True, frames=96, yaw=-32, swing=5, tags="tower processor cooler, copper heat pipes, fan turning", cam=dict(dist=9, height=2.6, look=(0, 0, 0.95)), fit=0.93)
def cooler():
    s = stage(158, 2.0); al = brushed("finalu", (0.62, 0.63, 0.65), 0.26, "X", 0.07, 0.5, 0.05); cu = m_copper(); W, DP = 126, 50
    def outline(k=1.0):
        pts = [(-W / 2 + 4, -DP / 2), (-46, -DP / 2), (-40, -DP / 2 + 3), (40, -DP / 2 + 3), (46, -DP / 2), (W / 2 - 4, -DP / 2), (W / 2, -DP / 2 + 5), (W / 2, -8), (W / 2 - 4, -4), (W / 2 - 4, 4), (W / 2, 8), (W / 2, DP / 2 - 5), (W / 2 - 4, DP / 2)]
        return pts + [(46, DP / 2), (40, DP / 2 - 3), (-40, DP / 2 - 3), (-46, DP / 2), (-W / 2 + 4, DP / 2), (-W / 2, DP / 2 - 5), (-W / 2, 8), (-W / 2 + 4, 4), (-W / 2 + 4, -4), (-W / 2, -8), (-W / 2, -DP / 2 + 5)]
    fin = plate(outline(), -0.30, 0.30, al, 0.08, s, seg=1); n = 46; z0, z1 = 46, 150
    many(fin, [(0, 0, z0 + (z1 - z0) * i / (n - 1)) for i in range(n)])
    boxes([(sx * (W / 2 - 1.2), sy * 16, (z0 + z1) / 2, 0.7, 7, z1 - z0) for sx in (-1, 1) for sy in (-1, 1)], al, s)
    top = brushed("topplate", (0.085, 0.088, 0.098), 0.32, "X", 0.06, 0.5, 0.05); plate(outline(), z1 + 0.6, z1 + 2.8, top, 0.6, s)
    K.text("AIR 6", 13, 0.3, M("etch", (0.55, 0.56, 0.58), 1, 0.3), (0, 0, z1 + 2.9), (0, 0, 0), s, "black")
    # copper base with six pipes going up through the fins
    box(46, 42, 9, (0, 0, 7), m_nickel(), 1.0, s); box(40, 40, 2.4, (0, 0, 1.6), cu, 0.4, s); boxes([(-17 + i * 4.9, 0, 15, 2.6, 40, 9) for i in range(8)], al, s, 0.3); box(44, 40, 5, (0, 0, 11), al, 0.6, s)
    for i in range(6):
        y = -16 + i * 6.4; e = 22 + (i % 2) * 24 + 4; yy = -13 + (i // 2) * 13
        for sx in (-1, 1):
            K.tube([(0, y, 8.6), (sx * 18, y, 8.6), (sx * (e - 6), y * 0.7 + yy * 0.3, 14), (sx * e, yy, 30), (sx * e, yy, 60), (sx * e, yy, z1 + 5)], 3.0, cu, parent=s)
            turn([(3.0, 0), (3.0, 1.2), (2.4, 3.2), (1.2, 4.6), (0, 5.0)], cu, s, (sx * e, yy, z1 + 4.8), 24, 60)
    boxes([(0, sy * 26, 12, 96, 9, 2.2) for sy in (-1, 1)], m_steel(), s, 0.5)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cyl(3.6, 14, (sx * 42, sy * 26, 14), m_steel(), s, 0.6, 24)
    # fan in its frame, held by wire clips
    f = grp(s, (0, -DP / 2 - 13.5, (z0 + z1) / 2 + 1), (PI / 2, 0, 0)); fb = M("fanframe", (0.045, 0.047, 0.052), 0, 0.40, 0.05, 30, (0.5, 0.08)); S = 120
    corner = [circle(2.3, 20, sx * 52.5, sy * 52.5) for sx in (-1, 1) for sy in (-1, 1)]
    for a, b in ((8, 12.5), (-12.5, -8)):
        plate(rr(S, S, 7), a, b, fb, 0.8, f, [circle(57.6, 96)] + corner)
    turn([(57.6, 12.3), (57.6, -12.3), (59.4, -12.3), (59.4, 12.3), (57.6, 12.3)], fb, f, seg=96)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cyl(4.4, 17, (sx * 52.5, sy * 52.5, 0), fb, f, 0.3, 24)
            box(9, 9, 1.8, (sx * 53.5, sy * 53.5, 12.4), M("pad", (0.36, 0.37, 0.39), 0, 0.6), 0.8, f)
    ro = rotor(20.5, 55.4, 9, M("coolblade", (0.135, 0.14, 0.15), 0, 0.32, 0.04, 20, coat=0.3), f, (0, 0, 1), 19, 18, False, brushed("coolbadge", (0.55, 0.56, 0.58), 0.26), chord=0.98, twist=0.38, sweep=0.38, t=1.8)
    for a in (40, 130, 220, 310):
        ca, sa = math.cos(R(a)), math.sin(R(a)); K.tube([(12 * ca, 12 * sa, -10.5), (58 * ca, 58 * sa, -10.5)], 1.8, fb, False, f, False)
    for sx in (-1, 1):
        K.tube([(sx * 52.5, 60, 13.5), (sx * 60.6, 56, 13.5), (sx * 61.2, 40, 6), (sx * 62.4, 20, -24), (sx * 62.4, -20, -24), (sx * 61.2, -40, 6), (sx * 60.6, -56, 13.5), (sx * 52.5, -60, 13.5)], 0.9, m_steel(), parent=f)
    K.tube([(50, -58, -8), (66, -66, -4), (72, -80, 0), (62, -95, 6), (40, -99.0, 10), (14, -98.5, 14)], 1.7, M("sleeve", (0.03, 0.03, 0.033), 0, 0.6, grain=(0.6, 0.6)), parent=f); box(10, 5, 9, (9, -96.5, 14), fb, 0.6, f)

    def anim(u):
        spin(ro, 2, -TAU * 2 * u, R(3.6))
    return anim


# ================================================================== server rack
def blinkers(n, rgb, power, seed, on=0.6, steps=24):
    """n lamp materials that flicker like network and disk lights; set(u) puts them at a moment of the clip (seamless)."""
    mats = [K.mat(f"blink{seed}_{i}", (0.01, 0.01, 0.01), 0, 0.4, emis=rgb, power=power) for i in range(n)]
    r = np.random.default_rng(seed); seq = r.random((n, steps)) < on

    def at(u):
        k = int(u * steps + 1e-6) % steps
        for i, m in enumerate(mats):
            bsdf(m).inputs["Emission Strength"].default_value = power if seq[i, k] else power * 0.03
    return mats, at


@prop("server", loop=True, frames=96, yaw=-20, swing=6, tags="server rack full of servers, lights blinking", cam=dict(dist=9, height=2.3, look=(0, 0, 1.0)), fit=0.92)
def server():
    s = stage(1010, 2.0); W, DP, HH = 600, 620, 1010; case = M("rack", (0.050, 0.052, 0.060), 0.6, 0.42, 0.06, 200, (3, 0.12)); blk = M("rackblk", (0.022, 0.023, 0.026), 0, 0.45, 0.05, 80)
    rnd = random.Random(5); y0 = -DP / 2
    boxes([(sx * (W / 2 - 22), y0 + 22, HH / 2, 44, 44, HH) for sx in (-1, 1)] + [(sx * (W / 2 - 22), DP / 2 - 22, HH / 2, 44, 44, HH) for sx in (-1, 1)], case, s, 3)
    boxes([(0, 0, HH - 18, W, DP, 36), (0, 0, 30, W, DP, 36)], case, s, 3); boxes([(sx * (W / 2 - 5), 0, HH / 2, 6, DP - 60, HH - 60) for sx in (-1, 1)] + [(0, DP / 2 - 6, HH / 2, W - 60, 6, HH - 60)], blk, s, 1)
    # air holes in the side walls
    slots = [(sx * (W / 2 - 1.6), -DP / 2 + 90 + i * 22, 130 + j * 128, 1.4, 11, 100) for sx in (-1, 1) for i in range(21) for j in range(6)]; boxes(slots, m_hole(), s)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cyl(20, 14, (sx * 250, sy * 260, 5), blk, s, 3)
    rail = M("rail", (0.40, 0.41, 0.43), 1, 0.35, 0.06, 60); U = 44.45; zb = 56; units = 20; fy = y0 + 34; w = 482
    boxes([(sx * (w / 2 - 8), fy + 2, zb + units * U / 2, 20, 3, units * U) for sx in (-1, 1)], rail, s, 0.4)
    boxes([(sx * (w / 2 - 8), fy + 0.4, zb + U * (k + q), 7, 0.6, 7) for sx in (-1, 1) for k in range(units) for q in (0.18, 0.5, 0.82)], m_hole(), s)
    boxes([(0, fy + 60, zb + units * U / 2, w - 20, 4, units * U)], m_hole(), s)
    gm, ga = blinkers(6, (0.06, 1.0, 0.20), 12, 1, 0.62); bm_, ba = blinkers(4, (0.05, 0.36, 1.0), 13, 2, 0.75); am, aa = blinkers(2, (1.0, 0.45, 0.05), 8, 3, 0.35)
    face = brushed("srvface", (0.30, 0.31, 0.33), 0.32, "X", 0.06, 1.2, 0.06); bay = M("bay", (0.075, 0.078, 0.086), 0.4, 0.42, 0.05, 40); han = M("handle", (0.52, 0.53, 0.55), 1, 0.30, 0.06, 40)
    led = {id(m): (m, []) for m in gm + bm_ + am}; hol, bays, hans, facs, blks, ears = [], [], [], [], [], []

    def lamp(m, x, z, a=5.0, b=4.2, y=0):
        led[id(m)][1].append((x, fy - 3.4 + y, z, a, 2.0, b))

    def unit(k, h, kind):
        z = zb + U * (k + h / 2); hh = h * U - 2.2; ww = w - 36
        for sx in (-1, 1):
            ears.append((sx * (w / 2 - 9), fy - 2.5, z, 18, 6, hh))
        if kind == "disk":                                    # drive bays with handles
            facs.append((0, fy + 6, z, ww, 14, hh)); rows = 1 if h == 1 else 2 if h == 2 else 3; cols = 8 if h == 1 else 12 if h == 2 else 4; bw = (ww - 74) / cols; bh = (hh - 4) / rows if h != 2 else hh - 5; rows = 1 if h == 2 else rows
            for i in range(cols):
                for j in range(rows):
                    x = -ww / 2 + 8 + bw * (i + 0.5); zz = z - (hh - 4) / 2 + bh * (j + 0.5) + (0 if h != 2 else -0.5); bays.append((x, fy - 1.5, zz, bw - 2, 6, bh - 2))
                    if bw < bh:
                        hans.append((x, fy - 6.5, zz - bh * 0.06, bw * 0.42, 5, bh * 0.60)); hol.extend((x, fy - 4.7, zz + bh * 0.38 + q, bw * 0.62, 0.6, 1.6) for q in (-3, 0, 3))
                        lamp(rnd.choice(gm), x - bw * 0.2, zz - bh * 0.43); lamp(rnd.choice(bm_), x + bw * 0.2, zz - bh * 0.43)
                    else:
                        hans.append((x + bw * 0.12, fy - 6.5, zz, bw * 0.55, 5, bh * 0.40)); hol.extend((x - bw * 0.32 + q * 3.2, fy - 4.7, zz, 1.7, 0.6, bh * 0.55) for q in (-1, 0, 1))
                        lamp(rnd.choice(gm), x + bw * 0.45, zz + bh * 0.22); lamp(rnd.choice(bm_), x + bw * 0.45, zz - bh * 0.22)
            x = ww / 2 - 30; blks.append((x, fy - 1.5, z, 50, 4, hh - 5)); lamp(bm_[0], x + 14, z + hh * 0.22, 8, 8, 0); lamp(rnd.choice(gm), x - 4, z + hh * 0.22); lamp(rnd.choice(am), x - 14, z + hh * 0.22); hol.append((x, fy - 3.8, z - hh * 0.2, 26, 0.6, 5))
        elif kind == "switch":
            blks.append((0, fy + 4, z, ww, 12, hh))
            for i in range(24):
                x = -ww / 2 + 26 + i * 15.6 + (i // 8) * 8
                for q in (-1, 1):
                    zz = z + q * 9.5; hans.append((x, fy - 2.6, zz, 13.6, 2.4, 13.4)); hol.append((x, fy - 4.0, zz, 10.8, 0.8, 9.6)); lamp(rnd.choice(gm + gm + am), x - 4.6, zz + 5.6, 4.2, 2.6, -0.9)
            lamp(bm_[1], ww / 2 - 14, z, 7, 7)
        elif kind == "grille":                                # plain server with an air grille
            facs.append((0, fy + 6, z, ww, 14, hh)); n = 58
            hol.extend((-ww / 2 + 16 + i * (ww - 96) / n, fy - 1.2, z + q * hh * 0.21, 4.4, 0.8, hh * 0.34) for i in range(n) for q in (-1, 1)); x = ww / 2 - 40
            blks.append((x, fy - 1.2, z, 62, 3, hh - 6)); lamp(rnd.choice(gm), x + 20, z + 6, 5, 5); lamp(rnd.choice(bm_), x + 6, z + 6, 5, 5); lamp(rnd.choice(am), x - 8, z + 6, 5, 5)
        else:
            facs.append((0, fy + 4, z, ww, 8, hh))
    k = 0
    for h, kind in ((2, "disk"), (2, "disk"), (1, "grille"), (3, "disk"), (1, "grille"), (1, "disk"), (2, "disk"), (1, "grille"), (1, "switch"), (1, "blank"), (1, "switch"), (2, "disk"), (1, "disk"), (1, "grille")):
        unit(k, h, kind); k += h
    boxes(facs, face, s, 0.8); boxes(bays, bay, s, 0.7); boxes(hans, han, s, 0.7); boxes(blks, blk, s, 0.7); boxes(ears, rail, s, 0.6); boxes(hol, m_hole(), s)
    for m, items in led.values():
        if items:
            boxes(items, m, s, 0.4)
    # patch cables between the two switches
    zs = [zb + U * (13.5), zb + U * (15.5)]; cc = [(0.03, 0.16, 0.55), (0.03, 0.16, 0.55), (0.70, 0.45, 0.03), (0.45, 0.46, 0.48), (0.55, 0.05, 0.04)]
    for i in range(24):
        if rnd.random() < 0.72:
            x = -(w - 36) / 2 + 26 + i * 15.6 + (i // 8) * 8; x2 = x + rnd.choice((-1, 0, 1, 2)) * 15.6 * 0.5; d = rnd.uniform(24, 40); c = rnd.randrange(5); z1, z2 = zs[0] + 9.5, zs[1] - 9.5
            K.tube([(x, fy - 2, z1), (x, fy - d * 0.7, z1 + 3), ((x + x2) / 2 + rnd.uniform(-4, 4), fy - d, (z1 + z2) / 2), (x2, fy - d * 0.7, z2 - 3), (x2, fy - 2, z2)], 2.7, K.plastic(f"patch{c}", cc[c], 0.4), parent=s, res=8)
            boxes([(x, fy - 7, z1, 9, 12, 8), (x2, fy - 7, z2, 9, 12, 8)], K.plastic(f"patch{c}", cc[c], 0.4), s, 1)

    K.area("rackfill", (-1.2, -5.0, 1.6), (0, 0, 1.0), 1.4, 24, (0.9, 0.95, 1.0))

    def anim(u):
        ga(u); ba(u); aa(u)
    return anim


# ================================================================== router and radio waves
def router_model(parent, light=1.0):
    """Home router lying flat, front towards -y, four antennas at the back. 250 mm wide."""
    g = grp(parent); wh = M("rtwhite", (0.56, 0.57, 0.59), 0, 0.30, 0.05, 60, coat=0.25); blk = M("rtgrey", (0.10, 0.105, 0.115), 0, 0.40, 0.05, 40); W, DP = 250, 150
    prof = [(-DP / 2 + 6, 5), (-DP / 2, 9), (-DP / 2 + 1, 15), (-DP / 2 + 8, 21), (-20, 32), (20, 34.5), (DP / 2 - 6, 35.5), (DP / 2, 33), (DP / 2, 7), (DP / 2 - 4, 5)]
    body = plate(prof, -W / 2, W / 2, wh, 4.0, g, seg=5); body.rotation_euler = (PI / 2, 0, PI / 2); body.location = (0, 0, 0)
    box(W - 16, DP - 14, 6, (0, 2, 4), blk, 2.0, g)
    # sunken dark panel along the front with the lamps, slits on top
    t = math.atan2(11, 47); fc = grp(g, (0, -DP / 2 + 27.5, 26.2), (math.atan2(11.0, 47.0), 0, 0))
    lit = K.glow("rtled", (0.04, 1.0, 0.22), 3.2 * light); blue = K.glow("rtblue", (0.03, 0.28, 1.0), 4.5 * light)
    strip = plate([(-W / 2 + 26, -8), (W / 2 - 26, -8), (W / 2 - 34, 7), (-W / 2 + 34, 7)], -1, 1.0, K.mat("rtgloss", (0.012, 0.013, 0.016), 0, 0.10, coat=1), 0.5, fc)
    boxes([(-52 + i * 20.8, 0, 1.2, 7.5, 2.6, 0.8) for i in range(6) if i not in (0,)], lit, fc, 0.3); boxes([(-52, 0, 1.2, 7.5, 2.6, 0.8)], blue, fc, 0.3)
    tp = grp(g, (0, 0, 0)); sl = []
    for i in range(17):
        x = -80 + i * 10
        sl.append((x, 38, 35.05, 3.6, 46, 1.6))
    boxes(sl, m_hole(), tp, 0.7)
    # antennas on hinges
    for x, lean, back in ((-104, -16, 8), (-38, -5, 6), (38, 5, 6), (104, 16, 8)):
        a = grp(g, (x, DP / 2 + 5, 20)); cyl(8, 13, (0, 0, 0), blk, a, 1.2, 40, "Y"); cyl(6.4, 15, (0, 5, 0), wh, a, 1.0, 40, "X")
        b = grp(a, (0, 6, 0), (R(-back), R(lean), 0))
        sec = lambda z, w, d: [(w * math.copysign(abs(math.cos(q)) ** 0.7, math.cos(q)), d * math.copysign(abs(math.sin(q)) ** 0.7, math.sin(q)), z) for q in np.linspace(0, TAU, 32, endpoint=False)]   # noqa: E731
        K.loft([sec(2, 5.6, 4.6), sec(10, 6.6, 5.2), sec(30, 7.6, 5.2), sec(60, 8.6, 4.8), sec(160, 8.0, 4.4), sec(174, 7.4, 4.1), sec(177.5, 6.2, 3.4), sec(179, 3.6, 2.0)], wh, parent=b, smooth=70)
        boxes([(0, -5.0, 26 + q * 3.0, 9, 1.2, 1.2) for q in range(4)], blk, b, 0.3)
    return g


@prop("router", swing=18, yaw=-20, tags="Wi-Fi router with four antennas and green lights", cam=dict(dist=9, height=3.6, look=(0, 0, 0.6)), fit=0.92)
def router():
    s = stage(250, 1.75); router_model(s)


def wave_mat():
    """Faint ball of light, brightest just inside its rim and soft on both sides; it fades out near the floor. Slot 'k' sets how bright."""
    m = D.materials.new("wave"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); new, L = nt.nodes.new, nt.links.new

    def mul(a, b):
        n = new("ShaderNodeMath"); n.operation = "MULTIPLY"; L(a, n.inputs[0])
        if b is not None:
            L(b, n.inputs[1])
        return n
    out = new("ShaderNodeOutputMaterial"); em = new("ShaderNodeEmission"); tr = new("ShaderNodeBsdfTransparent"); mx = new("ShaderNodeMixShader"); em.inputs[0].default_value = (0.30, 0.68, 1.0, 1); em.inputs[1].default_value = 1.6
    lw = new("ShaderNodeLayerWeight"); lw.inputs[0].default_value = 0.5; cr = new("ShaderNodeValToRGB"); e = cr.color_ramp.elements; cr.color_ramp.interpolation = "EASE"        # facing: 1 at the rim, 0 in the middle
    while len(e) < 5:
        e.new(0.5)
    for q, (x, v) in zip(e, ((0.0, 0.0), (0.48, 0.03), (0.66, 0.45), (0.78, 1.0), (1.0, 0.0))):
        q.position = x; q.color = (v, v, v, 1)
    geo = new("ShaderNodeNewGeometry")                              # only the far half of the ball: antennas and router stay clean in front of it
    sp = new("ShaderNodeSeparateXYZ"); fl = new("ShaderNodeMapRange"); fl.interpolation_type = "SMOOTHSTEP"; fl.inputs[1].default_value = 0.02; fl.inputs[2].default_value = 0.75; L(geo.outputs["Position"], sp.inputs[0]); L(sp.outputs[2], fl.inputs[0])
    L(lw.outputs["Facing"], cr.inputs[0]); k = mul(cr.outputs[0], None); f = mul(mul(k.outputs[0], geo.outputs["Backfacing"]).outputs[0], fl.outputs[0])
    L(f.outputs[0], mx.inputs[0]); L(tr.outputs[0], mx.inputs[1]); L(em.outputs[0], mx.inputs[2]); L(mx.outputs[0], out.inputs[0])
    return m, k


@prop("wifi", loop=True, frames=90, yaw=-14, swing=5, tags="Wi-Fi router, faint round ripples of radio light spreading from the antennas", cam=dict(dist=9, height=2.5, look=(0, 0, 0.9)), fit=0.97)
def wifi():
    s = stage(250, 1.75); router_model(s); c = (0, 0.62, 0.92); r0, top = 0.12, 1.62; n = 6; shells = []           # c: in the middle of the four antennas
    for i in range(n):
        o = K.sphere(1.0, c, None, seg=160); m, k = wave_mat(); o.data.materials.append(m); o.name = "ground_wave"        # not counted when standing on the floor
        b = K.bmesh.new(); b.from_mesh(o.data); K.bmesh.ops.delete(b, geom=[v for v in b.verts if v.co.y < -0.25], context="VERTS"); b.to_mesh(o.data); b.free()     # the near half is never seen
        o.visible_shadow = o.visible_diffuse = o.visible_glossy = False; shells.append((o, k))
    K.box(2 * top * 0.93, 0.01, 0.01, (0, 0.1, c[2] + top * 0.88), None, 0).hide_render = False                              # keeps room for the biggest wave, whose last part has faded away
    fr = [o for o in D.objects if o.type == "MESH" and o.parent is None and o.name.startswith("box")][-1]; fr.visible_camera = fr.visible_shadow = fr.visible_diffuse = fr.visible_glossy = False

    def anim(u):
        for i, (o, k) in enumerate(shells):
            p = (u * 2 + i / n) % 1.0; r = r0 + (top - r0) * p; o.scale = (r, r, r); a = min(1, p / 0.25)
            k.inputs[1].default_value = 0.52 * a * a * (3 - 2 * a) * (1 - p) ** 0.8
    return anim


# ================================================================== mouse
@prop("mouse", swing=22, yaw=-34, tags="computer mouse with wheel and cable", cam=dict(dist=9, height=4.4, look=(0, 0, 0.35)), fit=0.9)
def mouse():
    s = stage(125, 1.9); top = M("mousetop", (0.055, 0.057, 0.065), 0, 0.40, 0.06, 30, (0.25, 0.07), coat=0.10); side = M("mouseside", (0.024, 0.025, 0.028), 0, 0.62, 0.05, 20, (0.6, 0.35)); blk = m_black()
    ys = np.linspace(-61, 62, 40)                              # front (buttons) at -y

    def half(y):
        t = (y + 61) / 123; w = 29.5 + 3.6 * math.sin(PI * min(1, t * 1.15)) - 3.2 * math.exp(-((t - 0.42) / 0.16) ** 2) + 2.0 * t; e = 1 - max(0, abs(2 * t - 1) - 0.62) / 0.38
        return w * math.sqrt(max(0.0, 1 - (1 - e) ** 2.3)) if e < 1 else w

    def high(y):
        t = (y + 61) / 123; h = 21 + 19.5 * math.sin(PI * min(1, max(0, 0.16 + t * 0.68))) ** 1.25; e = 1 - max(0, t - 0.66) / 0.34; f = 1 - max(0, 0.10 - t) / 0.10
        return h * (max(0.0, 1 - (1 - e) ** 2.4) ** 0.5) * (1 - 0.42 * (1 - f) ** 2)

    def shell(k, z0, m, n=64):
        sec = []
        for y in ys:
            w, h = max(0.6, half(y)) * k, max(1.5, high(y)); q = []
            for i in range(n):
                a = TAU * i / n; c, si = math.cos(a), math.sin(a); r = (abs(c) ** 2.7 + abs(si) ** 2.7) ** (-1 / 2.7); x = w * r * c; z = r * si
                q.append((x * (1 - 0.05 * max(0, z)), y, max(z0, z * (h - 9) + 9 if z > 0 else 9 + z * 8)))
            sec.append(q)
        return K.loft(sec, m, parent=s, smooth=65)
    low = shell(0.985, 1.2, side); up = shell(1.0, 1.2, top)
    # the upper shell ends in a curved seam along the side
    cutter = K.loft([[(x, y, 17.5 + 8.5 * math.sin(PI * (y + 70) / 150) ** 2 - dz) for x, dz in ((-60, 0), (60, 0), (60, 60), (-60, 60))] for y in np.linspace(-80, 80, 33)], None, parent=s); K.cut(up, cutter)
    for o, d in ((up, 14),):
        g1 = K.box(0.9, 82, 60, (0, -38, 30), None, 0, parent=s); K.cut(o, g1); g2 = K.loft([[(x, -4 - 0.0045 * x * x + dy, z) for dy, z in ((0, 8), (0.9, 8), (0.9, 70), (0, 70))] for x in np.linspace(-50, 50, 21)], None, parent=s); K.cut(o, g2)
        K.cut(o, K.rbox(9.4, 31, 60, 4.6, (0, -34, 30), None, 0, parent=s))
    # wheel in its slot
    wz = high(-34) - 6.6; wheel = grp(s, (0, -34, wz)); turn([(0, -3.2), (8, -3.2), (11.2, -3.0), (11.8, -2.4), (11.8, 2.4), (11.2, 3.0), (8, 3.2), (0, 3.2)], side, wheel, seg=72, axis="X")
    rib = K.box(5.2, 0.62, 0.9, (0, 0, 0), M("wheelrib", (0.10, 0.10, 0.11), 0, 0.5), 0.2, parent=wheel); D.objects.remove(rib, do_unlink=True)
    rb = [((0, 11.7 * math.cos(TAU * i / 36), 11.7 * math.sin(TAU * i / 36)), (TAU * i / 36, 0, 0)) for i in range(36)]
    r0 = K.box(5.0, 1.0, 0.9, (0, 0, 0), M("wheelrib", (0.11, 0.115, 0.125), 0, 0.5), 0.3, parent=wheel); K.copies(r0, rb); D.objects.remove(r0, do_unlink=True)
    for x in (-3.35, 3.35):
        K.torus(11.3, 0.45, (x, 0, 0), brushed("wheelring", (0.60, 0.61, 0.64), 0.22), "X", wheel, 64)
    box(6, 3.0, 1.0, (0, -8.5, high(-8.5) - 0.2), K.glow("mled", (0.04, 0.35, 1.0), 3), 0.5, s, (R(4), 0, 0))
    # thumb buttons on the left side
    for y0, y1 in ((-13, 5), (7, 26)):
        sec = []
        for y in np.linspace(y0, y1, 12):
            e = min(1, min(y - y0, y1 - y) / 2.0 + 0.45); w = half(y); zc = 24.5 + 1.5 * math.sin(PI * (y + 13) / 40)
            sec.append([(-w * 0.955 - 1.3 * e * c + 0.6, y, zc + 3.0 * e * si) for c, si in ((math.cos(TAU * i / 20), math.sin(TAU * i / 20)) for i in range(20))])
        K.loft(sec, M("thumb", (0.13, 0.135, 0.15), 0.2, 0.32), parent=s, smooth=60)
    K.tube([(0, -58, 9), (0, -66, 8.5), (0, -74, 6), (4, -84, 2.4), (18, -93, 2.2), (38, -88, 2.2), (50, -70, 2.2), (54, -44, 2.2), (55, -14, 2.2), (54, 18, 2.2), (40, 56, 2.2), (12, 74, 2.2)], 1.9, M("mcable", (0.03, 0.03, 0.033), 0, 0.6, grain=(0.5, 0.6)), parent=s)
    turn([(3.4, 0), (3.2, 8), (2.5, 13), (2.0, 13)], blk, s, (0, -57, 9), 24, 60, "Y").rotation_euler = (PI / 2 + 0.08, 0, 0)


# ================================================================== USB stick
@prop("usb", swing=20, yaw=-24, ground=False, tags="USB flash drive, metal plug with contacts", cam=dict(dist=9, height=2.8, look=(0, 0, 0.6)), fit=0.9)
def usb():
    s = stage(58, 2.1); g = grp(s, (0, 0, 20), (R(50), 0, 0)); t = grp(g, (0, 0, 0), (0, 0, R(-32)))        # plug towards +x
    body = brushed("usbbody", (0.16, 0.175, 0.21), 0.30, "X", 0.07, 0.10, 0.10); st = brushed("usbsteel", (0.66, 0.66, 0.67), 0.22, "X", 0.06, 0.12, 0.05)
    o = plate(rr(42, 18.5, 3.2, -10), 0, 8.4, body, 1.0, t, [rr(3.2, 8.5, 1.6, -26.8)], seg=5); o.location.z = 4.2
    plate(rr(41.6, 18.1, 3.0, -10), 3.95, 4.15, m_hole(), 0, t)
    flat(rect(24, 11.2, -9, 0), print_mat("usb_mark", 0.45, 0.3, (0.72, 0.73, 0.75), 0.95), 8.42, t)
    K.torus(8.2, 0.75, (-34.6, 0, 4.2), m_steel(), "Z", t, 64, (0, R(14), 0))
    cyl(1.1, 0.3, (7.0, 5.6, 8.4), K.glow("usbled", (0.03, 0.35, 1.0), 3.5), t, 0.1, 24)
    # steel plug: folded sheet, open at the end, two square holes on each side
    x0, x1 = 10.5, 23.4; h = 4.5; w = 12.0; zc = 4.2
    tube_ = [(a, b) for a, b in K.rrect_pts(w, h, 0.7, 5)]; inn = [(a, b) for a, b in K.rrect_pts(w - 0.7, h - 0.7, 0.45, 5)]
    sh = K.extrude(tube_, x1 - x0, st, 0.07, ((x0 + x1) / 2, 0, zc), (PI / 2, 0, PI / 2), t, [inn], 2)
    for y in (-2.9, 2.9):
        for z in (zc + h / 2, zc - h / 2):
            box(2.5, 2.3, 0.10, (18.4, y, z), m_hole(), 0.02, t); box(1.7, 1.3, 0.12, (18.2, y, z - 0.02 if z > zc else z + 0.02), st, 0.05, t)
    box(0.06, 0.10, 0.05, (0, 0, -50), m_hole(), 0, t).hide_render = True
    bl = K.plastic("usbblue", (0.03, 0.18, 0.62)); box(x1 - x0 - 0.8, w - 1.0, 1.7, ((x0 + x1) / 2, 0, zc + 1.0), bl, 0.12, t)
    boxes([(x1 - 4.4, y, zc + 0.12, 6.6, 1.05, 0.12) for y in (-3.5, -1.15, 1.15, 3.5)], m_gold(), t, 0.03)
    boxes([(x0 + 0.2, 0, zc, 1.2, w + 1.6, h + 1.4)], M("collar", (0.05, 0.052, 0.058), 0, 0.4), t, 0.4)


# ================================================================== BIOS chip
@prop("bios", swing=16, yaw=-16, tags="BIOS flash chip soldered on a board, close-up", cam=dict(dist=9, height=3.4, look=(0, 0, 0.6), fstop=None), fit=0.94)
def bios():
    L = T.BIOS; W, H = L["w"], L["h"]; s = stage(W, 2.3); g = grp(s, (0, 0, 7.4), (R(58), 0, 0)); P = lambda x, y: (x - W / 2, H / 2 - y)   # noqa: E731
    plate(rr(W, H, 0.5), -1.5, 0, M("fr4e", (0.30, 0.30, 0.17), 0, 0.55, grain=(0.12, 0.4)), 0.03, g); flat(rr(W, H, 0.5), pcb("bios", 0.45, 0.05, 1.15), 0.012, g, (-W / 2, -H / 2, W / 2, H / 2))
    x, y = P(*L["chip"]); c = grp(g, (x, y, 0)); bw, bl, z0, zm, z1 = 5.3, 5.3, 0.12, 0.98, 1.95
    sec = lambda k, z: [(a * k, b * k, z) for a, b in rr(bw, bl, 0.12, n=3)]   # noqa: E731
    body = K.loft([sec(0.955, z0), sec(1.0, zm - 0.06), sec(1.0, zm + 0.06), sec(0.94, z1 - 0.05), sec(0.925, z1)], M("bioschip", (0.034, 0.035, 0.039), 0, 0.44, 0.05, 3, (0.05, 0.16)), parent=c, smooth=20)
    flat(rect(4.5, 4.5, 0.12, -0.05), print_mat("mark_bios", 0.55, 0, None, 0.95), z1 + 0.006, c)
    turn([(0, -0.10), (0.24, -0.10), (0.30, 0.004), (0.33, 0.004)], M("dimple", (0.05, 0.05, 0.055), 0, 0.3), c, (-1.95, 1.95, z1), 32)
    prof = [(2.62, 0.90), (3.02, 0.90), (3.18, 0.83), (3.30, 0.20), (3.42, 0.10), (3.95, 0.05)]; th = 0.17        # gull-wing legs
    top, bot = [], []
    for i, p in enumerate(prof):
        a = np.subtract(prof[min(i + 1, 5)], prof[max(i - 1, 0)]); n = np.array([-a[1], a[0]]) / np.hypot(*a) * th; top.append(tuple(np.add(p, n))); bot.append(p)
    out = K.smooth_profile(top, 4) + K.smooth_profile(bot, 4)[::-1]; leg = K.extrude(out, 0.42, m_tin(), 0.03, (0, 0, 0), (PI / 2, 0, 0), c)
    base = leg.rotation_euler.copy()
    for i in range(4):
        for sd in (0, 1):
            q = leg.copy(); K.link(q, c); q.location = (0, -1.905 + 1.27 * i, 0)
            q.rotation_euler = (base[0], base[1], base[2] + PI * sd)
            f = turn([(0.0, 0.16), (0.30, 0.13), (0.55, 0.04), (0.72, 0.0)], K.mat("solder", (0.70, 0.70, 0.71), 1, 0.34), c, ((-1 if sd else 1) * 3.72, -1.905 + 1.27 * i, 0.02), 24, 80); f.scale = (1.15, 0.42, 1)
    D.objects.remove(leg, do_unlink=True)
    caps, res = [], []
    for i, (px, py, up) in enumerate(L["smd"]):
        (caps if i % 2 else res).append((*P(px, py), 1.65, 0.85, 0.80 if i % 2 else 0.48, up))
    passives(caps, g, 0.03); passives(res, g, 0.03, "res")
    for px, py, up in L["smd"]:                                # solder fillets
        for sd in (-1, 1):
            a, b = P(px, py); a += 0 if up else sd * 0.86; b += sd * 0.86 if up else 0
            f = turn([(0.0, 0.30), (0.18, 0.24), (0.40, 0.06), (0.50, 0.0)], K.mat("solder", (0.70, 0.70, 0.71), 1, 0.34), g, (a, b, 0.02), 20, 80); f.scale = (1.0, 0.8, 1) if not up else (0.8, 1.0, 1)
    hx, hy = L["pins"]; x, y = P(hx, hy + 3.81); boxes([(x, y + (i - 1.5) * 2.54, 1.2, 2.45, 2.45, 2.4) for i in range(4)], m_black(), g, 0.35); boxes([(x, y, 1.2, 1.9, 10, 2.1)], m_black(), g, 0.2)
    boxes([(x, y + (i - 1.5) * 2.54, 4.0, 0.64, 0.64, 7.0) for i in range(4)], m_gold(), g, 0.14)


# ================================================================== stacked cache
@prop("cache", swing=16, yaw=-24, tags="macro of a processor die corner with stacked cache memory layers", cam=dict(dist=9, height=4.7, look=(0, 0, 0.3)), fit=1.03)
def cache():
    s = stage(20, 2.1); wall = M("diewall", (0.34, 0.35, 0.40), 1, 0.16); S = 20.0
    card((-1.0, 8.0, 5.6), (0, 0, 0.4), 11, 8, 1.7, (0.92, 0.96, 1.0), 1.2)
    box(21.8, 21.8, 0.9, (-0.2, 0.2, 0.55), M("carrier", (0.045, 0.13, 0.085), 0, 0.32, 0.05, 5, coat=0.4), 0.15, s)
    plate(rr(S + 0.9, S + 0.9, 0.6), 1.0, 1.35, M("underfill", (0.018, 0.022, 0.030), 0, 0.22, coat=0.6), 0.3, s)
    box(S, S, 1.1, (0, 0, 1.75), wall, 0.05, s); flat(rect(S - 0.08, S - 0.08), silicon("die_corner", 1.0), 2.312, s)
    y_ = lambda v: S / 2 - v * S   # noqa: E731  (picture rows → place)
    cu = m_copper(); tile = silicon("cache_tile", 1.05); bump = []; w, d, t, gap = 8.6, 9.0, 0.82, 0.42
    for cx, steps in ((-3.95, (0, 0, 0, 0, 0)), (5.15, (0, 2.2, 4.4, 6.6))):
        z = 2.31
        for i, cutb in enumerate(steps):                      # the right stack is cut in steps, so every layer can be seen
            dd = d - cutb; cy = y_(0.755) - 0.1 + cutb / 2; z += gap
            nx, ny = 15, max(3, int(dd / 0.58))
            bump += [(cx - w / 2 + 0.4 + (w - 0.8) * a / (nx - 1), cy - dd / 2 + 0.35 + (dd - 0.7) * b / (ny - 1), z - gap / 2) for a in range(nx) for b in range(ny) if a in (0, 1, nx - 2, nx - 1) or b in (0, 1, ny - 2, ny - 1)]
            box(w, dd, t, (cx, cy, z + t / 2), wall, 0.045, s); z += t
            q = flat(rect(w - 0.07, dd - 0.07, cx, cy), tile, z + 0.004, s, (cx - w / 2, cy + dd / 2 - d, cx + w / 2, cy + dd / 2))
    b0 = K.sphere(0.23, bump[0], cu, (1, 1, 0.85), s, 16); K.copies(b0, [(p, (0, 0, 0)) for p in bump[1:]])


# ================================================================== network cable
def rj45(parent, loc, rot, boot):
    """8P8C plug: open end towards -x, contacts up. Origin at the middle of its underside."""
    g = grp(parent, loc, rot); L, W, H = 21.5, 11.7, 6.6
    cl = K.mat("clearpc", (0.34, 0.38, 0.42), 0, 0.05, alpha=0.20, coat=1.0, coat_rough=0.03, spec=0.9)
    b = K.box(L, W, H, (0, 0, H / 2), cl, 0.35, 3, parent=g); K.cut(b, K.box(13.8, 9.4, 4.6, (5.1, 0, H / 2 + 0.1), None, 0, parent=g))
    for i in range(8):
        K.cut(b, K.box(7.4, 0.55, 2.4, (-7.2, -3.57 + 1.02 * i, H - 0.6), None, 0, parent=g))
    cols = [("wo", (0.80, 0.50, 0.28)), ("o", (0.80, 0.24, 0.02)), ("wg", (0.50, 0.70, 0.50)), ("b", (0.03, 0.12, 0.62)), ("wb", (0.45, 0.55, 0.80)), ("g", (0.03, 0.36, 0.09)), ("wn", (0.60, 0.48, 0.38)), ("n", (0.22, 0.09, 0.03))]
    for i, (n, c) in enumerate(cols):
        y = -3.57 + 1.02 * i; a = TAU * i / 8
        K.tube([(-9.2, y, 3.3), (-2, y, 3.3), (3.5, y * 0.92, 3.3), (8.5, 1.3 * math.cos(a), 3.3 + 1.2 * math.sin(a)), (12, 1.3 * math.cos(a), 3.3 + 1.2 * math.sin(a))], 0.47, K.plastic("eth" + n, c, 0.35), parent=g, res=6)
    boxes([(-7.4, -3.57 + 1.02 * i, H - 1.0, 6.4, 0.34, 2.0) for i in range(8)], m_gold(), g, 0.12)
    # latch under the plug
    lt = K.extrude([(-9.5, 0.2), (-9.0, -0.7), (-6.5, -1.4), (-4.5, -1.6), (-4.4, -2.3), (0, -3.0), (6.5, -3.9), (6.6, -3.2), (0, -2.2), (-6, -0.6), (-7.5, 0.2)], 5.0, cl, 0.15, (0, 0, 0), (PI / 2, 0, 0), g)
    # moulded boot with ribs, cable
    prof = [(8.9, 0), (8.9, 0.01)]
    e = lambda x, w, h: [(x, w / 2 * math.copysign(abs(math.cos(q)) ** 0.5, math.cos(q)), H / 2 + h / 2 * math.copysign(abs(math.sin(q)) ** 0.5, math.sin(q))) for q in np.linspace(0, TAU, 40, endpoint=False)]   # noqa: E731
    r_ = lambda x, r: [(x, r * math.cos(q), H / 2 + r * math.sin(q)) for q in np.linspace(0, TAU, 40, endpoint=False)]   # noqa: E731
    secs = [e(8.6, 12.6, 7.8), e(9.0, 13.2, 8.4), e(17.5, 13.0, 8.2), e(18.3, 12.2, 7.6)]
    for i in range(6):
        x = 18.6 + i * 2.1; r = 4.6 - i * 0.18; secs += [r_(x, r - 0.9), r_(x + 0.25, r), r_(x + 1.35, r), r_(x + 1.6, r - 0.9)]
    K.loft(secs + [r_(31.6, 3.0)], boot, parent=g, smooth=35)
    return g


@prop("ethernet", swing=18, yaw=-12, tags="network cable with clear RJ45 plugs, coloured wires and gold contacts", cam=dict(dist=9, height=4.6, look=(0, 0, 0.3)), fit=0.94)
def ethernet():
    s = stage(66, 2.2); bl = M("ethblue", (0.020, 0.105, 0.33), 0, 0.36, 0.06, 12, coat=0.15); s.location = (0, 0, 0)
    a = rj45(s, (-22, -8, 4.6), (R(10), R(-7), R(20)), bl); b = rj45(s, (0, -25, 7.6), (R(172), R(6), R(34)), bl)
    def end(g, x):
        bpy.context.view_layer.update(); M_ = g.matrix_basis; return tuple(M_ @ K.Vector((x, 0, 3.3)))
    p = [end(a, 31), end(a, 36), (24, 13, 4.2), (34, 24, 3.2), (26, 36, 3.2), (4, 39, 3.2), (-20, 32, 3.2), (-24, 20, 3.6), (-8, 13.5, 9.0), (18, 21, 9.6), (40, 18, 6), (43, 5, 5), end(b, 38), end(b, 31)]
    K.tube(p, 2.95, bl, parent=s, res=16)


# ================================================================== optical fibre
@prop("fiber", swing=16, yaw=-10, ground=False, tags="optical fibre cable cut open, glass fibres with glowing ends", cam=dict(dist=9, height=1.6, look=(0, 0, 0.9)), fit=0.94, studio=dict(light=0.85))
def fiber():
    s = stage(118, 2.2, None, (0, 0, 0.95), (0, R(-20), R(0))); rnd = random.Random(6)          # along +x
    jk = M("jacket", (0.026, 0.027, 0.031), 0, 0.46, 0.06, 15, (0.5, 0.14), coat=0.08); inner = M("innerj", (0.09, 0.093, 0.10), 0, 0.42, 0.05, 10)
    def pipe(x0, x1, ro, ri, m, seg=96):
        return turn([(ri, x0), (ro - 0.25, x0), (ro, x0 + 0.25), (ro, x1 - 0.25), (ro - 0.25, x1), (ri + 0.12, x1), (ri, x1 - 0.12), (ri, x0)], m, s, (0, 0, 0), seg, 35, "X")
    pipe(-62, -16, 10.6, 8.9, jk); tx = K.text("OPTICAL FIBER CABLE  48F", 3.1, 0.05, M("jprint", (0.62, 0.62, 0.58), 0, 0.5), (0, 0, 0), (0, 0, 0), s, "black")
    for v in tx.data.vertices:                                 # print bent round the jacket
        a = v.co.y / 10.6 + 0.15; v.co = (v.co.x - 39.5, -10.64 * math.cos(a), 10.64 * math.sin(a))
    wav = []                                                   # corrugated steel tape
    for i in range(15):
        x = -18 + i * 0.95; wav += [(8.35, x), (8.75, x + 0.24), (8.75, x + 0.48), (8.35, x + 0.72)]
    turn([(7.9, -20), (8.35, -19)] + wav + [(8.2, -3.6), (7.9, -3.7), (7.9, -20)], m_steel(), s, (0, 0, 0), 96, 30, "X")
    pipe(-10, 3.5, 7.6, 6.7, inner)
    # yellow strength yarn, cut short and frayed
    ym = M("aramid", (0.86, 0.62, 0.10), 0, 0.50); yb = []
    for i in range(150):
        a = rnd.random() * TAU; r = 6.35 + rnd.random() * 0.3; f = rnd.uniform(1.0, 6.5); L = rnd.uniform(6, 15); da = rnd.uniform(-0.25, 0.25); x0 = 2.6
        yb.append([(x0 + L * k / 6, (r + f * (k / 6) ** 1.8) * math.cos(a + da * k / 6), (r + f * (k / 6) ** 1.8) * math.sin(a + da * k / 6) - 1.2 * (k / 6) ** 2) for k in range(7)])
    strands(yb, 0.13, ym, s)
    # tubes twisted round a stiff core; from each come bare glass fibres
    turn([(0, -20), (1.9, -20), (1.9, 30.5), (1.5, 31), (0, 31)], M("core", (0.80, 0.81, 0.80), 0, 0.4), s, (0, 0, 0), 40, 35, "X")
    cols = [(0.03, 0.16, 0.70), (0.85, 0.28, 0.02), (0.03, 0.42, 0.12), (0.30, 0.12, 0.04), (0.42, 0.44, 0.47), (0.78, 0.79, 0.80)]; lit = [(0.10, 0.55, 1.0), (1.0, 0.42, 0.08), (0.15, 1.0, 0.45), (1.0, 0.75, 0.25), (0.65, 0.35, 1.0), (0.45, 0.90, 1.0)]
    for i in range(6):
        a0 = TAU * i / 6 + 0.3; end = 17 + (i * 5 % 3) * 3.4; n = 30; x0 = -20; pts = []
        for k in range(n + 1):
            x = x0 + (end - x0) * k / n; a = a0 + x * 0.045; r = 4.2 + max(0, (x - 6) / 14) ** 2 * 1.6; pts.append((x, r * math.cos(a), r * math.sin(a)))
        K.tube(pts, 1.85, K.mat(f"tube{i}", cols[i], 0, 0.28, coat=0.35, sss=0.15, sss_rgb=cols[i]), parent=s, smooth_path=False)
        d = np.subtract(pts[-1], pts[-3]); d = d / np.linalg.norm(d); base = np.array(pts[-1]); o = turn([(0, 0), (1.45, 0), (1.45, 0.06)], m_hole(), s, tuple(base + d * 0.02), 32); o.rotation_euler = K.Vector(d).to_track_quat("Z", "Y").to_euler()
        fb, tips = [], []
        for j in range(8):
            q = rnd.random() * TAU; sp = rnd.uniform(0.25, 1.0); a = math.atan2(base[2], base[1]); L = rnd.uniform(34, 50) - (end - 17); out = np.array([0, math.cos(a), math.sin(a)]); sd = np.array([0, -math.sin(a), math.cos(a)])
            of = np.array([0, math.cos(q), math.sin(q)]) * 0.9 * sp ** 0.5; fan = out * rnd.uniform(3, 16) + sd * rnd.uniform(-8, 8); path = []
            for k in range(25):
                u = k / 24; path.append(tuple(base + of - d * 1.0 + np.array([1, 0, 0]) * (L * u) + d * 0.0 + (out * (d @ out) + sd * (d @ sd)) * L * u * (1 - u) * 0.5 + fan * u ** 1.7 + np.array([0, 0, -2.0 * u ** 2])))
            fb.append(path); tips.append(path[-1])
        strands(fb, 0.21, fibre_mat(i, lit[i]), s, True)
        tp = K.glow(f"tip{i}", tuple(0.15 + 0.85 * c for c in lit[i]), 7); b0 = K.sphere(0.40, tips[0], tp, (1, 1, 1), s, 20); K.copies(b0, [(p, (0, 0, 0)) for p in tips[1:]])
        for p in tips:
            halo(p, 3.0, lit[i], s, 0.7)
    return lambda u: face_camera()


def strands(paths, r, m, parent, flow=False, n=6):
    """Many thin round wires in one mesh; the picture coordinate u runs along each wire (0 to 1), v is its own number."""
    V, F, UV = [], [], []
    for w, p in enumerate(paths):
        p = np.asarray(p, np.float64); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; ref = np.array([0, 0, 1.0]) if abs(t[0][2]) < 0.9 else np.array([1.0, 0, 0])
        a = np.cross(t, ref); a /= np.linalg.norm(a, axis=1)[:, None] + 1e-9; b = np.cross(t, a); base = sum(len(x) for x in V); q = np.arange(n) * TAU / n
        V.append((p[:, None] + r * (a[:, None] * np.cos(q)[None, :, None] + b[:, None] * np.sin(q)[None, :, None])).reshape(-1, 3)); k = len(p)
        UV.append(np.stack([np.repeat(np.linspace(0, 1, k), n), np.full(k * n, (w * 0.618) % 1.0)], 1))
        i, j = np.meshgrid(np.arange(k - 1), np.arange(n), indexing="ij"); i, j = i.ravel(), j.ravel(); j2 = (j + 1) % n
        F.append(base + np.stack([i * n + j, i * n + j2, (i + 1) * n + j2, (i + 1) * n + j], 1))
    return raw(np.concatenate(V), np.concatenate(F), m, parent, smooth=180, uv=np.concatenate(UV))


def fibre_mat(i, rgb):
    """Clear glass thread that carries light: brighter towards its open end."""
    m = K.mat(f"fibre{i}", tuple(0.35 + 0.5 * c for c in rgb), 0, 0.10, coat=0.6, emis=rgb, power=1.0, alpha=1.0); uv = node(m, "ShaderNodeUVMap"); sp = node(m, "ShaderNodeSeparateXYZ"); wire(m, uv.outputs[0], sp.inputs[0])
    pw = node(m, "ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 3.0; wire(m, sp.outputs[0], pw.inputs[0]); wire(m, remap(m, pw.outputs[0], 0, 1, 0.05, 1.5), bsdf(m).inputs["Emission Strength"])
    return m


HALOS = {}


def halo(p, size, rgb, parent, power=0.6):
    """Soft glow of a lamp in the lens: a small see-through disc turned to the camera."""
    key = f"halo{rgb}{power}"
    if key not in K.MATS:
        m = D.materials.new(key); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); new, L = nt.nodes.new, nt.links.new; K.MATS[key] = m
        out = new("ShaderNodeOutputMaterial"); em = new("ShaderNodeEmission"); em.inputs[0].default_value = (*rgb, 1); em.inputs[1].default_value = 2.2; tr = new("ShaderNodeBsdfTransparent"); mx = new("ShaderNodeMixShader")
        tc = new("ShaderNodeTexCoord"); mp = new("ShaderNodeMapping"); mp.inputs["Location"].default_value = (-1, -1, 0); mp.inputs["Scale"].default_value = (2, 2, 0); gr = new("ShaderNodeTexGradient"); gr.gradient_type = "SPHERICAL"
        pw = new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 2.4; mu = new("ShaderNodeMath"); mu.operation = "MULTIPLY"; mu.inputs[1].default_value = power
        L(tc.outputs["UV"], mp.inputs[0]); L(mp.outputs[0], gr.inputs[0]); L(gr.outputs[1], pw.inputs[0]); L(pw.outputs[0], mu.inputs[0]); L(mu.outputs[0], mx.inputs[0]); L(tr.outputs[0], mx.inputs[1]); L(em.outputs[0], mx.inputs[2]); L(mx.outputs[0], out.inputs[0])
    o = flat(rect(size * 2, size * 2), K.MATS[key], 0, parent, loc=p); o.visible_shadow = o.visible_diffuse = o.visible_glossy = False; o["nofit"] = 1; o["halo"] = 1
    return o


def face_camera():
    """Turn all halo discs to the camera (called for every picture)."""
    cam = bpy.context.scene.camera; bpy.context.view_layer.update()
    if cam is None:
        return
    q = cam.matrix_world.to_quaternion()
    for o in D.objects:
        if o.get("halo"):
            o.rotation_euler = (o.parent.matrix_world.to_quaternion().inverted() @ q).to_euler() if o.parent else q.to_euler()


# ================================================================== the internet
CITIES = [(72.8, 19.0), (77.2, 28.6), (80.3, 13.1), (88.4, 22.6), (77.6, 13.0), (103.8, 1.35), (100.5, 13.7), (106.8, -6.2), (114.1, 22.3), (121.5, 31.2), (116.4, 39.9), (127.0, 37.5), (139.7, 35.7), (55.3, 25.2), (46.7, 24.7), (31.2, 30.0),
          (36.8, -1.3), (28.0, -26.2), (18.4, -33.9), (3.4, 6.5), (37.6, 55.7), (28.9, 41.0), (12.5, 41.9), (2.35, 48.9), (-0.1, 51.5), (13.4, 52.5), (18.0, 59.3), (-3.7, 40.4), (115.9, -31.9), (151.2, -33.9), (145.0, -37.8), (174.8, -36.8), (69.2, 41.3), (82.9, 55.0),
          (-74.0, 40.7), (-46.6, -23.5), (125.6, 7.1), (47.5, -18.9), (79.9, 6.9), (67.0, 24.9)]
LINKS = [(0, 13), (0, 24), (0, 5), (1, 20), (1, 23), (2, 5), (2, 38), (3, 8), (4, 25), (5, 28), (5, 8), (5, 7), (8, 12), (9, 11), (10, 12), (13, 15), (13, 22), (14, 16), (16, 17), (17, 18), (15, 23), (15, 27), (19, 27), (24, 34), (20, 26), (21, 32),
         (28, 30), (29, 31), (7, 29), (36, 12), (36, 5), (33, 10), (32, 1), (0, 16), (37, 17), (37, 0), (5, 29), (13, 24), (8, 29), (19, 35), (20, 33), (39, 13), (2, 6), (1, 10), (24, 26), (4, 13), (6, 9), (3, 9), (0, 19), (1, 12)]


def on_globe(lon, lat, r=1.0, mid=78.0):
    a, b = R(lon - mid), R(lat); return np.array([r * math.cos(b) * math.sin(a), -r * math.cos(b) * math.cos(a), r * math.sin(b)])


@prop("internet", loop=True, frames=120, yaw=0, swing=26, ground=False, tags="glowing globe with network links, light pulses running between cities", cam=dict(dist=9, height=2.4, look=(0, 0, 1.0)), fit=1.14, studio=dict(light=0.35, world_power=0.30))
def internet():
    g = K.empty((0, 0, 1.0)); n, k = 192, 96; lon, lat = np.meshgrid(np.linspace(-180, 180, n + 1), np.linspace(-90, 90, k + 1)); P = np.stack([on_globe(a, b) for a, b in zip(lon.ravel(), lat.ravel())])
    i, j = np.meshgrid(np.arange(k), np.arange(n), indexing="ij"); i, j = i.ravel(), j.ravel(); F = np.stack([i * (n + 1) + j, i * (n + 1) + j + 1, (i + 1) * (n + 1) + j + 1, (i + 1) * (n + 1) + j], 1)
    m = K.mat("globe", (0.01, 0.03, 0.07), 0, 0.75, spec=0.15); t = image(m, TEX + "globe.png"); b = bsdf(m).inputs; wire(m, t.outputs[0], b["Base Color"]); wire(m, t.outputs[0], b["Emission Color"]); b["Emission Strength"].default_value = 1.7
    raw(P, F, m, g, smooth=180, uv=np.stack([(lon.ravel() + 180) / 360, (lat.ravel() + 90) / 180], 1))
    # links: great circles lifted off the ground, with pulses of light
    paths = []
    for a, b_ in LINKS:
        p, q = on_globe(*CITIES[a]), on_globe(*CITIES[b_]); w = math.acos(max(-1, min(1, p @ q))); u = np.linspace(0, 1, 40)
        c = (np.sin((1 - u) * w)[:, None] * p + np.sin(u * w)[:, None] * q) / math.sin(w); paths.append(c * (1.004 + (0.05 + 0.20 * w) * np.sin(PI * u) ** 0.9 * 0.9)[:, None])
    lm = D.materials.new("links"); lm.use_nodes = True; nt = lm.node_tree; nt.nodes.clear(); new, L = nt.nodes.new, nt.links.new

    def mth(op, a, b=None):
        q = new("ShaderNodeMath"); q.operation = op
        for s_, v in zip(q.inputs, (a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                s_.default_value = v
            else:
                L(v, s_)
        return q.outputs[0]
    uv = new("ShaderNodeUVMap"); sp = new("ShaderNodeSeparateXYZ"); L(uv.outputs[0], sp.inputs[0]); tm = new("ShaderNodeValue")
    ph = mth("FRACT", mth("ADD", mth("SUBTRACT", tm.outputs[0], sp.outputs[0]), sp.outputs[1])); pulse = mth("POWER", mth("SUBTRACT", 1.0, ph), 9.0)
    cr = new("ShaderNodeValToRGB"); cr.color_ramp.elements[0].color = (0.03, 0.36, 1.0, 1); cr.color_ramp.elements[1].color = (0.75, 0.95, 1.0, 1); L(pulse, cr.inputs[0])
    em = new("ShaderNodeEmission"); L(cr.outputs[0], em.inputs[0]); L(mth("ADD", 1.6, mth("MULTIPLY", pulse, 16.0)), em.inputs[1]); out = new("ShaderNodeOutputMaterial"); L(em.outputs[0], out.inputs[0])
    strands(paths, 0.0050, lm, g, True, 8)
    warm = K.glow("city", (1.0, 0.62, 0.22), 18)
    for idx, (a, b_) in enumerate(CITIES):
        big = 0.017 if idx in (0, 1, 2, 5, 8, 12, 13, 24, 29) else 0.012; K.sphere(big, tuple(on_globe(a, b_, 1.003)), warm, parent=g, seg=16); halo(tuple(on_globe(a, b_, 1.02)), big * 5.0, (1.0, 0.50, 0.14), g, 0.75)
    # thin air at the rim
    air = K.sphere(1.17, (0, 0, 0), None, parent=g, seg=128); am = D.materials.new("air"); am.use_nodes = True; nt2 = am.node_tree; nt2.nodes.clear(); nw, L2 = nt2.nodes.new, nt2.links.new
    lw = nw("ShaderNodeLayerWeight"); lw.inputs[0].default_value = 0.5; rp = nw("ShaderNodeValToRGB"); e = rp.color_ramp.elements; e[0].position = 0.30; e[0].color = (0, 0, 0, 1); e[1].position = 1.0; e[1].color = (0, 0, 0, 1)
    for pos, v in ((0.42, 0.10), (0.475, 0.55), (0.55, 0.34), (0.72, 0.09)):
        q = e.new(pos); q.color = (v, v, v, 1)
    em2 = nw("ShaderNodeEmission"); em2.inputs[0].default_value = (0.05, 0.38, 1.0, 1); em2.inputs[1].default_value = 2.4; tr = nw("ShaderNodeBsdfTransparent"); mx = nw("ShaderNodeMixShader"); geo = nw("ShaderNodeNewGeometry"); inv = nw("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1; mu = nw("ShaderNodeMath"); mu.operation = "MULTIPLY"; o2 = nw("ShaderNodeOutputMaterial")
    L2(lw.outputs["Facing"], rp.inputs[0]); L2(geo.outputs["Backfacing"], inv.inputs[1]); L2(rp.outputs[0], mu.inputs[0]); L2(inv.outputs[0], mu.inputs[1]); L2(mu.outputs[0], mx.inputs[0]); L2(tr.outputs[0], mx.inputs[1]); L2(em2.outputs[0], mx.inputs[2]); L2(mx.outputs[0], o2.inputs[0]); air.data.materials.append(am)
    air.visible_shadow = air.visible_diffuse = air.visible_glossy = False

    def anim(u):
        tm.outputs[0].default_value = 2 * u; face_camera()
    return anim
