"""Objects: things in an Indian house (fan, fridge, cooker, AC ...). The printed pictures come from tex_home.py."""
import math
import os
import random

import bpy
import numpy as np
from mathutils import Matrix, Vector

import kit as K
from kit import TAU
from props_home import (FRONT, SIDE, _bsdf, _new, _wire, brush, bumpy, circle, ease, fast, front, hull, mesh_data, mottled, noise, places, ramp, remap,
                        screw, shift, side, soft_white, spin, sun, swarm)
from props_registry import prop

D = bpy.data
PI = math.pi
TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "house_")


# ================================================================== helpers
def pic(name, rough=0.35, emis=0.0, metal=0.0, coat=0.0, alpha=True, ext=".png"):
    """Printed picture tex/house_<name>.png on the UV map."""
    key = f"hpic_{name}_{rough}_{emis}_{metal}"
    if key not in K.MATS:
        K.MATS[key] = K.image_mat(key, TEX + name + ext, rough, emis, metal, coat, alpha)
        K.MATS[key].node_tree.nodes["Image Texture"].interpolation = "Linear"
    return K.MATS[key]


def floor_card(x0, x1, y0, y1, power, z=0.012):
    """Board lying on the floor, only seen in reflections: round steel mirrors the floor in front of it."""
    o = card((0, 0, 1), (0, 1, 1), 1, 1, power); o.data.transform(Matrix.Rotation(-PI / 2, 4, "X") @ Matrix.Diagonal((x1 - x0, 1, y1 - y0, 1)))
    o.matrix_world = Matrix.Translation(((x0 + x1) / 2, (y0 + y1) / 2, z))
    return o


def soft_rim(k=0.45, side_="rimR"):
    """White things need less light from behind, or their side burns out."""
    D.objects[side_].data.energy *= k


def under_light(power=160, loc=(-1.5, -4.0, -2.6), size=3.0):
    """Light from below for things that hang and are seen from below."""
    return K.area("under", loc, (0, 0, 1), size, power, (1.0, 0.97, 0.93))


def fit_ring(r, loc, axis="Z", parent=None):
    """Unseen ring that tells the camera how much room a turning thing needs."""
    o = K.torus(r, 0.01, loc, None, axis, parent, 48)
    for q in ("camera", "shadow", "diffuse", "glossy", "transmission"):
        setattr(o, "visible_" + q, False)
    return o


def card(loc, look, w, h, power=1.0, rgb=(1, 1, 1)):
    """White (or black, power 0) board that is only seen in reflections, as photographers use for steel and chrome."""
    m = K.mat(f"card{power}{rgb}", (0, 0, 0), 0, 1, spec=0, emis=rgb, power=power)
    o = K.quad(w, h, loc, m); o.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("Y", "Z").to_euler(); o.name = "ground_card"          # the name keeps it out of the framing
    for q in ("camera", "shadow", "diffuse", "transmission"):
        setattr(o, "visible_" + q, False)
    k = D.objects["key"]; bpy.context.view_layer.update(); o.parent = k; o.matrix_parent_inverse = k.matrix_world.inverted()   # stays with the lights
    return o


def soft_card(loc, look, w, h, power=1.0, rgb=(1, 1, 1), edge=0.35):
    """Reflection board that fades out at its edges: chrome and steel get soft bands instead of hard white patches."""
    o = card(loc, look, w, h, 0.0); m = D.materials.new("softcard"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); o.data.materials[0] = m
    uv, sp = _new(m, "ShaderNodeTexCoord"), _new(m, "ShaderNodeSeparateXYZ"); _wire(m, uv.outputs["UV"], sp.inputs[0]); f = None
    for q in (sp.outputs[0], sp.outputs[1]):
        r = _new(m, "ShaderNodeMapRange"); r.interpolation_type = "SMOOTHSTEP"; r.inputs[1].default_value = 0.0; r.inputs[2].default_value = edge
        _wire(m, _loop_math(m, "SUBTRACT", 0.5, _loop_math(m, "ABSOLUTE", _loop_math(m, "SUBTRACT", q, 0.5))), r.inputs[0])
        f = r.outputs[0] if f is None else _loop_math(m, "MULTIPLY", f, r.outputs[0])
    tr, em, mx, out = _new(m, "ShaderNodeBsdfTransparent"), _new(m, "ShaderNodeEmission", Strength=power), _new(m, "ShaderNodeMixShader"), _new(m, "ShaderNodeOutputMaterial")
    em.inputs[0].default_value = (*rgb, 1); _wire(m, f, mx.inputs[0]); _wire(m, tr.outputs[0], mx.inputs[1]); _wire(m, em.outputs[0], mx.inputs[2]); _wire(m, mx.outputs[0], out.inputs[0])
    return o


def real_glass(name, rgb=(1, 1, 1), ior=1.47, rough=0.0, shade=0.12, tint=0.0):
    """Refracting glass or water whose shadow stays light (path tracing without caustics would make it black)."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, rgb, 0, rough, trans=1.0, ior=ior); nt = m.node_tree; out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    lp, tr, mx = _new(m, "ShaderNodeLightPath"), _new(m, "ShaderNodeBsdfTransparent"), _new(m, "ShaderNodeMixShader")
    tr.inputs[0].default_value = (*[c * (1 - shade) for c in rgb], 1)
    _wire(m, lp.outputs["Is Shadow Ray"], mx.inputs[0]); _wire(m, _bsdf(m).outputs[0], mx.inputs[1]); _wire(m, tr.outputs[0], mx.inputs[2]); _wire(m, mx.outputs[0], out.inputs["Surface"])
    if tint:
        ab = _new(m, "ShaderNodeVolumeAbsorption", Density=tint); ab.inputs["Color"].default_value = (0.35, 0.78, 0.92, 1); _wire(m, ab.outputs[0], out.inputs["Volume"])
    return m


def _loop_math(m, op, a, b=None, c=None):
    n = m.node_tree.nodes.new("ShaderNodeMath"); n.operation = op
    for i, v in enumerate((a, b, c)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            _wire(m, v, n.inputs[i])
    return n.outputs[0]


def vapour(w, h, loc, name="steam", rgb=(0.93, 0.95, 0.98), power=0.75, dens=1.0, spread=0.55, foot=0.12, tiles=(1.1, 1.6), rise=1, thr=(0.44, 0.74), parent=None, turn=0.0, sway=0.10):
    """Steam on an upright picture plane: a cloud pattern that repeats, moving up. Returns set(u) for the loop.
    foot = width of the plume at its foot, spread = width at the top (parts of w)."""
    m = D.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    N = lambda k: nt.nodes.new(k)                                            # noqa: E731
    M = lambda *a: _loop_math(m, *a)                                         # noqa: E731
    uv = N("ShaderNodeTexCoord"); sp = N("ShaderNodeSeparateXYZ"); nt.links.new(uv.outputs["UV"], sp.inputs[0])
    U, V = sp.outputs[0], sp.outputs[1]
    img = D.images.load(TEX + "noise.png", check_existing=True); img.colorspace_settings.name = "Non-Color"
    maps = []

    def cloud(kx, ky, seed, src):
        mp = N("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (kx, ky, 1); nt.links.new(src, mp.inputs[0])
        t = N("ShaderNodeTexImage"); t.image = img; t.extension = "REPEAT"; nt.links.new(mp.outputs[0], t.inputs[0])
        s_ = N("ShaderNodeSeparateColor"); nt.links.new(t.outputs[0], s_.inputs[0]); maps.append((mp, seed))
        return s_.outputs[0]
    asp = h / w
    warp = cloud(0.45 * tiles[0], 0.45 * tiles[1] * asp, 0.31, uv.outputs["UV"])      # slow big pattern bends the plume
    off = M("MULTIPLY", M("SUBTRACT", warp, 0.5), M("MULTIPLY", V, sway * 9))
    x = M("ADD", M("SUBTRACT", U, 0.5), M("MULTIPLY", off, 0.42))
    wid = M("ADD", foot / 2, M("MULTIPLY", M("POWER", V, 0.75), (spread - foot) / 2))
    q = M("DIVIDE", x, wid)
    cv = N("ShaderNodeCombineXYZ"); nt.links.new(M("MULTIPLY", q, 0.22), cv.inputs[0]); nt.links.new(M("POWER", V, 0.8), cv.inputs[1])
    f = cloud(tiles[0], tiles[1] * asp * 0.55, 0.0, cv.outputs[0])
    side_ = M("SUBTRACT", 1.0, M("MINIMUM", M("MULTIPLY", q, q), 1.0))
    top = M("MULTIPLY", M("MINIMUM", M("MULTIPLY", V, 14.0), 1.0), M("POWER", M("SUBTRACT", 1.0, V), 1.25))
    d = remap(m, f, thr[0], thr[1], 0, 1)
    a = M("MULTIPLY", M("MULTIPLY", M("MULTIPLY", d, M("POWER", side_, 1.4)), top), dens)
    a = M("MINIMUM", a, 0.92)
    tr, em, mx, out = N("ShaderNodeBsdfTransparent"), N("ShaderNodeEmission"), N("ShaderNodeMixShader"), N("ShaderNodeOutputMaterial")
    em.inputs[0].default_value = (*rgb, 1); em.inputs[1].default_value = power
    nt.links.new(a, mx.inputs[0]); nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(em.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs[0])
    o = K.quad(w, h, (loc[0], loc[1], loc[2] + h / 2), m, (0, 0, turn), parent)
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = False

    def set_(u):
        for mp, seed in maps:
            mp.inputs["Location"].default_value = (seed, seed * 1.7 - (rise * u) % 1.0, 0)
    set_(0.0)
    return set_


def flame_mat(name="gasflame", tip=(0.10, 0.26, 1.0), base=(0.01, 0.06, 1.0), power=2.6, h=0.12):
    """Blue gas flame: bright thin edge, see-through middle, fading at the tip (object z from 0 to h)."""
    if name in K.MATS:
        return K.MATS[name]
    m = D.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    N = lambda k: nt.nodes.new(k)                                            # noqa: E731
    lw = N("ShaderNodeLayerWeight"); lw.inputs[0].default_value = 0.35
    tc = N("ShaderNodeTexCoord"); sp = N("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Object"], sp.inputs[0])
    z = remap(m, sp.outputs[2], 0, h, 0, 1)
    col = ramp(m, z, [(0.0, base), (0.45, tip), (1.0, (0.45, 0.42, 1.0))])
    a = _loop_math(m, "MULTIPLY", _loop_math(m, "ADD", 0.16, _loop_math(m, "MULTIPLY", lw.outputs["Facing"], 0.75)), remap(m, z, 0.35, 1.0, 1.0, 0.0))
    tr, em, mx, out = N("ShaderNodeBsdfTransparent"), N("ShaderNodeEmission"), N("ShaderNodeMixShader"), N("ShaderNodeOutputMaterial")
    em.inputs[1].default_value = power; nt.links.new(col, em.inputs[0])
    nt.links.new(a, mx.inputs[0]); nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(em.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs[0])
    K.MATS[name] = m
    return m


def burner(loc, r=0.30, n=22, flame=0.20, parent=None, lean=38, seed=1):
    """Brass gas burner with a ring of blue flames. Returns set(u), a flicker that loops."""
    g = K.empty(loc, parent)
    br = K.mat("burnerbrass", (0.70, 0.50, 0.22), 1, 0.36, wear=0.1, bump=(60, 0.1))
    K.lathe([(0, 0.0), (r * 0.72, 0.0), (r * 0.80, 0.02), (r * 0.80, 0.05), (r * 0.98, 0.06), (r, 0.075), (r, 0.105), (r * 0.90, 0.125), (r * 0.45, 0.135), (r * 0.40, 0.10), (0, 0.10)], m=br, parent=g, smooth=30)
    K.ring(K.cyl(0.011, 0.02, (0, 0, 0.095), K.mat("hole", (0.012, 0.012, 0.012), 0, 0.5), "X", 0, 12, parent=g), n, r, parent=g)
    prof = [(0.0, 0.0), (0.016, 0.006), (0.027, 0.04), (0.029, 0.075), (0.023, 0.125), (0.012, 0.17), (0.0, 0.20)]
    base = K.lathe(K.smooth_profile(prof, 5), m=flame_mat(h=0.20), seg=20, smooth=180, parent=g)
    rng = random.Random(seed); fl = []
    for k in range(n):
        q = base.copy(); K.link(q, g); a = TAU * k / n
        q.location = (r * 0.985 * math.cos(a), r * 0.985 * math.sin(a), 0.095)
        q.rotation_euler = (0, math.radians(lean + rng.uniform(-4, 4)), a)
        q.visible_shadow = False
        fl.append((q, rng.uniform(0.9, 1.1), rng.random() * TAU, rng.choice((3, 4, 5)), rng.random() * TAU, rng.choice((7, 8, 9))))
    D.objects.remove(base, do_unlink=True)
    lp = K.point((loc[0], loc[1] - r * 0.4, loc[2] + 0.2), 2.2, (0.16, 0.32, 1.0), 0.12)
    if parent:
        lp.parent = parent

    def set_(u):
        for q, s, p1, k1, p2, k2 in fl:
            z = s * (1 + 0.10 * math.sin(TAU * k1 * u + p1) + 0.07 * math.sin(TAU * k2 * u + p2)) * flame / 0.20
            q.scale = (flame / 0.20 * 1.15, flame / 0.20 * 1.15, z)
    set_(0)
    return set_


# ================================================================== ceiling fan
def fan_blade(m, r0, r1, parent, w=0.29):
    """Pressed aluminium blade along +x: slightly hollow, twisted, wider in the middle, round corners at the tip."""
    n, k = 46, 14
    secs = []
    for i in range(n + 1):
        t = i / n; t = t if t < 0.8 else 0.8 + 0.2 * math.sin((t - 0.8) / 0.2 * PI / 2)
        x = r0 + (r1 - r0) * t
        hw = w / 2 * (0.80 + 0.28 * math.sin(PI * min(1, t * 1.05) * 0.62))
        e = min(1, (1 - t) * (r1 - r0) / 0.11); hw *= 0.35 + 0.65 * math.sqrt(max(0, 1 - (1 - e) ** 2)) if e < 1 else 1     # rounded tip
        e = min(1, t * (r1 - r0) / 0.05); hw *= 0.80 + 0.20 * math.sqrt(max(0, 1 - (1 - e) ** 2)) if e < 1 else 1
        tw = math.radians(13 - 5 * t)
        up, dn = [], []
        for j in range(k + 1):
            q = -1 + 2 * j / k; y = q * hw; z = 0.022 * (1 - q * q) * (hw / (w / 2)) - 0.012 * (abs(q) > 0.93)
            c_, s_ = math.cos(tw), math.sin(tw)
            up.append((x, y * c_ - (z + 0.004) * s_, y * s_ + (z + 0.004) * c_)); dn.append((x, y * c_ - (z - 0.004) * s_, y * s_ + (z - 0.004) * c_))
        secs.append(up + dn[::-1])
    return K.loft(secs, m, parent=parent, smooth=50)


@prop("fan", loop=True, frames=72, ground=False, tags="Indian ceiling fan turning, three blades", cam=dict(dist=7.6, height=-3.3, look=(0, 0, 1.0)))
def fan():
    iv = K.mat("fanivory", (0.74, 0.70, 0.60), 0.0, 0.22, coat=1.0, coat_rough=0.05, wear=0.04)
    gd = K.mat("fangold", (0.86, 0.60, 0.26), 1, 0.20, wear=0.06)
    # canopy, down rod, lower canopy (do not turn)
    K.lathe(K.smooth_profile([(0.03, 1.60), (0.075, 1.585), (0.13, 1.64), (0.165, 1.74), (0.172, 1.80)], 8) + [(0.160, 1.80)], m=iv, smooth=60)
    K.torus(0.172, 0.008, (0, 0, 1.795), gd)
    K.cyl(0.027, 0.62, (0, 0, 1.36), iv, bevel=0.004)
    K.lathe(K.smooth_profile([(0.028, 1.235), (0.05, 1.23), (0.10, 1.185), (0.135, 1.13), (0.142, 1.105)], 8), m=iv, smooth=60)
    K.torus(0.142, 0.006, (0, 0, 1.107), gd)
    g = K.empty((0, 0, 0), name="rotor")
    # motor: two domed shells with a trim ring, decorated bottom cap
    K.lathe(K.smooth_profile([(0.10, 1.115), (0.19, 1.108), (0.265, 1.085), (0.300, 1.045), (0.305, 1.015)], 8) + [(0.312, 1.012), (0.312, 0.985), (0.305, 0.982)] +
            K.smooth_profile([(0.303, 0.980), (0.292, 0.945), (0.255, 0.915), (0.215, 0.905)], 8) + [(0.0, 0.905)], m=iv, parent=g, smooth=35)
    K.torus(0.312, 0.0085, (0, 0, 0.9985), gd, parent=g)
    K.torus(0.232, 0.006, (0, 0, 0.905), gd, parent=g)
    K.lathe(K.smooth_profile([(0.165, 0.905), (0.160, 0.880), (0.130, 0.845), (0.075, 0.822), (0.0, 0.816)], 8), m=iv, parent=g, smooth=60)
    K.torus(0.163, 0.007, (0, 0, 0.896), gd, parent=g); K.torus(0.092, 0.005, (0, 0, 0.8285), gd, parent=g)
    K.lathe([(0.030, 0.822), (0.030, 0.812), (0.022, 0.804), (0, 0.802)], m=gd, parent=g)
    st = K.steel()
    for k in range(3):
        b = K.empty((0, 0, 0.955), g); b.rotation_euler = (0, 0, TAU * k / 3 + 0.35)
        # blade iron: pressed plate from the motor to the blade
        prof = [(0.19, 0.062), (0.30, 0.040), (0.38, 0.044), (0.44, 0.085), (0.52, 0.095), (0.575, 0.080), (0.60, 0.040)]
        pts = [(x, w) for x, w in K.smooth_profile(prof, 6)] + [(x, -w) for x, w in K.smooth_profile(prof, 6)[::-1]]
        ir = K.extrude(pts, 0.016, iv, 0.005, (0, 0, -0.022), (math.radians(12), 0, 0), b)
        for x, y in ((0.475, 0.052), (0.475, -0.052), (0.552, 0.0)):
            K.lathe([(0, -0.012), (0.012, -0.010), (0.017, 0.0), (0.017, 0.006)], (x, y * 0.98, -0.031 + y * 0.21), st, parent=b, seg=24)
        for y in (-0.036, 0.036):
            K.lathe([(0, -0.012), (0.012, -0.010), (0.016, 0.0), (0.016, 0.006)], (0.245, y, -0.035 + y * 0.2), st, parent=b, seg=24)
        fan_blade(iv, 0.40, 1.42, b)
    fit_ring(1.22, (0, 0, 0.955)); under_light(230); K.area("under2", (3.5, -3.0, -1.5), (0, 0, 1), 1.4, 90, (0.8, 0.9, 1.0))

    def anim(u):
        spin(g, 2, -(u % 1.0) * TAU * 4, math.radians(5))
    return anim


# ================================================================== fridge
def lump(profile, m, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), scale=1.0, seg=40, n=6):
    o = K.lathe(K.smooth_profile(profile, n), m=m, seg=seg, smooth=180, parent=parent, loc=loc); o.rotation_euler = rot; o.scale = (scale,) * 3
    return o


def skin(name, a, b, scale=6.0, rough=0.28, coat=0.3, bump=0.03, sss=0.12):
    return mottled(name, [(0.35, a), (0.65, b)], scale, rough, bump, 90, coat=coat, sss=sss, sss_rgb=(1, 0.35, 0.2))


def tomato(loc, r, parent=None, turn=0.0, tilt=0.0):
    g = K.empty(loc, parent); g.rotation_euler = (tilt, 0, turn); g.scale = (r,) * 3
    red = skin("tomato", (0.52, 0.012, 0.008), (0.70, 0.045, 0.012), 2.2, 0.16, 0.6, 0.0)
    v, f = mesh_data(K.lathe(K.smooth_profile([(0, 0.62), (0.16, 0.70), (0.45, 0.80), (0.80, 0.60), (1.0, 0.05), (0.86, -0.50), (0.45, -0.78), (0, -0.82)], 7), seg=60, smooth=180), False)
    a = np.arctan2(v[:, 1], v[:, 0]); v[:, :2] *= (1 + 0.035 * np.cos(5 * a) * np.clip(np.hypot(v[:, 0], v[:, 1]), 0, 1))[:, None]
    fast(v, f, red, parent=g)
    gr = K.mat("calyx", (0.055, 0.17, 0.025), 0, 0.55)
    for k in range(5):
        a = TAU * k / 5
        K.tube([(0, 0, 0.67), (0.20 * math.cos(a), 0.20 * math.sin(a), 0.78), (0.46 * math.cos(a + 0.2), 0.46 * math.sin(a + 0.2), 0.86)], 0.055, gr, parent=g, radii=[1, 0.9, 0.15], res=4)
    K.tube([(0, 0, 0.62), (0.03, 0, 0.98)], 0.045, gr, parent=g, smooth_path=False)
    return g


def orange(loc, r, parent=None, m=None):
    o = K.sphere(r, loc, m or mottled("orange", [(0.3, (0.80, 0.20, 0.008)), (0.7, (0.90, 0.30, 0.015))], 3, 0.34, 0.25, 70, coat=0.3, sss=0.15), (1, 1, 0.94), parent, 48)
    K.cyl(r * 0.09, r * 0.05, (loc[0], loc[1], loc[2] + r * 0.93), K.mat("calyx", (0.055, 0.17, 0.025), 0, 0.55), verts=12, parent=parent)
    return o


def apple(loc, r, parent=None, turn=0.0, tilt=0.0):
    g = K.empty(loc, parent); g.rotation_euler = (tilt, 0, turn); g.scale = (r,) * 3
    lump([(0, 0.55), (0.14, 0.66), (0.42, 0.86), (0.80, 0.70), (0.98, 0.18), (0.86, -0.42), (0.52, -0.84), (0.22, -0.88), (0, -0.76)], skin("apple", (0.42, 0.010, 0.012), (0.62, 0.10, 0.03), 3.4, 0.15, 0.7, 0.0), g, seg=48)
    K.tube([(0, 0, 0.5), (0.05, 0, 0.9), (0.14, 0, 1.12)], 0.035, K.mat("stem_br", (0.13, 0.07, 0.03), 0, 0.7), parent=g, res=4)
    return g


def carrot(loc, L, r, parent=None, rot=(0, 0, 0)):
    g = K.empty(loc, parent); g.rotation_euler = rot
    pts = [(0, 0)]
    for i in range(26):
        t = i / 25; pts.append((r * (0.18 + 0.82 * t ** 0.55) * (1 + 0.03 * math.sin(i * 2.4)), L * t))
    pts += [(r * 0.7, L * 1.02), (0, L * 1.015)]
    K.lathe(pts, m=skin("carrot", (0.80, 0.17, 0.012), (0.88, 0.25, 0.02), 5, 0.38, 0.2, 0.1), seg=32, smooth=120, parent=g)
    for k in range(4):
        a = TAU * k / 4
        K.tube([(0, 0, L), (0.02 * math.cos(a), 0.02 * math.sin(a), L + r * 1.6), (0.05 * math.cos(a), 0.05 * math.sin(a), L + r * 3)], r * 0.13, K.mat("greenstem", (0.10, 0.27, 0.035), 0, 0.5), parent=g, res=4)
    return g


def leafy(loc, r, parent=None, n=150, seed=1, rgb=((0.05, 0.17, 0.018), (0.13, 0.33, 0.045)), up=0.9):
    """Bunch of leaves (coriander, spinach, cabbage)."""
    rng = np.random.default_rng(seed)
    k = 7; V, F = [], []
    for i in range(k + 1):
        t = i / k; w = 0.42 * math.sin(PI * (t * 0.9 + 0.08)) ** 0.8
        for j in (-1, -0.5, 0, 0.5, 1):
            V.append((t, j * w * (1 + 0.18 * math.sin(i * 2.6)), 0.22 * abs(j) * w + 0.25 * t * t + 0.05 * math.sin(i * 2 + j * 3)))
    for i in range(k):
        for j in range(4):
            a = i * 5 + j; F.append((a, a + 1, a + 6, a + 5))
    m = skin("leaf%d" % seed, *rgb, 9, 0.42, 0.15, 0.1, 0.0)
    th = rng.random(n) * TAU; el = np.arccos(rng.random(n) * up)
    d = np.stack([np.sin(el) * np.cos(th), np.sin(el) * np.sin(th), np.cos(el)], 1)
    P = np.array(loc) + d * (r * (0.25 + 0.55 * rng.random((n, 1)))) * (1, 1, 0.75)
    rot = np.stack([rng.uniform(-0.6, 0.6, n), -(PI / 2 - el) + rng.uniform(-0.5, 0.5, n), th + rng.uniform(-0.5, 0.5, n)], 1)
    return swarm((np.array(V, np.float32), np.array(F)), places(P, r * rng.uniform(0.40, 0.70, n), rot), m, True, parent)


def water_mat():
    return K.mat("waterin", (0.80, 0.92, 0.98), 0, 0.0, trans=1.0, ior=1.33)


def bottle(loc, r, h, liquid, cap, parent=None, label=None, clear=True):
    """Plastic bottle with cap: filled with a coloured drink (one closed skin, quick to render)."""
    g = K.empty(loc, parent)
    p = [(0, 0.02 * h), (r * 0.6, 0.0), (r * 0.94, 0.012 * h), (r, 0.05 * h)]
    p += [(r * (1 - 0.035 * (i % 2)), h * (0.09 + 0.055 * i)) for i in range(4)] if not label else []
    p += [(r, 0.34 * h), (r, 0.60 * h), (r * 0.93, 0.68 * h), (r * 0.62, 0.80 * h), (r * 0.40, 0.87 * h), (r * 0.38, 0.92 * h)]
    K.lathe(p, m=liquid, parent=g, seg=48, smooth=50)
    K.lathe([(r * 0.46, 0.90 * h), (r * 0.46, 0.985 * h), (r * 0.42, h), (0, h)], m=cap, parent=g, seg=48)
    K.torus(r * 0.45, r * 0.05, (0, 0, 0.888 * h), cap, parent=g, seg=40)
    if label:
        o = K.lathe([(r * 1.012, 0.30 * h), (r * 1.012, 0.62 * h)], m=label, parent=g, seg=64)
        wrap(o, 0.30 * h, 0.62 * h, 2)
    return g


def wrap(o, z0, z1, rep=1, mid=-PI / 2):
    """Label wrapped round a lathed shape; its picture repeats rep times and is centred at angle mid."""
    me = o.data; uv = me.uv_layers.new(name="uv").data
    for p in me.polygons:
        c = Vector((0, 0, 0))
        for i in p.vertices:
            c += me.vertices[i].co
        a0 = math.atan2(c.y, c.x)
        for li in p.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co; a = math.atan2(v.y, v.x)
            a = a0 + (a - a0 + PI) % TAU - PI
            uv[li].uv = ((a - mid) / TAU * rep + 0.5, (v.z - z0) / (z1 - z0))
    for m in me.materials:
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE":
                n.extension = "REPEAT"
    return o


def dabba(loc, r, h, parent=None):
    """Steel storage box with lid."""
    g = K.empty(loc, parent); s = brush("dabba", (0.56, 0.565, 0.58), 0.20, "Z", 0.5, 0.06, 0.4, 0.02)
    K.lathe([(0, 0.0), (r * 0.92, 0.0), (r, 0.015), (r, h * 0.70), (r * 1.03, h * 0.70), (r * 1.03, h * 0.94), (r * 0.96, h * 0.985), (r * 0.5, h), (0, h)], m=s, parent=g, seg=72, smooth=35)
    for z in (0.30, 0.36):
        K.torus(r * 0.998, 0.004, (0, 0, h * z), s, parent=g, seg=64)
    return g


def carton(loc, w, d, h, label, parent=None, rot=0.0):
    """Gable-top drink carton."""
    g = K.empty(loc, parent); g.rotation_euler = (0, 0, rot)
    wh = K.mat("card", (0.80, 0.80, 0.78), 0, 0.42, wear=0.05)
    side([(-d / 2, 0), (d / 2, 0), (d / 2, h * 0.76), (0.012, h * 0.93), (0.012, h), (-0.012, h), (-0.012, h * 0.93), (-d / 2, h * 0.76)], w, wh, 0.006, parent=g)
    K.quad(w * 0.985, h * 0.42, (0, -d / 2 - 0.001, h * 0.42), label, parent=g)
    q = K.quad(d * 0.97, h * 0.42, (-w / 2 - 0.001, 0, h * 0.42), label, (0, 0, -PI / 2), parent=g)
    return g


def eggs(loc, nx, ny, r, parent=None):
    m = skin("egg", (0.62, 0.40, 0.26), (0.70, 0.49, 0.34), 3, 0.42, 0.05, 0.05)
    base = mesh_data(lump([(0, -0.9), (0.55, -0.72), (0.88, -0.2), (0.90, 0.15), (0.70, 0.70), (0.36, 1.05), (0, 1.17)], None, seg=28, n=4), False)
    P = [(loc[0] + (i - (nx - 1) / 2) * r * 2.25, loc[1] + (j - (ny - 1) / 2) * r * 2.25, loc[2] + r * 0.9) for i in range(nx) for j in range(ny)]
    return swarm(base, places(P, r), m, True, parent)


@prop("fridge", swing=5, yaw=28, tags="double door fridge, lower door open, food and light inside", cam=dict(dist=9.5, height=1.95, look=(0, 0, 1.0)))
def fridge():
    W, H, yb, yf = 0.98, 2.02, 0.44, -0.30                   # yf = front edge of the cabinet; the doors hang in front of it
    zmid = 1.42                                              # gap between the two compartments
    body = K.mat("fr_side", (0.17, 0.175, 0.185), 0.6, 0.38, wear=0.05, coat=0.2)
    door = brush("fr_door", (0.40, 0.405, 0.42), 0.34, "Z", 0.8, 0.05, 0.45, 0.004, coat=0.12)
    lin = K.mat("fr_liner", (0.80, 0.815, 0.83), 0, 0.30, wear=0.04, coat=0.2)
    blk = K.black_plastic(); gask = K.mat("gasket_g", (0.42, 0.43, 0.44), 0, 0.6)
    t = 0.05; yc, dy = (yb + yf) / 2, yb - yf
    # cabinet: outer skin and white liner
    for s in (-1, 1):
        K.box(t, dy, H - 0.06, (s * (W / 2 - t / 2), yc, H / 2 + 0.03), body, 0.012)
        K.box(0.012, dy - 0.02, H - 0.16, (s * (W / 2 - t - 0.004), yc, H / 2 + 0.03), lin, 0.004)
    K.box(W, dy, t, (0, yc, H - t / 2), body, 0.012); K.box(W, dy, 0.10, (0, yc, 0.11), body, 0.012)
    K.box(W - 0.02, 0.05, H - 0.08, (0, yb - 0.025, H / 2 + 0.02), body, 0.01)
    K.box(W - 0.10, 0.03, H - 0.2, (0, yb - 0.075, H / 2 + 0.02), lin, 0.01)
    K.box(W - 0.09, dy - 0.02, 0.09, (0, yc, zmid), lin, 0.012)
    K.box(W - 0.10, dy - 0.03, 0.02, (0, yc, 0.168), lin, 0.006)
    for x in (-0.38, 0.38):
        K.cyl(0.035, 0.05, (x, yf + 0.05, 0.03), blk, verts=32); K.cyl(0.035, 0.05, (x, yb - 0.08, 0.03), blk, verts=32)
    K.box(W - 0.06, 0.03, 0.05, (0, yf + 0.02, 0.085), blk, 0.008)
    # freezer door (closed)
    def panel(w, h, g, zc):
        front(K.rrect_pts(w, h, 0.028, 6), 0.075, door, 0.016, (0, -0.0375 - 0.012, zc), g, seg=4)
        front(K.rrect_pts(w - 0.03, h - 0.03, 0.02, 4), 0.022, gask, 0.004, (0, -0.004, zc), g)
    fz = K.empty((0, yf, 0)); panel(W, H - zmid - 0.012, fz, (H + zmid + 0.012) / 2)

    def grip(g, z, h):                                       # long bar handle on two posts
        x = -W / 2 + 0.085
        K.rbox(0.030, 0.026, h, 0.012, (x, -0.165, z), K.chrome(), 0.004, parent=g)
        for q in (-1, 1):
            K.box(0.026, 0.07, 0.040, (x, -0.125, z + q * (h / 2 - 0.05)), K.chrome(), 0.007, parent=g)
    grip(fz, 1.70, 0.40)
    K.text("FROST FREE", 0.040, 0.003, K.mat("fr_ink", (0.03, 0.032, 0.036), 0.3, 0.4), (0.25, -0.0895, 1.94), parent=fz)
    K.quad(0.125, 0.175, (0.36, -0.0885, 1.55), pic("star", 0.35), parent=fz)
    # fridge door, open: hinge at the right front corner
    hz = K.empty((W / 2, yf - 0.02, 0)); dr = K.empty((-W / 2, 0.0, 0), hz)
    h2 = zmid - 0.012 - 0.17; zc = (zmid - 0.012 + 0.17) / 2
    panel(W, h2, dr, zc); grip(dr, 1.03, 0.52)
    # inside of the door: liner with raised rim and racks
    front(K.rrect_pts(W - 0.10, h2 - 0.09, 0.05, 6), 0.05, lin, 0.014, (0, 0.022, zc), dr)
    front(K.rrect_pts(W - 0.12, h2 - 0.11, 0.05, 6), 0.075, lin, 0.016, (0, 0.040, zc), dr, [K.rrect_pts(W - 0.22, h2 - 0.21, 0.045, 6)])
    clear = K.mat("rackclear", (0.72, 0.84, 0.90), 0, 0.08, alpha=0.20, coat=0.8)
    trim = K.mat("racktrim", (0.70, 0.78, 0.84), 0, 0.2, coat=0.5)
    racks = [(0.255, 0.150), (0.70, 0.115), (1.06, 0.10)]
    for z, hr in racks:
        K.box(W - 0.21, 0.175, 0.014, (0, 0.145, z), clear, 0.004, parent=dr)
        K.box(W - 0.19, 0.012, hr, (0, 0.232, z + hr / 2 - 0.01), clear, 0.004, parent=dr)
        K.box(W - 0.185, 0.018, 0.018, (0, 0.232, z + hr - 0.01), trim, 0.006, parent=dr)
        for s in (-1, 1):
            K.box(0.014, 0.175, hr, (s * (W / 2 - 0.10), 0.145, z + hr / 2 - 0.01), clear, 0.004, parent=dr)
    wat = K.mat("petwater", (0.42, 0.66, 0.80), 0, 0.05, trans=0.55, ior=1.3, coat=1.0); blue = K.plastic("capblue", (0.02, 0.16, 0.55))
    oj = K.mat("ojuice", (0.90, 0.36, 0.015), 0, 0.10, coat=1.0, sss=0.2); cola = K.mat("coladrink", (0.045, 0.012, 0.006), 0, 0.06, coat=1.0)
    ket = K.mat("ketchup", (0.45, 0.012, 0.006), 0, 0.14, coat=1.0)
    flip = K.empty((0, 0.14, 0), dr); flip.rotation_euler = (0, 0, PI)          # things on the door face into the fridge
    x = [-0.29, -0.13, 0.04, 0.20, 0.32]
    bottle((x[0], 0, 0.262), 0.072, 0.40, wat, blue, flip); bottle((x[1], 0, 0.262), 0.072, 0.40, wat, blue, flip)
    bottle((x[2], 0, 0.262), 0.066, 0.36, oj, K.plastic("caporange", (0.85, 0.25, 0.02)), flip, pic("juice", 0.3))
    carton((0.21, 0.0, 0.262), 0.13, 0.12, 0.34, pic("milk", 0.4), flip)
    bottle((-0.30, 0, 0.71), 0.050, 0.27, ket, K.plastic("capred", (0.60, 0.02, 0.015)), flip); bottle((-0.17, 0, 0.71), 0.050, 0.27, cola, K.plastic("capred", (0.60, 0.02, 0.015)), flip)
    for i, rgb in enumerate(((0.62, 0.30, 0.02), (0.36, 0.04, 0.02), (0.42, 0.44, 0.05))):            # jam and pickle jars
        X = -0.02 + i * 0.145
        K.lathe([(0, 0), (0.052, 0), (0.060, 0.012), (0.060, 0.115), (0.050, 0.135)], (X, 0, 0.71), K.mat(f"jam{i}", rgb, 0, 0.08, coat=1.0, sss=0.1), parent=flip, seg=40, smooth=40)
        K.cyl(0.056, 0.035, (X, 0, 0.71 + 0.150), K.gold() if i != 1 else K.plastic("capred", (0.60, 0.02, 0.015)), bevel=0.006, verts=40, parent=flip)
    eggs((0, 0, 1.075), 6, 1, 0.045, flip)
    # inside: glass shelves with trim, vegetable box
    gl = K.mat("shelfglass", (0.55, 0.74, 0.72), 0, 0.05, alpha=0.28, coat=1.0)
    zs = [0.545, 0.80, 1.075]
    for z in zs:
        K.box(W - 0.13, dy - 0.16, 0.014, (0, yc - 0.0, z), gl, 0.003)
        K.box(W - 0.125, 0.022, 0.030, (0, yf + 0.075, z), trim, 0.007)
        for s in (-1, 1):
            K.box(0.022, dy - 0.18, 0.018, (s * (W / 2 - 0.068), yc, z - 0.016), lin, 0.005)
    # drawer: clear front
    bx = K.mat("crisper", (0.70, 0.84, 0.88), 0, 0.10, alpha=0.11, coat=0.8)
    K.box(W - 0.16, 0.014, 0.27, (0, yf + 0.075, 0.335), bx, 0.005); K.box(W - 0.15, 0.028, 0.035, (0, yf + 0.070, 0.478), trim, 0.009)
    K.box(0.26, 0.016, 0.020, (0, yf + 0.052, 0.455), trim, 0.006)
    for s in (-1, 1):
        K.box(0.012, dy - 0.2, 0.26, (s * (W / 2 - 0.085), yc, 0.33), bx, 0.004)
    y0 = yf + 0.16
    for X, Y, r, tu in ((-0.33, y0, 0.072, 0), (-0.185, y0 - 0.01, 0.070, 1), (-0.26, y0 + 0.05, 0.072, 2)):
        tomato((X, Y, 0.245 + (0.10 if Y > y0 + 0.02 else 0)), r, None, tu, 0.2)
    for i in range(4):
        carrot((0.00 + 0.055 * (i % 2), y0 + 0.02 + 0.03 * i, 0.215 + 0.045 * i), 0.27, 0.036, None, (PI / 2 + 0.1, 0.05, 1.35 + 0.08 * i))
    leafy((0.29, y0 + 0.04, 0.24), 0.155, n=170, seed=2)
    # shelves: steel boxes, milk, curd, fruit bowl
    y1 = yf + 0.24
    dabba((-0.28, y1, zs[0] + 0.008), 0.125, 0.155); dabba((0.02, y1 + 0.05, zs[0] + 0.008), 0.135, 0.185)
    carton((0.285, y1 + 0.02, zs[0] + 0.008), 0.135, 0.125, 0.225, pic("milk", 0.4), None, 0.1)
    wb = K.mat("bowlwhite", (0.80, 0.80, 0.78), 0, 0.12, coat=1)
    K.lathe(K.smooth_profile([(0.06, 0.0), (0.075, 0.012), (0.15, 0.05), (0.205, 0.105)], 6) + [(0.198, 0.108)] + K.smooth_profile([(0.19, 0.10), (0.14, 0.055), (0.06, 0.02), (0, 0.018)], 6), (-0.19, y1 + 0.02, zs[1] + 0.008), wb, smooth=60)
    for X, Y, Z, k in ((-0.27, -0.03, 0.105, "a"), (-0.13, -0.06, 0.105, "o"), (-0.17, 0.07, 0.105, "a"), (-0.29, 0.08, 0.10, "o"), (-0.20, 0.0, 0.175, "o")):
        apple((X, y1 + 0.02 + Y, zs[1] + Z), 0.072, None, X * 9, 0.3) if k == "a" else orange((X, y1 + 0.02 + Y, zs[1] + Z), 0.070)
    dabba((0.17, y1 + 0.03, zs[1] + 0.008), 0.10, 0.12); bottle((0.335, y1, zs[1] + 0.008), 0.055, 0.235, oj, K.plastic("caporange", (0.85, 0.25, 0.02)))
    # top shelf: water, pot of curd, cake box
    dabba((-0.29, y1 + 0.03, zs[2] + 0.008), 0.115, 0.16)
    K.lathe(K.smooth_profile([(0.07, 0.0), (0.12, 0.03), (0.135, 0.08), (0.105, 0.125), (0.118, 0.150)], 6), (0.0, y1 + 0.02, zs[2] + 0.008), mottled("clay", [(0.35, (0.36, 0.13, 0.055)), (0.65, (0.46, 0.19, 0.085))], 7, 0.75, 0.2), smooth=70)
    K.cyl(0.108, 0.012, (0.0, y1 + 0.02, zs[2] + 0.145), K.mat("curd", (0.84, 0.82, 0.76), 0, 0.3, sss=0.2), verts=64)
    for i in range(3):
        carton((0.20 + 0.085 * i, y1 + 0.02, zs[2] + 0.008), 0.075, 0.075, 0.185, pic("juice", 0.4), None, 0.04 * (i - 1))
    # light: LED panel at the top and in the back wall
    K.box(0.44, 0.12, 0.014, (0, yf + 0.20, zmid - 0.050), K.glow("frled", (0.90, 0.96, 1.0), 6), 0.004)
    K.box(0.020, 0.010, 0.74, (-0.37, yb - 0.094, 0.95), K.glow("frled2", (0.90, 0.96, 1.0), 3.5), 0.003); K.box(0.020, 0.010, 0.74, (0.37, yb - 0.094, 0.95), K.glow("frled2", (0.90, 0.96, 1.0), 3.5), 0.003)
    for z, p in ((1.33, 2.4), (0.99, 1.1), (0.72, 1.0), (0.47, 1.1)):
        a = K.area("in", (0, yf + 0.10, z), (0, yb, z - 0.16), 0.62, p, (0.93, 0.97, 1.0), sy=0.05, reflect=False)

    def anim(u):
        hz.rotation_euler = (0, 0, math.radians(84 + 26 * ease(u)))
    return anim


# ================================================================== microwave oven
def rice_grain():
    """One cooked grain: long, slightly bent, blunt ends."""
    V, F = [], []
    n, k = 6, 6
    for i in range(n + 1):
        t = -1 + 2 * i / n; r = 0.30 * math.sqrt(max(0.05, 1 - abs(t) ** 3.2)); b = 0.10 * t * t
        for j in range(k):
            a = TAU * j / k; V.append((t, b + r * math.cos(a), r * math.sin(a)))
    for i in range(n):
        for j in range(k):
            F.append((i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j))
    for e in (0, n):
        c = len(V); V.append(((-1.12 if e == 0 else 1.12), 0.10, 0))
        for j in range(k):
            F.append((e * k + (j + 1) % k, e * k + j, c, c))
    v = np.array(V, np.float32); tri = []
    for f in F:
        tri.append((f[0], f[1], f[2]))
        if f[2] != f[3]:
            tri.append((f[0], f[2], f[3]))
    return v, np.array(tri)


def rice(height, R, n, parent=None, loc=(0, 0, 0), L=0.030, seed=4, layers=2):
    """Heap of cooked rice: grains lying on a dome height(r) of radius R."""
    rng = np.random.default_rng(seed)
    m = K.mat("rice", (0.80, 0.775, 0.70), 0, 0.42, sss=0.35, sss_rgb=(0.9, 0.75, 0.5), wear=0.05)
    r = R * np.sqrt(rng.random(n)); a = rng.random(n) * TAU
    bump = 0.035 * (np.sin(9 * r / R * np.cos(a) + 1) * np.cos(7 * r / R * np.sin(a)))
    f = np.vectorize(height)
    z = f(r) + bump * R - rng.random(n) * L * 0.5 * layers
    slope = -(f(r + 0.01) - f(np.maximum(0, r - 0.01))) / 0.02
    rot = np.stack([rng.uniform(-PI, PI, n), rng.normal(0, 0.45, n) + 0.0 * slope, rng.random(n) * TAU], 1)
    pos = np.stack([loc[0] + r * np.cos(a), loc[1] + r * np.sin(a), loc[2] + z], 1)
    g = swarm(rice_grain(), places(pos, L * rng.uniform(0.85, 1.12, n), rot), m, True, parent)
    prof = [(R * i / 24, height(R * i / 24) - L * 0.9) for i in range(24, -1, -1)]
    K.lathe([(max(0, x), z_) for x, z_ in prof], loc, m, 64, parent=parent, smooth=180)
    return g


def curry(name, dark, light, oil=(0.75, 0.22, 0.01)):
    """Glossy thick gravy with spots of oil."""
    if name in K.MATS:
        return K.MATS[name]
    m = mottled(name, [(0.34, dark), (0.52, light), (0.62, light), (0.66, oil)], 7, 0.30, 0.8, 26, coat=0.35, sss=0.0)
    return m


@prop("microwave", loop=True, frames=120, yaw=-15, tags="microwave oven, lit inside, food on the turning plate", cam=dict(dist=9, height=1.75, look=(0, 0, 0.6)))
def microwave():
    W, H, dep = 2.0, 1.16, 1.36
    yf = -dep / 2
    shell = K.mat("mw_side", (0.10, 0.104, 0.112), 0.5, 0.42, wear=0.05, coat=0.15)
    steel = brush("mw_front", (0.48, 0.485, 0.50), 0.25, "X", 0.8, 0.06, 0.5, 0.03)
    blk = K.black_plastic(); z0 = 0.05
    xw, ww = -0.235, 1.49                                    # door centre and width
    hole = shift(K.rrect_pts(1.10, 0.72, 0.05), xw, 0.02)
    # outer case: a sleeve so the inside is really hollow
    zc = z0 + H / 2
    front(K.rrect_pts(W, H, 0.035, 6), dep - 0.10, shell, 0.012, (0, 0.05, zc), None, [shift(K.rrect_pts(1.30, 0.90, 0.05), xw, 0.02)])
    front(K.rrect_pts(W - 0.03, H - 0.03, 0.03, 6), 0.02, blk, 0.004, (0, yf + 0.095, zc), None, [hole])
    for x in (-0.8, 0.8):
        for y in (-0.5, 0.5):
            K.cyl(0.05, z0 + 0.01, (x, y, z0 / 2), blk, verts=32)
    # vents on the left side, seen at an angle
    for i in range(12):
        for j in range(2):
            K.rbox(0.020, 0.16, 0.012, 0.0095, (-W / 2 - 0.0015, -0.05 + i * 0.042, zc + 0.30 - j * 0.20), blk, 0.002, (0, PI / 2, 0)).rotation_euler = (PI / 2, 0, PI / 2)
    # cavity
    cav = K.mat("mw_cavity", (0.62, 0.60, 0.555), 0.0, 0.34, wear=0.05, coat=0.2)
    cw, ch, cy0, cy1 = 1.24, 0.84, yf + 0.10, 0.50
    cz = zc + 0.02
    K.box(cw, 0.02, ch, (xw, cy1, cz), cav, 0.004)
    for s in (-1, 1):
        K.box(0.02, cy1 - cy0, ch, (xw + s * cw / 2, (cy0 + cy1) / 2, cz), cav, 0.004); K.box(cw, cy1 - cy0, 0.02, (xw, (cy0 + cy1) / 2, cz + s * ch / 2), cav, 0.004)
    for i in range(7):                                       # lamp and vent holes in the right wall and at the back
        for j in range(5):
            K.cyl(0.013, 0.006, (xw - 0.14 + i * 0.047, cy1 - 0.011, cz + 0.17 + j * 0.047 - 0.05), K.mat("hole", (0.012, 0.012, 0.012), 0, 0.5), "Y", 0, 14)
    K.rbox(0.20, 0.30, 0.012, 0.02, (xw + cw / 2 - 0.016, 0.05, cz + 0.12), K.mat("mica", (0.60, 0.50, 0.34), 0, 0.5), 0.003, (0, PI / 2, 0))
    K.rbox(0.10, 0.10, 0.01, 0.03, (xw - 0.44, 0.2, cz + ch / 2 - 0.012), K.glow("mwlamp", (1.0, 0.80, 0.50), 14), 0.002)
    # turning plate with food
    pl = K.empty((xw - 0.03, -0.12, cz - ch / 2 + 0.035))
    gls = K.mat("mwglass", (0.70, 0.82, 0.82), 0, 0.06, alpha=0.42, coat=1.0)
    K.lathe([(0, 0.0), (0.30, 0.0), (0.42, 0.006), (0.475, 0.030), (0.482, 0.036), (0.476, 0.042), (0.42, 0.018), (0.30, 0.012), (0, 0.012)], m=gls, parent=pl, smooth=50, seg=96)
    for r in (0.12, 0.22, 0.32):
        K.torus(r, 0.004, (0, 0, 0.012), gls, parent=pl, seg=96)
    for k in range(3):
        K.box(0.30, 0.012, 0.006, (0.25 * math.cos(TAU * k / 3), 0.25 * math.sin(TAU * k / 3), 0.013), gls, 0.002, rot=(0, 0, TAU * k / 3), parent=pl)
    cer = K.mat("mw_bowl", (0.80, 0.79, 0.76), 0, 0.13, coat=1)
    bowl = K.empty((0.0, 0.0, 0.016), pl); bowl.scale = (1.18,) * 3
    K.lathe([(0, 0.0), (0.13, 0.0), (0.135, 0.018), (0.12, 0.03)] + K.smooth_profile([(0.14, 0.035), (0.24, 0.085), (0.30, 0.17), (0.318, 0.235)], 8) + [(0.312, 0.242), (0.304, 0.235)] +
            K.smooth_profile([(0.285, 0.17), (0.22, 0.095), (0.10, 0.05), (0, 0.045)], 8), m=cer, parent=bowl, smooth=50)
    K.torus(0.309, 0.006, (0, 0, 0.226), K.mat("bluerim", (0.02, 0.10, 0.36), 0, 0.15, coat=1), parent=bowl)
    rice(lambda r: 0.185 + 0.115 * math.cos(min(1, r / 0.285) * PI / 2) ** 0.8, 0.285, 2600, bowl, L=0.021)
    v = K.lathe(K.smooth_profile([(0.0, 0.330), (0.06, 0.325), (0.115, 0.298), (0.150, 0.262), (0.145, 0.24)], 6), (0.09, -0.05, -0.008), curry("gravy1", (0.17, 0.020, 0.003), (0.32, 0.050, 0.006), (0.55, 0.13, 0.01)), 64, parent=bowl, smooth=180)
    K.displace(v, 0.03, 0.09)
    rng = random.Random(7)
    for k in range(9):
        a, r = rng.random() * TAU, 0.10 * math.sqrt(rng.random())
        K.box(0.045, 0.045, 0.045, (0.09 + r * math.cos(a), -0.05 + r * math.sin(a), 0.322 - r * 0.3), skin("paneer", (0.78, 0.70, 0.52), (0.82, 0.55, 0.25), 8, 0.35, 0.3, 0.1), 0.012, rot=(rng.random(), rng.random(), rng.random()), parent=bowl)
    leafy((0.08, -0.05, 0.325), 0.055, bowl, 26, 5)
    # door: steel frame, dark see-through window with its metal mesh, handle
    d = K.empty((xw, yf + 0.03, zc))
    front(K.rrect_pts(ww, H - 0.03, 0.03, 6), 0.09, steel, 0.012, (0, 0, 0), d, [shift(K.rrect_pts(1.12, 0.76, 0.05), 0.0, 0.02)])
    front(K.rrect_pts(1.16, 0.80, 0.06), 0.06, blk, 0.006, (0, 0.012, 0.02), d, [K.rrect_pts(1.05, 0.69, 0.05)])
    win = K.D.materials.new("mwwindow"); win.use_nodes = True
    b = _bsdf(win); b.inputs["Base Color"].default_value = (0.004, 0.004, 0.005, 1); b.inputs["Roughness"].default_value = 0.04; b.inputs["Coat Weight"].default_value = 1
    b.inputs["Alpha"].default_value = 0.20
    K.box(1.14, 0.010, 0.78, (0, -0.022, 0.02), win, 0.002, parent=d)
    mesh = K.D.materials.new("mwmesh"); mesh.use_nodes = True              # sheet metal full of tiny holes
    bm = _bsdf(mesh); bm.inputs["Base Color"].default_value = (0.03, 0.03, 0.03, 1); bm.inputs["Roughness"].default_value = 0.5
    tc = _new(mesh, "ShaderNodeTexCoord"); vo = _new(mesh, "ShaderNodeTexVoronoi", Scale=72.0, Randomness=0.0); vo.voronoi_dimensions = "2D"
    mp = _new(mesh, "ShaderNodeMapping"); mp.inputs["Rotation"].default_value = (PI / 2, 0, 0)
    _wire(mesh, tc.outputs["Object"], mp.inputs[0]); _wire(mesh, mp.outputs[0], vo.inputs["Vector"])
    _wire(mesh, remap(mesh, vo.outputs["Distance"], 0.34, 0.50, 0.0, 0.62), bm.inputs["Alpha"])
    K.quad(1.10, 0.74, (0, 0.016, 0.02), mesh, parent=d)
    for q in (-1, 1):
        K.box(0.034, 0.075, 0.05, (0.655, -0.075, 0.02 + q * 0.36), K.chrome(), 0.01, parent=d)
    K.rbox(0.045, 0.036, 0.92, 0.017, (0.655, -0.122, 0.02), K.chrome(), 0.006, parent=d)
    # control panel
    pw = W - 0.03 - ww - 0.012; px = xw + ww / 2 + 0.008 + pw / 2
    front(K.rrect_pts(pw, H - 0.03, 0.03, 6), 0.09, blk, 0.012, (px, yf + 0.03, zc))
    K.quad(pw - 0.05, (pw - 0.05) * 2.5, (px, yf - 0.0165, zc + 0.0), pic("microwave", 0.12, 1.0, coat=1.0, alpha=False))
    K.area("mwin", (xw - 0.3, 0.05, cz + 0.36), (xw + 0.05, -0.1, cz - 0.3), 0.30, 7, (1.0, 0.80, 0.54), reflect=False)
    K.area("mwin2", (xw + 0.1, -0.52, cz + 0.33), (xw, 0.0, cz - 0.3), 0.5, 3.2, (1.0, 0.84, 0.62), sy=0.1, reflect=False)

    def anim(u):
        pl.rotation_euler = (0, 0, TAU * (u % 1.0) + 1.9)
    return anim


# ================================================================== split AC, indoor unit
@prop("ac", loop=True, frames=96, yaw=-22, ground=False, tags="split AC indoor unit, louvre moving, 24 degrees", cam=dict(dist=9, height=0.15, look=(0, 0, 1.0)))
def ac():
    soft_rim(); W = 2.1; g = K.empty((0, 0, 0.70))
    w = soft_white("acwhite", (0.78, 0.785, 0.79), 0.20, 0.6)
    w2 = soft_white("acwhite2", (0.70, 0.71, 0.72), 0.32, 0.2)
    dark = K.mat("acdark", (0.030, 0.033, 0.038), 0, 0.5)
    fr = K.smooth_profile([(-0.130, 0.625), (-0.195, 0.590), (-0.228, 0.500), (-0.243, 0.360), (-0.240, 0.215)], 8)
    # body with the air outlet cut out of the lower front edge
    out = [(0.215, 0.615), (0.10, 0.628)] + fr + [(-0.226, 0.182), (-0.150, 0.176), (0.045, 0.150), (0.095, 0.050), (0.098, 0.004), (0.170, 0.0), (0.215, 0.05)]
    side(out, W - 0.10, w, 0.006, parent=g)
    full = [(0.215, 0.615), (0.10, 0.628)] + fr + K.smooth_profile([(-0.235, 0.170), (-0.200, 0.095), (-0.110, 0.030), (0.02, 0.003), (0.10, 0.0)], 6) + [(0.170, 0.0), (0.215, 0.05)]
    for s in (-1, 1):
        side(full, 0.055, w, 0.020, (s * (W / 2 - 0.0275), 0, 0), g)
    # front panel: a separate thin shell with a seam all round
    pan = [(y - 0.012, z) for y, z in fr[3:]] + [(y, z) for y, z in fr[3:][::-1]]
    side(pan, W - 0.12, w, 0.004, parent=g)
    K.box(W - 0.12, 0.006, 0.012, (0, -0.2555, 0.238), K.mat("acstrip", (0.62, 0.63, 0.66), 1, 0.16), 0.002, parent=g)
    # air inlet on top
    for i in range(11):
        K.box(W - 0.22, 0.010, 0.02, (0, 0.17 - i * 0.026, 0.630), w2, 0.003, parent=g)
    # outlet: dark duct, upright vanes, blower drum behind
    K.box(W - 0.13, 0.012, 0.15, (0, 0.045, 0.095), dark, 0, rot=(0.45, 0, 0), parent=g)
    side([(-0.215, 0.178), (0.05, 0.155), (0.05, 0.148), (-0.215, 0.170)], W - 0.13, dark, 0, parent=g)
    v = K.box(0.007, 0.085, 0.105, (0, 0, 0), K.mat("acvane", (0.20, 0.21, 0.225), 0, 0.45), 0.003, parent=g)
    vanes = K.copies(v, [((-0.90 + i * 0.10, -0.035, 0.108), (0.4, 0, 0)) for i in range(19)]); D.objects.remove(v, do_unlink=True)
    # louvre: long curved flap turning about its back edge
    lv = K.empty((0, 0.030, 0.048), g)
    arc = K.smooth_profile([(-0.238, 0.112), (-0.208, 0.050), (-0.130, -0.010), (-0.030, -0.034), (0.020, -0.034)], 7)
    side(arc + [(y + 0.004, z + 0.013) for y, z in arc[::-1]], W - 0.135, w, 0.004, parent=lv)
    lv2 = K.empty((0, -0.095, 0.118), g)
    side(K.superellipse(0.062, 0.007, 2.2, 28), W - 0.16, w2, 0.002, parent=lv2)
    # display behind the panel, receiver window
    front(shift(K.rrect_pts(0.34, 0.165, 0.03), 0.70, 0.350), 0.006, K.mat("acdisp", (0.012, 0.014, 0.018), 0, 0.08, coat=1.0), 0.002, (0, -0.2585, 0), g)
    q = K.quad(0.285, 0.149, (0.705, -0.2622, 0.350), pic("ac", 0.2, 1.3), parent=g)
    K.quad(0.155, 0.217, (-0.86, -0.2545, 0.44), pic("star", 0.35), parent=g).rotation_euler = (math.radians(-5), 0, 0)
    K.text("INVERTER", 0.058, 0.003, K.mat("acprint", (0.20, 0.22, 0.25), 0.4, 0.4), (0.0, -0.2545, 0.30), parent=g)
    under_light(70, (-1.5, -4.5, -1.6), 2.6)

    def anim(u):
        a = 0.5 - 0.5 * math.cos(TAU * u)
        lv.rotation_euler = (math.radians(24 + 26 * a), 0, 0); lv2.rotation_euler = (math.radians(18 + 30 * a), 0, 0)
        for i, q in enumerate(vanes):
            q.rotation_euler = (0.4, 0, 0.42 * math.sin(TAU * u))
    return anim


# ================================================================== split AC, outdoor unit
@prop("ac_out", loop=True, frames=72, yaw=-30, tags="AC outdoor unit, condenser fan turning", cam=dict(dist=9, height=1.7, look=(0, 0, 0.75)))
def ac_out():
    W, H, dp = 1.84, 1.36, 0.70; zb = 0.10; zc = zb + H / 2; yf = -dp / 2
    w = K.mat("ao_white", (0.66, 0.665, 0.65), 0, 0.42, wear=0.07, bump=(220, 0.05), coat=0.15)
    dark = K.mat("ao_dark", (0.020, 0.022, 0.025), 0, 0.6); gr = K.mat("ao_grille", (0.10, 0.105, 0.11), 0, 0.40, coat=0.2, wear=0.05)
    cx, R = -0.27, 0.565
    fz = 0.02
    # front plate with the big round opening, right service part
    front(K.rrect_pts(W, H, 0.045), 0.05, w, 0.020, (0, yf + 0.025, zc), None, [circle(R + 0.012, 128, cx, fz)], seg=4)
    K.lathe([(R + 0.075, 0.0), (R + 0.070, 0.010), (R + 0.030, 0.022), (R + 0.012, 0.018), (R + 0.004, 0.0), (R + 0.004, -0.10), (R + 0.02, -0.10)], (cx, yf, zc + fz), w, 128, "Y", rot=FRONT, smooth=40)
    K.box(W, dp - 0.05, 0.035, (0, 0.025, zb + H - 0.018), w, 0.012); K.rbox(W + 0.02, dp + 0.02, 0.03, 0.04, (0, 0, zb + H + 0.010), w, 0.012)
    K.box(W, dp - 0.05, 0.04, (0, 0.025, zb + 0.02), w, 0.012)
    K.box(0.03, dp - 0.06, H - 0.03, (W / 2 - 0.015, 0.03, zc), w, 0.008)
    K.box(0.02, dp - 0.10, H - 0.06, (0.42, 0.04, zc), dark, 0)
    K.box(W - 0.06, 0.02, H - 0.05, (0, dp / 2 - 0.02, zc), dark, 0)
    # coil on the left side and behind the fan: thin fins on copper tubes
    fin = K.mat("fins", (0.42, 0.45, 0.48), 1, 0.42, wear=0.06)
    f = K.box(0.004, 0.0045, H - 0.12, (0, 0, zc), fin, 0)
    ps = [((-W / 2 + 0.030, yf + 0.075 + i * 0.0125, zc), (0, 0, PI / 2)) for i in range(47)] + [((-W / 2 + 0.05 + i * 0.0125, dp / 2 - 0.055, zc), (0, 0, 0)) for i in range(105)]
    fv, ff = mesh_data(K.box(0.0035, 0.045, H - 0.12, (0, 0, 0), None, 0), False)
    swarm((fv, ff), places([p for p, _ in ps], 1.0, [r for _, r in ps]), fin, False)
    D.objects.remove(f, do_unlink=True)
    K.box(0.008, dp - 0.14, H - 0.1, (-W / 2 + 0.062, 0.0, zc), dark, 0)
    K.box(1.35, 0.008, H - 0.1, (-0.20, dp / 2 - 0.028, zc), dark, 0)
    cu = K.copper()
    for i in range(13):
        K.tube([(-W / 2 + 0.030, yf + 0.06, zb + 0.10 + i * 0.095), (-W / 2 + 0.030, dp / 2 - 0.06, zb + 0.10 + i * 0.095)], 0.010, cu, smooth_path=False)
    for y in (yf + 0.05, dp / 2 - 0.02):                     # corner posts and guard wires of the side
        K.box(0.035, 0.05, H, (-W / 2 + 0.018, y, zc), w, 0.010)
    for i in range(9):
        K.tube([(-W / 2 + 0.002, yf + 0.05, zb + 0.15 + i * 0.135), (-W / 2 + 0.002, dp / 2 - 0.03, zb + 0.15 + i * 0.135)], 0.0065, w, smooth_path=False)
    for i in range(4):
        K.tube([(-W / 2 + 0.002, yf + 0.16 + i * 0.13, zb + 0.05), (-W / 2 + 0.002, yf + 0.16 + i * 0.13, zb + H - 0.04)], 0.0065, w, smooth_path=False)
    # fan
    hub = K.empty((cx, yf + 0.13, zc + fz)); fn = K.empty((0, 0, 0), hub)
    bl = K.mat("ao_blade", (0.46, 0.47, 0.48), 0, 0.34, coat=0.4, wear=0.05)
    K.lathe([(0, 0.062), (0.10, 0.060), (0.128, 0.045), (0.135, 0.0), (0.135, -0.08), (0, -0.08)], m=bl, parent=fn, rot=FRONT, smooth=40)
    K.cyl(0.026, 0.03, (0, -0.068, 0), K.steel(), "Y", 0.004, 6, parent=fn)
    for k in range(3):                                       # broad swept blades
        secs = []
        for i in range(19):
            t = i / 18; r = 0.12 + (R - 0.035 - 0.12) * t
            half = 0.42 + 0.16 * math.sin(PI * min(1, t * 1.02)) - 0.10 * t
            half *= 1 - 0.55 * max(0, (t - 0.84) / 0.16) ** 2
            mid = 0.45 * t ** 1.4
            up, dn = [], []
            for j in range(15):
                q = -1 + 2 * j / 14; a = mid + q * half; y = 0.075 * q * (1 - 0.35 * t) + 0.02 * (1 - q * q)
                up.append((r * math.cos(a), y - 0.004, r * math.sin(a))); dn.append((r * math.cos(a), y + 0.004, r * math.sin(a)))
            secs.append(up + dn[::-1])
        K.loft(secs, bl, parent=fn, smooth=50).rotation_euler = (0, TAU * k / 3, 0)
    K.box(0.16, 0.10, H - 0.1, (cx, yf + 0.30, zc), dark, 0.01); K.cyl(0.16, 0.12, (cx, yf + 0.26, zc + fz), K.dark_metal(), "Y")
    # guard: rings and swept spokes of wire
    gy = yf - 0.022
    for i in range(15):
        r = 0.105 + i * (R - 0.105 + 0.03) / 14
        dome = -0.020 * (1 - (r / R) ** 2)
        K.torus(r, 0.0062, (cx, gy + dome, zc + fz), gr, "Y", seg=128)
    K.lathe([(0, 0.022), (0.085, 0.020), (0.105, 0.010), (0.108, 0.0), (0, 0.0)], (cx, gy - 0.012, zc + fz), gr, rot=FRONT)
    sp = []
    for k in range(24):
        a = TAU * k / 24
        pts = []
        for i in range(9):
            t = i / 8; r = 0.09 + (R + 0.045 - 0.09) * t; b = a + 0.55 * t
            pts.append((cx + r * math.cos(b), gy + 0.008 - 0.020 * (1 - (r / R) ** 2), zc + fz + r * math.sin(b)))
        K.tube(pts, 0.0058, gr, res=3)
    for k in range(4):
        a = TAU * (k + 0.5) / 4; screw((cx + (R + 0.052) * math.cos(a), yf - 0.022, zc + fz + (R + 0.052) * math.sin(a)), 0.016)
    # service side: seam, louvres, label, warning sign, screws
    K.box(0.006, 0.006, H - 0.05, (0.475, yf - 0.0005, zc), dark, 0)
    K.quad(0.36, 0.1285, (0.695, yf - 0.0015, zc + 0.52), pic("acout", 0.4)); K.quad(0.12, 0.12, (0.80, yf - 0.0015, zc - 0.50), pic("shock", 0.4))
    for i in range(7):
        K.rbox(0.26, 0.020, 0.018, 0.009, (0.70, yf - 0.004, zc + 0.30 - i * 0.045), dark, 0.002, axis="Y")
        K.box(0.27, 0.022, 0.010, (0.70, yf - 0.008, zc + 0.314 - i * 0.045), w, 0.004)
    for x in (-W / 2 + 0.05, 0.52, W / 2 - 0.05):
        for z in (zb + 0.045, zb + H - 0.05):
            screw((x, yf, z), 0.015)
    # valves and insulated pipes on the right side
    K.box(0.02, 0.24, 0.34, (W / 2 + 0.008, 0.08, zb + 0.26), w, 0.008)
    br = K.brass(); foam = K.mat("foam", (0.55, 0.55, 0.53), 0, 0.85, bump=(90, 0.4))
    for y, z, r in ((0.03, zb + 0.34, 0.030), (0.13, zb + 0.20, 0.040)):
        K.cyl(r, 0.09, (W / 2 + 0.05, y, z), br, "X"); K.cyl(r * 1.25, 0.04, (W / 2 + 0.085, y, z), br, "X", 0.005, 6); K.cyl(r * 0.8, 0.08, (W / 2 + 0.055, y, z + r * 1.6), br)
        K.tube([(W / 2 + 0.10, y, z), (W / 2 + 0.18, y, z), (W / 2 + 0.215, y + 0.03, z + 0.10), (W / 2 + 0.215, y + 0.10, z + 0.40), (W / 2 + 0.17, y + 0.22, z + 0.68), (W / 2 + 0.08, y + 0.42, z + 0.80), (W / 2 - 0.10, y + 0.60, z + 0.82)], r * 1.35, foam)
    # feet
    for x in (-0.62, 0.62):
        side([(yf - 0.05, 0), (dp / 2 + 0.05, 0), (dp / 2 + 0.05, 0.02), (dp / 2 - 0.05, 0.03), (dp / 2 - 0.07, zb), (yf + 0.07, zb), (yf + 0.05, 0.03), (yf - 0.05, 0.02)], 0.12, K.black_plastic(), 0.006, (x, 0, 0))

    def anim(u):
        spin(fn, 1, (u % 1.0) * TAU * 4, math.radians(7))
    return anim


# ================================================================== pressure cooker
@prop("cooker", loop=True, frames=96, yaw=-16, swing=4, tags="steel pressure cooker on a gas flame, whistle with steam", cam=dict(dist=9, height=2.45, look=(0.2, 0, 0.8)))
def cooker():
    st = K.mat("ck_mirror", (0.60, 0.605, 0.62), 1, 0.13, wear=0.035)
    alu = K.mat("ck_alu", (0.52, 0.525, 0.54), 1, 0.30, wear=0.06)
    bak = K.mat("bakelite", (0.014, 0.014, 0.016), 0, 0.26, wear=0.07, coat=0.5, coat_rough=0.12, bump=(200, 0.03))
    card((-0.8, 3.4, 5.2), (0, 0, 1.0), 4.0, 3.4, 0.85); card((-4.0, -2.4, 1.6), (0, 0, 0.7), 1.1, 3.6, 2.2); card((-2.1, -5.0, 1.0), (0, 0, 0.7), 2.2, 5.0, 0.0)
    card((3.6, -2.6, 1.6), (0, 0, 0.7), 0.7, 3.6, 1.8); card((2.3, -5.0, 1.0), (0, 0, 0.7), 2.2, 5.0, 0.0)
    floor_card(-8, 8, -9.5, -0.95, 0.11); floor_card(-1.75, -1.0, -8.5, -1.0, 0.95, 0.02); floor_card(1.75, 2.05, -8.5, -1.0, 0.7, 0.02); floor_card(-0.2, 0.5, -8.5, -1.0, 0.16, 0.02)
    z0 = 0.30
    # body: rounded bottom, straight wall, rolled rim
    K.lathe([(0, z0)] + K.smooth_profile([(0.60, z0), (0.70, z0 + 0.015), (0.765, z0 + 0.075), (0.785, z0 + 0.17), (0.79, z0 + 0.30)], 8) + [(0.79, z0 + 0.70), (0.80, z0 + 0.715), (0.825, z0 + 0.72), (0.835, z0 + 0.735), (0.825, z0 + 0.75), (0.78, z0 + 0.75)], m=st, smooth=40, seg=160)
    K.lathe([(0, z0 - 0.012), (0.60, z0 - 0.012), (0.625, z0 - 0.002), (0.625, z0 + 0.03), (0.60, z0 + 0.032)], m=alu, seg=160)
    # lid: outer lid with a skirt over the rim, dome, raised centre
    zl = z0 + 0.755
    K.lathe([(0.845, zl - 0.055), (0.858, zl - 0.055), (0.862, zl - 0.045), (0.862, zl + 0.035), (0.850, zl + 0.060), (0.815, zl + 0.072), (0.780, zl + 0.073)] +
            K.smooth_profile([(0.760, zl + 0.080), (0.60, zl + 0.150), (0.40, zl + 0.200), (0.24, zl + 0.222)], 8) + [(0.225, zl + 0.236), (0.12, zl + 0.244), (0, zl + 0.244)], m=st, smooth=32, seg=160)
    K.torus(0.835, 0.012, (0, 0, zl - 0.030), K.rubber(), seg=128)
    for k in range(3):                                       # locking lugs of the body and the lid
        a = TAU * k / 3 + 0.95
        K.box(0.045, 0.20, 0.028, (0.862 * math.cos(a), 0.862 * math.sin(a), zl - 0.052), st, 0.010, rot=(0, 0, a))
    # long handles to the right, one on the body and one on the lid
    A = K.empty(); A.rotation_euler = (0, 0, math.radians(-14))

    def handle(z, r0, L, top, h):
        secs = []
        for i in range(25):
            t = i / 24; x = r0 + L * t
            w_ = 0.082 + 0.030 * math.sin(PI * min(1, t * 1.25)) - 0.012 * t + 0.016 * math.sin(PI * max(0, t - 0.6) / 0.4)
            e = min(1, (1 - t) * L / 0.07, 1); w_ *= math.sqrt(max(0.06, 1 - (1 - e) ** 2))
            hh = h * (0.75 + 0.25 * math.sqrt(max(0, 1 - (1 - e) ** 2)))
            sag = -0.03 * t * t if top else -0.045 * t * t
            secs.append([(x, y * 1.0, z + sag + q) for y, q in K.superellipse(w_, hh, 3.2, 28)])
        K.loft(secs, bak, parent=A, smooth=60)
    handle(zl + 0.065, 0.80, 0.86, True, 0.036); handle(zl - 0.055, 0.86, 0.79, False, 0.038)
    K.box(0.15, 0.13, 0.020, (0.80, 0, zl + 0.100), st, 0.008, parent=A)
    for x in (0.765, 0.835):
        K.lathe([(0, 0.016), (0.014, 0.014), (0.022, 0.004), (0.022, -0.006), (0, -0.006)], (x, 0, zl + 0.114), K.steel(), 24, parent=A)
    K.box(0.10, 0.12, 0.10, (0.835, 0, zl - 0.10), st, 0.012, parent=A)
    K.box(0.11, 0.030, 0.022, (1.02, 0, zl + 0.108), K.mat("ckred", (0.55, 0.015, 0.012), 0, 0.3, coat=0.5), 0.009, parent=A)
    # small helper handle on the left
    B = K.empty(); B.rotation_euler = (0, 0, math.radians(166))
    K.box(0.06, 0.16, 0.10, (0.80, 0, zl - 0.14), st, 0.012, parent=B)
    K.loft([[(0.82 + 0.17 * t, y * (1.15 - 0.15 * t), zl - 0.135 + q) for y, q in K.superellipse(0.125 * math.sqrt(max(0.10, 1 - max(0, (t - 0.55) / 0.45) ** 2)), 0.036, 3, 28)] for t in [i / 14 for i in range(15)]], bak, parent=B, smooth=60)
    # vent pipe with the weight (whistle), safety valve
    zt = zl + 0.244
    ch = K.chrome()
    K.lathe([(0.100, zt - 0.004), (0.100, zt + 0.008), (0.060, zt + 0.012), (0.045, zt + 0.018), (0.026, zt + 0.020), (0.026, zt + 0.07), (0, zt + 0.07)], m=ch, seg=48, smooth=35)
    ws = K.empty((0, 0, zt + 0.045)); ws.scale = (1.35,) * 3
    K.lathe([(0.040, 0.0), (0.066, 0.002), (0.072, 0.010), (0.072, 0.072), (0.064, 0.080), (0.064, 0.090), (0.072, 0.098), (0.072, 0.150), (0.062, 0.162), (0.036, 0.166)], m=ch, parent=ws, seg=64, smooth=32)
    K.lathe([(0.036, 0.160), (0.052, 0.172), (0.056, 0.195), (0.050, 0.222), (0.030, 0.238), (0, 0.241)], m=bak, parent=ws, seg=48, smooth=50)
    hl = K.cyl(0.011, 0.004, (0, -0.0715, 0.125), K.mat("hole", (0.012, 0.012, 0.012), 0, 0.5), "Y", 0, 16, parent=ws)
    a = math.radians(215)
    K.lathe([(0.052, zl + 0.16), (0.052, zl + 0.205), (0.040, zl + 0.216), (0.018, zl + 0.218), (0.018, zl + 0.232), (0, zl + 0.234)], (0.40 * math.cos(a), 0.40 * math.sin(a), 0.005), K.brass(), 40)
    # stove part under it: pan support, drip tray, burner with flames
    iron = K.mat("castiron", (0.028, 0.029, 0.031), 0.3, 0.55, bump=(110, 0.35), wear=0.08)
    fl = burner((0, 0, 0.035), 0.33, 26, 0.215, lean=44)
    K.lathe([(0, 0.0), (0.60, 0.0), (0.66, 0.012), (0.70, 0.034), (0.705, 0.030), (0.665, 0.004), (0.60, -0.008)], (0, 0, 0.012), K.steel(), 128, smooth=60)
    for k in range(4):
        a = TAU * k / 4 + 0.5
        q = side([(0.40, 0.262), (0.74, 0.262), (0.785, 0.240), (0.785, 0.0), (0.735, 0.0), (0.735, 0.205), (0.42, 0.222), (0.40, 0.235)], 0.030, iron, 0.008); q.parent = None
        q.matrix_basis = Matrix.Rotation(a, 4, "Z") @ q.matrix_basis
        q.location.z = 0.022
    K.torus(0.765, 0.016, (0, 0, 0.026), iron, seg=128)
    s1 = vapour(0.95, 1.05, (0.03, -0.02, zt + 0.26), "steam1", foot=0.09, spread=0.72, dens=1.25, rise=2, power=0.80, sway=0.10)
    s2 = vapour(0.70, 0.80, (0.0, -0.10, zt + 0.20), "steam2", foot=0.12, spread=0.60, dens=0.9, rise=2, tiles=(0.8, 1.2), power=0.86, sway=-0.12)

    def anim(u):
        fl(u); s1(u); s2((u + 0.37) % 1.0)
        ws.location.z = zt + 0.052 + 0.007 * math.sin(TAU * 13 * u) * (0.6 + 0.4 * math.sin(TAU * 2 * u))
        ws.rotation_euler = (0.035 * math.sin(TAU * 9 * u), 0.030 * math.sin(TAU * 11 * u + 1), 0.35 * math.sin(TAU * u))
    return anim


# ================================================================== television
@prop("tv", swing=20, yaw=-24, tags="flat LED television showing a landscape", cam=dict(dist=9, height=1.25, look=(0, 0, 0.75)))
def tv():
    W, H = 2.3, 1.32; zc = 0.86
    blk = K.mat("tvblack", (0.020, 0.021, 0.024), 0.2, 0.34, wear=0.07, coat=0.2); fr = K.mat("tvframe", (0.13, 0.133, 0.14), 1, 0.34, wear=0.06)
    front(K.rrect_pts(W, H, 0.022, 5), 0.030, fr, 0.007, (0, 0, zc))
    front(K.rrect_pts(W - 0.030, H - 0.030, 0.014, 4), 0.010, K.black_glass(), 0.002, (0, -0.0125, zc))
    s = K.quad(W - 0.052, (W - 0.052) * 9 / 16, (0, -0.0182, zc + 0.010), pic("tv", 0.10, 0.80, coat=0.0, alpha=False, ext=".jpg"))
    b = _bsdf(s.data.materials[0]); b.inputs["Coat Weight"].default_value = 0.35; b.inputs["Coat Roughness"].default_value = 0.05
    front(K.rrect_pts(W - 0.30, H * 0.62, 0.05), 0.075, blk, 0.022, (0, 0.050, zc - 0.20))
    K.box(0.10, 0.012, 0.014, (0, -0.012, zc - H / 2 - 0.004), blk, 0.004); K.box(0.020, 0.004, 0.006, (0.0, -0.0185, zc - H / 2 - 0.004), K.glow("tvled", (1.0, 0.06, 0.03), 3), 0.001)
    for q in (-1, 1):                                        # slim angled feet
        x = q * 0.78
        for y in (-0.27, 0.27):
            K.loft([[(x + q * 0.055 * t + u, y * t + v, 0.215 - 0.200 * t) for u, v in K.rrect_pts(0.050, 0.030, 0.010, 3)] for t in (0, 0.33, 0.66, 1.0)], fr, smooth=40)
            K.rbox(0.075, 0.10, 0.016, 0.03, (x + q * 0.055, y * 0.985, 0.009), fr, 0.005)


# ================================================================== wall clock
@prop("clock", loop=True, frames=120, yaw=-16, ground=False, tags="round wall clock, second hand sweeping, ten past ten", cam=dict(dist=9, height=1.25, look=(0, 0, 1.0)))
def clock():
    g = K.empty((0, 0, 1.0)); R = 1.0
    rim = K.mat("clkrim", (0.030, 0.031, 0.035), 0.2, 0.22, wear=0.05, coat=0.8)
    K.lathe([(0.84, 0.0), (0.845, 0.075), (0.862, 0.098), (0.90, 0.118), (0.945, 0.118), (0.980, 0.100), (0.998, 0.066), (1.0, 0.0), (0.985, -0.06), (0.93, -0.085), (0, -0.085)], m=rim, parent=g, rot=FRONT, seg=192, smooth=45)
    K.torus(0.8515, 0.0065, (0, -0.088, 0), K.chrome(), "Y", g, 192)
    K.cyl(0.85, 0.02, (0, 0.005, 0), K.mat("clkface", (0.80, 0.80, 0.775), 0, 0.42, wear=0.04, bump=(400, 0.02)), "Y", 0, 160, parent=g)
    K.quad(1.70, 1.70, (0, -0.0060, 0), pic("clock", 0.42), parent=g)
    ink = K.mat("clkhand", (0.018, 0.019, 0.022), 0.4, 0.28, coat=0.5); red = K.mat("clkred", (0.62, 0.014, 0.010), 0, 0.28, coat=0.5)

    def hand(pts, th, y, m):
        h = K.empty((0, 0, 0), g); front(pts, th, m, 0.0025, (0, y, 0), h); return h
    hh = hand([(-0.026, -0.13), (0.026, -0.13), (0.036, 0.0), (0.030, 0.40), (0.0, 0.46), (-0.030, 0.40), (-0.036, 0.0)], 0.010, -0.026, ink)
    mh = hand([(-0.020, -0.15), (0.020, -0.15), (0.028, 0.0), (0.019, 0.64), (0.0, 0.69), (-0.019, 0.64), (-0.028, 0.0)], 0.010, -0.042, ink)
    sh = hand([(-0.014, -0.22), (0.014, -0.22), (0.007, 0.0), (0.0035, 0.72), (-0.0035, 0.72), (-0.007, 0.0)], 0.006, -0.056, red)
    front(circle(0.036, 40, 0, -0.17), 0.006, red, 0.002, (0, -0.056, 0), sh)
    K.cyl(0.042, 0.014, (0, -0.054, 0), red, "Y", 0.004, 48, parent=sh); K.cyl(0.016, 0.010, (0, -0.066, 0), K.chrome(), "Y", 0.003, 32, parent=sh)
    gl = K.mat("clkglass", (1, 1, 1), 0, 0.02, alpha=0.05, coat=0.7)
    K.lathe(K.smooth_profile([(0.847, 0.085), (0.60, 0.104), (0.30, 0.114), (0.0, 0.117)], 8), m=gl, parent=g, rot=FRONT, seg=128, smooth=180).visible_shadow = False
    hh.rotation_euler = (0, math.radians(305), 0); mh.rotation_euler = (0, math.radians(60), 0)

    def anim(u):
        sh.rotation_euler = (0, TAU * u + math.radians(150), 0)
    return anim


# ================================================================== thermometer
@prop("thermometer", swing=14, yaw=-14, ground=False, frames=84, tags="glass thermometer, red liquid rising", cam=dict(dist=9, height=1.3, look=(0, 0, 1.0)))
def thermometer():
    g = K.empty((0, 0, 0))
    wood = K.mat("thwood", (0.20, 0.085, 0.030), 0, 0.30, coat=0.6, coat_rough=0.12)
    f = noise(wood, (22, 0.9, 22), 5, 0.6); _wire(wood, ramp(wood, f, [(0.30, (0.105, 0.036, 0.012)), (0.52, (0.24, 0.095, 0.032)), (0.72, (0.34, 0.150, 0.055))]), _bsdf(wood).inputs["Base Color"])
    bumpy(wood, f, 0.08, 0.004)
    # board with an arched top, brass hanger
    pts = [(-0.40, 0.0), (0.40, 0.0)]; pts = K.rrect_pts(0.84, 2.36, 0.20, 14); pts = shift(pts, 0, 1.18)
    front(pts, 0.085, wood, 0.028, (0, 0.05, 0), g, seg=5)
    K.torus(0.048, 0.011, (0, 0.05, 2.395), K.brass(), "Y", g)
    # enamel scale plate; 0 °C is at z = 0.67, 10 °C = 0.12
    front(shift(K.rrect_pts(0.66, 2.10, 0.12, 12), 0, 1.19), 0.014, K.mat("thplate", (0.80, 0.795, 0.76), 0, 0.26, coat=0.7, wear=0.04), 0.005, (0, 0.003, 0), g)
    zz = lambda t: 0.60 + t * 0.0114                                         # noqa: E731
    h = 2200 * 0.0114 / 12; w = 700 * 0.0114 / 12                             # picture: 12 px per degree
    K.quad(w, h, (0, -0.0046, zz(0) + (1580 - 1100) * 0.0114 / 12), pic("thermo", 0.35), parent=g)
    for z in (0.21, 2.17):
        screw((0.0, -0.004, z), 0.026, K.brass(), g)
    # groove in the plate, then the glass: a thick rod with a fine bore that is closed and round at the top, bulb at the foot
    front(shift(K.rrect_pts(0.126, 1.70, 0.063, 12), 0, 1.24), 0.004, K.mat("thgroove", (0.30, 0.315, 0.32), 0, 0.5), 0.0015, (0, -0.0045, 0), g)
    y = -0.058; zb = 0.36; rt = 0.050; rb = 0.0215; ztop = 2.055; ra = rb * 0.72         # ra: the empty bore, finer than the liquid so that it never covers it
    gl = real_glass("thglass", (0.95, 0.985, 0.98), 1.47, shade=0.16)
    foot = [(0.0, zb - 0.118), (0.055, zb - 0.105), (0.100, zb - 0.052), (0.112, zb + 0.005), (0.097, zb + 0.066), (0.066, zb + 0.116), (rt, zb + 0.170)]
    prof = K.smooth_profile(foot, 9) + [(rt, ztop - 0.055)] + [(rt * math.cos(q), ztop - 0.055 + 0.055 * math.sin(q)) for q in np.linspace(0.12, PI / 2 - 0.02, 12)] + [(0, ztop)]
    K.lathe(prof, (0, y, 0), gl, 96, parent=g, smooth=80)
    red = K.mat("thred", (0.62, 0.003, 0.005), 0, 0.35, emis=(0.80, 0.006, 0.008), power=0.20)
    K.lathe(K.smooth_profile([(0.0, zb - 0.094), (0.046, zb - 0.082), (0.082, zb - 0.040), (0.091, zb + 0.005), (0.074, zb + 0.058), (0.040, zb + 0.105), (rb, zb + 0.150)], 8) + [(rb, zb + 0.17)], (0, y, 0), red, 64, parent=g, smooth=60)
    # empty part of the bore: a fine air channel up to a small safety bulb
    air = K.mat("thair", (0.80, 0.84, 0.86), 0, 0.15, alpha=0.30)
    K.lathe([(ra, zb + 0.20), (ra, ztop - 0.15)] + K.smooth_profile([(ra, ztop - 0.145), (0.027, ztop - 0.115), (0.027, ztop - 0.095), (0.0, ztop - 0.070)], 5), (0, y, 0), air, 40, parent=g, smooth=60).visible_shadow = False
    col = K.lathe([(rb, 0.0), (rb, 1.0), (0, 1.0)], (0, y, zb + 0.165), red, 40, parent=g, smooth=40)
    cap_ = K.sphere(rb, (0, y, 1), red, (1, 1, 0.8), g, 32)
    # steel bands screwed to the plate hold the glass
    st = K.steel()
    for z in (0.62, 1.93):
        hw = 0.024; r = rt + 0.004
        path = [(-0.150, -0.008), (-0.085, -0.008), (-0.066, -0.016)] + [(-r * math.cos(q), y - r * math.sin(q)) for q in np.linspace(-0.25, PI + 0.25, 25)] + [(0.066, -0.016), (0.085, -0.008), (0.150, -0.008)]
        secs = []
        for i, (x, y_) in enumerate(path):
            a_, b_ = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]; d = Vector((b_[0] - a_[0], b_[1] - a_[1])).normalized(); n = (d.y * 0.006, -d.x * 0.006)
            secs.append([(x + n[0] * s_, y_ + n[1] * s_, z + q) for s_, q in ((0, -hw), (0.8, -hw), (1, -hw * 0.9), (1, hw * 0.9), (0.8, hw), (0, hw))])
        K.loft(secs, st, parent=g, smooth=50)
        for s_ in (-1, 1):
            screw((s_ * 0.118, -0.015, z), 0.017, st, g, turn=0.4 + s_)
    soft_card((-5.4, -0.5, 1.2), (0, 0, 1.1), 2.0, 5.4, 15.0); soft_card((4.8, -1.6, 1.2), (0, 0, 1.1), 1.6, 5.4, 11.0, (0.86, 0.93, 1.0))      # long highlights on the glass

    def anim(u):
        t = 22 + 76 * ease(u, 0.04, 0.94)
        z = zz(t); col.scale = (1, 1, z - (zb + 0.165)); cap_.location.z = z
    return anim


# ================================================================== rice and curry on a steel plate
def leaf_curry(loc, r, parent, n=7, seed=1):
    leafy(loc, r, parent, n * 3, seed, ((0.03, 0.10, 0.012), (0.07, 0.20, 0.03)))


@prop("food", loop=True, frames=96, yaw=0, swing=5, tags="steel thali: hot rice, sambar, curry, steam", cam=dict(dist=9, height=5.3, look=(0, 0, 0.25)))
def food():
    card((0.0, 4.2, 3.6), (0, 0, 0.1), 6.0, 3.6, 0.75); card((-3.6, 0.4, 2.4), (0, 0, 0.1), 2.0, 3.0, 0.9)
    st = K.mat("plate", (0.56, 0.565, 0.58), 1, 0.21, wear=0.06)
    K.lathe([(0, 0.0), (0.94, 0.0), (0.98, 0.012), (1.06, 0.135), (1.075, 0.150), (1.098, 0.152), (1.104, 0.142), (1.094, 0.134), (1.078, 0.134), (1.0, 0.0), (0.96, -0.022), (0, -0.022)][:6] +
            [(1.108, 0.146), (1.098, 0.132), (1.080, 0.126), (0.995, -0.006), (0.95, -0.020), (0, -0.020)], m=st, seg=192, smooth=40)
    K.torus(0.90, 0.006, (0, 0, 0.001), st, seg=160)
    # rice heap with a well of sambar poured on it
    h = lambda r: 0.02 + 0.33 * math.cos(min(1.0, r / 0.56) * PI / 2) ** 0.85         # noqa: E731
    R = K.empty((-0.20, -0.16, 0.0))
    rice(h, 0.545, 8500, R, L=0.027, layers=2)
    rng = random.Random(11); rs = np.random.default_rng(9)
    n = 40; a = rs.random(n) * TAU; r = 0.57 + rs.random(n) ** 2 * 0.13                # some loose grains
    swarm(rice_grain(), places(np.stack([r * np.cos(a), r * np.sin(a), np.full(n, 0.013)], 1), 0.026, np.stack([a * 3, a * 0, a * 7], 1)), K.MATS["rice"], True, R)
    gr = curry("sambar", (0.13, 0.022, 0.002), (0.27, 0.060, 0.004), (0.55, 0.16, 0.008))
    top = K.lathe(K.smooth_profile([(0.0, 0.372), (0.10, 0.362), (0.20, 0.322), (0.27, 0.262), (0.30, 0.205), (0.285, 0.185)], 6), (0.02, -0.03, 0), gr, 96, parent=R, smooth=180)
    v = top.data
    for q in v.vertices:                                     # it runs down unevenly
        an = math.atan2(q.co.y, q.co.x); rr = math.hypot(q.co.x, q.co.y)
        k = 1 + (0.20 * math.sin(3 * an + 0.6) + 0.13 * math.sin(5 * an + 2)) * min(1, rr / 0.25); nr = rr * k
        q.co.x *= k; q.co.y *= k; q.co.z = h(nr) + 0.024 * (1 - (rr / 0.31) ** 4) + 0.003
    v.update()

    def veg(P, parent, zf, seed):
        r_ = random.Random(seed)
        for x, y, kind in P:
            rot = (r_.uniform(-0.5, 0.5), r_.uniform(-0.5, 0.5), r_.random() * TAU)
            if kind == "c":
                K.cyl(0.040, 0.026, (x, y, zf(x, y)), skin("carrotc", (0.66, 0.14, 0.012), (0.78, 0.24, 0.03), 9, 0.22, 0.5, 0.1), "Z", 0.008, 28, rot=rot, parent=parent)
            elif kind == "p":
                K.box(0.060, 0.050, 0.045, (x, y, zf(x, y)), skin("potato", (0.60, 0.36, 0.10), (0.70, 0.46, 0.15), 9, 0.25, 0.5, 0.1), 0.016, rot=rot, parent=parent)
            elif kind == "d":
                K.cyl(0.028, 0.14, (x, y, zf(x, y)), skin("drumstick", (0.10, 0.17, 0.03), (0.20, 0.28, 0.06), 9, 0.25, 0.5, 0.1), "X", 0.008, 20, rot=(rot[0] * 0.2, PI / 2 + 0.15, rot[2]), parent=parent)
            elif kind == "t":
                K.sphere(0.034, (x, y, zf(x, y)), skin("tomatoc", (0.46, 0.022, 0.008), (0.60, 0.05, 0.012), 9, 0.18, 0.6, 0.1), (1, 0.8, 0.5), parent, 24)
    zr = lambda x, y: h(math.hypot(x, y)) + 0.030                                       # noqa: E731
    veg([(0.05, -0.10, "c"), (-0.08, -0.13, "p"), (0.13, 0.02, "d"), (-0.06, 0.05, "t"), (0.0, -0.21, "t"), (0.17, -0.14, "p"), (-0.17, -0.03, "c")], R, zr, 3)
    leaf_curry((0.03, 0.0, 0.40), 0.075, R, 4, 21)
    # three small bowls (katori)

    def katori(x, y, m, r=0.265, z=0.0, H=0.20):
        g = K.empty((x, y, z))
        K.lathe([(0, 0.0), (r * 0.66, 0.0), (r * 0.70, 0.008)] + K.smooth_profile([(r * 0.72, 0.012), (r * 0.93, H * 0.45), (r, H * 0.96)], 6) + [(r * 1.045, H), (r * 1.045, H * 1.03), (r * 0.985, H * 1.035)] +
                K.smooth_profile([(r * 0.965, H * 0.96), (r * 0.90, H * 0.45), (r * 0.68, 0.022)], 6) + [(0, 0.018)], m=st, parent=g, seg=112, smooth=45)
        f = K.lathe([(0, H * 0.80 + 0.004), (r * 0.5, H * 0.80 + 0.003), (r * 0.86, H * 0.80), (r * 0.952, H * 0.80 + 0.007)], m=m, parent=g, seg=72, smooth=180)
        return g, H * 0.80
    g1, z1 = katori(0.565, 0.10, gr); veg([(0.08, 0.05, "c"), (-0.09, 0.08, "d"), (0.02, -0.10, "p"), (-0.10, -0.06, "t"), (0.13, -0.05, "p")], g1, lambda x, y: z1 + 0.004, 5)
    leaf_curry((0.02, 0.02, z1), 0.05, g1, 3, 22)
    g2, z2 = katori(0.31, 0.585, curry("redcurry", (0.16, 0.009, 0.002), (0.28, 0.024, 0.003), (0.55, 0.09, 0.008)))
    r_ = random.Random(2)
    for k in range(11):
        a, q = r_.random() * TAU, 0.17 * math.sqrt(r_.random())
        K.box(0.075, 0.065, 0.055, (q * math.cos(a), q * math.sin(a), z2 + 0.012), skin("paneer2", (0.74, 0.62, 0.40), (0.72, 0.36, 0.10), 9, 0.30, 0.5, 0.12), 0.014, rot=(r_.uniform(-0.4, 0.4), r_.uniform(-0.4, 0.4), r_.random() * 3), parent=g2)
    leaf_curry((0, 0, z2 + 0.03), 0.05, g2, 3, 23)
    g3, z3 = katori(-0.27, 0.645, K.mat("curd2", (0.83, 0.815, 0.76), 0, 0.22, sss=0.25, sss_rgb=(0.9, 0.8, 0.6), coat=0.4, bump=(16, 0.5)))
    # papad leaning at the side and a green poriyal heap
    pm = mottled("papad", [(0.35, (0.62, 0.36, 0.09)), (0.55, (0.74, 0.50, 0.17)), (0.72, (0.80, 0.60, 0.26))], 6, 0.5, 0.6, 26, sss=0.1)
    leafy((0.50, -0.50, 0.03), 0.20, None, 210, 31, ((0.045, 0.13, 0.014), (0.12, 0.26, 0.04)))
    for k in range(60):
        a, q = r_.random() * TAU, 0.17 * math.sqrt(r_.random())
        K.box(0.016, 0.014, 0.012, (0.50 + q * math.cos(a), -0.50 + q * math.sin(a), 0.10 * (1 - (q / 0.2) ** 2) + 0.045), K.mat("coconut", (0.80, 0.79, 0.74), 0, 0.5), 0.004, rot=(a, q * 9, a * 3))
    p = K.lathe([(0, 0), (0.12, 0.002), (0.24, 0.0), (0.33, 0.004), (0.335, 0.010), (0.33, 0.014), (0.24, 0.011), (0.12, 0.012), (0, 0.011)], (-0.80, 0.33, 0.175), pm, 96, smooth=180)
    K.displace(p, 0.07, 0.10, mid=0.5); p.rotation_euler = (math.radians(38), math.radians(22), 0.5); p.location = (-0.66, 0.52, 0.30)
    s1 = vapour(1.25, 1.25, (-0.22, -0.10, 0.22), "steamf1", foot=0.55, spread=0.85, dens=0.62, rise=1, tiles=(1.6, 1.3), power=0.75, sway=0.13, thr=(0.46, 0.80))
    s2 = vapour(0.80, 0.95, (0.50, 0.12, 0.20), "steamf2", foot=0.45, spread=0.80, dens=0.50, rise=1, tiles=(1.2, 1.1), power=0.75, sway=-0.13, thr=(0.46, 0.80))

    def anim(u):
        s1(u); s2((u + 0.4) % 1.0)
    return anim


# ================================================================== tap with running water
@prop("tap", loop=True, frames=72, yaw=34, tags="chrome tap on a standpipe, clear water running into a steel bowl", cam=dict(dist=9, height=2.5, look=(0, 0, 1.0)), studio=dict(world_power=0.9))
def tap():
    bpy.context.scene.cycles.transmission_bounces = bpy.context.scene.cycles.max_bounces = 14
    ch = K.mat("tapchrome", (0.68, 0.69, 0.72), 1, 0.10, wear=0.025)
    zt = 1.62
    soft_card((-3.4, -3.2, 2.2), (0, 0, 1.4), 2.0, 4.2, 1.9); soft_card((3.4, -3.4, 2.0), (0, 0, 1.3), 1.2, 4.2, 1.6, (0.88, 0.94, 1.0)); soft_card((0.2, -1.2, 5.0), (0, 0, 1.5), 4.0, 3.0, 1.8)
    soft_card((0.0, -9.0, 1.4), (0, 0, 1.4), 16.0, 9.0, 0.32); soft_card((7.0, -0.5, 1.5), (0, 0, 1.4), 8.0, 8.0, 0.30); soft_card((-7.0, -0.5, 1.5), (0, 0, 1.4), 8.0, 8.0, 0.30)
    # galvanised standpipe with a tee and a floor flange carries the tap
    gal = mottled("tapgalv", [(0.35, (0.36, 0.375, 0.39)), (0.65, (0.50, 0.515, 0.53))], 9, 0.38, 0.05, 60, 1, 5, rvar=0.08); yp = 0.80
    K.cyl(0.092, zt - 0.10, (0, yp, (zt - 0.10) / 2 + 0.02), gal, bevel=0.004)
    K.lathe([(0, 0.0), (0.225, 0.0), (0.232, 0.008), (0.232, 0.030), (0.222, 0.040), (0.128, 0.046)] + K.smooth_profile([(0.126, 0.050), (0.118, 0.075), (0.116, 0.120)], 4) + [(0.108, 0.128), (0.092, 0.130)], (0, yp, 0), gal, 96, smooth=40)
    for k in range(4):
        a = TAU * (k + 0.5) / 4; K.cyl(0.026, 0.030, (0.178 * math.cos(a), yp + 0.178 * math.sin(a), 0.056), K.steel(), verts=6, bevel=0.004); K.cyl(0.013, 0.05, (0.178 * math.cos(a), yp + 0.178 * math.sin(a), 0.066), K.steel(), verts=24, bevel=0.003)
    tee = [(0.092, -0.20), (0.124, -0.198), (0.130, -0.190), (0.130, -0.135), (0.124, -0.125), (0.114, -0.118), (0.114, 0.118), (0.124, 0.125), (0.130, 0.135), (0.130, 0.190), (0.124, 0.198), (0.092, 0.20)]
    K.lathe(tee, (0, yp, zt), gal, 96, smooth=35); K.lathe([(0, 0.0), (0.114, 0.0), (0.114, 0.145), (0.124, 0.150), (0.130, 0.158), (0.130, 0.20), (0.120, 0.206), (0, 0.206)], (0, yp, zt), gal, 96, rot=FRONT, smooth=35)
    K.lathe([(0.100, 0.19), (0.100, 0.215), (0.092, 0.225), (0, 0.225)], (0, yp, zt), gal, 48); K.box(0.085, 0.085, 0.06, (0, yp, zt + 0.25), gal, 0.010)
    K.lathe([(0.0, 0.0), (0.118, 0.0), (0.118, 0.26), (0.150, 0.27), (0.158, 0.285), (0.158, 0.335), (0.150, 0.350), (0.135, 0.36), (0.135, 0.68), (0.128, 0.70), (0, 0.70)], (0, 0.62, zt), ch, 6 * 16, rot=FRONT, smooth=35)
    K.cyl(0.185, 0.10, (0, 0.40, zt), ch, "Y", 0.016, 6)
    path = [(0, 0.05, zt), (0, -0.25, zt + 0.01), (0, -0.50, zt + 0.005), (0, -0.68, zt - 0.07), (0, -0.755, zt - 0.23), (0, -0.765, zt - 0.36)]
    K.tube(path, 0.125, ch, radii=[1.04, 0.98, 0.94, 0.92, 0.92, 0.94], res=16)
    zo = zt - 0.36; yo = -0.765
    K.lathe([(0.112, 0.02), (0.132, 0.015), (0.138, 0.0), (0.138, -0.10), (0.130, -0.112), (0.108, -0.114), (0.104, -0.09), (0, -0.09)], (0, yo, zo), ch, 96, smooth=35)
    K.ring(K.box(0.010, 0.010, 0.075, (0, 0, zo - 0.050), ch, 0.004), 40, 0.138, centre=(0, yo, 0))
    # valve on top with a quarter-turn lever
    K.lathe([(0.0, -0.10), (0.130, -0.10), (0.130, 0.10), (0.142, 0.115), (0.142, 0.150), (0.120, 0.165), (0.098, 0.18), (0.098, 0.26), (0.112, 0.272), (0.112, 0.29), (0, 0.29)], (0, 0.16, zt + 0.03), ch, 96, smooth=35)
    lv = K.empty((0, 0.16, zt + 0.345)); lv.rotation_euler = (math.radians(-10), 0, math.radians(6))
    K.lathe([(0, 0.060), (0.075, 0.056), (0.112, 0.036), (0.118, 0.0), (0.112, -0.03), (0, -0.03)], m=ch, parent=lv, smooth=50)
    K.loft([[(x, -0.05 - 0.56 * t, 0.012 + 0.05 * t + z) for x, z in K.superellipse(0.070 * (1 - 0.30 * t) * (1 if t < 0.93 else 0.75), 0.028 * (1 - 0.25 * t), 2.6, 28)] for t in [i / 14 for i in range(15)]], ch, parent=lv, smooth=60)
    K.cyl(0.040, 0.008, (0, 0, 0.060), K.mat("tapblue", (0.02, 0.16, 0.60), 0, 0.2, coat=1), "Z", 0.003, 40, parent=lv)
    # bowl of polished steel with a rolled rim, filled to just below it
    st = K.mat("tapbowl", (0.60, 0.605, 0.62), 1, 0.17, wear=0.04); RB, HB, lv_ = 0.46, 0.33, 0.255
    ins = K.smooth_profile([(0.24, 0.030), (0.335, 0.060), (0.405, 0.135), (0.440, 0.230), (0.452, HB - 0.012)], 8)
    K.lathe([(0, 0.012), (0.20, 0.012), (0.21, 0.0), (0.235, 0.0)] + [(r + 0.012, z - 0.010) for r, z in ins] + [(RB + 0.022, HB - 0.010), (RB + 0.032, HB - 0.002), (RB + 0.030, HB + 0.010), (RB + 0.016, HB + 0.014), (RB, HB + 0.006)] + ins[::-1] + [(0, 0.028)], (0, yo, 0), st, 160, smooth=50)
    wa = real_glass("tapwater", (0.95, 0.985, 1.0), 1.33, shade=0.08); NR, NS = 80, 144; RL = 0.4462
    rr = np.linspace(0, 1, NR) ** 0.9; an = TAU * np.arange(NS) / NS; gx, gy = rr[:, None] * RL * np.cos(an), rr[:, None] * RL * np.sin(an); d = rr[:, None] * RL; ed = rr[:, None]
    grid = lambda n, k: [(i * k + j, (i + 1) * k + j, (i + 1) * k + (j + 1) % k, i * k + (j + 1) % k) for i in range(n - 1) for j in range(k)]            # noqa: E731
    surf = fast(np.stack([gx, gy, gx * 0], -1).reshape(-1, 3), grid(NR, NS), wa, True, loc=(0, yo, lv_)); surf.visible_shadow = False
    # clear stream: smooth and round at the outlet, thinner as it falls, twisting near the bowl
    SN, SR = 150, 40; T = np.linspace(0, 1, SN)[:, None]; A = (TAU * np.arange(SR) / SR)[None]; z0 = zo - 0.080; L = z0 - lv_ + 0.05

    def jet(u):
        p = TAU * u; r = 0.090 / (1 + 7.0 * T) ** 0.27; w = np.clip((T - 0.10) / 0.6, 0, 1) ** 1.3
        r = r * (1 + 0.030 * w * np.sin(30 * T ** 0.8 - 9 * p) + 0.055 * w * np.sin(17 * T - 6 * p + 1) + w * (0.17 * np.cos(2 * A + 10 * T - p) + 0.075 * np.cos(3 * A - 13 * T + 4 * p)))
        x, y = r * np.cos(A) + 0.008 * w * np.sin(8 * T - 3 * p), r * np.sin(A) + 0.007 * w * np.cos(7 * T - 2 * p)
        q = np.stack([x, y, z0 - L * T + 0 * A], -1); q[-1] = q[-1].mean(0); q[0] = q[0].mean(0)
        return q.reshape(-1, 3).astype(np.float32)
    o = fast(jet(0), grid(SN, SR), wa, True, loc=(0, yo, 0))
    for s_, w_ in ((-1, 0.75), (1, 0.75)):                                   # light boards behind, seen only through the water: they give it a bright body and dark edges
        c_ = soft_card((s_ * 1.55 - 0.1, 3.2, 0.9), (0, yo, 0.8), 2.7, 5.4, w_, (0.62, 0.84, 1.0), 0.25); c_.visible_transmission = True; c_.visible_glossy = False
    # bubbles pushed under where the stream lands, small drops that jump out
    rnd = random.Random(7); pv, pf = mesh_data(K.ico(1.0, sub=3)); many = lambda n: np.concatenate([pf + i * len(pv) for i in range(n)])            # noqa: E731
    foam = real_glass("tapfoam", (1, 1, 1), 0.75, shade=0.0); NB, ND = 130, 26
    B_ = [(rnd.random() * TAU, rnd.random(), rnd.uniform(0.004, 0.011), rnd.uniform(0.04, 0.20)) for _ in range(NB)]
    D_ = [(rnd.random() * TAU, rnd.random(), rnd.uniform(0.005, 0.0125), rnd.uniform(0.09, 0.27), rnd.uniform(0.07, 0.21), rnd.choice((2, 3))) for _ in range(ND)]
    bub = fast(np.zeros((NB * len(pv), 3)), many(NB), foam, True, loc=(0, yo, lv_)); drp = fast(np.zeros((ND * len(pv), 3)), many(ND), wa, True, loc=(0, yo, lv_))
    K.area("jetlight", (1.6, 0.8, 0.9), (0, yo, 0.7), 0.5, 30, (0.85, 0.93, 1.0), sy=1.6)

    def put(ob, v):
        ob.data.vertices.foreach_set("co", np.asarray(v, np.float32).ravel()); ob.data.update()

    def anim(u):
        p = TAU * u; o.data.vertices.foreach_set("co", jet(u).ravel()); o.data.update()
        h = 0.015 * np.exp(-d * 4.0) * np.cos(d * 66 - 7 * p) * np.clip(d / 0.06, 0, 1) + 0.0035 * np.sin(gx * 17 + 2 * p) * np.cos(gy * 14 - 3 * p + 1) - 0.045 * np.exp(-(d / 0.05) ** 2)
        h = h + 0.026 * np.exp(-((d - 0.088) / 0.022) ** 2) * (1 + 0.40 * np.sin(5 * an + 3 * p) * np.sin(2 * p + 1) + 0.35 * np.sin(8 * an - 4 * p)); h = h * (1 - ed ** 8)
        put(surf, np.stack([gx, gy, h], -1).reshape(-1, 3)); V = []
        for a, t0, sz, r1 in B_:
            t = (t0 + u) % 1.0; q = 0.065 + r1 * t; V.append(pv * sz * min(1, t * 9, (1 - t) * 6) + (q * math.cos(a), q * math.sin(a), 0.002))
        put(bub, np.concatenate(V)); V = []
        for a, t0, sz, r1, hh, k in D_:
            t = (t0 + k * u) % 1.0; q = 0.075 + r1 * t; V.append(pv * sz * min(1, t * 9, (1 - t) * 9) + (q * math.cos(a), q * math.sin(a), 4 * hh * t * (1 - t)))
        put(drp, np.concatenate(V))
    return anim


def clear_water(name, fade=None, tint=(0.86, 0.94, 0.98), body=0.10, edge=0.75):
    """Water seen against any background: clear in the middle, bright reflections and edges."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, (0.70, 0.86, 0.94), 0, 0.03, coat=1.0, coat_rough=0.01, emis=(0.60, 0.80, 0.92), power=0.10)
    lw = _new(m, "ShaderNodeLayerWeight", Blend=0.42)
    a = _loop_math(m, "MULTIPLY_ADD", _loop_math(m, "POWER", lw.outputs["Facing"], 1.5), edge, body)
    if fade:
        ge = _new(m, "ShaderNodeNewGeometry"); sp = _new(m, "ShaderNodeSeparateXYZ"); _wire(m, ge.outputs["Position"], sp.inputs[0])
        a = _loop_math(m, "MULTIPLY", a, remap(m, sp.outputs[2], fade[0], fade[1], 1, 0))
    nt = m.node_tree; out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"); b = _bsdf(m)
    tr = _new(m, "ShaderNodeBsdfTransparent"); tr.inputs[0].default_value = (1, 1, 1, 1) if fade else (*tint, 1)     # no tint where the jet fades out
    gl = _new(m, "ShaderNodeBsdfGlossy", Roughness=0.03); gl.inputs[0].default_value = (0.9, 0.96, 1, 1)
    m1, ad = _new(m, "ShaderNodeMixShader"), _new(m, "ShaderNodeMixShader")
    _wire(m, a, m1.inputs[0]); _wire(m, tr.outputs[0], m1.inputs[1]); _wire(m, b.outputs[0], m1.inputs[2])
    _wire(m, _loop_math(m, "MULTIPLY", a, 0.35), ad.inputs[0]); _wire(m, m1.outputs[0], ad.inputs[1]); _wire(m, gl.outputs[0], ad.inputs[2])
    _wire(m, ad.outputs[0], out.inputs[0])
    return m


def fade_z(m, a, b):
    """See-through from height a (solid) down to height b (gone)."""
    tc = _new(m, "ShaderNodeNewGeometry"); sp = _new(m, "ShaderNodeSeparateXYZ"); _wire(m, tc.outputs["Position"], sp.inputs[0])
    _wire(m, remap(m, sp.outputs[2], a, b, 1, 0), _bsdf(m).inputs["Alpha"])
    return m


# ================================================================== gas stove
@prop("gas_stove", loop=True, frames=72, yaw=-20, swing=5, tags="two burner gas stove, blue flames, glass top", cam=dict(dist=9, height=3.3, look=(0, 0, 0.3)))
def gas_stove():
    W, dp = 2.4, 1.36; zt = 0.40
    st = K.mat("gs_steel", (0.52, 0.525, 0.54), 1, 0.24, wear=0.06); blk = K.black_plastic()
    card((0.0, 4.6, 3.4), (0, 0, 0.3), 5.0, 2.0, 0.8); card((-4.0, 0.5, 2.6), (0, 0, 0.3), 1.6, 3.0, 0.8)
    # steel body with a sloping front, glass top with a steel edge
    side([(-0.60, 0.10), (-0.66, 0.12), (-0.655, 0.335), (-0.62, 0.36), (0.62, 0.36), (0.64, 0.34), (0.64, 0.12), (0.60, 0.10)], W - 0.08, st, 0.012)
    K.rbox(W, dp, 0.024, 0.07, (0, 0, zt - 0.027), st, 0.008)
    K.rbox(W - 0.02, dp - 0.02, 0.030, 0.065, (0, 0, zt), K.mat("gs_glass", (0.006, 0.007, 0.009), 0, 0.055, coat=1.0, coat_rough=0.02), 0.009)
    for x in (-1.0, 1.0):
        for y in (-0.48, 0.48):
            K.lathe([(0, 0), (0.055, 0), (0.062, 0.01), (0.048, 0.105), (0, 0.105)], (x, y, 0), K.rubber(), 40)
    iron = K.mat("castiron", (0.030, 0.031, 0.034), 0.3, 0.50, bump=(110, 0.30), wear=0.08); ch = K.chrome()
    fl = []
    for k, (x, r, n) in enumerate(((-0.60, 0.20, 18), (0.60, 0.25, 22))):
        z = zt + 0.015
        K.lathe([(0.0, 0.0), (0.36, 0.0), (0.40, 0.006), (0.415, 0.016), (0.42, 0.006), (0.42, 0.0)], (x, 0.05, z), st, 128, smooth=50)
        fl.append(burner((x, 0.05, z + 0.005), r, n, 0.17, lean=30, seed=k + 3))
        # pan support: ring and four bent bars
        K.torus(0.42, 0.013, (x, 0.05, z + 0.022), iron, seg=112)
        for j in range(4):
            a = TAU * j / 4 + PI / 4
            q = side([(0.14, 0.235), (0.43, 0.235), (0.455, 0.215), (0.455, 0.0), (0.425, 0.0), (0.425, 0.190), (0.40, 0.205), (0.155, 0.212)], 0.024, iron, 0.007)
            q.matrix_basis = Matrix.Translation((x, 0.05, z)) @ Matrix.Rotation(a, 4, "Z") @ q.matrix_basis
    # knobs on the front with a chrome ring
    for x in (-0.60, 0.60):
        g = K.empty((x, -0.655, 0.225)); g.rotation_euler = (math.radians(1), 0, 0)
        K.lathe([(0.0, 0.0), (0.118, 0.0), (0.118, 0.010), (0.108, 0.016), (0, 0.016)], m=ch, parent=g, rot=FRONT, seg=72)
        kn = K.empty((0, -0.014, 0), g); kn.rotation_euler = (0, math.radians(-90), 0)
        K.lathe([(0.098, 0.0), (0.098, 0.020), (0.090, 0.050), (0.080, 0.056), (0, 0.056)], m=blk, parent=kn, rot=FRONT, seg=72)
        side(K.rrect_pts(0.075, 0.185, 0.03), 0.040, blk, 0.012, (0, -0.075, 0), kn)
        K.box(0.007, 0.004, 0.060, (0, -0.1135, 0.055), K.mat("gsmark", (0.85, 0.85, 0.85), 0, 0.4), 0.001, parent=kn)
    # gas pipe at the back
    K.tube([(W / 2 - 0.10, 0.45, 0.24), (W / 2 + 0.06, 0.46, 0.24), (W / 2 + 0.16, 0.52, 0.20), (W / 2 + 0.17, 0.75, 0.06), (W / 2 + 0.05, 1.05, 0.045), (W / 2 - 0.4, 1.15, 0.045)], 0.036, K.mat("gaspipe", (0.42, 0.09, 0.025), 0, 0.45, wear=0.06))
    K.cyl(0.044, 0.06, (W / 2 + 0.01, 0.455, 0.24), K.brass(), "X")

    def anim(u):
        for f in fl:
            f(u)
    return anim


# ================================================================== RO water purifier
@prop("purifier", loop=True, frames=72, yaw=-20, swing=5, tags="RO water purifier with its filters, glass being filled", cam=dict(dist=9, height=1.55, look=(0, 0, 1.0)))
def purifier():
    soft_rim(); D.objects["rimR"].visible_glossy = False; W, dp, H = 1.16, 0.62, 2.0; z0 = 0.12
    blk = K.mat("pu_black", (0.018, 0.019, 0.022), 0, 0.16, coat=0.9, wear=0.05); gry = K.mat("pu_grey", (0.50, 0.51, 0.53), 0, 0.30, wear=0.05, coat=0.3)
    wh = soft_white("pu_white", (0.76, 0.77, 0.78), 0.24, 0.4)
    yb = dp / 2; yf = -dp / 2
    # rear case, side shells, base with drip shelf
    K.rbox(W, 0.10, H - 0.04, 0.07, (0, yb - 0.05, z0 + H / 2), blk, 0.02, axis="Y")
    zs = z0 + 0.98                                            # filters above, tank and tap below
    K.box(W - 0.02, dp - 0.10, 0.05, (0, 0.05, zs), blk, 0.012)
    K.rbox(W, dp - 0.04, 0.10, 0.07, (0, 0.02, z0 + H - 0.04), blk, 0.025)
    back = K.mat("pu_back", (0.55, 0.60, 0.64), 0, 0.45)
    K.box(W - 0.08, 0.02, 0.90, (0, yb - 0.11, z0 + 1.45), back, 0.004)
    # four upright filters with coloured labels, caps and tubes
    clr = K.mat("pu_tube", (0.80, 0.86, 0.90), 0, 0.15, alpha=0.65, coat=0.5)
    tb = K.mat("pu_tubeb", (0.03, 0.18, 0.62), 0, 0.3, coat=0.4)
    for i in range(4):
        x = -0.405 + i * 0.27; y = 0.0; z = zs + 0.045; r = 0.112
        K.lathe([(0, 0.0), (r * 0.80, 0.0), (r, 0.018), (r, 0.075), (r * 0.965, 0.082), (r * 0.965, 0.600), (r, 0.607), (r, 0.690), (r * 0.86, 0.720), (r * 0.42, 0.728), (r * 0.36, 0.775), (0, 0.777)], (x, y, z), wh, 72, smooth=35)
        lab = K.lathe([(r * 0.975, 0.088), (r * 0.975, 0.594)], (x, y, z), pic(f"filter{i}", 0.32, coat=0.4, alpha=False), 96)
        wrap(lab, 0.088, 0.594, 2.6)
        for k in range(14):
            a = TAU * k / 14; K.box(0.008, 0.014, 0.060, (x + r * math.cos(a), y + r * math.sin(a), z + 0.648), wh, 0.003, rot=(0, 0, a))
        if i < 3:
            K.tube([(x, y, z + 0.76), (x + 0.01, y, z + 0.835), (x + 0.135, y - 0.02, z + 0.862), (x + 0.26, y, z + 0.835), (x + 0.27, y, z + 0.76)], 0.016, tb)
        K.cyl(0.026, 0.03, (x, y, z + 0.782), tb, "Z", 0.006, 6)
    # clear cover over the filters
    gl = K.mat("pu_cover", (0.45, 0.55, 0.62), 0, 0.03, alpha=0.05, coat=0.5, coat_rough=0.01)
    pts = shift(K.rrect_pts(W - 0.005, 0.93, 0.05), 0, zs + 0.475)
    c_ = front(pts, 0.012, gl, 0.003, (0, yf + 0.03, 0)); c_.visible_shadow = False
    for s in (-1, 1):
        K.box(0.016, dp - 0.10, 0.94, (s * (W / 2 - 0.012), 0.03, zs + 0.475), blk, 0.004)
        K.box(0.026, 0.024, 0.95, (s * (W / 2 - 0.014), yf + 0.035, zs + 0.47), blk, 0.008)
    # lower part: water tank with a window
    zt0, zt1 = z0 + 0.36, zs - 0.03
    front(shift(K.rrect_pts(W, zt1 - zt0 + 0.02, 0.025), 0, (zt0 + zt1) / 2), 0.10, blk, 0.022, (0, yf + 0.055, 0), None, [shift(K.rrect_pts(0.50, 0.34, 0.05), -0.25, (zt0 + zt1) / 2 + 0.0)], seg=5)
    for s in (-1, 1):
        K.box(0.05, dp - 0.12, zt1 - zt0, (s * (W / 2 - 0.028), 0.03, (zt0 + zt1) / 2), blk, 0.012)
    K.box(W - 0.05, dp - 0.10, 0.05, (0, 0.03, zt0 + 0.012), blk, 0.012)
    zw = (zt0 + zt1) / 2
    K.box(0.52, 0.01, 0.40, (-0.25, yf + 0.30, zw), K.mat("pu_tankback", (0.50, 0.66, 0.76), 0, 0.4), 0.002)
    wt = K.mat("pu_water", (0.10, 0.42, 0.66), 0, 0.06, coat=1.0, emis=(0.06, 0.40, 0.72), power=0.35)
    K.box(0.52, 0.14, 0.24, (-0.25, yf + 0.20, zw - 0.07), wt, 0.004)
    K.box(0.50, 0.008, 0.34, (-0.25, yf + 0.035, zw), gl, 0.002)
    for i in range(4):
        K.box(0.045 if i % 2 else 0.075, 0.003, 0.006, (-0.455, yf + 0.0295, zw - 0.11 + i * 0.07), K.mat("pu_mark", (0.85, 0.9, 0.93), 0, 0.4), 0.001)
    K.quad(0.42, 0.42 * 260 / 900, (0.27, yf + 0.0035, zw + 0.115), pic("purifier", 0.3))
    for i, rgb in enumerate(((0.10, 0.95, 0.25), (0.15, 0.55, 1.0), (0.10, 0.95, 0.25))):
        K.cyl(0.011, 0.006, (0.18 + i * 0.09, yf + 0.003, zw + 0.015), K.glow(f"puled{i}", rgb, 3.0), "Y", 0.002, 24)
    # tap, glass and drip tray
    ch = K.chrome(); xt = 0.27; yt = yf - 0.05; ztap = zw - 0.095
    K.cyl(0.052, 0.045, (xt, yf - 0.012, ztap), ch, "Y"); K.cyl(0.030, 0.10, (xt, yt - 0.01, ztap), ch, "Y")
    K.lathe([(0, 0.05), (0.036, 0.045), (0.040, 0.02), (0.040, -0.03), (0.028, -0.045), (0.024, -0.105), (0.018, -0.108), (0, -0.10)], (xt, yt - 0.055, ztap), ch, 48)
    lv = K.rbox(0.055, 0.17, 0.018, 0.024, (xt, yt - 0.09, ztap + 0.066), K.mat("pu_lever", (0.03, 0.22, 0.62), 0, 0.25, coat=0.6), 0.006, (math.radians(-16), 0, 0))
    K.rbox(W, dp + 0.30, 0.09, 0.08, (0, -0.13, z0 - 0.02), blk, 0.025)
    for x in (-0.42, 0.42):
        K.box(0.14, 0.5, 0.05, (x, 0.0, 0.05), K.rubber(), 0.01)
    K.rbox(0.36, 0.26, 0.012, 0.05, (xt, yt - 0.10, z0 + 0.027), gry, 0.004)
    for i in range(7):
        K.box(0.29, 0.010, 0.006, (xt, yt - 0.19 + i * 0.030, z0 + 0.034), blk, 0.002)
    # glass tumbler
    zg = z0 + 0.038; xg, yg = xt, yt - 0.055
    gm = clear_water("pu_glass", None, (0.93, 0.97, 0.98), 0.05, 0.60)
    K.lathe([(0, 0.0), (0.078, 0.0), (0.084, 0.006), (0.104, 0.27), (0.099, 0.272), (0.080, 0.022), (0, 0.022)], (xg, yg, zg), gm, 72, smooth=50)
    wi = K.mat("pu_wing", (0.55, 0.78, 0.88), 0, 0.04, alpha=0.34, coat=1.0, emis=(0.4, 0.7, 0.85), power=0.05)
    K.lathe([(0, 0.024), (0.079, 0.024), (0.0915, 0.175), (0.088, 0.171), (0, 0.171)], (xg, yg, zg), wi, 72, smooth=40)
    n, k = 60, 20; ztop = ztap - 0.105; L = ztop - (zg + 0.165)
    T, A = np.meshgrid(np.linspace(0, 1, n + 1), np.arange(k) * TAU / k, indexing="ij")
    F = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(n) for j in range(k)]

    def jet(u):
        r = 0.017 / (1 + 1.2 * T) ** 0.25 * (1 + 0.13 * np.sin(TAU * (4 * T - 13 * u)) + 0.10 * np.sin(TAU * (7 * T - 21 * u) + 2 * A))
        return np.stack([xg + r * np.cos(A), yg + r * np.sin(A), ztop - L * T], 2).reshape(-1, 3).astype(np.float32)
    o = fast(jet(0), F, K.mat("pu_jet", (0.70, 0.86, 0.94), 0, 0.03, coat=1.0, alpha=0.62, emis=(0.6, 0.8, 0.9), power=0.12), True)
    K.area("pul", (-0.25, yf + 0.2, zw + 0.14), (-0.25, yf + 0.25, zw - 0.2), 0.3, 1.5, (0.8, 0.95, 1.0), sy=0.1, reflect=False)
    K.area("puf", (0, yf + 0.10, z0 + H - 0.12), (0, 0.05, zs), 0.9, 5, (1, 1, 1), sy=0.08, reflect=False)

    def anim(u):
        o.data.vertices.foreach_set("co", jet(u).ravel()); o.data.update()
    return anim


# ================================================================== mixer grinder
@prop("mixer", swing=22, yaw=-24, tags="mixer grinder with steel jar", cam=dict(dist=9, height=1.9, look=(0, 0, 1.0)))
def mixer():
    red = K.mat("mx_body", (0.30, 0.008, 0.014), 0, 0.16, coat=1.0, coat_rough=0.03, wear=0.04); blk = K.mat("mx_black", (0.018, 0.019, 0.022), 0, 0.28, wear=0.06, coat=0.4)
    st = K.mat("mx_steel", (0.62, 0.625, 0.635), 1, 0.21, wear=0.03)
    ch = K.chrome(); fl = noise(st, (0.6, 0.6, 150), 3, 0.7); bumpy(st, fl, 0.05, 0.003)          # polished in circles, very fine lines round the jar
    soft_card((-3.8, -2.6, 1.7), (0, 0, 1.2), 1.5, 4.2, 2.1); soft_card((3.8, -1.8, 1.7), (0, 0, 1.2), 0.9, 4.2, 1.7, (0.90, 0.95, 1.0)); soft_card((0.6, -7.0, 1.4), (0, 0, 1.2), 8.0, 6.0, 0.24)
    # motor body: rounded-square loft that narrows to the top
    secs = []
    for z, wx, wy, y in K.smooth_profile(((0.05, 0.60, 0.66, -0.06), (0.08, 0.625, 0.69, -0.06), (0.16, 0.63, 0.69, -0.06), (0.28, 0.60, 0.64, -0.04), (0.42, 0.545, 0.56, -0.015), (0.56, 0.495, 0.50, 0), (0.68, 0.465, 0.465, 0), (0.735, 0.450, 0.450, 0), (0.755, 0.420, 0.420, 0)), 4):
        p_ = 3.4 - 1.2 * min(1, z / 0.72)
        secs.append([(a, b + y, z) for a, b in K.superellipse(wx, wy, p_, 72)])
    b = K.loft(secs, red, smooth=60); K.subsurf(b, 1); K.apply(b); whole = b.copy(); whole.data = b.data.copy(); K.link(whole); whole.hide_render = True
    # cooling slots really cut through the shell on both sides, a black liner is seen behind them
    tool = None
    for sg in (-1, 1):
        for i in range(6):
            q = K.rbox(0.30 - 0.012 * i, 0.0145, 0.20, 0.0070, (sg * 0.590, -0.03, 0.215 + i * 0.036), None, 0); q.rotation_euler = (PI / 2, 0, PI / 2)
            K.apply(q)
            if tool is None:
                tool = q
            else:
                K.cut(tool, q, "UNION")
    K.cut(b, tool)
    md = b.modifiers.new("n", "DATA_TRANSFER"); md.object = whole; md.use_loop_data = True; md.data_types_loops = {"CUSTOM_NORMAL"}; md.loop_mapping = "POLYINTERP_NEAREST"; md.max_distance = 0.004; md.use_max_distance = True      # the shine runs on undisturbed round the slots
    K.loft([[(x * 0.95, (y - 0.0) * 0.95, z) for x, y, z in s_] for s_ in secs], K.mat("mx_in", (0.010, 0.010, 0.012), 0, 0.6), smooth=60)
    K.loft([[(a, b_ - 0.06, z) for a, b_ in K.superellipse(wx, wx * 1.10, 3.4, 72)] for z, wx in ((0.012, 0.585), (0.03, 0.605), (0.062, 0.610))], blk, smooth=40)
    for x in (-0.42, 0.42):
        for y in (-0.55, 0.42):
            K.cyl(0.07, 0.03, (x, y, 0.013), K.rubber(), verts=32)
    K.lathe([(0.445, 0.748), (0.445, 0.775), (0.425, 0.790), (0.375, 0.792), (0.36, 0.77), (0, 0.77)], m=blk, smooth=40)
    # rotary switch on the front with a scale
    fa = math.radians(-13)
    g = K.empty((0, -0.690, 0.345)); g.rotation_euler = (fa * 1.05, 0, 0)
    front(circle(0.215, 96), 0.05, blk, 0.012, (0, 0.012, 0), g)
    K.torus(0.215, 0.008, (0, -0.010, 0), ch, "Y", g, 96)
    K.quad(0.40, 0.40, (0, -0.0142, 0), pic("mixer", 0.35), parent=g)
    kn = K.empty((0, -0.014, 0), g); kn.rotation_euler = (0, math.radians(0), 0)
    K.lathe([(0.108, 0.0), (0.108, 0.022), (0.098, 0.040), (0, 0.042)], m=ch, parent=kn, rot=FRONT, seg=72, smooth=35)
    side(K.rrect_pts(0.055, 0.185, 0.022), 0.038, blk, 0.010, (0, -0.060, 0), kn); K.box(0.008, 0.004, 0.05, (0, -0.089, 0.055), K.mat("gsmark", (0.85, 0.85, 0.85), 0, 0.4), 0.001, parent=kn)
    # jar: black collar, steel wall with two pressed rings, lip
    z = 0.785
    K.lathe([(0, z), (0.30, z), (0.335, z + 0.02), (0.345, z + 0.05), (0.345, z + 0.13), (0.330, z + 0.155), (0.31, z + 0.16)], m=blk, smooth=40)
    for k in range(18):
        a = TAU * k / 18; K.box(0.014, 0.022, 0.085, (0.346 * math.cos(a), 0.346 * math.sin(a), z + 0.09), blk, 0.005, rot=(0, 0, a))
    zj = z + 0.155
    wall = [(0.318, 0.0), (0.330, 0.010), (0.336, 0.024)]
    for (r0, h0), (r1, h1) in (((0.338, 0.036), (0.373, 0.200)), ((0.379, 0.234), (0.414, 0.436)), ((0.420, 0.470), (0.446, 0.622))):      # straight walls between pressed rings
        wall += [(r0 + (r1 - r0) * t, h0 + (h1 - h0) * t) for t in (0, 0.04, 0.2, 0.4, 0.6, 0.8, 0.96, 1)]
        if h1 < 0.6:
            wall += [(r1 + 0.007 * math.sin(PI * t) + 0.006 * t, h1 + 0.034 * t) for t in (0.15, 0.3, 0.45, 0.6, 0.75, 0.88)]
    wall += [(0.456, 0.632), (0.463, 0.644), (0.462, 0.656), (0.454, 0.662), (0.443, 0.655), (0.434, 0.60)]
    K.lathe([(r, zj + h) for r, h in wall], m=st, smooth=60, seg=160)
    # see-through lid with cap
    pc = K.mat("mx_lid", (0.72, 0.80, 0.86), 0, 0.06, alpha=0.32, coat=1.0)
    K.lathe([(0.468, zj + 0.635), (0.474, zj + 0.64), (0.474, zj + 0.69), (0.455, zj + 0.715)] + K.smooth_profile([(0.44, zj + 0.72), (0.38, zj + 0.785), (0.24, zj + 0.825), (0.13, zj + 0.832)], 6) + [(0.13, zj + 0.86)], m=pc, smooth=45, seg=128)
    K.torus(0.462, 0.016, (0, 0, zj + 0.672), K.rubber(), seg=128)
    K.lathe([(0.150, zj + 0.835), (0.150, zj + 0.862), (0.128, zj + 0.875), (0.120, zj + 0.92), (0.105, zj + 0.935), (0, zj + 0.938)], m=blk, smooth=35)
    # handle on the right
    A = K.empty((0, 0, zj)); A.rotation_euler = (0, 0, math.radians(-12))
    path = [(0.40, 0.57), (0.52, 0.60), (0.62, 0.585), (0.675, 0.50), (0.665, 0.36), (0.625, 0.20), (0.585, 0.10), (0.555, 0.045)]
    P = K.smooth_profile(path, 5); secs = []
    for i, (x, h) in enumerate(P):
        x2, h2 = P[min(i + 1, len(P) - 1)]; x1, h1 = P[max(i - 1, 0)]; d = Vector((x2 - x1, h2 - h1)).normalized(); t = i / (len(P) - 1)
        w_ = 0.050 + 0.014 * math.sin(PI * t); th = 0.034
        secs.append([(x - d.y * q, y, h + d.x * q) for y, q in K.superellipse(w_, th, 2.8, 28)])
    K.loft(secs, blk, parent=A, smooth=60)
    K.box(0.10, 0.075, 0.060, (0.415, 0, 0.57), st, 0.012, parent=A); K.box(0.22, 0.062, 0.030, (0.44, 0, 0.055), st, 0.010, parent=A)
    # mains cable: out of a bend guard at the back, round the machine on the floor to a three-pin plug
    K.lathe([(0.050, 0.0), (0.046, 0.05), (0.036, 0.13), (0.032, 0.14), (0, 0.14)], (0.30, 0.545, 0.105), blk, 32, rot=(-PI / 2, 0, 0))
    cb = K.mat("mx_cable", (0.030, 0.031, 0.034), 0, 0.42, wear=0.05)
    K.tube([(0.30, 0.62, 0.105), (0.31, 0.74, 0.085), (0.42, 0.86, 0.036), (0.70, 0.86, 0.028), (0.93, 0.66, 0.028), (0.93, 0.36, 0.028), (0.83, 0.12, 0.028), (0.845, -0.10, 0.050), (0.86, -0.20, 0.075)], 0.026, cb)
    g = K.empty((0.875, -0.27, 0.085)); g.rotation_euler = (0, 0, math.radians(12))                 # plug lying on its side, pins to the front
    K.loft([[(x, y, z) for x, z in K.superellipse(wx, wz, 3.2, 40)] for y, wx, wz in ((0.10, 0.036, 0.034), (0.05, 0.044, 0.040), (0.02, 0.080, 0.066), (-0.02, 0.098, 0.080), (-0.075, 0.100, 0.082), (-0.088, 0.094, 0.077))], blk, parent=g, smooth=50)
    br = K.brass()
    for x, z, r, l_ in ((0, 0.040, 0.0150, 0.115), (-0.048, -0.030, 0.0115, 0.092), (0.048, -0.030, 0.0115, 0.092)):
        K.cyl(r, l_, (x, -0.085 - l_ / 2, z), br, "Y", 0.004, 32, parent=g)


# ================================================================== table lamp
@prop("lamp", swing=14, yaw=-10, tags="table lamp with a glowing fabric shade", cam=dict(dist=9, height=1.35, look=(0, 0, 1.0)))
def lamp():
    soft_rim(0.25, "key"); soft_rim(0.6, "fill"); soft_rim(0.5, "top"); D.objects["key"].data.color = (1, 0.93, 0.85); zb = 1.33                      # height of the bulb
    br = K.mat("lampbrass", (0.62, 0.42, 0.17), 1, 0.27, wear=0.09); cer = mottled("lampcer", [(0.3, (0.020, 0.115, 0.125)), (0.6, (0.035, 0.190, 0.200)), (0.8, (0.075, 0.270, 0.265))], 5, 0.16, coat=0.8)
    K.lathe([(0, 0.0), (0.36, 0.0), (0.375, 0.012), (0.375, 0.040), (0.36, 0.055), (0.25, 0.068), (0.17, 0.085), (0.155, 0.11), (0.155, 0.13)], m=br, smooth=35)
    K.lathe(K.smooth_profile([(0.150, 0.13), (0.235, 0.20), (0.325, 0.34), (0.335, 0.47), (0.27, 0.62), (0.16, 0.74), (0.105, 0.83), (0.095, 0.90)], 10), m=cer, smooth=80)
    K.lathe([(0.105, 0.895), (0.112, 0.905), (0.105, 0.925), (0.045, 0.94), (0.030, 0.95), (0.030, 1.05), (0.055, 1.06), (0.055, 1.17), (0.03, 1.18), (0, 1.18)], m=br, smooth=40)
    # bulb and frame
    K.lathe(K.smooth_profile([(0.045, 1.17), (0.055, 1.22), (0.105, 1.30), (0.115, 1.37), (0.085, 1.43), (0.0, 1.46)], 6), m=K.glow("lampbulb", (1.0, 0.70, 0.36), 30), smooth=180).visible_shadow = False
    for k in range(3):
        a = TAU * k / 3; K.tube([(0.03 * math.cos(a), 0.03 * math.sin(a), 1.83), (0.38 * math.cos(a), 0.38 * math.sin(a), 1.83)], 0.007, br, smooth_path=False)
    K.tube([(0.05, 0, 1.12), (0.14, 0, 1.20), (0.17, 0, 1.45), (0.10, 0, 1.72), (0, 0, 1.82)], 0.007, br); K.tube([(-0.05, 0, 1.12), (-0.14, 0, 1.20), (-0.17, 0, 1.45), (-0.10, 0, 1.72), (0, 0, 1.82)], 0.007, br)
    K.lathe([(0, 1.815), (0.02, 1.815), (0.02, 1.86), (0.034, 1.875), (0.026, 1.905), (0, 1.915)], m=br, seg=40)
    # linen shade: light goes through the cloth
    m = D.materials.new("linen"); m.use_nodes = True; nt = m.node_tree; b = _bsdf(m)
    tc = _new(m, "ShaderNodeTexCoord"); sp = _new(m, "ShaderNodeSeparateXYZ"); _wire(m, tc.outputs["Object"], sp.inputs[0])
    an = _loop_math(m, "ARCTAN2", sp.outputs[1], sp.outputs[0]); cv = _new(m, "ShaderNodeCombineXYZ")
    _wire(m, _loop_math(m, "MULTIPLY", an, 0.55), cv.inputs[0]); _wire(m, sp.outputs[2], cv.inputs[1])
    fac = None
    for sc in ((230, 9, 1), (9, 230, 1)):                    # threads both ways
        mp = _new(m, "ShaderNodeMapping"); mp.inputs["Scale"].default_value = sc; _wire(m, cv.outputs[0], mp.inputs[0])
        t = _new(m, "ShaderNodeTexNoise", Scale=1.0, Detail=2.0); _wire(m, mp.outputs[0], t.inputs["Vector"])
        fac = t.outputs["Fac"] if fac is None else _loop_math(m, "MULTIPLY_ADD", t.outputs["Fac"], 0.5, _loop_math(m, "MULTIPLY", fac, 0.5))
    col = ramp(m, fac, [(0.34, (0.16, 0.115, 0.055)), (0.60, (0.26, 0.195, 0.10))])
    di, tl, mx = _new(m, "ShaderNodeBsdfDiffuse"), _new(m, "ShaderNodeBsdfTranslucent"), _new(m, "ShaderNodeMixShader", Fac=0.45)
    _wire(m, col, di.inputs[0]); tl.inputs[0].default_value = (0.19, 0.092, 0.022, 1); _wire(m, di.outputs[0], mx.inputs[1]); _wire(m, tl.outputs[0], mx.inputs[2])
    # cloth lets most light straight on: where the line of sight passes near the bulb it glows brightest, and fades to amber at the edges
    ge = _new(m, "ShaderNodeNewGeometry"); d = _new(m, "ShaderNodeVectorMath"); d.operation = "SUBTRACT"; d.inputs[0].default_value = (0, 0, zb); _wire(m, ge.outputs["Position"], d.inputs[1])
    cr = _new(m, "ShaderNodeVectorMath"); cr.operation = "CROSS_PRODUCT"; _wire(m, d.outputs[0], cr.inputs[0]); _wire(m, ge.outputs["Incoming"], cr.inputs[1])
    ln = _new(m, "ShaderNodeVectorMath"); ln.operation = "LENGTH"; _wire(m, cr.outputs[0], ln.inputs[0]); q = ln.outputs["Value"]
    gauss = lambda w, k: _loop_math(m, "MULTIPLY", _loop_math(m, "EXPONENT", _loop_math(m, "MULTIPLY", _loop_math(m, "POWER", q, 2.0), -1 / w ** 2)), k)            # noqa: E731
    lvl = _loop_math(m, "ADD", _loop_math(m, "ADD", gauss(0.15, 1.7), gauss(0.36, 0.62)), 0.09)
    seam = _loop_math(m, "SUBTRACT", 1.0, _loop_math(m, "MULTIPLY", _loop_math(m, "LESS_THAN", _loop_math(m, "ABSOLUTE", _loop_math(m, "ADD", an, 1.15)), 0.022), 0.30))       # the overlap where the cloth is glued
    wv = remap(m, fac, 0.36, 0.62, 0.72, 1.12)                # threads
    lvl = _loop_math(m, "MULTIPLY", _loop_math(m, "MULTIPLY", lvl, seam), wv)
    em = _new(m, "ShaderNodeEmission"); _wire(m, ramp(m, q, [(0.0, (1.0, 0.80, 0.42)), (0.16, (1.0, 0.64, 0.20)), (0.34, (1.0, 0.52, 0.13)), (0.60, (0.95, 0.40, 0.07))]), em.inputs[0]); _wire(m, lvl, em.inputs[1])
    ad = _new(m, "ShaderNodeAddShader"); _wire(m, mx.outputs[0], ad.inputs[0]); _wire(m, em.outputs[0], ad.inputs[1])
    _wire(m, ad.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs[0])
    sh = K.lathe([(0.62, 1.06), (0.40, 1.84)], m=m, seg=160, smooth=30); sh.visible_glossy = False
    tape = K.mat("tape", (0.36, 0.26, 0.15), 0, 0.7, emis=(1.0, 0.45, 0.13), power=0.10)
    for r, z in ((0.6185, 1.066), (0.402, 1.835)):
        K.lathe([(r - 0.010, z - 0.016), (r + 0.003, z - 0.016), (r - 0.003, z + 0.016), (r - 0.012, z + 0.016), (r - 0.010, z - 0.016)], m=tape, seg=160, smooth=40)
    K.point((0, 0, zb), 42, (1.0, 0.70, 0.36), 0.07)
    # the light that leaves the open bottom: a warm pool on the floor that fades out, stronger near the foot
    pm = D.materials.new("pool"); pm.use_nodes = True; nt = pm.node_tree; nt.nodes.clear()
    ge, ln = _new(pm, "ShaderNodeTexCoord"), _new(pm, "ShaderNodeVectorMath"); ln.operation = "LENGTH"; _wire(pm, ge.outputs["Object"], ln.inputs[0])
    f = _new(pm, "ShaderNodeMapRange"); f.interpolation_type = "SMOOTHERSTEP"; _wire(pm, ln.outputs["Value"], f.inputs[0])
    for i, v in enumerate((0.10, 1.12, 0.52, 0.0)):
        f.inputs[i + 1].default_value = v
    tr, em, mx, out = _new(pm, "ShaderNodeBsdfTransparent"), _new(pm, "ShaderNodeEmission", Strength=0.62), _new(pm, "ShaderNodeMixShader"), _new(pm, "ShaderNodeOutputMaterial")
    em.inputs[0].default_value = (1.0, 0.64, 0.33, 1); _wire(pm, f.outputs[0], mx.inputs[0]); _wire(pm, tr.outputs[0], mx.inputs[1]); _wire(pm, em.outputs[0], mx.inputs[2]); _wire(pm, mx.outputs[0], out.inputs[0])
    po = K.lathe([(0, 0), (1.15, 0)], (0, 0, 0.003), pm, 96); po.name = "ground_pool"; po["nofit"] = 1; po.visible_shadow = po.visible_diffuse = False
    K.tube([(-0.30, 0.15, 0.03), (-0.45, 0.30, 0.02), (-0.70, 0.40, 0.018), (-0.62, 0.75, 0.018), (-0.20, 0.95, 0.018), (0.10, 1.30, 0.018)], 0.016, K.mat("lampcord", (0.05, 0.045, 0.04), 0, 0.5))


# ================================================================== remote control
@prop("remote", swing=20, yaw=-22, ground=False, tags="TV remote control", cam=dict(dist=9, height=2.2, look=(0, 0, 1.0)))
def remote():
    g = K.empty((0, 0, 1.0)); g.rotation_euler = (math.radians(-24), math.radians(10), 0)
    W, H = 0.60, 2.16
    blk = K.mat("rm_body", (0.024, 0.025, 0.029), 0, 0.30, wear=0.07, coat=0.35, bump=(240, 0.03)); face = K.mat("rm_face", (0.010, 0.011, 0.013), 0, 0.30, wear=0.05, coat=0.2, coat_rough=0.2)
    sil = K.mat("rm_trim", (0.42, 0.425, 0.44), 1, 0.28, wear=0.05)
    K.loft([[(x * k, y, z * k2) for x, z in K.rrect_pts(W, H, 0.12, 14)] for y, k, k2 in ((-0.055, 0.985, 0.996), (-0.045, 1.0, 1.0), (0.0, 1.0, 1.0), (0.05, 0.96, 0.988), (0.085, 0.86, 0.96), (0.098, 0.70, 0.92))], blk, parent=g, smooth=50)
    front(K.rrect_pts(W + 0.006, H + 0.006, 0.122, 14), 0.014, sil, 0.005, (0, -0.040, 0), g)
    front(K.rrect_pts(W - 0.030, H - 0.030, 0.105, 14), 0.030, face, 0.008, (0, -0.050, 0), g)
    key = K.mat("rm_key", (0.075, 0.078, 0.086), 0, 0.42, wear=0.05, sss=0.05); red = K.mat("rm_red", (0.62, 0.014, 0.010), 0, 0.32, coat=0.4)
    sx, sz = 0.54 / 500, 2.10 / 1800 * 0.985                  # picture 500 x 1800 lies on the keys
    X = lambda px: (px - 250) * sx                            # noqa: E731
    Z = lambda py: (900 - py) * sz                            # noqa: E731
    yk = -0.078

    def button(pts, x, z, m=key, h=0.030):
        front(pts, h, m, 0.011, (x, yk + h / 2 - 0.004, z), g, seg=4)
    button(circle(0.058, 40), X(110), Z(130), red); button(K.rrect_pts(0.155, 0.078, 0.036), X(390), Z(130))
    for i in range(12):
        button(K.rrect_pts(0.118, 0.092, 0.040), X(110 + 140 * (i % 3)), Z(300 + 118 * (i // 3)))
    for x in (110, 390):
        button(K.rrect_pts(0.118, 0.285, 0.055), X(x), Z(862))
    for z in (790, 935):
        button(K.rrect_pts(0.120, 0.086, 0.040), X(250), Z(z))
    front(circle(0.198, 72), 0.030, key, 0.011, (0, yk + 0.011, Z(1190)), g, [circle(0.090, 56)]); button(circle(0.080, 56), 0, Z(1190), K.mat("rm_ok", (0.13, 0.135, 0.145), 0, 0.35, wear=0.05))
    K.torus(0.202, 0.005, (0, yk + 0.014, Z(1190)), sil, "Y", g, 96)
    for i, rgb in enumerate(((0.62, 0.02, 0.014), (0.03, 0.36, 0.07), (0.74, 0.48, 0.02), (0.02, 0.14, 0.55))):
        button(K.rrect_pts(0.092, 0.050, 0.022), X(97 + 102 * i), Z(1440), K.mat(f"rm_c{i}", rgb, 0, 0.34, coat=0.3))
    for i in range(6):
        button(K.rrect_pts(0.112, 0.062, 0.028), X(110 + 140 * (i % 3)), Z(1540 + 88 * (i // 3)))
    K.quad(0.54, 2.10 * 0.985, (0, yk - 0.0055, 0), pic("remote", 0.4), parent=g)
    K.rbox(0.24, 0.05, 0.05, 0.02, (0, 0.0, H / 2 - 0.012), K.mat("rm_ir", (0.05, 0.006, 0.010), 0, 0.05, coat=1.0), 0.008, parent=g)


# ================================================================== loudspeaker
def wood_mat(name, stops, axis="Z", rough=0.32, coat=0.4, k=1.0):
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, stops[1][1], 0, rough, coat=coat, coat_rough=0.12)
    s = {"X": (0.8, 16, 16), "Y": (16, 0.8, 16), "Z": (16, 16, 0.8)}[axis]
    a = noise(m, tuple(q * k for q in s), 6, 0.62); b = noise(m, tuple(q * 6 * k for q in s), 3, 0.6)
    f = _loop_math(m, "MULTIPLY_ADD", b, 0.30, _loop_math(m, "MULTIPLY", a, 0.72))
    _wire(m, ramp(m, f, stops), _bsdf(m).inputs["Base Color"]); return bumpy(m, b, 0.07, 0.004)


@prop("speaker", loop=True, frames=72, yaw=-26, swing=4, tags="loudspeaker, paper cone moving with the bass", cam=dict(dist=9, height=1.5, look=(0, 0, 1.0)))
def speaker():
    soft_rim(); W, dp, H = 1.16, 0.98, 2.0; yf = -dp / 2; zw, zt = 0.72, 1.54
    wood = wood_mat("sp_wood", [(0.30, (0.055, 0.020, 0.008)), (0.50, (0.17, 0.070, 0.026)), (0.70, (0.30, 0.140, 0.055))], "Z", 0.46, 0.1)
    baf = K.mat("sp_baffle", (0.030, 0.031, 0.034), 0, 0.42, wear=0.06, bump=(260, 0.05)); st = K.steel(); alu = K.mat("sp_ring", (0.46, 0.465, 0.48), 1, 0.24, wear=0.05)
    front(K.rrect_pts(W, H, 0.030), dp - 0.05, wood, 0.012, (0, 0.025, H / 2 + 0.03), None, [circle(0.440, 96, 0, zw - H / 2 - 0.03), circle(0.10, 48, 0, zt - H / 2 - 0.03), circle(0.080, 48, -0.36, 1.27 - H / 2 - 0.03)])
    K.box(W - 0.05, 0.02, H - 0.05, (0, dp / 2 - 0.02, H / 2 + 0.03), K.mat("hole", (0.012, 0.012, 0.012), 0, 0.5), 0)
    front(shift(K.rrect_pts(W - 0.035, H - 0.035, 0.022), 0, H / 2 + 0.03), 0.055, baf, 0.010, (0, yf + 0.010, 0), None, [circle(0.440, 128, 0, zw), circle(0.205, 96, 0, zt), circle(0.080, 64, -0.36, 1.27)])
    yb = yf - 0.018
    rub = K.mat("sp_rubber", (0.014, 0.014, 0.016), 0, 0.34, wear=0.06); cone = K.mat("sp_cone", (0.30, 0.185, 0.070), 0, 0.42, bump=(70, 0.12), coat=0.12, wear=0.07)
    # woofer: ring with screws, rubber surround, woven cone, dust cap
    K.lathe([(0.440, 0.0), (0.500, 0.0), (0.506, 0.008), (0.500, 0.020), (0.470, 0.026), (0.445, 0.020), (0.438, 0.0), (0.436, -0.03)], (0, yb, zw), alu, 160, rot=FRONT, smooth=40)
    for k in range(8):
        a = TAU * (k + 0.5) / 8; screw((0.472 * math.cos(a), yb - 0.024, zw + 0.472 * math.sin(a)), 0.017, K.dark_metal(), turn=k)
    A = 0.030
    r_ = np.linspace(0, 1, 13)
    sur = [(0.438 - 0.075 * t, 0.012 + 0.036 * math.sin(PI * t)) for t in r_]            # half roll
    con = [(0.363 - (0.363 - 0.135) * t, 0.008 - 0.150 * t ** 0.86) for t in np.linspace(0, 1, 16)]
    dcap = [(0.140 * math.cos(q), -0.132 + 0.075 * math.sin(q)) for q in np.linspace(0, PI / 2, 14)]
    dcap[-1] = (0.0, dcap[-1][1])
    parts = []
    for pr, m, w in ((sur, rub, 1), (con, cone, 0), (dcap, rub, 0)):
        o = K.lathe(pr, (0, yb, zw), m, 144, rot=FRONT, smooth=60); co = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("co", co); parts.append((o, co.reshape(-1, 3), w))
    K.torus(0.363, 0.0045, (0, yb - 0.010, zw), rub, "Y", seg=144)
    # tweeter: plate, horn, silk dome
    K.lathe([(0.205, 0.0), (0.232, 0.0), (0.236, 0.007), (0.230, 0.017), (0.205, 0.020)] + K.smooth_profile([(0.190, 0.017), (0.13, -0.004), (0.095, -0.020), (0.088, -0.026)], 6), (0, yb, zt), alu, 128, rot=FRONT, smooth=45)
    K.lathe([(0.088, -0.026), (0.080, -0.016), (0.072, -0.022)] + [(0.070 * math.cos(q), -0.022 + 0.040 * math.sin(q)) for q in np.linspace(0, PI / 2 - 0.02, 12)] + [(0, 0.018)], (0, yb, zt), K.mat("sp_silk", (0.045, 0.047, 0.055), 0, 0.30, sheen=0.4, coat=0.4), 96, rot=FRONT, smooth=80)
    for k in range(4):
        a = TAU * (k + 0.5) / 4; screw((0.219 * math.cos(a), yb - 0.017, zt + 0.219 * math.sin(a)), 0.010, K.dark_metal(), turn=k)
    # bass port and feet
    K.lathe([(0.105, 0.0), (0.102, 0.008), (0.086, 0.008), (0.074, -0.02), (0.070, -0.30), (0, -0.30)], (-0.36, yb, 1.27), K.mat("sp_port", (0.016, 0.016, 0.018), 0, 0.35), 72, rot=FRONT, smooth=60)
    for x in (-0.44, 0.44):
        for y in (-0.34, 0.36):
            K.cyl(0.055, 0.045, (x, y, 0.020), K.rubber(), verts=40)
    K.box(0.15, 0.006, 0.030, (0.38, yf - 0.019, 1.24), K.gold(), 0.002)

    def anim(u):
        d = 0.034 * (0.62 * math.sin(TAU * 8 * u) + 0.38 * math.sin(TAU * 16 * u + 0.8))
        for o, base, w in parts:
            v = base.copy()
            k = np.clip((0.438 - np.hypot(v[:, 0], v[:, 1])) / 0.075, 0, 1) if w else 1.0
            v[:, 2] += d * k; o.data.vertices.foreach_set("co", v.ravel()); o.data.update()
    return anim


# ================================================================== radio
@prop("radio", swing=20, yaw=-22, tags="old wooden transistor radio with dial and aerial", cam=dict(dist=9, height=1.7, look=(0, 0, 0.7)))
def radio():
    soft_rim(); W, dp, H = 2.1, 0.56, 1.20; yf = -dp / 2; zc = H / 2 + 0.04
    wood = wood_mat("ra_wood", [(0.30, (0.050, 0.017, 0.007)), (0.50, (0.155, 0.058, 0.020)), (0.70, (0.28, 0.120, 0.042))], "X", 0.36, 0.45)
    gd = K.mat("ra_gold", (0.78, 0.56, 0.26), 1, 0.24, wear=0.06); blk = K.mat("ra_black", (0.020, 0.018, 0.017), 0, 0.30, coat=0.5, wear=0.06); iv = K.mat("ra_ivory", (0.68, 0.60, 0.44), 0, 0.28, coat=0.5, wear=0.05)
    front(shift(K.rrect_pts(W, H, 0.17, 16), 0, zc), dp, wood, 0.030, (0, 0, 0), seg=6)
    front(shift(K.rrect_pts(W - 0.10, H - 0.10, 0.13, 14), 0, zc), 0.03, gd, 0.008, (0, yf + 0.004, 0))
    front(shift(K.rrect_pts(W - 0.13, H - 0.13, 0.12, 14), 0, zc), 0.03, blk, 0.006, (0, yf - 0.003, 0))
    # speaker cloth with a grille of metal bars
    cl = K.mat("ra_cloth", (0.30, 0.215, 0.115), 0, 0.85, sheen=0.4)
    ck = _new(cl, "ShaderNodeTexChecker", Scale=95.0); tc = _new(cl, "ShaderNodeTexCoord"); _wire(cl, tc.outputs["Object"], ck.inputs["Vector"])
    ck.inputs["Color1"].default_value = (0.34, 0.24, 0.12, 1); ck.inputs["Color2"].default_value = (0.20, 0.13, 0.06, 1); _wire(cl, ck.outputs[0], _bsdf(cl).inputs["Base Color"])
    xg = -0.42; gw, gh = 1.02, 0.94
    front(shift(K.rrect_pts(gw, gh, 0.09), xg, zc), 0.016, gd, 0.005, (0, yf - 0.019, 0), None, [shift(K.rrect_pts(gw - 0.05, gh - 0.05, 0.07), xg, zc)])
    K.box(gw - 0.03, 0.008, gh - 0.03, (xg, yf - 0.018, zc), cl, 0.002)
    for i in range(11):
        z = zc + (i - 5) * 0.078; K.rbox(gw - 0.045, 0.022, 0.017, 0.008, (xg, yf - 0.024, z), gd, 0.003, axis="Y")
    # dial with a red pointer behind glass
    xd = 0.545; dw = 0.80; dh = dw * 0.22 * 1.35
    front(shift(K.rrect_pts(dw + 0.05, dh + 0.05, 0.03), xd, zc + 0.31), 0.020, gd, 0.006, (0, yf - 0.020, 0), None, [shift(K.rrect_pts(dw - 0.01, dh - 0.01, 0.02), xd, zc + 0.31)])
    q = K.quad(dw, dh, (xd, yf - 0.0195, zc + 0.31), pic("radio", 0.4, 0.0, alpha=False)); b = _bsdf(q.data.materials[0])
    t = next(n for n in q.data.materials[0].node_tree.nodes if n.type == "TEX_IMAGE"); _wire(q.data.materials[0], t.outputs[0], b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = 0.12
    K.box(0.010, 0.004, dh * 0.86, (xd + 0.10, yf - 0.0225, zc + 0.31), K.mat("ra_red", (0.65, 0.010, 0.008), 0, 0.3, emis=(1, 0.03, 0.02), power=0.35), 0.001)
    K.box(dw - 0.005, 0.004, dh - 0.005, (xd, yf - 0.027, zc + 0.31), K.mat("ra_glass", (1, 1, 1), 0, 0.02, alpha=0.05, coat=0.8), 0.001).visible_shadow = False
    # two ribbed knobs with brass centres, a row of push keys between dial and knobs
    for x, r, a in ((xd - 0.21, 0.150, 0.6), (xd + 0.22, 0.150, -0.7)):
        k = K.empty((x, yf - 0.012, zc - 0.215)); k.rotation_euler = (0, a, 0)
        K.lathe([(r + 0.022, 0.0), (r + 0.022, 0.010), (r + 0.012, 0.016), (0, 0.016)], m=gd, parent=k, rot=FRONT, seg=96)
        K.lathe([(r, 0.012), (r * 0.985, 0.085), (r * 0.92, 0.100), (r * 0.78, 0.103), (0, 0.103)], m=iv, parent=k, rot=FRONT, seg=96)
        K.ring(K.box(0.009, 0.075, 0.009, (0, -0.052, 0), iv, 0.004, parent=k), 44, r * 0.99, "Y", parent=k)
        K.lathe([(r * 0.74, 0.100), (r * 0.74, 0.108), (r * 0.70, 0.112), (0, 0.108)], m=gd, parent=k, rot=FRONT, seg=96)
        K.box(0.010, 0.005, r * 0.30, (0, -0.112, r * 0.50), blk, 0.002, parent=k)
    for i in range(4):
        K.rbox(0.135, 0.05, 0.052, 0.012, (xd - 0.24 + i * 0.16, yf - 0.030, zc + 0.055), iv, 0.009, axis="Y")
    # carrying handle, aerial, feet
    hx = W / 2 - 0.30
    K.tube([(-hx, 0.02, H + 0.03), (-hx + 0.02, 0.02, H + 0.15), (-hx + 0.14, 0.02, H + 0.215), (0, 0.02, H + 0.225), (hx - 0.14, 0.02, H + 0.215), (hx - 0.02, 0.02, H + 0.15), (hx, 0.02, H + 0.03)], 0.030, blk)
    for s in (-1, 1):
        K.cyl(0.052, 0.05, (s * hx, 0.02, H + 0.045), gd)
    ch = K.chrome(); x0, z0 = W / 2 - 0.16, H + 0.02; a = math.radians(17); d = Vector((math.sin(a), 0, math.cos(a)))
    K.cyl(0.030, 0.09, (x0, 0.18, z0 + 0.01), ch)
    p0 = Vector((x0, 0.18, z0 + 0.03)); L = 0.0
    for i, r in enumerate((0.0155, 0.0125, 0.0098, 0.0072)):
        l_ = 0.26; K.tube([tuple(p0 + d * L), tuple(p0 + d * (L + l_))], r, ch, smooth_path=False); L += l_ - 0.005
    K.sphere(0.018, tuple(p0 + d * L), ch, seg=24)
    for x in (-0.8, 0.8):
        K.box(0.16, 0.38, 0.05, (x, 0, 0.022), K.rubber(), 0.015)


# ================================================================== padlock
@prop("lock", swing=24, yaw=-20, tags="steel padlock, closed, keyhole", cam=dict(dist=9, height=1.6, look=(0, 0, 0.95)))
def lock():
    bs = brush("lk_body", (0.54, 0.545, 0.56), 0.24, "X", 0.7, 0.06, 0.45, 0.02); ch = K.mat("lk_chrome", (0.66, 0.67, 0.70), 1, 0.085, wear=0.04); br = K.mat("lk_brass", (0.80, 0.56, 0.22), 1, 0.24, wear=0.08)
    card((-3.4, -3.2, 2.2), (0, 0, 1.0), 1.3, 3.4, 1.5); card((3.2, -3.6, 2.0), (0, 0, 1.0), 0.6, 3.4, 1.5); card((0, -11, 1.5), (0, 0, 1.0), 10, 8, 0.22); card((0, 0.5, 5.2), (0, 0, 1.4), 2.4, 1.6, 1.3)
    W, H, dp = 1.36, 1.10, 0.46
    # laminated body: polished end plates and steel sheets riveted together
    n = 9; h = H / n
    for i in range(n):
        t = K.rbox(W - (0.0 if i % 2 == 0 else 0.022), dp - (0.0 if i % 2 == 0 else 0.022), h * 0.985, 0.13, (0, 0, h * (i + 0.5)), bs, 0.014, n=14)
    for x in (-0.53, 0.53):
        for y in (-0.10, 0.10):
            for z, s in ((H, 1), (0, -1)):
                K.lathe([(0, 0.022), (0.022, 0.018), (0.036, 0.004), (0.036, -0.004)], (x, y if abs(y) else 0, z), bs, 32, rot=(0 if s > 0 else PI, 0, 0))
    K.rbox(W + 0.012, dp + 0.012, 0.055, 0.135, (0, 0, 0.028), ch, 0.014, n=14); K.rbox(W + 0.012, dp + 0.012, 0.055, 0.135, (0, 0, H - 0.028), ch, 0.014, n=14)
    # shackle: hardened round bar with collars
    r = 0.098; R = 0.40; z1 = H + 0.36
    pts = [(-R, 0, H - 0.05), (-R, 0, z1)] + [(-R * math.cos(PI * i / 24), 0, z1 + R * math.sin(PI * i / 24)) for i in range(1, 24)] + [(R, 0, z1), (R, 0, H - 0.05)]
    K.tube(pts, r, ch, smooth_path=False)
    for s in (-1, 1):
        K.lathe([(0.160, 0.0), (0.160, 0.020), (0.148, 0.032), (0.112, 0.034), (0.104, 0.022)], (s * R, 0, H), bs, 64)
    # brass lock face with keyhole
    zk = 0.50; y = -dp / 2
    K.lathe([(0, 0.034), (0.215, 0.034), (0.232, 0.028), (0.240, 0.012), (0.240, -0.02)], (0, y, zk), br, 96, rot=FRONT, smooth=30)
    K.torus(0.175, 0.007, (0, y - 0.034, zk), br, "Y", seg=96)
    hole = K.mat("hole", (0.012, 0.012, 0.012), 0, 0.5)
    K.lathe([(0, 0.044), (0.090, 0.044), (0.098, 0.038), (0.098, 0.02)], (0, y, zk), ch, 72, rot=FRONT)
    pk = [(0.034 * math.cos(q), 0.022 + 0.034 * math.sin(q)) for q in np.linspace(-1.15, PI + 1.15, 24)] + [(-0.020, -0.062), (0.020, -0.062)]
    front(pk, 0.012, hole, 0.001, (0, y - 0.040, zk))


# ================================================================== house
def window(x, z, w, h, y, parent=None, lit=0.0, grid=(2, 1), grill=False, seed=1):
    """Aluminium sliding window by day: dim furnished room far behind the glass, curtains in folds, sky in the panes."""
    g = K.empty((x, y, z), parent); fr = K.mat("win_frame", (0.045, 0.047, 0.052), 0.4, 0.38); rng = random.Random(seed)
    f = 0.020
    front(K.rrect_pts(w, h, 0.004, 2), 0.05, fr, 0.004, (0, 0, 0), g, [K.rrect_pts(w - 2 * f, h - 2 * f, 0.003, 2)])
    for i in range(1, grid[0]):
        K.box(0.018, 0.034, h - f, (-w / 2 + w * i / grid[0], 0, 0), fr, 0.003, parent=g)
    for i in range(1, grid[1]):
        K.box(w - f, 0.034, 0.018, (0, 0, -h / 2 + h * i / grid[1]), fr, 0.003, parent=g)
    if "win_pane" not in K.MATS:                             # clear pane: what is behind it, plus a mirror that gets stronger at a flat angle
        m = K.mat("win_pane", (1, 1, 1)); nt = m.node_tree; out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        tr, gs, mx, lw, lp = _new(m, "ShaderNodeBsdfTransparent"), _new(m, "ShaderNodeBsdfGlossy", Roughness=0.015), _new(m, "ShaderNodeMixShader"), _new(m, "ShaderNodeLayerWeight", Blend=0.35), _new(m, "ShaderNodeLightPath")
        tr.inputs[0].default_value = (0.62, 0.70, 0.72, 1); gs.inputs[0].default_value = (0.95, 0.98, 1, 1)
        a = _loop_math(m, "MULTIPLY", _loop_math(m, "MULTIPLY_ADD", lw.outputs["Fresnel"], 0.55, 0.26), _loop_math(m, "SUBTRACT", 1.0, lp.outputs["Is Shadow Ray"]))
        _wire(m, a, mx.inputs[0]); _wire(m, tr.outputs[0], mx.inputs[1]); _wire(m, gs.outputs[0], mx.inputs[2]); _wire(m, mx.outputs[0], out.inputs[0])
    n = grid[0]
    for i in range(n):                                       # panes sit in two tracks and are never quite parallel, so each mirrors another piece of sky
        q = K.quad(w / n - 0.004, h - f, (-w / 2 + w * (i + 0.5) / n, 0.004 + 0.007 * (i % 2), 0), K.mat("win_pane"), (math.radians(rng.uniform(-0.8, 0.8)), 0, math.radians(rng.uniform(-1.3, 1.3))), g)
    # the room: walls, floor, a lamp-lit back wall with a picture, a cupboard
    rm = K.mat("win_wall", (0.36, 0.31, 0.24), 0, 0.9, emis=(1.0, 0.66, 0.36), power=0.05 if not lit else 0.10); dk = K.mat("win_furn", (0.050, 0.030, 0.018), 0, 0.6)
    dp = 0.24
    K.box(w + 0.10, 0.01, h + 0.10, (0, dp, 0), rm, 0, parent=g)
    for q in (-1, 1):
        K.box(0.01, dp - 0.03, h + 0.10, (q * (w / 2 + 0.05), dp / 2 + 0.02, 0), rm, 0, parent=g); K.box(w + 0.10, dp - 0.03, 0.01, (0, dp / 2 + 0.02, q * (h / 2 + 0.05)), rm if q > 0 else dk, 0, parent=g)
    K.box(w * 0.26, 0.05, h * 0.62, (w * rng.choice((-0.16, 0.18)), dp - 0.03, -h * 0.24), dk, 0.003, parent=g)
    K.box(w * 0.20, 0.008, h * 0.20, (w * 0.02, dp - 0.012, h * 0.20), dk, 0.002, parent=g)
    cur = K.mat("curtain", (0.60, 0.53, 0.42), 0, 0.85, sss=0.0)
    for s in (-1, 1):                                        # curtains in folds
        n = 60; ww = w * (0.20 if s < 0 else 0.15) * rng.uniform(0.85, 1.35)
        pts = [(s * (w / 2 - 0.004 - ww * i / n), 0.052 + 0.011 * math.sin(i * 0.75) + 0.004 * math.sin(i * 0.31)) for i in range(n + 1)]
        K.extrude(pts + [(a, b + 0.004) for a, b in pts[::-1]], h - 0.02, cur, 0, (0, 0, 0), parent=g)
    if grill:                                                # steel safety bars in front, as on most houses here
        gm = K.mat("win_grill", (0.62, 0.62, 0.60), 0.2, 0.45)
        k = max(4, int(w / 0.055))
        for i in range(1, k):
            K.box(0.0058, 0.0058, h - 0.03, (-w / 2 + w * i / k, -0.024, 0), gm, 0.0015, 2, parent=g)
        for q in (-0.28, 0.28):
            K.box(w - 0.03, 0.007, 0.008, (0, -0.024, q * h), gm, 0.0015, 2, parent=g)
    return g


def plaster(name, a, b):
    """Painted outside wall: slightly uneven, grey rain streaks running down, dust near the ground."""
    if name in K.MATS:
        return K.MATS[name]
    m = K.mat(name, a, 0, 0.82, spec=0.3)
    ge = _new(m, "ShaderNodeTexCoord"); sp = _new(m, "ShaderNodeSeparateXYZ"); _wire(m, ge.outputs["Object"], sp.inputs[0])
    big = noise(m, 2.6, 6, 0.62); col = ramp(m, big, [(0.34, a), (0.66, b)])
    st = noise(m, (17, 17, 0.9), 4, 0.6); md = noise(m, (3.2, 3.2, 1.6), 4, 0.6)
    f = _loop_math(m, "MULTIPLY", remap(m, st, 0.52, 0.78, 0, 1), remap(m, md, 0.44, 0.66, 0, 1))
    mx = _new(m, "ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"
    _wire(m, _loop_math(m, "MULTIPLY", f, 0.55), mx.inputs[0]); _wire(m, col, mx.inputs[6]); mx.inputs[7].default_value = (0.42, 0.40, 0.36, 1)
    _wire(m, mx.outputs[2], _bsdf(m).inputs["Base Color"])
    bumpy(m, noise(m, 90, 5, 0.65), 0.16, 0.006); bumpy(m, noise(m, 7, 3, 0.5), 0.10, 0.02)
    return m


def soft_ground(name, stops, scale, rough=0.9, bump=0.3, bscale=60, fade_box=None):
    """Ground that fades out in an uneven line: fade_box = (half width, half depth, width of the fade)."""
    m = mottled(name, stops, scale, rough, bump, bscale); tc = _new(m, "ShaderNodeTexCoord"); sp = _new(m, "ShaderNodeSeparateXYZ"); _wire(m, tc.outputs["Object"], sp.inputs[0])
    hx, hy, fw = fade_box
    dx = _loop_math(m, "MAXIMUM", _loop_math(m, "SUBTRACT", _loop_math(m, "ABSOLUTE", sp.outputs[0]), hx), 0.0); dy = _loop_math(m, "MAXIMUM", _loop_math(m, "SUBTRACT", _loop_math(m, "ABSOLUTE", sp.outputs[1]), hy), 0.0)
    d = _loop_math(m, "SQRT", _loop_math(m, "ADD", _loop_math(m, "MULTIPLY", dx, dx), _loop_math(m, "MULTIPLY", dy, dy)))
    d = _loop_math(m, "ADD", d, _loop_math(m, "MULTIPLY", _loop_math(m, "SUBTRACT", noise(m, 5, 5, 0.6), 0.5), fw * 0.9))
    r = _new(m, "ShaderNodeMapRange"); r.interpolation_type = "SMOOTHSTEP"; _wire(m, d, r.inputs[0])
    for i, v in enumerate((0.0, fw, 1.0, 0.0)):
        r.inputs[i + 1].default_value = v
    _wire(m, r.outputs[0], _bsdf(m).inputs["Alpha"])
    return m


def palm(loc, H, parent=None, seed=3, crown=0.62):
    """Coconut palm: ringed leaning trunk and feathered fronds."""
    rng = np.random.default_rng(seed); g = K.empty(loc, parent); t = np.linspace(0, 1, 60)
    path = np.stack([0.16 * t ** 1.7 * H / 2, 0.03 * np.sin(t * 3), H * t], 1)
    bark = mottled("palmbark", [(0.3, (0.12, 0.095, 0.070)), (0.7, (0.27, 0.225, 0.175))], 14, 0.9, 0.5, 60)
    V, F = [], []
    for i, (p, q) in enumerate(zip(path, t)):
        r = (0.040 - 0.016 * q + 0.022 * math.exp(-q * 16)) * (1 + 0.07 * (i % 2))
        V += [(p[0] + r * math.cos(a), p[1] + r * math.sin(a), p[2]) for a in np.arange(16) * TAU / 16]
    F = [(i * 16 + j, i * 16 + (j + 1) % 16, (i + 1) * 16 + (j + 1) % 16, (i + 1) * 16 + j) for i in range(59) for j in range(16)]
    fast(V, F, bark, True, g)
    top = path[-1]; Q, FF = [], []; S = []

    def leaflet(b, d, n, L, w, droop):
        k = len(Q)
        for u_, w_ in ((0, 0.55), (0.35, 1.0), (0.7, 0.7), (1.0, 0.05)):
            c = b + d * (L * u_) + np.array([0, 0, -droop * L * u_ * u_]); Q.extend([c - n * w * w_, c + n * w * w_])
        FF.extend([(k + 2 * j, k + 2 * j + 1, k + 2 * j + 3, k + 2 * j + 2) for j in range(3)])
    for i in range(24):
        az = i * 2.39996 + rng.uniform(-0.2, 0.2); el = math.radians(78 - 92 * (i / 23) ** 0.85 + rng.uniform(-5, 5)); L = crown * rng.uniform(0.88, 1.1) * (0.8 + 0.2 * min(1, i / 6))
        h = np.array([math.cos(az), math.sin(az), 0]); sd = np.array([-math.sin(az), math.cos(az), 0]); P = [top.copy()]; e = el
        for k in range(30):
            e -= math.radians(2.0 + 1.6 * k / 30 + 0.6 * math.cos(el)); P.append(P[-1] + (h * math.cos(e) + np.array([0, 0, math.sin(e)])) * L / 30)
        P = np.array(P); S.append(P)
        for k in range(3, 30):
            tn = P[k + 1] - P[k] if k < 30 else P[k] - P[k - 1]; tn = tn / np.linalg.norm(tn); q = k / 30
            up = np.cross(tn, sd); up /= np.linalg.norm(up)
            for z in (-1, 1):
                for o_ in (0.0, 0.5):
                    d = sd * z * 0.80 + tn * (0.45 + 0.5 * q) + up * -0.10 + rng.normal(0, 0.06, 3); d /= np.linalg.norm(d)
                    leaflet(P[k] + (P[k + 1] - P[k]) * o_, d, tn * 0.9 + up * 0.25, L * 0.34 * math.sin(PI * (0.12 + 0.83 * q)) ** 0.7 * rng.uniform(0.85, 1.1), 0.0042, rng.uniform(0.35, 0.65))
    lf = skin("palmleaf", (0.040, 0.105, 0.016), (0.105, 0.190, 0.035), 4, 0.42, 0.15, 0.0, 0.0)
    fast(np.array(Q), np.array(FF), lf, True, g)
    rib = K.mat("palmrib", (0.22, 0.24, 0.07), 0, 0.5)
    for P in S:
        K.tube([tuple(p) for p in P[::5]], 0.0052, rib, parent=g, res=3, radii=[1.6, 1.2, 1, 0.8, 0.6, 0.4, 0.2])
    for k in range(9):
        a = k * 2.4; K.sphere(0.030, tuple(top + np.array([0.050 * math.cos(a), 0.050 * math.sin(a), -0.050 - 0.012 * (k % 3)])), skin("coconut_g", (0.12, 0.17, 0.03), (0.24, 0.22, 0.05), 9, 0.4, 0.3, 0.05, 0.0), (1, 1, 1.2), g, 20)
    return g


@prop("house", swing=14, yaw=-32, tags="modern small Indian house, balcony, solar panel and water tank on the roof", cam=dict(dist=13, height=2.6, look=(0, 0, 1.0)), fit=0.94)
def house():
    wall = plaster("hs_wall", (0.60, 0.555, 0.455), (0.69, 0.645, 0.545))
    wal2 = plaster("hs_wall2", (0.105, 0.112, 0.122), (0.155, 0.163, 0.175))
    slab = plaster("hs_slab", (0.52, 0.51, 0.485), (0.63, 0.62, 0.595))
    wood = wood_mat("hs_wood", [(0.30, (0.090, 0.034, 0.012)), (0.50, (0.21, 0.090, 0.034)), (0.70, (0.33, 0.160, 0.065))], "X", 0.42, 0.2, 1.6)
    stone = K.mat("hs_stone", (0.30, 0.22, 0.16), 0, 0.75, bump=(60, 0.4))
    b = _new(stone, "ShaderNodeTexBrick", Scale=1.0); tc = _new(stone, "ShaderNodeTexCoord"); mp = _new(stone, "ShaderNodeMapping"); mp.inputs["Rotation"].default_value = (PI / 2, 0, 0)
    for k, v in {"Brick Width": 0.17, "Row Height": 0.042, "Mortar Size": 0.0035, "Bias": 0.1}.items():
        b.inputs[k].default_value = v
    b.inputs["Color1"].default_value = (0.36, 0.26, 0.18, 1); b.inputs["Color2"].default_value = (0.20, 0.145, 0.105, 1); b.inputs["Mortar"].default_value = (0.05, 0.045, 0.04, 1)
    _wire(stone, tc.outputs["Object"], mp.inputs[0]); _wire(stone, mp.outputs[0], b.inputs["Vector"]); _wire(stone, b.outputs[0], _bsdf(stone).inputs["Base Color"]); bumpy(stone, b.outputs[1], -0.6, 0.01)
    soft_rim(0.35); H1, H2, zb = 0.72, 0.70, 0.12                             # storey heights, plinth
    y0 = -0.55; yk = 0.70
    # ground that fades out, paved yard, compound wall with a steel gate, a strip of road in front
    X0, X1, Y0, Y1 = -1.46, 1.58, -1.36, 0.98
    def sheet(w, d, x, y, z, m):
        o = K.quad(w, d, (0, 0, 0), m); o.data.transform(Matrix.Rotation(-PI / 2, 4, "X")); o.location = (x, y, z); o.name = "ground_soil"; o["nofit"] = 1; o.visible_shadow = False; return o
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    sheet(5.0, 4.4, cx, cy, 0.006, soft_ground("hs_soil", [(0.35, (0.150, 0.095, 0.058)), (0.65, (0.235, 0.160, 0.105))], 5, 0.95, 0.4, 70, ((X1 - X0) / 2 + 0.02, (Y1 - Y0) / 2 + 0.02, 0.30)))
    sheet(5.0, 1.4, cx, Y0 - 0.36, 0.010, soft_ground("hs_road", [(0.35, (0.055, 0.056, 0.060)), (0.65, (0.090, 0.091, 0.095))], 7, 0.9, 0.5, 130, (1.30, 0.06, 0.26)))
    pave = mottled("hs_pave", [(0.35, (0.24, 0.225, 0.205)), (0.65, (0.34, 0.32, 0.295))], 5, 0.8, 0.2, 60)
    K.box(X1 - X0 - 0.02, Y1 - Y0 - 0.02, 0.05, (cx, cy, 0.025), pave, 0.004)
    hw = 0.27; tw = 0.05; gx0, gx1 = -0.44, 0.34                              # wall height, thickness, gate opening
    for x0, x1, y0_, y1_ in ((X0, gx0, Y0, Y0 + tw), (gx1, X1, Y0, Y0 + tw), (X0, X0 + tw, Y0 + tw, Y1), (X1 - tw, X1, Y0 + tw, Y1), (X0, X1, Y1 - tw, Y1)):
        K.box(x1 - x0, y1_ - y0_, hw, ((x0 + x1) / 2, (y0_ + y1_) / 2, hw / 2), wall, 0.003); K.box(x1 - x0 + 0.02, y1_ - y0_ + 0.022, 0.018, ((x0 + x1) / 2, (y0_ + y1_) / 2, hw + 0.008), slab, 0.003)
    for x in (gx0, gx1):
        K.box(0.085, 0.085, 0.36, (x, Y0 + tw / 2, 0.18), stone, 0.004); K.box(0.108, 0.108, 0.022, (x, Y0 + tw / 2, 0.370), slab, 0.004)
        K.sphere(0.026, (x, Y0 + tw / 2, 0.405), K.mat("hs_globe", (0.85, 0.83, 0.76), 0, 0.3, emis=(1, 0.85, 0.6), power=0.25), seg=32)
    gm = K.mat("hs_gate", (0.035, 0.037, 0.042), 0.4, 0.36, coat=0.3)
    for s in (-1, 1):                                                        # two leaves of the gate
        xm = (gx0 + gx1) / 2 + s * 0.172; w = 0.325
        for z in (0.035, 0.12, 0.275):
            K.box(w, 0.012, 0.014, (xm, Y0 + 0.022, z), gm, 0.003, 2)
        for i in range(13):
            K.box(0.0085 if i in (0, 12) else 0.0060, 0.010, 0.275 if i in (0, 12) else 0.29 + 0.012 * math.sin(PI * i / 12), (xm - w / 2 + w * i / 12, Y0 + 0.022, 0.155), gm, 0.002, 2)
        K.box(w - 0.01, 0.004, 0.075, (xm, Y0 + 0.022, 0.078), gm, 0.001, 2)
    grass = mottled("hs_grass", [(0.35, (0.045, 0.11, 0.016)), (0.65, (0.10, 0.19, 0.035))], 8, 0.85, 0.6, 90)
    K.box(0.95, 0.55, 0.018, (0.99, -1.02, 0.056), grass, 0.006)
    rng = np.random.default_rng(2); n = 9000
    bl = (np.array([(-0.10, 0, 0), (0.10, 0, 0), (0.05, 0.12, 0.6), (0, 0.32, 1.0)], np.float32), np.array([(0, 1, 2), (0, 2, 3)]))
    P = np.stack([rng.uniform(0.52, 1.46, n), rng.uniform(-1.28, -0.76, n), np.full(n, 0.062)], 1)
    swarm(bl, places(P, rng.uniform(0.022, 0.045, n), np.stack([rng.uniform(-0.3, 0.3, n), rng.uniform(-0.3, 0.3, n), rng.random(n) * TAU], 1)), skin("blade", (0.05, 0.14, 0.018), (0.12, 0.25, 0.04), 7, 0.6, 0.0, 0.0, 0.0), False)
    K.box(2.44, yk - y0 + 0.06, zb, (0, (yk + y0) / 2, zb / 2 + 0.04), slab, 0.008)
    # ground floor: three wall pieces around the windows and the door (front wall with real openings)
    z1 = zb + 0.04

    def wall_front(x0, x1, z0, z2, y, m, holes, th=0.07):
        front(shift([(x0, z0), (x1, z0), (x1, z2), (x0, z2)], 0, 0), th, m, 0.004, (0, y + th / 2, 0), None, [shift(K.rrect_pts(w, h, 0.003, 2), x, z) for x, z, w, h in holes])
    wall_front(-1.18, 1.18, z1, z1 + H1, y0, wall, [(-0.74, z1 + 0.38, 0.46, 0.40), (-0.02, z1 + 0.265, 0.30, 0.53), (0.66, z1 + 0.38, 0.66, 0.40)])
    wall_front(-1.18, -0.28, z1, z1 + H1, y0 - 0.05, stone, [(-0.74, z1 + 0.38, 0.46, 0.40)], 0.05)
    def wall_side(ya, yb_, za, zb_, holes, m=wall):                             # right wall, seen from outside: depth y, height z
        side([(ya, za), (yb_, za), (yb_, zb_), (ya, zb_)], 0.07, m, 0.004, (1.145, 0, 0), None, [shift(K.rrect_pts(w, h, 0.003, 2), y, z) for y, z, w, h in holes])

    def side_window(y, z, w, h, seed, grid=(2, 1)):                            # with its concrete sunshade and sill
        g = K.empty((1.155, y, z)); g.rotation_euler = (0, 0, PI / 2); window(0, 0, w, h, 0, g, 0, grid, True, seed)
        K.box(w + 0.12, 0.17, 0.024, (0, -0.095, h / 2 + 0.040), slab, 0.004, parent=g); K.box(w + 0.05, 0.07, 0.018, (0, -0.040, -h / 2 - 0.010), slab, 0.004, parent=g)
    K.box(0.07, yk - y0 - 0.07, H1, (-1.145, (yk + y0) / 2 + 0.035, z1 + H1 / 2), wall, 0.004)
    wall_side(y0 + 0.07, yk - 0.03, z1, z1 + H1, [(-0.18, z1 + 0.40, 0.36, 0.34), (0.42, z1 + 0.50, 0.17, 0.17)])
    side_window(-0.18, z1 + 0.40, 0.36, 0.34, 5); side_window(0.42, z1 + 0.50, 0.17, 0.17, 6, (1, 3))
    K.box(2.36, 0.07, H1, (0, yk, z1 + H1 / 2), wall, 0.004)
    window(-0.74, z1 + 0.38, 0.46, 0.40, y0, None, 0, (2, 1), True, 2); window(0.66, z1 + 0.38, 0.66, 0.40, y0 + 0.035, None, 1, (3, 1), True, 3)
    K.box(0.54, 0.09, 0.022, (-0.74, y0 - 0.06, z1 + 0.170), slab, 0.004); K.box(0.74, 0.09, 0.022, (0.66, y0 - 0.02, z1 + 0.170), slab, 0.004)
    # door: panelled teak with handle, steps, lamp
    dw = wood_mat("hs_door", [(0.30, (0.060, 0.022, 0.008)), (0.50, (0.15, 0.060, 0.021)), (0.70, (0.25, 0.110, 0.042))], "Z", 0.3, 0.5, 1.8)
    K.box(0.30, 0.03, 0.53, (-0.02, y0 + 0.045, z1 + 0.265), dw, 0.004)
    for x in (-0.075, 0.035):
        for z, h in ((0.13, 0.16), (0.36, 0.24)):
            K.box(0.085, 0.016, h, (x, y0 + 0.030, z1 + z), dw, 0.006)
    K.box(0.010, 0.020, 0.12, (0.095, y0 + 0.018, z1 + 0.27), K.gold(), 0.004)
    for s in (-1, 1):
        K.box(0.022, 0.09, 0.55, (-0.02 + s * 0.160, y0 + 0.02, z1 + 0.27), wood, 0.004)
    K.box(0.34, 0.09, 0.022, (-0.02, y0 + 0.02, z1 + 0.545), wood, 0.004)
    for i in range(3):
        K.box(0.56 - i * 0.02, 0.10 * (3 - i), 0.042, (-0.02, y0 - 0.05 * (3 - i) + 0.0, 0.05 + 0.021 + i * 0.040), slab, 0.005)
    # first floor slab (also the porch roof), upper floor set back on the right with a balcony in front
    zf = z1 + H1
    K.box(2.60, yk - y0 + 0.42, 0.065, (0, (yk + y0) / 2 - 0.13, zf + 0.032), slab, 0.006); K.box(2.604, 0.012, 0.030, (0, y0 - 0.342, zf + 0.030), wal2, 0.002)
    for x in (0.31,):                                        # porch column
        K.box(0.075, 0.075, H1 + 0.11, (x, y0 - 0.26, 0.05 + (H1 + 0.11) / 2), wood, 0.004)
    zu = zf + 0.065; yu = y0 + 0.02
    wall_front(-1.18, -0.02, zu, zu + H2, yu - 0.14, wal2, [(-0.60, zu + 0.36, 0.62, 0.42)], 0.07)
    K.box(0.07, yk - yu + 0.07, H2, (-1.145, (yk + yu - 0.07) / 2, zu + H2 / 2), wal2, 0.004); K.box(0.07, 0.33, H2, (-0.055, yu + 0.095, zu + H2 / 2), wal2, 0.004)
    window(-0.60, zu + 0.36, 0.62, 0.42, yu - 0.105, None, 0, (3, 1), False, 7)
    yb2 = yu + 0.26
    wall_front(-0.10, 1.18, zu, zu + H2, yb2, wall, [(0.52, zu + 0.275, 0.80, 0.55)])
    wall_side(yb2 + 0.07, yk - 0.03, zu, zu + H2, [(0.10, zu + 0.38, 0.34, 0.34)]); side_window(0.10, zu + 0.38, 0.34, 0.34, 8)
    K.box(2.36, 0.07, H2, (0, yk, zu + H2 / 2), wall, 0.004)
    window(0.52, zu + 0.275, 0.80, 0.55, yb2 + 0.035, None, 1, (2, 1), False, 9)
    # things on the side wall: rain pipe with clamps, drain pipe, outdoor unit of the AC on brackets, meter box with cable
    pvc = K.mat("hs_pvc", (0.50, 0.50, 0.48), 0, 0.45, wear=0.08); xw = 1.18; box_ = K.mat("hs_acbox", (0.56, 0.56, 0.54), 0, 0.45, wear=0.05); dk = K.mat("hs_dark", (0.025, 0.027, 0.030), 0, 0.5)
    for y, r, zt in ((yk - 0.045, 0.021, zu + H2 + 0.02), (0.565, 0.015, zu + 0.30)):
        K.cyl(r, zt - 0.05, (xw + r + 0.008, y, (zt + 0.05) / 2), pvc, bevel=0.002, verts=32)
        for z in (0.30, 0.62, zf + 0.14, zf + 0.42):
            if z < zt:
                K.cyl(r * 1.22, 0.018, (xw + r + 0.008, y, z), pvc, bevel=0.003, verts=32); K.box(0.03, r * 1.2, 0.012, (xw + 0.008, y, z), dk, 0.002)
    ya, za = 0.20, z1 + 0.125                                                  # AC unit near the ground
    K.box(0.13, 0.33, 0.235, (xw + 0.085, ya, za + 0.03), box_, 0.010); q = K.cyl(0.092, 0.004, (xw + 0.1505, ya - 0.045, za + 0.03), dk, "X", 0.001)
    for r in (0.022, 0.040, 0.058, 0.076, 0.092):
        K.torus(r, 0.0024, (xw + 0.154, ya - 0.045, za + 0.03), box_, "X", seg=48)
    for k in range(6):
        a = PI * k / 6; K.tube([(xw + 0.155, ya - 0.045 + 0.092 * math.cos(a), za + 0.03 + 0.092 * math.sin(a)), (xw + 0.155, ya - 0.045 - 0.092 * math.cos(a), za + 0.03 - 0.092 * math.sin(a))], 0.0018, box_, smooth_path=False)
    for i in range(5):
        K.box(0.003, 0.055, 0.006, (xw + 0.1505, ya + 0.115, za + 0.09 - i * 0.022), dk, 0.001)
    for y in (ya - 0.12, ya + 0.12):
        K.box(0.15, 0.014, 0.014, (xw + 0.075, y, za - 0.096), dk, 0.002)
    foam = K.mat("hs_foam", (0.60, 0.60, 0.57), 0, 0.85)
    K.tube([(xw + 0.06, ya + 0.165, za), (xw + 0.03, ya + 0.200, za + 0.03), (xw + 0.016, ya + 0.205, za + 0.12), (xw + 0.016, ya + 0.205, zf - 0.03)], 0.012, foam)
    K.box(0.045, 0.10, 0.13, (xw + 0.02, -0.455, z1 + 0.44), box_, 0.005); K.box(0.004, 0.060, 0.040, (xw + 0.044, -0.455, z1 + 0.465), dk, 0.001)
    K.tube([(xw + 0.012, -0.455, z1 + 0.50), (xw + 0.012, -0.455, zf - 0.005)], 0.0065, dk, smooth_path=False)
    K.box(0.012, yk - y0 - 0.02, 0.10, (xw + 0.002, (yk + y0) / 2 + 0.02, z1 + 0.03), slab, 0.003)
    # wood slats beside the balcony door
    for i in range(7):
        K.box(0.018, 0.030, H2 - 0.03, (1.01 + i * 0.0265, yb2 - 0.012, zu + H2 / 2), wood, 0.003)
    # balcony rail: glass between steel posts
    ry = y0 - 0.30; stl = K.mat("hs_rail", (0.55, 0.56, 0.58), 1, 0.25)
    gl = K.mat("hs_glass", (0.45, 0.62, 0.66), 0, 0.04, alpha=0.30, coat=1.0)
    for x in (0.03, 0.43, 0.83, 1.24):
        K.box(0.016, 0.016, 0.25, (x, ry, zu + 0.125), stl, 0.003)
    for x in (0.23, 0.63, 1.035):
        K.box(0.375, 0.007, 0.19, (x, ry, zu + 0.115), gl, 0.001)
    K.box(0.007, 0.50, 0.19, (1.24, ry + 0.28, zu + 0.115), gl, 0.001); K.box(0.016, 0.016, 0.25, (1.24, ry + 0.55, zu + 0.125), stl, 0.003)
    K.tube([(0.01, ry, zu + 0.255), (1.24, ry, zu + 0.255), (1.24, ry + 0.57, zu + 0.255)], 0.012, stl, smooth_path=False)
    # flat roof with parapet
    zr = zu + H2
    K.box(2.56, yk - yu + 0.42, 0.060, (0, (yk + yu) / 2 - 0.09, zr + 0.030), slab, 0.006); K.box(2.564, 0.012, 0.028, (0, yu - 0.311, zr + 0.028), wal2, 0.002)
    for a in ((2.44, 0.045, 0, yu - 0.20), (2.44, 0.045, 0, yk - 0.01)):
        K.box(a[0], a[1], 0.13, (a[2], a[3], zr + 0.12), wall, 0.004)
    for s in (-1, 1):
        K.box(0.045, yk - yu + 0.19, 0.13, (s * 1.20, (yk + yu) / 2 - 0.105, zr + 0.12), wall, 0.004)
    # water tank on a small stand, solar panels
    tk = K.mat("hs_tank", (0.022, 0.023, 0.026), 0, 0.36, wear=0.06, coat=0.2)
    prof = [(0, 0.0), (0.185, 0.0), (0.195, 0.01)]
    for i in range(6):
        prof += [(0.195, 0.03 + i * 0.05), (0.203, 0.040 + i * 0.05), (0.203, 0.060 + i * 0.05), (0.195, 0.070 + i * 0.05)]
    prof += K.smooth_profile([(0.195, 0.335), (0.175, 0.375), (0.11, 0.405), (0.085, 0.410)], 5) + [(0.085, 0.435), (0.07, 0.445), (0, 0.446)]
    K.box(0.46, 0.46, 0.13, (-0.82, 0.36, zr + 0.125), wall, 0.005); K.lathe(prof, (-0.82, 0.36, zr + 0.19), tk, 72, smooth=40)
    cell = D.materials.new("hs_cells"); cell.use_nodes = True; bs = _bsdf(cell)
    br = _new(cell, "ShaderNodeTexBrick", Scale=1.0); br.offset = 0; tc = _new(cell, "ShaderNodeTexCoord")
    for k, v in {"Brick Width": 0.062, "Row Height": 0.062, "Mortar Size": 0.0022}.items():
        br.inputs[k].default_value = v
    br.inputs["Color1"].default_value = (0.008, 0.018, 0.075, 1); br.inputs["Color2"].default_value = (0.011, 0.024, 0.10, 1); br.inputs["Mortar"].default_value = (0.36, 0.40, 0.46, 1)
    _wire(cell, tc.outputs["Object"], br.inputs["Vector"]); _wire(cell, br.outputs[0], bs.inputs["Base Color"]); bs.inputs["Roughness"].default_value = 0.30; bs.inputs["Coat Weight"].default_value = 0.15
    for i in range(3):
        g = K.empty((-0.12 + i * 0.44, 0.05, zr + 0.30)); g.rotation_euler = (math.radians(33), 0, 0)
        K.box(0.40, 0.60, 0.018, (0, 0, 0), K.mat("hs_alu", (0.55, 0.56, 0.58), 1, 0.3), 0.003, parent=g); K.box(0.375, 0.575, 0.004, (0, 0, 0.0085), cell, 0, parent=g)
        for x in (-0.14, 0.14):
            K.box(0.014, 0.014, 0.40, (-0.12 + i * 0.44 + x, 0.26, zr + 0.24), stl, 0.002)
            K.box(0.014, 0.014, 0.10, (-0.12 + i * 0.44 + x, -0.17, zr + 0.10), stl, 0.002)
    # plants: hedge, small tree, pots
    for i, (x, y, r, sd) in enumerate(((0.50, -0.70, 0.10, 41), (0.72, -0.71, 0.105, 42), (0.95, -0.70, 0.10, 43), (1.17, -0.71, 0.105, 44))):
        leafy((x, y, 0.09), r, None, 230, sd, ((0.028, 0.085, 0.012), (0.075, 0.17, 0.028)))
    for i, (x, y, r, sd) in enumerate(((-1.28, -0.98, 0.15, 51), (-1.10, -1.12, 0.12, 52), (-0.86, -1.16, 0.10, 53), (1.40, -0.72, 0.12, 54), (1.42, 0.62, 0.13, 55), (1.42, 0.82, 0.12, 56))):      # shrubs along the wall
        for j in range(3):
            leafy((x + 0.04 * math.sin(j * 2.1 + i), y + 0.03 * math.cos(j * 2.1), 0.10 + 0.075 * j), r * (1 - 0.18 * j), None, 260, sd + 10 * j, ((0.022, 0.075, 0.010), (0.070, 0.170, 0.028)))
    palm((0.86, 1.22, 0.0), 2.30, None, 3, 0.60)
    for x in (-0.40, 0.17):
        K.lathe([(0, 0), (0.045, 0), (0.062, 0.095), (0.068, 0.098), (0.068, 0.112), (0.056, 0.112), (0.05, 0.10), (0, 0.10)], (x, y0 - 0.30, 0.05), K.mat("hs_pot", (0.42, 0.15, 0.06), 0, 0.7, wear=0.1), 48)
        leafy((x, y0 - 0.30, 0.175), 0.095, None, 90, 70 + int(x > 0))
    # daylight: sun from the front left that also grazes the side wall; sky, a tree line and houses opposite are mirrored in the panes
    m = D.materials.new("skyboard"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); uv = _new(m, "ShaderNodeTexCoord"); sp = _new(m, "ShaderNodeSeparateXYZ"); _wire(m, uv.outputs["UV"], sp.inputs[0])
    n1 = noise(m, (26, 9, 1), 6, 0.6, "UV"); cl = noise(m, (7, 7, 1), 6, 0.6, "UV")
    sky = ramp(m, _loop_math(m, "MULTIPLY_ADD", _loop_math(m, "SUBTRACT", cl, 0.5), 0.9, sp.outputs[1]), [(0.15, (0.78, 0.86, 0.95)), (0.45, (0.42, 0.62, 0.90)), (0.62, (0.85, 0.90, 0.96)), (0.9, (0.25, 0.47, 0.82))])
    f = remap(m, _loop_math(m, "SUBTRACT", sp.outputs[1], _loop_math(m, "MULTIPLY", n1, 0.42)), 0.0, 0.02, 0, 1); mx = _new(m, "ShaderNodeMix"); mx.data_type = "RGBA"
    _wire(m, f, mx.inputs[0]); mx.inputs[6].default_value = (0.030, 0.045, 0.030, 1); _wire(m, sky, mx.inputs[7])
    em, out = _new(m, "ShaderNodeEmission", Strength=0.95), _new(m, "ShaderNodeOutputMaterial"); _wire(m, mx.outputs[2], em.inputs[0]); _wire(m, em.outputs[0], out.inputs[0])
    for loc, w in (((-6.5, -7.5, 2.6), 13.0), ((8.5, -5.5, 2.6), 13.0)):
        card(loc, (0, 0, 2.6), w, 5.6, 0.0).data.materials[0] = m
    sun((-0.12, -0.88, 0.92), 3.0, 0.9)
