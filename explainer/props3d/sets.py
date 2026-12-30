"""The places behind the objects: real 3D sets, out of focus like in a film, as tall pictures (1240 x 2200).

    python sets.py sheet <out.jpg> [names]      small previews of all sets side by side
    python sets.py make <out_dir> [names]       full size WebP pictures for the library

The floor meets the object at 62 % of the height; the lower third stays calm because the captions go there.
"""
import math
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpy  # noqa: E402

import kit as K  # noqa: E402
from render import shoot, silent  # noqa: E402

SETS = {}
W, H = 1240, 2200


def place(name, samples=72, exposure=0.0, look="AgX - Medium High Contrast"):
    def deco(fn):
        SETS[name] = dict(fn=fn, samples=samples, exposure=exposure, look=look)
        return fn
    return deco


def lens(dist=8.0, height=1.25, pitch=-1.5, mm=62, fstop=0.09, focus=8.0, shift=0.0):
    """Camera at eye level; everything behind the focus distance is soft."""
    cam = bpy.data.cameras.new("cam"); o = bpy.data.objects.new("cam", cam); bpy.context.collection.objects.link(o)
    cam.sensor_fit = "HORIZONTAL"; cam.sensor_width = 36; cam.lens = mm; cam.clip_end = 5000
    o.location = (0, -dist, height); o.rotation_euler = (math.radians(90 + pitch), 0, 0)
    cam.shift_y = shift
    if fstop:
        cam.dof.use_dof = True; cam.dof.focus_distance = focus; cam.dof.aperture_fstop = fstop; cam.dof.aperture_blades = 0
    bpy.context.scene.camera = o
    return o


def world(rgb=(0.02, 0.025, 0.035), power=1.0, hdri=None, yaw=0):
    s = bpy.context.scene
    w = bpy.data.worlds.new("w2"); s.world = w; w.use_nodes = True
    nt = w.node_tree; bg = nt.nodes["Background"]; bg.inputs[0].default_value = (*rgb, 1); bg.inputs[1].default_value = power
    if hdri:
        e = nt.nodes.new("ShaderNodeTexEnvironment"); e.image = bpy.data.images.load(K.HDRI + hdri)
        m = nt.nodes.new("ShaderNodeMapping"); t = nt.nodes.new("ShaderNodeTexCoord"); m.inputs["Rotation"].default_value = (0, 0, math.radians(yaw))
        nt.links.new(t.outputs["Generated"], m.inputs[0]); nt.links.new(m.outputs[0], e.inputs[0]); nt.links.new(e.outputs[0], bg.inputs[0])
    return w


def dome(stops, power=1.0):
    """Sky as a smooth gradient by height: [(z from -1 to 1, colour), ...]."""
    w = world(); nt = w.node_tree; bg = nt.nodes["Background"]; bg.inputs[1].default_value = power
    tc = nt.nodes.new("ShaderNodeTexCoord"); sp = nt.nodes.new("ShaderNodeSeparateXYZ"); mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs[1].default_value = -1
    r = nt.nodes.new("ShaderNodeValToRGB"); e = r.color_ramp.elements
    stops = sorted(stops); e[0].position, e[0].color = (stops[0][0] + 1) / 2, (*stops[0][1], 1); e[1].position, e[1].color = (stops[-1][0] + 1) / 2, (*stops[-1][1], 1)
    for z, c_ in stops[1:-1]:
        q = e.new((z + 1) / 2); q.color = (*c_, 1)
    nt.links.new(tc.outputs["Generated"], sp.inputs[0]); nt.links.new(sp.outputs[2], mr.inputs[0]); nt.links.new(mr.outputs[0], r.inputs[0]); nt.links.new(r.outputs[0], bg.inputs[0])
    return w


def sky(sun_el=18, sun_az=30, power=0.12, clouds=0.0, density=(1.0, 1.0, 1.0), cloud_rgb=(1, 1, 1)):
    """Physically based daylight, with thin noise clouds painted on the sky dome."""
    w = world(); nt = w.node_tree; bg = nt.nodes["Background"]; bg.inputs[1].default_value = power
    s = nt.nodes.new("ShaderNodeTexSky"); s.sky_type = "NISHITA"; s.sun_elevation = math.radians(sun_el); s.sun_rotation = math.radians(sun_az)
    s.sun_disc = False; s.air_density, s.dust_density, s.ozone_density = density
    src = s.outputs[0]
    if clouds:
        tc = nt.nodes.new("ShaderNodeTexCoord"); sp = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Generated"], sp.inputs[0])
        dv = []
        for i in (0, 1):   # flat cloud ceiling seen in perspective
            d = nt.nodes.new("ShaderNodeMath"); d.operation = "DIVIDE"; nt.links.new(sp.outputs[i], d.inputs[0])
            ad = nt.nodes.new("ShaderNodeMath"); ad.operation = "ADD"; nt.links.new(sp.outputs[2], ad.inputs[0]); ad.inputs[1].default_value = 0.09
            nt.links.new(ad.outputs[0], d.inputs[1]); dv.append(d)
        cb = nt.nodes.new("ShaderNodeCombineXYZ"); nt.links.new(dv[0].outputs[0], cb.inputs[0]); nt.links.new(dv[1].outputs[0], cb.inputs[1])
        n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = 0.9; n.inputs["Detail"].default_value = 9; n.inputs["Roughness"].default_value = 0.58
        n.inputs["Distortion"].default_value = 0.35
        nt.links.new(cb.outputs[0], n.inputs["Vector"])
        r = nt.nodes.new("ShaderNodeValToRGB"); r.color_ramp.elements[0].position = 0.62 - 0.22 * clouds; r.color_ramp.elements[1].position = 0.80 - 0.12 * clouds
        nt.links.new(n.outputs["Fac"], r.inputs[0])
        mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; nt.links.new(r.outputs[0], mx.inputs[0]); nt.links.new(src, mx.inputs[6])
        k = 9.0
        mx.inputs[7].default_value = (cloud_rgb[0] * k, cloud_rgb[1] * k, cloud_rgb[2] * k, 1); src = mx.outputs[2]
    nt.links.new(src, bg.inputs[0])
    return w


def sun(el, az, power, rgb=(1, 0.95, 0.88), size=1.5):
    l_ = bpy.data.lights.new("sun", "SUN"); l_.energy = power; l_.color = rgb; l_.angle = math.radians(size)
    o = bpy.data.objects.new("sun", l_); bpy.context.collection.objects.link(o)
    e, a = math.radians(el), math.radians(az)
    d = K.Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))
    o.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    return o


def floor(m, y=0, size=200):
    return K.box(size, size, 0.02, (0, y, -0.01), m, 0)


# ------------------------------------------------------------------ colour studios
def spot(loc, look, power, rgb, angle=60, blend=1.0, size=0.8):
    l_ = bpy.data.lights.new("spot", "SPOT"); l_.energy = power; l_.color = rgb; l_.spot_size = math.radians(angle); l_.spot_blend = blend; l_.shadow_soft_size = size
    o = bpy.data.objects.new("spot", l_); bpy.context.collection.objects.link(o); o.location = loc
    o.rotation_euler = (K.Vector(look) - K.Vector(loc)).to_track_quat("-Z", "Y").to_euler(); o.visible_glossy = False
    return o


def _studio(wall, halo, side, power=1.0):
    """Photo studio: matte paper backdrop, soft round glow behind the object, coloured side light, satin floor."""
    world(tuple(v * 0.12 for v in wall), 1.0)
    prof = [(4.6, 0.0)] + [(4.6 + 3.0 * math.sin(a), 3.0 - 3.0 * math.cos(a)) for a in [math.pi / 2 * i / 30 for i in range(1, 31)]] + [(7.6, 18.0)]
    v = [(x, y, z) for x in (-18, 18) for y, z in prof]; n = len(prof)
    K.mesh_obj("cyc", v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], K.mat("cyc", wall, 0, 0.95), 180)
    K.box(36, 24, 0.02, (0, -7.4, -0.01), K.mat("cycf", wall, 0, 0.30, wear=0.07, bump=(30, 0.02)), 0)
    spot((0, 1.6, 6.8), (0, 7.4, 3.3), 5200 * power, halo, 62)
    spot((0, 3.0, 0.5), (0, 7.6, 3.4), 900 * power, halo, 80)
    spot((-7, -1, 4.5), (-3.2, 7.0, 1.2), 3600 * power, side, 60); spot((7, -1, 4.5), (3.6, 7.0, 0.8), 2600 * power, side, 60)
    spot((0, -1.6, 7.5), (0, 0.6, 0), 1500 * power, (1, 1, 1), 46)
    lens(fstop=0.35, height=1.7, pitch=-5.4, mm=70)


for _n, _w, _h, _s in (("studio_blue", (0.035, 0.10, 0.30), (0.45, 0.72, 1.0), (0.10, 0.35, 1.0)),
                       ("studio_teal", (0.02, 0.17, 0.20), (0.50, 1.0, 0.95), (1.0, 0.50, 0.18)),
                       ("studio_violet", (0.12, 0.05, 0.30), (0.80, 0.55, 1.0), (0.95, 0.20, 0.75)),
                       ("studio_amber", (0.34, 0.12, 0.03), (1.0, 0.72, 0.36), (1.0, 0.32, 0.08)),
                       ("studio_red", (0.26, 0.018, 0.022), (1.0, 0.42, 0.34), (1.0, 0.10, 0.08)),
                       ("studio_green", (0.02, 0.19, 0.09), (0.60, 1.0, 0.66), (0.10, 0.75, 0.55)),
                       ("studio_grey", (0.30, 0.31, 0.33), (1.0, 0.97, 0.93), (0.72, 0.84, 1.0)),
                       ("studio_steel", (0.13, 0.145, 0.17), (0.78, 0.88, 1.0), (1.0, 0.50, 0.16))):
    SETS[_n] = dict(fn=(lambda w=_w, h=_h, s=_s: _studio(w, h, s)), samples=64, exposure=0.0, look="AgX - Medium High Contrast")


# ------------------------------------------------------------------ rooms
def wood(name, a=(0.30, 0.15, 0.065), b=(0.14, 0.06, 0.025), scale=2.2, rough=0.32):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; p = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (scale * 0.35, scale * 4, scale * 4)
    n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Detail"].default_value = 8; n.inputs["Distortion"].default_value = 1.2; r = nt.nodes.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].color = (*b, 1); r.color_ramp.elements[1].color = (*a, 1); r.color_ramp.elements[0].position = 0.35; r.color_ramp.elements[1].position = 0.65
    nt.links.new(tc.outputs["Object"], mp.inputs[0]); nt.links.new(mp.outputs[0], n.inputs[0]); nt.links.new(n.outputs[0], r.inputs[0]); nt.links.new(r.outputs[0], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = rough; p.inputs["Coat Weight"].default_value = 0.25
    return m


def tiles(name, rgb, joint, bw, bh, offset=0.5, rough=0.15, var=0.06, plane="XZ"):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; p = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
    if plane == "XZ":
        mp.inputs["Rotation"].default_value = (-math.pi / 2, 0, 0)
    b = nt.nodes.new("ShaderNodeTexBrick"); b.offset = offset; b.inputs["Scale"].default_value = 1; b.inputs["Brick Width"].default_value = bw; b.inputs["Row Height"].default_value = bh
    b.inputs["Mortar Size"].default_value = 0.012; b.inputs["Color1"].default_value = (*rgb, 1); b.inputs["Color2"].default_value = (*[max(0, v - var) for v in rgb], 1); b.inputs["Mortar"].default_value = (*joint, 1)
    nt.links.new(tc.outputs["Object"], mp.inputs[0]); nt.links.new(mp.outputs[0], b.inputs[0]); nt.links.new(b.outputs[0], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = rough; p.inputs["Coat Weight"].default_value = 0.4
    return m


def lamp(x, y, z, r=0.32, rgb=(1.0, 0.72, 0.38), power=9, cord=3.0, shade=None):
    K.lathe([(0.05, 0.42), (0.10, 0.38), (r, 0.0), (r - 0.02, 0.0), (0.08, 0.36)], (x, y, z), shade or K.mat("shade", (0.02, 0.02, 0.022), 0.6, 0.4))
    K.sphere(0.12, (x, y, z + 0.06), K.glow("lampb", rgb, power), seg=32)
    K.tube([(x, y, z + 0.4), (x, y, z + cord)], 0.012, K.black_plastic(), smooth_path=False)
    K.point((x, y, z - 0.05), 90, rgb, 0.15)


@place("kitchen", exposure=0.35)
def kitchen():
    world((0.55, 0.62, 0.72), 0.25)
    marble = K.mat("marble", (0.72, 0.70, 0.67), 0, 0.12, coat=0.5, bump=(3, 0.02))
    K.box(14, 11.0, 0.16, (0, -3.2, -0.08), marble, 0.03)                       # the worktop the object stands on
    K.box(14, 0.12, 8, (0, 6.0, 2.2), tiles("subway", (0.62, 0.70, 0.70), (0.42, 0.45, 0.45), 0.62, 0.30), 0)
    cab = wood("cab", (0.33, 0.18, 0.085), (0.20, 0.10, 0.045), 1.0)
    K.box(14, 1.5, 0.12, (0, 5.2, 0.62), marble, 0.02); K.box(14, 1.4, 1.4, (0, 5.2, -0.16), cab, 0.02)
    for i in range(4):
        x = -4.6 + i * 1.55
        if i < 2:
            K.box(1.48, 0.8, 1.9, (x, 5.5, 4.1), cab, 0.02); K.box(0.04, 0.05, 0.5, (x + 0.55, 5.07, 3.5), K.brass(), 0.01)
    K.box(2.7, 0.1, 2.7, (3.0, 5.92, 3.1), K.glow("win", (0.86, 0.94, 1.0), 7.5), 0)   # bright window
    for d in (-1.35, 0, 1.35):
        K.box(0.09, 0.16, 2.8, (3.0 + d, 5.86, 3.1), K.white_plastic(), 0.01); K.box(2.8, 0.16, 0.09, (3.0, 5.86, 3.1 + d), K.white_plastic(), 0.01)
    K.area("sunin", (3.4, 5.4, 3.6), (-0.6, 0, 0), 2.6, 700, (1.0, 0.95, 0.86))
    rnd = random.Random(4)
    for i in range(7):   # jars, bottles, plants on the back counter
        x = -3.4 + i * 0.62 + rnd.uniform(-0.1, 0.1); h = rnd.uniform(0.35, 0.8)
        col = rnd.choice([(0.55, 0.12, 0.05), (0.62, 0.42, 0.10), (0.12, 0.28, 0.12), (0.65, 0.60, 0.52)])
        K.cyl(rnd.uniform(0.13, 0.2), h, (x, 4.95, 0.68 + h / 2), K.plastic(f"jar{i}", col, 0.2), bevel=0.04)
    K.lathe([(0, 0.0), (0.26, 0.0), (0.34, 0.5), (0.30, 0.5), (0.24, 0.05)], (1.35, 4.9, 0.68), K.plastic("pot", (0.55, 0.24, 0.14)))
    for i in range(26):
        a = rnd.uniform(0, 6.28); L = rnd.uniform(0.4, 0.9)
        K.sphere(0.16, (1.35 + 0.42 * L * math.cos(a), 4.9 + 0.3 * math.sin(a), 1.25 + L * 0.8), K.plastic("leaf", (0.06, 0.24, 0.05), 0.5), (1, 0.25, 0.6), seg=16)
    lamp(-1.9, 3.9, 3.2, cord=4); lamp(0.2, 3.9, 3.2, cord=4)
    K.area("ceil", (0, 1, 7), (0, 1, 0), 5, 260, (1, 0.96, 0.9))
    lens(fstop=0.10, height=1.5, pitch=-2.6)


@place("living", exposure=0.35)
def living():
    world((0.5, 0.56, 0.66), 0.16)
    floor(wood("parq", (0.36, 0.19, 0.09), (0.21, 0.10, 0.045), 0.6))
    K.box(20, 0.12, 9, (0, 7.0, 4), K.mat("wallp", (0.10, 0.22, 0.25), 0, 0.8), 0); K.box(20, 0.16, 0.34, (0, 6.92, 0.17), K.white_plastic(), 0.02)
    K.box(2.6, 0.1, 4.2, (3.3, 6.92, 3.0), K.glow("win2", (1.0, 0.90, 0.74), 7), 0)
    for s in (-1, 1):
        for i in range(9):
            K.cyl(0.13, 5.2, (3.3 + s * (1.35 + i * 0.13), 6.6, 2.7), K.mat("curt", (0.62, 0.58, 0.52), 0, 0.9), bevel=0.02, verts=24)
    K.area("sunin", (3.4, 6.2, 4.2), (-1.0, 0, 0), 2.4, 800, (1.0, 0.86, 0.66))
    sofa = K.mat("sofa", (0.42, 0.16, 0.07), 0, 0.85, bump=(60, 0.2), sheen=0.4)
    K.box(4.2, 1.5, 0.75, (-2.2, 5.6, 0.55), sofa, 0.18); K.box(4.2, 0.5, 1.5, (-2.2, 6.3, 1.0), sofa, 0.2)
    for x in (-4.4, 0.0):
        K.box(0.5, 1.6, 1.15, (x, 5.6, 0.62), sofa, 0.18)
    K.box(0.8, 0.25, 0.7, (-3.2, 5.4, 1.2), K.mat("cush", (0.70, 0.50, 0.14), 0, 0.9), 0.12, rot=(0.25, 0, 0.1)); K.box(0.8, 0.25, 0.7, (-1.2, 5.4, 1.2), K.mat("cush2", (0.60, 0.60, 0.58), 0, 0.9), 0.12, rot=(0.25, 0, -0.1))
    K.box(1.5, 0.06, 1.1, (-2.9, 6.9, 3.5), wood("frm"), 0.02); K.box(1.3, 0.04, 0.9, (-2.9, 6.86, 3.5), K.mat("art", (0.55, 0.45, 0.32), 0, 0.6, bump=(4, 0.3)), 0)
    K.tube([(0.9, 6.3, 0), (0.9, 6.3, 2.7)], 0.03, K.brass(), smooth_path=False); K.lathe([(0.25, 0.6), (0.48, 0.0)], (0.9, 6.3, 2.6), K.glow("lsh", (1.0, 0.66, 0.32), 4)); K.point((0.9, 6.1, 2.8), 260, (1.0, 0.66, 0.34), 0.3)
    K.area("ceil", (0, 1, 7), (0, 1, 0), 5, 160, (1, 0.95, 0.9))
    lens(fstop=0.10, height=1.5, pitch=-2.6)


@place("garage", exposure=0.25)
def garage():
    world((0.10, 0.13, 0.17), 0.35)
    floor(K.mat("conc", (0.17, 0.17, 0.175), 0, 0.34, bump=(7, 0.10), wear=0.16, coat=0.25))
    K.box(22, 0.2, 10, (0, 7.2, 4), K.mat("wallg", (0.20, 0.215, 0.23), 0, 0.85, bump=(5, 0.3)), 0)
    K.box(7.2, 0.08, 3.0, (-0.6, 7.05, 3.4), K.mat("peg", (0.055, 0.075, 0.095), 0, 0.6), 0.02)
    rnd = random.Random(2); tools = [K.steel(), K.chrome(), K.plastic("tr", (0.55, 0.05, 0.03)), K.plastic("ty", (0.75, 0.42, 0.03)), K.dark_metal()]
    for r in range(3):
        for i in range(13):
            x = -3.9 + i * 0.52; z = 4.5 - r * 0.95; h = rnd.uniform(0.35, 0.78)
            K.box(rnd.uniform(0.06, 0.13), 0.06, h, (x, 6.96, z - h / 2 + 0.3), rnd.choice(tools), 0.02)
            if rnd.random() < 0.5:
                K.torus(0.09, 0.03, (x, 6.96, z + 0.32), K.steel(), "Y", seg=24)
    red = K.paint("cab", (0.50, 0.015, 0.012)); K.box(2.5, 1.3, 2.0, (3.6, 6.2, 1.0), red, 0.05)
    for i in range(5):
        K.box(2.3, 0.05, 0.32, (3.6, 5.53, 0.35 + i * 0.36), red, 0.02); K.box(1.7, 0.06, 0.05, (3.6, 5.48, 0.44 + i * 0.36), K.chrome(), 0.015)
    K.box(5.6, 1.4, 0.14, (-2.4, 6.3, 1.45), wood("bench"), 0.02); K.box(5.2, 1.1, 1.3, (-2.4, 6.4, 0.68), K.dark_metal(), 0.02)
    for i in range(4):
        K.torus(0.62, 0.24, (-5.6, 5.0, 0.26 + i * 0.47), K.rubber(), seg=48)
    for i in range(5):
        K.cyl(rnd.uniform(0.12, 0.2), 0.5, (-4.2 + i * 0.8, 6.1, 1.78), rnd.choice(tools), bevel=0.03)
    lamp(-1.7, 4.6, 4.6, 0.55, (1.0, 0.62, 0.28), 16); lamp(1.9, 4.6, 4.6, 0.55, (1.0, 0.62, 0.28), 16)
    K.area("tubeL", (0, 3.0, 7.0), (0, 6, 1), 1.0, 700, (0.78, 0.90, 1.0), sy=6); K.area("warm", (-6, 1, 3), (0, 6, 1.5), 1.6, 300, (1.0, 0.50, 0.18))
    lens(fstop=0.11, height=1.45, pitch=-2.4)


@place("lab", exposure=0.1)
def lab():
    world((0.30, 0.45, 0.62), 0.25)
    K.box(16, 11.4, 0.14, (0, -3.3, -0.07), K.mat("ltop", (0.30, 0.38, 0.46), 0, 0.12, coat=0.6), 0.02)
    K.box(22, 0.1, 10, (0, 7.6, 4), K.mat("lwall", (0.035, 0.11, 0.19), 0, 0.6), 0)
    for z in (1.2, 2.7, 4.2):
        K.box(9.5, 0.9, 0.06, (0, 6.6, z), K.glass("shelfg", (0.75, 0.92, 0.95)), 0.01); K.box(9.5, 0.04, 0.05, (0, 6.15, z), K.glow("led", (0.45, 0.80, 1.0), 9), 0)
    rnd = random.Random(7)
    liquids = [(0.05, 0.35, 0.95), (0.95, 0.30, 0.05), (0.10, 0.75, 0.35), (0.75, 0.10, 0.60), (0.95, 0.75, 0.05)]
    for z in (1.23, 2.73, 4.23):
        for i in range(9):
            x = -4.2 + i * 1.02 + rnd.uniform(-0.15, 0.15); q = rnd.random(); lq = K.mat(f"lq{i}{z}", rnd.choice(liquids), 0, 0.05, trans=0.7)
            g = K.glass("flask")
            if q < 0.45:
                K.lathe([(0, 0), (0.30, 0), (0.33, 0.05), (0.10, 0.55), (0.10, 0.82), (0.12, 0.84)], (x, 6.5, z), g); K.lathe([(0, 0.02), (0.28, 0.02), (0.17, 0.34), (0, 0.34)], (x, 6.5, z), lq)
            else:
                K.cyl(0.17, 0.8, (x, 6.5, z + 0.4), g, bevel=0.02); K.cyl(0.15, 0.42, (x, 6.5, z + 0.23), lq, bevel=0.01)
    K.area("panel", (0, 1.0, 7.2), (0, 1, 0), 4, 420, (0.92, 0.97, 1.0)); K.area("front", (0, 3.0, 3.5), (0, 7, 2.6), 3, 260, (0.85, 0.95, 1.0))
    lens(fstop=0.10, height=1.5, pitch=-2.2)


@place("server", exposure=0.1)
def server():
    world((0.01, 0.02, 0.05), 1.0)
    floor(K.mat("sfl", (0.035, 0.045, 0.065), 0.2, 0.10, coat=0.6))
    rnd = random.Random(5); body = K.mat("rack", (0.022, 0.026, 0.034), 0.6, 0.35)
    leds = [K.glow("lb", (0.10, 0.45, 1.0), 9), K.glow("lg", (0.10, 1.0, 0.45), 6), K.glow("lc", (0.2, 0.9, 1.0), 9), K.glow("la", (1.0, 0.45, 0.08), 9)]
    for s in (-1, 1):
        for i in range(9):
            y = 1.5 + i * 2.05; K.box(1.5, 1.95, 6.2, (s * 3.0, y, 3.1), body, 0.03)
            for r in range(17):
                z = 0.35 + r * 0.34; K.box(0.03, 1.75, 0.27, (s * 2.235, y, z), K.mat("blade", (0.05, 0.058, 0.072), 0.8, 0.35), 0.01)
                for q in range(rnd.randint(3, 7)):
                    K.box(0.02, 0.05, 0.05, (s * 2.21, y - 0.8 + rnd.random() * 1.6, z), rnd.choice(leds), 0)
            K.box(0.05, 0.03, 6.0, (s * 2.24, y - 0.98, 3.1), K.glow("strip", (0.05, 0.28, 1.0), 3.2), 0)
    for i in range(8):
        K.box(1.5, 0.35, 0.05, (0, 1.6 + i * 2.4, 6.6), K.glow("cl", (0.45, 0.70, 1.0), 4.5), 0)
    K.box(6, 0.1, 8, (0, 20, 4), K.glow("end", (0.05, 0.25, 0.8), 0.8), 0)
    K.area("cy", (0, 3, 6.2), (0, 3, 0), 3, 260, (0.45, 0.70, 1.0))
    lens(fstop=0.16, height=1.5, pitch=-1.5, mm=48)


@place("city_night", exposure=0.35)
def city_night():
    dome([(-0.1, (0.02, 0.02, 0.05)), (0.0, (0.30, 0.16, 0.24)), (0.06, (0.16, 0.11, 0.30)), (0.20, (0.030, 0.050, 0.17)), (0.6, (0.006, 0.012, 0.045))], 1.0)
    floor(K.mat("wet", (0.018, 0.020, 0.026), 0, 0.12, bump=(9, 0.10), coat=0.8, wear=0.08))
    rnd = random.Random(8); cols = [(1.0, 0.62, 0.25), (1.0, 0.80, 0.50), (0.55, 0.78, 1.0), (1.0, 0.35, 0.12)]
    ms = [K.glow(f"w{i}", c, 9) for i, c in enumerate(cols)]
    for i in range(20):
        x = -21 + i * 2.2 + rnd.uniform(-0.5, 0.5); y = rnd.uniform(20, 34); h = rnd.uniform(5, 17); w_ = rnd.uniform(1.7, 2.8)
        K.box(w_, 2, h, (x, y, h / 2), K.mat("bld", (0.02, 0.026, 0.04), 0.1, 0.5), 0)
        for r in range(int(h / 0.7)):
            for q in range(4):
                if rnd.random() < 0.40:
                    K.box(0.22, 0.03, 0.30, (x - w_ * 0.36 + q * w_ * 0.24, y - 1.02, 0.6 + r * 0.7), rnd.choice(ms), 0)
    for i in range(26):   # street lights and traffic
        s = rnd.choice((-1, 1)); y = 6 + i * 1.1; K.sphere(0.13, (s * (2.6 + y * 0.10), y, 3.6), K.glow("street", (1.0, 0.60, 0.22), 46), seg=12)
    for i in range(34):
        y = rnd.uniform(5, 26); left = rnd.random() < 0.5
        K.sphere(0.09, ((-1 if left else 1) * rnd.uniform(0.5, 2.4), y, 0.45), K.glow("hl" if left else "tl", (1, 0.95, 0.85) if left else (1.0, 0.05, 0.03), 60), seg=12)
    K.area("cool", (0, 0, 8), (0, 2, 0), 6, 120, (0.4, 0.55, 1.0))
    lens(fstop=0.42, height=1.35, pitch=0.6, mm=60)


# ------------------------------------------------------------------ outdoors
def ground_noise(name, a, b, scale, rough=0.95, bump=0.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; p = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord"); n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = 10; n.inputs["Roughness"].default_value = 0.7
    r = nt.nodes.new("ShaderNodeValToRGB"); r.color_ramp.elements[0].color = (*a, 1); r.color_ramp.elements[1].color = (*b, 1); r.color_ramp.elements[0].position = 0.35; r.color_ramp.elements[1].position = 0.65
    bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump
    nt.links.new(tc.outputs["Object"], n.inputs[0]); nt.links.new(n.outputs[0], r.inputs[0]); nt.links.new(r.outputs[0], p.inputs["Base Color"]); nt.links.new(n.outputs[0], bp.inputs["Height"]); nt.links.new(bp.outputs[0], p.inputs["Normal"])
    p.inputs["Roughness"].default_value = rough
    return m


def hills(y, h, rgb, seed, width=90, n=160):
    rnd = random.Random(seed); ph = [(rnd.uniform(0.05, 0.5), rnd.uniform(0, 6.28), rnd.uniform(0.25, 1)) for _ in range(9)]
    top = []
    for i in range(n + 1):
        x = -width / 2 + width * i / n; z = h * (0.55 + 0.45 * sum(a * math.sin(x * f + p) for f, p, a in ph) / 3)
        top.append((x, max(0.1, z)))
    v = [(x, y, 0) for x, z in top] + [(x, y + 3, z) for x, z in top]; m_ = n + 1
    K.mesh_obj("hill", v, [(i, i + 1, m_ + i + 1, m_ + i) for i in range(n)], K.mat(f"hill{seed}", rgb, 0, 0.95), 180)


def far_trees(n, y0, y1, seed, h=(1.2, 2.6), xr=22, rgb=(0.030, 0.085, 0.022), gap=0.0):
    rnd = random.Random(seed); base = K.ico(1.0, (0, 0, -50), K.mat("ft", rgb, 0, 0.9), 3); K.displace(base, 0.75, 0.42)
    for _ in range(n):
        y = rnd.uniform(y0, y1); x = rnd.uniform(-xr, xr)
        if abs(x) < gap:
            continue
        q = base.copy(); bpy.context.collection.objects.link(q); s = rnd.uniform(*h) / 2; q.location = (x, y, s * 0.9); q.scale = (s * rnd.uniform(0.7, 1.1), s, s * rnd.uniform(0.9, 1.4)); q.rotation_euler = (0, 0, rnd.uniform(0, 6))


@place("field", exposure=-0.2)
def field():
    sky(34, 155, 0.13, 0.65); sun(38, -140, 4.2)
    floor(ground_noise("grass", (0.030, 0.085, 0.012), (0.10, 0.19, 0.030), 3.0), 60, 300)
    far_trees(60, 24, 46, 3); hills(70, 9, (0.10, 0.20, 0.16), 5, 160); hills(95, 15, (0.20, 0.33, 0.38), 9, 220)
    blade = K.mesh_obj("bl", [(-0.012, 0, 0), (0.012, 0, 0), (0.006, 0.02, 0.16), (0, 0.06, 0.28)], [(0, 1, 2, 3)], K.mat("bladem", (0.09, 0.22, 0.025), 0, 0.6, sss=0.2, sss_rgb=(0.2, 0.6, 0.1)), 180)
    rnd = random.Random(1)
    for _ in range(9000):
        q = blade.copy(); bpy.context.collection.objects.link(q); y = rnd.uniform(-3.5, 6); q.location = (rnd.uniform(-4, 4), y, 0); q.rotation_euler = (rnd.uniform(-0.3, 0.3), rnd.uniform(-0.3, 0.3), rnd.uniform(0, 6.28)); q.scale = [rnd.uniform(0.7, 1.5)] * 3
    lens(fstop=0.10, height=0.95, pitch=2.2, mm=52)


@place("road", exposure=-0.25)
def road():
    sky(16, 170, 0.15, 0.55, (1.0, 1.6, 1.0), (1.0, 0.86, 0.72)); sun(20, -150, 4.0, (1.0, 0.86, 0.68))
    floor(ground_noise("verge", (0.10, 0.12, 0.03), (0.24, 0.19, 0.08), 2.0), 80, 400)
    K.box(7.6, 400, 0.05, (0, 190, 0.0), K.mat("asph", (0.055, 0.056, 0.060), 0, 0.62, bump=(140, 0.5), wear=0.12), 0)
    wh = K.mat("line", (0.62, 0.62, 0.58), 0, 0.6, bump=(60, 0.3))
    for s in (-1, 1):
        K.box(0.14, 400, 0.012, (s * 3.4, 190, 0.032), wh, 0)
    for i in range(60):
        K.box(0.15, 2.2, 0.012, (0, -6 + i * 5, 0.032), wh, 0)
    far_trees(90, 20, 90, 6, (2.0, 4.6), 34, (0.055, 0.10, 0.028), gap=6); hills(120, 14, (0.22, 0.26, 0.30), 3, 300); hills(170, 26, (0.36, 0.38, 0.44), 11, 420)
    lens(fstop=0.10, height=1.15, pitch=1.6, mm=52)


@place("sea", samples=96, exposure=-0.1)
def sea():
    sky(9, 172, 0.17, 0.6, (1.0, 1.3, 1.2), (1.0, 0.78, 0.60)); sun(9, 172, 2.2, (1.0, 0.72, 0.45), 1.0)
    bpy.ops.mesh.primitive_plane_add(size=2); o = bpy.context.object; o.name = "sea"
    md = o.modifiers.new("oc", "OCEAN"); md.geometry_mode = "GENERATE"; md.repeat_x = 5; md.repeat_y = 9; md.resolution = 13; md.spatial_size = 46; md.wave_scale = 1.25; md.choppiness = 1.15; md.wind_velocity = 9; md.size = 0.42
    o.location = (-48, -8, -0.75); o.scale = (1, 1, 1)
    m = K.mat("seaw", (0.006, 0.045, 0.075), 0, 0.045, spec=0.6, coat=0.3); o.data.materials.append(m)
    lens(fstop=0.35, height=1.6, pitch=1.4, mm=46)


@place("underwater", samples=96, exposure=0.5)
def underwater():
    world((0.004, 0.06, 0.10), 0.5)
    floor(ground_noise("sand", (0.28, 0.25, 0.17), (0.42, 0.38, 0.27), 1.6, bump=0.9), 20, 120)
    rnd = random.Random(3); rock = K.ico(1.0, (0, 0, -60), ground_noise("rk", (0.03, 0.05, 0.05), (0.10, 0.13, 0.11), 3), 4); K.displace(rock, 0.9, 0.7)
    for i in range(22):
        q = rock.copy(); bpy.context.collection.objects.link(q); s = rnd.uniform(0.4, 2.0); q.location = (rnd.choice((-1, 1)) * rnd.uniform(2.6, 9), rnd.uniform(3, 18), 0); q.scale = (s, s, s * rnd.uniform(0.6, 1.5)); q.rotation_euler = (0, 0, rnd.uniform(0, 6))
    K.box(80, 60, 34, (0, 24, 16), None, 0)
    v = bpy.context.scene.collection.objects[-1] if False else bpy.data.objects["box"]
    m = bpy.data.materials.new("wvol"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); out = nt.nodes.new("ShaderNodeOutputMaterial"); vs = nt.nodes.new("ShaderNodeVolumePrincipled")
    vs.inputs["Color"].default_value = (0.10, 0.62, 0.80, 1); vs.inputs["Density"].default_value = 0.010; vs.inputs["Anisotropy"].default_value = 0.4; nt.links.new(vs.outputs[0], out.inputs["Volume"]); v.data.materials.append(m)
    for i in range(7):
        l_ = bpy.data.lights.new("sp", "SPOT"); l_.energy = 90000; l_.spot_size = math.radians(9); l_.spot_blend = 0.6; l_.color = (0.72, 0.98, 1.0); l_.shadow_soft_size = 0.05
        q = bpy.data.objects.new("sp", l_); bpy.context.collection.objects.link(q); q.location = (-5 + i * 1.8, 8 + (i % 3) * 2, 17); q.rotation_euler = (math.radians(rnd.uniform(-6, 10)), math.radians(rnd.uniform(-10, 10)), 0)
    lens(fstop=0.16, height=1.4, pitch=3.0, mm=46)


def cloud_volume(loc, size, scale, dens, thr, seed=0.0, aniso=0.55):
    K.box(*size, loc, None, 0); o = [x for x in bpy.data.objects if x.name.startswith("box")][-1]
    m = bpy.data.materials.new("cv"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); vs = nt.nodes.new("ShaderNodeVolumeScatter"); vs.inputs["Anisotropy"].default_value = aniso; vs.inputs["Color"].default_value = (1, 1, 1, 1)
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Location"].default_value = (seed, seed * 2, seed * 3)
    n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = 7; n.inputs["Roughness"].default_value = 0.56
    sp = nt.nodes.new("ShaderNodeSeparateXYZ"); fall = nt.nodes.new("ShaderNodeMapRange"); fall.inputs[1].default_value = 0.0; fall.inputs[2].default_value = 1.0; fall.inputs[3].default_value = 0.20; fall.inputs[4].default_value = -0.22
    ad = nt.nodes.new("ShaderNodeMath"); ad.operation = "ADD"; mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs[1].default_value = thr; mr.inputs[2].default_value = thr + 0.09; mr.inputs[3].default_value = 0; mr.inputs[4].default_value = dens
    nt.links.new(tc.outputs["Object"], mp.inputs[0]); nt.links.new(mp.outputs[0], n.inputs[0]); nt.links.new(tc.outputs["Generated"], sp.inputs[0]); nt.links.new(sp.outputs[2], fall.inputs[0])
    nt.links.new(n.outputs[0], ad.inputs[0]); nt.links.new(fall.outputs[0], ad.inputs[1]); nt.links.new(ad.outputs[0], mr.inputs[0]); nt.links.new(mr.outputs[0], vs.inputs["Density"]); nt.links.new(vs.outputs[0], out.inputs["Volume"])
    o.data.materials.append(m); return o


@place("sky", samples=80, exposure=-0.1)
def sky_set():
    dome([(-0.3, (0.50, 0.60, 0.74)), (-0.03, (0.80, 0.84, 0.90)), (0.02, (0.86, 0.84, 0.80)), (0.12, (0.44, 0.62, 0.86)), (0.45, (0.10, 0.27, 0.66)), (1.0, (0.03, 0.10, 0.36))], 0.9)
    sun(17, -62, 7.5, (1.0, 0.82, 0.60), 0.6)
    cloud_volume((0, 30, -4.4), (78, 62, 9.5), 0.105, 2.6, 0.485, 7.3, 0.35)
    bpy.context.scene.cycles.volume_step_rate = 2.0; bpy.context.scene.cycles.volume_max_steps = 256; bpy.context.scene.cycles.volume_bounces = 5
    lens(fstop=0, height=3.4, pitch=0.5, mm=40)


@place("storm", samples=80, exposure=0.3)
def storm():
    sky(6, 20, 0.035); sun(30, 160, 0.9, (0.62, 0.74, 1.0), 6)
    cloud_volume((0, 34, 15.5), (110, 80, 9.0), 0.13, 1.6, 0.44, 3.0)
    floor(K.mat("wetg", (0.020, 0.026, 0.030), 0, 0.18, bump=(3, 0.2), coat=0.5), 80, 400); hills(80, 7, (0.020, 0.030, 0.040), 4, 200)
    bpy.context.scene.cycles.volume_step_rate = 2.5; bpy.context.scene.cycles.volume_max_steps = 200; bpy.context.scene.cycles.volume_bounces = 4
    lens(fstop=0.2, height=1.3, pitch=4.5, mm=38)


# ------------------------------------------------------------------ inside things
@place("vessel", exposure=0.35)
def vessel():
    world((0.25, 0.02, 0.02), 0.5)
    w = K.mat("tissue", (0.52, 0.045, 0.040), 0, 0.28, sss=0.5, sss_rgb=(1.0, 0.2, 0.1), bump=(2.2, 0.8), coat=0.5)
    o = K.lathe([(3.3 + 0.30 * math.sin(i * 0.55), i * 0.35 - 9) for i in range(110)], (0, 0, 1.4), w, axis="Y", smooth=180); K.displace(o, 0.7, 1.1)
    prof = K.smooth_profile([(0, 0.05), (0.18, 0.06), (0.36, 0.13), (0.47, 0.10), (0.50, 0.0), (0.47, -0.10), (0.36, -0.13), (0.18, -0.06), (0, -0.05)], 6)
    c = K.lathe(prof, (0, 0, -60), K.mat("rbc", (0.60, 0.018, 0.018), 0, 0.30, sss=0.6, sss_rgb=(1.0, 0.15, 0.08), coat=0.4), smooth=180); rnd = random.Random(6)
    for i in range(110):
        y = rnd.uniform(1.0, 26); a = rnd.uniform(0, 6.28); r = rnd.uniform(1.2, 2.9)
        q = c.copy(); bpy.context.collection.objects.link(q); q.location = (r * math.cos(a), y, 1.4 + r * math.sin(a)); q.rotation_euler = [rnd.uniform(0, 6.28) for _ in range(3)]; q.scale = [rnd.uniform(0.7, 1.1)] * 3
    for y, p in ((2, 260), (9, 700), (19, 1700)):
        K.point((0.6, y, 2.6), p, (1.0, 0.60, 0.46), 0.6)
    lens(fstop=0.10, height=1.4, pitch=0, mm=42)


@place("magma", exposure=0.25)
def magma():
    world((0.06, 0.02, 0.01), 0.6)
    rk = ground_noise("rock", (0.020, 0.015, 0.014), (0.075, 0.050, 0.040), 1.4, 0.8, 1.0); rnd = random.Random(12)
    g = K.box(60, 60, 0.4, (0, 20, -0.2), None, 0); m = bpy.data.materials.new("lava"); m.use_nodes = True; nt = m.node_tree; p = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord"); v = nt.nodes.new("ShaderNodeTexVoronoi"); v.feature = "DISTANCE_TO_EDGE"; v.inputs["Scale"].default_value = 0.8; n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = 1.6; n.inputs["Detail"].default_value = 8
    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "VECTOR"; mx.inputs[0].default_value = 0.35; r = nt.nodes.new("ShaderNodeValToRGB"); e = r.color_ramp.elements; e[0].color = (1.0, 0.34, 0.03, 1); e[0].position = 0.0; e[1].color = (0, 0, 0, 1); e[1].position = 0.085
    nt.links.new(tc.outputs["Object"], mx.inputs[4]); nt.links.new(tc.outputs["Object"], n.inputs[0]); nt.links.new(n.outputs[1], mx.inputs[5]); nt.links.new(mx.outputs[1], v.inputs["Vector"]); nt.links.new(v.outputs["Distance"], r.inputs[0]); nt.links.new(r.outputs[0], p.inputs["Emission Color"])
    p.inputs["Emission Strength"].default_value = 3.0; p.inputs["Base Color"].default_value = (0.02, 0.015, 0.014, 1); p.inputs["Roughness"].default_value = 0.7; g.data.materials.append(m)
    r0 = K.ico(1.0, (0, 0, -60), rk, 5); K.displace(r0, 1.0, 0.6)
    for i in range(46):
        q = r0.copy(); bpy.context.collection.objects.link(q); s = rnd.uniform(1.0, 4.0); side = rnd.choice((-1, 1)); y = rnd.uniform(3, 24); q.location = (side * (3.4 + rnd.uniform(0, 5)), y, rnd.uniform(-0.5, 7.5)); q.scale = (s, s, s * rnd.uniform(0.7, 1.6)); q.rotation_euler = [rnd.uniform(0, 6) for _ in range(3)]
    for y, pw in ((4, 70), (11, 330), (20, 900)):
        K.point((0, y, 0.7), pw, (1.0, 0.30, 0.05), 1.0)
    K.box(20, 0.1, 14, (0, 27, 6), K.glow("mglow", (1.0, 0.16, 0.02), 0.5), 0)
    lens(fstop=0.14, height=1.3, pitch=1.0, mm=46)


def build(name, scale):
    s = SETS[name]
    K.reset(); K.studio(res=(int(W * scale), int(H * scale)), samples=s["samples"], transparent=False, ground=False, look=s["look"], exposure=s["exposure"])
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.scene.cycles.use_persistent_data = False if hasattr(bpy.context.scene.cycles, "use_persistent_data") else None
    s["fn"]()
    bpy.context.scene.cycles.sample_clamp_direct = 12; bpy.context.scene.cycles.sample_clamp_indirect = 3   # no sparkling dots


def main():
    from PIL import Image
    import time
    cmd, out = sys.argv[1], sys.argv[2]
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else list(SETS)
    tmp = Path(tempfile.mkdtemp(prefix="set_"))
    if cmd == "sheet":
        k = 0.22; w, h = int(W * k), int(H * k); cols = min(8, len(names)); im = Image.new("RGB", (cols * w, -(-len(names) // cols) * h))
        for i, n in enumerate(names):
            t0 = time.time()
            try:
                silent(build, n, k); bpy.context.scene.cycles.samples = 40; silent(shoot, tmp / "s.png")
                im.paste(Image.open(tmp / "s.png").convert("RGB"), ((i % cols) * w, (i // cols) * h)); print(n, f"{time.time() - t0:.1f}s", flush=True)
            except Exception as ex:
                import traceback; print(n, "FAILED", ex); traceback.print_exc()
        im.save(out, quality=90)
    else:
        Path(out).mkdir(parents=True, exist_ok=True)
        for n in names:
            t0 = time.time(); silent(build, n, 1.0); silent(shoot, tmp / "s.png")
            Image.open(tmp / "s.png").convert("RGB").save(Path(out) / f"{n}.webp", quality=93, method=5); print(n, f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
