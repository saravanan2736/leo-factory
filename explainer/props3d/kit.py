"""Building blocks for the realistic 3D objects (Blender, used as the Python module "bpy").

Objects are modelled by code: rounded boxes, lathed shapes, tubes, cut-outs and engraved text, with real materials
(metal, glass, plastic, paint, rubber) and studio lighting, then path traced with Cycles on the graphics card.
World: x right, y away from the camera, z up; every object is built about 2 units tall/wide, standing on z = 0.
"""
import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

TAU = 2 * math.pi
C = bpy.context
D = bpy.data


# ------------------------------------------------------------------ scene
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    MATS.clear()


def gpu():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            on = [d for d in prefs.devices if d.type == kind]
            for d in prefs.devices:
                d.use = d.type == kind
            if on:
                return kind
        except Exception:
            pass
    return "CPU"


def studio(res=(960, 960), samples=64, transparent=True, exposure=0.0, look="AgX - High Contrast", world="studio.exr",
           world_power=0.55, world_yaw=0.0, rim=(0.80, 0.89, 1.0), key=(1.0, 0.955, 0.90), ground=True, light=1.0):
    """Render settings plus a product-photo light setup: a real studio around the object (for reflections) and soft boxes."""
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    dev = gpu()
    cy = s.cycles
    cy.device = "GPU" if dev != "CPU" else "CPU"
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = True
    cy.denoiser = "OPTIX" if dev == "OPTIX" else "OPENIMAGEDENOISE"
    cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cy.max_bounces = 10
    cy.transmission_bounces = 10
    cy.transparent_max_bounces = 12
    cy.caustics_reflective = cy.caustics_refractive = False
    cy.sample_clamp_indirect = 6
    s.render.use_persistent_data = True
    s.render.film_transparent = transparent
    cy.film_transparent_glass = transparent      # clear glass shows the video behind it, not the dark studio
    cy.film_transparent_roughness = 0.12
    s.render.resolution_x, s.render.resolution_y = res
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    s.render.image_settings.compression = 15
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = look
    s.view_settings.exposure = exposure
    w = D.worlds.new("w"); s.world = w; w.use_nodes = True
    nt = w.node_tree; n = nt.nodes; n.clear()
    out = n.new("ShaderNodeOutputWorld"); bg = n.new("ShaderNodeBackground")
    env = n.new("ShaderNodeTexEnvironment"); mp = n.new("ShaderNodeMapping"); tc = n.new("ShaderNodeTexCoord")
    env.image = D.images.load(HDRI + world)
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(world_yaw))
    hsv = n.new("ShaderNodeHueSaturation"); hsv.inputs["Saturation"].default_value = 0.45
    nt.links.new(tc.outputs["Generated"], mp.inputs[0]); nt.links.new(mp.outputs[0], env.inputs[0])
    nt.links.new(env.outputs[0], hsv.inputs["Color"]); nt.links.new(hsv.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = world_power
    nt.links.new(bg.outputs[0], out.inputs[0])
    area("key", (-3.8, -4.0, 5.0), (0, 0, 0.9), 2.6, 330 * light, key)
    area("fill", (4.8, -4.6, 2.0), (0, 0, 0.8), 3.4, 48 * light, (0.80, 0.88, 1.0))
    area("rimL", (-3.2, 3.8, 3.0), (0, 0, 1.0), 0.9, 230 * light, rim, sy=4.4)
    area("rimR", (3.6, 3.2, 2.6), (0, 0, 1.0), 0.8, 300 * light, rim, sy=4.4)
    area("top", (0, 0.4, 6.0), (0, 0, 0), 3.4, 90 * light, (1, 1, 1))
    if ground:
        bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, 0))
        g = bpy.context.object; g.name = "ground"; g.is_shadow_catcher = True
        g.data.materials.append(mat("groundm", (0.35, 0.35, 0.36), rough=0.6))
    return dev


def black_background():
    """The camera sees black behind the object; the studio still lights it."""
    nt = bpy.context.scene.world.node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD"); old = out.inputs[0].links[0].from_socket
    mx = nt.nodes.new("ShaderNodeMixShader"); lp = nt.nodes.new("ShaderNodeLightPath"); bk = nt.nodes.new("ShaderNodeBackground")
    bk.inputs[0].default_value = (0, 0, 0, 1)
    nt.links.new(lp.outputs["Is Camera Ray"], mx.inputs[0]); nt.links.new(old, mx.inputs[1]); nt.links.new(bk.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs[0])


import os  # noqa: E402
HDRI = os.path.join(bpy.utils.resource_path("LOCAL"), "datafiles", "studiolights", "world") + os.sep


def area(name, loc, look, size, power, rgb=(1, 1, 1), sy=None, cam=False, reflect=True):
    """Soft box. reflect=False: it lights the object but is not seen in glass or metal (for small helper lights)."""
    l_ = D.lights.new(name, "AREA"); l_.energy = power; l_.color = rgb; l_.size = size
    if sy:
        l_.shape = "RECTANGLE"; l_.size_y = sy
    o = D.objects.new(name, l_); bpy.context.collection.objects.link(o)
    o.location = loc; o.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    o.visible_camera = cam
    o.visible_glossy = reflect; o.visible_transmission = False
    return o


def point(loc, power, rgb=(1, 1, 1), size=0.05):
    l_ = D.lights.new("pt", "POINT"); l_.energy = power; l_.color = rgb; l_.shadow_soft_size = size
    o = D.objects.new("pt", l_); bpy.context.collection.objects.link(o); o.location = loc
    o.visible_camera = o.visible_glossy = o.visible_transmission = False
    return o


def camera(dist=8.0, height=1.7, look=(0, 0, 0.95), lens=100, yaw=0.0, fstop=None, focus=None, fit=None):
    cam = D.cameras.new("cam"); o = D.objects.new("cam", cam); bpy.context.collection.objects.link(o)
    cam.lens = lens; cam.sensor_width = 36
    o.location = (dist * math.sin(yaw), -dist * math.cos(yaw), height)
    aim(o, look)
    if fstop:
        cam.dof.use_dof = True; cam.dof.aperture_fstop = fstop
        cam.dof.focus_distance = (Vector(focus or look) - o.location).length
    bpy.context.scene.camera = o
    return o


def fit_camera(poses, pose, fill=0.86):
    """Zoom and shift the lens so the object fills the picture in every pose."""
    from bpy_extras.object_utils import world_to_camera_view
    s = bpy.context.scene; cam = s.camera
    lo, hi = Vector((9, 9)), Vector((-9, -9))
    for u in poses:
        pose(u); bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        for o in s.objects:
            if o.type not in ("MESH", "CURVE", "FONT") or o.name.startswith("ground") or o.hide_render or o.get("nofit"):
                continue
            ev = o.evaluated_get(dg)
            for c_ in ev.bound_box:
                q = world_to_camera_view(s, cam, ev.matrix_world @ Vector(c_))
                lo.x, lo.y, hi.x, hi.y = min(lo.x, q.x), min(lo.y, q.y), max(hi.x, q.x), max(hi.y, q.y)
    w = max(hi.x - lo.x, hi.y - lo.y)
    k = fill / w
    cam.data.shift_x += ((lo.x + hi.x) / 2 - 0.5) * k
    cam.data.shift_y += ((lo.y + hi.y) / 2 - 0.5) * k
    cam.data.lens *= k
    return k


def aim(o, look):
    o.rotation_euler = (Vector(look) - Vector(o.location)).to_track_quat("-Z", "Y").to_euler()


# ------------------------------------------------------------------ materials
MATS = {}


def mat(name, rgb=(0.8, 0.8, 0.8), metal=0.0, rough=0.4, coat=0.0, coat_rough=0.06, trans=0.0, ior=1.47, emis=None,
        power=0.0, sss=0.0, sss_rgb=(1, 0.3, 0.2), bump=None, wear=0.0, aniso=0.0, alpha=1.0, sheen=0.0, spec=0.5):
    """One physically based material. bump = (scale, strength); wear = how uneven the shine is (fingerprints, dust)."""
    if name in MATS:
        return MATS[name]
    m = D.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]; i = b.inputs
    i["Base Color"].default_value = (*rgb, 1); i["Metallic"].default_value = metal; i["Roughness"].default_value = rough
    i["IOR"].default_value = ior; i["Coat Weight"].default_value = coat; i["Coat Roughness"].default_value = coat_rough
    i["Transmission Weight"].default_value = trans; i["Alpha"].default_value = alpha
    i["Specular IOR Level"].default_value = spec; i["Anisotropic"].default_value = aniso; i["Sheen Weight"].default_value = sheen
    if sss:
        i["Subsurface Weight"].default_value = sss; i["Subsurface Radius"].default_value = sss_rgb
        i["Subsurface Scale"].default_value = 0.12
    if emis:
        i["Emission Color"].default_value = (*emis, 1); i["Emission Strength"].default_value = power
    if bump or wear:
        tc = nt.nodes.new("ShaderNodeTexCoord")
    if bump:
        t = nt.nodes.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = bump[0]; t.inputs["Detail"].default_value = 6
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump[1]; bp.inputs["Distance"].default_value = 0.02
        nt.links.new(tc.outputs["Object"], t.inputs["Vector"]); nt.links.new(t.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs[0], i["Normal"])
    if wear:
        t = nt.nodes.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = 5.5; t.inputs["Detail"].default_value = 9
        t.inputs["Roughness"].default_value = 0.68
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs[1].default_value = 0.32; mr.inputs[2].default_value = 0.68
        mr.inputs[3].default_value = max(0.02, rough - wear); mr.inputs[4].default_value = min(1, rough + wear)
        nt.links.new(tc.outputs["Object"], t.inputs["Vector"]); nt.links.new(t.outputs["Fac"], mr.inputs[0])
        nt.links.new(mr.outputs[0], i["Roughness"])
    MATS[name] = m
    return m


def steel():
    return mat("steel", (0.46, 0.47, 0.50), 1, 0.23, wear=0.09)


def brushed():
    return mat("brushed", (0.44, 0.45, 0.47), 1, 0.34, aniso=0.35, wear=0.06)


def chrome():
    return mat("chrome", (0.72, 0.73, 0.76), 1, 0.06, wear=0.03)


def cast_alu():
    return mat("castalu", (0.40, 0.41, 0.43), 1, 0.46, bump=(90, 0.28), wear=0.08)


def dark_metal():
    return mat("darkmetal", (0.10, 0.105, 0.12), 1, 0.34, wear=0.08)


def gold():
    return mat("gold", (1.0, 0.70, 0.26), 1, 0.20, wear=0.07)


def copper():
    return mat("copper", (0.95, 0.46, 0.27), 1, 0.22, wear=0.08)


def brass():
    return mat("brass", (0.88, 0.62, 0.26), 1, 0.24, wear=0.08)


def rubber():
    return mat("rubber", (0.018, 0.018, 0.020), 0, 0.72, bump=(160, 0.12), wear=0.08)


def black_plastic():
    return mat("blackplastic", (0.022, 0.023, 0.027), 0, 0.42, bump=(260, 0.06), wear=0.08)


def white_plastic():
    return mat("whiteplastic", (0.82, 0.83, 0.84), 0, 0.33, wear=0.06, coat=0.15)


def plastic(name, rgb, rough=0.35):
    return mat("pl_" + name, rgb, 0, rough, wear=0.06, coat=0.12)


def paint(name, rgb, rough=0.30):
    """Glossy lacquer over colour, like a car or a petrol pump."""
    return mat("pt_" + name, rgb, 0.15, rough, coat=1.0, coat_rough=0.035)


def glass(name="glass", rgb=(1, 1, 1), rough=0.0, ior=1.47):
    return mat(name, rgb, 0, rough, trans=1.0, ior=ior)


def black_glass():
    return mat("blackglass", (0.006, 0.007, 0.010), 0, 0.045, coat=1.0, coat_rough=0.02)


def glow(name, rgb, power):
    return mat("gl_" + name, (0, 0, 0), 0, 0.5, emis=rgb, power=power)


def image_mat(name, img, rough=0.35, emis=0.0, metal=0.0, coat=0.0, alpha=False):
    """Material showing a picture (numpy RGBA array 0..1, row 0 at the top, or a file path) on the UV map."""
    m = D.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage"); t.interpolation = "Cubic"; t.extension = "EXTEND"
    t.image = to_image(name, img) if not isinstance(img, str) else D.images.load(img)
    b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    if emis:
        b.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1)
        nt.links.new(t.outputs[0], b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = emis
    else:
        nt.links.new(t.outputs[0], b.inputs["Base Color"])
    if alpha:
        nt.links.new(t.outputs[1], b.inputs["Alpha"])
    return m


def to_image(name, a):
    a = np.asarray(a, np.float32)
    if a.shape[2] == 3:
        a = np.concatenate([a, np.ones((*a.shape[:2], 1), np.float32)], 2)
    im = D.images.new(name, a.shape[1], a.shape[0], alpha=True, float_buffer=False)
    im.colorspace_settings.name = "sRGB"
    im.pixels.foreach_set(a[::-1].ravel()); im.pack()
    return im


# ------------------------------------------------------------------ shapes
def _finish(o, m=None, smooth=35, bevel=0.0, seg=3):
    if m:
        o.data.materials.clear(); o.data.materials.append(m)
    if bevel:
        b = o.modifiers.new("bevel", "BEVEL"); b.width = bevel; b.segments = seg; b.limit_method = "ANGLE"
        b.angle_limit = math.radians(32); b.harden_normals = False; b.miter_outer = "MITER_ARC"
    if smooth and o.type == "MESH":
        me = o.data
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        try:
            me.set_sharp_from_angle(angle=math.radians(smooth))
        except AttributeError:
            pass
        if bevel:   # rounded edges stay smooth, the big faces stay flat
            w = o.modifiers.new("wn", "WEIGHTED_NORMAL"); w.keep_sharp = False; w.weight = 60
    return o


def link(o, parent=None):
    bpy.context.collection.objects.link(o)
    if parent:
        o.parent = parent
    return o


def empty(loc=(0, 0, 0), parent=None, name="grp"):
    o = D.objects.new(name, None); o.location = loc
    return link(o, parent)


def mesh_obj(name, verts, faces, m=None, smooth=35, bevel=0.0, seg=3, parent=None, loc=(0, 0, 0), rot=(0, 0, 0)):
    me = D.meshes.new(name); me.from_pydata(verts, [], faces); me.validate(); me.update()
    o = D.objects.new(name, me); link(o, parent); o.location = loc; o.rotation_euler = rot
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    return _finish(o, m, smooth, bevel, seg)


def box(sx, sy, sz, loc=(0, 0, 0), m=None, bevel=0.02, seg=4, rot=(0, 0, 0), parent=None):
    """Rounded box; loc is its centre."""
    x, y, z = sx / 2, sy / 2, sz / 2
    v = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return mesh_obj("box", v, f, m, 35, min(bevel, x * 0.98, y * 0.98, z * 0.98), seg, parent, loc, rot)


def rbox(sx, sy, sz, r, loc=(0, 0, 0), m=None, bevel=0.015, rot=(0, 0, 0), parent=None, axis="Z", n=12):
    """Box whose outline (seen along axis) has big round corners r: phones, cards, screens."""
    pts = rrect_pts(sx, sy if axis == "Z" else sz, r, n)
    o = extrude(pts, sz if axis == "Z" else sy, m, bevel, loc, rot, parent)
    if axis == "Y":
        o.rotation_euler = (Euler(rot).to_matrix() @ Euler((math.pi / 2, 0, 0)).to_matrix()).to_euler()
    return o


def rrect_pts(w, h, r, n=12):
    r = min(r, w / 2 - 1e-4, h / 2 - 1e-4)
    out = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return out


def extrude(pts, depth, m=None, bevel=0.0, loc=(0, 0, 0), rot=(0, 0, 0), parent=None, holes=(), seg=3, smooth=35):
    """A flat outline (list of (x, y)) made depth thick, centred on z, with optional holes and rounded edges."""
    cu = D.curves.new("ex", "CURVE"); cu.dimensions = "2D"; cu.fill_mode = "BOTH"; cu.resolution_u = 1
    b = min(bevel, depth * 0.49)
    cu.extrude = depth / 2 - b; cu.bevel_depth = b; cu.bevel_resolution = seg; cu.offset = -b
    for loop in [pts, *holes]:
        s = cu.splines.new("POLY"); s.points.add(len(loop) - 1); s.use_cyclic_u = True
        s.points.foreach_set("co", [q for p in loop for q in (p[0], p[1], 0, 1)])
    o = D.objects.new("ex", cu); link(o, parent)
    return flat_faces(to_mesh(o, m, loc, rot, smooth))


def to_mesh(o, m=None, loc=None, rot=None, smooth=35):
    """Curve or text object → mesh object (so it can be shaded like everything else)."""
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    me = D.meshes.new_from_object(o.evaluated_get(dg))
    n = D.objects.new(o.name + "m", me); link(n, o.parent)
    n.name = o.name + "m"
    n.location, n.rotation_euler = (loc if loc is not None else o.location), (rot if rot is not None else o.rotation_euler)
    D.objects.remove(o, do_unlink=True)
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5); bm.to_mesh(me); bm.free()
    return _finish(n, m, smooth)


def flat_faces(o):
    """Big flat faces keep a perfectly flat shine, only the rounded edges are smooth."""
    w = o.modifiers.new("wn", "WEIGHTED_NORMAL"); w.mode = "FACE_AREA"; w.weight = 100; w.thresh = 0.01; w.keep_sharp = True
    return o


def cyl(r, h, loc=(0, 0, 0), m=None, axis="Z", bevel=0.012, verts=96, r2=None, rot=None, parent=None, seg=3):
    """Cylinder or cone (r2 = top radius); loc is its centre."""
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r, radius2=r if r2 is None else r2, depth=h)
    o = bpy.context.object
    o.location = loc
    o.rotation_euler = rot or {"Z": (0, 0, 0), "X": (0, math.pi / 2, 0), "Y": (-math.pi / 2, 0, 0)}[axis]
    if parent:
        o.parent = parent
    return _finish(o, m, 35, min(bevel, r * 0.45, h * 0.45), seg)


def sphere(r, loc=(0, 0, 0), m=None, scale=(1, 1, 1), parent=None, seg=96):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=seg // 2, radius=r)
    o = bpy.context.object; o.location = loc; o.scale = scale
    if parent:
        o.parent = parent
    return _finish(o, m, 180)


def ico(r, loc=(0, 0, 0), m=None, sub=4, parent=None):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=r)
    o = bpy.context.object; o.location = loc
    if parent:
        o.parent = parent
    return _finish(o, m, 180)


def torus(R, r, loc=(0, 0, 0), m=None, axis="Z", parent=None, seg=128, rot=None):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, major_segments=seg, minor_segments=28)
    o = bpy.context.object; o.location = loc
    o.rotation_euler = rot or {"Z": (0, 0, 0), "X": (0, math.pi / 2, 0), "Y": (math.pi / 2, 0, 0)}[axis]
    if parent:
        o.parent = parent
    return _finish(o, m, 180)


def lathe(profile, loc=(0, 0, 0), m=None, seg=128, axis="Z", parent=None, smooth=32, angle=TAU, rot=None, start=0.0):
    """Spin a profile [(radius, z), ...] around z: bottles, bulbs, wheels, fuselages. angle < TAU leaves it cut open."""
    full = abs(angle - TAU) < 1e-6
    n = seg if full else max(3, int(seg * angle / TAU))
    verts, faces, rings = [], [], []
    for r, z in profile:
        if r < 1e-6:
            rings.append([len(verts)]); verts.append((0, 0, z))
        else:
            idx = []
            for k in range(n if full else n + 1):
                a = start + angle * k / n
                idx.append(len(verts)); verts.append((r * math.cos(a), r * math.sin(a), z))
            rings.append(idx)
    for A, B in zip(rings, rings[1:]):
        for k in range(n):
            k2 = (k + 1) % n if full else k + 1
            if len(A) == 1 and len(B) == 1:
                continue
            if len(A) == 1:
                faces.append((A[0], B[k], B[k2]))
            elif len(B) == 1:
                faces.append((A[k], A[k2], B[0]))
            else:
                faces.append((A[k], A[k2], B[k2], B[k]))
    o = mesh_obj("lathe", verts, faces, m, smooth, 0, 3, parent, loc)
    o.rotation_euler = rot or {"Z": (0, 0, 0), "X": (0, math.pi / 2, 0), "Y": (-math.pi / 2, 0, 0)}[axis]
    return o


def smooth_profile(pts, n=8):
    """Catmull-Rom through profile points, for round lathed shapes."""
    out = []
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, len(pts) - 1)]
        for k in range(n):
            u = k / n
            out.append(tuple(0.5 * (2 * p1[j] + (p2[j] - p0[j]) * u + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * u * u +
                                    (3 * p1[j] - p0[j] - 3 * p2[j] + p3[j]) * u ** 3) for j in range(len(p1))))
    return out + [tuple(pts[-1])]


def tube(points, r, m=None, closed=False, parent=None, smooth_path=True, res=10, radii=None, loc=(0, 0, 0)):
    """Round wire, pipe or cable through points."""
    cu = D.curves.new("tube", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = r; cu.bevel_resolution = 8
    cu.use_fill_caps = True; cu.resolution_u = res
    s = cu.splines.new("BEZIER" if smooth_path else "POLY")
    pts = s.bezier_points if smooth_path else s.points
    pts.add(len(points) - 1)
    for i, p in enumerate(points):
        if smooth_path:
            pts[i].co = p; pts[i].handle_left_type = pts[i].handle_right_type = "AUTO"
        else:
            pts[i].co = (*p, 1)
        pts[i].radius = radii[i] if radii else 1
    s.use_cyclic_u = closed
    o = D.objects.new("tube", cu); link(o, parent); o.location = loc
    return to_mesh(o, m, smooth=60)


def helix(r, pitch, turns, wire, m=None, loc=(0, 0, 0), parent=None, per=24, axis="Z"):
    """Coil spring or winding."""
    n = int(turns * per)
    pts = [(r * math.cos(TAU * i / per), r * math.sin(TAU * i / per), pitch * i / per) for i in range(n + 1)]
    o = tube(pts, wire, m, parent=parent, smooth_path=False, loc=loc)
    if axis != "Z":
        o.rotation_euler = {"X": (0, math.pi / 2, 0), "Y": (-math.pi / 2, 0, 0)}[axis]
    return o


FONT_FILES = {"bold": ["C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"],
              "black": ["C:/Windows/Fonts/ariblk.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"]}


def text(s, size, depth=0.01, m=None, loc=(0, 0, 0), rot=(math.pi / 2, 0, 0), parent=None, font="bold", bevel=0.0, align="CENTER"):
    """Raised lettering, by default standing up facing the camera."""
    import os
    cu = D.curves.new("txt", "FONT"); cu.body = s; cu.size = size; cu.extrude = depth / 2
    cu.bevel_depth = bevel; cu.align_x = align; cu.align_y = "CENTER"
    f = next((p for p in FONT_FILES[font] if os.path.exists(p)), None)
    if f:
        cu.font = D.fonts.load(f, check_existing=True)
    o = D.objects.new("txt", cu); link(o, parent); o.location = loc; o.rotation_euler = rot
    return to_mesh(o, m)


def quad(w, h, loc=(0, 0, 0), m=None, rot=(0, 0, 0), parent=None):
    """Upright picture plane facing the camera (picture on the UV map)."""
    o = mesh_obj("quad", [(-w / 2, 0, -h / 2), (w / 2, 0, -h / 2), (w / 2, 0, h / 2), (-w / 2, 0, h / 2)], [(0, 1, 2, 3)], None, 0,
                 parent=parent, loc=loc, rot=rot)
    uv = o.data.uv_layers.new(name="uv")
    co = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}
    for lp in o.data.loops:
        uv.data[lp.index].uv = co[lp.vertex_index]
    if m:
        o.data.materials.append(m)
    return o


def cut(o, tool, op="DIFFERENCE", keep=False, solver="EXACT"):
    """Boolean: cut (or join, or intersect) with another object."""
    md = o.modifiers.new("bool", "BOOLEAN"); md.object = tool; md.operation = op; md.solver = solver
    o.modifiers.move(len(o.modifiers) - 1, 0)      # before bevels, so cut edges are rounded too
    apply(o, "bool")
    if not keep:
        D.objects.remove(tool, do_unlink=True)
    me = o.data
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons)); me.set_sharp_from_angle(angle=math.radians(35))
    return o


def apply(o, name=None):
    bpy.context.view_layer.objects.active = o
    with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
        for md in [x.name for x in o.modifiers if name is None or x.name == name]:
            bpy.ops.object.modifier_apply(modifier=md)
    return o


def subsurf(o, level=2):
    s = o.modifiers.new("ss", "SUBSURF"); s.levels = s.render_levels = level
    return o


def displace(o, strength, scale, kind="CLOUDS", mid=0.5, detail=4, coords="LOCAL"):
    """Push the surface in and out with noise: rocks, bark, brain folds."""
    t = D.textures.new("dn", kind); t.noise_scale = scale
    if hasattr(t, "noise_depth"):
        t.noise_depth = detail
    md = o.modifiers.new("dis", "DISPLACE"); md.texture = t; md.strength = strength; md.mid_level = mid
    md.texture_coords = coords
    return o


def copies(o, places, parent=None):
    """More of the same object: places = [(location, rotation), ...]."""
    out = []
    for loc, rot in places:
        n = o.copy(); n.location = loc; n.rotation_euler = rot; link(n, parent or o.parent); out.append(n)
    return out


def ring(o, n, r, axis="Z", centre=(0, 0, 0), start=0.0, parent=None):
    """n copies of o around an axis (o itself is used as the pattern and removed)."""
    out = []
    base = o.matrix_basis.copy()
    for k in range(n):
        a = start + TAU * k / n
        R = Matrix.Rotation(a, 4, axis)
        T_ = Matrix.Translation({"Z": (r, 0, 0), "Y": (r, 0, 0), "X": (0, r, 0)}[axis])
        q = o.copy(); link(q, parent or o.parent); q.matrix_basis = Matrix.Translation(centre) @ R @ T_ @ base
        out.append(q)
    D.objects.remove(o, do_unlink=True)
    return out


def bolt(loc, r=0.03, axis="Y", m=None, parent=None):
    """Hex bolt head."""
    o = cyl(r, r * 0.9, loc, m or steel(), axis, r * 0.12, 6, parent=parent)
    return o


def loft(sections, m=None, closed_ends=True, parent=None, smooth=40, loc=(0, 0, 0), sub=0):
    """Skin over cross-sections (each a list of (x, y, z), all the same length): car bodies, hulls, wings."""
    n = len(sections[0]); verts = [v for s in sections for v in s]; faces = []
    for a in range(len(sections) - 1):
        for k in range(n):
            faces.append((a * n + k, a * n + (k + 1) % n, (a + 1) * n + (k + 1) % n, (a + 1) * n + k))
    if closed_ends:
        faces.append(tuple(range(n - 1, -1, -1))); faces.append(tuple((len(sections) - 1) * n + k for k in range(n)))
    o = mesh_obj("loft", verts, faces, m, smooth, parent=parent, loc=loc)
    if sub:
        subsurf(o, sub)
    return o


def superellipse(rx, rz, p=2.5, n=48, zc=0.0, flat=None):
    """Rounded-square cross-section [(y, z)]; flat = lowest z allowed (cuts the bottom flat)."""
    out = []
    for k in range(n):
        a = TAU * k / n
        c_, s_ = math.cos(a), math.sin(a)
        y = rx * math.copysign(abs(c_) ** (2 / p), c_); z = zc + rz * math.copysign(abs(s_) ** (2 / p), s_)
        out.append((y, max(z, flat) if flat is not None else z))
    return out


def metaballs(balls, m=None, res=0.04, parent=None, thr=0.6):
    """Blobs melted together [(x, y, z, r), ...] → smooth organic mesh."""
    mb = D.metaballs.new("mb"); mb.resolution = mb.render_resolution = res; mb.threshold = thr
    o = D.objects.new("mb", mb); link(o)
    for x, y, z, r in balls:
        e = mb.elements.new(); e.co = (x, y, z); e.radius = r
    q = to_mesh(o, m, smooth=180)
    if parent:
        q.parent = parent
    return q
